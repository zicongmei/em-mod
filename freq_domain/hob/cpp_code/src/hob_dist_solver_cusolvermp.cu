#ifdef EM_ENABLE_MPI

#include "hob_em/hob_dist_solver.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverMp.h>
#include <mpi.h>
#include <nccl.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace hob_em {

namespace {

#if EM_USE_FLOAT
#define HOB_MPI_REAL    MPI_FLOAT
#define HOB_NCCL_REAL   ncclFloat32
#define HOB_CUDA_CTYPE  CUDA_C_32F
using CublasComplex = cuComplex;
#define HOB_CUBLAS_TRSM cublasCtrsm
#define HOB_CUBLAS_GEMM cublasCgemm
inline CublasComplex make_cublas_cplx(float re, float im) noexcept {
    return make_cuComplex(re, im);
}
#else
#define HOB_MPI_REAL    MPI_DOUBLE
#define HOB_NCCL_REAL   ncclFloat64
#define HOB_CUDA_CTYPE  CUDA_C_64F
using CublasComplex = cuDoubleComplex;
#define HOB_CUBLAS_TRSM cublasZtrsm
#define HOB_CUBLAS_GEMM cublasZgemm
inline CublasComplex make_cublas_cplx(double re, double im) noexcept {
    return make_cuDoubleComplex(re, im);
}
#endif

static_assert(sizeof(CublasComplex) == sizeof(PodComplex),
              "CublasComplex and PodComplex must have identical byte size");

std::size_t calc_numroc(std::size_t n, std::size_t nb, int iproc,
                        int nprocs) noexcept {
    const std::size_t nblocks = n / nb;
    const std::size_t rem = n % nb;
    std::size_t loc = (nblocks / static_cast<std::size_t>(nprocs)) * nb;
    const std::size_t extra = nblocks % static_cast<std::size_t>(nprocs);
    if (static_cast<std::size_t>(iproc) < extra) {
        loc += nb;
    } else if (static_cast<std::size_t>(iproc) == extra) {
        loc += rem;
    }
    return loc;
}

__global__ void kernel_ooc_laswp(
    PodComplex* __restrict__ A,
    std::size_t N,
    std::size_t loc_cols,
    std::size_t col_offset,
    std::size_t n_pivs,
    const std::int64_t* __restrict__ ipiv) {
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (col >= loc_cols) return;
    PodComplex* col_ptr = A + col * N;
    for (std::size_t c = 0; c < n_pivs; ++c) {
        const std::size_t r1 = col_offset + c;
        const std::size_t r2 =
            col_offset + static_cast<std::size_t>(ipiv[c] - 1);
        if (r1 != r2) {
            const PodComplex tmp = col_ptr[r1];
            col_ptr[r1] = col_ptr[r2];
            col_ptr[r2] = tmp;
        }
    }
}

}  // namespace

// ======================= MPI Layout & Collective Helpers =======================

void dist_get_rank_size(int& rank, int& nranks) {
    int inited = 0;
    MPI_Initialized(&inited);
    if (!inited) {
        rank = 0;
        nranks = 1;
        return;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
}

DistLayout dist_choose_layout(std::size_t N, int rank, int nranks) {
    DistLayout layout;
    layout.rank = rank;
    layout.nranks = (nranks > 0) ? nranks : 1;
    layout.N = N;

    int pr = static_cast<int>(std::floor(std::sqrt(static_cast<double>(layout.nranks))));
    if (pr < 1) pr = 1;
    while (pr > 1 && (layout.nranks % pr) != 0) {
        --pr;
    }
    const int pc = layout.nranks / pr;
    layout.nprow = pr;
    layout.npcol = pc;
    layout.myrow = rank % pr;
    layout.mycol = rank / pr;

    std::size_t nb = 512;
    if (N < 512) {
        nb = 16;
    } else if (N < 4096) {
        nb = 128;
    } else if (N < 16384) {
        nb = 256;
    }
    layout.mb = nb;
    layout.nb = nb;

    layout.loc_m = calc_numroc(N, nb, layout.myrow, pr);
    layout.loc_n = calc_numroc(N, nb, layout.mycol, pc);
    layout.lld = (layout.loc_m > 0) ? layout.loc_m : 1;
    return layout;
}

int dist_barrier() {
    return (MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS) ? 0 : -6;
}

int dist_allreduce_min_int(int local_val, int& global_min) {
    return (MPI_Allreduce(&local_val, &global_min, 1, MPI_INT, MPI_MIN,
                          MPI_COMM_WORLD) == MPI_SUCCESS)
               ? 0
               : -6;
}

std::size_t dist_ooc_numroc(std::size_t n, std::size_t nb, int rank,
                            int nranks) noexcept {
    return calc_numroc(n, nb, rank, nranks);
}

// ======================= DistInCoreSolver =======================

struct DistInCoreSolver::Impl {
    DistLayout lay;
    MPI_Comm comm = MPI_COMM_NULL;
    int device_id = 0;
    cudaStream_t stream = nullptr;
    ncclComm_t nccl_comm = nullptr;
    cusolverMpHandle_t mp_handle = nullptr;
    cusolverMpGrid_t grid = nullptr;
    cusolverMpMatrixDescriptor_t descA = nullptr;
    cusolverMpMatrixDescriptor_t descB = nullptr;

    PodComplex* d_Z = nullptr;
    PodComplex* d_B = nullptr;
    std::int64_t* d_ipiv = nullptr;
    int* d_info = nullptr;

    void* d_work = nullptr;
    std::size_t d_ws_bytes = 0;
    void* h_work = nullptr;
    std::size_t h_ws_bytes = 0;

    std::size_t d_ws_getrf = 0;
    std::size_t h_ws_getrf = 0;
    std::size_t d_ws_getrs = 0;
    std::size_t h_ws_getrs = 0;

    std::vector<std::size_t> row_glob;
    std::vector<PodComplex> h_b_loc;
    std::vector<PodComplex> h_vec_tmp;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_work) cudaFree(d_work);
        if (d_info) cudaFree(d_info);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_B) cudaFree(d_B);
        if (d_Z) cudaFree(d_Z);
        std::free(h_work);

        if (descB) cusolverMpDestroyMatrixDesc(descB);
        if (descA) cusolverMpDestroyMatrixDesc(descA);
        if (grid) cusolverMpDestroyGrid(grid);
        if (mp_handle) cusolverMpDestroy(mp_handle);
        if (nccl_comm) ncclCommDestroy(nccl_comm);
        if (stream) cudaStreamDestroy(stream);
        if (comm != MPI_COMM_NULL && comm != MPI_COMM_WORLD) {
            MPI_Comm_free(&comm);
        }
    }
};

DistInCoreSolver::DistInCoreSolver(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DistInCoreSolver::~DistInCoreSolver() = default;
DistInCoreSolver::DistInCoreSolver(DistInCoreSolver&&) noexcept = default;
DistInCoreSolver& DistInCoreSolver::operator=(DistInCoreSolver&&) noexcept =
    default;

std::unique_ptr<DistInCoreSolver> DistInCoreSolver::create(
    const DistLayout& layout, bool verbose) {
    if (layout.N == 0) return nullptr;

    auto impl = std::make_unique<Impl>();
    impl->lay = layout;

    if (MPI_Comm_dup(MPI_COMM_WORLD, &impl->comm) != MPI_SUCCESS) {
        return nullptr;
    }

    MPI_Comm local_comm = MPI_COMM_NULL;
    int local_rank = 0;
    MPI_Comm_split_type(impl->comm, MPI_COMM_TYPE_SHARED, impl->lay.rank,
                        MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "[hob rank %d] Error: no CUDA device available\n",
                     impl->lay.rank);
        return nullptr;
    }
    impl->device_id = local_rank % dev_count;
    if (cudaSetDevice(impl->device_id) != cudaSuccess ||
        cudaStreamCreate(&impl->stream) != cudaSuccess) {
        return nullptr;
    }

    ncclUniqueId nid;
    if (impl->lay.rank == 0) {
        if (ncclGetUniqueId(&nid) != ncclSuccess) {
            return nullptr;
        }
    }
    MPI_Bcast(&nid, static_cast<int>(sizeof(nid)), MPI_BYTE, 0, impl->comm);
    const ncclResult_t nrc = ncclCommInitRank(&impl->nccl_comm, impl->lay.nranks,
                                              nid, impl->lay.rank);
    if (nrc != ncclSuccess) {
        std::fprintf(stderr,
                     "[hob rank %d] Error: ncclCommInitRank failed (%s)\n",
                     impl->lay.rank, ncclGetErrorString(nrc));
        return nullptr;
    }

    if (cusolverMpCreate(&impl->mp_handle, impl->device_id, impl->stream) !=
            CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateDeviceGrid(impl->mp_handle, &impl->grid, impl->nccl_comm,
                                   impl->lay.nprow, impl->lay.npcol,
                                   CUSOLVERMP_GRID_MAPPING_COL_MAJOR) !=
            CUSOLVER_STATUS_SUCCESS) {
        std::fprintf(stderr, "[hob rank %d] Error: cusolverMp init failed\n",
                     impl->lay.rank);
        return nullptr;
    }

    const std::int64_t mp_m = cusolverMpNUMROC(
        static_cast<std::int64_t>(impl->lay.N),
        static_cast<std::int64_t>(impl->lay.mb),
        static_cast<std::uint32_t>(impl->lay.myrow), 0,
        static_cast<std::uint32_t>(impl->lay.nprow));
    const std::int64_t mp_n = cusolverMpNUMROC(
        static_cast<std::int64_t>(impl->lay.N),
        static_cast<std::int64_t>(impl->lay.nb),
        static_cast<std::uint32_t>(impl->lay.mycol), 0,
        static_cast<std::uint32_t>(impl->lay.npcol));
    if (static_cast<std::size_t>(mp_m) != impl->lay.loc_m ||
        static_cast<std::size_t>(mp_n) != impl->lay.loc_n) {
        std::fprintf(stderr, "[hob rank %d] Error: NUMROC mismatch\n",
                     impl->lay.rank);
        return nullptr;
    }

    if (cusolverMpCreateMatrixDesc(
            &impl->descA, impl->grid, HOB_CUDA_CTYPE,
            static_cast<std::int64_t>(impl->lay.N),
            static_cast<std::int64_t>(impl->lay.N),
            static_cast<std::int64_t>(impl->lay.mb),
            static_cast<std::int64_t>(impl->lay.nb), 0, 0,
            static_cast<std::int64_t>(impl->lay.lld)) !=
            CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateMatrixDesc(
            &impl->descB, impl->grid, HOB_CUDA_CTYPE,
            static_cast<std::int64_t>(impl->lay.N), 1,
            static_cast<std::int64_t>(impl->lay.mb),
            static_cast<std::int64_t>(impl->lay.nb), 0, 0,
            static_cast<std::int64_t>(impl->lay.lld)) !=
            CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }

    const std::size_t lm = impl->lay.loc_m;
    const std::size_t loc_elems = impl->lay.lld * impl->lay.loc_n;
    const std::size_t z_bytes =
        (loc_elems > 0 ? loc_elems : 1) * sizeof(PodComplex);
    const std::size_t b_elems = (lm > 0) ? lm : 1;
    const std::size_t ipiv_r = lm + impl->lay.mb;
    const std::size_t ipiv_c = impl->lay.loc_n + impl->lay.nb;
    std::size_t ipiv_elems = (ipiv_r > ipiv_c) ? ipiv_r : ipiv_c;
    if (ipiv_elems < 1) ipiv_elems = 1;

    impl->row_glob.resize(b_elems, 0);
    impl->h_b_loc.resize(b_elems, pod_zero());
    impl->h_vec_tmp.resize(impl->lay.N, pod_zero());
    for (std::size_t lr = 0; lr < lm; ++lr) {
        const std::size_t lblk = lr / impl->lay.mb;
        const std::size_t off = lr % impl->lay.mb;
        const std::size_t gblk =
            lblk * static_cast<std::size_t>(impl->lay.nprow) +
            static_cast<std::size_t>(impl->lay.myrow);
        impl->row_glob[lr] = gblk * impl->lay.mb + off;
    }

    if (cudaMalloc(&impl->d_Z, z_bytes) != cudaSuccess ||
        cudaMalloc(&impl->d_B, b_elems * sizeof(PodComplex)) != cudaSuccess ||
        cudaMalloc(&impl->d_ipiv, ipiv_elems * sizeof(std::int64_t)) !=
            cudaSuccess ||
        cudaMalloc(&impl->d_info, sizeof(int)) != cudaSuccess) {
        std::fprintf(
            stderr,
            "[hob rank %d] Error: cudaMalloc(d_Z=%.1f MiB) failed\n",
            impl->lay.rank, static_cast<double>(z_bytes) / (1024.0 * 1024.0));
        return nullptr;
    }

    const cusolverStatus_t st1 = cusolverMpGetrf_bufferSize(
        impl->mp_handle, static_cast<std::int64_t>(impl->lay.N),
        static_cast<std::int64_t>(impl->lay.N), impl->d_Z, 1, 1, impl->descA,
        impl->d_ipiv, HOB_CUDA_CTYPE, &impl->d_ws_getrf, &impl->h_ws_getrf);
    const cusolverStatus_t st2 = cusolverMpGetrs_bufferSize(
        impl->mp_handle, CUBLAS_OP_N, static_cast<std::int64_t>(impl->lay.N), 1,
        impl->d_Z, 1, 1, impl->descA, impl->d_ipiv, impl->d_B, 1, 1,
        impl->descB, HOB_CUDA_CTYPE, &impl->d_ws_getrs, &impl->h_ws_getrs);
    if (st1 != CUSOLVER_STATUS_SUCCESS || st2 != CUSOLVER_STATUS_SUCCESS) {
        std::fprintf(
            stderr,
            "[hob rank %d] Error: cusolverMp bufferSize failed (%d, %d)\n",
            impl->lay.rank, static_cast<int>(st1), static_cast<int>(st2));
        return nullptr;
    }

    impl->d_ws_bytes =
        (impl->d_ws_getrf > impl->d_ws_getrs) ? impl->d_ws_getrf : impl->d_ws_getrs;
    impl->h_ws_bytes =
        (impl->h_ws_getrf > impl->h_ws_getrs) ? impl->h_ws_getrf : impl->h_ws_getrs;
    if (impl->d_ws_bytes > 0 &&
        cudaMalloc(&impl->d_work, impl->d_ws_bytes) != cudaSuccess) {
        std::fprintf(
            stderr,
            "[hob rank %d] Error: cudaMalloc(work=%.1f MiB) failed\n",
            impl->lay.rank,
            static_cast<double>(impl->d_ws_bytes) / (1024.0 * 1024.0));
        return nullptr;
    }
    if (impl->h_ws_bytes > 0) {
        impl->h_work = std::malloc(impl->h_ws_bytes);
        if (!impl->h_work) return nullptr;
    }

    if (verbose) {
        std::size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        const std::size_t used_vram = total_vram - free_vram;
        const double used_pct =
            (total_vram > 0)
                ? (100.0 * static_cast<double>(used_vram) /
                   static_cast<double>(total_vram))
                : 0.0;
        std::printf(
            "[em-hob-mpi rank %d/%d] grid=%dx%d, block=%zu, local_tile=%zux%zu "
            "(Z=%.1f MiB, work=%.1f MiB), vram_used=%.1f/%.1f MiB (%.1f%%)\n",
            impl->lay.rank, impl->lay.nranks, impl->lay.nprow, impl->lay.npcol,
            impl->lay.nb, impl->lay.loc_m, impl->lay.loc_n,
            static_cast<double>(z_bytes) / (1024.0 * 1024.0),
            static_cast<double>(impl->d_ws_bytes) / (1024.0 * 1024.0),
            static_cast<double>(used_vram) / (1024.0 * 1024.0),
            static_cast<double>(total_vram) / (1024.0 * 1024.0), used_pct);
        std::fflush(stdout);
    }

    return std::unique_ptr<DistInCoreSolver>(
        new DistInCoreSolver(std::move(impl)));
}

Complex* DistInCoreSolver::device_z() noexcept {
    return impl_ ? reinterpret_cast<Complex*>(impl_->d_Z) : nullptr;
}

int DistInCoreSolver::solve_device(const Complex* h_V_all, Complex* h_I_out) {
    if (!impl_ || !h_V_all || !h_I_out) return -1;

    const std::size_t lm = impl_->lay.loc_m;
    const std::size_t N = impl_->lay.N;
    const PodComplex* v_pod = as_pod_ptr(h_V_all);

    if (impl_->lay.mycol == 0 && lm > 0) {
        for (std::size_t lr = 0; lr < lm; ++lr) {
            impl_->h_b_loc[lr] = v_pod[impl_->row_glob[lr]];
        }
        if (cudaMemcpyAsync(impl_->d_B, impl_->h_b_loc.data(),
                            lm * sizeof(PodComplex), cudaMemcpyHostToDevice,
                            impl_->stream) != cudaSuccess) {
            return -6;
        }
    }

    int h_info = 0;
    cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream);
    cusolverStatus_t st = cusolverMpGetrf(
        impl_->mp_handle, static_cast<std::int64_t>(N),
        static_cast<std::int64_t>(N), impl_->d_Z, 1, 1, impl_->descA,
        impl_->d_ipiv, HOB_CUDA_CTYPE, impl_->d_work, impl_->d_ws_getrf,
        impl_->h_work, impl_->h_ws_getrf, impl_->d_info);
    cudaStreamSynchronize(impl_->stream);
    cudaMemcpy(&h_info, impl_->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, impl_->comm);
    if (!all_ok) {
        std::fprintf(
            stderr,
            "[hob rank %d] Error: cusolverMpGetrf failed (st=%d, info=%d)\n",
            impl_->lay.rank, static_cast<int>(st), h_info);
        return -6;
    }

    h_info = 0;
    cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream);
    st = cusolverMpGetrs(
        impl_->mp_handle, CUBLAS_OP_N, static_cast<std::int64_t>(N), 1,
        impl_->d_Z, 1, 1, impl_->descA, impl_->d_ipiv, impl_->d_B, 1, 1,
        impl_->descB, HOB_CUDA_CTYPE, impl_->d_work, impl_->d_ws_getrs,
        impl_->h_work, impl_->h_ws_getrs, impl_->d_info);
    cudaStreamSynchronize(impl_->stream);
    cudaMemcpy(&h_info, impl_->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, impl_->comm);
    if (!all_ok) {
        std::fprintf(
            stderr,
            "[hob rank %d] Error: cusolverMpGetrs failed (st=%d, info=%d)\n",
            impl_->lay.rank, static_cast<int>(st), h_info);
        return -6;
    }

    std::memset(impl_->h_vec_tmp.data(), 0, N * sizeof(PodComplex));
    if (impl_->lay.mycol == 0 && lm > 0) {
        if (cudaMemcpy(impl_->h_b_loc.data(), impl_->d_B,
                       lm * sizeof(PodComplex), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
            return -6;
        }
        for (std::size_t lr = 0; lr < lm; ++lr) {
            impl_->h_vec_tmp[impl_->row_glob[lr]] = impl_->h_b_loc[lr];
        }
    }
    if (MPI_Allreduce(impl_->h_vec_tmp.data(), as_pod_ptr(h_I_out),
                      static_cast<int>(2 * N), HOB_MPI_REAL, MPI_SUM,
                      impl_->comm) != MPI_SUCCESS) {
        return -6;
    }

    return 0;
}

int DistInCoreSolver::solve(const Complex* h_Z_loc, const Complex* h_V_all,
                            Complex* h_I_out) {
    if (!impl_ || !h_Z_loc || !h_V_all || !h_I_out) return -1;
    const std::size_t loc_elems = impl_->lay.lld * impl_->lay.loc_n;
    if (loc_elems > 0) {
        if (cudaMemcpyAsync(impl_->d_Z, as_pod_ptr(h_Z_loc),
                            loc_elems * sizeof(PodComplex),
                            cudaMemcpyHostToDevice, impl_->stream) !=
            cudaSuccess) {
            return -6;
        }
    }
    return solve_device(h_V_all, h_I_out);
}

// ======================= DistOocSlabSolver (1 x nranks) =======================

struct DistOocSlabSolver::Impl {
    std::size_t N = 0;
    std::size_t max_slab_cols = 0;
    std::size_t max_loc_cols = 0;
    std::size_t nb = 0;
    int rank = 0;
    int nranks = 1;
    int device_id = 0;
    MPI_Comm comm = MPI_COMM_NULL;
    cudaStream_t stream = nullptr;
    ncclComm_t nccl_comm = nullptr;
    cublasHandle_t cublas_handle = nullptr;
    cusolverMpHandle_t mp_handle = nullptr;
    cusolverMpGrid_t grid = nullptr;

    PodComplex* d_slab = nullptr;   // N x max_loc_cols
    PodComplex* d_panel = nullptr;  // N x nb
    std::int64_t* d_ipiv = nullptr; // N + nb
    int* d_info = nullptr;

    void* d_work = nullptr;
    std::size_t d_ws_cap = 0;
    void* h_work = nullptr;
    std::size_t h_ws_cap = 0;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_work) cudaFree(d_work);
        if (d_info) cudaFree(d_info);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_panel) cudaFree(d_panel);
        if (d_slab) cudaFree(d_slab);
        std::free(h_work);

        if (grid) cusolverMpDestroyGrid(grid);
        if (mp_handle) cusolverMpDestroy(mp_handle);
        if (cublas_handle) cublasDestroy(cublas_handle);
        if (nccl_comm) ncclCommDestroy(nccl_comm);
        if (stream) cudaStreamDestroy(stream);
        if (comm != MPI_COMM_NULL && comm != MPI_COMM_WORLD) {
            MPI_Comm_free(&comm);
        }
    }
};

DistOocSlabSolver::DistOocSlabSolver(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DistOocSlabSolver::~DistOocSlabSolver() = default;
DistOocSlabSolver::DistOocSlabSolver(DistOocSlabSolver&&) noexcept = default;
DistOocSlabSolver& DistOocSlabSolver::operator=(DistOocSlabSolver&&) noexcept =
    default;

std::unique_ptr<DistOocSlabSolver> DistOocSlabSolver::create(
    std::size_t N, std::size_t max_slab_cols, std::size_t nb, bool verbose) {
    if (N == 0 || max_slab_cols == 0 || nb == 0) return nullptr;

    auto impl = std::make_unique<Impl>();
    impl->N = N;
    impl->max_slab_cols = max_slab_cols;
    impl->nb = nb;

    if (MPI_Comm_dup(MPI_COMM_WORLD, &impl->comm) != MPI_SUCCESS) {
        return nullptr;
    }
    MPI_Comm_rank(impl->comm, &impl->rank);
    MPI_Comm_size(impl->comm, &impl->nranks);
    impl->max_loc_cols = calc_numroc(max_slab_cols, nb, impl->rank, impl->nranks);

    MPI_Comm local_comm = MPI_COMM_NULL;
    int local_rank = 0;
    MPI_Comm_split_type(impl->comm, MPI_COMM_TYPE_SHARED, impl->rank,
                        MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return nullptr;
    }
    impl->device_id = local_rank % dev_count;
    if (cudaSetDevice(impl->device_id) != cudaSuccess ||
        cudaStreamCreate(&impl->stream) != cudaSuccess) {
        return nullptr;
    }

    ncclUniqueId nid;
    if (impl->rank == 0 && ncclGetUniqueId(&nid) != ncclSuccess) {
        return nullptr;
    }
    MPI_Bcast(&nid, static_cast<int>(sizeof(nid)), MPI_BYTE, 0, impl->comm);
    if (ncclCommInitRank(&impl->nccl_comm, impl->nranks, nid, impl->rank) !=
        ncclSuccess) {
        return nullptr;
    }

    if (cublasCreate(&impl->cublas_handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(impl->cublas_handle, impl->stream) !=
            CUBLAS_STATUS_SUCCESS ||
        cusolverMpCreate(&impl->mp_handle, impl->device_id, impl->stream) !=
            CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateDeviceGrid(impl->mp_handle, &impl->grid, impl->nccl_comm,
                                   1, impl->nranks,
                                   CUSOLVERMP_GRID_MAPPING_COL_MAJOR) !=
            CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }

    const std::size_t slab_elems =
        N * (impl->max_loc_cols > 0 ? impl->max_loc_cols : 1);
    const std::size_t panel_elems = N * nb;
    const std::size_t ipiv_elems = N + nb;
    const std::size_t slab_bytes = slab_elems * sizeof(PodComplex);
    const std::size_t panel_bytes = panel_elems * sizeof(PodComplex);

    if (cudaMalloc(&impl->d_slab, slab_bytes) != cudaSuccess ||
        cudaMalloc(&impl->d_panel, panel_bytes) != cudaSuccess ||
        cudaMalloc(&impl->d_ipiv, ipiv_elems * sizeof(std::int64_t)) !=
            cudaSuccess ||
        cudaMalloc(&impl->d_info, sizeof(int)) != cudaSuccess) {
        std::fprintf(
            stderr,
            "[hob-ooc rank %d] Error: cudaMalloc failed (slab=%.1f MiB, "
            "panel=%.1f MiB)\n",
            impl->rank, static_cast<double>(slab_bytes) / (1024.0 * 1024.0),
            static_cast<double>(panel_bytes) / (1024.0 * 1024.0));
        return nullptr;
    }

    // Pre-query worst-case rectangular Getrf workspace for N x max_slab_cols
    cusolverMpMatrixDescriptor_t desc0 = nullptr;
    if (cusolverMpCreateMatrixDesc(
            &desc0, impl->grid, HOB_CUDA_CTYPE, static_cast<std::int64_t>(N),
            static_cast<std::int64_t>(max_slab_cols),
            static_cast<std::int64_t>(nb), static_cast<std::int64_t>(nb), 0, 0,
            static_cast<std::int64_t>(N)) != CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }
    std::size_t d_ws = 0, h_ws = 0;
    const cusolverStatus_t st = cusolverMpGetrf_bufferSize(
        impl->mp_handle, static_cast<std::int64_t>(N),
        static_cast<std::int64_t>(max_slab_cols), impl->d_slab, 1, 1, desc0,
        impl->d_ipiv, HOB_CUDA_CTYPE, &d_ws, &h_ws);
    cusolverMpDestroyMatrixDesc(desc0);
    if (st != CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }
    if (d_ws > 0) {
        if (cudaMalloc(&impl->d_work, d_ws) != cudaSuccess) {
            return nullptr;
        }
        impl->d_ws_cap = d_ws;
    }
    if (h_ws > 0) {
        impl->h_work = std::malloc(h_ws);
        if (!impl->h_work) return nullptr;
        impl->h_ws_cap = h_ws;
    }

    if (verbose) {
        std::size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        const std::size_t used_vram = total_vram - free_vram;
        const double used_pct =
            (total_vram > 0)
                ? (100.0 * static_cast<double>(used_vram) /
                   static_cast<double>(total_vram))
                : 0.0;
        std::printf(
            "[em-hob-ooc rank %d/%d] grid=1x%d, nb=%zu, slab_max=%zux%zu "
            "(d_slab=%.1f MiB, d_panel=%.1f MiB, work=%.1f MiB), "
            "vram_used=%.1f/%.1f MiB (%.1f%%)\n",
            impl->rank, impl->nranks, impl->nranks, nb, N, impl->max_loc_cols,
            static_cast<double>(slab_bytes) / (1024.0 * 1024.0),
            static_cast<double>(panel_bytes) / (1024.0 * 1024.0),
            static_cast<double>(impl->d_ws_cap) / (1024.0 * 1024.0),
            static_cast<double>(used_vram) / (1024.0 * 1024.0),
            static_cast<double>(total_vram) / (1024.0 * 1024.0), used_pct);
        std::fflush(stdout);
    }

    return std::unique_ptr<DistOocSlabSolver>(
        new DistOocSlabSolver(std::move(impl)));
}

Complex* DistOocSlabSolver::device_slab() noexcept {
    return impl_ ? reinterpret_cast<Complex*>(impl_->d_slab) : nullptr;
}

int DistOocSlabSolver::upload_slab(const Complex* h_slab_loc,
                                   std::size_t loc_cols) {
    if (!impl_ || !h_slab_loc) return -1;
    if (loc_cols == 0) return 0;
    if (cudaMemcpyAsync(impl_->d_slab, as_pod_ptr(h_slab_loc),
                        impl_->N * loc_cols * sizeof(PodComplex),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        return -6;
    }
    return 0;
}

int DistOocSlabSolver::apply_pivots(std::size_t loc_cols,
                                    std::size_t col_offset,
                                    std::size_t n_pivs,
                                    const std::int64_t* h_ipiv_1based) {
    if (!impl_ || !h_ipiv_1based) return -1;
    if (loc_cols == 0 || n_pivs == 0) return 0;
    if (cudaMemcpyAsync(impl_->d_ipiv, h_ipiv_1based,
                        n_pivs * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                        impl_->stream) != cudaSuccess) {
        return -6;
    }
    constexpr int threads = 256;
    const int blocks =
        static_cast<int>((loc_cols + static_cast<std::size_t>(threads) - 1) /
                         static_cast<std::size_t>(threads));
    kernel_ooc_laswp<<<blocks, threads, 0, impl_->stream>>>(
        impl_->d_slab, impl_->N, loc_cols, col_offset, n_pivs, impl_->d_ipiv);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -6;
}

int DistOocSlabSolver::update_panel(std::size_t loc_cols,
                                    std::size_t g_col0,
                                    std::size_t w,
                                    int owner_rank,
                                    const Complex* h_panel_owner) {
    if (!impl_ || w == 0 || g_col0 + w > impl_->N) return -1;
    const std::size_t rows = impl_->N - g_col0;

    if (impl_->rank == owner_rank) {
        if (!h_panel_owner) return -1;
        if (cudaMemcpyAsync(impl_->d_panel, as_pod_ptr(h_panel_owner),
                            rows * w * sizeof(PodComplex),
                            cudaMemcpyHostToDevice, impl_->stream) !=
                cudaSuccess ||
            cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
            return -6;
        }
    }

    if (ncclBroadcast(impl_->d_panel, impl_->d_panel, rows * w * 2,
                      HOB_NCCL_REAL, owner_rank, impl_->nccl_comm,
                      impl_->stream) != ncclSuccess) {
        return -6;
    }

    if (loc_cols > 0) {
        const CublasComplex one = make_cublas_cplx(EM_R(1.0), EM_R(0.0));
        const CublasComplex neg_one = make_cublas_cplx(EM_R(-1.0), EM_R(0.0));

        cublasStatus_t cst = HOB_CUBLAS_TRSM(
            impl_->cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
            CUBLAS_OP_N, CUBLAS_DIAG_UNIT, static_cast<int>(w),
            static_cast<int>(loc_cols), &one,
            reinterpret_cast<const CublasComplex*>(impl_->d_panel),
            static_cast<int>(rows),
            reinterpret_cast<CublasComplex*>(impl_->d_slab + g_col0),
            static_cast<int>(impl_->N));
        if (cst != CUBLAS_STATUS_SUCCESS) return -6;

        const std::size_t rem_rows = rows - w;
        if (rem_rows > 0) {
            cst = HOB_CUBLAS_GEMM(
                impl_->cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                static_cast<int>(rem_rows), static_cast<int>(loc_cols),
                static_cast<int>(w), &neg_one,
                reinterpret_cast<const CublasComplex*>(impl_->d_panel + w),
                static_cast<int>(rows),
                reinterpret_cast<const CublasComplex*>(impl_->d_slab + g_col0),
                static_cast<int>(impl_->N), &one,
                reinterpret_cast<CublasComplex*>(impl_->d_slab + g_col0 + w),
                static_cast<int>(impl_->N));
            if (cst != CUBLAS_STATUS_SUCCESS) return -6;
        }
    }

    return 0;
}

int DistOocSlabSolver::factor_panel(std::size_t col_offset,
                                    std::size_t slab_cols,
                                    std::size_t loc_cols,
                                    std::int64_t* h_ipiv_out) {
    if (!impl_ || !h_ipiv_out || col_offset + slab_cols > impl_->N) return -1;
    (void)loc_cols;
    const std::size_t M_k = impl_->N - col_offset;

    cusolverMpMatrixDescriptor_t descP = nullptr;
    if (cusolverMpCreateMatrixDesc(
            &descP, impl_->grid, HOB_CUDA_CTYPE,
            static_cast<std::int64_t>(M_k),
            static_cast<std::int64_t>(slab_cols),
            static_cast<std::int64_t>(impl_->nb),
            static_cast<std::int64_t>(impl_->nb), 0, 0,
            static_cast<std::int64_t>(impl_->N)) != CUSOLVER_STATUS_SUCCESS) {
        return -6;
    }

    std::size_t d_ws = 0, h_ws = 0;
    cusolverStatus_t st = cusolverMpGetrf_bufferSize(
        impl_->mp_handle, static_cast<std::int64_t>(M_k),
        static_cast<std::int64_t>(slab_cols), impl_->d_slab + col_offset, 1, 1,
        descP, impl_->d_ipiv, HOB_CUDA_CTYPE, &d_ws, &h_ws);
    if (st != CUSOLVER_STATUS_SUCCESS) {
        cusolverMpDestroyMatrixDesc(descP);
        return -6;
    }

    if (d_ws > impl_->d_ws_cap) {
        if (impl_->d_work) cudaFree(impl_->d_work);
        impl_->d_work = nullptr;
        impl_->d_ws_cap = 0;
        if (cudaMalloc(&impl_->d_work, d_ws) != cudaSuccess) {
            cusolverMpDestroyMatrixDesc(descP);
            return -2;
        }
        impl_->d_ws_cap = d_ws;
    }
    if (h_ws > impl_->h_ws_cap) {
        void* nw = std::realloc(impl_->h_work, h_ws);
        if (!nw) {
            cusolverMpDestroyMatrixDesc(descP);
            return -2;
        }
        impl_->h_work = nw;
        impl_->h_ws_cap = h_ws;
    }

    int h_info = 0;
    cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream);
    st = cusolverMpGetrf(
        impl_->mp_handle, static_cast<std::int64_t>(M_k),
        static_cast<std::int64_t>(slab_cols), impl_->d_slab + col_offset, 1, 1,
        descP, impl_->d_ipiv, HOB_CUDA_CTYPE, impl_->d_work, d_ws,
        impl_->h_work, h_ws, impl_->d_info);
    cudaStreamSynchronize(impl_->stream);
    cudaMemcpy(&h_info, impl_->d_info, sizeof(int), cudaMemcpyDeviceToHost);
    cusolverMpDestroyMatrixDesc(descP);

    const int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, impl_->comm);
    if (!all_ok) {
        std::fprintf(
            stderr,
            "[hob-ooc rank %d] Error: cusolverMpGetrf(M=%zu, B=%zu) failed "
            "(st=%d, info=%d)\n",
            impl_->rank, M_k, slab_cols, static_cast<int>(st), h_info);
        return -6;
    }

    // Gather 1D block-cyclic d_ipiv slices across process row 0 into h_ipiv_out
    const std::size_t my_loc_cols =
        calc_numroc(slab_cols, impl_->nb, impl_->rank, impl_->nranks);
    std::vector<std::int64_t> h_tmp(slab_cols, 0);

    int copy_ok = 1;
    if (my_loc_cols > 0) {
        std::vector<std::int64_t> h_loc(my_loc_cols);
        if (cudaMemcpy(h_loc.data(), impl_->d_ipiv,
                       my_loc_cols * sizeof(std::int64_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            copy_ok = 0;
        } else {
            for (std::size_t lc = 0; lc < my_loc_cols; ++lc) {
                const std::size_t lb = lc / impl_->nb;
                const std::size_t off = lc % impl_->nb;
                const std::size_t gc =
                    (lb * static_cast<std::size_t>(impl_->nranks) +
                     static_cast<std::size_t>(impl_->rank)) *
                        impl_->nb +
                    off;
                if (gc < slab_cols) {
                    h_tmp[gc] = h_loc[lc];
                }
            }
        }
    }

    int all_copy_ok = 0;
    MPI_Allreduce(&copy_ok, &all_copy_ok, 1, MPI_INT, MPI_MIN, impl_->comm);
    if (!all_copy_ok) return -6;

    const int mrc =
        MPI_Allreduce(h_tmp.data(), h_ipiv_out, static_cast<int>(slab_cols),
                      MPI_INT64_T, MPI_SUM, impl_->comm);
    return (mrc == MPI_SUCCESS) ? 0 : -6;
}

int DistOocSlabSolver::download_slab(Complex* h_slab_loc,
                                     std::size_t loc_cols) {
    if (!impl_ || !h_slab_loc) return -1;
    if (loc_cols == 0) return 0;
    if (cudaMemcpyAsync(as_pod_ptr(h_slab_loc), impl_->d_slab,
                        impl_->N * loc_cols * sizeof(PodComplex),
                        cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        return -6;
    }
    return 0;
}

int DistOocSlabSolver::bcast_vec(Complex* vec, std::size_t count,
                                 int root_rank) {
    if (!impl_ || !vec) return -1;
    if (count == 0) return 0;
    return (MPI_Bcast(as_pod_ptr(vec), static_cast<int>(2 * count),
                      HOB_MPI_REAL, root_rank, impl_->comm) == MPI_SUCCESS)
               ? 0
               : -6;
}

int DistOocSlabSolver::sync_rc(int local_rc) {
    if (!impl_) return local_rc;
    int global_rc = local_rc;
    if (MPI_Allreduce(&local_rc, &global_rc, 1, MPI_INT, MPI_MIN,
                      impl_->comm) != MPI_SUCCESS) {
        return -6;
    }
    return global_rc;
}

}  // namespace hob_em

#endif  // EM_ENABLE_MPI
