#ifdef EM_ENABLE_CUDA

#include "fd_em/fd_dist_solver.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#ifdef EM_ENABLE_MPI
#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#include <cusolverMp.h>
#include <mpi.h>
#include <nccl.h>
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace fd_em {

namespace {

inline cusolverStatus_t call_getrf_buf(cusolverDnHandle_t h, int m, int n,
                                       cuDoubleComplex* a, int lda, int* lwork) {
    return cusolverDnZgetrf_bufferSize(h, m, n, a, lda, lwork);
}
inline cusolverStatus_t call_getrf_buf(cusolverDnHandle_t h, int m, int n,
                                       cuFloatComplex* a, int lda, int* lwork) {
    return cusolverDnCgetrf_bufferSize(h, m, n, a, lda, lwork);
}

inline cusolverStatus_t call_getrf(cusolverDnHandle_t h, int m, int n,
                                   cuDoubleComplex* a, int lda,
                                   cuDoubleComplex* work, int* ipiv, int* info) {
    return cusolverDnZgetrf(h, m, n, a, lda, work, ipiv, info);
}
inline cusolverStatus_t call_getrf(cusolverDnHandle_t h, int m, int n,
                                   cuFloatComplex* a, int lda,
                                   cuFloatComplex* work, int* ipiv, int* info) {
    return cusolverDnCgetrf(h, m, n, a, lda, work, ipiv, info);
}

inline cusolverStatus_t call_getrs(cusolverDnHandle_t h, cublasOperation_t op,
                                   int n, int nrhs, const cuDoubleComplex* a,
                                   int lda, const int* ipiv,
                                   cuDoubleComplex* b, int ldb, int* info) {
    return cusolverDnZgetrs(h, op, n, nrhs, a, lda, ipiv, b, ldb, info);
}
inline cusolverStatus_t call_getrs(cusolverDnHandle_t h, cublasOperation_t op,
                                   int n, int nrhs, const cuFloatComplex* a,
                                   int lda, const int* ipiv,
                                   cuFloatComplex* b, int ldb, int* info) {
    return cusolverDnCgetrs(h, op, n, nrhs, a, lda, ipiv, b, ldb, info);
}

}  // namespace

// ======================== Single-GPU cuSOLVER Dn ========================

struct CudaLinearSolver::Impl {
    std::size_t N = 0;
    cudaStream_t stream = nullptr;
    cusolverDnHandle_t handle = nullptr;
    CudaComplex* d_Z = nullptr;
    CudaComplex* d_B = nullptr;
    CudaComplex* d_work = nullptr;
    int* d_ipiv = nullptr;
    int* d_info = nullptr;
    int lwork = 0;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_work) cudaFree(d_work);
        if (d_info) cudaFree(d_info);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_B) cudaFree(d_B);
        if (d_Z) cudaFree(d_Z);
        if (handle) cusolverDnDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
    }
};

CudaLinearSolver::CudaLinearSolver(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

CudaLinearSolver::~CudaLinearSolver() = default;
CudaLinearSolver::CudaLinearSolver(CudaLinearSolver&&) noexcept = default;
CudaLinearSolver& CudaLinearSolver::operator=(CudaLinearSolver&&) noexcept = default;

std::unique_ptr<CudaLinearSolver> CudaLinearSolver::create(std::size_t N,
                                                           bool verbose) {
    if (N == 0 || N > static_cast<std::size_t>(INT_MAX)) return nullptr;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return nullptr;
    }

    const std::size_t z_bytes = N * N * sizeof(CudaComplex);
    const std::size_t b_bytes = N * sizeof(CudaComplex);
    const std::size_t ipiv_bytes = N * sizeof(int);

    std::size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
        if (z_bytes + b_bytes + ipiv_bytes >=
            static_cast<std::size_t>(0.90 * static_cast<double>(free_vram))) {
            return nullptr;
        }
    }

    auto ctx = std::make_unique<Impl>();
    ctx->N = N;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess ||
        cusolverDnCreate(&ctx->handle) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetStream(ctx->handle, ctx->stream) != CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }

    if (cudaMalloc(&ctx->d_Z, z_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_B, b_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_ipiv, ipiv_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_info, sizeof(int)) != cudaSuccess) {
        return nullptr;
    }

    const int n = static_cast<int>(N);
    if (call_getrf_buf(ctx->handle, n, n, ctx->d_Z, n, &ctx->lwork) !=
        CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }
    const std::size_t ws_elems =
        (ctx->lwork > 0) ? static_cast<std::size_t>(ctx->lwork) : 1u;
    const std::size_t ws_bytes = ws_elems * sizeof(CudaComplex);
    if (cudaMalloc(&ctx->d_work, ws_bytes) != cudaSuccess) {
        return nullptr;
    }

    if (verbose) {
        std::size_t fv = 0, tv = 0;
        cudaMemGetInfo(&fv, &tv);
        std::printf(
            "[em-fd-cuda] cusolverDn N=%zu (Z=%.1f MiB, work=%.1f MiB), "
            "free_vram=%.1f/%.1f MiB\n",
            N, static_cast<double>(z_bytes) / (1024.0 * 1024.0),
            static_cast<double>(ws_bytes) / (1024.0 * 1024.0),
            static_cast<double>(fv) / (1024.0 * 1024.0),
            static_cast<double>(tv) / (1024.0 * 1024.0));
        std::fflush(stdout);
    }

    return std::unique_ptr<CudaLinearSolver>(new CudaLinearSolver(std::move(ctx)));
}

Complex* CudaLinearSolver::device_z() noexcept {
    return impl_ ? reinterpret_cast<Complex*>(impl_->d_Z) : nullptr;
}

bool CudaLinearSolver::solve_device(const Complex* h_V_all, Complex* h_I_out) {
    if (!impl_ || !h_V_all || !h_I_out) return false;
    Impl* ctx = impl_.get();
    const int n = static_cast<int>(ctx->N);
    const std::size_t vec_bytes = ctx->N * sizeof(CudaComplex);

    if (cudaMemcpyAsync(ctx->d_B, h_V_all, vec_bytes, cudaMemcpyHostToDevice,
                        ctx->stream) != cudaSuccess) {
        return false;
    }

    int h_info = 0;
    if (cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream) != cudaSuccess) {
        return false;
    }
    cusolverStatus_t st = call_getrf(ctx->handle, n, n, ctx->d_Z, n,
                                     ctx->d_work, ctx->d_ipiv, ctx->d_info);
    if (st != CUSOLVER_STATUS_SUCCESS ||
        cudaMemcpyAsync(&h_info, ctx->d_info, sizeof(int),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess || h_info != 0) {
        std::fprintf(stderr,
                     "[em-fd-cuda] Error: cusolverDn getrf failed (st=%d, info=%d)\n",
                     static_cast<int>(st), h_info);
        return false;
    }

    h_info = 0;
    if (cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream) != cudaSuccess) {
        return false;
    }
    st = call_getrs(ctx->handle, CUBLAS_OP_N, n, 1, ctx->d_Z, n,
                    ctx->d_ipiv, ctx->d_B, n, ctx->d_info);
    if (st != CUSOLVER_STATUS_SUCCESS ||
        cudaMemcpyAsync(&h_info, ctx->d_info, sizeof(int),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(h_I_out, ctx->d_B, vec_bytes, cudaMemcpyDeviceToHost,
                        ctx->stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess || h_info != 0) {
        std::fprintf(stderr,
                     "[em-fd-cuda] Error: cusolverDn getrs failed (st=%d, info=%d)\n",
                     static_cast<int>(st), h_info);
        return false;
    }

    return true;
}

bool CudaLinearSolver::solve_host(const Complex* h_Z_col_major,
                                  const Complex* h_V_all,
                                  Complex* h_I_out) {
    if (!impl_ || !h_Z_col_major || !h_V_all || !h_I_out) return false;
    const std::size_t z_bytes = impl_->N * impl_->N * sizeof(CudaComplex);
    if (cudaMemcpyAsync(impl_->d_Z, h_Z_col_major, z_bytes,
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
        return false;
    }
    return solve_device(h_V_all, h_I_out);
}

// ======================== Multi-GPU MPI + NCCL + cuSOLVERMp ========================

#ifdef EM_ENABLE_MPI

namespace {

#if EM_USE_FLOAT
inline MPI_Datatype fd_mpi_real_type() noexcept { return MPI_FLOAT; }
constexpr cudaDataType kFdCudaCType = CUDA_C_32F;
#else
inline MPI_Datatype fd_mpi_real_type() noexcept { return MPI_DOUBLE; }
constexpr cudaDataType kFdCudaCType = CUDA_C_64F;
#endif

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

}  // namespace

struct DistributedCudaSolver::Impl {
    DistLayout lay{};
    MPI_Comm comm = MPI_COMM_NULL;
    int device_id = 0;
    cudaStream_t stream = nullptr;
    ncclComm_t nccl_comm = nullptr;
    cusolverMpHandle_t mp_handle = nullptr;
    cusolverMpGrid_t grid = nullptr;
    cusolverMpMatrixDescriptor_t descA = nullptr;
    cusolverMpMatrixDescriptor_t descB = nullptr;

    CplxPod* d_Z = nullptr;
    CplxPod* d_B = nullptr;
    int64_t* d_ipiv = nullptr;
    int* d_info = nullptr;

    void* d_work = nullptr;
    std::size_t d_ws_bytes = 0;
    std::vector<uint8_t> h_work;
    std::size_t h_ws_bytes = 0;

    std::size_t d_ws_getrf = 0;
    std::size_t h_ws_getrf = 0;
    std::size_t d_ws_getrs = 0;
    std::size_t h_ws_getrs = 0;

    std::vector<std::size_t> row_glob;
    std::vector<Complex> h_b_loc;
    std::vector<Complex> h_vec_tmp;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (d_work) cudaFree(d_work);
        if (d_info) cudaFree(d_info);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_B) cudaFree(d_B);
        if (d_Z) cudaFree(d_Z);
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

DistributedCudaSolver::DistributedCudaSolver(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

DistributedCudaSolver::~DistributedCudaSolver() = default;
DistributedCudaSolver::DistributedCudaSolver(DistributedCudaSolver&&) noexcept = default;
DistributedCudaSolver& DistributedCudaSolver::operator=(DistributedCudaSolver&&) noexcept = default;

void DistributedCudaSolver::get_rank_size(int& rank, int& nranks) {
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

DistLayout DistributedCudaSolver::choose_layout(std::size_t N, int rank,
                                                int nranks) {
    DistLayout layout{};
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

std::unique_ptr<DistributedCudaSolver> DistributedCudaSolver::create(
    const DistLayout& layout, bool verbose) {
    if (layout.N == 0) return nullptr;

    auto ctx = std::make_unique<Impl>();
    ctx->lay = layout;

    if (MPI_Comm_dup(MPI_COMM_WORLD, &ctx->comm) != MPI_SUCCESS) {
        return nullptr;
    }

    MPI_Comm local_comm = MPI_COMM_NULL;
    int local_rank = 0;
    MPI_Comm_split_type(ctx->comm, MPI_COMM_TYPE_SHARED, ctx->lay.rank,
                        MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "[fd rank %d] Error: no CUDA device available\n",
                     ctx->lay.rank);
        return nullptr;
    }
    ctx->device_id = local_rank % dev_count;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess ||
        cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        return nullptr;
    }

    ncclUniqueId nid{};
    if (ctx->lay.rank == 0) {
        if (ncclGetUniqueId(&nid) != ncclSuccess) {
            return nullptr;
        }
    }
    MPI_Bcast(&nid, static_cast<int>(sizeof(nid)), MPI_BYTE, 0, ctx->comm);
    const ncclResult_t nrc =
        ncclCommInitRank(&ctx->nccl_comm, ctx->lay.nranks, nid, ctx->lay.rank);
    if (nrc != ncclSuccess) {
        std::fprintf(stderr, "[fd rank %d] Error: ncclCommInitRank failed (%s)\n",
                     ctx->lay.rank, ncclGetErrorString(nrc));
        return nullptr;
    }

    if (cusolverMpCreate(&ctx->mp_handle, ctx->device_id, ctx->stream) !=
            CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateDeviceGrid(ctx->mp_handle, &ctx->grid, ctx->nccl_comm,
                                   ctx->lay.nprow, ctx->lay.npcol,
                                   CUSOLVERMP_GRID_MAPPING_COL_MAJOR) !=
            CUSOLVER_STATUS_SUCCESS) {
        std::fprintf(stderr, "[fd rank %d] Error: cusolverMp init failed\n",
                     ctx->lay.rank);
        return nullptr;
    }

    const int64_t mp_m = cusolverMpNUMROC(
        static_cast<int64_t>(ctx->lay.N), static_cast<int64_t>(ctx->lay.mb),
        static_cast<uint32_t>(ctx->lay.myrow), 0,
        static_cast<uint32_t>(ctx->lay.nprow));
    const int64_t mp_n = cusolverMpNUMROC(
        static_cast<int64_t>(ctx->lay.N), static_cast<int64_t>(ctx->lay.nb),
        static_cast<uint32_t>(ctx->lay.mycol), 0,
        static_cast<uint32_t>(ctx->lay.npcol));
    if (static_cast<std::size_t>(mp_m) != ctx->lay.loc_m ||
        static_cast<std::size_t>(mp_n) != ctx->lay.loc_n) {
        std::fprintf(stderr, "[fd rank %d] Error: NUMROC mismatch\n",
                     ctx->lay.rank);
        return nullptr;
    }

    if (cusolverMpCreateMatrixDesc(
            &ctx->descA, ctx->grid, kFdCudaCType,
            static_cast<int64_t>(ctx->lay.N), static_cast<int64_t>(ctx->lay.N),
            static_cast<int64_t>(ctx->lay.mb), static_cast<int64_t>(ctx->lay.nb),
            0, 0, static_cast<int64_t>(ctx->lay.lld)) != CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateMatrixDesc(
            &ctx->descB, ctx->grid, kFdCudaCType,
            static_cast<int64_t>(ctx->lay.N), 1,
            static_cast<int64_t>(ctx->lay.mb), static_cast<int64_t>(ctx->lay.nb),
            0, 0, static_cast<int64_t>(ctx->lay.lld)) != CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }

    const std::size_t lm = ctx->lay.loc_m;
    const std::size_t loc_elems = ctx->lay.lld * ctx->lay.loc_n;
    const std::size_t z_bytes =
        (loc_elems > 0 ? loc_elems : 1u) * sizeof(CplxPod);
    const std::size_t b_elems = (lm > 0) ? lm : 1u;
    std::size_t ipiv_elems = lm + ctx->lay.mb;
    if (ipiv_elems < 1u) ipiv_elems = 1u;

    ctx->row_glob.resize(b_elems, 0);
    ctx->h_b_loc.resize(b_elems, Complex{EM_R(0.0), EM_R(0.0)});
    ctx->h_vec_tmp.resize(ctx->lay.N, Complex{EM_R(0.0), EM_R(0.0)});
    for (std::size_t lr = 0; lr < lm; ++lr) {
        const std::size_t lblk = lr / ctx->lay.mb;
        const std::size_t off = lr % ctx->lay.mb;
        const std::size_t gblk =
            lblk * static_cast<std::size_t>(ctx->lay.nprow) +
            static_cast<std::size_t>(ctx->lay.myrow);
        ctx->row_glob[lr] = gblk * ctx->lay.mb + off;
    }

    if (cudaMalloc(&ctx->d_Z, z_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_B, b_elems * sizeof(CplxPod)) != cudaSuccess ||
        cudaMalloc(&ctx->d_ipiv, ipiv_elems * sizeof(int64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_info, sizeof(int)) != cudaSuccess) {
        std::fprintf(stderr,
                     "[fd rank %d] Error: cudaMalloc(d_Z=%.1f MiB) failed\n",
                     ctx->lay.rank,
                     static_cast<double>(z_bytes) / (1024.0 * 1024.0));
        return nullptr;
    }

    const cusolverStatus_t st1 = cusolverMpGetrf_bufferSize(
        ctx->mp_handle, static_cast<int64_t>(ctx->lay.N),
        static_cast<int64_t>(ctx->lay.N), ctx->d_Z, 1, 1, ctx->descA,
        ctx->d_ipiv, kFdCudaCType, &ctx->d_ws_getrf, &ctx->h_ws_getrf);
    const cusolverStatus_t st2 = cusolverMpGetrs_bufferSize(
        ctx->mp_handle, CUBLAS_OP_N, static_cast<int64_t>(ctx->lay.N), 1,
        ctx->d_Z, 1, 1, ctx->descA, ctx->d_ipiv, ctx->d_B, 1, 1, ctx->descB,
        kFdCudaCType, &ctx->d_ws_getrs, &ctx->h_ws_getrs);
    if (st1 != CUSOLVER_STATUS_SUCCESS || st2 != CUSOLVER_STATUS_SUCCESS) {
        std::fprintf(stderr,
                     "[fd rank %d] Error: cusolverMp bufferSize failed (%d, %d)\n",
                     ctx->lay.rank, static_cast<int>(st1), static_cast<int>(st2));
        return nullptr;
    }

    ctx->d_ws_bytes =
        (ctx->d_ws_getrf > ctx->d_ws_getrs) ? ctx->d_ws_getrf : ctx->d_ws_getrs;
    ctx->h_ws_bytes =
        (ctx->h_ws_getrf > ctx->h_ws_getrs) ? ctx->h_ws_getrf : ctx->h_ws_getrs;
    if (ctx->d_ws_bytes > 0 &&
        cudaMalloc(&ctx->d_work, ctx->d_ws_bytes) != cudaSuccess) {
        std::fprintf(stderr,
                     "[fd rank %d] Error: cudaMalloc(work=%.1f MiB) failed\n",
                     ctx->lay.rank,
                     static_cast<double>(ctx->d_ws_bytes) / (1024.0 * 1024.0));
        return nullptr;
    }
    if (ctx->h_ws_bytes > 0) {
        ctx->h_work.resize(ctx->h_ws_bytes);
    }

    if (verbose && ctx->lay.rank == 0) {
        std::size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        std::printf(
            "[em-fd-mpi] grid=%dx%d (nranks=%d), block=%zu, local_tile=%zux%zu "
            "(Z=%.1f MiB, work=%.1f MiB), free_vram=%.1f/%.1f MiB\n",
            ctx->lay.nprow, ctx->lay.npcol, ctx->lay.nranks, ctx->lay.nb,
            ctx->lay.loc_m, ctx->lay.loc_n,
            static_cast<double>(z_bytes) / (1024.0 * 1024.0),
            static_cast<double>(ctx->d_ws_bytes) / (1024.0 * 1024.0),
            static_cast<double>(free_vram) / (1024.0 * 1024.0),
            static_cast<double>(total_vram) / (1024.0 * 1024.0));
        std::fflush(stdout);
    }

    return std::unique_ptr<DistributedCudaSolver>(
        new DistributedCudaSolver(std::move(ctx)));
}

Complex* DistributedCudaSolver::device_z() noexcept {
    return impl_ ? reinterpret_cast<Complex*>(impl_->d_Z) : nullptr;
}

bool DistributedCudaSolver::solve_device(const Complex* h_V_all,
                                         Complex* h_I_out) {
    if (!impl_ || !h_V_all || !h_I_out) return false;
    Impl* ctx = impl_.get();
    const std::size_t lm = ctx->lay.loc_m;
    const std::size_t N = ctx->lay.N;
    void* h_work_ptr = ctx->h_work.empty() ? nullptr : ctx->h_work.data();

    if (ctx->lay.mycol == 0 && lm > 0) {
        for (std::size_t lr = 0; lr < lm; ++lr) {
            ctx->h_b_loc[lr] = h_V_all[ctx->row_glob[lr]];
        }
        if (cudaMemcpyAsync(ctx->d_B, ctx->h_b_loc.data(), lm * sizeof(CplxPod),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return false;
        }
    }

    int h_info = 0;
    cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream);
    cusolverStatus_t st = cusolverMpGetrf(
        ctx->mp_handle, static_cast<int64_t>(N), static_cast<int64_t>(N),
        ctx->d_Z, 1, 1, ctx->descA, ctx->d_ipiv, kFdCudaCType, ctx->d_work,
        ctx->d_ws_getrf, h_work_ptr, ctx->h_ws_getrf, ctx->d_info);
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(&h_info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, ctx->comm);
    if (!all_ok) {
        std::fprintf(stderr,
                     "[fd rank %d] Error: cusolverMpGetrf failed (st=%d, info=%d)\n",
                     ctx->lay.rank, static_cast<int>(st), h_info);
        return false;
    }

    h_info = 0;
    cudaMemsetAsync(ctx->d_info, 0, sizeof(int), ctx->stream);
    st = cusolverMpGetrs(
        ctx->mp_handle, CUBLAS_OP_N, static_cast<int64_t>(N), 1, ctx->d_Z, 1, 1,
        ctx->descA, ctx->d_ipiv, ctx->d_B, 1, 1, ctx->descB, kFdCudaCType,
        ctx->d_work, ctx->d_ws_getrs, h_work_ptr, ctx->h_ws_getrs, ctx->d_info);
    cudaStreamSynchronize(ctx->stream);
    cudaMemcpy(&h_info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, ctx->comm);
    if (!all_ok) {
        std::fprintf(stderr,
                     "[fd rank %d] Error: cusolverMpGetrs failed (st=%d, info=%d)\n",
                     ctx->lay.rank, static_cast<int>(st), h_info);
        return false;
    }

    std::fill(ctx->h_vec_tmp.begin(), ctx->h_vec_tmp.end(),
              Complex{EM_R(0.0), EM_R(0.0)});
    if (ctx->lay.mycol == 0 && lm > 0) {
        if (cudaMemcpy(ctx->h_b_loc.data(), ctx->d_B, lm * sizeof(CplxPod),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        for (std::size_t lr = 0; lr < lm; ++lr) {
            ctx->h_vec_tmp[ctx->row_glob[lr]] = ctx->h_b_loc[lr];
        }
    }
    if (MPI_Allreduce(ctx->h_vec_tmp.data(), h_I_out,
                      static_cast<int>(2 * N), fd_mpi_real_type(), MPI_SUM,
                      ctx->comm) != MPI_SUCCESS) {
        return false;
    }

    return true;
}

bool DistributedCudaSolver::solve_host(const Complex* h_Z_loc,
                                       const Complex* h_V_all,
                                       Complex* h_I_out) {
    if (!impl_ || !h_Z_loc || !h_V_all || !h_I_out) return false;
    const std::size_t loc_elems = impl_->lay.lld * impl_->lay.loc_n;
    if (loc_elems > 0) {
        if (cudaMemcpyAsync(impl_->d_Z, h_Z_loc, loc_elems * sizeof(CplxPod),
                            cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
            return false;
        }
    }
    return solve_device(h_V_all, h_I_out);
}

bool DistributedCudaSolver::allreduce_min_int(int local_val, int& global_min) {
    return MPI_Allreduce(&local_val, &global_min, 1, MPI_INT, MPI_MIN,
                         MPI_COMM_WORLD) == MPI_SUCCESS;
}

bool DistributedCudaSolver::barrier() {
    return MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS;
}

#endif  // EM_ENABLE_MPI

}  // namespace fd_em

#endif  // EM_ENABLE_CUDA
