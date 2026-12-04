#include "mod_em/dist_solver.hpp"

#ifdef EM_ENABLE_MPI

#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverMp.h>
#include <mpi.h>
#include <nccl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mod_em {

namespace {

#if LINALG_USE_FLOAT
inline MPI_Datatype mpi_real_type() noexcept { return MPI_FLOAT; }
constexpr ncclDataType_t kNcclReal = ncclFloat32;
constexpr cudaDataType kCudaDtype = CUDA_R_32F;
#else
inline MPI_Datatype mpi_real_type() noexcept { return MPI_DOUBLE; }
constexpr ncclDataType_t kNcclReal = ncclFloat64;
constexpr cudaDataType kCudaDtype = CUDA_R_64F;
#endif

inline cublasStatus_t call_cublas_gemv(cublasHandle_t h, cublasOperation_t trans,
                                       int m, int n,
                                       const double* alpha, const double* A, int lda,
                                       const double* x, int incx,
                                       const double* beta, double* y, int incy) {
    return cublasDgemv(h, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

inline cublasStatus_t call_cublas_gemv(cublasHandle_t h, cublasOperation_t trans,
                                       int m, int n,
                                       const float* alpha, const float* A, int lda,
                                       const float* x, int incx,
                                       const float* beta, float* y, int incy) {
    return cublasSgemv(h, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

inline cublasStatus_t call_cublas_trsm(cublasHandle_t h,
                                       cublasSideMode_t side, cublasFillMode_t uplo,
                                       cublasOperation_t trans, cublasDiagType_t diag,
                                       int m, int n, const double* alpha,
                                       const double* A, int lda, double* B, int ldb) {
    return cublasDtrsm(h, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

inline cublasStatus_t call_cublas_trsm(cublasHandle_t h,
                                       cublasSideMode_t side, cublasFillMode_t uplo,
                                       cublasOperation_t trans, cublasDiagType_t diag,
                                       int m, int n, const float* alpha,
                                       const float* A, int lda, float* B, int ldb) {
    return cublasStrsm(h, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

inline cublasStatus_t call_cublas_gemm(cublasHandle_t h,
                                       cublasOperation_t transa, cublasOperation_t transb,
                                       int m, int n, int k, const double* alpha,
                                       const double* A, int lda,
                                       const double* B, int ldb,
                                       const double* beta, double* C, int ldc) {
    return cublasDgemm(h, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

inline cublasStatus_t call_cublas_gemm(cublasHandle_t h,
                                       cublasOperation_t transa, cublasOperation_t transb,
                                       int m, int n, int k, const float* alpha,
                                       const float* A, int lda,
                                       const float* B, int ldb,
                                       const float* beta, float* C, int ldc) {
    return cublasSgemm(h, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

std::size_t calc_numroc(std::size_t n, std::size_t nb, int iproc, int nprocs) noexcept {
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

__global__ void kernel_mod_ooc_laswp(Real* A,
                                            std::size_t N,
                                            std::size_t loc_cols,
                                            std::size_t col_offset,
                                            std::size_t n_pivs,
                                            const std::int64_t* ipiv) {
    const std::size_t col =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (col >= loc_cols) return;
    Real* col_ptr = A + col * N;
    for (std::size_t c = 0; c < n_pivs; ++c) {
        const std::size_t r1 = col_offset + c;
        const std::size_t r2 = col_offset + static_cast<std::size_t>(ipiv[c] - 1);
        if (r1 != r2) {
            const Real tmp = col_ptr[r1];
            col_ptr[r1] = col_ptr[r2];
            col_ptr[r2] = tmp;
        }
    }
}

}  // namespace

// ============================================================================
// MPI / Device Utility Helpers
// ============================================================================

namespace dist {

bool is_mpi_initialized() noexcept {
    int inited = 0;
    MPI_Initialized(&inited);
    return inited != 0;
}

void get_rank_size(int& rank, int& nranks) noexcept {
    if (!is_mpi_initialized()) {
        rank = 0;
        nranks = 1;
        return;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
}

DistLayout choose_layout(std::size_t n, int rank, int nranks) noexcept {
    DistLayout lay;
    lay.rank = rank;
    lay.nranks = (nranks > 0) ? nranks : 1;
    lay.n = n;

    // Pick process grid (nprow x npcol) as square as possible (col-major mapping)
    int pr = static_cast<int>(std::floor(std::sqrt(static_cast<double>(lay.nranks))));
    if (pr < 1) pr = 1;
    while (pr > 1 && (lay.nranks % pr) != 0) {
        --pr;
    }
    const int pc = lay.nranks / pr;
    lay.nprow = pr;
    lay.npcol = pc;
    // CUSOLVERMP_GRID_MAPPING_COL_MAJOR: myrow = rank % nprow, mycol = rank / nprow
    lay.myrow = rank % pr;
    lay.mycol = rank / pr;

    std::size_t nb = 512;
    if (n < 512) {
        nb = 16;
    } else if (n < 4096) {
        nb = 128;
    } else if (n < 16384) {
        nb = 256;
    }
    lay.mb = nb;
    lay.nb = nb;

    lay.loc_m = calc_numroc(n, nb, lay.myrow, pr);
    lay.loc_n = calc_numroc(n, nb, lay.mycol, pc);
    lay.lld = (lay.loc_m > 0) ? lay.loc_m : 1;
    return lay;
}

std::size_t ooc_numroc(std::size_t n, std::size_t nb, int rank, int nranks) noexcept {
    return calc_numroc(n, nb, rank, nranks);
}

bool select_device() noexcept {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return false;
    }
    int local_rank = 0;
    if (is_mpi_initialized()) {
        int world_rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
        MPI_Comm local_comm = MPI_COMM_NULL;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank,
                            MPI_INFO_NULL, &local_comm);
        MPI_Comm_rank(local_comm, &local_rank);
        MPI_Comm_free(&local_comm);
    }
    return cudaSetDevice(local_rank % dev_count) == cudaSuccess;
}

bool barrier() noexcept {
    if (!is_mpi_initialized()) return true;
    return MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS;
}

bool allreduce_sum(Real* buf, std::size_t count) noexcept {
    if (!buf || count == 0) return true;
    return MPI_Allreduce(MPI_IN_PLACE, buf, static_cast<int>(count),
                         mpi_real_type(), MPI_SUM, MPI_COMM_WORLD) == MPI_SUCCESS;
}

bool allreduce_sum_double(double* buf, std::size_t count) noexcept {
    if (!buf || count == 0) return true;
    return MPI_Allreduce(MPI_IN_PLACE, buf, static_cast<int>(count),
                         MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD) == MPI_SUCCESS;
}

bool allreduce_min_int(int local_val, int& global_min) noexcept {
    return MPI_Allreduce(&local_val, &global_min, 1, MPI_INT, MPI_MIN,
                         MPI_COMM_WORLD) == MPI_SUCCESS;
}

bool allreduce_max_int(int local_val, int& global_max) noexcept {
    return MPI_Allreduce(&local_val, &global_max, 1, MPI_INT, MPI_MAX,
                         MPI_COMM_WORLD) == MPI_SUCCESS;
}

}  // namespace dist

// ============================================================================
// DistInCoreSolver (2D Block-Cyclic cuSOLVERMp + Distributed Matvec)
// ============================================================================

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
    cublasHandle_t cublas = nullptr;

    bool used_cholesky = false;

    Real* d_Z = nullptr;
    Real* d_B = nullptr;
    std::int64_t* d_ipiv = nullptr;
    int* d_info = nullptr;

    void* d_work_solve = nullptr;
    std::size_t d_ws_solve = 0;
    std::vector<std::uint8_t> h_work_solve;

    bool alpha_on_gpu = false;
    bool beta_on_gpu = false;
    Real* d_alpha = nullptr;
    Real* d_beta = nullptr;
    std::vector<Real> h_alpha;
    std::vector<Real> h_beta;

    Real* d_x_loc = nullptr;
    Real* d_y_loc = nullptr;
    mutable std::vector<Real> h_x_loc;
    mutable std::vector<Real> h_y_loc;
    mutable std::vector<Real> h_b_loc;
    mutable std::vector<Real> h_vec_tmp;

    std::vector<std::size_t> row_glob;
    std::vector<std::size_t> col_glob;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);

        if (d_y_loc) cudaFree(d_y_loc);
        if (d_x_loc) cudaFree(d_x_loc);
        if (d_beta) cudaFree(d_beta);
        if (d_alpha) cudaFree(d_alpha);
        if (d_work_solve) cudaFree(d_work_solve);
        if (d_info) cudaFree(d_info);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_B) cudaFree(d_B);
        if (d_Z) cudaFree(d_Z);

        if (cublas) cublasDestroy(cublas);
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

    void matvec_impl(bool on_gpu,
                     const Real* d_M,
                     const std::vector<Real>& h_M,
                     const Real* x_global,
                     Real* y_global) const {
        const std::size_t lm = lay.loc_m;
        const std::size_t ln = lay.loc_n;
        const std::size_t N = lay.n;

        for (std::size_t lc = 0; lc < ln; ++lc) {
            h_x_loc[lc] = x_global[col_glob[lc]];
        }

        if (lm > 0 && ln > 0) {
            if (on_gpu) {
                if (cudaMemcpyAsync(d_x_loc, h_x_loc.data(), ln * sizeof(Real),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    throw std::runtime_error("DistInCoreSolver: H2D x_loc failed");
                }
                const Real one = Real{1};
                const Real zero = Real{0};
                if (call_cublas_gemv(cublas, CUBLAS_OP_N,
                                     static_cast<int>(lm), static_cast<int>(ln),
                                     &one, d_M, static_cast<int>(lay.lld),
                                     d_x_loc, 1, &zero, d_y_loc, 1) != CUBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("DistInCoreSolver: cuBLAS gemv failed");
                }
                if (cudaMemcpyAsync(h_y_loc.data(), d_y_loc, lm * sizeof(Real),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    throw std::runtime_error("DistInCoreSolver: D2H y_loc failed");
                }
            } else {
                const std::size_t lld = lay.lld;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (std::size_t lr = 0; lr < lm; ++lr) {
                    Real sum = Real{0};
                    for (std::size_t lc = 0; lc < ln; ++lc) {
                        sum += h_M[lc * lld + lr] * h_x_loc[lc];
                    }
                    h_y_loc[lr] = sum;
                }
            }
        } else {
            for (std::size_t lr = 0; lr < lm; ++lr) h_y_loc[lr] = Real{0};
        }

        std::fill(h_vec_tmp.begin(), h_vec_tmp.end(), Real{0});
        for (std::size_t lr = 0; lr < lm; ++lr) {
            h_vec_tmp[row_glob[lr]] = h_y_loc[lr];
        }
        if (MPI_Allreduce(h_vec_tmp.data(), y_global, static_cast<int>(N),
                          mpi_real_type(), MPI_SUM, comm) != MPI_SUCCESS) {
            throw std::runtime_error("DistInCoreSolver: MPI_Allreduce matvec failed");
        }
    }
};

DistInCoreSolver::DistInCoreSolver(const DistLayout& layout)
    : impl_(std::make_unique<Impl>()) {
    if (layout.n == 0) {
        throw std::invalid_argument("DistInCoreSolver requires n > 0");
    }
    impl_->lay = layout;

    if (MPI_Comm_dup(MPI_COMM_WORLD, &impl_->comm) != MPI_SUCCESS) {
        throw std::runtime_error("DistInCoreSolver: MPI_Comm_dup failed");
    }

    MPI_Comm local_comm = MPI_COMM_NULL;
    int local_rank = 0;
    MPI_Comm_split_type(impl_->comm, MPI_COMM_TYPE_SHARED, impl_->lay.rank,
                        MPI_INFO_NULL, &local_comm);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        throw std::runtime_error("DistInCoreSolver: no CUDA device available");
    }
    impl_->device_id = local_rank % dev_count;
    if (cudaSetDevice(impl_->device_id) != cudaSuccess) {
        throw std::runtime_error("DistInCoreSolver: cudaSetDevice failed");
    }
    if (cudaStreamCreate(&impl_->stream) != cudaSuccess) {
        throw std::runtime_error("DistInCoreSolver: cudaStreamCreate failed");
    }

    ncclUniqueId nid{};
    if (impl_->lay.rank == 0) {
        if (ncclGetUniqueId(&nid) != ncclSuccess) {
            throw std::runtime_error("DistInCoreSolver: ncclGetUniqueId failed");
        }
    }
    MPI_Bcast(&nid, static_cast<int>(sizeof(nid)), MPI_BYTE, 0, impl_->comm);
    const ncclResult_t nrc =
        ncclCommInitRank(&impl_->nccl_comm, impl_->lay.nranks, nid, impl_->lay.rank);
    if (nrc != ncclSuccess) {
        throw std::runtime_error(std::string("DistInCoreSolver: ncclCommInitRank failed: ") +
                                 ncclGetErrorString(nrc));
    }

    if (cusolverMpCreate(&impl_->mp_handle, impl_->device_id, impl_->stream) !=
        CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error("DistInCoreSolver: cusolverMpCreate failed");
    }
    if (cusolverMpCreateDeviceGrid(impl_->mp_handle, &impl_->grid, impl_->nccl_comm,
                                   impl_->lay.nprow, impl_->lay.npcol,
                                   CUSOLVERMP_GRID_MAPPING_COL_MAJOR) !=
        CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error("DistInCoreSolver: cusolverMpCreateDeviceGrid failed");
    }

    const std::int64_t mp_m = cusolverMpNUMROC(
        static_cast<std::int64_t>(impl_->lay.n), static_cast<std::int64_t>(impl_->lay.mb),
        static_cast<std::uint32_t>(impl_->lay.myrow), 0u,
        static_cast<std::uint32_t>(impl_->lay.nprow));
    const std::int64_t mp_n = cusolverMpNUMROC(
        static_cast<std::int64_t>(impl_->lay.n), static_cast<std::int64_t>(impl_->lay.nb),
        static_cast<std::uint32_t>(impl_->lay.mycol), 0u,
        static_cast<std::uint32_t>(impl_->lay.npcol));
    if (static_cast<std::size_t>(mp_m) != impl_->lay.loc_m ||
        static_cast<std::size_t>(mp_n) != impl_->lay.loc_n) {
        throw std::runtime_error("DistInCoreSolver: cuSOLVERMp NUMROC mismatch");
    }

    if (cusolverMpCreateMatrixDesc(
            &impl_->descA, impl_->grid, kCudaDtype,
            static_cast<std::int64_t>(impl_->lay.n), static_cast<std::int64_t>(impl_->lay.n),
            static_cast<std::int64_t>(impl_->lay.mb), static_cast<std::int64_t>(impl_->lay.nb),
            0, 0, static_cast<std::int64_t>(impl_->lay.lld)) != CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateMatrixDesc(
            &impl_->descB, impl_->grid, kCudaDtype,
            static_cast<std::int64_t>(impl_->lay.n), 1,
            static_cast<std::int64_t>(impl_->lay.mb), static_cast<std::int64_t>(impl_->lay.nb),
            0, 0, static_cast<std::int64_t>(impl_->lay.lld)) != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error("DistInCoreSolver: cusolverMpCreateMatrixDesc failed");
    }

    if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(impl_->cublas, impl_->stream) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("DistInCoreSolver: cublasCreate/SetStream failed");
    }

    const std::size_t lm = impl_->lay.loc_m;
    const std::size_t ln = impl_->lay.loc_n;
    impl_->row_glob.resize(std::max<std::size_t>(lm, 1));
    impl_->col_glob.resize(std::max<std::size_t>(ln, 1));
    impl_->h_x_loc.resize(std::max<std::size_t>(ln, 1));
    impl_->h_y_loc.resize(std::max<std::size_t>(lm, 1));
    impl_->h_b_loc.resize(std::max<std::size_t>(lm, 1));
    impl_->h_vec_tmp.resize(impl_->lay.n);

    for (std::size_t lr = 0; lr < lm; ++lr) {
        const std::size_t lblk = lr / impl_->lay.mb;
        const std::size_t off = lr % impl_->lay.mb;
        const std::size_t gblk =
            lblk * static_cast<std::size_t>(impl_->lay.nprow) +
            static_cast<std::size_t>(impl_->lay.myrow);
        impl_->row_glob[lr] = gblk * impl_->lay.mb + off;
    }
    for (std::size_t lc = 0; lc < ln; ++lc) {
        const std::size_t lblk = lc / impl_->lay.nb;
        const std::size_t off = lc % impl_->lay.nb;
        const std::size_t gblk =
            lblk * static_cast<std::size_t>(impl_->lay.npcol) +
            static_cast<std::size_t>(impl_->lay.mycol);
        impl_->col_glob[lc] = gblk * impl_->lay.nb + off;
    }

    const std::size_t b_elems = std::max<std::size_t>(lm, 1);
    const std::size_t x_elems = std::max<std::size_t>(ln, 1);
    if (cudaMalloc(&impl_->d_B, b_elems * sizeof(Real)) != cudaSuccess ||
        cudaMalloc(&impl_->d_x_loc, x_elems * sizeof(Real)) != cudaSuccess ||
        cudaMalloc(&impl_->d_y_loc, b_elems * sizeof(Real)) != cudaSuccess ||
        cudaMalloc(&impl_->d_info, sizeof(int)) != cudaSuccess) {
        throw std::runtime_error("DistInCoreSolver: cudaMalloc staging buffers failed");
    }
}

DistInCoreSolver::~DistInCoreSolver() = default;

void DistInCoreSolver::factorize_z(const Real* h_z_loc) {
    if (!h_z_loc) {
        throw std::invalid_argument("DistInCoreSolver::factorize_z null buffer");
    }
    const std::size_t loc_elems = impl_->lay.lld * impl_->lay.loc_n;
    const std::size_t z_bytes = std::max<std::size_t>(loc_elems, 1) * sizeof(Real);

    if (impl_->d_Z) {
        cudaFree(impl_->d_Z);
        impl_->d_Z = nullptr;
    }
    if (cudaMalloc(&impl_->d_Z, z_bytes) != cudaSuccess) {
        throw std::runtime_error("DistInCoreSolver: cudaMalloc d_Z failed");
    }
    if (loc_elems > 0) {
        if (cudaMemcpyAsync(impl_->d_Z, h_z_loc, loc_elems * sizeof(Real),
                            cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
            throw std::runtime_error("DistInCoreSolver: H2D Z_loc failed");
        }
    }

    // 1. Try distributed SPD Cholesky (cusolverMpPotrf)
    std::size_t d_ws = 0, h_ws = 0;
    cusolverStatus_t st = cusolverMpPotrf_bufferSize(
        impl_->mp_handle, CUBLAS_FILL_MODE_LOWER,
        static_cast<std::int64_t>(impl_->lay.n),
        impl_->d_Z, 1, 1, impl_->descA, kCudaDtype, &d_ws, &h_ws);
    if (st != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error("DistInCoreSolver: cusolverMpPotrf_bufferSize failed");
    }

    void* d_work = nullptr;
    std::vector<std::uint8_t> h_work(h_ws);
    if (d_ws > 0 && cudaMalloc(&d_work, d_ws) != cudaSuccess) {
        throw std::runtime_error("DistInCoreSolver: cudaMalloc potrf workspace failed");
    }

    int h_info = 0;
    cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream);
    st = cusolverMpPotrf(
        impl_->mp_handle, CUBLAS_FILL_MODE_LOWER,
        static_cast<std::int64_t>(impl_->lay.n),
        impl_->d_Z, 1, 1, impl_->descA, kCudaDtype,
        d_work, d_ws, h_ws > 0 ? h_work.data() : nullptr, h_ws,
        impl_->d_info);
    cudaStreamSynchronize(impl_->stream);
    cudaMemcpy(&h_info, impl_->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    // Immediately free factorization workspace so VRAM is available for marching/alpha/beta
    if (d_work) {
        cudaFree(d_work);
        d_work = nullptr;
    }
    h_work.clear();
    h_work.shrink_to_fit();

    int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, impl_->comm);

    if (all_ok) {
        impl_->used_cholesky = true;
        std::size_t h_ws_s = 0;
        st = cusolverMpPotrs_bufferSize(
            impl_->mp_handle, CUBLAS_FILL_MODE_LOWER,
            static_cast<std::int64_t>(impl_->lay.n), 1,
            impl_->d_Z, 1, 1, impl_->descA,
            impl_->d_B, 1, 1, impl_->descB,
            kCudaDtype, &impl_->d_ws_solve, &h_ws_s);
        if (st != CUSOLVER_STATUS_SUCCESS) {
            throw std::runtime_error("DistInCoreSolver: cusolverMpPotrs_bufferSize failed");
        }
        if (impl_->d_ws_solve > 0 &&
            cudaMalloc(&impl_->d_work_solve, impl_->d_ws_solve) != cudaSuccess) {
            throw std::runtime_error("DistInCoreSolver: cudaMalloc potrs workspace failed");
        }
        impl_->h_work_solve.resize(h_ws_s);
        return;
    }

    // 2. Fallback to distributed LU (cusolverMpGetrf / cusolverMpGetrs)
    impl_->used_cholesky = false;
    if (loc_elems > 0) {
        if (cudaMemcpyAsync(impl_->d_Z, h_z_loc, loc_elems * sizeof(Real),
                            cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
            throw std::runtime_error("DistInCoreSolver: H2D Z_loc LU retry failed");
        }
    }
    const std::size_t ipiv_elems = std::max<std::size_t>(
        1, std::max(impl_->lay.loc_m + impl_->lay.mb, impl_->lay.loc_n + impl_->lay.nb));
    if (cudaMalloc(&impl_->d_ipiv, ipiv_elems * sizeof(std::int64_t)) != cudaSuccess) {
        throw std::runtime_error("DistInCoreSolver: cudaMalloc d_ipiv failed");
    }

    d_ws = 0;
    h_ws = 0;
    st = cusolverMpGetrf_bufferSize(
        impl_->mp_handle,
        static_cast<std::int64_t>(impl_->lay.n), static_cast<std::int64_t>(impl_->lay.n),
        impl_->d_Z, 1, 1, impl_->descA, impl_->d_ipiv, kCudaDtype, &d_ws, &h_ws);
    if (st != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error("DistInCoreSolver: cusolverMpGetrf_bufferSize failed");
    }
    if (d_ws > 0 && cudaMalloc(&d_work, d_ws) != cudaSuccess) {
        throw std::runtime_error("DistInCoreSolver: cudaMalloc getrf workspace failed");
    }
    h_work.resize(h_ws);

    h_info = 0;
    cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream);
    st = cusolverMpGetrf(
        impl_->mp_handle,
        static_cast<std::int64_t>(impl_->lay.n), static_cast<std::int64_t>(impl_->lay.n),
        impl_->d_Z, 1, 1, impl_->descA, impl_->d_ipiv, kCudaDtype,
        d_work, d_ws, h_ws > 0 ? h_work.data() : nullptr, h_ws,
        impl_->d_info);
    cudaStreamSynchronize(impl_->stream);
    cudaMemcpy(&h_info, impl_->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    if (d_work) {
        cudaFree(d_work);
        d_work = nullptr;
    }
    h_work.clear();
    h_work.shrink_to_fit();

    local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, impl_->comm);
    if (!all_ok) {
        throw std::runtime_error("DistInCoreSolver: cusolverMpGetrf failed (info=" +
                                 std::to_string(h_info) + ")");
    }

    std::size_t h_ws_s = 0;
    st = cusolverMpGetrs_bufferSize(
        impl_->mp_handle, CUBLAS_OP_N,
        static_cast<std::int64_t>(impl_->lay.n), 1,
        impl_->d_Z, 1, 1, impl_->descA, impl_->d_ipiv,
        impl_->d_B, 1, 1, impl_->descB,
        kCudaDtype, &impl_->d_ws_solve, &h_ws_s);
    if (st != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error("DistInCoreSolver: cusolverMpGetrs_bufferSize failed");
    }
    if (impl_->d_ws_solve > 0 &&
        cudaMalloc(&impl_->d_work_solve, impl_->d_ws_solve) != cudaSuccess) {
        throw std::runtime_error("DistInCoreSolver: cudaMalloc getrs workspace failed");
    }
    impl_->h_work_solve.resize(h_ws_s);
}

void DistInCoreSolver::set_alpha_beta(const Real* h_alpha_loc,
                                      const Real* h_beta_loc,
                                      bool verbose) {
    if (!h_alpha_loc || !h_beta_loc) {
        throw std::invalid_argument("DistInCoreSolver::set_alpha_beta null buffer");
    }
    const std::size_t loc_elems = impl_->lay.lld * impl_->lay.loc_n;
    const std::size_t m_bytes = std::max<std::size_t>(loc_elems, 1) * sizeof(Real);
    const std::size_t headroom = static_cast<std::size_t>(512) * 1024 * 1024;

    std::size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);

    int can_alpha_gpu = (free_vram > m_bytes + headroom) ? 1 : 0;
    int all_alpha_gpu = 0;
    MPI_Allreduce(&can_alpha_gpu, &all_alpha_gpu, 1, MPI_INT, MPI_MIN, impl_->comm);

    if (all_alpha_gpu && cudaMalloc(&impl_->d_alpha, m_bytes) == cudaSuccess) {
        if (loc_elems > 0) {
            if (cudaMemcpy(impl_->d_alpha, h_alpha_loc, loc_elems * sizeof(Real),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                throw std::runtime_error("DistInCoreSolver: H2D alpha_loc failed");
            }
        }
        impl_->alpha_on_gpu = true;
    } else {
        if (impl_->d_alpha) {
            cudaFree(impl_->d_alpha);
            impl_->d_alpha = nullptr;
        }
        impl_->h_alpha.assign(h_alpha_loc, h_alpha_loc + loc_elems);
        impl_->alpha_on_gpu = false;
    }

    cudaMemGetInfo(&free_vram, &total_vram);
    int can_beta_gpu = (free_vram > m_bytes + headroom) ? 1 : 0;
    int all_beta_gpu = 0;
    MPI_Allreduce(&can_beta_gpu, &all_beta_gpu, 1, MPI_INT, MPI_MIN, impl_->comm);

    if (all_beta_gpu && cudaMalloc(&impl_->d_beta, m_bytes) == cudaSuccess) {
        if (loc_elems > 0) {
            if (cudaMemcpy(impl_->d_beta, h_beta_loc, loc_elems * sizeof(Real),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                throw std::runtime_error("DistInCoreSolver: H2D beta_loc failed");
            }
        }
        impl_->beta_on_gpu = true;
    } else {
        if (impl_->d_beta) {
            cudaFree(impl_->d_beta);
            impl_->d_beta = nullptr;
        }
        impl_->h_beta.assign(h_beta_loc, h_beta_loc + loc_elems);
        impl_->beta_on_gpu = false;
    }

    if (verbose && impl_->lay.rank == 0) {
        cudaMemGetInfo(&free_vram, &total_vram);
        std::printf("[em_mod_cpp-mpi] grid=%dx%d (nranks=%d), block=%zu, local_tile=%zux%zu "
                    "(%.1f MiB/mat), alpha=%s, beta=%s, free_vram=%.1f/%.1f MiB\n",
                    impl_->lay.nprow, impl_->lay.npcol, impl_->lay.nranks, impl_->lay.nb,
                    impl_->lay.loc_m, impl_->lay.loc_n,
                    static_cast<double>(m_bytes) / (1024.0 * 1024.0),
                    impl_->alpha_on_gpu ? "gpu" : "host",
                    impl_->beta_on_gpu ? "gpu" : "host",
                    static_cast<double>(free_vram) / (1024.0 * 1024.0),
                    static_cast<double>(total_vram) / (1024.0 * 1024.0));
        std::fflush(stdout);
    }
}

void DistInCoreSolver::matvec_alpha(const Real* x_global, Real* y_global) const {
    impl_->matvec_impl(impl_->alpha_on_gpu, impl_->d_alpha, impl_->h_alpha, x_global, y_global);
}

void DistInCoreSolver::matvec_beta(const Real* x_global, Real* y_global) const {
    impl_->matvec_impl(impl_->beta_on_gpu, impl_->d_beta, impl_->h_beta, x_global, y_global);
}

void DistInCoreSolver::solve_z(const Real* gamma_global, Real* u_global) const {
    const std::size_t lm = impl_->lay.loc_m;
    const std::size_t N = impl_->lay.n;

    if (impl_->lay.mycol == 0 && lm > 0) {
        for (std::size_t lr = 0; lr < lm; ++lr) {
            impl_->h_b_loc[lr] = gamma_global[impl_->row_glob[lr]];
        }
        if (cudaMemcpyAsync(impl_->d_B, impl_->h_b_loc.data(), lm * sizeof(Real),
                            cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
            throw std::runtime_error("DistInCoreSolver: H2D rhs failed");
        }
    }

    int h_info = 0;
    cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream);
    cusolverStatus_t st = CUSOLVER_STATUS_SUCCESS;
    void* h_ws_ptr = impl_->h_work_solve.empty() ? nullptr : impl_->h_work_solve.data();
    const std::size_t h_ws_sz = impl_->h_work_solve.size();
    if (impl_->used_cholesky) {
        st = cusolverMpPotrs(
            impl_->mp_handle, CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(N), 1,
            impl_->d_Z, 1, 1, impl_->descA,
            impl_->d_B, 1, 1, impl_->descB,
            kCudaDtype, impl_->d_work_solve, impl_->d_ws_solve,
            h_ws_ptr, h_ws_sz, impl_->d_info);
    } else {
        st = cusolverMpGetrs(
            impl_->mp_handle, CUBLAS_OP_N, static_cast<std::int64_t>(N), 1,
            impl_->d_Z, 1, 1, impl_->descA, impl_->d_ipiv,
            impl_->d_B, 1, 1, impl_->descB,
            kCudaDtype, impl_->d_work_solve, impl_->d_ws_solve,
            h_ws_ptr, h_ws_sz, impl_->d_info);
    }
    cudaStreamSynchronize(impl_->stream);
    cudaMemcpy(&h_info, impl_->d_info, sizeof(int), cudaMemcpyDeviceToHost);

    int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, impl_->comm);
    if (!all_ok) {
        throw std::runtime_error("DistInCoreSolver: cusolverMp solve failed (info=" +
                                 std::to_string(h_info) + ")");
    }

    std::fill(impl_->h_vec_tmp.begin(), impl_->h_vec_tmp.end(), Real{0});
    if (impl_->lay.mycol == 0 && lm > 0) {
        if (cudaMemcpy(impl_->h_b_loc.data(), impl_->d_B, lm * sizeof(Real),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("DistInCoreSolver: D2H sol failed");
        }
        for (std::size_t lr = 0; lr < lm; ++lr) {
            impl_->h_vec_tmp[impl_->row_glob[lr]] = impl_->h_b_loc[lr];
        }
    }
    if (MPI_Allreduce(impl_->h_vec_tmp.data(), u_global, static_cast<int>(N),
                      mpi_real_type(), MPI_SUM, impl_->comm) != MPI_SUCCESS) {
        throw std::runtime_error("DistInCoreSolver: MPI_Allreduce sol failed");
    }
}

bool DistInCoreSolver::used_cholesky() const noexcept {
    return impl_->used_cholesky;
}

std::string DistInCoreSolver::backend_name() const {
    return "cuda+mpi+cusolverMp";
}

// ============================================================================
// DistOocContext (1 x nranks GPU Out-of-Core Left-Looking Real Slab LU)
// ============================================================================

struct DistOocContext::Impl {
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

    Real* d_slab = nullptr;   // N x max(max_loc_cols, 1)
    Real* d_panel = nullptr;  // N x nb
    std::int64_t* d_ipiv = nullptr;  // N + nb
    int* d_info = nullptr;

    void* d_work = nullptr;
    std::size_t d_ws_cap = 0;
    std::vector<std::uint8_t> h_work;

    void release_factor_gpu() noexcept {
        if (stream) cudaStreamSynchronize(stream);
        if (d_work) {
            cudaFree(d_work);
            d_work = nullptr;
            d_ws_cap = 0;
        }
        if (d_info) {
            cudaFree(d_info);
            d_info = nullptr;
        }
        if (d_ipiv) {
            cudaFree(d_ipiv);
            d_ipiv = nullptr;
        }
        if (d_panel) {
            cudaFree(d_panel);
            d_panel = nullptr;
        }
        if (d_slab) {
            cudaFree(d_slab);
            d_slab = nullptr;
        }
        h_work.clear();
        h_work.shrink_to_fit();
        if (grid) {
            cusolverMpDestroyGrid(grid);
            grid = nullptr;
        }
        if (mp_handle) {
            cusolverMpDestroy(mp_handle);
            mp_handle = nullptr;
        }
        if (cublas_handle) {
            cublasDestroy(cublas_handle);
            cublas_handle = nullptr;
        }
        if (nccl_comm) {
            ncclCommDestroy(nccl_comm);
            nccl_comm = nullptr;
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    ~Impl() {
        release_factor_gpu();
        if (comm != MPI_COMM_NULL && comm != MPI_COMM_WORLD) {
            MPI_Comm_free(&comm);
        }
    }
};

DistOocContext::DistOocContext(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DistOocContext::~DistOocContext() = default;

std::unique_ptr<DistOocContext> DistOocContext::try_create(std::size_t n,
                                                           std::size_t max_slab_cols,
                                                           std::size_t nb,
                                                           bool verbose) {
    if (n == 0 || max_slab_cols == 0 || nb == 0) {
        return nullptr;
    }
    auto impl = std::make_unique<Impl>();
    impl->N = n;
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

    ncclUniqueId nid{};
    if (impl->rank == 0 && ncclGetUniqueId(&nid) != ncclSuccess) {
        return nullptr;
    }
    MPI_Bcast(&nid, static_cast<int>(sizeof(nid)), MPI_BYTE, 0, impl->comm);
    if (ncclCommInitRank(&impl->nccl_comm, impl->nranks, nid, impl->rank) != ncclSuccess) {
        return nullptr;
    }

    if (cublasCreate(&impl->cublas_handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(impl->cublas_handle, impl->stream) != CUBLAS_STATUS_SUCCESS ||
        cusolverMpCreate(&impl->mp_handle, impl->device_id, impl->stream) !=
            CUSOLVER_STATUS_SUCCESS ||
        cusolverMpCreateDeviceGrid(impl->mp_handle, &impl->grid, impl->nccl_comm,
                                   1, impl->nranks,
                                   CUSOLVERMP_GRID_MAPPING_COL_MAJOR) !=
            CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }

    const std::size_t slab_elems = n * std::max<std::size_t>(impl->max_loc_cols, 1);
    const std::size_t panel_elems = n * nb;
    const std::size_t ipiv_elems = n + nb;
    const std::size_t slab_bytes = slab_elems * sizeof(Real);
    const std::size_t panel_bytes = panel_elems * sizeof(Real);

    if (cudaMalloc(&impl->d_slab, slab_bytes) != cudaSuccess ||
        cudaMalloc(&impl->d_panel, panel_bytes) != cudaSuccess ||
        cudaMalloc(&impl->d_ipiv, ipiv_elems * sizeof(std::int64_t)) != cudaSuccess ||
        cudaMalloc(&impl->d_info, sizeof(int)) != cudaSuccess) {
        std::fprintf(stderr,
                     "[em_mod_cpp-ooc rank %d] Error: cudaMalloc failed "
                     "(slab=%.1f MiB, panel=%.1f MiB)\n",
                     impl->rank,
                     static_cast<double>(slab_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(panel_bytes) / (1024.0 * 1024.0));
        return nullptr;
    }

    cusolverMpMatrixDescriptor_t desc0 = nullptr;
    if (cusolverMpCreateMatrixDesc(
            &desc0, impl->grid, kCudaDtype,
            static_cast<std::int64_t>(n), static_cast<std::int64_t>(max_slab_cols),
            static_cast<std::int64_t>(nb), static_cast<std::int64_t>(nb),
            0, 0, static_cast<std::int64_t>(n)) != CUSOLVER_STATUS_SUCCESS) {
        return nullptr;
    }
    std::size_t d_ws = 0, h_ws = 0;
    const cusolverStatus_t st = cusolverMpGetrf_bufferSize(
        impl->mp_handle,
        static_cast<std::int64_t>(n), static_cast<std::int64_t>(max_slab_cols),
        impl->d_slab, 1, 1, desc0, impl->d_ipiv, kCudaDtype, &d_ws, &h_ws);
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
        impl->h_work.resize(h_ws);
    }

    if (verbose) {
        std::size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        const std::size_t used_vram = total_vram - free_vram;
        const double used_pct =
            (total_vram > 0) ? (100.0 * static_cast<double>(used_vram) / static_cast<double>(total_vram))
                             : 0.0;
        std::printf("[em_mod_cpp-ooc rank %d/%d] grid=1x%d, nb=%zu, slab_max=%zux%zu "
                    "(d_slab=%.1f MiB, d_panel=%.1f MiB, work=%.1f MiB), "
                    "vram_used=%.1f/%.1f MiB (%.1f%%)\n",
                    impl->rank, impl->nranks, impl->nranks, nb, n, impl->max_loc_cols,
                    static_cast<double>(slab_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(panel_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(impl->d_ws_cap) / (1024.0 * 1024.0),
                    static_cast<double>(used_vram) / (1024.0 * 1024.0),
                    static_cast<double>(total_vram) / (1024.0 * 1024.0), used_pct);
        std::fflush(stdout);
    }

    return std::unique_ptr<DistOocContext>(new DistOocContext(std::move(impl)));
}

Real* DistOocContext::device_slab() noexcept {
    return impl_ ? impl_->d_slab : nullptr;
}

bool DistOocContext::upload_slab(const Real* h_slab_loc, std::size_t loc_cols) noexcept {
    if (!impl_ || !h_slab_loc) return false;
    if (loc_cols == 0) return true;
    return (cudaMemcpyAsync(impl_->d_slab, h_slab_loc,
                            impl_->N * loc_cols * sizeof(Real),
                            cudaMemcpyHostToDevice, impl_->stream) == cudaSuccess) &&
           (cudaStreamSynchronize(impl_->stream) == cudaSuccess);
}

bool DistOocContext::apply_pivots(std::size_t loc_cols,
                                  std::size_t col_offset,
                                  std::size_t n_pivs,
                                  const std::int64_t* h_ipiv_1based) noexcept {
    if (!impl_ || !h_ipiv_1based) return false;
    if (loc_cols == 0 || n_pivs == 0) return true;
    if (cudaMemcpyAsync(impl_->d_ipiv, h_ipiv_1based, n_pivs * sizeof(std::int64_t),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
        return false;
    }
    const int threads = 256;
    const int blocks = static_cast<int>((loc_cols + static_cast<std::size_t>(threads) - 1) /
                                        static_cast<std::size_t>(threads));
    kernel_mod_ooc_laswp<<<blocks, threads, 0, impl_->stream>>>(
        impl_->d_slab, impl_->N, loc_cols, col_offset, n_pivs, impl_->d_ipiv);
    return cudaGetLastError() == cudaSuccess;
}

bool DistOocContext::update_panel(std::size_t loc_cols,
                                  std::size_t g_col0,
                                  std::size_t w,
                                  int owner_rank,
                                  const Real* h_panel_owner) noexcept {
    if (!impl_ || w == 0 || g_col0 + w > impl_->N) return false;
    const std::size_t rows = impl_->N - g_col0;

    if (impl_->rank == owner_rank) {
        if (!h_panel_owner) return false;
        if (cudaMemcpyAsync(impl_->d_panel, h_panel_owner, rows * w * sizeof(Real),
                            cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
            cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
            return false;
        }
    }

    if (ncclBroadcast(impl_->d_panel, impl_->d_panel, rows * w, kNcclReal,
                      owner_rank, impl_->nccl_comm, impl_->stream) != ncclSuccess) {
        return false;
    }

    if (loc_cols > 0) {
        const Real one = Real{1};
        const Real neg_one = Real{-1};

        cublasStatus_t cst = call_cublas_trsm(
            impl_->cublas_handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
            CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
            static_cast<int>(w), static_cast<int>(loc_cols), &one,
            impl_->d_panel, static_cast<int>(rows),
            impl_->d_slab + g_col0, static_cast<int>(impl_->N));
        if (cst != CUBLAS_STATUS_SUCCESS) return false;

        const std::size_t rem_rows = rows - w;
        if (rem_rows > 0) {
            cst = call_cublas_gemm(
                impl_->cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                static_cast<int>(rem_rows), static_cast<int>(loc_cols), static_cast<int>(w),
                &neg_one,
                impl_->d_panel + w, static_cast<int>(rows),
                impl_->d_slab + g_col0, static_cast<int>(impl_->N),
                &one,
                impl_->d_slab + g_col0 + w, static_cast<int>(impl_->N));
            if (cst != CUBLAS_STATUS_SUCCESS) return false;
        }
    }

    return true;
}

bool DistOocContext::factor_panel(std::size_t col_offset,
                                  std::size_t slab_cols,
                                  std::size_t loc_cols,
                                  std::int64_t* h_ipiv_out) noexcept {
    if (!impl_ || !h_ipiv_out || col_offset + slab_cols > impl_->N) {
        return false;
    }
    (void)loc_cols;
    const std::size_t M_k = impl_->N - col_offset;

    cusolverMpMatrixDescriptor_t descP = nullptr;
    if (cusolverMpCreateMatrixDesc(
            &descP, impl_->grid, kCudaDtype,
            static_cast<std::int64_t>(M_k), static_cast<std::int64_t>(slab_cols),
            static_cast<std::int64_t>(impl_->nb), static_cast<std::int64_t>(impl_->nb),
            0, 0, static_cast<std::int64_t>(impl_->N)) != CUSOLVER_STATUS_SUCCESS) {
        return false;
    }

    std::size_t d_ws = 0, h_ws = 0;
    cusolverStatus_t st = cusolverMpGetrf_bufferSize(
        impl_->mp_handle,
        static_cast<std::int64_t>(M_k), static_cast<std::int64_t>(slab_cols),
        impl_->d_slab + col_offset, 1, 1, descP, impl_->d_ipiv, kCudaDtype,
        &d_ws, &h_ws);
    if (st != CUSOLVER_STATUS_SUCCESS) {
        cusolverMpDestroyMatrixDesc(descP);
        return false;
    }

    if (d_ws > impl_->d_ws_cap) {
        if (impl_->d_work) cudaFree(impl_->d_work);
        impl_->d_work = nullptr;
        impl_->d_ws_cap = 0;
        if (cudaMalloc(&impl_->d_work, d_ws) != cudaSuccess) {
            cusolverMpDestroyMatrixDesc(descP);
            return false;
        }
        impl_->d_ws_cap = d_ws;
    }
    if (h_ws > impl_->h_work.size()) {
        try {
            impl_->h_work.resize(h_ws);
        } catch (...) {
            cusolverMpDestroyMatrixDesc(descP);
            return false;
        }
    }

    int h_info = 0;
    cudaMemsetAsync(impl_->d_info, 0, sizeof(int), impl_->stream);
    st = cusolverMpGetrf(
        impl_->mp_handle,
        static_cast<std::int64_t>(M_k), static_cast<std::int64_t>(slab_cols),
        impl_->d_slab + col_offset, 1, 1, descP, impl_->d_ipiv, kCudaDtype,
        impl_->d_work, d_ws, h_ws > 0 ? impl_->h_work.data() : nullptr, h_ws,
        impl_->d_info);
    cudaStreamSynchronize(impl_->stream);
    cudaMemcpy(&h_info, impl_->d_info, sizeof(int), cudaMemcpyDeviceToHost);
    cusolverMpDestroyMatrixDesc(descP);

    int local_ok = (st == CUSOLVER_STATUS_SUCCESS && h_info == 0) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, impl_->comm);
    if (!all_ok) {
        std::fprintf(stderr,
                     "[em_mod_cpp-ooc rank %d] Error: cusolverMpGetrf(M=%zu, B=%zu) failed "
                     "(st=%d, info=%d)\n",
                     impl_->rank, M_k, slab_cols, static_cast<int>(st), h_info);
        return false;
    }

    // Gather 1D column-block-cyclic d_ipiv across process row 0
    const std::size_t my_loc_cols =
        calc_numroc(slab_cols, impl_->nb, impl_->rank, impl_->nranks);
    std::vector<std::int64_t> h_tmp;
    int copy_ok = 1;
    try {
        h_tmp.assign(slab_cols, 0);
        if (my_loc_cols > 0) {
            std::vector<std::int64_t> h_loc(my_loc_cols, 0);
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
    } catch (...) {
        copy_ok = 0;
    }

    int all_copy_ok = 0;
    MPI_Allreduce(&copy_ok, &all_copy_ok, 1, MPI_INT, MPI_MIN, impl_->comm);
    if (!all_copy_ok) {
        return false;
    }

    return MPI_Allreduce(h_tmp.data(), h_ipiv_out, static_cast<int>(slab_cols),
                         MPI_INT64_T, MPI_SUM, impl_->comm) == MPI_SUCCESS;
}

bool DistOocContext::download_slab(Real* h_slab_loc, std::size_t loc_cols) noexcept {
    if (!impl_ || !h_slab_loc) return false;
    if (loc_cols == 0) return true;
    return (cudaMemcpyAsync(h_slab_loc, impl_->d_slab,
                            impl_->N * loc_cols * sizeof(Real),
                            cudaMemcpyDeviceToHost, impl_->stream) == cudaSuccess) &&
           (cudaStreamSynchronize(impl_->stream) == cudaSuccess);
}

void DistOocContext::release_factor_gpu() noexcept {
    if (impl_) {
        impl_->release_factor_gpu();
    }
}

bool DistOocContext::bcast_vec(Real* vec, std::size_t count, int root_rank) const noexcept {
    if (!impl_ || !vec) return false;
    if (count == 0) return true;
    return MPI_Bcast(vec, static_cast<int>(count), mpi_real_type(), root_rank, impl_->comm) ==
           MPI_SUCCESS;
}

int DistOocContext::sync_rc(int local_rc) const noexcept {
    if (!impl_) return local_rc;
    int global_rc = local_rc;
    if (MPI_Allreduce(&local_rc, &global_rc, 1, MPI_INT, MPI_MIN, impl_->comm) != MPI_SUCCESS) {
        return -1;
    }
    return global_rc;
}

}  // namespace mod_em

#endif  // EM_ENABLE_MPI
