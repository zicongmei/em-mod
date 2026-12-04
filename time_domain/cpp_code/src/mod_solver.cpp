#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "mod_em/mod_solver.hpp"
#include "mod_em/assemble_cuda.hpp"
#include "mod_em/dist_solver.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#ifdef LINALG_HAVE_LAPACK
extern "C" {
void sgetrf_(const int* m, const int* n, float* a, const int* lda, int* ipiv, int* info);
void strsm_(const char* side, const char* uplo, const char* transa, const char* diag,
            const int* m, const int* n, const float* alpha, const float* a, const int* lda,
            float* b, const int* ldb);
void sgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const float* alpha, const float* a, const int* lda, const float* b, const int* ldb,
            const float* beta, float* c, const int* ldc);
void sgemv_(const char* trans, const int* m, const int* n, const float* alpha,
            const float* a, const int* lda, const float* x, const int* incx,
            const float* beta, float* y, const int* incy);

void dgetrf_(const int* m, const int* n, double* a, const int* lda, int* ipiv, int* info);
void dtrsm_(const char* side, const char* uplo, const char* transa, const char* diag,
            const int* m, const int* n, const double* alpha, const double* a, const int* lda,
            double* b, const int* ldb);
void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
            const double* beta, double* c, const int* ldc);
void dgemv_(const char* trans, const int* m, const int* n, const double* alpha,
            const double* a, const int* lda, const double* x, const int* incx,
            const double* beta, double* y, const int* incy);
}
#endif

namespace mod_em {

namespace {

inline double wall_sec() noexcept {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

#ifdef LINALG_HAVE_LAPACK
inline void call_getrf(int m, int n, float* a, int lda, int* ipiv, int& info) {
    sgetrf_(&m, &n, a, &lda, ipiv, &info);
}
inline void call_getrf(int m, int n, double* a, int lda, int* ipiv, int& info) {
    dgetrf_(&m, &n, a, &lda, ipiv, &info);
}

inline void call_trsm(char side, char uplo, char transa, char diag,
                      int m, int n, float alpha, const float* a, int lda,
                      float* b, int ldb) {
    strsm_(&side, &uplo, &transa, &diag, &m, &n, &alpha, a, &lda, b, &ldb);
}
inline void call_trsm(char side, char uplo, char transa, char diag,
                      int m, int n, double alpha, const double* a, int lda,
                      double* b, int ldb) {
    dtrsm_(&side, &uplo, &transa, &diag, &m, &n, &alpha, a, &lda, b, &ldb);
}

inline void call_gemm(char transa, char transb, int m, int n, int k,
                      float alpha, const float* a, int lda,
                      const float* b, int ldb, float beta, float* c, int ldc) {
    sgemm_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}
inline void call_gemm(char transa, char transb, int m, int n, int k,
                      double alpha, const double* a, int lda,
                      const double* b, int ldb, double beta, double* c, int ldc) {
    dgemm_(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

inline void call_gemv(char trans, int m, int n, float alpha,
                      const float* a, int lda, const float* x, int incx,
                      float beta, float* y, int incy) {
    sgemv_(&trans, &m, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy);
}
inline void call_gemv(char trans, int m, int n, double alpha,
                      const double* a, int lda, const double* x, int incx,
                      double beta, double* y, int incy) {
    dgemv_(&trans, &m, &n, &alpha, a, &lda, x, &incx, &beta, y, &incy);
}
#endif

// ============================================================================
// Out-of-Core Left-Looking Real Slab LU Primitives & POSIX Slab I/O
// ============================================================================

void cpu_real_laswp(Real* a, std::size_t lda, std::size_t ncols,
                    std::size_t col_offset, std::size_t n_pivs,
                    const std::int64_t* ipiv_1based) {
    if (ncols == 0 || n_pivs == 0) return;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (ncols > 16)
#endif
    for (std::size_t j = 0; j < ncols; ++j) {
        Real* col = a + j * lda;
        for (std::size_t c = 0; c < n_pivs; ++c) {
            const std::size_t r1 = col_offset + c;
            const std::size_t r2 = col_offset + static_cast<std::size_t>(ipiv_1based[c] - 1);
            if (r1 != r2) {
                std::swap(col[r1], col[r2]);
            }
        }
    }
}

void cpu_real_trsm_llnu(std::size_t m, std::size_t n,
                        const Real* L, std::size_t ldL,
                        Real* B, std::size_t ldB) {
    if (m == 0 || n == 0) return;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n > 8)
#endif
    for (std::size_t j = 0; j < n; ++j) {
        Real* bj = B + j * ldB;
        for (std::size_t k = 0; k < m; ++k) {
            const Real bkj = bj[k];
            const Real* lk = L + k * ldL;
            for (std::size_t i = k + 1; i < m; ++i) {
                bj[i] -= lk[i] * bkj;
            }
        }
    }
}

void cpu_real_gemm_nn_sub(std::size_t m, std::size_t n, std::size_t k,
                          const Real* A, std::size_t ldA,
                          const Real* B, std::size_t ldB,
                          Real* C, std::size_t ldC) {
    if (m == 0 || n == 0 || k == 0) return;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n > 4)
#endif
    for (std::size_t j = 0; j < n; ++j) {
        Real* cj = C + j * ldC;
        const Real* bj = B + j * ldB;
        for (std::size_t p = 0; p < k; ++p) {
            const Real bpj = bj[p];
            const Real* ap = A + p * ldA;
            for (std::size_t i = 0; i < m; ++i) {
                cj[i] -= ap[i] * bpj;
            }
        }
    }
}

int cpu_real_getrf_rect(std::size_t m, std::size_t n, Real* A, std::size_t lda,
                        std::int64_t* ipiv_1based) {
    if (m < n) return -1;
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        Real maxv = std::abs(A[k * lda + k]);
        for (std::size_t i = k + 1; i < m; ++i) {
            const Real v = std::abs(A[k * lda + i]);
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (!(maxv > Real{0})) {
            return -1;
        }
        ipiv_1based[k] = static_cast<std::int64_t>(p + 1);
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(A[j * lda + k], A[j * lda + p]);
            }
        }
        const Real inv_diag = Real{1} / A[k * lda + k];
        Real* col_k = A + k * lda;
        for (std::size_t i = k + 1; i < m; ++i) {
            col_k[i] *= inv_diag;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n - k > 32)
#endif
        for (std::size_t j = k + 1; j < n; ++j) {
            const Real akj = A[j * lda + k];
            Real* col_j = A + j * lda;
            for (std::size_t i = k + 1; i < m; ++i) {
                col_j[i] -= col_k[i] * akj;
            }
        }
    }
    return 0;
}

void local_ooc_update_panel(const std::string& backend, std::size_t N,
                            Real* h_slab, std::size_t slab_cols,
                            std::size_t g_col0, std::size_t w,
                            const Real* h_panel) {
    if (slab_cols == 0 || w == 0) return;
    const std::size_t rows = N - g_col0;
    const std::size_t rem_rows = rows - w;
#ifdef LINALG_HAVE_LAPACK
    if (backend != "cpu") {
        call_trsm('L', 'L', 'N', 'U',
                  static_cast<int>(w), static_cast<int>(slab_cols),
                  Real{1}, h_panel, static_cast<int>(rows),
                  h_slab + g_col0, static_cast<int>(N));
        if (rem_rows > 0) {
            call_gemm('N', 'N',
                      static_cast<int>(rem_rows), static_cast<int>(slab_cols),
                      static_cast<int>(w),
                      Real{-1}, h_panel + w, static_cast<int>(rows),
                      h_slab + g_col0, static_cast<int>(N),
                      Real{1}, h_slab + g_col0 + w, static_cast<int>(N));
        }
        return;
    }
#else
    (void)backend;
#endif
    cpu_real_trsm_llnu(w, slab_cols, h_panel, rows, h_slab + g_col0, N);
    if (rem_rows > 0) {
        cpu_real_gemm_nn_sub(rem_rows, slab_cols, w,
                             h_panel + w, rows,
                             h_slab + g_col0, N,
                             h_slab + g_col0 + w, N);
    }
}

int local_ooc_factor_panel(const std::string& backend, std::size_t N,
                           Real* h_slab, std::size_t col_offset,
                           std::size_t slab_cols, std::int64_t* ipiv_out,
                           std::string& used_name) {
    const std::size_t M_k = N - col_offset;
#ifdef LINALG_HAVE_LAPACK
    if (backend != "cpu") {
        std::vector<int> ipiv_i(slab_cols, 0);
        int info = 0;
        call_getrf(static_cast<int>(M_k), static_cast<int>(slab_cols),
                   h_slab + col_offset, static_cast<int>(N), ipiv_i.data(), info);
        if (info == 0) {
            for (std::size_t c = 0; c < slab_cols; ++c) {
                ipiv_out[c] = static_cast<std::int64_t>(ipiv_i[c]);
            }
        }
        used_name = "lapack+ooc";
        return (info == 0) ? 0 : -1;
    }
#else
    (void)backend;
#endif
    used_name = "cpu+ooc";
    return cpu_real_getrf_rect(M_k, slab_cols, h_slab + col_offset, N, ipiv_out);
}

void local_ooc_gemv_add(const std::string& backend, std::size_t N, std::size_t w,
                        const Real* panel, const Real* x_sub, Real* y) {
    if (w == 0) return;
#ifdef LINALG_HAVE_LAPACK
    if (backend != "cpu") {
        call_gemv('N', static_cast<int>(N), static_cast<int>(w),
                  Real{1}, panel, static_cast<int>(N), x_sub, 1,
                  Real{1}, y, 1);
        return;
    }
#else
    (void)backend;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N > 256)
#endif
    for (std::size_t r = 0; r < N; ++r) {
        Real sum = Real{0};
        for (std::size_t c = 0; c < w; ++c) {
            sum += panel[c * N + r] * x_sub[c];
        }
        y[r] += sum;
    }
}

bool ooc_mkdir_p(const std::string& path) {
    if (path.empty()) return false;
    std::string tmp = path;
    while (tmp.size() > 1 && tmp.back() == '/') {
        tmp.pop_back();
    }
    for (std::size_t i = 1; i < tmp.size(); ++i) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
            tmp[i] = '/';
        }
    }
    return (mkdir(tmp.c_str(), 0755) == 0 || errno == EEXIST);
}

std::string ooc_slab_path(const std::string& dir, const char* tag,
                          std::size_t slab_idx, int rank) {
    return dir + "/mod_" + tag + "_s" + std::to_string(slab_idx) + "_r" +
           std::to_string(rank) + ".bin";
}

bool ooc_write_all(std::FILE* fp, const void* buf, std::size_t nbytes) {
    const auto* p = static_cast<const unsigned char*>(buf);
    constexpr std::size_t kChunk = static_cast<std::size_t>(128) * 1024 * 1024;
    while (nbytes > 0) {
        const std::size_t n = (nbytes > kChunk) ? kChunk : nbytes;
        if (std::fwrite(p, 1, n, fp) != n) return false;
        p += n;
        nbytes -= n;
    }
    return true;
}

bool ooc_read_all(std::FILE* fp, void* buf, std::size_t nbytes) {
    auto* p = static_cast<unsigned char*>(buf);
    constexpr std::size_t kChunk = static_cast<std::size_t>(128) * 1024 * 1024;
    while (nbytes > 0) {
        const std::size_t n = (nbytes > kChunk) ? kChunk : nbytes;
        if (std::fread(p, 1, n, fp) != n) return false;
        p += n;
        nbytes -= n;
    }
    return true;
}

bool ooc_read_panel_compact(std::FILE* fp, std::size_t N, std::size_t loc_col0,
                            std::size_t w, std::size_t row0, Real* buf) {
    const off_t byte_off =
        static_cast<off_t>(loc_col0 * N) * static_cast<off_t>(sizeof(Real));
    if (fseeko(fp, byte_off, SEEK_SET) != 0) return false;
    if (!ooc_read_all(fp, buf, N * w * sizeof(Real))) return false;
    if (row0 > 0) {
        const std::size_t rows = N - row0;
        for (std::size_t c = 0; c < w; ++c) {
            std::memmove(buf + c * rows, buf + c * N + row0, rows * sizeof(Real));
        }
    }
    return true;
}

std::size_t ooc_local_cols(std::size_t slab_cols, std::size_t nb,
                           bool use_dist, int rank, int nranks) noexcept {
    if (!use_dist) return slab_cols;
#ifdef EM_ENABLE_MPI
    return dist::ooc_numroc(slab_cols, nb, rank, nranks);
#else
    (void)nb;
    (void)rank;
    (void)nranks;
    return slab_cols;
#endif
}

void ooc_choose_params(std::size_t N, const ModSolverOptions& opts,
                       bool use_dist, int nranks,
                       std::size_t& out_nb, std::size_t& out_slab_cols,
                       std::size_t& out_num_slabs) {
    const std::size_t np = (use_dist && nranks > 0) ? static_cast<std::size_t>(nranks) : 1;
    std::size_t nb = 512;
    if (N < 512) {
        nb = 16;
    } else if (N < 4096) {
        nb = 128;
    } else if (N < 16384) {
        nb = 256;
    }
    if (nb > N) nb = N;

    std::size_t slab_cols = 0;
    if (opts.ooc_slab_cols > 0) {
        slab_cols = std::min(opts.ooc_slab_cols, N);
        while (nb > 16 && nb > slab_cols) nb /= 2;
        if (nb > slab_cols) nb = slab_cols;
    } else {
        const double budget_gib = (opts.ooc_max_mem_gib > 0.0) ? opts.ooc_max_mem_gib : 6.0;
        const double budget_bytes = budget_gib * 1024.0 * 1024.0 * 1024.0;
        const double bytes_per_col = static_cast<double>(N) * static_cast<double>(sizeof(Real));
        std::size_t loc_target = static_cast<std::size_t>(std::floor(budget_bytes / bytes_per_col));
        if (loc_target < nb) loc_target = nb;
        const std::size_t step = nb * np;
        slab_cols = ((loc_target * np) / step) * step;
        if (slab_cols < step) slab_cols = step;
        if (slab_cols > N) slab_cols = N;
    }

    out_nb = nb;
    out_slab_cols = slab_cols;
    out_num_slabs = (N + slab_cols - 1) / slab_cols;
}

class ModOocState {
  public:
    ModOocState() = default;
    ~ModOocState() { cleanup_files(!keep_files_ || !succeeded_); }

    ModOocState(const ModOocState&) = delete;
    ModOocState& operator=(const ModOocState&) = delete;

    void mark_succeeded() noexcept { succeeded_ = true; }

    std::size_t num_slabs() const noexcept { return num_slabs_; }
    std::size_t slab_cols() const noexcept { return slab_cols_; }
    double time_ooc_io() const noexcept { return time_ooc_io_; }
    const std::string& backend_used() const noexcept { return backend_used_; }

    int sync_rc(int rc) const noexcept {
#ifdef EM_ENABLE_MPI
        if (use_dist_) {
            if (dist_ctx_) {
                return dist_ctx_->sync_rc(rc);
            }
            int g_min = rc;
            if (dist::allreduce_min_int(rc, g_min)) {
                return g_min;
            }
            return (rc < 0) ? rc : -1;
        }
#endif
        return rc;
    }

    void build_and_factor(const GalerkinInteractionEngine& engine,
                          const BasisSpace& space,
                          const ModSolverOptions& opts,
                          double coeff_a, double coeff_b,
                          bool use_dist, int mpi_rank, int mpi_size,
                          double& out_time_asm, double& out_time_fact) {
        active_ = true;
        succeeded_ = false;
        ooc_dir_ = opts.ooc_dir.empty() ? "/tmp/em_mod_ooc" : opts.ooc_dir;
        N_ = space.size();
        use_dist_ = use_dist;
        mpi_rank_ = mpi_rank;
        mpi_size_ = mpi_size;
        keep_files_ = opts.ooc_keep_files;
        backend_req_ = opts.linear_backend;
        backend_used_ = "none";
        time_ooc_io_ = 0.0;

        ooc_choose_params(N_, opts, use_dist_, mpi_size_, nb_, slab_cols_, num_slabs_);

        const std::size_t max_loc_cols =
            ooc_local_cols(slab_cols_, nb_, use_dist_, mpi_rank_, mpi_size_);
        const std::size_t slab_elems = N_ * std::max<std::size_t>(max_loc_cols, 1);

        slab_col0_.assign(num_slabs_, 0);
        slab_width_.assign(num_slabs_, 0);
        slab_loc_cols_.assign(num_slabs_, 0);
        ipiv_all_.resize(num_slabs_);
        for (std::size_t k = 0; k < num_slabs_; ++k) {
            const std::size_t c0 = k * slab_cols_;
            const std::size_t w = (c0 + slab_cols_ <= N_) ? slab_cols_ : (N_ - c0);
            slab_col0_[k] = c0;
            slab_width_[k] = w;
            slab_loc_cols_[k] = ooc_local_cols(w, nb_, use_dist_, mpi_rank_, mpi_size_);
            ipiv_all_[k].assign(w, 0);
        }

        h_panel_.assign(N_ * nb_, Real{0});
        std::vector<Real> h_alpha_slab(slab_elems, Real{0});
        std::vector<Real> h_beta_slab(slab_elems, Real{0});

        int rc = 0;
#ifdef EM_ENABLE_MPI
        if (use_dist_) {
            dist_ctx_ = DistOocContext::try_create(N_, slab_cols_, nb_, opts.verbose);
            if (!dist_ctx_) {
                rc = -1;
            }
            rc = sync_rc(rc);
            if (rc != 0) {
                throw std::runtime_error("ModOocState: DistOocContext creation failed");
            }
        }
#endif
        if (!ooc_mkdir_p(ooc_dir_)) {
            rc = -1;
        }
        rc = sync_rc(rc);
        if (rc != 0) {
            throw std::runtime_error("ModOocState: failed to create OOC directory '" + ooc_dir_ + "'");
        }

        if (opts.verbose && mpi_rank_ == 0) {
            const double mat_gib = static_cast<double>(N_) * static_cast<double>(N_) *
                                   static_cast<double>(sizeof(Real)) /
                                   (1024.0 * 1024.0 * 1024.0);
            const double slab_gib = static_cast<double>(N_) * static_cast<double>(max_loc_cols) *
                                    static_cast<double>(sizeof(Real)) /
                                    (1024.0 * 1024.0 * 1024.0);
            std::printf("[em_mod_cpp-ooc] out-of-core left-looking real slab LU: "
                        "N=%zu (Z=%.2f GiB, alpha+beta+LU=%.2f GiB), slabs=%zu, "
                        "slab_cols=%zu, nb=%zu, rank_slab=%.2f GiB, dir='%s'\n",
                        N_, mat_gib, 3.0 * mat_gib, num_slabs_, slab_cols_, nb_,
                        slab_gib, ooc_dir_.c_str());
            std::fflush(stdout);
        }

        double t_asm_tot = 0.0;
        double t_fact_tot = 0.0;

        CudaRwgAssembler* ooc_gpu_asm_ptr = nullptr;
#ifdef LINALG_HAVE_CUDA
        std::unique_ptr<CudaRwgAssembler> ooc_gpu_asm;
        if (space.mesh().num_triangles() > 0 && space.num_rwg() > 0 &&
            (opts.linear_backend == "auto" || opts.linear_backend == "cuda")) {
            ooc_gpu_asm = engine.create_cuda_rwg_assembler();
#ifdef EM_ENABLE_MPI
            if (use_dist_) {
                const int local_ok = ooc_gpu_asm ? 1 : 0;
                int all_ok = 0;
                if (!dist::allreduce_min_int(local_ok, all_ok) || !all_ok) {
                    ooc_gpu_asm.reset();
                }
            }
#endif
            ooc_gpu_asm_ptr = ooc_gpu_asm.get();
            if (ooc_gpu_asm_ptr && opts.verbose && mpi_rank_ == 0) {
                std::printf("[em_mod_cpp-ooc] GPU RWG matrix filling enabled across %zu slabs\n",
                            num_slabs_);
                std::fflush(stdout);
            }
        }
#endif

        const Real c_a_r = static_cast<Real>(coeff_a);
        const Real c_b_r = static_cast<Real>(coeff_b);
        const bool allow_gpu_asm = (ooc_gpu_asm_ptr != nullptr);

        for (std::size_t k = 0; k < num_slabs_ && rc == 0; ++k) {
            const std::size_t col_k = slab_col0_[k];
            const std::size_t B_k = slab_width_[k];
            const std::size_t loc_k = slab_loc_cols_[k];

            MatrixAssemblyTarget tgt;
            tgt.alpha = h_alpha_slab.data();
            tgt.beta = h_beta_slab.data();
            tgt.n = N_;
            tgt.distributed = use_dist_;
            tgt.ooc_mode = true;
            tgt.col0 = col_k;
            tgt.col1 = col_k + B_k;
            tgt.nb = nb_;
            tgt.npcol = use_dist_ ? static_cast<std::size_t>(mpi_size_) : 1;
            tgt.mycol = use_dist_ ? static_cast<std::size_t>(mpi_rank_) : 0;
            tgt.lld = N_;
            tgt.loc_n = loc_k;

            Real* d_slab_ext = nullptr;
#ifdef EM_ENABLE_MPI
            if (use_dist_ && ooc_gpu_asm_ptr != nullptr && dist_ctx_) {
                d_slab_ext = dist_ctx_->device_slab();
            }
#endif
            bool z_on_device = false;

#ifdef EM_ENABLE_MPI
            if (use_dist_) dist::barrier();
#endif
            const double ta0 = wall_sec();
            try {
                engine.assemble_static_target(
                    tgt, nullptr, coeff_a, coeff_b, allow_gpu_asm,
                    ooc_gpu_asm_ptr, d_slab_ext, d_slab_ext != nullptr, &z_on_device);
            } catch (...) {
                rc = -1;
            }
            rc = sync_rc(rc);
#ifdef EM_ENABLE_MPI
            if (use_dist_) dist::barrier();
#endif
            const double ta_slab = wall_sec() - ta0;
            t_asm_tot += ta_slab;
            if (rc != 0) break;

            const double tf0 = wall_sec();
            double tio_slab = 0.0;

            if (loc_k > 0) {
                const std::size_t slab_bytes = N_ * loc_k * sizeof(Real);
                const double io0 = wall_sec();
                {
                    const std::string path_a = ooc_slab_path(ooc_dir_, "alpha", k, mpi_rank_);
                    std::FILE* fa = std::fopen(path_a.c_str(), "wb");
                    if (!fa) {
                        rc = -1;
                    } else {
                        if (!ooc_write_all(fa, h_alpha_slab.data(), slab_bytes)) rc = -1;
                        if (std::fclose(fa) != 0) rc = -1;
                    }
                }
                if (rc == 0) {
                    const std::string path_b = ooc_slab_path(ooc_dir_, "beta", k, mpi_rank_);
                    std::FILE* fb = std::fopen(path_b.c_str(), "wb");
                    if (!fb) {
                        rc = -1;
                    } else {
                        if (!ooc_write_all(fb, h_beta_slab.data(), slab_bytes)) rc = -1;
                        if (std::fclose(fb) != 0) rc = -1;
                    }
                }
                const double dio = wall_sec() - io0;
                tio_slab += dio;
                time_ooc_io_ += dio;

                if (rc == 0 && !z_on_device) {
                    const std::size_t ne = N_ * loc_k;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for (std::size_t idx = 0; idx < ne; ++idx) {
                        h_alpha_slab[idx] = c_a_r * h_alpha_slab[idx] + c_b_r * h_beta_slab[idx];
                    }
                }
            }
            rc = sync_rc(rc);
            if (rc != 0) break;

#ifdef EM_ENABLE_MPI
            if (use_dist_) {
                int up_rc = 0;
                if (!z_on_device) {
                    if (!dist_ctx_->upload_slab(h_alpha_slab.data(), loc_k)) {
                        up_rc = -1;
                    }
                }
                rc = sync_rc(up_rc);
                if (rc != 0) break;
            }
#endif

            // Left-looking updates from previously factored LU slabs j = 0 .. k-1
            for (std::size_t j = 0; j < k && rc == 0; ++j) {
                const std::size_t col_j = slab_col0_[j];
                const std::size_t B_j = slab_width_[j];
                const std::size_t loc_j = slab_loc_cols_[j];

                if (!use_dist_) {
                    cpu_real_laswp(h_alpha_slab.data(), N_, loc_k, col_j, B_j,
                                   ipiv_all_[j].data());
                } else {
#ifdef EM_ENABLE_MPI
                    if (!dist_ctx_->apply_pivots(loc_k, col_j, B_j, ipiv_all_[j].data())) {
                        rc = -1;
                    }
                    rc = sync_rc(rc);
                    if (rc != 0) break;
#endif
                }

                std::FILE* fp_j = nullptr;
                if (loc_j > 0) {
                    const std::string path_lu = ooc_slab_path(ooc_dir_, "lu", j, mpi_rank_);
                    fp_j = std::fopen(path_lu.c_str(), "rb");
                    if (!fp_j) rc = -1;
                }
                rc = sync_rc(rc);
                if (rc != 0) {
                    if (fp_j) std::fclose(fp_j);
                    break;
                }

                const std::size_t n_sub = (B_j + nb_ - 1) / nb_;
                for (std::size_t t = 0; t < n_sub && rc == 0; ++t) {
                    const std::size_t g_col0 = col_j + t * nb_;
                    const std::size_t w =
                        (t * nb_ + nb_ <= B_j) ? nb_ : (B_j - t * nb_);
                    const int owner =
                        use_dist_ ? static_cast<int>(t % static_cast<std::size_t>(mpi_size_)) : 0;

                    if (mpi_rank_ == owner) {
                        const std::size_t loc_col0 =
                            (t / static_cast<std::size_t>(use_dist_ ? mpi_size_ : 1)) * nb_;
                        const double io0 = wall_sec();
                        if (!ooc_read_panel_compact(fp_j, N_, loc_col0, w, g_col0,
                                                    h_panel_.data())) {
                            rc = -1;
                        }
                        const double dio = wall_sec() - io0;
                        tio_slab += dio;
                        time_ooc_io_ += dio;
                    }
                    rc = sync_rc(rc);
                    if (rc != 0) break;

                    if (!use_dist_) {
                        local_ooc_update_panel(backend_req_, N_, h_alpha_slab.data(),
                                               loc_k, g_col0, w, h_panel_.data());
                    } else {
#ifdef EM_ENABLE_MPI
                        if (!dist_ctx_->update_panel(
                                loc_k, g_col0, w, owner,
                                (mpi_rank_ == owner) ? h_panel_.data() : nullptr)) {
                            rc = -1;
                        }
                        rc = sync_rc(rc);
#endif
                    }
                }
                if (fp_j) std::fclose(fp_j);
            }
            if (rc != 0) break;

            // Rectangular LU factorization of active slab panel (N - col_k) x B_k
            if (!use_dist_) {
                rc = local_ooc_factor_panel(backend_req_, N_, h_alpha_slab.data(),
                                            col_k, B_k, ipiv_all_[k].data(),
                                            backend_used_);
            } else {
#ifdef EM_ENABLE_MPI
                if (!dist_ctx_->factor_panel(col_k, B_k, loc_k, ipiv_all_[k].data())) {
                    rc = -1;
                }
                backend_used_ = "cuda+mpi+cusolverMp+ooc";
#endif
            }
            rc = sync_rc(rc);
            if (rc != 0) break;

            const std::size_t M_k = N_ - col_k;
            for (std::size_t c = 0; c < B_k; ++c) {
                if (ipiv_all_[k][c] < 1 || static_cast<std::size_t>(ipiv_all_[k][c]) > M_k) {
                    std::fprintf(stderr,
                                 "[em_mod_cpp-ooc rank %d] Error: invalid pivot "
                                 "ipiv[%zu]=%lld (M_k=%zu)\n",
                                 mpi_rank_, c, static_cast<long long>(ipiv_all_[k][c]), M_k);
                    rc = -1;
                    break;
                }
            }
            rc = sync_rc(rc);
            if (rc != 0) break;

#ifdef EM_ENABLE_MPI
            if (use_dist_) {
                if (!dist_ctx_->download_slab(h_alpha_slab.data(), loc_k)) {
                    rc = -1;
                }
                rc = sync_rc(rc);
                if (rc != 0) break;
            }
#endif

            if (loc_k > 0) {
                const double io0 = wall_sec();
                const std::string path_lu = ooc_slab_path(ooc_dir_, "lu", k, mpi_rank_);
                std::FILE* fw = std::fopen(path_lu.c_str(), "wb");
                if (!fw) {
                    rc = -1;
                } else {
                    if (!ooc_write_all(fw, h_alpha_slab.data(), N_ * loc_k * sizeof(Real))) {
                        rc = -1;
                    }
                    if (std::fclose(fw) != 0) rc = -1;
                }
                const double dio = wall_sec() - io0;
                tio_slab += dio;
                time_ooc_io_ += dio;
            }
            rc = sync_rc(rc);
#ifdef EM_ENABLE_MPI
            if (use_dist_) dist::barrier();
#endif
            const double tf_slab = wall_sec() - tf0;
            t_fact_tot += tf_slab;

            if (opts.verbose && mpi_rank_ == 0 && rc == 0) {
                std::printf("[em_mod_cpp-ooc] slab %zu/%zu (cols [%zu,%zu)): "
                            "asm=%.2fs, fact+upd+io=%.2fs (io=%.2fs)\n",
                            k + 1, num_slabs_, col_k, col_k + B_k,
                            ta_slab, tf_slab, tio_slab);
                std::fflush(stdout);
            }
        }

#ifdef LINALG_HAVE_CUDA
        ooc_gpu_asm.reset();
#endif

        if (rc != 0) {
            throw std::runtime_error("ModOocState: out-of-core assembly/factorization failed");
        }

#ifdef EM_ENABLE_MPI
        // Release GPU factorization buffers so CUDA marching gets full VRAM
        if (use_dist_ && dist_ctx_) {
            dist_ctx_->release_factor_gpu();
        }
#endif

        out_time_asm = t_asm_tot;
        out_time_fact = t_fact_tot;
    }

    void matvec(const char* tag, const std::vector<Real>& x_global,
                std::vector<Real>& y_out) {
        y_out.assign(N_, Real{0});
        int rc = 0;

        for (std::size_t k = 0; k < num_slabs_ && rc == 0; ++k) {
            const std::size_t loc_k = slab_loc_cols_[k];
            if (loc_k == 0) continue;

            const std::size_t col_k = slab_col0_[k];
            const std::size_t B_k = slab_width_[k];
            const std::string path = ooc_slab_path(ooc_dir_, tag, k, mpi_rank_);
            std::FILE* fp = std::fopen(path.c_str(), "rb");
            if (!fp) {
                rc = -1;
                break;
            }

            const std::size_t n_sub = (B_k + nb_ - 1) / nb_;
            for (std::size_t t = 0; t < n_sub && rc == 0; ++t) {
                const int owner =
                    use_dist_ ? static_cast<int>(t % static_cast<std::size_t>(mpi_size_)) : 0;
                if (owner != mpi_rank_) continue;
                const std::size_t g_col0 = col_k + t * nb_;
                const std::size_t w = (t * nb_ + nb_ <= B_k) ? nb_ : (B_k - t * nb_);
                const double io0 = wall_sec();
                if (!ooc_read_all(fp, h_panel_.data(), N_ * w * sizeof(Real))) {
                    rc = -1;
                }
                time_ooc_io_ += (wall_sec() - io0);
                if (rc != 0) break;
                local_ooc_gemv_add(backend_req_, N_, w, h_panel_.data(),
                                   x_global.data() + g_col0, y_out.data());
            }
            std::fclose(fp);
        }

        rc = sync_rc(rc);
        if (rc != 0) {
            throw std::runtime_error(std::string("ModOocState::matvec failed for tag '") + tag + "'");
        }
#ifdef EM_ENABLE_MPI
        if (use_dist_) {
            if (!dist::allreduce_sum(y_out.data(), N_)) {
                throw std::runtime_error("ModOocState::matvec MPI allreduce failed");
            }
        }
#endif
    }

    void solve_lu(const std::vector<Real>& rhs, std::vector<Real>& x_out) {
        x_out = rhs;
        int rc = 0;

        // Forward substitution: j = 0 .. num_slabs - 1
        for (std::size_t j = 0; j < num_slabs_ && rc == 0; ++j) {
            const std::size_t col_j = slab_col0_[j];
            const std::size_t B_j = slab_width_[j];
            const std::size_t loc_j = slab_loc_cols_[j];

            for (std::size_t c = 0; c < B_j; ++c) {
                const std::size_t r1 = col_j + c;
                const std::size_t r2 = col_j + static_cast<std::size_t>(ipiv_all_[j][c] - 1);
                if (r1 != r2) {
                    std::swap(x_out[r1], x_out[r2]);
                }
            }

            std::FILE* fp_j = nullptr;
            if (loc_j > 0) {
                const std::string path_lu = ooc_slab_path(ooc_dir_, "lu", j, mpi_rank_);
                fp_j = std::fopen(path_lu.c_str(), "rb");
                if (!fp_j) rc = -1;
            }
            rc = sync_rc(rc);
            if (rc != 0) {
                if (fp_j) std::fclose(fp_j);
                break;
            }

            const std::size_t n_sub = (B_j + nb_ - 1) / nb_;
            for (std::size_t t = 0; t < n_sub && rc == 0; ++t) {
                const std::size_t g_col0 = col_j + t * nb_;
                const std::size_t w = (t * nb_ + nb_ <= B_j) ? nb_ : (B_j - t * nb_);
                const int owner =
                    use_dist_ ? static_cast<int>(t % static_cast<std::size_t>(mpi_size_)) : 0;

                if (mpi_rank_ == owner) {
                    const std::size_t loc_col0 =
                        (t / static_cast<std::size_t>(use_dist_ ? mpi_size_ : 1)) * nb_;
                    const double io0 = wall_sec();
                    if (!ooc_read_panel_compact(fp_j, N_, loc_col0, w, 0, h_panel_.data())) {
                        rc = -1;
                    }
                    time_ooc_io_ += (wall_sec() - io0);
                }
                rc = sync_rc(rc);
                if (rc != 0) break;

                if (mpi_rank_ == owner) {
                    for (std::size_t c = 0; c < w; ++c) {
                        const std::size_t u = g_col0 + c;
                        const Real yu = x_out[u];
                        const Real* col_u = h_panel_.data() + c * N_;
                        for (std::size_t r = u + 1; r < N_; ++r) {
                            x_out[r] -= col_u[r] * yu;
                        }
                    }
                }
#ifdef EM_ENABLE_MPI
                if (use_dist_) {
                    if (!dist_ctx_->bcast_vec(x_out.data() + g_col0, N_ - g_col0, owner)) {
                        rc = -1;
                    }
                }
#endif
            }
            if (fp_j) std::fclose(fp_j);
        }

        // Back substitution: k = num_slabs - 1 down to 0
        for (std::size_t k = num_slabs_; k-- > 0 && rc == 0;) {
            const std::size_t col_k = slab_col0_[k];
            const std::size_t B_k = slab_width_[k];
            const std::size_t loc_k = slab_loc_cols_[k];

            std::FILE* fp_k = nullptr;
            if (loc_k > 0) {
                const std::string path_lu = ooc_slab_path(ooc_dir_, "lu", k, mpi_rank_);
                fp_k = std::fopen(path_lu.c_str(), "rb");
                if (!fp_k) rc = -1;
            }
            rc = sync_rc(rc);
            if (rc != 0) {
                if (fp_k) std::fclose(fp_k);
                break;
            }

            const std::size_t n_sub = (B_k + nb_ - 1) / nb_;
            for (std::size_t t = n_sub; t-- > 0 && rc == 0;) {
                const std::size_t g_col0 = col_k + t * nb_;
                const std::size_t w = (t * nb_ + nb_ <= B_k) ? nb_ : (B_k - t * nb_);
                const int owner =
                    use_dist_ ? static_cast<int>(t % static_cast<std::size_t>(mpi_size_)) : 0;

                if (mpi_rank_ == owner) {
                    const std::size_t loc_col0 =
                        (t / static_cast<std::size_t>(use_dist_ ? mpi_size_ : 1)) * nb_;
                    const double io0 = wall_sec();
                    if (!ooc_read_panel_compact(fp_k, N_, loc_col0, w, 0, h_panel_.data())) {
                        rc = -1;
                    }
                    time_ooc_io_ += (wall_sec() - io0);
                }
                rc = sync_rc(rc);
                if (rc != 0) break;

                if (mpi_rank_ == owner) {
                    for (std::size_t c = w; c-- > 0;) {
                        const std::size_t u = g_col0 + c;
                        const Real* col_u = h_panel_.data() + c * N_;
                        const Real xu = x_out[u] / col_u[u];
                        x_out[u] = xu;
                        for (std::size_t r = 0; r < u; ++r) {
                            x_out[r] -= col_u[r] * xu;
                        }
                    }
                }
#ifdef EM_ENABLE_MPI
                if (use_dist_) {
                    if (!dist_ctx_->bcast_vec(x_out.data(), g_col0 + w, owner)) {
                        rc = -1;
                    }
                }
#endif
            }
            if (fp_k) std::fclose(fp_k);
        }

        if (rc != 0) {
            throw std::runtime_error("ModOocState::solve_lu failed");
        }
    }

  private:
    void cleanup_files(bool do_unlink) noexcept {
        if (!active_ || !do_unlink) return;
        static constexpr const char* kTags[3] = {"alpha", "beta", "lu"};
        for (std::size_t s = 0; s < num_slabs_; ++s) {
            for (int ti = 0; ti < 3; ++ti) {
                const std::string p = ooc_slab_path(ooc_dir_, kTags[ti], s, mpi_rank_);
                (void)unlink(p.c_str());
            }
        }
    }

    bool active_ = false;
    bool succeeded_ = false;
    std::string ooc_dir_;
    std::size_t N_ = 0;
    std::size_t nb_ = 0;
    std::size_t slab_cols_ = 0;
    std::size_t num_slabs_ = 0;
    std::vector<std::size_t> slab_col0_;
    std::vector<std::size_t> slab_width_;
    std::vector<std::size_t> slab_loc_cols_;
    std::vector<std::vector<std::int64_t>> ipiv_all_;
    std::vector<Real> h_panel_;
    bool use_dist_ = false;
    int mpi_rank_ = 0;
    int mpi_size_ = 1;
    bool keep_files_ = false;
    std::string backend_req_;
    std::string backend_used_;
    double time_ooc_io_ = 0.0;
#ifdef EM_ENABLE_MPI
    std::unique_ptr<DistOocContext> dist_ctx_;
#endif
};

}  // namespace

// ============================================================================
// BasisWeightsResult
// ============================================================================

BasisWeightsResult::BasisWeightsResult(std::size_t num_bases,
                                       std::size_t max_degree,
                                       double scale_s,
                                       std::string backend_name,
                                       bool used_cholesky)
    : num_bases_(num_bases),
      max_degree_(max_degree),
      scale_s_(scale_s),
      backend_name_(std::move(backend_name)),
      used_cholesky_(used_cholesky),
      weights_(num_bases, max_degree + 1, Real{0}) {}

double BasisWeightsResult::evaluate_current(std::size_t basis_id, double time_t) const {
    if (basis_id >= num_bases_) {
        throw std::out_of_range("BasisWeightsResult::evaluate_current basis_id out of range");
    }
    ThreeTermLaguerreBasis temporal(scale_s_, max_degree_);
    return temporal.reconstruct_current(&weights_(basis_id, 0), time_t);
}

linalg::DenseMatrix<Real> BasisWeightsResult::reconstruct_current_series(
    const std::vector<double>& times) const {
    const std::size_t nt = times.size();
    linalg::DenseMatrix<Real> series(num_bases_, nt, Real{0});
    std::vector<double> phi;

    // Eq. (3.4) reindexed with DC-loop alternating-tail cancellation (I(0) == 0 identically).
    for (std::size_t it = 0; it < nt; ++it) {
        const double t = times[it];
        if (t < 0.0) continue;
        ThreeTermLaguerreBasis::eval_phi_sequence(scale_s_ * t, max_degree_ + 2, phi);
        const double tail_phi = phi[max_degree_ + 1] + phi[max_degree_ + 2];
        for (std::size_t n = 0; n < num_bases_; ++n) {
            double sum = 0.0;
            for (std::size_t k = 0; k <= max_degree_; ++k) {
                const double uk = static_cast<double>(weights_(n, k));
                const double ukm2 = (k >= 2) ? static_cast<double>(weights_(n, k - 2)) : 0.0;
                sum += (uk - ukm2) * phi[k];
            }
            const double u_last = static_cast<double>(weights_(n, max_degree_));
            const double u_prev =
                (max_degree_ >= 1) ? static_cast<double>(weights_(n, max_degree_ - 1)) : 0.0;
            sum -= 0.5 * (u_prev + u_last) * tail_phi;
            series(n, it) = static_cast<Real>(0.5 * scale_s_ * sum);
        }
    }
    return series;
}

// ============================================================================
// TdEfieModSolver
// ============================================================================

TdEfieModSolver::TdEfieModSolver(const ConductorMesh& mesh, ModSolverOptions options)
    : mesh_(mesh), space_(mesh), options_(std::move(options)) {
    if (space_.size() == 0) {
        throw std::invalid_argument("TdEfieModSolver: ConductorMesh produced 0 spatial basis functions");
    }
}

void TdEfieModSolver::set_linear_backend(std::unique_ptr<linalg::LinearSolver> solver,
                                         std::unique_ptr<linalg::MatrixOperator> mat_op) {
    if (!solver || !mat_op) {
        throw std::invalid_argument("set_linear_backend requires non-null solver and matrix operator");
    }
    custom_solver_ = std::move(solver);
    custom_op_ = std::move(mat_op);
}

double TdEfieModSolver::resolve_scale(const ExcitationSource& source) const {
    if (options_.scale_s > 0.0) {
        return options_.scale_s;
    }
    return source.estimate_optimal_scale(space_);
}

std::pair<std::unique_ptr<linalg::LinearSolver>, std::unique_ptr<linalg::MatrixOperator>>
TdEfieModSolver::acquire_backend() const {
    auto& reg = linalg::BackendRegistry::instance();
    return {reg.create_solver(options_.linear_backend),
            reg.create_operator(options_.linear_backend)};
}

BasisWeightsResult TdEfieModSolver::solve(const ExcitationSource& source) const {
    const double t_wall0 = wall_sec();
    const std::size_t n = space_.size();
    const std::size_t max_deg = options_.max_degree;
    const std::size_t n_deg = max_deg + 1;
    const double s = resolve_scale(source);
    const double coeff_a = 0.25 * s * s * physics::kPermeability0;
    const double coeff_b = 1.0 / physics::kPermittivity0;

    const bool use_ooc = (options_.storage == StorageMode::OutOfCore);
    int mpi_rank = 0;
    int mpi_size = 1;
    bool use_dist = false;
#ifdef EM_ENABLE_MPI
    if (dist::is_mpi_initialized()) {
        dist::get_rank_size(mpi_rank, mpi_size);
        if (!custom_solver_ && !custom_op_ &&
            (options_.linear_backend == "auto" || options_.linear_backend == "cuda")) {
            use_dist = true;
        }
    }
#endif
    const std::size_t obs_offset = use_dist ? static_cast<std::size_t>(mpi_rank) : 0;
    const std::size_t obs_stride = use_dist ? static_cast<std::size_t>(mpi_size) : 1;

    const ThreeTermLaguerreBasis temporal(s, max_deg);
    const GalerkinInteractionEngine engine(space_, temporal, options_.quadrature);

    if (options_.verbose && mpi_rank == 0) {
        std::cout << "[em_mod_cpp] bases=" << n
                  << " (RWG=" << space_.num_rwg()
                  << ", WIRE=" << space_.num_wire()
                  << ", JUNCTION=" << space_.num_junction() << ")"
                  << " max_degree=" << max_deg
                  << " scale_s=" << s
                  << " precision=" << (kIsSinglePrecision ? "float32" : "float64")
                  << " storage=" << (use_ooc ? "out_of_core" : "in_core");
        if (use_dist) {
            std::cout << " ranks=" << mpi_size;
        }
        std::cout << "\n" << std::flush;
    }

    TimingStats timing;
    std::string backend_name = "none";
    bool used_cholesky = false;

    // Single-node In-Core state
    linalg::DenseMatrix<Real> alpha, beta;
    std::unique_ptr<linalg::LinearSolver> owned_solver;
    std::unique_ptr<linalg::MatrixOperator> owned_op;
    linalg::LinearSolver* solver = nullptr;
    linalg::MatrixOperator* mat_op = nullptr;
    std::unique_ptr<linalg::MatrixOperator::PreparedMatrix> prep_alpha;
    std::unique_ptr<linalg::MatrixOperator::PreparedMatrix> prep_beta;

    // Out-of-Core state (local or distributed MPI+CUDA)
    ModOocState ooc;

    // Distributed In-Core MPI+CUDA state
#ifdef EM_ENABLE_MPI
    DistLayout dist_lay;
    std::unique_ptr<DistInCoreSolver> dist_solver;
    std::vector<Real> alpha_loc;
    std::vector<Real> beta_loc;
#endif

    // Steps 1 & 2: Static matrix assembly + factorization of Z
    if (use_ooc) {
        ooc.build_and_factor(engine, space_, options_, coeff_a, coeff_b,
                             use_dist, mpi_rank, mpi_size,
                             timing.assemble_z, timing.factorize);
        backend_name = ooc.backend_used();
        used_cholesky = false;
    } else if (!use_dist) {
        const double t_asm0 = wall_sec();
        alpha.resize(n, n, Real{0});
        beta.resize(n, n, Real{0});
        linalg::DenseMatrix<Real> z_mat(n, n, Real{0});

        MatrixAssemblyTarget tgt;
        tgt.alpha = alpha.data();
        tgt.beta = beta.data();
        tgt.n = n;
        tgt.lld = n;
        tgt.loc_n = n;

        const bool allow_gpu_asm =
            (!custom_solver_ && !custom_op_ &&
             (options_.linear_backend == "auto" || options_.linear_backend == "cuda"));
        engine.assemble_static_target(tgt, z_mat.data(), coeff_a, coeff_b, allow_gpu_asm);
        timing.assemble_z = wall_sec() - t_asm0;

        const double t_fac0 = wall_sec();
        solver = custom_solver_.get();
        mat_op = custom_op_.get();
        if (!solver || !mat_op) {
            auto pair = acquire_backend();
            owned_solver = std::move(pair.first);
            owned_op = std::move(pair.second);
            solver = owned_solver.get();
            mat_op = owned_op.get();
        }
        solver->factorize(z_mat, linalg::SymmetryHint::SymmetricPositiveDefinite);
        prep_alpha = mat_op->prepare_symmetric(alpha);
        prep_beta = mat_op->prepare_symmetric(beta);
        timing.factorize = wall_sec() - t_fac0;
        backend_name = solver->backend_name();
        used_cholesky = solver->used_cholesky();
    } else {
#ifdef EM_ENABLE_MPI
        dist_lay = dist::choose_layout(n, mpi_rank, mpi_size);
        const std::size_t loc_elems = dist_lay.lld * dist_lay.loc_n;
        const std::size_t alloc_elems = std::max<std::size_t>(loc_elems, 1);

        alpha_loc.assign(alloc_elems, Real{0});
        beta_loc.assign(alloc_elems, Real{0});
        std::vector<Real> z_loc(alloc_elems, Real{0});

        (void)dist::select_device();
        dist::barrier();
        const double t_asm0 = wall_sec();

        MatrixAssemblyTarget dtgt;
        dtgt.alpha = alpha_loc.data();
        dtgt.beta = beta_loc.data();
        dtgt.n = n;
        dtgt.distributed = true;
        dtgt.mb = dist_lay.mb;
        dtgt.nb = dist_lay.nb;
        dtgt.nprow = static_cast<std::size_t>(dist_lay.nprow);
        dtgt.npcol = static_cast<std::size_t>(dist_lay.npcol);
        dtgt.myrow = static_cast<std::size_t>(dist_lay.myrow);
        dtgt.mycol = static_cast<std::size_t>(dist_lay.mycol);
        dtgt.lld = dist_lay.lld;
        dtgt.loc_n = dist_lay.loc_n;

        engine.assemble_static_target(dtgt, z_loc.data(), coeff_a, coeff_b, /*allow_gpu=*/true);
        dist::barrier();
        timing.assemble_z = wall_sec() - t_asm0;

        dist::barrier();
        const double t_fac0 = wall_sec();
        dist_solver = std::make_unique<DistInCoreSolver>(dist_lay);
        dist_solver->factorize_z(z_loc.data());
        z_loc.clear();
        z_loc.shrink_to_fit();
        dist::barrier();
        timing.factorize = wall_sec() - t_fac0;
        backend_name = dist_solver->backend_name();
        used_cholesky = dist_solver->used_cholesky();
#endif
    }

    // Step 3: Assemble Laguerre-tested incident excitation V(m, i) [Eq. (3.15)]
    const double t_omg0 = wall_sec();
    const linalg::DenseMatrix<Real> v_rhs = source.assemble_tested_laguerre(
        space_, temporal, options_.quadrature.tri_mid_points, options_.quadrature.wire_near_order);
    timing.omega = wall_sec() - t_omg0;

    // Step 4: Initialize triangle marching state (and upload distributed alpha/beta AFTER CUDA marcher reserves VRAM)
    const bool use_cuda_march = (backend_name.rfind("cuda", 0) == 0);
    auto tri_march = engine.create_triangle_march_state(max_deg, use_cuda_march, use_dist);
    if (tri_march) {
        tri_march->set_obs_partition(obs_offset, obs_stride);
    }

#ifdef EM_ENABLE_MPI
    if (use_dist && !use_ooc) {
        const double t_ab0 = wall_sec();
        dist_solver->set_alpha_beta(alpha_loc.data(), beta_loc.data(), options_.verbose);
        alpha_loc.clear();
        alpha_loc.shrink_to_fit();
        beta_loc.clear();
        beta_loc.shrink_to_fit();
        timing.factorize += (wall_sec() - t_ab0);
    }
#endif

    // Step 5: Improved Marching-on-in-Degree loop for i = 0 .. I
#ifdef EM_ENABLE_MPI
    if (use_dist) dist::barrier();
#endif
    const double t_mar0 = wall_sec();
    BasisWeightsResult result(n, max_deg, s, backend_name, used_cholesky);

    // Store recombined history e_{n,j} and d_{n,j} in double for maximum marching stability.
    std::vector<double> e_hist(n * n_deg, 0.0);
    std::vector<double> d_hist(n * n_deg, 0.0);
    std::vector<double> e_cur(n, 0.0);
    std::vector<double> d_cur(n, 0.0);
    std::vector<Real> e_past_vec(n, Real{0});
    std::vector<Real> d_past_vec(n, Real{0});
    std::vector<Real> alpha_e(n, Real{0});
    std::vector<Real> beta_d(n, Real{0});
    std::vector<double> hist_a(n, 0.0);
    std::vector<double> hist_b(n, 0.0);
    std::vector<double> gamma_march(use_dist ? n : 0, 0.0);
    std::vector<Real> gamma(n, Real{0});
    std::vector<Real> u_cur(n, Real{0});

    for (std::size_t i = 0; i <= max_deg; ++i) {
        // Known past parts of current degree's recombined weights:
        //   e_past[m] = u_{m, i-2} + 2 u_{m, i-1}
        //   d_past[m] = u_{m, i-2} - 2 u_{m, i-1}
        for (std::size_t m = 0; m < n; ++m) {
            const double u_im1 = (i >= 1) ? static_cast<double>(result.weight(m, i - 1)) : 0.0;
            const double u_im2 = (i >= 2) ? static_cast<double>(result.weight(m, i - 2)) : 0.0;
            e_past_vec[m] = static_cast<Real>(ThreeTermLaguerreBasis::recombine_e_past(u_im1, u_im2));
            d_past_vec[m] = static_cast<Real>(ThreeTermLaguerreBasis::recombine_d_past(u_im1, u_im2));
        }

        if (i >= 1) {
            if (use_ooc) {
                ooc.matvec("alpha", e_past_vec, alpha_e);
                ooc.matvec("beta", d_past_vec, beta_d);
            } else if (!use_dist) {
                if (prep_alpha) {
                    mat_op->symv_prepared(*prep_alpha, alpha, e_past_vec, alpha_e, Real{1}, Real{0});
                } else {
                    mat_op->symv(alpha, e_past_vec, alpha_e, Real{1}, Real{0});
                }
                if (prep_beta) {
                    mat_op->symv_prepared(*prep_beta, beta, d_past_vec, beta_d, Real{1}, Real{0});
                } else {
                    mat_op->symv(beta, d_past_vec, beta_d, Real{1}, Real{0});
                }
            } else {
#ifdef EM_ENABLE_MPI
                dist_solver->matvec_alpha(e_past_vec.data(), alpha_e.data());
                dist_solver->matvec_beta(d_past_vec.data(), beta_d.data());
#endif
            }

            if (tri_march) {
                std::fill(hist_a.begin(), hist_a.end(), 0.0);
                std::fill(hist_b.begin(), hist_b.end(), 0.0);
                tri_march->accumulate_degree(i, hist_a, hist_b);
                engine.accumulate_non_tri_history(i, e_hist, d_hist, n_deg, hist_a, hist_b,
                                                  obs_offset, obs_stride);
            } else {
                engine.evaluate_fused_history(i, e_hist, d_hist, n_deg, hist_a, hist_b,
                                              obs_offset, obs_stride);
            }

#ifdef EM_ENABLE_MPI
            if (use_dist) {
                for (std::size_t m = 0; m < n; ++m) {
                    gamma_march[m] = -(coeff_a * hist_a[m] + coeff_b * hist_b[m]);
                }
                if (!dist::allreduce_sum_double(gamma_march.data(), n)) {
                    throw std::runtime_error("TdEfieModSolver: MPI allreduce on marching history failed");
                }
            }
#endif
        } else {
            std::fill(alpha_e.begin(), alpha_e.end(), Real{0});
            std::fill(beta_d.begin(), beta_d.end(), Real{0});
            std::fill(hist_a.begin(), hist_a.end(), 0.0);
            std::fill(hist_b.begin(), hist_b.end(), 0.0);
            if (use_dist) {
                std::fill(gamma_march.begin(), gamma_march.end(), 0.0);
            }
        }

        // Assemble right-hand side gamma_i [Eq. (3.16)]
        if (use_dist) {
            for (std::size_t m = 0; m < n; ++m) {
                const double rhs_m = static_cast<double>(v_rhs(m, i)) -
                                     coeff_a * static_cast<double>(alpha_e[m]) -
                                     coeff_b * static_cast<double>(beta_d[m]) +
                                     gamma_march[m];
                gamma[m] = static_cast<Real>(rhs_m);
            }
        } else {
            for (std::size_t m = 0; m < n; ++m) {
                const double rhs_m = static_cast<double>(v_rhs(m, i)) -
                                     coeff_a * (static_cast<double>(alpha_e[m]) + hist_a[m]) -
                                     coeff_b * (static_cast<double>(beta_d[m]) + hist_b[m]);
                gamma[m] = static_cast<Real>(rhs_m);
            }
        }

        // Solve Z * u_i = gamma_i
        if (use_ooc) {
            ooc.solve_lu(gamma, u_cur);
            if (options_.verbose && mpi_rank == 0 &&
                (i == 1 || (i % 10) == 0 || i == max_deg)) {
                std::printf("[em_mod_cpp-ooc] degree %zu/%zu (march elapsed %.1fs, ooc_io=%.1fs)\n",
                            i, max_deg, wall_sec() - t_mar0, ooc.time_ooc_io());
                std::fflush(stdout);
            }
        } else if (!use_dist) {
            solver->solve_in_place(gamma);
            u_cur.swap(gamma);
        } else {
#ifdef EM_ENABLE_MPI
            dist_solver->solve_z(gamma.data(), u_cur.data());
            if (options_.verbose && mpi_rank == 0 &&
                (i == 1 || (i % 10) == 0 || i == max_deg)) {
                std::printf("[em_mod_cpp-mpi] degree %zu/%zu (march elapsed %.1fs)\n",
                            i, max_deg, wall_sec() - t_mar0);
                std::fflush(stdout);
            }
#endif
        }

        // Store u_{m, i} and finalize e_{m, i}, d_{m, i} for subsequent degrees
        for (std::size_t m = 0; m < n; ++m) {
            const double u_mi = static_cast<double>(u_cur[m]);
            const double emi = static_cast<double>(e_past_vec[m]) + u_mi;
            const double dmi = static_cast<double>(d_past_vec[m]) + u_mi;
            result.weight(m, i) = u_cur[m];
            e_hist[m * n_deg + i] = emi;
            d_hist[m * n_deg + i] = dmi;
            e_cur[m] = emi;
            d_cur[m] = dmi;
        }
        if (tri_march) {
            tri_march->push_degree(i, e_cur, d_cur);
        }
    }

#ifdef EM_ENABLE_MPI
    if (use_dist) dist::barrier();
#endif
    timing.march = wall_sec() - t_mar0;
    timing.ooc_io = use_ooc ? ooc.time_ooc_io() : 0.0;
    timing.wall = wall_sec() - t_wall0;

    if (use_ooc) {
        ooc.mark_succeeded();
    }

    result.set_diagnostics(options_.storage,
                           use_ooc ? ooc.num_slabs() : 0,
                           use_ooc ? ooc.slab_cols() : 0,
                           timing);

    if (options_.verbose && mpi_rank == 0) {
        std::printf("[em_mod_cpp] N=%zu (rwg=%zu, wire=%zu, junc=%zu), I=%zu, s=%.6e, "
                    "precision=%s, storage=%s, backend=%s",
                    n, space_.num_rwg(), space_.num_wire(), space_.num_junction(),
                    max_deg, s,
                    kIsSinglePrecision ? "float32" : "float64",
                    use_ooc ? "out_of_core" : "in_core",
                    backend_name.c_str());
        if (use_dist) {
            std::printf(" (ranks=%d)", mpi_size);
        }
        if (use_ooc) {
            std::printf(" (slabs=%zu, B=%zu)", ooc.num_slabs(), ooc.slab_cols());
        }
        std::printf("\n");
        std::printf("[em_mod_cpp] timing (s): assemble_Z=%.3f, factorize=%.3f, "
                    "omega=%.3f, march=%.3f, ooc_io=%.3f, wall=%.3f (tri_march=%s)\n",
                    timing.assemble_z, timing.factorize, timing.omega,
                    timing.march, timing.ooc_io, timing.wall,
                    tri_march ? (tri_march->using_cuda() ? "cuda" : "cpu_simd") : "fallback");
        std::fflush(stdout);
    }

    return result;
}

BasisWeightsResult TdEfieModSolver::solve_direct_reference(const ExcitationSource& source) const {
    const std::size_t n = space_.size();
    const std::size_t max_deg = options_.max_degree;
    const std::size_t n_deg = max_deg + 1;
    const double s = resolve_scale(source);

    const ThreeTermLaguerreBasis temporal(s, max_deg);
    const GalerkinInteractionEngine engine(space_, temporal, options_.quadrature);

    linalg::DenseMatrix<Real> alpha, beta;
    engine.assemble_static_matrices(alpha, beta);

    const double coeff_a = 0.25 * s * s * physics::kPermeability0;
    const double coeff_b = 1.0 / physics::kPermittivity0;

    linalg::DenseMatrix<Real> z_mat(n, n, Real{0});
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            z_mat(r, c) = static_cast<Real>(coeff_a * static_cast<double>(alpha(r, c)) +
                                            coeff_b * static_cast<double>(beta(r, c)));
        }
    }

    auto backend = acquire_backend();
    auto& solver = backend.first;
    auto& mat_op = backend.second;
    solver->factorize(z_mat, linalg::SymmetryHint::SymmetricPositiveDefinite);

    const linalg::DenseMatrix<Real> v_rhs = source.assemble_tested_laguerre(
        space_, temporal, options_.quadrature.tri_mid_points, options_.quadrature.wire_near_order);

    // Precompute explicit per-lag matrices A^{(k)}, B^{(k)} for k = 1 .. max_deg [Eq. (3.18)].
    std::vector<linalg::DenseMatrix<Real>> a_lags(max_deg), b_lags(max_deg);
    for (std::size_t k = 1; k <= max_deg; ++k) {
        engine.assemble_single_lag_matrices(k, a_lags[k - 1], b_lags[k - 1]);
    }

    BasisWeightsResult result(n, max_deg, s, solver->backend_name(), solver->used_cholesky());
    std::vector<std::vector<Real>> e_cols(n_deg, std::vector<Real>(n, Real{0}));
    std::vector<std::vector<Real>> d_cols(n_deg, std::vector<Real>(n, Real{0}));
    std::vector<Real> e_past(n, Real{0}), d_past(n, Real{0});
    std::vector<Real> tmp_a(n, Real{0}), tmp_b(n, Real{0}), gamma(n, Real{0});

    for (std::size_t i = 0; i <= max_deg; ++i) {
        std::vector<double> rhs_acc(n, 0.0);
        for (std::size_t m = 0; m < n; ++m) {
            rhs_acc[m] = static_cast<double>(v_rhs(m, i));
            const double u_im1 = (i >= 1) ? static_cast<double>(result.weight(m, i - 1)) : 0.0;
            const double u_im2 = (i >= 2) ? static_cast<double>(result.weight(m, i - 2)) : 0.0;
            e_past[m] = static_cast<Real>(ThreeTermLaguerreBasis::recombine_e_past(u_im1, u_im2));
            d_past[m] = static_cast<Real>(ThreeTermLaguerreBasis::recombine_d_past(u_im1, u_im2));
        }

        if (i >= 1) {
            mat_op->symv(alpha, e_past, tmp_a, Real{1}, Real{0});
            mat_op->symv(beta, d_past, tmp_b, Real{1}, Real{0});
            for (std::size_t m = 0; m < n; ++m) {
                rhs_acc[m] -= coeff_a * static_cast<double>(tmp_a[m]) +
                              coeff_b * static_cast<double>(tmp_b[m]);
            }
            for (std::size_t j = 0; j < i; ++j) {
                const std::size_t lag = i - j;
                mat_op->gemv(a_lags[lag - 1], e_cols[j], tmp_a, Real{1}, Real{0});
                mat_op->gemv(b_lags[lag - 1], d_cols[j], tmp_b, Real{1}, Real{0});
                for (std::size_t m = 0; m < n; ++m) {
                    rhs_acc[m] -= coeff_a * static_cast<double>(tmp_a[m]) +
                                  coeff_b * static_cast<double>(tmp_b[m]);
                }
            }
        }

        for (std::size_t m = 0; m < n; ++m) {
            gamma[m] = static_cast<Real>(rhs_acc[m]);
        }
        solver->solve_in_place(gamma);
        for (std::size_t m = 0; m < n; ++m) {
            result.weight(m, i) = gamma[m];
            e_cols[i][m] = static_cast<Real>(static_cast<double>(e_past[m]) +
                                             static_cast<double>(gamma[m]));
            d_cols[i][m] = static_cast<Real>(static_cast<double>(d_past[m]) +
                                             static_cast<double>(gamma[m]));
        }
    }

    return result;
}

}  // namespace mod_em
