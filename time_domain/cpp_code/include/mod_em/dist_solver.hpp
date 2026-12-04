#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "mod_em/constants.hpp"

namespace mod_em {

struct DistLayout {
    int rank = 0;
    int nranks = 1;
    int nprow = 1;
    int npcol = 1;
    int myrow = 0;
    int mycol = 0;
    std::size_t n = 0;
    std::size_t mb = 0;
    std::size_t nb = 0;
    std::size_t loc_m = 0;
    std::size_t loc_n = 0;
    std::size_t lld = 1;
};

#ifdef EM_ENABLE_MPI

namespace dist {

bool is_mpi_initialized() noexcept;
void get_rank_size(int& rank, int& nranks) noexcept;
DistLayout choose_layout(std::size_t n, int rank, int nranks) noexcept;
std::size_t ooc_numroc(std::size_t n, std::size_t nb, int rank, int nranks) noexcept;

bool select_device() noexcept;
bool barrier() noexcept;
bool allreduce_sum(Real* buf, std::size_t count) noexcept;
bool allreduce_sum_double(double* buf, std::size_t count) noexcept;
bool allreduce_min_int(int local_val, int& global_min) noexcept;
bool allreduce_max_int(int local_val, int& global_max) noexcept;

}  // namespace dist

// Distributed In-Core MPI + NCCL + NVIDIA cuSOLVERMp solver (2D block-cyclic grid).
// Attempts SPD Cholesky (cusolverMpPotrf/Potrs) first, with automatic LU fallback
// (cusolverMpGetrf/Getrs), plus distributed GPU/host-RAM alpha & beta matvec.
class DistInCoreSolver {
  public:
    explicit DistInCoreSolver(const DistLayout& layout);
    ~DistInCoreSolver();

    DistInCoreSolver(const DistInCoreSolver&) = delete;
    DistInCoreSolver& operator=(const DistInCoreSolver&) = delete;

    void factorize_z(const Real* h_z_loc);
    void set_alpha_beta(const Real* h_alpha_loc, const Real* h_beta_loc, bool verbose);

    void matvec_alpha(const Real* x_global, Real* y_global) const;
    void matvec_beta(const Real* x_global, Real* y_global) const;
    void solve_z(const Real* gamma_global, Real* u_global) const;

    bool used_cholesky() const noexcept;
    std::string backend_name() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Multi-VM GPU Out-of-Core Left-Looking Real Slab LU Context (1 x nranks grid)
// backed by OpenMPI + NCCL + cuBLAS + NVIDIA cuSOLVERMp.
class DistOocContext {
  public:
    static std::unique_ptr<DistOocContext> try_create(std::size_t n,
                                                      std::size_t max_slab_cols,
                                                      std::size_t nb,
                                                      bool verbose);

    ~DistOocContext();

    DistOocContext(const DistOocContext&) = delete;
    DistOocContext& operator=(const DistOocContext&) = delete;

    // Return device pointer to local active OOC slab buffer (N * max(max_loc_cols, 1)).
    Real* device_slab() noexcept;

    bool upload_slab(const Real* h_slab_loc, std::size_t loc_cols) noexcept;

    bool apply_pivots(std::size_t loc_cols,
                      std::size_t col_offset,
                      std::size_t n_pivs,
                      const std::int64_t* h_ipiv_1based) noexcept;

    bool update_panel(std::size_t loc_cols,
                      std::size_t g_col0,
                      std::size_t w,
                      int owner_rank,
                      const Real* h_panel_owner) noexcept;

    bool factor_panel(std::size_t col_offset,
                      std::size_t slab_cols,
                      std::size_t loc_cols,
                      std::int64_t* h_ipiv_out) noexcept;

    bool download_slab(Real* h_slab_loc, std::size_t loc_cols) noexcept;

    // Free GPU factorization buffers before CUDA marching so marching gets full VRAM.
    void release_factor_gpu() noexcept;

    bool bcast_vec(Real* vec, std::size_t count, int root_rank) const noexcept;

    int sync_rc(int local_rc) const noexcept;

  private:
    struct Impl;
    explicit DistOocContext(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

#endif  // EM_ENABLE_MPI

}  // namespace mod_em
