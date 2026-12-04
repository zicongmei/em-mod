#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "hob_em/precision.hpp"

#ifdef EM_ENABLE_MPI

namespace hob_em {

struct DistLayout {
    int rank = 0;
    int nranks = 1;
    int nprow = 1;
    int npcol = 1;
    int myrow = 0;
    int mycol = 0;
    std::size_t N = 0;
    std::size_t mb = 0;
    std::size_t nb = 0;
    std::size_t loc_m = 0;
    std::size_t loc_n = 0;
    std::size_t lld = 1;
};

void dist_get_rank_size(int& rank, int& nranks);
DistLayout dist_choose_layout(std::size_t N, int rank, int nranks);
int dist_barrier();
int dist_allreduce_min_int(int local_val, int& global_min);
std::size_t dist_ooc_numroc(std::size_t n, std::size_t nb, int rank,
                            int nranks) noexcept;

// Multi-GPU In-Core 2D block-cyclic complex LU via OpenMPI + NCCL + cuSOLVERMp.
class DistInCoreSolver {
  public:
    ~DistInCoreSolver();
    DistInCoreSolver(const DistInCoreSolver&) = delete;
    DistInCoreSolver& operator=(const DistInCoreSolver&) = delete;
    DistInCoreSolver(DistInCoreSolver&&) noexcept;
    DistInCoreSolver& operator=(DistInCoreSolver&&) noexcept;

    static std::unique_ptr<DistInCoreSolver> create(const DistLayout& layout,
                                                    bool verbose);

    // Device pointer to local 2D block-cyclic Z tile (lld * loc_n).
    Complex* device_z() noexcept;

    // Upload local Z tile, factorize, and solve.
    int solve(const Complex* h_Z_loc, const Complex* h_V_all, Complex* h_I_out);

    // Factorize and solve directly from device_z() (already assembled on GPU).
    int solve_device(const Complex* h_V_all, Complex* h_I_out);

    static const char* backend_name() noexcept { return "cuda+mpi+cusolverMp"; }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit DistInCoreSolver(std::unique_ptr<Impl> impl);
};

/*
 * Multi-GPU Out-of-Core Left-Looking Slab LU Context (1 x nranks grid).
 *
 * Each slab A_k (N x B_k) is distributed 1 x nranks with block size `nb` so
 * sub-panel t of width <= nb belongs wholly to rank (t % nranks) on its local
 * disk, while every rank holds full column height N of its local slab columns
 * (enabling 100% local cuBLAS TRSM + GEMM updates after NCCL broadcast).
 */
class DistOocSlabSolver {
  public:
    ~DistOocSlabSolver();
    DistOocSlabSolver(const DistOocSlabSolver&) = delete;
    DistOocSlabSolver& operator=(const DistOocSlabSolver&) = delete;
    DistOocSlabSolver(DistOocSlabSolver&&) noexcept;
    DistOocSlabSolver& operator=(DistOocSlabSolver&&) noexcept;

    static std::unique_ptr<DistOocSlabSolver> create(std::size_t N,
                                                     std::size_t max_slab_cols,
                                                     std::size_t nb,
                                                     bool verbose);

    // Device pointer to local active OOC slab buffer (N * max_loc_cols).
    Complex* device_slab() noexcept;

    int upload_slab(const Complex* h_slab_loc, std::size_t loc_cols);
    int apply_pivots(std::size_t loc_cols,
                     std::size_t col_offset,
                     std::size_t n_pivs,
                     const std::int64_t* h_ipiv_1based);
    int update_panel(std::size_t loc_cols,
                     std::size_t g_col0,
                     std::size_t w,
                     int owner_rank,
                     const Complex* h_panel_owner);
    int factor_panel(std::size_t col_offset,
                     std::size_t slab_cols,
                     std::size_t loc_cols,
                     std::int64_t* h_ipiv_out);
    int download_slab(Complex* h_slab_loc, std::size_t loc_cols);
    int bcast_vec(Complex* vec, std::size_t count, int root_rank);
    int sync_rc(int local_rc);

    static const char* backend_name() noexcept {
        return "cuda+mpi+cusolverMp+ooc";
    }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit DistOocSlabSolver(std::unique_ptr<Impl> impl);
};

}  // namespace hob_em

#endif  // EM_ENABLE_MPI
