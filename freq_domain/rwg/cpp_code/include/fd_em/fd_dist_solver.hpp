#pragma once

#include <cstddef>
#include <memory>

#include "fd_em/precision.hpp"

namespace fd_em {

#ifdef EM_ENABLE_CUDA

// Single-GPU complex dense LU linear solver using cuSOLVER (cusolverDnZgetrf/Cgetrf
// + cusolverDnZgetrs/Cgetrs). Supports both direct-VRAM assembly (zero H2D matrix
// copy) and host-to-device upload.
class CudaLinearSolver {
  public:
    ~CudaLinearSolver();
    CudaLinearSolver(CudaLinearSolver&&) noexcept;
    CudaLinearSolver& operator=(CudaLinearSolver&&) noexcept;
    CudaLinearSolver(const CudaLinearSolver&) = delete;
    CudaLinearSolver& operator=(const CudaLinearSolver&) = delete;

    // Allocates persistent device Z (N x N), RHS/pivot/workspace buffers once
    // for the entire frequency sweep. Returns nullptr if no GPU or OOM.
    static std::unique_ptr<CudaLinearSolver> create(std::size_t N,
                                                    bool verbose = false);

    // Device pointer to N x N column-major complex matrix Z in VRAM.
    Complex* device_z() noexcept;

    // Factorize d_Z in-place and solve Z * I = V; delivers I_out[0..N-1] on host.
    bool solve_device(const Complex* h_V_all, Complex* h_I_out);

    // Upload host column-major Z (N x N) into d_Z, then solve.
    bool solve_host(const Complex* h_Z_col_major,
                    const Complex* h_V_all,
                    Complex* h_I_out);

    const char* backend_name() const noexcept { return "cuda+cusolverDn"; }

  private:
    struct Impl;
    explicit CudaLinearSolver(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

#endif  // EM_ENABLE_CUDA

#ifdef EM_ENABLE_MPI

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

// Multi-GPU distributed complex dense LU solver via OpenMPI + NCCL + NVIDIA cuSOLVERMp.
// Produces a 1 x nranks column-block-cyclic layout for 2 GPUs (and near-square 2D
// block-cyclic layouts for larger clusters), keeping persistent NCCL/cuSOLVERMp
// contexts and workspaces across all frequencies in a sweep.
class DistributedCudaSolver {
  public:
    ~DistributedCudaSolver();
    DistributedCudaSolver(DistributedCudaSolver&&) noexcept;
    DistributedCudaSolver& operator=(DistributedCudaSolver&&) noexcept;
    DistributedCudaSolver(const DistributedCudaSolver&) = delete;
    DistributedCudaSolver& operator=(const DistributedCudaSolver&) = delete;

    static void get_rank_size(int& rank, int& nranks);
    static DistLayout choose_layout(std::size_t N, int rank, int nranks);
    static std::unique_ptr<DistributedCudaSolver> create(
        const DistLayout& layout, bool verbose);

    // Device pointer to this rank's local 2D block-cyclic tile (lld * loc_n).
    Complex* device_z() noexcept;

    // Factorize and solve directly from device d_Z (already filled on GPU).
    bool solve_device(const Complex* h_V_all, Complex* h_I_out);

    // Upload host tile h_Z_loc (lld * loc_n) into d_Z, then factorize and solve.
    bool solve_host(const Complex* h_Z_loc,
                    const Complex* h_V_all,
                    Complex* h_I_out);

    static bool allreduce_min_int(int local_val, int& global_min);
    static bool barrier();

    const char* backend_name() const noexcept { return "cuda+mpi+cusolverMp"; }

  private:
    struct Impl;
    explicit DistributedCudaSolver(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

#endif  // EM_ENABLE_MPI

}  // namespace fd_em
