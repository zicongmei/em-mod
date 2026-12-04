#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "hob_em/precision.hpp"
#include "hob_em/vec3.hpp"

#ifdef EM_ENABLE_CUDA

namespace hob_em {

struct CudaTierDesc {
    int m_pts = 0;
    const Vec3* pos = nullptr;           // [num_quads * m_pts]
    const std::size_t* dof_off = nullptr;  // [num_quads + 1]
    const Real* Fx = nullptr;            // [dof_off[num_quads]]
    const Real* Fy = nullptr;
    const Real* Fz = nullptr;
    const Real* Div = nullptr;
};

struct CudaTriplet {
    std::size_t idx = 0;
    PodComplex val{EM_R(0.0), EM_R(0.0)};
};

/*
 * Reusable GPU HOB matrix assembly context on the current CUDA device.
 *
 * tiers_in[0] = near tier (tiers[1] in HobEfieSolver)
 * tiers_in[1] = far  tier (tiers[2] in HobEfieSolver)
 *
 * Supports both direct-to-VRAM assembly (when d_Z_ext != nullptr) and
 * internal-buffer strip assembly (when d_Z_ext == nullptr).
 */
class CudaHobAssembler {
  public:
    ~CudaHobAssembler();
    CudaHobAssembler(const CudaHobAssembler&) = delete;
    CudaHobAssembler& operator=(const CudaHobAssembler&) = delete;
    CudaHobAssembler(CudaHobAssembler&&) noexcept;
    CudaHobAssembler& operator=(CudaHobAssembler&&) noexcept;

    // Query free VRAM in bytes on the current CUDA device (0 if unavailable).
    static std::size_t free_vram_bytes() noexcept;

    // Returns nullptr if CUDA device is unavailable or neither tier fits on GPU.
    static std::unique_ptr<CudaHobAssembler> create(
        std::size_t N,
        std::size_t num_quads,
        int max_K,
        const std::uint32_t* quad_dof_off,
        const std::int32_t* quad_gidx,
        const CudaTierDesc tiers_in[2],
        int out_tier_gpu_ok[2]);

    // Begin assembling into caller-owned device buffer `d_Z_ext` (or internal buffer if null).
    int begin(Complex* d_Z_ext,
              std::size_t lld,
              std::size_t loc_n,
              const std::int32_t* h_row_map,
              const std::int32_t* h_col_map,
              Real k_wave,
              Complex c_a,
              Complex c_b);

    // Enqueue batched GPU assembly for quad pairs (p < q) of tier_idx (0=near, 1=far).
    int add_pairs(int tier_idx,
                  const std::uint32_t* h_p,
                  const std::uint32_t* h_q,
                  std::size_t n_pairs);

    // Scatter sparse CPU contributions (self-patch Duffy + touching tier 0) onto GPU buffer.
    int add_triplets(const CudaTriplet* h_triplets, std::size_t n_triplets);

    // Synchronize assembly stream and optionally copy lld * loc_n entries to h_Z_out.
    int finish(Complex* h_Z_out, std::size_t lld, std::size_t loc_n);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit CudaHobAssembler(std::unique_ptr<Impl> impl);
};

/*
 * Single-GPU In-Core Complex LU Solver using cuSOLVER (cusolverDnZgetrf/Cgetrf
 * + cusolverDnZgetrs/Cgetrs). Allows direct-to-VRAM assembly via device_z().
 */
class CudaDenseSolver {
  public:
    ~CudaDenseSolver();
    CudaDenseSolver(const CudaDenseSolver&) = delete;
    CudaDenseSolver& operator=(const CudaDenseSolver&) = delete;
    CudaDenseSolver(CudaDenseSolver&&) noexcept;
    CudaDenseSolver& operator=(CudaDenseSolver&&) noexcept;

    // Returns nullptr if no CUDA device is available or VRAM is insufficient.
    static std::unique_ptr<CudaDenseSolver> create(std::size_t N, bool verbose);

    Complex* device_z() noexcept;

    int solve_device(const Complex* h_V, Complex* h_I);
    int solve_host(const Complex* h_Z, const Complex* h_V, Complex* h_I);

    static const char* backend_name() noexcept { return "cuda+cusolverDn"; }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit CudaDenseSolver(std::unique_ptr<Impl> impl);
};

/*
 * Single-GPU Out-of-Core Left-Looking Slab LU Engine using cuBLAS
 * (cublasZtrsm/Ctrsm, cublasZgemm/Cgemm) + cuSOLVER (cusolverDnZgetrf/Cgetrf).
 * Allows direct-to-VRAM slab assembly via device_slab().
 */
class CudaOocSlabEngine {
  public:
    ~CudaOocSlabEngine();
    CudaOocSlabEngine(const CudaOocSlabEngine&) = delete;
    CudaOocSlabEngine& operator=(const CudaOocSlabEngine&) = delete;
    CudaOocSlabEngine(CudaOocSlabEngine&&) noexcept;
    CudaOocSlabEngine& operator=(CudaOocSlabEngine&&) noexcept;

    // Returns nullptr if no CUDA device is available or VRAM is insufficient.
    static std::unique_ptr<CudaOocSlabEngine> create(std::size_t N,
                                                     std::size_t max_slab_cols,
                                                     std::size_t nb,
                                                     bool verbose);

    Complex* device_slab() noexcept;

    int upload_slab(const Complex* h_slab, std::size_t slab_cols);
    int apply_pivots(std::size_t slab_cols,
                     std::size_t col_offset,
                     std::size_t n_pivs,
                     const std::int64_t* h_ipiv_1based);
    int update_panel(std::size_t slab_cols,
                     std::size_t g_col0,
                     std::size_t w,
                     const Complex* h_panel);
    int factor_panel(std::size_t col_offset,
                     std::size_t slab_cols,
                     std::int64_t* h_ipiv_out);
    int download_slab(Complex* h_slab, std::size_t slab_cols);

    static const char* backend_name() noexcept { return "cuda+cusolverDn+ooc"; }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit CudaOocSlabEngine(std::unique_ptr<Impl> impl);
};

}  // namespace hob_em

#endif  // EM_ENABLE_CUDA
