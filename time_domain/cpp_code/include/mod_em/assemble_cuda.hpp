#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "mod_em/constants.hpp"
#include "mod_em/spatial_basis.hpp"

namespace mod_em {

// Reusable GPU 3-tier RWG Triangle-Triangle matrix assembly context for Time-Domain MOD
// (enabled when compiled with USE_CUDA=1 / -DLINALG_HAVE_CUDA).
// Supports:
//  - Single-node full N x N upper-triangle symmetric fill (2x faster)
//  - Strip-wise VRAM-bounded fill
//  - 2D block-cyclic distributed tile fill (MPI + cuSOLVERMp)
//  - Direct-to-VRAM Out-of-Core slab fill into caller's d_slab buffer
// Uses canonical Wilton orientation (p_canon = min(p, q)) for machine-exact symmetry.
class CudaRwgAssembler {
  public:
    struct TriTierDesc {
        int n_pts = 0;
        const Real* px = nullptr;  // [num_tris * n_pts]
        const Real* py = nullptr;  // [num_tris * n_pts]
        const Real* pz = nullptr;  // [num_tris * n_pts]
        const Real* aw = nullptr;  // [num_tris * n_pts] = area * w_q
    };

    // Returns nullptr if CUDA device is unavailable, any triangle has > 4 RWG bases,
    // or device allocation fails.
    static std::unique_ptr<CudaRwgAssembler> try_create(
        const BasisSpace& space,
        const std::array<TriTierDesc, 3>& tiers,
        Real near_ratio,
        Real mid_ratio);

    // Query free VRAM in bytes on current CUDA device (0 if unavailable).
    static std::size_t free_vram_bytes() noexcept;

    ~CudaRwgAssembler();

    CudaRwgAssembler(const CudaRwgAssembler&) = delete;
    CudaRwgAssembler& operator=(const CudaRwgAssembler&) = delete;

    // Assemble RWG Triangle-Triangle contributions into (alpha, beta) for a target
    // tile/slab/strip described by row_map[N], col_map[N], leading dimension `lld`,
    // and `loc_n` columns (column-major: entry (lr, lc) at lc * lld + lr).
    //
    // - If d_A_ext != nullptr && d_B_ext != nullptr: writes directly into caller's
    //   device buffers (zeroing them first). If h_A_out / h_B_out are non-null,
    //   also downloads results to host.
    // - Otherwise: allocates/reuses internal GPU buffers of size lld * loc_n and
    //   downloads to h_A_out / h_B_out.
    // - If symmetric_upper == true: evaluates upper triangle (ri <= ci) only and
    //   scatters symmetrically (2x faster for full N x N).
    bool assemble_tris(Real kappa,
                       std::size_t lld,
                       std::size_t loc_n,
                       const std::int32_t* h_row_map,
                       const std::int32_t* h_col_map,
                       const std::uint32_t* h_r_list,
                       std::size_t n_r,
                       const std::uint32_t* h_c_list,
                       std::size_t n_c,
                       bool symmetric_upper,
                       Real* d_A_ext,
                       Real* d_B_ext,
                       Real* h_A_out,
                       Real* h_B_out);

    // Direct-to-VRAM OOC helper: uses caller's `d_slab` as d_A and a temporary device
    // buffer for d_B (only if it fits in <= 65% of free VRAM), downloads alpha -> h_A_out
    // and beta -> h_B_out, optionally combines d_slab = c_a * d_slab + c_b * d_B on GPU,
    // and immediately frees temporary d_B. Sets out_used_direct = true if executed, or
    // false if VRAM was too tight (caller should fall back to strip-wise path).
    bool assemble_ooc_direct(Real kappa,
                             std::size_t lld,
                             std::size_t loc_n,
                             const std::int32_t* h_row_map,
                             const std::int32_t* h_col_map,
                             const std::uint32_t* h_r_list,
                             std::size_t n_r,
                             const std::uint32_t* h_c_list,
                             std::size_t n_c,
                             Real* d_slab,
                             Real* h_A_out,
                             Real* h_B_out,
                             bool combine_z,
                             Real c_a,
                             Real c_b,
                             bool& out_used_direct);

    // In-place GPU linear combination: d_A[i] = c_a * d_A[i] + c_b * d_B[i].
    bool combine_z(Real* d_A,
                   const Real* d_B,
                   std::size_t count,
                   Real c_a,
                   Real c_b);

  private:
    struct Impl;
    explicit CudaRwgAssembler(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace mod_em
