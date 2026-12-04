#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "fd_em/basis.hpp"
#include "fd_em/geometry.hpp"
#include "fd_em/precision.hpp"

namespace fd_em {

struct TriTierView {
    int n_pts = 0;
    const Vec3* pos = nullptr;   // [num_tris * n_pts]
    const Real* aw = nullptr;    // [num_tris * n_pts]
};

struct MatrixTriplet {
    std::size_t idx = 0;
    CplxPod val{EM_R(0.0), EM_R(0.0)};
};

#ifdef EM_ENABLE_CUDA

// Reusable GPU 3-tier RWG Triangle-Triangle EFIE matrix assembler.
// Uses canonical Wilton orientation (p_canon = min(p, q)) to guarantee exact
// symmetry matching CPU assembly (~1e-14 in FP64) in both single-GPU and
// distributed multi-GPU modes.
class CudaRwgAssembler {
  public:
    ~CudaRwgAssembler();
    CudaRwgAssembler(CudaRwgAssembler&&) noexcept;
    CudaRwgAssembler& operator=(CudaRwgAssembler&&) noexcept;
    CudaRwgAssembler(const CudaRwgAssembler&) = delete;
    CudaRwgAssembler& operator=(const CudaRwgAssembler&) = delete;

    // Returns nullptr if no CUDA device is available, VRAM allocation fails,
    // or a triangle has more than 4 incident RWG basis functions.
    static std::unique_ptr<CudaRwgAssembler> create(const ConductorMesh& g,
                                                    const BasisSpace& b,
                                                    const TriTierView tiers[3],
                                                    Real near_ratio,
                                                    Real mid_ratio);

    static std::size_t free_vram_bytes() noexcept;

    // Assemble complex RWG Triangle-Triangle entries into `d_Z_ext` (if non-null)
    // or an internal device buffer (if null), with optional download to `h_Z_out`.
    bool assemble_tris(Real k_wave,
                       Complex c_a,
                       Complex c_b,
                       std::size_t lld,
                       std::size_t loc_n,
                       const int32_t* h_row_map,
                       const int32_t* h_col_map,
                       const uint32_t* h_r_list,
                       std::size_t n_r,
                       const uint32_t* h_c_list,
                       std::size_t n_c,
                       bool symmetric_upper,
                       Complex* d_Z_ext,
                       Complex* h_Z_out);

    // Scatter sparse CPU wire/junction triplets onto `d_Z_ext`.
    bool add_triplets(Complex* d_Z_ext,
                      const MatrixTriplet* h_triplets,
                      std::size_t n_triplets);

  private:
    struct Impl;
    explicit CudaRwgAssembler(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

#endif  // EM_ENABLE_CUDA

}  // namespace fd_em
