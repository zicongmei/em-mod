#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "mod_em/constants.hpp"

namespace mod_em {

// GPU-accelerated 3-tier fused triangle-triangle Laguerre marching engine
// (enabled when compiled with USE_CUDA=1 / -DLINALG_HAVE_CUDA).
class CudaTriangleMarcher {
  public:
    struct InitData {
        std::size_t num_tris = 0;
        std::size_t max_degree = 0;
        Real scale_s = Real{0};
        Real far_ratio = Real{5};
        std::array<int, 3> n_pts = {0, 0, 0};
        std::array<const Real*, 3> pos_x = {nullptr, nullptr, nullptr};
        std::array<const Real*, 3> pos_y = {nullptr, nullptr, nullptr};
        std::array<const Real*, 3> pos_z = {nullptr, nullptr, nullptr};
        std::array<const Real*, 3> aw = {nullptr, nullptr, nullptr};
        const Real* tri_cx = nullptr;
        const Real* tri_cy = nullptr;
        const Real* tri_cz = nullptr;
        const Real* tri_h = nullptr;
        const std::uint8_t* tri_has_rwg = nullptr;
        const std::uint32_t* near_ptr = nullptr;
        const std::uint32_t* near_idx = nullptr;
        std::size_t nnz_near = 0;
        const std::uint32_t* mid_ptr = nullptr;
        const std::uint32_t* mid_idx = nullptr;
        std::size_t nnz_mid = 0;
    };

    explicit CudaTriangleMarcher(const InitData& init);
    ~CudaTriangleMarcher();

    CudaTriangleMarcher(const CudaTriangleMarcher&) = delete;
    CudaTriangleMarcher& operator=(const CudaTriangleMarcher&) = delete;

    // Partition observation triangles across MPI ranks: rank owns p = obs_offset + k * obs_stride.
    void set_obs_partition(std::size_t obs_offset, std::size_t obs_stride) noexcept;

    // Upload newly solved degree j element-level source history slices to GPU.
    void push_degree(std::size_t deg_j,
                     const std::array<const Real*, 3>& ex_slice,
                     const std::array<const Real*, 3>& ey_slice,
                     const std::array<const Real*, 3>& ez_slice,
                     const Real* d_slice);

    // Evaluate all 3 tiers (near CSR, mid CSR, far shared-memory tiled) at degree i >= 1
    // and copy accumulated observation potentials back to host buffers.
    void eval_degree(std::size_t deg_i,
                     const std::array<Real*, 3>& out_wx,
                     const std::array<Real*, 3>& out_wy,
                     const std::array<Real*, 3>& out_wz,
                     const std::array<Real*, 3>& out_s) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mod_em
