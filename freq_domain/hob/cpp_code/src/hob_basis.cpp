#include "hob_em/hob_basis.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace hob_em {

namespace {

struct EdgeRec {
    int v_lo;
    int v_hi;
    int quad_idx;
    std::uint8_t local_edge;
    std::uint8_t dir;
    std::uint8_t mode_i;
    std::int8_t s_out;
    std::int8_t aligned;
    int trans_order;
};

}  // namespace

void HobBasisSpace::build_touch_csr(const QuadMesh& mesh) {
    const std::size_t nv = mesh.num_verts();
    const std::size_t nq = mesh.num_quads();
    const auto& quads = mesh.quads();

    // Vertex -> incident quads CSR
    std::vector<std::size_t> v_deg(nv + 1, 0);
    for (std::size_t q = 0; q < nq; ++q) {
        for (int k = 0; k < 4; ++k) {
            v_deg[static_cast<std::size_t>(quads[q].v[static_cast<std::size_t>(k)]) + 1]++;
        }
    }
    for (std::size_t v = 0; v < nv; ++v) v_deg[v + 1] += v_deg[v];

    std::vector<int> v_quads(v_deg[nv]);
    std::vector<std::size_t> v_cur(v_deg.begin(), v_deg.begin() + static_cast<std::ptrdiff_t>(nv));
    for (std::size_t q = 0; q < nq; ++q) {
        for (int k = 0; k < 4; ++k) {
            const std::size_t vid =
                static_cast<std::size_t>(quads[q].v[static_cast<std::size_t>(k)]);
            v_quads[v_cur[vid]++] = static_cast<int>(q);
        }
    }

    touch_row_ptr_.assign(nq + 1, 0);
    touch_col_idx_.clear();
    touch_col_idx_.reserve(std::max<std::size_t>(nq * 12, 64));

    std::vector<int> nbrs;
    nbrs.reserve(64);
    for (std::size_t q = 0; q < nq; ++q) {
        touch_row_ptr_[q] = touch_col_idx_.size();
        nbrs.clear();
        for (int k = 0; k < 4; ++k) {
            const std::size_t vid =
                static_cast<std::size_t>(quads[q].v[static_cast<std::size_t>(k)]);
            for (std::size_t idx = v_deg[vid]; idx < v_deg[vid + 1]; ++idx) {
                const int nbr = v_quads[idx];
                if (static_cast<std::size_t>(nbr) == q) continue;
                nbrs.push_back(nbr);
            }
        }
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
        touch_col_idx_.insert(touch_col_idx_.end(), nbrs.begin(), nbrs.end());
    }
    touch_row_ptr_[nq] = touch_col_idx_.size();
}

bool HobBasisSpace::quads_touch(std::size_t p, std::size_t q) const noexcept {
    if (touch_row_ptr_.empty() || p == q) return false;
    std::size_t lo = touch_row_ptr_[p];
    std::size_t hi = touch_row_ptr_[p + 1];
    const int target = static_cast<int>(q);
    while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1);
        const int val = touch_col_idx_[mid];
        if (val < target) {
            lo = mid + 1;
        } else if (val > target) {
            hi = mid;
        } else {
            return true;
        }
    }
    return false;
}

HobBasisSpace HobBasisSpace::build(const QuadMesh& mesh, int order_p,
                                   int order_s) {
    if (mesh.num_quads() == 0 || order_p < 1 || order_p > kHobMaxOrder ||
        order_s < 1 || order_s > kHobMaxOrder) {
        throw std::invalid_argument(
            "HobBasisSpace::build requires non-empty mesh and 1 <= order <= " +
            std::to_string(kHobMaxOrder));
    }

    HobBasisSpace out;
    const std::size_t nq = mesh.num_quads();
    out.num_quads_ = nq;
    out.max_order_ = (order_p > order_s) ? order_p : order_s;
    out.patch_dofs_.resize(nq);

    std::vector<EdgeRec> erecs(4 * nq);
    const auto& quads = mesh.quads();
    const auto& verts = mesh.verts();

    for (std::size_t q = 0; q < nq; ++q) {
        out.patch_dofs_[q].order_p = order_p;
        out.patch_dofs_[q].order_s = order_s;

        const auto& v = quads[q].v;
        /*
         * Quad local edges and transverse coordinate (-1 -> +1) vertex pairs:
         *   e=0 (s=-1): s-flow, mode_i=0, s_out=-1, transverse p: v[0] -> v[1]
         *   e=1 (p=+1): p-flow, mode_i=1, s_out=+1, transverse s: v[1] -> v[2]
         *   e=2 (s=+1): s-flow, mode_i=1, s_out=+1, transverse p: v[3] -> v[2]
         *   e=3 (p=-1): p-flow, mode_i=0, s_out=-1, transverse s: v[0] -> v[3]
         */
        const int va_arr[4] = {v[0], v[1], v[3], v[0]};
        const int vb_arr[4] = {v[1], v[2], v[2], v[3]};
        const std::uint8_t dir_arr[4] = {1, 0, 1, 0};
        const std::uint8_t mode_arr[4] = {0, 1, 1, 0};
        const std::int8_t sout_arr[4] = {-1, 1, 1, -1};
        const int tord_arr[4] = {order_p, order_s, order_p, order_s};

        for (int e = 0; e < 4; ++e) {
            EdgeRec& r = erecs[4 * q + static_cast<std::size_t>(e)];
            const int va = va_arr[e];
            const int vb = vb_arr[e];
            if (va < vb) {
                r.v_lo = va;
                r.v_hi = vb;
                r.aligned = 1;
            } else {
                r.v_lo = vb;
                r.v_hi = va;
                r.aligned = -1;
            }
            r.quad_idx = static_cast<int>(q);
            r.local_edge = static_cast<std::uint8_t>(e);
            r.dir = dir_arr[e];
            r.mode_i = mode_arr[e];
            r.s_out = sout_arr[e];
            r.trans_order = tord_arr[e];
        }
    }

    std::sort(erecs.begin(), erecs.end(),
              [](const EdgeRec& a, const EdgeRec& b) {
                  if (a.v_lo != b.v_lo) return a.v_lo < b.v_lo;
                  if (a.v_hi != b.v_hi) return a.v_hi < b.v_hi;
                  return a.quad_idx < b.quad_idx;
              });

    // Pass 1: count edge & interior unknowns
    std::size_t n_int_edges = 0;
    std::size_t n_edge_dofs = 0;
    for (std::size_t i = 0; i < 4 * nq;) {
        std::size_t j = i + 1;
        while (j < 4 * nq && erecs[j].v_lo == erecs[i].v_lo &&
               erecs[j].v_hi == erecs[i].v_hi) {
            ++j;
        }
        const std::size_t mult = j - i;
        if (mult >= 2) {
            ++n_int_edges;
            int tord = erecs[i].trans_order;
            for (std::size_t k = i + 1; k < j; ++k) {
                if (erecs[k].trans_order < tord) tord = erecs[k].trans_order;
            }
            n_edge_dofs += (mult - 1) * static_cast<std::size_t>(tord);
        }
        i = j;
    }

    const std::size_t n_interior_dofs =
        nq * static_cast<std::size_t>((order_p - 1) * order_s +
                                      order_p * (order_s - 1));
    const std::size_t n_total = n_edge_dofs + n_interior_dofs;
    if (n_total == 0) {
        throw std::runtime_error(
            "HobBasisSpace::build produced 0 unknowns (mesh has no shared "
            "edges and order == 1)");
    }

    out.num_edges_interior_ = n_int_edges;
    out.num_edge_basis_ = n_edge_dofs;
    out.num_interior_basis_ = n_interior_dofs;
    out.num_total_ = n_total;
    out.meta_.resize(n_total);

    // Pass 2: assign edge-continuity unknowns (arbitrary orientation & junctions)
    std::size_t gidx = 0;
    for (std::size_t i = 0; i < 4 * nq;) {
        std::size_t j = i + 1;
        while (j < 4 * nq && erecs[j].v_lo == erecs[i].v_lo &&
               erecs[j].v_hi == erecs[i].v_hi) {
            ++j;
        }
        const std::size_t mult = j - i;
        if (mult >= 2) {
            int tord = erecs[i].trans_order;
            for (std::size_t k = i + 1; k < j; ++k) {
                if (erecs[k].trans_order < tord) tord = erecs[k].trans_order;
            }
            const EdgeRec& ra = erecs[i];
            const Vec3 emid = (verts[static_cast<std::size_t>(ra.v_lo)] +
                               verts[static_cast<std::size_t>(ra.v_hi)]) *
                              EM_R(0.5);

            for (std::size_t k = i + 1; k < j; ++k) {
                const EdgeRec& rb = erecs[k];
                for (int jt = 0; jt < tord; ++jt) {
                    const std::int8_t par_a =
                        (ra.aligned < 0 && (jt & 1)) ? -1 : 1;
                    const std::int8_t par_b =
                        (rb.aligned < 0 && (jt & 1)) ? -1 : 1;
                    const std::int8_t sgn_a =
                        static_cast<std::int8_t>(ra.s_out * par_a);
                    const std::int8_t sgn_b =
                        static_cast<std::int8_t>(-rb.s_out * par_b);

                    out.patch_dofs_[static_cast<std::size_t>(ra.quad_idx)]
                        .modes.push_back(LocalMode{
                            static_cast<int>(gidx), sgn_a, ra.dir, ra.mode_i,
                            static_cast<std::uint8_t>(jt)});
                    out.patch_dofs_[static_cast<std::size_t>(rb.quad_idx)]
                        .modes.push_back(LocalMode{
                            static_cast<int>(gidx), sgn_b, rb.dir, rb.mode_i,
                            static_cast<std::uint8_t>(jt)});

                    out.meta_[gidx] = BasisMeta{
                        HobBasisKind::Edge,
                        ra.quad_idx,
                        rb.quad_idx,
                        0,
                        static_cast<std::uint8_t>(jt),
                        emid};
                    ++gidx;
                }
            }
        }
        i = j;
    }

    // Pass 3: assign patch-local interior bubble modes (i >= 2)
    for (std::size_t q = 0; q < nq; ++q) {
        const Vec3 cen = quads[q].centroid;
        for (int il = 2; il <= order_p; ++il) {
            for (int jt = 0; jt < order_s; ++jt) {
                out.patch_dofs_[q].modes.push_back(LocalMode{
                    static_cast<int>(gidx), 1, 0,
                    static_cast<std::uint8_t>(il),
                    static_cast<std::uint8_t>(jt)});
                out.meta_[gidx] = BasisMeta{
                    HobBasisKind::Interior,
                    static_cast<int>(q),
                    -1,
                    static_cast<std::uint8_t>(il),
                    static_cast<std::uint8_t>(jt),
                    cen};
                ++gidx;
            }
        }
        for (int il = 2; il <= order_s; ++il) {
            for (int jt = 0; jt < order_p; ++jt) {
                out.patch_dofs_[q].modes.push_back(LocalMode{
                    static_cast<int>(gidx), 1, 1,
                    static_cast<std::uint8_t>(il),
                    static_cast<std::uint8_t>(jt)});
                out.meta_[gidx] = BasisMeta{
                    HobBasisKind::Interior,
                    static_cast<int>(q),
                    -1,
                    static_cast<std::uint8_t>(il),
                    static_cast<std::uint8_t>(jt),
                    cen};
                ++gidx;
            }
        }
    }

    out.build_touch_csr(mesh);
    return out;
}

}  // namespace hob_em
