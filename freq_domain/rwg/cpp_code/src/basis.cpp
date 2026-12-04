#include "fd_em/basis.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace fd_em {

namespace {

struct EdgeBucket {
    int v0 = -1;
    int v1 = -1;
    std::vector<int> tris;
    std::vector<int> free_v;
    bool occupied = false;
};

uint64_t hash_edge(int v0, int v1) noexcept {
    uint64_t key =
        (static_cast<uint64_t>(static_cast<uint32_t>(v0)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(v1));
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    return key;
}

void edge_insert(std::vector<EdgeBucket>& ht, int a, int b, int tri_idx,
                 int free_v) {
    const int v0 = (a < b) ? a : b;
    const int v1 = (a < b) ? b : a;
    const std::size_t mask = ht.size() - 1;
    std::size_t slot = static_cast<std::size_t>(hash_edge(v0, v1) & mask);
    while (ht[slot].occupied && (ht[slot].v0 != v0 || ht[slot].v1 != v1)) {
        slot = (slot + 1) & mask;
    }
    EdgeBucket& e = ht[slot];
    if (!e.occupied) {
        e.v0 = v0;
        e.v1 = v1;
        e.occupied = true;
    }
    e.tris.push_back(tri_idx);
    e.free_v.push_back(free_v);
}

}  // namespace

BasisSpace BasisSpace::build(const ConductorMesh& g) {
    BasisSpace out;
    const std::size_t num_tris = g.num_tris();
    const std::size_t num_segs = g.num_segs();
    const std::size_t num_verts = g.num_verts();
    const auto& verts = g.verts();
    const auto& tris = g.tris();
    const auto& segs = g.segs();
    const auto& tri_areas = g.tri_areas();

    out.tri_inc_.resize(num_tris);
    out.seg_inc_.resize(num_segs);

    // 1. RWG surface bases (matching c_code open-addressing hash order identically)
    if (num_tris > 0) {
        std::size_t ht_cap = 16;
        while (ht_cap < num_tris * 6) ht_cap <<= 1;
        std::vector<EdgeBucket> ht(ht_cap);

        for (std::size_t t = 0; t < num_tris; ++t) {
            const int v0 = tris[t][0];
            const int v1 = tris[t][1];
            const int v2 = tris[t][2];
            const int ti = static_cast<int>(t);
            edge_insert(ht, v0, v1, ti, v2);
            edge_insert(ht, v1, v2, ti, v0);
            edge_insert(ht, v2, v0, ti, v1);
        }

        std::size_t rwg_count = 0;
        for (const auto& e : ht) {
            if (e.occupied && e.tris.size() >= 2) {
                rwg_count += e.tris.size() - 1;
            }
        }
        out.rwg_.reserve(rwg_count);

        for (const auto& e : ht) {
            if (!e.occupied || e.tris.size() < 2) continue;

            const Vec3& pv0 = verts[static_cast<std::size_t>(e.v0)];
            const Vec3& pv1 = verts[static_cast<std::size_t>(e.v1)];
            const Real len = dist(pv0, pv1);
            const Vec3 mid = (pv0 + pv1) * EM_R(0.5);

            const int tp = e.tris[0];
            const int vfp = e.free_v[0];
            const Real ap = tri_areas[static_cast<std::size_t>(tp)];

            for (std::size_t k = 1; k < e.tris.size(); ++k) {
                const int tm = e.tris[k];
                const int vfm = e.free_v[k];
                const Real am = tri_areas[static_cast<std::size_t>(tm)];

                RwgBasis rb{};
                rb.tri_plus = tp;
                rb.tri_minus = tm;
                rb.v_edge = {e.v0, e.v1};
                rb.v_free_plus = vfp;
                rb.v_free_minus = vfm;
                rb.length = len;
                rb.coeff_plus = len / (EM_R(2.0) * ap);
                rb.coeff_minus = len / (EM_R(2.0) * am);
                rb.div_plus = len / ap;
                rb.div_minus = -len / am;
                rb.edge_mid = mid;

                const int idx = static_cast<int>(out.rwg_.size());
                out.rwg_.push_back(rb);

                out.tri_inc_[static_cast<std::size_t>(tp)].basis_idx.push_back(idx);
                out.tri_inc_[static_cast<std::size_t>(tp)].sign.push_back(+1);
                out.tri_inc_[static_cast<std::size_t>(tm)].basis_idx.push_back(idx);
                out.tri_inc_[static_cast<std::size_t>(tm)].sign.push_back(-1);
            }
        }
    }

    // 2. Thin-wire and connected wire-to-surface junction bases (exact KCL fan)
    if (num_segs > 0) {
        std::vector<std::vector<int>> v_tris(num_verts);
        std::vector<std::vector<int>> v_segs(num_verts);

        for (std::size_t t = 0; t < num_tris; ++t) {
            for (int k = 0; k < 3; ++k) {
                v_tris[static_cast<std::size_t>(tris[t][static_cast<std::size_t>(k)])]
                    .push_back(static_cast<int>(t));
            }
        }
        for (std::size_t s = 0; s < num_segs; ++s) {
            v_segs[static_cast<std::size_t>(segs[s].v[0])].push_back(
                static_cast<int>(s));
            v_segs[static_cast<std::size_t>(segs[s].v[1])].push_back(
                static_cast<int>(s));
        }

        std::size_t wire_count = 0;
        std::size_t junc_count = 0;
        for (std::size_t v = 0; v < num_verts; ++v) {
            if (v_segs[v].empty()) continue;
            if (!v_tris[v].empty()) {
                junc_count += v_segs[v].size();
            } else if (v_segs[v].size() >= 2) {
                wire_count += v_segs[v].size() - 1;
            }
        }

        out.wire_.reserve(wire_count);
        out.junc_.reserve(junc_count);

        for (std::size_t v = 0; v < num_verts; ++v) {
            if (v_segs[v].empty()) continue;
            const int vi = static_cast<int>(v);

            if (v_tris[v].empty()) {
                if (v_segs[v].size() < 2) continue;
                const int sp = v_segs[v][0];
                const auto sp_u = static_cast<std::size_t>(sp);
                const int vfp =
                    (segs[sp_u].v[0] == vi) ? segs[sp_u].v[1] : segs[sp_u].v[0];

                for (std::size_t k = 1; k < v_segs[v].size(); ++k) {
                    const int sm = v_segs[v][k];
                    const auto sm_u = static_cast<std::size_t>(sm);
                    const int vfm = (segs[sm_u].v[0] == vi) ? segs[sm_u].v[1]
                                                            : segs[sm_u].v[0];

                    WireBasis wb{};
                    wb.seg_plus = sp;
                    wb.seg_minus = sm;
                    wb.v_node = vi;
                    wb.v_free_plus = vfp;
                    wb.v_free_minus = vfm;
                    wb.len_plus = segs[sp_u].length;
                    wb.len_minus = segs[sm_u].length;
                    wb.div_plus = EM_R(1.0) / wb.len_plus;
                    wb.div_minus = EM_R(-1.0) / wb.len_minus;
                    wb.radius = EM_R(0.5) * (segs[sp_u].radius + segs[sm_u].radius);
                    wb.node_pos = verts[v];

                    const int g_idx =
                        static_cast<int>(out.rwg_.size() + out.wire_.size());
                    out.wire_.push_back(wb);
                    out.seg_inc_[sp_u].basis_idx.push_back(g_idx);
                    out.seg_inc_[sp_u].sign.push_back(+1);
                    out.seg_inc_[sm_u].basis_idx.push_back(g_idx);
                    out.seg_inc_[sm_u].sign.push_back(-1);
                }
            } else {
                const auto& tlist = v_tris[v];
                for (std::size_t k = 0; k < v_segs[v].size(); ++k) {
                    const int seg_id = v_segs[v][k];
                    const auto seg_u = static_cast<std::size_t>(seg_id);
                    const int v_far = (segs[seg_u].v[0] == vi) ? segs[seg_u].v[1]
                                                               : segs[seg_u].v[0];

                    JunctionBasis jb{};
                    jb.v_junc = vi;
                    jb.seg_idx = seg_id;
                    jb.v_wire_free = v_far;
                    jb.wire_len = segs[seg_u].length;
                    jb.wire_div = EM_R(-1.0) / jb.wire_len;
                    jb.wire_radius = segs[seg_u].radius;
                    jb.junc_pos = verts[v];
                    jb.tris.reserve(tlist.size());

                    Real theta_sum = EM_R(0.0);
                    for (int tid : tlist) {
                        const auto tid_u = static_cast<std::size_t>(tid);
                        const auto& tv = tris[tid_u];
                        int opp0 = -1;
                        int opp1 = -1;
                        if (tv[0] == vi) {
                            opp0 = tv[1];
                            opp1 = tv[2];
                        } else if (tv[1] == vi) {
                            opp0 = tv[2];
                            opp1 = tv[0];
                        } else {
                            opp0 = tv[0];
                            opp1 = tv[1];
                        }
                        const Vec3 u1 =
                            (verts[static_cast<std::size_t>(opp0)] - verts[v])
                                .normalized();
                        const Vec3 u2 =
                            (verts[static_cast<std::size_t>(opp1)] - verts[v])
                                .normalized();
                        Real cos_th = std::clamp(dot(u1, u2), EM_R(-1.0), EM_R(1.0));
                        const Real th = std::acos(cos_th);

                        JuncTri jt{};
                        jt.tri_idx = tid;
                        jt.v_opp = {opp0, opp1};
                        jt.theta = th;
                        jt.area = tri_areas[tid_u];
                        jb.tris.push_back(jt);
                        theta_sum += th;
                    }
                    jb.theta_sum = theta_sum;

                    const int g_idx = static_cast<int>(
                        out.rwg_.size() + wire_count + out.junc_.size());
                    out.junc_.push_back(std::move(jb));
                    out.seg_inc_[seg_u].basis_idx.push_back(g_idx);
                    out.seg_inc_[seg_u].sign.push_back(-1);
                }
            }
        }
    }

    if (out.num_total() == 0) {
        throw std::runtime_error(
            "BasisSpace::build: mesh produced 0 basis functions");
    }
    return out;
}

BasisType BasisSpace::type_of(std::size_t global_idx) const noexcept {
    if (global_idx < rwg_.size()) return BasisType::Rwg;
    if (global_idx < rwg_.size() + wire_.size()) return BasisType::Wire;
    return BasisType::Junction;
}

Vec3 BasisSpace::position_of(std::size_t global_idx) const noexcept {
    if (global_idx < rwg_.size()) return rwg_[global_idx].edge_mid;
    if (global_idx < rwg_.size() + wire_.size()) {
        return wire_[global_idx - rwg_.size()].node_pos;
    }
    return junc_[global_idx - rwg_.size() - wire_.size()].junc_pos;
}

int BasisSpace::find_nearest_wire_port(const Vec3& p) const noexcept {
    if (wire_.empty() && junc_.empty()) return -1;
    int best = -1;
    Real best_d2 = kRealBig;
    for (std::size_t i = rwg_.size(); i < num_total(); ++i) {
        const Real d2 = dist_sq(position_of(i), p);
        if (d2 < best_d2) {
            best_d2 = d2;
            best = static_cast<int>(i);
        }
    }
    return best;
}

Vec3 BasisSpace::eval_seg_basis(const ConductorMesh& g, int global_idx,
                                int8_t sign, const Vec3& pos) const noexcept {
    const auto idx = static_cast<std::size_t>(global_idx);
    const auto& verts = g.verts();
    if (idx < rwg_.size() + wire_.size()) {
        const WireBasis& w = wire_[idx - rwg_.size()];
        if (sign > 0) {
            return (pos - verts[static_cast<std::size_t>(w.v_free_plus)]) *
                   (EM_R(1.0) / w.len_plus);
        }
        return (verts[static_cast<std::size_t>(w.v_free_minus)] - pos) *
               (EM_R(1.0) / w.len_minus);
    }
    const JunctionBasis& jb = junc_[idx - rwg_.size() - wire_.size()];
    return (verts[static_cast<std::size_t>(jb.v_wire_free)] - pos) *
           (EM_R(1.0) / jb.wire_len);
}

Real BasisSpace::seg_basis_div(int global_idx, int8_t sign) const noexcept {
    const auto idx = static_cast<std::size_t>(global_idx);
    if (idx < rwg_.size() + wire_.size()) {
        const WireBasis& w = wire_[idx - rwg_.size()];
        return (sign > 0) ? w.div_plus : w.div_minus;
    }
    return junc_[idx - rwg_.size() - wire_.size()].wire_div;
}

int BasisSpace::seg_basis_free_vertex(int global_idx,
                                      int8_t sign) const noexcept {
    const auto idx = static_cast<std::size_t>(global_idx);
    if (idx < rwg_.size() + wire_.size()) {
        const WireBasis& w = wire_[idx - rwg_.size()];
        return (sign > 0) ? w.v_free_plus : w.v_free_minus;
    }
    return junc_[idx - rwg_.size() - wire_.size()].v_wire_free;
}

Real BasisSpace::seg_basis_len(int global_idx, int8_t sign) const noexcept {
    const auto idx = static_cast<std::size_t>(global_idx);
    if (idx < rwg_.size() + wire_.size()) {
        const WireBasis& w = wire_[idx - rwg_.size()];
        return (sign > 0) ? w.len_plus : w.len_minus;
    }
    return junc_[idx - rwg_.size() - wire_.size()].wire_len;
}

}  // namespace fd_em
