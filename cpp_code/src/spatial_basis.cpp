#include "mod_em/spatial_basis.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace mod_em {

RwgBasis::RwgBasis(std::size_t id,
                   std::size_t tri_plus,
                   std::size_t tri_minus,
                   std::size_t edge_v0,
                   std::size_t edge_v1,
                   const Vec3& free_plus,
                   const Vec3& free_minus,
                   double edge_length,
                   double area_plus,
                   double area_minus,
                   const Vec3& edge_midpoint)
    : SpatialBasis(id),
      tri_plus_(tri_plus),
      tri_minus_(tri_minus),
      edge_v0_(edge_v0),
      edge_v1_(edge_v1),
      free_plus_(free_plus),
      free_minus_(free_minus),
      edge_length_(edge_length),
      scale_plus_(+edge_length / (2.0 * area_plus)),
      scale_minus_(-edge_length / (2.0 * area_minus)),
      div_plus_(+edge_length / area_plus),
      div_minus_(-edge_length / area_minus),
      edge_midpoint_(edge_midpoint) {}

WireTriangularBasis::WireTriangularBasis(std::size_t id,
                                         std::size_t wire_plus,
                                         std::size_t wire_minus,
                                         std::size_t node_vid,
                                         const Vec3& node_pos,
                                         const Vec3& far_plus,
                                         const Vec3& far_minus,
                                         double len_plus,
                                         double len_minus)
    : SpatialBasis(id),
      wire_plus_(wire_plus),
      wire_minus_(wire_minus),
      node_vid_(node_vid),
      node_pos_(node_pos),
      far_plus_(far_plus),
      far_minus_(far_minus),
      len_plus_(len_plus),
      len_minus_(len_minus) {}

WireSurfaceJunctionBasis::WireSurfaceJunctionBasis(std::size_t id,
                                                   std::size_t vertex_id,
                                                   const Vec3& vertex_pos,
                                                   std::size_t wire_id,
                                                   const Vec3& wire_far_pos,
                                                   double wire_length,
                                                   double wire_radius,
                                                   std::vector<FanTriangle> fan)
    : SpatialBasis(id),
      vertex_id_(vertex_id),
      vertex_pos_(vertex_pos),
      wire_id_(wire_id),
      wire_far_pos_(wire_far_pos),
      wire_length_(wire_length),
      wire_radius_(wire_radius),
      fan_(std::move(fan)) {
    total_angle_ = 0.0;
    for (const auto& ft : fan_) {
        total_angle_ += ft.angle;
    }
    if (total_angle_ <= 0.0 || fan_.empty()) {
        throw std::invalid_argument("WireSurfaceJunctionBasis requires non-empty triangle fan");
    }
}

BasisSpace::BasisSpace(const ConductorMesh& mesh)
    : mesh_(mesh),
      tri_to_rwgs_(mesh.num_triangles()),
      wire_to_bases_(mesh.num_wires()) {
    const auto& verts = mesh.vertices();
    const auto& tris = mesh.triangles();
    const auto& wires = mesh.wires();

    // 1. Build RWG surface edge basis functions on all interior / shared triangle edges.
    using EdgeKey = std::pair<std::size_t, std::size_t>;
    struct EdgeIncident {
        std::size_t tri_id;
        std::size_t free_vid;
    };
    std::map<EdgeKey, std::vector<EdgeIncident>> edge_map;
    for (const auto& tri : tris) {
        const auto& v = tri.vertex_ids();
        for (std::size_t k = 0; k < 3; ++k) {
            std::size_t a = v[(k + 1) % 3];
            std::size_t b = v[(k + 2) % 3];
            if (a > b) std::swap(a, b);
            edge_map[{a, b}].push_back({tri.id(), v[k]});
        }
    }

    for (const auto& kv : edge_map) {
        const auto& edge_key = kv.first;
        const auto& inc = kv.second;
        if (inc.size() < 2) continue;

        const Vec3& p0 = verts[edge_key.first];
        const Vec3& p1 = verts[edge_key.second];
        const double edge_len = (p1 - p0).norm();
        const Vec3 mid = 0.5 * (p0 + p1);

        // Pair triangle 0 with triangles 1..M-1 (handles standard manifold edges M=2
        // as well as multi-plate junctions M>=3 cleanly).
        for (std::size_t k = 1; k < inc.size(); ++k) {
            const std::size_t id = bases_.size();
            const std::size_t t_plus = inc[0].tri_id;
            const std::size_t t_minus = inc[k].tri_id;
            bases_.push_back(std::make_unique<RwgBasis>(
                id, t_plus, t_minus, edge_key.first, edge_key.second,
                verts[inc[0].free_vid], verts[inc[k].free_vid],
                edge_len, tris[t_plus].area(), tris[t_minus].area(), mid));
            rwg_ids_.push_back(id);
            tri_to_rwgs_[t_plus].push_back({id, true});
            tri_to_rwgs_[t_minus].push_back({id, false});
        }
    }

    // 2. Build vertex adjacency for triangles and wires to identify interior wire nodes
    //    and connected wire-to-surface attachment vertices.
    std::vector<std::vector<std::size_t>> vert_tris(verts.size());
    for (const auto& tri : tris) {
        for (std::size_t vid : tri.vertex_ids()) {
            vert_tris[vid].push_back(tri.id());
        }
    }

    struct WireEndRef {
        std::size_t wire_id;
        std::size_t far_vid;
    };
    std::vector<std::vector<WireEndRef>> vert_wires(verts.size());
    for (const auto& w : wires) {
        vert_wires[w.start_vertex_id()].push_back({w.id(), w.end_vertex_id()});
        vert_wires[w.end_vertex_id()].push_back({w.id(), w.start_vertex_id()});
    }

    // 3. Pure interior wire vertices (touching >= 2 wire segments and 0 triangles)
    //    produce piecewise triangular thin-wire bases.
    for (std::size_t vid = 0; vid < verts.size(); ++vid) {
        if (!vert_tris[vid].empty() || vert_wires[vid].size() < 2) continue;
        const auto& ws = vert_wires[vid];
        for (std::size_t k = 1; k < ws.size(); ++k) {
            const std::size_t id = bases_.size();
            const std::size_t w_plus = ws[0].wire_id;
            const std::size_t w_minus = ws[k].wire_id;
            bases_.push_back(std::make_unique<WireTriangularBasis>(
                id, w_plus, w_minus, vid, verts[vid],
                verts[ws[0].far_vid], verts[ws[k].far_vid],
                wires[w_plus].length(), wires[w_minus].length()));
            wire_ids_.push_back(id);
            wire_to_bases_[w_plus].push_back({id, false, true});
            wire_to_bases_[w_minus].push_back({id, false, false});
        }
    }

    // 4. Connected wire-to-surface attachment vertices (touching >= 1 triangle AND >= 1 wire)
    //    produce full KCL-preserving WireSurfaceJunctionBasis functions.
    for (std::size_t vid = 0; vid < verts.size(); ++vid) {
        if (vert_tris[vid].empty() || vert_wires[vid].empty()) continue;

        std::vector<WireSurfaceJunctionBasis::FanTriangle> fan;
        fan.reserve(vert_tris[vid].size());
        for (std::size_t tid : vert_tris[vid]) {
            const auto& tri = tris[tid];
            std::size_t loc = tri.local_index_of(vid);
            if (loc >= 3) continue;
            WireSurfaceJunctionBasis::FanTriangle ft;
            ft.tri_id = tid;
            ft.opp_v1 = tri.vertex((loc + 1) % 3);
            ft.opp_v2 = tri.vertex((loc + 2) % 3);
            ft.area = tri.area();
            ft.angle = tri.interior_angle(loc);
            fan.push_back(ft);
        }

        for (const auto& wr : vert_wires[vid]) {
            const std::size_t id = bases_.size();
            const auto& seg = wires[wr.wire_id];
            bases_.push_back(std::make_unique<WireSurfaceJunctionBasis>(
                id, vid, verts[vid], wr.wire_id, verts[wr.far_vid],
                seg.length(), seg.radius(), fan));
            junction_ids_.push_back(id);
            wire_to_bases_[wr.wire_id].push_back({id, true, false});
        }
    }
}

const RwgBasis& BasisSpace::as_rwg(std::size_t id) const {
    const auto* ptr = dynamic_cast<const RwgBasis*>(bases_.at(id).get());
    if (!ptr) throw std::bad_cast();
    return *ptr;
}

const WireTriangularBasis& BasisSpace::as_wire(std::size_t id) const {
    const auto* ptr = dynamic_cast<const WireTriangularBasis*>(bases_.at(id).get());
    if (!ptr) throw std::bad_cast();
    return *ptr;
}

const WireSurfaceJunctionBasis& BasisSpace::as_junction(std::size_t id) const {
    const auto* ptr = dynamic_cast<const WireSurfaceJunctionBasis*>(bases_.at(id).get());
    if (!ptr) throw std::bad_cast();
    return *ptr;
}

std::size_t BasisSpace::find_nearest_wire_port(const Vec3& target_pos) const {
    bool found = false;
    std::size_t best_id = 0;
    double best_dist_sq = std::numeric_limits<double>::infinity();

    for (const auto& b : bases_) {
        if (!b->is_wire_port_eligible()) continue;
        double d2 = (b->reference_point() - target_pos).norm_sq();
        if (d2 < best_dist_sq) {
            best_dist_sq = d2;
            best_id = b->id();
            found = true;
        }
    }
    if (!found) {
        throw std::runtime_error(
            "No wire or wire-to-surface junction basis exists in this mesh for a voltage port");
    }
    return best_id;
}

}  // namespace mod_em
