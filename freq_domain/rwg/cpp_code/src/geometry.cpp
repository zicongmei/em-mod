#include "fd_em/geometry.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fd_em {

namespace {

struct WeldEntry {
    int64_t ix = 0;
    int64_t iy = 0;
    int64_t iz = 0;
    int new_idx = -1;
    bool occupied = false;
};

uint64_t hash_cell(int64_t ix, int64_t iy, int64_t iz) noexcept {
    uint64_t h = static_cast<uint64_t>(ix) * 73856093ULL ^
                 static_cast<uint64_t>(iy) * 19349663ULL ^
                 static_cast<uint64_t>(iz) * 83492791ULL;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

struct MshPhys {
    int dim = 0;
    int tag = 0;
    double wire_radius = 0.0;
    bool is_explicit_wire = false;
};

struct MshCurveEnt {
    int entity_tag = 0;
    int phys_tag = 0;
};

struct MshNodeMap {
    long long node_tag = 0;
    int vert_idx = -1;
};

struct MshCandLine {
    int v0 = 0;
    int v1 = 0;
    int phys_tag = 0;
};

struct MshEdge {
    int a = 0;
    int b = 0;
    bool operator<(const MshEdge& o) const noexcept {
        return (a != o.a) ? (a < o.a) : (b < o.b);
    }
    bool operator==(const MshEdge& o) const noexcept {
        return a == o.a && b == o.b;
    }
};

int lookup_node_tag(const std::vector<MshNodeMap>& map, long long tag) {
    auto it = std::lower_bound(
        map.begin(), map.end(), tag,
        [](const MshNodeMap& m, long long t) { return m.node_tag < t; });
    if (it != map.end() && it->node_tag == tag) {
        return it->vert_idx;
    }
    return -1;
}

bool edge_in_tris(const std::vector<MshEdge>& edges, int u, int v) {
    MshEdge key{std::min(u, v), std::max(u, v)};
    return std::binary_search(edges.begin(), edges.end(), key);
}

void parse_phys_wire_meta(const std::string& name, double& out_radius,
                          bool& out_explicit_wire) {
    out_radius = 0.0;
    out_explicit_wire = false;
    if (name.empty()) return;

    const std::string low = to_lower_copy(name);
    for (const char* kw : {"wire", "dipole", "monopole", "helix", "rod",
                           "antenna", "radius=", "r="}) {
        if (low.find(kw) != std::string::npos) {
            out_explicit_wire = true;
            break;
        }
    }

    auto try_extract = [&](const std::string& key, bool require_boundary) {
        std::size_t pos = low.find(key);
        while (pos != std::string::npos) {
            bool ok_b =
                !require_boundary || pos == 0 ||
                !std::isalnum(static_cast<unsigned char>(low[pos - 1]));
            if (ok_b) {
                const char* num = name.c_str() + pos + key.size();
                char* end = nullptr;
                double v = std::strtod(num, &end);
                if (end != num && v > 0.0) {
                    out_radius = v;
                    out_explicit_wire = true;
                    return true;
                }
            }
            pos = low.find(key, pos + 1);
        }
        return false;
    };

    if (!try_extract("radius=", false)) {
        try_extract("r=", true);
    }
}

bool msh_read_nonempty(std::istream& is, std::string& line) {
    while (std::getline(is, line)) {
        const std::size_t pos = line.find_first_not_of(" \t\r\n");
        if (pos != std::string::npos) {
            line.erase(0, pos);
            return true;
        }
    }
    return false;
}

void msh_skip_section(std::istream& is, const std::string& end_tag) {
    std::string line;
    while (std::getline(is, line)) {
        const std::size_t pos = line.find_first_not_of(" \t\r\n");
        if (pos != std::string::npos &&
            line.compare(pos, end_tag.size(), end_tag) == 0) {
            return;
        }
    }
    throw std::runtime_error("Malformed Gmsh .msh file: missing " + end_tag);
}

int parse_obj_vertex_index(const std::string& tok, int num_verts) {
    const std::size_t slash = tok.find('/');
    const std::string num_str =
        (slash == std::string::npos) ? tok : tok.substr(0, slash);
    if (num_str.empty()) {
        throw std::runtime_error("Malformed OBJ vertex index: '" + tok + "'");
    }
    char* end = nullptr;
    const long idx = std::strtol(num_str.c_str(), &end, 10);
    if (end == num_str.c_str()) {
        throw std::runtime_error("Malformed OBJ vertex index: '" + tok + "'");
    }
    int resolved = (idx > 0) ? static_cast<int>(idx - 1)
                             : (num_verts + static_cast<int>(idx));
    if (resolved < 0 || resolved >= num_verts) {
        throw std::runtime_error("OBJ vertex index out of range: " + tok);
    }
    return resolved;
}

}  // namespace

int ConductorMesh::add_vertex(const Vec3& p) {
    const int idx = static_cast<int>(verts_.size());
    verts_.push_back(p);
    return idx;
}

int ConductorMesh::add_triangle(int v0, int v1, int v2) {
    if (v0 == v1 || v1 == v2 || v0 == v2) {
        throw std::invalid_argument(
            "ConductorMesh::add_triangle requires 3 distinct vertices");
    }
    const int idx = static_cast<int>(tris_.size());
    tris_.push_back({v0, v1, v2});
    return idx;
}

int ConductorMesh::add_wire_seg(int v0, int v1, Real radius) {
    if (v0 == v1 || !(radius > EM_R(0.0))) {
        throw std::invalid_argument(
            "ConductorMesh::add_wire_seg requires distinct vertices and radius > 0");
    }
    const int idx = static_cast<int>(segs_.size());
    WireSegment seg{};
    seg.v = {v0, v1};
    seg.radius = radius;
    segs_.push_back(seg);
    return idx;
}

void ConductorMesh::weld_vertices(Real tol) {
    if (verts_.empty() || !(tol > EM_R(0.0))) return;

    const std::size_t n = verts_.size();
    std::vector<int> remap(n, -1);
    std::vector<Vec3> new_verts;
    new_verts.reserve(n);

    std::size_t cap = 16;
    while (cap < n * 4) cap <<= 1;
    std::vector<WeldEntry> ht(cap);

    const double inv_cell = 1.0 / static_cast<double>(tol);
    const Real tol2 = tol * tol;

    for (std::size_t i = 0; i < n; ++i) {
        const Vec3 p = verts_[i];
        const auto cx =
            static_cast<int64_t>(std::llround(std::floor(static_cast<double>(p.x) * inv_cell)));
        const auto cy =
            static_cast<int64_t>(std::llround(std::floor(static_cast<double>(p.y) * inv_cell)));
        const auto cz =
            static_cast<int64_t>(std::llround(std::floor(static_cast<double>(p.z) * inv_cell)));

        int found = -1;
        for (int dx = -1; dx <= 1 && found < 0; ++dx) {
            for (int dy = -1; dy <= 1 && found < 0; ++dy) {
                for (int dz = -1; dz <= 1 && found < 0; ++dz) {
                    const int64_t qx = cx + dx;
                    const int64_t qy = cy + dy;
                    const int64_t qz = cz + dz;
                    std::size_t slot =
                        static_cast<std::size_t>(hash_cell(qx, qy, qz) & (cap - 1));
                    while (ht[slot].occupied) {
                        if (ht[slot].ix == qx && ht[slot].iy == qy &&
                            ht[slot].iz == qz) {
                            const int cand = ht[slot].new_idx;
                            if (dist_sq(p, new_verts[static_cast<std::size_t>(cand)]) <=
                                tol2) {
                                found = cand;
                                break;
                            }
                        }
                        slot = (slot + 1) & (cap - 1);
                    }
                }
            }
        }

        if (found >= 0) {
            remap[i] = found;
        } else {
            const int nid = static_cast<int>(new_verts.size());
            new_verts.push_back(p);
            remap[i] = nid;
            std::size_t slot =
                static_cast<std::size_t>(hash_cell(cx, cy, cz) & (cap - 1));
            while (ht[slot].occupied) slot = (slot + 1) & (cap - 1);
            ht[slot].ix = cx;
            ht[slot].iy = cy;
            ht[slot].iz = cz;
            ht[slot].new_idx = nid;
            ht[slot].occupied = true;
        }
    }

    std::size_t kept_tris = 0;
    for (std::size_t t = 0; t < tris_.size(); ++t) {
        const int a = remap[static_cast<std::size_t>(tris_[t][0])];
        const int b = remap[static_cast<std::size_t>(tris_[t][1])];
        const int c = remap[static_cast<std::size_t>(tris_[t][2])];
        if (a != b && b != c && a != c) {
            tris_[kept_tris++] = {a, b, c};
        }
    }
    tris_.resize(kept_tris);

    std::size_t kept_segs = 0;
    for (std::size_t s = 0; s < segs_.size(); ++s) {
        const int a = remap[static_cast<std::size_t>(segs_[s].v[0])];
        const int b = remap[static_cast<std::size_t>(segs_[s].v[1])];
        if (a != b) {
            segs_[kept_segs] = segs_[s];
            segs_[kept_segs].v = {a, b};
            ++kept_segs;
        }
    }
    segs_.resize(kept_segs);

    verts_ = std::move(new_verts);
}

void ConductorMesh::finalize(Real weld_tol) {
    if (verts_.empty() || (tris_.empty() && segs_.empty())) {
        throw std::runtime_error("ConductorMesh::finalize: empty mesh");
    }

    for (const auto& t : tris_) {
        for (int k = 0; k < 3; ++k) {
            if (t[static_cast<std::size_t>(k)] < 0 ||
                static_cast<std::size_t>(t[static_cast<std::size_t>(k)]) >=
                    verts_.size()) {
                throw std::runtime_error(
                    "ConductorMesh::finalize: triangle vertex index out of range");
            }
        }
    }
    for (const auto& s : segs_) {
        for (int k = 0; k < 2; ++k) {
            if (s.v[static_cast<std::size_t>(k)] < 0 ||
                static_cast<std::size_t>(s.v[static_cast<std::size_t>(k)]) >=
                    verts_.size()) {
                throw std::runtime_error(
                    "ConductorMesh::finalize: wire vertex index out of range");
            }
        }
    }

#if EM_USE_FLOAT
    if (weld_tol > EM_R(0.0) && weld_tol < EM_R(1e-6)) {
        weld_tol = EM_R(1e-6);
    }
#endif
    if (weld_tol > EM_R(0.0)) {
        weld_vertices(weld_tol);
    }

    tri_centroids_.resize(tris_.size());
    tri_normals_.resize(tris_.size());
    tri_areas_.resize(tris_.size());
    tri_h_.resize(tris_.size());

    for (std::size_t t = 0; t < tris_.size(); ++t) {
        const Vec3 v0 = verts_[static_cast<std::size_t>(tris_[t][0])];
        const Vec3 v1 = verts_[static_cast<std::size_t>(tris_[t][1])];
        const Vec3 v2 = verts_[static_cast<std::size_t>(tris_[t][2])];
        const Vec3 e01 = v1 - v0;
        const Vec3 e02 = v2 - v0;
        const Vec3 e12 = v2 - v1;
        const Vec3 cr = cross(e01, e02);
        const Real norm_cr = cr.norm();
        if (!(norm_cr > EM_R(0.0))) {
            throw std::runtime_error(
                "ConductorMesh::finalize: degenerate zero-area triangle");
        }
        tri_areas_[t] = EM_R(0.5) * norm_cr;
        tri_normals_[t] = cr * (EM_R(1.0) / norm_cr);
        tri_centroids_[t] = (v0 + v1 + v2) * EM_R(1.0 / 3.0);

        const Real h0 = e01.norm();
        const Real h1 = e02.norm();
        const Real h2 = e12.norm();
        tri_h_[t] = std::max({h0, h1, h2});
    }

    for (auto& seg : segs_) {
        const Vec3 r0 = verts_[static_cast<std::size_t>(seg.v[0])];
        const Vec3 r1 = verts_[static_cast<std::size_t>(seg.v[1])];
        const Vec3 dr = r1 - r0;
        const Real L = dr.norm();
        if (!(L > EM_R(0.0)) || !(seg.radius > EM_R(0.0))) {
            throw std::runtime_error(
                "ConductorMesh::finalize: degenerate wire segment");
        }
        seg.length = L;
        seg.eff_length = std::sqrt(L * L + seg.radius * seg.radius);
        seg.tangent = dr * (EM_R(1.0) / L);
        seg.midpoint = (r0 + r1) * EM_R(0.5);
    }

    bbox_min_ = verts_[0];
    bbox_max_ = verts_[0];
    for (std::size_t i = 1; i < verts_.size(); ++i) {
        const Vec3& p = verts_[i];
        bbox_min_.x = std::min(bbox_min_.x, p.x);
        bbox_min_.y = std::min(bbox_min_.y, p.y);
        bbox_min_.z = std::min(bbox_min_.z, p.z);
        bbox_max_.x = std::max(bbox_max_.x, p.x);
        bbox_max_.y = std::max(bbox_max_.y, p.y);
        bbox_max_.z = std::max(bbox_max_.z, p.z);
    }
}

ConductorMesh ConductorMesh::load_from_msh(const std::string& path,
                                           Real default_wire_radius,
                                           Real weld_tol) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open Gmsh .msh file: " + path);
    }

    ConductorMesh mesh;
    const double r_def =
        (default_wire_radius > EM_R(0.0))
            ? static_cast<double>(default_wire_radius)
            : 1e-3;

    int version_major = 0;
    std::vector<MshPhys> phys;
    std::vector<MshCurveEnt> curves;
    std::vector<MshNodeMap> node_map;
    std::vector<MshCandLine> cand_lines;

    std::string line;
    while (msh_read_nonempty(ifs, line)) {
        if (line.rfind("$MeshFormat", 0) == 0) {
            double ver = 0.0;
            int file_type = 0;
            int data_size = 0;
            if (!msh_read_nonempty(ifs, line) ||
                std::sscanf(line.c_str(), "%lf %d %d", &ver, &file_type,
                            &data_size) < 2) {
                throw std::runtime_error("Malformed $MeshFormat in " + path);
            }
            if (file_type != 0) {
                throw std::runtime_error(
                    "Binary Gmsh .msh files are not supported; export ASCII .msh");
            }
            version_major = static_cast<int>(ver);
            if (version_major != 2 && version_major != 4) {
                throw std::runtime_error(
                    "Unsupported Gmsh .msh version (supported: 2.2 and 4.1 ASCII)");
            }
            msh_skip_section(ifs, "$EndMeshFormat");
        } else if (line.rfind("$PhysicalNames", 0) == 0) {
            std::size_t count = 0;
            if (!msh_read_nonempty(ifs, line) ||
                std::sscanf(line.c_str(), "%zu", &count) != 1) {
                throw std::runtime_error("Malformed $PhysicalNames in " + path);
            }
            phys.assign(count, MshPhys{});
            for (std::size_t i = 0; i < count; ++i) {
                if (!msh_read_nonempty(ifs, line)) {
                    throw std::runtime_error("Truncated $PhysicalNames in " + path);
                }
                int dim = 0;
                int tag = 0;
                if (std::sscanf(line.c_str(), "%d %d", &dim, &tag) != 2) {
                    throw std::runtime_error("Malformed $PhysicalNames entry in " + path);
                }
                std::string name;
                const std::size_t q1 = line.find('"');
                if (q1 != std::string::npos) {
                    const std::size_t q2 = line.find('"', q1 + 1);
                    if (q2 != std::string::npos) {
                        name = line.substr(q1 + 1, q2 - q1 - 1);
                    }
                }
                phys[i].dim = dim;
                phys[i].tag = tag;
                if (dim == 1) {
                    parse_phys_wire_meta(name, phys[i].wire_radius,
                                         phys[i].is_explicit_wire);
                }
            }
            msh_skip_section(ifs, "$EndPhysicalNames");
        } else if (line.rfind("$Entities", 0) == 0) {
            std::size_t n_pts = 0, n_crv = 0, n_srf = 0, n_vol = 0;
            if (!msh_read_nonempty(ifs, line) ||
                std::sscanf(line.c_str(), "%zu %zu %zu %zu", &n_pts, &n_crv,
                            &n_srf, &n_vol) != 4) {
                throw std::runtime_error("Malformed $Entities in " + path);
            }
            for (std::size_t i = 0; i < n_pts; ++i) {
                if (!msh_read_nonempty(ifs, line)) {
                    throw std::runtime_error("Truncated $Entities points in " + path);
                }
            }
            curves.assign(n_crv, MshCurveEnt{});
            for (std::size_t i = 0; i < n_crv; ++i) {
                if (!msh_read_nonempty(ifs, line)) {
                    throw std::runtime_error("Truncated $Entities curves in " + path);
                }
                int etag = 0, n_ptags = 0, first_ptag = 0;
                double b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0;
                const int matched = std::sscanf(
                    line.c_str(), "%d %lf %lf %lf %lf %lf %lf %d %d", &etag,
                    &b0, &b1, &b2, &b3, &b4, &b5, &n_ptags, &first_ptag);
                if (matched < 8) {
                    throw std::runtime_error("Malformed $Entities curve in " + path);
                }
                curves[i].entity_tag = etag;
                curves[i].phys_tag =
                    (n_ptags > 0 && matched >= 9) ? first_ptag : 0;
            }
            for (std::size_t i = 0; i < n_srf + n_vol; ++i) {
                if (!msh_read_nonempty(ifs, line)) {
                    throw std::runtime_error("Truncated $Entities surfaces/vols in " + path);
                }
            }
            msh_skip_section(ifs, "$EndEntities");
        } else if (line.rfind("$Nodes", 0) == 0) {
            if (version_major == 2) {
                std::size_t num_nodes = 0;
                if (!msh_read_nonempty(ifs, line) ||
                    std::sscanf(line.c_str(), "%zu", &num_nodes) != 1) {
                    throw std::runtime_error("Malformed $Nodes (v2) in " + path);
                }
                node_map.clear();
                node_map.reserve(num_nodes);
                for (std::size_t i = 0; i < num_nodes; ++i) {
                    long long ntag = 0;
                    double x = 0.0, y = 0.0, z = 0.0;
                    if (!msh_read_nonempty(ifs, line) ||
                        std::sscanf(line.c_str(), "%lld %lf %lf %lf", &ntag, &x,
                                    &y, &z) != 4) {
                        throw std::runtime_error("Malformed node entry in " + path);
                    }
                    const int vid =
                        mesh.add_vertex(Vec3{EM_R(x), EM_R(y), EM_R(z)});
                    node_map.push_back({ntag, vid});
                }
            } else if (version_major == 4) {
                std::size_t n_blocks = 0, num_nodes = 0;
                long long min_tag = 0, max_tag = 0;
                if (!msh_read_nonempty(ifs, line) ||
                    std::sscanf(line.c_str(), "%zu %zu %lld %lld", &n_blocks,
                                &num_nodes, &min_tag, &max_tag) < 2) {
                    throw std::runtime_error("Malformed $Nodes (v4) in " + path);
                }
                node_map.clear();
                node_map.reserve(num_nodes);
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    int edim = 0, etag = 0, param = 0;
                    std::size_t nb = 0;
                    if (!msh_read_nonempty(ifs, line) ||
                        std::sscanf(line.c_str(), "%d %d %d %zu", &edim, &etag,
                                    &param, &nb) != 4) {
                        throw std::runtime_error("Malformed $Nodes block in " + path);
                    }
                    std::vector<long long> btags(nb);
                    for (std::size_t i = 0; i < nb; ++i) {
                        if (!msh_read_nonempty(ifs, line) ||
                            std::sscanf(line.c_str(), "%lld", &btags[i]) != 1) {
                            throw std::runtime_error("Malformed v4 node tag in " + path);
                        }
                    }
                    for (std::size_t i = 0; i < nb; ++i) {
                        double x = 0.0, y = 0.0, z = 0.0;
                        if (!msh_read_nonempty(ifs, line) ||
                            std::sscanf(line.c_str(), "%lf %lf %lf", &x, &y,
                                        &z) != 3) {
                            throw std::runtime_error("Malformed v4 node coord in " + path);
                        }
                        const int vid =
                            mesh.add_vertex(Vec3{EM_R(x), EM_R(y), EM_R(z)});
                        node_map.push_back({btags[i], vid});
                    }
                }
            } else {
                throw std::runtime_error("$Nodes before $MeshFormat in " + path);
            }
            msh_skip_section(ifs, "$EndNodes");
            std::sort(node_map.begin(), node_map.end(),
                      [](const MshNodeMap& a, const MshNodeMap& b) {
                          return a.node_tag < b.node_tag;
                      });
        } else if (line.rfind("$Elements", 0) == 0) {
            if (node_map.empty()) {
                throw std::runtime_error("$Elements before $Nodes in " + path);
            }
            if (version_major == 2) {
                std::size_t num_elems = 0;
                if (!msh_read_nonempty(ifs, line) ||
                    std::sscanf(line.c_str(), "%zu", &num_elems) != 1) {
                    throw std::runtime_error("Malformed $Elements (v2) in " + path);
                }
                for (std::size_t i = 0; i < num_elems; ++i) {
                    if (!msh_read_nonempty(ifs, line)) {
                        throw std::runtime_error("Truncated $Elements in " + path);
                    }
                    const char* tok = line.c_str();
                    char* end = nullptr;
                    (void)std::strtoll(tok, &end, 10);
                    if (end == tok) {
                        throw std::runtime_error("Malformed element tag in " + path);
                    }
                    tok = end;
                    const long elem_type = std::strtol(tok, &end, 10);
                    if (end == tok) {
                        throw std::runtime_error("Malformed element type in " + path);
                    }
                    tok = end;
                    const long ntags = std::strtol(tok, &end, 10);
                    if (end == tok || ntags < 0) {
                        throw std::runtime_error("Malformed element ntags in " + path);
                    }
                    tok = end;
                    int ptag = 0;
                    for (long t = 0; t < ntags; ++t) {
                        const long tv = std::strtol(tok, &end, 10);
                        if (end == tok) {
                            throw std::runtime_error("Malformed element tag value in " + path);
                        }
                        if (t == 0) ptag = static_cast<int>(tv);
                        tok = end;
                    }
                    if (elem_type == 2) {
                        const long long n0 = std::strtoll(tok, &end, 10); tok = end;
                        const long long n1 = std::strtoll(tok, &end, 10); tok = end;
                        const long long n2 = std::strtoll(tok, &end, 10);
                        const int v0 = lookup_node_tag(node_map, n0);
                        const int v1 = lookup_node_tag(node_map, n1);
                        const int v2 = lookup_node_tag(node_map, n2);
                        if (v0 < 0 || v1 < 0 || v2 < 0) {
                            throw std::runtime_error("Unknown triangle node tag in " + path);
                        }
                        mesh.add_triangle(v0, v1, v2);
                    } else if (elem_type == 3) {
                        const long long n0 = std::strtoll(tok, &end, 10); tok = end;
                        const long long n1 = std::strtoll(tok, &end, 10); tok = end;
                        const long long n2 = std::strtoll(tok, &end, 10); tok = end;
                        const long long n3 = std::strtoll(tok, &end, 10);
                        const int v0 = lookup_node_tag(node_map, n0);
                        const int v1 = lookup_node_tag(node_map, n1);
                        const int v2 = lookup_node_tag(node_map, n2);
                        const int v3 = lookup_node_tag(node_map, n3);
                        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) {
                            throw std::runtime_error("Unknown quad node tag in " + path);
                        }
                        mesh.add_triangle(v0, v1, v2);
                        mesh.add_triangle(v0, v2, v3);
                    } else if (elem_type == 1) {
                        const long long n0 = std::strtoll(tok, &end, 10); tok = end;
                        const long long n1 = std::strtoll(tok, &end, 10);
                        const int v0 = lookup_node_tag(node_map, n0);
                        const int v1 = lookup_node_tag(node_map, n1);
                        if (v0 < 0 || v1 < 0) {
                            throw std::runtime_error("Unknown line node tag in " + path);
                        }
                        cand_lines.push_back({v0, v1, ptag});
                    }
                }
            } else if (version_major == 4) {
                std::size_t n_blocks = 0, num_elems = 0;
                long long min_e = 0, max_e = 0;
                if (!msh_read_nonempty(ifs, line) ||
                    std::sscanf(line.c_str(), "%zu %zu %lld %lld", &n_blocks,
                                &num_elems, &min_e, &max_e) < 2) {
                    throw std::runtime_error("Malformed $Elements (v4) in " + path);
                }
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    int edim = 0, etag = 0, etype = 0;
                    std::size_t nb = 0;
                    if (!msh_read_nonempty(ifs, line) ||
                        std::sscanf(line.c_str(), "%d %d %d %zu", &edim, &etag,
                                    &etype, &nb) != 4) {
                        throw std::runtime_error("Malformed $Elements v4 block in " + path);
                    }
                    int block_ptag = 0;
                    if (edim == 1) {
                        for (const auto& c : curves) {
                            if (c.entity_tag == etag) {
                                block_ptag = c.phys_tag;
                                break;
                            }
                        }
                    }
                    for (std::size_t i = 0; i < nb; ++i) {
                        if (!msh_read_nonempty(ifs, line)) {
                            throw std::runtime_error("Truncated $Elements v4 in " + path);
                        }
                        if (etype == 2) {
                            long long dummy = 0, n0 = 0, n1 = 0, n2 = 0;
                            if (std::sscanf(line.c_str(), "%lld %lld %lld %lld",
                                            &dummy, &n0, &n1, &n2) != 4) {
                                throw std::runtime_error("Malformed v4 tri in " + path);
                            }
                            const int v0 = lookup_node_tag(node_map, n0);
                            const int v1 = lookup_node_tag(node_map, n1);
                            const int v2 = lookup_node_tag(node_map, n2);
                            if (v0 < 0 || v1 < 0 || v2 < 0) {
                                throw std::runtime_error("Unknown v4 tri node tag in " + path);
                            }
                            mesh.add_triangle(v0, v1, v2);
                        } else if (etype == 3) {
                            long long dummy = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                            if (std::sscanf(line.c_str(),
                                            "%lld %lld %lld %lld %lld", &dummy,
                                            &n0, &n1, &n2, &n3) != 5) {
                                throw std::runtime_error("Malformed v4 quad in " + path);
                            }
                            const int v0 = lookup_node_tag(node_map, n0);
                            const int v1 = lookup_node_tag(node_map, n1);
                            const int v2 = lookup_node_tag(node_map, n2);
                            const int v3 = lookup_node_tag(node_map, n3);
                            if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) {
                                throw std::runtime_error("Unknown v4 quad node tag in " + path);
                            }
                            mesh.add_triangle(v0, v1, v2);
                            mesh.add_triangle(v0, v2, v3);
                        } else if (etype == 1) {
                            long long dummy = 0, n0 = 0, n1 = 0;
                            if (std::sscanf(line.c_str(), "%lld %lld %lld",
                                            &dummy, &n0, &n1) != 3) {
                                throw std::runtime_error("Malformed v4 line in " + path);
                            }
                            const int v0 = lookup_node_tag(node_map, n0);
                            const int v1 = lookup_node_tag(node_map, n1);
                            if (v0 < 0 || v1 < 0) {
                                throw std::runtime_error("Unknown v4 line node tag in " + path);
                            }
                            cand_lines.push_back({v0, v1, block_ptag});
                        }
                    }
                }
            }
            msh_skip_section(ifs, "$EndElements");
        } else if (!line.empty() && line[0] == '$') {
            std::istringstream iss(line.substr(1));
            std::string sec_name;
            if (iss >> sec_name) {
                msh_skip_section(ifs, "$End" + sec_name);
            }
        }
    }

    if (version_major == 0) {
        throw std::runtime_error("Not a valid Gmsh .msh file (missing $MeshFormat): " + path);
    }

    if (!cand_lines.empty()) {
        std::vector<MshEdge> tri_edges;
        tri_edges.reserve(mesh.tris_.size() * 3);
        for (const auto& t : mesh.tris_) {
            for (int k = 0; k < 3; ++k) {
                const int a = t[static_cast<std::size_t>(k)];
                const int b = t[static_cast<std::size_t>((k + 1) % 3)];
                tri_edges.push_back({std::min(a, b), std::max(a, b)});
            }
        }
        std::sort(tri_edges.begin(), tri_edges.end());

        for (const auto& cl : cand_lines) {
            double seg_r = r_def;
            bool explicit_wire = false;
            for (const auto& ph : phys) {
                if (ph.dim == 1 && ph.tag == cl.phys_tag) {
                    if (ph.wire_radius > 0.0) seg_r = ph.wire_radius;
                    explicit_wire = ph.is_explicit_wire;
                    break;
                }
            }
            if (!explicit_wire && !tri_edges.empty() &&
                edge_in_tris(tri_edges, cl.v0, cl.v1)) {
                continue;
            }
            mesh.add_wire_seg(cl.v0, cl.v1, EM_R(seg_r));
        }
    }

    mesh.finalize(weld_tol);
    return mesh;
}

ConductorMesh ConductorMesh::load_from_obj(const std::string& path,
                                           Real default_wire_radius,
                                           Real weld_tol) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open Wavefront .obj file: " + path);
    }

    ConductorMesh mesh;
    const Real r_def =
        (default_wire_radius > EM_R(0.0)) ? default_wire_radius : EM_R(1e-3);

    std::string line;
    while (std::getline(ifs, line)) {
        const std::size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) {
            line.erase(hash_pos);
        }
        std::istringstream iss(line);
        std::string tag;
        if (!(iss >> tag)) continue;

        if (tag == "v") {
            double x = 0.0, y = 0.0, z = 0.0;
            if (!(iss >> x >> y >> z)) {
                throw std::runtime_error("Malformed OBJ vertex line in " + path);
            }
            mesh.add_vertex(Vec3{EM_R(x), EM_R(y), EM_R(z)});
        } else if (tag == "f") {
            std::vector<int> fverts;
            std::string tok;
            const int nverts = static_cast<int>(mesh.num_verts());
            while (iss >> tok) {
                fverts.push_back(parse_obj_vertex_index(tok, nverts));
            }
            if (fverts.size() >= 3) {
                for (std::size_t k = 1; k + 1 < fverts.size(); ++k) {
                    const int v0 = fverts[0];
                    const int v1 = fverts[k];
                    const int v2 = fverts[k + 1];
                    if (v0 != v1 && v1 != v2 && v0 != v2) {
                        mesh.add_triangle(v0, v1, v2);
                    }
                }
            }
        } else if (tag == "l") {
            std::vector<int> lverts;
            std::string tok;
            const int nverts = static_cast<int>(mesh.num_verts());
            while (iss >> tok) {
                lverts.push_back(parse_obj_vertex_index(tok, nverts));
            }
            for (std::size_t k = 0; k + 1 < lverts.size(); ++k) {
                if (lverts[k] != lverts[k + 1]) {
                    mesh.add_wire_seg(lverts[k], lverts[k + 1], r_def);
                }
            }
        }
    }

    mesh.finalize(weld_tol);
    return mesh;
}

ConductorMesh ConductorMesh::load_from_file(const std::string& path,
                                            Real default_wire_radius,
                                            Real weld_tol) {
    const std::string low = to_lower_copy(path);
    if (low.size() >= 4 && low.compare(low.size() - 4, 4, ".obj") == 0) {
        return load_from_obj(path, default_wire_radius, weld_tol);
    }
    return load_from_msh(path, default_wire_radius, weld_tol);
}

void ConductorMesh::save_to_msh(const std::string& path) const {
    std::FILE* fp = std::fopen(path.c_str(), "w");
    if (!fp) {
        throw std::runtime_error("Cannot open file for writing: " + path);
    }

    std::fprintf(fp, "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n");

    std::vector<double> wire_radii;
    for (const auto& s : segs_) {
        const double r = static_cast<double>(s.radius);
        bool found = false;
        for (double wr : wire_radii) {
            if (std::fabs(wr - r) <= 1e-12 * (r + 1.0)) {
                found = true;
                break;
            }
        }
        if (!found && wire_radii.size() < 64) {
            wire_radii.push_back(r);
        }
    }

    const int n_wire_groups = static_cast<int>(wire_radii.size());
    const int has_surf = tris_.empty() ? 0 : 1;
    const int surf_ptag = n_wire_groups + 1;

    std::fprintf(fp, "$PhysicalNames\n%d\n", n_wire_groups + has_surf);
    for (int k = 0; k < n_wire_groups; ++k) {
        std::fprintf(fp, "1 %d \"wire_r=%.15g\"\n", k + 1,
                     wire_radii[static_cast<std::size_t>(k)]);
    }
    if (has_surf) {
        std::fprintf(fp, "2 %d \"PEC_surface\"\n", surf_ptag);
    }
    std::fprintf(fp, "$EndPhysicalNames\n");

    std::fprintf(fp, "$Nodes\n%zu\n", verts_.size());
    for (std::size_t i = 0; i < verts_.size(); ++i) {
        std::fprintf(fp, "%zu %.15g %.15g %.15g\n", i + 1,
                     static_cast<double>(verts_[i].x),
                     static_cast<double>(verts_[i].y),
                     static_cast<double>(verts_[i].z));
    }
    std::fprintf(fp, "$EndNodes\n");

    std::fprintf(fp, "$Elements\n%zu\n", tris_.size() + segs_.size());
    std::size_t eid = 1;
    for (const auto& t : tris_) {
        std::fprintf(fp, "%zu 2 2 %d 1 %d %d %d\n", eid++, surf_ptag,
                     t[0] + 1, t[1] + 1, t[2] + 1);
    }
    for (const auto& s : segs_) {
        const double r = static_cast<double>(s.radius);
        int ptag = 1;
        for (int k = 0; k < n_wire_groups; ++k) {
            if (std::fabs(wire_radii[static_cast<std::size_t>(k)] - r) <=
                1e-12 * (r + 1.0)) {
                ptag = k + 1;
                break;
            }
        }
        std::fprintf(fp, "%zu 1 2 %d %d %d %d\n", eid++, ptag, ptag,
                     s.v[0] + 1, s.v[1] + 1);
    }
    std::fprintf(fp, "$EndElements\n");
    std::fclose(fp);
}

ConductorMesh ConductorMesh::make_plate(Real width_x, Real width_y, int nx,
                                        int ny, Real z0) {
    if (nx < 1 || ny < 1 || !(width_x > EM_R(0.0)) || !(width_y > EM_R(0.0))) {
        throw std::invalid_argument("Invalid parameters for make_plate");
    }
    ConductorMesh g;
    for (int j = 0; j <= ny; ++j) {
        const Real y = EM_R(-0.5) * width_y +
                       width_y * static_cast<Real>(j) / static_cast<Real>(ny);
        for (int i = 0; i <= nx; ++i) {
            const Real x = EM_R(-0.5) * width_x +
                           width_x * static_cast<Real>(i) / static_cast<Real>(nx);
            g.add_vertex(Vec3{x, y, z0});
        }
    }
    const int stride = nx + 1;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int v00 = j * stride + i;
            const int v10 = v00 + 1;
            const int v01 = v00 + stride;
            const int v11 = v01 + 1;
            g.add_triangle(v00, v10, v11);
            g.add_triangle(v00, v11, v01);
        }
    }
    g.finalize(EM_R(0.0));
    return g;
}

ConductorMesh ConductorMesh::make_bent_plates(Real width, Real length,
                                              Real angle_deg, int nx, int ny) {
    if (nx < 1 || ny < 1 || !(width > EM_R(0.0)) || !(length > EM_R(0.0))) {
        throw std::invalid_argument("Invalid parameters for make_bent_plates");
    }
    ConductorMesh g;
    const Real rad = angle_deg * (kPi / EM_R(180.0));
    const Real ca = std::cos(rad);
    const Real sa = std::sin(rad);

    for (int j = 0; j <= ny; ++j) {
        const Real s = length * static_cast<Real>(j) / static_cast<Real>(ny);
        for (int i = 0; i <= nx; ++i) {
            const Real x = width * static_cast<Real>(i) / static_cast<Real>(nx);
            g.add_vertex(Vec3{x, s, EM_R(0.0)});
        }
    }
    const int base2 = static_cast<int>(g.num_verts());
    for (int j = 1; j <= ny; ++j) {
        const Real s = length * static_cast<Real>(j) / static_cast<Real>(ny);
        for (int i = 0; i <= nx; ++i) {
            const Real x = width * static_cast<Real>(i) / static_cast<Real>(nx);
            g.add_vertex(Vec3{x, s * ca, s * sa});
        }
    }

    const int stride = nx + 1;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int v00 = j * stride + i;
            const int v10 = v00 + 1;
            const int v01 = v00 + stride;
            const int v11 = v01 + 1;
            g.add_triangle(v00, v10, v11);
            g.add_triangle(v00, v11, v01);
        }
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int v00 = (j == 0) ? i : (base2 + (j - 1) * stride + i);
            const int v10 = v00 + 1;
            const int v01 = base2 + j * stride + i;
            const int v11 = v01 + 1;
            g.add_triangle(v00, v11, v10);
            g.add_triangle(v00, v01, v11);
        }
    }
    g.finalize(EM_R(1e-12));
    return g;
}

ConductorMesh ConductorMesh::make_sphere(Real radius, int subdivisions) {
    if (!(radius > EM_R(0.0)) || subdivisions < 0 || subdivisions > 5) {
        throw std::invalid_argument("Invalid parameters for make_sphere");
    }
    ConductorMesh g;
    const Real phi = EM_R(0.5) * (EM_R(1.0) + std::sqrt(EM_R(5.0)));
    const Real raw[12][3] = {
        {EM_R(-1), phi, EM_R(0)},   {EM_R(1), phi, EM_R(0)},
        {EM_R(-1), -phi, EM_R(0)},  {EM_R(1), -phi, EM_R(0)},
        {EM_R(0), EM_R(-1), phi},   {EM_R(0), EM_R(1), phi},
        {EM_R(0), EM_R(-1), -phi},  {EM_R(0), EM_R(1), -phi},
        {phi, EM_R(0), EM_R(-1)},   {phi, EM_R(0), EM_R(1)},
        {-phi, EM_R(0), EM_R(-1)},  {-phi, EM_R(0), EM_R(1)},
    };
    const int faces[20][3] = {
        {0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
        {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
        {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1},
    };

    for (int i = 0; i < 12; ++i) {
        g.add_vertex(Vec3{raw[i][0], raw[i][1], raw[i][2]}.normalized() *
                     radius);
    }
    for (int f = 0; f < 20; ++f) {
        g.add_triangle(faces[f][0], faces[f][1], faces[f][2]);
    }

    for (int sub = 0; sub < subdivisions; ++sub) {
        std::vector<std::array<int, 3>> old_tris = std::move(g.tris_);
        g.tris_.clear();
        for (const auto& t : old_tris) {
            const int i0 = t[0], i1 = t[1], i2 = t[2];
            const Vec3 v0 = g.verts_[static_cast<std::size_t>(i0)];
            const Vec3 v1 = g.verts_[static_cast<std::size_t>(i1)];
            const Vec3 v2 = g.verts_[static_cast<std::size_t>(i2)];
            const int k01 = g.add_vertex((v0 + v1).normalized() * radius);
            const int k12 = g.add_vertex((v1 + v2).normalized() * radius);
            const int k20 = g.add_vertex((v2 + v0).normalized() * radius);
            g.add_triangle(i0, k01, k20);
            g.add_triangle(i1, k12, k01);
            g.add_triangle(i2, k20, k12);
            g.add_triangle(k01, k12, k20);
        }
        g.finalize(EM_R(1e-5) * radius);
    }

    g.finalize(EM_R(1e-5) * radius);
    return g;
}

ConductorMesh ConductorMesh::make_wire_dipole(Real length, int num_segs,
                                              Real radius, int axis,
                                              Vec3 center) {
    if (!(length > EM_R(0.0)) || num_segs < 2 || !(radius > EM_R(0.0)) ||
        axis < 0 || axis > 2) {
        throw std::invalid_argument("Invalid parameters for make_wire_dipole");
    }
    ConductorMesh g;
    for (int i = 0; i <= num_segs; ++i) {
        const Real s = EM_R(-0.5) * length +
                       length * static_cast<Real>(i) / static_cast<Real>(num_segs);
        Vec3 p = center;
        if (axis == 0) p.x += s;
        else if (axis == 1) p.y += s;
        else p.z += s;
        g.add_vertex(p);
    }
    for (int i = 0; i < num_segs; ++i) {
        g.add_wire_seg(i, i + 1, radius);
    }
    g.finalize(EM_R(0.0));
    return g;
}

ConductorMesh ConductorMesh::make_wire_helix(Real radius_helix, Real height,
                                             Real turns, int num_segs,
                                             Real wire_radius) {
    if (!(radius_helix > EM_R(0.0)) || !(height > EM_R(0.0)) || num_segs < 4 ||
        !(wire_radius > EM_R(0.0))) {
        throw std::invalid_argument("Invalid parameters for make_wire_helix");
    }
    ConductorMesh g;
    for (int i = 0; i <= num_segs; ++i) {
        const Real u = static_cast<Real>(i) / static_cast<Real>(num_segs);
        const Real ang = EM_R(2.0) * kPi * turns * u;
        g.add_vertex(Vec3{radius_helix * std::cos(ang),
                          radius_helix * std::sin(ang), height * u});
    }
    for (int i = 0; i < num_segs; ++i) {
        g.add_wire_seg(i, i + 1, wire_radius);
    }
    g.finalize(EM_R(0.0));
    return g;
}

ConductorMesh ConductorMesh::make_monopole_on_plate(Real plate_w, int nx, int ny,
                                                    Real mono_len,
                                                    int n_wire_segs,
                                                    Real wire_radius) {
    if (nx < 2) nx = 2;
    if (ny < 2) ny = 2;
    if (nx % 2 != 0) ++nx;
    if (ny % 2 != 0) ++ny;
    if (n_wire_segs < 1 || !(mono_len > EM_R(0.0)) || !(wire_radius > EM_R(0.0))) {
        throw std::invalid_argument(
            "Invalid parameters for make_monopole_on_plate");
    }

    ConductorMesh g = make_plate(plate_w, plate_w, nx, ny, EM_R(0.0));
    const int v_base = (ny / 2) * (nx + 1) + (nx / 2);
    int prev = v_base;
    for (int k = 1; k <= n_wire_segs; ++k) {
        const Real z =
            mono_len * static_cast<Real>(k) / static_cast<Real>(n_wire_segs);
        const int cur = g.add_vertex(Vec3{EM_R(0.0), EM_R(0.0), z});
        g.add_wire_seg(prev, cur, wire_radius);
        prev = cur;
    }
    g.finalize(EM_R(1e-12));
    return g;
}

}  // namespace fd_em
