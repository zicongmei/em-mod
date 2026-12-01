#include "mod_em/geometry.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "mod_em/constants.hpp"

namespace mod_em {

TrianglePatch::TrianglePatch(std::size_t id,
                             std::array<std::size_t, 3> vertex_ids,
                             const std::array<Vec3, 3>& verts)
    : id_(id), vertex_ids_(vertex_ids), vertices_(verts) {
    const Vec3 e01 = verts[1] - verts[0];
    const Vec3 e02 = verts[2] - verts[0];
    const Vec3 e12 = verts[2] - verts[1];
    const Vec3 n_vec = cross(e01, e02);
    const double n_len = n_vec.norm();
    if (n_len <= 1e-15) {
        throw std::invalid_argument("Degenerate zero-area triangle in ConductorMesh");
    }
    area_ = 0.5 * n_len;
    normal_ = n_vec / n_len;
    centroid_ = (verts[0] + verts[1] + verts[2]) / 3.0;
    diameter_ = std::max({e01.norm(), e02.norm(), e12.norm()});
}

double TrianglePatch::interior_angle(std::size_t local_idx) const noexcept {
    const Vec3& v = vertices_[local_idx];
    const Vec3 a = (vertices_[(local_idx + 1) % 3] - v).normalized();
    const Vec3 b = (vertices_[(local_idx + 2) % 3] - v).normalized();
    double c = std::clamp(dot(a, b), -1.0, 1.0);
    return std::acos(c);
}

std::size_t TrianglePatch::local_index_of(std::size_t global_vid) const noexcept {
    for (std::size_t k = 0; k < 3; ++k) {
        if (vertex_ids_[k] == global_vid) return k;
    }
    return 3;
}

ThinWireSegment::ThinWireSegment(std::size_t id,
                                 std::size_t v0,
                                 std::size_t v1,
                                 const Vec3& p0,
                                 const Vec3& p1,
                                 double radius)
    : id_(id), v0_(v0), v1_(v1), p0_(p0), p1_(p1), radius_(radius) {
    const Vec3 d = p1 - p0;
    length_ = d.norm();
    if (length_ <= 1e-15) {
        throw std::invalid_argument("Degenerate zero-length wire segment in ConductorMesh");
    }
    if (radius_ <= 0.0) {
        throw std::invalid_argument("ThinWireSegment requires positive wire radius");
    }
    tangent_ = d / length_;
    midpoint_ = 0.5 * (p0 + p1);
}

std::size_t ConductorMesh::add_vertex(const Vec3& p) {
    vertices_.push_back(p);
    return vertices_.size() - 1;
}

std::size_t ConductorMesh::add_triangle(std::size_t v0, std::size_t v1, std::size_t v2) {
    if (v0 >= vertices_.size() || v1 >= vertices_.size() || v2 >= vertices_.size()) {
        throw std::out_of_range("ConductorMesh::add_triangle vertex index out of range");
    }
    const std::size_t id = triangles_.size();
    triangles_.emplace_back(id, std::array<std::size_t, 3>{v0, v1, v2},
                            std::array<Vec3, 3>{vertices_[v0], vertices_[v1], vertices_[v2]});
    return id;
}

std::size_t ConductorMesh::add_wire(std::size_t v0, std::size_t v1, double radius) {
    if (v0 >= vertices_.size() || v1 >= vertices_.size()) {
        throw std::out_of_range("ConductorMesh::add_wire vertex index out of range");
    }
    const std::size_t id = wires_.size();
    wires_.emplace_back(id, v0, v1, vertices_[v0], vertices_[v1], radius);
    return id;
}

void ConductorMesh::weld_vertices(double tolerance) {
    const double tol_sq = tolerance * tolerance;
    std::vector<Vec3> unique_verts;
    std::vector<std::size_t> remap(vertices_.size(), 0);

    for (std::size_t i = 0; i < vertices_.size(); ++i) {
        std::size_t found = unique_verts.size();
        for (std::size_t j = 0; j < unique_verts.size(); ++j) {
            if ((vertices_[i] - unique_verts[j]).norm_sq() <= tol_sq) {
                found = j;
                break;
            }
        }
        if (found == unique_verts.size()) {
            unique_verts.push_back(vertices_[i]);
        }
        remap[i] = found;
    }

    std::vector<std::array<std::size_t, 3>> tri_vids;
    tri_vids.reserve(triangles_.size());
    for (const auto& t : triangles_) {
        auto v = t.vertex_ids();
        tri_vids.push_back({remap[v[0]], remap[v[1]], remap[v[2]]});
    }

    struct WireSpec {
        std::size_t v0, v1;
        double radius;
    };
    std::vector<WireSpec> wire_specs;
    wire_specs.reserve(wires_.size());
    for (const auto& w : wires_) {
        wire_specs.push_back({remap[w.start_vertex_id()], remap[w.end_vertex_id()], w.radius()});
    }

    vertices_ = std::move(unique_verts);
    triangles_.clear();
    wires_.clear();

    for (const auto& tv : tri_vids) {
        if (tv[0] != tv[1] && tv[1] != tv[2] && tv[2] != tv[0]) {
            add_triangle(tv[0], tv[1], tv[2]);
        }
    }
    for (const auto& ws : wire_specs) {
        if (ws.v0 != ws.v1) {
            add_wire(ws.v0, ws.v1, ws.radius);
        }
    }
}

namespace {

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

bool read_nonempty_line(std::istream& is, std::string& line) {
    while (std::getline(is, line)) {
        std::size_t pos = line.find_first_not_of(" \t\r\n");
        if (pos != std::string::npos) {
            line = line.substr(pos);
            return true;
        }
    }
    return false;
}

void skip_msh_section(std::istream& is, const std::string& end_marker) {
    std::string line;
    while (std::getline(is, line)) {
        std::size_t pos = line.find_first_not_of(" \t\r\n");
        if (pos != std::string::npos && line.compare(pos, end_marker.size(), end_marker) == 0) {
            return;
        }
    }
    throw std::runtime_error("Malformed Gmsh .msh file: missing " + end_marker);
}

struct MshPhysicalMeta {
    int dim = 0;
    double wire_radius = 0.0;
    bool explicit_wire = false;
};

MshPhysicalMeta parse_physical_wire_metadata(int dim, const std::string& name) {
    MshPhysicalMeta meta;
    meta.dim = dim;
    if (dim != 1) return meta;

    const std::string low = to_lower_copy(name);
    for (const char* kw : {"wire", "dipole", "monopole", "helix", "rod", "antenna", "radius=", "r="}) {
        if (low.find(kw) != std::string::npos) {
            meta.explicit_wire = true;
            break;
        }
    }

    // Parse optional wire radius embedded in physical group name: e.g. "wire_r=0.002" or "radius=1.5e-3"
    auto try_extract = [&](const std::string& key, bool require_boundary) -> bool {
        std::size_t pos = low.find(key);
        while (pos != std::string::npos) {
            bool ok_boundary = !require_boundary || pos == 0 ||
                               !std::isalnum(static_cast<unsigned char>(low[pos - 1]));
            if (ok_boundary) {
                const char* start = name.c_str() + pos + key.size();
                char* end = nullptr;
                double val = std::strtod(start, &end);
                if (end != start && val > 0.0) {
                    meta.wire_radius = val;
                    meta.explicit_wire = true;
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
    return meta;
}

}  // namespace

ConductorMesh ConductorMesh::load_from_msh(const std::string& path, double default_wire_radius) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open Gmsh .msh file: " + path);
    }

    const double fallback_radius = (default_wire_radius > 0.0) ? default_wire_radius : 1e-3;
    ConductorMesh mesh;

    int version_major = 0;
    std::unordered_map<int, MshPhysicalMeta> phys_1d;
    std::unordered_map<int, int> curve_entity_to_phys;
    std::unordered_map<long long, std::size_t> node_tag_to_vid;

    struct CandidateWire {
        std::size_t v0;
        std::size_t v1;
        int phys_tag;
    };
    std::vector<CandidateWire> candidate_wires;

    std::string line;
    while (read_nonempty_line(ifs, line)) {
        if (line.rfind("$MeshFormat", 0) == 0) {
            if (!read_nonempty_line(ifs, line)) {
                throw std::runtime_error("Truncated $MeshFormat in " + path);
            }
            double version = 0.0;
            int file_type = 0, data_size = 0;
            std::istringstream iss(line);
            if (!(iss >> version >> file_type >> data_size)) {
                throw std::runtime_error("Invalid $MeshFormat line in " + path);
            }
            if (file_type != 0) {
                throw std::runtime_error(
                    "Binary Gmsh .msh is unsupported; export ASCII .msh (Mesh.Binary = 0): " + path);
            }
            version_major = static_cast<int>(version);
            if (version_major != 2 && version_major != 4) {
                throw std::runtime_error(
                    "Unsupported Gmsh .msh version (expected 2.2 or 4.1 ASCII) in " + path);
            }
            skip_msh_section(ifs, "$EndMeshFormat");
        } else if (line.rfind("$PhysicalNames", 0) == 0) {
            if (!read_nonempty_line(ifs, line)) {
                throw std::runtime_error("Truncated $PhysicalNames in " + path);
            }
            std::size_t count = std::stoull(line);
            for (std::size_t i = 0; i < count; ++i) {
                if (!read_nonempty_line(ifs, line)) {
                    throw std::runtime_error("Unexpected EOF in $PhysicalNames of " + path);
                }
                std::istringstream iss(line);
                int dim = 0, ptag = 0;
                iss >> dim >> ptag;
                std::string name;
                std::size_t q1 = line.find('"');
                std::size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
                if (q1 != std::string::npos && q2 != std::string::npos) {
                    name = line.substr(q1 + 1, q2 - q1 - 1);
                }
                if (dim == 1) {
                    phys_1d[ptag] = parse_physical_wire_metadata(dim, name);
                }
            }
            skip_msh_section(ifs, "$EndPhysicalNames");
        } else if (line.rfind("$Entities", 0) == 0) {
            if (!read_nonempty_line(ifs, line)) {
                throw std::runtime_error("Truncated $Entities in " + path);
            }
            std::size_t n_pts = 0, n_crv = 0, n_srf = 0, n_vol = 0;
            std::istringstream hdr(line);
            hdr >> n_pts >> n_crv >> n_srf >> n_vol;
            for (std::size_t i = 0; i < n_pts; ++i) {
                if (!read_nonempty_line(ifs, line)) {
                    throw std::runtime_error("Unexpected EOF in $Entities points of " + path);
                }
            }
            for (std::size_t i = 0; i < n_crv; ++i) {
                if (!read_nonempty_line(ifs, line)) {
                    throw std::runtime_error("Unexpected EOF in $Entities curves of " + path);
                }
                std::istringstream iss(line);
                int etag = 0, n_ptags = 0;
                double b0, b1, b2, b3, b4, b5;
                if (iss >> etag >> b0 >> b1 >> b2 >> b3 >> b4 >> b5 >> n_ptags) {
                    if (n_ptags > 0) {
                        int first_ptag = 0;
                        if (iss >> first_ptag) {
                            curve_entity_to_phys[etag] = first_ptag;
                        }
                    }
                }
            }
            for (std::size_t i = 0; i < n_srf + n_vol; ++i) {
                if (!read_nonempty_line(ifs, line)) {
                    throw std::runtime_error("Unexpected EOF in $Entities surfaces/volumes of " + path);
                }
            }
            skip_msh_section(ifs, "$EndEntities");
        } else if (line.rfind("$Nodes", 0) == 0) {
            if (version_major == 2) {
                if (!read_nonempty_line(ifs, line)) {
                    throw std::runtime_error("Truncated $Nodes in " + path);
                }
                std::size_t num_nodes = std::stoull(line);
                for (std::size_t i = 0; i < num_nodes; ++i) {
                    if (!read_nonempty_line(ifs, line)) {
                        throw std::runtime_error("Unexpected EOF in $Nodes of " + path);
                    }
                    long long ntag = 0;
                    double x = 0.0, y = 0.0, z = 0.0;
                    std::istringstream iss(line);
                    if (!(iss >> ntag >> x >> y >> z)) {
                        throw std::runtime_error("Malformed v2.2 node line in " + path);
                    }
                    node_tag_to_vid[ntag] = mesh.add_vertex(Vec3(x, y, z));
                }
            } else if (version_major == 4) {
                if (!read_nonempty_line(ifs, line)) {
                    throw std::runtime_error("Truncated v4.1 $Nodes in " + path);
                }
                std::size_t n_blocks = 0, num_nodes = 0;
                std::istringstream hdr(line);
                hdr >> n_blocks >> num_nodes;
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    if (!read_nonempty_line(ifs, line)) {
                        throw std::runtime_error("Unexpected EOF in v4.1 $Nodes block of " + path);
                    }
                    int edim = 0, etag = 0, param = 0;
                    std::size_t nb = 0;
                    std::istringstream bh(line);
                    bh >> edim >> etag >> param >> nb;
                    std::vector<long long> block_tags(nb);
                    for (std::size_t i = 0; i < nb; ++i) {
                        if (!read_nonempty_line(ifs, line)) {
                            throw std::runtime_error("Unexpected EOF reading node tags in " + path);
                        }
                        block_tags[i] = std::stoll(line);
                    }
                    for (std::size_t i = 0; i < nb; ++i) {
                        if (!read_nonempty_line(ifs, line)) {
                            throw std::runtime_error("Unexpected EOF reading node coords in " + path);
                        }
                        double x = 0.0, y = 0.0, z = 0.0;
                        std::istringstream ci(line);
                        if (!(ci >> x >> y >> z)) {
                            throw std::runtime_error("Malformed v4.1 node coord line in " + path);
                        }
                        node_tag_to_vid[block_tags[i]] = mesh.add_vertex(Vec3(x, y, z));
                    }
                }
            } else {
                throw std::runtime_error("$Nodes encountered before $MeshFormat in " + path);
            }
            skip_msh_section(ifs, "$EndNodes");
        } else if (line.rfind("$Elements", 0) == 0) {
            auto lookup_vid = [&](long long tag) -> std::size_t {
                auto it = node_tag_to_vid.find(tag);
                if (it == node_tag_to_vid.end()) {
                    throw std::runtime_error("Unknown Gmsh node tag " + std::to_string(tag) +
                                             " in " + path);
                }
                return it->second;
            };

            if (version_major == 2) {
                if (!read_nonempty_line(ifs, line)) {
                    throw std::runtime_error("Truncated v2.2 $Elements in " + path);
                }
                std::size_t num_elems = std::stoull(line);
                for (std::size_t i = 0; i < num_elems; ++i) {
                    if (!read_nonempty_line(ifs, line)) {
                        throw std::runtime_error("Unexpected EOF in v2.2 $Elements of " + path);
                    }
                    std::istringstream iss(line);
                    long long eid = 0;
                    int etype = 0, ntags = 0;
                    if (!(iss >> eid >> etype >> ntags)) {
                        throw std::runtime_error("Malformed v2.2 element line in " + path);
                    }
                    int ptag = 0;
                    for (int t = 0; t < ntags; ++t) {
                        int tv = 0;
                        iss >> tv;
                        if (t == 0) ptag = tv;
                    }
                    if (etype == 2) {
                        long long n0 = 0, n1 = 0, n2 = 0;
                        iss >> n0 >> n1 >> n2;
                        mesh.add_triangle(lookup_vid(n0), lookup_vid(n1), lookup_vid(n2));
                    } else if (etype == 3) {
                        long long n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                        iss >> n0 >> n1 >> n2 >> n3;
                        const std::size_t v0 = lookup_vid(n0), v1 = lookup_vid(n1);
                        const std::size_t v2 = lookup_vid(n2), v3 = lookup_vid(n3);
                        mesh.add_triangle(v0, v1, v2);
                        mesh.add_triangle(v0, v2, v3);
                    } else if (etype == 1) {
                        long long n0 = 0, n1 = 0;
                        iss >> n0 >> n1;
                        candidate_wires.push_back({lookup_vid(n0), lookup_vid(n1), ptag});
                    }
                }
            } else if (version_major == 4) {
                if (!read_nonempty_line(ifs, line)) {
                    throw std::runtime_error("Truncated v4.1 $Elements in " + path);
                }
                std::size_t n_blocks = 0, num_elems = 0;
                std::istringstream hdr(line);
                hdr >> n_blocks >> num_elems;
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    if (!read_nonempty_line(ifs, line)) {
                        throw std::runtime_error("Unexpected EOF in v4.1 $Elements block of " + path);
                    }
                    int edim = 0, etag = 0, etype = 0;
                    std::size_t nb = 0;
                    std::istringstream bh(line);
                    bh >> edim >> etag >> etype >> nb;
                    int block_ptag = 0;
                    if (edim == 1) {
                        auto it = curve_entity_to_phys.find(etag);
                        if (it != curve_entity_to_phys.end()) block_ptag = it->second;
                    }
                    for (std::size_t i = 0; i < nb; ++i) {
                        if (!read_nonempty_line(ifs, line)) {
                            throw std::runtime_error("Unexpected EOF reading v4.1 elements in " + path);
                        }
                        std::istringstream iss(line);
                        long long eid = 0;
                        iss >> eid;
                        if (etype == 2) {
                            long long n0 = 0, n1 = 0, n2 = 0;
                            iss >> n0 >> n1 >> n2;
                            mesh.add_triangle(lookup_vid(n0), lookup_vid(n1), lookup_vid(n2));
                        } else if (etype == 3) {
                            long long n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                            iss >> n0 >> n1 >> n2 >> n3;
                            const std::size_t v0 = lookup_vid(n0), v1 = lookup_vid(n1);
                            const std::size_t v2 = lookup_vid(n2), v3 = lookup_vid(n3);
                            mesh.add_triangle(v0, v1, v2);
                            mesh.add_triangle(v0, v2, v3);
                        } else if (etype == 1) {
                            long long n0 = 0, n1 = 0;
                            iss >> n0 >> n1;
                            candidate_wires.push_back({lookup_vid(n0), lookup_vid(n1), block_ptag});
                        }
                    }
                }
            }
            skip_msh_section(ifs, "$EndElements");
        } else if (!line.empty() && line[0] == '$') {
            std::istringstream iss(line.substr(1));
            std::string sec_name;
            if (iss >> sec_name) {
                skip_msh_section(ifs, "$End" + sec_name);
            }
        }
    }

    if (version_major == 0) {
        throw std::runtime_error(
            "File is not a valid Gmsh .msh mesh (missing $MeshFormat section): " + path);
    }

    // Filter candidate 1D line segments: ignore surface boundary curves that coincide
    // with triangle edges unless explicitly tagged by a wire Physical Group.
    if (!candidate_wires.empty()) {
        std::set<std::pair<std::size_t, std::size_t>> tri_edges;
        for (const auto& tri : mesh.triangles()) {
            const auto& v = tri.vertex_ids();
            for (std::size_t k = 0; k < 3; ++k) {
                std::size_t a = v[k];
                std::size_t b = v[(k + 1) % 3];
                if (a > b) std::swap(a, b);
                tri_edges.emplace(a, b);
            }
        }
        for (const auto& cw : candidate_wires) {
            double seg_r = fallback_radius;
            bool explicit_wire = false;
            auto it = phys_1d.find(cw.phys_tag);
            if (it != phys_1d.end()) {
                if (it->second.wire_radius > 0.0) seg_r = it->second.wire_radius;
                explicit_wire = it->second.explicit_wire;
            }
            std::size_t a = cw.v0, b = cw.v1;
            if (a > b) std::swap(a, b);
            if (!explicit_wire && tri_edges.count({a, b}) > 0) {
                continue;
            }
            mesh.add_wire(cw.v0, cw.v1, seg_r);
        }
    }

    mesh.weld_vertices();
    return mesh;
}

void ConductorMesh::save_to_msh(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("Cannot open output Gmsh .msh file: " + path);
    }
    ofs << std::setprecision(15);
    ofs << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n";

    std::vector<double> wire_radii;
    for (const auto& w : wires_) {
        bool found = false;
        for (double r : wire_radii) {
            if (std::abs(r - w.radius()) <= 1e-12 * (r + 1.0)) {
                found = true;
                break;
            }
        }
        if (!found) wire_radii.push_back(w.radius());
    }

    const int has_surf = triangles_.empty() ? 0 : 1;
    const int surf_ptag = static_cast<int>(wire_radii.size()) + 1;
    ofs << "$PhysicalNames\n" << (wire_radii.size() + static_cast<std::size_t>(has_surf)) << "\n";
    for (std::size_t k = 0; k < wire_radii.size(); ++k) {
        ofs << "1 " << (k + 1) << " \"wire_r=" << wire_radii[k] << "\"\n";
    }
    if (has_surf) {
        ofs << "2 " << surf_ptag << " \"PEC_surface\"\n";
    }
    ofs << "$EndPhysicalNames\n";

    ofs << "$Nodes\n" << vertices_.size() << "\n";
    for (std::size_t i = 0; i < vertices_.size(); ++i) {
        ofs << (i + 1) << " " << vertices_[i].x << " " << vertices_[i].y << " "
            << vertices_[i].z << "\n";
    }
    ofs << "$EndNodes\n";

    ofs << "$Elements\n" << (triangles_.size() + wires_.size()) << "\n";
    std::size_t eid = 1;
    for (const auto& t : triangles_) {
        const auto& v = t.vertex_ids();
        ofs << eid++ << " 2 2 " << surf_ptag << " 1 "
            << (v[0] + 1) << " " << (v[1] + 1) << " " << (v[2] + 1) << "\n";
    }
    for (const auto& w : wires_) {
        int ptag = 1;
        for (std::size_t k = 0; k < wire_radii.size(); ++k) {
            if (std::abs(wire_radii[k] - w.radius()) <= 1e-12 * (w.radius() + 1.0)) {
                ptag = static_cast<int>(k + 1);
                break;
            }
        }
        ofs << eid++ << " 1 2 " << ptag << " " << ptag << " "
            << (w.start_vertex_id() + 1) << " " << (w.end_vertex_id() + 1) << "\n";
    }
    ofs << "$EndElements\n";
}

ConductorMesh ConductorMesh::load_from_file(const std::string& path, double default_wire_radius) {
    return load_from_msh(path, default_wire_radius);
}

ConductorMesh ConductorMesh::make_rectangular_plate(double width_x, double length_y,
                                                    std::size_t nx, std::size_t ny,
                                                    double z_plane) {
    ConductorMesh mesh;
    for (std::size_t j = 0; j <= ny; ++j) {
        double y = -0.5 * length_y + length_y * static_cast<double>(j) / static_cast<double>(ny);
        for (std::size_t i = 0; i <= nx; ++i) {
            double x = -0.5 * width_x + width_x * static_cast<double>(i) / static_cast<double>(nx);
            mesh.add_vertex(Vec3(x, y, z_plane));
        }
    }
    const std::size_t stride = nx + 1;
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            std::size_t v00 = j * stride + i;
            std::size_t v10 = v00 + 1;
            std::size_t v01 = (j + 1) * stride + i;
            std::size_t v11 = v01 + 1;
            mesh.add_triangle(v00, v10, v11);
            mesh.add_triangle(v00, v11, v01);
        }
    }
    return mesh;
}

ConductorMesh ConductorMesh::make_bent_plates(double side_length, double angle_degrees,
                                              std::size_t n_along_hinge, std::size_t n_per_wing) {
    // Two square plates meeting along the x-axis hinge (y = 0, z = 0) forming angle `angle_degrees`
    // (Dissertation Section 3.6.2, Example 3-1).
    ConductorMesh mesh;
    const double rad = angle_degrees * physics::kPi / 180.0;
    const double ca = std::cos(rad);
    const double sa = std::sin(rad);

    // Wing 1 in z = 0 plane: y in [0, side_length]
    for (std::size_t j = 0; j <= n_per_wing; ++j) {
        double u = side_length * static_cast<double>(j) / static_cast<double>(n_per_wing);
        for (std::size_t i = 0; i <= n_along_hinge; ++i) {
            double x = side_length * static_cast<double>(i) / static_cast<double>(n_along_hinge);
            mesh.add_vertex(Vec3(x, u, 0.0));
        }
    }
    // Wing 2 rotated by `angle_degrees` around x-axis (shares hinge j = 0 vertices)
    const std::size_t stride = n_along_hinge + 1;
    const std::size_t wing2_offset = mesh.num_vertices();
    for (std::size_t j = 1; j <= n_per_wing; ++j) {
        double u = side_length * static_cast<double>(j) / static_cast<double>(n_per_wing);
        for (std::size_t i = 0; i <= n_along_hinge; ++i) {
            double x = side_length * static_cast<double>(i) / static_cast<double>(n_along_hinge);
            mesh.add_vertex(Vec3(x, u * ca, u * sa));
        }
    }

    auto wing1_vid = [&](std::size_t i, std::size_t j) { return j * stride + i; };
    auto wing2_vid = [&](std::size_t i, std::size_t j) {
        return (j == 0) ? i : (wing2_offset + (j - 1) * stride + i);
    };

    for (std::size_t j = 0; j < n_per_wing; ++j) {
        for (std::size_t i = 0; i < n_along_hinge; ++i) {
            mesh.add_triangle(wing1_vid(i, j), wing1_vid(i + 1, j), wing1_vid(i + 1, j + 1));
            mesh.add_triangle(wing1_vid(i, j), wing1_vid(i + 1, j + 1), wing1_vid(i, j + 1));

            mesh.add_triangle(wing2_vid(i, j), wing2_vid(i + 1, j + 1), wing2_vid(i + 1, j));
            mesh.add_triangle(wing2_vid(i, j), wing2_vid(i, j + 1), wing2_vid(i + 1, j + 1));
        }
    }
    return mesh;
}

ConductorMesh ConductorMesh::make_linear_dipole(double total_length, std::size_t n_segments,
                                                double wire_radius) {
    ConductorMesh mesh;
    for (std::size_t i = 0; i <= n_segments; ++i) {
        double z = -0.5 * total_length +
                   total_length * static_cast<double>(i) / static_cast<double>(n_segments);
        mesh.add_vertex(Vec3(0.0, 0.0, z));
    }
    for (std::size_t i = 0; i < n_segments; ++i) {
        mesh.add_wire(i, i + 1, wire_radius);
    }
    return mesh;
}

ConductorMesh ConductorMesh::make_monopole_on_plate(double plate_size, std::size_t plate_grid,
                                                    double monopole_height,
                                                    std::size_t wire_segments,
                                                    double wire_radius) {
    if (plate_grid % 2 != 0) {
        throw std::invalid_argument("make_monopole_on_plate requires even plate_grid so (0,0,0) is a vertex");
    }
    ConductorMesh mesh = make_rectangular_plate(plate_size, plate_size, plate_grid, plate_grid, 0.0);
    const std::size_t center_vid = (plate_grid / 2) * (plate_grid + 1) + (plate_grid / 2);

    std::size_t prev = center_vid;
    for (std::size_t k = 1; k <= wire_segments; ++k) {
        double z = monopole_height * static_cast<double>(k) / static_cast<double>(wire_segments);
        std::size_t curr = mesh.add_vertex(Vec3(0.0, 0.0, z));
        mesh.add_wire(prev, curr, wire_radius);
        prev = curr;
    }
    return mesh;
}

ConductorMesh ConductorMesh::make_thin_wire_helix(double radius, double pitch, double turns,
                                                  std::size_t n_segments, double wire_radius) {
    ConductorMesh mesh;
    for (std::size_t i = 0; i <= n_segments; ++i) {
        double u = static_cast<double>(i) / static_cast<double>(n_segments);
        double phi = 2.0 * physics::kPi * turns * u;
        double z = pitch * turns * u;
        mesh.add_vertex(Vec3(radius * std::cos(phi), radius * std::sin(phi), z));
    }
    for (std::size_t i = 0; i < n_segments; ++i) {
        mesh.add_wire(i, i + 1, wire_radius);
    }
    return mesh;
}

double ConductorMesh::bounding_diameter() const noexcept {
    if (vertices_.empty()) return 0.0;
    Vec3 lo = vertices_[0];
    Vec3 hi = vertices_[0];
    for (const auto& v : vertices_) {
        lo.x = std::min(lo.x, v.x);
        lo.y = std::min(lo.y, v.y);
        lo.z = std::min(lo.z, v.z);
        hi.x = std::max(hi.x, v.x);
        hi.y = std::max(hi.y, v.y);
        hi.z = std::max(hi.z, v.z);
    }
    return (hi - lo).norm();
}

}  // namespace mod_em
