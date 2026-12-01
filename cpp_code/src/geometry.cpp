#include "mod_em/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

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

int parse_obj_index(const std::string& token, std::size_t num_verts) {
    std::size_t slash = token.find('/');
    int idx = std::stoi(slash == std::string::npos ? token : token.substr(0, slash));
    if (idx < 0) {
        return static_cast<int>(num_verts) + idx;
    }
    return idx - 1;
}

}  // namespace

ConductorMesh ConductorMesh::load_from_file(const std::string& path, double default_wire_radius) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open mesh file: " + path);
    }

    ConductorMesh mesh;
    double active_wire_radius = default_wire_radius;

    // Detect .geo/.tri header format vs Wavefront .obj
    std::string ext;
    std::size_t dot_pos = path.rfind('.');
    if (dot_pos != std::string::npos) {
        ext = path.substr(dot_pos);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    if (ext == ".geo" || ext == ".tri") {
        std::size_t nv = 0, nt = 0, nw = 0;
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            if (iss >> nv >> nt) {
                if (!(iss >> nw)) nw = 0;
                break;
            }
        }
        for (std::size_t i = 0; i < nv; ++i) {
            while (std::getline(ifs, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream iss(line);
                double x, y, z;
                if (iss >> x >> y >> z) {
                    mesh.add_vertex(Vec3(x, y, z));
                    break;
                }
            }
        }
        for (std::size_t i = 0; i < nt; ++i) {
            while (std::getline(ifs, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream iss(line);
                std::size_t a, b, c;
                if (iss >> a >> b >> c) {
                    mesh.add_triangle(a, b, c);
                    break;
                }
            }
        }
        for (std::size_t i = 0; i < nw; ++i) {
            while (std::getline(ifs, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream iss(line);
                std::size_t a, b;
                double r = default_wire_radius;
                if (iss >> a >> b) {
                    iss >> r;
                    mesh.add_wire(a, b, r);
                    break;
                }
            }
        }
        mesh.weld_vertices();
        return mesh;
    }

    // Wavefront .obj parser supporting v, f (triangulated fan for polygons),
    // l (polyline chains -> wire segments), and `# wire_radius <val>` directives.
    std::string line;
    while (std::getline(ifs, line)) {
        std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        std::string trimmed = line.substr(first);

        if (trimmed[0] == '#') {
            std::istringstream css(trimmed.substr(1));
            std::string key;
            double r_val = 0.0;
            if ((css >> key >> r_val) && key == "wire_radius" && r_val > 0.0) {
                active_wire_radius = r_val;
            }
            continue;
        }

        std::istringstream iss(trimmed);
        std::string tag;
        iss >> tag;

        if (tag == "v") {
            double x = 0.0, y = 0.0, z = 0.0;
            if (iss >> x >> y >> z) {
                mesh.add_vertex(Vec3(x, y, z));
            }
        } else if (tag == "f") {
            std::vector<std::size_t> poly;
            std::string tok;
            while (iss >> tok) {
                int idx = parse_obj_index(tok, mesh.num_vertices());
                if (idx < 0 || static_cast<std::size_t>(idx) >= mesh.num_vertices()) {
                    throw std::runtime_error("OBJ face vertex index out of range in " + path);
                }
                poly.push_back(static_cast<std::size_t>(idx));
            }
            for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                mesh.add_triangle(poly[0], poly[k], poly[k + 1]);
            }
        } else if (tag == "l") {
            std::vector<std::size_t> chain;
            std::string tok;
            while (iss >> tok) {
                int idx = parse_obj_index(tok, mesh.num_vertices());
                if (idx < 0 || static_cast<std::size_t>(idx) >= mesh.num_vertices()) {
                    throw std::runtime_error("OBJ line vertex index out of range in " + path);
                }
                chain.push_back(static_cast<std::size_t>(idx));
            }
            for (std::size_t k = 0; k + 1 < chain.size(); ++k) {
                mesh.add_wire(chain[k], chain[k + 1], active_wire_radius);
            }
        }
    }

    mesh.weld_vertices();
    return mesh;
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
