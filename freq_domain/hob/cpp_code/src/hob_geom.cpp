#include "hob_em/hob_geom.hpp"
#include "hob_em/hob_quad.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hob_em {

namespace {

struct RawNode {
    int tag;
    double x;
    double y;
    double z;
};

struct WeldItem {
    std::size_t idx;
    double x;
    double y;
    double z;
};

int find_node_index(const std::vector<RawNode>& nodes, int tag) {
    auto it = std::lower_bound(
        nodes.begin(), nodes.end(), tag,
        [](const RawNode& n, int t) { return n.tag < t; });
    if (it != nodes.end() && it->tag == tag) {
        return static_cast<int>(it - nodes.begin());
    }
    return -1;
}

char* trim_ws(char* s) {
    while (*s && std::isspace(static_cast<unsigned char>(*s))) ++s;
    std::size_t len = std::strlen(s);
    while (len > 0 && std::isspace(static_cast<unsigned char>(s[len - 1]))) {
        s[--len] = '\0';
    }
    return s;
}

bool ends_with_ci(const std::string& str, const std::string& suffix) {
    if (str.size() < suffix.size()) return false;
    const std::size_t off = str.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(str[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

QuadMesh load_obj_mesh(const std::string& obj_path, Real weld_tol) {
    std::ifstream ifs(obj_path);
    if (!ifs) {
        throw std::runtime_error("Cannot open OBJ mesh '" + obj_path + "'");
    }

    std::vector<Vec3> verts;
    std::vector<std::array<int, 4>> quads;
    std::size_t skipped_non_quad = 0;

    std::string line;
    while (std::getline(ifs, line)) {
        const std::size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line.resize(hash_pos);
        std::istringstream iss(line);
        std::string tok;
        if (!(iss >> tok)) continue;

        if (tok == "v") {
            double x = 0.0, y = 0.0, z = 0.0;
            if (iss >> x >> y >> z) {
                verts.emplace_back(EM_R(x), EM_R(y), EM_R(z));
            }
        } else if (tok == "f") {
            std::vector<int> fv;
            std::string ftok;
            while (iss >> ftok) {
                const std::size_t slash = ftok.find('/');
                const std::string vstr =
                    (slash == std::string::npos) ? ftok : ftok.substr(0, slash);
                if (vstr.empty()) continue;
                int raw_idx = 0;
                try {
                    raw_idx = std::stoi(vstr);
                } catch (...) {
                    fv.clear();
                    break;
                }
                int idx = -1;
                if (raw_idx > 0) {
                    idx = raw_idx - 1;
                } else if (raw_idx < 0) {
                    idx = static_cast<int>(verts.size()) + raw_idx;
                }
                if (idx >= 0 && static_cast<std::size_t>(idx) < verts.size()) {
                    fv.push_back(idx);
                }
            }
            if (fv.size() == 4) {
                quads.push_back({fv[0], fv[1], fv[2], fv[3]});
            } else if (fv.size() >= 3) {
                ++skipped_non_quad;
            }
        }
    }

    if (quads.empty()) {
        throw std::runtime_error(
            "OBJ mesh '" + obj_path +
            "' contains 0 quadrilateral faces (skipped " +
            std::to_string(skipped_non_quad) +
            " non-quad faces). HOB solver requires an all-quad mesh.");
    }
    if (skipped_non_quad > 0) {
        std::fprintf(stderr,
                     "Warning: '%s' contains %zu non-quad faces (ignored; "
                     "HOB solver requires a 100%% quad mesh).\n",
                     obj_path.c_str(), skipped_non_quad);
    }

    return QuadMesh::build(verts, quads, weld_tol);
}

QuadMesh load_msh_mesh(const std::string& msh_path, Real weld_tol) {
    FILE* fp = std::fopen(msh_path.c_str(), "r");
    if (!fp) {
        throw std::runtime_error("Cannot open Gmsh mesh '" + msh_path + "'");
    }

    struct FileCloser {
        FILE* f;
        ~FileCloser() {
            if (f) std::fclose(f);
        }
    } closer{fp};

    std::vector<RawNode> nodes;
    std::vector<std::array<int, 4>> quads;
    std::size_t skipped_tris = 0;

    double msh_ver = 0.0;
    char line[1024];

    while (std::fgets(line, sizeof(line), fp)) {
        char* s = trim_ws(line);
        if (std::strcmp(s, "$MeshFormat") == 0) {
            if (std::fgets(line, sizeof(line), fp)) {
                int ftype = 0, dsize = 0;
                if (std::sscanf(line, "%lf %d %d", &msh_ver, &ftype, &dsize) < 1 ||
                    ftype != 0) {
                    throw std::runtime_error(
                        "Only ASCII Gmsh .msh is supported: '" + msh_path + "'");
                }
            }
        } else if (std::strcmp(s, "$Nodes") == 0) {
            if (msh_ver >= 4.0) {
                std::size_t num_blocks = 0, total_n = 0;
                long min_t = 0, max_t = 0;
                if (!std::fgets(line, sizeof(line), fp) ||
                    std::sscanf(line, "%zu %zu %ld %ld", &num_blocks, &total_n,
                                &min_t, &max_t) < 2) {
                    throw std::runtime_error("Malformed $Nodes header in '" +
                                             msh_path + "'");
                }
                nodes.reserve(total_n);
                for (std::size_t b = 0; b < num_blocks; ++b) {
                    int edim = 0, etag = 0, param = 0;
                    std::size_t nb = 0;
                    if (!std::fgets(line, sizeof(line), fp) ||
                        std::sscanf(line, "%d %d %d %zu", &edim, &etag, &param,
                                    &nb) != 4) {
                        throw std::runtime_error("Malformed $Nodes block in '" +
                                                 msh_path + "'");
                    }
                    std::vector<int> tags(nb);
                    for (std::size_t k = 0; k < nb; ++k) {
                        if (std::fscanf(fp, "%d", &tags[k]) != 1) {
                            throw std::runtime_error(
                                "Malformed node tag in '" + msh_path + "'");
                        }
                    }
                    for (std::size_t k = 0; k < nb; ++k) {
                        double x = 0.0, y = 0.0, z = 0.0;
                        if (std::fscanf(fp, "%lf %lf %lf", &x, &y, &z) != 3) {
                            throw std::runtime_error(
                                "Malformed node coords in '" + msh_path + "'");
                        }
                        nodes.push_back(RawNode{tags[k], x, y, z});
                    }
                    if (std::fgets(line, sizeof(line), fp) == nullptr) break;
                }
            } else {
                std::size_t total_n = 0;
                if (!std::fgets(line, sizeof(line), fp) ||
                    std::sscanf(line, "%zu", &total_n) != 1) {
                    throw std::runtime_error("Malformed v2 $Nodes header in '" +
                                             msh_path + "'");
                }
                nodes.reserve(total_n);
                for (std::size_t k = 0; k < total_n; ++k) {
                    int tag = 0;
                    double x = 0.0, y = 0.0, z = 0.0;
                    if (!std::fgets(line, sizeof(line), fp) ||
                        std::sscanf(line, "%d %lf %lf %lf", &tag, &x, &y, &z) !=
                            4) {
                        throw std::runtime_error("Malformed v2 node line in '" +
                                                 msh_path + "'");
                    }
                    nodes.push_back(RawNode{tag, x, y, z});
                }
            }
            std::sort(nodes.begin(), nodes.end(),
                      [](const RawNode& a, const RawNode& b) {
                          return a.tag < b.tag;
                      });
        } else if (std::strcmp(s, "$Elements") == 0) {
            if (msh_ver >= 4.0) {
                std::size_t num_blocks = 0, total_e = 0;
                long min_t = 0, max_t = 0;
                if (!std::fgets(line, sizeof(line), fp) ||
                    std::sscanf(line, "%zu %zu %ld %ld", &num_blocks, &total_e,
                                &min_t, &max_t) < 2) {
                    throw std::runtime_error("Malformed $Elements header in '" +
                                             msh_path + "'");
                }
                for (std::size_t b = 0; b < num_blocks; ++b) {
                    int edim = 0, etag = 0, etype = 0;
                    std::size_t ne = 0;
                    if (!std::fgets(line, sizeof(line), fp) ||
                        std::sscanf(line, "%d %d %d %zu", &edim, &etag, &etype,
                                    &ne) != 4) {
                        throw std::runtime_error(
                            "Malformed $Elements block in '" + msh_path + "'");
                    }
                    for (std::size_t k = 0; k < ne; ++k) {
                        if (!std::fgets(line, sizeof(line), fp)) break;
                        if (etype == 3) {
                            int et = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                            if (std::sscanf(line, "%d %d %d %d %d", &et, &n0,
                                            &n1, &n2, &n3) == 5) {
                                const int i0 = find_node_index(nodes, n0);
                                const int i1 = find_node_index(nodes, n1);
                                const int i2 = find_node_index(nodes, n2);
                                const int i3 = find_node_index(nodes, n3);
                                if (i0 >= 0 && i1 >= 0 && i2 >= 0 && i3 >= 0) {
                                    quads.push_back({i0, i1, i2, i3});
                                }
                            }
                        } else if (etype == 2) {
                            ++skipped_tris;
                        }
                    }
                }
            } else {
                std::size_t total_e = 0;
                if (!std::fgets(line, sizeof(line), fp) ||
                    std::sscanf(line, "%zu", &total_e) != 1) {
                    throw std::runtime_error(
                        "Malformed v2 $Elements header in '" + msh_path + "'");
                }
                for (std::size_t k = 0; k < total_e; ++k) {
                    if (!std::fgets(line, sizeof(line), fp)) break;
                    int et = 0, etype = 0, ntags = 0;
                    const char* p = line;
                    int consumed = 0;
                    if (std::sscanf(p, "%d %d %d%n", &et, &etype, &ntags,
                                    &consumed) != 3) {
                        continue;
                    }
                    p += consumed;
                    for (int t = 0; t < ntags; ++t) {
                        int dummy = 0;
                        if (std::sscanf(p, "%d%n", &dummy, &consumed) != 1) {
                            break;
                        }
                        p += consumed;
                    }
                    if (etype == 3) {
                        int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                        if (std::sscanf(p, "%d %d %d %d", &n0, &n1, &n2, &n3) ==
                            4) {
                            const int i0 = find_node_index(nodes, n0);
                            const int i1 = find_node_index(nodes, n1);
                            const int i2 = find_node_index(nodes, n2);
                            const int i3 = find_node_index(nodes, n3);
                            if (i0 >= 0 && i1 >= 0 && i2 >= 0 && i3 >= 0) {
                                quads.push_back({i0, i1, i2, i3});
                            }
                        }
                    } else if (etype == 2) {
                        ++skipped_tris;
                    }
                }
            }
        }
    }

    if (quads.empty()) {
        throw std::runtime_error(
            "Mesh '" + msh_path +
            "' contains 0 quadrilateral elements (elemType=3, skipped " +
            std::to_string(skipped_tris) +
            " triangles). HOB solver requires an all-quad mesh.");
    }
    if (skipped_tris > 0) {
        std::fprintf(stderr,
                     "Warning: '%s' contains %zu triangle elements (ignored; "
                     "recombine/subdivide in Gmsh for a 100%% quad mesh).\n",
                     msh_path.c_str(), skipped_tris);
    }

    std::vector<Vec3> verts(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        verts[i] = Vec3{EM_R(nodes[i].x), EM_R(nodes[i].y), EM_R(nodes[i].z)};
    }
    return QuadMesh::build(verts, quads, weld_tol);
}

}  // namespace

QuadMesh QuadMesh::build(const std::vector<Vec3>& raw_verts,
                         const std::vector<std::array<int, 4>>& raw_quads,
                         Real weld_tol) {
    if (raw_verts.empty() || raw_quads.empty()) {
        throw std::invalid_argument(
            "QuadMesh::build requires non-empty vertices and quads");
    }

    const std::size_t num_verts = raw_verts.size();
    std::vector<int> vmap(num_verts, -1);
    std::vector<Vec3> new_verts;
    new_verts.reserve(num_verts);

    if (weld_tol > EM_R(0.0)) {
        std::vector<WeldItem> items(num_verts);
        for (std::size_t i = 0; i < num_verts; ++i) {
            items[i] = WeldItem{i, static_cast<double>(raw_verts[i].x),
                                static_cast<double>(raw_verts[i].y),
                                static_cast<double>(raw_verts[i].z)};
        }
        std::sort(items.begin(), items.end(),
                  [](const WeldItem& a, const WeldItem& b) {
                      if (a.x != b.x) return a.x < b.x;
                      if (a.y != b.y) return a.y < b.y;
                      if (a.z != b.z) return a.z < b.z;
                      return a.idx < b.idx;
                  });
        const double tol = static_cast<double>(weld_tol);
        const double tol2 = tol * tol;
        for (std::size_t i = 0; i < num_verts; ++i) {
            if (vmap[items[i].idx] >= 0) continue;
            const int id = static_cast<int>(new_verts.size());
            new_verts.push_back(raw_verts[items[i].idx]);
            vmap[items[i].idx] = id;
            for (std::size_t j = i + 1; j < num_verts; ++j) {
                if (items[j].x - items[i].x > tol) break;
                if (vmap[items[j].idx] >= 0) continue;
                const double dx = items[j].x - items[i].x;
                const double dy = items[j].y - items[i].y;
                const double dz = items[j].z - items[i].z;
                if (dx * dx + dy * dy + dz * dz <= tol2) {
                    vmap[items[j].idx] = id;
                }
            }
        }
    } else {
        new_verts = raw_verts;
        for (std::size_t i = 0; i < num_verts; ++i) {
            vmap[i] = static_cast<int>(i);
        }
    }

    const GaussLegendre1D gl2 = GaussLegendre1D::create(2);

    QuadMesh out;
    out.verts_ = std::move(new_verts);
    out.quads_.reserve(raw_quads.size());

    double tot_area = 0.0;
    double sum_edge = 0.0;
    double max_edge = 0.0;

    for (const auto& rq : raw_quads) {
        std::array<int, 4> qv{};
        bool ok = true;
        for (int k = 0; k < 4; ++k) {
            const int raw = rq[static_cast<std::size_t>(k)];
            if (raw < 0 || static_cast<std::size_t>(raw) >= num_verts) {
                ok = false;
                break;
            }
            qv[static_cast<std::size_t>(k)] =
                vmap[static_cast<std::size_t>(raw)];
        }
        if (!ok) continue;
        if (qv[0] == qv[1] || qv[0] == qv[2] || qv[0] == qv[3] ||
            qv[1] == qv[2] || qv[1] == qv[3] || qv[2] == qv[3]) {
            continue;
        }

        QuadPatch qp;
        qp.v = qv;

        const Vec3 r0 = out.verts_[static_cast<std::size_t>(qv[0])];
        const Vec3 r1 = out.verts_[static_cast<std::size_t>(qv[1])];
        const Vec3 r2 = out.verts_[static_cast<std::size_t>(qv[2])];
        const Vec3 r3 = out.verts_[static_cast<std::size_t>(qv[3])];

        qp.rc = ((r0 + r1) + (r2 + r3)) * EM_R(0.25);
        qp.rp = ((r1 + r2) - (r0 + r3)) * EM_R(0.25);
        qp.rs = ((r2 + r3) - (r0 + r1)) * EM_R(0.25);
        qp.rps = ((r0 + r2) - (r1 + r3)) * EM_R(0.25);
        qp.centroid = qp.rc;

        // Exact area via 2x2 Gauss-Legendre integration of |a_p x a_s|
        double area = 0.0;
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                const Vec3 ap = qp.ap(gl2.x[static_cast<std::size_t>(b)]);
                const Vec3 as = qp.as(gl2.x[static_cast<std::size_t>(a)]);
                area += static_cast<double>(gl2.w[static_cast<std::size_t>(a)] *
                                            gl2.w[static_cast<std::size_t>(b)] *
                                            ap.cross(as).norm());
            }
        }
        if (!(area > 1e-18)) continue;
        qp.area = EM_R(area);
        tot_area += area;

        qp.edge_len[0] = r0.dist(r1);
        qp.edge_len[1] = r1.dist(r2);
        qp.edge_len[2] = r2.dist(r3);
        qp.edge_len[3] = r3.dist(r0);
        const Real d02 = r0.dist(r2);
        const Real d13 = r1.dist(r3);
        Real hm = (d02 > d13) ? d02 : d13;
        for (int e = 0; e < 4; ++e) {
            const Real el_r = qp.edge_len[static_cast<std::size_t>(e)];
            const double el = static_cast<double>(el_r);
            sum_edge += el;
            if (el > max_edge) max_edge = el;
            if (el_r > hm) hm = el_r;
        }
        qp.h_max = hm;
        out.quads_.push_back(qp);
    }

    if (out.quads_.empty()) {
        throw std::runtime_error("QuadMesh::build produced 0 valid quads");
    }

    out.total_area_ = EM_R(tot_area);
    out.max_edge_ = EM_R(max_edge);
    out.avg_edge_ =
        EM_R(sum_edge / (4.0 * static_cast<double>(out.quads_.size())));
    return out;
}

QuadMesh QuadMesh::load(const std::string& path, Real weld_tol) {
    if (path.empty()) {
        throw std::invalid_argument("QuadMesh::load requires non-empty path");
    }
    if (ends_with_ci(path, ".obj")) {
        return load_obj_mesh(path, weld_tol);
    }
    return load_msh_mesh(path, weld_tol);
}

}  // namespace hob_em
