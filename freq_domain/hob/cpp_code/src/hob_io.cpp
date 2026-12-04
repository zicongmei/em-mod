#include "hob_em/hob_io.hpp"
#include "hob_em/hob_quad.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace hob_em {

namespace {

std::string trim_str(const std::string& s) {
    std::size_t start = 0;
    while (start < s.size() &&
           std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    std::size_t end = s.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string to_lower(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

bool parse_bool_str(const std::string& val, bool& out) {
    const std::string v = to_lower(val);
    if (v == "1" || v == "true" || v == "yes" || v == "on") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "no" || v == "off") {
        out = false;
        return true;
    }
    return false;
}

bool parse_vec3_str(const std::string& val, Vec3& out) {
    std::string buf = val;
    for (char& ch : buf) {
        if (ch == ',') ch = ' ';
    }
    double x = 0.0, y = 0.0, z = 0.0;
    std::istringstream iss(buf);
    if (!(iss >> x >> y >> z)) return false;
    out = Vec3{EM_R(x), EM_R(y), EM_R(z)};
    return true;
}

bool parse_freq_list_str(const std::string& val, std::vector<double>& out) {
    out.clear();
    const char* p = val.c_str();
    while (*p) {
        while (*p &&
               (std::isspace(static_cast<unsigned char>(*p)) || *p == ',' ||
                *p == ';')) {
            ++p;
        }
        if (!*p) break;
        char* endp = nullptr;
        const double f = std::strtod(p, &endp);
        if (endp == p || !(f > 0.0)) return false;
        out.push_back(f);
        p = endp;
    }
    return !out.empty();
}

bool parse_backend_str(const std::string& val, HobBackend& out) {
    const std::string v = to_lower(val);
    if (v == "auto") {
        out = HobBackend::Auto;
        return true;
    }
    if (v == "cpu") {
        out = HobBackend::Cpu;
        return true;
    }
    if (v == "lapack") {
        out = HobBackend::Lapack;
        return true;
    }
    if (v == "cuda" || v == "cusolvermp") {
        out = HobBackend::Cuda;
        return true;
    }
    return false;
}

bool apply_kv(JobConfig& c, const std::string& key_raw,
              const std::string& val) {
    const std::string key = to_lower(key_raw);
    if (key == "mesh") {
        c.mesh_path = val;
    } else if (key == "weld_tol") {
        c.weld_tol = EM_R(std::stod(val));
    } else if (key == "order" || key == "hob_order") {
        const int o = std::stoi(val);
        if (o < 1 || o > kHobMaxOrder) return false;
        c.order_p = o;
        c.order_s = o;
    } else if (key == "order_p") {
        c.order_p = std::stoi(val);
        if (c.order_p < 1 || c.order_p > kHobMaxOrder) return false;
    } else if (key == "order_s") {
        c.order_s = std::stoi(val);
        if (c.order_s < 1 || c.order_s > kHobMaxOrder) return false;
    } else if (key == "k_dir") {
        return parse_vec3_str(val, c.k_dir);
    } else if (key == "e0") {
        return parse_vec3_str(val, c.E0);
    } else if (key == "r_ref") {
        return parse_vec3_str(val, c.r_ref);
    } else if (key == "waveform") {
        const std::string v = to_lower(val);
        if (v == "unit" || v == "harmonic" || v == "cw") {
            c.wave_type = HobWaveType::Unit;
        } else if (v == "gaussian") {
            c.wave_type = HobWaveType::Gaussian;
        } else {
            return false;
        }
    } else if (key == "amplitude") {
        c.amplitude = EM_R(std::stod(val));
    } else if (key == "t0") {
        c.t0 = EM_R(std::stod(val));
    } else if (key == "sigma") {
        c.sigma = EM_R(std::stod(val));
    } else if (key == "freq" || key == "freq_hz") {
        const double f = std::stod(val);
        if (!(f > 0.0)) return false;
        c.freq_start = f;
        c.freq_end = f;
        c.num_freqs = 1;
        c.has_freq_start = c.has_freq_end = c.has_num_freqs = true;
    } else if (key == "freq_start" || key == "f_start") {
        c.freq_start = std::stod(val);
        if (!(c.freq_start > 0.0)) return false;
        c.has_freq_start = true;
    } else if (key == "freq_end" || key == "f_end") {
        c.freq_end = std::stod(val);
        if (!(c.freq_end > 0.0)) return false;
        c.has_freq_end = true;
    } else if (key == "freq_step" || key == "f_step") {
        c.freq_step = std::stod(val);
        if (!(c.freq_step > 0.0)) return false;
        c.has_freq_step = true;
    } else if (key == "num_freqs" || key == "n_freqs") {
        c.num_freqs = static_cast<std::size_t>(std::stoull(val));
        if (c.num_freqs == 0) return false;
        c.has_num_freqs = true;
    } else if (key == "freq_list" || key == "freqs") {
        return parse_freq_list_str(val, c.freq_list);
    } else if (key == "quad_self_outer") {
        c.solver_cfg.quad_self_outer = std::stoi(val);
    } else if (key == "quad_self_duffy") {
        c.solver_cfg.quad_self_duffy = std::stoi(val);
    } else if (key == "quad_touch") {
        c.solver_cfg.quad_touch = std::stoi(val);
    } else if (key == "quad_near") {
        c.solver_cfg.quad_near = std::stoi(val);
    } else if (key == "quad_far") {
        c.solver_cfg.quad_far = std::stoi(val);
    } else if (key == "near_ratio") {
        c.solver_cfg.near_ratio = EM_R(std::stod(val));
    } else if (key == "solver") {
        return parse_backend_str(val, c.solver_cfg.backend);
    } else if (key == "storage" || key == "matrix_storage" || key == "mode") {
        const std::string v = to_lower(val);
        if (v == "in_core" || v == "incore") {
            c.solver_cfg.storage = HobStorageMode::InCore;
        } else if (v == "out_of_core" || v == "outofcore" || v == "ooc" ||
                   v == "disk") {
            c.solver_cfg.storage = HobStorageMode::OutOfCore;
        } else {
            return false;
        }
    } else if (key == "out_of_core" || key == "ooc") {
        bool bval = false;
        if (!parse_bool_str(val, bval)) return false;
        c.solver_cfg.storage =
            bval ? HobStorageMode::OutOfCore : HobStorageMode::InCore;
    } else if (key == "ooc_dir") {
        c.solver_cfg.ooc_dir = val;
    } else if (key == "ooc_slab_cols") {
        c.solver_cfg.ooc_slab_cols = static_cast<std::size_t>(std::stoull(val));
    } else if (key == "ooc_max_mem_gib" || key == "ooc_max_vram_gib") {
        c.solver_cfg.ooc_max_mem_gib = std::stod(val);
    } else if (key == "ooc_keep_files") {
        if (!parse_bool_str(val, c.solver_cfg.ooc_keep_files)) return false;
    } else if (key == "threads") {
        c.solver_cfg.num_threads = std::stoi(val);
    } else if (key == "verbose") {
        if (!parse_bool_str(val, c.solver_cfg.verbose)) return false;
    } else if (key == "out_freq_csv") {
        c.out_freq_csv = val;
    } else if (key == "out_current_msh") {
        c.out_current_msh = val;
    } else {
        std::fprintf(stderr, "Warning: unknown config key '%s'\n",
                     key_raw.c_str());
    }
    return true;
}

}  // namespace

JobConfig JobConfig::load_from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open config file '" + path + "'");
    }

    JobConfig cfg;
    std::string line;
    int lineno = 0;
    while (std::getline(ifs, line)) {
        ++lineno;
        const std::size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line.resize(hash_pos);
        const std::string s = trim_str(line);
        if (s.empty()) continue;

        const std::size_t eq = s.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("Malformed line " +
                                     std::to_string(lineno) + " in '" + path +
                                     "'");
        }
        const std::string key = trim_str(s.substr(0, eq));
        const std::string val = trim_str(s.substr(eq + 1));

        bool ok = false;
        try {
            ok = apply_kv(cfg, key, val);
        } catch (...) {
            ok = false;
        }
        if (!ok) {
            throw std::runtime_error("Invalid value '" + val + "' for key '" +
                                     key + "' (line " + std::to_string(lineno) +
                                     ")");
        }
    }
    return cfg;
}

std::vector<double> JobConfig::build_frequency_grid() const {
    if (!freq_list.empty()) {
        return freq_list;
    }
    if (!has_freq_start) {
        throw std::invalid_argument("Config missing frequency specification");
    }
    const double f0 = freq_start;
    const double f1 = has_freq_end ? freq_end : f0;
    if (f1 < f0) {
        throw std::invalid_argument("Config has freq_end < freq_start");
    }
    if (has_freq_step) {
        const std::size_t n =
            static_cast<std::size_t>(
                std::floor((f1 - f0) / freq_step + 1e-9)) +
            1;
        std::vector<double> arr(n);
        for (std::size_t i = 0; i < n; ++i) {
            double f = f0 + static_cast<double>(i) * freq_step;
            if (f > f1) f = f1;
            arr[i] = f;
        }
        return arr;
    }
    const std::size_t n = has_num_freqs ? num_freqs : 1;
    std::vector<double> arr(n);
    for (std::size_t i = 0; i < n; ++i) {
        arr[i] = (n == 1) ? f0
                          : (f0 + (f1 - f0) * static_cast<double>(i) /
                                      static_cast<double>(n - 1));
    }
    return arr;
}

HobSource JobConfig::build_source() const {
    HobSource src;
    src.k_hat = k_dir.normalized();
    src.E0 = E0;
    src.r_ref = r_ref;
    src.wave_type = wave_type;
    src.amplitude = amplitude;
    src.t0 = t0;
    src.sigma = sigma;
    return src;
}

HobConfig JobConfig::build_solver_config() const {
    HobConfig sc = solver_cfg;
    sc.freqs_hz = build_frequency_grid();
    return sc;
}

void HobExporter::write_weights_csv(const HobBasisSpace& basis,
                                    const HobSolution& sol,
                                    const std::string& path) {
    if (sol.I_sol.empty() || sol.freqs_hz.empty() || path.empty()) {
        throw std::invalid_argument(
            "HobExporter::write_weights_csv invalid arguments");
    }
    FILE* fp = std::fopen(path.c_str(), "w");
    if (!fp) {
        throw std::runtime_error("Cannot open CSV output '" + path + "'");
    }

    const std::size_t N = sol.num_basis;
    const std::size_t nf = sol.num_freqs;

    std::fprintf(
        fp, "# em-hob Sarkar Higher-Order Basis frequency-domain currents\n");
    std::fprintf(
        fp,
        "# precision=%s num_basis=%zu num_quads=%zu num_edge=%zu "
        "num_interior=%zu max_order=%d num_freqs=%zu backend=%s\n",
        sol.precision_used.empty() ? kRealName : sol.precision_used.c_str(), N,
        basis.num_quads(), basis.num_edge_basis(), basis.num_interior_basis(),
        basis.max_order(), nf,
        sol.backend_used.empty() ? "unknown" : sol.backend_used.c_str());
    std::fprintf(fp, "# freqs_hz=");
    for (std::size_t fi = 0; fi < nf; ++fi) {
        std::fprintf(fp, "%s%.17g", (fi == 0 ? "" : ","), sol.freqs_hz[fi]);
    }
    std::fprintf(fp, "\n");

    std::fprintf(
        fp, "basis_idx,kind,quad_a,quad_b,i_long,j_trans,pos_x,pos_y,pos_z");
    for (std::size_t fi = 0; fi < nf; ++fi) {
        std::fprintf(fp, ",re_f%zu,im_f%zu", fi, fi);
    }
    std::fprintf(fp, "\n");

    const auto& meta = basis.meta();
    for (std::size_t n = 0; n < N; ++n) {
        const BasisMeta& m = meta[n];
        const char* kstr =
            (m.kind == HobBasisKind::Edge) ? "EDGE" : "INTERIOR";
        std::fprintf(fp,
                     "%zu,%s,%d,%d,%u,%u," EM_REAL_FMT_SHORT
                     "," EM_REAL_FMT_SHORT "," EM_REAL_FMT_SHORT,
                     n, kstr, m.quad_a, m.quad_b,
                     static_cast<unsigned>(m.i_long),
                     static_cast<unsigned>(m.j_trans),
                     static_cast<double>(m.pos.x), static_cast<double>(m.pos.y),
                     static_cast<double>(m.pos.z));
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const Complex val = sol.I_sol[fi * N + n];
            std::fprintf(fp, "," EM_REAL_FMT "," EM_REAL_FMT,
                         static_cast<double>(val.real()),
                         static_cast<double>(val.imag()));
        }
        std::fprintf(fp, "\n");
    }

    std::fclose(fp);
}

void HobExporter::write_current_msh(const QuadMesh& mesh,
                                    const HobBasisSpace& basis,
                                    const HobSolution& sol,
                                    const std::string& path) {
    if (sol.I_sol.empty() || path.empty()) {
        throw std::invalid_argument(
            "HobExporter::write_current_msh invalid arguments");
    }
    const std::size_t nq = mesh.num_quads();
    const std::size_t nf = sol.num_freqs;

    std::vector<double> mags(nf * nq, 0.0);
    double peak_global = 0.0;
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const std::vector<Complex> J =
            HobEfieSolver::eval_centroid_currents(mesh, basis, sol, fi);
        for (std::size_t q = 0; q < nq; ++q) {
            const double m = std::sqrt(static_cast<double>(
                abs2(J[3 * q + 0]) + abs2(J[3 * q + 1]) + abs2(J[3 * q + 2])));
            mags[fi * nq + q] = m;
            if (m > peak_global) peak_global = m;
        }
    }

    FILE* fp = std::fopen(path.c_str(), "w");
    if (!fp) {
        throw std::runtime_error("Cannot open Gmsh output '" + path + "'");
    }

    const auto& verts = mesh.verts();
    const auto& quads = mesh.quads();

    std::fprintf(fp, "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n");
    std::fprintf(fp, "$Nodes\n%zu\n", verts.size());
    for (std::size_t i = 0; i < verts.size(); ++i) {
        std::fprintf(fp, "%zu %.12g %.12g %.12g\n", i + 1,
                     static_cast<double>(verts[i].x),
                     static_cast<double>(verts[i].y),
                     static_cast<double>(verts[i].z));
    }
    std::fprintf(fp, "$EndNodes\n");
    std::fprintf(fp, "$Elements\n%zu\n", nq);
    for (std::size_t q = 0; q < nq; ++q) {
        std::fprintf(fp, "%zu 3 2 1 1 %d %d %d %d\n", q + 1, quads[q].v[0] + 1,
                     quads[q].v[1] + 1, quads[q].v[2] + 1, quads[q].v[3] + 1);
    }
    std::fprintf(fp, "$EndElements\n");

    const double floor_db =
        (peak_global > 0.0) ? (20.0 * std::log10(peak_global) - 60.0) : -60.0;
    const double floor_amp = (peak_global > 0.0) ? (peak_global * 1e-3) : 0.0;

    for (std::size_t fi = 0; fi < nf; ++fi) {
        std::fprintf(fp,
                     "$ElementData\n1\n\"|J_surface(f)| (dB A/m)\"\n"
                     "1\n%.15g\n3\n%zu\n1\n%zu\n",
                     sol.freqs_hz[fi], fi, nq);
        for (std::size_t q = 0; q < nq; ++q) {
            const double v = mags[fi * nq + q];
            const double db =
                (v > floor_amp && v > 0.0) ? (20.0 * std::log10(v)) : floor_db;
            std::fprintf(fp, "%zu %.8g\n", q + 1, db);
        }
        std::fprintf(fp, "$EndElementData\n");
    }

    std::fclose(fp);
}

}  // namespace hob_em
