#include "fd_em/fd_io.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fd_em {

namespace {

std::string trim_copy(const std::string& s) {
    const std::size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const std::size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

Vec3 parse_vec3(const std::string& val, const std::string& key) {
    std::string buf = val;
    for (char& ch : buf) {
        if (ch == ',') ch = ' ';
    }
    std::istringstream iss(buf);
    double x = 0.0, y = 0.0, z = 0.0;
    if (!(iss >> x >> y >> z)) {
        throw std::runtime_error("Invalid 3D vector '" + val + "' for key '" +
                                 key + "'");
    }
    return Vec3{EM_R(x), EM_R(y), EM_R(z)};
}

std::vector<double> parse_freq_list(const std::string& val) {
    std::string buf = val;
    for (char& ch : buf) {
        if (ch == ',' || ch == ';') ch = ' ';
    }
    std::istringstream iss(buf);
    std::vector<double> out;
    double f = 0.0;
    while (iss >> f) {
        if (!(f > 0.0)) {
            throw std::runtime_error("Non-positive frequency in freq_list");
        }
        out.push_back(f);
    }
    if (out.empty()) {
        throw std::runtime_error("Empty frequency list");
    }
    return out;
}

SolverBackend parse_backend(const std::string& val) {
    const std::string low = to_lower_copy(val);
    if (low == "auto") return SolverBackend::Auto;
    if (low == "cpu") return SolverBackend::Cpu;
    if (low == "lapack") return SolverBackend::Lapack;
    if (low == "cuda" || low == "cusolvermp") return SolverBackend::Cuda;
    throw std::runtime_error("Invalid solver backend '" + val + "'");
}

const char* basis_type_str(BasisType t) noexcept {
    switch (t) {
        case BasisType::Rwg: return "RWG";
        case BasisType::Wire: return "WIRE";
        case BasisType::Junction: return "JUNCTION";
    }
    return "UNKNOWN";
}

}  // namespace

JobConfig JobConfig::load_from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open config file: " + path);
    }

    JobConfig c;
    c.solver_cfg.verbose = true;

    std::string line;
    int lineno = 0;
    while (std::getline(ifs, line)) {
        ++lineno;
        const std::size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) {
            line.erase(hash_pos);
        }
        const std::string s = trim_copy(line);
        if (s.empty()) continue;

        const std::size_t eq = s.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("Malformed line " + std::to_string(lineno) +
                                     " in '" + path + "'");
        }

        const std::string key = to_lower_copy(trim_copy(s.substr(0, eq)));
        const std::string val = trim_copy(s.substr(eq + 1));
        const std::string low_val = to_lower_copy(val);

        if (key == "mesh") {
            c.mesh_path = val;
        } else if (key == "wire_radius") {
            c.wire_radius = EM_R(std::stod(val));
        } else if (key == "weld_tol") {
            c.weld_tol = EM_R(std::stod(val));
        } else if (key == "source") {
            if (low_val == "plane_wave") c.src_type = SourceType::PlaneWave;
            else if (low_val == "wire_voltage") c.src_type = SourceType::WireVoltage;
            else throw std::runtime_error("Invalid source '" + val + "'");
        } else if (key == "k_dir") {
            c.k_dir = parse_vec3(val, key);
        } else if (key == "e0") {
            c.E0 = parse_vec3(val, key);
        } else if (key == "r_ref") {
            c.r_ref = parse_vec3(val, key);
        } else if (key == "port_basis" || key == "port_index") {
            c.port_basis_idx = std::stoi(val);
        } else if (key == "port_pos") {
            c.has_port_pos = true;
            c.port_pos = parse_vec3(val, key);
        } else if (key == "port_weight") {
            c.port_weight = EM_R(std::stod(val));
        } else if (key == "port_len") {
            c.port_len = EM_R(std::stod(val));
        } else if (key == "port_dir") {
            c.port_dir = parse_vec3(val, key);
        } else if (key == "waveform") {
            if (low_val == "unit" || low_val == "harmonic" || low_val == "cw") {
                c.wave_type = WaveType::Unit;
            } else if (low_val == "gaussian") {
                c.wave_type = WaveType::Gaussian;
            } else {
                throw std::runtime_error("Invalid waveform '" + val + "'");
            }
        } else if (key == "amplitude") {
            c.amplitude = EM_R(std::stod(val));
        } else if (key == "t0") {
            c.t0 = EM_R(std::stod(val));
        } else if (key == "sigma") {
            c.sigma = EM_R(std::stod(val));
        } else if (key == "freq" || key == "freq_hz") {
            const double f = std::stod(val);
            if (!(f > 0.0)) throw std::runtime_error("freq must be > 0");
            c.freq_start = f;
            c.freq_end = f;
            c.num_freqs = 1;
            c.has_freq_start = true;
            c.has_freq_end = true;
            c.has_num_freqs = true;
        } else if (key == "freq_start" || key == "f_start") {
            c.freq_start = std::stod(val);
            if (!(c.freq_start > 0.0)) {
                throw std::runtime_error("freq_start must be > 0");
            }
            c.has_freq_start = true;
        } else if (key == "freq_end" || key == "f_end") {
            c.freq_end = std::stod(val);
            if (!(c.freq_end > 0.0)) {
                throw std::runtime_error("freq_end must be > 0");
            }
            c.has_freq_end = true;
        } else if (key == "freq_step" || key == "f_step") {
            c.freq_step = std::stod(val);
            if (!(c.freq_step > 0.0)) {
                throw std::runtime_error("freq_step must be > 0");
            }
            c.has_freq_step = true;
        } else if (key == "num_freqs" || key == "n_freqs") {
            c.num_freqs = static_cast<std::size_t>(std::stoull(val));
            if (c.num_freqs == 0) {
                throw std::runtime_error("num_freqs must be > 0");
            }
            c.has_num_freqs = true;
        } else if (key == "freq_list" || key == "freqs") {
            c.freq_list = parse_freq_list(val);
        } else if (key == "quad_tri_near") {
            c.solver_cfg.quad_tri_near = std::stoi(val);
        } else if (key == "quad_tri_mid") {
            c.solver_cfg.quad_tri_mid = std::stoi(val);
        } else if (key == "quad_tri_far") {
            c.solver_cfg.quad_tri_far = std::stoi(val);
        } else if (key == "near_ratio") {
            c.solver_cfg.near_ratio = EM_R(std::stod(val));
        } else if (key == "mid_ratio") {
            c.solver_cfg.mid_ratio = EM_R(std::stod(val));
        } else if (key == "quad_wire_near") {
            c.solver_cfg.quad_wire_near = std::stoi(val);
        } else if (key == "quad_wire_far") {
            c.solver_cfg.quad_wire_far = std::stoi(val);
        } else if (key == "quad_junc_duffy") {
            c.solver_cfg.quad_junc_duffy = std::stoi(val);
        } else if (key == "solver") {
            c.solver_cfg.backend = parse_backend(val);
        } else if (key == "threads") {
            c.solver_cfg.num_threads = std::stoi(val);
        } else if (key == "verbose") {
            if (low_val == "1" || low_val == "true" || low_val == "yes" ||
                low_val == "on") {
                c.solver_cfg.verbose = true;
            } else if (low_val == "0" || low_val == "false" ||
                       low_val == "no" || low_val == "off") {
                c.solver_cfg.verbose = false;
            } else {
                throw std::runtime_error("Invalid verbose value '" + val + "'");
            }
        } else if (key == "out_freq_csv") {
            c.out_freq_csv = val;
        } else {
            std::fprintf(stderr, "Warning: unknown config key '%s'\n",
                         key.c_str());
        }
    }

    return c;
}

std::vector<double> JobConfig::build_frequency_grid() const {
    if (!freq_list.empty()) {
        return freq_list;
    }
    if (!has_freq_start) {
        throw std::runtime_error(
            "Config must specify a valid frequency range "
            "(freq_start/freq_end/num_freqs, freq_step, or freq_list)");
    }
    const double f0 = freq_start;
    const double f1 = has_freq_end ? freq_end : f0;
    if (f1 < f0) {
        throw std::runtime_error("freq_end must be >= freq_start");
    }

    if (has_freq_step) {
        const double span = f1 - f0;
        const std::size_t n =
            static_cast<std::size_t>(std::floor(span / freq_step + 1e-9)) + 1;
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
        arr[i] = (n == 1)
                     ? f0
                     : (f0 + (f1 - f0) * static_cast<double>(i) /
                                 static_cast<double>(n - 1));
    }
    return arr;
}

FdSource JobConfig::build_source(const BasisSpace& basis) const {
    FdSource src;
    src.type = src_type;
    src.k_hat = k_dir.normalized();
    src.E0 = E0;
    src.r_ref = r_ref;
    src.port_basis_idx = port_basis_idx;
    src.port_weight = port_weight;
    src.wave_type = wave_type;
    src.amplitude = amplitude;
    src.t0 = t0;
    src.sigma = sigma;

    if (src.type == SourceType::WireVoltage) {
        if (src.port_basis_idx < 0 && has_port_pos) {
            src.port_basis_idx = basis.find_nearest_wire_port(port_pos);
        }
        if (src.port_basis_idx < static_cast<int>(basis.num_rwg()) ||
            static_cast<std::size_t>(src.port_basis_idx) >= basis.num_total()) {
            throw std::runtime_error(
                "wire_voltage source requires a valid wire or junction basis "
                "(got idx=" +
                std::to_string(src.port_basis_idx) + ", valid range [" +
                std::to_string(basis.num_rwg()) + ", " +
                std::to_string(basis.num_total()) + "))");
        }
    }
    return src;
}

void WeightsExporter::write_csv(const BasisSpace& b,
                                const FdSolution& sol,
                                const std::string& path) {
    if (sol.I_sol.empty() || sol.freqs_hz.empty()) {
        throw std::invalid_argument("WeightsExporter::write_csv: empty solution");
    }

    std::FILE* fp = std::fopen(path.c_str(), "w");
    if (!fp) {
        throw std::runtime_error("Cannot open CSV file for writing: " + path);
    }

    const std::size_t N = sol.num_basis;
    const std::size_t nf = sol.num_freqs;

    std::fprintf(fp,
                 "# em-fd frequency-domain EFIE MoM complex basis currents I_n(f)\n");
    std::fprintf(
        fp,
        "# precision=%s num_basis=%zu num_rwg=%zu num_wire=%zu num_junc=%zu "
        "num_freqs=%zu backend=%s\n",
        sol.precision_used.empty() ? kPrecisionName : sol.precision_used.c_str(),
        N, b.num_rwg(), b.num_wire(), b.num_junc(), nf,
        sol.backend_used.empty() ? "unknown" : sol.backend_used.c_str());
    std::fprintf(fp, "# freqs_hz=");
    for (std::size_t fi = 0; fi < nf; ++fi) {
        std::fprintf(fp, "%s%.17g", (fi == 0 ? "" : ","), sol.freqs_hz[fi]);
    }
    std::fprintf(fp, "\n");

    std::fprintf(fp, "basis_idx,type,elem_a,elem_b,pos_x,pos_y,pos_z");
    for (std::size_t fi = 0; fi < nf; ++fi) {
        std::fprintf(fp, ",re_f%zu,im_f%zu", fi, fi);
    }
    std::fprintf(fp, "\n");

    for (std::size_t n = 0; n < N; ++n) {
        const BasisType bt = b.type_of(n);
        int ea = -1;
        int eb = -1;
        if (bt == BasisType::Rwg) {
            ea = b.rwg()[n].tri_plus;
            eb = b.rwg()[n].tri_minus;
        } else if (bt == BasisType::Wire) {
            const WireBasis& w = b.wire()[n - b.num_rwg()];
            ea = w.seg_plus;
            eb = w.seg_minus;
        } else {
            const JunctionBasis& jb = b.junc()[n - b.num_rwg() - b.num_wire()];
            ea = jb.v_junc;
            eb = jb.seg_idx;
        }
        const Vec3 pos = b.position_of(n);
        std::fprintf(fp,
                     "%zu,%s,%d,%d," EM_REAL_FMT_SHORT "," EM_REAL_FMT_SHORT
                     "," EM_REAL_FMT_SHORT,
                     n, basis_type_str(bt), ea, eb,
                     static_cast<double>(pos.x), static_cast<double>(pos.y),
                     static_cast<double>(pos.z));
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const Complex& val = sol.I_sol[fi * N + n];
            std::fprintf(fp, "," EM_REAL_FMT "," EM_REAL_FMT,
                         static_cast<double>(val.real()),
                         static_cast<double>(val.imag()));
        }
        std::fprintf(fp, "\n");
    }

    std::fclose(fp);
}

}  // namespace fd_em
