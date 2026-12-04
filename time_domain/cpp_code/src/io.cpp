#include "mod_em/io.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace mod_em {

namespace {

std::string trim(const std::string& s) {
    const std::size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const std::size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

Vec3 parse_vec3(const std::string& val) {
    std::string cleaned = val;
    std::replace(cleaned.begin(), cleaned.end(), ',', ' ');
    std::istringstream iss(cleaned);
    double x = 0.0, y = 0.0, z = 0.0;
    if (!(iss >> x >> y >> z)) {
        throw std::invalid_argument("Invalid Vec3 specification: '" + val + "'");
    }
    return Vec3(x, y, z);
}

bool parse_bool(const std::string& val) {
    std::string low = val;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (low == "1" || low == "true" || low == "yes" || low == "on") return true;
    if (low == "0" || low == "false" || low == "no" || low == "off") return false;
    throw std::invalid_argument("Invalid boolean specification: '" + val + "'");
}

StorageMode parse_storage_mode(const std::string& val) {
    std::string low = val;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (low == "in_core" || low == "incore") return StorageMode::InCore;
    if (low == "out_of_core" || low == "outofcore" || low == "ooc" || low == "disk") {
        return StorageMode::OutOfCore;
    }
    throw std::invalid_argument("Invalid storage mode: '" + val +
                                "' (expected 'in_core' or 'out_of_core')");
}

}  // namespace

JobConfig JobConfig::load_from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open config file: " + path);
    }

    JobConfig cfg;
    bool saw_tri_near = false;
    bool saw_tri_self = false;
    std::string line;
    while (std::getline(ifs, line)) {
        std::size_t hash = line.find('#');
        if (hash != std::string::npos) {
            line = line.substr(0, hash);
        }
        line = trim(line);
        if (line.empty()) continue;

        std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = trim(line.substr(0, eq));
        const std::string val = trim(line.substr(eq + 1));

        if (key == "mesh") cfg.mesh_path = val;
        else if (key == "wire_radius") cfg.wire_radius = std::stod(val);
        else if (key == "source") cfg.source_type = val;
        else if (key == "k_dir") cfg.k_dir = parse_vec3(val);
        else if (key == "E0" || key == "e0") cfg.e0 = parse_vec3(val);
        else if (key == "r_ref") cfg.r_ref = parse_vec3(val);
        else if (key == "port_pos") {
            cfg.port_by_index = false;
            cfg.port_pos = parse_vec3(val);
        } else if (key == "port_index" || key == "port_basis") {
            cfg.port_by_index = true;
            cfg.port_index = static_cast<std::size_t>(std::stoull(val));
        } else if (key == "port_weight") cfg.port_weight = std::stod(val);
        else if (key == "waveform") cfg.waveform = val;
        else if (key == "amplitude") cfg.amplitude = std::stod(val);
        else if (key == "t0") cfg.t0 = std::stod(val);
        else if (key == "sigma") cfg.sigma = std::stod(val);
        else if (key == "width_lm" || key == "T_lm") cfg.width_lm = std::stod(val);
        else if (key == "center_freq" || key == "f0") cfg.center_freq = std::stod(val);
        else if (key == "duration") cfg.duration = std::stod(val);
        else if (key == "pulse_file" || key == "wave_file") cfg.pulse_file = val;
        else if (key == "max_degree" || key == "degree") cfg.solver_opts.max_degree = static_cast<std::size_t>(std::stoull(val));
        else if (key == "scale_s") cfg.solver_opts.scale_s = std::stod(val);
        else if (key == "solver") cfg.solver_opts.linear_backend = val;
        else if (key == "storage" || key == "matrix_storage" || key == "mode") {
            cfg.solver_opts.storage = parse_storage_mode(val);
        } else if (key == "out_of_core" || key == "ooc") {
            cfg.solver_opts.storage =
                parse_bool(val) ? StorageMode::OutOfCore : StorageMode::InCore;
        } else if (key == "ooc_dir") {
            cfg.solver_opts.ooc_dir = val;
        } else if (key == "ooc_slab_cols") {
            cfg.solver_opts.ooc_slab_cols = static_cast<std::size_t>(std::stoull(val));
        } else if (key == "ooc_max_mem_gib" || key == "ooc_max_vram_gib") {
            cfg.solver_opts.ooc_max_mem_gib = std::stod(val);
        } else if (key == "ooc_keep_files") {
            cfg.solver_opts.ooc_keep_files = parse_bool(val);
        } else if (key == "threads") cfg.threads = std::stoi(val);
        else if (key == "verbose") cfg.solver_opts.verbose = parse_bool(val);
        else if (key == "quad_tri_far") cfg.solver_opts.quadrature.tri_far_points = static_cast<std::size_t>(std::stoull(val));
        else if (key == "quad_tri_mid") cfg.solver_opts.quadrature.tri_mid_points = static_cast<std::size_t>(std::stoull(val));
        else if (key == "quad_tri_near") {
            cfg.solver_opts.quadrature.tri_near_points = static_cast<std::size_t>(std::stoull(val));
            saw_tri_near = true;
        } else if (key == "quad_tri_self") {
            cfg.solver_opts.quadrature.tri_self_points = static_cast<std::size_t>(std::stoull(val));
            saw_tri_self = true;
        }
        else if (key == "near_ratio") cfg.solver_opts.quadrature.near_distance_ratio = std::stod(val);
        else if (key == "mid_ratio") cfg.solver_opts.quadrature.mid_distance_ratio = std::stod(val);
        else if (key == "quad_wire_far") cfg.solver_opts.quadrature.wire_quad_order = static_cast<std::size_t>(std::stoull(val));
        else if (key == "quad_wire_near") cfg.solver_opts.quadrature.wire_near_order = static_cast<std::size_t>(std::stoull(val));
        else if (key == "quad_junc_duffy") {
            const auto q = static_cast<std::size_t>(std::stoull(val));
            cfg.solver_opts.quadrature.junction_radial_order = q;
            cfg.solver_opts.quadrature.junction_angle_order = q;
        }
        else if (key == "out_laguerre_csv") cfg.out_laguerre_csv = val;
        else if (key == "out_laguerre_bin") cfg.out_laguerre_bin = val;
        else if (key == "out_time_csv") cfg.out_time_csv = val;
        else if (key == "out_t_start") cfg.out_t_start = std::stod(val);
        else if (key == "out_t_end") cfg.out_t_end = std::stod(val);
        else if (key == "out_n_times") cfg.out_n_times = static_cast<std::size_t>(std::stoull(val));
    }

    if (saw_tri_near && !saw_tri_self) {
        cfg.solver_opts.quadrature.tri_self_points = cfg.solver_opts.quadrature.tri_near_points;
    }

    if (cfg.mesh_path.empty()) {
        throw std::invalid_argument("Config file must specify 'mesh = <path>'");
    }
    return cfg;
}

std::shared_ptr<TemporalPulse> JobConfig::build_pulse() const {
    if (waveform == "gaussian") {
        return std::make_shared<GaussianPulse>(amplitude, t0, sigma);
    }
    if (waveform == "gaussian_lm") {
        return std::make_shared<LightMeterGaussianPulse>(amplitude, t0, width_lm);
    }
    if (waveform == "gaussian_deriv") {
        return std::make_shared<GaussianDerivativePulse>(amplitude, t0, sigma);
    }
    if (waveform == "modulated_gaussian" || waveform == "mod_gaussian") {
        return std::make_shared<ModulatedGaussianPulse>(amplitude, t0, sigma, center_freq);
    }
    if (waveform == "triangular") {
        return std::make_shared<TriangularPulse>(amplitude, t0, duration);
    }
    if (waveform == "tabulated_spline" || waveform == "tpulse" || waveform == "sampled") {
        return std::make_shared<TabulatedSplinePulse>(
            TabulatedSplinePulse::load_from_file(pulse_file));
    }
    throw std::invalid_argument("Unknown waveform type: '" + waveform + "'");
}

std::unique_ptr<ExcitationSource> JobConfig::build_source() const {
    auto pulse = build_pulse();
    if (source_type == "plane_wave") {
        return std::make_unique<PlaneWaveSource>(k_dir, e0, r_ref, std::move(pulse));
    }
    if (source_type == "wire_voltage") {
        if (port_by_index) {
            return std::make_unique<WireDeltaGapSource>(
                WireDeltaGapSource::at_basis(port_index, std::move(pulse), port_weight));
        }
        return std::make_unique<WireDeltaGapSource>(
            WireDeltaGapSource::at_position(port_pos, std::move(pulse), port_weight));
    }
    throw std::invalid_argument(
        "Unsupported source type '" + source_type +
        "' (PEC solver supports only 'plane_wave' or 'wire_voltage')");
}

void WeightsExporter::write_laguerre_csv(const std::string& path,
                                         const BasisSpace& space,
                                         const BasisWeightsResult& result) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("Cannot open output Laguerre CSV: " + path);
    }
    ofs << std::setprecision(15);
    ofs << "# TD-EFIE Improved MOD Basis Expansion Weights (C++ OOP)\n";
    ofs << "# num_bases=" << result.num_bases()
        << " max_degree=" << result.max_degree()
        << " scale_s=" << result.scale_s()
        << " precision_bytes=" << sizeof(Real)
        << " solver_backend=" << result.backend_name() << "\n";
    ofs << "basis_id,basis_type,ref_x,ref_y,ref_z";
    for (std::size_t i = 0; i < result.num_degrees(); ++i) {
        ofs << ",u_" << i;
    }
    ofs << "\n";

    for (std::size_t n = 0; n < result.num_bases(); ++n) {
        const auto& b = space.basis(n);
        const Vec3 p = b.reference_point();
        ofs << n << "," << b.kind_name() << "," << p.x << "," << p.y << "," << p.z;
        for (std::size_t i = 0; i < result.num_degrees(); ++i) {
            ofs << "," << static_cast<double>(result.weight(n, i));
        }
        ofs << "\n";
    }
}

void WeightsExporter::write_laguerre_binary(const std::string& path,
                                            const BasisSpace& /*space*/,
                                            const BasisWeightsResult& result) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Cannot open output binary weights file: " + path);
    }
    const char magic[8] = {'M', 'O', 'D', 'W', 'G', 'T', '0', '1'};
    const std::uint64_t n_bases = result.num_bases();
    const std::uint64_t n_deg = result.num_degrees();
    const std::uint32_t real_bytes = static_cast<std::uint32_t>(sizeof(Real));
    const std::uint32_t reserved = 0;
    const double scale_s = result.scale_s();

    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&n_bases), sizeof(n_bases));
    ofs.write(reinterpret_cast<const char*>(&n_deg), sizeof(n_deg));
    ofs.write(reinterpret_cast<const char*>(&real_bytes), sizeof(real_bytes));
    ofs.write(reinterpret_cast<const char*>(&reserved), sizeof(reserved));
    ofs.write(reinterpret_cast<const char*>(&scale_s), sizeof(scale_s));
    ofs.write(reinterpret_cast<const char*>(result.weight_matrix().data()),
              static_cast<std::streamsize>(n_bases * n_deg * sizeof(Real)));
}

void WeightsExporter::write_time_csv(const std::string& path,
                                     const BasisSpace& space,
                                     const BasisWeightsResult& result,
                                     const std::vector<double>& times) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("Cannot open output time-domain weights CSV: " + path);
    }
    const auto series = result.reconstruct_current_series(times);

    ofs << std::setprecision(15);
    ofs << "# TD-EFIE Improved MOD Reconstructed Basis Current Weights I_n(t) [Eq. 3.4]\n";
    ofs << "# num_bases=" << result.num_bases()
        << " num_times=" << times.size()
        << " scale_s=" << result.scale_s() << "\n";
    ofs << "time_s";
    for (std::size_t n = 0; n < result.num_bases(); ++n) {
        ofs << ",I_" << n << "_" << space.basis(n).kind_name();
    }
    ofs << "\n";

    for (std::size_t k = 0; k < times.size(); ++k) {
        ofs << times[k];
        for (std::size_t n = 0; n < result.num_bases(); ++n) {
            ofs << "," << static_cast<double>(series(n, k));
        }
        ofs << "\n";
    }
}

}  // namespace mod_em
