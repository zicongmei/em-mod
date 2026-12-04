#include "fd_em/basis.hpp"
#include "fd_em/fd_dist_solver.hpp"
#include "fd_em/fd_solver.hpp"
#include "fd_em/geometry.hpp"

#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace fd_em;

double rel_l2_cplx(const Complex* a, const Complex* b, std::size_t n) {
    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dr =
            static_cast<double>(a[i].real()) - static_cast<double>(b[i].real());
        const double di =
            static_cast<double>(a[i].imag()) - static_cast<double>(b[i].imag());
        err2 += dr * dr + di * di;
        const double rr = static_cast<double>(b[i].real());
        const double ri = static_cast<double>(b[i].imag());
        ref2 += rr * rr + ri * ri;
    }
    return (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

std::string find_mesh_path(const std::string& rel_from_repo_root) {
    const std::vector<std::string> prefixes{
        "../../",
        "../../../",
        "",
    };
    for (const auto& pfx : prefixes) {
        const std::string cand = pfx + rel_from_repo_root;
        std::ifstream ifs(cand);
        if (ifs.good()) return cand;
    }
    return "../../../" + rel_from_repo_root;
}

int verify_mesh(const char* label, const std::string& mesh_path,
                bool is_wire_port, const std::vector<double>& freqs,
                int rank, int nranks) {
    int fail = 0;
    try {
        const ConductorMesh g =
            mesh_path.empty()
                ? ConductorMesh::make_plate(EM_R(2.0), EM_R(2.0), 8, 8, EM_R(0.0))
                : ConductorMesh::load_from_file(mesh_path, EM_R(1e-3), EM_R(1e-9));
        const BasisSpace b = BasisSpace::build(g);

        FdSource src;
        src.wave_type = WaveType::Unit;
        src.amplitude = EM_R(1.0);
        if (is_wire_port) {
            src.type = SourceType::WireVoltage;
            src.port_basis_idx = b.find_nearest_wire_port(Vec3{});
            src.port_weight = EM_R(1.0);
        } else {
            src.type = SourceType::PlaneWave;
            src.k_hat = Vec3{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
            src.E0 = Vec3{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
            src.r_ref = Vec3{};
        }

        FdSolverConfig cfg;
        cfg.freqs_hz = freqs;
        cfg.verbose = (rank == 0);
        cfg.backend = SolverBackend::Cuda;

        // Distributed MPI + NCCL + cuSOLVERMp + GPU 3-tier assembly across all ranks
        const FdSolution s_dist = FdEfieSolver::solve_sweep(g, b, src, cfg);

        if (rank == 0) {
            // Single-node CPU reference on rank 0
            cfg.backend = SolverBackend::Cpu;
            cfg.verbose = false;
            const FdSolution s_ref = FdEfieSolver::solve_sweep(g, b, src, cfg);

            const double tol = kIsSinglePrecision ? 1e-4 : 1e-12;
            double max_err = 0.0;
            for (std::size_t fi = 0; fi < freqs.size(); ++fi) {
                const double err = rel_l2_cplx(
                    s_dist.freq_slice(fi), s_ref.freq_slice(fi), b.num_total());
                if (err > max_err) max_err = err;
            }
            std::printf(
                "[test_fd_mpi] %s (N=%zu, %zu freqs, ranks=%d, backend=%s): "
                "max rel_L2(dist vs cpu) = %.3e\n",
                label, b.num_total(), freqs.size(), nranks,
                s_dist.backend_used.c_str(), max_err);
            if (!(max_err < tol)) {
                std::fprintf(stderr, "FAIL: max_err=%.3e >= tol=%.3e\n",
                             max_err, tol);
                fail = 1;
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[rank %d] FAIL (%s): %s\n", rank, label,
                     ex.what());
        fail = 1;
    }

    int any_fail = 0;
    MPI_Allreduce(&fail, &any_fail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    return any_fail;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    const std::string plate_msh =
        find_mesh_path("time_domain/examples/plate/plate.msh");
    const std::string mono_msh =
        find_mesh_path("time_domain/examples/monopole_plate/monopole_plate.msh");

    const std::vector<double> f_plate{50e6, 100e6, 150e6};
    const std::vector<double> f_plate8{50e6, 100e6};
    const std::vector<double> f_mono{100e6, 150e6, 200e6};

    int fail = 0;
    fail |= verify_mesh("PEC plate (RWG, plane wave)", plate_msh, false,
                        f_plate, rank, nranks);
    fail |= verify_mesh("8x8 PEC plate (RWG, near+mid+far tiers)", "", false,
                        f_plate8, rank, nranks);
    fail |= verify_mesh("Monopole-on-plate (RWG+Wire+Junc, wire port)",
                        mono_msh, true, f_mono, rank, nranks);

    if (rank == 0 && !fail) {
        std::printf("ALL test_fd_mpi (C++17) PASSED across %d ranks!\n", nranks);
    }
    MPI_Finalize();
    return fail ? 1 : 0;
}
