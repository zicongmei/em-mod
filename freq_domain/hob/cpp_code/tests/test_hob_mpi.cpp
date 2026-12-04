#include "hob_em/hob_basis.hpp"
#include "hob_em/hob_dist_solver.hpp"
#include "hob_em/hob_geom.hpp"
#include "hob_em/hob_solver.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <mpi.h>
#include <string>
#include <vector>

using namespace hob_em;

namespace {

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

QuadMesh build_cube() {
    const std::vector<Vec3> v = {
        {EM_R(-0.5), EM_R(-0.5), EM_R(-0.5)},
        {EM_R(0.5), EM_R(-0.5), EM_R(-0.5)},
        {EM_R(0.5), EM_R(0.5), EM_R(-0.5)},
        {EM_R(-0.5), EM_R(0.5), EM_R(-0.5)},
        {EM_R(-0.5), EM_R(-0.5), EM_R(0.5)},
        {EM_R(0.5), EM_R(-0.5), EM_R(0.5)},
        {EM_R(0.5), EM_R(0.5), EM_R(0.5)},
        {EM_R(-0.5), EM_R(0.5), EM_R(0.5)},
    };
    const std::vector<std::array<int, 4>> qv = {
        {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
        {2, 3, 7, 6}, {1, 2, 6, 5}, {3, 0, 4, 7},
    };
    return QuadMesh::build(v, qv, EM_R(1e-9));
}

QuadMesh build_plate_grid(int nx, int ny) {
    const std::size_t nv =
        static_cast<std::size_t>(nx + 1) * static_cast<std::size_t>(ny + 1);
    const std::size_t nq =
        static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    std::vector<Vec3> v(nv);
    std::vector<std::array<int, 4>> qv(nq);

    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            const Real x = EM_R(-1.0) +
                           EM_R(2.0) * static_cast<Real>(i) / static_cast<Real>(nx);
            const Real y = EM_R(-1.0) +
                           EM_R(2.0) * static_cast<Real>(j) / static_cast<Real>(ny);
            v[static_cast<std::size_t>(j * (nx + 1) + i)] = Vec3{x, y, EM_R(0.0)};
        }
    }
    std::size_t q = 0;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int v00 = j * (nx + 1) + i;
            const int v10 = v00 + 1;
            const int v11 = v00 + (nx + 1) + 1;
            const int v01 = v00 + (nx + 1);
            qv[q++] = {v00, v10, v11, v01};
        }
    }
    return QuadMesh::build(v, qv, EM_R(1e-9));
}

int run_case(const char* label, const QuadMesh& g, const HobBasisSpace& b,
             const std::vector<double>& freqs, std::size_t b1, std::size_t b2,
             int rank, int nranks) {
    HobSource src;
    src.k_hat = Vec3{EM_R(0.0), EM_R(0.0), EM_R(-1.0)};
    src.E0 = Vec3{EM_R(1.0), EM_R(0.0), EM_R(0.0)};
    src.r_ref = Vec3{EM_R(0.0), EM_R(0.0), EM_R(0.0)};
    src.wave_type = HobWaveType::Unit;
    src.amplitude = EM_R(1.0);

    HobConfig cfg;
    cfg.freqs_hz = freqs;
    cfg.verbose = (rank == 0);
    cfg.backend = HobBackend::Cuda;
    cfg.storage = HobStorageMode::InCore;

    const HobEfieSolver solver(g, b);
    int fail = 0;
    HobSolution s_dist, s_ooc1, s_ooc2;

    try {
        s_dist = solver.solve_sweep(src, cfg);

        HobConfig ocfg1 = cfg;
        ocfg1.storage = HobStorageMode::OutOfCore;
        ocfg1.ooc_dir = "/tmp/em_hob_cpp_ooc_mpi_test";
        ocfg1.ooc_slab_cols = b1;
        ocfg1.ooc_keep_files = false;
        s_ooc1 = solver.solve_sweep(src, ocfg1);

        HobConfig ocfg2 = ocfg1;
        ocfg2.ooc_slab_cols = b2;
        s_ooc2 = solver.solve_sweep(src, ocfg2);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[rank %d] Exception in %s: %s\n", rank, label,
                     ex.what());
        fail = 1;
    }

    int any_fail = 0;
    MPI_Allreduce(&fail, &any_fail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    fail = any_fail;

    if (!fail && rank == 0) {
        try {
            cfg.backend = HobBackend::Cpu;
            cfg.storage = HobStorageMode::InCore;
            cfg.verbose = false;
            const HobSolution s_ref = solver.solve_sweep(src, cfg);

            const double tol = kUseFloat ? 1e-4 : 1e-12;
            double max_err_ic = 0.0, max_err_ooc1 = 0.0, max_err_ooc2 = 0.0;
            for (std::size_t fi = 0; fi < freqs.size(); ++fi) {
                const double e0 = rel_l2_cplx(
                    s_dist.weights_at(fi), s_ref.weights_at(fi), b.num_total());
                const double e1 = rel_l2_cplx(
                    s_ooc1.weights_at(fi), s_ref.weights_at(fi), b.num_total());
                const double e2 = rel_l2_cplx(
                    s_ooc2.weights_at(fi), s_ref.weights_at(fi), b.num_total());
                if (e0 > max_err_ic) max_err_ic = e0;
                if (e1 > max_err_ooc1) max_err_ooc1 = e1;
                if (e2 > max_err_ooc2) max_err_ooc2 = e2;
            }
            std::printf(
                "[test_hob_mpi C++17] %s (Q=%zu, N=%zu, %zu freqs, ranks=%d):\n"
                "  in-core (%s):                max rel_L2 vs cpu = %.3e\n"
                "  ooc B=%zu (%zu slabs, %s):  max rel_L2 vs cpu = %.3e\n"
                "  ooc B=%zu (%zu slabs, %s):  max rel_L2 vs cpu = %.3e\n",
                label, g.num_quads(), b.num_total(), freqs.size(), nranks,
                s_dist.backend_used.c_str(), max_err_ic, b1,
                s_ooc1.ooc_num_slabs, s_ooc1.backend_used.c_str(), max_err_ooc1,
                b2, s_ooc2.ooc_num_slabs, s_ooc2.backend_used.c_str(),
                max_err_ooc2);
            if (!(max_err_ic < tol) || !(max_err_ooc1 < tol) ||
                !(max_err_ooc2 < tol)) {
                std::fprintf(
                    stderr,
                    "FAIL (%s): errs=(%.3e, %.3e, %.3e) >= tol=%.3e\n", label,
                    max_err_ic, max_err_ooc1, max_err_ooc2, tol);
                fail = 1;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[rank 0] CPU reference failed (%s): %s\n",
                         label, ex.what());
            fail = 1;
        }
    }

    MPI_Bcast(&fail, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return fail;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    int fail = 0;

    // Case 1: 1m closed PEC cube (Q=6, p=3, N=108: exercises self + touch + near)
    try {
        const QuadMesh g = build_cube();
        const HobBasisSpace b = HobBasisSpace::build(g, 3, 3);
        fail |= run_case("1m PEC cube", g, b, {75e6, 150e6, 225e6}, 32, 40,
                         rank, nranks);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[rank %d] Cube setup error: %s\n", rank,
                     ex.what());
        fail = 1;
    }

    // Case 2: 2m 4x4 PEC plate (Q=16, p=3, N=264: exercises self + touch + near + far)
    if (!fail) {
        try {
            const QuadMesh g = build_plate_grid(4, 4);
            const HobBasisSpace b = HobBasisSpace::build(g, 3, 3);
            fail |= run_case("2m 4x4 PEC plate (all tiers)", g, b,
                             {100e6, 200e6}, 64, 96, rank, nranks);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[rank %d] Plate setup error: %s\n", rank,
                         ex.what());
            fail = 1;
        }
    }

    if (rank == 0 && !fail) {
        std::printf(
            "ALL test_hob_mpi C++17 (in-core + out-of-core + GPU assembly) "
            "PASSED across %d ranks!\n",
            nranks);
    }

    MPI_Finalize();
    return fail ? 1 : 0;
}
