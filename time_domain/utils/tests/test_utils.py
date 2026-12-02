"""Unit and physics verification tests for utils/ (current distribution, scattering pattern, resource estimator)."""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.common import (  # noqa: E402
    BasisSpace,
    C0,
    ConductorMesh,
    LaguerreSolution,
    PI,
    RwgEdgeBasis,
    WireTriangularBasis,
)
from utils.current_distribution import (  # noqa: E402
    CurrentDistributionConfig,
    generate_current_distribution,
    main as current_main,
)
from utils.estimate_resources import (  # noqa: E402
    ResourceConfig,
    estimate_resources,
    format_report,
    main as estimate_main,
)
from utils.scattering_pattern import (  # noqa: E402
    FarFieldCalculator,
    ScatteringPatternConfig,
    generate_scattering_pattern,
    main as scattering_main,
)


class TestUtilsCommon(unittest.TestCase):
    def test_laguerre_derivative_and_analytical_fourier(self) -> None:
        mesh = ConductorMesh.load_msh(REPO_ROOT / "examples/plate/plate.msh")
        space = BasisSpace(mesh)
        sol = LaguerreSolution.load_csv(REPO_ROOT / "examples/plate/plate_weights_laguerre.csv", space)

        # 1. Analytical dI_n/dt vs central finite difference of I_n(t)
        t_eval = 21.5e-9
        dt = 1e-13
        i_plus = sol.reconstruct_currents_at(t_eval + dt)
        i_minus = sol.reconstruct_currents_at(t_eval - dt)
        di_ana = sol.reconstruct_current_derivatives_at(t_eval)
        num = sum((a - (p - m) / (2.0 * dt)) ** 2 for a, p, m in zip(di_ana, i_plus, i_minus))
        den = sum(a * a for a in di_ana)
        self.assertGreater(den, 0.0)
        self.assertLess(math.sqrt(num / den), 1e-6)

        # 2. Analytical Fourier transform I_n(omega) vs numerical time integral
        #    (integrate past Laguerre turning point 4*I/s ~ 340 ns so tail is negligible)
        freq_hz = 150e6
        omega = 2.0 * PI * freq_hz
        spec_ana = sol.fourier_currents(freq_hz)

        t_max = 500e-9
        n_steps = 8000
        step_dt = t_max / n_steps
        spec_num = [0j] * len(space)
        for k in range(n_steps + 1):
            t = k * step_dt
            w = 0.5 * step_dt if (k == 0 or k == n_steps) else step_dt
            ej = cmath.exp(complex(0.0, -omega * t)) * w
            cur = sol.reconstruct_currents_at(t)
            for idx in range(len(space)):
                spec_num[idx] += cur[idx] * ej

        err_num = sum(abs(a - b) ** 2 for a, b in zip(spec_ana, spec_num))
        err_den = sum(abs(a) ** 2 for a in spec_ana)
        self.assertGreater(err_den, 0.0)
        self.assertLess(math.sqrt(err_num / err_den), 1e-5)

    def test_c_code_csv_alignment_and_sign_flip(self) -> None:
        mesh = ConductorMesh.load_msh(REPO_ROOT / "examples/plate/plate.msh")
        space = BasisSpace(mesh)
        orig = LaguerreSolution.load_csv(REPO_ROOT / "examples/plate/plate_weights_laguerre.csv", space)

        # Synthesize a scrambled c_code-style CSV with elem_a/elem_b swapped on odd rows
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c_style.csv"
            lines = [
                "# em-mod Laguerre basis weights",
                f"# precision=double num_basis={len(space)} max_degree={orig.max_degree} scale_s={orig.scale_s:.15e}",
                "basis_idx,type,elem_a,elem_b,pos_x,pos_y,pos_z,"
                + ",".join(f"u_{i}" for i in range(orig.max_degree + 1)),
            ]
            # Reverse order and swap tri_plus/tri_minus (with negated weights) on odd indices
            for fake_idx, b in enumerate(reversed(space.bases)):
                assert isinstance(b, RwgEdgeBasis)
                w = orig.weights[b.basis_id]
                if fake_idx % 2 == 1:
                    ea, eb = b.tri_minus, b.tri_plus
                    w_out = [-x for x in w]
                else:
                    ea, eb = b.tri_plus, b.tri_minus
                    w_out = list(w)
                rp = b.reference_point
                coeffs = ",".join(f"{x:.15e}" for x in w_out)
                lines.append(f"{fake_idx},RWG,{ea},{eb},{rp.x:.15g},{rp.y:.15g},{rp.z:.15g},{coeffs}")
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")

            reloaded = LaguerreSolution.load_csv(p, space)
            self.assertEqual(reloaded.source_format, "c_code")
            for bid in range(len(space)):
                for k in range(orig.max_degree + 1):
                    self.assertAlmostEqual(reloaded.weights[bid][k], orig.weights[bid][k], places=12)


class TestCurrentDistribution(unittest.TestCase):
    def test_plate_and_monopole_gmsh_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # 1. Time-domain current on monopole_plate.msh (default: log_scale=True, include_vectors=False)
            cfg_mono = CurrentDistributionConfig(
                mesh_path=str(REPO_ROOT / "examples/monopole_plate/monopole_plate.msh"),
                weights_csv=str(REPO_ROOT / "examples/monopole_plate/monopole_weights_laguerre.csv"),
                domain="time",
                t_start=8e-9,
                t_end=20e-9,
                n_times=5,
                out_msh=str(tmp / "mono_curr.msh"),
                out_summary_csv=str(tmp / "mono_curr.csv"),
            )
            self.assertFalse(cfg_mono.include_vectors)
            self.assertTrue(cfg_mono.log_scale)
            stats = generate_current_distribution(cfg_mono)
            self.assertEqual(int(stats["num_steps"]), 5)
            self.assertEqual(int(stats["num_triangles"]), 32)
            self.assertEqual(int(stats["num_wires"]), 8)
            self.assertGreater(stats["peak_J_surface"], 0.0)
            self.assertGreater(stats["peak_I_wire"], 0.0)

            msh_text = (tmp / "mono_curr.msh").read_text(encoding="utf-8")
            self.assertIn("$MeshFormat", msh_text)
            self.assertIn("$ElementData", msh_text)
            self.assertIn('"|J_surface| (dB A/m)"', msh_text)
            self.assertIn('"|I_wire| (dB A)"', msh_text)
            self.assertNotIn('"J_surface (A/m)"', msh_text)
            self.assertNotIn('"I_wire (A)"', msh_text)

            # Confirm the exported post-processing .msh is still a valid Gmsh v2.2 mesh
            reloaded_mesh = ConductorMesh.load_msh(tmp / "mono_curr.msh")
            self.assertEqual(len(reloaded_mesh.triangles), 32)
            self.assertEqual(len(reloaded_mesh.wires), 8)

            # 1b. Linear scale + vector arrows explicitly enabled via .cfg
            lin_cfg_path = tmp / "mono_lin_vec.cfg"
            lin_cfg_path.write_text(
                f"mesh = {REPO_ROOT / 'examples/monopole_plate/monopole_plate.msh'}\n"
                f"weights_csv = {REPO_ROOT / 'examples/monopole_plate/monopole_weights_laguerre.csv'}\n"
                f"domain = time\nt_start = 8e-9\nt_end = 12e-9\nn_times = 2\n"
                f"log_scale = false\ninclude_vectors = true\n"
                f"out_msh = {tmp / 'mono_lin_vec.msh'}\n",
                encoding="utf-8",
            )
            cfg_lin = CurrentDistributionConfig.load(lin_cfg_path)
            self.assertFalse(cfg_lin.log_scale)
            self.assertTrue(cfg_lin.include_vectors)
            generate_current_distribution(cfg_lin)
            lin_text = (tmp / "mono_lin_vec.msh").read_text(encoding="utf-8")
            self.assertIn('"|J_surface| (A/m)"', lin_text)
            self.assertIn('"J_surface (A/m)"', lin_text)
            self.assertIn('"|I_wire| (A)"', lin_text)
            self.assertIn('"I_wire (A)"', lin_text)

            # 2. Frequency-domain current on plate.msh (default log_scale=True, vectors=True test)
            cfg_plate = CurrentDistributionConfig(
                mesh_path=str(REPO_ROOT / "examples/plate/plate.msh"),
                weights_csv=str(REPO_ROOT / "examples/plate/plate_weights_laguerre.csv"),
                domain="frequency",
                frequencies_hz=[150e6, 200e6],
                include_vectors=True,
                out_msh=str(tmp / "plate_freq_curr.msh"),
            )
            stats_f = generate_current_distribution(cfg_plate)
            self.assertEqual(int(stats_f["num_steps"]), 2)
            self.assertGreater(stats_f["peak_J_surface"], 0.0)
            f_text = (tmp / "plate_freq_curr.msh").read_text(encoding="utf-8")
            self.assertIn('"|J_surface(f)| (dB A*s/m)"', f_text)
            self.assertIn('"Re{J_surface(f)} (A*s/m)"', f_text)

            # CLI rejects unknown parameter flags
            self.assertEqual(current_main(["--unknown"]), 1)


class TestScatteringPattern(unittest.TestCase):
    def test_analytic_half_wave_dipole_directivity(self) -> None:
        # Exact textbook half-wave thin-wire dipole: L = 1.0 m, f = c0 / (2 L) => D_max = 1.6409 (2.15 dBi)
        length = 1.0
        n_segs = 32
        mesh = ConductorMesh.linear_dipole(length, n_segs, wire_radius=1e-3)
        space = BasisSpace(mesh)
        freq_hz = C0 / (2.0 * length)

        # Assign exact sinusoidal current weights I(z) = cos(pi * z / L) at wire interior nodes
        phasors = []
        for b in space.bases:
            assert isinstance(b, WireTriangularBasis)
            z = b.reference_point.z
            phasors.append(complex(math.cos(PI * z / length), 0.0))

        calc = FarFieldCalculator(space, quad_wire=4)
        _, _, grid, summary = calc.evaluate_sphere_pattern(
            phasors, freq_hz, n_theta=37, n_phi=36, e_inc_spectrum=None
        )
        # Textbook half-wave dipole directivity: 1.6409 (2.1508 dBi)
        self.assertAlmostEqual(summary["max_directivity"], 1.6409, delta=0.02)
        self.assertAlmostEqual(summary["max_directivity_dbi"], 2.1508, delta=0.06)

        # Axial nulls at theta = 0 and theta = pi
        self.assertLess(grid[0][0].e_mag / summary["max_e_far"], 1e-10)
        self.assertLess(grid[-1][0].e_mag / summary["max_e_far"], 1e-10)

        # Omnidirectional in phi at equator (theta = 90 deg -> index 18)
        eq_mags = [s.e_mag for s in grid[18]]
        self.assertLess((max(eq_mags) - min(eq_mags)) / max(eq_mags), 1e-12)

    def test_plate_rcs_and_monopole_radiation_gmsh_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # 1. Bistatic RCS of PEC square plate under normal plane wave
            cfg_rcs = ScatteringPatternConfig(
                mesh_path=str(REPO_ROOT / "examples/plate/plate.msh"),
                weights_csv=str(REPO_ROOT / "examples/plate/plate_weights_laguerre.csv"),
                solver_config=str(REPO_ROOT / "examples/plate/planewave.cfg"),
                mode="rcs",
                frequencies_hz=[150e6],
                n_theta=19,
                n_phi=36,
                out_msh=str(tmp / "plate_rcs.msh"),
                out_csv=str(tmp / "plate_rcs.csv"),
                out_time_csv=str(tmp / "plate_td_far.csv"),
                obs_theta_deg=0.0,
                obs_phi_deg=0.0,
                t_start=0.0,
                t_end=40e-9,
                n_times=21,
            )
            summaries = generate_scattering_pattern(cfg_rcs)
            self.assertEqual(len(summaries), 1)
            self.assertGreater(summaries[0]["max_rcs_m2"], 0.01)

            msh_text = (tmp / "plate_rcs.msh").read_text(encoding="utf-8")
            self.assertIn("$NodeData", msh_text)
            self.assertIn('"RCS (dBsm)"', msh_text)
            self.assertIn('"Scattering_Pattern"', msh_text)
            self.assertIn('"PEC_surface"', msh_text)
            self.assertTrue((tmp / "plate_rcs.csv").is_file())
            self.assertTrue((tmp / "plate_td_far.csv").is_file())

            # Verify flat-plate symmetry: backscatter (theta=0) == forward scatter (theta=180)
            csv_rows = [
                ln.split(",")
                for ln in (tmp / "plate_rcs.csv").read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith("#")
            ][1:]
            rcs_0 = float(next(r[6] for r in csv_rows if float(r[1]) == 0.0 and float(r[2]) == 0.0))
            rcs_180 = float(next(r[6] for r in csv_rows if float(r[1]) == 180.0 and float(r[2]) == 0.0))
            self.assertAlmostEqual(rcs_0, rcs_180, delta=1e-6 * max(rcs_0, 1e-12))

            # 2. Radiation pattern of 0.5 m monopole on finite 1 m x 1 m ground plate (0.48 lambda)
            cfg_rad = ScatteringPatternConfig(
                mesh_path=str(REPO_ROOT / "examples/monopole_plate/monopole_plate.msh"),
                weights_csv=str(REPO_ROOT / "examples/monopole_plate/monopole_weights_laguerre.csv"),
                solver_config=str(REPO_ROOT / "examples/monopole_plate/wire_port.cfg"),
                mode="radiation",
                frequencies_hz=[145e6],
                n_theta=19,
                n_phi=36,
                out_msh=str(tmp / "mono_rad.msh"),
                out_csv=str(tmp / "mono_rad.csv"),
            )
            rad_sum = generate_scattering_pattern(cfg_rad)
            self.assertGreater(rad_sum[0]["max_directivity"], 1.2)
            rad_text = (tmp / "mono_rad.msh").read_text(encoding="utf-8")
            self.assertIn('"Directivity (dBi)"', rad_text)
            self.assertIn('"Radiation_Pattern"', rad_text)

            # Verify axial null along monopole z-axis (theta = 0 deg) & upward lobe tilt (D(80) > D(100))
            m_rows = [
                ln.split(",")
                for ln in (tmp / "mono_rad.csv").read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith("#")
            ][1:]
            d_0 = float(next(r[8] for r in m_rows if float(r[1]) == 0.0 and float(r[2]) == 0.0))
            d_80 = float(next(r[8] for r in m_rows if float(r[1]) == 80.0 and float(r[2]) == 0.0))
            d_100 = float(next(r[8] for r in m_rows if float(r[1]) == 100.0 and float(r[2]) == 0.0))
            self.assertLess(d_0, 1e-4)
            self.assertGreater(d_80, d_100)

            # CLI rejects unknown parameter flags
            self.assertEqual(scattering_main(["--frequency", "150e6"]), 1)


class TestEstimateResources(unittest.TestCase):
    def test_mesh_and_parametric_estimates(self) -> None:
        # 1. Actual plate.msh solver config
        cfg_plate = ResourceConfig.load(REPO_ROOT / "examples/plate/planewave.cfg")
        rep_plate = estimate_resources(cfg_plate)
        self.assertEqual(rep_plate.num_bases, 40)
        self.assertEqual(rep_plate.num_rwg, 40)
        self.assertEqual(rep_plate.num_wire_bases, 0)
        self.assertEqual(rep_plate.num_junc_bases, 0)
        self.assertEqual(rep_plate.matrix_entries, 1600)
        self.assertEqual(rep_plate.fp64.single_dense_matrix_bytes, 1600 * 8)
        self.assertEqual(rep_plate.fp32.single_dense_matrix_bytes, 1600 * 4)

        # 2. Actual monopole_plate.msh solver config
        cfg_mono = ResourceConfig.load(REPO_ROOT / "examples/monopole_plate/wire_port.cfg")
        rep_mono = estimate_resources(cfg_mono)
        self.assertEqual(rep_mono.num_bases, 48)
        self.assertEqual(rep_mono.num_rwg, 40)
        self.assertEqual(rep_mono.num_wire_bases, 7)
        self.assertEqual(rep_mono.num_junc_bases, 1)
        self.assertIn("48 x 48", format_report(rep_mono))

        # 3. Parametric N=10,000, I=100 planning config + JSON export
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "est.json"
            cfg_param = ResourceConfig.load(REPO_ROOT / "utils/configs/estimate_parametric.cfg")
            cfg_param.out_json = str(out_json)
            rep_p = estimate_resources(cfg_param)
            self.assertEqual(rep_p.num_bases, 10000)
            self.assertEqual(rep_p.fp64.single_dense_matrix_bytes, 10000 * 10000 * 8)
            self.assertEqual(rep_p.fp32.single_dense_matrix_bytes, 10000 * 10000 * 4)
            self.assertGreater(rep_p.fp64.fused_savings_ratio, 40.0)
            loaded_json = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_json["num_bases"], 10000)

        # CLI rejects unknown parameter flags
        self.assertEqual(estimate_main(["--num-bases", "100"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
