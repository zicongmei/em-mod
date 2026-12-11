"""Unit and integration tests for the EM-MOD FreeCAD Workbench core module."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WORKBENCH_DIR = Path(__file__).resolve().parent.parent / "EMMod"
if str(WORKBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(WORKBENCH_DIR))

import core  # noqa: E402


class TestEMModWorkbenchCore(unittest.TestCase):
    def setUp(self):
        self.repo_root = core.find_repo_root()
        self.assertIsNotNone(self.repo_root, "Could not locate em-mod repo root")

    def test_json_round_trip(self):
        cfg = core.SimulationConfig(
            solver_family="fd_hob",
            implementation="cpp",
            storage_mode="out_of_core",
            hob_order=3,
            freq_start_hz=30.0e6,
            freq_end_hz=60.0e6,
            num_freqs=2,
            use_mpi=True,
            mpi_ranks=2,
        )
        restored = core.SimulationConfig.from_json(cfg.to_json())
        self.assertEqual(cfg, restored)

    def test_validation_rules(self):
        # Valid defaults
        self.assertEqual(core.validate_config(core.SimulationConfig()), [])

        # Python only valid for td_rwg
        bad_py = core.SimulationConfig(solver_family="fd_rwg", implementation="python")
        self.assertTrue(any("Python" in e for e in core.validate_config(bad_py)))

        # Wire port invalid for fd_hob
        bad_hob_port = core.SimulationConfig(
            solver_family="fd_hob", source_type="wire_port"
        )
        self.assertTrue(any("hob" in e.lower() for e in core.validate_config(bad_hob_port)))

        # OOC invalid for fd_rwg
        bad_ooc = core.SimulationConfig(
            solver_family="fd_rwg", storage_mode="out_of_core"
        )
        self.assertTrue(any("Out-of-core" in e for e in core.validate_config(bad_ooc)))

        # Zero k_dir rejected
        bad_k = core.SimulationConfig(k_dir_x=0.0, k_dir_y=0.0, k_dir_z=0.0)
        self.assertTrue(any("k_dir" in e for e in core.validate_config(bad_k)))

    def test_gmsh_command_rwg_vs_hob(self):
        cad = Path("/tmp/test.step")
        msh = Path("/tmp/test.msh")

        cfg_rwg = core.SimulationConfig(
            solver_family="td_rwg", target_fmax_hz=30.0e6, mesh_max_size_m=0.0
        )
        cmd_rwg = core.build_gmsh_command(cad, msh, cfg_rwg)
        self.assertIn("-2", cmd_rwg)
        self.assertIn("msh41", cmd_rwg)
        self.assertNotIn("Mesh.RecombineAll=1;", cmd_rwg)

        cfg_hob = core.SimulationConfig(
            solver_family="fd_hob", target_fmax_hz=30.0e6, mesh_max_size_m=0.0
        )
        cmd_hob = core.build_gmsh_command(cad, msh, cfg_hob)
        self.assertIn("Mesh.RecombineAll=1;", cmd_hob)
        self.assertGreater(
            core.effective_mesh_size_m(cfg_hob),
            core.effective_mesh_size_m(cfg_rwg),
        )

    def test_generate_cfg_all_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            mesh = out_dir / "plate.msh"

            td_cfg = core.SimulationConfig(
                solver_family="td_rwg",
                storage_mode="out_of_core",
                ooc_dir="/tmp/ooc_td",
                ooc_max_mem_gib=4.0,
            )
            td_txt = core.generate_solver_cfg(td_cfg, mesh, out_dir)
            self.assertIn("storage = out_of_core", td_txt)
            self.assertIn("ooc_dir = /tmp/ooc_td", td_txt)
            self.assertIn("out_laguerre_csv =", td_txt)

            fd_cfg = core.SimulationConfig(
                solver_family="fd_rwg",
                freq_start_hz=10.0e6,
                freq_end_hz=30.0e6,
                num_freqs=3,
            )
            fd_txt = core.generate_solver_cfg(fd_cfg, mesh, out_dir)
            self.assertIn("freq_start = 1e+07", fd_txt)
            self.assertIn("num_freqs = 3", fd_txt)
            self.assertIn("out_freq_csv =", fd_txt)

            hob_cfg = core.SimulationConfig(
                solver_family="fd_hob",
                hob_order=3,
                freq_start_hz=30.0e6,
                num_freqs=1,
                storage_mode="out_of_core",
                ooc_slab_cols=512,
            )
            hob_txt = core.generate_solver_cfg(hob_cfg, mesh, out_dir)
            self.assertIn("order = 3", hob_txt)
            self.assertIn("freq = 3e+07", hob_txt)
            self.assertIn("ooc_slab_cols = 512", hob_txt)
            self.assertIn("out_current_msh =", hob_txt)

    def test_solver_and_mpi_command_building(self):
        cfg = core.SimulationConfig(
            solver_family="fd_hob",
            implementation="cpp",
            use_mpi=True,
            mpi_ranks=4,
            mpi_extra_args="--bind-to none",
        )
        cmd, cwd, env = core.build_solver_command(
            cfg, self.repo_root, Path("/tmp/run.cfg")
        )
        self.assertEqual(cmd[1:3], ["-np", "4"])
        self.assertIn("--bind-to", cmd)
        self.assertTrue(cmd[-2].endswith("em_hob_cpp"))
        self.assertEqual(cmd[-1], "/tmp/run.cfg")
        self.assertEqual(cwd, self.repo_root / "freq_domain" / "hob")
        self.assertEqual(env, {})

    def test_postproc_commands_td(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            solver_cfg = out_dir / "em_mod_run.cfg"
            cfg = core.SimulationConfig(
                solver_family="td_rwg",
                run_current_postproc=True,
                run_scattering_postproc=True,
            )
            steps = core.build_postproc_commands(
                cfg, self.repo_root, solver_cfg, out_dir
            )
            self.assertEqual(len(steps), 2)
            self.assertTrue((out_dir / "post_current.cfg").is_file())
            self.assertTrue((out_dir / "post_scattering.cfg").is_file())

    def test_live_end_to_end_solver_if_built(self):
        """Run a tiny real solve via generated .cfg if a local CPU binary is built."""
        plate_msh = self.repo_root / "time_domain" / "examples" / "plate" / "plate.msh"
        if not plate_msh.is_file():
            self.skipTest("plate.msh not present")

        cfg = core.SimulationConfig(
            solver_family="td_rwg",
            implementation="cpp",
            mesh_source="existing_msh",
            existing_msh_path=str(plate_msh),
            solver_backend="cpu",
            max_degree=6,
            t0_s=1.5e-8,
            sigma_s=2.0e-9,
            out_t_start_s=0.0,
            out_t_end_s=3.0e-8,
            out_n_times=11,
            verbose=False,
        )
        ok, _ = core.check_binary_exists(cfg, self.repo_root)
        if not ok:
            self.skipTest("em_mod_cpp binary not built locally")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            paths = core.output_file_paths(cfg, out_dir)
            paths["solver_cfg"].write_text(
                core.generate_solver_cfg(cfg, plate_msh, out_dir), encoding="utf-8"
            )
            cmd, cwd, _ = core.build_solver_command(
                cfg, self.repo_root, paths["solver_cfg"]
            )
            res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
            self.assertEqual(
                res.returncode, 0, msg=f"Solver failed:\n{res.stdout}\n{res.stderr}"
            )
            self.assertTrue(paths["laguerre_csv"].is_file())
            self.assertGreater(paths["laguerre_csv"].stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
