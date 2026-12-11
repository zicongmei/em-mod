"""Unit and integration tests for the EM-MOD SALOME Plugin core module."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SALOME_DIR = Path(__file__).resolve().parent.parent
if str(SALOME_DIR) not in sys.path:
    sys.path.insert(0, str(SALOME_DIR))

from emmod_salome import core  # noqa: E402


class TestEMModSalomeCore(unittest.TestCase):
    def setUp(self):
        self.repo_root = core.find_repo_root()
        self.assertIsNotNone(self.repo_root, "Could not locate em-mod repo root")

    def test_save_and_load_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "salome_cfg.json"
            cfg = core.SimulationConfig(
                solver_family="fd_hob",
                implementation="cpp",
                storage_mode="out_of_core",
                unv_scale_factor=0.001,
                hob_order=3,
                freq_start_hz=30.0e6,
                freq_end_hz=60.0e6,
                num_freqs=2,
                use_mpi=True,
                mpi_ranks=2,
            )
            core.save_config(cfg, cfg_file)
            loaded = core.load_saved_config(cfg_file)
            self.assertEqual(loaded.solver_family, "fd_hob")
            self.assertEqual(loaded.unv_scale_factor, 0.001)
            self.assertEqual(loaded.num_freqs, 2)
            self.assertTrue(loaded.use_mpi)

    def test_validation_rules(self):
        self.assertEqual(core.validate_config(core.SimulationConfig()), [])

        bad_py = core.SimulationConfig(solver_family="fd_hob", implementation="python")
        self.assertTrue(any("Python" in e for e in core.validate_config(bad_py)))

        bad_port = core.SimulationConfig(solver_family="fd_hob", source_type="wire_port")
        self.assertTrue(any("hob" in e.lower() for e in core.validate_config(bad_port)))

        bad_scale = core.SimulationConfig(unv_scale_factor=0.0)
        self.assertTrue(any("unv_scale_factor" in e for e in core.validate_config(bad_scale)))

        bad_ooc = core.SimulationConfig(solver_family="fd_rwg", storage_mode="out_of_core")
        self.assertTrue(any("Out-of-core" in e for e in core.validate_config(bad_ooc)))

    def test_unv_to_msh_command(self):
        unv = Path("/tmp/in.unv")
        msh = Path("/tmp/out.msh")

        c1 = core.build_unv_to_msh_command(unv, msh, core.SimulationConfig())
        self.assertIn("-save", c1)
        self.assertIn("msh41", c1)
        self.assertNotIn("-string", c1)

        c2 = core.build_unv_to_msh_command(
            unv, msh, core.SimulationConfig(unv_scale_factor=0.001)
        )
        self.assertIn("-string", c2)
        self.assertTrue(any("Mesh.ScalingFactor=0.001;" in s for s in c2))

    def test_generate_cfg_all_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            mesh = out_dir / "salome_mesh.msh"

            td_txt = core.generate_solver_cfg(
                core.SimulationConfig(solver_family="td_rwg", storage_mode="out_of_core"),
                mesh,
                out_dir,
            )
            self.assertIn("storage = out_of_core", td_txt)
            self.assertIn("out_laguerre_csv =", td_txt)

            fd_txt = core.generate_solver_cfg(
                core.SimulationConfig(
                    solver_family="fd_rwg",
                    freq_start_hz=10.0e6,
                    freq_end_hz=30.0e6,
                    num_freqs=3,
                ),
                mesh,
                out_dir,
            )
            self.assertIn("num_freqs = 3", fd_txt)
            self.assertIn("out_freq_csv =", fd_txt)

            hob_txt = core.generate_solver_cfg(
                core.SimulationConfig(
                    solver_family="fd_hob",
                    hob_order=3,
                    freq_start_hz=30.0e6,
                    num_freqs=1,
                    storage_mode="out_of_core",
                    ooc_max_mem_gib=6.0,
                ),
                mesh,
                out_dir,
            )
            self.assertIn("order = 3", hob_txt)
            self.assertIn("freq = 3e+07", hob_txt)
            self.assertIn("ooc_max_mem_gib = 6", hob_txt)
            self.assertIn("out_current_msh =", hob_txt)

    def test_mpi_and_postproc_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg_path = out_dir / "em_mod_run.cfg"
            cfg = core.SimulationConfig(
                solver_family="td_rwg",
                implementation="cpp",
                use_mpi=True,
                mpi_ranks=2,
                run_current_postproc=True,
                run_scattering_postproc=True,
            )
            cmd, cwd, _ = core.build_solver_command(cfg, self.repo_root, cfg_path)
            self.assertEqual(cmd[1:3], ["-np", "2"])
            self.assertTrue(cmd[-2].endswith("em_mod_cpp"))
            self.assertEqual(cwd, self.repo_root / "time_domain")

            steps = core.build_postproc_commands(cfg, self.repo_root, cfg_path, out_dir)
            self.assertEqual(len(steps), 2)
            self.assertTrue((out_dir / "post_current.cfg").is_file())
            self.assertTrue((out_dir / "post_scattering.cfg").is_file())

    def test_live_unv_roundtrip_and_solve(self):
        """Test real UNV -> Gmsh ASCII .msh v4.1 -> em_mod_cpp solve if tools exist."""
        plate_msh = self.repo_root / "time_domain" / "examples" / "plate" / "plate.msh"
        if not plate_msh.is_file() or shutil.which("gmsh") is None:
            self.skipTest("plate.msh or gmsh not available")

        cfg = core.SimulationConfig(
            solver_family="td_rwg",
            implementation="cpp",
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

            # Simulate SALOME's UNV export by converting plate.msh -> salome_export.unv
            r0 = subprocess.run(
                ["gmsh", str(plate_msh), "-save", "-format", "unv", "-o", str(paths["unv_file"])],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r0.returncode, 0, msg=r0.stderr)

            # Now run the exact plugin conversion command: UNV -> ASCII .msh v4.1
            conv_cmd = core.build_unv_to_msh_command(
                paths["unv_file"], paths["mesh_file"], cfg
            )
            r1 = subprocess.run(conv_cmd, capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            self.assertTrue(paths["mesh_file"].is_file())

            # Generate .cfg and run real em_mod_cpp solver on the converted mesh
            paths["solver_cfg"].write_text(
                core.generate_solver_cfg(cfg, paths["mesh_file"], out_dir),
                encoding="utf-8",
            )
            scmd, scwd, _ = core.build_solver_command(
                cfg, self.repo_root, paths["solver_cfg"]
            )
            r2 = subprocess.run(scmd, cwd=str(scwd), capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, msg=f"{r2.stdout}\n{r2.stderr}")
            self.assertTrue(paths["laguerre_csv"].is_file())
            self.assertGreater(paths["laguerre_csv"].stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
