"""Command-line interface for running PEC TD-EFIE Improved MOD jobs."""

from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

from linalg import real_bytes
from td_efie_mod.geometry import ConductorMesh
from td_efie_mod.io import JobConfig, WeightsExporter
from td_efie_mod.solver import TdEfieModSolver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m td_efie_mod",
        description=(
            "PEC TD-EFIE Improved Marching-on-in-Degree solver (Python OOP; outputs basis weights only). "
            "All mesh (Gmsh .msh), excitation, solver, and output parameters must be specified in the config file."
        ),
    )
    parser.add_argument("config_file", nargs="?", help="Path to job .cfg file")
    parser.add_argument("-c", "--config", dest="config_opt", metavar="CONFIG", help="Path to job .cfg file")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config_file and args.config_opt:
        parser.error("Specify the config file either positionally or with --config, not both.")
    config_path = args.config_opt or args.config_file
    if not config_path:
        parser.print_help(sys.stderr)
        return 1

    try:
        cfg = JobConfig.load(config_path)

        t0 = time.perf_counter()
        mesh = ConductorMesh.load(cfg.mesh_path, default_wire_radius=cfg.wire_radius)
        solver = TdEfieModSolver(mesh, cfg.solver_options)
        source = cfg.build_source()
        result = solver.solve(source)
        elapsed = time.perf_counter() - t0

        if cfg.out_laguerre_csv:
            WeightsExporter.write_laguerre_csv(cfg.out_laguerre_csv, solver.space, result)
        if cfg.out_laguerre_bin:
            WeightsExporter.write_laguerre_binary(cfg.out_laguerre_bin, result)
        if cfg.out_time_csv and cfg.out_n_times > 0:
            n_t = cfg.out_n_times
            times = [
                cfg.out_t_start + (cfg.out_t_end - cfg.out_t_start) * (k / (n_t - 1) if n_t > 1 else 0.0)
                for k in range(n_t)
            ]
            WeightsExporter.write_time_csv(cfg.out_time_csv, solver.space, result, times)

        chol_tag = "Cholesky" if result.used_cholesky else "LU"
        print(
            f"Solved PEC TD-EFIE MOD (Python OOP): N={result.num_bases} "
            f"(RWG={len(solver.space.rwg_ids)}, WIRE={len(solver.space.wire_ids)}, "
            f"JUNCTION={len(solver.space.junction_ids)}), I={result.max_degree}, "
            f"s={result.scale_s:.6g}, backend={result.backend_name}({chol_tag}), "
            f"Real={real_bytes() * 8}-bit, elapsed={elapsed:.3f}s"
        )
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
