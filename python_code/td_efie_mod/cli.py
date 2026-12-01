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
        description="PEC TD-EFIE Improved Marching-on-in-Degree solver (Python OOP; outputs basis weights only).",
    )
    parser.add_argument("-c", "--config", required=True, help="Path to job .cfg file")
    parser.add_argument("--mesh", help="Override input PEC mesh (.obj/.geo)")
    parser.add_argument("--solver", help="Override linear solver backend (auto|python|cpu|numpy|scipy|cuda)")
    parser.add_argument("--max-degree", type=int, help="Override maximum Laguerre degree I")
    parser.add_argument("--scale-s", type=float, help="Override Laguerre scaling s (<=0 for Appendix C s_opt)")
    parser.add_argument("--out-laguerre-csv", help="Output Laguerre basis weights CSV")
    parser.add_argument("--out-laguerre-bin", help="Output Laguerre basis weights binary")
    parser.add_argument("--out-time-csv", help="Output reconstructed time-domain current weights CSV")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print solver summary")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = JobConfig.load(args.config)
        if args.mesh:
            cfg.mesh_path = args.mesh
        if args.solver:
            cfg.solver_options.linear_backend = args.solver
        if args.max_degree is not None:
            cfg.solver_options.max_degree = args.max_degree
        if args.scale_s is not None:
            cfg.solver_options.scale_s = args.scale_s
        if args.out_laguerre_csv:
            cfg.out_laguerre_csv = args.out_laguerre_csv
        if args.out_laguerre_bin:
            cfg.out_laguerre_bin = args.out_laguerre_bin
        if args.out_time_csv:
            cfg.out_time_csv = args.out_time_csv
        cfg.solver_options.verbose = args.verbose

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
