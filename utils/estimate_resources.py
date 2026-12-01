#!/usr/bin/env python3
"""Calculate exact TD-EFIE MOD matrix dimensions and RAM/VRAM memory requirements.

Accepts either:
  1. Any existing em-mod solver .cfg file (loads the Gmsh .msh mesh, builds the exact
     RWG + Thin-Wire + Junction BasisSpace, and computes exact N x N matrix sizes and
     memory footprints for c_code, cpp_code, python_code, and CUDA in FP64 & FP32), OR
  2. A parametric planning .cfg file specifying `num_bases = <N>` (and optionally
     `num_tris`, `num_wires`, `max_degree`) without needing a mesh file.

All parameters are specified in a key=value .cfg file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from typing import Dict, Optional, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from utils.common import (  # noqa: E402
    BasisSpace,
    C0,
    ConductorMesh,
    mesh_bounding_diameter,
    parse_cfg_file,
    resolve_config_cli,
)


def format_bytes(num_bytes: float) -> str:
    """Format byte counts in human-readable IEC units (B, KiB, MiB, GiB, TiB)."""
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    val = float(num_bytes)
    for unit in units:
        if abs(val) < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(round(val))} B"
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} PiB"


@dataclass
class ResourceConfig:
    """Input specification for matrix & memory estimation."""

    mesh_path: str = ""
    wire_radius: float = 1e-3
    num_bases_override: int = 0
    num_tris_override: int = 0
    num_wires_override: int = 0
    num_junc_override: int = 0
    max_degree: int = 60

    # Quadrature defaults (for c_code element-level history buffer sizing)
    quad_tri_near: int = 7
    quad_tri_mid: int = 7
    quad_tri_far: int = 3
    quad_wire_near: int = 6
    quad_wire_far: int = 4

    out_json: str = ""

    @classmethod
    def load(cls, path: str | Path) -> ResourceConfig:
        kv = parse_cfg_file(path)
        cfg = cls()
        if "mesh" in kv:
            cfg.mesh_path = kv["mesh"]
        if "wire_radius" in kv:
            cfg.wire_radius = float(kv["wire_radius"])
        if "num_bases" in kv:
            cfg.num_bases_override = int(kv["num_bases"])
        if "num_tris" in kv:
            cfg.num_tris_override = int(kv["num_tris"])
        if "num_wires" in kv:
            cfg.num_wires_override = int(kv["num_wires"])
        if "num_junc" in kv:
            cfg.num_junc_override = int(kv["num_junc"])
        if "max_degree" in kv:
            cfg.max_degree = int(kv["max_degree"])
        elif "degree" in kv:
            cfg.max_degree = int(kv["degree"])
        if "quad_tri_near" in kv:
            cfg.quad_tri_near = int(kv["quad_tri_near"])
        if "quad_tri_mid" in kv:
            cfg.quad_tri_mid = int(kv["quad_tri_mid"])
        if "quad_tri_far" in kv:
            cfg.quad_tri_far = int(kv["quad_tri_far"])
        if "quad_wire_near" in kv:
            cfg.quad_wire_near = int(kv["quad_wire_near"])
        if "quad_wire_far" in kv:
            cfg.quad_wire_far = int(kv["quad_wire_far"])
        if "out_json" in kv:
            cfg.out_json = kv["out_json"]

        if not cfg.mesh_path and cfg.num_bases_override <= 0:
            raise ValueError(
                "Config must specify either 'mesh = <file.msh>' or parametric 'num_bases = <N>'."
            )
        if cfg.max_degree < 0:
            raise ValueError(f"max_degree must be >= 0, got {cfg.max_degree}")
        return cfg


@dataclass
class PrecisionMemoryBreakdown:
    """Detailed memory breakdown for a given scalar precision (4 = float32, 8 = float64)."""

    real_bytes: int
    precision_label: str
    single_dense_matrix_bytes: int
    solution_and_rhs_bytes: int
    c_element_history_bytes: int
    c_peak_bytes: int
    c_marching_bytes: int
    cpp_peak_bytes: int
    python_peak_bytes: int
    cuda_vram_bytes: int
    naive_non_fused_mod_bytes: int
    fused_savings_ratio: float


@dataclass
class ResourceReport:
    """Complete matrix-dimension and memory report for a TD-EFIE MOD problem."""

    source_mode: str  # "gmsh_mesh" or "parametric"
    mesh_path: str
    num_vertices: int
    num_triangles: int
    num_wires: int
    num_rwg: int
    num_wire_bases: int
    num_junc_bases: int
    num_bases: int
    max_degree: int
    num_degrees: int
    matrix_entries: int
    bounding_diameter_m: float
    edge_min_m: float
    edge_avg_m: float
    edge_max_m: float
    suggested_max_freq_hz: float
    cholesky_flops: float
    marching_solve_flops: float
    fp64: PrecisionMemoryBreakdown
    fp32: PrecisionMemoryBreakdown


def _compute_precision_breakdown(
    n_bases: int,
    n_deg: int,
    n_tris: int,
    n_wires: int,
    n_junc: int,
    real_bytes: int,
    q_tri_sum: int,
    q_wire_sum: int,
) -> PrecisionMemoryBreakdown:
    label = "double (FP64)" if real_bytes == 8 else "float (FP32)"
    mat_bytes = n_bases * n_bases * real_bytes
    sol_rhs_bytes = 2 * n_bases * n_deg * real_bytes  # Omega/V_rhs + u_all

    # c_code element-level fused history tables (E_tri[3], D_tri, E_seg[2], D_seg, e_junc, d_junc)
    c_elem_hist = (
        (3 * n_tris * q_tri_sum + n_tris) * n_deg * real_bytes
        + (3 * n_wires * q_wire_sum + n_wires) * n_deg * real_bytes
        + (2 * n_junc * n_deg * real_bytes)
    )
    # c_code peak: Step 2 handoff holds host (alpha, beta, Z) + linsolve (Z_fac, op_alpha, op_beta)
    c_handoff_peak = 6 * mat_bytes + sol_rhs_bytes
    # c_code steady-state during Step 5 marching: linsolve (Z_fac, op_alpha, op_beta) + history + u/Omega
    c_march = 3 * mat_bytes + sol_rhs_bytes + c_elem_hist
    c_peak = max(c_handoff_peak, c_march)

    # cpp_code peak: alpha + beta + z_mat + solver factorized Z + v_rhs + weights + double e_hist/d_hist
    cpp_hist = 2 * n_bases * n_deg * 8  # always stored as std::vector<double>
    cpp_peak = 4 * mat_bytes + sol_rhs_bytes + cpp_hist

    # python_code peak: DenseMatrix(array('d'/'f')) for alpha, beta, z_mat, Z_fac, v_rhs, weights
    # + Python list-of-floats for e_hist & d_hist (~32 bytes/entry for float object + pointer)
    py_hist = 2 * n_bases * n_deg * 32
    py_peak = 4 * mat_bytes + sol_rhs_bytes + py_hist

    # CUDA VRAM: Z_factor + alpha + beta on device (~5% extra cuSOLVER buffer margin)
    cuda_vram = int(math.ceil(3.05 * mat_bytes))

    # Naive non-fused MOD storing explicit A^{(k)}, B^{(k)} for k = 1..I plus alpha, beta, Z
    max_deg = n_deg - 1
    naive_bytes = (2 * max_deg + 3) * mat_bytes + sol_rhs_bytes
    savings = (naive_bytes / cpp_peak) if cpp_peak > 0 else 1.0

    return PrecisionMemoryBreakdown(
        real_bytes=real_bytes,
        precision_label=label,
        single_dense_matrix_bytes=mat_bytes,
        solution_and_rhs_bytes=sol_rhs_bytes,
        c_element_history_bytes=c_elem_hist,
        c_peak_bytes=c_peak,
        c_marching_bytes=c_march,
        cpp_peak_bytes=cpp_peak,
        python_peak_bytes=py_peak,
        cuda_vram_bytes=cuda_vram,
        naive_non_fused_mod_bytes=naive_bytes,
        fused_savings_ratio=savings,
    )


def estimate_resources(cfg: ResourceConfig) -> ResourceReport:
    """Analyze mesh (or parametric inputs) and compute exact matrix & memory estimates."""
    if cfg.mesh_path:
        mesh = ConductorMesh.load_msh(cfg.mesh_path, default_wire_radius=cfg.wire_radius)
        space = BasisSpace(mesh)
        source_mode = "gmsh_mesh"
        n_verts = len(mesh.vertices)
        n_tris = len(mesh.triangles)
        n_wires = len(mesh.wires)
        n_rwg = len(space.rwg_ids)
        n_wire_b = len(space.wire_ids)
        n_junc_b = len(space.junction_ids)
        n_bases = len(space)
        diam = mesh_bounding_diameter(mesh)

        # Edge length statistics across triangles and wire segments
        edge_lengths = []
        seen_edges = set()
        for tri in mesh.triangles:
            v0, v1, v2 = tri.vertex_ids
            for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                key = (a, b) if a < b else (b, a)
                if key not in seen_edges:
                    seen_edges.add(key)
                    edge_lengths.append(mesh.vertices[a].distance_to(mesh.vertices[b]))
        for seg in mesh.wires:
            edge_lengths.append(seg.length)

        if edge_lengths:
            e_min = min(edge_lengths)
            e_avg = sum(edge_lengths) / len(edge_lengths)
            e_max = max(edge_lengths)
            f_max = C0 / (10.0 * e_max) if e_max > 0.0 else 0.0
        else:
            e_min = e_avg = e_max = f_max = 0.0
    else:
        source_mode = "parametric"
        n_bases = cfg.num_bases_override
        n_rwg = max(0, n_bases - cfg.num_wires_override - cfg.num_junc_override)
        n_wire_b = cfg.num_wires_override
        n_junc_b = cfg.num_junc_override
        n_tris = cfg.num_tris_override if cfg.num_tris_override > 0 else int(round(n_rwg * 2.0 / 3.0))
        n_wires = cfg.num_wires_override
        n_verts = 0
        diam = e_min = e_avg = e_max = f_max = 0.0

    n_deg = cfg.max_degree + 1
    q_tri_sum = cfg.quad_tri_near + cfg.quad_tri_mid + cfg.quad_tri_far
    q_wire_sum = cfg.quad_wire_near + cfg.quad_wire_far

    fp64 = _compute_precision_breakdown(
        n_bases, n_deg, n_tris, n_wires, n_junc_b, 8, q_tri_sum, q_wire_sum
    )
    fp32 = _compute_precision_breakdown(
        n_bases, n_deg, n_tris, n_wires, n_junc_b, 4, q_tri_sum, q_wire_sum
    )

    cholesky_flops = (n_bases ** 3) / 3.0
    marching_solve_flops = 2.0 * n_deg * (n_bases ** 2)

    report = ResourceReport(
        source_mode=source_mode,
        mesh_path=cfg.mesh_path,
        num_vertices=n_verts,
        num_triangles=n_tris,
        num_wires=n_wires,
        num_rwg=n_rwg,
        num_wire_bases=n_wire_b,
        num_junc_bases=n_junc_b,
        num_bases=n_bases,
        max_degree=cfg.max_degree,
        num_degrees=n_deg,
        matrix_entries=n_bases * n_bases,
        bounding_diameter_m=diam,
        edge_min_m=e_min,
        edge_avg_m=e_avg,
        edge_max_m=e_max,
        suggested_max_freq_hz=f_max,
        cholesky_flops=cholesky_flops,
        marching_solve_flops=marching_solve_flops,
        fp64=fp64,
        fp32=fp32,
    )

    if cfg.out_json:
        out_p = Path(cfg.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")

    return report


def format_report(r: ResourceReport) -> str:
    """Render a clean human-readable summary table."""
    lines = [
        "======================================================================",
        "  em-mod TD-EFIE Matrix Size & Memory Estimator",
        "======================================================================",
    ]
    if r.source_mode == "gmsh_mesh":
        lines.append(f"  Mesh file           : {r.mesh_path}")
        lines.append(
            f"  Geometry elements   : {r.num_vertices:,} vertices, "
            f"{r.num_triangles:,} triangles, {r.num_wires:,} wire segments"
        )
        lines.append(
            f"  Mesh size metrics   : D = {r.bounding_diameter_m:.4g} m | "
            f"edge min/avg/max = {r.edge_min_m:.4g} / {r.edge_avg_m:.4g} / {r.edge_max_m:.4g} m"
        )
        if r.suggested_max_freq_hz > 0.0:
            lines.append(
                f"  Suggested f_max     : {r.suggested_max_freq_hz * 1e-6:.2f} MHz (lambda/10 rule)"
            )
    else:
        lines.append("  Mode                : Parametric (no mesh file)")

    lines.extend(
        [
            "----------------------------------------------------------------------",
            f"  Spatial unknowns N  : {r.num_bases:,} "
            f"(RWG={r.num_rwg:,}, WIRE={r.num_wire_bases:,}, JUNCTION={r.num_junc_bases:,})",
            f"  Dense matrix shape  : {r.num_bases:,} x {r.num_bases:,} ({r.matrix_entries:,} entries)",
            f"  Laguerre degrees    : I = {r.max_degree} ({r.num_degrees} expansion terms per basis)",
            f"  Factorization work  : {r.cholesky_flops / 1e9:.4g} GFLOPs (Cholesky 1/3 N^3), "
            f"{r.marching_solve_flops / 1e9:.4g} GFLOPs ({r.num_degrees} triangular solves)",
            "----------------------------------------------------------------------",
            f"  {'Memory Component':<34} {'FP64 (double)':>15} {'FP32 (float)':>15}",
            "----------------------------------------------------------------------",
            f"  {'Single dense matrix (alpha/beta/Z)':<34} "
            f"{format_bytes(r.fp64.single_dense_matrix_bytes):>15} "
            f"{format_bytes(r.fp32.single_dense_matrix_bytes):>15}",
            f"  {'Solution u + RHS Omega (N x (I+1))':<34} "
            f"{format_bytes(r.fp64.solution_and_rhs_bytes):>15} "
            f"{format_bytes(r.fp32.solution_and_rhs_bytes):>15}",
            f"  {'c_code element history buffers':<34} "
            f"{format_bytes(r.fp64.c_element_history_bytes):>15} "
            f"{format_bytes(r.fp32.c_element_history_bytes):>15}",
            "----------------------------------------------------------------------",
            f"  {'c_code   Peak RAM (Step 2 / March)':<34} "
            f"{format_bytes(r.fp64.c_peak_bytes):>15} "
            f"{format_bytes(r.fp32.c_peak_bytes):>15}",
            f"  {'c_code   Steady-State Marching RAM':<34} "
            f"{format_bytes(r.fp64.c_marching_bytes):>15} "
            f"{format_bytes(r.fp32.c_marching_bytes):>15}",
            f"  {'cpp_code Peak RAM':<34} "
            f"{format_bytes(r.fp64.cpp_peak_bytes):>15} "
            f"{format_bytes(r.fp32.cpp_peak_bytes):>15}",
            f"  {'python_code Peak RAM (est.)':<34} "
            f"{format_bytes(r.fp64.python_peak_bytes):>15} "
            f"{format_bytes(r.fp32.python_peak_bytes):>15}",
            f"  {'CUDA GPU VRAM (Z_fac, alpha, beta)':<34} "
            f"{format_bytes(r.fp64.cuda_vram_bytes):>15} "
            f"{format_bytes(r.fp32.cuda_vram_bytes):>15}",
            "----------------------------------------------------------------------",
            f"  {'Naive non-fused MOD (2I+3 mats)':<34} "
            f"{format_bytes(r.fp64.naive_non_fused_mod_bytes):>15} "
            f"{format_bytes(r.fp32.naive_non_fused_mod_bytes):>15}",
            f"  {'Fused MOD RAM savings factor':<34} "
            f"{r.fp64.fused_savings_ratio:>14.1f}x "
            f"{r.fp32.fused_savings_ratio:>14.1f}x",
            "======================================================================",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    try:
        cfg_path = resolve_config_cli(
            args,
            prog="python3 utils/estimate_resources.py",
            description="Estimate TD-EFIE MOD matrix dimensions and RAM/VRAM usage from a .cfg file.",
        )
        if cfg_path is None:
            return 0
        cfg = ResourceConfig.load(cfg_path)
        report = estimate_resources(cfg)
        print(format_report(report))
        if cfg.out_json:
            print(f"[estimate_resources] wrote JSON report -> {cfg.out_json}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
