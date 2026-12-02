#!/usr/bin/env python3
"""Compute PEC surface & wire current distributions and export Gmsh .msh post-processing views.

Reads a pre-existing Gmsh .msh geometry and solved Laguerre basis weights CSV (from c_code,
cpp_code, or python_code), evaluates surface current density J_s [A/m] (RWG + wire-to-surface
junction radial fans) on triangles and thin-wire current I_w [A] on wire segments in either
the time domain or frequency domain, and exports a self-contained Gmsh v2.2 ASCII .msh file
with $ElementData views ready to open directly in Gmsh (`gmsh <out_msh>`).

All parameters are specified in a key=value .cfg file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

# Support direct execution (`python3 utils/current_distribution.py <cfg>`) and package import.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from utils.common import (  # noqa: E402
    BasisSpace,
    ConductorMesh,
    JobConfig,
    LaguerreSolution,
    RwgEdgeBasis,
    Vec3,
    WireSurfaceJunctionBasis,
    WireTriangularBasis,
    parse_bool,
    parse_cfg_file,
    parse_float_list,
    resolve_config_cli,
)


@dataclass
class CurrentDistributionConfig:
    """Configuration for current distribution post-processing."""

    mesh_path: str = ""
    weights_csv: str = ""
    wire_radius: float = 1e-3
    domain: str = "time"  # "time" or "frequency"

    # Time-domain sampling
    t_start: float = 0.0
    t_end: float = 40e-9
    n_times: int = 41
    explicit_times: List[float] = field(default_factory=list)

    # Frequency-domain sampling
    frequencies_hz: List[float] = field(default_factory=list)

    # Display options
    include_vectors: bool = False
    log_scale: bool = True
    log_dynamic_range_db: float = 60.0
    log_floor_db: Optional[float] = None

    # Outputs
    out_msh: str = "current_distribution.msh"
    out_summary_csv: str = ""

    @classmethod
    def load(cls, path: str | Path) -> CurrentDistributionConfig:
        kv = parse_cfg_file(path)
        cfg = cls()

        # Optional inheritance from an existing solver .cfg file
        if "solver_config" in kv and kv["solver_config"]:
            sc = JobConfig.load(kv["solver_config"])
            cfg.mesh_path = sc.mesh_path
            cfg.wire_radius = sc.wire_radius
            if sc.out_laguerre_csv:
                cfg.weights_csv = sc.out_laguerre_csv
            if sc.out_n_times > 0:
                cfg.t_start = sc.out_t_start
                cfg.t_end = sc.out_t_end

        if "mesh" in kv:
            cfg.mesh_path = kv["mesh"]
        if "weights_csv" in kv:
            cfg.weights_csv = kv["weights_csv"]
        if "wire_radius" in kv:
            cfg.wire_radius = float(kv["wire_radius"])
        if "domain" in kv:
            cfg.domain = kv["domain"].strip().lower()
        if "t_start" in kv:
            cfg.t_start = float(kv["t_start"])
        if "t_end" in kv:
            cfg.t_end = float(kv["t_end"])
        if "n_times" in kv:
            cfg.n_times = int(kv["n_times"])
        if "times" in kv:
            cfg.explicit_times = parse_float_list(kv["times"])
        if "frequencies_hz" in kv:
            cfg.frequencies_hz = parse_float_list(kv["frequencies_hz"])
        elif "frequency_hz" in kv:
            cfg.frequencies_hz = parse_float_list(kv["frequency_hz"])
        if "include_vectors" in kv:
            cfg.include_vectors = parse_bool(kv["include_vectors"], default=False)
        if "log_scale" in kv:
            cfg.log_scale = parse_bool(kv["log_scale"], default=True)
        if "log_dynamic_range_db" in kv:
            cfg.log_dynamic_range_db = float(kv["log_dynamic_range_db"])
        if "log_floor_db" in kv and kv["log_floor_db"]:
            cfg.log_floor_db = float(kv["log_floor_db"])
        if "out_msh" in kv:
            cfg.out_msh = kv["out_msh"]
        if "out_summary_csv" in kv:
            cfg.out_summary_csv = kv["out_summary_csv"]

        if not cfg.mesh_path:
            raise ValueError("Config must specify 'mesh = <file.msh>' (or 'solver_config = <job.cfg>').")
        if not cfg.weights_csv:
            raise ValueError(
                "Config must specify 'weights_csv = <laguerre_weights.csv>' (or 'solver_config = <job.cfg>')."
            )
        if cfg.domain not in ("time", "frequency"):
            raise ValueError(f"Unsupported domain {cfg.domain!r}; expected 'time' or 'frequency'.")
        if cfg.domain == "frequency" and not cfg.frequencies_hz:
            raise ValueError("Frequency-domain mode requires 'frequency_hz' or 'frequencies_hz'.")
        if cfg.log_dynamic_range_db <= 0.0:
            raise ValueError(
                f"log_dynamic_range_db must be positive, got {cfg.log_dynamic_range_db}"
            )
        return cfg

    def sample_times(self) -> List[float]:
        if self.explicit_times:
            return list(self.explicit_times)
        if self.n_times <= 1:
            return [self.t_start]
        dt = (self.t_end - self.t_start) / (self.n_times - 1)
        return [self.t_start + k * dt for k in range(self.n_times)]


class CurrentDistributionEvaluator:
    """Evaluates surface current density J_s on triangles and wire current I_w on segments."""

    def __init__(self, space: BasisSpace) -> None:
        self.space = space
        self.mesh = space.mesh

        # Precompute static basis vector values at every triangle centroid & wire midpoint
        self._tri_contribs: List[List[Tuple[int, Vec3]]] = [
            [] for _ in range(len(self.mesh.triangles))
        ]
        self._wire_contribs: List[List[Tuple[int, Vec3]]] = [
            [] for _ in range(len(self.mesh.wires))
        ]

        # 1. RWG basis contributions at triangle centroids
        for tri in self.mesh.triangles:
            rc = tri.centroid
            for ref in space.tri_to_rwgs[tri.tri_id]:
                rwg = space.bases[ref.basis_id]
                assert isinstance(rwg, RwgEdgeBasis)
                fval = rwg.eval_on(rc, ref.is_plus)
                self._tri_contribs[tri.tri_id].append((ref.basis_id, fval))

        # 2. Wire-to-surface junction radial surface fan contributions at triangle centroids:
        #    f_j^surf(r) = -(1 - s^2) / (Theta_sum * |r - v_j|^2) * (r - v_j),
        #    with s = 2/3 at centroid => (1 - s^2) = 5/9.
        for jid in space.junction_ids:
            jb = space.bases[jid]
            assert isinstance(jb, WireSurfaceJunctionBasis)
            vj = jb.vertex_pos
            for sector in jb.fan:
                tri = self.mesh.triangles[sector.tri_id]
                dr = tri.centroid - vj
                r2 = dr.norm_sq()
                if r2 > 1e-30:
                    coeff = -(5.0 / 9.0) / (jb.total_angle * r2)
                    self._tri_contribs[sector.tri_id].append((jid, dr * coeff))

        # 3. Thin-wire & junction wire-half contributions at wire segment midpoints
        for seg in self.mesh.wires:
            rm = seg.midpoint
            for ref in space.wire_to_bases[seg.wire_id]:
                b = space.bases[ref.basis_id]
                if ref.is_junction:
                    assert isinstance(b, WireSurfaceJunctionBasis)
                    fval = b.eval_wire(rm)
                else:
                    assert isinstance(b, WireTriangularBasis)
                    fval = b.eval_on(rm, ref.is_plus)
                self._wire_contribs[seg.wire_id].append((ref.basis_id, fval))

    def eval_real_fields(
        self, basis_currents: Sequence[float]
    ) -> Tuple[List[Vec3], List[Vec3]]:
        """Evaluate real J_s(r_c) on all triangles and I_w(r_m) on all wire segments."""
        j_tris: List[Vec3] = []
        for contribs in self._tri_contribs:
            jx = jy = jz = 0.0
            for bid, fv in contribs:
                amp = basis_currents[bid]
                jx += amp * fv.x
                jy += amp * fv.y
                jz += amp * fv.z
            j_tris.append(Vec3(jx, jy, jz))

        i_wires: List[Vec3] = []
        for contribs in self._wire_contribs:
            ix = iy = iz = 0.0
            for bid, fv in contribs:
                amp = basis_currents[bid]
                ix += amp * fv.x
                iy += amp * fv.y
                iz += amp * fv.z
            i_wires.append(Vec3(ix, iy, iz))

        return j_tris, i_wires

    def eval_complex_fields(
        self, basis_phasors: Sequence[complex]
    ) -> Tuple[List[Tuple[complex, complex, complex]], List[Tuple[complex, complex, complex]]]:
        """Evaluate complex phasors J_s(r_c, w) on triangles and I_w(r_m, w) on wires."""
        j_tris: List[Tuple[complex, complex, complex]] = []
        for contribs in self._tri_contribs:
            jx = jy = jz = 0j
            for bid, fv in contribs:
                amp = basis_phasors[bid]
                jx += amp * fv.x
                jy += amp * fv.y
                jz += amp * fv.z
            j_tris.append((jx, jy, jz))

        i_wires: List[Tuple[complex, complex, complex]] = []
        for contribs in self._wire_contribs:
            ix = iy = iz = 0j
            for bid, fv in contribs:
                amp = basis_phasors[bid]
                ix += amp * fv.x
                iy += amp * fv.y
                iz += amp * fv.z
            i_wires.append((ix, iy, iz))

        return j_tris, i_wires


def _append_element_data_scalar(
    lines: List[str],
    view_name: str,
    step_val: float,
    step_idx: int,
    elem_ids: Sequence[int],
    values: Sequence[float],
) -> None:
    lines.append("$ElementData")
    lines.append("1")
    lines.append(f'"{view_name}"')
    lines.append("1")
    lines.append(f"{step_val:.15g}")
    lines.append("3")
    lines.append(str(step_idx))
    lines.append("1")
    lines.append(str(len(elem_ids)))
    for eid, val in zip(elem_ids, values):
        lines.append(f"{eid} {val:.15g}")
    lines.append("$EndElementData")


def _append_element_data_vector(
    lines: List[str],
    view_name: str,
    step_val: float,
    step_idx: int,
    elem_ids: Sequence[int],
    vectors: Sequence[Vec3],
) -> None:
    lines.append("$ElementData")
    lines.append("1")
    lines.append(f'"{view_name}"')
    lines.append("1")
    lines.append(f"{step_val:.15g}")
    lines.append("3")
    lines.append(str(step_idx))
    lines.append("3")
    lines.append(str(len(elem_ids)))
    for eid, v in zip(elem_ids, vectors):
        lines.append(f"{eid} {v.x:.15g} {v.y:.15g} {v.z:.15g}")
    lines.append("$EndElementData")


def _build_base_msh_lines(mesh: ConductorMesh) -> Tuple[List[str], List[int], List[int]]:
    """Build Gmsh MSH v2.2 mesh section lines and return (lines, tri_elem_ids, wire_elem_ids)."""
    wire_radii: List[float] = []
    for seg in mesh.wires:
        if not any(abs(r - seg.radius) <= 1e-12 * (r + 1.0) for r in wire_radii):
            wire_radii.append(seg.radius)

    has_surf = len(mesh.triangles) > 0
    surf_ptag = len(wire_radii) + 1

    lines: List[str] = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(wire_radii) + (1 if has_surf else 0)),
    ]
    for idx, rad in enumerate(wire_radii, start=1):
        lines.append(f'1 {idx} "wire_r={rad:.15g}"')
    if has_surf:
        lines.append(f'2 {surf_ptag} "PEC_surface"')
    lines.append("$EndPhysicalNames")

    lines.append("$Nodes")
    lines.append(str(len(mesh.vertices)))
    for idx, v in enumerate(mesh.vertices, start=1):
        lines.append(f"{idx} {v.x:.15g} {v.y:.15g} {v.z:.15g}")
    lines.append("$EndNodes")

    lines.append("$Elements")
    lines.append(str(len(mesh.triangles) + len(mesh.wires)))
    eid = 1
    tri_eids: List[int] = []
    for tri in mesh.triangles:
        v0, v1, v2 = tri.vertex_ids
        lines.append(f"{eid} 2 2 {surf_ptag} 1 {v0 + 1} {v1 + 1} {v2 + 1}")
        tri_eids.append(eid)
        eid += 1

    wire_eids: List[int] = []
    for seg in mesh.wires:
        ptag = 1
        for idx, rad in enumerate(wire_radii, start=1):
            if abs(rad - seg.radius) <= 1e-12 * (seg.radius + 1.0):
                ptag = idx
                break
        lines.append(f"{eid} 1 2 {ptag} {ptag} {seg.v0 + 1} {seg.v1 + 1}")
        wire_eids.append(eid)
        eid += 1
    lines.append("$EndElements")
    return lines, tri_eids, wire_eids


def _to_db_values(
    values: Sequence[float],
    peak_global: float,
    dynamic_range_db: float,
    explicit_floor_db: Optional[float],
) -> List[float]:
    """Convert non-negative magnitudes to 20*log10(v) clamped at a clean dB floor."""
    if explicit_floor_db is not None:
        floor_db = explicit_floor_db
        floor_amp = 10.0 ** (floor_db / 20.0)
    elif peak_global > 0.0:
        floor_db = 20.0 * math.log10(peak_global) - dynamic_range_db
        floor_amp = peak_global * (10.0 ** (-dynamic_range_db / 20.0))
    else:
        floor_db = -dynamic_range_db
        floor_amp = 0.0
    return [20.0 * math.log10(v) if (v > floor_amp and v > 0.0) else floor_db for v in values]


def generate_current_distribution(cfg: CurrentDistributionConfig) -> Dict[str, float]:
    """Run current distribution calculation and write Gmsh .msh (+ optional summary CSV)."""
    mesh = ConductorMesh.load_msh(cfg.mesh_path, default_wire_radius=cfg.wire_radius)
    space = BasisSpace(mesh)
    sol = LaguerreSolution.load_csv(cfg.weights_csv, space)
    evaluator = CurrentDistributionEvaluator(space)

    lines, tri_eids, wire_eids = _build_base_msh_lines(mesh)
    summary_rows: List[Tuple[float, float, float, float, float]] = []

    peak_js_global = 0.0
    peak_iw_global = 0.0

    if cfg.domain == "time":
        times = cfg.sample_times()
        frames_t: List[Tuple[float, List[float], List[Vec3], List[float], List[Vec3]]] = []
        for t in times:
            i_weights = sol.reconstruct_currents_at(t)
            j_tris, i_wires = evaluator.eval_real_fields(i_weights)

            if tri_eids:
                j_mags = [v.norm() for v in j_tris]
                max_j = max(j_mags)
                rms_j = math.sqrt(sum(m * m for m in j_mags) / len(j_mags))
            else:
                j_mags = []
                max_j = rms_j = 0.0

            if wire_eids:
                w_mags = [v.norm() for v in i_wires]
                max_w = max(w_mags)
                rms_w = math.sqrt(sum(m * m for m in w_mags) / len(w_mags))
            else:
                w_mags = []
                max_w = rms_w = 0.0

            peak_js_global = max(peak_js_global, max_j)
            peak_iw_global = max(peak_iw_global, max_w)
            summary_rows.append((t, max_j, rms_j, max_w, rms_w))
            frames_t.append(
                (t, j_mags, j_tris if cfg.include_vectors else [], w_mags, i_wires if cfg.include_vectors else [])
            )

        surf_view = "|J_surface| (dB A/m)" if cfg.log_scale else "|J_surface| (A/m)"
        wire_view = "|I_wire| (dB A)" if cfg.log_scale else "|I_wire| (A)"

        for step_idx, (t, j_mags, j_tris, w_mags, i_wires) in enumerate(frames_t):
            if tri_eids:
                surf_vals = (
                    _to_db_values(j_mags, peak_js_global, cfg.log_dynamic_range_db, cfg.log_floor_db)
                    if cfg.log_scale
                    else j_mags
                )
                _append_element_data_scalar(lines, surf_view, t, step_idx, tri_eids, surf_vals)
                if cfg.include_vectors:
                    _append_element_data_vector(lines, "J_surface (A/m)", t, step_idx, tri_eids, j_tris)

            if wire_eids:
                wire_vals = (
                    _to_db_values(w_mags, peak_iw_global, cfg.log_dynamic_range_db, cfg.log_floor_db)
                    if cfg.log_scale
                    else w_mags
                )
                _append_element_data_scalar(lines, wire_view, t, step_idx, wire_eids, wire_vals)
                if cfg.include_vectors:
                    _append_element_data_vector(lines, "I_wire (A)", t, step_idx, wire_eids, i_wires)
    else:
        frames_f: List[
            Tuple[float, List[float], List[Vec3], List[Vec3], List[float], List[Vec3], List[Vec3]]
        ] = []
        for freq in cfg.frequencies_hz:
            phasors = sol.fourier_currents(freq)
            j_tris_c, i_wires_c = evaluator.eval_complex_fields(phasors)

            if tri_eids:
                j_mags = [
                    math.sqrt(abs(jx) ** 2 + abs(jy) ** 2 + abs(jz) ** 2)
                    for jx, jy, jz in j_tris_c
                ]
                j_re = [Vec3(jx.real, jy.real, jz.real) for jx, jy, jz in j_tris_c] if cfg.include_vectors else []
                j_im = [Vec3(jx.imag, jy.imag, jz.imag) for jx, jy, jz in j_tris_c] if cfg.include_vectors else []
                max_j = max(j_mags)
                rms_j = math.sqrt(sum(m * m for m in j_mags) / len(j_mags))
            else:
                j_mags, j_re, j_im = [], [], []
                max_j = rms_j = 0.0

            if wire_eids:
                w_mags = [
                    math.sqrt(abs(ix) ** 2 + abs(iy) ** 2 + abs(iz) ** 2)
                    for ix, iy, iz in i_wires_c
                ]
                w_re = [Vec3(ix.real, iy.real, iz.real) for ix, iy, iz in i_wires_c] if cfg.include_vectors else []
                w_im = [Vec3(ix.imag, iy.imag, iz.imag) for ix, iy, iz in i_wires_c] if cfg.include_vectors else []
                max_w = max(w_mags)
                rms_w = math.sqrt(sum(m * m for m in w_mags) / len(w_mags))
            else:
                w_mags, w_re, w_im = [], [], []
                max_w = rms_w = 0.0

            peak_js_global = max(peak_js_global, max_j)
            peak_iw_global = max(peak_iw_global, max_w)
            summary_rows.append((freq, max_j, rms_j, max_w, rms_w))
            frames_f.append((freq, j_mags, j_re, j_im, w_mags, w_re, w_im))

        surf_view = "|J_surface(f)| (dB A*s/m)" if cfg.log_scale else "|J_surface(f)| (A*s/m)"
        wire_view = "|I_wire(f)| (dB A*s)" if cfg.log_scale else "|I_wire(f)| (A*s)"

        for step_idx, (freq, j_mags, j_re, j_im, w_mags, w_re, w_im) in enumerate(frames_f):
            if tri_eids:
                surf_vals = (
                    _to_db_values(j_mags, peak_js_global, cfg.log_dynamic_range_db, cfg.log_floor_db)
                    if cfg.log_scale
                    else j_mags
                )
                _append_element_data_scalar(lines, surf_view, freq, step_idx, tri_eids, surf_vals)
                if cfg.include_vectors:
                    _append_element_data_vector(lines, "Re{J_surface(f)} (A*s/m)", freq, step_idx, tri_eids, j_re)
                    _append_element_data_vector(lines, "Im{J_surface(f)} (A*s/m)", freq, step_idx, tri_eids, j_im)

            if wire_eids:
                wire_vals = (
                    _to_db_values(w_mags, peak_iw_global, cfg.log_dynamic_range_db, cfg.log_floor_db)
                    if cfg.log_scale
                    else w_mags
                )
                _append_element_data_scalar(lines, wire_view, freq, step_idx, wire_eids, wire_vals)
                if cfg.include_vectors:
                    _append_element_data_vector(lines, "Re{I_wire(f)} (A*s)", freq, step_idx, wire_eids, w_re)
                    _append_element_data_vector(lines, "Im{I_wire(f)} (A*s)", freq, step_idx, wire_eids, w_im)

    out_msh = Path(cfg.out_msh)
    out_msh.parent.mkdir(parents=True, exist_ok=True)
    out_msh.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if cfg.out_summary_csv:
        out_csv = Path(cfg.out_summary_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        axis_label = "time_s" if cfg.domain == "time" else "frequency_hz"
        csv_lines = [
            f"# em-mod Current Distribution Summary ({cfg.domain} domain)",
            f"{axis_label},max_J_surface,rms_J_surface,max_I_wire,rms_I_wire",
        ]
        for xval, mj, rj, mw, rw in summary_rows:
            csv_lines.append(f"{xval:.15g},{mj:.15g},{rj:.15g},{mw:.15g},{rw:.15g}")
        out_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    return {
        "num_steps": float(len(summary_rows)),
        "num_triangles": float(len(tri_eids)),
        "num_wires": float(len(wire_eids)),
        "peak_J_surface": peak_js_global,
        "peak_I_wire": peak_iw_global,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    try:
        cfg_path = resolve_config_cli(
            args,
            prog="python3 utils/current_distribution.py",
            description="Compute PEC surface & wire current distributions for Gmsh display.",
        )
        if cfg_path is None:
            return 0
        cfg = CurrentDistributionConfig.load(cfg_path)
        stats = generate_current_distribution(cfg)
        scale_str = "log(dB)" if cfg.log_scale else "linear"
        vec_str = "on" if cfg.include_vectors else "off"
        print(
            f"[current_distribution] domain={cfg.domain}, scale={scale_str}, vectors={vec_str}, "
            f"steps={int(stats['num_steps'])}, tris={int(stats['num_triangles'])}, "
            f"wires={int(stats['num_wires'])}, peak_|J_s|={stats['peak_J_surface']:.6g}, "
            f"peak_|I_w|={stats['peak_I_wire']:.6g} -> {cfg.out_msh}"
        )
        if cfg.out_summary_csv:
            print(f"[current_distribution] wrote summary CSV -> {cfg.out_summary_csv}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
