#!/usr/bin/env python3
"""Compute 3D far-field scattering (RCS) & antenna radiation patterns for Gmsh display.

Reads a pre-existing Gmsh .msh PEC geometry and solved Laguerre basis weights CSV (from
c_code, cpp_code, or python_code), evaluates exact frequency-domain far-field radiation
vectors via the analytical Laguerre Fourier transform (and optional transient time-domain
far-field waveforms), and outputs:
  1. A 3D deformed-balloon Gmsh v2.2 ASCII .msh file with $NodeData views (and optional
     embedded PEC structure at the origin) ready to open directly in Gmsh (`gmsh <out_msh>`).
  2. A CSV table of (theta, phi, |E_theta|, |E_phi|, |E_far|, RCS, Directivity) for 2D cuts.

All parameters are specified in a key=value .cfg file.
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from utils.common import (  # noqa: E402
    BasisSpace,
    C0,
    ConductorMesh,
    ETA0,
    FOUR_PI,
    GaussLegendreRule,
    JobConfig,
    LaguerreSolution,
    MU0,
    PI,
    RwgEdgeBasis,
    TriangleQuadrature,
    Vec3,
    WireSurfaceJunctionBasis,
    WireTriangularBasis,
    mesh_bounding_diameter,
    parse_bool,
    parse_cfg_file,
    parse_float_list,
    pulse_fourier_spectrum,
    resolve_config_cli,
)


@dataclass
class ScatteringPatternConfig:
    """Configuration for far-field scattering / radiation pattern post-processing."""

    mesh_path: str = ""
    weights_csv: str = ""
    solver_config: str = ""
    wire_radius: float = 1e-3

    # Pattern mode: "auto" (plane_wave -> rcs, wire_voltage -> radiation), "rcs", or "radiation"
    mode: str = "auto"

    # Frequency-domain pattern grid
    frequencies_hz: List[float] = field(default_factory=lambda: [150e6])
    n_theta: int = 37   # 0..180 deg inclusive (5-deg steps)
    n_phi: int = 72     # 0..360 deg periodic (5-deg steps)

    # Spatial quadrature orders for far-field radiation integrals
    quad_tri: int = 3
    quad_wire: int = 4
    quad_junc: int = 6

    # Gmsh 3D balloon visualization controls
    scale_mode: str = "db"         # "db" or "linear"
    db_dynamic_range: float = 40.0
    pattern_radius: float = 0.0    # <= 0 selects 1.5 * max(mesh_diameter, 1.0)
    embed_mesh: bool = True

    # Optional transient time-domain far-field waveform at (obs_theta_deg, obs_phi_deg)
    out_time_csv: str = ""
    obs_theta_deg: float = 0.0
    obs_phi_deg: float = 0.0
    t_start: float = 0.0
    t_end: float = 50e-9
    n_times: int = 201

    # Primary outputs
    out_msh: str = "scattering_pattern.msh"
    out_csv: str = ""

    @classmethod
    def load(cls, path: str | Path) -> ScatteringPatternConfig:
        kv = parse_cfg_file(path)
        cfg = cls()

        if "solver_config" in kv and kv["solver_config"]:
            cfg.solver_config = kv["solver_config"]
            sc = JobConfig.load(cfg.solver_config)
            cfg.mesh_path = sc.mesh_path
            cfg.wire_radius = sc.wire_radius
            if sc.out_laguerre_csv:
                cfg.weights_csv = sc.out_laguerre_csv
            if sc.out_n_times > 0:
                cfg.t_start = sc.out_t_start
                cfg.t_end = sc.out_t_end
                cfg.n_times = sc.out_n_times

        if "mesh" in kv:
            cfg.mesh_path = kv["mesh"]
        if "weights_csv" in kv:
            cfg.weights_csv = kv["weights_csv"]
        if "wire_radius" in kv:
            cfg.wire_radius = float(kv["wire_radius"])
        if "mode" in kv:
            cfg.mode = kv["mode"].strip().lower()
        if "frequencies_hz" in kv:
            cfg.frequencies_hz = parse_float_list(kv["frequencies_hz"])
        elif "frequency_hz" in kv:
            cfg.frequencies_hz = parse_float_list(kv["frequency_hz"])
        if "n_theta" in kv:
            cfg.n_theta = int(kv["n_theta"])
        if "n_phi" in kv:
            cfg.n_phi = int(kv["n_phi"])
        if "quad_tri" in kv:
            cfg.quad_tri = int(kv["quad_tri"])
        if "quad_wire" in kv:
            cfg.quad_wire = int(kv["quad_wire"])
        if "quad_junc" in kv:
            cfg.quad_junc = int(kv["quad_junc"])
        if "scale_mode" in kv:
            cfg.scale_mode = kv["scale_mode"].strip().lower()
        if "db_dynamic_range" in kv:
            cfg.db_dynamic_range = float(kv["db_dynamic_range"])
        if "pattern_radius" in kv:
            cfg.pattern_radius = float(kv["pattern_radius"])
        if "embed_mesh" in kv:
            cfg.embed_mesh = parse_bool(kv["embed_mesh"], default=True)
        if "out_msh" in kv:
            cfg.out_msh = kv["out_msh"]
        if "out_csv" in kv:
            cfg.out_csv = kv["out_csv"]
        if "out_time_csv" in kv:
            cfg.out_time_csv = kv["out_time_csv"]
        if "obs_theta_deg" in kv:
            cfg.obs_theta_deg = float(kv["obs_theta_deg"])
        if "obs_phi_deg" in kv:
            cfg.obs_phi_deg = float(kv["obs_phi_deg"])
        if "t_start" in kv:
            cfg.t_start = float(kv["t_start"])
        if "t_end" in kv:
            cfg.t_end = float(kv["t_end"])
        if "n_times" in kv:
            cfg.n_times = int(kv["n_times"])

        if not cfg.mesh_path:
            raise ValueError("Config must specify 'mesh = <file.msh>' (or 'solver_config').")
        if not cfg.weights_csv:
            raise ValueError("Config must specify 'weights_csv = <laguerre.csv>' (or 'solver_config').")
        if cfg.mode not in ("auto", "rcs", "radiation"):
            raise ValueError(f"Unsupported mode {cfg.mode!r}; expected 'auto', 'rcs', or 'radiation'.")
        if cfg.scale_mode not in ("db", "linear"):
            raise ValueError(f"Unsupported scale_mode {cfg.scale_mode!r}; expected 'db' or 'linear'.")
        if not cfg.frequencies_hz:
            raise ValueError("At least one frequency must be specified via 'frequency_hz' or 'frequencies_hz'.")
        if cfg.n_theta < 3 or cfg.n_phi < 4:
            raise ValueError("Spherical pattern grid requires n_theta >= 3 and n_phi >= 4.")
        return cfg


@dataclass(frozen=True)
class FarFieldSample:
    """Far-field quantities at a single (theta, phi) observation angle."""

    theta_rad: float
    phi_rad: float
    e_theta: complex
    e_phi: complex
    e_mag: float
    rcs_m2: float
    rcs_dbsm: float
    directivity: float
    directivity_dbi: float


class FarFieldCalculator:
    """Evaluates exact far-field scattering and radiation patterns for RWG+Wire+Junction bases."""

    def __init__(
        self,
        space: BasisSpace,
        quad_tri: int = 3,
        quad_wire: int = 4,
        quad_junc: int = 6,
    ) -> None:
        self.space = space
        self.mesh = space.mesh
        self._tq = TriangleQuadrature.create(quad_tri)
        self._lq = GaussLegendreRule(quad_wire)
        self._jq = GaussLegendreRule(quad_junc)

        # Precompute per-basis quadrature points: list of (pos, f_dOmega) per basis_id
        self._basis_quad: List[List[Tuple[Vec3, Vec3]]] = [[] for _ in range(len(space))]

        # 1. RWG surface bases
        for bid in space.rwg_ids:
            rwg = space.bases[bid]
            assert isinstance(rwg, RwgEdgeBasis)
            pts: List[Tuple[Vec3, Vec3]] = []
            for tid, is_plus in ((rwg.tri_plus, True), (rwg.tri_minus, False)):
                tri = self.mesh.triangles[tid]
                area = tri.area
                for qp in self._tq.samples:
                    r = tri.point_at_bary(qp.l0, qp.l1, qp.l2)
                    fv = rwg.eval_on(r, is_plus) * (area * qp.weight)
                    pts.append((r, fv))
            self._basis_quad[bid] = pts

        # 2. Thin-wire triangular bases
        for bid in space.wire_ids:
            wb = space.bases[bid]
            assert isinstance(wb, WireTriangularBasis)
            pts = []
            for wid, is_plus in ((wb.wire_plus, True), (wb.wire_minus, False)):
                seg = self.mesh.wires[wid]
                length = seg.length
                for xi, wi in zip(self._lq.nodes_01, self._lq.weights_01):
                    r = seg.point_at_param(xi)
                    fv = wb.eval_on(r, is_plus) * (length * wi)
                    pts.append((r, fv))
            self._basis_quad[bid] = pts

        # 3. Wire-to-surface junction bases (wire half + graded radial Duffy surface fan)
        for bid in space.junction_ids:
            jb = space.bases[bid]
            assert isinstance(jb, WireSurfaceJunctionBasis)
            pts = []
            seg = self.mesh.wires[jb.wire_id]
            for xi, wi in zip(self._lq.nodes_01, self._lq.weights_01):
                r = seg.point_at_param(xi)
                fv = jb.eval_wire(r) * (seg.length * wi)
                pts.append((r, fv))
            for sector in jb.fan:
                for u, wu in zip(self._jq.nodes_01, self._jq.weights_01):
                    s = u * u
                    ds = 2.0 * u * wu
                    for t_ang, wt in zip(self._jq.nodes_01, self._jq.weights_01):
                        r = jb.surface_point(sector, s, t_ang)
                        fv = jb.eval_surface_dS(sector, s, t_ang) * (ds * wt)
                        pts.append((r, fv))
            self._basis_quad[bid] = pts

    def _build_frequency_moments(
        self, basis_phasors: Sequence[complex]
    ) -> List[Tuple[float, float, float, complex, complex, complex]]:
        """Collapse basis phasors into weighted point dipoles (x, y, z, Mx, My, Mz)."""
        # Group by identical element quadrature points for triangles and wires to minimize angle-loop work
        moments: List[Tuple[float, float, float, complex, complex, complex]] = []

        # Triangles (RWG bases combined per quadrature point)
        for tri in self.mesh.triangles:
            refs = self.space.tri_to_rwgs[tri.tri_id]
            if not refs:
                continue
            area = tri.area
            for qp in self._tq.samples:
                r = tri.point_at_bary(qp.l0, qp.l1, qp.l2)
                w_area = area * qp.weight
                mx = my = mz = 0j
                for ref in refs:
                    rwg = self.space.bases[ref.basis_id]
                    assert isinstance(rwg, RwgEdgeBasis)
                    amp = basis_phasors[ref.basis_id] * w_area
                    fv = rwg.eval_on(r, ref.is_plus)
                    mx += amp * fv.x
                    my += amp * fv.y
                    mz += amp * fv.z
                moments.append((r.x, r.y, r.z, mx, my, mz))

        # Wires (WIRE + JUNCTION wire halves combined per quadrature point)
        for seg in self.mesh.wires:
            refs = self.space.wire_to_bases[seg.wire_id]
            if not refs:
                continue
            length = seg.length
            for xi, wi in zip(self._lq.nodes_01, self._lq.weights_01):
                r = seg.point_at_param(xi)
                w_len = length * wi
                mx = my = mz = 0j
                for ref in refs:
                    b = self.space.bases[ref.basis_id]
                    amp = basis_phasors[ref.basis_id] * w_len
                    if ref.is_junction:
                        assert isinstance(b, WireSurfaceJunctionBasis)
                        fv = b.eval_wire(r)
                    else:
                        assert isinstance(b, WireTriangularBasis)
                        fv = b.eval_on(r, ref.is_plus)
                    mx += amp * fv.x
                    my += amp * fv.y
                    mz += amp * fv.z
                moments.append((r.x, r.y, r.z, mx, my, mz))

        # Junction surface fans
        for jid in self.space.junction_ids:
            jb = self.space.bases[jid]
            assert isinstance(jb, WireSurfaceJunctionBasis)
            amp = basis_phasors[jid]
            if amp == 0j:
                continue
            for sector in jb.fan:
                for u, wu in zip(self._jq.nodes_01, self._jq.weights_01):
                    s = u * u
                    ds = 2.0 * u * wu
                    for t_ang, wt in zip(self._jq.nodes_01, self._jq.weights_01):
                        r = jb.surface_point(sector, s, t_ang)
                        fv = jb.eval_surface_dS(sector, s, t_ang) * (ds * wt)
                        moments.append((r.x, r.y, r.z, amp * fv.x, amp * fv.y, amp * fv.z))

        return moments

    def evaluate_sphere_pattern(
        self,
        basis_phasors: Sequence[complex],
        frequency_hz: float,
        n_theta: int,
        n_phi: int,
        e_inc_spectrum: Optional[complex] = None,
    ) -> Tuple[List[float], List[float], List[List[FarFieldSample]], Dict[str, float]]:
        """Evaluate far-field pattern on a full (theta, phi) spherical grid.

        Returns (thetas, phis, grid[it][ip], summary_metrics).
        `thetas` spans [0, pi] (n_theta points); `phis` spans [0, 2*pi) (n_phi points).
        """
        omega = 2.0 * PI * frequency_hz
        k_wave = omega / C0
        pref = complex(0.0, -omega * MU0 / FOUR_PI)  # -j * omega * mu0 / (4 pi)
        moments = self._build_frequency_moments(basis_phasors)

        thetas = [PI * it / (n_theta - 1) for it in range(n_theta)]
        phis = [2.0 * PI * ip / n_phi for ip in range(n_phi)]

        raw_eth: List[List[complex]] = [[0j] * n_phi for _ in range(n_theta)]
        raw_eph: List[List[complex]] = [[0j] * n_phi for _ in range(n_theta)]
        raw_u: List[List[float]] = [[0.0] * n_phi for _ in range(n_theta)]

        inv_2eta = 1.0 / (2.0 * ETA0)
        for it, th in enumerate(thetas):
            sth = math.sin(th)
            cth = math.cos(th)
            for ip, ph in enumerate(phis):
                sph = math.sin(ph)
                cph = math.cos(ph)

                rx, ry, rz = sth * cph, sth * sph, cth
                tx, ty, tz = cth * cph, cth * sph, -sth
                px, py = -sph, cph

                nx = ny = nz = 0j
                for x, y, z, mx, my, mz in moments:
                    phase = k_wave * (rx * x + ry * y + rz * z)
                    ej = complex(math.cos(phase), math.sin(phase))
                    nx += mx * ej
                    ny += my * ej
                    nz += mz * ej

                eth = pref * (tx * nx + ty * ny + tz * nz)
                eph = pref * (px * nx + py * ny)
                raw_eth[it][ip] = eth
                raw_eph[it][ip] = eph
                raw_u[it][ip] = inv_2eta * (eth.real * eth.real + eth.imag * eth.imag +
                                            eph.real * eph.real + eph.imag * eph.imag)

        # Total radiated power P_rad = int_0^{2pi} int_0^{pi} U(th, ph) sin(th) dth dph
        dth = PI / (n_theta - 1)
        dph = 2.0 * PI / n_phi
        p_rad = 0.0
        for it, th in enumerate(thetas):
            w_th = 0.5 * dth if (it == 0 or it == n_theta - 1) else dth
            sth = math.sin(th)
            row_sum = sum(raw_u[it])
            p_rad += w_th * sth * row_sum * dph

        e_inc_sq = (abs(e_inc_spectrum) ** 2) if (e_inc_spectrum is not None and abs(e_inc_spectrum) > 0.0) else 0.0

        grid: List[List[FarFieldSample]] = []
        max_rcs = 0.0
        max_dir = 0.0
        max_efar = 0.0
        for it, th in enumerate(thetas):
            row: List[FarFieldSample] = []
            for ip, ph in enumerate(phis):
                eth = raw_eth[it][ip]
                eph = raw_eph[it][ip]
                e_sq = abs(eth) ** 2 + abs(eph) ** 2
                e_mag = math.sqrt(e_sq)
                rcs_m2 = (FOUR_PI * e_sq / e_inc_sq) if e_inc_sq > 0.0 else 0.0
                rcs_db = 10.0 * math.log10(max(rcs_m2, 1e-30)) if e_inc_sq > 0.0 else -300.0
                direct = (FOUR_PI * raw_u[it][ip] / p_rad) if p_rad > 0.0 else 0.0
                dir_dbi = 10.0 * math.log10(max(direct, 1e-30)) if p_rad > 0.0 else -300.0

                max_rcs = max(max_rcs, rcs_m2)
                max_dir = max(max_dir, direct)
                max_efar = max(max_efar, e_mag)

                row.append(
                    FarFieldSample(
                        theta_rad=th,
                        phi_rad=ph,
                        e_theta=eth,
                        e_phi=eph,
                        e_mag=e_mag,
                        rcs_m2=rcs_m2,
                        rcs_dbsm=rcs_db,
                        directivity=direct,
                        directivity_dbi=dir_dbi,
                    )
                )
            grid.append(row)

        summary = {
            "frequency_hz": frequency_hz,
            "p_rad": p_rad,
            "max_rcs_m2": max_rcs,
            "max_rcs_dbsm": 10.0 * math.log10(max(max_rcs, 1e-30)) if max_rcs > 0.0 else -300.0,
            "max_directivity": max_dir,
            "max_directivity_dbi": 10.0 * math.log10(max(max_dir, 1e-30)) if max_dir > 0.0 else -300.0,
            "max_e_far": max_efar,
        }
        return thetas, phis, grid, summary

    def evaluate_time_domain_far_field(
        self,
        sol: LaguerreSolution,
        theta_deg: float,
        phi_deg: float,
        times: Sequence[float],
    ) -> List[Tuple[float, float, float, float]]:
        """Evaluate transient far-field r*E_far(r_hat, tau) [V] at (theta, phi) over retarded times."""
        th = math.radians(theta_deg)
        ph = math.radians(phi_deg)
        sth, cth = math.sin(th), math.cos(th)
        sph, cph = math.sin(ph), math.cos(ph)

        r_hat = Vec3(sth * cph, sth * sph, cth)
        th_hat = Vec3(cth * cph, cth * sph, -sth)
        ph_hat = Vec3(-sph, cph, 0.0)

        # Precompute projection (r_hat . r' / c0, th_hat . f dOmega, ph_hat . f dOmega) per basis
        basis_terms: List[List[Tuple[float, float, float]]] = []
        inv_c0 = 1.0 / C0
        for pts in self._basis_quad:
            terms: List[Tuple[float, float, float]] = []
            for r, fv in pts:
                delay = r_hat.dot(r) * inv_c0
                terms.append((delay, th_hat.dot(fv), ph_hat.dot(fv)))
            basis_terms.append(terms)

        pref = -MU0 / FOUR_PI
        s = sol.scale_s
        max_d = sol.max_degree
        quarter_s2 = 0.25 * s * s
        out: List[Tuple[float, float, float, float]] = []

        for tau in times:
            eth_val = 0.0
            eph_val = 0.0
            for bid, terms in enumerate(basis_terms):
                row = sol.weights[bid]
                u_prev = row[max_d - 1] if max_d >= 1 else 0.0
                u_diff_tail = 0.5 * (u_prev - row[max_d])
                for delay, f_th, f_ph in terms:
                    t_eval = tau + delay
                    if t_eval < 0.0:
                        continue
                    phi_seq = _eval_phi_cached(s * t_eval, max_d + 2)
                    acc = 0.0
                    for j in range(max_d + 1):
                        acc += row[j] * (phi_seq[j] + 2.0 * phi_seq[j + 1] + phi_seq[j + 2])
                    acc += u_diff_tail * (phi_seq[max_d + 1] + phi_seq[max_d + 2])
                    di_dt = quarter_s2 * acc
                    eth_val += di_dt * f_th
                    eph_val += di_dt * f_ph
            r_eth = pref * eth_val
            r_eph = pref * eph_val
            out.append((tau, r_eth, r_eph, math.hypot(r_eth, r_eph)))
        return out


def _eval_phi_cached(x: float, max_p: int) -> List[float]:
    from utils.common import ThreeTermLaguerreBasis

    return ThreeTermLaguerreBasis.eval_phi_sequence(x, max_p)


def _compute_mesh_center(mesh: ConductorMesh) -> Vec3:
    if not mesh.vertices:
        return Vec3(0.0, 0.0, 0.0)
    min_x = min(v.x for v in mesh.vertices)
    max_x = max(v.x for v in mesh.vertices)
    min_y = min(v.y for v in mesh.vertices)
    max_y = max(v.y for v in mesh.vertices)
    min_z = min(v.z for v in mesh.vertices)
    max_z = max(v.z for v in mesh.vertices)
    return Vec3(0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.5 * (min_z + max_z))


def _write_gmsh_balloon_msh(
    out_path: Path,
    mesh: ConductorMesh,
    thetas: Sequence[float],
    phis: Sequence[float],
    freq_grids: Sequence[Tuple[float, List[List[FarFieldSample]]]],
    is_rcs_mode: bool,
    scale_mode: str,
    db_dynamic_range: float,
    pattern_radius: float,
    embed_mesh: bool,
) -> None:
    """Write a 3D Gmsh v2.2 .msh balloon mesh with $NodeData views (and optional embedded PEC)."""
    n_theta = len(thetas)
    n_phi = len(phis)
    center = _compute_mesh_center(mesh)
    radius_scale = pattern_radius if pattern_radius > 0.0 else 1.5 * max(mesh_bounding_diameter(mesh), 1.0)

    # Use first frequency's pattern to deform the 3D balloon surface geometry
    _, primary_grid = freq_grids[0]

    def extract_primary_val(s: FarFieldSample) -> Tuple[float, float]:
        if is_rcs_mode:
            return s.rcs_m2, s.rcs_dbsm
        return s.directivity, s.directivity_dbi

    all_lin = [extract_primary_val(primary_grid[it][ip])[0] for it in range(n_theta) for ip in range(n_phi)]
    all_db = [extract_primary_val(primary_grid[it][ip])[1] for it in range(n_theta) for ip in range(n_phi)]
    max_lin = max(all_lin) if all_lin else 1.0
    max_db = max(all_db) if all_db else 0.0
    if max_lin <= 0.0:
        max_lin = 1.0

    def norm_radius(s: FarFieldSample) -> float:
        lin_v, db_v = extract_primary_val(s)
        if scale_mode == "linear":
            r = lin_v / max_lin
        else:
            r = (db_v - (max_db - db_dynamic_range)) / max(db_dynamic_range, 1.0)
        return max(0.02, min(1.0, r)) * radius_scale

    # Build watertight balloon nodes:
    #   node_north (1) + interior rings (n_theta - 2) * n_phi + node_south (1)
    balloon_nodes: List[Vec3] = []
    balloon_grid_idx: List[Tuple[int, int]] = []  # (it, ip) for each balloon node

    # North pole (it = 0, average over phi for symmetry)
    r_north = sum(norm_radius(primary_grid[0][ip]) for ip in range(n_phi)) / n_phi
    balloon_nodes.append(Vec3(center.x, center.y, center.z + r_north))
    balloon_grid_idx.append((0, 0))

    # Interior theta rings: it = 1 .. n_theta - 2
    for it in range(1, n_theta - 1):
        th = thetas[it]
        sth, cth = math.sin(th), math.cos(th)
        for ip, ph in enumerate(phis):
            r = norm_radius(primary_grid[it][ip])
            balloon_nodes.append(
                Vec3(
                    center.x + r * sth * math.cos(ph),
                    center.y + r * sth * math.sin(ph),
                    center.z + r * cth,
                )
            )
            balloon_grid_idx.append((it, ip))

    # South pole (it = n_theta - 1)
    r_south = sum(norm_radius(primary_grid[n_theta - 1][ip]) for ip in range(n_phi)) / n_phi
    balloon_nodes.append(Vec3(center.x, center.y, center.z - r_south))
    balloon_grid_idx.append((n_theta - 1, 0))

    # Optionally include original PEC mesh nodes first so balloon nodes follow cleanly
    pec_node_offset = 0
    all_nodes: List[Vec3] = []
    if embed_mesh:
        all_nodes.extend(mesh.vertices)
        pec_node_offset = len(mesh.vertices)
    balloon_node_start = pec_node_offset + 1  # 1-based Gmsh node tag
    all_nodes.extend(balloon_nodes)

    north_tag = balloon_node_start
    south_tag = balloon_node_start + 1 + (n_theta - 2) * n_phi

    def ring_tag(it: int, ip: int) -> int:
        return balloon_node_start + 1 + (it - 1) * n_phi + (ip % n_phi)

    # Balloon triangles
    balloon_tris: List[Tuple[int, int, int]] = []
    # North cap
    for ip in range(n_phi):
        balloon_tris.append((north_tag, ring_tag(1, ip), ring_tag(1, ip + 1)))
    # Middle bands
    for it in range(1, n_theta - 2):
        for ip in range(n_phi):
            a = ring_tag(it, ip)
            b = ring_tag(it + 1, ip)
            c = ring_tag(it + 1, ip + 1)
            d = ring_tag(it, ip + 1)
            balloon_tris.append((a, b, c))
            balloon_tris.append((a, c, d))
    # South cap
    for ip in range(n_phi):
        balloon_tris.append((south_tag, ring_tag(n_theta - 2, ip + 1), ring_tag(n_theta - 2, ip)))

    # Physical groups
    phys_entries: List[Tuple[int, int, str]] = []
    pat_name = "Scattering_Pattern" if is_rcs_mode else "Radiation_Pattern"
    pat_ptag = 1
    phys_entries.append((2, pat_ptag, pat_name))

    pec_surf_ptag = 2
    pec_wire_ptag = 3
    if embed_mesh:
        if mesh.triangles:
            phys_entries.append((2, pec_surf_ptag, "PEC_surface"))
        if mesh.wires:
            phys_entries.append((1, pec_wire_ptag, "PEC_wire"))

    lines: List[str] = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        str(len(phys_entries)),
    ]
    for dim, tag, name in phys_entries:
        lines.append(f'{dim} {tag} "{name}"')
    lines.append("$EndPhysicalNames")

    lines.append("$Nodes")
    lines.append(str(len(all_nodes)))
    for idx, v in enumerate(all_nodes, start=1):
        lines.append(f"{idx} {v.x:.15g} {v.y:.15g} {v.z:.15g}")
    lines.append("$EndNodes")

    total_elems = len(balloon_tris) + (len(mesh.triangles) + len(mesh.wires) if embed_mesh else 0)
    lines.append("$Elements")
    lines.append(str(total_elems))
    eid = 1
    for a, b, c in balloon_tris:
        lines.append(f"{eid} 2 2 {pat_ptag} 1 {a} {b} {c}")
        eid += 1
    if embed_mesh:
        for tri in mesh.triangles:
            v0, v1, v2 = tri.vertex_ids
            lines.append(f"{eid} 2 2 {pec_surf_ptag} 2 {v0 + 1} {v1 + 1} {v2 + 1}")
            eid += 1
        for seg in mesh.wires:
            lines.append(f"{eid} 1 2 {pec_wire_ptag} 3 {seg.v0 + 1} {seg.v1 + 1}")
            eid += 1
    lines.append("$EndElements")

    # Append $NodeData views for every requested frequency
    def append_node_view(view_name: str, freq_hz: float, step_idx: int, vals: Sequence[float]) -> None:
        lines.append("$NodeData")
        lines.append("1")
        lines.append(f'"{view_name}"')
        lines.append("1")
        lines.append(f"{freq_hz:.15g}")
        lines.append("3")
        lines.append(str(step_idx))
        lines.append("1")
        lines.append(str(len(vals)))
        for k, val in enumerate(vals):
            lines.append(f"{balloon_node_start + k} {val:.15g}")
        lines.append("$EndNodeData")

    for step_idx, (freq_hz, grid) in enumerate(freq_grids):
        if is_rcs_mode:
            rcs_db_vals = [grid[it][ip].rcs_dbsm for it, ip in balloon_grid_idx]
            rcs_lin_vals = [grid[it][ip].rcs_m2 for it, ip in balloon_grid_idx]
            append_node_view("RCS (dBsm)", freq_hz, step_idx, rcs_db_vals)
            append_node_view("RCS (m^2)", freq_hz, step_idx, rcs_lin_vals)
        else:
            dir_dbi_vals = [grid[it][ip].directivity_dbi for it, ip in balloon_grid_idx]
            dir_lin_vals = [grid[it][ip].directivity for it, ip in balloon_grid_idx]
            append_node_view("Directivity (dBi)", freq_hz, step_idx, dir_dbi_vals)
            append_node_view("Directivity (linear)", freq_hz, step_idx, dir_lin_vals)

        efar_vals = [grid[it][ip].e_mag for it, ip in balloon_grid_idx]
        eth_vals = [abs(grid[it][ip].e_theta) for it, ip in balloon_grid_idx]
        eph_vals = [abs(grid[it][ip].e_phi) for it, ip in balloon_grid_idx]
        append_node_view("|E_far| (V*s)", freq_hz, step_idx, efar_vals)
        append_node_view("|E_theta| (V*s)", freq_hz, step_idx, eth_vals)
        append_node_view("|E_phi| (V*s)", freq_hz, step_idx, eph_vals)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_scattering_pattern(cfg: ScatteringPatternConfig) -> List[Dict[str, float]]:
    """Run far-field pattern calculation and export Gmsh .msh + optional CSVs."""
    mesh = ConductorMesh.load_msh(cfg.mesh_path, default_wire_radius=cfg.wire_radius)
    space = BasisSpace(mesh)
    sol = LaguerreSolution.load_csv(cfg.weights_csv, space)
    calc = FarFieldCalculator(
        space, quad_tri=cfg.quad_tri, quad_wire=cfg.quad_wire, quad_junc=cfg.quad_junc
    )

    # Resolve excitation pulse for exact RCS normalization when solver_config is provided
    solver_cfg: Optional[JobConfig] = JobConfig.load(cfg.solver_config) if cfg.solver_config else None
    resolved_mode = cfg.mode
    if resolved_mode == "auto":
        if solver_cfg is not None and solver_cfg.source_type == "plane_wave":
            resolved_mode = "rcs"
        else:
            resolved_mode = "radiation"

    is_rcs_mode = resolved_mode == "rcs"
    pulse = solver_cfg.build_pulse() if (solver_cfg is not None) else None
    e0_mag = solver_cfg.e0.norm() if (solver_cfg is not None) else 1.0
    if is_rcs_mode and pulse is None:
        raise ValueError(
            "mode = rcs requires 'solver_config = <planewave.cfg>' so the incident plane-wave "
            "spectrum E_inc(f) can normalize bistatic RCS accurately."
        )

    freq_grids: List[Tuple[float, List[List[FarFieldSample]]]] = []
    summaries: List[Dict[str, float]] = []
    thetas: List[float] = []
    phis: List[float] = []

    for freq_hz in cfg.frequencies_hz:
        phasors = sol.fourier_currents(freq_hz)
        e_inc_spec = (e0_mag * pulse_fourier_spectrum(pulse, freq_hz)) if (is_rcs_mode and pulse is not None) else None
        thetas, phis, grid, summary = calc.evaluate_sphere_pattern(
            phasors, freq_hz, cfg.n_theta, cfg.n_phi, e_inc_spectrum=e_inc_spec
        )
        freq_grids.append((freq_hz, grid))
        summaries.append(summary)

    _write_gmsh_balloon_msh(
        Path(cfg.out_msh),
        mesh,
        thetas,
        phis,
        freq_grids,
        is_rcs_mode=is_rcs_mode,
        scale_mode=cfg.scale_mode,
        db_dynamic_range=cfg.db_dynamic_range,
        pattern_radius=cfg.pattern_radius,
        embed_mesh=cfg.embed_mesh,
    )

    if cfg.out_csv:
        out_csv = Path(cfg.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        csv_lines = [
            f"# em-mod Far-Field Pattern (mode={resolved_mode})",
            "frequency_hz,theta_deg,phi_deg,abs_E_theta,abs_E_phi,abs_E_far,RCS_m2,RCS_dBsm,Directivity,Directivity_dBi",
        ]
        for freq_hz, grid in freq_grids:
            for row in grid:
                for s in row:
                    csv_lines.append(
                        f"{freq_hz:.15g},{math.degrees(s.theta_rad):.6g},{math.degrees(s.phi_rad):.6g},"
                        f"{abs(s.e_theta):.15g},{abs(s.e_phi):.15g},{s.e_mag:.15g},"
                        f"{s.rcs_m2:.15g},{s.rcs_dbsm:.15g},{s.directivity:.15g},{s.directivity_dbi:.15g}"
                    )
        out_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    if cfg.out_time_csv and cfg.n_times > 0:
        dt = (cfg.t_end - cfg.t_start) / (cfg.n_times - 1) if cfg.n_times > 1 else 0.0
        times = [cfg.t_start + k * dt for k in range(cfg.n_times)]
        td_rows = calc.evaluate_time_domain_far_field(sol, cfg.obs_theta_deg, cfg.obs_phi_deg, times)
        out_td = Path(cfg.out_time_csv)
        out_td.parent.mkdir(parents=True, exist_ok=True)
        td_lines = [
            f"# em-mod Transient Far-Field r*E_far(theta={cfg.obs_theta_deg} deg, phi={cfg.obs_phi_deg} deg, tau)",
            "retarded_time_s,rE_theta_V,rE_phi_V,rE_mag_V",
        ]
        for tau, re_th, re_ph, re_mag in td_rows:
            td_lines.append(f"{tau:.15g},{re_th:.15g},{re_ph:.15g},{re_mag:.15g}")
        out_td.write_text("\n".join(td_lines) + "\n", encoding="utf-8")

    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    try:
        cfg_path = resolve_config_cli(
            args,
            prog="python3 utils/scattering_pattern.py",
            description="Compute 3D far-field scattering (RCS) / radiation patterns for Gmsh display.",
        )
        if cfg_path is None:
            return 0
        cfg = ScatteringPatternConfig.load(cfg_path)
        summaries = generate_scattering_pattern(cfg)
        for s in summaries:
            f_mhz = s["frequency_hz"] * 1e-6
            print(
                f"[scattering_pattern] f={f_mhz:.3f} MHz | "
                f"max_RCS={s['max_rcs_m2']:.6g} m^2 ({s['max_rcs_dbsm']:.2f} dBsm) | "
                f"max_Directivity={s['max_directivity']:.4f} ({s['max_directivity_dbi']:.2f} dBi)"
            )
        print(f"[scattering_pattern] wrote 3D Gmsh balloon -> {cfg.out_msh}")
        if cfg.out_csv:
            print(f"[scattering_pattern] wrote pattern CSV -> {cfg.out_csv}")
        if cfg.out_time_csv:
            print(f"[scattering_pattern] wrote transient far-field CSV -> {cfg.out_time_csv}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
