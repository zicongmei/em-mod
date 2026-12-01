"""Shared helpers for em-mod post-processing and resource estimation utilities.

Provides:
- Transparent import path setup for python_code/td_efie_mod (zero third-party deps)
- Key=value .cfg parser
- Universal Laguerre basis weights CSV loader supporting c_code, cpp_code, and
  python_code outputs with automatic basis-index/orientation alignment
- Exact Laguerre time-domain current I_n(t), derivative dI_n/dt, and closed-form
  analytical Fourier transform I_n(omega)
- Incident waveform Fourier spectrum evaluator for exact RCS normalization
"""

from __future__ import annotations

import cmath
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

# Ensure python_code/ is importable regardless of current working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_CODE_DIR = REPO_ROOT / "python_code"
if str(PYTHON_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_CODE_DIR))

from td_efie_mod.basis import (  # noqa: E402
    BasisKind,
    BasisSpace,
    RwgEdgeBasis,
    WireSurfaceJunctionBasis,
    WireTriangularBasis,
)
from td_efie_mod.constants import C0, EPS0, ETA0, FOUR_PI, MU0, PI  # noqa: E402
from td_efie_mod.excitation import GaussianPulse, TemporalPulse  # noqa: E402
from td_efie_mod.geometry import ConductorMesh, Vec3  # noqa: E402
from td_efie_mod.io import JobConfig  # noqa: E402
from td_efie_mod.laguerre import ThreeTermLaguerreBasis  # noqa: E402
from td_efie_mod.quadrature import GaussLegendreRule, TriangleQuadrature  # noqa: E402

__all__ = [
    "REPO_ROOT",
    "BasisKind",
    "BasisSpace",
    "ConductorMesh",
    "C0",
    "EPS0",
    "ETA0",
    "FOUR_PI",
    "GaussLegendreRule",
    "JobConfig",
    "LaguerreSolution",
    "MU0",
    "PI",
    "RwgEdgeBasis",
    "ThreeTermLaguerreBasis",
    "TriangleQuadrature",
    "Vec3",
    "WireSurfaceJunctionBasis",
    "WireTriangularBasis",
    "mesh_bounding_diameter",
    "parse_bool",
    "parse_cfg_file",
    "parse_float_list",
    "parse_vec3",
    "pulse_fourier_spectrum",
    "resolve_config_cli",
]


def mesh_bounding_diameter(mesh: ConductorMesh) -> float:
    """Compute diagonal length of the axis-aligned bounding box of a ConductorMesh."""
    if not mesh.vertices:
        return 0.0
    xs = [v.x for v in mesh.vertices]
    ys = [v.y for v in mesh.vertices]
    zs = [v.z for v in mesh.vertices]
    return math.sqrt(
        (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2
    )


def parse_cfg_file(path: str | Path) -> Dict[str, str]:
    """Parse a key = value .cfg file, stripping '#' comments and whitespace."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    kv: Dict[str, str] = {}
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"Malformed line {lineno} in {p}: {raw!r}")
        key, val = line.split("=", 1)
        kv[key.strip().lower()] = val.strip()
    return kv


def parse_bool(raw: str, default: bool = False) -> bool:
    if not raw:
        return default
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def parse_vec3(raw: str) -> Vec3:
    parts = raw.replace(",", " ").split()
    if len(parts) < 3:
        raise ValueError(f"Expected 3 numbers for Vec3, got {raw!r}")
    return Vec3(float(parts[0]), float(parts[1]), float(parts[2]))


def parse_float_list(raw: str) -> List[float]:
    cleaned = raw.replace(",", " ").strip()
    if not cleaned:
        return []
    return [float(tok) for tok in cleaned.split()]


def resolve_config_cli(argv: Sequence[str], prog: str, description: str) -> Optional[Path]:
    """Parse minimal config-file-only CLI: `<job.cfg>` or `-c/--config <job.cfg>`."""
    usage = (
        f"Usage: {prog} <config.cfg>\n"
        f"       {prog} --config <config.cfg>\n"
        f"{description}\n"
        "All parameters must be specified inside the config file."
    )
    if len(argv) == 1 and argv[0] in ("-h", "--help"):
        print(usage)
        return None
    if len(argv) == 1:
        if argv[0].startswith("-"):
            raise ValueError(f"Unknown option {argv[0]!r}. Pass only a config file.\n{usage}")
        return Path(argv[0])
    if len(argv) == 2 and argv[0] in ("-c", "--config"):
        return Path(argv[1])
    raise ValueError(usage)


@dataclass
class _RawWeightRow:
    basis_id: int
    kind: str
    elem_a: Optional[int]
    elem_b: Optional[int]
    pos: Vec3
    coeffs: List[float]


class LaguerreSolution:
    """Laguerre basis weights u_{n,i} aligned to a BasisSpace (supports c/cpp/python CSVs)."""

    def __init__(
        self,
        space: BasisSpace,
        scale_s: float,
        max_degree: int,
        weights: List[List[float]],
        source_format: str = "unknown",
    ) -> None:
        if len(weights) != len(space):
            raise ValueError(
                f"Weight count ({len(weights)}) does not match BasisSpace size ({len(space)})"
            )
        self.space = space
        self.scale_s = float(scale_s)
        self.max_degree = int(max_degree)
        self.weights = weights  # shape [N][I+1]
        self.source_format = source_format

    @classmethod
    def load_csv(cls, csv_path: str | Path, space: BasisSpace) -> LaguerreSolution:
        """Load Laguerre CSV produced by c_code, cpp_code, or python_code and align to space."""
        p = Path(csv_path)
        if not p.is_file():
            raise FileNotFoundError(f"Laguerre weights CSV not found: {p}")

        scale_s: Optional[float] = None
        max_degree: Optional[int] = None
        source_format = "cpp_or_python"
        header: List[str] = []
        raw_rows: List[_RawWeightRow] = []

        with p.open("r", encoding="utf-8") as fp:
            for line in fp:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("#"):
                    for tok in stripped[1:].split():
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            k_low = k.strip().lower()
                            if k_low == "scale_s":
                                scale_s = float(v)
                            elif k_low == "max_degree":
                                max_degree = int(v)
                    continue
                header = next(csv.reader([stripped]))
                break

            if not header:
                raise ValueError(f"Empty Laguerre weights CSV: {p}")

            hmap = {name.strip().lower(): idx for idx, name in enumerate(header)}
            u_start = next((i for i, name in enumerate(header) if name.strip().startswith("u_")), -1)
            if u_start < 0:
                raise ValueError(f"Could not locate u_0..u_I columns in {p}")

            has_elem_cols = "elem_a" in hmap and "elem_b" in hmap
            if has_elem_cols:
                source_format = "c_code"

            id_col = hmap.get("basis_id", hmap.get("basis_idx", 0))
            type_col = hmap.get("basis_type", hmap.get("type", 1))
            px_col = hmap.get("ref_x", hmap.get("pos_x", u_start - 3))
            py_col = hmap.get("ref_y", hmap.get("pos_y", u_start - 2))
            pz_col = hmap.get("ref_z", hmap.get("pos_z", u_start - 1))

            reader = csv.reader(fp)
            for row in reader:
                if not row:
                    continue
                coeffs = [float(x) for x in row[u_start:]]
                raw_rows.append(
                    _RawWeightRow(
                        basis_id=int(row[id_col]),
                        kind=row[type_col].strip().upper(),
                        elem_a=int(row[hmap["elem_a"]]) if has_elem_cols else None,
                        elem_b=int(row[hmap["elem_b"]]) if has_elem_cols else None,
                        pos=Vec3(float(row[px_col]), float(row[py_col]), float(row[pz_col])),
                        coeffs=coeffs,
                    )
                )

        if not raw_rows:
            raise ValueError(f"No data rows found in Laguerre weights CSV: {p}")
        if scale_s is None or scale_s <= 0.0:
            raise ValueError(f"Missing positive scale_s metadata in header of {p}")

        inferred_max_deg = len(raw_rows[0].coeffs) - 1
        if max_degree is None:
            max_degree = inferred_max_deg
        elif max_degree != inferred_max_deg:
            max_degree = inferred_max_deg

        if len(raw_rows) != len(space):
            raise ValueError(
                f"CSV has {len(raw_rows)} basis rows, but mesh BasisSpace has {len(space)} bases. "
                "Verify that mesh and weights CSV come from the same geometry."
            )

        aligned = cls._align_rows_to_space(raw_rows, space)
        return cls(space=space, scale_s=scale_s, max_degree=max_degree, weights=aligned, source_format=source_format)

    @staticmethod
    def _align_rows_to_space(raw_rows: List[_RawWeightRow], space: BasisSpace) -> List[List[float]]:
        """Align CSV rows to space.bases, accounting for hash ordering or +/- sign flips."""
        n = len(space)
        aligned: List[Optional[List[float]]] = [None] * n
        used_rows = [False] * n

        # Fast-path lookup tables for exact topological matching (used by c_code CSVs)
        rwg_by_tris: Dict[Tuple[int, int], Tuple[int, float]] = {}
        wire_by_segs: Dict[Tuple[int, int], Tuple[int, float]] = {}
        junc_by_seg: Dict[int, int] = {}

        for b in space.bases:
            if isinstance(b, RwgEdgeBasis):
                rwg_by_tris[(b.tri_plus, b.tri_minus)] = (b.basis_id, +1.0)
                rwg_by_tris[(b.tri_minus, b.tri_plus)] = (b.basis_id, -1.0)
            elif isinstance(b, WireTriangularBasis):
                wire_by_segs[(b.wire_plus, b.wire_minus)] = (b.basis_id, +1.0)
                wire_by_segs[(b.wire_minus, b.wire_plus)] = (b.basis_id, -1.0)
            elif isinstance(b, WireSurfaceJunctionBasis):
                junc_by_seg[b.wire_id] = b.basis_id

        # Pass 1: exact (elem_a, elem_b) match when available (c_code)
        for r_idx, row in enumerate(raw_rows):
            if row.elem_a is None or row.elem_b is None:
                continue
            target: Optional[Tuple[int, float]] = None
            if row.kind == "RWG":
                target = rwg_by_tris.get((row.elem_a, row.elem_b))
            elif row.kind == "WIRE":
                target = wire_by_segs.get((row.elem_a, row.elem_b))
            elif row.kind == "JUNCTION":
                bid = junc_by_seg.get(row.elem_b)
                if bid is not None:
                    target = (bid, +1.0)
            if target is not None:
                bid, sign = target
                if aligned[bid] is None:
                    aligned[bid] = row.coeffs if sign > 0.0 else [-c for c in row.coeffs]
                    used_rows[r_idx] = True

        # Pass 2: direct index + (kind, reference_point) verification (cpp_code & python_code)
        mesh_scale = max(mesh_bounding_diameter(space.mesh), 1.0)
        tol = 1e-6 * mesh_scale
        for r_idx, row in enumerate(raw_rows):
            if used_rows[r_idx]:
                continue
            bid = row.basis_id
            if 0 <= bid < n and aligned[bid] is None:
                b = space.bases[bid]
                if b.kind.value == row.kind and b.reference_point.distance_to(row.pos) <= tol:
                    aligned[bid] = row.coeffs
                    used_rows[r_idx] = True

        # Pass 3: nearest unmatched reference_point fallback of the same kind
        for r_idx, row in enumerate(raw_rows):
            if used_rows[r_idx]:
                continue
            best_bid = -1
            best_d = float("inf")
            for b in space.bases:
                if aligned[b.basis_id] is not None or b.kind.value != row.kind:
                    continue
                d = b.reference_point.distance_to(row.pos)
                if d < best_d:
                    best_d = d
                    best_bid = b.basis_id
            if best_bid < 0 or best_d > 1e-3 * mesh_scale:
                raise ValueError(
                    f"Could not match CSV basis row {row.basis_id} ({row.kind} at {row.pos}) "
                    "to any basis function on the loaded Gmsh mesh."
                )
            aligned[best_bid] = row.coeffs
            used_rows[r_idx] = True

        return [w for w in aligned if w is not None]

    def reconstruct_currents_at(self, time_t: float) -> List[float]:
        """Reconstruct I_n(t) for all n = 0..N-1 at time t [s] using symmetric-tail Eq. (3.4)."""
        n = len(self.weights)
        if time_t < 0.0:
            return [0.0] * n
        max_d = self.max_degree
        s = self.scale_s
        phi = ThreeTermLaguerreBasis.eval_phi_sequence(s * time_t, max_d + 2)
        tail_phi = phi[max_d + 1] + phi[max_d + 2]
        half_s = 0.5 * s
        out = [0.0] * n
        for idx, row in enumerate(self.weights):
            acc = 0.0
            for k in range(max_d + 1):
                ukm2 = row[k - 2] if k >= 2 else 0.0
                acc += (row[k] - ukm2) * phi[k]
            u_prev = row[max_d - 1] if max_d >= 1 else 0.0
            acc -= 0.5 * (u_prev + row[max_d]) * tail_phi
            out[idx] = half_s * acc
        return out

    def reconstruct_current_derivatives_at(self, time_t: float) -> List[float]:
        """Reconstruct exact dI_n/dt at time t [s] [Eq. (3.5) with matching symmetric tail]."""
        n = len(self.weights)
        if time_t < 0.0:
            return [0.0] * n
        max_d = self.max_degree
        s = self.scale_s
        phi = ThreeTermLaguerreBasis.eval_phi_sequence(s * time_t, max_d + 2)
        tail_phi = phi[max_d + 1] + phi[max_d + 2]
        quarter_s2 = 0.25 * s * s
        out = [0.0] * n
        for idx, row in enumerate(self.weights):
            acc = 0.0
            for j in range(max_d + 1):
                acc += row[j] * (phi[j] + 2.0 * phi[j + 1] + phi[j + 2])
            u_prev = row[max_d - 1] if max_d >= 1 else 0.0
            acc += 0.5 * (u_prev - row[max_d]) * tail_phi
            out[idx] = quarter_s2 * acc
        return out

    def fourier_currents(self, frequency_hz: float) -> List[complex]:
        """Exact closed-form analytical Fourier transform I_n(omega) = int_0^inf I_n(t) e^{-j w t} dt.

        Uses the exact Laplace/Fourier identity of associated Laguerre functions:
            Phi_k(omega) = int_0^inf phi_k(s t) e^{-j w t} dt
                         = (2 / (s + 2 j w)) * ((2 j w - s) / (2 j w + s))^k
        """
        omega = 2.0 * PI * frequency_hz
        s = self.scale_s
        max_d = self.max_degree
        denom = complex(s, 2.0 * omega)
        phi0 = 2.0 / denom
        ratio = complex(-s, 2.0 * omega) / denom  # |ratio| == 1 exactly!

        phi_w: List[complex] = [0j] * (max_d + 3)
        cur = phi0
        for k in range(max_d + 3):
            phi_w[k] = cur
            cur *= ratio

        tail_phi = phi_w[max_d + 1] + phi_w[max_d + 2]
        half_s = 0.5 * s
        out: List[complex] = [0j] * len(self.weights)
        for idx, row in enumerate(self.weights):
            acc = 0j
            for k in range(max_d + 1):
                ukm2 = row[k - 2] if k >= 2 else 0.0
                acc += (row[k] - ukm2) * phi_w[k]
            u_prev = row[max_d - 1] if max_d >= 1 else 0.0
            acc -= 0.5 * (u_prev + row[max_d]) * tail_phi
            out[idx] = half_s * acc
        return out


def pulse_fourier_spectrum(pulse: TemporalPulse, frequency_hz: float) -> complex:
    """Compute Fourier transform int_0^inf pulse(t) e^{-j omega t} dt."""
    omega = 2.0 * PI * frequency_hz
    if isinstance(pulse, GaussianPulse) and pulse.t0 >= 5.0 * pulse.sigma:
        # Exact analytical spectrum when causal truncation at t=0 is negligible (< 1e-6)
        mag = pulse.amplitude * pulse.sigma * math.sqrt(2.0 * PI) * math.exp(
            -0.5 * (omega * pulse.sigma) ** 2
        )
        return mag * cmath.exp(complex(0.0, -omega * pulse.t0))

    # High-order composite Gauss-Legendre integration over [0, effective_duration]
    t_max = pulse.effective_duration()
    n_panels = max(64, int(math.ceil(8.0 * frequency_hz * t_max)))
    n_panels = min(n_panels, 4096)
    gl = GaussLegendreRule(16)
    dt = t_max / n_panels
    acc = 0j
    for p in range(n_panels):
        t0 = p * dt
        for xi, wi in zip(gl.nodes_01, gl.weights_01):
            t = t0 + dt * xi
            val = pulse.eval(t)
            if val != 0.0:
                acc += (dt * wi * val) * cmath.exp(complex(0.0, -omega * t))
    return acc
