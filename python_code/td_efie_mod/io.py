"""Configuration parser and weights-only CSV/binary exporters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import List, Sequence

from linalg import real_bytes
from td_efie_mod.basis import BasisSpace
from td_efie_mod.excitation import (
    ExcitationSource,
    GaussianDerivativePulse,
    GaussianPulse,
    LightMeterGaussianPulse,
    ModulatedGaussianPulse,
    PlaneWaveSource,
    TabulatedSplinePulse,
    TemporalPulse,
    TriangularPulse,
    WireDeltaGapSource,
)
from td_efie_mod.geometry import Vec3
from td_efie_mod.kernels import QuadratureOptions
from td_efie_mod.solver import BasisWeights, ModOptions


def _parse_vec3(raw: str) -> Vec3:
    parts = raw.replace(",", " ").split()
    if len(parts) < 3:
        raise ValueError(f"Expected 3 numbers for Vec3, got {raw!r}")
    return Vec3(float(parts[0]), float(parts[1]), float(parts[2]))


def _parse_bool(raw: str) -> bool:
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Expected boolean value, got {raw!r}")


@dataclass
class JobConfig:
    mesh_path: str = ""
    wire_radius: float = 1e-3

    source_type: str = "plane_wave"
    k_dir: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, -1.0))
    e0: Vec3 = field(default_factory=lambda: Vec3(1.0, 0.0, 0.0))
    r_ref: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))

    port_by_index: bool = False
    port_index: int = 0
    port_pos: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    port_weight: float = 1.0

    waveform: str = "gaussian"
    amplitude: float = 1.0
    t0: float = 20e-9
    sigma: float = 2e-9
    width_lm: float = 8.0
    center_freq: float = 100e6
    duration: float = 10e-9
    pulse_file: str = ""

    solver_options: ModOptions = field(default_factory=ModOptions)

    out_laguerre_csv: str = ""
    out_laguerre_bin: str = ""
    out_time_csv: str = ""
    out_t_start: float = 0.0
    out_t_end: float = 50e-9
    out_n_times: int = 0

    @classmethod
    def load(cls, path: str | Path) -> JobConfig:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")

        cfg = cls()
        q_far = cfg.solver_options.quadrature.tri_far_points
        q_mid = cfg.solver_options.quadrature.tri_mid_points
        q_near = cfg.solver_options.quadrature.tri_near_points
        q_self = cfg.solver_options.quadrature.tri_self_points
        near_ratio = cfg.solver_options.quadrature.near_distance_ratio
        mid_ratio = cfg.solver_options.quadrature.mid_distance_ratio
        q_wire_far = cfg.solver_options.quadrature.wire_far_order
        q_wire_near = cfg.solver_options.quadrature.wire_near_order
        q_junc = cfg.solver_options.quadrature.junction_radial_order

        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            key, val = (tok.strip() for tok in line.split("=", 1))
            if key == "mesh":
                cfg.mesh_path = val
            elif key == "wire_radius":
                cfg.wire_radius = float(val)
            elif key == "source":
                cfg.source_type = val
            elif key == "k_dir":
                cfg.k_dir = _parse_vec3(val)
            elif key in ("E0", "e0"):
                cfg.e0 = _parse_vec3(val)
            elif key == "r_ref":
                cfg.r_ref = _parse_vec3(val)
            elif key == "port_pos":
                cfg.port_by_index = False
                cfg.port_pos = _parse_vec3(val)
            elif key in ("port_index", "port_basis"):
                cfg.port_by_index = True
                cfg.port_index = int(val)
            elif key == "port_weight":
                cfg.port_weight = float(val)
            elif key == "waveform":
                cfg.waveform = val
            elif key == "amplitude":
                cfg.amplitude = float(val)
            elif key == "t0":
                cfg.t0 = float(val)
            elif key == "sigma":
                cfg.sigma = float(val)
            elif key in ("width_lm", "T_lm"):
                cfg.width_lm = float(val)
            elif key in ("center_freq", "f0"):
                cfg.center_freq = float(val)
            elif key == "duration":
                cfg.duration = float(val)
            elif key in ("pulse_file", "wave_file"):
                cfg.pulse_file = val
            elif key in ("max_degree", "degree"):
                cfg.solver_options.max_degree = int(val)
            elif key == "scale_s":
                cfg.solver_options.scale_s = float(val)
            elif key == "solver":
                cfg.solver_options.linear_backend = val
            elif key == "verbose":
                cfg.solver_options.verbose = _parse_bool(val)
            elif key == "quad_tri_far":
                q_far = int(val)
            elif key == "quad_tri_mid":
                q_mid = int(val)
            elif key == "quad_tri_near":
                q_near = int(val)
            elif key == "quad_tri_self":
                q_self = int(val)
            elif key == "near_ratio":
                near_ratio = float(val)
            elif key == "mid_ratio":
                mid_ratio = float(val)
            elif key == "quad_wire_far":
                q_wire_far = int(val)
            elif key == "quad_wire_near":
                q_wire_near = int(val)
            elif key == "quad_junc_duffy":
                q_junc = int(val)
            elif key == "out_laguerre_csv":
                cfg.out_laguerre_csv = val
            elif key == "out_laguerre_bin":
                cfg.out_laguerre_bin = val
            elif key == "out_time_csv":
                cfg.out_time_csv = val
            elif key == "out_t_start":
                cfg.out_t_start = float(val)
            elif key == "out_t_end":
                cfg.out_t_end = float(val)
            elif key == "out_n_times":
                cfg.out_n_times = int(val)

        cfg.solver_options.quadrature = QuadratureOptions(
            tri_near_points=q_near,
            tri_mid_points=q_mid,
            tri_far_points=q_far,
            tri_self_points=q_self,
            near_distance_ratio=near_ratio,
            mid_distance_ratio=mid_ratio,
            wire_far_order=q_wire_far,
            wire_near_order=q_wire_near,
            junction_radial_order=q_junc,
            junction_angle_order=q_junc,
        )
        if not cfg.mesh_path:
            raise ValueError("Config file must specify 'mesh = <path>'")
        return cfg

    def build_pulse(self) -> TemporalPulse:
        wf = self.waveform
        if wf == "gaussian":
            return GaussianPulse(self.amplitude, self.t0, self.sigma)
        if wf == "gaussian_lm":
            return LightMeterGaussianPulse(self.amplitude, self.t0, self.width_lm)
        if wf == "gaussian_deriv":
            return GaussianDerivativePulse(self.amplitude, self.t0, self.sigma)
        if wf == "modulated_gaussian":
            return ModulatedGaussianPulse(self.amplitude, self.t0, self.sigma, self.center_freq)
        if wf == "triangular":
            return TriangularPulse(self.amplitude, self.t0, self.duration)
        if wf in ("tabulated_spline", "tpulse"):
            return TabulatedSplinePulse.load(self.pulse_file)
        raise ValueError(f"Unknown waveform type: {wf!r}")

    def build_source(self) -> ExcitationSource:
        pulse = self.build_pulse()
        if self.source_type == "plane_wave":
            return PlaneWaveSource(self.k_dir, self.e0, self.r_ref, pulse)
        if self.source_type == "wire_voltage":
            if self.port_by_index:
                return WireDeltaGapSource.at_basis(self.port_index, pulse, self.port_weight)
            return WireDeltaGapSource.at_position(self.port_pos, pulse, self.port_weight)
        raise ValueError(
            f"Unsupported source type {self.source_type!r}; "
            "PEC solver supports only 'plane_wave' or 'wire_voltage'"
        )


class WeightsExporter:
    """Exports basis function expansion weights ONLY (CSV and binary formats)."""

    @staticmethod
    def write_laguerre_csv(path: str | Path, space: BasisSpace, result: BasisWeights) -> None:
        lines: List[str] = [
            "# TD-EFIE Improved MOD Basis Expansion Weights (Python OOP)",
            f"# num_bases={result.num_bases} max_degree={result.max_degree} "
            f"scale_s={result.scale_s:.15g} precision_bytes={real_bytes()} "
            f"solver_backend={result.backend_name}",
            "basis_id,basis_type,ref_x,ref_y,ref_z,"
            + ",".join(f"u_{i}" for i in range(result.num_degrees)),
        ]
        for n in range(result.num_bases):
            b = space.bases[n]
            p = b.reference_point
            row = result.weights.row_slice(n)
            coeffs = ",".join(f"{val:.15g}" for val in row)
            lines.append(f"{n},{b.kind.value},{p.x:.15g},{p.y:.15g},{p.z:.15g},{coeffs}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def write_laguerre_binary(path: str | Path, result: BasisWeights) -> None:
        header = struct.pack(
            "<8sQQIId",
            b"MODWGT01",
            result.num_bases,
            result.num_degrees,
            real_bytes(),
            0,
            result.scale_s,
        )
        Path(path).write_bytes(header + result.weights.data.tobytes())

    @staticmethod
    def write_time_csv(
        path: str | Path,
        space: BasisSpace,
        result: BasisWeights,
        times: Sequence[float],
    ) -> None:
        series = result.reconstruct_current_series(times)
        lines: List[str] = [
            "# TD-EFIE Improved MOD Reconstructed Basis Current Weights I_n(t) [Eq. 3.4]",
            f"# num_bases={result.num_bases} num_times={len(times)} scale_s={result.scale_s:.15g}",
            "time_s," + ",".join(f"I_{n}_{space.bases[n].kind.value}" for n in range(result.num_bases)),
        ]
        for k, t in enumerate(times):
            vals = ",".join(f"{series[n, k]:.15g}" for n in range(result.num_bases))
            lines.append(f"{t:.15g},{vals}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
