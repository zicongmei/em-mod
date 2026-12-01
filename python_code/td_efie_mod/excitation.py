"""Polymorphic temporal pulse waveforms and PEC excitation sources (plane wave & wire delta-gap)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_right
from dataclasses import dataclass
import math
from pathlib import Path
from typing import List, Sequence, Tuple

from linalg import DenseMatrix
from td_efie_mod.basis import BasisSpace, RwgEdgeBasis, WireSurfaceJunctionBasis, WireTriangularBasis
from td_efie_mod.constants import C0, PI
from td_efie_mod.geometry import Vec3
from td_efie_mod.laguerre import ThreeTermLaguerreBasis
from td_efie_mod.quadrature import GaussLegendreRule, TriangleQuadrature


class TemporalPulse(ABC):
    """Abstract causal transient pulse f(t) with analytical derivative df/dt."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable waveform identifier."""

    @abstractmethod
    def eval(self, t: float) -> float:
        """Evaluate f(t) at time t [s]."""

    @abstractmethod
    def eval_derivative(self, t: float) -> float:
        """Evaluate df/dt at time t [s]."""

    @abstractmethod
    def effective_duration(self) -> float:
        """Upper integration limit t_max [s] covering essentially all pulse energy."""

    def optimal_laguerre_scale(self) -> float:
        """Compute Appendix C Eq. (C.33) optimum scaling factor s_opt."""
        return ThreeTermLaguerreBasis.compute_optimal_scale(
            self.eval, self.eval_derivative, self.effective_duration()
        )


class GaussianPulse(TemporalPulse):
    """Gaussian pulse A * exp(-(t - t0)^2 / (2 sigma^2)) [Dissertation Eqs. (5.6), (C.34)]."""

    def __init__(self, amplitude: float, t0: float, sigma: float) -> None:
        if sigma <= 0.0:
            raise ValueError("GaussianPulse requires sigma > 0")
        self.amplitude = float(amplitude)
        self.t0 = float(t0)
        self.sigma = float(sigma)
        self._inv_sigma = 1.0 / self.sigma

    @property
    def name(self) -> str:
        return "gaussian"

    def eval(self, t: float) -> float:
        if t < 0.0:
            return 0.0
        u = (t - self.t0) * self._inv_sigma
        return self.amplitude * math.exp(-0.5 * u * u)

    def eval_derivative(self, t: float) -> float:
        if t < 0.0:
            return 0.0
        u = (t - self.t0) * self._inv_sigma
        return -self.amplitude * u * self._inv_sigma * math.exp(-0.5 * u * u)

    def effective_duration(self) -> float:
        return max(self.t0 + 8.0 * self.sigma, 12.0 * self.sigma)


class LightMeterGaussianPulse(TemporalPulse):
    """Light-meter Gaussian pulse [Dissertation Eqs. (3.34)-(3.35)]."""

    def __init__(self, amplitude: float, t0_lm: float, width_lm: float) -> None:
        if width_lm <= 0.0:
            raise ValueError("LightMeterGaussianPulse requires width_lm > 0")
        self.amplitude = float(amplitude)
        self.t0_sec = float(t0_lm) / C0
        self.width_lm = float(width_lm)
        self._scale = 4.0 / (math.sqrt(PI) * self.width_lm)
        self._inv_tau = 4.0 * C0 / self.width_lm

    @property
    def name(self) -> str:
        return "gaussian_lm"

    def eval(self, t: float) -> float:
        if t < 0.0:
            return 0.0
        gamma = self._inv_tau * (t - self.t0_sec)
        return self.amplitude * self._scale * math.exp(-gamma * gamma)

    def eval_derivative(self, t: float) -> float:
        if t < 0.0:
            return 0.0
        gamma = self._inv_tau * (t - self.t0_sec)
        return self.amplitude * self._scale * (-2.0 * gamma * self._inv_tau) * math.exp(-gamma * gamma)

    def effective_duration(self) -> float:
        tau = 1.0 / self._inv_tau
        return max(self.t0_sec + 6.0 * tau, 10.0 * tau)


class GaussianDerivativePulse(TemporalPulse):
    """Unit-peak first derivative of a Gaussian pulse (zero DC, PIER 2011)."""

    def __init__(self, amplitude: float, t0: float, sigma: float) -> None:
        if sigma <= 0.0:
            raise ValueError("GaussianDerivativePulse requires sigma > 0")
        self.amplitude = float(amplitude)
        self.t0 = float(t0)
        self.sigma = float(sigma)
        self._inv_sigma = 1.0 / self.sigma

    @property
    def name(self) -> str:
        return "gaussian_deriv"

    def eval(self, t: float) -> float:
        if t < 0.0:
            return 0.0
        u = (t - self.t0) * self._inv_sigma
        return self.amplitude * (-u) * math.exp(0.5 - 0.5 * u * u)

    def eval_derivative(self, t: float) -> float:
        if t < 0.0:
            return 0.0
        u = (t - self.t0) * self._inv_sigma
        return self.amplitude * ((u * u - 1.0) * self._inv_sigma) * math.exp(0.5 - 0.5 * u * u)

    def effective_duration(self) -> float:
        return max(self.t0 + 8.0 * self.sigma, 12.0 * self.sigma)


class ModulatedGaussianPulse(TemporalPulse):
    """Sinusoidally modulated Gaussian pulse A * exp(-(t-t0)^2/(2 sigma^2)) * sin(2 pi f0 (t-t0))."""

    def __init__(self, amplitude: float, t0: float, sigma: float, center_freq_hz: float) -> None:
        if sigma <= 0.0:
            raise ValueError("ModulatedGaussianPulse requires sigma > 0")
        self.amplitude = float(amplitude)
        self.t0 = float(t0)
        self.sigma = float(sigma)
        self._inv_sigma = 1.0 / self.sigma
        self.omega0 = 2.0 * PI * float(center_freq_hz)

    @property
    def name(self) -> str:
        return "modulated_gaussian"

    def eval(self, t: float) -> float:
        if t < 0.0:
            return 0.0
        dt = t - self.t0
        u = dt * self._inv_sigma
        return self.amplitude * math.exp(-0.5 * u * u) * math.sin(self.omega0 * dt)

    def eval_derivative(self, t: float) -> float:
        if t < 0.0:
            return 0.0
        dt = t - self.t0
        u = dt * self._inv_sigma
        env = math.exp(-0.5 * u * u)
        return self.amplitude * env * (
            self.omega0 * math.cos(self.omega0 * dt) - u * self._inv_sigma * math.sin(self.omega0 * dt)
        )

    def effective_duration(self) -> float:
        return max(self.t0 + 8.0 * self.sigma, 12.0 * self.sigma)


class TriangularPulse(TemporalPulse):
    """Strictly time-limited symmetric triangular pulse on [t_start, t_start + duration]."""

    def __init__(self, amplitude: float, t_start: float, duration: float) -> None:
        if duration <= 0.0:
            raise ValueError("TriangularPulse requires duration > 0")
        self.amplitude = float(amplitude)
        self.t_start = float(t_start)
        self.duration = float(duration)

    @property
    def name(self) -> str:
        return "triangular"

    def eval(self, t: float) -> float:
        u = (t - self.t_start) / self.duration
        if u <= 0.0 or u >= 1.0:
            return 0.0
        return self.amplitude * (2.0 * u if u <= 0.5 else 2.0 * (1.0 - u))

    def eval_derivative(self, t: float) -> float:
        u = (t - self.t_start) / self.duration
        if u <= 0.0 or u >= 1.0:
            return 0.0
        return self.amplitude * (2.0 / self.duration if u <= 0.5 else -2.0 / self.duration)

    def effective_duration(self) -> float:
        return self.t_start + self.duration


class TabulatedSplinePulse(TemporalPulse):
    """Discrete time-domain waveform interpolated via natural cubic splines (supports T-pulse)."""

    def __init__(self, times: Sequence[float], values: Sequence[float]) -> None:
        if len(times) < 2 or len(times) != len(values):
            raise ValueError("TabulatedSplinePulse requires >= 2 matching (t, y) samples")
        self._t = [float(v) for v in times]
        self._y = [float(v) for v in values]
        n = len(self._t)
        for i in range(1, n):
            if not (self._t[i] > self._t[i - 1]):
                raise ValueError("TabulatedSplinePulse times must be strictly increasing")
        self._b = [0.0] * n
        self._c = [0.0] * n
        self._d = [0.0] * n
        if n == 2:
            self._b[0] = (self._y[1] - self._y[0]) / (self._t[1] - self._t[0])
            return

        h = [self._t[i + 1] - self._t[i] for i in range(n - 1)]
        alpha = [0.0] * n
        for i in range(1, n - 1):
            alpha[i] = 3.0 * ((self._y[i + 1] - self._y[i]) / h[i] - (self._y[i] - self._y[i - 1]) / h[i - 1])
        ell = [1.0] * n
        mu = [0.0] * n
        z = [0.0] * n
        for i in range(1, n - 1):
            ell[i] = 2.0 * (self._t[i + 1] - self._t[i - 1]) - h[i - 1] * mu[i - 1]
            mu[i] = h[i] / ell[i]
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / ell[i]
        for j in range(n - 2, -1, -1):
            self._c[j] = z[j] - mu[j] * self._c[j + 1]
            self._b[j] = (self._y[j + 1] - self._y[j]) / h[j] - h[j] * (self._c[j + 1] + 2.0 * self._c[j]) / 3.0
            self._d[j] = (self._c[j + 1] - self._c[j]) / (3.0 * h[j])

    @classmethod
    def load(cls, path: str | Path) -> TabulatedSplinePulse:
        times: List[float] = []
        vals: List[float] = []
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            ln = raw.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.replace(",", " ").split()
            if len(parts) >= 2:
                times.append(float(parts[0]))
                vals.append(float(parts[1]))
        return cls(times, vals)

    @property
    def name(self) -> str:
        return "tabulated_spline"

    def _segment(self, t: float) -> Tuple[int, float]:
        idx = bisect_right(self._t, t) - 1
        idx = max(0, min(idx, len(self._t) - 2))
        return idx, t - self._t[idx]

    def eval(self, t: float) -> float:
        if t < self._t[0] or t > self._t[-1]:
            return 0.0
        i, dx = self._segment(t)
        return self._y[i] + dx * (self._b[i] + dx * (self._c[i] + dx * self._d[i]))

    def eval_derivative(self, t: float) -> float:
        if t < self._t[0] or t > self._t[-1]:
            return 0.0
        i, dx = self._segment(t)
        return self._b[i] + dx * (2.0 * self._c[i] + 3.0 * dx * self._d[i])

    def effective_duration(self) -> float:
        return self._t[-1]


class ExcitationSource(ABC):
    """Abstract electromagnetic excitation (PEC solver permits only PlaneWave or WireDeltaGap)."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Excitation category string."""

    @abstractmethod
    def estimate_optimal_scale(self, space: BasisSpace) -> float:
        """Estimate Appendix C optimum scaling factor s_opt for this excitation."""

    @abstractmethod
    def assemble_tested_laguerre(
        self,
        space: BasisSpace,
        temporal: ThreeTermLaguerreBasis,
        tri_quad_points: int = 7,
        wire_quad_points: int = 6,
    ) -> DenseMatrix:
        """Assemble N x (I + 1) tested excitation matrix V_{m, i} [Eq. (3.15)]."""


class PlaneWaveSource(ExcitationSource):
    """Transient uniform plane wave E^i(r, t) = E0 * pulse(t - (r - r_ref) . k_hat / c_0)."""

    def __init__(
        self,
        k_dir: Vec3,
        e0: Vec3,
        r_ref: Vec3,
        pulse: TemporalPulse,
    ) -> None:
        self.k_hat = k_dir.normalized()
        self.e0 = e0
        self.r_ref = r_ref
        self.pulse = pulse

    @property
    def description(self) -> str:
        return "plane_wave"

    def estimate_optimal_scale(self, space: BasisSpace) -> float:
        verts = space.mesh.vertices
        delay = 0.0
        if verts:
            inv_n = 1.0 / len(verts)
            cx = sum(v.x for v in verts) * inv_n
            cy = sum(v.y for v in verts) * inv_n
            cz = sum(v.z for v in verts) * inv_n
            delay = ((cx - self.r_ref.x) * self.k_hat.x
                     + (cy - self.r_ref.y) * self.k_hat.y
                     + (cz - self.r_ref.z) * self.k_hat.z) / C0
        dur = self.pulse.effective_duration()
        t_end = max(dur, dur + delay)
        return ThreeTermLaguerreBasis.compute_optimal_scale(
            lambda t: self.pulse.eval(t - delay),
            lambda t: self.pulse.eval_derivative(t - delay),
            t_end,
        )

    def assemble_tested_laguerre(
        self,
        space: BasisSpace,
        temporal: ThreeTermLaguerreBasis,
        tri_quad_points: int = 7,
        wire_quad_points: int = 6,
    ) -> DenseMatrix:
        n_bases = len(space)
        n_deg = temporal.num_degrees
        v_acc = [[0.0] * n_deg for _ in range(n_bases)]

        mesh = space.mesh
        tri_rule = TriangleQuadrature.create(tri_quad_points)
        wire_rule = GaussLegendreRule(wire_quad_points)
        junc_rule = GaussLegendreRule(8)
        base_dur = self.pulse.effective_duration()
        k_hat = self.k_hat
        r_ref = self.r_ref
        e0 = self.e0
        pulse_eval = self.pulse.eval

        def project_at(r: Vec3) -> List[float]:
            delay = ((r.x - r_ref.x) * k_hat.x
                     + (r.y - r_ref.y) * k_hat.y
                     + (r.z - r_ref.z) * k_hat.z) / C0
            t_end = max(base_dur, base_dur + delay)
            return temporal.project_signal(lambda t, d=delay: pulse_eval(t - d), t_end)

        # 1. Surface triangles -> RWG bases
        for tid, tri in enumerate(mesh.triangles):
            rwgs = space.tri_to_rwgs[tid]
            if not rwgs:
                continue
            for smp in tri_rule.samples:
                r = tri.point_at_bary(smp.l0, smp.l1, smp.l2)
                w_area = smp.weight * tri.area
                proj = project_at(r)
                for ref in rwgs:
                    rwg = space.bases[ref.basis_id]
                    assert isinstance(rwg, RwgEdgeBasis)
                    coeff = rwg.eval_on(r, ref.is_plus).dot(e0) * w_area
                    row = v_acc[ref.basis_id]
                    for i in range(n_deg):
                        row[i] += coeff * proj[i]

        # 2. Wires -> WireTriangular & Junction wire half-segments
        for wid, seg in enumerate(mesh.wires):
            wrefs = space.wire_to_bases[wid]
            if not wrefs:
                continue
            for xi, wi in zip(wire_rule.nodes_01, wire_rule.weights_01):
                r = seg.point_at_param(xi)
                w_len = wi * seg.length
                proj = project_at(r)
                for ref in wrefs:
                    b = space.bases[ref.basis_id]
                    if ref.is_junction:
                        assert isinstance(b, WireSurfaceJunctionBasis)
                        fval = b.eval_wire(r)
                    else:
                        assert isinstance(b, WireTriangularBasis)
                        fval = b.eval_on(r, ref.is_plus)
                    coeff = fval.dot(e0) * w_len
                    row = v_acc[ref.basis_id]
                    for i in range(n_deg):
                        row[i] += coeff * proj[i]

        # 3. Junction surface attachment fans
        for jid in space.junction_ids:
            junc = space.bases[jid]
            assert isinstance(junc, WireSurfaceJunctionBasis)
            row = v_acc[jid]
            for sector in junc.fan:
                for u, wu in zip(junc_rule.nodes_01, junc_rule.weights_01):
                    s = u * u
                    ds = 2.0 * u * wu
                    for t_ang, wt in zip(junc_rule.nodes_01, junc_rule.weights_01):
                        r = junc.surface_point(sector, s, t_ang)
                        f_dS = junc.eval_surface_dS(sector, s, t_ang) * (ds * wt)
                        coeff = f_dS.dot(e0)
                        proj = project_at(r)
                        for i in range(n_deg):
                            row[i] += coeff * proj[i]

        return DenseMatrix.from_rows(v_acc)


@dataclass(frozen=True)
class WirePortSpec:
    by_basis_id: bool
    basis_id: int = 0
    position: Vec3 = Vec3(0.0, 0.0, 0.0)
    weight: float = 1.0


class WireDeltaGapSource(ExcitationSource):
    """Delta-gap voltage generator restricted strictly to wire interior nodes or junctions."""

    def __init__(self, ports: Sequence[WirePortSpec], pulse: TemporalPulse) -> None:
        if not ports:
            raise ValueError("WireDeltaGapSource requires at least one wire or junction port")
        self.ports: Tuple[WirePortSpec, ...] = tuple(ports)
        self.pulse = pulse

    @classmethod
    def at_position(cls, pos: Vec3, pulse: TemporalPulse, weight: float = 1.0) -> WireDeltaGapSource:
        return cls([WirePortSpec(by_basis_id=False, position=pos, weight=weight)], pulse)

    @classmethod
    def at_basis(cls, basis_id: int, pulse: TemporalPulse, weight: float = 1.0) -> WireDeltaGapSource:
        return cls([WirePortSpec(by_basis_id=True, basis_id=basis_id, weight=weight)], pulse)

    @property
    def description(self) -> str:
        return "wire_voltage"

    def resolve_ports(self, space: BasisSpace) -> List[Tuple[int, float]]:
        resolved: List[Tuple[int, float]] = []
        for port in self.ports:
            if port.by_basis_id:
                if port.basis_id < 0 or port.basis_id >= len(space):
                    raise IndexError(f"WireDeltaGapSource basis_id {port.basis_id} out of range")
                basis = space.bases[port.basis_id]
                if not basis.is_wire_port_eligible:
                    raise ValueError(
                        "WireDeltaGapSource cannot be placed on an RWG surface edge basis; "
                        "voltage sources are restricted to thin-wire nodes or wire-to-surface junctions"
                    )
                bid = port.basis_id
            else:
                bid = space.find_nearest_wire_port(port.position)
            resolved.append((bid, port.weight))
        return resolved

    def estimate_optimal_scale(self, space: BasisSpace) -> float:
        return self.pulse.optimal_laguerre_scale()

    def assemble_tested_laguerre(
        self,
        space: BasisSpace,
        temporal: ThreeTermLaguerreBasis,
        tri_quad_points: int = 7,
        wire_quad_points: int = 6,
    ) -> DenseMatrix:
        resolved = self.resolve_ports(space)
        proj = temporal.project_signal(self.pulse.eval, self.pulse.effective_duration())
        v_mat = DenseMatrix(len(space), temporal.num_degrees, 0.0)
        for bid, weight in resolved:
            for i, val in enumerate(proj):
                v_mat[bid, i] = v_mat[bid, i] + weight * val
        return v_mat
