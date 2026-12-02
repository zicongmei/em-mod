"""Three-term associated Laguerre temporal basis (Mei et al. 2011; Dissertation Ch. 3, App. A-C)."""

from __future__ import annotations

import math
from typing import Callable, List, Sequence

from td_efie_mod.constants import C0, FOUR_PI, INV_FOUR_PI
from td_efie_mod.quadrature import GaussLegendreRule


class ThreeTermLaguerreBasis:
    """Encapsulates the improved 3-term Laguerre temporal basis and retarded kernels.

    Expansion of Hertz potential [Eq. (3.1)]:
        u_n(t) = sum_{j=0}^{I} u_{n,j} * (phi_j(st) - 2 phi_{j+1}(st) + phi_{j+2}(st))
    Current reconstruction [Eq. (3.4)] with symmetric DC-loop tail closure:
        I_n(t) = (s / 2) * [ sum_{k=0}^{I} (u_{n,k} - u_{n,k-2}) phi_k(st)
                             - 0.5 * (u_{n,I-1} + u_{n,I}) * (phi_{I+1}(st) + phi_{I+2}(st)) ]
    """

    def __init__(self, scale_s: float, max_degree: int) -> None:
        if not (scale_s > 0.0) or not math.isfinite(scale_s):
            raise ValueError(f"scale_s must be finite and positive, got {scale_s}")
        if max_degree < 0:
            raise ValueError(f"max_degree must be >= 0, got {max_degree}")
        self.scale_s = float(scale_s)
        self.max_degree = int(max_degree)
        self._s_over_c = self.scale_s / C0
        self._small_r_pref = -self.scale_s / (FOUR_PI * C0)
        self._yukawa_r0 = -self.scale_s / (2.0 * FOUR_PI * C0)

    @property
    def num_degrees(self) -> int:
        return self.max_degree + 1

    @staticmethod
    def eval_phi_sequence(x: float, max_p: int) -> List[float]:
        """Evaluate associated Laguerre functions phi_0(x) .. phi_{max_p}(x) [Eq. (C.1)]."""
        out = [0.0] * (max_p + 1)
        if x < 0.0 or x > 1400.0:
            return out
        e = math.exp(-0.5 * x)
        out[0] = e
        if max_p == 0:
            return out
        p_prev = e
        p_curr = (1.0 - x) * e
        out[1] = p_curr
        for k in range(2, max_p + 1):
            p_next = ((2.0 * k - 1.0 - x) * p_curr - (k - 1.0) * p_prev) / k
            out[k] = p_next
            p_prev = p_curr
            p_curr = p_next
        return out

    @staticmethod
    def shift_integral(lag: int, x: float) -> float:
        """Evaluate shift integral I_{i, i-lag}(x) [Eq. (A.15)] for lag >= 0."""
        if x < 0.0 or x > 1400.0:
            return 0.0
        e = math.exp(-0.5 * x)
        if lag == 0:
            return e
        if lag == 1:
            return -x * e
        p_prev = e
        p_curr = (1.0 - x) * e
        for k in range(2, lag + 1):
            p_next = ((2.0 * k - 1.0 - x) * p_curr - (k - 1.0) * p_prev) / k
            p_prev = p_curr
            p_curr = p_next
        return p_curr - p_prev

    def eval_retarded_greens(self, distance_r: float, max_lag: int) -> List[float]:
        """Evaluate G_k(R) = I_{i, i-k}(s R / c_0) / (4 pi R) for k = 1 .. max_lag.

        Uses the exact cancellation-free L^{(1)}_{k-1} recurrence for x = sR/c_0 < 0.05
        (smoothly recovering Eq. (B.6) limit -s/(4 pi c_0) at R = 0) and bounded
        (phi_k - phi_{k-1}) / (4 pi R) for x >= 0.05.
        """
        out = [0.0] * max_lag
        if max_lag == 0:
            return out
        x = self._s_over_c * distance_r
        if x > 1400.0:
            return out

        e = math.exp(-0.5 * x)
        if x < 0.05:
            pref = self._small_r_pref
            q_prev = e
            out[0] = pref * q_prev
            if max_lag == 1:
                return out
            q_curr = (2.0 - x) * e
            out[1] = pref * (0.5 * q_curr)
            for m in range(2, max_lag):
                q_next = (2.0 - x / m) * q_curr - q_prev
                out[m] = pref * (q_next / (m + 1.0))
                q_prev = q_curr
                q_curr = q_next
            return out

        inv_4pir = INV_FOUR_PI / distance_r
        p_prev = e
        p_curr = (1.0 - x) * e
        out[0] = (p_curr - p_prev) * inv_4pir
        for k in range(2, max_lag + 1):
            p_next = ((2.0 * k - 1.0 - x) * p_curr - (k - 1.0) * p_prev) / k
            out[k - 1] = (p_next - p_curr) * inv_4pir
            p_prev = p_curr
            p_curr = p_next
        return out

    def eval_yukawa_smooth(self, distance_r: float) -> float:
        """Smooth static-extracted remainder (exp(-sR/(2c_0)) - 1) / (4 pi R) [Eq. (B.7)]."""
        y = 0.5 * self._s_over_c * distance_r
        if y <= 1e-7:
            return self._yukawa_r0 * (1.0 - y * (0.5 - y * (1.0 / 6.0 - y / 24.0)))
        return math.expm1(-y) * INV_FOUR_PI / distance_r

    def eval_instantaneous_kernel(self, distance_r: float) -> float:
        """Full j == i kernel exp(-sR/(2c_0)) / (4 pi R) for R > 0."""
        y = 0.5 * self._s_over_c * distance_r
        if y > 700.0:
            return 0.0
        return math.exp(-y) * INV_FOUR_PI / distance_r

    def project_signal(
        self,
        func: Callable[[float], float],
        t_max: float,
        num_panels: int = 64,
        panel_order: int = 16,
    ) -> List[float]:
        """Laguerre transform int_0^inf phi_i(s t) func(t) d(s t) for i = 0 .. I [Eq. (A.7)]."""
        coeffs = [0.0] * self.num_degrees
        if t_max <= 0.0:
            return coeffs
        gl = GaussLegendreRule(panel_order)
        dt = t_max / num_panels
        s = self.scale_s
        max_d = self.max_degree
        nodes = gl.nodes_01
        weights = gl.weights_01

        for p in range(num_panels):
            t0 = p * dt
            for xi, wi in zip(nodes, weights):
                t = t0 + dt * xi
                fv = func(t)
                if fv == 0.0:
                    continue
                w_st = s * dt * wi * fv
                phi = self.eval_phi_sequence(s * t, max_d)
                for i in range(max_d + 1):
                    coeffs[i] += w_st * phi[i]
        return coeffs

    def reconstruct_current(self, u_coeffs: Sequence[float], time_t: float) -> float:
        """Reconstruct I(t) = du/dt [Eq. (3.4)] with symmetric DC-loop tail closure."""
        if time_t < 0.0:
            return 0.0
        max_d = self.max_degree
        phi = self.eval_phi_sequence(self.scale_s * time_t, max_d + 2)
        acc = 0.0
        for k in range(max_d + 1):
            ukm2 = u_coeffs[k - 2] if k >= 2 else 0.0
            acc += (u_coeffs[k] - ukm2) * phi[k]
        u_last = u_coeffs[max_d]
        u_prev = u_coeffs[max_d - 1] if max_d >= 1 else 0.0
        acc -= 0.5 * (u_prev + u_last) * (phi[max_d + 1] + phi[max_d + 2])
        return 0.5 * self.scale_s * acc

    def reconstruct_hertz(self, u_coeffs: Sequence[float], time_t: float) -> float:
        """Reconstruct Hertz potential u(t) [Eq. (3.1)]."""
        if time_t < 0.0:
            return 0.0
        max_d = self.max_degree
        phi = self.eval_phi_sequence(self.scale_s * time_t, max_d + 2)
        acc = 0.0
        for j in range(max_d + 1):
            acc += u_coeffs[j] * (phi[j] - 2.0 * phi[j + 1] + phi[j + 2])
        return acc

    @staticmethod
    def compute_optimal_scale(
        func: Callable[[float], float],
        df_dt: Callable[[float], float],
        t_max: float,
        num_panels: int = 64,
        panel_order: int = 16,
    ) -> float:
        """Appendix C optimum scaling factor s_opt = sqrt(4 m_2 / m_1) [Eqs. (C.10)-(C.33)]."""
        if not (t_max > 0.0):
            raise ValueError("t_max must be positive")
        gl = GaussLegendreRule(panel_order)
        dt = t_max / num_panels
        m1_num = 0.0
        m2_num = 0.0
        for p in range(num_panels):
            t0 = p * dt
            for xi, wi in zip(gl.nodes_01, gl.weights_01):
                t = t0 + dt * xi
                w = dt * wi
                fv = func(t)
                dfv = df_dt(t)
                m1_num += w * t * fv * fv
                m2_num += w * t * dfv * dfv
        if not (m1_num > 0.0 and m2_num > 0.0):
            raise RuntimeError("Signal has zero energy or derivative for Appendix C s_opt")
        return math.sqrt(4.0 * m2_num / m1_num)
