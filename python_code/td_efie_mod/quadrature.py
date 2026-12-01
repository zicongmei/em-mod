"""1D Gauss-Legendre, Gauss-Jacobi(1,0), and 2D Triangle quadrature rules (Dunavant + Stroud)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple

from td_efie_mod.constants import PI


class GaussLegendreRule:
    """1D Gauss-Legendre quadrature rule on [0, 1] and [-1, 1]."""

    def __init__(self, order: int) -> None:
        if order < 1:
            raise ValueError("GaussLegendreRule requires order >= 1")
        nodes_m11 = [0.0] * order
        weights_m11 = [0.0] * order
        half = (order + 1) // 2

        for i in range(half):
            z = math.cos(PI * (i + 0.75) / (order + 0.5))
            dp = 0.0
            for _ in range(60):
                p0 = 1.0
                p1 = z
                for k in range(2, order + 1):
                    pk = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k
                    p0, p1 = p1, pk
                dp = order * (z * p1 - p0) / (z * z - 1.0)
                step = p1 / dp
                z -= step
                if abs(step) < 1e-15:
                    break
            w = 2.0 / ((1.0 - z * z) * dp * dp)
            nodes_m11[i] = -z
            nodes_m11[order - 1 - i] = z
            weights_m11[i] = w
            weights_m11[order - 1 - i] = w

        self.nodes_m11: Tuple[float, ...] = tuple(nodes_m11)
        self.weights_m11: Tuple[float, ...] = tuple(weights_m11)
        self.nodes_01: Tuple[float, ...] = tuple(0.5 * (x + 1.0) for x in nodes_m11)
        self.weights_01: Tuple[float, ...] = tuple(0.5 * w for w in weights_m11)

    def __len__(self) -> int:
        return len(self.nodes_01)


def _eval_jacobi_10(n: int, x: float) -> Tuple[float, float]:
    if n == 0:
        return (1.0, 0.0)
    p_prev = 1.0
    p_curr = 0.5 + 1.5 * x
    for k in range(2, n + 1):
        a = 2.0 * k * (k + 1.0) * (2.0 * k - 1.0)
        b = 2.0 * k * ((2.0 * k - 1.0) * (2.0 * k + 1.0) * x + 1.0)
        c = 2.0 * k * (k - 1.0) * (2.0 * k + 1.0)
        p_next = (b * p_curr - c * p_prev) / a
        p_prev, p_curr = p_curr, p_next
    dp = (n * (1.0 - (2.0 * n + 1.0) * x) * p_curr + 2.0 * (n + 1.0) * n * p_prev) / (
        (2.0 * n + 1.0) * (1.0 - x * x)
    )
    return (p_curr, dp)


class GaussJacobi10Rule:
    """1D Gauss-Jacobi rule on [-1, 1] for weight (1 - x)^1 * (1 + x)^0."""

    def __init__(self, order: int) -> None:
        if order < 1:
            raise ValueError("GaussJacobi10Rule requires order >= 1")
        roots: List[float] = []
        weights: List[float] = []
        for i in range(order):
            x = math.cos(PI * (i + 1.0) / (order + 1.0))
            for _ in range(80):
                pn, dpn = _eval_jacobi_10(order, x)
                deflate = sum(1.0 / (x - r) for r in roots)
                step = pn / (dpn - pn * deflate)
                x -= step
                if abs(step) < 1e-15:
                    break
            _, dpn = _eval_jacobi_10(order, x)
            roots.append(x)
            weights.append(4.0 / ((1.0 - x * x) * dpn * dpn))

        pairs = sorted(zip(roots, weights), key=lambda rw: rw[0])
        self.nodes: Tuple[float, ...] = tuple(p[0] for p in pairs)
        self.weights: Tuple[float, ...] = tuple(p[1] for p in pairs)


@dataclass(frozen=True)
class TriangleSample:
    l0: float
    l1: float
    l2: float
    weight: float


def _sym3(a: float, b: float, w: float) -> List[TriangleSample]:
    return [
        TriangleSample(a, b, b, w),
        TriangleSample(b, a, b, w),
        TriangleSample(b, b, a, w),
    ]


def _sym6(a: float, b: float, c: float, w: float) -> List[TriangleSample]:
    return [
        TriangleSample(a, b, c, w),
        TriangleSample(a, c, b, w),
        TriangleSample(b, a, c, w),
        TriangleSample(b, c, a, w),
        TriangleSample(c, a, b, w),
        TriangleSample(c, b, a, w),
    ]


class TriangleQuadrature:
    """Symmetric Dunavant and arbitrary-order Stroud conical quadrature on a triangle."""

    def __init__(self, samples: List[TriangleSample]) -> None:
        self.samples: Tuple[TriangleSample, ...] = tuple(samples)

    def __len__(self) -> int:
        return len(self.samples)

    @classmethod
    def stroud_conical(cls, order_1d: int) -> TriangleQuadrature:
        jac = GaussJacobi10Rule(order_1d)
        leg = GaussLegendreRule(order_1d)
        samples: List[TriangleSample] = []
        for xj, wj in zip(jac.nodes, jac.weights):
            u = 0.5 * (1.0 + xj)
            wu = 0.5 * wj
            one_minus_u = 1.0 - u
            for v, wl in zip(leg.nodes_01, leg.weights_01):
                samples.append(TriangleSample(u, one_minus_u * v, one_minus_u * (1.0 - v), wu * wl))
        return cls(samples)

    @classmethod
    def create(cls, min_points: int) -> TriangleQuadrature:
        if min_points <= 1:
            return cls([TriangleSample(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0)])
        if min_points <= 3:
            return cls(_sym3(2.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0))
        if min_points <= 6:
            return cls(
                _sym3(0.816847572980459, 0.091576213509771, 0.109951743655322)
                + _sym3(0.108103018168070, 0.445948490915965, 0.223381589678011)
            )
        if min_points <= 7:
            return cls(
                [TriangleSample(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.225)]
                + _sym3(0.059715871789770, 0.470142064105115, 0.132394152788506)
                + _sym3(0.797426985353087, 0.101286507323456, 0.125939180544827)
            )
        if min_points <= 12:
            return cls(
                _sym3(0.501426509658179, 0.249286745170910, 0.116786275726379)
                + _sym3(0.873821971016996, 0.063089014491502, 0.050844906370207)
                + _sym6(0.053145049844816, 0.310352451033785, 0.636502499121399, 0.082851075618374)
            )
        if min_points <= 16:
            return cls(
                [TriangleSample(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.144315607677787)]
                + _sym3(0.081414823414554, 0.459292588292723, 0.095091634267285)
                + _sym3(0.658861384496480, 0.170569307751760, 0.103217370534718)
                + _sym3(0.898905543365938, 0.050547228317031, 0.032458497623198)
                + _sym6(0.008394777409958, 0.263112829634638, 0.728492392955404, 0.027230314174435)
            )
        order_1d = max(5, math.ceil(math.sqrt(min_points)))
        return cls.stroud_conical(order_1d)
