"""Unit tests for quadrature rules, Laguerre identities, Appendix C s_opt, and analytical kernels."""

from __future__ import annotations

import math
import unittest

from td_efie_mod.constants import C0, FOUR_PI
from td_efie_mod.excitation import GaussianPulse
from td_efie_mod.geometry import ConductorMesh, Vec3
from td_efie_mod.kernels import JunctionRayPotential, ThinWirePotential, WiltonTrianglePotential
from td_efie_mod.laguerre import ThreeTermLaguerreBasis
from td_efie_mod.quadrature import GaussLegendreRule, TriangleQuadrature


class TestMathPrimitives(unittest.TestCase):
    def test_quadrature_exactness(self) -> None:
        gl = GaussLegendreRule(8)
        for deg in range(16):
            num = sum(w * (x ** deg) for x, w in zip(gl.nodes_01, gl.weights_01))
            self.assertAlmostEqual(num, 1.0 / (deg + 1), places=12)

        for rule, max_deg in (
            (TriangleQuadrature.create(7), 5),
            (TriangleQuadrature.create(16), 7),
            (TriangleQuadrature.stroud_conical(6), 11),
        ):
            for a in range(max_deg + 1):
                for b in range(max_deg - a + 1):
                    c = max_deg - a - b
                    num = sum(
                        s.weight * (s.l0 ** a) * (s.l1 ** b) * (s.l2 ** c)
                        for s in rule.samples
                    )
                    exact = (
                        2.0
                        * math.factorial(a)
                        * math.factorial(b)
                        * math.factorial(c)
                        / math.factorial(a + b + c + 2)
                    )
                    self.assertAlmostEqual(num, exact, places=11)

    def test_laguerre_identities_and_appendix_c(self) -> None:
        # Orthogonality Eq. (A.5)
        gl = GaussLegendreRule(20)
        panels = 40
        dx = 120.0 / panels
        max_p = 6
        gram = [[0.0] * (max_p + 1) for _ in range(max_p + 1)]
        for p in range(panels):
            for xi, wi in zip(gl.nodes_01, gl.weights_01):
                x = (p + xi) * dx
                w = dx * wi
                phi = ThreeTermLaguerreBasis.eval_phi_sequence(x, max_p)
                for i in range(max_p + 1):
                    for j in range(max_p + 1):
                        gram[i][j] += w * phi[i] * phi[j]
        for i in range(max_p + 1):
            for j in range(max_p + 1):
                self.assertAlmostEqual(gram[i][j], 1.0 if i == j else 0.0, places=11)

        # Eq. (B.6) non-singular G_k(R=0) limit and x=0.05 continuity
        s = 1.0e9
        tb = ThreeTermLaguerreBasis(s, 30)
        g0 = tb.eval_retarded_greens(0.0, 20)
        exact_0 = -s / (FOUR_PI * C0)
        for val in g0:
            self.assertLess(abs(val - exact_0) / abs(exact_0), 1e-13)

        g_lo = tb.eval_retarded_greens(0.049999 * C0 / s, 20)
        g_hi = tb.eval_retarded_greens(0.050001 * C0 / s, 20)
        for a, b in zip(g_lo, g_hi):
            self.assertLess(abs(a - b) / (abs(a) + 1e-30), 2e-3)

        # Appendix C.4 Example 2: mu=20 ns, sigma=2 ns -> s_opt ~ 7.0680e8
        ex2 = GaussianPulse(1.0, 20e-9, 2e-9)
        s_opt = ex2.optimal_laguerre_scale()
        self.assertLess(abs(s_opt - 7.0710678e8) / 7.0710678e8, 1e-3)

    def test_analytical_kernels(self) -> None:
        m = ConductorMesh()
        v0 = m.add_vertex(Vec3(0.0, 0.0, 0.0))
        v1 = m.add_vertex(Vec3(0.3, 0.05, 0.0))
        v2 = m.add_vertex(Vec3(0.1, 0.28, 0.0))
        m.add_triangle(v0, v1, v2)
        tri = m.triangles[0]

        obs = Vec3(0.12, 0.09, 0.07)
        sw, vw, r_proj = WiltonTrianglePotential.integrate(obs, tri)
        lin_w = vw + (r_proj - tri.vertices[0]) * sw

        fine = TriangleQuadrature.stroud_conical(28)
        num_s = 0.0
        num_v = Vec3(0.0, 0.0, 0.0)
        for smp in fine.samples:
            r = tri.point_at_bary(smp.l0, smp.l1, smp.l2)
            inv_r = 1.0 / obs.distance_to(r)
            w = smp.weight * tri.area
            num_s += w * inv_r
            num_v = num_v + (r - tri.vertices[0]) * (w * inv_r)
        self.assertLess(abs(sw - num_s) / num_s, 1e-11)
        self.assertLess((lin_w - num_v).norm() / num_v.norm(), 1e-11)

        # ThinWirePotential
        p0, p1, a = Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.25), 0.002
        wobs = Vec3(0.01, -0.02, 0.11)
        i0, i1 = ThinWirePotential.integrate(wobs, p0, p1, a)
        gl = GaussLegendreRule(96)
        ni0 = ni1 = 0.0
        for xi, wi in zip(gl.nodes_01, gl.weights_01):
            rp = p0 + xi * (p1 - p0)
            ra = math.sqrt((wobs - rp).norm_sq() + a * a)
            ni0 += wi / ra
            ni1 += wi * xi / ra
        self.assertLess(abs(i0 - ni0) / ni0, 1e-11)
        self.assertLess(abs(i1 - ni1) / ni1, 1e-11)

        # JunctionRayPotential
        vj, qray, jobs = Vec3(0.0, 0.0, 0.0), Vec3(0.25, 0.12, 0.0), Vec3(0.06, -0.05, 0.0)
        j0, j1, j2 = JunctionRayPotential.integrate(jobs, vj, qray, 0.0)
        nj0 = nj1 = nj2 = 0.0
        for s_v, wi in zip(gl.nodes_01, gl.weights_01):
            r = jobs.distance_to(vj + s_v * qray)
            nj0 += wi / r
            nj1 += wi * s_v / r
            nj2 += wi * s_v * s_v / r
        self.assertLess(abs(j0 - nj0) / nj0, 1e-11)
        self.assertLess(abs(j1 - nj1) / nj1, 1e-11)
        self.assertLess(abs(j2 - nj2) / nj2, 1e-11)


if __name__ == "__main__":
    unittest.main(verbosity=2)
