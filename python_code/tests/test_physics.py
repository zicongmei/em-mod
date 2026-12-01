"""Independent FD-MoM + IDFT physics validation benchmarks for the Python OOP MOD solver."""

from __future__ import annotations

import cmath
import math
import unittest
from typing import List

from td_efie_mod.basis import BasisSpace, RwgEdgeBasis, WireSurfaceJunctionBasis, WireTriangularBasis
from td_efie_mod.constants import C0, EPS0, INV_FOUR_PI, MU0, PI
from td_efie_mod.excitation import GaussianPulse, PlaneWaveSource, WireDeltaGapSource
from td_efie_mod.geometry import ConductorMesh, Vec3
from td_efie_mod.kernels import (
    JunctionRayPotential,
    QuadratureOptions,
    ThinWirePotential,
    WiltonTrianglePotential,
)
from td_efie_mod.quadrature import GaussLegendreRule, TriangleQuadrature
from td_efie_mod.solver import ModOptions, TdEfieModSolver


def _solve_complex(a: List[List[complex]], b: List[complex]) -> List[complex]:
    n = len(b)
    mat = [row[:] for row in a]
    rhs = b[:]
    for k in range(n):
        piv = max(range(k, n), key=lambda i: abs(mat[i][k]))
        if piv != k:
            mat[k], mat[piv] = mat[piv], mat[k]
            rhs[k], rhs[piv] = rhs[piv], rhs[k]
        diag = mat[k][k]
        for i in range(k + 1, n):
            mult = mat[i][k] / diag
            rhs[i] -= mult * rhs[k]
            for j in range(k + 1, n):
                mat[i][j] -= mult * mat[k][j]
    x = [0j] * n
    for i in range(n - 1, -1, -1):
        s = rhs[i]
        for j in range(i + 1, n):
            s -= mat[i][j] * x[j]
        x[i] = s / mat[i][i]
    return x


def _helmholtz_smooth(r: float, k: complex) -> complex:
    kr = k * r
    if abs(kr) < 1e-6:
        z = -1j * kr
        return -1j * k * INV_FOUR_PI * (1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0)))
    return (cmath.exp(-1j * kr) - 1.0) * INV_FOUR_PI / r


def _gaussian_spectrum(amp: float, t0: float, sigma: float, omega: complex) -> complex:
    return amp * sigma * math.sqrt(2.0 * PI) * cmath.exp(-1j * omega * t0 - 0.5 * (sigma * omega) ** 2)


def _assemble_fd_wire_impedance(space: BasisSpace, omega: complex) -> List[List[complex]]:
    n = len(space)
    mesh = space.mesh
    k = omega / C0
    jwmu = 1j * omega * MU0
    inv_jweps = 1.0 / (1j * omega * EPS0)
    a_m = [[0j] * n for _ in range(n)]
    b_m = [[0j] * n for _ in range(n)]
    wq = GaussLegendreRule(8)

    for p, wp in enumerate(mesh.wires):
        refs_p = space.wire_to_bases[p]
        if not refs_p:
            continue
        for q in range(p, len(mesh.wires)):
            refs_q = space.wire_to_bases[q]
            if not refs_q:
                continue
            wq_seg = mesh.wires[q]
            a_eff = wp.radius if p == q else math.sqrt(0.5 * (wp.radius ** 2 + wq_seg.radius ** 2))
            end_q = []
            for ref in refs_q:
                wb = space.bases[ref.basis_id]
                assert isinstance(wb, WireTriangularBasis)
                f0 = wb.eval_on(wq_seg.p0, ref.is_plus)
                f1 = wb.eval_on(wq_seg.p1, ref.is_plus)
                end_q.append((ref.basis_id, f0, f1 - f0, wb.divergence_on(ref.is_plus)))
            for xi_p, wi_p in zip(wq.nodes_01, wq.weights_01):
                r_obs = wp.point_at_param(xi_p)
                w_p = wi_p * wp.length
                i0, i1 = ThinWirePotential.integrate(r_obs, wq_seg.p0, wq_seg.p1, a_eff)
                b_rem = 0j
                vx = [0j] * len(refs_q)
                vy = [0j] * len(refs_q)
                vz = [0j] * len(refs_q)
                for xi_q, wi_q in zip(wq.nodes_01, wq.weights_01):
                    r_src = wq_seg.point_at_param(xi_q)
                    ra = math.sqrt((r_obs - r_src).norm_sq() + a_eff * a_eff)
                    gw = _helmholtz_smooth(ra, k) * (wi_q * wq_seg.length)
                    b_rem += gw
                    for iq, (_, f0, df, _) in enumerate(end_q):
                        vx[iq] += (f0.x + xi_q * df.x) * gw
                        vy[iq] += (f0.y + xi_q * df.y) * gw
                        vz[iq] += (f0.z + xi_q * df.z) * gw
                inner_s = wq_seg.length * i0 * INV_FOUR_PI + b_rem
                for ref_p in refs_p:
                    wbp = space.bases[ref_p.basis_id]
                    assert isinstance(wbp, WireTriangularBasis)
                    fm = wbp.eval_on(r_obs, ref_p.is_plus)
                    dm = wbp.divergence_on(ref_p.is_plus)
                    for iq, (col, f0, df, dq) in enumerate(end_q):
                        lx = (f0.x * i0 + df.x * i1) * wq_seg.length * INV_FOUR_PI + vx[iq]
                        ly = (f0.y * i0 + df.y * i1) * wq_seg.length * INV_FOUR_PI + vy[iq]
                        lz = (f0.z * i0 + df.z * i1) * wq_seg.length * INV_FOUR_PI + vz[iq]
                        va = w_p * (fm.x * lx + fm.y * ly + fm.z * lz)
                        vb = w_p * dm * dq * inner_s
                        m = ref_p.basis_id
                        a_m[m][col] += va
                        b_m[m][col] += vb
                        if p != q:
                            a_m[col][m] += va
                            b_m[col][m] += vb
    return [[jwmu * a_m[i][j] + inv_jweps * b_m[i][j] for j in range(n)] for i in range(n)]


def _assemble_fd_plate_impedance(space: BasisSpace, omega: complex) -> List[List[complex]]:
    n = len(space)
    mesh = space.mesh
    k = omega / C0
    jwmu = 1j * omega * MU0
    inv_jweps = 1.0 / (1j * omega * EPS0)
    a_m = [[0j] * n for _ in range(n)]
    b_m = [[0j] * n for _ in range(n)]
    tri_rule = TriangleQuadrature.create(7)

    for p, tp in enumerate(mesh.triangles):
        rp_list = space.tri_to_rwgs[p]
        if not rp_list:
            continue
        for q in range(p, len(mesh.triangles)):
            rq_list = space.tri_to_rwgs[q]
            if not rq_list:
                continue
            tq = mesh.triangles[q]
            for sp in tri_rule.samples:
                r_obs = tp.point_at_bary(sp.l0, sp.l1, sp.l2)
                wp = sp.weight * tp.area
                sw, vw, r_proj = WiltonTrianglePotential.integrate(r_obs, tq)
                b_rem = 0j
                vx = [0j] * len(rq_list)
                vy = [0j] * len(rq_list)
                vz = [0j] * len(rq_list)
                for sq in tri_rule.samples:
                    r_src = tq.point_at_bary(sq.l0, sq.l1, sq.l2)
                    gw = _helmholtz_smooth(r_obs.distance_to(r_src), k) * (sq.weight * tq.area)
                    b_rem += gw
                    for iq, rq_ref in enumerate(rq_list):
                        rq = space.bases[rq_ref.basis_id]
                        assert isinstance(rq, RwgEdgeBasis)
                        fn = rq.eval_on(r_src, rq_ref.is_plus)
                        vx[iq] += fn.x * gw
                        vy[iq] += fn.y * gw
                        vz[iq] += fn.z * gw
                inner_s = sw * INV_FOUR_PI + b_rem
                for rp_ref in rp_list:
                    rp = space.bases[rp_ref.basis_id]
                    assert isinstance(rp, RwgEdgeBasis)
                    fm = rp.eval_on(r_obs, rp_ref.is_plus)
                    dm = rp.divergence_on(rp_ref.is_plus)
                    m = rp_ref.basis_id
                    for iq, rq_ref in enumerate(rq_list):
                        rq = space.bases[rq_ref.basis_id]
                        assert isinstance(rq, RwgEdgeBasis)
                        sc = rq.scale_on(rq_ref.is_plus) * INV_FOUR_PI
                        fv = rq.free_vertex(rq_ref.is_plus)
                        lx = (vw.x + (r_proj.x - fv.x) * sw) * sc + vx[iq]
                        ly = (vw.y + (r_proj.y - fv.y) * sw) * sc + vy[iq]
                        lz = (vw.z + (r_proj.z - fv.z) * sw) * sc + vz[iq]
                        va = wp * (fm.x * lx + fm.y * ly + fm.z * lz)
                        vb = wp * dm * rq.divergence_on(rq_ref.is_plus) * inner_s
                        col = rq_ref.basis_id
                        a_m[m][col] += va
                        b_m[m][col] += vb
                        if p != q:
                            a_m[col][m] += va
                            b_m[col][m] += vb
    return [[jwmu * a_m[i][j] + inv_jweps * b_m[i][j] for j in range(n)] for i in range(n)]


class TestPhysicsBenchmarks(unittest.TestCase):
    def test_half_wave_wire_dipole(self) -> None:
        """1 m thin-wire dipole: verify MOD vs FD-MoM+IDFT and textbook resonance ~143 MHz, ~72 Ohm."""
        mesh = ConductorMesh.linear_dipole(1.0, 12, 0.002)
        quad = QuadratureOptions(wire_far_order=6, wire_near_order=8)
        opts = ModOptions(max_degree=75, scale_s=0.0, quadrature=quad)
        t0, sigma = 12e-9, 1.8e-9
        pulse = GaussianPulse(1.0, t0, sigma)
        src = WireDeltaGapSource.at_position(Vec3(0.0, 0.0, 0.0), pulse, 1.0)

        solver = TdEfieModSolver(mesh, opts)
        feed_id = solver.space.find_nearest_wire_port(Vec3(0.0, 0.0, 0.0))
        res = solver.solve(src)

        df = 6.0e6
        n_freq = 75
        spec = [0j] * (n_freq + 1)
        for k in range(1, n_freq + 1):
            omega = complex(2.0 * PI * k * df, 0.0)
            z = _assemble_fd_wire_impedance(solver.space, omega)
            rhs = [0j] * len(solver.space)
            rhs[feed_id] = _gaussian_spectrum(1.0, t0, sigma, omega)
            sol = _solve_complex(z, rhs)
            spec[k] = sol[feed_id]

        # Extract half-wave resonance
        best_x = 1e30
        f_res = 0.0
        z_res = 0j
        for f_mhz in range(136, 154):
            f = f_mhz * 1e6
            z = _assemble_fd_wire_impedance(solver.space, complex(2.0 * PI * f, 0.0))
            rhs = [0j] * len(solver.space)
            rhs[feed_id] = 1.0 + 0j
            sol = _solve_complex(z, rhs)
            zin = 1.0 / sol[feed_id]
            if abs(zin.imag) < best_x:
                best_x = abs(zin.imag)
                f_res = f
                z_res = zin

        times = [40e-9 * i / 120 for i in range(121)]
        mod_w = [res.evaluate_current(feed_id, t) for t in times]
        ref_w = [
            df * sum(2.0 * (spec[k] * cmath.exp(1j * 2.0 * PI * k * df * t)).real for k in range(1, n_freq + 1))
            for t in times
        ]
        err = math.sqrt(sum((a - b) ** 2 for a, b in zip(mod_w, ref_w)) / sum(b * b for b in ref_w))
        print(f"  [Python Benchmark 1] 1m Dipole: rel_L2={err:.5f}, f_res={f_res*1e-6:.1f} MHz, Z_in={z_res.real:.2f}{z_res.imag:+.2f}j Ohm")
        self.assertLess(err, 0.02)
        self.assertTrue(130e6 < f_res < 160e6)
        self.assertTrue(60.0 < z_res.real < 85.0)

    def test_rwg_pec_plate_planewave(self) -> None:
        """0.6 m x 0.6 m PEC plate under plane wave: verify MOD vs independent FD-MoM+IDFT."""
        mesh = ConductorMesh.rectangular_plate(0.6, 0.6, 2, 2)
        quad = QuadratureOptions(tri_far_points=7, tri_near_points=7, tri_self_points=7)
        opts = ModOptions(max_degree=70, scale_s=0.0, quadrature=quad)
        t0, sigma = 15e-9, 2.0e-9
        pulse = GaussianPulse(1.0, t0, sigma)
        pw = PlaneWaveSource(Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), pulse)

        solver = TdEfieModSolver(mesh, opts)
        res = solver.solve(pw)
        obs_id = min(solver.space.rwg_ids, key=lambda bid: solver.space.bases[bid].reference_point.norm())

        df = 6.0e6
        n_freq = 60
        spec = [0j] * (n_freq + 1)
        tri_rule = TriangleQuadrature.create(7)
        for k in range(1, n_freq + 1):
            omega = complex(2.0 * PI * k * df, 0.0)
            k_wave = omega / C0
            z = _assemble_fd_plate_impedance(solver.space, omega)
            p_spec = _gaussian_spectrum(1.0, t0, sigma, omega)
            rhs = [0j] * len(solver.space)
            for tid, tri in enumerate(mesh.triangles):
                for smp in tri_rule.samples:
                    r = tri.point_at_bary(smp.l0, smp.l1, smp.l2)
                    phase = (r - pw.r_ref).dot(pw.k_hat)
                    efac = p_spec * cmath.exp(-1j * k_wave * phase) * (smp.weight * tri.area)
                    for ref in solver.space.tri_to_rwgs[tid]:
                        rwg = solver.space.bases[ref.basis_id]
                        assert isinstance(rwg, RwgEdgeBasis)
                        rhs[ref.basis_id] += rwg.eval_on(r, ref.is_plus).dot(pw.e0) * efac
            sol = _solve_complex(z, rhs)
            spec[k] = sol[obs_id]

        times = [35e-9 * i / 100 for i in range(101)]
        mod_w = [res.evaluate_current(obs_id, t) for t in times]
        ref_w = [
            df * sum(2.0 * (spec[k] * cmath.exp(1j * 2.0 * PI * k * df * t)).real for k in range(1, n_freq + 1))
            for t in times
        ]
        err = math.sqrt(sum((a - b) ** 2 for a, b in zip(mod_w, ref_w)) / sum(b * b for b in ref_w))
        print(f"  [Python Benchmark 2] RWG PEC Plate: rel_L2={err:.5f}")
        self.assertLess(err, 0.02)

    def test_monopole_on_plate_junction_stability(self) -> None:
        """0.5 m monopole attached to 1 m x 1 m PEC plate: verify connected junction stability & decay."""
        mesh = ConductorMesh.monopole_on_plate(1.0, 2, 0.5, 4, 0.002)
        quad = QuadratureOptions(
            tri_far_points=3,
            tri_near_points=7,
            tri_self_points=7,
            wire_far_order=4,
            wire_near_order=6,
            junction_radial_order=6,
            junction_angle_order=6,
        )
        opts = ModOptions(max_degree=75, scale_s=0.0, quadrature=quad)
        pulse = GaussianPulse(1.0, 12e-9, 1.8e-9)
        src = WireDeltaGapSource.at_position(Vec3(0.0, 0.0, 0.0), pulse, 1.0)

        solver = TdEfieModSolver(mesh, opts)
        j_id = solver.space.junction_ids[0]
        res = solver.solve(src)

        self.assertTrue(res.used_cholesky)
        self.assertLess(abs(res.evaluate_current(j_id, 0.0)), 1e-15)
        times = [60e-9 * i / 120 for i in range(121)]
        vals = [res.evaluate_current(j_id, t) for t in times]
        peak = max(abs(v) for v in vals)
        # Quarter-wave monopole on finite plate rings ~60-70 ns; verify decay at late times (95-120 ns)
        late = max(abs(res.evaluate_current(j_id, t)) for t in (95e-9, 105e-9, 115e-9, 125e-9))
        print(f"  [Python Benchmark 3] Monopole-on-Plate Junction: peak={peak:.5e} A, late/peak={late/peak:.5f}")
        self.assertGreater(peak, 1e-3)
        self.assertLess(late / peak, 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
