"""Analytical singularity kernels and Galerkin matrix / fused retarded history assembler."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple

from linalg import DenseMatrix
from td_efie_mod.basis import (
    BasisSpace,
    RwgEdgeBasis,
    WireSurfaceJunctionBasis,
    WireTriangularBasis,
)
from td_efie_mod.constants import C0, FOUR_PI, INV_FOUR_PI
from td_efie_mod.geometry import Triangle, Vec3
from td_efie_mod.laguerre import ThreeTermLaguerreBasis
from td_efie_mod.quadrature import GaussLegendreRule, TriangleQuadrature


def _safe_asinh_diff(s0: float, s1: float, r0: float, r1: float) -> float:
    if s0 + s1 >= 0.0:
        num = r1 + s1
        den = r0 + s0
        if num > 0.0 and den > 0.0:
            return math.log(num / den)
    else:
        num = r0 - s0
        den = r1 - s1
        if num > 0.0 and den > 0.0:
            return math.log(num / den)
    return 0.0


class WiltonTrianglePotential:
    """Analytical 1/R and (r' - r_proj)/R integrals over a flat triangle (Wilton 1984, App. B)."""

    @staticmethod
    def integrate(obs: Vec3, tri: Triangle) -> Tuple[float, Vec3, Vec3]:
        """Return (int_T 1/R dS', int_T (r' - r_proj)/R dS', r_proj)."""
        n = tri.normal
        v0 = tri.vertices[0]
        signed_d = (obs.x - v0.x) * n.x + (obs.y - v0.y) * n.y + (obs.z - v0.z) * n.z
        h = abs(signed_d)
        rp_x = obs.x - signed_d * n.x
        rp_y = obs.y - signed_d * n.y
        rp_z = obs.z - signed_d * n.z

        i_scalar = 0.0
        vx = 0.0
        vy = 0.0
        vz = 0.0
        verts = tri.vertices

        for e in range(3):
            pm = verts[e]
            pp = verts[(e + 1) % 3]
            ex = pp.x - pm.x
            ey = pp.y - pm.y
            ez = pp.z - pm.z
            elen = math.sqrt(ex * ex + ey * ey + ez * ez)
            if elen <= 1e-15:
                continue
            inv_e = 1.0 / elen
            lx, ly, lz = ex * inv_e, ey * inv_e, ez * inv_e
            # Outward in-plane unit normal u_hat = l_hat x n_hat
            ux = ly * n.z - lz * n.y
            uy = lz * n.x - lx * n.z
            uz = lx * n.y - ly * n.x

            rmx, rmy, rmz = pm.x - rp_x, pm.y - rp_y, pm.z - rp_z
            rpx, rpy, rpz = pp.x - rp_x, pp.y - rp_y, pp.z - rp_z
            p0 = rmx * ux + rmy * uy + rmz * uz
            lm = rmx * lx + rmy * ly + rmz * lz
            lp = rpx * lx + rpy * ly + rpz * lz

            r0_sq = p0 * p0 + h * h
            r0 = math.sqrt(r0_sq)
            rm = math.sqrt(lm * lm + r0_sq)
            rp = math.sqrt(lp * lp + r0_sq)

            f2 = 0.0
            r0sq_f2 = 0.0
            if r0 > 1e-13 * elen:
                f2 = _safe_asinh_diff(lm, lp, rm, rp)
                r0sq_f2 = r0_sq * f2
            elif lm * lp > 0.0:
                f2 = math.log(lp / lm) if lp > 0.0 else math.log(lm / lp)

            beta = 0.0
            if h > 1e-13 * elen and abs(p0) > 1e-13 * elen:
                beta = math.atan2(p0 * lp, r0_sq + h * rp) - math.atan2(p0 * lm, r0_sq + h * rm)

            i_scalar += p0 * f2 - h * beta
            f3 = 0.5 * (r0sq_f2 + rp * lp - rm * lm)
            vx += f3 * ux
            vy += f3 * uy
            vz += f3 * uz

        return i_scalar, Vec3(vx, vy, vz), Vec3(rp_x, rp_y, rp_z)


class ThinWirePotential:
    """Analytical reduced-kernel 1D integrals I0 = int_0^1 dxi/R_a, I1 = int_0^1 xi dxi/R_a."""

    @staticmethod
    def integrate(obs: Vec3, p0: Vec3, p1: Vec3, radius: float) -> Tuple[float, float]:
        dx, dy, dz = p1.x - p0.x, p1.y - p0.y, p1.z - p0.z
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        inv_l = 1.0 / length
        tx, ty, tz = dx * inv_l, dy * inv_l, dz * inv_l
        wx, wy, wz = p0.x - obs.x, p0.y - obs.y, p0.z - obs.z
        s0 = wx * tx + wy * ty + wz * tz
        s1 = s0 + length
        w2 = wx * wx + wy * wy + wz * wz
        rho_sq = max(0.0, w2 - s0 * s0) + radius * radius
        r0 = math.sqrt(s0 * s0 + rho_sq)
        r1 = math.sqrt(s1 * s1 + rho_sq)
        log_term = _safe_asinh_diff(s0, s1, r0, r1)
        i0 = log_term * inv_l
        i1 = (r1 - r0 - s0 * log_term) * (inv_l * inv_l)
        return i0, i1


class JunctionRayPotential:
    """Analytical radial ray moments J0, J1, J2 for r'(s) = v_J + s * q, s in [0, 1]."""

    @staticmethod
    def integrate(
        obs: Vec3,
        vertex_pos: Vec3,
        ray_q: Vec3,
        radius_eff: float = 0.0,
    ) -> Tuple[float, float, float]:
        q_len = ray_q.norm()
        inv_q = 1.0 / q_len
        qx, qy, qz = ray_q.x * inv_q, ray_q.y * inv_q, ray_q.z * inv_q
        wx, wy, wz = vertex_pos.x - obs.x, vertex_pos.y - obs.y, vertex_pos.z - obs.z
        u0 = wx * qx + wy * qy + wz * qz
        u1 = u0 + q_len
        rho_sq = max(0.0, (wx * wx + wy * wy + wz * wz) - u0 * u0) + radius_eff * radius_eff
        r0 = math.sqrt(u0 * u0 + rho_sq)
        r1 = math.sqrt(u1 * u1 + rho_sq)
        k0 = _safe_asinh_diff(u0, u1, r0, r1)
        k1 = r1 - r0
        k2 = 0.5 * (u1 * r1 - u0 * r0 - rho_sq * k0)
        j0 = k0 * inv_q
        j1 = (k1 - u0 * k0) * (inv_q * inv_q)
        j2 = (k2 - 2.0 * u0 * k1 + u0 * u0 * k0) * (inv_q * inv_q * inv_q)
        return j0, j1, j2


@dataclass(frozen=True)
class QuadratureOptions:
    tri_near_points: int = 16
    tri_mid_points: int = 7
    tri_far_points: int = 3
    tri_self_points: int = 16
    near_distance_ratio: float = 2.0
    mid_distance_ratio: float = 5.0
    wire_far_order: int = 4
    wire_near_order: int = 12
    junction_radial_order: int = 8
    junction_angle_order: int = 8


def _eval_retarded_greens_fast(
    dist_r: float,
    max_lag: int,
    s_over_c: float,
    small_r_pref: float,
    g_buf: List[float],
) -> None:
    """In-place allocation-free evaluation of G_1(R) .. G_{max_lag}(R) into g_buf."""
    x = s_over_c * dist_r
    if x > 1400.0:
        for k in range(max_lag):
            g_buf[k] = 0.0
        return
    e = math.exp(-0.5 * x)
    if x < 0.05:
        q_prev = e
        g_buf[0] = small_r_pref * q_prev
        if max_lag == 1:
            return
        q_curr = (2.0 - x) * e
        g_buf[1] = small_r_pref * (0.5 * q_curr)
        for m in range(2, max_lag):
            q_next = (2.0 - x / m) * q_curr - q_prev
            g_buf[m] = small_r_pref * (q_next / (m + 1.0))
            q_prev = q_curr
            q_curr = q_next
        return
    inv_4pir = INV_FOUR_PI / dist_r
    p_prev = e
    p_curr = (1.0 - x) * e
    g_buf[0] = (p_curr - p_prev) * inv_4pir
    for k in range(2, max_lag + 1):
        p_next = ((2.0 * k - 1.0 - x) * p_curr - (k - 1.0) * p_prev) / k
        g_buf[k - 1] = (p_next - p_curr) * inv_4pir
        p_prev = p_curr
        p_curr = p_next


class GalerkinAssembler:
    """Assembles static matrices alpha, beta [App. B] and evaluates fused history [Eqs. 3.19-3.24]."""

    def __init__(
        self,
        space: BasisSpace,
        temporal: ThreeTermLaguerreBasis,
        quad: QuadratureOptions | None = None,
    ) -> None:
        self.space = space
        self.temporal = temporal
        self.opts = quad if quad is not None else QuadratureOptions()

        self._tri_far_rule = TriangleQuadrature.create(self.opts.tri_far_points)
        self._tri_mid_rule = TriangleQuadrature.create(self.opts.tri_mid_points)
        self._tri_near_rule = TriangleQuadrature.create(self.opts.tri_near_points)
        self._tri_self_rule = TriangleQuadrature.create(self.opts.tri_self_points)
        self._wire_far_rule = GaussLegendreRule(self.opts.wire_far_order)
        self._wire_near_rule = GaussLegendreRule(self.opts.wire_near_order)
        self._junc_r_rule = GaussLegendreRule(self.opts.junction_radial_order)
        self._junc_t_rule = GaussLegendreRule(self.opts.junction_angle_order)

        self._build_caches()

    def _build_caches(self) -> None:
        mesh = self.space.mesh
        bases = self.space.bases

        def build_tri_cache(rule: TriangleQuadrature):
            # Per triangle: list of (x, y, z, w_area, [(bid, fx, fy, fz, div), ...])
            out = []
            for tid, tri in enumerate(mesh.triangles):
                rwgs = self.space.tri_to_rwgs[tid]
                pts = []
                for smp in rule.samples:
                    r = tri.point_at_bary(smp.l0, smp.l1, smp.l2)
                    wa = smp.weight * tri.area
                    bvals = []
                    for ref in rwgs:
                        rwg = bases[ref.basis_id]
                        assert isinstance(rwg, RwgEdgeBasis)
                        fv = rwg.eval_on(r, ref.is_plus)
                        dv = rwg.divergence_on(ref.is_plus)
                        bvals.append((ref.basis_id, fv.x * wa, fv.y * wa, fv.z * wa, dv * wa, fv.x, fv.y, fv.z, dv))
                    pts.append((r, wa, bvals))
                out.append(pts)
            return out

        self._tri_far = build_tri_cache(self._tri_far_rule)
        self._tri_mid = build_tri_cache(self._tri_mid_rule)
        self._tri_near = build_tri_cache(self._tri_near_rule)
        self._tri_self = build_tri_cache(self._tri_self_rule)

        def build_wire_cache(rule: GaussLegendreRule):
            out = []
            for wid, seg in enumerate(mesh.wires):
                wrefs = self.space.wire_to_bases[wid]
                pts = []
                for xi, wi in zip(rule.nodes_01, rule.weights_01):
                    r = seg.point_at_param(xi)
                    wl = wi * seg.length
                    bvals = []
                    for ref in wrefs:
                        b = bases[ref.basis_id]
                        if ref.is_junction:
                            assert isinstance(b, WireSurfaceJunctionBasis)
                            fv = b.eval_wire(r)
                            dv = b.divergence_wire()
                        else:
                            assert isinstance(b, WireTriangularBasis)
                            fv = b.eval_on(r, ref.is_plus)
                            dv = b.divergence_on(ref.is_plus)
                        bvals.append((ref.basis_id, fv.x * wl, fv.y * wl, fv.z * wl, dv * wl, fv.x, fv.y, fv.z, dv))
                    pts.append((r, xi, wl, bvals))
                out.append(pts)
            return out

        self._wire_far = build_wire_cache(self._wire_far_rule)
        self._wire_near = build_wire_cache(self._wire_near_rule)

        # Precompute graded Duffy polar samples for each wire-to-surface junction fan.
        self._junc_samples = []
        for jid in self.space.junction_ids:
            junc = bases[jid]
            assert isinstance(junc, WireSurfaceJunctionBasis)
            samples = []
            for sector in junc.fan:
                for u, wu in zip(self._junc_r_rule.nodes_01, self._junc_r_rule.weights_01):
                    s = u * u
                    ds = 2.0 * u * wu
                    for t_ang, wt in zip(self._junc_t_rule.nodes_01, self._junc_t_rule.weights_01):
                        w = ds * wt
                        r = junc.surface_point(sector, s, t_ang)
                        f_dS = junc.eval_surface_dS(sector, s, t_ang)
                        d_dS = junc.divergence_surface_dS(sector, s, t_ang)
                        samples.append((r, f_dS.x * w, f_dS.y * w, f_dS.z * w, d_dS * w))
            self._junc_samples.append(samples)

    def _classify_tri_pair(self, p: int, q: int) -> int:
        if p == q:
            return 0
        tp = self.space.mesh.triangles[p]
        tq = self.space.mesh.triangles[q]
        d = tp.centroid.distance_to(tq.centroid)
        ref = max(tp.diameter, tq.diameter)
        if d < self.opts.near_distance_ratio * ref:
            return 0
        if d < self.opts.mid_distance_ratio * ref:
            return 1
        return 2

    def _classify_tri_wire(self, t: int, w: int) -> int:
        tp = self.space.mesh.triangles[t]
        wq = self.space.mesh.wires[w]
        d = tp.centroid.distance_to(wq.midpoint)
        ref = max(tp.diameter, wq.length)
        if d < self.opts.near_distance_ratio * ref:
            return 0
        if d < self.opts.mid_distance_ratio * ref:
            return 1
        return 2

    def _tri_cache_for_tier(self, tier: int, tri_id: int):
        if tier == 0:
            return self._tri_near[tri_id]
        if tier == 1:
            return self._tri_mid[tri_id]
        return self._tri_far[tri_id]

    def _tris_near(self, p: int, q: int) -> bool:
        return self._classify_tri_pair(p, q) == 0

    def _wires_near(self, p: int, q: int) -> bool:
        if p == q:
            return True
        wp = self.space.mesh.wires[p]
        wq = self.space.mesh.wires[q]
        return wp.midpoint.distance_to(wq.midpoint) < self.opts.near_distance_ratio * max(
            wp.length, wq.length
        )

    def _tri_wire_near(self, t: int, w: int) -> bool:
        return self._classify_tri_wire(t, w) == 0

    def _wire_endpoints(self, wid: int):
        seg = self.space.mesh.wires[wid]
        bases = self.space.bases
        out = []
        for ref in self.space.wire_to_bases[wid]:
            b = bases[ref.basis_id]
            if ref.is_junction:
                assert isinstance(b, WireSurfaceJunctionBasis)
                f0 = b.eval_wire(seg.p0)
                f1 = b.eval_wire(seg.p1)
                dv = b.divergence_wire()
            else:
                assert isinstance(b, WireTriangularBasis)
                f0 = b.eval_on(seg.p0, ref.is_plus)
                f1 = b.eval_on(seg.p1, ref.is_plus)
                dv = b.divergence_on(ref.is_plus)
            out.append((ref.basis_id, f0, f1 - f0, dv))
        return out

    # ------------------------------------------------------------------
    # Static instantaneous matrices alpha and beta [Eqs. (3.13a)-(3.13b)]
    # ------------------------------------------------------------------

    def assemble_static_matrices(self) -> Tuple[DenseMatrix, DenseMatrix]:
        n = len(self.space)
        alpha = [[0.0] * n for _ in range(n)]
        beta = [[0.0] * n for _ in range(n)]

        self._static_tri_tri(alpha, beta)
        self._static_wire_wire(alpha, beta)
        self._static_tri_wire(alpha, beta)
        self._static_junction_tri(alpha, beta)
        self._static_junction_wire(alpha, beta)
        self._static_junction_junction(alpha, beta)

        a_mat = DenseMatrix.from_rows(alpha)
        b_mat = DenseMatrix.from_rows(beta)
        a_mat.symmetrize()
        b_mat.symmetrize()
        return a_mat, b_mat

    def _static_tri_tri(self, alpha: List[List[float]], beta: List[List[float]]) -> None:
        mesh = self.space.mesh
        nt = len(mesh.triangles)
        bases = self.space.bases
        yukawa = self.temporal.eval_yukawa_smooth
        inst_k = self.temporal.eval_instantaneous_kernel

        for p in range(nt):
            rwgs_p = self.space.tri_to_rwgs[p]
            if not rwgs_p:
                continue
            for q in range(p, nt):
                rwgs_q = self.space.tri_to_rwgs[q]
                if not rwgs_q:
                    continue
                tier = self._classify_tri_pair(p, q)
                near = (tier == 0)
                cp = self._tri_self[p] if p == q else self._tri_cache_for_tier(tier, p)
                cq = self._tri_self[q] if p == q else self._tri_cache_for_tier(tier, q)
                tri_q = mesh.triangles[q]
                nq = len(rwgs_q)
                np_ = len(rwgs_p)
                loc_a = [[0.0] * nq for _ in range(np_)]
                loc_b = [[0.0] * nq for _ in range(np_)]

                if near:
                    rq_meta = []
                    for ref in rwgs_q:
                        rq = bases[ref.basis_id]
                        assert isinstance(rq, RwgEdgeBasis)
                        rq_meta.append(
                            (rq.scale_on(ref.is_plus) * INV_FOUR_PI, rq.free_vertex(ref.is_plus), rq.divergence_on(ref.is_plus))
                        )
                    for r_obs, wa_p, bvals_p in cp:
                        s_w, v_w, r_proj = WiltonTrianglePotential.integrate(r_obs, tri_q)
                        b_rem = 0.0
                        vx = [0.0] * nq
                        vy = [0.0] * nq
                        vz = [0.0] * nq
                        for r_src, wa_q, bvals_q in cq:
                            gs = yukawa(r_obs.distance_to(r_src))
                            b_rem += gs * wa_q
                            for iq, bq in enumerate(bvals_q):
                                vx[iq] += bq[1] * gs
                                vy[iq] += bq[2] * gs
                                vz[iq] += bq[3] * gs
                        inner_s = s_w * INV_FOUR_PI + b_rem
                        inner_vecs = []
                        for iq, (sc, fv, dq) in enumerate(rq_meta):
                            ix = (v_w.x + (r_proj.x - fv.x) * s_w) * sc + vx[iq]
                            iy = (v_w.y + (r_proj.y - fv.y) * s_w) * sc + vy[iq]
                            iz = (v_w.z + (r_proj.z - fv.z) * s_w) * sc + vz[iq]
                            inner_vecs.append((ix, iy, iz, dq * inner_s))
                        for ip, bp in enumerate(bvals_p):
                            fmx, fmy, fmz, dmw = bp[1], bp[2], bp[3], bp[4]
                            row_a = loc_a[ip]
                            row_b = loc_b[ip]
                            for iq, (ix, iy, iz, ds_val) in enumerate(inner_vecs):
                                row_a[iq] += fmx * ix + fmy * iy + fmz * iz
                                row_b[iq] += dmw * ds_val
                else:
                    for r_obs, _, bvals_p in cp:
                        for r_src, _, bvals_q in cq:
                            g = inst_k(r_obs.distance_to(r_src))
                            for ip, bp in enumerate(bvals_p):
                                fmx, fmy, fmz, dmw = bp[1], bp[2], bp[3], bp[4]
                                row_a = loc_a[ip]
                                row_b = loc_b[ip]
                                for iq, bq in enumerate(bvals_q):
                                    row_a[iq] += (fmx * bq[1] + fmy * bq[2] + fmz * bq[3]) * g
                                    row_b[iq] += dmw * bq[4] * g

                for ip, rp in enumerate(rwgs_p):
                    m = rp.basis_id
                    for iq, rq in enumerate(rwgs_q):
                        k = rq.basis_id
                        va = loc_a[ip][iq]
                        vb = loc_b[ip][iq]
                        alpha[m][k] += va
                        beta[m][k] += vb
                        if p != q:
                            alpha[k][m] += va
                            beta[k][m] += vb

    def _static_wire_wire(self, alpha: List[List[float]], beta: List[List[float]]) -> None:
        mesh = self.space.mesh
        nw = len(mesh.wires)
        yukawa = self.temporal.eval_yukawa_smooth
        inst_k = self.temporal.eval_instantaneous_kernel

        for p in range(nw):
            refs_p = self.space.wire_to_bases[p]
            if not refs_p:
                continue
            wp_seg = mesh.wires[p]
            for q in range(p, nw):
                refs_q = self.space.wire_to_bases[q]
                if not refs_q:
                    continue
                wq_seg = mesh.wires[q]
                near = self._wires_near(p, q)
                cp = self._wire_near[p] if near else self._wire_far[p]
                cq = self._wire_near[q] if near else self._wire_far[q]
                a_eff = (
                    wp_seg.radius
                    if p == q
                    else math.sqrt(0.5 * (wp_seg.radius ** 2 + wq_seg.radius ** 2))
                )
                a_sq = a_eff * a_eff
                np_, nq = len(refs_p), len(refs_q)
                loc_a = [[0.0] * nq for _ in range(np_)]
                loc_b = [[0.0] * nq for _ in range(np_)]

                if near:
                    end_q = self._wire_endpoints(q)
                    len_q_4pi = wq_seg.length * INV_FOUR_PI
                    for r_obs, _, _, bvals_p in cp:
                        i0, i1 = ThinWirePotential.integrate(r_obs, wq_seg.p0, wq_seg.p1, a_eff)
                        b_rem = 0.0
                        vx = [0.0] * nq
                        vy = [0.0] * nq
                        vz = [0.0] * nq
                        for r_src, _, wl_q, bvals_q in cq:
                            dx = r_obs.x - r_src.x
                            dy = r_obs.y - r_src.y
                            dz = r_obs.z - r_src.z
                            gs = yukawa(math.sqrt(dx * dx + dy * dy + dz * dz + a_sq))
                            b_rem += gs * wl_q
                            for iq, bq in enumerate(bvals_q):
                                vx[iq] += bq[1] * gs
                                vy[iq] += bq[2] * gs
                                vz[iq] += bq[3] * gs
                        inner_s = len_q_4pi * i0 + b_rem
                        inner = []
                        for iq, (_, f0, df, dq) in enumerate(end_q):
                            ix = (f0.x * i0 + df.x * i1) * len_q_4pi + vx[iq]
                            iy = (f0.y * i0 + df.y * i1) * len_q_4pi + vy[iq]
                            iz = (f0.z * i0 + df.z * i1) * len_q_4pi + vz[iq]
                            inner.append((ix, iy, iz, dq * inner_s))
                        for ip, bp in enumerate(bvals_p):
                            for iq, (ix, iy, iz, ds_val) in enumerate(inner):
                                loc_a[ip][iq] += bp[1] * ix + bp[2] * iy + bp[3] * iz
                                loc_b[ip][iq] += bp[4] * ds_val
                else:
                    for r_obs, _, _, bvals_p in cp:
                        for r_src, _, _, bvals_q in cq:
                            dx = r_obs.x - r_src.x
                            dy = r_obs.y - r_src.y
                            dz = r_obs.z - r_src.z
                            g = inst_k(math.sqrt(dx * dx + dy * dy + dz * dz + a_sq))
                            for ip, bp in enumerate(bvals_p):
                                for iq, bq in enumerate(bvals_q):
                                    loc_a[ip][iq] += (bp[1] * bq[1] + bp[2] * bq[2] + bp[3] * bq[3]) * g
                                    loc_b[ip][iq] += bp[4] * bq[4] * g

                for ip, rp in enumerate(refs_p):
                    m = rp.basis_id
                    for iq, rq in enumerate(refs_q):
                        k = rq.basis_id
                        va = loc_a[ip][iq]
                        vb = loc_b[ip][iq]
                        alpha[m][k] += va
                        beta[m][k] += vb
                        if p != q:
                            alpha[k][m] += va
                            beta[k][m] += vb

    def _static_tri_wire(self, alpha: List[List[float]], beta: List[List[float]]) -> None:
        mesh = self.space.mesh
        nt, nw = len(mesh.triangles), len(mesh.wires)
        if nt == 0 or nw == 0:
            return
        yukawa = self.temporal.eval_yukawa_smooth
        inst_k = self.temporal.eval_instantaneous_kernel

        for t in range(nt):
            rwgs = self.space.tri_to_rwgs[t]
            if not rwgs:
                continue
            for w in range(nw):
                wrefs = self.space.wire_to_bases[w]
                if not wrefs:
                    continue
                wseg = mesh.wires[w]
                tier = self._classify_tri_wire(t, w)
                near = (tier == 0)
                ct = self._tri_cache_for_tier(tier, t)
                cw = self._wire_near[w] if near else self._wire_far[w]
                a_w = wseg.radius
                a_sq = a_w * a_w
                nt_b, nw_b = len(rwgs), len(wrefs)
                loc_a = [[0.0] * nw_b for _ in range(nt_b)]
                loc_b = [[0.0] * nw_b for _ in range(nt_b)]

                if near:
                    end_w = self._wire_endpoints(w)
                    len_w_4pi = wseg.length * INV_FOUR_PI
                    for r_obs, _, bvals_t in ct:
                        i0, i1 = ThinWirePotential.integrate(r_obs, wseg.p0, wseg.p1, a_w)
                        b_rem = 0.0
                        vx = [0.0] * nw_b
                        vy = [0.0] * nw_b
                        vz = [0.0] * nw_b
                        for r_src, _, wl_w, bvals_w in cw:
                            dx = r_obs.x - r_src.x
                            dy = r_obs.y - r_src.y
                            dz = r_obs.z - r_src.z
                            gs = yukawa(math.sqrt(dx * dx + dy * dy + dz * dz + a_sq))
                            b_rem += gs * wl_w
                            for iw, bw in enumerate(bvals_w):
                                vx[iw] += bw[1] * gs
                                vy[iw] += bw[2] * gs
                                vz[iw] += bw[3] * gs
                        inner_s = len_w_4pi * i0 + b_rem
                        inner = []
                        for iw, (_, f0, df, dw) in enumerate(end_w):
                            ix = (f0.x * i0 + df.x * i1) * len_w_4pi + vx[iw]
                            iy = (f0.y * i0 + df.y * i1) * len_w_4pi + vy[iw]
                            iz = (f0.z * i0 + df.z * i1) * len_w_4pi + vz[iw]
                            inner.append((ix, iy, iz, dw * inner_s))
                        for it, bt in enumerate(bvals_t):
                            for iw, (ix, iy, iz, ds_val) in enumerate(inner):
                                loc_a[it][iw] += bt[1] * ix + bt[2] * iy + bt[3] * iz
                                loc_b[it][iw] += bt[4] * ds_val
                else:
                    for r_obs, _, bvals_t in ct:
                        for r_src, _, _, bvals_w in cw:
                            dx = r_obs.x - r_src.x
                            dy = r_obs.y - r_src.y
                            dz = r_obs.z - r_src.z
                            g = inst_k(math.sqrt(dx * dx + dy * dy + dz * dz + a_sq))
                            for it, bt in enumerate(bvals_t):
                                for iw, bw in enumerate(bvals_w):
                                    loc_a[it][iw] += (bt[1] * bw[1] + bt[2] * bw[2] + bt[3] * bw[3]) * g
                                    loc_b[it][iw] += bt[4] * bw[4] * g

                for it, rt in enumerate(rwgs):
                    m = rt.basis_id
                    for iw, rw in enumerate(wrefs):
                        k = rw.basis_id
                        va, vb = loc_a[it][iw], loc_b[it][iw]
                        alpha[m][k] += va
                        beta[m][k] += vb
                        alpha[k][m] += va
                        beta[k][m] += vb

    def _static_junction_tri(self, alpha: List[List[float]], beta: List[List[float]]) -> None:
        jids = self.space.junction_ids
        mesh = self.space.mesh
        nt = len(mesh.triangles)
        if not jids or nt == 0:
            return
        bases = self.space.bases
        yukawa = self.temporal.eval_yukawa_smooth
        inst_k = self.temporal.eval_instantaneous_kernel

        for ji, jb in enumerate(jids):
            junc = bases[jb]
            assert isinstance(junc, WireSurfaceJunctionBasis)
            jsamples = self._junc_samples[ji]
            fan_ids = [s.tri_id for s in junc.fan]

            for t in range(nt):
                rwgs = self.space.tri_to_rwgs[t]
                if not rwgs:
                    continue
                tri_q = mesh.triangles[t]
                near = any(ft == t or self._tris_near(ft, t) for ft in fan_ids)
                cq = self._tri_near[t] if near else self._tri_far[t]
                nr = len(rwgs)
                loc_a = [0.0] * nr
                loc_b = [0.0] * nr

                if near:
                    rq_meta = []
                    for ref in rwgs:
                        rq = bases[ref.basis_id]
                        assert isinstance(rq, RwgEdgeBasis)
                        rq_meta.append(
                            (rq.scale_on(ref.is_plus) * INV_FOUR_PI, rq.free_vertex(ref.is_plus), rq.divergence_on(ref.is_plus))
                        )
                    for r_obs, jx, jy, jz, jd in jsamples:
                        s_w, v_w, r_proj = WiltonTrianglePotential.integrate(r_obs, tri_q)
                        b_rem = 0.0
                        vx = [0.0] * nr
                        vy = [0.0] * nr
                        vz = [0.0] * nr
                        for r_src, wa_q, bvals_q in cq:
                            gs = yukawa(r_obs.distance_to(r_src))
                            b_rem += gs * wa_q
                            for ir, bq in enumerate(bvals_q):
                                vx[ir] += bq[1] * gs
                                vy[ir] += bq[2] * gs
                                vz[ir] += bq[3] * gs
                        inner_s = s_w * INV_FOUR_PI + b_rem
                        for ir, (sc, fv, dq) in enumerate(rq_meta):
                            ix = (v_w.x + (r_proj.x - fv.x) * s_w) * sc + vx[ir]
                            iy = (v_w.y + (r_proj.y - fv.y) * s_w) * sc + vy[ir]
                            iz = (v_w.z + (r_proj.z - fv.z) * s_w) * sc + vz[ir]
                            loc_a[ir] += jx * ix + jy * iy + jz * iz
                            loc_b[ir] += jd * dq * inner_s
                else:
                    for r_obs, jx, jy, jz, jd in jsamples:
                        for r_src, _, bvals_q in cq:
                            g = inst_k(r_obs.distance_to(r_src))
                            for ir, bq in enumerate(bvals_q):
                                loc_a[ir] += (jx * bq[1] + jy * bq[2] + jz * bq[3]) * g
                                loc_b[ir] += jd * bq[4] * g

                for ir, ref in enumerate(rwgs):
                    k = ref.basis_id
                    alpha[jb][k] += loc_a[ir]
                    beta[jb][k] += loc_b[ir]
                    alpha[k][jb] += loc_a[ir]
                    beta[k][jb] += loc_b[ir]

    def _static_junction_wire(self, alpha: List[List[float]], beta: List[List[float]]) -> None:
        jids = self.space.junction_ids
        mesh = self.space.mesh
        nw = len(mesh.wires)
        if not jids or nw == 0:
            return
        yukawa = self.temporal.eval_yukawa_smooth

        for ji, jb in enumerate(jids):
            jsamples = self._junc_samples[ji]
            for w in range(nw):
                wrefs = self.space.wire_to_bases[w]
                if not wrefs:
                    continue
                wseg = mesh.wires[w]
                cw = self._wire_near[w]
                a_w = wseg.radius
                a_sq = a_w * a_w
                end_w = self._wire_endpoints(w)
                nw_b = len(wrefs)
                len_w_4pi = wseg.length * INV_FOUR_PI
                loc_a = [0.0] * nw_b
                loc_b = [0.0] * nw_b

                for r_obs, jx, jy, jz, jd in jsamples:
                    i0, i1 = ThinWirePotential.integrate(r_obs, wseg.p0, wseg.p1, a_w)
                    b_rem = 0.0
                    vx = [0.0] * nw_b
                    vy = [0.0] * nw_b
                    vz = [0.0] * nw_b
                    for r_src, _, wl_w, bvals_w in cw:
                        dx = r_obs.x - r_src.x
                        dy = r_obs.y - r_src.y
                        dz = r_obs.z - r_src.z
                        gs = yukawa(math.sqrt(dx * dx + dy * dy + dz * dz + a_sq))
                        b_rem += gs * wl_w
                        for iw, bw in enumerate(bvals_w):
                            vx[iw] += bw[1] * gs
                            vy[iw] += bw[2] * gs
                            vz[iw] += bw[3] * gs
                    inner_s = len_w_4pi * i0 + b_rem
                    for iw, (_, f0, df, dw) in enumerate(end_w):
                        ix = (f0.x * i0 + df.x * i1) * len_w_4pi + vx[iw]
                        iy = (f0.y * i0 + df.y * i1) * len_w_4pi + vy[iw]
                        iz = (f0.z * i0 + df.z * i1) * len_w_4pi + vz[iw]
                        loc_a[iw] += jx * ix + jy * iy + jz * iz
                        loc_b[iw] += jd * dw * inner_s

                for iw, ref in enumerate(wrefs):
                    k = ref.basis_id
                    alpha[jb][k] += loc_a[iw]
                    beta[jb][k] += loc_b[iw]
                    alpha[k][jb] += loc_a[iw]
                    beta[k][jb] += loc_b[iw]

    def _static_junction_junction(self, alpha: List[List[float]], beta: List[List[float]]) -> None:
        jids = self.space.junction_ids
        if not jids:
            return
        bases = self.space.bases
        yukawa = self.temporal.eval_yukawa_smooth
        inst_k = self.temporal.eval_instantaneous_kernel
        r_nodes, r_weights = self._junc_r_rule.nodes_01, self._junc_r_rule.weights_01
        t_nodes, t_weights = self._junc_t_rule.nodes_01, self._junc_t_rule.weights_01

        for p in range(len(jids)):
            jp = jids[p]
            junc_p = bases[jp]
            assert isinstance(junc_p, WireSurfaceJunctionBasis)
            for q in range(p, len(jids)):
                jq = jids[q]
                junc_q = bases[jq]
                assert isinstance(junc_q, WireSurfaceJunctionBasis)
                va = 0.0
                vb = 0.0

                if junc_p.vertex_id == junc_q.vertex_id:
                    theta_q = junc_q.total_angle
                    vpos_q = junc_q.vertex_pos
                    for ft1 in junc_p.fan:
                        for u1, wu1 in zip(r_nodes, r_weights):
                            s1 = u1 * u1
                            ds1 = 2.0 * u1 * wu1
                            for t1, wt1 in zip(t_nodes, t_weights):
                                r1 = junc_p.surface_point(ft1, s1, t1)
                                w1 = ds1 * wt1
                                f1 = junc_p.eval_surface_dS(ft1, s1, t1)
                                f1x, f1y, f1z = f1.x * w1, f1.y * w1, f1.z * w1
                                d1 = junc_p.divergence_surface_dS(ft1, s1, t1) * w1

                                for ft2 in junc_q.fan:
                                    c_vec = -(2.0 * ft2.area / theta_q) * INV_FOUR_PI
                                    c_div = +(4.0 * ft2.area / theta_q) * INV_FOUR_PI

                                    def accum(t2: float, w2: float) -> None:
                                        nonlocal va, vb
                                        q2 = junc_q.ray_vector(ft2, t2)
                                        q2_sq = q2.x * q2.x + q2.y * q2.y + q2.z * q2.z
                                        j0, j1, j2 = JunctionRayPotential.integrate(r1, vpos_q, q2, 0.0)
                                        sc_v = (c_vec / q2_sq) * (j0 - j2) * w2
                                        va += (f1x * q2.x + f1y * q2.y + f1z * q2.z) * sc_v
                                        vb += d1 * (c_div / q2_sq) * j1 * w2

                                    if ft1.tri_id == ft2.tri_id:
                                        for v, wv in zip(t_nodes, t_weights):
                                            if t1 > 0.0:
                                                accum(t1 * (1.0 - v * v), 2.0 * t1 * v * wv)
                                            if t1 < 1.0:
                                                accum(t1 + (1.0 - t1) * v * v, 2.0 * (1.0 - t1) * v * wv)
                                    else:
                                        for t2, wt2 in zip(t_nodes, t_weights):
                                            accum(t2, wt2)

                    for r1, f1x, f1y, f1z, d1 in self._junc_samples[p]:
                        for r2, f2x, f2y, f2z, d2 in self._junc_samples[q]:
                            gs = yukawa(r1.distance_to(r2))
                            va += (f1x * f2x + f1y * f2y + f1z * f2z) * gs
                            vb += d1 * d2 * gs
                else:
                    for r1, f1x, f1y, f1z, d1 in self._junc_samples[p]:
                        for r2, f2x, f2y, f2z, d2 in self._junc_samples[q]:
                            dist = r1.distance_to(r2)
                            g = inst_k(dist) if dist > 1e-12 else yukawa(0.0)
                            va += (f1x * f2x + f1y * f2y + f1z * f2z) * g
                            vb += d1 * d2 * g

                alpha[jp][jq] += va
                beta[jp][jq] += vb
                if p != q:
                    alpha[jq][jp] += va
                    beta[jq][jp] += vb

    # ------------------------------------------------------------------
    # Fused retarded Green's history evaluation [Mei 2011 Eqs. 14-17]
    # ------------------------------------------------------------------

    def evaluate_non_tri_history(
        self,
        degree_i: int,
        e_hist: List[List[float]],
        d_hist: List[List[float]],
        hist_a: List[float],
        hist_b: List[float],
    ) -> None:
        """Add wire-wire, tri-wire, and junction retarded history into hist_a, hist_b."""
        if degree_i == 0:
            return
        mesh = self.space.mesh
        nt = len(mesh.triangles)
        nw = len(mesh.wires)
        jids = self.space.junction_ids
        if nw == 0 and not jids:
            return

        s_over_c = self.temporal.scale_s / C0
        small_r_pref = -self.temporal.scale_s / (FOUR_PI * C0)
        g_buf = [0.0] * degree_i
        im1 = degree_i - 1

        def contract(bid: int) -> Tuple[float, float]:
            er = e_hist[bid]
            dr = d_hist[bid]
            se = 0.0
            sd = 0.0
            for j in range(degree_i):
                gk = g_buf[im1 - j]
                se += er[j] * gk
                sd += dr[j] * gk
            return se, sd

        # 2. Wire x Wire (unordered p <= q)
        for p in range(nw):
            if not self.space.wire_to_bases[p]:
                continue
            wp_r2 = mesh.wires[p].radius ** 2
            for q in range(p, nw):
                if not self.space.wire_to_bases[q]:
                    continue
                wq_r2 = mesh.wires[q].radius ** 2
                a_sq = wp_r2 if p == q else 0.5 * (wp_r2 + wq_r2)
                near = self._wires_near(p, q)
                cp = self._wire_near[p] if near else self._wire_far[p]
                cq = self._wire_near[q] if near else self._wire_far[q]
                same = (p == q)

                for r_p, _, _, bvals_p in cp:
                    for r_q, _, _, bvals_q in cq:
                        dx = r_p.x - r_q.x
                        dy = r_p.y - r_q.y
                        dz = r_p.z - r_q.z
                        _eval_retarded_greens_fast(
                            math.sqrt(dx * dx + dy * dy + dz * dz + a_sq),
                            degree_i,
                            s_over_c,
                            small_r_pref,
                            g_buf,
                        )
                        qvx = qvy = qvz = qdv = 0.0
                        for bq in bvals_q:
                            ke, kd = contract(bq[0])
                            qvx += bq[1] * ke
                            qvy += bq[2] * ke
                            qvz += bq[3] * ke
                            qdv += bq[4] * kd
                        for bp in bvals_p:
                            m = bp[0]
                            hist_a[m] += bp[1] * qvx + bp[2] * qvy + bp[3] * qvz
                            hist_b[m] += bp[4] * qdv
                        if not same:
                            pvx = pvy = pvz = pdv = 0.0
                            for bp in bvals_p:
                                ke, kd = contract(bp[0])
                                pvx += bp[1] * ke
                                pvy += bp[2] * ke
                                pvz += bp[3] * ke
                                pdv += bp[4] * kd
                            for bq in bvals_q:
                                k = bq[0]
                                hist_a[k] += bq[1] * pvx + bq[2] * pvy + bq[3] * pvz
                                hist_b[k] += bq[4] * pdv

        # 3. Triangle <-> Wire (both directions in one pass)
        for t in range(nt):
            if not self.space.tri_to_rwgs[t]:
                continue
            for w in range(nw):
                if not self.space.wire_to_bases[w]:
                    continue
                tier = self._classify_tri_wire(t, w)
                near = (tier == 0)
                ct = self._tri_cache_for_tier(tier, t)
                cw = self._wire_near[w] if near else self._wire_far[w]
                a_sq = mesh.wires[w].radius ** 2

                for r_t, _, bvals_t in ct:
                    for r_w, _, _, bvals_w in cw:
                        dx = r_t.x - r_w.x
                        dy = r_t.y - r_w.y
                        dz = r_t.z - r_w.z
                        _eval_retarded_greens_fast(
                            math.sqrt(dx * dx + dy * dy + dz * dz + a_sq),
                            degree_i,
                            s_over_c,
                            small_r_pref,
                            g_buf,
                        )
                        wvx = wvy = wvz = wdv = 0.0
                        for bw in bvals_w:
                            ke, kd = contract(bw[0])
                            wvx += bw[1] * ke
                            wvy += bw[2] * ke
                            wvz += bw[3] * ke
                            wdv += bw[4] * kd
                        tvx = tvy = tvz = tdv = 0.0
                        for bt in bvals_t:
                            m = bt[0]
                            hist_a[m] += bt[1] * wvx + bt[2] * wvy + bt[3] * wvz
                            hist_b[m] += bt[4] * wdv
                            ke, kd = contract(m)
                            tvx += bt[1] * ke
                            tvy += bt[2] * ke
                            tvz += bt[3] * ke
                            tdv += bt[4] * kd
                        for bw in bvals_w:
                            k = bw[0]
                            hist_a[k] += bw[1] * tvx + bw[2] * tvy + bw[3] * tvz
                            hist_b[k] += bw[4] * tdv

        # 4. Junction fans <-> Triangles, Wires, and Junction fans
        for ji, jb in enumerate(jids):
            junc = self.space.bases[jb]
            assert isinstance(junc, WireSurfaceJunctionBasis)
            fan_ids = [s.tri_id for s in junc.fan]
            jsamples = self._junc_samples[ji]

            for t in range(nt):
                if not self.space.tri_to_rwgs[t]:
                    continue
                near = any(ft == t or self._tris_near(ft, t) for ft in fan_ids)
                ct = self._tri_near[t] if near else self._tri_far[t]
                for r_j, jx, jy, jz, jd in jsamples:
                    for r_t, _, bvals_t in ct:
                        _eval_retarded_greens_fast(
                            r_j.distance_to(r_t), degree_i, s_over_c, small_r_pref, g_buf
                        )
                        ke_j, kd_j = contract(jb)
                        for bt in bvals_t:
                            m = bt[0]
                            dot_jt = jx * bt[1] + jy * bt[2] + jz * bt[3]
                            prod_d = jd * bt[4]
                            ke_t, kd_t = contract(m)
                            hist_a[jb] += dot_jt * ke_t
                            hist_b[jb] += prod_d * kd_t
                            hist_a[m] += dot_jt * ke_j
                            hist_b[m] += prod_d * kd_j

            for w in range(nw):
                if not self.space.wire_to_bases[w]:
                    continue
                cw = self._wire_near[w]
                a_sq = mesh.wires[w].radius ** 2
                for r_j, jx, jy, jz, jd in jsamples:
                    for r_w, _, _, bvals_w in cw:
                        dx = r_j.x - r_w.x
                        dy = r_j.y - r_w.y
                        dz = r_j.z - r_w.z
                        _eval_retarded_greens_fast(
                            math.sqrt(dx * dx + dy * dy + dz * dz + a_sq),
                            degree_i,
                            s_over_c,
                            small_r_pref,
                            g_buf,
                        )
                        ke_j, kd_j = contract(jb)
                        for bw in bvals_w:
                            k = bw[0]
                            dot_jw = jx * bw[1] + jy * bw[2] + jz * bw[3]
                            prod_d = jd * bw[4]
                            ke_w, kd_w = contract(k)
                            hist_a[jb] += dot_jw * ke_w
                            hist_b[jb] += prod_d * kd_w
                            hist_a[k] += dot_jw * ke_j
                            hist_b[k] += prod_d * kd_j

            for qi in range(ji, len(jids)):
                jq = jids[qi]
                same = (ji == qi)
                for r1, j1x, j1y, j1z, j1d in jsamples:
                    for r2, j2x, j2y, j2z, j2d in self._junc_samples[qi]:
                        _eval_retarded_greens_fast(
                            r1.distance_to(r2), degree_i, s_over_c, small_r_pref, g_buf
                        )
                        dot12 = j1x * j2x + j1y * j2y + j1z * j2z
                        d12 = j1d * j2d
                        ke_q, kd_q = contract(jq)
                        hist_a[jb] += dot12 * ke_q
                        hist_b[jb] += d12 * kd_q
                        if not same:
                            ke_p, kd_p = contract(jb)
                            hist_a[jq] += dot12 * ke_p
                            hist_b[jq] += d12 * kd_p

    def evaluate_fused_history(
        self,
        degree_i: int,
        e_hist: List[List[float]],
        d_hist: List[List[float]],
    ) -> Tuple[List[float], List[float]]:
        """Evaluate hist_A[m], hist_B[m] at degree i >= 1 using symmetric fused passes."""
        n = len(self.space)
        hist_a = [0.0] * n
        hist_b = [0.0] * n
        if degree_i == 0:
            return hist_a, hist_b

        s_over_c = self.temporal.scale_s / C0
        small_r_pref = -self.temporal.scale_s / (FOUR_PI * C0)
        g_buf = [0.0] * degree_i
        im1 = degree_i - 1
        mesh = self.space.mesh
        nt = len(mesh.triangles)

        def contract(bid: int) -> Tuple[float, float]:
            er = e_hist[bid]
            dr = d_hist[bid]
            se = 0.0
            sd = 0.0
            for j in range(degree_i):
                gk = g_buf[im1 - j]
                se += er[j] * gk
                sd += dr[j] * gk
            return se, sd

        # 1. Triangle x Triangle (3-tier quadrature, symmetric unordered pairs p <= q)
        for p in range(nt):
            if not self.space.tri_to_rwgs[p]:
                continue
            for q in range(p, nt):
                if not self.space.tri_to_rwgs[q]:
                    continue
                tier = self._classify_tri_pair(p, q)
                cp = self._tri_self[p] if p == q else self._tri_cache_for_tier(tier, p)
                cq = self._tri_self[q] if p == q else self._tri_cache_for_tier(tier, q)
                same = (p == q)

                for r_p, _, bvals_p in cp:
                    for r_q, _, bvals_q in cq:
                        dx = r_p.x - r_q.x
                        dy = r_p.y - r_q.y
                        dz = r_p.z - r_q.z
                        _eval_retarded_greens_fast(
                            math.sqrt(dx * dx + dy * dy + dz * dz),
                            degree_i,
                            s_over_c,
                            small_r_pref,
                            g_buf,
                        )
                        qvx = qvy = qvz = qdv = 0.0
                        for bq in bvals_q:
                            ke, kd = contract(bq[0])
                            qvx += bq[1] * ke
                            qvy += bq[2] * ke
                            qvz += bq[3] * ke
                            qdv += bq[4] * kd
                        for bp in bvals_p:
                            m = bp[0]
                            hist_a[m] += bp[1] * qvx + bp[2] * qvy + bp[3] * qvz
                            hist_b[m] += bp[4] * qdv
                        if not same:
                            pvx = pvy = pvz = pdv = 0.0
                            for bp in bvals_p:
                                ke, kd = contract(bp[0])
                                pvx += bp[1] * ke
                                pvy += bp[2] * ke
                                pvz += bp[3] * ke
                                pdv += bp[4] * kd
                            for bq in bvals_q:
                                k = bq[0]
                                hist_a[k] += bq[1] * pvx + bq[2] * pvy + bq[3] * pvz
                                hist_b[k] += bq[4] * pdv

        self.evaluate_non_tri_history(degree_i, e_hist, d_hist, hist_a, hist_b)
        return hist_a, hist_b

    # ------------------------------------------------------------------
    # Single-lag explicit matrices A^{(k)}, B^{(k)} for Eq. (3.18) tests
    # ------------------------------------------------------------------

    def assemble_single_lag_matrices(self, lag_k: int) -> Tuple[DenseMatrix, DenseMatrix]:
        if lag_k < 1:
            raise ValueError("lag_k must be >= 1")
        n = len(self.space)
        a_acc = [[0.0] * n for _ in range(n)]
        b_acc = [[0.0] * n for _ in range(n)]
        s_over_c = self.temporal.scale_s / C0
        small_r_pref = -self.temporal.scale_s / (FOUR_PI * C0)
        g_buf = [0.0] * lag_k

        def gk_at(dist_r: float) -> float:
            _eval_retarded_greens_fast(dist_r, lag_k, s_over_c, small_r_pref, g_buf)
            return g_buf[lag_k - 1]

        mesh = self.space.mesh
        nt = len(mesh.triangles)
        nw = len(mesh.wires)
        jids = self.space.junction_ids

        # Tri x Tri
        for p in range(nt):
            if not self.space.tri_to_rwgs[p]:
                continue
            for q in range(p, nt):
                if not self.space.tri_to_rwgs[q]:
                    continue
                tier = self._classify_tri_pair(p, q)
                near = (tier == 0)
                cp = self._tri_self[p] if p == q else self._tri_cache_for_tier(tier, p)
                cq = self._tri_self[q] if p == q else self._tri_cache_for_tier(tier, q)
                for r_p, _, bvals_p in cp:
                    for r_q, _, bvals_q in cq:
                        g = gk_at(r_p.distance_to(r_q))
                        for bp in bvals_p:
                            m = bp[0]
                            for bq in bvals_q:
                                k = bq[0]
                                va = (bp[1] * bq[1] + bp[2] * bq[2] + bp[3] * bq[3]) * g
                                vb = bp[4] * bq[4] * g
                                a_acc[m][k] += va
                                b_acc[m][k] += vb
                                if p != q:
                                    a_acc[k][m] += va
                                    b_acc[k][m] += vb

        # Wire x Wire
        for p in range(nw):
            if not self.space.wire_to_bases[p]:
                continue
            wp_r2 = mesh.wires[p].radius ** 2
            for q in range(p, nw):
                if not self.space.wire_to_bases[q]:
                    continue
                wq_r2 = mesh.wires[q].radius ** 2
                a_sq = wp_r2 if p == q else 0.5 * (wp_r2 + wq_r2)
                near = self._wires_near(p, q)
                cp = self._wire_near[p] if near else self._wire_far[p]
                cq = self._wire_near[q] if near else self._wire_far[q]
                for r_p, _, _, bvals_p in cp:
                    for r_q, _, _, bvals_q in cq:
                        dx, dy, dz = r_p.x - r_q.x, r_p.y - r_q.y, r_p.z - r_q.z
                        g = gk_at(math.sqrt(dx * dx + dy * dy + dz * dz + a_sq))
                        for bp in bvals_p:
                            m = bp[0]
                            for bq in bvals_q:
                                k = bq[0]
                                va = (bp[1] * bq[1] + bp[2] * bq[2] + bp[3] * bq[3]) * g
                                vb = bp[4] * bq[4] * g
                                a_acc[m][k] += va
                                b_acc[m][k] += vb
                                if p != q:
                                    a_acc[k][m] += va
                                    b_acc[k][m] += vb

        # Tri <-> Wire
        for t in range(nt):
            if not self.space.tri_to_rwgs[t]:
                continue
            for w in range(nw):
                if not self.space.wire_to_bases[w]:
                    continue
                tier = self._classify_tri_wire(t, w)
                near = (tier == 0)
                ct = self._tri_cache_for_tier(tier, t)
                cw = self._wire_near[w] if near else self._wire_far[w]
                a_sq = mesh.wires[w].radius ** 2
                for r_t, _, bvals_t in ct:
                    for r_w, _, _, bvals_w in cw:
                        dx, dy, dz = r_t.x - r_w.x, r_t.y - r_w.y, r_t.z - r_w.z
                        g = gk_at(math.sqrt(dx * dx + dy * dy + dz * dz + a_sq))
                        for bt in bvals_t:
                            m = bt[0]
                            for bw in bvals_w:
                                k = bw[0]
                                va = (bt[1] * bw[1] + bt[2] * bw[2] + bt[3] * bw[3]) * g
                                vb = bt[4] * bw[4] * g
                                a_acc[m][k] += va
                                b_acc[m][k] += vb
                                a_acc[k][m] += va
                                b_acc[k][m] += vb

        # Junction fans <-> Tri, Wire, Junction fans
        for ji, jb in enumerate(jids):
            junc = self.space.bases[jb]
            assert isinstance(junc, WireSurfaceJunctionBasis)
            fan_ids = [s.tri_id for s in junc.fan]
            jsamples = self._junc_samples[ji]
            for t in range(nt):
                if not self.space.tri_to_rwgs[t]:
                    continue
                near = any(ft == t or self._tris_near(ft, t) for ft in fan_ids)
                ct = self._tri_near[t] if near else self._tri_far[t]
                for r_j, jx, jy, jz, jd in jsamples:
                    for r_t, _, bvals_t in ct:
                        g = gk_at(r_j.distance_to(r_t))
                        for bt in bvals_t:
                            m = bt[0]
                            va = (jx * bt[1] + jy * bt[2] + jz * bt[3]) * g
                            vb = jd * bt[4] * g
                            a_acc[jb][m] += va
                            b_acc[jb][m] += vb
                            a_acc[m][jb] += va
                            b_acc[m][jb] += vb
            for w in range(nw):
                if not self.space.wire_to_bases[w]:
                    continue
                cw = self._wire_near[w]
                a_sq = mesh.wires[w].radius ** 2
                for r_j, jx, jy, jz, jd in jsamples:
                    for r_w, _, _, bvals_w in cw:
                        dx, dy, dz = r_j.x - r_w.x, r_j.y - r_w.y, r_j.z - r_w.z
                        g = gk_at(math.sqrt(dx * dx + dy * dy + dz * dz + a_sq))
                        for bw in bvals_w:
                            k = bw[0]
                            va = (jx * bw[1] + jy * bw[2] + jz * bw[3]) * g
                            vb = jd * bw[4] * g
                            a_acc[jb][k] += va
                            b_acc[jb][k] += vb
                            a_acc[k][jb] += va
                            b_acc[k][jb] += vb
            for qi in range(ji, len(jids)):
                jq = jids[qi]
                for r1, j1x, j1y, j1z, j1d in jsamples:
                    for r2, j2x, j2y, j2z, j2d in self._junc_samples[qi]:
                        g = gk_at(r1.distance_to(r2))
                        va = (j1x * j2x + j1y * j2y + j1z * j2z) * g
                        vb = j1d * j2d * g
                        a_acc[jb][jq] += va
                        b_acc[jb][jq] += vb
                        if ji != qi:
                            a_acc[jq][jb] += va
                            b_acc[jq][jb] += vb

        return DenseMatrix.from_rows(a_acc), DenseMatrix.from_rows(b_acc)
