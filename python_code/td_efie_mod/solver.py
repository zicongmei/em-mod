"""Object-oriented TD-EFIE Improved MOD solver facade and weights-only result container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from linalg import (
    DenseMatrix,
    LinearSolver,
    MatrixOperator,
    SymmetryHint,
    as_real_vector,
    default_registry,
    real_vector,
)
from td_efie_mod.basis import BasisSpace
from td_efie_mod.constants import EPS0, MU0, real_bytes
from td_efie_mod.excitation import ExcitationSource
from td_efie_mod.geometry import ConductorMesh
from td_efie_mod.kernels import GalerkinAssembler, QuadratureOptions
from td_efie_mod.laguerre import ThreeTermLaguerreBasis


@dataclass
class ModOptions:
    max_degree: int = 60
    scale_s: float = 0.0  # <= 0 selects Appendix C optimum s_opt automatically
    linear_backend: str = "auto"  # auto | python | cpu | numpy | scipy | lapack | cuda | custom
    quadrature: QuadratureOptions = field(default_factory=QuadratureOptions)
    verbose: bool = False


class BasisWeights:
    """Output container holding ONLY basis function Laguerre expansion weights u_{n,i}."""

    def __init__(
        self,
        num_bases: int,
        max_degree: int,
        scale_s: float,
        backend_name: str,
        used_cholesky: bool,
    ) -> None:
        self.num_bases = num_bases
        self.max_degree = max_degree
        self.scale_s = scale_s
        self.backend_name = backend_name
        self.used_cholesky = used_cholesky
        self.weights = DenseMatrix(num_bases, max_degree + 1, 0.0)

    @property
    def num_degrees(self) -> int:
        return self.max_degree + 1

    def evaluate_current(self, basis_id: int, time_t: float) -> float:
        """Reconstruct I_n(t) [Eq. (3.4)] at a single time for one basis function."""
        temporal = ThreeTermLaguerreBasis(self.scale_s, self.max_degree)
        return temporal.reconstruct_current(self.weights.row_slice(basis_id), time_t)

    def reconstruct_current_series(self, times: Sequence[float]) -> DenseMatrix:
        """Reconstruct N x M matrix of time-domain basis current weights I_n(t_k)."""
        nt = len(times)
        series = DenseMatrix(self.num_bases, nt, 0.0)
        max_d = self.max_degree
        s = self.scale_s
        for it, t in enumerate(times):
            if t < 0.0:
                continue
            phi = ThreeTermLaguerreBasis.eval_phi_sequence(s * t, max_d + 2)
            tail_phi = phi[max_d + 1] + phi[max_d + 2]
            for n in range(self.num_bases):
                row = self.weights.row_slice(n)
                acc = 0.0
                for k in range(max_d + 1):
                    ukm2 = row[k - 2] if k >= 2 else 0.0
                    acc += (row[k] - ukm2) * phi[k]
                u_prev = row[max_d - 1] if max_d >= 1 else 0.0
                acc -= 0.5 * (u_prev + row[max_d]) * tail_phi
                series[n, it] = 0.5 * s * acc
        return series


class TdEfieModSolver:
    """PEC Time-Domain EFIE Improved Marching-on-in-Degree solver (Mei 2011; Ch. 2-3)."""

    def __init__(
        self,
        mesh: ConductorMesh,
        options: Optional[ModOptions] = None,
        linear_solver: Optional[LinearSolver] = None,
        matrix_operator: Optional[MatrixOperator] = None,
    ) -> None:
        self.mesh = mesh
        self.space = BasisSpace(mesh)
        if len(self.space) == 0:
            raise ValueError("ConductorMesh produced 0 spatial basis functions")
        self.options = options if options is not None else ModOptions()
        self._custom_solver = linear_solver
        self._custom_operator = matrix_operator

    def _acquire_backend(self) -> Tuple[LinearSolver, MatrixOperator]:
        if self._custom_solver is not None and self._custom_operator is not None:
            return self._custom_solver, self._custom_operator
        name = self.options.linear_backend
        return default_registry.create_solver(name), default_registry.create_operator(name)

    def _resolve_scale(self, source: ExcitationSource) -> float:
        if self.options.scale_s > 0.0:
            return self.options.scale_s
        return source.estimate_optimal_scale(self.space)

    def solve(self, source: ExcitationSource) -> BasisWeights:
        """Assemble Z, factorize once via swappable linalg backend, and march degrees 0..I."""
        n = len(self.space)
        max_deg = self.options.max_degree
        n_deg = max_deg + 1
        s = self._resolve_scale(source)

        temporal = ThreeTermLaguerreBasis(s, max_deg)
        assembler = GalerkinAssembler(self.space, temporal, self.options.quadrature)

        if self.options.verbose:
            print(
                f"[td_efie_mod] bases={n} (RWG={len(self.space.rwg_ids)}, "
                f"WIRE={len(self.space.wire_ids)}, JUNCTION={len(self.space.junction_ids)}) "
                f"max_degree={max_deg} scale_s={s:.6g} real_bytes={real_bytes()}"
            )

        alpha, beta = assembler.assemble_static_matrices()

        coeff_a = 0.25 * s * s * MU0
        coeff_b = 1.0 / EPS0
        z_mat = DenseMatrix(n, n, 0.0)
        for r in range(n):
            for c in range(n):
                z_mat[r, c] = coeff_a * alpha[r, c] + coeff_b * beta[r, c]

        solver, mat_op = self._acquire_backend()
        solver.factorize(z_mat, SymmetryHint.SPD)

        v_rhs = source.assemble_tested_laguerre(
            self.space,
            temporal,
            tri_quad_points=self.options.quadrature.tri_far_points,
            wire_quad_points=self.options.quadrature.wire_far_order,
        )

        result = BasisWeights(n, max_deg, s, solver.backend_name, solver.used_cholesky)
        e_hist: List[List[float]] = [[0.0] * n_deg for _ in range(n)]
        d_hist: List[List[float]] = [[0.0] * n_deg for _ in range(n)]

        for i in range(n_deg):
            e_past = real_vector(n, 0.0)
            d_past = real_vector(n, 0.0)
            for m in range(n):
                u_im1 = result.weights[m, i - 1] if i >= 1 else 0.0
                u_im2 = result.weights[m, i - 2] if i >= 2 else 0.0
                e_past[m] = u_im2 + 2.0 * u_im1
                d_past[m] = u_im2 - 2.0 * u_im1

            if i >= 1:
                alpha_e = mat_op.symv(alpha, e_past)
                beta_d = mat_op.symv(beta, d_past)
                hist_a, hist_b = assembler.evaluate_fused_history(i, e_hist, d_hist)
            else:
                alpha_e = real_vector(n, 0.0)
                beta_d = real_vector(n, 0.0)
                hist_a = [0.0] * n
                hist_b = [0.0] * n

            gamma = as_real_vector(
                v_rhs[m, i] - coeff_a * (alpha_e[m] + hist_a[m]) - coeff_b * (beta_d[m] + hist_b[m])
                for m in range(n)
            )
            u_i = solver.solve(gamma)

            for m in range(n):
                u_val = u_i[m]
                result.weights[m, i] = u_val
                e_hist[m][i] = e_past[m] + u_val
                d_hist[m][i] = d_past[m] + u_val

        return result

    def solve_direct_reference(self, source: ExcitationSource) -> BasisWeights:
        """Direct Eq. (3.18) single-lag marching reference for mathematical verification."""
        n = len(self.space)
        max_deg = self.options.max_degree
        n_deg = max_deg + 1
        s = self._resolve_scale(source)

        temporal = ThreeTermLaguerreBasis(s, max_deg)
        assembler = GalerkinAssembler(self.space, temporal, self.options.quadrature)
        alpha, beta = assembler.assemble_static_matrices()

        coeff_a = 0.25 * s * s * MU0
        coeff_b = 1.0 / EPS0
        z_mat = DenseMatrix(n, n, 0.0)
        for r in range(n):
            for c in range(n):
                z_mat[r, c] = coeff_a * alpha[r, c] + coeff_b * beta[r, c]

        solver, mat_op = self._acquire_backend()
        solver.factorize(z_mat, SymmetryHint.SPD)

        v_rhs = source.assemble_tested_laguerre(
            self.space,
            temporal,
            tri_quad_points=self.options.quadrature.tri_far_points,
            wire_quad_points=self.options.quadrature.wire_far_order,
        )

        a_lags = []
        b_lags = []
        for k in range(1, max_deg + 1):
            ak, bk = assembler.assemble_single_lag_matrices(k)
            a_lags.append(ak)
            b_lags.append(bk)

        result = BasisWeights(n, max_deg, s, solver.backend_name, solver.used_cholesky)
        e_cols = []
        d_cols = []

        for i in range(n_deg):
            e_past = real_vector(n, 0.0)
            d_past = real_vector(n, 0.0)
            rhs_acc = [float(v_rhs[m, i]) for m in range(n)]
            for m in range(n):
                u_im1 = result.weights[m, i - 1] if i >= 1 else 0.0
                u_im2 = result.weights[m, i - 2] if i >= 2 else 0.0
                e_past[m] = u_im2 + 2.0 * u_im1
                d_past[m] = u_im2 - 2.0 * u_im1

            if i >= 1:
                ae = mat_op.symv(alpha, e_past)
                bd = mat_op.symv(beta, d_past)
                for m in range(n):
                    rhs_acc[m] -= coeff_a * ae[m] + coeff_b * bd[m]
                for j in range(i):
                    lag = i - j
                    ta = mat_op.gemv(a_lags[lag - 1], e_cols[j])
                    tb = mat_op.gemv(b_lags[lag - 1], d_cols[j])
                    for m in range(n):
                        rhs_acc[m] -= coeff_a * ta[m] + coeff_b * tb[m]

            u_i = solver.solve(as_real_vector(rhs_acc))
            e_col = real_vector(n, 0.0)
            d_col = real_vector(n, 0.0)
            for m in range(n):
                result.weights[m, i] = u_i[m]
                e_col[m] = e_past[m] + u_i[m]
                d_col[m] = d_past[m] + u_i[m]
            e_cols.append(e_col)
            d_cols.append(d_col)

        return result
