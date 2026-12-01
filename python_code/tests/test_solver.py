"""Tests verifying fused vs direct Eq. (3.18) marching, backend injection, and weights export."""

from __future__ import annotations

from array import array
import math
from pathlib import Path
import tempfile
import unittest

from linalg import (
    DenseMatrix,
    LinearSolver,
    PurePythonOperator,
    PurePythonSolver,
    SymmetryHint,
    is_single_precision,
)
from td_efie_mod.excitation import GaussianPulse, PlaneWaveSource, WireDeltaGapSource
from td_efie_mod.geometry import ConductorMesh, Vec3
from td_efie_mod.io import WeightsExporter
from td_efie_mod.kernels import QuadratureOptions
from td_efie_mod.solver import BasisWeights, ModOptions, TdEfieModSolver


def _rel_l2(a: BasisWeights, b: BasisWeights) -> float:
    err2 = 0.0
    ref2 = 0.0
    for n in range(a.num_bases):
        for i in range(a.num_degrees):
            da = a.weights[n, i]
            db = b.weights[n, i]
            err2 += (da - db) ** 2
            ref2 += db * db
    return math.sqrt(err2 / (ref2 + 1e-30))


class _InjectedCountingSolver(LinearSolver):
    def __init__(self) -> None:
        self._inner = PurePythonSolver()
        self.calls = 0

    @property
    def backend_name(self) -> str:
        return "injected_custom"

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    @property
    def used_cholesky(self) -> bool:
        return self._inner.used_cholesky

    def factorize(self, matrix: DenseMatrix, hint: SymmetryHint = SymmetryHint.SPD) -> None:
        self._inner.factorize(matrix, hint)

    def solve(self, rhs) -> array:
        self.calls += 1
        return self._inner.solve(rhs)


class TestModSolver(unittest.TestCase):
    def test_plate_fused_vs_direct_and_custom_backend(self) -> None:
        tol = 5e-4 if is_single_precision() else 1e-11
        mesh = ConductorMesh.rectangular_plate(0.6, 0.6, 2, 2)
        quad = QuadratureOptions(tri_far_points=3, tri_near_points=7, tri_self_points=7)
        opts = ModOptions(max_degree=12, scale_s=0.0, linear_backend="auto", quadrature=quad)
        pulse = GaussianPulse(1.0, 20e-9, 2e-9)
        pw = PlaneWaveSource(Vec3(0.0, 0.0, -1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), pulse)

        solver = TdEfieModSolver(mesh, opts)
        res_fused = solver.solve(pw)
        res_direct = solver.solve_direct_reference(pw)
        diff = _rel_l2(res_fused, res_direct)
        self.assertLess(diff, tol, f"Plate fused vs direct mismatch: {diff}")

        custom = _InjectedCountingSolver()
        custom_solver = TdEfieModSolver(mesh, opts, linear_solver=custom, matrix_operator=PurePythonOperator())
        res_custom = custom_solver.solve(pw)
        self.assertEqual(custom.calls, opts.max_degree + 1)
        self.assertEqual(res_custom.backend_name, "injected_custom")
        self.assertLess(_rel_l2(res_fused, res_custom), tol)

    def test_monopole_junction_fused_vs_direct_and_export(self) -> None:
        tol = 5e-4 if is_single_precision() else 1e-11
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
        opts = ModOptions(max_degree=10, scale_s=0.0, quadrature=quad)
        pulse = GaussianPulse(1.0, 10e-9, 1.5e-9)
        src = WireDeltaGapSource.at_position(Vec3(0.0, 0.0, 0.0), pulse, 1.0)

        solver = TdEfieModSolver(mesh, opts)
        res_fused = solver.solve(src)
        res_direct = solver.solve_direct_reference(src)
        diff = _rel_l2(res_fused, res_direct)
        self.assertLess(diff, tol, f"Monopole-junction fused vs direct mismatch: {diff}")

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_p = Path(tmpdir) / "weights.csv"
            bin_p = Path(tmpdir) / "weights.bin"
            t_p = Path(tmpdir) / "time.csv"
            WeightsExporter.write_laguerre_csv(csv_p, solver.space, res_fused)
            WeightsExporter.write_laguerre_binary(bin_p, res_fused)
            WeightsExporter.write_time_csv(t_p, solver.space, res_fused, [0.0, 5e-9, 10e-9])
            self.assertEqual(bin_p.read_bytes()[:8], b"MODWGT01")
            self.assertIn("JUNCTION", csv_p.read_text(encoding="utf-8"))
            self.assertIn("time_s", t_p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
