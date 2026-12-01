"""Unit tests for RWG, Wire, and Wire-to-Surface Junction basis topology, KCL, SPD, and port guards."""

from __future__ import annotations

import unittest

from linalg import DenseMatrix, PurePythonSolver, SymmetryHint
from td_efie_mod.basis import BasisSpace, RwgEdgeBasis, WireSurfaceJunctionBasis, WireTriangularBasis
from td_efie_mod.constants import EPS0, MU0
from td_efie_mod.excitation import GaussianPulse, WireDeltaGapSource
from td_efie_mod.geometry import ConductorMesh
from td_efie_mod.kernels import GalerkinAssembler
from td_efie_mod.laguerre import ThreeTermLaguerreBasis
from td_efie_mod.quadrature import GaussLegendreRule


class TestSpatialBases(unittest.TestCase):
    def test_topology_and_kcl_neutrality(self) -> None:
        mesh = ConductorMesh.monopole_on_plate(1.0, 4, 0.5, 8, 0.002)
        space = BasisSpace(mesh)

        self.assertEqual(len(space.rwg_ids), 40)
        self.assertEqual(len(space.wire_ids), 7)
        self.assertEqual(len(space.junction_ids), 1)

        for bid in space.rwg_ids:
            rwg = space.bases[bid]
            assert isinstance(rwg, RwgEdgeBasis)
            q_tot = (
                rwg.divergence_on(True) * mesh.triangles[rwg.tri_plus].area
                + rwg.divergence_on(False) * mesh.triangles[rwg.tri_minus].area
            )
            self.assertAlmostEqual(q_tot, 0.0, places=12)

        for bid in space.wire_ids:
            wb = space.bases[bid]
            assert isinstance(wb, WireTriangularBasis)
            q_tot = wb.divergence_on(True) * wb.len_plus + wb.divergence_on(False) * wb.len_minus
            self.assertAlmostEqual(q_tot, 0.0, places=12)

        junc = space.bases[space.junction_ids[0]]
        assert isinstance(junc, WireSurfaceJunctionBasis)
        q_wire = junc.divergence_wire() * junc.wire_length
        self.assertAlmostEqual(q_wire, -1.0, places=13)

        gl = GaussLegendreRule(16)
        q_surf = 0.0
        for sector in junc.fan:
            for u, wu in zip(gl.nodes_01, gl.weights_01):
                s = u * u
                ds = 2.0 * u * wu
                for t_ang, wt in zip(gl.nodes_01, gl.weights_01):
                    q_surf += junc.divergence_surface_dS(sector, s, t_ang) * ds * wt
        self.assertAlmostEqual(q_surf, 1.0, places=10)
        self.assertAlmostEqual(q_wire + q_surf, 0.0, places=10)

    def test_combined_spd_and_voltage_port_guard(self) -> None:
        mesh = ConductorMesh.monopole_on_plate(1.0, 2, 0.5, 4, 0.002)
        space = BasisSpace(mesh)
        s = 1.0e9
        temporal = ThreeTermLaguerreBasis(s, 10)
        assembler = GalerkinAssembler(space, temporal)
        alpha, beta = assembler.assemble_static_matrices()

        n = len(space)
        ca = 0.25 * s * s * MU0
        cb = 1.0 / EPS0
        z = DenseMatrix(n, n, 0.0)
        for i in range(n):
            for j in range(n):
                self.assertAlmostEqual(alpha[i, j], alpha[j, i], places=12)
                self.assertAlmostEqual(beta[i, j], beta[j, i], places=12)
                z[i, j] = ca * alpha[i, j] + cb * beta[i, j]

        solver = PurePythonSolver()
        solver.factorize(z, SymmetryHint.SPD)
        self.assertTrue(solver.used_cholesky)

        pulse = GaussianPulse(1.0, 10e-9, 2e-9)
        bad_src = WireDeltaGapSource.at_basis(space.rwg_ids[0], pulse)
        with self.assertRaises(ValueError):
            bad_src.resolve_ports(space)

        good_src = WireDeltaGapSource.at_basis(space.junction_ids[0], pulse)
        resolved = good_src.resolve_ports(space)
        self.assertEqual(resolved, [(space.junction_ids[0], 1.0)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
