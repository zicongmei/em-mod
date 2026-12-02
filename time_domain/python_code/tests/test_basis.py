"""Unit tests for RWG, Wire, and Wire-to-Surface Junction basis topology, KCL, SPD, and port guards."""

from __future__ import annotations

from pathlib import Path
import tempfile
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

    def test_gmsh_msh_v2_v4_and_non_gmsh_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Gmsh v2.2 save & reload round-trip preserving topology & wire radius
            orig = ConductorMesh.monopole_on_plate(1.0, 4, 0.5, 6, 0.0025)
            p_v2 = tmp / "mono_v2.msh"
            orig.save_msh(p_v2)
            reloaded = ConductorMesh.load(p_v2, default_wire_radius=0.0005)
            bs_orig = BasisSpace(orig)
            bs_rel = BasisSpace(reloaded)
            self.assertEqual(len(bs_rel.rwg_ids), len(bs_orig.rwg_ids))
            self.assertEqual(len(bs_rel.wire_ids), len(bs_orig.wire_ids))
            self.assertEqual(len(bs_rel.junction_ids), len(bs_orig.junction_ids))
            self.assertAlmostEqual(reloaded.wires[0].radius, 0.0025, places=9)

            # 2. Gmsh v4.1 ASCII with non-contiguous node tags, untagged surface boundary
            #    curve (must be filtered out), and tagged 2-segment monopole wire (r=0.003).
            p_v4 = tmp / "mono_v41.msh"
            p_v4.write_text(
                "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
                "$PhysicalNames\n2\n"
                '1 10 "monopole_r=0.003"\n'
                '2 20 "PEC_plate"\n'
                "$EndPhysicalNames\n"
                "$Entities\n0 2 1 0\n"
                "1 0 0 0 1 0 0 0 0\n"
                "2 0 0 0 0 0 0.5 1 10 0\n"
                "1 0 0 0 1 1 0 1 20 0\n"
                "$EndEntities\n"
                "$Nodes\n2 6 10 60\n"
                "2 1 0 4\n10\n20\n30\n40\n"
                "0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
                "1 2 0 2\n50\n60\n"
                "0 0 0.25\n0 0 0.5\n"
                "$EndNodes\n"
                "$Elements\n3 5 1 5\n"
                "1 1 1 1\n1 10 20\n"
                "1 2 1 2\n2 10 50\n3 50 60\n"
                "2 1 2 2\n4 10 20 30\n5 10 30 40\n"
                "$EndElements\n",
                encoding="utf-8",
            )
            m4 = ConductorMesh.load(p_v4, default_wire_radius=0.001)
            self.assertEqual(len(m4.triangles), 2)
            self.assertEqual(len(m4.wires), 2)
            self.assertAlmostEqual(m4.wires[0].radius, 0.003, places=9)
            bs4 = BasisSpace(m4)
            self.assertEqual(len(bs4.rwg_ids), 1)
            self.assertEqual(len(bs4.wire_ids), 1)
            self.assertEqual(len(bs4.junction_ids), 1)

            # 3. Non-Gmsh input (e.g., Wavefront .obj) must be rejected
            p_obj = tmp / "not_gmsh.obj"
            p_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ConductorMesh.load(p_obj, default_wire_radius=0.001)

            # 4. Binary Gmsh .msh must be rejected with ValueError
            p_bin = tmp / "binary.msh"
            p_bin.write_text("$MeshFormat\n4.1 1 8\n$EndMeshFormat\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ConductorMesh.load(p_bin, default_wire_radius=0.001)


if __name__ == "__main__":
    unittest.main(verbosity=2)
