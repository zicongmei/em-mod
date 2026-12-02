"""Polymorphic spatial basis hierarchy: RWG, Thin-Wire Triangular, and Wire-to-Surface Junction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import math
from typing import Dict, List, Tuple

from td_efie_mod.geometry import ConductorMesh, Vec3


class BasisKind(Enum):
    RWG = "RWG"
    WIRE = "WIRE"
    JUNCTION = "JUNCTION"


class SpatialBasis(ABC):
    """Abstract spatial basis function f_n(r) on a PEC mesh."""

    def __init__(self, basis_id: int) -> None:
        self.basis_id = int(basis_id)

    @property
    @abstractmethod
    def kind(self) -> BasisKind:
        """Basis family tag."""

    @property
    @abstractmethod
    def is_wire_port_eligible(self) -> bool:
        """True iff a delta-gap voltage source may drive this basis (wire/junction only)."""

    @property
    @abstractmethod
    def reference_point(self) -> Vec3:
        """Geometric anchor location for reporting and port matching."""


class RwgEdgeBasis(SpatialBasis):
    """Rao-Wilton-Glisson surface edge basis on triangles T+ and T- [Ch. 2 Eqs. 2.12-2.15]."""

    def __init__(
        self,
        basis_id: int,
        tri_plus: int,
        tri_minus: int,
        edge_v0: int,
        edge_v1: int,
        free_plus: Vec3,
        free_minus: Vec3,
        edge_length: float,
        area_plus: float,
        area_minus: float,
        edge_midpoint: Vec3,
    ) -> None:
        super().__init__(basis_id)
        self.tri_plus = tri_plus
        self.tri_minus = tri_minus
        self.edge_v0 = edge_v0
        self.edge_v1 = edge_v1
        self.free_plus = free_plus
        self.free_minus = free_minus
        self.edge_length = edge_length
        self.scale_plus = +edge_length / (2.0 * area_plus)
        self.scale_minus = -edge_length / (2.0 * area_minus)
        self.div_plus = +edge_length / area_plus
        self.div_minus = -edge_length / area_minus
        self._midpoint = edge_midpoint

    @property
    def kind(self) -> BasisKind:
        return BasisKind.RWG

    @property
    def is_wire_port_eligible(self) -> bool:
        return False

    @property
    def reference_point(self) -> Vec3:
        return self._midpoint

    def free_vertex(self, is_plus: bool) -> Vec3:
        return self.free_plus if is_plus else self.free_minus

    def scale_on(self, is_plus: bool) -> float:
        return self.scale_plus if is_plus else self.scale_minus

    def eval_on(self, r: Vec3, is_plus: bool) -> Vec3:
        if is_plus:
            fv = self.free_plus
            sc = self.scale_plus
        else:
            fv = self.free_minus
            sc = self.scale_minus
        return Vec3(sc * (r.x - fv.x), sc * (r.y - fv.y), sc * (r.z - fv.z))

    def divergence_on(self, is_plus: bool) -> float:
        return self.div_plus if is_plus else self.div_minus


class WireTriangularBasis(SpatialBasis):
    """Piecewise triangular thin-wire basis spanning segments W+ and W- [Ch. 2 Eqs. 2.8-2.11]."""

    def __init__(
        self,
        basis_id: int,
        wire_plus: int,
        wire_minus: int,
        node_vid: int,
        node_pos: Vec3,
        far_plus: Vec3,
        far_minus: Vec3,
        len_plus: float,
        len_minus: float,
    ) -> None:
        super().__init__(basis_id)
        self.wire_plus = wire_plus
        self.wire_minus = wire_minus
        self.node_vid = node_vid
        self._node_pos = node_pos
        self.far_plus = far_plus
        self.far_minus = far_minus
        self.len_plus = len_plus
        self.len_minus = len_minus
        self.inv_len_plus = 1.0 / len_plus
        self.inv_len_minus = 1.0 / len_minus

    @property
    def kind(self) -> BasisKind:
        return BasisKind.WIRE

    @property
    def is_wire_port_eligible(self) -> bool:
        return True

    @property
    def reference_point(self) -> Vec3:
        return self._node_pos

    def eval_on(self, r: Vec3, is_plus: bool) -> Vec3:
        if is_plus:
            fp = self.far_plus
            s = self.inv_len_plus
            return Vec3((r.x - fp.x) * s, (r.y - fp.y) * s, (r.z - fp.z) * s)
        fm = self.far_minus
        s = self.inv_len_minus
        return Vec3((fm.x - r.x) * s, (fm.y - r.y) * s, (fm.z - r.z) * s)

    def divergence_on(self, is_plus: bool) -> float:
        return self.inv_len_plus if is_plus else -self.inv_len_minus


@dataclass(frozen=True)
class FanSector:
    """Single surface triangle belonging to a wire-to-surface attachment fan."""

    tri_id: int
    opp_v1: Vec3
    opp_v2: Vec3
    area: float
    angle: float


class WireSurfaceJunctionBasis(SpatialBasis):
    """Full connected KCL-preserving wire-to-surface attachment basis."""

    def __init__(
        self,
        basis_id: int,
        vertex_id: int,
        vertex_pos: Vec3,
        wire_id: int,
        wire_far_pos: Vec3,
        wire_length: float,
        wire_radius: float,
        fan: Sequence[FanSector],
    ) -> None:
        super().__init__(basis_id)
        self.vertex_id = vertex_id
        self.vertex_pos = vertex_pos
        self.wire_id = wire_id
        self.wire_far_pos = wire_far_pos
        self.wire_length = wire_length
        self.wire_radius = wire_radius
        self.fan: Tuple[FanSector, ...] = tuple(fan)
        self.total_angle = sum(sector.angle for sector in self.fan)
        if not self.fan or self.total_angle <= 0.0:
            raise ValueError("WireSurfaceJunctionBasis requires a non-empty surface fan")
        self._inv_wire_len = 1.0 / wire_length

    @property
    def kind(self) -> BasisKind:
        return BasisKind.JUNCTION

    @property
    def is_wire_port_eligible(self) -> bool:
        return True

    @property
    def reference_point(self) -> Vec3:
        return self.vertex_pos

    def eval_wire(self, r: Vec3) -> Vec3:
        fp = self.wire_far_pos
        s = self._inv_wire_len
        return Vec3((fp.x - r.x) * s, (fp.y - r.y) * s, (fp.z - r.z) * s)

    def divergence_wire(self) -> float:
        return -self._inv_wire_len

    def ray_vector(self, sector: FanSector, t: float) -> Vec3:
        v = self.vertex_pos
        omt = 1.0 - t
        return Vec3(
            omt * (sector.opp_v1.x - v.x) + t * (sector.opp_v2.x - v.x),
            omt * (sector.opp_v1.y - v.y) + t * (sector.opp_v2.y - v.y),
            omt * (sector.opp_v1.z - v.z) + t * (sector.opp_v2.z - v.z),
        )

    def surface_point(self, sector: FanSector, s: float, t: float) -> Vec3:
        q = self.ray_vector(sector, t)
        v = self.vertex_pos
        return Vec3(v.x + s * q.x, v.y + s * q.y, v.z + s * q.z)

    def eval_surface_dS(self, sector: FanSector, s: float, t: float) -> Vec3:
        q = self.ray_vector(sector, t)
        q2 = q.x * q.x + q.y * q.y + q.z * q.z
        coeff = -(2.0 * sector.area / self.total_angle) * (1.0 - s * s) / q2
        return Vec3(coeff * q.x, coeff * q.y, coeff * q.z)

    def divergence_surface_dS(self, sector: FanSector, s: float, t: float) -> float:
        q = self.ray_vector(sector, t)
        q2 = q.x * q.x + q.y * q.y + q.z * q.z
        return (4.0 * sector.area / self.total_angle) * s / q2


@dataclass(frozen=True)
class TriangleRwgRef:
    basis_id: int
    is_plus: bool


@dataclass(frozen=True)
class WireBasisRef:
    basis_id: int
    is_junction: bool
    is_plus: bool


class BasisSpace:
    """Complete spatial discretization built from a ConductorMesh."""

    def __init__(self, mesh: ConductorMesh) -> None:
        self.mesh = mesh
        self.bases: List[SpatialBasis] = []
        self.rwg_ids: List[int] = []
        self.wire_ids: List[int] = []
        self.junction_ids: List[int] = []
        self.tri_to_rwgs: List[List[TriangleRwgRef]] = [[] for _ in range(len(mesh.triangles))]
        self.wire_to_bases: List[List[WireBasisRef]] = [[] for _ in range(len(mesh.wires))]

        verts = mesh.vertices
        tris = mesh.triangles
        wires = mesh.wires

        # 1. Interior surface edges -> RWG bases
        edge_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for tri in tris:
            v = tri.vertex_ids
            for k in range(3):
                a, b = v[(k + 1) % 3], v[(k + 2) % 3]
                if a > b:
                    a, b = b, a
                edge_map.setdefault((a, b), []).append((tri.tri_id, v[k]))

        for (va, vb) in sorted(edge_map.keys()):
            inc = edge_map[(va, vb)]
            if len(inc) < 2:
                continue
            p0, p1 = verts[va], verts[vb]
            edge_len = p0.distance_to(p1)
            mid = 0.5 * (p0 + p1)
            t_plus, free_plus_vid = inc[0]
            for t_minus, free_minus_vid in inc[1:]:
                bid = len(self.bases)
                self.bases.append(
                    RwgEdgeBasis(
                        bid,
                        t_plus,
                        t_minus,
                        va,
                        vb,
                        verts[free_plus_vid],
                        verts[free_minus_vid],
                        edge_len,
                        tris[t_plus].area,
                        tris[t_minus].area,
                        mid,
                    )
                )
                self.rwg_ids.append(bid)
                self.tri_to_rwgs[t_plus].append(TriangleRwgRef(bid, True))
                self.tri_to_rwgs[t_minus].append(TriangleRwgRef(bid, False))

        # 2. Vertex incidence for triangles & wires
        vert_tris: List[List[int]] = [[] for _ in range(len(verts))]
        for tri in tris:
            for vid in tri.vertex_ids:
                vert_tris[vid].append(tri.tri_id)

        vert_wires: List[List[Tuple[int, int]]] = [[] for _ in range(len(verts))]
        for seg in wires:
            vert_wires[seg.v0].append((seg.wire_id, seg.v1))
            vert_wires[seg.v1].append((seg.wire_id, seg.v0))

        # 3. Pure interior wire nodes -> WireTriangularBasis
        for vid in range(len(verts)):
            if vert_tris[vid] or len(vert_wires[vid]) < 2:
                continue
            w_plus, far_plus = vert_wires[vid][0]
            for w_minus, far_minus in vert_wires[vid][1:]:
                bid = len(self.bases)
                self.bases.append(
                    WireTriangularBasis(
                        bid,
                        w_plus,
                        w_minus,
                        vid,
                        verts[vid],
                        verts[far_plus],
                        verts[far_minus],
                        wires[w_plus].length,
                        wires[w_minus].length,
                    )
                )
                self.wire_ids.append(bid)
                self.wire_to_bases[w_plus].append(WireBasisRef(bid, False, True))
                self.wire_to_bases[w_minus].append(WireBasisRef(bid, False, False))

        # 4. Connected wire-to-surface vertices -> WireSurfaceJunctionBasis
        for vid in range(len(verts)):
            if not vert_tris[vid] or not vert_wires[vid]:
                continue
            fan: List[FanSector] = []
            for tid in vert_tris[vid]:
                tri = tris[tid]
                loc = tri.local_index_of(vid)
                if loc < 0:
                    continue
                fan.append(
                    FanSector(
                        tri_id=tid,
                        opp_v1=tri.vertices[(loc + 1) % 3],
                        opp_v2=tri.vertices[(loc + 2) % 3],
                        area=tri.area,
                        angle=tri.interior_angle(loc),
                    )
                )
            for wid, far_vid in vert_wires[vid]:
                seg = wires[wid]
                bid = len(self.bases)
                self.bases.append(
                    WireSurfaceJunctionBasis(
                        bid,
                        vid,
                        verts[vid],
                        wid,
                        verts[far_vid],
                        seg.length,
                        seg.radius,
                        fan,
                    )
                )
                self.junction_ids.append(bid)
                self.wire_to_bases[wid].append(WireBasisRef(bid, True, False))

    def __len__(self) -> int:
        return len(self.bases)

    def find_nearest_wire_port(self, target_pos: Vec3) -> int:
        best_id = -1
        best_d2 = math.inf
        for b in self.bases:
            if not b.is_wire_port_eligible:
                continue
            p = b.reference_point
            d2 = (p.x - target_pos.x) ** 2 + (p.y - target_pos.y) ** 2 + (p.z - target_pos.z) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_id = b.basis_id
        if best_id < 0:
            raise RuntimeError(
                "No wire or wire-to-surface junction basis exists in this mesh for a voltage port"
            )
        return best_id
