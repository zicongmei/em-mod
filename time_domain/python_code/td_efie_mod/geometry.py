"""PEC conductor geometry domain model: Vec3, Triangle, WireSegment, ConductorMesh."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple


class Vec3:
    """Immutable 3D Euclidean vector with Pythonic operator overloading."""

    __slots__ = ("x", "y", "z")

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __add__(self, other: Vec3) -> Vec3:
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3) -> Vec3:
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __neg__(self) -> Vec3:
        return Vec3(-self.x, -self.y, -self.z)

    def __mul__(self, scalar: float) -> Vec3:
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __rmul__(self, scalar: float) -> Vec3:
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __truediv__(self, scalar: float) -> Vec3:
        inv = 1.0 / scalar
        return Vec3(self.x * inv, self.y * inv, self.z * inv)

    def __matmul__(self, other: Vec3) -> float:
        """Dot product via Python matrix-multiply operator: a @ b."""
        return self.x * other.x + self.y * other.y + self.z * other.z

    def dot(self, other: Vec3) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vec3) -> Vec3:
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def norm_sq(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z

    def norm(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def distance_to(self, other: Vec3) -> float:
        dx = self.x - other.x
        dy = self.y - other.y
        dz = self.z - other.z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def normalized(self) -> Vec3:
        n = self.norm()
        if n == 0.0:
            raise ValueError("Cannot normalize a zero-length Vec3")
        return self / n

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def __repr__(self) -> str:
        return f"Vec3({self.x:.6g}, {self.y:.6g}, {self.z:.6g})"


@dataclass(frozen=True)
class Triangle:
    """Flat triangular PEC surface patch with precomputed geometric invariants."""

    tri_id: int
    vertex_ids: Tuple[int, int, int]
    vertices: Tuple[Vec3, Vec3, Vec3]
    area: float
    diameter: float
    centroid: Vec3
    normal: Vec3

    @classmethod
    def create(
        cls,
        tri_id: int,
        vids: Tuple[int, int, int],
        verts: Tuple[Vec3, Vec3, Vec3],
    ) -> Triangle:
        e01 = verts[1] - verts[0]
        e02 = verts[2] - verts[0]
        e12 = verts[2] - verts[1]
        nvec = e01.cross(e02)
        nlen = nvec.norm()
        if nlen <= 1e-15:
            raise ValueError("Degenerate zero-area triangle")
        return cls(
            tri_id=tri_id,
            vertex_ids=vids,
            vertices=verts,
            area=0.5 * nlen,
            diameter=max(e01.norm(), e02.norm(), e12.norm()),
            centroid=(verts[0] + verts[1] + verts[2]) / 3.0,
            normal=nvec / nlen,
        )

    def point_at_bary(self, l0: float, l1: float, l2: float) -> Vec3:
        v0, v1, v2 = self.vertices
        return Vec3(
            l0 * v0.x + l1 * v1.x + l2 * v2.x,
            l0 * v0.y + l1 * v1.y + l2 * v2.y,
            l0 * v0.z + l1 * v1.z + l2 * v2.z,
        )

    def interior_angle(self, local_idx: int) -> float:
        v = self.vertices[local_idx]
        a = (self.vertices[(local_idx + 1) % 3] - v).normalized()
        b = (self.vertices[(local_idx + 2) % 3] - v).normalized()
        c = max(-1.0, min(1.0, a.dot(b)))
        return math.acos(c)

    def local_index_of(self, global_vid: int) -> int:
        for k in range(3):
            if self.vertex_ids[k] == global_vid:
                return k
        return -1


@dataclass(frozen=True)
class WireSegment:
    """Straight thin-wire PEC segment with reduced-kernel radius a."""

    wire_id: int
    v0: int
    v1: int
    p0: Vec3
    p1: Vec3
    length: float
    radius: float
    midpoint: Vec3
    tangent: Vec3

    @classmethod
    def create(
        cls,
        wire_id: int,
        v0: int,
        v1: int,
        p0: Vec3,
        p1: Vec3,
        radius: float,
    ) -> WireSegment:
        d = p1 - p0
        length = d.norm()
        if length <= 1e-15:
            raise ValueError("Degenerate zero-length wire segment")
        if radius <= 0.0:
            raise ValueError("Wire radius must be positive")
        return cls(
            wire_id=wire_id,
            v0=v0,
            v1=v1,
            p0=p0,
            p1=p1,
            length=length,
            radius=float(radius),
            midpoint=0.5 * (p0 + p1),
            tangent=d / length,
        )

    def point_at_param(self, xi: float) -> Vec3:
        return Vec3(
            self.p0.x + xi * (self.p1.x - self.p0.x),
            self.p0.y + xi * (self.p1.y - self.p0.y),
            self.p0.z + xi * (self.p1.z - self.p0.z),
        )


_WIRE_KEYWORDS = ("wire", "dipole", "monopole", "helix", "rod", "antenna", "radius=", "r=")
_WIRE_RADIUS_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:radius|r)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)


@dataclass(frozen=True)
class _MshPhysicalGroup:
    """Metadata parsed from a Gmsh $PhysicalNames entry."""

    dim: int
    tag: int
    name: str
    wire_radius: Optional[float]
    is_explicit_wire: bool

    @classmethod
    def from_name(cls, dim: int, tag: int, name: str) -> _MshPhysicalGroup:
        if dim != 1:
            return cls(dim=dim, tag=tag, name=name, wire_radius=None, is_explicit_wire=False)
        lower = name.lower()
        explicit = any(kw in lower for kw in _WIRE_KEYWORDS)
        match = _WIRE_RADIUS_RE.search(lower)
        radius: Optional[float] = None
        if match is not None:
            val = float(match.group(1))
            if val > 0.0:
                radius = val
                explicit = True
        return cls(dim=dim, tag=tag, name=name, wire_radius=radius, is_explicit_wire=explicit)


class _GmshAsciiReader:
    """Object-oriented reader for Gmsh ASCII .msh files (versions 2.2 and 4.1)."""

    def __init__(self, path: Path, default_wire_radius: float) -> None:
        self._path = path
        self._default_radius = float(default_wire_radius) if default_wire_radius > 0.0 else 1e-3
        self._version_major: Optional[int] = None
        self._phys_1d: Dict[int, _MshPhysicalGroup] = {}
        self._curve_phys_tags: Dict[int, Tuple[int, ...]] = {}
        self._node_tag_to_vid: Dict[int, int] = {}
        self._candidate_wires: List[Tuple[int, int, Tuple[int, ...]]] = []

    def _next_line(self, it: Iterator[str]) -> str:
        for raw in it:
            stripped = raw.strip()
            if stripped:
                return stripped
        raise ValueError(f"Unexpected end of file while parsing Gmsh .msh: {self._path}")

    def _consume_until(self, it: Iterator[str], end_marker: str) -> None:
        for raw in it:
            if raw.strip().startswith(end_marker):
                return
        raise ValueError(f"Malformed Gmsh .msh file (missing {end_marker}): {self._path}")

    def _read_mesh_format(self, it: Iterator[str]) -> None:
        parts = self._next_line(it).split()
        if len(parts) < 2:
            raise ValueError(f"Invalid $MeshFormat header in {self._path}")
        version = float(parts[0])
        file_type = int(parts[1])
        if file_type != 0:
            raise ValueError(
                f"Binary Gmsh .msh files are not supported ({self._path}); "
                "export ASCII .msh (Mesh.Binary = 0)."
            )
        major = int(version)
        if major not in (2, 4):
            raise ValueError(
                f"Unsupported Gmsh .msh version {version:g} in {self._path} "
                "(supported: 2.2 and 4.1 ASCII)."
            )
        self._version_major = major
        self._consume_until(it, "$EndMeshFormat")

    def _read_physical_names(self, it: Iterator[str]) -> None:
        count = int(self._next_line(it).split()[0])
        for _ in range(count):
            line = self._next_line(it)
            tokens = line.split(None, 2)
            if len(tokens) < 2:
                raise ValueError(f"Invalid $PhysicalNames entry in {self._path}: {line!r}")
            dim = int(tokens[0])
            tag = int(tokens[1])
            name = ""
            if len(tokens) == 3:
                q1 = tokens[2].find('"')
                q2 = tokens[2].rfind('"')
                if q1 >= 0 and q2 > q1:
                    name = tokens[2][q1 + 1 : q2]
                else:
                    name = tokens[2].strip()
            if dim == 1:
                self._phys_1d[tag] = _MshPhysicalGroup.from_name(dim, tag, name)
        self._consume_until(it, "$EndPhysicalNames")

    def _read_entities_v4(self, it: Iterator[str]) -> None:
        n_pts, n_crv, n_srf, n_vol = (int(tok) for tok in self._next_line(it).split()[:4])
        for _ in range(n_pts):
            self._next_line(it)
        for _ in range(n_crv):
            parts = self._next_line(it).split()
            if len(parts) < 8:
                raise ValueError(f"Invalid curve entity in $Entities of {self._path}")
            entity_tag = int(parts[0])
            n_ptags = int(parts[7])
            ptags = tuple(int(parts[8 + k]) for k in range(n_ptags) if 8 + k < len(parts))
            if ptags:
                self._curve_phys_tags[entity_tag] = ptags
        for _ in range(n_srf + n_vol):
            self._next_line(it)
        self._consume_until(it, "$EndEntities")

    def _read_nodes(self, it: Iterator[str], mesh: ConductorMesh) -> None:
        if self._version_major == 2:
            num_nodes = int(self._next_line(it).split()[0])
            for _ in range(num_nodes):
                parts = self._next_line(it).split()
                if len(parts) < 4:
                    raise ValueError(f"Invalid v2.2 $Nodes line in {self._path}")
                ntag = int(parts[0])
                vid = mesh.add_vertex(Vec3(float(parts[1]), float(parts[2]), float(parts[3])))
                self._node_tag_to_vid[ntag] = vid
        elif self._version_major == 4:
            header = self._next_line(it).split()
            n_blocks = int(header[0])
            for _ in range(n_blocks):
                bparts = self._next_line(it).split()
                if len(bparts) < 4:
                    raise ValueError(f"Invalid v4.1 $Nodes block header in {self._path}")
                nb = int(bparts[3])
                btags = [int(self._next_line(it).split()[0]) for _ in range(nb)]
                for tag in btags:
                    cparts = self._next_line(it).split()
                    if len(cparts) < 3:
                        raise ValueError(f"Invalid v4.1 node coordinate line in {self._path}")
                    vid = mesh.add_vertex(Vec3(float(cparts[0]), float(cparts[1]), float(cparts[2])))
                    self._node_tag_to_vid[tag] = vid
        else:
            raise ValueError(f"$Nodes encountered before $MeshFormat in {self._path}")
        self._consume_until(it, "$EndNodes")

    def _lookup_vid(self, node_tag: int) -> int:
        try:
            return self._node_tag_to_vid[node_tag]
        except KeyError as exc:
            raise ValueError(f"Unknown Gmsh node tag {node_tag} in {self._path}") from exc

    def _read_elements(self, it: Iterator[str], mesh: ConductorMesh) -> None:
        if not self._node_tag_to_vid:
            raise ValueError(f"$Elements encountered before $Nodes in {self._path}")

        if self._version_major == 2:
            num_elems = int(self._next_line(it).split()[0])
            for _ in range(num_elems):
                parts = self._next_line(it).split()
                if len(parts) < 3:
                    raise ValueError(f"Invalid v2.2 $Elements line in {self._path}")
                elem_type = int(parts[1])
                ntags = int(parts[2])
                ptags = (int(parts[3]),) if ntags > 0 else ()
                node_start = 3 + ntags
                if elem_type == 2:
                    v0 = self._lookup_vid(int(parts[node_start]))
                    v1 = self._lookup_vid(int(parts[node_start + 1]))
                    v2 = self._lookup_vid(int(parts[node_start + 2]))
                    mesh.add_triangle(v0, v1, v2)
                elif elem_type == 3:
                    v0 = self._lookup_vid(int(parts[node_start]))
                    v1 = self._lookup_vid(int(parts[node_start + 1]))
                    v2 = self._lookup_vid(int(parts[node_start + 2]))
                    v3 = self._lookup_vid(int(parts[node_start + 3]))
                    mesh.add_triangle(v0, v1, v2)
                    mesh.add_triangle(v0, v2, v3)
                elif elem_type == 1:
                    v0 = self._lookup_vid(int(parts[node_start]))
                    v1 = self._lookup_vid(int(parts[node_start + 1]))
                    self._candidate_wires.append((v0, v1, ptags))
        elif self._version_major == 4:
            n_blocks = int(self._next_line(it).split()[0])
            for _ in range(n_blocks):
                bparts = self._next_line(it).split()
                if len(bparts) < 4:
                    raise ValueError(f"Invalid v4.1 $Elements block header in {self._path}")
                edim, etag, elem_type, nb = (
                    int(bparts[0]),
                    int(bparts[1]),
                    int(bparts[2]),
                    int(bparts[3]),
                )
                ptags = self._curve_phys_tags.get(etag, ()) if edim == 1 else ()
                for _ in range(nb):
                    eparts = self._next_line(it).split()
                    if elem_type == 2:
                        v0 = self._lookup_vid(int(eparts[1]))
                        v1 = self._lookup_vid(int(eparts[2]))
                        v2 = self._lookup_vid(int(eparts[3]))
                        mesh.add_triangle(v0, v1, v2)
                    elif elem_type == 3:
                        v0 = self._lookup_vid(int(eparts[1]))
                        v1 = self._lookup_vid(int(eparts[2]))
                        v2 = self._lookup_vid(int(eparts[3]))
                        v3 = self._lookup_vid(int(eparts[4]))
                        mesh.add_triangle(v0, v1, v2)
                        mesh.add_triangle(v0, v2, v3)
                    elif elem_type == 1:
                        v0 = self._lookup_vid(int(eparts[1]))
                        v1 = self._lookup_vid(int(eparts[2]))
                        self._candidate_wires.append((v0, v1, ptags))
        else:
            raise ValueError(f"$Elements encountered before $MeshFormat in {self._path}")

        self._consume_until(it, "$EndElements")

    def parse(self) -> ConductorMesh:
        if not self._path.is_file():
            raise FileNotFoundError(f"Gmsh mesh file not found: {self._path}")

        mesh = ConductorMesh()
        with self._path.open("r", encoding="utf-8") as fp:
            it = iter(fp)
            for raw in it:
                line = raw.strip()
                if not line:
                    continue
                if line == "$MeshFormat":
                    self._read_mesh_format(it)
                elif line == "$PhysicalNames":
                    self._read_physical_names(it)
                elif line == "$Entities":
                    self._read_entities_v4(it)
                elif line == "$Nodes":
                    self._read_nodes(it, mesh)
                elif line == "$Elements":
                    self._read_elements(it, mesh)
                elif line.startswith("$"):
                    sec_name = line[1:].split()[0]
                    self._consume_until(it, f"$End{sec_name}")

        if self._version_major is None:
            raise ValueError(
                f"File is not a valid Gmsh .msh mesh (missing $MeshFormat section): {self._path}"
            )

        # Auto-filter 1D surface boundary curves coinciding with triangle edges unless
        # explicitly tagged by a wire Physical Group.
        if self._candidate_wires:
            tri_edges: Set[Tuple[int, int]] = set()
            for tri in mesh.triangles:
                v0, v1, v2 = tri.vertex_ids
                for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                    tri_edges.add((a, b) if a < b else (b, a))

            for v0, v1, ptags in self._candidate_wires:
                seg_r = self._default_radius
                explicit_wire = False
                for ptag in ptags:
                    meta = self._phys_1d.get(ptag)
                    if meta is not None:
                        if meta.wire_radius is not None:
                            seg_r = meta.wire_radius
                        if meta.is_explicit_wire:
                            explicit_wire = True
                edge = (v0, v1) if v0 < v1 else (v1, v0)
                if not explicit_wire and edge in tri_edges:
                    continue
                mesh.add_wire(v0, v1, seg_r)

        mesh.weld_vertices()
        return mesh


class ConductorMesh:
    """Pre-existing PEC mesh containing triangular surface patches and/or thin wires."""

    def __init__(self) -> None:
        self.vertices: List[Vec3] = []
        self.triangles: List[Triangle] = []
        self.wires: List[WireSegment] = []

    def add_vertex(self, point: Vec3) -> int:
        self.vertices.append(point)
        return len(self.vertices) - 1

    def add_triangle(self, v0: int, v1: int, v2: int) -> int:
        tid = len(self.triangles)
        tri = Triangle.create(
            tid,
            (v0, v1, v2),
            (self.vertices[v0], self.vertices[v1], self.vertices[v2]),
        )
        self.triangles.append(tri)
        return tid

    def add_wire(self, v0: int, v1: int, radius: float) -> int:
        wid = len(self.wires)
        seg = WireSegment.create(wid, v0, v1, self.vertices[v0], self.vertices[v1], radius)
        self.wires.append(seg)
        return wid

    def weld_vertices(self, tolerance: float = 1e-9) -> None:
        tol_sq = tolerance * tolerance
        unique: List[Vec3] = []
        remap: List[int] = [0] * len(self.vertices)

        for i, v in enumerate(self.vertices):
            found = -1
            for j, u in enumerate(unique):
                dx = v.x - u.x
                dy = v.y - u.y
                dz = v.z - u.z
                if dx * dx + dy * dy + dz * dz <= tol_sq:
                    found = j
                    break
            if found < 0:
                found = len(unique)
                unique.append(v)
            remap[i] = found

        tri_vids = [(remap[t.vertex_ids[0]], remap[t.vertex_ids[1]], remap[t.vertex_ids[2]]) for t in self.triangles]
        wire_specs = [(remap[w.v0], remap[w.v1], w.radius) for w in self.wires]

        self.vertices = unique
        self.triangles = []
        self.wires = []
        for a, b, c in tri_vids:
            if a != b and b != c and c != a:
                self.add_triangle(a, b, c)
        for a, b, r in wire_specs:
            if a != b:
                self.add_wire(a, b, r)

    @classmethod
    def load_msh(cls, path: str | Path, default_wire_radius: float = 1e-3) -> ConductorMesh:
        """Load a pre-existing PEC mesh in Gmsh .msh format (v2.2 or v4.1 ASCII only)."""
        return _GmshAsciiReader(Path(path), default_wire_radius).parse()

    @classmethod
    def load(cls, path: str | Path, default_wire_radius: float = 1e-3) -> ConductorMesh:
        """Load a pre-existing PEC mesh (Gmsh .msh v2.2 or v4.1 ASCII only)."""
        return cls.load_msh(path, default_wire_radius=default_wire_radius)

    def save_msh(self, path: str | Path) -> None:
        """Export mesh to Gmsh .msh v2.2 ASCII format preserving triangles, wires, and wire radii."""
        out_path = Path(path)
        wire_radii: List[float] = []
        for seg in self.wires:
            if not any(abs(r - seg.radius) <= 1e-12 * (r + 1.0) for r in wire_radii):
                wire_radii.append(seg.radius)

        has_surf = len(self.triangles) > 0
        surf_ptag = len(wire_radii) + 1

        lines: List[str] = [
            "$MeshFormat",
            "2.2 0 8",
            "$EndMeshFormat",
            "$PhysicalNames",
            str(len(wire_radii) + (1 if has_surf else 0)),
        ]
        for idx, rad in enumerate(wire_radii, start=1):
            lines.append(f'1 {idx} "wire_r={rad:.15g}"')
        if has_surf:
            lines.append(f'2 {surf_ptag} "PEC_surface"')
        lines.append("$EndPhysicalNames")

        lines.append("$Nodes")
        lines.append(str(len(self.vertices)))
        for idx, v in enumerate(self.vertices, start=1):
            lines.append(f"{idx} {v.x:.15g} {v.y:.15g} {v.z:.15g}")
        lines.append("$EndNodes")

        lines.append("$Elements")
        lines.append(str(len(self.triangles) + len(self.wires)))
        eid = 1
        for tri in self.triangles:
            v0, v1, v2 = tri.vertex_ids
            lines.append(f"{eid} 2 2 {surf_ptag} 1 {v0 + 1} {v1 + 1} {v2 + 1}")
            eid += 1
        for seg in self.wires:
            ptag = 1
            for idx, rad in enumerate(wire_radii, start=1):
                if abs(rad - seg.radius) <= 1e-12 * (seg.radius + 1.0):
                    ptag = idx
                    break
            lines.append(f"{eid} 1 2 {ptag} {ptag} {seg.v0 + 1} {seg.v1 + 1}")
            eid += 1
        lines.append("$EndElements")

        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @classmethod
    def rectangular_plate(
        cls,
        width_x: float,
        length_y: float,
        nx: int,
        ny: int,
        z_plane: float = 0.0,
    ) -> ConductorMesh:
        mesh = cls()
        for j in range(ny + 1):
            y = -0.5 * length_y + length_y * j / ny
            for i in range(nx + 1):
                x = -0.5 * width_x + width_x * i / nx
                mesh.add_vertex(Vec3(x, y, z_plane))
        stride = nx + 1
        for j in range(ny):
            for i in range(nx):
                v00 = j * stride + i
                v10 = v00 + 1
                v01 = (j + 1) * stride + i
                v11 = v01 + 1
                mesh.add_triangle(v00, v10, v11)
                mesh.add_triangle(v00, v11, v01)
        return mesh

    @classmethod
    def bent_plates(
        cls,
        side_length: float,
        angle_degrees: float,
        n_hinge: int,
        n_wing: int,
    ) -> ConductorMesh:
        mesh = cls()
        rad = math.radians(angle_degrees)
        ca, sa = math.cos(rad), math.sin(rad)
        for j in range(n_wing + 1):
            u = side_length * j / n_wing
            for i in range(n_hinge + 1):
                x = side_length * i / n_hinge
                mesh.add_vertex(Vec3(x, u, 0.0))
        stride = n_hinge + 1
        w2_off = len(mesh.vertices)
        for j in range(1, n_wing + 1):
            u = side_length * j / n_wing
            for i in range(n_hinge + 1):
                x = side_length * i / n_hinge
                mesh.add_vertex(Vec3(x, u * ca, u * sa))

        def w1(i: int, j: int) -> int:
            return j * stride + i

        def w2(i: int, j: int) -> int:
            return i if j == 0 else w2_off + (j - 1) * stride + i

        for j in range(n_wing):
            for i in range(n_hinge):
                mesh.add_triangle(w1(i, j), w1(i + 1, j), w1(i + 1, j + 1))
                mesh.add_triangle(w1(i, j), w1(i + 1, j + 1), w1(i, j + 1))
                mesh.add_triangle(w2(i, j), w2(i + 1, j + 1), w2(i + 1, j))
                mesh.add_triangle(w2(i, j), w2(i, j + 1), w2(i + 1, j + 1))
        return mesh

    @classmethod
    def linear_dipole(
        cls,
        total_length: float,
        n_segments: int,
        wire_radius: float,
    ) -> ConductorMesh:
        mesh = cls()
        for i in range(n_segments + 1):
            z = -0.5 * total_length + total_length * i / n_segments
            mesh.add_vertex(Vec3(0.0, 0.0, z))
        for i in range(n_segments):
            mesh.add_wire(i, i + 1, wire_radius)
        return mesh

    @classmethod
    def monopole_on_plate(
        cls,
        plate_size: float,
        plate_grid: int,
        monopole_height: float,
        wire_segments: int,
        wire_radius: float,
    ) -> ConductorMesh:
        if plate_grid % 2 != 0:
            raise ValueError("plate_grid must be even so (0, 0, 0) is a mesh vertex")
        mesh = cls.rectangular_plate(plate_size, plate_size, plate_grid, plate_grid, 0.0)
        center_vid = (plate_grid // 2) * (plate_grid + 1) + (plate_grid // 2)
        prev = center_vid
        for k in range(1, wire_segments + 1):
            z = monopole_height * k / wire_segments
            curr = mesh.add_vertex(Vec3(0.0, 0.0, z))
            mesh.add_wire(prev, curr, wire_radius)
            prev = curr
        return mesh
