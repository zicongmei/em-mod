"""PEC conductor geometry domain model: Vec3, Triangle, WireSegment, ConductorMesh."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import List, Sequence, Tuple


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


def _parse_obj_index(token: str, num_verts: int) -> int:
    idx = int(token.split("/", 1)[0])
    return (num_verts + idx) if idx < 0 else (idx - 1)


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
    def load(cls, path: str | Path, default_wire_radius: float = 1e-3) -> ConductorMesh:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Mesh file not found: {p}")

        mesh = cls()
        ext = p.suffix.lower()
        text_lines = p.read_text(encoding="utf-8").splitlines()

        if ext in (".geo", ".tri"):
            data_lines = [ln.strip() for ln in text_lines if ln.strip() and not ln.strip().startswith("#")]
            header = data_lines[0].split()
            nv, nt = int(header[0]), int(header[1])
            nw = int(header[2]) if len(header) >= 3 else 0
            cursor = 1
            for _ in range(nv):
                x, y, z = (float(tok) for tok in data_lines[cursor].split()[:3])
                mesh.add_vertex(Vec3(x, y, z))
                cursor += 1
            for _ in range(nt):
                a, b, c = (int(tok) for tok in data_lines[cursor].split()[:3])
                mesh.add_triangle(a, b, c)
                cursor += 1
            for _ in range(nw):
                parts = data_lines[cursor].split()
                r = float(parts[2]) if len(parts) >= 3 else default_wire_radius
                mesh.add_wire(int(parts[0]), int(parts[1]), r)
                cursor += 1
            mesh.weld_vertices()
            return mesh

        # Wavefront .obj supporting v / f / l and `# wire_radius <r>` comments
        active_radius = default_wire_radius
        for raw in text_lines:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                parts = line[1:].strip().split()
                if len(parts) >= 2 and parts[0] == "wire_radius":
                    val = float(parts[1])
                    if val > 0.0:
                        active_radius = val
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                mesh.add_vertex(Vec3(float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "f" and len(parts) >= 4:
                poly = [_parse_obj_index(tok, len(mesh.vertices)) for tok in parts[1:]]
                for k in range(1, len(poly) - 1):
                    mesh.add_triangle(poly[0], poly[k], poly[k + 1])
            elif tag == "l" and len(parts) >= 3:
                chain = [_parse_obj_index(tok, len(mesh.vertices)) for tok in parts[1:]]
                for k in range(len(chain) - 1):
                    mesh.add_wire(chain[k], chain[k + 1], active_radius)

        mesh.weld_vertices()
        return mesh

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
