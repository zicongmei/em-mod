# `examples/` — Shared Gmsh `.msh` Geometries, Job Configs & Reference Outputs

All solvers (`c_code/`, `cpp_code/`, `python_code/`) and post-processing utilities (`utils/`) share these Gmsh `.msh` meshes and `.cfg` job files.

---

## Meshes & Configs

| Mesh File | Geometry | Elements & Unknowns | Ready-to-Run Config | Reference Weight CSVs |
| --- | --- | --- | --- | --- |
| `plate.msh` (`plate.geo`) | 0.6 m × 0.6 m PEC square plate | 25 verts, 32 tris (`N = 40` RWG) | `planewave_template.cfg` | `plate_weights_laguerre.csv`, `plate_weights_time.csv` |
| `monopole_plate.msh` (`monopole_plate.geo`) | 0.5 m thin-wire monopole ($a = 2\text{ mm}$) on 1.0 m × 1.0 m PEC plate | 33 verts, 32 tris, 8 wires (`N = 48`: 40 RWG, 7 WIRE, 1 JUNCTION) | `wire_port_template.cfg` | `monopole_weights_laguerre.csv`, `monopole_weights_time.csv` |
| `boeing_737.msh` | Full-scale Boeing 737 PEC airframe (37.87 m L × 35.74 m span × 11.88 m H) | 1,419 verts, 2,670 tris (`N = 3,946` RWG) | `boeing_737_planewave.cfg` | *(run on GPU / high-core machine)* |

---

## Boeing 737 Model Provenance & License

- **Original Model File URL:** https://github.com/amvlab/aircraft-models/blob/main/models/B737_nologo.glb
- **Direct Raw Download URL:** https://raw.githubusercontent.com/amvlab/aircraft-models/main/models/B737_nologo.glb
- **Source Repository:** https://github.com/amvlab/aircraft-models
- **Original License:** Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/ (Copyright (c) 2026 `amvlab`).
- **Conversion to Gmsh (`boeing_737.msh`):**
  1. Extracted the single triangle mesh from `B737_nologo.glb` (applying the glTF node scale `0.01` and rotation), converted from glTF Y-up to standard aerospace Z-up coordinates (`+X` nose, `±Y` wingspan, `+Z` vertical tail fin).
  2. Loaded into **Gmsh 4.15.2** via STL import with `Coherence Mesh` (welding coincident vertices), tagged `Physical Surface("PEC_Boeing_737")`, and exported as **Gmsh MSH 4.1 ASCII** (`Mesh.Binary = 0`).
  3. Verified with `gmsh examples/boeing_737.msh -check` (0 errors, 0 warnings, 0 degenerate triangles).

You can inspect the mesh directly in Gmsh:

```bash
gmsh examples/boeing_737.msh
```

Or estimate its matrix dimensions and memory footprint before solving:

```bash
python3 utils/estimate_resources.py examples/boeing_737_planewave.cfg
```
