# `examples/` — Shared Gmsh `.msh` Geometries, Job Configs & Reference Outputs

Each example lives in its own subdirectory and is shared across all three solvers (`c_code/`, `cpp_code/`, `python_code/`) and post-processing utilities (`utils/`). Run all commands from the repository root.

| Example Subdirectory | Geometry | Elements & Unknowns | Job Config | Reference Outputs |
| --- | --- | --- | --- | --- |
| [`examples/plate/`](plate/README.md) | 0.6 m × 0.6 m PEC square plate | 25 verts, 32 tris (`N = 40` RWG) | `examples/plate/planewave.cfg` | `plate_weights_laguerre.csv`, `plate_weights_time.csv` |
| [`examples/monopole_plate/`](monopole_plate/README.md) | 0.5 m monopole ($a = 2\text{ mm}$) on 1.0 m × 1.0 m PEC plate | 33 verts, 32 tris, 8 wires (`N = 48`: 40 RWG, 7 WIRE, 1 JUNCTION) | `examples/monopole_plate/wire_port.cfg` | `monopole_weights_laguerre.csv`, `monopole_weights_time.csv` |
| [`examples/boeing_737/`](boeing_737/README.md) | Full-scale Boeing 737 PEC airframe (37.75 m × 35.73 m × 11.87 m, $\lambda/10$ @ 30 MHz) | 2,381 verts, 4,558 tris (`N = 6,760` RWG) | `examples/boeing_737/planewave.cfg` | *(run on multi-core CPU or CUDA GPU)* |
| [`examples/airbus_a380/`](airbus_a380/README.md) | Full-scale Airbus A380 PEC airframe (72.39 m × 78.82 m × 21.79 m, $\lambda/10$ @ 30 MHz) | 9,865 verts, 19,244 tris (`N = 28,642` RWG) | `examples/airbus_a380/planewave.cfg` | *(run on high-memory CPU or CUDA GPU)* |

### External Model Sources

- **Boeing 737 (`examples/boeing_737/boeing_737.msh`):** converted via Gmsh from https://github.com/amvlab/aircraft-models/blob/main/models/B737_nologo.glb (raw: https://raw.githubusercontent.com/amvlab/aircraft-models/main/models/B737_nologo.glb), licensed under CC BY 4.0 (see [`examples/boeing_737/README.md`](boeing_737/README.md) for full details).
- **Airbus A380 (`examples/airbus_a380/airbus_a380.msh`):** converted via Gmsh from https://github.com/amvlab/aircraft-models/blob/main/models/A380_nologo.glb (raw: https://raw.githubusercontent.com/amvlab/aircraft-models/main/models/A380_nologo.glb), licensed under CC BY 4.0 (see [`examples/airbus_a380/README.md`](airbus_a380/README.md) for full details).
