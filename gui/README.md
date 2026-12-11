# `gui/` — Open-Source GUI Integrations for `em-mod`

Optional desktop GUI integrations for building/editing 3D PEC models and clicking **"Run EM Simulation"** directly against the `em-mod` C11, C++17, and Python solvers (all GPL-3.0 compatible):

| Directory | Host Application | License | Best For | Documentation |
| --- | --- | --- | --- | --- |
| [`gui/freeCAD/`](freeCAD/README.md) | **FreeCAD** (Workbench) | LGPL-2.0-or-later | Parametric 3D CAD design + automatic Gmsh triangle/quad meshing + `.FCStd` saved setups | [gui/freeCAD/README.md](freeCAD/README.md) |
| [`gui/SALOME/`](SALOME/README.md) | **SALOME** (Python Plugin) | LGPL-2.1 | CAD + interactive triangle/quad mesh editing (SMESH) + UNV→Gmsh bridge | [gui/SALOME/README.md](SALOME/README.md) |

Both integrations support all three `em-mod` solver families (`td_rwg`, `fd_rwg`, `fd_hob`), In-Core and Out-of-Core slab LU storage, optional MPI (`mpirun -np N`), memory/VRAM estimation (`estimate_resources.py`), and Gmsh 3D current/RCS visualization.
