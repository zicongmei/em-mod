# EM-MOD FreeCAD Workbench (`gui/freeCAD/`)

A native **FreeCAD Workbench** (LGPL/GPL-3.0 compatible) that integrates the `em-mod` PEC EFIE Method of Moments solvers directly into FreeCAD so you can design or edit 3D PEC models and click **"Run EM Simulation"** from the GUI.

## Features

- **Supports all 3 `em-mod` solver families** (C11, C++17, and TD Python):
  - **Time-Domain RWG (MOD)** (`em_mod` / `em_mod_cpp` / `td_efie_mod`) — In-Core & Out-of-Core, plane wave & thin-wire delta-gap ports, plus automatic Gmsh surface current and 3D RCS/radiation post-processing.
  - **Frequency-Domain RWG** (`em_fd` / `em_fd_cpp`) — single frequency or frequency sweep.
  - **Frequency-Domain Sarkar HOB** (`em_hob` / `em_hob_cpp`) — automatic Gmsh all-quad recombination (`order = 1..4`), In-Core & Out-of-Core, direct `fd_hob_current.msh` output.
- **FreeCAD → Gmsh meshing:** exports selected 3D FreeCAD shapes (automatically scaled from FreeCAD `mm` to SI `m`) to STEP and meshes them via `gmsh` into ASCII `.msh` v4.1 (triangles for RWG, all-quads for HOB), or lets you point directly at an existing `.msh` file.
- **Non-blocking execution:** runs Gmsh, `em-mod` (locally or via `mpirun -np N`), and post-processing in a `QProcess` dialog with live stdout/stderr streaming and a **Stop** button.
- **Saved inside `.FCStd`:** simulation parameters are stored on an `EMModSimulation` object in the FreeCAD document tree.
- **One-click resource estimation & visualization:** runs `estimate_resources.py` and opens generated `.msh` current / 3D RCS views in Gmsh.

## Prerequisites

1. **FreeCAD** (0.20, 0.21, or 1.0+):
   ```bash
   sudo apt install -y freecad gmsh
   ```
   *(Or use the official FreeCAD `.AppImage` / Flatpak from [freecad.org](https://www.freecad.org/).)*
2. **Build at least one `em-mod` solver binary** (e.g., C++17 or C11):
   ```bash
   make -C time_domain/cpp_code -j"$(nproc)"
   make -C freq_domain/rwg/cpp_code -j"$(nproc)"
   make -C freq_domain/hob/cpp_code -j"$(nproc)"
   ```

## Installation

Symlink `gui/freeCAD/EMMod` into your FreeCAD `Mod/` directory using the provided installer:

```bash
# Standard Linux FreeCAD (~/.local/share/FreeCAD/Mod/EMMod)
bash gui/freeCAD/install.sh

# Flatpak FreeCAD
bash gui/freeCAD/install.sh --flatpak
```

Then restart FreeCAD and select **EM-MOD** from the workbench dropdown.

## Quick Workflow in FreeCAD

1. Create or open a 3D PEC geometry in FreeCAD (e.g., a plate or fuselage in **Part** / **Part Design**).
2. Switch to the **EM-MOD** workbench.
3. Click **New EM Simulation** (creates an `EMModSimulation` tree item and opens the setup dialog):
   - Choose **Solver Family** (`td_rwg`, `fd_rwg`, `fd_hob`) and **Implementation** (`cpp`, `c`, or `python`).
   - Select **Geometry Source** (selected FreeCAD 3D object(s) or an existing `.msh` file).
   - Configure **Excitation**, **Meshing** (auto `lambda/10` or explicit max size), and **Solver & Post-Proc** (In-Core / Out-of-Core / MPI).
4. *(Optional)* Click **Export & Mesh (Gmsh)** and **Estimate Memory / VRAM** to verify element count and RAM/VRAM before solving.
5. Click **Run EM Simulation** to mesh, solve, and post-process with live log output.
6. Click **View Results (Gmsh)** to open the surface current map and/or 3D RCS balloon directly in Gmsh.

## Running Core Unit Tests

The pure-Python core (`EMMod/core.py`) is decoupled from FreeCAD/Qt and can be tested standalone:

```bash
python3 -m unittest discover -s gui/freeCAD/tests -v
```
