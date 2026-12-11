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

## Toolbar & Menu Commands (`EM-MOD`)

| Command | Action |
| --- | --- |
| **New EM Simulation** | Creates an `EMModSimulation` object in the active FreeCAD document and opens the setup dialog |
| **Edit EM Setup** | Edits solver family, implementation, geometry source, excitation, meshing, OOC, and MPI settings |
| **Export & Mesh (Gmsh)** | Exports selected FreeCAD shape(s) to STEP (scaled `mm → m`) and meshes via `gmsh` into ASCII `.msh` v4.1 |
| **Run EM Simulation** | Runs meshing (if needed) → `em-mod` solver → optional TD post-processing with live logs and a **Stop** button |
| **Estimate Memory / VRAM** | Runs `time_domain/utils/estimate_resources.py` on the generated mesh and config |
| **View Results (Gmsh)** | Opens generated surface current (`current_dist.msh` / `fd_hob_current.msh`) and 3D RCS (`scattering_pattern.msh`) in Gmsh |

## Step-by-Step Usage

### Workflow A — Run on a New FreeCAD 3D CAD Model
1. Create or open a 3D PEC geometry in FreeCAD (e.g., a plate, box, or fuselage in **Part** / **Part Design**).
2. Switch to the **EM-MOD** workbench in the workbench dropdown.
3. Select your 3D object(s) in the viewport or tree and click **New EM Simulation**:
   - **Simulation tab:** pick **Solver Family** (`td_rwg`, `fd_rwg`, `fd_hob`), **Implementation** (`cpp`, `c`, or `python`), **Output Directory**, and **Geometry Source = Export Selected FreeCAD 3D Object(s) via Gmsh**.
   - **Excitation tab:** set plane-wave `k_dir`, `E0`, `r_ref` (or thin-wire `wire_port` position) and waveform/frequency sweep parameters.
   - **Meshing tab:** set `Target f_max [Hz]` for automatic `lambda/10` (RWG) or `lambda/3` (HOB) sizing, or enter an explicit max element size in meters.
   - **Solver & Post-Proc tab:** choose backend (`auto`/`cpu`/`lapack`/`cuda`), storage (`in_core`/`out_of_core`), optional MPI (`mpirun -np N`), and TD Gmsh post-processing views.
4. *(Optional)* Click **Export & Mesh (Gmsh)** and **Estimate Memory / VRAM** to verify element count and RAM/VRAM before solving.
5. Click **Run EM Simulation** and watch live progress in the log dialog (click **Stop** anytime to cancel).
6. Click **View Results (Gmsh)** to inspect the 3D surface current distribution and/or RCS balloon.
7. Save your FreeCAD file (`.FCStd`) — all simulation settings persist on the `EMModSimulation` tree item.

### Workflow B — Run on an Existing `em-mod` `.msh` File
1. Click **New EM Simulation** (or **Edit EM Setup**).
2. On the **Simulation** tab, set **Geometry Source = Use Existing Gmsh .msh File** and browse to any `.msh` file (e.g., `time_domain/examples/boeing_737/boeing_737.msh` or `freq_domain/hob/examples/airbus_a380/airbus_a380_quad.msh`).
3. Click **Run EM Simulation**.

## Troubleshooting

- **Blank 3D viewport over Remote Desktop / X11:** launch FreeCAD with `LIBGL_ALWAYS_SOFTWARE=1 freecad`.
- **"Solver Binary Not Built" error:** compile the selected solver first (e.g., `make -C time_domain/cpp_code -j"$(nproc)"`) or verify **em-mod Repo Root** in **Edit EM Setup**.
- **Uninstall:** `bash gui/freeCAD/install.sh --uninstall` (add `--flatpak` if installed for Flatpak).

## Running Core Unit Tests

The pure-Python core (`EMMod/core.py`) is decoupled from FreeCAD/Qt and can be tested standalone:

```bash
python3 -m unittest discover -s gui/freeCAD/tests -v
```
