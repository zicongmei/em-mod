# EM-MOD SALOME Plugin (`gui/SALOME/`)

A native **SALOME Python Plugin** (LGPL-2.1 / GPL-3.0 compatible) that integrates the `em-mod` PEC EFIE Method of Moments solvers into SALOME under **Tools → Plugins → EM-MOD**, allowing you to build or edit CAD & quad/triangle meshes in SALOME and click **"Run EM Simulation"** directly from the GUI.

## Features

- **Supports all 3 `em-mod` solver families** (C11, C++17, and TD Python):
  - **Time-Domain RWG (MOD)** (`em_mod` / `em_mod_cpp` / `td_efie_mod`) — In-Core & Out-of-Core, plane wave & thin-wire delta-gap ports, plus automatic Gmsh surface current and 3D RCS/radiation post-processing.
  - **Frequency-Domain RWG** (`em_fd` / `em_fd_cpp`) — single frequency or frequency sweep.
  - **Frequency-Domain Sarkar HOB** (`em_hob` / `em_hob_cpp`) — quad-only meshes from SALOME's Mesh module (`order = 1..4`), In-Core & Out-of-Core, direct `fd_hob_current.msh` output.
- **Seamless SALOME SMESH → Gmsh `.msh` v4.1 bridge:** exports the selected SMESH mesh to UNV (`ExportUNV`) and converts it via `gmsh` to ASCII `.msh` v4.1 (preserving triangles, quads, and 1D wire segments, with optional unit scaling such as `0.001` for mm → m), or uses an existing `.msh` file directly.
- **Non-blocking execution:** runs UNV→Gmsh conversion, `em-mod` (locally or via `mpirun -np N`), and post-processing inside a `QProcess` dialog with live stdout/stderr streaming and a **Stop** button.
- **Qt version compatibility:** automatically adapts to `qtsalome`, `PyQt5` (SALOME 9.x), `PySide6`, or `PySide2`.

## Prerequisites

1. **SALOME** (Linux Universal package from [salome-platform.org](https://www.salome-platform.org/)).
2. **Gmsh** (used for UNV → ASCII `.msh` v4.1 conversion and optional result display):
   ```bash
   sudo apt install -y gmsh
   ```
3. **Build at least one `em-mod` solver binary:**
   ```bash
   make -C time_domain/cpp_code -j"$(nproc)"
   make -C freq_domain/rwg/cpp_code -j"$(nproc)"
   make -C freq_domain/hob/cpp_code -j"$(nproc)"
   ```

## Installation

Choose either method:

- **Option A — Install symlinks into `~/.config/salome/Plugins` (recommended):**
  ```bash
  bash gui/SALOME/install.sh
  ```
  *(Use `bash gui/SALOME/install.sh --uninstall` to remove.)*
- **Option B — Launch SALOME directly via `SALOME_PLUGINS_PATH` (no install needed):**
  ```bash
  SALOME_PLUGINS_PATH="$(pwd)/gui/SALOME" /path/to/SALOME-*/salome
  ```

## Plugin Menu Actions (`Tools → Plugins → EM-MOD`)

| Menu Action | Description |
| --- | --- |
| **Configure & Run Simulation...** | Opens the tabbed setup dialog with **Save Setup** and **Run EM Simulation** buttons |
| **Run Last Simulation** | Re-runs the last saved configuration (`~/.config/salome/em_mod_last_config.json`) on the selected mesh |
| **Export Selected Mesh to Gmsh (`.msh`)** | Exports the selected SMESH mesh via `ExportUNV` and converts it to ASCII `.msh` v4.1 using `gmsh` |
| **Estimate Memory & VRAM** | Runs `time_domain/utils/estimate_resources.py` on the exported mesh and current setup |
| **View Results (Gmsh)** | Opens generated surface current (`current_dist.msh` / `fd_hob_current.msh`) and 3D RCS (`scattering_pattern.msh`) in Gmsh |

## Step-by-Step Usage

### Workflow A — Build or Edit a Mesh in SALOME and Run `em-mod`
1. Launch SALOME (`./salome`, or `./mesa_salome` over Remote Desktop / software OpenGL).
2. Create or import your CAD geometry in **SHAPER** / **Geometry**, then switch to the **Mesh** module to generate or edit your surface mesh:
   - Use **triangles** (or quads) for **TD RWG** / **FD RWG**.
   - Use **quads only** (e.g., *Quadrangle (Mapping)* or *Netgen 2D* with quads enabled) for **FD HOB**.
   - *(Optional)* To edit an existing `em-mod` `.msh` in SALOME, convert it first with `gmsh model.msh -save -format unv -o model.unv` and import via **File → Import → UNV file** in SALOME's Mesh module.
3. Select your computed mesh in SALOME's **Object Browser**.
4. Open **Tools → Plugins → EM-MOD → Configure & Run Simulation...**:
   - **Simulation tab:** pick **Solver Family** (`td_rwg`, `fd_rwg`, `fd_hob`), **Implementation** (`cpp`, `c`, or `python`), **Output Directory**, and **Mesh Source = Export Selected SALOME Mesh**.
   - **Excitation tab:** set plane-wave `k_dir`, `E0`, `r_ref` (or thin-wire `wire_port`) and waveform / frequency sweep settings.
   - **Mesh Conversion tab:** set **Coordinate Scale to Meters** (`1.0` if your SALOME model is in meters, `0.001` if in millimeters).
   - **Solver & Post-Proc tab:** select backend (`auto`/`cpu`/`lapack`/`cuda`), storage (`in_core`/`out_of_core`), optional MPI (`mpirun -np N`), and TD Gmsh post-processing.
5. Click **Run EM Simulation** — watch live output in the log dialog (click **Stop** anytime to cancel).
6. Open **Tools → Plugins → EM-MOD → View Results (Gmsh)** to inspect the 3D current distribution and/or RCS balloon.

### Workflow B — Run Directly on an Existing `.msh` File
1. Open **Tools → Plugins → EM-MOD → Configure & Run Simulation...**.
2. Set **Mesh Source = Use Existing Gmsh .msh File** and browse to your `.msh` file.
3. Click **Run EM Simulation**.

## Troubleshooting

- **OpenGL / blank viewport over Remote Desktop:** launch SALOME with `./mesa_salome`.
- **Plugin menu does not appear:** verify symlinks exist in `~/.config/salome/Plugins/` (`ls -la ~/.config/salome/Plugins/`) or launch with `SALOME_PLUGINS_PATH="$(pwd)/gui/SALOME" ./salome`.
- **"Solver Binary Not Built" error:** compile the selected solver first (e.g., `make -C time_domain/cpp_code -j"$(nproc)"`) or set **em-mod Repo Root** in the Simulation tab.
- **Uninstall:** `bash gui/SALOME/install.sh --uninstall`.

## Running Core Unit Tests

The pure-Python core (`emmod_salome/core.py`) can be tested standalone without launching SALOME:

```bash
python3 -m unittest discover -s gui/SALOME/tests -v
```
