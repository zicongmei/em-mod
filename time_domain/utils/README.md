# `utils/` — Post-Processing (Gmsh Display) & Resource Estimation Utilities

Pure Python 3 (zero third-party dependencies) companion utilities for `em-mod`. All tools are **config-file driven** (no solver/parameter override flags on the CLI) and work seamlessly with Laguerre weights CSV outputs from **`c_code`**, **`cpp_code`**, or **`python_code`**.

---

## 1. Current Distribution for Gmsh Display (`current_distribution.py`)

Computes PEC **surface current density $\mathbf{J}_s$ [A/m]** (including both RWG bases and connected wire-to-surface junction radial fans) on triangles and **thin-wire current $\mathbf{I}_w$ [A]** on wire segments, in either the **time domain** (`domain = time`) or **frequency domain** (`domain = frequency`, via exact analytical Laguerre Fourier transform).

Writes a self-contained **Gmsh `.msh` v2.2** file with `$ElementData` views (default: log-scale `dB` scalar color map with `log_dynamic_range_db = 60` and `include_vectors = false`; set `log_scale = false` for linear units, `log_floor_db` for a fixed floor, and `include_vectors = true` to also export 3D vector arrows) that opens directly in Gmsh:

```bash
python3 utils/current_distribution.py utils/configs/plate_current.cfg
gmsh /tmp/plate_current_dist.msh

python3 utils/current_distribution.py utils/configs/monopole_current.cfg
gmsh /tmp/monopole_current_dist.msh
```

---

## 2. 3D Scattering & Radiation Pattern for Gmsh Display (`scattering_pattern.py`)

Computes exact 3D far-field **bistatic RCS** ($\sigma$ in $\text{m}^2$ and dBsm for plane-wave illumination) or **antenna radiation pattern & Directivity** ($D$ in dBi for wire-port excitations), plus optional transient time-domain far-field waveforms $r\mathbf{E}^{\text{far}}(\hat{\mathbf{r}}, \tau)$.

Writes:
- A 3D deformed-balloon **Gmsh `.msh` v2.2** mesh with `$NodeData` views (`RCS (dBsm)` / `Directivity (dBi)`, `|E_far|`, `|E_theta|`, `|E_phi|`) and optional embedded PEC structure at the origin (`embed_mesh = true`), ready to open directly in Gmsh.
- A spherical-grid CSV (`out_csv`) for 2D polar/cut-plane plots.

```bash
python3 utils/scattering_pattern.py utils/configs/plate_scattering.cfg
gmsh /tmp/plate_scattering_pattern.msh

python3 utils/scattering_pattern.py utils/configs/monopole_radiation.cfg
gmsh /tmp/monopole_radiation_pattern.msh
```

---

## 3. Matrix Size & Memory Size Estimator (`estimate_resources.py`)

Computes exact unknown counts ($N_{\text{RWG}}, N_{\text{wire}}, N_{\text{junc}}$, total $N \times N$ matrix size), mesh resolution ($\lambda/10$ max frequency), Cholesky/marching FLOPs, and detailed RAM/VRAM requirements across `c_code`, `cpp_code`, `python_code`, CUDA GPU, and a comparison against naive non-fused MOD — in both **FP64 (`double`)** and **FP32 (`float`)**.

Works directly on **any solver `.cfg` file** (actual Gmsh `.msh`) OR a parametric what-if config:

```bash
# Exact matrix & memory estimate from an actual Gmsh .msh job config
python3 utils/estimate_resources.py examples/plate/planewave.cfg
python3 utils/estimate_resources.py examples/monopole_plate/wire_port.cfg
python3 utils/estimate_resources.py examples/boeing_737/planewave.cfg
python3 utils/estimate_resources.py examples/airbus_a380/planewave.cfg

# Parametric planning estimate (e.g., N = 10,000, I = 100)
python3 utils/estimate_resources.py utils/configs/estimate_parametric.cfg
```

---

## Running Utility Tests

```bash
python3 -m unittest discover -s utils/tests -v
```
