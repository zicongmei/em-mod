# `em-mod` — PEC TD-EFIE Improved Marching-on-in-Degree (MOD) Solver

Three independent implementations (**C11**, **Object-Oriented C++17**, and **Object-Oriented Python 3**) of the **Improved Marching-on-in-Degree (MOD)** Time-Domain Electric Field Integral Equation (TD-EFIE) solver for **Perfectly Electrically Conducting (PEC)** structures, based on:

- Z. Mei, T. K. Sarkar, Y. Zhang, and M. Salazar-Palma, *"An Improved Marching-on-in-Degree Method Using a New Temporal Basis"*, IEEE Trans. Antennas Propag., 2011.
- Z. Mei, *"Solving Time Domain Scattering and Radiation Problems in a Marching-on-in-Degree Technique for Method of Moment"*, Ph.D. Dissertation, Syracuse University, May 2014 (Chapters 2–3, Appendices A–D).
- B.-H. Jung, Z. Mei, and T. K. Sarkar, *"Transient Analysis of Arbitrarily Shaped Conducting Structures Using Marching-on-in-Degree"*, PIER Vol. 118, 2011.

## Shared Capabilities Across All Three Implementations

- **PEC structures only**, loaded exclusively from **Gmsh `.msh`** ASCII meshes (**v2.2** and **v4.1**):
  - Triangles (`elemType = 2`) and quads (`elemType = 3`, auto-split into 2 triangles) form PEC surfaces; 1D line elements (`elemType = 1`) form thin wires.
  - Per-wire radii can be encoded directly in 1D `$PhysicalNames` (e.g., `Physical Curve("wire_r=0.002")`), falling back to `--wire-radius` / `wire_radius`.
  - Surface-boundary 1D curves emitted by Gmsh along triangle edges are automatically ignored unless tagged in an explicit wire physical group (`wire`, `dipole`, `monopole`, `helix`, `rod`, `antenna`, `r=`, `radius=`).
  - Ready-to-edit Gmsh CAD source scripts (`examples/*/*.geo`) are provided to regenerate or refine meshes via `gmsh -2 -format msh41`.
- **Unified spatial basis discretization**:
  - Rao–Wilton–Glisson (**RWG**) surface edge basis functions (Ch. 2 Eqs. 2.12–2.15).
  - **Piecewise triangular** thin-wire basis functions with reduced kernel $R_a = \sqrt{|\mathbf{r} - \mathbf{r}'|^2 + a^2}$ (Ch. 2 Eqs. 2.8–2.11).
  - **Full connected wire-to-surface attachment junction** basis functions enforcing exact Kirchhoff's Current Law (KCL) and charge neutrality between attached wires and surrounding surface triangle fans.
- **Excitations (strictly enforced)**:
  - Transient **plane wave** illumination, OR
  - **Delta-gap voltage source on thin wires / wire-to-surface junctions only** (surface RWG ports are rejected).
  - Waveforms: Gaussian, light-meter Gaussian (Eqs. 3.34–3.35), differentiated Gaussian, modulated Gaussian, triangular, and cubic-spline tabulated pulses (e.g., T-pulse).
- **Improved 3-term Associated Laguerre temporal basis**:
  - Hertz vector potential expansion with fused retarded Green's function assembly (Mei 2011 Eqs. 14–17; Ch. 3 Eqs. 3.19–3.24), cancellation-free generalized Laguerre $L_{k-1}^{(1)}$ small-$R$ kernel (App. B Eq. B.6), and automatic Appendix C optimum scaling factor $s_{\text{opt}} = \sqrt{4 m_2 / m_1}$ (Eq. C.33).
- **Weights-only outputs**: exports Laguerre expansion coefficients $u_{n,i}$ (CSV & binary) and optional reconstructed time-domain basis current weights $I_n(t)$ (CSV). Far-field scattering pattern computation and visualization are kept external.
- **Separate, swappable linear algebra package** in each language (CPU, LAPACK/BLAS, optional CUDA, plus runtime registration of custom user backends).
- **Single-file precision configuration (`double` by default, switchable to `float`)**.

---

## Repository Layout

All time-domain solvers, shared Gmsh examples, and post-processing utilities live under [`time_domain/`](time_domain/README.md):

| Directory | Language & Paradigm | Separate Linear Algebra Package | Single-File Precision Switch (`double` default) |
| --- | --- | --- | --- |
| [`time_domain/c_code/`](time_domain/c_code/README.md) | Procedural C11 + OpenMP | `time_domain/c_code/packages/linsolve/` (CPU, LAPACK/BLAS, CUDA, custom vtable) | `time_domain/c_code/packages/linsolve/include/em_ls_precision.h` (`EM_USE_FLOAT 0`) |
| [`time_domain/cpp_code/`](time_domain/cpp_code/README.md) | From-scratch Object-Oriented C++17 + OpenMP | `time_domain/cpp_code/linalg/` (`LinearSolver` & `MatrixOperator` ABCs, `BackendRegistry`, CPU, LAPACK, CUDA) | `time_domain/cpp_code/linalg/include/linalg/precision.hpp` (`LINALG_USE_FLOAT 0`) |
| [`time_domain/python_code/`](time_domain/python_code/README.md) | From-scratch Object-Oriented Python 3 (zero required third-party deps) | `time_domain/python_code/linalg/` (`LinearSolver` & `MatrixOperator` ABCs, `BackendRegistry`, pure Python, optional NumPy/SciPy & CuPy CUDA) | `time_domain/python_code/linalg/config.py` (`USE_SINGLE_PRECISION = False`) |
| [`time_domain/examples/`](time_domain/examples/README.md) | Shared Gmsh meshes, CAD scripts, configs, and reference weight CSVs (one subdir per example) | `examples/plate/`, `examples/monopole_plate/`, `examples/boeing_737/`, `examples/airbus_a380/` | — |
| [`time_domain/utils/`](time_domain/utils/README.md) | Python 3 post-processing & planning utilities (zero third-party deps) | `current_distribution.py` (Gmsh `$ElementData`), `scattering_pattern.py` (Gmsh 3D balloon `$NodeData` RCS & Directivity), `estimate_resources.py` (matrix size & RAM/VRAM estimator) | — |
| [`freq_domain/rwg/`](freq_domain/rwg/README.md) | C11 (`c_code/`) & Object-Oriented C++17 (`cpp_code/`) Frequency-Domain EFIE MoM (RWG + Wire + Junction) + FT comparison tool | Single-node CPU/LAPACK, CUDA GPU matrix filling, and multi-GPU MPI + NCCL + `cuSOLVERMp` (`CUDA_C_64F`/`CUDA_C_32F`) | `freq_domain/rwg/c_code/include/em_precision.h` / `cpp_code/include/fd_em/precision.hpp` (`EM_USE_FLOAT 0`) |
| [`freq_domain/hob/`](freq_domain/hob/README.md) | C11 (`c_code/`) & Object-Oriented C++17 (`cpp_code/`) Frequency-Domain EFIE MoM with Sarkar Higher-Order Basis Functions (bilinear quads) | Single-node CPU/LAPACK, CUDA GPU matrix filling, multi-GPU MPI + NCCL + `cuSOLVERMp`, and Out-of-Core left-looking slab LU | `freq_domain/hob/c_code/include/hob_precision.h` / `cpp_code/include/hob_em/precision.hpp` (`EM_USE_FLOAT 0`) |
| [`cluster/`](cluster/README.md) | Multi-VM GCP GPU cluster provisioning (Terraform + bash scripts) | OpenMPI + NCCL + `cuSOLVERMp` VM bootstrap, passwordless MPI SSH setup, and `mpirun` launcher | — |
| [`gui/`](gui/README.md) | Optional desktop GUI integrations ([`gui/freeCAD/`](gui/freeCAD/README.md) Workbench & [`gui/SALOME/`](gui/SALOME/README.md) Plugin) | CAD/mesh export → Gmsh `.msh`, one-click "Run EM Simulation", resource estimation, and Gmsh result viewing | — |

---

## Quick Start

All mesh (`Gmsh .msh`), excitation, solver (`max_degree`, `scale_s`, `solver`, `threads`, `verbose`), and output parameters are specified strictly in a `.cfg` file (no parameter override flags on the CLI). Run commands from `time_domain/`:

```bash
cd time_domain
```

### 1. C11 (`time_domain/c_code/`)

```bash
make -C c_code -j8 test
make -C c_code PRECISION=float test
./c_code/build/em_mod examples/plate/planewave.cfg
```

### 2. Object-Oriented C++17 (`time_domain/cpp_code/`)

```bash
make -C cpp_code -j8 test
make -C cpp_code PRECISION=float test
./cpp_code/build/em_mod_cpp examples/monopole_plate/wire_port.cfg
```

### 3. Object-Oriented Python 3 (`time_domain/python_code/`)

```bash
PYTHONPATH=python_code python3 -m unittest discover -s python_code/linalg/tests -v
EM_USE_FLOAT=1 PYTHONPATH=python_code python3 -m unittest discover -s python_code/linalg/tests -v
PYTHONPATH=python_code python3 -m unittest discover -s python_code/tests -v
PYTHONPATH=python_code python3 -m td_efie_mod examples/plate/planewave.cfg
```

---

## Performance Benchmarks

### Single-GPU Baseline — Boeing 737 (30 MHz, CPU Assembly + GPU March)

Measured on [`time_domain/examples/boeing_737/planewave.cfg`](time_domain/examples/boeing_737/planewave.cfg) (`4,558` triangles, **`N = 6,760` RWG unknowns**, `I = 80` Laguerre degrees, IEEE-754 `double` / FP64, 3-tier `16/7/3` quadrature, `solver = cuda`, including CSV output of Laguerre weights and 201 time samples):

| Solver | Hardware | `assemble_Z` | `factorize` | `omega` | `march` | **Total Wall** | Peak / Avg GPU Util | Peak VRAM | Peak Host RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **C11** (`c_code`) | NVIDIA Tesla T4 (`n1-standard-4`, 4 vCPUs) | 9.36 s | 1.24 s | 1.40 s | 142.59 s | **2m 35.8s** (`155.8 s`) | 100% / 91.0% | 1,463 MiB | 1,354 MiB |
| **C++17** (`cpp_code`) | NVIDIA Tesla T4 (`n1-standard-4`, 4 vCPUs) | 15.24 s | 2.00 s | 4.94 s | 139.96 s | **2m 43.5s** (`163.5 s`) | 100% / 85.4% | 1,455 MiB | 1,711 MiB |
| **Python 3** (`python_code`, CuPy) | NVIDIA Tesla T4 (`n1-standard-4`, 4 vCPUs) | 13.02 s | 1.53 s | 1.86 s | 144.85 s | **2m 48.1s** (`168.1 s`) | 100% / 88.6% | 2,265 MiB | 3,065 MiB |
| **C11** (`c_code`) | NVIDIA L4 (`g2-standard-4`, 4 vCPUs) | 9.79 s | 0.75 s | 1.37 s | 77.79 s | **1m 30.9s** (`90.9 s`) | 100% / 85.1% | 1,552 MiB | 1,375 MiB |

### Multi-GPU C11 vs C++17 Comparison — 2× Tesla T4 (GPU Assembly + MPI + NCCL + `cuSOLVERMp` + Out-of-Core)

Measured head-to-head on a 2-node GPU cluster (**2× `n1-standard-8`**, **1× NVIDIA Tesla T4 (15 GiB VRAM)** + **375 GiB Local NVMe** per node, 2 MPI ranks, IEEE-754 `double` / FP64, CUDA GPU matrix filling enabled):

#### Frequency-Domain Solvers (`em_fd` vs `em_fd_cpp`, `em_hob` vs `em_hob_cpp`)

| Benchmark | Unknowns (`N`) / Dense `Z` | Storage Mode (Peak VRAM / GPU) | Metric | C11 | C++17 | C++ vs C | `rel_L2(C++ vs C)` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **FD RWG In-Core**<br>Airbus A380, 30 MHz | `28,642` (`12.23 GiB`) | In-Core (~47.5%) | `assemble`<br>`solve`<br>**`wall`** | `7.02 s`<br>`140.38 s`<br>**`148.35 s`** | `6.91 s`<br>`141.42 s`<br>**`149.30 s`** | `1.02×` faster<br>`-0.7%`<br>**`-0.6%`** | `3.19e-13` |
| **FD HOB In-Core**<br>Airbus A380, `order = 3`, 30 MHz | `38,694` (`22.31 GiB`) | In-Core (~82.9%) | `assemble`<br>`solve`<br>**`wall`** | `7.08 s`<br>`339.66 s`<br>**`347.68 s`** | `7.00 s`<br>`339.54 s`<br>**`347.46 s`** | `1.01×` faster<br>`+0.04%`<br>**`+0.06%`** | `1.20e-12` |
| **FD HOB Out-of-Core**<br>Airbus A380, `order = 3`, 30 MHz | `51,024` (`38.79 GiB` > 2×T4 VRAM) | OOC **4 slabs** (`B = 15,360`, 48.4%) | `assemble`<br>`solve` (`ooc_io`)<br>**`wall`** | `19.77 s`<br>`875.70 s` (`54.57 s`)<br>**`897.25 s`** | `19.45 s`<br>`872.55 s` (`52.02 s`)<br>**`898.03 s`** | `1.02×` faster<br>`+0.4%`<br>**`-0.09%`** | `1.46e-11` |

#### Time-Domain RWG Solver (`em_mod` vs `em_mod_cpp`)

| Benchmark | Unknowns (`N`, `I`) / Matrices | Storage Mode (Peak VRAM / GPU) | Phase | C11 | C++17 | C++ vs C |
| --- | --- | --- | --- | ---: | ---: | ---: |
| **TD RWG In-Core**<br>Boeing 737, 30 MHz | `N = 6,760`, `I = 80` | In-Core (~9.8%) | `assemble_Z`<br>`factorize`<br>`omega`<br>`march`<br>**Phase Sum** | `0.99 s`<br>`1.67 s`<br>`2.53 s`<br>`91.67 s`<br>**`96.87 s`** | `0.53 s`<br>`1.87 s`<br>`9.59 s`<br>`93.95 s`<br>**`105.94 s`** | **`1.86×` faster**<br>`-11.5%`<br>`3.79×` slower<br>`-2.5%`<br>**`-9.4%`** |
| **TD RWG Out-of-Core (1-slab)**<br>Airbus A380, 30 MHz | `N = 28,642`, `I = 20` (`18.34 GiB`) | OOC 1 slab (`B = 28,642`, 26.8%) | `assemble_Z`<br>`factorize`<br>`omega`<br>`march` (`ooc_io`)<br>**Phase Sum** | `12.05 s`<br>`48.85 s`<br>`2.11 s`<br>`172.75 s` (`61.15 s`)<br>**`235.75 s`** | `5.58 s`<br>`49.87 s`<br>`11.42 s`<br>`174.88 s` (`63.74 s`)<br>**`241.74 s`** | **`2.16×` faster**<br>`-2.1%`<br>`5.41×` slower<br>`-1.2%`<br>**`-2.5%`** |
| **TD RWG Out-of-Core (4-slab)**<br>Airbus A380, 30 MHz | `N = 28,642`, `I = 20` (`18.34 GiB`) | OOC **4 slabs** (`B = 7,680`, 11.6%) | `assemble_Z`<br>`factorize`<br>`omega`<br>`march` (`ooc_io`)<br>**Phase Sum** | `10.10 s`<br>`51.08 s`<br>`2.03 s`<br>`173.48 s` (`63.73 s`)<br>**`236.68 s`** | `5.84 s`<br>`52.85 s`<br>`11.86 s`<br>`177.49 s` (`64.97 s`)<br>**`248.04 s`** | **`1.73×` faster**<br>`-3.5%`<br>`5.85×` slower<br>`-2.3%`<br>**`-4.8%`** |

**Notes:**
- **Frequency-domain parity:** C++17 matches C11 within **±0.1%–0.6%** end-to-end across in-core (`28.6k` RWG, `38.7k` HOB) and 4-slab Out-of-Core (`51,024`-unknown, `38.79 GiB` HOB) solves with identical peak VRAM and `rel_L2 = 3.2e-13 .. 1.5e-11`.
- **Time-domain GPU assembly speedup:** GPU matrix filling reduces Boeing 737 `assemble_Z` from `9.36 s` (C) / `15.24 s` (C++) on CPU down to `0.99 s` (C) / `0.53 s` (C++) on 2× T4. C++17 is **1.73×–2.16× faster** than C11 in `assemble_Z` because its `std::map`-ordered RWG basis indices preserve spatial locality (improving GPU L2 atomic cache hit rate and rank column filtering).
- **Time-domain `omega` excitation RHS:** C++17 uses a fixed 64-panel `[0, t_end]` Laguerre projection per quadrature point (`9.6–11.9 s`), whereas C11 integrates over the pulse support window `[t_min, t_max]` with adaptive panels (`2.0–2.5 s`).
- **Time-domain accuracy verification:** 4-slab vs 1-slab OOC internal consistency is `rel_L2 = 2.40e-10` (C++) and `3.47e-10` (C); C++ vs C cross-check at `deg = 0` with identical `quad_tri_near = 25` agrees to `rel_L2 = 6.03e-12` across all `6,760` Boeing 737 edges.
