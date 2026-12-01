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
  - Ready-to-edit Gmsh CAD source scripts (`examples/*.geo`) are provided to regenerate or refine meshes via `gmsh -2 -format msh41`.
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

| Directory | Language & Paradigm | Separate Linear Algebra Package | Single-File Precision Switch (`double` default) |
| --- | --- | --- | --- |
| [`c_code/`](c_code/README.md) | Procedural C11 + OpenMP | `c_code/packages/linsolve/` (CPU, LAPACK/BLAS, CUDA, custom vtable) | `c_code/packages/linsolve/include/em_ls_precision.h` (`EM_USE_FLOAT 0`) |
| [`cpp_code/`](cpp_code/README.md) | From-scratch Object-Oriented C++17 + OpenMP | `cpp_code/linalg/` (`LinearSolver` & `MatrixOperator` ABCs, `BackendRegistry`, CPU, LAPACK, CUDA) | `cpp_code/linalg/include/linalg/precision.hpp` (`LINALG_USE_FLOAT 0`) |
| [`python_code/`](python_code/README.md) | From-scratch Object-Oriented Python 3 (zero required third-party deps) | `python_code/linalg/` (`LinearSolver` & `MatrixOperator` ABCs, `BackendRegistry`, pure Python, optional NumPy/SciPy & CuPy CUDA) | `python_code/linalg/config.py` (`USE_SINGLE_PRECISION = False`) |
| `examples/` | Shared Gmsh meshes, CAD scripts, configs, and reference weight CSVs | `plate.msh`, `plate.geo`, `monopole_plate.msh`, `monopole_plate.geo`, `planewave_template.cfg`, `wire_port_template.cfg`, `plate_weights_laguerre.csv`, `plate_weights_time.csv`, `monopole_weights_laguerre.csv`, `monopole_weights_time.csv` | — |
| [`utils/`](utils/README.md) | Python 3 post-processing & planning utilities (zero third-party deps) | `current_distribution.py` (Gmsh `$ElementData`), `scattering_pattern.py` (Gmsh 3D balloon `$NodeData` RCS & Directivity), `estimate_resources.py` (matrix size & RAM/VRAM estimator) | — |

---

## Quick Start

All mesh (`Gmsh .msh`), excitation, solver (`max_degree`, `scale_s`, `solver`, `threads`, `verbose`), and output parameters are specified strictly in a `.cfg` file (no parameter override flags on the CLI).

### 1. C11 (`c_code/`)

```bash
make -C c_code -j8 test
make -C c_code PRECISION=float test
./c_code/build/em_mod examples/planewave_template.cfg
```

### 2. Object-Oriented C++17 (`cpp_code/`)

```bash
make -C cpp_code -j8 test
make -C cpp_code PRECISION=float test
./cpp_code/build/em_mod_cpp examples/wire_port_template.cfg
```

### 3. Object-Oriented Python 3 (`python_code/`)

```bash
PYTHONPATH=python_code python3 -m unittest discover -s python_code/linalg/tests -v
EM_USE_FLOAT=1 PYTHONPATH=python_code python3 -m unittest discover -s python_code/linalg/tests -v
PYTHONPATH=python_code python3 -m unittest discover -s python_code/tests -v
PYTHONPATH=python_code python3 -m td_efie_mod examples/planewave_template.cfg
```
