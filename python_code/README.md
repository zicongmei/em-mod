# `python_code` — Object-Oriented Python 3 PEC TD-EFIE Improved MOD Solver

A standalone, from-scratch Object-Oriented Python 3 implementation of the **Improved Marching-on-in-Degree (MOD)** Time-Domain Electric Field Integral Equation (TD-EFIE) solver for Perfectly Electrically Conducting (PEC) structures, built directly from:

- Z. Mei, T. K. Sarkar, Y. Zhang, and M. Salazar-Palma, *"An Improved Marching-on-in-Degree Method Using a New Temporal Basis"*, IEEE Trans. Antennas Propag., 2011.
- Z. Mei, *"Solving Time Domain Scattering and Radiation Problems in a Marching-on-in-Degree Technique for Method of Moment"*, Ph.D. Dissertation, Syracuse University, May 2014 (Ch. 2–3, Appendices A–D).

Runs with **zero third-party dependencies** using only the Python 3 standard library, while cleanly supporting swappable optional `numpy`/`scipy` (LAPACK/BLAS) and `cupy` (CUDA cuSOLVER/cuBLAS) backends inside its separate `linalg` package.

## Package Layout

- `python_code/linalg/` — Separate swappable linear algebra package:
  - `config.py` — Single-file floating-point precision switch (`USE_SINGLE_PRECISION = False`, default IEEE-754 64-bit `double`).
  - `matrix.py` — Precision-aware `DenseMatrix` backed by IEEE-754 `array('d')` or `array('f')`.
  - `base.py` — Abstract `LinearSolver`, `MatrixOperator`, and runtime `BackendRegistry`.
  - `pure_python_backend.py` — Zero-dependency Cholesky + pivoted LU solver & GEMV/SYMV operator.
  - `numpy_scipy_backend.py` — Optional NumPy/SciPy (LAPACK/BLAS) backend.
  - `cupy_cuda_backend.py` — Optional CuPy GPU (cuSOLVER/cuBLAS) backend.
- `python_code/td_efie_mod/` — Core OOP EM-MOD domain package:
  - `geometry.py` — `Vec3`, `Triangle`, `WireSegment`, `ConductorMesh` (Gmsh `.msh` v2.2 & v4.1 ASCII-only loader/exporter with `$PhysicalNames` wire radius parsing, boundary-curve auto-filtering, and vertex welding).
  - `basis.py` — Polymorphic `SpatialBasis` hierarchy (`RwgEdgeBasis`, `WireTriangularBasis`, `WireSurfaceJunctionBasis` with exact KCL) and `BasisSpace`.
  - `laguerre.py` — `ThreeTermLaguerreBasis` (Eqs. 3.1–3.9, App. A Eq. A.15, App. B Eq. B.6 non-singular $L_{k-1}^{(1)}$ small-$R$ kernel, App. C Eq. C.33 `compute_optimal_scale`).
  - `kernels.py` — `WiltonTrianglePotential`, `ThinWirePotential`, `JunctionRayPotential`, and `GalerkinAssembler` (static $\alpha, \beta$ + symmetric fused retarded Green's history [Eqs. 3.19–3.24]).
  - `excitation.py` — Polymorphic `TemporalPulse` (6 waveforms) and `ExcitationSource` (`PlaneWaveSource`, `WireDeltaGapSource` enforcing wire/junction ports only).
  - `solver.py` — `ModOptions`, `BasisWeights` (weights-only output container), `TdEfieModSolver`.
  - `io.py`, `cli.py`, `__main__.py` — `.cfg` job runner and weights-only CSV / binary (`MODWGT01`) exporter.

## Precision Configuration (`double` by default)

Edit the single constant in `python_code/linalg/config.py`:

```python
USE_SINGLE_PRECISION: bool = False  # False = 64-bit double (default), True = 32-bit float
```

Or override at runtime via environment variable:

```bash
EM_USE_FLOAT=1 PYTHONPATH=python_code python3 -m unittest discover -s python_code/linalg/tests -v
```

## Running Tests & CLI

Run from the repository root:

```bash
# Standalone swappable linear algebra package tests (double & float32)
PYTHONPATH=python_code python3 -m unittest discover -s python_code/linalg/tests -v
EM_USE_FLOAT=1 PYTHONPATH=python_code python3 -m unittest discover -s python_code/linalg/tests -v

# Core math, basis KCL/SPD, fused-vs-Eq.(3.18) solver, and FD-MoM+IDFT physics tests
PYTHONPATH=python_code python3 -m unittest discover -s python_code/tests -v

# CLI on shared examples/ (all parameters live in the .cfg file)
PYTHONPATH=python_code python3 -m td_efie_mod examples/plate/planewave.cfg
PYTHONPATH=python_code python3 -m td_efie_mod --config examples/monopole_plate/wire_port.cfg
```
