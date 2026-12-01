# `cpp_code` — Object-Oriented C++17 PEC TD-EFIE Improved MOD Solver

A standalone, from-scratch Object-Oriented C++17 implementation of the **Improved Marching-on-in-Degree (MOD)** Time-Domain Electric Field Integral Equation (TD-EFIE) solver for Perfectly Electrically Conducting (PEC) structures, derived directly from:

- Z. Mei, T. K. Sarkar, Y. Zhang, and M. Salazar-Palma, *"An Improved Marching-on-in-Degree Method Using a New Temporal Basis"*, IEEE Trans. Antennas Propag., 2011.
- Z. Mei, *"Solving Time Domain Scattering and Radiation Problems in a Marching-on-in-Degree Technique for Method of Moment"*, Ph.D. Dissertation, Syracuse University, May 2014 (Ch. 2–3, Appendices A–D).

## Scope & Architecture

- **PEC structures only** loaded exclusively from **Gmsh `.msh`** ASCII meshes (**v2.2** and **v4.1**), supporting `$PhysicalNames` wire radii (e.g., `"wire_r=0.002"`) and automatic filtering of untagged surface-boundary 1D curves.
- **Unified polymorphic spatial basis hierarchy (`SpatialBasis`)**:
  - `RwgBasis` — Rao–Wilton–Glisson surface edge bases (Ch. 2 Eqs. 2.12–2.15).
  - `WireTriangularBasis` — Piecewise triangular thin-wire bases (Ch. 2 Eqs. 2.8–2.11).
  - `WireSurfaceJunctionBasis` — Full connected KCL-preserving wire-to-surface attachment bases (wire half-segment + radial surface fan with analytical ray singularity extraction).
- **Polymorphic excitation hierarchy (`ExcitationSource` & `TemporalPulse`)**:
  - `PlaneWaveSource` and `WireDeltaGapSource` (strictly restricted to thin-wire interior nodes and wire-to-surface junctions; RWG surface edges are rejected).
  - `GaussianPulse`, `LightMeterGaussianPulse` (Eqs. 3.34–3.35), `GaussianDerivativePulse`, `ModulatedGaussianPulse`, `TriangularPulse`, and `TabulatedSplinePulse` (e.g., T-pulse).
- **Improved 3-term Laguerre temporal basis (`ThreeTermLaguerreBasis`)**:
  - Hertz vector potential expansion with fused retarded Green's history assembly (Eqs. 3.19–3.24), cancellation-free generalized Laguerre $L_{k-1}^{(1)}$ small-$R$ kernel (App. B Eq. B.6), and automatic Appendix C optimum scaling $s_{\text{opt}} = \sqrt{4 m_2 / m_1}$ (Eq. C.33).
- **Output:** Basis function expansion weights **only** (Laguerre coefficients $u_{n,i}$ in CSV/binary and optional reconstructed current weights $I_n(t)$). Far-field / visualization post-processing is kept external.
- **Separate swappable linear algebra package (`cpp_code/linalg/`)**:
  - Abstract `linalg::LinearSolver` and `linalg::MatrixOperator` interfaces with `linalg::BackendRegistry`.
  - Built-in `CpuLinearSolver` (Cholesky + LU), `LapackLinearSolver` (`dpotrf`/`spotrf` + `dgetrf`/`sgetrf` + BLAS), optional `CudaLinearSolver` (`cuSOLVER`/`cuBLAS`), plus runtime registration or direct dependency injection of custom user backends.

## Precision Configuration (`double` by default)

Edit the single macro in `linalg/include/linalg/precision.hpp`:

```cpp
#define LINALG_USE_FLOAT 0  // 0 = double (64-bit, default), 1 = float (32-bit)
```

Or override at build time without modifying headers:

```bash
make PRECISION=float test
```

## Build & Test

```bash
cd cpp_code
make -j8 all                 # Build build/em_mod_cpp (default double + LAPACK + OpenMP)
make -j8 test                # Run linalg, math, basis, solver, and 5 FD-MoM+IDFT physics benchmarks
make PRECISION=float test    # Verify single precision (float32)
make USE_LAPACK=0 all        # Build with pure C++ CPU solver only (zero external BLAS/LAPACK deps)
make USE_CUDA=1 all          # Enable CUDA cuSOLVER/cuBLAS backend (requires nvcc + CUDA toolkit)
make sanitize                # AddressSanitizer + UndefinedBehaviorSanitizer checks
```

## CLI Usage

All mesh (`Gmsh .msh`), excitation, solver (`max_degree`, `scale_s`, `solver`, `threads`, `verbose`), and output parameters are configured inside a `.cfg` file. Run from the repository root using shared `examples/`:

```bash
./cpp_code/build/em_mod_cpp examples/plate/planewave.cfg
./cpp_code/build/em_mod_cpp --config examples/monopole_plate/wire_port.cfg
```
