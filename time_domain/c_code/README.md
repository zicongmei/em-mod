# em-mod: C11 Improved Marching-on-in-Degree (MOD) TD-EFIE Solver

A standalone C11 implementation of the **Improved Marching-on-in-Degree (MOD)** Time-Domain Electric Field Integral Equation (TD-EFIE) solver for perfectly conducting (PEC) structures discretized with **triangular surface patches (RWG)**, **thin-wire segments (piecewise triangular)**, and **connected wire-to-surface attachment junctions**.

Implements the 3-term associated Laguerre temporal basis and fused Green's function assembly from:
- Z. Mei, Y. Zhang, T. K. Sarkar, B. H. Jung, A. García-Lampérez, and M. Salazar-Palma, *"An Improved Marching-on-in-Degree Method Using a New Temporal Basis"*, IEEE Trans. Antennas Propag., 2011.
- Z. Mei, *"Solving Time Domain Scattering and Radiation Problems in a Marching-on-in-Degree Technique for Method of Moment"*, Ph.D. Dissertation, Syracuse University, 2014.

## Architecture

- **`packages/linsolve/` (`libem_linsolve.a`):** Independent, swappable column-major dense linear algebra package supporting:
  - `cpu`: Pure-C OpenMP Cholesky / pivoted LU fallback (zero dependencies)
  - `lapack`: System LAPACK / BLAS (`dpotrf_`/`dpotrs_`/`dsymv_` in double, `spotrf_`/`spotrs_`/`ssymv_` in float)
  - `cuda`: NVIDIA cuSOLVER / cuBLAS (`backend_cuda.cu`, build with `USE_CUDA=1`)
  - `custom`: Runtime pluggable `em_ls_backend_ops_t` vtable (e.g., ScaLAPACK / MKL / MAGMA)
- **`src/` & `include/` (`libemmod.a` + `em_mod`):**
  - Input mesh format: **Gmsh `.msh` (v2.2 and v4.1 ASCII only)** with `$PhysicalNames` wire-radius support (e.g., `"wire_r=0.002"`) and automatic filtering of untagged surface-boundary 1D curves.
  - Unified spatial basis: RWG surface edges, thin-wire interior nodes, and Kirchhoff-conserving wire-to-surface radial attachment rings (integrated in graded Duffy polar coordinates).
  - Analytical $1/R$ singularity extraction for triangles (Wilton et al., 1984) and thin wires (closed-form reduced kernel), plus distance-adaptive quadrature (Dunavant + Gauss-Jacobi/Legendre conical rules).
  - Excitations: incident plane wave (illuminating all RWG, wire, and junction bases) or delta-gap voltage sources on wire nodes / wire-to-surface junctions.
  - Output: basis function weights only (Laguerre coefficients $u_{n,i}$ in CSV/binary and optional reconstructed time-domain current weights $I_n(t)$).

## Configurable Floating-Point Precision (`double` / `float`)

Precision is controlled from a **single header setting** (`EM_USE_FLOAT`) in `packages/linsolve/include/em_ls_precision.h` (mirrored as `em_real_t` by `include/em_precision.h`):

```c
#ifndef EM_USE_FLOAT
#define EM_USE_FLOAT 0   /* 0 = double (FP64, default), 1 = float (FP32) */
#endif
```

- **Header toggle:** Edit `#define EM_USE_FLOAT 0` -> `1` in `packages/linsolve/include/em_ls_precision.h` and run `make` (both `libem_linsolve.a` and `em-mod` rebuild automatically).
- **Build-flag override (without editing headers):**
  ```bash
  make clean && make PRECISION=float test
  make clean && make PRECISION=double test
  ```
- Switching precision automatically updates all geometry, quadrature, Laguerre recurrence thresholds, matrix assembly, LAPACK/cuSOLVER/cuBLAS API dispatch (`d*`/`D*` vs `s*`/`S*`), and binary output metadata (`real_bytes` = 4 or 8).

## Build & Test

```bash
# Build linsolve + em_mod CLI (double precision default, auto-detects LAPACK/BLAS)
make

# Run standalone linsolve tests + full EM-MOD unit, equivalence & physics tests
make test

# Build and test in single precision (float)
make clean && make PRECISION=float test

# Build with pure-C CPU solver only (no LAPACK)
make clean && make USE_LAPACK=0 test

# Build with CUDA cuSOLVER/cuBLAS enabled (on a machine with nvcc)
make clean && make USE_CUDA=1

# Build with Multi-VM / Multi-GPU MPI + NCCL + cuSOLVERMp enabled
make clean && make USE_CUDA=1 USE_MPI=1 all build/test_mpi

# Run AddressSanitizer + UndefinedBehaviorSanitizer checks
make sanitize
```

## Multi-VM / Multi-GPU Execution (`USE_MPI=1 USE_CUDA=1`)

When built with `USE_CUDA=1 USE_MPI=1`, `c_code` distributes the dense matrices (`Z`, `alpha`, `beta`) in 2D block-cyclic layout across all MPI ranks (`N^2 / P` per GPU, zero full `N x N` allocation on any VM), factorizes and solves `Z` via NVIDIA `cuSOLVERMp` (`cusolverMpPotrf`/`cusolverMpPotrs` over NCCL), and splits GPU retarded marching cyclically across all GPUs:

```bash
# Ubuntu 24.04 / CUDA 12 prerequisites:
#   sudo apt-get install -y openmpi-bin libopenmpi-dev libnccl-dev libcusolvermp0-dev-cuda-12
make -C c_code USE_CUDA=1 USE_MPI=1 NVCC="nvcc -arch=sm_75" -j8 all build/test_mpi

# Verify distributed vs CPU reference accuracy (from time_domain/):
mpirun --hostfile hosts.txt -np 2 --map-by ppr:1:node \
  -x NCCL_IB_DISABLE=1 -x NCCL_SOCKET_IFNAME=ens4 \
  ./c_code/build/test_mpi

# Run large problem across multiple GPU VMs (from time_domain/):
mpirun --hostfile hosts.txt -np 2 --map-by ppr:1:node \
  -x NCCL_IB_DISABLE=1 -x NCCL_SOCKET_IFNAME=ens4 \
  ./c_code/build/em_mod examples/airbus_a380/planewave.cfg
```

## CLI Usage

All simulation parameters (`mesh`, `wire_radius`, `source`, `waveform`, `max_degree`, `scale_s`, `solver`, `storage`, `threads`, `verbose`, and output paths/time grid) are configured in a `.cfg` file (see `examples/plate/planewave.cfg`, `examples/monopole_plate/wire_port.cfg`, and `examples/boeing_737/planewave.cfg`). Run from `time_domain/`:

```bash
./c_code/build/em_mod examples/plate/planewave.cfg
./c_code/build/em_mod --config examples/monopole_plate/wire_port.cfg
```

### In-Core vs. Out-of-Core Matrix Storage (`storage = in_core | out_of_core`)

To solve large RWG / wire / junction TD-EFIE problems whose dense matrices ($\alpha$, $\beta$, and $Z = c_a\alpha + c_b\beta$) exceed available RAM or GPU VRAM, enable disk-backed **Left-Looking Slab Out-of-Core LU** in the `.cfg` file:

```ini
storage         = out_of_core        # in_core (default) | out_of_core
ooc_dir         = /tmp/em_mod_ooc    # fast local scratch / NVMe directory for slab files
ooc_max_mem_gib = 6.0                # per-rank active slab budget in GiB (auto-sizes slab width B)
# ooc_slab_cols = 8192               # optional explicit slab width B (overrides ooc_max_mem_gib)
ooc_keep_files  = 0                  # 0 = auto-delete slab files after solve (default), 1 = keep
```

In `out_of_core` mode, $\alpha$, $\beta$, and the LU factors of $Z$ are partitioned into vertical column slabs on local disk (`1 x nranks` across MPI ranks). After left-looking slab LU completes, GPU factorization buffers are released so CUDA marching (`em_march_cuda`) gets full GPU VRAM while $\alpha$/$\beta$ matvecs and forward/back substitutions stream sequentially from disk.

Downstream scattering pattern / visualization tools reconstruct basis current weights directly from the output Laguerre weights $u_{n,i}$:
$$I_n(t) = \frac{s}{2}\sum_{j=0}^{I} u_{n,j}\big(\phi_j(st) - \phi_{j+2}(st)\big), \qquad \phi_j(x) = e^{-x/2} L_j(x).$$
