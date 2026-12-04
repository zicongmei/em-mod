# Frequency-Domain Sarkar HOB EFIE Solver (C++17)

Idiomatic OOP **C++17** (`namespace hob_em`) implementation of the frequency-domain Electric Field Integral Equation (EFIE) Method of Moments (MoM) solver using **Sarkar / Kolundžija / Zhang Higher-Order Basis Functions (HOBs)** over bilinear quadrilateral patches.

## Features

- **Precision Switch:** Single-header FP64/FP32 switch (`include/hob_em/precision.hpp`, `make PRECISION=double|float`).
- **Mesh & Basis:** All-quad Gmsh `.msh` (v2.2 / v4.1 ASCII, `elemType = 3`) and Wavefront `.obj` loader with vertex welding (`QuadMesh`), and divergence-conforming Modified Legendre HOBs (`HobBasisSpace`, arbitrary `(order_p, order_s)` up to order 8).
- **Quadrature & Assembly:** Exact 4-subtriangle Duffy singularity cancellation for self-patches and 3-tier factored Gauss-Legendre assembly (touch / near / far) on CPU (OpenMP) and CUDA GPU (direct-VRAM in-core & OOC slab assembly or strip mode).
- **Linear Solvers:**
  - Single-node pure C++17 OpenMP LU (`cpu`) and LAPACK/BLAS (`zgetrf_`/`cgetrf_`, `lapack`)
  - Single-GPU CUDA dense LU (`cusolverDnZgetrf`/`Cgetrf`) and single-GPU OOC slab LU (`cuBLAS` + `cusolverDn`)
  - Multi-GPU distributed LU via OpenMPI + NCCL + NVIDIA `cuSOLVERMp` (2D block-cyclic in-core and `1 x nranks` Zhang–Sarkar Left-Looking Out-of-Core Slab LU)

## Building

### Single-Node (CPU / LAPACK)

```bash
cd freq_domain/hob/cpp_code
make -j all test
# FP32 build:
make clean && make PRECISION=float -j all test
```

### Single-GPU CUDA (GPU Assembly + `cuSOLVER` / `cuBLAS`)

```bash
cd freq_domain/hob/cpp_code
make USE_CUDA=1 NVCC="nvcc -arch=sm_75" -j all test
```

### Multi-GPU Distributed (MPI + NCCL + NVIDIA `cuSOLVERMp`)

```bash
cd freq_domain/hob/cpp_code
make USE_CUDA=1 USE_MPI=1 \
     CUSOLVERMP_HOME=/path/to/cusolvermp \
     NCCL_HOME=/path/to/nccl \
     NVCC="nvcc -arch=sm_75" -j all build/test_hob_mpi
```

## Running

From `freq_domain/hob/`:

```bash
./cpp_code/build/em_hob_cpp examples/plate/planewave_sweep.cfg
./cpp_code/build/em_hob_cpp --config examples/airbus_a380/planewave_ooc.cfg
```

Multi-GPU MPI launch:

```bash
mpirun -np 2 ./cpp_code/build/em_hob_cpp examples/airbus_a380/planewave_sweep.cfg
mpirun -np 2 ./cpp_code/build/em_hob_cpp examples/airbus_a380/planewave_ooc.cfg
```
