# Frequency-Domain EFIE MoM Solver — C++17 (`freq_domain/rwg/cpp_code/`)

Idiomatic OOP C++17 implementation (`namespace fd_em`) of the frequency-domain Electric Field Integral Equation (EFIE) Method of Moments (MoM) solver supporting RWG surface patches, thin-wire segments, and KCL wire-to-surface junctions, with:

- **Single-node CPU & LAPACK:** OpenMP 3-tier assembly (`16 / 7 / 3` + Wilton `1/R` singularity extraction), auto-detected LAPACK (`zgetrf_`/`zgetrs_` or `cgetrf_`/`cgetrs_`), and pure-C++ OpenMP complex LU fallback.
- **Single-GPU CUDA (`USE_CUDA=1`):** 3-tier CUDA GPU complex EFIE matrix filling (`near`/`mid`/`far`) with canonical Wilton orientation (`p_canon = min(p, q)`), direct-VRAM assembly, and single-GPU `cusolverDnZgetrf`/`cusolverDnCgetrf` LU factorization.
- **Multi-GPU MPI + NCCL + NVIDIA `cuSOLVERMp` (`USE_CUDA=1 USE_MPI=1`):** Distributed column-block / 2D block-cyclic direct-VRAM GPU assembly and distributed complex LU solve across multiple GPUs/VMs without allocating the full $N \times N$ matrix on any host.

## Building

### Single-Node (CPU / LAPACK)

```bash
cd freq_domain/rwg/cpp_code
make -j
make test
```

Options:
- `PRECISION=double` (default, FP64) or `PRECISION=float` (FP32)
- `USE_LAPACK=0` to disable LAPACK and use the pure-C++ OpenMP complex LU solver
- `USE_OPENMP=0` to disable OpenMP
- `USE_NATIVE=0` to omit `-march=native`

### Single-GPU CUDA (`cusolverDn` + GPU 3-tier assembly)

```bash
cd freq_domain/rwg/cpp_code
make USE_CUDA=1 NVCC="nvcc -arch=sm_75" -j all test
```

### Multi-GPU / Multi-VM (`MPI + NCCL + cuSOLVERMp`)

```bash
cd freq_domain/rwg/cpp_code
make USE_CUDA=1 USE_MPI=1 \
     CUSOLVERMP_HOME=/usr \
     NCCL_HOME=/usr \
     NVCC="nvcc -arch=sm_75" -j all build/test_fd_mpi
```

## Usage

Run from `freq_domain/rwg/`:

```bash
./cpp_code/build/em_fd_cpp examples/plate/planewave_sweep.cfg
./cpp_code/build/em_fd_cpp --config examples/monopole_plate/wire_port_sweep.cfg
```

Multi-GPU execution with OpenMPI:

```bash
mpirun -np 2 ./cpp_code/build/em_fd_cpp examples/airbus_a380/planewave_sweep.cfg
mpirun -np 2 ./cpp_code/build/test_fd_mpi
```

Supported mesh formats: Gmsh ASCII `.msh` (v2.2 and v4.1) and Wavefront `.obj`.
