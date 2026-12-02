# Frequency-Domain EFIE MoM Solver — RWG (`freq_domain/rwg/`)

Pure **C11** frequency-domain Electric Field Integral Equation (EFIE) Method of Moments (MoM) solver with **multi-VM GPU parallelism via MPI + NCCL + NVIDIA `cuSOLVERMp`**, using the exact same spatial geometry, RWG + thin-wire + wire-to-surface junction basis functions, Wilton analytical `1/R` singularity extraction, and 3-tier quadrature (`16 / 7 / 3`) as [`time_domain/c_code/`](../../time_domain/c_code/).

## Formulation (`e^{+j\omega t}` convention)

At each frequency $f$ ($\omega = 2\pi f$, $k = \omega / c_0$), the solver assembles the complex symmetric dense impedance matrix $\mathbf{Z}(\omega) \in \mathbb{C}^{N \times N}$:

$$Z_{mn}(\omega) = j\omega\mu_0 \iint \mathbf{f}_m(\mathbf{r}) \cdot \mathbf{f}_n(\mathbf{r}') \frac{e^{-jkR}}{4\pi R}\,dS'\,dS - \frac{j}{\omega\varepsilon_0} \iint (\nabla\cdot\mathbf{f}_m)(\nabla'\cdot\mathbf{f}_n) \frac{e^{-jkR}}{4\pi R}\,dS'\,dS$$

and solves $\mathbf{Z}(\omega)\,\mathbf{I}(\omega) = \mathbf{V}(\omega)$ across a configured range of frequencies.

- **Single-node CPU:** auto-detected LAPACK (`zgetrf_`/`zgetrs_` or `cgetrf_`/`cgetrs_`) with pure-C OpenMP complex LU fallback.
- **Multi-VM GPU (`USE_CUDA=1 USE_MPI=1`):** 2D block-cyclic assembly (`Z_loc` only — never allocates the full $N\times N$ matrix on any VM) + NCCL + `cusolverMpGetrf` / `cusolverMpGetrs` (`CUDA_C_64F` / `CUDA_C_32F`), reusing NCCL communicators, `cuSOLVERMp` handles, descriptors, and workspaces across the entire frequency sweep.

## Building

### Single-Node (CPU / LAPACK)

```bash
cd freq_domain/c_code
make -j
make test
```

Pass `PRECISION=float` for FP32 complex (`float`), or `USE_LAPACK=0` for the pure-C complex LU fallback.

### Multi-VM GPU (MPI + NCCL + NVIDIA `cuSOLVERMp`)

```bash
cd freq_domain/c_code
make USE_CUDA=1 USE_MPI=1 \
     CUSOLVERMP_HOME=/path/to/cusolvermp \
     NCCL_HOME=/path/to/nccl \
     NVCC="nvcc -arch=sm_75" -j all build/test_fd_mpi
```

## Frequency Range Configuration

Pass a `.cfg` file specifying any of:

```ini
# Linear inclusive range (5, 10, 15, 20, 25, 30 MHz)
freq_start = 5.0e6
freq_end = 30.0e6
num_freqs = 6

# Or fixed step:
# freq_start = 5.0e6
# freq_end = 30.0e6
# freq_step = 5.0e6

# Or explicit list:
# freq_list = 5e6, 10e6, 15e6, 20e6, 25e6, 30e6
```

Run from `freq_domain/`:

```bash
./c_code/build/em_fd examples/plate/planewave_sweep.cfg
```

## Fourier Transform Comparison with `time_domain/`

Compare time-domain MOD Laguerre weights (`*_weights_laguerre.csv`) and optional sampled time waveforms (`*_weights_time.csv`) against frequency-domain currents (`*_weights_freq.csv`) across all $N$ basis functions:

```bash
python3 freq_domain/utils/compare_td_fd.py \
  --fd freq_domain/examples/plate/plate_weights_freq.csv \
  --td-laguerre time_domain/examples/plate/plate_weights_laguerre.csv \
  --td-time time_domain/examples/plate/plate_weights_time.csv \
  --td-cfg time_domain/examples/plate/planewave.cfg
```
