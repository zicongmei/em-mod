# Frequency-Domain EFIE MoM Solver — Sarkar HOBs (`freq_domain/hob/`)

Pure **C11** frequency-domain Electric Field Integral Equation (EFIE) Method of Moments (MoM) solver using **Sarkar / Kolundžija / Zhang Higher-Order Basis Functions (HOBs)** over **bilinear quadrilateral patches (`elemType = 3`)**, with **single-node LAPACK/CPU** and **multi-VM GPU parallelism via MPI + NCCL + NVIDIA `cuSOLVERMp`**.

## Formulation (`e^{+j\omega t}` convention)

- **Geometry:** 4-node bilinear quadrilateral patches $\mathbf{r}(p, s)$ mapped from $[-1, 1]^2$, loaded directly from Gmsh MSH v2.2/v4.1 ASCII files (`elemType = 3`).
- **Modified Legendre HOBs (HOBBIES):**
  - Edge continuity modes: $\tilde{P}_0(p) = \frac{1-p}{2}$, $\tilde{P}_1(p) = \frac{1+p}{2}$ (paired across every shared interior quad edge with automatic local-axis orientation & transverse parity $(-1)^j$ matching, including multi-patch junctions $K \ge 3$).
  - Interior bubble modes ($i \ge 2$): $\tilde{P}_i(p) = \frac{P_i(p) - P_{i-2}(p)}{\sqrt{2(2i-1)}}$ with derivative $\tilde{P}_i'(p) = \sqrt{\frac{2i-1}{2}} P_{i-1}(p)$.
  - Transverse direction: orthonormal Legendre polynomials $\hat{P}_j(s) = \sqrt{\frac{2j+1}{2}} P_j(s)$.
  - On a closed manifold of $Q$ quads with uniform order $p$: $N = 2 p^2 Q$ unknowns.
- **Integration:**
  - Self-patch: exact 4-subtriangle **Duffy singularity cancellation** (no flat-plane approximation error on twisted bilinear quads).
  - Non-singular pairs (touch / near / far): 3-tier tensor Gauss-Legendre quadrature using factored matrix-multiply assembly ($\mathbf{F}_P \mathbf{G} \mathbf{F}_Q^T$).

## Building

### Single-Node (CPU / LAPACK)

```bash
cd freq_domain/hob/c_code
make -j
make test
```

### Multi-VM GPU (MPI + NCCL + NVIDIA `cuSOLVERMp`)

```bash
cd freq_domain/hob/c_code
make USE_CUDA=1 USE_MPI=1 \
     CUSOLVERMP_HOME=/path/to/cusolvermp \
     NCCL_HOME=/path/to/nccl \
     NVCC="nvcc -arch=sm_75" -j all build/test_hob_mpi
```
