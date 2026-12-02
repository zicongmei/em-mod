# Frequency-Domain EFIE MoM Solvers (`freq_domain/`)

Two independent pure **C11** frequency-domain Electric Field Integral Equation (EFIE) Method of Moments (MoM) solvers, both supporting **multi-VM GPU parallelism via MPI + NCCL + NVIDIA `cuSOLVERMp`** (`CUDA_C_64F` / `CUDA_C_32F`) and single-node LAPACK/CPU fallback:

| Subdirectory | Mesh Elements | Basis Functions | Highlights |
| --- | --- | --- | --- |
| [`rwg/`](rwg/README.md) | Triangles (`elemType = 2`) + Thin Wires (`elemType = 1`) | Rao–Wilton–Glisson (RWG) + Wire + Junction | Exact spatial match to [`time_domain/c_code/`](../time_domain/c_code/); includes [`compare_td_fd.py`](rwg/utils/compare_td_fd.py) for Fourier-transform verification against `time_domain` |
| [`hob/`](hob/README.md) | Bilinear Quadrilaterals (`elemType = 3`) | Sarkar / Kolundžija / Zhang Higher-Order Basis Functions (HOBs, Modified Legendre) | Electrically large quadrilateral patches (`0.3λ–2.0λ`), $N = 2p^2Q$ unknowns, Duffy/polar 4-subtriangle singularity cancellation, factored assembly |
