# Airbus A380 PEC Airframe (`examples/airbus_a380/`)

Full-scale Airbus A380 PEC surface mesh (`72.39 m` length along `+X` nose × `78.82 m` wingspan along `±Y` × `21.79 m` height along `+Z` vertical tail fin, bounding diagonal `109.2 m`), isotropically remeshed to a uniform **$\lambda_{\min}/10$ EM surface mesh at `30 MHz`** (`max edge = 0.990 m`, `avg edge = 0.732 m`, median triangle quality $\gamma = 0.980$, 100% 2-manifold) under nose-on horizontal-polarization Gaussian plane-wave illumination.

## Files
- `airbus_a380.msh`: Gmsh MSH 4.1 ASCII mesh (`9,865` vertices, `19,244` triangles, `Physical Surface("PEC_Airbus_A380")`, **`N = 28,642` RWG unknowns**, verified with `gmsh examples/airbus_a380/airbus_a380.msh -check`).
- `planewave.cfg`: Nose-on plane-wave config (`k_dir = (-1, 0, 0)`, `E0 = (0, 1, 0)` V/m, Gaussian `t0 = 2.5e-7 s`, `sigma = 2.0e-8 s` $\Rightarrow f_{\max} = 0.6/\sigma = 30.0\text{ MHz}$ per dissertation Eq. 5.6, `max_degree = 80`).

## Matrix Size & Memory Summary (`I = 80`)
- **Suggested $f_{\max}$ ($\lambda/10$ rule):** `30.28 MHz` (`max edge = 0.990 m`)
- **Dense matrix shape:** `28,642 × 28,642` (`820,364,164` entries; `6.11 GiB` FP64 / `3.06 GiB` FP32 per matrix)
- **`c_code` Peak RAM:** `36.71 GiB` (FP64) / `18.35 GiB` (FP32)
- **`cpp_code` Peak RAM:** `24.52 GiB` (FP64) / `12.28 GiB` (FP32)
- **CUDA GPU VRAM (`Z_fac`, `alpha`, `beta`):** `18.64 GiB` (FP64) / `9.32 GiB` (FP32)

## Original Model Provenance & License
- **Original Model File URL:** https://github.com/amvlab/aircraft-models/blob/main/models/A380_nologo.glb
- **Direct Raw Download URL:** https://raw.githubusercontent.com/amvlab/aircraft-models/main/models/A380_nologo.glb
- **Source Repository:** https://github.com/amvlab/aircraft-models
- **Original License:** Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/ (Copyright (c) 2026 `amvlab`).
- **Conversion & EM Remeshing to Gmsh:** Extracted the raw millimeter-scale triangle mesh from `A380_nologo.glb`, converted to full-scale standard aerospace Z-up meters via the right-handed transform $(X, Y, Z) = (+y_{\text{raw}}, +x_{\text{raw}}, -z_{\text{raw}}) \times 10^{-3}$ (`+X` nose, `±Y` wingspan, `+Z` tail up), applied feature-preserving Botsch–Kobbelt isotropic surface remeshing with exact closest-point projection onto the CAD surface (`h_target = 1.00 m = λ/10 @ 30 MHz`, removing non-manifold edges and long rendering strips; outward normals verified by signed volume $+3{,}552\text{ m}^3$), ran Gmsh 4.15.2 (`Coherence Mesh`), tagged `Physical Surface("PEC_Airbus_A380")`, and exported as MSH 4.1 ASCII (`Mesh.Binary = 0`).

## Usage (from repository root)

```bash
# Inspect mesh in Gmsh
gmsh examples/airbus_a380/airbus_a380.msh

# Estimate matrix dimensions & RAM/VRAM before running
python3 utils/estimate_resources.py examples/airbus_a380/planewave.cfg

# Run on a multi-core CPU or CUDA GPU machine
./c_code/build/em_mod examples/airbus_a380/planewave.cfg
./cpp_code/build/em_mod_cpp examples/airbus_a380/planewave.cfg
```
