# Boeing 737 PEC Airframe (`examples/boeing_737/`)

Full-scale Boeing 737 PEC surface mesh (`37.75 m` length along `+X` nose × `35.73 m` wingspan along `±Y` × `11.87 m` height along `+Z` vertical tail fin, bounding diagonal `53.32 m`), isotropically remeshed to a uniform **$\lambda_{\min}/10$ EM surface mesh at `30 MHz`** (`max edge = 0.990 m`, `avg edge = 0.686 m`, median triangle quality $\gamma = 0.955$, 100% 2-manifold) under nose-on horizontal-polarization Gaussian plane-wave illumination.

## Files
- `boeing_737.msh`: Gmsh MSH 4.1 ASCII mesh (`2,381` vertices, `4,558` triangles, `Physical Surface("PEC_Boeing_737")`, **`N = 6,760` RWG unknowns**, verified with `gmsh examples/boeing_737/boeing_737.msh -check`).
- `planewave.cfg`: Nose-on plane-wave config (`k_dir = (-1, 0, 0)`, `E0 = (0, 1, 0)` V/m, Gaussian `t0 = 2.0e-7 s`, `sigma = 2.0e-8 s` $\Rightarrow f_{\max} = 0.6/\sigma = 30.0\text{ MHz}$ per dissertation Eq. 5.6, `max_degree = 80`).

## Matrix Size & Memory Summary (`I = 80`)
- **Suggested $f_{\max}$ ($\lambda/10$ rule):** `30.29 MHz` (`max edge = 0.990 m`)
- **Dense matrix shape:** `6,760 × 6,760` (`45,697,600` entries; `348.65 MiB` FP64 / `174.32 MiB` FP32 per matrix)
- **`c_code` Peak RAM:** `2.05 GiB` (FP64) / `1.03 GiB` (FP32)
- **`cpp_code` Peak RAM:** `1.38 GiB` (FP64) / `709.82 MiB` (FP32)
- **CUDA GPU VRAM (`Z_fac`, `alpha`, `beta`):** `1.04 GiB` (FP64) / `531.68 MiB` (FP32)

## Original Model Provenance & License
- **Original Model File URL:** https://github.com/amvlab/aircraft-models/blob/main/models/B737_nologo.glb
- **Direct Raw Download URL:** https://raw.githubusercontent.com/amvlab/aircraft-models/main/models/B737_nologo.glb
- **Source Repository:** https://github.com/amvlab/aircraft-models
- **Original License:** Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/ (Copyright (c) 2026 `amvlab`).
- **Conversion & EM Remeshing to Gmsh:** Extracted the triangle mesh from `B737_nologo.glb` (applying glTF node scale `0.01` and rotation), converted Y-up to standard aerospace Z-up coordinates (`+X` nose, `±Y` wingspan, `+Z` tail up), applied feature-preserving Botsch–Kobbelt isotropic surface remeshing with exact closest-point projection onto the CAD surface (`h_target = 1.00 m = λ/10 @ 30 MHz`, removing non-manifold edges and long rendering strips), ran Gmsh 4.15.2 (`Coherence Mesh`), tagged `Physical Surface("PEC_Boeing_737")`, and exported as MSH 4.1 ASCII (`Mesh.Binary = 0`).

## Usage (from repository root)

```bash
# Inspect mesh in Gmsh
gmsh examples/boeing_737/boeing_737.msh

# Estimate matrix dimensions & RAM/VRAM before running
python3 utils/estimate_resources.py examples/boeing_737/planewave.cfg

# Run on a multi-core CPU or CUDA GPU machine
./c_code/build/em_mod examples/boeing_737/planewave.cfg
./cpp_code/build/em_mod_cpp examples/boeing_737/planewave.cfg
```
