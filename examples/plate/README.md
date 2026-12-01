# PEC Square Plate (`examples/plate/`)

0.6 m × 0.6 m Perfectly Electrically Conducting (PEC) flat square plate illuminated by a normally incident Gaussian plane wave.

## Files
- `plate.msh`: Gmsh MSH 2.2 ASCII mesh (25 vertices, 32 triangles, `N = 40` RWG unknowns).
- `plate.geo`: Native Gmsh CAD script to regenerate or refine the mesh (`gmsh -2 -format msh41 examples/plate/plate.geo -o examples/plate/plate.msh`).
- `planewave.cfg`: Solver configuration (`k_dir = (0, 0, -1)`, `E0 = (1, 0, 0)` V/m, Gaussian `t0 = 20 ns`, `sigma = 2 ns`, `max_degree = 60`).
- `plate_weights_laguerre.csv` / `plate_weights_time.csv`: Reference Laguerre and time-domain basis weights.

## Usage (from repository root)

```bash
# Estimate matrix size & memory
python3 utils/estimate_resources.py examples/plate/planewave.cfg

# Run solver (C11, C++17, or Python 3)
./c_code/build/em_mod examples/plate/planewave.cfg
./cpp_code/build/em_mod_cpp examples/plate/planewave.cfg
PYTHONPATH=python_code python3 -m td_efie_mod examples/plate/planewave.cfg

# Post-process current distribution & 3D bistatic RCS for Gmsh display
python3 utils/current_distribution.py utils/configs/plate_current.cfg
python3 utils/scattering_pattern.py utils/configs/plate_scattering.cfg
```
