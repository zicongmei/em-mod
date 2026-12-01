# Monopole on PEC Ground Plate (`examples/monopole_plate/`)

0.5 m vertical thin-wire monopole ($a = 2\text{ mm}$) conformally attached at `(0, 0, 0)` to a 1.0 m × 1.0 m PEC square ground plate, driven by a delta-gap voltage source at the wire-to-surface junction.

## Files
- `monopole_plate.msh`: Gmsh MSH 2.2 ASCII mesh (33 vertices, 32 triangles, 8 wire segments tagged `Physical Curve("wire_r=0.002")`; `N = 48` total unknowns: 40 RWG, 7 WIRE, 1 JUNCTION).
- `monopole_plate.geo`: Native Gmsh CAD script (`gmsh -2 -format msh41 examples/monopole_plate/monopole_plate.geo -o examples/monopole_plate/monopole_plate.msh`).
- `wire_port.cfg`: Solver configuration (`source = wire_voltage`, `port_pos = (0, 0, 0)`, Gaussian `t0 = 10 ns`, `sigma = 1.5 ns`, `max_degree = 80`).
- `monopole_weights_laguerre.csv` / `monopole_weights_time.csv`: Reference Laguerre and time-domain basis weights.

## Usage (from repository root)

```bash
# Estimate matrix size & memory
python3 utils/estimate_resources.py examples/monopole_plate/wire_port.cfg

# Run solver (C11, C++17, or Python 3)
./c_code/build/em_mod examples/monopole_plate/wire_port.cfg
./cpp_code/build/em_mod_cpp examples/monopole_plate/wire_port.cfg
PYTHONPATH=python_code python3 -m td_efie_mod examples/monopole_plate/wire_port.cfg

# Post-process surface+wire currents & 3D radiation pattern for Gmsh display
python3 utils/current_distribution.py utils/configs/monopole_current.cfg
python3 utils/scattering_pattern.py utils/configs/monopole_radiation.cfg
```
