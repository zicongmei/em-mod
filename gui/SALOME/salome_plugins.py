"""SALOME plugin entry point for EM-MOD.

Install via `bash gui/SALOME/install.sh` (symlinks into ~/.config/salome/Plugins)
or add `gui/SALOME` to the SALOME_PLUGINS_PATH environment variable.
"""

import os
import sys

import salome_pluginsmanager  # type: ignore

_THIS_DIR = os.path.dirname(os.path.realpath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from emmod_salome import plugin_actions  # noqa: E402

salome_pluginsmanager.AddFunction(
    "EM-MOD/Configure & Run Simulation...",
    "Configure solver, excitation, and meshing, then run an em-mod EM simulation",
    plugin_actions.action_configure_and_run,
)

salome_pluginsmanager.AddFunction(
    "EM-MOD/Run Last Simulation",
    "Re-run the last saved em-mod simulation configuration on the selected mesh",
    plugin_actions.action_run_last,
)

salome_pluginsmanager.AddFunction(
    "EM-MOD/Export Selected Mesh to Gmsh (.msh)",
    "Export the selected SALOME SMESH mesh to UNV and convert to ASCII Gmsh .msh v4.1",
    plugin_actions.action_export_mesh,
)

salome_pluginsmanager.AddFunction(
    "EM-MOD/Estimate Memory & VRAM",
    "Run estimate_resources.py on the exported mesh and current EM-MOD setup",
    plugin_actions.action_estimate_resources,
)

salome_pluginsmanager.AddFunction(
    "EM-MOD/View Results (Gmsh)",
    "Open generated surface current / 3D RCS .msh files in Gmsh",
    plugin_actions.action_view_results,
)
