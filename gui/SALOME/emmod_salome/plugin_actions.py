"""SALOME plugin action handlers (SMESH export, Gmsh conversion, solver execution)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import core, dialog
from .qt_compat import QtWidgets, exec_dialog


def _qt_parent(context):
    return getattr(context, "qtParent", None)


def _export_selected_salome_mesh_to_unv(context, unv_path: Path) -> bool:
    """Export the currently selected SALOME SMESH object to a UNV file."""
    parent = _qt_parent(context)
    try:
        import salome  # type: ignore
        import SMESH  # type: ignore
        from salome.smesh import smeshBuilder  # type: ignore
    except ImportError as exc:
        QtWidgets.QMessageBox.critical(
            parent,
            "SALOME SMESH Unavailable",
            f"Could not import SALOME SMESH modules: {exc}",
        )
        return False

    salome.salome_init()
    sg = getattr(context, "sg", None) or getattr(salome, "sg", None)
    selected_entries = sg.getAllSelected() if sg else []
    if not selected_entries:
        QtWidgets.QMessageBox.warning(
            parent,
            "No SALOME Mesh Selected",
            "Select a mesh object in SALOME's Mesh (SMESH) Object Browser first,\n"
            "or switch Mesh Source to 'Use Existing Gmsh .msh File'.",
        )
        return False

    study = getattr(context, "study", None) or salome.myStudy
    smesh = smeshBuilder.New()

    exported = False
    for entry in selected_entries:
        sobj = study.FindObjectID(entry)
        if sobj is None:
            continue
        corba_obj = sobj.GetObject()
        if corba_obj is None:
            continue
        mesh_iface = corba_obj._narrow(SMESH.SMESH_Mesh)
        if mesh_iface is not None:
            mesh = smesh.Mesh(mesh_iface)
            mesh.ExportUNV(str(unv_path))
            exported = True
            break

    if not exported:
        QtWidgets.QMessageBox.warning(
            parent,
            "Selected Object Is Not a Mesh",
            "The selected item in the Object Browser is not an SMESH mesh.\n"
            "Select a computed mesh under the Mesh module and try again.",
        )
        return False
    return True


def _prepare_work_dir(cfg: core.SimulationConfig) -> Path:
    out_dir = Path(cfg.work_dir or "/tmp/em_mod_salome_run").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def run_simulation_with_config(context, cfg: core.SimulationConfig) -> None:
    parent = _qt_parent(context)
    errs = core.validate_config(cfg)
    if errs:
        QtWidgets.QMessageBox.warning(
            parent, "Invalid EM-MOD Configuration", "\n".join(f"- {e}" for e in errs)
        )
        return

    repo_root = core.effective_repo_root(cfg)
    if repo_root is None:
        QtWidgets.QMessageBox.critical(
            parent,
            "em-mod Repository Not Found",
            "Set the em-mod Repo Root in 'EM-MOD / Configure & Run Simulation...'.",
        )
        return

    bin_ok, bin_path = core.check_binary_exists(cfg, repo_root)
    if not bin_ok:
        QtWidgets.QMessageBox.critical(
            parent,
            "Solver Binary Not Built",
            f"Expected solver executable not found:\n{bin_path}\n\n"
            "Build it first with 'make' inside the corresponding solver directory.",
        )
        return

    out_dir = _prepare_work_dir(cfg)
    paths = core.output_file_paths(cfg, out_dir)
    steps: List[Tuple[str, List[str], Path, Dict[str, str]]] = []

    if cfg.mesh_source == "existing_msh":
        mesh_path = Path(cfg.existing_msh_path).expanduser().resolve()
        if not mesh_path.is_file():
            QtWidgets.QMessageBox.critical(
                parent, "Mesh File Not Found", f"Mesh file does not exist:\n{mesh_path}"
            )
            return
    else:
        mesh_path = paths["mesh_file"]
        if not _export_selected_salome_mesh_to_unv(context, paths["unv_file"]):
            return
        conv_cmd = core.build_unv_to_msh_command(paths["unv_file"], mesh_path, cfg)
        steps.append(("Convert SALOME UNV -> Gmsh ASCII .msh v4.1", conv_cmd, out_dir, {}))

    paths["solver_cfg"].write_text(
        core.generate_solver_cfg(cfg, mesh_path, out_dir), encoding="utf-8"
    )
    solver_cmd, solver_cwd, solver_env = core.build_solver_command(
        cfg, repo_root, paths["solver_cfg"]
    )
    steps.append(
        (
            f"Run em-mod ({cfg.solver_family} / {cfg.implementation})",
            solver_cmd,
            solver_cwd,
            solver_env,
        )
    )
    for label, pcmd, pcwd in core.build_postproc_commands(
        cfg, repo_root, paths["solver_cfg"], out_dir
    ):
        steps.append((f"Post-process: {label}", pcmd, pcwd, {}))

    runner = dialog.ProcessPipelineDialog(
        "EM-MOD: Run EM Simulation", steps, parent=parent
    )
    exec_dialog(runner)


def action_configure_and_run(context) -> None:
    cfg = core.load_saved_config()
    dlg = dialog.EMModSalomeDialog(cfg, parent=_qt_parent(context))
    if exec_dialog(dlg) == QtWidgets.QDialog.Accepted:
        new_cfg = dlg.result_config()
        core.save_config(new_cfg)
        if dlg.run_requested:
            run_simulation_with_config(context, new_cfg)


def action_run_last(context) -> None:
    cfg = core.load_saved_config()
    run_simulation_with_config(context, cfg)


def action_export_mesh(context) -> None:
    cfg = core.load_saved_config()
    out_dir = _prepare_work_dir(cfg)
    paths = core.output_file_paths(cfg, out_dir)
    if not _export_selected_salome_mesh_to_unv(context, paths["unv_file"]):
        return
    conv_cmd = core.build_unv_to_msh_command(paths["unv_file"], paths["mesh_file"], cfg)
    runner = dialog.ProcessPipelineDialog(
        "EM-MOD: Export SALOME Mesh -> Gmsh .msh",
        [("Convert SALOME UNV -> Gmsh ASCII .msh v4.1", conv_cmd, out_dir, {})],
        parent=_qt_parent(context),
    )
    exec_dialog(runner)


def action_estimate_resources(context) -> None:
    parent = _qt_parent(context)
    cfg = core.load_saved_config()
    repo_root = core.effective_repo_root(cfg)
    if repo_root is None:
        QtWidgets.QMessageBox.critical(
            parent, "em-mod Repository Not Found", "Configure em-mod Repo Root first."
        )
        return
    out_dir = _prepare_work_dir(cfg)
    paths = core.output_file_paths(cfg, out_dir)
    mesh_path = (
        Path(cfg.existing_msh_path).expanduser().resolve()
        if cfg.mesh_source == "existing_msh"
        else paths["mesh_file"]
    )
    if not mesh_path.is_file():
        QtWidgets.QMessageBox.warning(
            parent,
            "Mesh Not Found",
            f"Mesh file not found:\n{mesh_path}\nExport the mesh first.",
        )
        return
    paths["solver_cfg"].write_text(
        core.generate_solver_cfg(cfg, mesh_path, out_dir), encoding="utf-8"
    )
    est_cmd, est_cwd = core.build_estimator_command(repo_root, paths["solver_cfg"])
    runner = dialog.ProcessPipelineDialog(
        "EM-MOD: Resource & Memory Estimator",
        [("Estimate Matrix & RAM/VRAM", est_cmd, est_cwd, {})],
        parent=parent,
    )
    exec_dialog(runner)


def action_view_results(context) -> None:
    parent = _qt_parent(context)
    cfg = core.load_saved_config()
    out_dir = _prepare_work_dir(cfg)
    msh_files = core.find_result_msh_files(cfg, out_dir)
    if not msh_files:
        QtWidgets.QMessageBox.information(
            parent,
            "No Visualization Files Found",
            f"No .msh result views found in:\n{out_dir}",
        )
        return
    exe = shutil.which(cfg.gmsh_executable) or cfg.gmsh_executable
    if not shutil.which(exe):
        QtWidgets.QMessageBox.warning(
            parent,
            "Gmsh Not Found",
            f"Could not find Gmsh executable '{cfg.gmsh_executable}' in PATH.\n"
            "Output files:\n" + "\n".join(str(p) for p in msh_files),
        )
        return
    subprocess.Popen([exe] + [str(p) for p in msh_files])
