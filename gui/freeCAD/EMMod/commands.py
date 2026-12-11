"""FreeCAD commands, document object, and non-blocking QProcess runner."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import FreeCAD
import FreeCADGui as Gui
import Part
from PySide import QtCore, QtGui, QtWidgets

import core
import task_panel

ICON_DIR = os.path.join(os.path.dirname(__file__), "icons")


def _icon(name: str) -> str:
    return os.path.join(ICON_DIR, name)


# ---------------------------------------------------------------------------
# Document FeaturePython object storing EM-MOD simulation setup in .FCStd
# ---------------------------------------------------------------------------


class EMModSimulationProxy:
    """Proxy attached to an App::FeaturePython object in the active document."""

    def __init__(self, obj):
        obj.Proxy = self
        if not hasattr(obj, "ConfigJson"):
            obj.addProperty(
                "App::PropertyString",
                "ConfigJson",
                "EMMod",
                "Serialized EM-MOD simulation configuration (JSON)",
            )
        if not hasattr(obj, "SolverFamily"):
            obj.addProperty(
                "App::PropertyString",
                "SolverFamily",
                "EMMod",
                "Active solver family (td_rwg, fd_rwg, fd_hob)",
            )
        if not hasattr(obj, "WorkDir"):
            obj.addProperty(
                "App::PropertyPath",
                "WorkDir",
                "EMMod",
                "Working / output directory for generated .msh, .cfg, and results",
            )

    def execute(self, obj):
        pass


class EMModViewProvider:
    """ViewProvider for the EM-MOD simulation tree item."""

    def __init__(self, vobj):
        vobj.Proxy = self

    def getIcon(self):
        return _icon("emmod_workbench.svg")

    def doubleClicked(self, vobj):
        edit_simulation_object(vobj.Object)
        return True


def _get_or_create_doc():
    doc = FreeCAD.ActiveDocument
    if doc is None:
        doc = FreeCAD.newDocument("EMModSim")
    return doc


def _find_simulation_object(doc=None):
    doc = doc or FreeCAD.ActiveDocument
    if doc is None:
        return None
    for obj in Gui.Selection.getSelection():
        if hasattr(obj, "ConfigJson"):
            return obj
    for obj in doc.Objects:
        if hasattr(obj, "ConfigJson"):
            return obj
    return None


def _default_work_dir(doc) -> Path:
    if doc and getattr(doc, "FileName", ""):
        base = Path(doc.FileName).resolve().parent / f"{doc.Name}_emmod"
    else:
        base = Path(tempfile.gettempdir()) / "em_mod_freecad_run"
    return base


def _load_cfg_from_obj(obj) -> core.SimulationConfig:
    if obj and getattr(obj, "ConfigJson", ""):
        try:
            return core.SimulationConfig.from_json(obj.ConfigJson)
        except Exception:
            pass
    cfg = core.SimulationConfig()
    repo = core.find_repo_root()
    if repo:
        cfg.repo_root = str(repo)
    cfg.work_dir = str(_default_work_dir(FreeCAD.ActiveDocument))
    return cfg


def _save_cfg_to_obj(obj, cfg: core.SimulationConfig) -> None:
    obj.ConfigJson = cfg.to_json()
    obj.SolverFamily = cfg.solver_family
    obj.WorkDir = cfg.work_dir
    if FreeCAD.ActiveDocument:
        FreeCAD.ActiveDocument.recompute()


def _active_shape_selection_names() -> str:
    names = [
        o.Name
        for o in Gui.Selection.getSelection()
        if hasattr(o, "Shape") and not hasattr(o, "ConfigJson")
    ]
    return ", ".join(names)


def _resolve_shape_objects(doc, cfg: core.SimulationConfig) -> list:
    objs = []
    if cfg.selected_object_names.strip():
        for name in [s.strip() for s in cfg.selected_object_names.split(",") if s.strip()]:
            o = doc.getObject(name)
            if o is not None and hasattr(o, "Shape"):
                objs.append(o)
    if not objs:
        objs = [
            o
            for o in Gui.Selection.getSelection()
            if hasattr(o, "Shape") and not hasattr(o, "ConfigJson")
        ]
    if not objs and doc is not None:
        objs = [
            o
            for o in doc.Objects
            if hasattr(o, "Shape")
            and not hasattr(o, "ConfigJson")
            and getattr(o.ViewObject, "Visibility", True)
        ]
    return objs


def create_simulation_object():
    doc = _get_or_create_doc()
    obj = doc.addObject("App::FeaturePython", "EMModSimulation")
    EMModSimulationProxy(obj)
    EMModViewProvider(obj.ViewObject)
    cfg = core.SimulationConfig()
    repo = core.find_repo_root()
    if repo:
        cfg.repo_root = str(repo)
    cfg.work_dir = str(_default_work_dir(doc))
    cfg.selected_object_names = _active_shape_selection_names()
    _save_cfg_to_obj(obj, cfg)
    FreeCAD.Console.PrintMessage(f"Created EM-MOD simulation object '{obj.Name}'.\n")
    return obj


def edit_simulation_object(obj=None) -> Optional[core.SimulationConfig]:
    if obj is None:
        obj = _find_simulation_object()
    if obj is None:
        obj = create_simulation_object()
    cfg = _load_cfg_from_obj(obj)
    dlg = task_panel.EMModSetupDialog(
        cfg,
        selection_provider=_active_shape_selection_names,
        parent=Gui.getMainWindow(),
    )
    if dlg.exec_() == QtWidgets.QDialog.Accepted:
        new_cfg = dlg.result_config()
        _save_cfg_to_obj(obj, new_cfg)
        return new_cfg
    return None


# ---------------------------------------------------------------------------
# Non-blocking multi-step QProcess runner dialog
# ---------------------------------------------------------------------------


class ProcessPipelineDialog(QtWidgets.QDialog):
    """Runs a sequence of external commands without freezing the FreeCAD UI."""

    def __init__(
        self,
        title: str,
        steps: List[Tuple[str, List[str], Path, Dict[str, str]]],
        on_all_done=None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(780, 480)
        self._steps = list(steps)
        self._index = 0
        self._on_all_done = on_all_done
        self._cancelled = False
        self._proc: Optional[QtCore.QProcess] = None

        layout = QtWidgets.QVBoxLayout(self)
        self.lbl_status = QtWidgets.QLabel("Starting...")
        layout.addWidget(self.lbl_status)

        self.txt_log = QtWidgets.QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.txt_log.setFont(font)
        layout.addWidget(self.txt_log)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_close = QtWidgets.QPushButton("Close")
        self.btn_close.setEnabled(False)
        self.btn_close.clicked.connect(self.accept)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_stop)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

        QtCore.QTimer.singleShot(0, self._run_next_step)

    def _append(self, text: str) -> None:
        self.txt_log.moveCursor(QtGui.QTextCursor.End)
        self.txt_log.insertPlainText(text)
        self.txt_log.moveCursor(QtGui.QTextCursor.End)
        FreeCAD.Console.PrintMessage(text)

    def _run_next_step(self) -> None:
        if self._cancelled or self._index >= len(self._steps):
            self.btn_stop.setEnabled(False)
            self.btn_close.setEnabled(True)
            if not self._cancelled:
                self.lbl_status.setText("Completed successfully.")
                if self._on_all_done:
                    self._on_all_done()
            return

        label, cmd, cwd, extra_env = self._steps[self._index]
        self.lbl_status.setText(
            f"Step {self._index + 1}/{len(self._steps)}: {label}"
        )
        self._append(f"\n=== [{self._index + 1}/{len(self._steps)}] {label} ===\n")
        self._append(f"$ {' '.join(cmd)}\n")

        proc = QtCore.QProcess(self)
        proc.setWorkingDirectory(str(cwd))
        proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        if extra_env:
            env = QtCore.QProcessEnvironment.systemEnvironment()
            for k, v in extra_env.items():
                env.insert(k, v)
            proc.setProcessEnvironment(env)

        proc.readyReadStandardOutput.connect(self._on_output)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        self._proc = proc
        proc.start(cmd[0], cmd[1:])

    def _on_output(self) -> None:
        if not self._proc:
            return
        data = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if data:
            self._append(data)

    def _on_error(self, err) -> None:
        if self._cancelled:
            return
        self._append(f"\n[ERROR] Failed to launch process (QProcess error={err}).\n")
        self.lbl_status.setText("Failed to launch process.")
        self.btn_stop.setEnabled(False)
        self.btn_close.setEnabled(True)

    def _on_finished(self, exit_code: int, _exit_status) -> None:
        self._on_output()
        if self._cancelled:
            self.lbl_status.setText("Cancelled by user.")
            self.btn_stop.setEnabled(False)
            self.btn_close.setEnabled(True)
            return
        if exit_code != 0:
            self._append(f"\n[FAILED] Step exited with code {exit_code}.\n")
            self.lbl_status.setText(f"Failed (exit code {exit_code}).")
            self.btn_stop.setEnabled(False)
            self.btn_close.setEnabled(True)
            return
        self._index += 1
        self._run_next_step()

    def _on_stop(self) -> None:
        self._cancelled = True
        if self._proc and self._proc.state() != QtCore.QProcess.NotRunning:
            self._append("\n[STOP] Terminating process...\n")
            self._proc.terminate()
            if not self._proc.waitForFinished(3000):
                self._proc.kill()
        self.btn_stop.setEnabled(False)
        self.btn_close.setEnabled(True)


# ---------------------------------------------------------------------------
# Export & Simulation helpers
# ---------------------------------------------------------------------------


def _prepare_work_dir(cfg: core.SimulationConfig) -> Path:
    out_dir = Path(cfg.work_dir or _default_work_dir(FreeCAD.ActiveDocument)).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _export_freecad_step(doc, cfg: core.SimulationConfig, step_path: Path) -> bool:
    objs = _resolve_shape_objects(doc, cfg)
    if not objs:
        QtWidgets.QMessageBox.warning(
            Gui.getMainWindow(),
            "No 3D Geometry Found",
            "Select at least one FreeCAD shape (or set Geometry Source to an existing .msh file).",
        )
        return False
    # FreeCAD internal length unit is mm; STEP export uses mm by default, so scale
    # into meters (1e-3) before exporting for SI-unit EM-MOD meshing.
    scaled_shapes = []
    scale_mat = FreeCAD.Matrix()
    scale_mat.scale(1e-3, 1e-3, 1e-3)
    for o in objs:
        sh = o.Shape.copy()
        sh.transformGeometry(scale_mat)
        scaled_shapes.append(sh)
    compound = Part.makeCompound(scaled_shapes)
    compound.exportStep(str(step_path))
    FreeCAD.Console.PrintMessage(
        f"Exported {len(objs)} FreeCAD object(s) (scaled mm -> m) to {step_path}\n"
    )
    return True


def _launch_gmsh(msh_files: List[Path], gmsh_bin: str = "gmsh") -> None:
    exe = shutil.which(gmsh_bin) or gmsh_bin
    if not shutil.which(exe):
        QtWidgets.QMessageBox.warning(
            Gui.getMainWindow(),
            "Gmsh Not Found",
            f"Could not find Gmsh executable '{gmsh_bin}' in PATH.\n"
            f"Output files:\n" + "\n".join(str(p) for p in msh_files),
        )
        return
    subprocess.Popen([exe] + [str(p) for p in msh_files])


# ---------------------------------------------------------------------------
# FreeCAD Command classes
# ---------------------------------------------------------------------------


class CmdNewSimulation:
    def GetResources(self):
        return {
            "Pixmap": _icon("new_sim.svg"),
            "MenuText": "New EM Simulation",
            "ToolTip": "Create a new EM-MOD simulation object in the active document",
        }

    def Activated(self):
        obj = create_simulation_object()
        edit_simulation_object(obj)

    def IsActive(self):
        return True


class CmdEditSetup:
    def GetResources(self):
        return {
            "Pixmap": _icon("edit_setup.svg"),
            "MenuText": "Edit EM Setup",
            "ToolTip": "Configure solver, excitation, meshing, and output parameters",
        }

    def Activated(self):
        edit_simulation_object()

    def IsActive(self):
        return True


class CmdExportMesh:
    def GetResources(self):
        return {
            "Pixmap": _icon("export_mesh.svg"),
            "MenuText": "Export & Mesh (Gmsh)",
            "ToolTip": "Export selected FreeCAD 3D shapes to STEP and mesh with Gmsh (.msh v4.1)",
        }

    def Activated(self):
        obj = _find_simulation_object() or create_simulation_object()
        cfg = _load_cfg_from_obj(obj)
        out_dir = _prepare_work_dir(cfg)
        paths = core.output_file_paths(cfg, out_dir)
        if not _export_freecad_step(FreeCAD.ActiveDocument, cfg, paths["step_file"]):
            return
        gmsh_cmd = core.build_gmsh_command(paths["step_file"], paths["mesh_file"], cfg)
        dlg = ProcessPipelineDialog(
            "EM-MOD: Export & Mesh via Gmsh",
            [("Mesh CAD with Gmsh", gmsh_cmd, out_dir, {})],
            parent=Gui.getMainWindow(),
        )
        dlg.exec_()

    def IsActive(self):
        return FreeCAD.ActiveDocument is not None


class CmdRunSimulation:
    def GetResources(self):
        return {
            "Pixmap": _icon("run_sim.svg"),
            "MenuText": "Run EM Simulation",
            "ToolTip": "Generate mesh & config and run the selected em-mod solver",
        }

    def Activated(self):
        obj = _find_simulation_object()
        if obj is None:
            obj = create_simulation_object()
            if edit_simulation_object(obj) is None:
                return
        cfg = _load_cfg_from_obj(obj)
        errs = core.validate_config(cfg)
        if errs:
            QtWidgets.QMessageBox.warning(
                Gui.getMainWindow(),
                "Invalid EM-MOD Configuration",
                "\n".join(f"- {e}" for e in errs),
            )
            return

        repo_root = core.effective_repo_root(cfg)
        if repo_root is None:
            QtWidgets.QMessageBox.critical(
                Gui.getMainWindow(),
                "em-mod Repository Not Found",
                "Set the em-mod Repo Root in 'Edit EM Setup'.",
            )
            return

        bin_ok, bin_path = core.check_binary_exists(cfg, repo_root)
        if not bin_ok:
            QtWidgets.QMessageBox.critical(
                Gui.getMainWindow(),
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
                    Gui.getMainWindow(),
                    "Mesh File Not Found",
                    f"Mesh file does not exist:\n{mesh_path}",
                )
                return
        else:
            mesh_path = paths["mesh_file"]
            if not _export_freecad_step(FreeCAD.ActiveDocument, cfg, paths["step_file"]):
                return
            gmsh_cmd = core.build_gmsh_command(paths["step_file"], mesh_path, cfg)
            steps.append(("Mesh CAD with Gmsh", gmsh_cmd, out_dir, {}))

        cfg_text = core.generate_solver_cfg(cfg, mesh_path, out_dir)
        paths["solver_cfg"].write_text(cfg_text, encoding="utf-8")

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

        dlg = ProcessPipelineDialog(
            "EM-MOD: Run EM Simulation",
            steps,
            parent=Gui.getMainWindow(),
        )
        dlg.exec_()

    def IsActive(self):
        return True


class CmdEstimateResources:
    def GetResources(self):
        return {
            "Pixmap": _icon("estimate.svg"),
            "MenuText": "Estimate Memory / VRAM",
            "ToolTip": "Run estimate_resources.py on the current simulation mesh and config",
        }

    def Activated(self):
        obj = _find_simulation_object()
        if obj is None:
            QtWidgets.QMessageBox.information(
                Gui.getMainWindow(),
                "No Simulation Setup",
                "Create an EM-MOD simulation first with 'New EM Simulation'.",
            )
            return
        cfg = _load_cfg_from_obj(obj)
        repo_root = core.effective_repo_root(cfg)
        if repo_root is None:
            QtWidgets.QMessageBox.critical(
                Gui.getMainWindow(),
                "em-mod Repository Not Found",
                "Set the em-mod Repo Root in 'Edit EM Setup'.",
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
                Gui.getMainWindow(),
                "Mesh Not Generated Yet",
                f"Mesh file not found:\n{mesh_path}\nRun 'Export & Mesh (Gmsh)' first.",
            )
            return
        paths["solver_cfg"].write_text(
            core.generate_solver_cfg(cfg, mesh_path, out_dir), encoding="utf-8"
        )
        est_cmd, est_cwd = core.build_estimator_command(repo_root, paths["solver_cfg"])
        dlg = ProcessPipelineDialog(
            "EM-MOD: Resource & Memory Estimator",
            [("Estimate Matrix & RAM/VRAM", est_cmd, est_cwd, {})],
            parent=Gui.getMainWindow(),
        )
        dlg.exec_()

    def IsActive(self):
        return True


class CmdViewResults:
    def GetResources(self):
        return {
            "Pixmap": _icon("view_results.svg"),
            "MenuText": "View Results (Gmsh)",
            "ToolTip": "Open generated surface current / 3D RCS .msh files in Gmsh",
        }

    def Activated(self):
        obj = _find_simulation_object()
        if obj is None:
            QtWidgets.QMessageBox.information(
                Gui.getMainWindow(),
                "No Simulation Setup",
                "Create and run an EM-MOD simulation first.",
            )
            return
        cfg = _load_cfg_from_obj(obj)
        out_dir = _prepare_work_dir(cfg)
        msh_files = core.find_result_msh_files(cfg, out_dir)
        if not msh_files:
            QtWidgets.QMessageBox.information(
                Gui.getMainWindow(),
                "No Visualization Files Yet",
                f"No .msh result views found in:\n{out_dir}\n\n"
                "Run the simulation with current/scattering post-processing enabled "
                "(or FD HOB, which writes fd_hob_current.msh automatically).",
            )
            return
        _launch_gmsh(msh_files, cfg.gmsh_executable)

    def IsActive(self):
        return True


def register_commands() -> None:
    Gui.addCommand("EMMod_NewSimulation", CmdNewSimulation())
    Gui.addCommand("EMMod_EditSetup", CmdEditSetup())
    Gui.addCommand("EMMod_ExportMesh", CmdExportMesh())
    Gui.addCommand("EMMod_RunSimulation", CmdRunSimulation())
    Gui.addCommand("EMMod_EstimateResources", CmdEstimateResources())
    Gui.addCommand("EMMod_ViewResults", CmdViewResults())
