"""Qt configuration panel for the EM-MOD FreeCAD Workbench.

Compatible with both PySide6 (FreeCAD 1.0+) and PySide2 (FreeCAD 0.20/0.21)
via FreeCAD's standard `PySide` compatibility shim.
"""

from __future__ import annotations

from typing import Callable, Optional

from PySide import QtCore, QtWidgets

import core


class EMModSetupDialog(QtWidgets.QDialog):
    """Tabbed configuration dialog for an EM-MOD simulation object."""

    def __init__(
        self,
        cfg: core.SimulationConfig,
        selection_provider: Optional[Callable[[], str]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("EM-MOD Simulation Setup")
        self.resize(620, 560)
        self._cfg = cfg
        self._selection_provider = selection_provider

        layout = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)

        self._build_general_tab()
        self._build_excitation_tab()
        self._build_mesh_tab()
        self._build_solver_tab()

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._load_from_config(cfg)
        self._sync_visibility()

    # ------------------------------------------------------------------
    # Tab builders
    # ------------------------------------------------------------------

    def _build_general_tab(self) -> None:
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)

        self.cmb_family = QtWidgets.QComboBox()
        self.cmb_family.addItem("Time-Domain RWG (MOD)", "td_rwg")
        self.cmb_family.addItem("Frequency-Domain RWG", "fd_rwg")
        self.cmb_family.addItem("Frequency-Domain Sarkar HOB (Quads)", "fd_hob")
        self.cmb_family.currentIndexChanged.connect(self._sync_visibility)
        form.addRow("Solver Family:", self.cmb_family)

        self.cmb_impl = QtWidgets.QComboBox()
        self.cmb_impl.addItem("C++17 (recommended)", "cpp")
        self.cmb_impl.addItem("C11", "c")
        self.cmb_impl.addItem("Python 3 (TD RWG only)", "python")
        self.cmb_impl.currentIndexChanged.connect(self._sync_visibility)
        form.addRow("Implementation:", self.cmb_impl)

        # Repository root
        repo_row = QtWidgets.QHBoxLayout()
        self.edt_repo = QtWidgets.QLineEdit()
        btn_repo = QtWidgets.QPushButton("Browse...")
        btn_repo.clicked.connect(lambda: self._browse_dir(self.edt_repo))
        repo_row.addWidget(self.edt_repo)
        repo_row.addWidget(btn_repo)
        form.addRow("em-mod Repo Root:", repo_row)

        # Working / output directory
        work_row = QtWidgets.QHBoxLayout()
        self.edt_work = QtWidgets.QLineEdit()
        btn_work = QtWidgets.QPushButton("Browse...")
        btn_work.clicked.connect(lambda: self._browse_dir(self.edt_work))
        work_row.addWidget(self.edt_work)
        work_row.addWidget(btn_work)
        form.addRow("Output Directory:", work_row)

        # Mesh source
        self.cmb_mesh_src = QtWidgets.QComboBox()
        self.cmb_mesh_src.addItem(
            "Export Selected FreeCAD 3D Object(s) via Gmsh", "freecad_selection"
        )
        self.cmb_mesh_src.addItem("Use Existing Gmsh .msh File", "existing_msh")
        self.cmb_mesh_src.currentIndexChanged.connect(self._sync_visibility)
        form.addRow("Geometry Source:", self.cmb_mesh_src)

        sel_row = QtWidgets.QHBoxLayout()
        self.edt_sel_objs = QtWidgets.QLineEdit()
        self.edt_sel_objs.setPlaceholderText("Leave blank to use active selection")
        btn_sel = QtWidgets.QPushButton("Use Selection")
        btn_sel.clicked.connect(self._capture_selection)
        sel_row.addWidget(self.edt_sel_objs)
        sel_row.addWidget(btn_sel)
        self.w_sel_row = QtWidgets.QWidget()
        self.w_sel_row.setLayout(sel_row)
        form.addRow("FreeCAD Objects:", self.w_sel_row)

        msh_row = QtWidgets.QHBoxLayout()
        self.edt_msh = QtWidgets.QLineEdit()
        btn_msh = QtWidgets.QPushButton("Browse...")
        btn_msh.clicked.connect(self._browse_msh)
        msh_row.addWidget(self.edt_msh)
        msh_row.addWidget(btn_msh)
        self.w_msh_row = QtWidgets.QWidget()
        self.w_msh_row.setLayout(msh_row)
        form.addRow("Existing .msh File:", self.w_msh_row)

        self.tabs.addTab(tab, "Simulation")

    def _build_excitation_tab(self) -> None:
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)

        self.cmb_source = QtWidgets.QComboBox()
        self.cmb_source.addItem("Plane Wave", "plane_wave")
        self.cmb_source.addItem("Thin-Wire Delta-Gap Port", "wire_port")
        self.cmb_source.currentIndexChanged.connect(self._sync_visibility)
        form.addRow("Excitation Type:", self.cmb_source)

        self.edt_kdir = QtWidgets.QLineEdit()
        self.edt_e0 = QtWidgets.QLineEdit()
        self.edt_rref = QtWidgets.QLineEdit()
        form.addRow("Propagation k_dir (x,y,z):", self.edt_kdir)
        form.addRow("Polarization E0 (x,y,z):", self.edt_e0)
        form.addRow("Reference r_ref (x,y,z):", self.edt_rref)

        self.edt_port_pos = QtWidgets.QLineEdit()
        form.addRow("Wire Port Pos (x,y,z) [m]:", self.edt_port_pos)

        # Time-domain excitation group
        self.grp_td = QtWidgets.QGroupBox("Time-Domain Waveform & Laguerre")
        td_form = QtWidgets.QFormLayout(self.grp_td)
        self.cmb_td_wave = QtWidgets.QComboBox()
        for w in core.TD_WAVEFORMS:
            self.cmb_td_wave.addItem(w, w)
        td_form.addRow("Waveform:", self.cmb_td_wave)
        self.spn_amp = self._dspin(1e-12, 1e12, 6, 1.0)
        td_form.addRow("Amplitude:", self.spn_amp)
        self.edt_t0 = QtWidgets.QLineEdit()
        self.edt_sigma = QtWidgets.QLineEdit()
        self.edt_f0 = QtWidgets.QLineEdit()
        td_form.addRow("Delay t0 [s]:", self.edt_t0)
        td_form.addRow("Width sigma [s]:", self.edt_sigma)
        td_form.addRow("Center freq f0 [Hz] (mod_gaussian):", self.edt_f0)
        self.spn_max_deg = QtWidgets.QSpinBox()
        self.spn_max_deg.setRange(0, 2000)
        td_form.addRow("Max Laguerre Degree (I):", self.spn_max_deg)
        self.edt_scale_s = QtWidgets.QLineEdit()
        td_form.addRow("Scale s (0 = auto s_opt):", self.edt_scale_s)
        self.edt_t_start = QtWidgets.QLineEdit()
        self.edt_t_end = QtWidgets.QLineEdit()
        self.spn_n_times = QtWidgets.QSpinBox()
        self.spn_n_times.setRange(2, 100000)
        td_form.addRow("Output t_start [s]:", self.edt_t_start)
        td_form.addRow("Output t_end [s]:", self.edt_t_end)
        td_form.addRow("Output Time Samples:", self.spn_n_times)
        form.addRow(self.grp_td)

        # Frequency-domain group
        self.grp_fd = QtWidgets.QGroupBox("Frequency-Domain Sweep")
        fd_form = QtWidgets.QFormLayout(self.grp_fd)
        self.cmb_fd_wave = QtWidgets.QComboBox()
        for w in core.FD_WAVEFORMS:
            self.cmb_fd_wave.addItem(w, w)
        fd_form.addRow("Waveform:", self.cmb_fd_wave)
        self.edt_fstart = QtWidgets.QLineEdit()
        self.edt_fend = QtWidgets.QLineEdit()
        self.spn_nfreqs = QtWidgets.QSpinBox()
        self.spn_nfreqs.setRange(1, 10000)
        self.spn_hob_order = QtWidgets.QSpinBox()
        self.spn_hob_order.setRange(1, 4)
        fd_form.addRow("Start Frequency [Hz]:", self.edt_fstart)
        fd_form.addRow("End Frequency [Hz]:", self.edt_fend)
        fd_form.addRow("Number of Frequencies:", self.spn_nfreqs)
        fd_form.addRow("HOB Polynomial Order (1..4):", self.spn_hob_order)
        form.addRow(self.grp_fd)

        self.tabs.addTab(tab, "Excitation")

    def _build_mesh_tab(self) -> None:
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)

        self.edt_gmsh = QtWidgets.QLineEdit()
        form.addRow("Gmsh Executable:", self.edt_gmsh)

        self.edt_target_fmax = QtWidgets.QLineEdit()
        form.addRow("Target f_max [Hz] (auto sizing):", self.edt_target_fmax)

        self.spn_clmax = self._dspin(0.0, 1e6, 5, 0.0)
        form.addRow("Max Element Size [m] (0 = auto):", self.spn_clmax)

        self.spn_clmin = self._dspin(0.0, 1e6, 5, 0.0)
        form.addRow("Min Element Size [m] (0 = auto):", self.spn_clmin)

        self.spn_wire_rad = self._dspin(1e-7, 1.0, 6, 0.001)
        form.addRow("Default Thin-Wire Radius [m]:", self.spn_wire_rad)

        note = QtWidgets.QLabel(
            "Note: FreeCAD objects are exported in meters (STEP) and meshed by Gmsh "
            "as ASCII .msh v4.1. For FD HOB, Gmsh automatically recombines triangles "
            "into all-quad bilinear patches."
        )
        note.setWordWrap(True)
        form.addRow(note)

        self.tabs.addTab(tab, "Meshing")

    def _build_solver_tab(self) -> None:
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)

        self.cmb_backend = QtWidgets.QComboBox()
        for b in core.SOLVER_BACKENDS:
            self.cmb_backend.addItem(b, b)
        form.addRow("Linear Algebra Backend:", self.cmb_backend)

        self.cmb_storage = QtWidgets.QComboBox()
        self.cmb_storage.addItem("In-Core (RAM / VRAM)", "in_core")
        self.cmb_storage.addItem("Out-of-Core (Disk Slab LU)", "out_of_core")
        self.cmb_storage.currentIndexChanged.connect(self._sync_visibility)
        form.addRow("Matrix Storage Mode:", self.cmb_storage)

        ooc_row = QtWidgets.QHBoxLayout()
        self.edt_ooc_dir = QtWidgets.QLineEdit()
        btn_ooc = QtWidgets.QPushButton("Browse...")
        btn_ooc.clicked.connect(lambda: self._browse_dir(self.edt_ooc_dir))
        ooc_row.addWidget(self.edt_ooc_dir)
        ooc_row.addWidget(btn_ooc)
        self.w_ooc_dir = QtWidgets.QWidget()
        self.w_ooc_dir.setLayout(ooc_row)
        form.addRow("OOC Scratch Directory:", self.w_ooc_dir)

        self.spn_ooc_mem = self._dspin(0.0, 4096.0, 2, 0.0)
        form.addRow("OOC Max Mem / GPU [GiB] (0=auto):", self.spn_ooc_mem)

        self.spn_ooc_slab = QtWidgets.QSpinBox()
        self.spn_ooc_slab.setRange(0, 1000000)
        form.addRow("OOC Slab Columns (0=auto):", self.spn_ooc_slab)

        self.spn_threads = QtWidgets.QSpinBox()
        self.spn_threads.setRange(0, 512)
        form.addRow("OpenMP Threads (0=auto):", self.spn_threads)

        self.chk_mpi = QtWidgets.QCheckBox("Launch via MPI (mpirun)")
        self.chk_mpi.toggled.connect(self._sync_visibility)
        form.addRow(self.chk_mpi)

        self.spn_mpi_ranks = QtWidgets.QSpinBox()
        self.spn_mpi_ranks.setRange(1, 1024)
        form.addRow("MPI Ranks (-np):", self.spn_mpi_ranks)

        self.edt_mpi_args = QtWidgets.QLineEdit()
        self.edt_mpi_args.setPlaceholderText("Optional extra mpirun flags")
        form.addRow("Extra mpirun Args:", self.edt_mpi_args)

        self.grp_post = QtWidgets.QGroupBox("Time-Domain Post-Processing (Gmsh Views)")
        pform = QtWidgets.QFormLayout(self.grp_post)
        self.chk_post_cur = QtWidgets.QCheckBox(
            "Generate Surface/Wire Current Map (current_distribution.py)"
        )
        self.chk_post_rcs = QtWidgets.QCheckBox(
            "Generate 3D RCS / Radiation Balloon (scattering_pattern.py)"
        )
        self.edt_post_freq = QtWidgets.QLineEdit()
        pform.addRow(self.chk_post_cur)
        pform.addRow(self.chk_post_rcs)
        pform.addRow("RCS / Radiation Freq [Hz]:", self.edt_post_freq)
        form.addRow(self.grp_post)

        self.tabs.addTab(tab, "Solver & Post-Proc")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dspin(lo: float, hi: float, dec: int, val: float) -> QtWidgets.QDoubleSpinBox:
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        s.setValue(val)
        return s

    @staticmethod
    def _set_combo(cmb: QtWidgets.QComboBox, value: str) -> None:
        idx = cmb.findData(value)
        if idx >= 0:
            cmb.setCurrentIndex(idx)

    @staticmethod
    def _parse_vec3(text: str, name: str):
        parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError(f"{name} must have 3 comma-separated numbers.")
        return float(parts[0]), float(parts[1]), float(parts[2])

    def _browse_dir(self, target: QtWidgets.QLineEdit) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Directory", target.text() or ""
        )
        if d:
            target.setText(d)

    def _browse_msh(self) -> None:
        f, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Gmsh Mesh", self.edt_msh.text() or "", "Gmsh Mesh (*.msh);;All Files (*)"
        )
        if f:
            self.edt_msh.setText(f)

    def _capture_selection(self) -> None:
        if self._selection_provider:
            names = self._selection_provider()
            if names:
                self.edt_sel_objs.setText(names)

    def _load_from_config(self, c: core.SimulationConfig) -> None:
        self._set_combo(self.cmb_family, c.solver_family)
        self._set_combo(self.cmb_impl, c.implementation)
        self.edt_repo.setText(c.repo_root or str(core.find_repo_root() or ""))
        self.edt_work.setText(c.work_dir)
        self._set_combo(self.cmb_mesh_src, c.mesh_source)
        self.edt_sel_objs.setText(c.selected_object_names)
        self.edt_msh.setText(c.existing_msh_path)

        self._set_combo(self.cmb_source, c.source_type)
        self.edt_kdir.setText(f"{c.k_dir_x:g}, {c.k_dir_y:g}, {c.k_dir_z:g}")
        self.edt_e0.setText(f"{c.e0_x:g}, {c.e0_y:g}, {c.e0_z:g}")
        self.edt_rref.setText(f"{c.r_ref_x:g}, {c.r_ref_y:g}, {c.r_ref_z:g}")
        self.edt_port_pos.setText(
            f"{c.port_pos_x:g}, {c.port_pos_y:g}, {c.port_pos_z:g}"
        )

        self._set_combo(self.cmb_td_wave, c.td_waveform)
        self.spn_amp.setValue(c.amplitude)
        self.edt_t0.setText(f"{c.t0_s:g}")
        self.edt_sigma.setText(f"{c.sigma_s:g}")
        self.edt_f0.setText(f"{c.center_freq_hz:g}")
        self.spn_max_deg.setValue(c.max_degree)
        self.edt_scale_s.setText(f"{c.scale_s:g}")
        self.edt_t_start.setText(f"{c.out_t_start_s:g}")
        self.edt_t_end.setText(f"{c.out_t_end_s:g}")
        self.spn_n_times.setValue(c.out_n_times)

        self._set_combo(self.cmb_fd_wave, c.fd_waveform)
        self.edt_fstart.setText(f"{c.freq_start_hz:g}")
        self.edt_fend.setText(f"{c.freq_end_hz:g}")
        self.spn_nfreqs.setValue(c.num_freqs)
        self.spn_hob_order.setValue(c.hob_order)

        self.edt_gmsh.setText(c.gmsh_executable)
        self.edt_target_fmax.setText(f"{c.target_fmax_hz:g}")
        self.spn_clmax.setValue(c.mesh_max_size_m)
        self.spn_clmin.setValue(c.mesh_min_size_m)
        self.spn_wire_rad.setValue(c.wire_radius_m)

        self._set_combo(self.cmb_backend, c.solver_backend)
        self._set_combo(self.cmb_storage, c.storage_mode)
        self.edt_ooc_dir.setText(c.ooc_dir)
        self.spn_ooc_mem.setValue(c.ooc_max_mem_gib)
        self.spn_ooc_slab.setValue(c.ooc_slab_cols)
        self.spn_threads.setValue(c.threads)
        self.chk_mpi.setChecked(c.use_mpi)
        self.spn_mpi_ranks.setValue(c.mpi_ranks)
        self.edt_mpi_args.setText(c.mpi_extra_args)

        self.chk_post_cur.setChecked(c.run_current_postproc)
        self.chk_post_rcs.setChecked(c.run_scattering_postproc)
        self.edt_post_freq.setText(f"{c.postproc_rcs_freq_hz:g}")

    def _sync_visibility(self) -> None:
        fam = self.cmb_family.currentData()
        is_td = fam == "td_rwg"
        is_hob = fam == "fd_hob"
        is_existing = self.cmb_mesh_src.currentData() == "existing_msh"
        is_ooc = self.cmb_storage.currentData() == "out_of_core"
        use_mpi = self.chk_mpi.isChecked()

        if is_hob:
            self._set_combo(self.cmb_source, "plane_wave")
        self.cmb_source.setEnabled(not is_hob)
        is_pw = self.cmb_source.currentData() == "plane_wave"

        self.w_sel_row.setEnabled(not is_existing)
        self.w_msh_row.setEnabled(is_existing)

        self.edt_kdir.setEnabled(is_pw)
        self.edt_e0.setEnabled(is_pw)
        self.edt_rref.setEnabled(is_pw)
        self.edt_port_pos.setEnabled(not is_pw)

        self.grp_td.setVisible(is_td)
        self.grp_fd.setVisible(not is_td)
        self.spn_hob_order.setEnabled(is_hob)
        self.grp_post.setVisible(is_td)

        ooc_supported = fam in ("td_rwg", "fd_hob")
        if not ooc_supported:
            self._set_combo(self.cmb_storage, "in_core")
            is_ooc = False
        self.cmb_storage.setEnabled(ooc_supported)
        self.w_ooc_dir.setEnabled(is_ooc)
        self.spn_ooc_mem.setEnabled(is_ooc)
        self.spn_ooc_slab.setEnabled(is_ooc)

        self.spn_mpi_ranks.setEnabled(use_mpi)
        self.edt_mpi_args.setEnabled(use_mpi)

    def build_config(self) -> core.SimulationConfig:
        kx, ky, kz = self._parse_vec3(self.edt_kdir.text(), "k_dir")
        ex, ey, ez = self._parse_vec3(self.edt_e0.text(), "E0")
        rx, ry, rz = self._parse_vec3(self.edt_rref.text(), "r_ref")
        px, py, pz = self._parse_vec3(self.edt_port_pos.text(), "port_pos")

        return core.SimulationConfig(
            repo_root=self.edt_repo.text().strip(),
            work_dir=self.edt_work.text().strip(),
            mesh_source=self.cmb_mesh_src.currentData(),
            existing_msh_path=self.edt_msh.text().strip(),
            selected_object_names=self.edt_sel_objs.text().strip(),
            solver_family=self.cmb_family.currentData(),
            implementation=self.cmb_impl.currentData(),
            solver_backend=self.cmb_backend.currentData(),
            storage_mode=self.cmb_storage.currentData(),
            ooc_dir=self.edt_ooc_dir.text().strip() or "/tmp/em_mod_ooc",
            ooc_max_mem_gib=float(self.spn_ooc_mem.value()),
            ooc_slab_cols=int(self.spn_ooc_slab.value()),
            threads=int(self.spn_threads.value()),
            use_mpi=bool(self.chk_mpi.isChecked()),
            mpi_ranks=int(self.spn_mpi_ranks.value()),
            mpi_extra_args=self.edt_mpi_args.text().strip(),
            gmsh_executable=self.edt_gmsh.text().strip() or "gmsh",
            mesh_max_size_m=float(self.spn_clmax.value()),
            mesh_min_size_m=float(self.spn_clmin.value()),
            target_fmax_hz=float(self.edt_target_fmax.text()),
            wire_radius_m=float(self.spn_wire_rad.value()),
            source_type=self.cmb_source.currentData(),
            k_dir_x=kx,
            k_dir_y=ky,
            k_dir_z=kz,
            e0_x=ex,
            e0_y=ey,
            e0_z=ez,
            r_ref_x=rx,
            r_ref_y=ry,
            r_ref_z=rz,
            port_pos_x=px,
            port_pos_y=py,
            port_pos_z=pz,
            td_waveform=self.cmb_td_wave.currentData(),
            amplitude=float(self.spn_amp.value()),
            t0_s=float(self.edt_t0.text()),
            sigma_s=float(self.edt_sigma.text()),
            center_freq_hz=float(self.edt_f0.text()),
            max_degree=int(self.spn_max_deg.value()),
            scale_s=float(self.edt_scale_s.text()),
            out_t_start_s=float(self.edt_t_start.text()),
            out_t_end_s=float(self.edt_t_end.text()),
            out_n_times=int(self.spn_n_times.value()),
            fd_waveform=self.cmb_fd_wave.currentData(),
            freq_start_hz=float(self.edt_fstart.text()),
            freq_end_hz=float(self.edt_fend.text()),
            num_freqs=int(self.spn_nfreqs.value()),
            hob_order=int(self.spn_hob_order.value()),
            run_current_postproc=bool(self.chk_post_cur.isChecked()),
            run_scattering_postproc=bool(self.chk_post_rcs.isChecked()),
            postproc_rcs_freq_hz=float(self.edt_post_freq.text()),
        )

    def _on_accept(self) -> None:
        try:
            cfg = self.build_config()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid Parameter", str(exc))
            return
        errs = core.validate_config(cfg)
        if errs:
            QtWidgets.QMessageBox.warning(
                self, "Invalid Configuration", "\n".join(f"- {e}" for e in errs)
            )
            return
        self._cfg = cfg
        self.accept()

    def result_config(self) -> core.SimulationConfig:
        return self._cfg
