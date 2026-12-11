"""Pure-Python core logic for the EM-MOD FreeCAD Workbench.

Kept free of FreeCAD and Qt imports so configuration generation, validation,
binary discovery, Gmsh meshing commands, and post-processing pipelines can be
unit-tested independently in any standard Python 3 environment.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

C0_M_S = 299792458.0

SOLVER_FAMILIES = ("td_rwg", "fd_rwg", "fd_hob")
IMPLEMENTATIONS = ("c", "cpp", "python")
SOLVER_BACKENDS = ("auto", "cpu", "lapack", "cuda")
STORAGE_MODES = ("in_core", "out_of_core")
SOURCE_TYPES = ("plane_wave", "wire_port")
TD_WAVEFORMS = ("gaussian", "gaussian_deriv", "mod_gaussian", "triangular")
FD_WAVEFORMS = ("unit", "gaussian")


@dataclass
class SimulationConfig:
    """Complete configuration for an EM-MOD simulation job from FreeCAD."""

    # General / paths
    repo_root: str = ""
    work_dir: str = ""
    mesh_source: str = "freecad_selection"  # "freecad_selection" | "existing_msh"
    existing_msh_path: str = ""
    selected_object_names: str = ""  # comma-separated FreeCAD object names

    # Solver selection
    solver_family: str = "td_rwg"  # "td_rwg" | "fd_rwg" | "fd_hob"
    implementation: str = "cpp"  # "c" | "cpp" | "python" (python only for td_rwg)
    solver_backend: str = "auto"  # "auto" | "cpu" | "lapack" | "cuda"
    storage_mode: str = "in_core"  # "in_core" | "out_of_core"
    ooc_dir: str = "/tmp/em_mod_ooc"
    ooc_max_mem_gib: float = 0.0
    ooc_slab_cols: int = 0
    ooc_keep_files: bool = False
    threads: int = 0
    verbose: bool = True

    # MPI execution
    use_mpi: bool = False
    mpi_ranks: int = 2
    mpi_extra_args: str = ""

    # Meshing (FreeCAD -> STEP -> Gmsh ASCII .msh v4.1)
    gmsh_executable: str = "gmsh"
    mesh_max_size_m: float = 0.0  # <= 0 uses auto lambda/10 at target_fmax_hz
    mesh_min_size_m: float = 0.0
    target_fmax_hz: float = 30.0e6
    wire_radius_m: float = 0.001

    # Excitation
    source_type: str = "plane_wave"  # "plane_wave" | "wire_port"
    k_dir_x: float = -1.0
    k_dir_y: float = 0.0
    k_dir_z: float = 0.0
    e0_x: float = 0.0
    e0_y: float = 1.0
    e0_z: float = 0.0
    r_ref_x: float = 0.0
    r_ref_y: float = 0.0
    r_ref_z: float = 0.0
    port_pos_x: float = 0.0
    port_pos_y: float = 0.0
    port_pos_z: float = 0.0

    # Time-domain parameters
    td_waveform: str = "gaussian"
    amplitude: float = 1.0
    t0_s: float = 2.0e-7
    sigma_s: float = 2.0e-8
    center_freq_hz: float = 30.0e6
    max_degree: int = 60
    scale_s: float = 0.0  # <= 0 selects Appendix C optimal s_opt
    out_t_start_s: float = 0.0
    out_t_end_s: float = 6.0e-7
    out_n_times: int = 201

    # Frequency-domain parameters
    fd_waveform: str = "unit"
    freq_start_hz: float = 30.0e6
    freq_end_hz: float = 30.0e6
    num_freqs: int = 1
    hob_order: int = 3  # 1..4 for freq_domain/hob

    # Post-processing (TD utilities + HOB .msh current map)
    run_current_postproc: bool = True
    run_scattering_postproc: bool = False
    postproc_rcs_freq_hz: float = 30.0e6

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "SimulationConfig":
        raw = json.loads(text)
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


def find_repo_root(start_path: Optional[str] = None) -> Optional[Path]:
    """Locate the em-mod repository root, resolving symlinks cleanly."""
    candidates: List[Path] = []
    if start_path:
        candidates.append(Path(start_path).resolve())
    candidates.append(Path(__file__).resolve())
    candidates.append(Path.cwd().resolve())

    for base in candidates:
        cur = base if base.is_dir() else base.parent
        for _ in range(8):
            if (
                (cur / "time_domain").is_dir()
                and (cur / "freq_domain").is_dir()
                and (cur / "README.md").is_file()
            ):
                return cur
            if cur.parent == cur:
                break
            cur = cur.parent
    return None


def effective_repo_root(cfg: SimulationConfig) -> Optional[Path]:
    """Return configured repo_root if valid, else auto-detect."""
    if cfg.repo_root:
        p = Path(cfg.repo_root).expanduser().resolve()
        if (p / "time_domain").is_dir() and (p / "freq_domain").is_dir():
            return p
    return find_repo_root()


def effective_mesh_size_m(cfg: SimulationConfig) -> float:
    """Return mesh max element size in meters (explicit or lambda/10)."""
    if cfg.mesh_max_size_m > 0.0:
        return cfg.mesh_max_size_m
    fmax = cfg.target_fmax_hz if cfg.target_fmax_hz > 0.0 else 30.0e6
    # HOB cubic patches allow coarser elements (~lambda/3); RWG uses lambda/10.
    elems_per_wavelength = 3.0 if cfg.solver_family == "fd_hob" else 10.0
    return C0_M_S / (elems_per_wavelength * fmax)


def validate_config(cfg: SimulationConfig) -> List[str]:
    """Validate simulation configuration and return a list of error messages."""
    errors: List[str] = []

    if cfg.solver_family not in SOLVER_FAMILIES:
        errors.append(f"Unsupported solver_family '{cfg.solver_family}'.")
    if cfg.implementation not in IMPLEMENTATIONS:
        errors.append(f"Unsupported implementation '{cfg.implementation}'.")
    if cfg.implementation == "python" and cfg.solver_family != "td_rwg":
        errors.append(
            "Python implementation is only available for Time-Domain RWG (td_rwg)."
        )
    if cfg.solver_backend not in SOLVER_BACKENDS:
        errors.append(f"Unsupported solver_backend '{cfg.solver_backend}'.")
    if cfg.storage_mode not in STORAGE_MODES:
        errors.append(f"Unsupported storage_mode '{cfg.storage_mode}'.")
    if cfg.storage_mode == "out_of_core" and cfg.solver_family == "fd_rwg":
        errors.append(
            "Out-of-core storage is supported for td_rwg and fd_hob (not fd_rwg)."
        )
    if cfg.source_type not in SOURCE_TYPES:
        errors.append(f"Unsupported source_type '{cfg.source_type}'.")
    if cfg.source_type == "wire_port" and cfg.solver_family == "fd_hob":
        errors.append(
            "freq_domain/hob supports plane_wave excitation on quad surfaces only."
        )

    if cfg.mesh_source == "existing_msh":
        if not cfg.existing_msh_path.strip():
            errors.append("Existing .msh path must be specified.")
    elif cfg.mesh_source != "freecad_selection":
        errors.append(f"Unknown mesh_source '{cfg.mesh_source}'.")

    if cfg.solver_family == "td_rwg":
        if cfg.max_degree < 0:
            errors.append("max_degree must be >= 0.")
        if cfg.sigma_s <= 0.0:
            errors.append("sigma_s must be > 0.")
        if cfg.out_n_times < 2:
            errors.append("out_n_times must be >= 2.")
        if cfg.out_t_end_s <= cfg.out_t_start_s:
            errors.append("out_t_end_s must be greater than out_t_start_s.")
    else:
        if cfg.freq_start_hz <= 0.0 or cfg.freq_end_hz <= 0.0:
            errors.append("Frequencies must be > 0 Hz.")
        if cfg.num_freqs < 1:
            errors.append("num_freqs must be >= 1.")
        if cfg.num_freqs > 1 and cfg.freq_end_hz < cfg.freq_start_hz:
            errors.append("freq_end_hz must be >= freq_start_hz.")
        if cfg.solver_family == "fd_hob" and not (1 <= cfg.hob_order <= 4):
            errors.append("hob_order must be between 1 and 4.")

    if cfg.use_mpi and cfg.mpi_ranks < 1:
        errors.append("mpi_ranks must be >= 1.")
    if cfg.wire_radius_m <= 0.0:
        errors.append("wire_radius_m must be > 0.")

    k_norm2 = cfg.k_dir_x ** 2 + cfg.k_dir_y ** 2 + cfg.k_dir_z ** 2
    e_norm2 = cfg.e0_x ** 2 + cfg.e0_y ** 2 + cfg.e0_z ** 2
    if cfg.source_type == "plane_wave":
        if k_norm2 <= 0.0:
            errors.append("Plane-wave k_dir must be a non-zero vector.")
        if e_norm2 <= 0.0:
            errors.append("Plane-wave E0 polarization must be a non-zero vector.")

    return errors


def build_gmsh_command(
    input_cad_path: Path, output_msh_path: Path, cfg: SimulationConfig
) -> List[str]:
    """Build the Gmsh CLI command to mesh a STEP/BREP CAD file into ASCII .msh v4.1."""
    gmsh_bin = cfg.gmsh_executable.strip() or "gmsh"
    clmax = effective_mesh_size_m(cfg)
    cmd = [
        gmsh_bin,
        str(input_cad_path),
        "-2",
        "-format",
        "msh41",
        "-clmax",
        f"{clmax:.6g}",
    ]
    if cfg.mesh_min_size_m > 0.0:
        cmd.extend(["-clmin", f"{cfg.mesh_min_size_m:.6g}"])
    if cfg.solver_family == "fd_hob":
        # Generate all-quad bilinear surface patches required by Sarkar HOB.
        cmd.extend(
            [
                "-string",
                "Mesh.RecombineAll=1;",
                "-string",
                "Mesh.RecombinationAlgorithm=1;",
                "-string",
                "Mesh.SubdivisionAlgorithm=1;",
            ]
        )
    cmd.extend(["-o", str(output_msh_path)])
    return cmd


def output_file_paths(cfg: SimulationConfig, out_dir: Path) -> Dict[str, Path]:
    """Return canonical output file paths for a simulation run directory."""
    paths: Dict[str, Path] = {
        "solver_cfg": out_dir / "em_mod_run.cfg",
        "step_file": out_dir / "model.step",
        "mesh_file": out_dir / (
            "model_quad.msh" if cfg.solver_family == "fd_hob" else "model.msh"
        ),
    }
    if cfg.solver_family == "td_rwg":
        paths["laguerre_csv"] = out_dir / "weights_laguerre.csv"
        paths["time_csv"] = out_dir / "weights_time.csv"
        paths["current_cfg"] = out_dir / "post_current.cfg"
        paths["current_msh"] = out_dir / "current_dist.msh"
        paths["current_summary_csv"] = out_dir / "current_summary.csv"
        paths["scattering_cfg"] = out_dir / "post_scattering.cfg"
        paths["scattering_msh"] = out_dir / "scattering_pattern.msh"
        paths["scattering_csv"] = out_dir / "scattering_pattern.csv"
    elif cfg.solver_family == "fd_rwg":
        paths["freq_csv"] = out_dir / "fd_rwg_weights.csv"
    elif cfg.solver_family == "fd_hob":
        paths["freq_csv"] = out_dir / "fd_hob_weights.csv"
        paths["current_msh"] = out_dir / "fd_hob_current.msh"
    return paths


def generate_solver_cfg(
    cfg: SimulationConfig, mesh_path: Path, out_dir: Path
) -> str:
    """Generate the em-mod .cfg file text for TD RWG, FD RWG, or FD HOB."""
    paths = output_file_paths(cfg, out_dir)
    lines: List[str] = [
        "# Generated by EM-MOD FreeCAD Workbench",
        f"mesh = {mesh_path}",
    ]

    if cfg.solver_family == "td_rwg":
        lines.extend(
            [
                f"wire_radius = {cfg.wire_radius_m:.6g}",
                f"source = {cfg.source_type}",
            ]
        )
        if cfg.source_type == "plane_wave":
            lines.extend(
                [
                    f"k_dir = {cfg.k_dir_x:.6g}, {cfg.k_dir_y:.6g}, {cfg.k_dir_z:.6g}",
                    f"E0 = {cfg.e0_x:.6g}, {cfg.e0_y:.6g}, {cfg.e0_z:.6g}",
                    f"r_ref = {cfg.r_ref_x:.6g}, {cfg.r_ref_y:.6g}, {cfg.r_ref_z:.6g}",
                ]
            )
        else:
            lines.append(
                f"port_pos = {cfg.port_pos_x:.6g}, {cfg.port_pos_y:.6g}, {cfg.port_pos_z:.6g}"
            )

        lines.extend(
            [
                f"waveform = {cfg.td_waveform}",
                f"amplitude = {cfg.amplitude:.6g}",
                f"t0 = {cfg.t0_s:.6g}",
                f"sigma = {cfg.sigma_s:.6g}",
            ]
        )
        if cfg.td_waveform == "mod_gaussian":
            lines.append(f"f0 = {cfg.center_freq_hz:.6g}")

        lines.extend(
            [
                f"max_degree = {cfg.max_degree}",
                f"scale_s = {cfg.scale_s:.6g}",
                f"solver = {cfg.solver_backend}",
                f"storage = {cfg.storage_mode}",
            ]
        )
        if cfg.storage_mode == "out_of_core":
            lines.append(f"ooc_dir = {cfg.ooc_dir}")
            if cfg.ooc_max_mem_gib > 0.0:
                lines.append(f"ooc_max_mem_gib = {cfg.ooc_max_mem_gib:.4g}")
            if cfg.ooc_slab_cols > 0:
                lines.append(f"ooc_slab_cols = {cfg.ooc_slab_cols}")
            lines.append(f"ooc_keep_files = {1 if cfg.ooc_keep_files else 0}")

        lines.extend(
            [
                f"threads = {cfg.threads}",
                f"verbose = {'true' if cfg.verbose else 'false'}",
                f"out_laguerre_csv = {paths['laguerre_csv']}",
                f"out_time_csv = {paths['time_csv']}",
                f"out_t_start = {cfg.out_t_start_s:.6g}",
                f"out_t_end = {cfg.out_t_end_s:.6g}",
                f"out_n_times = {cfg.out_n_times}",
            ]
        )

    elif cfg.solver_family == "fd_rwg":
        lines.extend(
            [
                f"wire_radius = {cfg.wire_radius_m:.6g}",
                f"source = {cfg.source_type}",
            ]
        )
        if cfg.source_type == "plane_wave":
            lines.extend(
                [
                    f"k_dir = {cfg.k_dir_x:.6g}, {cfg.k_dir_y:.6g}, {cfg.k_dir_z:.6g}",
                    f"E0 = {cfg.e0_x:.6g}, {cfg.e0_y:.6g}, {cfg.e0_z:.6g}",
                    f"r_ref = {cfg.r_ref_x:.6g}, {cfg.r_ref_y:.6g}, {cfg.r_ref_z:.6g}",
                ]
            )
        else:
            lines.append(
                f"port_pos = {cfg.port_pos_x:.6g}, {cfg.port_pos_y:.6g}, {cfg.port_pos_z:.6g}"
            )
        lines.extend(
            [
                f"waveform = {cfg.fd_waveform}",
                f"amplitude = {cfg.amplitude:.6g}",
            ]
        )
        if cfg.fd_waveform == "gaussian":
            lines.extend(
                [
                    f"t0 = {cfg.t0_s:.6g}",
                    f"sigma = {cfg.sigma_s:.6g}",
                ]
            )
        if cfg.num_freqs <= 1:
            lines.append(f"freq = {cfg.freq_start_hz:.6g}")
        else:
            lines.extend(
                [
                    f"freq_start = {cfg.freq_start_hz:.6g}",
                    f"freq_end = {cfg.freq_end_hz:.6g}",
                    f"num_freqs = {cfg.num_freqs}",
                ]
            )
        lines.extend(
            [
                f"solver = {cfg.solver_backend}",
                f"threads = {cfg.threads}",
                f"verbose = {'true' if cfg.verbose else 'false'}",
                f"out_freq_csv = {paths['freq_csv']}",
            ]
        )

    elif cfg.solver_family == "fd_hob":
        lines.extend(
            [
                f"order = {cfg.hob_order}",
                f"k_dir = {cfg.k_dir_x:.6g}, {cfg.k_dir_y:.6g}, {cfg.k_dir_z:.6g}",
                f"E0 = {cfg.e0_x:.6g}, {cfg.e0_y:.6g}, {cfg.e0_z:.6g}",
                f"r_ref = {cfg.r_ref_x:.6g}, {cfg.r_ref_y:.6g}, {cfg.r_ref_z:.6g}",
                f"waveform = {cfg.fd_waveform}",
                f"amplitude = {cfg.amplitude:.6g}",
            ]
        )
        if cfg.fd_waveform == "gaussian":
            lines.extend(
                [
                    f"t0 = {cfg.t0_s:.6g}",
                    f"sigma = {cfg.sigma_s:.6g}",
                ]
            )
        if cfg.num_freqs <= 1:
            lines.append(f"freq = {cfg.freq_start_hz:.6g}")
        else:
            lines.extend(
                [
                    f"freq_start = {cfg.freq_start_hz:.6g}",
                    f"freq_end = {cfg.freq_end_hz:.6g}",
                    f"num_freqs = {cfg.num_freqs}",
                ]
            )
        lines.extend(
            [
                f"solver = {cfg.solver_backend}",
                f"storage = {cfg.storage_mode}",
            ]
        )
        if cfg.storage_mode == "out_of_core":
            lines.append(f"ooc_dir = {cfg.ooc_dir}")
            if cfg.ooc_max_mem_gib > 0.0:
                lines.append(f"ooc_max_mem_gib = {cfg.ooc_max_mem_gib:.4g}")
            if cfg.ooc_slab_cols > 0:
                lines.append(f"ooc_slab_cols = {cfg.ooc_slab_cols}")
            lines.append(f"ooc_keep_files = {1 if cfg.ooc_keep_files else 0}")
        lines.extend(
            [
                f"threads = {cfg.threads}",
                f"verbose = {'true' if cfg.verbose else 'false'}",
                f"out_freq_csv = {paths['freq_csv']}",
                f"out_current_msh = {paths['current_msh']}",
            ]
        )

    return "\n".join(lines) + "\n"


def generate_current_postproc_cfg(
    cfg: SimulationConfig, solver_cfg_path: Path, out_dir: Path
) -> str:
    """Generate a current_distribution.py config for time-domain post-processing."""
    paths = output_file_paths(cfg, out_dir)
    n_snaps = min(26, max(2, cfg.out_n_times))
    lines = [
        "# Generated by EM-MOD FreeCAD Workbench",
        f"solver_config = {solver_cfg_path}",
        "domain = time",
        f"t_start = {cfg.out_t_start_s:.6g}",
        f"t_end = {cfg.out_t_end_s:.6g}",
        f"n_times = {n_snaps}",
        "log_scale = true",
        "include_vectors = false",
        f"out_msh = {paths['current_msh']}",
        f"out_summary_csv = {paths['current_summary_csv']}",
    ]
    return "\n".join(lines) + "\n"


def generate_scattering_postproc_cfg(
    cfg: SimulationConfig, solver_cfg_path: Path, out_dir: Path
) -> str:
    """Generate a scattering_pattern.py config for 3D RCS / radiation pattern."""
    paths = output_file_paths(cfg, out_dir)
    mode = "rcs" if cfg.source_type == "plane_wave" else "radiation"
    freq = cfg.postproc_rcs_freq_hz if cfg.postproc_rcs_freq_hz > 0.0 else 30.0e6
    lines = [
        "# Generated by EM-MOD FreeCAD Workbench",
        f"solver_config = {solver_cfg_path}",
        f"mode = {mode}",
        f"frequencies_hz = {freq:.6g}",
        "n_theta = 37",
        "n_phi = 72",
        "scale_mode = db",
        "db_dynamic_range = 40.0",
        "embed_mesh = true",
        f"out_msh = {paths['scattering_msh']}",
        f"out_csv = {paths['scattering_csv']}",
    ]
    return "\n".join(lines) + "\n"


def resolve_solver_binary(
    cfg: SimulationConfig, repo_root: Path
) -> Tuple[List[str], Path, Dict[str, str]]:
    """Resolve the solver executable (or Python module), working directory, and env."""
    env: Dict[str, str] = {}
    if cfg.solver_family == "td_rwg":
        cwd = repo_root / "time_domain"
        if cfg.implementation == "c":
            cmd = [str(cwd / "c_code" / "build" / "em_mod")]
        elif cfg.implementation == "cpp":
            cmd = [str(cwd / "cpp_code" / "build" / "em_mod_cpp")]
        else:
            py = shutil.which("python3") or "python3"
            cmd = [py, "-m", "td_efie_mod"]
            env["PYTHONPATH"] = str(cwd / "python_code")
    elif cfg.solver_family == "fd_rwg":
        cwd = repo_root / "freq_domain" / "rwg"
        if cfg.implementation == "c":
            cmd = [str(cwd / "c_code" / "build" / "em_fd")]
        else:
            cmd = [str(cwd / "cpp_code" / "build" / "em_fd_cpp")]
    elif cfg.solver_family == "fd_hob":
        cwd = repo_root / "freq_domain" / "hob"
        if cfg.implementation == "c":
            cmd = [str(cwd / "c_code" / "build" / "em_hob")]
        else:
            cmd = [str(cwd / "cpp_code" / "build" / "em_hob_cpp")]
    else:
        raise ValueError(f"Unsupported solver_family '{cfg.solver_family}'")

    return cmd, cwd, env


def build_solver_command(
    cfg: SimulationConfig, repo_root: Path, solver_cfg_path: Path
) -> Tuple[List[str], Path, Dict[str, str]]:
    """Build the full solver command line (including optional mpirun wrapper)."""
    base_cmd, cwd, env = resolve_solver_binary(cfg, repo_root)
    cmd: List[str] = []
    if cfg.use_mpi and cfg.implementation != "python":
        mpirun = shutil.which("mpirun") or "mpirun"
        cmd.extend([mpirun, "-np", str(cfg.mpi_ranks)])
        if cfg.mpi_extra_args.strip():
            cmd.extend(cfg.mpi_extra_args.strip().split())
    cmd.extend(base_cmd)
    cmd.append(str(solver_cfg_path))
    return cmd, cwd, env


def build_estimator_command(
    repo_root: Path, solver_cfg_path: Path
) -> Tuple[List[str], Path]:
    """Build command to run time_domain/utils/estimate_resources.py."""
    py = shutil.which("python3") or "python3"
    cwd = repo_root / "time_domain"
    script = cwd / "utils" / "estimate_resources.py"
    return [py, str(script), str(solver_cfg_path)], cwd


def build_postproc_commands(
    cfg: SimulationConfig,
    repo_root: Path,
    solver_cfg_path: Path,
    out_dir: Path,
) -> List[Tuple[str, List[str], Path]]:
    """Return optional post-processing (label, cmd, cwd) steps after TD solve."""
    if cfg.solver_family != "td_rwg":
        return []
    py = shutil.which("python3") or "python3"
    cwd = repo_root / "time_domain"
    paths = output_file_paths(cfg, out_dir)
    steps: List[Tuple[str, List[str], Path]] = []

    if cfg.run_current_postproc:
        paths["current_cfg"].write_text(
            generate_current_postproc_cfg(cfg, solver_cfg_path, out_dir),
            encoding="utf-8",
        )
        steps.append(
            (
                "Current distribution (.msh)",
                [
                    py,
                    str(cwd / "utils" / "current_distribution.py"),
                    str(paths["current_cfg"]),
                ],
                cwd,
            )
        )

    if cfg.run_scattering_postproc:
        paths["scattering_cfg"].write_text(
            generate_scattering_postproc_cfg(cfg, solver_cfg_path, out_dir),
            encoding="utf-8",
        )
        steps.append(
            (
                "3D Scattering / Radiation pattern (.msh)",
                [
                    py,
                    str(cwd / "utils" / "scattering_pattern.py"),
                    str(paths["scattering_cfg"]),
                ],
                cwd,
            )
        )

    return steps


def find_result_msh_files(cfg: SimulationConfig, out_dir: Path) -> List[Path]:
    """Return existing visualization .msh files produced by a run."""
    paths = output_file_paths(cfg, out_dir)
    found: List[Path] = []
    for key in ("current_msh", "scattering_msh"):
        p = paths.get(key)
        if p and p.is_file():
            found.append(p)
    return found


def check_binary_exists(cfg: SimulationConfig, repo_root: Path) -> Tuple[bool, str]:
    """Check whether the selected solver executable exists on disk."""
    cmd, _, _ = resolve_solver_binary(cfg, repo_root)
    if cfg.implementation == "python":
        py_ok = shutil.which(cmd[0]) is not None
        return py_ok, cmd[0]
    exe = Path(cmd[0])
    return exe.is_file() and os.access(exe, os.X_OK), str(exe)
