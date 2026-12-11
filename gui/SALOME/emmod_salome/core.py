"""Pure-Python core logic for the EM-MOD SALOME Plugin.

Decoupled from SALOME and Qt so configuration generation, validation,
UNV -> Gmsh ASCII .msh conversion, binary discovery, MPI wrapping, and
post-processing can be unit-tested in any standard Python 3 environment.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SOLVER_FAMILIES = ("td_rwg", "fd_rwg", "fd_hob")
IMPLEMENTATIONS = ("c", "cpp", "python")
SOLVER_BACKENDS = ("auto", "cpu", "lapack", "cuda")
STORAGE_MODES = ("in_core", "out_of_core")
SOURCE_TYPES = ("plane_wave", "wire_port")
TD_WAVEFORMS = ("gaussian", "gaussian_deriv", "mod_gaussian", "triangular")
FD_WAVEFORMS = ("unit", "gaussian")


@dataclass
class SimulationConfig:
    """Complete configuration for an EM-MOD simulation job from SALOME."""

    # Paths & geometry source
    repo_root: str = ""
    work_dir: str = "/tmp/em_mod_salome_run"
    mesh_source: str = "salome_selection"  # "salome_selection" | "existing_msh"
    existing_msh_path: str = ""
    gmsh_executable: str = "gmsh"
    unv_scale_factor: float = 1.0  # e.g. 0.001 if SALOME model is in mm instead of m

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

    # Wire & excitation
    wire_radius_m: float = 0.001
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
    scale_s: float = 0.0
    out_t_start_s: float = 0.0
    out_t_end_s: float = 6.0e-7
    out_n_times: int = 201

    # Frequency-domain parameters
    fd_waveform: str = "unit"
    freq_start_hz: float = 30.0e6
    freq_end_hz: float = 30.0e6
    num_freqs: int = 1
    hob_order: int = 3

    # Post-processing (TD utilities + HOB .msh current map)
    run_current_postproc: bool = True
    run_scattering_postproc: bool = False
    postproc_rcs_freq_hz: float = 30.0e6

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "SimulationConfig":
        raw = json.loads(text)
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in valid})


def default_config_path() -> Path:
    return Path.home() / ".config" / "salome" / "em_mod_last_config.json"


def load_saved_config(path: Optional[Path] = None) -> SimulationConfig:
    p = path or default_config_path()
    if p.is_file():
        try:
            cfg = SimulationConfig.from_json(p.read_text(encoding="utf-8"))
            if not cfg.repo_root:
                root = find_repo_root()
                if root:
                    cfg.repo_root = str(root)
            return cfg
        except Exception:
            pass
    cfg = SimulationConfig()
    root = find_repo_root()
    if root:
        cfg.repo_root = str(root)
    return cfg


def save_config(cfg: SimulationConfig, path: Optional[Path] = None) -> Path:
    p = path or default_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(cfg.to_json(), encoding="utf-8")
    return p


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
    if cfg.repo_root:
        p = Path(cfg.repo_root).expanduser().resolve()
        if (p / "time_domain").is_dir() and (p / "freq_domain").is_dir():
            return p
    return find_repo_root()


def validate_config(cfg: SimulationConfig) -> List[str]:
    """Validate simulation configuration and return human-readable error strings."""
    errors: List[str] = []

    if cfg.solver_family not in SOLVER_FAMILIES:
        errors.append(f"Unsupported solver_family '{cfg.solver_family}'.")
    if cfg.implementation not in IMPLEMENTATIONS:
        errors.append(f"Unsupported implementation '{cfg.implementation}'.")
    if cfg.implementation == "python" and cfg.solver_family != "td_rwg":
        errors.append("Python implementation is only available for Time-Domain RWG (td_rwg).")
    if cfg.solver_backend not in SOLVER_BACKENDS:
        errors.append(f"Unsupported solver_backend '{cfg.solver_backend}'.")
    if cfg.storage_mode not in STORAGE_MODES:
        errors.append(f"Unsupported storage_mode '{cfg.storage_mode}'.")
    if cfg.storage_mode == "out_of_core" and cfg.solver_family == "fd_rwg":
        errors.append("Out-of-core storage is supported for td_rwg and fd_hob (not fd_rwg).")
    if cfg.source_type not in SOURCE_TYPES:
        errors.append(f"Unsupported source_type '{cfg.source_type}'.")
    if cfg.source_type == "wire_port" and cfg.solver_family == "fd_hob":
        errors.append("freq_domain/hob supports plane_wave excitation on quad surfaces only.")

    if cfg.mesh_source == "existing_msh":
        if not cfg.existing_msh_path.strip():
            errors.append("Existing .msh path must be specified.")
    elif cfg.mesh_source != "salome_selection":
        errors.append(f"Unknown mesh_source '{cfg.mesh_source}'.")

    if cfg.unv_scale_factor <= 0.0:
        errors.append("unv_scale_factor must be > 0.")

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

    if cfg.source_type == "plane_wave":
        if (cfg.k_dir_x ** 2 + cfg.k_dir_y ** 2 + cfg.k_dir_z ** 2) <= 0.0:
            errors.append("Plane-wave k_dir must be a non-zero vector.")
        if (cfg.e0_x ** 2 + cfg.e0_y ** 2 + cfg.e0_z ** 2) <= 0.0:
            errors.append("Plane-wave E0 polarization must be a non-zero vector.")

    return errors


def build_unv_to_msh_command(
    unv_path: Path, output_msh_path: Path, cfg: SimulationConfig
) -> List[str]:
    """Build the Gmsh CLI command converting SALOME's .unv export to ASCII .msh v4.1."""
    gmsh_bin = cfg.gmsh_executable.strip() or "gmsh"
    cmd = [gmsh_bin, str(unv_path)]
    if abs(cfg.unv_scale_factor - 1.0) > 1e-12:
        cmd.extend(["-string", f"Mesh.ScalingFactor={cfg.unv_scale_factor:.12g};"])
    cmd.extend(["-save", "-format", "msh41", "-o", str(output_msh_path)])
    return cmd


def output_file_paths(cfg: SimulationConfig, out_dir: Path) -> Dict[str, Path]:
    """Return canonical intermediate and output paths for a SALOME run directory."""
    paths: Dict[str, Path] = {
        "solver_cfg": out_dir / "em_mod_run.cfg",
        "unv_file": out_dir / "salome_export.unv",
        "mesh_file": out_dir / (
            "salome_quad.msh" if cfg.solver_family == "fd_hob" else "salome_mesh.msh"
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
    """Generate the em-mod .cfg text for TD RWG, FD RWG, or FD HOB."""
    paths = output_file_paths(cfg, out_dir)
    lines: List[str] = [
        "# Generated by EM-MOD SALOME Plugin",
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
            lines.extend([f"t0 = {cfg.t0_s:.6g}", f"sigma = {cfg.sigma_s:.6g}"])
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
            lines.extend([f"t0 = {cfg.t0_s:.6g}", f"sigma = {cfg.sigma_s:.6g}"])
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
    paths = output_file_paths(cfg, out_dir)
    n_snaps = min(26, max(2, cfg.out_n_times))
    return "\n".join(
        [
            "# Generated by EM-MOD SALOME Plugin",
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
    ) + "\n"


def generate_scattering_postproc_cfg(
    cfg: SimulationConfig, solver_cfg_path: Path, out_dir: Path
) -> str:
    paths = output_file_paths(cfg, out_dir)
    mode = "rcs" if cfg.source_type == "plane_wave" else "radiation"
    freq = cfg.postproc_rcs_freq_hz if cfg.postproc_rcs_freq_hz > 0.0 else 30.0e6
    return "\n".join(
        [
            "# Generated by EM-MOD SALOME Plugin",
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
    ) + "\n"


def resolve_solver_binary(
    cfg: SimulationConfig, repo_root: Path
) -> Tuple[List[str], Path, Dict[str, str]]:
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
        cmd = [
            str(
                cwd
                / ("c_code" if cfg.implementation == "c" else "cpp_code")
                / "build"
                / ("em_fd" if cfg.implementation == "c" else "em_fd_cpp")
            )
        ]
    elif cfg.solver_family == "fd_hob":
        cwd = repo_root / "freq_domain" / "hob"
        cmd = [
            str(
                cwd
                / ("c_code" if cfg.implementation == "c" else "cpp_code")
                / "build"
                / ("em_hob" if cfg.implementation == "c" else "em_hob_cpp")
            )
        ]
    else:
        raise ValueError(f"Unsupported solver_family '{cfg.solver_family}'")
    return cmd, cwd, env


def build_solver_command(
    cfg: SimulationConfig, repo_root: Path, solver_cfg_path: Path
) -> Tuple[List[str], Path, Dict[str, str]]:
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
    py = shutil.which("python3") or "python3"
    cwd = repo_root / "time_domain"
    return [py, str(cwd / "utils" / "estimate_resources.py"), str(solver_cfg_path)], cwd


def build_postproc_commands(
    cfg: SimulationConfig,
    repo_root: Path,
    solver_cfg_path: Path,
    out_dir: Path,
) -> List[Tuple[str, List[str], Path]]:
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
                [py, str(cwd / "utils" / "current_distribution.py"), str(paths["current_cfg"])],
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
                [py, str(cwd / "utils" / "scattering_pattern.py"), str(paths["scattering_cfg"])],
                cwd,
            )
        )
    return steps


def find_result_msh_files(cfg: SimulationConfig, out_dir: Path) -> List[Path]:
    paths = output_file_paths(cfg, out_dir)
    found: List[Path] = []
    for key in ("current_msh", "scattering_msh"):
        p = paths.get(key)
        if p and p.is_file():
            found.append(p)
    return found


def check_binary_exists(cfg: SimulationConfig, repo_root: Path) -> Tuple[bool, str]:
    cmd, _, _ = resolve_solver_binary(cfg, repo_root)
    if cfg.implementation == "python":
        return shutil.which(cmd[0]) is not None, cmd[0]
    exe = Path(cmd[0])
    return exe.is_file() and os.access(exe, os.X_OK), str(exe)
