#!/usr/bin/env bash
# Runs INSIDE the temporary GCE builder VM to install OpenMPI, NCCL, cuSOLVERMp,
# NVMe RAID tooling, and compile all em-mod C/CUDA/MPI solvers into /opt/em-mod/bin.
#
# Typically invoked automatically by cluster/image_build/build_image.sh after
# cloning the repository to /opt/em-mod/src.
set -euo pipefail

LOG_FILE="/var/log/em-mod-image-build.log"
DONE_MARKER="/var/tmp/em-mod-image-build.done"
FAIL_MARKER="/var/tmp/em-mod-image-build.failed"
exec > >(tee -a "${LOG_FILE}") 2>&1

on_error() {
  local rc=$?
  echo "[bake_node] ERROR: build failed at line $1 (exit code ${rc})." >&2
  echo "exit_code=${rc} line=$1" > "${FAIL_MARKER}"
  exit "${rc}"
}
trap 'on_error ${LINENO}' ERR

SRC_DIR="/opt/em-mod/src"
BIN_DIR="/opt/em-mod/bin"
VENV_DIR="/opt/em-mod-mpvenv"
CUDA_ARCHES="75,80,89,90"
PRECISION="both"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src-dir)     SRC_DIR="$2"; shift 2 ;;
    --bin-dir)     BIN_DIR="$2"; shift 2 ;;
    --cuda-arches) CUDA_ARCHES="$2"; shift 2 ;;
    --precision)   PRECISION="$2"; shift 2 ;;
    *) echo "[bake_node] Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "${PRECISION}" in
  double|float|both) ;;
  *) echo "[bake_node] Error: --precision must be double, float, or both (got '${PRECISION}')" >&2; exit 2 ;;
esac

echo "[bake_node] Starting image bake: src=${SRC_DIR} arches=${CUDA_ARCHES} precision=${PRECISION}"
rm -f "${DONE_MARKER}" "${FAIL_MARKER}"

echo "[bake_node] 1/5 Installing system packages (OpenMPI, LAPACK/BLAS, mdadm, jq, Python venv)..."
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  build-essential \
  ca-certificates \
  git \
  jq \
  libblas-dev \
  liblapack-dev \
  libopenmpi-dev \
  mdadm \
  openmpi-bin \
  python3-pip \
  python3-venv \
  time

echo "[bake_node] 2/5 Installing NVIDIA cuSOLVERMp + NCCL wheels into ${VENV_DIR}..."
rm -rf "${VENV_DIR}"
python3 -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/pip" install --no-cache-dir --upgrade pip
"${VENV_DIR}/bin/pip" install --no-cache-dir nvidia-cusolvermp-cu12 nvidia-nccl-cu12

PY_SITE="$("${VENV_DIR}/bin/python3" -c 'import site; print(site.getsitepackages()[0])')"
CSMP_DIR="${PY_SITE}/nvidia/cu12"
NCCL_DIR="${PY_SITE}/nvidia/nccl"
CUBMP_DIR="${PY_SITE}/nvidia/cublasmp"
NVRTC_DIR="${PY_SITE}/nvidia/cuda_nvrtc"
NVJIT_DIR="${PY_SITE}/nvidia/nvjitlink"

if [[ ! -e "${CSMP_DIR}/lib/libcusolverMp.so" && -e "${CSMP_DIR}/lib/libcusolverMp.so.0" ]]; then
  ln -sf libcusolverMp.so.0 "${CSMP_DIR}/lib/libcusolverMp.so"
fi
if [[ ! -e "${NCCL_DIR}/lib/libnccl.so" && -e "${NCCL_DIR}/lib/libnccl.so.2" ]]; then
  ln -sf libnccl.so.2 "${NCCL_DIR}/lib/libnccl.so"
fi

# Register runtime library paths globally via ldconfig so non-login MPI worker
# shells (orted over SSH) always resolve cuSOLVERMp / NCCL / CUDA libraries.
cat > /etc/ld.so.conf.d/em-mod-mpi.conf <<EOF
${CSMP_DIR}/lib
${NCCL_DIR}/lib
${CUBMP_DIR}/lib
${NVRTC_DIR}/lib
${NVJIT_DIR}/lib
/usr/local/cuda/lib64
EOF
ldconfig

cat > /etc/profile.d/em-mod-mpi.sh <<EOF
# Added by em-mod image builder (cluster/image_build/bake_node.sh)
export PATH="${BIN_DIR}:/usr/local/cuda/bin:\${PATH}"
export EM_MOD_BIN_DIR="${BIN_DIR}"
export EM_MOD_MPVENV="${VENV_DIR}"
export CUSOLVERMP_HOME="${CSMP_DIR}"
export NCCL_HOME="${NCCL_DIR}"
export LD_LIBRARY_PATH="${CSMP_DIR}/lib:${NCCL_DIR}/lib:${CUBMP_DIR}/lib:${NVRTC_DIR}/lib:${NVJIT_DIR}/lib:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}"
EOF
chmod 644 /etc/profile.d/em-mod-mpi.sh

# shellcheck disable=SC1091
source /etc/profile.d/em-mod-mpi.sh

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[bake_node] Error: nvcc not found in PATH (${PATH}). Ensure base image includes CUDA toolkit." >&2
  exit 1
fi
nvcc --version

# Build multi-arch NVCC gencode flags + PTX for highest SM (forward-compatible)
GENCODE_FLAGS=""
MAX_ARCH=0
IFS=',' read -ra ARCH_LIST <<< "${CUDA_ARCHES}"
for raw_arch in "${ARCH_LIST[@]}"; do
  arch="${raw_arch#sm_}"
  arch="${arch// /}"
  [[ -z "${arch}" ]] && continue
  GENCODE_FLAGS+=" -gencode=arch=compute_${arch},code=sm_${arch}"
  if (( arch > MAX_ARCH )); then
    MAX_ARCH="${arch}"
  fi
done
if (( MAX_ARCH > 0 )); then
  GENCODE_FLAGS+=" -gencode=arch=compute_${MAX_ARCH},code=compute_${MAX_ARCH}"
fi
NVCC_CMD="nvcc${GENCODE_FLAGS}"
echo "[bake_node] NVCC command: ${NVCC_CMD}"

mkdir -p "${BIN_DIR}"
NPROC="$(nproc)"

build_all_for_precision() {
  local prec="$1"
  local suffix="$2"
  echo "[bake_node] Building all C/CUDA/MPI solvers (PRECISION=${prec}, suffix='${suffix}')..."

  # 1. Time-domain RWG MOD
  if [[ -d "${SRC_DIR}/time_domain/c_code" ]]; then
    make -C "${SRC_DIR}/time_domain/c_code" clean
    make -C "${SRC_DIR}/time_domain/c_code" \
      USE_CUDA=1 USE_MPI=1 USE_NATIVE=0 PRECISION="${prec}" \
      CUSOLVERMP_HOME="${CUSOLVERMP_HOME}" NCCL_HOME="${NCCL_HOME}" \
      NVCC="${NVCC_CMD}" -j"${NPROC}" all build/test_mpi
    install -m 0755 "${SRC_DIR}/time_domain/c_code/build/em_mod" "${BIN_DIR}/em_mod${suffix}"
    if [[ -z "${suffix}" ]]; then
      install -m 0755 "${SRC_DIR}/time_domain/c_code/build/test_mpi" "${BIN_DIR}/test_mpi"
    fi
    make -C "${SRC_DIR}/time_domain/c_code" clean
  fi

  # 2. Frequency-domain RWG
  if [[ -d "${SRC_DIR}/freq_domain/rwg/c_code" ]]; then
    make -C "${SRC_DIR}/freq_domain/rwg/c_code" clean
    make -C "${SRC_DIR}/freq_domain/rwg/c_code" \
      USE_CUDA=1 USE_MPI=1 USE_NATIVE=0 PRECISION="${prec}" \
      CUSOLVERMP_HOME="${CUSOLVERMP_HOME}" NCCL_HOME="${NCCL_HOME}" \
      NVCC="${NVCC_CMD}" -j"${NPROC}" all build/test_fd_mpi
    install -m 0755 "${SRC_DIR}/freq_domain/rwg/c_code/build/em_fd" "${BIN_DIR}/em_fd${suffix}"
    if [[ -z "${suffix}" ]]; then
      install -m 0755 "${SRC_DIR}/freq_domain/rwg/c_code/build/test_fd_mpi" "${BIN_DIR}/test_fd_mpi"
    fi
    make -C "${SRC_DIR}/freq_domain/rwg/c_code" clean
  fi

  # 3. Frequency-domain Sarkar HOB (C)
  if [[ -d "${SRC_DIR}/freq_domain/hob/c_code" ]]; then
    make -C "${SRC_DIR}/freq_domain/hob/c_code" clean
    make -C "${SRC_DIR}/freq_domain/hob/c_code" \
      USE_CUDA=1 USE_MPI=1 USE_NATIVE=0 PRECISION="${prec}" \
      CUSOLVERMP_HOME="${CUSOLVERMP_HOME}" NCCL_HOME="${NCCL_HOME}" \
      NVCC="${NVCC_CMD}" -j"${NPROC}" all build/test_hob_mpi
    install -m 0755 "${SRC_DIR}/freq_domain/hob/c_code/build/em_hob" "${BIN_DIR}/em_hob${suffix}"
    if [[ -z "${suffix}" ]]; then
      install -m 0755 "${SRC_DIR}/freq_domain/hob/c_code/build/test_hob_mpi" "${BIN_DIR}/test_hob_mpi"
    fi
    make -C "${SRC_DIR}/freq_domain/hob/c_code" clean
  fi

  # 4. Time-domain RWG MOD (C++)
  if [[ -d "${SRC_DIR}/time_domain/cpp_code" ]]; then
    make -C "${SRC_DIR}/time_domain/cpp_code" clean
    make -C "${SRC_DIR}/time_domain/cpp_code" \
      USE_CUDA=1 USE_MPI=1 USE_NATIVE=0 PRECISION="${prec}" \
      CUSOLVERMP_HOME="${CUSOLVERMP_HOME}" NCCL_HOME="${NCCL_HOME}" \
      NVCC="${NVCC_CMD}" -j"${NPROC}" all build/test_mpi
    install -m 0755 "${SRC_DIR}/time_domain/cpp_code/build/em_mod_cpp" "${BIN_DIR}/em_mod_cpp${suffix}"
    if [[ -z "${suffix}" ]]; then
      install -m 0755 "${SRC_DIR}/time_domain/cpp_code/build/test_mpi" "${BIN_DIR}/test_mpi_cpp"
    fi
    make -C "${SRC_DIR}/time_domain/cpp_code" clean
  fi

  # 5. Frequency-domain RWG (C++)
  if [[ -d "${SRC_DIR}/freq_domain/rwg/cpp_code" ]]; then
    make -C "${SRC_DIR}/freq_domain/rwg/cpp_code" clean
    make -C "${SRC_DIR}/freq_domain/rwg/cpp_code" \
      USE_CUDA=1 USE_MPI=1 USE_NATIVE=0 PRECISION="${prec}" \
      CUSOLVERMP_HOME="${CUSOLVERMP_HOME}" NCCL_HOME="${NCCL_HOME}" \
      NVCC="${NVCC_CMD}" -j"${NPROC}" all build/test_fd_mpi
    install -m 0755 "${SRC_DIR}/freq_domain/rwg/cpp_code/build/em_fd_cpp" "${BIN_DIR}/em_fd_cpp${suffix}"
    if [[ -z "${suffix}" ]]; then
      install -m 0755 "${SRC_DIR}/freq_domain/rwg/cpp_code/build/test_fd_mpi" "${BIN_DIR}/test_fd_mpi_cpp"
    fi
    make -C "${SRC_DIR}/freq_domain/rwg/cpp_code" clean
  fi

  # 6. Frequency-domain Sarkar HOB (C++)
  if [[ -d "${SRC_DIR}/freq_domain/hob/cpp_code" ]]; then
    make -C "${SRC_DIR}/freq_domain/hob/cpp_code" clean
    make -C "${SRC_DIR}/freq_domain/hob/cpp_code" \
      USE_CUDA=1 USE_MPI=1 USE_NATIVE=0 PRECISION="${prec}" \
      CUSOLVERMP_HOME="${CUSOLVERMP_HOME}" NCCL_HOME="${NCCL_HOME}" \
      NVCC="${NVCC_CMD}" -j"${NPROC}" all build/test_hob_mpi
    install -m 0755 "${SRC_DIR}/freq_domain/hob/cpp_code/build/em_hob_cpp" "${BIN_DIR}/em_hob_cpp${suffix}"
    if [[ -z "${suffix}" ]]; then
      install -m 0755 "${SRC_DIR}/freq_domain/hob/cpp_code/build/test_hob_mpi" "${BIN_DIR}/test_hob_mpi_cpp"
    fi
    make -C "${SRC_DIR}/freq_domain/hob/cpp_code" clean
  fi
}

echo "[bake_node] 3/5 Compiling solvers..."
if [[ "${PRECISION}" == "double" || "${PRECISION}" == "both" ]]; then
  build_all_for_precision "double" ""
fi
if [[ "${PRECISION}" == "float" || "${PRECISION}" == "both" ]]; then
  build_all_for_precision "float" "_fp32"
fi

# Symlink installed binaries into /usr/local/bin for convenience
for bin in "${BIN_DIR}"/*; do
  [[ -f "${bin}" && -x "${bin}" ]] || continue
  ln -sf "${bin}" "/usr/local/bin/$(basename "${bin}")"
done

echo "[bake_node] 4/5 Verifying shared library linkage..."
for bin in "${BIN_DIR}"/em_*; do
  [[ -f "${bin}" ]] || continue
  echo "  ldd $(basename "${bin}"):"
  if ldd "${bin}" | grep -q "not found"; then
    ldd "${bin}" >&2
    echo "[bake_node] Error: unresolved shared libraries in ${bin}" >&2
    exit 1
  fi
done

GIT_COMMIT="$(git -C "${SRC_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_BRANCH="$(git -C "${SRC_DIR}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
GIT_REMOTE="$(git -C "${SRC_DIR}" remote get-url origin 2>/dev/null || echo unknown)"
CUDA_VER="$(nvcc --version | awk '/release/ {for(i=1;i<=NF;i++) if($i=="release") print $(i+1)}' | tr -d ',')"

cat > /opt/em-mod/BUILD_INFO.txt <<EOF
built_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
repo=${GIT_REMOTE}
branch=${GIT_BRANCH}
commit=${GIT_COMMIT}
cuda_release=${CUDA_VER}
cuda_arches=${CUDA_ARCHES}
precision=${PRECISION}
binaries=$(ls -1 "${BIN_DIR}" | tr '\n' ' ')
EOF
cat /opt/em-mod/BUILD_INFO.txt

echo "[bake_node] 5/5 Cleaning caches and image artifacts..."
apt-get clean
rm -rf /var/lib/apt/lists/* /root/.cache/pip
# Keep /opt/em-mod/src clean (already git-cloned), mark image build complete
touch "${DONE_MARKER}"
sync
echo "[bake_node] Image bake complete."
