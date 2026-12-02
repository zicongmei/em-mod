#!/usr/bin/env bash
# VM startup script for provisioning an MPI + NCCL + NVIDIA cuSOLVERMp GPU node.
# Runs automatically as root on boot when install_deps_on_boot = true in Terraform.
set -euo pipefail

LOG_FILE="/var/log/em-mod-startup.log"
DONE_MARKER="/var/tmp/em-mod-bootstrap.done"
exec > >(tee -a "${LOG_FILE}") 2>&1

if [[ -f "${DONE_MARKER}" ]]; then
  echo "[em-mod-startup] Already bootstrapped (${DONE_MARKER} exists)."
  exit 0
fi

echo "[em-mod-startup] Installing build toolchain, OpenMPI, and Python venv..."
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  build-essential \
  git \
  libopenmpi-dev \
  openmpi-bin \
  python3-pip \
  python3-venv \
  time

VENV_DIR="/opt/em-mod-mpvenv"
echo "[em-mod-startup] Creating Python venv at ${VENV_DIR} for cuSOLVERMp + NCCL..."
python3 -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install nvidia-cusolvermp-cu12 nvidia-nccl-cu12

PY_SITE="$("${VENV_DIR}/bin/python3" -c 'import site; print(site.getsitepackages()[0])')"
CSMP_DIR="${PY_SITE}/nvidia/cu12"
NCCL_DIR="${PY_SITE}/nvidia/nccl"
CUBMP_DIR="${PY_SITE}/nvidia/cublasmp"
NVRTC_DIR="${PY_SITE}/nvidia/cuda_nvrtc"
NVJIT_DIR="${PY_SITE}/nvidia/nvjitlink"

# Create convenience symlinks if wheel ships only versioned .so files
if [[ ! -e "${CSMP_DIR}/lib/libcusolverMp.so" && -e "${CSMP_DIR}/lib/libcusolverMp.so.0" ]]; then
  ln -sf libcusolverMp.so.0 "${CSMP_DIR}/lib/libcusolverMp.so"
fi
if [[ ! -e "${NCCL_DIR}/lib/libnccl.so" && -e "${NCCL_DIR}/lib/libnccl.so.2" ]]; then
  ln -sf libnccl.so.2 "${NCCL_DIR}/lib/libnccl.so"
fi

cat > /etc/profile.d/em-mod-mpi.sh <<EOF
# Added by em-mod cluster startup script
export PATH="/usr/local/cuda/bin:\${PATH}"
export EM_MOD_MPVENV="${VENV_DIR}"
export CUSOLVERMP_HOME="${CSMP_DIR}"
export NCCL_HOME="${NCCL_DIR}"
export LD_LIBRARY_PATH="${CSMP_DIR}/lib:${NCCL_DIR}/lib:${CUBMP_DIR}/lib:${NVRTC_DIR}/lib:${NVJIT_DIR}/lib:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}"
EOF
chmod 644 /etc/profile.d/em-mod-mpi.sh

touch "${DONE_MARKER}"
echo "[em-mod-startup] Bootstrap complete."
