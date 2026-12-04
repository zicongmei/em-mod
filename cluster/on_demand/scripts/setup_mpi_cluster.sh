#!/usr/bin/env bash
# Configure passwordless MPI SSH, hostfile, and build em-mod (time_domain & freq_domain)
# across a provisioned multi-VM GCP GPU cluster.
#
# Usage:
#   bash cluster/on_demand/scripts/setup_mpi_cluster.sh \
#     --project YOUR_GCP_PROJECT_ID \
#     --zone us-central1-a \
#     --prefix em-mod-mpi \
#     --count 2 \
#     [--gpus-per-node 1] \
#     [--arch sm_75] \
#     [--repo-url https://github.com/<owner>/em-mod.git]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUSTER_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${CLUSTER_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${CLUSTER_DIR}/load_personal_env.sh" "$@"

PROJECT="${GCP_PROJECT_ID:-}"
ZONE="${GCP_ZONE:-us-central1-a}"
PREFIX="${GCP_CLUSTER_PREFIX:-em-mod-mpi}"
COUNT=2
GPUS_PER_NODE=1
GPU_ARCH="sm_75"
REPO_URL="${EM_MOD_REPO_URL:-}"
BUILD_TD=1
BUILD_FD=1

usage() {
  cat <<'EOF'
Usage: setup_mpi_cluster.sh --project <PROJECT_ID> [options]

Required:
  --project <id>         GCP project ID

Options:
  --zone <zone>          GCP zone (default: us-central1-a)
  --prefix <name>        VM name prefix, e.g. em-mod-mpi -> em-mod-mpi-0..N-1 (default: em-mod-mpi)
  --count <N>            Number of VMs in the cluster (default: 2)
  --gpus-per-node <K>    MPI slots (GPUs) per VM (default: 1)
  --arch <sm_XX>         CUDA SM arch for nvcc (T4=sm_75, A100=sm_80, L4=sm_89, H100=sm_90; default: sm_75)
  --repo-url <url>       Git URL to clone on every VM (default: current git origin)
  --no-td                Skip building time_domain/c_code
  --no-fd                Skip building freq_domain/rwg/c_code and freq_domain/hob/c_code
  --env-file <path>      Path to personal_env file (default: cluster/personal_env)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project)       PROJECT="$2"; shift 2 ;;
    --zone)          ZONE="$2"; shift 2 ;;
    --prefix)        PREFIX="$2"; shift 2 ;;
    --count)         COUNT="$2"; shift 2 ;;
    --gpus-per-node) GPUS_PER_NODE="$2"; shift 2 ;;
    --arch)          GPU_ARCH="$2"; shift 2 ;;
    --repo-url)      REPO_URL="$2"; shift 2 ;;
    --no-td)         BUILD_TD=0; shift ;;
    --no-fd)         BUILD_FD=0; shift ;;
    --env-file)      shift 2 ;;
    --env-file=*)    shift ;;
    -h|--help)       usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ -z "${PROJECT}" ]]; then
  echo "Error: --project (or GCP_PROJECT_ID in cluster/personal_env) is required." >&2
  usage >&2
  exit 1
fi

if [[ -z "${REPO_URL}" ]]; then
  if git -C "${REPO_ROOT}" remote get-url origin >/dev/null 2>&1; then
    REPO_URL="$(git -C "${REPO_ROOT}" remote get-url origin)"
  else
    echo "Error: --repo-url is required when no git origin remote is configured." >&2
    exit 1
  fi
fi

HEAD_VM="${PREFIX}-0"
declare -a VM_NAMES=()
declare -a VM_IPS=()

echo "[cluster-setup] Discovering ${COUNT} VMs (${PREFIX}-0 .. ${PREFIX}-$((COUNT - 1)))..."
for ((i = 0; i < COUNT; i++)); do
  vm="${PREFIX}-${i}"
  ip="$(gcloud compute instances describe "${vm}" \
    --zone="${ZONE}" --project="${PROJECT}" \
    --format='get(networkInterfaces[0].networkIP)')"
  if [[ -z "${ip}" ]]; then
    echo "Error: could not resolve internal IP for ${vm}" >&2
    exit 1
  fi
  VM_NAMES+=("${vm}")
  VM_IPS+=("${ip}")
  echo "  rank ${i}: ${vm} (${ip})"
done

echo "[cluster-setup] Waiting for VM startup bootstrap (/var/tmp/em-mod-bootstrap.done) and GPU readiness..."
for vm in "${VM_NAMES[@]}"; do
  gcloud compute ssh "${vm}" --zone="${ZONE}" --project="${PROJECT}" --command='set -euo pipefail
    for _ in $(seq 1 90); do
      if [[ -f /var/tmp/em-mod-bootstrap.done ]]; then
        break
      fi
      sleep 5
    done
    if [[ ! -f /var/tmp/em-mod-bootstrap.done ]]; then
      echo "Error: startup script did not finish on $(hostname). Check /var/log/em-mod-startup.log" >&2
      exit 1
    fi
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  '
done

echo "[cluster-setup] Configuring passwordless SSH from ${HEAD_VM} to all cluster nodes..."
PUB_KEY="$(gcloud compute ssh "${HEAD_VM}" --zone="${ZONE}" --project="${PROJECT}" --command='set -euo pipefail
  mkdir -p ~/.ssh
  chmod 700 ~/.ssh
  if [[ ! -f ~/.ssh/id_mpi ]]; then
    ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_mpi >/dev/null
  fi
  cat > ~/.ssh/config <<EOF
Host 10.* 172.* 192.168.*
    IdentityFile ~/.ssh/id_mpi
    StrictHostKeyChecking accept-new
    UserKnownHostsFile ~/.ssh/known_hosts
EOF
  chmod 600 ~/.ssh/config
  cat ~/.ssh/id_mpi.pub
')"

for vm in "${VM_NAMES[@]}"; do
  gcloud compute ssh "${vm}" --zone="${ZONE}" --project="${PROJECT}" --command="set -euo pipefail
    mkdir -p ~/.ssh
    chmod 700 ~/.ssh
    grep -qxF '${PUB_KEY}' ~/.ssh/authorized_keys 2>/dev/null || echo '${PUB_KEY}' >> ~/.ssh/authorized_keys
    chmod 600 ~/.ssh/authorized_keys
  "
done

echo "[cluster-setup] Writing OpenMPI hostfile ~/hosts.txt on ${HEAD_VM}..."
HOSTFILE_CONTENT=""
for ip in "${VM_IPS[@]}"; do
  HOSTFILE_CONTENT+="${ip} slots=${GPUS_PER_NODE}"$'\n'
done
gcloud compute ssh "${HEAD_VM}" --zone="${ZONE}" --project="${PROJECT}" --command="cat > ~/hosts.txt <<'EOF'
${HOSTFILE_CONTENT}EOF
cat ~/hosts.txt"

for vm in "${VM_NAMES[@]}"; do
  echo "[cluster-setup] Cloning/updating ${REPO_URL} on ${vm}..."
  gcloud compute ssh "${vm}" --zone="${ZONE}" --project="${PROJECT}" --command="set -euo pipefail
    if [[ -d ~/em-mod/.git ]]; then
      git -C ~/em-mod fetch --all
      git -C ~/em-mod pull --ff-only
    else
      git clone '${REPO_URL}' ~/em-mod
    fi
  "
done

for vm in "${VM_NAMES[@]}"; do
  echo "[cluster-setup] Building CUDA + MPI + NCCL + cuSOLVERMp binaries on ${vm} (arch=${GPU_ARCH})..."
  gcloud compute ssh "${vm}" --zone="${ZONE}" --project="${PROJECT}" --command="set -euo pipefail
    source /etc/profile.d/em-mod-mpi.sh
    if [[ '${BUILD_TD}' -eq 1 && -d ~/em-mod/time_domain/c_code ]]; then
      make -C ~/em-mod/time_domain/c_code USE_CUDA=1 USE_MPI=1 \
        CUSOLVERMP_HOME=\"\${CUSOLVERMP_HOME}\" NCCL_HOME=\"\${NCCL_HOME}\" \
        NVCC=\"nvcc -arch=${GPU_ARCH}\" -j\"\$(nproc)\" all build/test_mpi
    fi
    if [[ '${BUILD_TD}' -eq 1 && -d ~/em-mod/time_domain/cpp_code ]]; then
      make -C ~/em-mod/time_domain/cpp_code USE_CUDA=1 USE_MPI=1 \
        CUSOLVERMP_HOME=\"\${CUSOLVERMP_HOME}\" NCCL_HOME=\"\${NCCL_HOME}\" \
        NVCC=\"nvcc -arch=${GPU_ARCH}\" -j\"\$(nproc)\" all build/test_mpi
    fi
    if [[ '${BUILD_FD}' -eq 1 && -d ~/em-mod/freq_domain/rwg/c_code ]]; then
      make -C ~/em-mod/freq_domain/rwg/c_code USE_CUDA=1 USE_MPI=1 \
        CUSOLVERMP_HOME=\"\${CUSOLVERMP_HOME}\" NCCL_HOME=\"\${NCCL_HOME}\" \
        NVCC=\"nvcc -arch=${GPU_ARCH}\" -j\"\$(nproc)\" all build/test_fd_mpi
    fi
    if [[ '${BUILD_FD}' -eq 1 && -d ~/em-mod/freq_domain/rwg/cpp_code ]]; then
      make -C ~/em-mod/freq_domain/rwg/cpp_code USE_CUDA=1 USE_MPI=1 \
        CUSOLVERMP_HOME=\"\${CUSOLVERMP_HOME}\" NCCL_HOME=\"\${NCCL_HOME}\" \
        NVCC=\"nvcc -arch=${GPU_ARCH}\" -j\"\$(nproc)\" all build/test_fd_mpi
    fi
    if [[ '${BUILD_FD}' -eq 1 && -d ~/em-mod/freq_domain/hob/c_code ]]; then
      make -C ~/em-mod/freq_domain/hob/c_code USE_CUDA=1 USE_MPI=1 \
        CUSOLVERMP_HOME=\"\${CUSOLVERMP_HOME}\" NCCL_HOME=\"\${NCCL_HOME}\" \
        NVCC=\"nvcc -arch=${GPU_ARCH}\" -j\"\$(nproc)\" all build/test_hob_mpi
    fi
    if [[ '${BUILD_FD}' -eq 1 && -d ~/em-mod/freq_domain/hob/cpp_code ]]; then
      make -C ~/em-mod/freq_domain/hob/cpp_code USE_CUDA=1 USE_MPI=1 \
        CUSOLVERMP_HOME=\"\${CUSOLVERMP_HOME}\" NCCL_HOME=\"\${NCCL_HOME}\" \
        NVCC=\"nvcc -arch=${GPU_ARCH}\" -j\"\$(nproc)\" all build/test_hob_mpi
    fi
  "
done

echo "[cluster-setup] Done! Verify multi-VM MPI + NCCL + cuSOLVERMp from ${HEAD_VM}:"
echo "  gcloud compute ssh ${HEAD_VM} --zone=${ZONE} --project=${PROJECT} --command='cd ~/em-mod/time_domain && bash ../cluster/on_demand/scripts/run_mpi.sh -np $((COUNT * GPUS_PER_NODE)) ./c_code/build/test_mpi'"
echo "  gcloud compute ssh ${HEAD_VM} --zone=${ZONE} --project=${PROJECT} --command='cd ~/em-mod/freq_domain/rwg && bash ../../cluster/on_demand/scripts/run_mpi.sh -np $((COUNT * GPUS_PER_NODE)) ./c_code/build/test_fd_mpi'"
echo "  gcloud compute ssh ${HEAD_VM} --zone=${ZONE} --project=${PROJECT} --command='cd ~/em-mod/freq_domain/hob && bash ../../cluster/on_demand/scripts/run_mpi.sh -np $((COUNT * GPUS_PER_NODE)) ./c_code/build/test_hob_mpi'"
