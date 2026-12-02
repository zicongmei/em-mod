#!/usr/bin/env bash
# Build and publish a pre-baked GCP Compute Engine VM image containing CUDA,
# OpenMPI, NCCL, cuSOLVERMp, NVMe RAID tools, and compiled multi-arch em-mod
# binaries (/opt/em-mod/bin/em_hob, em_fd, em_mod, plus _fp32 variants).
#
# Runs a temporary cheap CPU builder VM (default: n2-standard-8, ~$0.05/build),
# pulls code directly via git clone (never scp), compiles all solvers, stops
# the VM, creates the GCE image in your project, optionally exports it to GCS,
# and always deletes the temporary builder VM on exit.
#
# Usage:
#   bash cluster/image_build/build_image.sh --project YOUR_GCP_PROJECT_ID [options]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUSTER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CLUSTER_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${CLUSTER_DIR}/load_personal_env.sh" "$@"

PROJECT="${GCP_PROJECT_ID:-}"
ZONE="${GCP_ZONE:-us-central1-a}"
IMAGE_FAMILY="${GCP_IMAGE_FAMILY:-em-mod-gpu}"
IMAGE_NAME=""
BASE_IMAGE_PROJECT="deeplearning-platform-release"
BASE_IMAGE_FAMILY="common-cu129-ubuntu-2404-nvidia-580"
MACHINE_TYPE="n2-standard-8"
DISK_SIZE="100GB"
DISK_TYPE="pd-ssd"
NETWORK="${GCP_NETWORK:-default}"
SUBNETWORK="${GCP_SUBNETWORK:-}"
REPO_URL="${EM_MOD_REPO_URL:-}"
BRANCH="${EM_MOD_BRANCH:-}"
CUDA_ARCHES="75,80,89,90"
PRECISION="both"
STORAGE_LOCATION=""
EXPORT_GCS=""
GPU_TYPE=""
GPU_COUNT=0
KEEP_VM_ON_FAIL=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: build_image.sh --project <PROJECT_ID> [options]

Required:
  --project <id>              GCP project ID where the GCE image will be created

Options:
  --zone <zone>               Zone for temporary builder VM (default: us-central1-a)
  --image-family <name>       Target GCE image family (default: em-mod-gpu)
  --image-name <name>         Target GCE image name (default: <family>-YYYYMMDD-HHMMSS)
  --base-image-project <proj> Base OS image project (default: deeplearning-platform-release)
  --base-image-family <fam>   Base OS image family (default: common-cu129-ubuntu-2404-nvidia-580)
  --machine-type <type>       Temporary builder VM type (default: n2-standard-8)
  --disk-size <size>          Boot disk size, e.g. 100GB (default: 100GB)
  --disk-type <type>          Boot disk type (default: pd-ssd)
  --network <net>             VPC network for builder VM (default: default)
  --subnetwork <subnet>       Optional VPC subnetwork for builder VM
  --repo-url <url>            Git URL to clone on builder VM (default: current git origin)
  --branch <branch>           Git branch/tag to build (default: current git branch or main)
  --cuda-arches <csv>         Comma-separated SM arches for fatbin (default: 75,80,89,90)
                              (75=T4, 80=A100, 89=L4, 90=H100/H200)
  --precision <mode>          double | float | both (default: both)
  --storage-location <loc>    Optional GCE image storage location (e.g. us, us-central1)
  --export-gcs <gs://...>     Optional GCS URI (.tar.gz) to also export the image via
                              gcloud compute images export
  --gpu-type <type>           Optional GPU accelerator on builder VM (default: none)
  --gpu-count <N>             Optional GPU count on builder VM (default: 0)
  --keep-vm-on-fail           Keep temporary builder VM on failure for debugging
  --env-file <path>           Path to personal_env file (default: cluster/personal_env)
  --dry-run                   Print gcloud commands without executing them
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project)            PROJECT="$2"; shift 2 ;;
    --zone)               ZONE="$2"; shift 2 ;;
    --image-family)       IMAGE_FAMILY="$2"; shift 2 ;;
    --image-name)         IMAGE_NAME="$2"; shift 2 ;;
    --base-image-project) BASE_IMAGE_PROJECT="$2"; shift 2 ;;
    --base-image-family)  BASE_IMAGE_FAMILY="$2"; shift 2 ;;
    --machine-type)       MACHINE_TYPE="$2"; shift 2 ;;
    --disk-size)          DISK_SIZE="$2"; shift 2 ;;
    --disk-type)          DISK_TYPE="$2"; shift 2 ;;
    --network)            NETWORK="$2"; shift 2 ;;
    --subnetwork)         SUBNETWORK="$2"; shift 2 ;;
    --repo-url)           REPO_URL="$2"; shift 2 ;;
    --branch)             BRANCH="$2"; shift 2 ;;
    --cuda-arches)        CUDA_ARCHES="$2"; shift 2 ;;
    --precision)          PRECISION="$2"; shift 2 ;;
    --storage-location)   STORAGE_LOCATION="$2"; shift 2 ;;
    --export-gcs)         EXPORT_GCS="$2"; shift 2 ;;
    --gpu-type)           GPU_TYPE="$2"; shift 2 ;;
    --gpu-count)          GPU_COUNT="$2"; shift 2 ;;
    --keep-vm-on-fail)    KEEP_VM_ON_FAIL=1; shift ;;
    --env-file)           shift 2 ;;
    --env-file=*)         shift ;;
    --dry-run)            DRY_RUN=1; shift ;;
    -h|--help)            usage; exit 0 ;;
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

if [[ -z "${BRANCH}" ]]; then
  BRANCH="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo main)"
  if [[ "${BRANCH}" == "HEAD" || -z "${BRANCH}" ]]; then
    BRANCH="main"
  fi
fi

STAMP="$(date -u +%Y%m%d-%H%M%S)"
if [[ -z "${IMAGE_NAME}" ]]; then
  IMAGE_NAME="${IMAGE_FAMILY}-${STAMP}"
fi
BUILDER_VM="em-mod-imgbuild-${STAMP}"

# Warn if local repo has uncommitted or unpushed changes (builder VM pulls via git clone)
if [[ -d "${REPO_ROOT}/.git" ]]; then
  if ! git -C "${REPO_ROOT}" diff --quiet || ! git -C "${REPO_ROOT}" diff --cached --quiet; then
    echo "[image-build] WARNING: Local repo has uncommitted changes; builder VM clones from ${REPO_URL} (${BRANCH})." >&2
  fi
fi

TMP_STARTUP="$(mktemp /tmp/em-mod-imgbuild-startup-XXXXXX.sh)"
cat > "${TMP_STARTUP}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/em-mod-image-build.log) 2>&1
mkdir -p /opt/em-mod
rm -rf /opt/em-mod/src
if ! command -v git >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update && apt-get install -y --no-install-recommends git ca-certificates
fi
git clone --depth 1 --branch '${BRANCH}' '${REPO_URL}' /opt/em-mod/src
exec bash /opt/em-mod/src/cluster/image_build/bake_node.sh \
  --src-dir /opt/em-mod/src \
  --cuda-arches '${CUDA_ARCHES}' \
  --precision '${PRECISION}'
EOF

CREATE_ARGS=(
  gcloud compute instances create "${BUILDER_VM}"
  --project="${PROJECT}"
  --zone="${ZONE}"
  --machine-type="${MACHINE_TYPE}"
  --image-project="${BASE_IMAGE_PROJECT}"
  --image-family="${BASE_IMAGE_FAMILY}"
  --boot-disk-size="${DISK_SIZE}"
  --boot-disk-type="${DISK_TYPE}"
  --boot-disk-auto-delete
  --network-interface="network=${NETWORK}${SUBNETWORK:+,subnet=${SUBNETWORK}},nic-type=GVNIC"
  --metadata="install-nvidia-driver=False,enable-oslogin=FALSE"
  --metadata-from-file="startup-script=${TMP_STARTUP}"
  --labels="app=em-mod,purpose=image-build"
)

if (( GPU_COUNT > 0 )) && [[ -n "${GPU_TYPE}" ]]; then
  CREATE_ARGS+=(
    --accelerator="type=${GPU_TYPE},count=${GPU_COUNT}"
    --maintenance-policy=TERMINATE
  )
fi

IMAGE_ARGS=(
  gcloud compute images create "${IMAGE_NAME}"
  --project="${PROJECT}"
  --source-disk="${BUILDER_VM}"
  --source-disk-zone="${ZONE}"
  --family="${IMAGE_FAMILY}"
  --description="Pre-baked em-mod GPU+MPI+NCCL+cuSOLVERMp image (${BRANCH}, arches=${CUDA_ARCHES}, precision=${PRECISION})"
)
if [[ -n "${STORAGE_LOCATION}" ]]; then
  IMAGE_ARGS+=(--storage-location="${STORAGE_LOCATION}")
fi

if (( DRY_RUN == 1 )); then
  echo "[image-build] DRY RUN:"
  printf '  %q' "${CREATE_ARGS[@]}"; echo
  echo "  # startup-script contents:"
  sed 's/^/  #   /' "${TMP_STARTUP}"
  echo "  # ... wait for /var/tmp/em-mod-image-build.done on ${BUILDER_VM} ..."
  echo "  gcloud compute instances stop ${BUILDER_VM} --project=${PROJECT} --zone=${ZONE}"
  printf '  %q' "${IMAGE_ARGS[@]}"; echo
  if [[ -n "${EXPORT_GCS}" ]]; then
    echo "  gcloud compute images export --project=${PROJECT} --image=${IMAGE_NAME} --destination-uri=${EXPORT_GCS}"
  fi
  echo "  gcloud compute instances delete ${BUILDER_VM} --project=${PROJECT} --zone=${ZONE} --quiet"
  rm -f "${TMP_STARTUP}"
  exit 0
fi

VM_CREATED=0
BUILD_SUCCEEDED=0

cleanup() {
  local rc=$?
  rm -f "${TMP_STARTUP}"
  if (( VM_CREATED == 1 )); then
    if (( rc != 0 && KEEP_VM_ON_FAIL == 1 && BUILD_SUCCEEDED == 0 )); then
      echo "[image-build] Keeping builder VM '${BUILDER_VM}' (--keep-vm-on-fail) for debugging." >&2
      echo "  Inspect log: gcloud compute ssh ${BUILDER_VM} --project=${PROJECT} --zone=${ZONE} --command='cat /var/log/em-mod-image-build.log'" >&2
      echo "  Delete later: gcloud compute instances delete ${BUILDER_VM} --project=${PROJECT} --zone=${ZONE} --quiet" >&2
    else
      echo "[image-build] Deleting temporary builder VM '${BUILDER_VM}'..."
      gcloud compute instances delete "${BUILDER_VM}" \
        --project="${PROJECT}" --zone="${ZONE}" --quiet || true
    fi
  fi
}
trap cleanup EXIT

echo "[image-build] 1/4 Launching temporary builder VM '${BUILDER_VM}' (${MACHINE_TYPE} in ${ZONE})..."
"${CREATE_ARGS[@]}"
VM_CREATED=1

echo "[image-build] 2/4 Waiting for image bake to complete on '${BUILDER_VM}'..."
# Wait for SSH readiness first
SSH_READY=0
for _ in $(seq 1 40); do
  if gcloud compute ssh "${BUILDER_VM}" --project="${PROJECT}" --zone="${ZONE}" \
       --command="true" >/dev/null 2>&1; then
    SSH_READY=1
    break
  fi
  sleep 5
done
if (( SSH_READY == 0 )); then
  echo "[image-build] Error: timed out waiting for SSH on '${BUILDER_VM}'." >&2
  exit 1
fi

# Poll build status until done or failed (up to 30 min)
LAST_LINE=0
for _ in $(seq 1 360); do
  STATUS="$(gcloud compute ssh "${BUILDER_VM}" --project="${PROJECT}" --zone="${ZONE}" --command="
    if [[ -f /var/tmp/em-mod-image-build.done ]]; then
      echo DONE
    elif [[ -f /var/tmp/em-mod-image-build.failed ]]; then
      echo FAILED
    else
      echo RUNNING
    fi
  " 2>/dev/null | tr -d '\r' | tail -n 1)"

  # Stream new log lines so progress is visible
  NEW_LOG="$(gcloud compute ssh "${BUILDER_VM}" --project="${PROJECT}" --zone="${ZONE}" \
    --command="if [[ -f /var/log/em-mod-image-build.log ]]; then tail -n +$((LAST_LINE + 1)) /var/log/em-mod-image-build.log; fi" \
    2>/dev/null || true)"
  if [[ -n "${NEW_LOG}" ]]; then
    printf '%s\n' "${NEW_LOG}"
    ADDED="$(printf '%s\n' "${NEW_LOG}" | wc -l)"
    LAST_LINE=$((LAST_LINE + ADDED))
  fi

  if [[ "${STATUS}" == "DONE" ]]; then
    break
  elif [[ "${STATUS}" == "FAILED" ]]; then
    echo "[image-build] Error: bake_node.sh reported failure on '${BUILDER_VM}'." >&2
    exit 1
  fi
  sleep 5
done

if [[ "${STATUS:-}" != "DONE" ]]; then
  echo "[image-build] Error: timed out waiting for bake_node.sh to finish." >&2
  exit 1
fi

# Sanitize temporary builder SSH/user files and markers before imaging
gcloud compute ssh "${BUILDER_VM}" --project="${PROJECT}" --zone="${ZONE}" --command="
  sudo rm -f /var/tmp/em-mod-image-build.done /var/tmp/em-mod-image-build.failed
  sudo cat /opt/em-mod/BUILD_INFO.txt
  sudo sync
"

echo "[image-build] 3/4 Stopping builder VM and creating GCE image '${IMAGE_NAME}' (family '${IMAGE_FAMILY}')..."
gcloud compute instances stop "${BUILDER_VM}" --project="${PROJECT}" --zone="${ZONE}" --quiet
"${IMAGE_ARGS[@]}"

if [[ -n "${EXPORT_GCS}" ]]; then
  echo "[image-build] Exporting GCE image '${IMAGE_NAME}' to ${EXPORT_GCS}..."
  gcloud compute images export \
    --project="${PROJECT}" \
    --image="${IMAGE_NAME}" \
    --destination-uri="${EXPORT_GCS}"
fi

BUILD_SUCCEEDED=1
echo "[image-build] 4/4 Done! Temporary builder VM will now be deleted."
echo ""
echo "Published GCE Image:"
echo "  Name:   projects/${PROJECT}/global/images/${IMAGE_NAME}"
echo "  Family: projects/${PROJECT}/global/images/family/${IMAGE_FAMILY}"
echo ""
echo "Use with Flex-start Cloud Batch:"
echo "  bash cluster/flex_start/submit_job.sh \\"
echo "    --project ${PROJECT} \\"
echo "    --bucket YOUR_GCS_BUCKET \\"
echo "    --image projects/${PROJECT}/global/images/family/${IMAGE_FAMILY} \\"
echo "    --solver hob --cfg path/to/sim.cfg --mesh path/to/model.msh"
