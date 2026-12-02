#!/usr/bin/env bash
# One-time idempotent GCP setup for unattended DWS Flex-start Cloud Batch jobs
# (pure gcloud CLI — no Terraform).
#
# Creates / enables:
#   1. Required GCP APIs (batch, compute, storage, logging)
#   2. GCS bucket for job inputs, logs, and simulation outputs
#   3. Least-privilege Service Account scoped to the GCS bucket + Batch logging
#   4. Intra-cluster VPC firewall rule for OpenMPI + NCCL traffic
#
# Usage:
#   bash cluster/flex_start/setup_infra.sh \
#     --project YOUR_GCP_PROJECT_ID \
#     --bucket YOUR_GCS_BUCKET_NAME \
#     [--region us-central1]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUSTER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${CLUSTER_DIR}/load_personal_env.sh" "$@"

PROJECT="${GCP_PROJECT_ID:-}"
BUCKET="${GCS_BUCKET:-}"
REGION="${GCP_REGION:-us-central1}"
SA_NAME="${GCP_SA_NAME:-em-mod-batch}"
NETWORK="${GCP_NETWORK:-default}"
NETWORK_TAG="${GCP_NETWORK_TAG:-em-mod-batch}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: setup_infra.sh --project <PROJECT_ID> --bucket <BUCKET_NAME> [options]

Required:
  --project <id>           GCP project ID
  --bucket <name>          GCS bucket name (with or without gs:// prefix)

Options:
  --region <region>        GCS bucket region (default: us-central1)
  --service-account <name> Service account short name (default: em-mod-batch)
  --network <net>          VPC network name for MPI firewall rule (default: default)
  --network-tag <tag>      VM network tag for MPI firewall rule (default: em-mod-batch)
  --env-file <path>        Path to personal_env file (default: cluster/personal_env)
  --dry-run                Print gcloud commands without executing
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project)         PROJECT="$2"; shift 2 ;;
    --bucket)          BUCKET="$2"; shift 2 ;;
    --region)          REGION="$2"; shift 2 ;;
    --service-account) SA_NAME="$2"; shift 2 ;;
    --network)         NETWORK="$2"; shift 2 ;;
    --network-tag)     NETWORK_TAG="$2"; shift 2 ;;
    --env-file)        shift 2 ;;
    --env-file=*)      shift ;;
    --dry-run)         DRY_RUN=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ -z "${PROJECT}" || -z "${BUCKET}" ]]; then
  echo "Error: --project and --bucket (or GCP_PROJECT_ID and GCS_BUCKET in cluster/personal_env) are required." >&2
  usage >&2
  exit 1
fi

BUCKET="${BUCKET#gs://}"
BUCKET="${BUCKET%%/*}"
SA_EMAIL="${SA_NAME}@${PROJECT}.iam.gserviceaccount.com"
FW_NAME="${NETWORK_TAG}-internal"

run_cmd() {
  if (( DRY_RUN == 1 )); then
    printf '  [dry-run]'
    printf ' %q' "$@"
    echo
  else
    "$@"
  fi
}

run_cmd_quiet() {
  if (( DRY_RUN == 1 )); then
    printf '  [dry-run]'
    printf ' %q' "$@"
    echo
  else
    "$@" >/dev/null
  fi
}

echo "[flex-setup] Project:         ${PROJECT}"
echo "[flex-setup] Bucket:          gs://${BUCKET} (${REGION})"
echo "[flex-setup] Service Account: ${SA_EMAIL}"
echo "[flex-setup] Firewall Rule:   ${FW_NAME} (network=${NETWORK}, tag=${NETWORK_TAG})"

echo "[flex-setup] 1/4 Enabling required GCP APIs..."
run_cmd gcloud services enable \
  batch.googleapis.com \
  compute.googleapis.com \
  storage.googleapis.com \
  logging.googleapis.com \
  --project="${PROJECT}"

echo "[flex-setup] 2/4 Ensuring GCS bucket gs://${BUCKET} exists..."
if (( DRY_RUN == 1 )); then
  run_cmd gcloud storage buckets create "gs://${BUCKET}" \
    --project="${PROJECT}" \
    --location="${REGION}" \
    --uniform-bucket-level-access
else
  if gcloud storage buckets describe "gs://${BUCKET}" --project="${PROJECT}" >/dev/null 2>&1; then
    echo "  Bucket gs://${BUCKET} already exists."
  else
    gcloud storage buckets create "gs://${BUCKET}" \
      --project="${PROJECT}" \
      --location="${REGION}" \
      --uniform-bucket-level-access
  fi
fi

echo "[flex-setup] 3/4 Ensuring Service Account ${SA_EMAIL} and IAM bindings..."
if (( DRY_RUN == 1 )); then
  run_cmd gcloud iam service-accounts create "${SA_NAME}" \
    --project="${PROJECT}" \
    --display-name="em-mod Cloud Batch runner"
else
  if gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT}" >/dev/null 2>&1; then
    echo "  Service account ${SA_EMAIL} already exists."
  else
    gcloud iam service-accounts create "${SA_NAME}" \
      --project="${PROJECT}" \
      --display-name="em-mod Cloud Batch runner"
    # Brief wait for IAM propagation on newly created service account
    sleep 5
  fi
fi

# Bucket-scoped read/write access (only this job bucket)
run_cmd_quiet gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
  --project="${PROJECT}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectUser"

# Required by Cloud Batch VM agent + Cloud Logging
run_cmd_quiet gcloud projects add-iam-policy-binding "${PROJECT}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/batch.agentReporter" \
  --condition=None

run_cmd_quiet gcloud projects add-iam-policy-binding "${PROJECT}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/logging.logWriter" \
  --condition=None

echo "[flex-setup] 4/4 Ensuring intra-cluster MPI/NCCL firewall rule '${FW_NAME}'..."
if (( DRY_RUN == 1 )); then
  run_cmd gcloud compute firewall-rules create "${FW_NAME}" \
    --project="${PROJECT}" \
    --network="${NETWORK}" \
    --allow="tcp,udp,icmp" \
    --source-tags="${NETWORK_TAG}" \
    --target-tags="${NETWORK_TAG}" \
    --description="Allow intra-cluster OpenMPI and NCCL traffic between em-mod Cloud Batch GPU VMs."
else
  if gcloud compute firewall-rules describe "${FW_NAME}" --project="${PROJECT}" >/dev/null 2>&1; then
    echo "  Firewall rule '${FW_NAME}' already exists."
  else
    gcloud compute firewall-rules create "${FW_NAME}" \
      --project="${PROJECT}" \
      --network="${NETWORK}" \
      --allow="tcp,udp,icmp" \
      --source-tags="${NETWORK_TAG}" \
      --target-tags="${NETWORK_TAG}" \
      --description="Allow intra-cluster OpenMPI and NCCL traffic between em-mod Cloud Batch GPU VMs."
  fi
fi

echo ""
echo "[flex-setup] Setup complete! Next steps:"
echo "  1. Build your pre-baked GPU image (once):"
echo "       bash cluster/image_build/build_image.sh --project ${PROJECT}"
echo "  2. Submit a Flex-start job:"
echo "       bash cluster/flex_start/submit_job.sh \\"
echo "         --project ${PROJECT} \\"
echo "         --bucket ${BUCKET} \\"
echo "         --service-account ${SA_EMAIL} \\"
echo "         --solver hob --cfg path/to/sim.cfg"
