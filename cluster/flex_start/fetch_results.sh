#!/usr/bin/env bash
# Check status, inspect logs, cancel, or download GCS outputs for a Cloud Batch
# Flex-start job submitted via cluster/flex_start/submit_job.sh.
#
# Usage:
#   bash cluster/flex_start/fetch_results.sh \
#     --project YOUR_GCP_PROJECT_ID \
#     --bucket YOUR_GCS_BUCKET \
#     --job-name em-hob-20261202-150000 \
#     [--region us-central1] [--out-dir ./results] [--watch] [--logs]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUSTER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${CLUSTER_DIR}/load_personal_env.sh" "$@"

PROJECT="${GCP_PROJECT_ID:-}"
BUCKET="${GCS_BUCKET:-}"
JOB_NAME=""
REGION="${GCP_REGION:-us-central1}"
OUT_DIR=""
SHOW_LOGS=0
WATCH=0
CANCEL=0
LOG_LIMIT=100

usage() {
  cat <<'EOF'
Usage: fetch_results.sh --project <ID> --job-name <NAME> [options]

Required:
  --project <id>         GCP project ID
  --job-name <name>      Cloud Batch job name printed by submit_job.sh

Options:
  --bucket <name>        GCS bucket name (required to download outputs)
  --region <region>      Cloud Batch region (default: us-central1)
  --out-dir <dir>        Local destination directory (default: ./results/<job-name>)
  --watch                Poll every 15s until SUCCEEDED or FAILED, then download results
  --logs                 Print recent Cloud Logging lines from the job
  --log-limit <N>        Number of log lines to display with --logs (default: 100)
  --cancel               Cancel/delete the Cloud Batch job (immediately deletes any VMs)
  --env-file <path>      Path to personal_env file (default: cluster/personal_env)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project)   PROJECT="$2"; shift 2 ;;
    --bucket)    BUCKET="$2"; shift 2 ;;
    --job-name)  JOB_NAME="$2"; shift 2 ;;
    --region)    REGION="$2"; shift 2 ;;
    --out-dir)   OUT_DIR="$2"; shift 2 ;;
    --watch)     WATCH=1; shift ;;
    --logs)      SHOW_LOGS=1; shift ;;
    --log-limit) LOG_LIMIT="$2"; shift 2 ;;
    --cancel)    CANCEL=1; shift ;;
    --env-file)  shift 2 ;;
    --env-file=*) shift ;;
    -h|--help)   usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ -z "${PROJECT}" || -z "${JOB_NAME}" ]]; then
  echo "Error: --project (or GCP_PROJECT_ID in cluster/personal_env) and --job-name are required." >&2
  usage >&2
  exit 1
fi

if [[ -n "${BUCKET}" ]]; then
  BUCKET="${BUCKET#gs://}"
  BUCKET="${BUCKET%%/*}"
fi

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="./results/${JOB_NAME}"
fi

if (( CANCEL == 1 )); then
  echo "[flex-fetch] Cancelling Cloud Batch job '${JOB_NAME}' (${REGION})..."
  gcloud batch jobs delete "${JOB_NAME}" \
    --project="${PROJECT}" \
    --location="${REGION}" \
    --quiet
  echo "[flex-fetch] Job deleted; any associated VMs are being terminated."
  exit 0
fi

get_state() {
  gcloud batch jobs describe "${JOB_NAME}" \
    --project="${PROJECT}" \
    --location="${REGION}" \
    --format="value(status.state)"
}

STATE="$(get_state)"
echo "[flex-fetch] Job '${JOB_NAME}' (${REGION}) state: ${STATE}"

if (( WATCH == 1 )); then
  while [[ "${STATE}" != "SUCCEEDED" && "${STATE}" != "FAILED" && "${STATE}" != "DELETION_IN_PROGRESS" ]]; do
    sleep 15
    STATE="$(get_state)"
    echo "[flex-fetch] $(date -u +%H:%M:%SZ) state: ${STATE}"
  done
fi

if (( SHOW_LOGS == 1 )); then
  UID_VAL="$(gcloud batch jobs describe "${JOB_NAME}" \
    --project="${PROJECT}" \
    --location="${REGION}" \
    --format="value(uid)")"
  echo "[flex-fetch] Recent Cloud Logging entries (job_uid=${UID_VAL}, last ${LOG_LIMIT}):"
  gcloud logging read \
    "resource.type=\"batch.googleapis.com/Job\" AND labels.job_uid=\"${UID_VAL}\"" \
    --project="${PROJECT}" \
    --limit="${LOG_LIMIT}" \
    --order=desc \
    --format="value(timestamp,textPayload)" | tac
fi

if [[ -n "${BUCKET}" ]]; then
  GCS_OUT="gs://${BUCKET}/jobs/${JOB_NAME}/output"
  if [[ "${STATE}" == "SUCCEEDED" || "${STATE}" == "FAILED" ]]; then
    echo "[flex-fetch] Downloading outputs from ${GCS_OUT}/ -> ${OUT_DIR}/..."
    mkdir -p "${OUT_DIR}"
    if gcloud storage ls "${GCS_OUT}/" --project="${PROJECT}" >/dev/null 2>&1; then
      gcloud storage cp -r "${GCS_OUT}/*" "${OUT_DIR}/"
      echo "[flex-fetch] Downloaded files:"
      ls -lh "${OUT_DIR}"
      if [[ -f "${OUT_DIR}/job_status.json" ]]; then
        echo "[flex-fetch] job_status.json:"
        cat "${OUT_DIR}/job_status.json"
      fi
    else
      echo "[flex-fetch] No files found under ${GCS_OUT}/ yet. Check --logs for details." >&2
    fi
  else
    echo "[flex-fetch] Job is still ${STATE}. Re-run later (or pass --watch / --logs)."
  fi
fi
