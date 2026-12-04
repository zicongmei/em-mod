#!/usr/bin/env bash
# Submit an unattended multi-node DWS Flex-start GPU simulation job via
# Google Cloud Batch + GCS (pure bash/python/gcloud — no Terraform).
#
# What this script does from your workstation (takes a few seconds, then exits):
#   1. Uploads your .cfg, mesh file(s), and job_runner.sh to gs://<bucket>/jobs/<job>/
#   2. Generates a Cloud Batch JSON job spec with:
#        - provisioningModel: FLEX_START (all-at-once gang scheduling via DWS)
#        - reservation: NO_RESERVATION (required for FLEX_START)
#        - requireHostsFile: true + permissiveSsh: true + barrier sync for MPI
#        - Pre-baked GCE GPU image (or optional --stock-image fallback)
#   3. Submits the job with `gcloud batch jobs submit` and exits cleanly.
#      You can then close or shut down your workstation; GCP will queue, run,
#      upload results to GCS, and automatically delete all VMs when finished.
#
# Usage:
#   bash cluster/flex_start/submit_job.sh \
#     --project YOUR_GCP_PROJECT_ID \
#     --bucket YOUR_GCS_BUCKET \
#     --solver hob \
#     --cfg path/to/sim.cfg \
#     --nodes 4 \
#     --machine-type a3-ultragpu-8g \
#     --max-duration 3h
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLUSTER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CLUSTER_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${CLUSTER_DIR}/load_personal_env.sh" "$@"

PROJECT="${GCP_PROJECT_ID:-}"
BUCKET="${GCS_BUCKET:-}"
SOLVER=""
CFG_PATH=""
MESH_PATH=""
INPUT_DIR=""
REGION="${GCP_REGION:-us-central1}"
ZONE="${GCP_FLEX_ZONE:-}"
NODES=2
MACHINE_TYPE="a3-ultragpu-8g"
GPU_TYPE=""
GPU_COUNT=0
GPUS_PER_NODE=0
LOCAL_SSD_GB=0
PROVISIONING="FLEX_START"
MAX_DURATION="3h"
PRECISION="double"
OOC_MAX_MEM_GIB=""
IMAGE="${GCP_IMAGE:-}"
IMAGE_FAMILY="${GCP_IMAGE_FAMILY:-em-mod-gpu}"
STOCK_IMAGE=0
BOOT_DISK_GB=100
BOOT_DISK_TYPE="pd-balanced"
SA_NAME="${GCP_SA_NAME:-em-mod-batch}"
SERVICE_ACCOUNT="${GCP_SERVICE_ACCOUNT:-}"
NETWORK="${GCP_NETWORK:-default}"
SUBNETWORK="${GCP_SUBNETWORK:-}"
NETWORK_TAG="${GCP_NETWORK_TAG:-em-mod-batch}"
JOB_NAME=""
ENABLE_RDMA=0
EXTRA_MPI_ARGS=""
REPO_URL="${EM_MOD_REPO_URL:-}"
BRANCH="${EM_MOD_BRANCH:-}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: submit_job.sh --project <ID> --bucket <BUCKET> --solver <hob|fd|mod> --cfg <FILE> [options]

Required:
  --project <id>              GCP project ID
  --bucket <name>             GCS bucket name (with or without gs://)
  --solver <hob|fd|mod>       Solver binary: hob (em_hob), fd (em_fd), mod (em_mod)
  --cfg <path>                Local solver .cfg file to upload and execute

Input Files:
  --mesh <path>               Local mesh file to upload (auto-detected from mesh_path in --cfg if omitted)
  --input-dir <dir>           Optional local directory of additional input files to upload

Cluster & Scheduling:
  --region <region>           Cloud Batch region (default: us-central1)
  --zone <zone>               Optional specific zone (omit to allow any zone in --region)
  --nodes <N>                 Number of VMs / nodes (default: 2)
  --machine-type <type>       GCE machine type (default: a3-ultragpu-8g)
                              Examples: a3-ultragpu-8g (8x H200), a3-highgpu-8g (8x H100),
                                        n1-standard-8 (+ --gpu-type nvidia-tesla-t4 --gpu-count 1)
  --gpu-type <type>           External GPU accelerator type (only for n1-* machines; default: none)
  --gpu-count <K>             External GPU count (only for n1-* machines; default: 0)
  --gpus-per-node <K>         Override MPI ranks per node (default: auto-detect via nvidia-smi)
  --local-ssd-gb <GB>         Attach extra local-ssd volume (multiple of 375, e.g. 375 for T4 OOC).
                              Leave 0 for a3-highgpu-8g / a3-ultragpu-8g (NVMe is built-in).
  --provisioning <model>      FLEX_START | STANDARD | SPOT (default: FLEX_START)
  --max-duration <dur>        Max run duration (10m..7d for FLEX_START, e.g. 3h, 90m; default: 3h)

Solver & Runtime:
  --precision <double|float>  double (default) or float (_fp32 binary)
  --ooc-max-mem-gib <GiB>     Optional ooc_max_mem_gib override (e.g. 105 for H200, 55 for H100)
  --image <uri>               GCE boot image URI
                              (default: projects/<project>/global/images/family/em-mod-gpu)
  --stock-image               Use stock Deep Learning VM image and build from Git on boot
                              (slower startup; use only if you haven't run build_image.sh)
  --boot-disk-gb <GB>         Boot disk size in GiB (default: 100)
  --boot-disk-type <type>     Boot disk type (default: pd-balanced)
  --service-account <email>   VM service account (default: em-mod-batch@<project>.iam.gserviceaccount.com;
                              pass "default" to use the Compute Engine default service account)
  --network <net>             VPC network name (default: default)
  --subnetwork <subnet>       Optional VPC subnetwork name
  --network-tag <tag>         VM network tag for MPI firewall rule (default: em-mod-batch)
  --job-name <name>           Custom Cloud Batch job name (default: em-<solver>-YYYYMMDD-HHMMSS)
  --enable-rdma               Do not set NCCL_IB_DISABLE=1 (for GPUDirect RDMA networks)
  --extra-mpi-args "<args>"   Additional arguments appended to mpirun
  --repo-url <url>            Git URL (only used with --stock-image fallback)
  --branch <branch>           Git branch (only used with --stock-image fallback)
  --env-file <path>           Path to personal_env file (default: cluster/personal_env)
  --dry-run                   Print upload commands and Cloud Batch JSON without submitting
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project)         PROJECT="$2"; shift 2 ;;
    --bucket)          BUCKET="$2"; shift 2 ;;
    --solver)          SOLVER="$2"; shift 2 ;;
    --cfg)             CFG_PATH="$2"; shift 2 ;;
    --mesh)            MESH_PATH="$2"; shift 2 ;;
    --input-dir)       INPUT_DIR="$2"; shift 2 ;;
    --region)          REGION="$2"; shift 2 ;;
    --zone)            ZONE="$2"; shift 2 ;;
    --nodes)           NODES="$2"; shift 2 ;;
    --machine-type)    MACHINE_TYPE="$2"; shift 2 ;;
    --gpu-type)        GPU_TYPE="$2"; shift 2 ;;
    --gpu-count)       GPU_COUNT="$2"; shift 2 ;;
    --gpus-per-node)   GPUS_PER_NODE="$2"; shift 2 ;;
    --local-ssd-gb)    LOCAL_SSD_GB="$2"; shift 2 ;;
    --provisioning)    PROVISIONING="$2"; shift 2 ;;
    --max-duration)    MAX_DURATION="$2"; shift 2 ;;
    --precision)       PRECISION="$2"; shift 2 ;;
    --ooc-max-mem-gib) OOC_MAX_MEM_GIB="$2"; shift 2 ;;
    --image)           IMAGE="$2"; shift 2 ;;
    --stock-image)     STOCK_IMAGE=1; shift ;;
    --boot-disk-gb)    BOOT_DISK_GB="$2"; shift 2 ;;
    --boot-disk-type)  BOOT_DISK_TYPE="$2"; shift 2 ;;
    --service-account) SERVICE_ACCOUNT="$2"; shift 2 ;;
    --network)         NETWORK="$2"; shift 2 ;;
    --subnetwork)      SUBNETWORK="$2"; shift 2 ;;
    --network-tag)     NETWORK_TAG="$2"; shift 2 ;;
    --job-name)        JOB_NAME="$2"; shift 2 ;;
    --enable-rdma)     ENABLE_RDMA=1; shift ;;
    --extra-mpi-args)  EXTRA_MPI_ARGS="$2"; shift 2 ;;
    --repo-url)        REPO_URL="$2"; shift 2 ;;
    --branch)          BRANCH="$2"; shift 2 ;;
    --env-file)        shift 2 ;;
    --env-file=*)      shift ;;
    --dry-run)         DRY_RUN=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ -z "${PROJECT}" || -z "${BUCKET}" || -z "${SOLVER}" || -z "${CFG_PATH}" ]]; then
  echo "Error: --project, --bucket (or cluster/personal_env), --solver, and --cfg are required." >&2
  usage >&2
  exit 1
fi

if [[ ! -f "${CFG_PATH}" ]]; then
  echo "Error: config file '${CFG_PATH}' does not exist." >&2
  exit 1
fi

case "${SOLVER}" in
  hob|em_hob)         SOLVER_BASE="em_hob";     SOLVER_SHORT="hob" ;;
  fd|em_fd)           SOLVER_BASE="em_fd";      SOLVER_SHORT="fd" ;;
  mod|em_mod)         SOLVER_BASE="em_mod";     SOLVER_SHORT="mod" ;;
  hob_cpp|em_hob_cpp) SOLVER_BASE="em_hob_cpp"; SOLVER_SHORT="hobcpp" ;;
  fd_cpp|em_fd_cpp)   SOLVER_BASE="em_fd_cpp";  SOLVER_SHORT="fdcpp" ;;
  mod_cpp|em_mod_cpp) SOLVER_BASE="em_mod_cpp"; SOLVER_SHORT="modcpp" ;;
  *) echo "Error: --solver must be hob, fd, mod, hob_cpp, fd_cpp, or mod_cpp (got '${SOLVER}')." >&2; exit 1 ;;
esac

case "${PRECISION}" in
  double) SOLVER_BIN="${SOLVER_BASE}" ;;
  float)  SOLVER_BIN="${SOLVER_BASE}_fp32" ;;
  *) echo "Error: --precision must be double or float (got '${PRECISION}')." >&2; exit 1 ;;
esac

case "${PROVISIONING}" in
  FLEX_START|STANDARD|SPOT) ;;
  *) echo "Error: --provisioning must be FLEX_START, STANDARD, or SPOT." >&2; exit 1 ;;
esac

RUNNER_LOCAL="${SCRIPT_DIR}/job_runner.sh"

BUCKET="${BUCKET#gs://}"
BUCKET="${BUCKET%%/*}"

STAMP="$(date -u +%Y%m%d-%H%M%S)"
if [[ -z "${JOB_NAME}" ]]; then
  JOB_NAME="em-${SOLVER_SHORT}-${STAMP}"
fi
# Cloud Batch job names must be lowercase letters, numbers, and hyphens (<=63 chars)
JOB_NAME="$(echo "${JOB_NAME}" | tr '[:upper:]_' '[:lower:]-' | sed -E 's/[^a-z0-9-]//g' | cut -c1-63)"

if [[ "${SERVICE_ACCOUNT}" == "default" || "${SERVICE_ACCOUNT}" == "DEFAULT" ]]; then
  SERVICE_ACCOUNT=""
elif [[ -z "${SERVICE_ACCOUNT}" && -n "${SA_NAME}" ]]; then
  SERVICE_ACCOUNT="${SA_NAME}@${PROJECT}.iam.gserviceaccount.com"
fi

if (( STOCK_IMAGE == 1 )); then
  IMAGE="projects/deeplearning-platform-release/global/images/family/common-cu129-ubuntu-2404-nvidia-580"
  if [[ -z "${REPO_URL}" ]]; then
    REPO_URL="$(git -C "${REPO_ROOT}" remote get-url origin 2>/dev/null || true)"
  fi
  if [[ -z "${BRANCH}" ]]; then
    BRANCH="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo main)"
    [[ "${BRANCH}" == "HEAD" || -z "${BRANCH}" ]] && BRANCH="main"
  fi
elif [[ -z "${IMAGE}" ]]; then
  IMAGE="projects/${PROJECT}/global/images/family/${IMAGE_FAMILY}"
fi

# Convert duration like 3h, 90m, 2d, 10800s -> integer seconds string "<N>s"
MAX_DURATION_SEC="$(python3 - "${MAX_DURATION}" "${PROVISIONING}" <<'PYEOF'
import re, sys
raw, prov = sys.argv[1].strip().lower(), sys.argv[2]
m = re.fullmatch(r"(\d+)\s*([smhd]?)", raw)
if not m:
    sys.exit(f"Invalid --max-duration '{raw}'. Use e.g. 90m, 3h, 1d, or 10800s.")
val = int(m.group(1))
unit = m.group(2) or "s"
mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
secs = val * mult
if prov == "FLEX_START":
    if secs < 600:
        sys.exit("Error: FLEX_START requires --max-duration of at least 10m (600s).")
    if secs > 7 * 86400:
        sys.exit("Error: FLEX_START allows --max-duration up to 7d (604800s).")
print(f"{secs}s")
PYEOF
)"

# Auto-detect mesh from --cfg if --mesh was not explicitly passed
if [[ -z "${MESH_PATH}" && -z "${INPUT_DIR}" ]]; then
  CFG_DIR="$(cd "$(dirname "${CFG_PATH}")" && pwd)"
  AUTO_MESH="$(python3 - "${CFG_PATH}" "${CFG_DIR}" "${REPO_ROOT}" <<'PYEOF'
import os, sys
cfg_path, cfg_dir, repo_root = sys.argv[1], sys.argv[2], sys.argv[3]
with open(cfg_path, "r", encoding="utf-8") as f:
    for line in f:
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        if k.strip().lower() in ("mesh", "mesh_path"):
            val = v.split("#", 1)[0].strip()
            if not val:
                continue
            candidates = []
            if os.path.isabs(val):
                candidates.append(val)
            else:
                # Search relative to cfg_dir, its parent dirs (up to repo_root), and cwd
                cur = cfg_dir
                for _ in range(5):
                    candidates.append(os.path.normpath(os.path.join(cur, val)))
                    if cur == repo_root or os.path.dirname(cur) == cur:
                        break
                    cur = os.path.dirname(cur)
                candidates.append(os.path.normpath(os.path.join(cfg_dir, os.path.basename(val))))
                candidates.append(os.path.normpath(val))
            for cand in candidates:
                if os.path.isfile(cand):
                    print(cand)
                    sys.exit(0)
PYEOF
  )"
  if [[ -n "${AUTO_MESH}" ]]; then
    MESH_PATH="${AUTO_MESH}"
    echo "[flex-submit] Auto-detected mesh from config: ${MESH_PATH}"
  else
    echo "[flex-submit] WARNING: Could not auto-resolve local mesh from '${CFG_PATH}'. Pass --mesh or --input-dir if needed." >&2
  fi
fi

if [[ -n "${MESH_PATH}" && ! -f "${MESH_PATH}" ]]; then
  echo "Error: mesh file '${MESH_PATH}' does not exist." >&2
  exit 1
fi
if [[ -n "${INPUT_DIR}" && ! -d "${INPUT_DIR}" ]]; then
  echo "Error: input directory '${INPUT_DIR}' does not exist." >&2
  exit 1
fi

GCS_JOB_ROOT="gs://${BUCKET}/jobs/${JOB_NAME}"
GCS_INPUT_URI="${GCS_JOB_ROOT}/input"
GCS_OUTPUT_URI="${GCS_JOB_ROOT}/output"
GCS_RUNNER_URI="${GCS_JOB_ROOT}/scripts/job_runner.sh"
CFG_BASENAME="$(basename "${CFG_PATH}")"

# Generate Cloud Batch v1 JSON spec
JOB_JSON="$(mktemp /tmp/em-mod-batch-XXXXXX.json)"
cleanup_tmp() { rm -f "${JOB_JSON}"; }
trap cleanup_tmp EXIT

python3 - "${JOB_JSON}" \
  "${PROJECT}" "${REGION}" "${ZONE}" "${NODES}" "${MACHINE_TYPE}" \
  "${GPU_TYPE}" "${GPU_COUNT}" "${LOCAL_SSD_GB}" "${PROVISIONING}" \
  "${MAX_DURATION_SEC}" "${IMAGE}" "${BOOT_DISK_GB}" "${BOOT_DISK_TYPE}" \
  "${SERVICE_ACCOUNT}" "${NETWORK}" "${SUBNETWORK}" "${NETWORK_TAG}" \
  "${GCS_INPUT_URI}" "${GCS_OUTPUT_URI}" "${GCS_RUNNER_URI}" \
  "${SOLVER_BIN}" "${CFG_BASENAME}" "${PRECISION}" "${GPUS_PER_NODE}" \
  "${OOC_MAX_MEM_GIB}" "${ENABLE_RDMA}" "${EXTRA_MPI_ARGS}" \
  "${REPO_URL}" "${BRANCH}" "${JOB_NAME}" <<'PYEOF'
import json
import sys

(
    out_json,
    project, region, zone, nodes_s, machine_type,
    gpu_type, gpu_count_s, local_ssd_gb_s, provisioning,
    max_duration_sec, image, boot_disk_gb_s, boot_disk_type,
    service_account, network, subnetwork, network_tag,
    gcs_input_uri, gcs_output_uri, gcs_runner_uri,
    solver_bin, cfg_basename, precision, gpus_per_node_s,
    ooc_max_mem_gib, enable_rdma, extra_mpi_args,
    repo_url, branch, job_name,
) = sys.argv[1:]

nodes = int(nodes_s)
gpu_count = int(gpu_count_s)
local_ssd_gb = int(local_ssd_gb_s)
boot_disk_gb = int(boot_disk_gb_s)

env_vars = {
    "GCS_INPUT_URI": gcs_input_uri,
    "GCS_OUTPUT_URI": gcs_output_uri,
    "GCS_RUNNER_URI": gcs_runner_uri,
    "SOLVER_BIN": solver_bin,
    "CFG_BASENAME": cfg_basename,
    "PRECISION": precision,
    "GPUS_PER_NODE": gpus_per_node_s,
    "ENABLE_RDMA": enable_rdma,
}
if ooc_max_mem_gib:
    env_vars["OOC_MAX_MEM_GIB"] = ooc_max_mem_gib
if extra_mpi_args:
    env_vars["EXTRA_MPI_ARGS"] = extra_mpi_args
if repo_url:
    env_vars["FALLBACK_REPO_URL"] = repo_url
    env_vars["FALLBACK_BRANCH"] = branch or "main"

bootstrap_setup = (
    "#!/bin/bash\n"
    "set -eu\n"
    "export PATH=\"/snap/bin:/opt/google-cloud-sdk/bin:/usr/lib/google-cloud-sdk/bin:/usr/local/google-cloud-sdk/bin:/opt/em-mod/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}\"\n"
    "mkdir -p /work/scripts\n"
    "if command -v gcloud >/dev/null 2>&1; then\n"
    "  gcloud storage cp \"${GCS_RUNNER_URI}\" /work/scripts/job_runner.sh\n"
    "elif command -v gsutil >/dev/null 2>&1; then\n"
    "  gsutil cp \"${GCS_RUNNER_URI}\" /work/scripts/job_runner.sh\n"
    "else\n"
    "  python3 - \"${GCS_RUNNER_URI}\" /work/scripts/job_runner.sh <<'PYEOF'\n"
    "import json, sys, urllib.parse, urllib.request\n"
    "uri, dst = sys.argv[1], sys.argv[2]\n"
    "bucket, obj = uri[5:].split('/', 1)\n"
    "treq = urllib.request.Request(\n"
    "    'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token',\n"
    "    headers={'Metadata-Flavor': 'Google'},\n"
    ")\n"
    "tok = json.loads(urllib.request.urlopen(treq, timeout=15).read())['access_token']\n"
    "url = f'https://storage.googleapis.com/storage/v1/b/{bucket}/o/{urllib.parse.quote(obj, safe=\"\")}?alt=media'\n"
    "req = urllib.request.Request(url, headers={'Authorization': f'Bearer {tok}'})\n"
    "with urllib.request.urlopen(req, timeout=120) as r, open(dst, 'wb') as f:\n"
    "    while True:\n"
    "        chunk = r.read(1 << 20)\n"
    "        if not chunk:\n"
    "            break\n"
    "        f.write(chunk)\n"
    "PYEOF\n"
    "fi\n"
    "chmod +x /work/scripts/job_runner.sh\n"
    "exec bash /work/scripts/job_runner.sh setup\n"
)

bootstrap_run = (
    "#!/bin/bash\n"
    "set -eu\n"
    "export PATH=\"/snap/bin:/opt/google-cloud-sdk/bin:/usr/lib/google-cloud-sdk/bin:/usr/local/google-cloud-sdk/bin:/opt/em-mod/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}\"\n"
    "exec bash /work/scripts/job_runner.sh run\n"
)

policy = {
    "machineType": machine_type,
    "provisioningModel": provisioning,
    "bootDisk": {
        "image": image,
        "type": boot_disk_type,
        "sizeGb": boot_disk_gb,
    },
}

if provisioning == "FLEX_START":
    # Mandatory for DWS FLEX_START in Cloud Batch
    policy["reservation"] = "NO_RESERVATION"

if gpu_count > 0 and gpu_type:
    policy["accelerators"] = [{"type": gpu_type, "count": gpu_count}]

volumes = []
if local_ssd_gb > 0:
    policy["disks"] = [
        {
            "deviceName": "ooc-ssd",
            "newDisk": {
                "type": "local-ssd",
                "sizeGb": local_ssd_gb,
            },
        }
    ]
    volumes.append(
        {
            "deviceName": "ooc-ssd",
            "mountPath": "/mnt/disks/nvme_raid0",
        }
    )

net_iface = {
    "network": f"projects/{project}/global/networks/{network}",
}
if subnetwork:
    net_iface["subnetwork"] = f"projects/{project}/regions/{region}/subnetworks/{subnetwork}"

alloc_policy = {
    "instances": [
        {
            "policy": policy,
            # Deep Learning VM / pre-baked em-mod image already includes NVIDIA drivers
            "installGpuDrivers": False,
        }
    ],
    "network": {
        "networkInterfaces": [net_iface],
    },
    "tags": [network_tag],
    "labels": {
        "app": "em-mod",
        "solver": solver_bin.replace("_", "-"),
        "provisioning": provisioning.lower().replace("_", "-"),
    },
}
if service_account:
    alloc_policy["serviceAccount"] = {"email": service_account}

if zone:
    alloc_policy["location"] = {"allowedLocations": [f"zones/{zone}"]}
else:
    alloc_policy["location"] = {"allowedLocations": [f"regions/{region}"]}

task_spec = {
    "runnables": [
        {"script": {"text": bootstrap_setup}},
        {"barrier": {"name": "setup-done"}},
        {"script": {"text": bootstrap_run}},
        {"barrier": {"name": "mpi-done"}},
    ],
    "maxRunDuration": max_duration_sec,
    "maxRetryCount": 0,
    "environment": {
        "variables": env_vars,
    },
}
if volumes:
    task_spec["volumes"] = volumes

job_spec = {
    "taskGroups": [
        {
            "taskCount": nodes,
            "parallelism": nodes,
            "taskCountPerNode": 1,
            "requireHostsFile": True,
            "permissiveSsh": True,
            "taskSpec": task_spec,
        }
    ],
    "allocationPolicy": alloc_policy,
    "logsPolicy": {
        "destination": "CLOUD_LOGGING",
    },
    "labels": {
        "app": "em-mod",
        "job": job_name,
    },
}

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(job_spec, f, indent=2)
    f.write("\n")
PYEOF

echo "[flex-submit] Job Name:     ${JOB_NAME}"
echo "[flex-submit] Cluster:      ${NODES}x ${MACHINE_TYPE} (${PROVISIONING}, max=${MAX_DURATION_SEC})"
echo "[flex-submit] Solver:       ${SOLVER_BIN} (${PRECISION})"
echo "[flex-submit] Boot Image:   ${IMAGE}"
echo "[flex-submit] GCS Inputs:   ${GCS_INPUT_URI}/"
echo "[flex-submit] GCS Outputs:  ${GCS_OUTPUT_URI}/"

if (( DRY_RUN == 1 )); then
  echo ""
  echo "[flex-submit] DRY RUN — GCS uploads:"
  echo "  gcloud storage cp ${RUNNER_LOCAL} ${GCS_RUNNER_URI}"
  echo "  gcloud storage cp ${CFG_PATH} ${GCS_INPUT_URI}/${CFG_BASENAME}"
  if [[ -n "${MESH_PATH}" ]]; then
    echo "  gcloud storage cp ${MESH_PATH} ${GCS_INPUT_URI}/$(basename "${MESH_PATH}")"
  fi
  if [[ -n "${INPUT_DIR}" ]]; then
    echo "  gcloud storage cp -r ${INPUT_DIR%/}/* ${GCS_INPUT_URI}/"
  fi
  echo ""
  echo "[flex-submit] DRY RUN — Cloud Batch job spec:"
  cat "${JOB_JSON}"
  echo ""
  echo "[flex-submit] DRY RUN — Submit command:"
  echo "  gcloud batch jobs submit ${JOB_NAME} --project=${PROJECT} --location=${REGION} --config=${JOB_JSON}"
  exit 0
fi

echo "[flex-submit] 1/2 Uploading runner script and inputs to GCS..."
gcloud storage cp "${RUNNER_LOCAL}" "${GCS_RUNNER_URI}"
gcloud storage cp "${CFG_PATH}" "${GCS_INPUT_URI}/${CFG_BASENAME}"
if [[ -n "${MESH_PATH}" ]]; then
  gcloud storage cp "${MESH_PATH}" "${GCS_INPUT_URI}/$(basename "${MESH_PATH}")"
fi
if [[ -n "${INPUT_DIR}" ]]; then
  shopt -s nullglob
  IN_FILES=("${INPUT_DIR%/}"/*)
  shopt -u nullglob
  if (( ${#IN_FILES[@]} > 0 )); then
    gcloud storage cp -r "${IN_FILES[@]}" "${GCS_INPUT_URI}/"
  fi
fi

echo "[flex-submit] 2/2 Submitting Cloud Batch job '${JOB_NAME}' to ${REGION}..."
gcloud batch jobs submit "${JOB_NAME}" \
  --project="${PROJECT}" \
  --location="${REGION}" \
  --config="${JOB_JSON}"

echo ""
echo "[flex-submit] Job submitted! You may now disconnect or turn off your workstation."
echo "  VMs will be deleted automatically by Cloud Batch once the job exits."
echo ""
echo "Check status & fetch results later:"
echo "  bash cluster/flex_start/fetch_results.sh \\"
echo "    --project ${PROJECT} \\"
echo "    --region ${REGION} \\"
echo "    --bucket ${BUCKET} \\"
echo "    --job-name ${JOB_NAME}"
