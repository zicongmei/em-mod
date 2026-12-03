#!/usr/bin/env bash
# Runs INSIDE each Google Cloud Batch VM (never touches C code for GCS I/O).
#
# Invoked in two Cloud Batch runnable phases separated by native barriers:
#   Phase 1 (`setup`, all nodes in parallel):
#     - Mount/assemble Local NVMe SSDs as RAID-0 at /mnt/disks/nvme_raid0 (if present)
#     - Verify pre-baked C binaries in /opt/em-mod/bin (optional fallback build if absent)
#     - Download input model + .cfg from GCS (${GCS_INPUT_URI}) to /work/input/
#   [Cloud Batch Barrier: setup-done]
#   Phase 2 (`run`, Task 0 launches mpirun across all nodes):
#     - Rewrite a run .cfg with local /work/input mesh, NVMe ooc_dir, /work/output files
#     - Launch mpirun on pure C/CUDA/MPI solver binary (em_hob / em_fd / em_mod)
#     - Upload outputs, solver.log, and job_status.json to ${GCS_OUTPUT_URI}
#       via EXIT trap (even if the solver exits non-zero)
#   [Cloud Batch Barrier: mpi-done — keeps worker VMs alive until Task 0 finishes]
set -euo pipefail

MODE="${1:-}"
if [[ "${MODE}" != "setup" && "${MODE}" != "run" ]]; then
  echo "[job_runner] Usage: $0 <setup|run>" >&2
  exit 2
fi

TASK_INDEX="${BATCH_TASK_INDEX:-0}"
TASK_COUNT="${BATCH_TASK_COUNT:-1}"
WORK_DIR="/work"
INPUT_DIR="${WORK_DIR}/input"
OUTPUT_DIR="${WORK_DIR}/output"
NVME_MOUNT="/mnt/disks/nvme_raid0"

: "${GCS_INPUT_URI:?GCS_INPUT_URI must be set}"
: "${GCS_OUTPUT_URI:?GCS_OUTPUT_URI must be set}"
: "${SOLVER_BIN:?SOLVER_BIN must be set (e.g. em_hob, em_fd, em_mod)}"
: "${CFG_BASENAME:?CFG_BASENAME must be set}"

if [[ -f /etc/profile.d/em-mod-mpi.sh ]]; then
  # shellcheck disable=SC1091
  source /etc/profile.d/em-mod-mpi.sh
fi
export PATH="/snap/bin:/opt/google-cloud-sdk/bin:/usr/lib/google-cloud-sdk/bin:/usr/local/google-cloud-sdk/bin:/opt/em-mod/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"

gcs_download_prefix() {
  local gcs_prefix="${1%/}"
  local dst_dir="$2"
  mkdir -p "${dst_dir}"
  if command -v gcloud >/dev/null 2>&1; then
    gcloud storage cp -r "${gcs_prefix}/*" "${dst_dir}/"
  elif command -v gsutil >/dev/null 2>&1; then
    gsutil -m cp -r "${gcs_prefix}/*" "${dst_dir}/"
  else
    python3 - "${gcs_prefix}" "${dst_dir}" <<'PYEOF'
import json, os, sys, urllib.parse, urllib.request
gcs_prefix, dst_dir = sys.argv[1], sys.argv[2]
bucket, prefix = gcs_prefix[5:].split("/", 1)
if not prefix.endswith("/"):
    prefix += "/"
treq = urllib.request.Request(
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
    headers={"Metadata-Flavor": "Google"},
)
tok = json.loads(urllib.request.urlopen(treq, timeout=15).read())["access_token"]
auth = {"Authorization": f"Bearer {tok}"}
page_token = None
count = 0
while True:
    params = {"prefix": prefix}
    if page_token:
        params["pageToken"] = page_token
    lurl = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{urllib.parse.urlencode(params)}"
    data = json.loads(urllib.request.urlopen(urllib.request.Request(lurl, headers=auth), timeout=60).read())
    for item in data.get("items", []):
        name = item["name"]
        rel = name[len(prefix):]
        if not rel or rel.endswith("/"):
            continue
        out_path = os.path.join(dst_dir, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        durl = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{urllib.parse.quote(name, safe='')}?alt=media"
        with urllib.request.urlopen(urllib.request.Request(durl, headers=auth), timeout=300) as r, open(out_path, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        count += 1
    page_token = data.get("nextPageToken")
    if not page_token:
        break
if count == 0:
    raise RuntimeError(f"No objects found under {gcs_prefix}/")
print(f"[job_runner] Downloaded {count} file(s) via GCS REST API.")
PYEOF
  fi
}

gcs_upload_dir() {
  local src_dir="$1"
  local gcs_prefix="${2%/}"
  shopt -s nullglob
  local files=("${src_dir}"/*)
  shopt -u nullglob
  if (( ${#files[@]} == 0 )); then
    return 0
  fi
  if command -v gcloud >/dev/null 2>&1; then
    gcloud storage cp -r "${files[@]}" "${gcs_prefix}/"
  elif command -v gsutil >/dev/null 2>&1; then
    gsutil -m cp -r "${files[@]}" "${gcs_prefix}/"
  else
    python3 - "${src_dir}" "${gcs_prefix}" <<'PYEOF'
import json, os, sys, urllib.parse, urllib.request
src_dir, gcs_prefix = sys.argv[1], sys.argv[2]
bucket, prefix = gcs_prefix[5:].split("/", 1)
if not prefix.endswith("/"):
    prefix += "/"
treq = urllib.request.Request(
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
    headers={"Metadata-Flavor": "Google"},
)
tok = json.loads(urllib.request.urlopen(treq, timeout=15).read())["access_token"]
count = 0
for root, _, filenames in os.walk(src_dir):
    for fn in filenames:
        full = os.path.join(root, fn)
        rel = os.path.relpath(full, src_dir).replace(os.sep, "/")
        obj_name = prefix + rel
        uurl = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?uploadType=media&name={urllib.parse.quote(obj_name, safe='')}"
        with open(full, "rb") as f:
            body = f.read()
        req = urllib.request.Request(
            uurl,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {tok}",
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(body)),
            },
        )
        urllib.request.urlopen(req, timeout=300).read()
        count += 1
print(f"[job_runner] Uploaded {count} file(s) via GCS REST API.")
PYEOF
  fi
}

setup_nvme_storage() {
  # Case 1: Cloud Batch already mounted a local-ssd volume at ${NVME_MOUNT}
  if mountpoint -q "${NVME_MOUNT}" 2>/dev/null; then
    mkdir -p "${NVME_MOUNT}/em_ooc"
    chmod 1777 "${NVME_MOUNT}" "${NVME_MOUNT}/em_ooc"
    echo "[job_runner][node ${TASK_INDEX}] Using pre-mounted NVMe at ${NVME_MOUNT}:"
    df -h "${NVME_MOUNT}"
    return 0
  fi

  # Case 2: Built-in raw Local NVMe SSDs (e.g., 16x on a3-highgpu-8g, 32x on a3-ultragpu-8g)
  shopt -s nullglob
  local raw_devs=(/dev/disk/by-id/google-local-nvme-ssd-*)
  shopt -u nullglob

  local devs=()
  for d in "${raw_devs[@]}"; do
    # Skip partition entries like *-part1
    [[ "${d}" == *-part* ]] && continue
    local real_dev
    real_dev="$(readlink -f "${d}")"
    # Skip if already mounted
    if lsblk -no MOUNTPOINT "${real_dev}" 2>/dev/null | grep -q '[^[:space:]]'; then
      continue
    fi
    devs+=("${real_dev}")
  done

  if (( ${#devs[@]} == 0 )); then
    echo "[job_runner][node ${TASK_INDEX}] No unmounted Local NVMe SSDs detected; OOC will use /tmp/em_ooc."
    mkdir -p /tmp/em_ooc
    chmod 1777 /tmp/em_ooc
    return 0
  fi

  mkdir -p "${NVME_MOUNT}"
  if (( ${#devs[@]} == 1 )); then
    echo "[job_runner][node ${TASK_INDEX}] Formatting single Local NVMe ${devs[0]} -> ${NVME_MOUNT}..."
    mkfs.ext4 -F -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard "${devs[0]}"
    mount -o discard,defaults "${devs[0]}" "${NVME_MOUNT}"
  else
    echo "[job_runner][node ${TASK_INDEX}] Striping ${#devs[@]} Local NVMe SSDs into RAID-0 (/dev/md0) -> ${NVME_MOUNT}..."
    if ! command -v mdadm >/dev/null 2>&1; then
      export DEBIAN_FRONTEND=noninteractive
      apt-get update && apt-get install -y --no-install-recommends mdadm
    fi
    if [[ -b /dev/md0 ]]; then
      mdadm --stop /dev/md0 || true
    fi
    mdadm --create /dev/md0 --force --level=0 --raid-devices="${#devs[@]}" "${devs[@]}"
    mkfs.ext4 -F -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard /dev/md0
    mount -o discard,defaults /dev/md0 "${NVME_MOUNT}"
  fi

  mkdir -p "${NVME_MOUNT}/em_ooc"
  chmod 1777 "${NVME_MOUNT}" "${NVME_MOUNT}/em_ooc"
  df -h "${NVME_MOUNT}"
}

ensure_solver_binary() {
  if command -v "${SOLVER_BIN}" >/dev/null 2>&1; then
    echo "[job_runner][node ${TASK_INDEX}] Found pre-baked solver: $(command -v "${SOLVER_BIN}")"
    if [[ -f /opt/em-mod/BUILD_INFO.txt ]]; then
      sed 's/^/  /' /opt/em-mod/BUILD_INFO.txt
    fi
    return 0
  fi

  # Optional fallback if user intentionally ran with --stock-image instead of pre-baked image
  if [[ -n "${FALLBACK_REPO_URL:-}" ]]; then
    echo "[job_runner][node ${TASK_INDEX}] '${SOLVER_BIN}' not pre-installed; building from ${FALLBACK_REPO_URL} (${FALLBACK_BRANCH:-main})..."
    mkdir -p /opt/em-mod
    rm -rf /opt/em-mod/src
    if ! command -v git >/dev/null 2>&1; then
      export DEBIAN_FRONTEND=noninteractive
      apt-get update && apt-get install -y --no-install-recommends git ca-certificates
    fi
    git clone --depth 1 --branch "${FALLBACK_BRANCH:-main}" "${FALLBACK_REPO_URL}" /opt/em-mod/src
    bash /opt/em-mod/src/cluster/image_build/bake_node.sh \
      --src-dir /opt/em-mod/src \
      --cuda-arches "${FALLBACK_CUDA_ARCHES:-75,80,89,90}" \
      --precision "${PRECISION:-double}"
    # shellcheck disable=SC1091
    source /etc/profile.d/em-mod-mpi.sh
    export PATH="/opt/em-mod/bin:/usr/local/cuda/bin:${PATH}"
    return 0
  fi

  echo "[job_runner][node ${TASK_INDEX}] Error: solver binary '${SOLVER_BIN}' not found. Build an image with cluster/image_build/build_image.sh or pass --stock-image." >&2
  exit 1
}

prepare_run_cfg() {
  local orig_cfg="${INPUT_DIR}/${CFG_BASENAME}"
  local run_cfg="${INPUT_DIR}/.batch_run.cfg"
  local ooc_dir="/tmp/em_ooc"
  if mountpoint -q "${NVME_MOUNT}" 2>/dev/null; then
    ooc_dir="${NVME_MOUNT}/em_ooc"
  fi
  if [[ ! -f "${orig_cfg}" ]]; then
    echo "[job_runner][node ${TASK_INDEX}] Error: config file '${orig_cfg}' not found in ${INPUT_DIR}." >&2
    exit 1
  fi

  python3 - "${orig_cfg}" "${run_cfg}" "${INPUT_DIR}" "${OUTPUT_DIR}" "${ooc_dir}" \
    "${SOLVER_BIN}" "${OOC_MAX_MEM_GIB:-}" "${KEEP_OOC_DIR:-0}" <<'PYEOF'
import os
import sys

orig_cfg, run_cfg, input_dir, output_dir, ooc_dir, solver_bin, ooc_max_mem, keep_ooc = sys.argv[1:]

output_keys = {
    "out_freq_csv",
    "out_current_msh",
    "out_laguerre_csv",
    "out_laguerre_bin",
    "out_time_csv",
}
supports_ooc = solver_bin.startswith("em_hob") or solver_bin.startswith("em_mod")

seen_keys = set()
out_lines = []

with open(orig_cfg, "r", encoding="utf-8") as f:
    for raw in f:
        line = raw.rstrip("\r\n")
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            out_lines.append(line)
            continue

        key_raw, val_raw = stripped.split("=", 1)
        key = key_raw.strip()
        key_l = key.lower()
        val = val_raw.split("#", 1)[0].strip()
        seen_keys.add(key_l)

        if key_l in ("mesh", "mesh_path"):
            cand1 = val if os.path.isabs(val) else os.path.join(input_dir, val)
            cand2 = os.path.join(input_dir, os.path.basename(val))
            if os.path.isfile(cand1):
                new_val = cand1
            elif os.path.isfile(cand2):
                new_val = cand2
            else:
                new_val = val
            out_lines.append(f"{key} = {new_val}")
        elif key_l in output_keys:
            if val:
                out_lines.append(f"{key} = {os.path.join(output_dir, os.path.basename(val))}")
            else:
                out_lines.append(line)
        elif key_l == "ooc_dir" and supports_ooc and keep_ooc != "1":
            out_lines.append(f"ooc_dir = {ooc_dir}")
        elif key_l == "ooc_max_mem_gib" and supports_ooc and ooc_max_mem:
            out_lines.append(f"ooc_max_mem_gib = {ooc_max_mem}")
        else:
            out_lines.append(line)

if supports_ooc:
    if "ooc_dir" not in seen_keys and keep_ooc != "1":
        out_lines.append(f"ooc_dir = {ooc_dir}")
    if ooc_max_mem and "ooc_max_mem_gib" not in seen_keys:
        out_lines.append(f"ooc_max_mem_gib = {ooc_max_mem}")

if solver_bin.startswith("em_hob") and "out_freq_csv" not in seen_keys:
    out_lines.append(f"out_freq_csv = {os.path.join(output_dir, 'weights_hob.csv')}")
elif solver_bin.startswith("em_fd") and "out_freq_csv" not in seen_keys:
    out_lines.append(f"out_freq_csv = {os.path.join(output_dir, 'weights_freq.csv')}")
elif solver_bin.startswith("em_mod") and "out_laguerre_csv" not in seen_keys:
    out_lines.append(f"out_laguerre_csv = {os.path.join(output_dir, 'weights_laguerre.csv')}")

with open(run_cfg, "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines) + "\n")
PYEOF
}

if [[ "${MODE}" == "setup" ]]; then
  echo "[job_runner][node ${TASK_INDEX}/${TASK_COUNT}] Host=$(hostname) User=$(whoami)"
  # On Ubuntu 24.04 (socket-activated ssh.socket), Cloud Batch's permissiveSsh setup
  # may skip reloading sshd if sshd.service wasn't active yet; ensure ssh picks up config.
  if command -v systemctl >/dev/null 2>&1; then
    systemctl restart ssh 2>/dev/null || systemctl restart sshd 2>/dev/null || true
  fi
  setup_nvme_storage
  ensure_solver_binary

  mkdir -p "${INPUT_DIR}" "${OUTPUT_DIR}"
  chmod 1777 "${WORK_DIR}" "${INPUT_DIR}" "${OUTPUT_DIR}"

  echo "[job_runner][node ${TASK_INDEX}] Downloading inputs from ${GCS_INPUT_URI}/ -> ${INPUT_DIR}/..."
  gcs_download_prefix "${GCS_INPUT_URI}" "${INPUT_DIR}"
  # Generate .batch_run.cfg on EVERY node so all MPI ranks read the same local file
  prepare_run_cfg
  ls -lh "${INPUT_DIR}"

  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[job_runner][node ${TASK_INDEX}] GPUs:"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  fi
  echo "[job_runner][node ${TASK_INDEX}] Setup complete."
  exit 0
fi

# ── MODE == "run" ────────────────────────────────────────────────────────────
if [[ "${TASK_INDEX}" != "0" ]]; then
  echo "[job_runner][node ${TASK_INDEX}] Worker node ready; proceeding to mpi-done barrier."
  exit 0
fi

START_EPOCH="$(date +%s)"
START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
SOLVER_RC=1
UPLOAD_DONE=0
OOC_DIR="/tmp/em_ooc"
if mountpoint -q "${NVME_MOUNT}" 2>/dev/null; then
  OOC_DIR="${NVME_MOUNT}/em_ooc"
fi

upload_results() {
  local trap_rc=$?
  if (( UPLOAD_DONE == 1 )); then
    return
  fi
  UPLOAD_DONE=1
  local final_rc="${SOLVER_RC}"
  if (( trap_rc != 0 && final_rc == 0 )); then
    final_rc="${trap_rc}"
  fi
  local end_epoch end_utc elapsed
  end_epoch="$(date +%s)"
  end_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  elapsed=$((end_epoch - START_EPOCH))

  mkdir -p "${OUTPUT_DIR}"
  python3 - "${OUTPUT_DIR}/job_status.json" "${final_rc}" "${START_UTC}" "${end_utc}" \
    "${elapsed}" "${TASK_COUNT}" "${GPUS_PER_NODE:-0}" "${SOLVER_BIN}" "$(hostname)" <<'PYEOF' || true
import json, sys
out_path, rc, start_utc, end_utc, elapsed, nodes, gpus_per_node, solver, host = sys.argv[1:]
payload = {
    "status": "SUCCEEDED" if int(rc) == 0 else "FAILED",
    "exit_code": int(rc),
    "start_utc": start_utc,
    "end_utc": end_utc,
    "elapsed_seconds": int(elapsed),
    "node_count": int(nodes),
    "gpus_per_node": int(gpus_per_node),
    "total_gpus": int(nodes) * int(gpus_per_node),
    "solver_bin": solver,
    "head_host": host,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
PYEOF

  # Clean OOC scratch slabs before exiting
  rm -rf "${OOC_DIR:?}"/* 2>/dev/null || true

  echo "[job_runner][head] Uploading ${OUTPUT_DIR}/* -> ${GCS_OUTPUT_URI%/}/ (exit_code=${final_rc})..."
  ls -lh "${OUTPUT_DIR}" || true
  gcs_upload_dir "${OUTPUT_DIR}" "${GCS_OUTPUT_URI}" || echo "[job_runner][head] WARNING: GCS upload failed!" >&2
}
trap upload_results EXIT

# Determine GPUs per node (allow explicit GPUS_PER_NODE override, else auto-detect)
if [[ -z "${GPUS_PER_NODE:-}" || "${GPUS_PER_NODE}" == "0" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPUS_PER_NODE="$(nvidia-smi -L | wc -l | tr -d ' ')"
  else
    GPUS_PER_NODE=1
  fi
fi
if (( GPUS_PER_NODE < 1 )); then
  GPUS_PER_NODE=1
fi

# Build OpenMPI hostfile from $BATCH_HOSTS_FILE
HOSTFILE="${WORK_DIR}/hosts.txt"
: > "${HOSTFILE}"
if [[ -n "${BATCH_HOSTS_FILE:-}" && -f "${BATCH_HOSTS_FILE}" ]]; then
  while IFS= read -r host; do
    host="$(echo "${host}" | awk '{print $1}')"
    [[ -z "${host}" || "${host}" == \#* ]] && continue
    echo "${host} slots=${GPUS_PER_NODE}" >> "${HOSTFILE}"
  done < "${BATCH_HOSTS_FILE}"
else
  echo "localhost slots=${GPUS_PER_NODE}" >> "${HOSTFILE}"
fi

NUM_HOSTS="$(wc -l < "${HOSTFILE}" | tr -d ' ')"
TOTAL_NP=$((NUM_HOSTS * GPUS_PER_NODE))

echo "[job_runner][head] Hostfile (${NUM_HOSTS} nodes x ${GPUS_PER_NODE} GPUs = ${TOTAL_NP} MPI ranks):"
cat "${HOSTFILE}"

if (( NUM_HOSTS > 1 )); then
  echo "[job_runner][head] Verifying passwordless SSH to peer nodes..."
  while IFS= read -r line; do
    peer="$(echo "${line}" | awk '{print $1}')"
    [[ -z "${peer}" ]] && continue
    ssh -n -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      "${peer}" 'echo "  SSH OK: $(hostname)"'
  done < "${HOSTFILE}"
fi

# Runtime .cfg was generated on every node during setup; verify & save copy to output
RUN_CFG="${INPUT_DIR}/.batch_run.cfg"
if [[ ! -f "${RUN_CFG}" ]]; then
  prepare_run_cfg
fi

cp "${RUN_CFG}" "${OUTPUT_DIR}/effective_run.cfg"
echo "[job_runner][head] Effective solver config:"
sed 's/^/  /' "${RUN_CFG}"

IFACE="${MPI_IFACE:-}"
if [[ -z "${IFACE}" ]]; then
  IFACE="$(ip -o -4 route show to default | awk '{print $5; exit}')"
fi

SOLVER_PATH="$(command -v "${SOLVER_BIN}")"
MPI_CMD=(mpirun)
if [[ "$(id -u)" -eq 0 ]]; then
  MPI_CMD+=(--allow-run-as-root)
fi
MPI_CMD+=(
  --hostfile "${HOSTFILE}"
  -np "${TOTAL_NP}"
  --map-by "ppr:${GPUS_PER_NODE}:node"
  --mca btl_tcp_if_include "${IFACE}"
  --mca oob_tcp_if_include "${IFACE}"
  --mca plm_rsh_args "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
  -x PATH
  -x LD_LIBRARY_PATH
  -x "NCCL_SOCKET_IFNAME=${IFACE}"
)
if [[ "${ENABLE_RDMA:-0}" != "1" ]]; then
  MPI_CMD+=(-x NCCL_IB_DISABLE=1)
fi
if [[ -n "${EXTRA_MPI_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_MPI_ARGS})
  MPI_CMD+=("${EXTRA_ARR[@]}")
fi
MPI_CMD+=("${SOLVER_PATH}" "${RUN_CFG}")

echo "[job_runner][head] Launching: ${MPI_CMD[*]}"
cd "${INPUT_DIR}"
set +e
"${MPI_CMD[@]}" 2>&1 | tee "${OUTPUT_DIR}/solver.log"
SOLVER_RC="${PIPESTATUS[0]}"
set -e

echo "[job_runner][head] Solver finished with exit_code=${SOLVER_RC}."
exit "${SOLVER_RC}"
