# Unattended DWS Flex-Start Batch Workflow (`cluster/flex_start/`)

Pure `bash` + `gcloud` scripts (no Terraform) to run unattended multi-node GPU simulations using **Google Cloud Batch + Dynamic Workload Scheduler (DWS) Flex-start + GCS**.

## How It Works
1. **Submit and shut down your workstation:** `submit_job.sh` uploads your `.cfg`, mesh file(s), and `job_runner.sh` to GCS, submits a Cloud Batch job, and exits in a few seconds.
2. **All-at-once DWS Flex-start queueing (`$0` while waiting):** Cloud Batch queues until all requested nodes are available simultaneously, then provisions them together with non-preemptible Flex-start pricing (billed per second, 1-minute minimum).
3. **Pure C solver + bash GCS staging:** `job_runner.sh` runs on every VM to stripe attached Local NVMe SSDs into RAID-0 (`/mnt/disks/nvme_raid0`), download inputs from GCS, launch `mpirun` on the pure C/CUDA/MPI binary (`em_hob`, `em_fd`, or `em_mod`), and upload outputs + `solver.log` + `job_status.json` back to GCS (even if the solver fails). The C code never accesses GCS directly.
4. **Automatic VM deletion:** As soon as the job finishes, fails, or reaches `--max-duration`, Cloud Batch deletes all VMs automatically.

## Scripts

| File | Purpose |
| :--- | :--- |
| `setup_infra.sh` | One-time idempotent setup: enables APIs, creates GCS bucket, least-privilege Service Account, and internal MPI/NCCL firewall rule. |
| `submit_job.sh` | Uploads `.cfg` + mesh to GCS and submits a DWS Flex-start Cloud Batch job. |
| `job_runner.sh` | Executed inside Cloud Batch VMs (NVMe RAID-0, GCS download, `mpirun`, GCS upload via `EXIT` trap). |
| `fetch_results.sh` | Checks job status, streams Cloud Logging, cancels jobs, and downloads GCS outputs. |

## Quick Start

> Tip: Copy `cluster/personal_env.example` to `cluster/personal_env` (git-ignored) and set `GCP_PROJECT_ID` and `GCS_BUCKET`. Once set, you can omit `--project`, `--bucket`, and `--region` from every command below (any CLI flag still overrides `personal_env`).

### 1. One-Time Infrastructure Setup

```bash
# With cluster/personal_env configured:
bash cluster/flex_start/setup_infra.sh

# Or with explicit flags:
bash cluster/flex_start/setup_infra.sh \
  --project YOUR_GCP_PROJECT_ID \
  --bucket YOUR_GCS_BUCKET \
  --region us-central1
```

### 2. Build the Pre-Baked GCE GPU Image (Recommended)

See [`../image_build/README.md`](../image_build/README.md):

```bash
bash cluster/image_build/build_image.sh \
  --project YOUR_GCP_PROJECT_ID \
  --zone us-central1-a \
  --image-family em-mod-gpu
```

### 3. Dry-Run Test on Cheap 2x T4 VMs First

Validate the full GCS → NVMe → multi-node MPI/NCCL/cuSOLVERMp → GCS → auto-delete pipeline before launching a large A3 run:

```bash
bash cluster/flex_start/submit_job.sh \
  --project YOUR_GCP_PROJECT_ID \
  --bucket YOUR_GCS_BUCKET \
  --region us-central1 \
  --solver hob \
  --cfg freq_domain/hob/examples/airbus_a380/planewave_sweep.cfg \
  --nodes 2 \
  --machine-type n1-standard-8 \
  --gpu-type nvidia-tesla-t4 \
  --gpu-count 1 \
  --local-ssd-gb 375 \
  --provisioning FLEX_START \
  --max-duration 30m
```

### 4. Production 1M FP64 Out-of-Core HOB Run (H200 / H100)

```bash
# Recommended: 4x a3-ultragpu-8g (32x H200 141GB, 46.9 TiB Local NVMe RAID-0)
bash cluster/flex_start/submit_job.sh \
  --project YOUR_GCP_PROJECT_ID \
  --bucket YOUR_GCS_BUCKET \
  --region us-central1 \
  --solver hob \
  --cfg path/to/your_1m_ooc.cfg \
  --mesh path/to/your_1m_mesh.msh \
  --nodes 4 \
  --machine-type a3-ultragpu-8g \
  --ooc-max-mem-gib 105 \
  --provisioning FLEX_START \
  --max-duration 3h

# Alternative: 4x a3-highgpu-8g (32x H100 80GB, 23.4 TiB Local NVMe RAID-0)
# Replace --machine-type a3-highgpu-8g --ooc-max-mem-gib 55
```

> Note: `a3-ultragpu-8g` (12 TB) and `a3-highgpu-8g` (6 TB) include Local NVMe SSDs automatically — omit `--local-ssd-gb` and `job_runner.sh` will automatically RAID-0 stripe and mount them at `/mnt/disks/nvme_raid0`.

### 5. Check Status & Download Outputs Anytime Later

```bash
bash cluster/flex_start/fetch_results.sh \
  --project YOUR_GCP_PROJECT_ID \
  --region us-central1 \
  --bucket YOUR_GCS_BUCKET \
  --job-name <JOB_NAME_FROM_SUBMIT> \
  --logs
```
