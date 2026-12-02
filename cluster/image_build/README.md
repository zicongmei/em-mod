# Pre-Baked GCE GPU VM Image Builder (`cluster/image_build/`)

Scripts to build and publish a custom **GCP Compute Engine VM image** pre-loaded with:
- CUDA 12.9 + NVIDIA driver 580 (from `deeplearning-platform-release/common-cu129-ubuntu-2404-nvidia-580`)
- OpenMPI, LAPACK/BLAS, `mdadm` (Local NVMe RAID-0), `jq`
- NVIDIA `cuSOLVERMp` + `NCCL` (`/opt/em-mod-mpvenv`, registered globally via `/etc/ld.so.conf.d/em-mod-mpi.conf` and `/etc/profile.d/em-mod-mpi.sh`)
- Portable multi-arch (`sm_75`, `sm_80`, `sm_89`, `sm_90` + `compute_90` PTX) MPI + CUDA binaries installed in `/opt/em-mod/bin/` and `/usr/local/bin/`:
  - FP64: `em_hob`, `em_fd`, `em_mod` (plus `test_hob_mpi`, `test_fd_mpi`, `test_mpi`)
  - FP32: `em_hob_fp32`, `em_fd_fp32`, `em_mod_fp32`

Using a pre-baked GCE image lets Flex-start H100/H200 nodes boot ready to run in **~90 seconds** instead of spending 6–8 minutes installing packages and compiling.

## Why a Cheap CPU VM Builds the GPU Image
Compiling CUDA (`nvcc`) and installing Python wheels does not require an attached GPU. `build_image.sh` defaults to a temporary **`n2-standard-8`** CPU VM (~$0.05 per build), pulls source code strictly via `git clone`, compiles all solvers with `USE_NATIVE=0` and multi-arch `-gencode` flags, snapshots the boot disk into a GCE image in your project, and automatically deletes the temporary VM on exit.

## Quick Start

> Make sure your solver changes are pushed to your Git remote first — the builder VM clones directly from Git (never `scp`).
>
> Tip: If you configure `cluster/personal_env` (copied from `cluster/personal_env.example`), you can omit `--project`, `--zone`, and `--image-family` and simply run `bash cluster/image_build/build_image.sh`.

```bash
bash cluster/image_build/build_image.sh \
  --project YOUR_GCP_PROJECT_ID \
  --zone us-central1-a \
  --image-family em-mod-gpu
```

### Optional: Also Export the Image Archive to GCS

```bash
bash cluster/image_build/build_image.sh \
  --project YOUR_GCP_PROJECT_ID \
  --zone us-central1-a \
  --image-family em-mod-gpu \
  --export-gcs gs://YOUR_GCS_BUCKET/images/em-mod-gpu.tar.gz
```

### Target Only Specific GPU Architectures (Faster Compile)

```bash
# H100 / H200 only (sm_90) + FP64 only
bash cluster/image_build/build_image.sh \
  --project YOUR_GCP_PROJECT_ID \
  --cuda-arches 90 \
  --precision double
```

| SM Arch | GCP GPUs |
| :--- | :--- |
| `75` | NVIDIA T4 (`n1-standard-*`) |
| `80` | NVIDIA A100 (`a2-*`) |
| `89` | NVIDIA L4 (`g2-standard-*`) |
| `90` | NVIDIA H100 (`a3-highgpu-*`), H200 (`a3-ultragpu-*`) |

### Verify Published Images

```bash
gcloud compute images list \
  --project YOUR_GCP_PROJECT_ID \
  --filter="family=em-mod-gpu"
```
