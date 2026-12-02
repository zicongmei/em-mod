# GCP Multi-VM GPU Cluster Tooling (`cluster/`)

Provisioning, image-building, and batch execution tooling for running `em-mod` (`time_domain/c_code`, `freq_domain/rwg/c_code`, and `freq_domain/hob/c_code`) across multi-VM GCP GPU clusters with **OpenMPI + NCCL + NVIDIA `cuSOLVERMp`**.

## Subdirectories

| Directory | Purpose |
| :--- | :--- |
| [`on_demand/`](on_demand/README.md) | Interactive Terraform + bash workflow for On-Demand / Spot multi-VM GPU clusters (SSH in, iterate, `terraform destroy` when finished). |
| [`image_build/`](image_build/README.md) | Scripts to build and publish a pre-baked GCE VM image with CUDA, OpenMPI, NCCL, `cuSOLVERMp`, and multi-arch `em-mod` binaries pre-installed. |
| [`flex_start/`](flex_start/README.md) | Unattended **DWS Flex-start** batch workflow using Google Cloud Batch + GCS (upload model to GCS, submit job, turn off workstation; VMs auto-delete on exit and results upload to GCS). |

## Personal Configuration (`cluster/personal_env`)

To avoid typing `--project`, `--bucket`, `--region`, and `--zone` on every command, copy the template and fill in your GCP settings:

```bash
cp cluster/personal_env.example cluster/personal_env
# Edit cluster/personal_env with your GCP_PROJECT_ID, GCS_BUCKET, etc.
```

- `cluster/personal_env` is ignored by [`cluster/.gitignore`](.gitignore) so project IDs and bucket names are never committed.
- All workstation scripts under `cluster/image_build/`, `cluster/flex_start/`, and `cluster/on_demand/scripts/` load `cluster/personal_env` automatically (via [`load_personal_env.sh`](load_personal_env.sh)).
- Any explicit CLI flag (e.g., `--project`, `--bucket`, `--zone`, `--env-file <path>`) overrides values from `personal_env`.
