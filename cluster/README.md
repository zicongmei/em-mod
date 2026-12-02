# GCP Multi-VM GPU Cluster Tooling (`cluster/`)

Provisioning, image-building, and batch execution tooling for running `em-mod` (`time_domain/c_code`, `freq_domain/rwg/c_code`, and `freq_domain/hob/c_code`) across multi-VM GCP GPU clusters with **OpenMPI + NCCL + NVIDIA `cuSOLVERMp`**.

## Subdirectories

| Directory | Purpose |
| :--- | :--- |
| [`on_demand/`](on_demand/README.md) | Interactive Terraform + bash workflow for On-Demand / Spot multi-VM GPU clusters (SSH in, iterate, `terraform destroy` when finished). |
| [`image_build/`](image_build/) | Scripts to build and publish a pre-baked GCE VM image with CUDA, OpenMPI, NCCL, `cuSOLVERMp`, and multi-arch `em-mod` binaries pre-installed. |
| [`flex_start/`](flex_start/) | Unattended **DWS Flex-start** batch workflow using Google Cloud Batch + GCS (upload model to GCS, submit job, turn off workstation; VMs auto-delete on exit and results upload to GCS). |
