# Multi-VM On-Demand / Spot GPU Cluster (`cluster/on_demand/`)

Terraform configuration and helper scripts to provision an interactive multi-VM **GCP GPU cluster** configured for **OpenMPI + NCCL + NVIDIA `cuSOLVERMp`** to run [`time_domain/c_code/`](../../time_domain/c_code/), [`freq_domain/rwg/c_code/`](../../freq_domain/rwg/c_code/), and [`freq_domain/hob/c_code/`](../../freq_domain/hob/c_code/) across multiple VMs.

## Contents

```
cluster/on_demand/
├── terraform/
│   ├── versions.tf               # Terraform >= 1.5 and hashicorp/google ~> 5.0
│   ├── variables.tf              # Parameterized project, zone, node count, GPU type, Spot toggle
│   ├── main.tf                   # gVNIC GPU VMs + intra-cluster MPI/NCCL firewall rule
│   ├── outputs.tf                # VM names, internal/external IPs, OpenMPI hostfile entries
│   └── terraform.tfvars.example  # Sample variables template (copy to terraform.tfvars)
└── scripts/
    ├── startup.sh                # Boot-time install of OpenMPI, NCCL, and cuSOLVERMp wheels
    ├── setup_mpi_cluster.sh      # Passwordless MPI SSH, ~/hosts.txt, repo sync, and CUDA+MPI build
    └── run_mpi.sh                # Wrapper invoking mpirun with gVNIC/NCCL environment flags
```

## Prerequisites

- [Terraform](https://developer.hashicorp.com/terraform/install) >= 1.5
- [Google Cloud CLI (`gcloud`)](https://cloud.google.com/sdk/docs/install) authenticated (`gcloud auth login` and `gcloud auth application-default login`)
- GPU quota in the target GCP project and zone (e.g., `NVIDIA_T4_GPUS`, `NVIDIA_L4_GPUS`, or `NVIDIA_A100_GPUS`)

## Quick Start

### 1. Provision GPU VMs with Terraform

```bash
cd cluster/on_demand/terraform
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars and set project_id, zone, node_count, machine_type / gpu_type
terraform init
terraform plan
terraform apply
```

> **Note:** `terraform.tfvars`, `*.tfstate*`, and `.terraform/` are ignored by `.gitignore` so local project IDs and state files are never committed.

On first boot, each VM automatically runs `cluster/on_demand/scripts/startup.sh` to install `build-essential`, OpenMPI, and NVIDIA's `nvidia-cusolvermp-cu12` + `nvidia-nccl-cu12` libraries in `/opt/em-mod-mpvenv`, and writes `/etc/profile.d/em-mod-mpi.sh`.

### 2. Configure Passwordless MPI SSH and Build Solvers

Run from the repository root (replacing `YOUR_GCP_PROJECT_ID` with your project):

```bash
bash cluster/on_demand/scripts/setup_mpi_cluster.sh \
  --project YOUR_GCP_PROJECT_ID \
  --zone us-central1-a \
  --prefix em-mod-mpi \
  --count 2 \
  --arch sm_75
```

Adjust `--arch` for your GPU architecture (`sm_75` for T4, `sm_80` for A100, `sm_89` for L4, `sm_90` for H100/H200). Code is always fetched via `git clone` / `git pull` from the remote repository.

### 3. Verify and Run Distributed Jobs

SSH into the head node (`<cluster_name>-0`) and launch via `cluster/on_demand/scripts/run_mpi.sh`:

```bash
# Verify multi-VM time-domain MPI + NCCL + cuSOLVERMp
cd ~/em-mod/time_domain
bash ../cluster/on_demand/scripts/run_mpi.sh -np 2 ./c_code/build/test_mpi

# Run 30 MHz Airbus A380 time-domain solve across 2 VMs
bash ../cluster/on_demand/scripts/run_mpi.sh -np 2 ./c_code/build/em_mod examples/airbus_a380/planewave.cfg

# Verify multi-VM frequency-domain RWG MPI + NCCL + cuSOLVERMp
cd ~/em-mod/freq_domain/rwg
bash ../../cluster/on_demand/scripts/run_mpi.sh -np 2 ./c_code/build/test_fd_mpi

# Run 30 MHz Airbus A380 RWG frequency sweep across 2 VMs
bash ../../cluster/on_demand/scripts/run_mpi.sh -np 2 ./c_code/build/em_fd examples/airbus_a380/planewave_sweep.cfg

# Verify multi-VM frequency-domain Sarkar HOB MPI + NCCL + cuSOLVERMp
cd ~/em-mod/freq_domain/hob
bash ../../cluster/on_demand/scripts/run_mpi.sh -np 2 ./c_code/build/test_hob_mpi

# Run Airbus A380 HOB frequency sweep across 2 VMs
bash ../../cluster/on_demand/scripts/run_mpi.sh -np 2 ./c_code/build/em_hob examples/airbus_a380/planewave_sweep.cfg
```

### 4. Tear Down the Cluster

Always destroy the GPU VMs and firewall rule after downloading your output CSVs to avoid ongoing charges:

```bash
cd cluster/on_demand/terraform
terraform destroy
```
