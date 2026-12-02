variable "project_id" {
  description = "GCP project ID where the MPI + NCCL GPU cluster will be provisioned."
  type        = string
}

variable "region" {
  description = "GCP region for the cluster."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "GCP zone with available GPUs (e.g. us-central1-a)."
  type        = string
  default     = "us-central1-a"
}

variable "cluster_name" {
  description = "Name prefix for cluster VMs and firewall rule."
  type        = string
  default     = "em-mod-mpi"
}

variable "node_count" {
  description = "Number of GPU VMs in the MPI + NCCL cluster."
  type        = number
  default     = 2

  validation {
    condition     = var.node_count >= 1
    error_message = "node_count must be at least 1."
  }
}

variable "machine_type" {
  description = "GCE machine type per VM (e.g. n1-standard-8 for T4, g2-standard-8 for L4, a2-highgpu-1g for A100)."
  type        = string
  default     = "n1-standard-8"
}

variable "gpu_type" {
  description = "GCE accelerator type attached to each VM (set gpu_count = 0 for machine families with built-in GPUs such as g2/a2/a3)."
  type        = string
  default     = "nvidia-tesla-t4"
}

variable "gpu_count" {
  description = "Number of GPUs attached via guest_accelerator per VM (use 0 for g2/a2/a3 machine types that include GPUs)."
  type        = number
  default     = 1

  validation {
    condition     = var.gpu_count >= 0
    error_message = "gpu_count must be >= 0."
  }
}

variable "boot_disk_size_gb" {
  description = "Boot disk size in GiB for each VM."
  type        = number
  default     = 100
}

variable "boot_disk_type" {
  description = "Boot disk type (pd-balanced, pd-ssd, or pd-standard)."
  type        = string
  default     = "pd-balanced"
}

variable "image_project" {
  description = "GCP project hosting the GPU Deep Learning VM image."
  type        = string
  default     = "deeplearning-platform-release"
}

variable "image_family" {
  description = "Image family with CUDA 12.x and NVIDIA driver preinstalled."
  type        = string
  default     = "common-cu129-ubuntu-2404-nvidia-580"
}

variable "network" {
  description = "VPC network name."
  type        = string
  default     = "default"
}

variable "subnetwork" {
  description = "Optional VPC subnetwork name (leave null for default auto-mode VPC)."
  type        = string
  default     = null
}

variable "assign_public_ip" {
  description = "Whether to attach an ephemeral external IP to each VM (needed for direct SSH and PyPI/apt access unless Cloud NAT is configured)."
  type        = bool
  default     = true
}

variable "enable_spot" {
  description = "Use Spot VMs to reduce cost (suitable for short/checkpointed runs; VMs may be preempted)."
  type        = bool
  default     = false
}

variable "network_tag" {
  description = "Network tag applied to cluster VMs and used by the intra-cluster MPI/NCCL firewall rule."
  type        = string
  default     = "em-mod-mpi"
}

variable "create_firewall_rule" {
  description = "Create a VPC firewall rule allowing TCP/UDP/ICMP traffic between VMs carrying network_tag."
  type        = bool
  default     = true
}

variable "install_deps_on_boot" {
  description = "Run cluster/on_demand/scripts/startup.sh on VM boot to install OpenMPI, NCCL, and cuSOLVERMp."
  type        = bool
  default     = true
}
