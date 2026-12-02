output "cluster_name" {
  description = "Cluster name prefix."
  value       = var.cluster_name
}

output "zone" {
  description = "GCP zone of the cluster VMs."
  value       = var.zone
}

output "instance_names" {
  description = "Names of all provisioned cluster VMs."
  value       = [for n in google_compute_instance.nodes : n.name]
}

output "internal_ips" {
  description = "Internal VPC IPv4 addresses of all cluster VMs (ordered by rank)."
  value       = [for n in google_compute_instance.nodes : n.network_interface[0].network_ip]
}

output "external_ips" {
  description = "External IPv4 addresses of cluster VMs (empty strings if assign_public_ip = false)."
  value = [
    for n in google_compute_instance.nodes :
    length(n.network_interface[0].access_config) > 0 ? n.network_interface[0].access_config[0].nat_ip : ""
  ]
}

output "hostfile_entries" {
  description = "OpenMPI hostfile lines (one per node)."
  value = [
    for n in google_compute_instance.nodes :
    "${n.network_interface[0].network_ip} slots=${var.gpu_count > 0 ? var.gpu_count : 1}"
  ]
}

output "next_steps" {
  description = "Command to configure SSH, verify cuSOLVERMp/NCCL, and build em-mod on the cluster."
  value       = "bash cluster/on_demand/scripts/setup_mpi_cluster.sh --project ${var.project_id} --zone ${var.zone} --prefix ${var.cluster_name} --count ${var.node_count}"
}
