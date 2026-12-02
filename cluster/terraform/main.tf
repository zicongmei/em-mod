data "google_compute_image" "gpu_vm" {
  project = var.image_project
  family  = var.image_family
}

resource "google_compute_firewall" "mpi_internal" {
  count   = var.create_firewall_rule ? 1 : 0
  name    = "${var.cluster_name}-internal"
  network = var.network

  description = "Allow intra-cluster MPI and NCCL traffic between em-mod GPU VMs."

  allow {
    protocol = "tcp"
  }

  allow {
    protocol = "udp"
  }

  allow {
    protocol = "icmp"
  }

  source_tags = [var.network_tag]
  target_tags = [var.network_tag]
}

resource "google_compute_instance" "nodes" {
  count        = var.node_count
  name         = "${var.cluster_name}-${count.index}"
  machine_type = var.machine_type
  zone         = var.zone
  tags         = [var.network_tag]

  boot_disk {
    auto_delete = true
    initialize_params {
      image = data.google_compute_image.gpu_vm.self_link
      size  = var.boot_disk_size_gb
      type  = var.boot_disk_type
    }
  }

  dynamic "guest_accelerator" {
    for_each = var.gpu_count > 0 ? [1] : []
    content {
      type  = var.gpu_type
      count = var.gpu_count
    }
  }

  scheduling {
    on_host_maintenance         = "TERMINATE"
    automatic_restart           = var.enable_spot ? false : true
    preemptible                 = var.enable_spot
    provisioning_model          = var.enable_spot ? "SPOT" : "STANDARD"
    instance_termination_action = var.enable_spot ? "STOP" : null
  }

  network_interface {
    network    = var.network
    subnetwork = var.subnetwork
    nic_type   = "GVNIC"

    dynamic "access_config" {
      for_each = var.assign_public_ip ? [1] : []
      content {}
    }
  }

  metadata = {
    install-nvidia-driver = "True"
    enable-oslogin        = "FALSE"
  }

  metadata_startup_script = var.install_deps_on_boot ? file("${path.module}/../scripts/startup.sh") : null

  labels = {
    app     = "em-mod"
    cluster = var.cluster_name
    role    = count.index == 0 ? "head" : "worker"
  }
}
