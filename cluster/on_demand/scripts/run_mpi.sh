#!/usr/bin/env bash
# Launch an OpenMPI + NCCL + cuSOLVERMp job on the head node (rank 0).
#
# Usage (on the head VM):
#   bash cluster/on_demand/scripts/run_mpi.sh [-np N] [--ppr K] [--hostfile PATH] [--iface NIC] -- <binary> [args...]
# Example:
#   cd ~/em-mod/time_domain
#   bash ../cluster/on_demand/scripts/run_mpi.sh -np 2 ./c_code/build/em_mod examples/airbus_a380/planewave.cfg
set -euo pipefail

if [[ -f /etc/profile.d/em-mod-mpi.sh ]]; then
  # shellcheck disable=SC1091
  source /etc/profile.d/em-mod-mpi.sh
fi

HOSTFILE="${HOME}/hosts.txt"
NP=""
PPR=1
IFACE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -np|--np)        NP="$2"; shift 2 ;;
    --ppr)           PPR="$2"; shift 2 ;;
    --hostfile)      HOSTFILE="$2"; shift 2 ;;
    --iface)         IFACE="$2"; shift 2 ;;
    --)              shift; break ;;
    -h|--help)
      echo "Usage: $0 [-np N] [--ppr K] [--hostfile ~/hosts.txt] [--iface NIC] [--] <binary> [args...]"
      exit 0
      ;;
    *) break ;;
  esac
done

if [[ $# -lt 1 ]]; then
  echo "Error: missing binary/command to execute." >&2
  exit 1
fi

if [[ ! -f "${HOSTFILE}" ]]; then
  echo "Error: hostfile '${HOSTFILE}' not found. Run setup_mpi_cluster.sh first." >&2
  exit 1
fi

if [[ -z "${NP}" ]]; then
  NP="$(awk 'NF > 0 && $1 !~ /^#/ { n++ } END { print n + 0 }' "${HOSTFILE}")"
  NP=$((NP * PPR))
fi

if [[ -z "${IFACE}" ]]; then
  # Auto-detect default-route network interface (typically ens5 on GCE gVNIC VMs)
  IFACE="$(ip -o -4 route show to default | awk '{print $5; exit}')"
fi

echo "[run_mpi] np=${NP} ppr=${PPR} iface=${IFACE} hostfile=${HOSTFILE}"
exec mpirun \
  --hostfile "${HOSTFILE}" \
  -np "${NP}" \
  --map-by "ppr:${PPR}:node" \
  --mca btl_tcp_if_include "${IFACE}" \
  --mca oob_tcp_if_include "${IFACE}" \
  -x LD_LIBRARY_PATH \
  -x NCCL_IB_DISABLE=1 \
  -x "NCCL_SOCKET_IFNAME=${IFACE}" \
  "$@"
