#!/usr/bin/env bash
# Shared loader for cluster/personal_env.
# Source this near the top of any workstation script under cluster/ BEFORE
# applying default values and parsing CLI arguments (so CLI flags always win):
#
#   source "${CLUSTER_DIR}/load_personal_env.sh" "$@"

_em_cluster_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_em_env_file="${CLUSTER_PERSONAL_ENV:-${_em_cluster_dir}/personal_env}"
_em_env_explicit=0

# Pre-scan CLI args for --env-file <path> or --env-file=<path>
_em_prev=""
for _em_arg in "$@"; do
  if [[ "${_em_prev}" == "--env-file" ]]; then
    _em_env_file="${_em_arg}"
    _em_env_explicit=1
    break
  elif [[ "${_em_arg}" == --env-file=* ]]; then
    _em_env_file="${_em_arg#--env-file=}"
    _em_env_explicit=1
    break
  fi
  _em_prev="${_em_arg}"
done
unset _em_prev _em_arg

if [[ -f "${_em_env_file}" ]]; then
  # shellcheck disable=SC1090
  source "${_em_env_file}"
elif (( _em_env_explicit == 1 )); then
  echo "Error: specified --env-file '${_em_env_file}' not found." >&2
  exit 1
fi
unset _em_cluster_dir _em_env_file _em_env_explicit
