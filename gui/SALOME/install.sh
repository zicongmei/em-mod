#!/usr/bin/env bash
# Install (symlink) the EM-MOD SALOME Plugin into ~/.config/salome/Plugins.
#
# Usage:
#   bash gui/SALOME/install.sh                  # Install symlinks into ~/.config/salome/Plugins
#   bash gui/SALOME/install.sh --plugins-dir P  # Custom SALOME plugins directory
#   bash gui/SALOME/install.sh --uninstall      # Remove symlinks
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGINS_DIR="${HOME}/.config/salome/Plugins"
UNINSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --plugins-dir)
      PLUGINS_DIR="$2"
      shift 2
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--plugins-dir <path>] [--uninstall]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

PLUGIN_FILE_DEST="${PLUGINS_DIR}/emmod_salome_plugins.py"
PKG_DEST="${PLUGINS_DIR}/emmod_salome"

if [[ "${UNINSTALL}" -eq 1 ]]; then
  for p in "${PLUGIN_FILE_DEST}" "${PKG_DEST}"; do
    if [[ -L "${p}" ]]; then
      rm "${p}"
      echo "Removed symlink: ${p}"
    fi
  done
  exit 0
fi

mkdir -p "${PLUGINS_DIR}"

for target in "${PLUGIN_FILE_DEST}" "${PKG_DEST}"; do
  if [[ -e "${target}" && ! -L "${target}" ]]; then
    echo "Error: ${target} already exists and is not a symlink. Remove or rename it first." >&2
    exit 1
  fi
done

ln -sfn "${SCRIPT_DIR}/salome_plugins.py" "${PLUGIN_FILE_DEST}"
ln -sfn "${SCRIPT_DIR}/emmod_salome" "${PKG_DEST}"

echo "Installed EM-MOD SALOME Plugin:"
echo "  ${PLUGIN_FILE_DEST} -> ${SCRIPT_DIR}/salome_plugins.py"
echo "  ${PKG_DEST} -> ${SCRIPT_DIR}/emmod_salome"
echo ""
echo "Restart SALOME and open: Tools -> Plugins -> EM-MOD"
echo "(Alternatively, without installing, run: SALOME_PLUGINS_PATH=\"${SCRIPT_DIR}\" ./salome)"
