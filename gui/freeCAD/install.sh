#!/usr/bin/env bash
# Install (symlink) the EM-MOD FreeCAD Workbench into the user's FreeCAD Mod directory.
#
# Usage:
#   bash gui/freeCAD/install.sh             # Standard Linux FreeCAD (~/.local/share/FreeCAD/Mod)
#   bash gui/freeCAD/install.sh --flatpak   # Flatpak FreeCAD
#   bash gui/freeCAD/install.sh --uninstall # Remove symlink
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/EMMod"

TARGET_MOD_DIR="${HOME}/.local/share/FreeCAD/Mod"
UNINSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --flatpak)
      TARGET_MOD_DIR="${HOME}/.var/app/org.freecad.FreeCAD/data/FreeCAD/Mod"
      shift
      ;;
    --mod-dir)
      TARGET_MOD_DIR="$2"
      shift 2
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--flatpak] [--mod-dir <path>] [--uninstall]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

DEST="${TARGET_MOD_DIR}/EMMod"

if [[ "${UNINSTALL}" -eq 1 ]]; then
  if [[ -L "${DEST}" ]]; then
    rm "${DEST}"
    echo "Removed EM-MOD FreeCAD workbench symlink: ${DEST}"
  else
    echo "Nothing to remove at ${DEST}"
  fi
  exit 0
fi

mkdir -p "${TARGET_MOD_DIR}"
if [[ -e "${DEST}" && ! -L "${DEST}" ]]; then
  echo "Error: ${DEST} already exists and is not a symlink. Remove or rename it first." >&2
  exit 1
fi

ln -sfn "${SRC_DIR}" "${DEST}"
echo "Installed EM-MOD FreeCAD Workbench:"
echo "  ${DEST} -> ${SRC_DIR}"
echo "Restart FreeCAD and switch to the 'EM-MOD' workbench."
