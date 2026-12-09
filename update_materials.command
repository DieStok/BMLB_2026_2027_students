#!/bin/bash
# BMLB - get the latest course materials, keeping your own work.
# macOS: double-click this file in Finder (or type ./update_materials.command).
cd "$(dirname "$0")" || exit 1
bash Scripts/update_materials.sh "$@"
status=$?
echo
read -r -p "Done. Press Enter to close this window..." _
exit $status
