#!/bin/bash
# BMLB - start JupyterLab with the course environment.
# macOS: double-click this file in Finder (or type ./start_jupyter.command).
cd "$(dirname "$0")" || exit 1
bash Scripts/start_jupyter.sh "$@"
status=$?
if [ $status -ne 0 ]; then
  echo
  read -r -p "Something went wrong (see above). Press Enter to close this window..." _
fi
exit $status
