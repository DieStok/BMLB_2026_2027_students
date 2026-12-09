#!/usr/bin/env bash
# BMLB 2026-2027 - get the latest course materials, keeping your own work (macOS / Linux)
#
# Usage (from the course folder):
#   bash Scripts/update_materials.sh            # update
#   bash Scripts/update_materials.sh --dry-run  # only show what would happen
#
# Files you changed that the teacher also changed are saved as
# <name>_mine_<date>.<ext>; see Scripts/update_materials.py for details.
#
# Everything is inside main() and ends in `exec`, so bash has read the whole
# file before the update can replace it.
main() {
  local script_dir repo_root py="" marker env_dir
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  repo_root="$(cd "$script_dir/.." && pwd)"

  # 1. the course env (uv .venv, or the conda env recorded by the setup)
  if [ -x "$repo_root/.venv/bin/python" ]; then
    py="$repo_root/.venv/bin/python"
  elif [ -f "$repo_root/.bmlb_env" ]; then
    marker="$(head -n1 "$repo_root/.bmlb_env")"
    env_dir="${marker#conda:}"
    if [ "$env_dir" != "$marker" ] && [ -x "$env_dir/bin/python" ]; then py="$env_dir/bin/python"; fi
  fi
  # 2. any Python 3 on this machine (the script only needs the standard library)
  if [ -z "$py" ]; then
    for c in python3 python; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>/dev/null; then
        py="$(command -v "$c")"; break
      fi
    done
  fi
  if [ -z "$py" ]; then
    echo "ERROR: no Python 3 found. Run the setup first:  bash Scripts/bootstrap_env.sh" >&2
    exit 1
  fi
  exec "$py" "$script_dir/update_materials.py" "$@"
}
main "$@"
exit $?
