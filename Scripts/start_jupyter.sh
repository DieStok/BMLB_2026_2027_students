#!/usr/bin/env bash
# BMLB 2026-2027 - start JupyterLab with the course environment (macOS / Linux)
#
# Usage (from the course folder):
#   bash Scripts/start_jupyter.sh
#
# Works without `uv` on this terminal's PATH (e.g. right after the bootstrap
# installed it) and finds the env the bootstrap actually created:
#   1. the uv env in .venv            (default bootstrap path)
#   2. the conda env 'bmlb2627'       (BMLB_ENV_PATH=conda path)
# It runs that env's own jupyter-lab directly, so it never re-syncs the env
# (an optional CUDA torch upgrade stays in place).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export KERAS_BACKEND=torch
export PYTORCH_ENABLE_MPS_FALLBACK=1   # CPU fallback for ops MPS lacks (macOS)
ENV_NAME=bmlb2627

# Which env did the bootstrap create? (written by setup_student_env.py)
MARKER=""
[ -f .bmlb_env ] && MARKER="$(head -n1 .bmlb_env)"

if [ -n "${CONDA_DEFAULT_ENV:-}" ] || [ -n "${VIRTUAL_ENV:-}" ]; then
  echo "note: another environment is active (${CONDA_DEFAULT_ENV:-${VIRTUAL_ENV:-}}) - that's fine,"
  echo "      this launcher uses the course environment directly."
fi

start_in() {  # $1 = env dir, rest = extra jupyter-lab args
  local dir="$1"; shift
  echo "Starting JupyterLab with the course environment in: $dir"
  echo "(pick the 'Python 3.11 ($ENV_NAME)' kernel; stop with Ctrl-C)"
  export PATH="$dir/bin:$PATH"
  exec "$dir/bin/jupyter-lab" "$@"
}

find_conda_env() {
  local exe=""
  for c in conda micromamba mamba; do
    if command -v "$c" >/dev/null 2>&1; then exe="$(command -v "$c")"; break; fi
  done
  if [ -z "$exe" ]; then
    for base in "$HOME/miniforge3" "$HOME/mambaforge" "$HOME/miniconda3" "$HOME/anaconda3" \
                "$HOME/opt/anaconda3" "$HOME/opt/miniconda3" /opt/anaconda3 /opt/miniconda3 \
                /opt/homebrew/Caskroom/miniforge/base /usr/local/Caskroom/miniforge/base; do
      if [ -x "$base/bin/conda" ]; then exe="$base/bin/conda"; break; fi
    done
  fi
  [ -z "$exe" ] && return 1
  "$exe" env list 2>/dev/null | awk -v n="$ENV_NAME" '$1==n {print $NF; exit}'
}

# conda install (marker or BMLB_ENV_PATH=conda): prefer the conda env
if [ "${MARKER#conda:}" != "$MARKER" ] || [ "${BMLB_ENV_PATH:-}" = "conda" ]; then
  ENV_DIR="${MARKER#conda:}"
  [ "$ENV_DIR" = "$MARKER" ] && ENV_DIR=""
  if [ -z "$ENV_DIR" ] || [ ! -x "$ENV_DIR/bin/jupyter-lab" ]; then ENV_DIR="$(find_conda_env || true)"; fi
  if [ -n "$ENV_DIR" ] && [ -x "$ENV_DIR/bin/jupyter-lab" ]; then start_in "$ENV_DIR" "$@"; fi
fi
if [ -x .venv/bin/jupyter-lab ]; then
  start_in "$REPO_ROOT/.venv" "$@"
fi
ENV_DIR="$(find_conda_env || true)"
if [ -n "$ENV_DIR" ] && [ -x "$ENV_DIR/bin/jupyter-lab" ]; then
  start_in "$ENV_DIR" "$@"
fi

echo "ERROR: no course environment found." >&2
echo "  - no .venv folder with JupyterLab in $REPO_ROOT" >&2
echo "  - no conda environment named '$ENV_NAME'" >&2
echo "Fix: run the setup first:   bash Scripts/bootstrap_env.sh" >&2
echo "If the setup failed, send its full output to the teacher." >&2
exit 1
