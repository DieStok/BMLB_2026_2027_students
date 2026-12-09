#!/usr/bin/env bash
# BMLB 2026-2027 environment bootstrap - macOS / Linux
#
# Guarantees: bash (present), Homebrew (macOS) / apt (Linux), uv - then runs
# the Python setup which owns git/graphviz install + env creation + kernel.
#
# Usage (from the repo root):
#   bash Scripts/bootstrap_env.sh [--ci]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# PATH of the terminal that launched us - used at the end to tell whether `uv`
# will work there (the uv installer only updates PATH for NEW terminals).
ORIG_PATH="$PATH"

echo "=== BMLB 2026-2027 environment bootstrap ($(uname -s)) ==="
cd "$REPO_ROOT"

# Re-run after an earlier conda install: stay on conda (the setup records the
# env it made in .bmlb_env). An explicit BMLB_ENV_PATH always wins.
if [ -z "${BMLB_ENV_PATH:-}" ] && [ -f .bmlb_env ] && head -n1 .bmlb_env | grep -q '^conda:'; then
  export BMLB_ENV_PATH=conda
  echo "Earlier install used conda - updating that conda environment (set BMLB_ENV_PATH=uv to switch)."
fi

OS="$(uname -s)"
case "$OS" in
  Darwin)
    # ---- Homebrew (macOS) ----
    if ! command -v brew >/dev/null 2>&1; then
      echo "[1/2] Installing Homebrew (official installer, pinned commit)..."
      # KTD8: pinned commit + SHA-256 verified before execution.
      BREW_INSTALL_URL="https://raw.githubusercontent.com/Homebrew/install/24173182915f24bdd52a22fd073e421953b2a252/install.sh"
      BREW_INSTALL_SHA="12479a24be3f5307eecac7cde670fad7118640f031229e964f544b1367b52a41"
      BREW_TMP="$(mktemp)"
      curl -fsSL -o "$BREW_TMP" "$BREW_INSTALL_URL"
      echo "$BREW_INSTALL_SHA  $BREW_TMP" | shasum -a 256 -c - || {
        echo "ERROR: Homebrew installer SHA-256 mismatch; refusing to run." >&2
        rm -f "$BREW_TMP"
        exit 1
      }
      # R3/KTD2: NONINTERACTIVE=1 - no "Press RETURN/ENTER" prompt.
      NONINTERACTIVE=1 /bin/bash "$BREW_TMP"
      rm -f "$BREW_TMP"
      # Refresh PATH for the current shell (KTD13).
      if [ -x /opt/homebrew/bin/brew ]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
      elif [ -x /usr/local/bin/brew ]; then
        eval "$(/usr/local/bin/brew shellenv)"
      fi
    fi
    ;;
  Linux)
    if ! command -v apt-get >/dev/null 2>&1; then
      echo "WARNING: apt-get not found (non-Debian distro?). System deps will be handled by the Python setup where possible." >&2
    fi
    ;;
  *)
    echo "ERROR: unsupported OS '$OS' - this launcher is for macOS/Linux." >&2
    echo "On Windows use:  powershell -ExecutionPolicy Bypass -File Scripts/bootstrap_env.ps1" >&2
    exit 1
    ;;
esac

# ---- uv (preferred env manager) ----
# On the conda path (BMLB_ENV_PATH=conda) skip uv entirely - the Python setup
# uses the conda env.
if [ "${BMLB_ENV_PATH:-}" != "conda" ]; then
if ! command -v uv >/dev/null 2>&1; then
  echo "[2/2] Installing uv v0.12.1 (pinned, checksum-verified)..."
  # KTD8: pinned version + SHA-256 verified before execution.
  UV_INSTALL_URL="https://github.com/astral-sh/uv/releases/download/0.12.1/uv-installer.sh"
  UV_INSTALL_SHA="d3f5412d38c99f9d024901843bf98206f0d2c6dbe64df40d0b740e2751ca62c1"
  UV_TMP="$(mktemp)"
  curl -fsSL -o "$UV_TMP" "$UV_INSTALL_URL"
  echo "$UV_INSTALL_SHA  $UV_TMP" | shasum -a 256 -c - || {
    echo "ERROR: uv installer SHA-256 mismatch; refusing to run." >&2
    rm -f "$UV_TMP"
    exit 1
  }
  sh "$UV_TMP"
  rm -f "$UV_TMP"
  # Refresh PATH for the current shell (uv installs to ~/.local/bin or ~/.cargo/bin).
  for cand in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
    if [ -d "$cand" ] && [[ ":$PATH:" != *":$cand:"* ]]; then
      export PATH="$cand:$PATH"
    fi
  done
fi
fi

# ---- create the course env + run the Python setup ----
echo "Creating the course environment and running the student setup..."
if [ "${BMLB_ENV_PATH:-}" = "conda" ]; then
  # conda path: no uv - the Python script handles conda env create/update.
  PY="$(command -v python || command -v python3 || true)"
  if [ -z "$PY" ]; then echo "ERROR: BMLB_ENV_PATH=conda but no python found (activate conda first: conda activate base)" >&2; exit 1; fi
  "$PY" Scripts/setup_student_env.py "$@"
else
  uv sync --group dev
  uv run python Scripts/setup_student_env.py "$@"
fi

echo ""
echo "=== Bootstrap complete. ==="
if [ "$OS" = "Darwin" ]; then
  echo "Start JupyterLab: double-click 'start_jupyter.command' in the course folder,"
  echo "or type:  ./start_jupyter.command"
else
  echo "Start JupyterLab (from this folder) with:"
  echo "    bash Scripts/start_jupyter.sh"
fi
echo "and pick the 'Python 3.11 (bmlb2627)' kernel."
# Was uv on the PATH this terminal started with? (Scan the dirs: bash 3.2's
# `command -v` answers from its hash table and ignores a temporary PATH.)
uv_on_orig_path() {
  local IFS=:
  for d in $ORIG_PATH; do [ -n "$d" ] && [ -x "$d/uv" ] && return 0; done
  return 1
}
if [ "${BMLB_ENV_PATH:-}" != "conda" ] && ! uv_on_orig_path; then
  echo ""
  echo "NOTE: uv was just installed (at $(command -v uv || echo '~/.local/bin/uv')), but THIS terminal"
  echo "      does not know it yet. Close this window and open a NEW terminal before typing"
  echo "      'uv ...' commands. (bash Scripts/start_jupyter.sh works in this window already.)"
fi
