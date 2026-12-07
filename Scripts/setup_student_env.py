#!/usr/bin/env python3
"""One-time student environment setup for BMLB 2026-2027 (env name: bmlb2627).

Run once after cloning/downloading the repo:

    # macOS / Linux (uv path — recommended)
    bash Scripts/bootstrap_env.sh
    # Windows (PowerShell)
    powershell -ExecutionPolicy Bypass -File Scripts/bootstrap_env.ps1

...or directly (requires uv or conda already present):

    uv run python Scripts/setup_student_env.py [--ci]

What it does:
0. Preflight: prints the per-OS admin/elevation steps so the unavoidable
   sudo/UAC prompts read as expected behaviour, not failures.
1. ensure_toolchain(): detects and installs missing system deps — git,
   graphviz (`dot`), and the platform package manager (Homebrew on macOS,
   winget on Windows, apt on Linux).
2. ensure_env(): detects uv (preferred) or conda; installs uv when absent
   (or uses conda when already present / BMLB_ENV_PATH=conda); creates the
   course environment — `uv sync --group dev` (uv path) or
   `conda env create/update -f course_conda_environment.yaml` (conda path,
   idempotent: create when absent, update --prune when present).
3. Registers the bmlb2627 Jupyter kernel with KERAS_BACKEND=torch baked in
   (a bare `import keras` fails without it - no tensorflow is installed).
4. Installs nbdev git/Jupyter hooks (clean diffs, notebook merge driver).
5. GPU detection and device report:
   - Apple Silicon (darwin/arm64): MPS is already in the stock wheel -
     verifies it and reports "GPU (MPS) ready", nothing to install.
   - NVIDIA (linux/win32 + nvidia-smi present): offers to reinstall the CUDA
     build of torch/torchvision from download.pytorch.org (driver-matched
     wheel, default cu128, ~2.5 GB download - requires confirmation; skipped
     in --ci mode).
   - anything else: CPU-only, prints a note.
6. verify_stack(): ends with the device keras will use (cuda / mps / cpu),
   torch version, and graphviz availability.

Why: students must not silently train deep-learning models on CPU. The stock
PyPI torch wheel is CPU-only on Linux/Windows; only the CUDA-index wheels carry
GPU support. Keras 3 with KERAS_BACKEND=torch uses whatever device torch has.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys

ENV_NAME = "bmlb2627"
# Override env var forcing the conda path (set by CI conda cells).
ENV_PATH_VAR = "BMLB_ENV_PATH"

# Winget silent/agreement flags (non-interactive per R5).
WINGET_FLAGS = "--silent --accept-package-agreements --accept-source-agreements"


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}")
    return subprocess.run(cmd, check=check)


def which(name: str) -> str | None:
    return shutil.which(name)


def preflight(ci: bool) -> None:
    """Print the per-OS admin/elevation steps so prompts read as expected."""
    print("[0/6] Preflight — expected admin prompts:")
    sys_name = platform.system()
    if sys_name == "Darwin":
        print("      • Homebrew's installer runs `sudo chown` on /opt/homebrew")
        print("        (or /usr/local on Intel) — one password prompt expected.")
    elif sys_name == "Windows":
        print("      • winget installs may raise UAC elevation prompts — allow them.")
    elif sys_name == "Linux":
        print("      • apt-get runs under sudo — one password prompt expected.")
    print("      These prompts are expected behaviour, not failures.\n")


def ensure_package_manager() -> str:
    """Return the package-manager command name, installing Homebrew on macOS when missing."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        if which("brew"):
            return "brew"
        print("[1/6] Installing Homebrew (official installer, pinned commit)...")
        # KTD8: pinned commit + SHA-256 verified before execution.
        _fetch_and_run(
            "https://raw.githubusercontent.com/Homebrew/install/24173182915f24bdd52a22fd073e421953b2a252/install.sh",
            "12479a24be3f5307eecac7cde670fad7118640f031229e964f544b1367b52a41",
            env={"NONINTERACTIVE": "1"},
        )
        if not which("brew"):
            print("      WARNING: Homebrew install did not complete; continuing (kernel registration may still work).")
            return "brew-missing"
        return "brew"
    if sys_name == "Windows":
        if which("winget"):
            return "winget"
        print("      WARNING: winget not found; system deps will be reported missing.")
        return "winget-missing"
    if sys_name == "Linux":
        if which("apt-get"):
            return "apt"
        print("      WARNING: apt-get not found (non-Debian distro?); system deps will be reported missing.")
        return "apt-missing"
    return "unknown"


def _fetch_and_run(url: str, sha256: str, env: dict | None = None) -> None:
    """Download <url> to a temp file, verify SHA-256 (KTD8), then execute with bash."""
    import hashlib
    import tempfile

    print(f"      downloading {url.split('/')[-1]} ...")
    with tempfile.NamedTemporaryFile(suffix=".sh", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        run(["curl", "-fsSL", "-o", tmp_path, url], check=True)
        with open(tmp_path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        if digest != sha256:
            raise SystemExit(
                f"      SECURITY: SHA-256 mismatch for {url}\n"
                f"      expected {sha256}\n"
                f"      got      {digest}\n"
                f"      refusing to execute. Contact the teacher."
            )
        print("      SHA-256 verified. Executing...")
        subprocess.run(["bash", tmp_path], check=False, env={**os.environ, **(env or {})})
    finally:
        os.unlink(tmp_path)


def ensure_toolchain(pkg_mgr: str) -> None:
    """Install git and graphviz per platform if missing (KTD4: graphviz is warn-only)."""
    sys_name = platform.system()
    print("[2/6] Ensuring system toolchain (git, graphviz)...")

    git = which("git")
    dot = which("dot")

    if sys_name == "Darwin" and pkg_mgr == "brew":
        if not git:
            print("      installing git via Homebrew...")
            run(["brew", "install", "git"], check=False)
        if not dot:
            print("      installing graphviz via Homebrew...")
            run(["brew", "install", "graphviz"], check=False)
    elif sys_name == "Windows" and pkg_mgr == "winget":
        if not git:
            print("      installing Git via winget...")
            run(["winget", "install", "--id", "Git.Git", *WINGET_FLAGS.split()], check=False)
        if not dot:
            print("      installing Graphviz via winget...")
            run(["winget", "install", "--id", "Graphviz.Graphviz", *WINGET_FLAGS.split()], check=False)
    elif sys_name == "Linux" and pkg_mgr == "apt":
        if not git or not dot:
            print("      installing git + graphviz via apt...")
            run(["sudo", "apt-get", "update"], check=False)
            run(["sudo", "apt-get", "install", "-y", "git", "graphviz"], check=False)

    if not which("git"):
        print("      WARNING: git still not found after install attempt — daily `git pull` workflow will not work.")
    if not which("dot"):
        print("      NOTE: graphviz not available — keras.utils.plot_model (Day6) will warn; this is tolerated (KTD4).")


def ensure_env(ci: bool) -> str:
    """Detect/create the environment manager and the course env. Returns the python interpreter to use."""
    print("[3/6] Ensuring environment manager (uv preferred, conda fallback)...")
    conda = which("conda") or which("micromamba")   # micromamba is conda-compatible
    uv = which("uv")
    force_conda = os.environ.get(ENV_PATH_VAR, "") == "conda"

    use_conda = force_conda or (conda and not uv)

    if use_conda:
        if not conda:
            print("      BMLB_ENV_PATH=conda set but conda not found — falling back to uv.")
            use_conda = False
        else:
            print(f"      conda/micromamba found at {conda}; using the conda path.")
            _ensure_conda_env()
            return _conda_python()
    else:
        if not uv:
            print("      uv not found; installing v0.12.1 (pinned, checksum-verified)...")
            # KTD8: pinned uv version + SHA-256 verified before execution.
            _fetch_and_run(
                "https://github.com/astral-sh/uv/releases/download/0.12.1/uv-installer.sh",
                "d3f5412d38c99f9d024901843bf98206f0d2c6dbe64df40d0b740e2751ca62c1",
            )
            # Refresh PATH for the current shell (KTD13/F1): uv installs to ~/.local/bin or ~/.cargo/bin
            for cand in (os.path.expanduser("~/.local/bin"), os.path.expanduser("~/.cargo/bin")):
                if cand not in os.environ.get("PATH", "") and os.path.isdir(cand):
                    os.environ["PATH"] = cand + os.pathsep + os.environ.get("PATH", "")
            uv = which("uv")
            if not uv:
                print("      WARNING: uv install did not complete; trying `uv run` anyway.")
        _ensure_uv_env()
        return sys.executable


def _ensure_uv_env() -> None:
    """uv sync --group dev (creates .venv, installs course + dev deps)."""
    print("      creating the course environment with `uv sync --group dev`...")
    run(["uv", "sync", "--group", "dev"], check=False)


def _ensure_conda_env() -> None:
    """conda env create/update (idempotent: create when absent, update --prune when present)."""
    import json
    exe = which("conda") or which("micromamba")
    assert exe, "no conda/micromamba binary"
    try:
        out = subprocess.run([exe, "env", "list", "--json"], capture_output=True, text=True, timeout=60)
        envs = json.loads(out.stdout).get("envs", [])
        has_env = any(e.endswith(ENV_NAME) for e in envs)
    except Exception:
        has_env = False
    if has_env:
        print(f"      conda env '{ENV_NAME}' exists; updating with --prune...")
        run([exe, "env", "update", "-n", ENV_NAME, "-f", "course_conda_environment.yaml", "--prune"], check=False)
    else:
        print(f"      creating conda env '{ENV_NAME}'...")
        run([exe, "env", "create", "-f", "course_conda_environment.yaml"], check=False)


def _conda_python() -> str:
    """Path to the conda env's python interpreter, resolved from `conda env list --json`."""
    import json
    exe = which("conda") or which("micromamba")
    try:
        out = subprocess.run([exe, "env", "list", "--json"], capture_output=True, text=True, timeout=60)
        envs = json.loads(out.stdout).get("envs", [])
        env_path = next((e for e in envs if e.endswith(ENV_NAME)), None)
        if env_path:
            if platform.system() == "Windows":
                return os.path.join(env_path, "python.exe")
            return os.path.join(env_path, "bin", "python")
    except Exception:
        pass
    # Fallback: derive from the conda binary's own prefix
    prefix = os.path.dirname(os.path.dirname(exe)) if exe else ""
    if platform.system() == "Windows":
        return os.path.join(prefix, "envs", ENV_NAME, "python.exe")
    return os.path.join(prefix, "envs", ENV_NAME, "bin", "python")


def register_kernel(python: str | None = None) -> None:
    """Install the bmlb2627 kernel with KERAS_BACKEND=torch as a kernelspec env var."""
    interp = python or sys.executable
    print("[4/6] Registering Jupyter kernel 'bmlb2627' (KERAS_BACKEND=torch)...")
    run(
        [
            interp,
            "-m",
            "ipykernel",
            "install",
            "--user",
            "--name",
            ENV_NAME,
            "--display-name",
            f"Python 3.11 ({ENV_NAME})",
            "--env",
            "KERAS_BACKEND",
            "torch",
        ]
    )
    print("      done - select the 'Python 3.11 (bmlb2627)' kernel in JupyterLab.\n")


def install_nbdev_hooks() -> None:
    """nbdev-install-hooks: auto-clean notebooks on save + human-readable merge driver."""
    print("[5/6] Installing nbdev git/Jupyter hooks (clean diffs, notebook merge driver)...")
    if which("nbdev") is None:
        print("      nbdev not on PATH - skipping (hooks are optional; `uv sync --group dev` installs it).\n")
        return
    r = run(["nbdev", "install-hooks"], check=False)
    if r.returncode != 0:
        print("      hook installation reported a problem - see output above; continuing anyway.\n")
    else:
        print("      done.\n")


def detect_device() -> tuple[str, dict]:
    """Return (device, info) where device is 'cuda'|'mps'|'cpu'."""
    sys_name = platform.system()
    machine = platform.machine().lower()
    info: dict = {"system": sys_name, "machine": machine}

    if sys_name == "Darwin" and machine in ("arm64", "aarch64"):
        info["gpu_kind"] = "apple-silicon"
        return "mps", info

    has_nvidia = which("nvidia-smi") is not None
    if has_nvidia:
        info["gpu_kind"] = "nvidia"
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            info["driver"] = out.stdout.strip().splitlines()[0] if out.stdout.strip() else "?"
        except Exception:
            info["driver"] = "?"
        try:
            out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
            m = [l for l in out.stdout.splitlines() if "CUDA Version" in l]
            info["cuda_version"] = m[0].split(":")[-1].strip() if m else "?"
        except Exception:
            info["cuda_version"] = "?"
        return "cuda", info

    return "cpu", info


def choose_cuda_wheel(cuda_version: str) -> str:
    """Pick the highest PyTorch cuXXX wheel the driver supports."""
    try:
        major_minor = cuda_version.split(".")[0:2]
        major = int(major_minor[0])
        minor = int(major_minor[1]) if len(major_minor) > 1 else 0
    except (ValueError, IndexError):
        return "cu128"

    if major > 12 or (major == 12 and minor >= 8):
        return "cu128"
    if major == 12 and minor >= 6:
        return "cu126"
    if major == 12 and minor >= 4:
        return "cu124"
    if major == 12 and minor >= 1:
        return "cu121"
    if major == 11:
        return "cu118"
    return "cu128"


def offer_cuda_upgrade(info: dict, ci: bool) -> None:
    """Offer the CUDA-wheel reinstall (2.5 GB) with confirmation; skipped in --ci."""
    cuda_ver = info.get("cuda_version", "?")
    wheel = choose_cuda_wheel(cuda_ver)
    print(f"      detected NVIDIA GPU; driver CUDA version: {cuda_ver} -> wheel: {wheel}")

    try:
        import torch  # type: ignore

        if torch.version.cuda:
            ok = torch.cuda.is_available()
            print(f"      torch already has CUDA ({torch.version.cuda}); device available: {ok}")
            return
    except ImportError:
        pass

    if ci:
        print("      CUDA install skipped in CI mode")
        return

    answer = input(
        f"\n      Install the CUDA build of torch/torchvision (~2.5 GB download)?\n"
        f"      This replaces the CPU-only wheels so GPU training works.\n"
        f"      [y/N] "
    ).strip().lower()
    if answer not in ("y", "yes"):
        print("      skipped - training will run on CPU only. Re-run this script any time to upgrade.\n")
        return

    index = f"https://download.pytorch.org/whl/{wheel}"
    print(f"      installing from {index} ...")
    run([sys.executable, "-m", "pip", "install", "--index-url", index, "torch", "torchvision"])
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            print(f"      CUDA ready: {torch.cuda.get_device_name(0)}")
        else:
            print("      WARNING: torch installed but torch.cuda.is_available() is False -")
            print("      driver may be too old for this wheel; try `nvidia-smi` and a lower cuXXX.")
    except ImportError as e:  # pragma: no cover
        print(f"      WARNING: import torch failed after install: {e}")
    print()


def verify_stack() -> None:
    """Final device summary the student can paste to the teacher + graphviz availability."""
    # Keras 3 needs the backend env var set BEFORE import; the kernelspec sets
    # it for notebooks, so set it here too for the in-process check.
    os.environ.setdefault("KERAS_BACKEND", "torch")
    print("[6/6] Device report (what keras will use):")
    try:
        import torch  # type: ignore

        cuda = torch.cuda.is_available()
        mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        if cuda:
            print(f"      device: CUDA - {torch.cuda.get_device_name(0)}")
        elif mps:
            print("      device: MPS (Apple Silicon GPU)")
        else:
            print("      device: CPU")
        print(f"      torch {torch.__version__}, cuda build: {torch.version.cuda or 'none'}")
        try:
            import keras  # type: ignore

            print(f"      keras {keras.__version__}, backend: {keras.backend.backend()}")
        except ImportError:
            print("      keras not importable - check the env (KERAS_BACKEND=torch)")
    except ImportError:
        print("      torch not importable - did you run the bootstrap first?")
    try:
        import pydot  # type: ignore

        # pydot >= 4.0 renamed find_graphviz -> call_graphviz; check the binary directly
        graphviz_ok = shutil.which("dot") is not None
        print(f"      graphviz: {'available' if graphviz_ok else 'MISSING (Day6 plot_model will warn; tolerated)'}")
    except ImportError:
        print("      graphviz: pydot not importable (Day6 plot_model will warn; tolerated)")
    print()


def _report_in_env(python: str | None) -> None:
    """Run the device report inside the course env's interpreter.

    On the conda path this script runs under a launcher Python that does not
    have the course packages, so an in-process import would wrongly report
    torch as missing. Re-invoke the script with the env's python instead.
    """
    if python and os.path.exists(python) and os.path.realpath(python) != os.path.realpath(sys.executable):
        sys.stdout.flush()  # keep output order when piped (e.g. CI tee)
        env = {**os.environ, "KERAS_BACKEND": "torch"}
        subprocess.run([python, os.path.abspath(__file__), "--report-only"], check=False, env=env)
    else:
        verify_stack()


def main() -> None:
    ap = argparse.ArgumentParser(description="BMLB 2026-2027 student environment setup")
    ap.add_argument("--ci", "--yes", action="store_true", help="non-interactive mode: no prompts")
    ap.add_argument(
        "--report-only",
        action="store_true",
        help="only print the device report (used internally to run it inside the course env)",
    )
    args = ap.parse_args()
    ci = args.ci
    if args.report_only:
        verify_stack()
        return

    print(f"=== BMLB 2026-2027 student environment setup ({ENV_NAME}) ===\n")
    preflight(ci)
    pkg_mgr = ensure_package_manager()
    ensure_toolchain(pkg_mgr)
    python = ensure_env(ci)
    register_kernel(python)
    install_nbdev_hooks()
    device, info = detect_device()
    print(f"[GPU] detection: {device} ({info})\n")
    if device == "mps":
        print("      Apple Silicon detected - MPS is built into the stock wheel, nothing to install.")
        print("      (the device report below confirms whether MPS is available)\n")
    elif device == "cuda":
        offer_cuda_upgrade(info, ci)
    else:
        print("      No NVIDIA GPU detected - CPU-only training. Fine for this course;")
        print("      deep-learning exercises are sized for CPU. Re-run after a GPU upgrade.\n")
    _report_in_env(python)
    print("=== Setup complete. Select the 'Python 3.11 (bmlb2627)' kernel and enjoy! ===")


if __name__ == "__main__":
    main()
