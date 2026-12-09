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
4. (nbdev git hooks are NOT installed for students: their git drivers live only
   inside the env, so `git diff`/merges in a normal terminal would fail.)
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

    if sys_name == "Windows" and not which("dot"):
        _windows_add_graphviz_to_path()

    if not which("git"):
        print("      WARNING: git still not found after install attempt — daily `git pull` workflow will not work.")
    if not which("dot"):
        print("      NOTE: graphviz not available — keras.utils.plot_model (Day6) will warn; this is tolerated (KTD4).")


def _windows_add_graphviz_to_path() -> None:
    """winget's Graphviz installer does not put `dot` on PATH; find it and add it (user PATH)."""
    candidates = [
        os.path.join(os.environ.get(var, ""), "Graphviz", "bin")
        for var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
        if os.environ.get(var)
    ]
    gv_bin = next((c for c in candidates if os.path.exists(os.path.join(c, "dot.exe"))), None)
    if not gv_bin:
        return
    os.environ["PATH"] = gv_bin + os.pathsep + os.environ.get("PATH", "")
    print(f"      Graphviz found at {gv_bin} (not on PATH) - adding it to your user PATH...")
    ps = (
        "$parts = @(([Environment]::GetEnvironmentVariable('Path','User') -split ';') | Where-Object { $_ }); "
        f"if ($parts -notcontains '{gv_bin}') "
        f"{{ [Environment]::SetEnvironmentVariable('Path', (($parts + '{gv_bin}') -join ';'), 'User') }}"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)
    if r.returncode == 0:
        print("      done (takes effect in NEW terminals / JupyterLab sessions).")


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
            py = _conda_python()
            py_dir = os.path.dirname(py)
            env_dir = os.path.dirname(py_dir) if os.path.basename(py_dir) in ("bin", "Scripts") else py_dir
            _write_env_marker(f"conda:{env_dir}")
            print("      NOTE: this is a CONDA install - start JupyterLab with Scripts/start_jupyter")
            print(f"      (or `conda activate {ENV_NAME}` then `jupyter lab`), NOT `uv run jupyter lab`.")
            return py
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
        _write_env_marker("uv")
        return sys.executable


def _write_env_marker(value: str) -> None:
    """Record which env this install uses (read by Scripts/start_jupyter.*; gitignored)."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        with open(os.path.join(repo, ".bmlb_env"), "w", encoding="utf-8") as fh:
            fh.write(value + "\n")
    except OSError:
        pass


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
    # pandas-plink declares numpy<2 (overly strict; uv lifts it with an
    # override). pip has no overrides, so it is left out of
    # requirements_conda.txt and installed here without its dependency pins
    # (its real dependencies are all in requirements_conda.txt).
    py = _conda_python()
    ver = _locked_version("pandas-plink")
    if os.path.exists(py):
        spec = f"pandas-plink=={ver}" if ver else "pandas-plink>=2.3.2"
        run([py, "-m", "pip", "install", "--no-deps", spec], check=False)


def _locked_version(name: str) -> str | None:
    """Version of <name> pinned in uv.lock (single source of truth), or None."""
    lock = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "uv.lock")
    try:
        lines = open(lock, encoding="utf-8").read().splitlines()
    except OSError:
        return None
    for i, line in enumerate(lines):
        if line == f'name = "{name}"' and i + 1 < len(lines) and lines[i + 1].startswith("version = "):
            return lines[i + 1].split('"')[1]
    return None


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
            # macOS: let torch fall back to CPU for ops MPS lacks (Intel Macs with
            # AMD GPUs expose MPS but miss e.g. aten::_foreach_mul_ used by keras)
            *(["--env", "PYTORCH_ENABLE_MPS_FALLBACK", "1"] if platform.system() == "Darwin" else []),
        ]
    )
    print("      done - select the 'Python 3.11 (bmlb2627)' kernel in JupyterLab.\n")


def undo_nbdev_hooks() -> None:
    """Undo nbdev git hooks that an earlier version of this setup installed.

    Their diff/merge drivers (nbdev-diff-driver, nbdev-merge) and the post-merge
    hook (nbdev-trust) exist only inside the course env, so in a normal terminal
    `git diff` died on every changed notebook. Restores the committed
    .gitconfig/.gitattributes and drops the local include of ../.gitconfig.
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isdir(os.path.join(repo, ".git")) or not which("git"):
        return
    git = ["git", "-C", repo]
    fixed = []
    inc = subprocess.run([*git, "config", "--local", "--get-all", "include.path"],
                         capture_output=True, text=True).stdout.split()
    if "../.gitconfig" in inc:
        subprocess.run([*git, "config", "--local", "--unset-all", "include.path", r"^\.\./\.gitconfig$"],
                       capture_output=True)
        fixed.append("git include.path")
    for name in (".gitconfig", ".gitattributes"):
        path = os.path.join(repo, name)
        try:
            with open(path, encoding="utf-8") as f:
                txt = f.read()
        except OSError:
            continue
        modified = subprocess.run([*git, "diff", "--no-ext-diff", "--quiet", "--", name]).returncode == 1
        if modified and "jupyternotebook" in txt:
            subprocess.run([*git, "checkout", "--", name], capture_output=True)
            fixed.append(name)
    hook = os.path.join(repo, ".git", "hooks", "post-merge")
    try:
        with open(hook, encoding="utf-8") as f:
            is_nbdev = f.read().strip() == "#!/bin/bash\nnbdev-trust"
        if is_nbdev:
            os.remove(hook)
            fixed.append("post-merge hook")
    except OSError:
        pass
    if fixed:
        print(f"      removed nbdev git hooks from an earlier setup ({', '.join(fixed)}).\n")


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
            import re

            out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
            # header wording varies by driver ("CUDA Version: 13.1 |", "CUDA Driver Version: ...")
            m = re.search(r"CUDA[^:|\n]*Version\s*:\s*(\d+\.\d+)", out.stdout or "")
            info["cuda_version"] = m.group(1) if m else _cuda_from_driver(info.get("driver", "?"))
        except Exception:
            info["cuda_version"] = _cuda_from_driver(info.get("driver", "?"))
        return "cuda", info

    return "cpu", info


def _cuda_from_driver(driver: str) -> str:
    """Highest CUDA runtime a driver supports (NVIDIA's driver-version table), '?' if unknown."""
    try:
        major = int(driver.split(".")[0])
    except (ValueError, IndexError):
        return "?"
    for min_driver, cuda in ((580, "13.0"), (570, "12.8"), (560, "12.6"), (550, "12.4"), (530, "12.1"), (450, "11.8")):
        if major >= min_driver:
            return cuda
    return "?"


# PyTorch CUDA wheel indexes, newest first, with the CUDA runtime each needs.
CUDA_TAGS = (
    ("cu132", (13, 2)),
    ("cu130", (13, 0)),
    ("cu129", (12, 9)),
    ("cu128", (12, 8)),
    ("cu126", (12, 6)),
    ("cu124", (12, 4)),
    ("cu121", (12, 1)),
    ("cu118", (11, 8)),
)
TORCH_INDEX = "https://download.pytorch.org/whl"


def _env_torch(python: str) -> dict | None:
    """torch facts from INSIDE the course env (not this launcher's interpreter)."""
    import json

    code = (
        "import json, torch, torchvision; "
        "print(json.dumps({'torch': torch.__version__, 'torchvision': torchvision.__version__, "
        "'cuda': torch.version.cuda, 'available': torch.cuda.is_available(), "
        "'name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))"
    )
    try:
        out = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=300)
        return json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:
        return None


def _pick_cuda_tag(torch_ver: str, cuda_version: str) -> str | None:
    """Newest PyTorch cuXXX index that (a) the driver supports and (b) actually hosts
    torch==<torch_ver> for this OS/Python. PyTorch publishes only a few CUDA builds per
    release (e.g. 2.13.0: cu126/cu130/cu132 - no cu128), so the index is checked live."""
    import urllib.request

    try:
        drv = tuple(int(x) for x in cuda_version.split(".")[:2])
    except ValueError:
        drv = (12, 6)  # unknown driver: only offer builds old drivers can run
    plat_re = "win_amd64" if platform.system() == "Windows" else r"linux[^\"'<>]*x86_64"
    py_tag = "cp311"  # course env is pinned to Python 3.11 (pyproject requires-python)
    for tag, need in CUDA_TAGS:
        if need > drv:
            continue
        try:
            with urllib.request.urlopen(f"{TORCH_INDEX}/{tag}/torch/", timeout=30) as r:
                page = r.read().decode("utf-8", "replace")
        except Exception:
            continue
        import re

        pat = rf"torch-{re.escape(torch_ver)}(?:\+|%2B){tag}-{py_tag}-{py_tag}-[^\"'<>]*{plat_re}"
        if re.search(pat, page):
            return tag
    return None


def _is_uv_venv(python: str) -> bool:
    cfg = os.path.join(os.path.dirname(os.path.dirname(python)), "pyvenv.cfg")
    if not os.path.exists(cfg) and platform.system() == "Windows":
        cfg = os.path.join(os.path.dirname(python), "..", "pyvenv.cfg")
    try:
        return "uv =" in open(cfg, encoding="utf-8").read()
    except OSError:
        return False


def offer_cuda_upgrade(info: dict, ci: bool, python: str | None = None) -> None:
    """Offer the CUDA build of torch/torchvision (~2.5 GB) with confirmation; skipped in --ci.

    Never fatal: any failure prints guidance and the setup continues on CPU.
    """
    py = python or sys.executable
    cuda_ver = info.get("cuda_version", "?")
    print(f"      detected NVIDIA GPU; driver supports CUDA {cuda_ver}")

    facts = _env_torch(py)
    if not facts:
        print("      could not import torch in the course env - skipping the GPU step.\n")
        return
    if facts["cuda"] and facts["available"]:
        print(f"      torch already has CUDA ({facts['cuda']}) and sees: {facts['name']} - nothing to do.\n")
        return

    torch_ver = facts["torch"].split("+")[0]
    tv_ver = facts["torchvision"].split("+")[0]
    tag = _pick_cuda_tag(torch_ver, cuda_ver)
    if not tag:
        print(f"      no CUDA build of torch {torch_ver} found that your driver (CUDA {cuda_ver}) supports.")
        print("      Update the NVIDIA driver and re-run the bootstrap - or just use CPU (fine for this course).\n")
        return
    if ci:
        print(f"      CUDA install skipped in CI mode (would use {tag})")
        return

    answer = input(
        f"\n      Install the CUDA build ({tag}) of torch {torch_ver} (~2.5 GB download)?\n"
        f"      This replaces the CPU-only wheels so GPU training works. GPU is NOT required.\n"
        f"      [y/N] "
    ).strip().lower()
    if answer not in ("y", "yes"):
        print("      skipped - training will run on CPU only. Re-run the bootstrap any time to upgrade.\n")
        return

    pins = [f"torch=={torch_ver}+{tag}", f"torchvision=={tv_ver}+{tag}"]
    index = f"{TORCH_INDEX}/{tag}"
    if which("uv") and _is_uv_venv(py):
        # uv venvs have no pip of their own; `uv pip` installs into them directly.
        cmd = ["uv", "pip", "install", "--python", py, "--index", index, *pins]
    else:
        cmd = [py, "-m", "pip", "install", "--index-url", index,
               "--extra-index-url", "https://pypi.org/simple", *pins]
    print(f"      installing from {index} ...")
    try:
        r = run(cmd, check=False)
    except OSError as e:
        r = None
        print(f"      could not start the installer: {e}")
    if r is None or r.returncode != 0:
        print("      WARNING: the CUDA install failed - the CPU build is still installed and works.")
        print("      Send the output above to the teacher if you want GPU support.\n")
        return
    facts = _env_torch(py)
    if facts and facts["available"]:
        print(f"      CUDA ready: {facts['name']} (torch {facts['torch']})")
    else:
        print("      WARNING: CUDA torch installed but no GPU visible - the driver may be too old;")
        print("      check `nvidia-smi`. CPU still works.")
    print("      NOTE: `uv sync` / `uv run` reset torch to the CPU build in the lock file. Start")
    print("      JupyterLab with Scripts/start_jupyter (it does not re-sync); after a course update,")
    print("      re-run the bootstrap and answer y again (re-uses the download cache).\n")


def verify_stack() -> None:
    """Final device summary the student can paste to the teacher + graphviz availability."""
    # Keras 3 needs the backend env var set BEFORE import; the kernelspec sets
    # it for notebooks, so set it here too for the in-process check.
    os.environ.setdefault("KERAS_BACKEND", "torch")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    print("[5/6] Device report (what keras will use):")
    try:
        import torch  # type: ignore

        cuda = torch.cuda.is_available()
        mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        if cuda:
            print(f"      device: CUDA - {torch.cuda.get_device_name(0)}")
        elif mps:
            print("      device: MPS (Mac GPU)")
        else:
            print("      device: CPU")
        print(f"      torch {torch.__version__}, cuda build: {torch.version.cuda or 'none'}")
        try:
            import keras  # type: ignore

            print(f"      keras {keras.__version__}, backend: {keras.backend.backend()}")
        except Exception as e:  # report any failure, never crash setup
            print(f"      keras NOT importable ({type(e).__name__}: {e}) - send this output to the teacher")
    except Exception as e:
        print(f"      torch NOT importable ({type(e).__name__}: {e}) - send this output to the teacher")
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
        env = {**os.environ, "KERAS_BACKEND": "torch", "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
        subprocess.run([python, os.path.abspath(__file__), "--report-only"], check=False, env=env)
    else:
        verify_stack()


# Longest file path inside the course env, relative to the repo root (measured:
# .venv/share/jupyter/labextensions/@jupyter-widgets/jupyterlab-manager/static/
# vendors-...js.map = 205 chars). Windows' classic MAX_PATH is 260 incl. the
# terminator, so the repo folder may be at most ~53 characters long unless
# long paths are enabled.
LONGEST_ENV_RELPATH = 206
WIN_MAX_PATH = 259
LONG_PATHS_FIX = (
    "Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile -Command "
    "New-ItemProperty -Path HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem "
    "-Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force'"
)


def _windows_long_paths_enabled() -> bool:
    try:
        import winreg  # type: ignore

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
            return winreg.QueryValueEx(k, "LongPathsEnabled")[0] == 1
    except Exception:
        return False


def windows_path_guidance(repo: str) -> str:
    """Guidance text for a too-long (or OneDrive) repo folder on Windows."""
    return (
        f"      Your course folder is {len(repo)} characters long:\n"
        f"        {repo}\n"
        f"      Some files in the environment then exceed Windows' 260-character path limit,\n"
        f"      which breaks JupyterLab widgets (sliders, checkboxes: 'ChunkLoadError').\n"
        f"      Fix it in ONE of two ways:\n"
        f"        A) Move the folder to a short path such as C:\\BMLB (not inside OneDrive),\n"
        f"           then re-run the bootstrap from there, or\n"
        f"        B) Enable long paths (one admin/UAC prompt) by running this in PowerShell:\n"
        f"             {LONG_PATHS_FIX}\n"
        f"           then re-run the bootstrap (it then reinstalls the affected files).\n"
    )


# JupyterLab extension folder -> the Python package that ships it.
LABEXT_PACKAGES = {
    "@jupyter-widgets/jupyterlab-manager": "jupyterlab-widgets",
    "jupyter-matplotlib": "ipympl",
    "nbdime-jupyterlab": "nbdime",
    "jupyterlab-jupytext": "jupytext",
    "@jupyter-notebook/lab-extension": "notebook",
    "@jupyter-server/resource-usage": "jupyter-resource-usage",
    "jupyterlab_pygments": "jupyterlab-pygments",
    "jupyterlab-plotly": "plotly",
}


def _labext_name(env_root: str, path: str) -> str:
    rel = os.path.relpath(path, os.path.join(env_root, "share", "jupyter", "labextensions"))
    parts = rel.replace("\\", "/").split("/")
    return "/".join(parts[:2]) if parts[0].startswith("@") else parts[0]


def _unreadable_labext_files(env_root: str) -> list[str]:
    labext = os.path.join(env_root, "share", "jupyter", "labextensions")
    broken = []
    for dirpath, _dirs, files in os.walk(labext):
        for f in files:
            full = os.path.join(dirpath, f)
            try:
                with open(full, "rb"):
                    pass
            except OSError:
                broken.append(full)
    return broken


def check_windows_paths(python: str | None) -> None:
    """Windows only: verify every JupyterLab extension file in the env can be opened;
    explain the long-path / OneDrive fix when not (root cause of 'ChunkLoadError')."""
    if platform.system() != "Windows":
        return
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if "onedrive" in repo.lower():
        print("      WARNING: the course folder is inside OneDrive. OneDrive syncing/locking of the")
        print("      environment's ~100k files causes 'Unlink of file failed' git errors and slow,")
        print("      broken installs. Move the folder to e.g. C:\\BMLB and re-run the bootstrap.")
    py = python or sys.executable
    py_dir = os.path.dirname(py)
    # uv venv: .venv\Scripts\python.exe ; conda env: <env>\python.exe
    env_root = os.path.dirname(py_dir) if os.path.basename(py_dir).lower() == "scripts" else py_dir
    broken = _unreadable_labext_files(env_root)
    long_ok = _windows_long_paths_enabled()
    if broken and long_ok:
        # long paths were just enabled: (re)write the affected packages' files
        pkgs = sorted({LABEXT_PACKAGES.get(_labext_name(env_root, b), "") for b in broken} - {""})
        if which("uv") and _is_uv_venv(py) and pkgs:
            print(f"      long paths are enabled now - reinstalling {', '.join(pkgs)} ...")
            args = [a for p in pkgs for a in ("--reinstall-package", p)]
            run(["uv", "sync", "--group", "dev", *args], check=False)
            broken = _unreadable_labext_files(env_root)
    too_long = len(repo) + LONGEST_ENV_RELPATH > WIN_MAX_PATH and not long_ok
    if broken or too_long:
        print("\n      !!! PATH-LENGTH PROBLEM !!!")
        if broken:
            print(f"      {len(broken)} JupyterLab extension file(s) cannot be opened, e.g.:")
            print(f"        {broken[0]}")
        print(windows_path_guidance(repo))
    elif long_ok and len(repo) + LONGEST_ENV_RELPATH > WIN_MAX_PATH:
        print("      long paths are enabled - long folder path is OK.")


def launch_hint(python: str | None) -> str:
    """The command that starts JupyterLab for THIS install (uv .venv or conda env)."""
    if platform.system() == "Windows":
        return ".\\start_jupyter   (or double-click start_jupyter in the course folder)"
    if platform.system() == "Darwin":
        return "./start_jupyter.command   (or double-click it in Finder)"
    return "bash Scripts/start_jupyter.sh"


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
    check_windows_paths(python)
    undo_nbdev_hooks()
    device, info = detect_device()
    print(f"[GPU] detection: {device} ({info})\n")
    if device == "mps":
        print("      Apple Silicon detected - MPS is built into the stock wheel, nothing to install.")
        print("      (the device report below confirms whether MPS is available)\n")
    elif device == "cuda":
        offer_cuda_upgrade(info, ci, python)
    else:
        print("      No NVIDIA GPU detected - CPU-only training. Fine for this course;")
        print("      deep-learning exercises are sized for CPU. Re-run after a GPU upgrade.\n")
    _report_in_env(python)
    print("=== Setup complete. ===")
    print("    Start JupyterLab (from the course folder) with:")
    print(f"        {launch_hint(python)}")
    print("    and pick the 'Python 3.11 (bmlb2627)' kernel. If this setup just installed uv,")
    print("    open a NEW terminal window first (the old one does not know the new PATH).")


if __name__ == "__main__":
    main()
