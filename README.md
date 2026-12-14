# BMLB 2026-2027
The 2026-2027 version of the three-week Basic Machine Learning for Bioinformatics course taught at the University of Utrecht.

# Topics covered per day (lectures and practicals)
* Day 0: What is going on in AI, and a quick look at a frontier AI model (Kimi K3)
* Day 1: Linear regression, gradient descent, introduction to linear algebra
* Day 2: Logistic regression, regularisation, ROC curve, introduction to neural networks (NNs)
* Day 3: NN backpropagation algorithm, convolutional neural networks explained
* Day 4: NN backpropagation continued, K-means clustering, hierarchical clustering
* Day 5: Problems with high-dimensional data, Principal Component Analysis (PCA)
* Day 6: Working with scikit-learn, introduction to Keras, project introduction and start

# Dependencies and running the computer labs.

## One-command setup (recommended)

The repository includes a bootstrap that detects your OS, installs whatever is
missing (git, graphviz, the Python environment manager, Python 3.11), creates
the course environment, registers the Jupyter kernel, and verifies the stack —
all in one command.

> **Verify before you run:** the launchers execute third-party installers
> (Homebrew, astral/uv, winget) with admin rights. Check the SHA-256 of the
> launcher you downloaded against the values below, then run it.
>
> **Note:** the manual Anaconda + git + kernel steps in the old course reader
> are superseded by this one-command bootstrap (the reader PDF is regenerated
> separately by the teacher).

### 1) Get the repository

**Option A — git (recommended for the daily-update workflow):**
```bash
git clone https://github.com/DieStok/BMLB_2026_2027_students.git
cd BMLB_2026_2027_students
```

> **Windows: where to put the folder.** Use a short path that is **not inside
> OneDrive**, e.g. `C:\BMLB` (run `cd C:\` first, then the `git clone`).
> Deep folders like `C:\Users\<you>\OneDrive\Documenten\...` exceed Windows'
> 260-character path limit for some environment files, which breaks the
> interactive widgets (sliders/checkboxes, "ChunkLoadError"), and OneDrive
> locks files while syncing. The bootstrap checks this and tells you the fix.

**`git: command not found` (or a pop-up asking to install developer tools)?**
Install git with one line, then open a **new** terminal and run the `git clone` again:

| System | One-line git install |
|---|---|
| macOS (simplest) | `xcode-select --install` (click *Install* in the pop-up; ~5 min) |
| macOS (via Homebrew) | `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" && eval "$(/opt/homebrew/bin/brew shellenv 2>/dev/null \|\| /usr/local/bin/brew shellenv)" && brew install git` |
| Windows (PowerShell) | `winget install --id Git.Git -e --source winget` |
| Ubuntu / Debian | `sudo apt update && sudo apt install -y git` |
| Fedora | `sudo dnf install -y git` |

No luck? Use Option B (ZIP) below.

**Option B — ZIP download (no git needed):**
Go to the GitHub page → green **Code** button → **Download ZIP** → extract the
folder → open a terminal in that folder.
> ZIP users: you have no `.git` folder, so the daily `git pull` update
> workflow below does not apply. To get updated materials, re-download the ZIP
> (back up the `.ipynb` files you edited first) or ask the teacher for help.

### 2) Run the bootstrap

**macOS / Linux:**
```bash
bash Scripts/bootstrap_env.sh
```
**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File Scripts/bootstrap_env.ps1
```

Expected: sudo / UAC password prompts (Homebrew's `sudo chown`, `sudo apt`,
Windows UAC) — these are normal. When done, the script prints the device keras
will use (CUDA / MPS / CPU) and a "Setup complete" line.

### 3) Launch JupyterLab

**Double-click `start_jupyter`** in the course folder
(`start_jupyter.command` on macOS, `start_jupyter.bat` on Windows).
Or type it in a terminal opened in the course folder:

| System | Command |
|---|---|
| macOS | `./start_jupyter.command` |
| Windows (PowerShell) | `.\start_jupyter` |
| Linux | `bash Scripts/start_jupyter.sh` |

Select the kernel **"Python 3.11 (bmlb2627)"**. Stop JupyterLab with Ctrl-C
in its terminal window.

The start script finds the environment the bootstrap made (uv `.venv` or the
conda env `bmlb2627`) and works even when `uv` is not yet known in your
terminal. `uv run jupyter lab` also works, but only in a **new** terminal
opened after the bootstrap (and it resets an optional CUDA torch to the CPU
build).

> **Note:** PyTorch installed via `pip` is **CPU-only** by default unless you
> have an NVIDIA GPU and accepted the CUDA upgrade prompt. GPU support is
> **not required** for this course.

### Launcher checksums (SHA-256)
Verify the launcher you downloaded before running it (they execute third-party
installers with admin rights):
```
Scripts/bootstrap_env.sh   — 46c601a6d66233b315a0b5a4a11dc1a1fe55c841a71080dafcf0b5ac14d3ab77
Scripts/bootstrap_env.ps1  — 32cbd47d3bf31afed9ef76a9d1e2a5a38d799dcbbae40a5d76dfc99f12277976
```
macOS: `shasum -a 256 Scripts/bootstrap_env.sh` · Linux: `sha256sum` ·
Windows (PowerShell): `Get-FileHash Scripts/bootstrap_env.ps1 -Algorithm SHA256`.

---

## Getting new materials (during the course)

**Double-click `update_materials`** in the course folder
(`update_materials.command` on macOS, `update_materials.bat` on Windows). It
downloads the latest materials **without losing your own work**. On Windows,
close PowerPoint/Word/PDF files from the course folder first.

Or type it in a terminal opened in the course folder:

| System | Command |
|---|---|
| macOS | `./update_materials.command` |
| Windows (PowerShell) | `.\update_materials` |
| Linux | `bash Scripts/update_materials.sh` |

> **First time only — if you cloned the course before 9 December 2026:**
> you do not have the update script yet. Get just the script first (this
> cannot conflict with your work), then run it once with the long command:
>
> ```bash
> git fetch
> git checkout origin/main -- Scripts/update_materials.py Scripts/update_materials.sh Scripts/update_materials.ps1
> bash Scripts/update_materials.sh                                        # macOS / Linux
> powershell -ExecutionPolicy Bypass -File Scripts\update_materials.ps1   # Windows
> ```
>
> After that, the double-click launchers are in your course folder.

What it does with your files:

- Files you changed that the teacher did **not** change stay exactly as they are.
- A file you changed that the teacher **also** updated (e.g. a PDF you
  annotated, a notebook you worked in): your version is saved next to it as
  `<name>_mine_<date>.<ext>`, and the original name gets the teacher's new
  version. The script lists these files at the end.
- A file you created with the same name as a new course file is renamed the
  same way.
- A course file you deleted comes back. Tip: to get a fresh copy of a
  notebook, delete it (or rename it) and run the update.
- A safety copy of everything you changed is put in `_backup_update_materials/`.
- If the environment files changed, it tells you to re-run the setup once.

Add `--dry-run` to only see what would happen. Tip: annotate or work in your
own copy (e.g. `Day1_3_mynotes.pdf`) and nothing ever needs renaming.

**ZIP users** — re-download the ZIP (back up your edited files first), then
re-run the bootstrap.

<details>
<summary>Manual alternative (only if the script does not work)</summary>

```bash
git stash push -u -m "my-lab-work"
git pull --rebase
git stash pop
```
If `git stash pop` reports a conflict, your work is still safe in the stash
(`git stash list`) — ask the teacher.
</details>

---

## Conda path (if you already have conda)

The bootstrap prefers uv. If you already use conda, run:
```bash
BMLB_ENV_PATH=conda bash Scripts/bootstrap_env.sh     # macOS / Linux
# or set the env var in PowerShell, then run the .ps1
```
This creates/updates the `bmlb2627` env from `course_conda_environment.yaml`.
Re-running the bootstrap later remembers this choice: it updates the conda env
again without the variable.
On Windows: `$env:BMLB_ENV_PATH = "conda"` in PowerShell, then run the `.ps1`.
Start JupyterLab with the same start script as above (it detects the conda
env), or `conda activate bmlb2627` then `jupyter lab` — **not** `uv run`.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `uv: command not found` / `'uv' is not recognized` right after the bootstrap | uv was just installed; only **new** terminals know it | Close the terminal, open a new one in the course folder. Or use the start script (step 3), which does not need `uv`. |
| `uv run jupyter lab` fails but the bootstrap said it used **conda** | The env is a conda env, not `.venv` | Use the start script, or `conda activate bmlb2627` then `jupyter lab`. |
| Widgets show "Javascript error … ChunkLoadError / Failed to load model class 'VBoxModel'" (Windows) | Course folder path too long (Windows 260-char limit), often inside OneDrive | Move the folder to e.g. `C:\BMLB` and re-run the bootstrap, **or** enable long paths (the bootstrap prints the one-line admin command) and re-run the bootstrap. |
| Intel Mac: "no wheel for torch==2.13.0 … darwin" | PyTorch has no Intel-Mac builds after 2.2.2 | Fixed in the environment files (Intel Macs get torch 2.2.2): `git pull`, re-run the bootstrap. |
| Build error mentioning `pandas_plink` / a C compiler | Old `pandas-plink` needed compiling | Fixed (prebuilt wheels now): `git pull`, re-run the bootstrap. |
| GPU step: `No module named pip` | Old setup script | Fixed: `git pull`, re-run the bootstrap. GPU is optional. |
| `The port 8888 is already in use` | Old JupyterLab servers still running | Harmless; close old JupyterLab terminal windows to tidy up. |

## Can't install anything? (fallback)

If your machine blocks the install (managed laptop without admin rights,
corporate proxy, unsupported OS), the course is still doable: use
**Google Colab** (https://colab.research.google.com/) — open each practical
notebook from this repo in Colab, mount your Drive, and run the cells there.
When in doubt, **come to the teacher** — the bootstrap also prints an env
report you can paste for remote diagnosis.

---

# Searching the slides (for you or your coding agent)
[`agent_tools/`](agent_tools/README.md) has searchable text versions of all lecture slides and the learning goals with practice questions.
Example: `uv run --no-sync python agent_tools/slides_search.py search "how do I choose k in k-means"`; every hit points to the PDF page. See [agent_tools/README.md](agent_tools/README.md) for all commands.

# More information
For more information and resources, read the [course reader](CourseReaderMLBasics2025_2026.pdf).

# Words of thanks
Greatly inspired by/based on [Andrew Ng's course on Coursera](https://www.coursera.org/learn/machine-learning/home/welcome). The PCA part is based on [Prof. Victor Lavrenko's excellent lecture series](https://www.youtube.com/watch?v=IbE0tbjy6JQ&list=PLBv09BD7ez_5_yapAg86Od6JeeypkS4YM). Many thanks are owed to [Dr. Jeroen de Ridder](https://www.umcutrecht.nl/en/research/researchers/de-ridder-jeroen-j) for expert assistance. I thank [Dr. ir. Bas van Breukelen](https://www.uu.nl/staff/BvanBreukelen) for long-term assistance and [Prof. Dr. Berend Snel](https://tbb.bio.uu.nl/snel/group.html) for comments on the phylogenetics part. Any errors remain my own (and, with your help, will hopefully be noticed and rectified soon).