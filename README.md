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

```bash
# from the repo root, same terminal as the bootstrap
uv run jupyter lab
```
Select the kernel **"Python 3.11 (bmlb2627)"**.

> **Note:** PyTorch installed via `pip` is **CPU-only** by default unless you
> have an NVIDIA GPU and accepted the CUDA upgrade prompt. GPU support is
> **not required** for this course.

### Launcher checksums (SHA-256)
Verify the launcher you downloaded before running it (they execute third-party
installers with admin rights):
```
Scripts/bootstrap_env.sh   — 2a6a91ae280bf323a78b737d4e39a8e5b2604a3c1ff4ede2a6473694e4dc851d
Scripts/bootstrap_env.ps1  — 47ccdca19a169301d51e8c5744d976c57dd07d1fa60688ad92c121b0876e9c1b
```
macOS: `shasum -a 256 Scripts/bootstrap_env.sh` · Linux: `sha256sum` ·
Windows (PowerShell): `Get-FileHash Scripts/bootstrap_env.ps1 -Algorithm SHA256`.

---

## Updating later (if the environment files change)

**Git users** — pull the latest materials while keeping your work:
```bash
git stash push -u -m "my-lab-work-$(date +%F)"
git pull --rebase
git stash pop
```
Then re-run the bootstrap once to update the environment:
```bash
bash Scripts/bootstrap_env.sh        # or the PowerShell command on Windows
```

**ZIP users** — re-download the ZIP (back up your edited `.ipynb` files
first), then re-run the bootstrap.

---

## Conda path (if you already have conda)

The bootstrap prefers uv. If you already use conda, run:
```bash
BMLB_ENV_PATH=conda bash Scripts/bootstrap_env.sh     # macOS / Linux
# or set the env var in PowerShell, then run the .ps1
```
This creates/updates the `bmlb2627` env from `course_conda_environment.yaml`.

---

## Can't install anything? (fallback)

If your machine blocks the install (managed laptop without admin rights,
corporate proxy, unsupported OS), the course is still doable: use
**Google Colab** (https://colab.research.google.com/) — open each practical
notebook from this repo in Colab, mount your Drive, and run the cells there.
When in doubt, **come to the teacher** — the bootstrap also prints an env
report you can paste for remote diagnosis.

---

# More information
For more information and resources, read the [course reader](CourseReaderMLBasics2025_2026.pdf).

# Words of thanks
Greatly inspired by/based on [Andrew Ng's course on Coursera](https://www.coursera.org/learn/machine-learning/home/welcome). The PCA part is based on [Prof. Victor Lavrenko's excellent lecture series](https://www.youtube.com/watch?v=IbE0tbjy6JQ&list=PLBv09BD7ez_5_yapAg86Od6JeeypkS4YM). Many thanks are owed to [Dr. Jeroen de Ridder](https://www.umcutrecht.nl/en/research/researchers/de-ridder-jeroen-j) for expert assistance. I thank [Dr. ir. Bas van Breukelen](https://www.uu.nl/staff/BvanBreukelen) for long-term assistance and [Prof. Dr. Berend Snel](https://tbb.bio.uu.nl/snel/group.html) for comments on the phylogenetics part. Any errors remain my own (and, with your help, will hopefully be noticed and rectified soon).