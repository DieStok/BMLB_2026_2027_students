# BMLB 2026-2027 environment bootstrap - Windows (PowerShell)
#
# Guarantees: Git Bash (shell + git), uv (env manager), Python fallback, then
# runs the Python setup which owns graphviz install + env creation + kernel.
#
# Usage (from the repo root, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File Scripts/bootstrap_env.ps1 [-ci]
param(
    [switch]$ci,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs
)

$ErrorActionPreference = "Stop"
if ($ForwardArgs -contains "--ci") { $ci = $true }   # accept the GNU-style flag too
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot
# Re-run after an earlier conda install: stay on conda (the setup records the
# env it made in .bmlb_env). An explicit BMLB_ENV_PATH always wins.
if (-not $env:BMLB_ENV_PATH -and (Test-Path ".bmlb_env") -and
    ([string](Get-Content ".bmlb_env" -TotalCount 1)).StartsWith("conda:")) {
    $env:BMLB_ENV_PATH = "conda"
    Write-Host "Earlier install used conda - updating that conda environment (set BMLB_ENV_PATH=uv to switch)."
}
# PATH of the terminal that launched us - used at the end to tell whether `uv`
# will work there (winget/uv installs only reach NEW terminals).
$OrigPath = $env:PATH

Write-Host "=== BMLB 2026-2027 environment bootstrap (Windows) ==="

# ---- folder check: Windows 260-character path limit / OneDrive ----
# The longest file in the env is ~206 chars below the course folder
# (.venv\share\jupyter\labextensions\@jupyter-widgets\...\vendors-...js.map).
# Past 259 chars Python cannot open it -> JupyterLab widgets fail ('ChunkLoadError').
$LongPaths = $false
try {
    $LongPaths = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -ErrorAction Stop).LongPathsEnabled -eq 1
} catch {}
$PathProblem = ($RepoRoot.Length + 206 -gt 259) -and -not $LongPaths
if ($PathProblem) {
    Write-Host ""
    Write-Host "!!! The course folder path is too long ($($RepoRoot.Length) characters):" -ForegroundColor Yellow
    Write-Host "      $RepoRoot" -ForegroundColor Yellow
    Write-Host "    Some environment files would exceed Windows' 260-character limit, which breaks" -ForegroundColor Yellow
    Write-Host "    JupyterLab widgets (sliders, checkboxes). Fix it in ONE of two ways:" -ForegroundColor Yellow
    Write-Host "      A) put the folder in a path with fewer characters, like C:\BMLB (not in OneDrive)," -ForegroundColor Yellow
    Write-Host "         and run this bootstrap again from there, or" -ForegroundColor Yellow
    Write-Host "      B) enable long paths (one admin/UAC prompt) by running this in PowerShell:" -ForegroundColor Yellow
    Write-Host "           Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile -Command New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force'" -ForegroundColor Yellow
    Write-Host "         and then run this bootstrap again." -ForegroundColor Yellow
    Write-Host ""
}
if ($RepoRoot -match "OneDrive") {
    Write-Host "WARNING: the course folder is inside OneDrive. OneDrive syncs/locks the environment's" -ForegroundColor Yellow
    Write-Host "         ~100k files (slow installs, 'Unlink of file failed' git errors). Prefer C:\BMLB." -ForegroundColor Yellow
}
if ($PathProblem -and -not $ci) {
    $answer = Read-Host "Continue anyway? Widgets will NOT work until this is fixed. [y/N]"
    if ($answer -notmatch '^(y|yes)$') { Write-Host "Stopped. Apply fix A or B above, then re-run."; exit 1 }
}

$Winget = Get-Command winget -ErrorAction SilentlyContinue
if (-not $Winget) {
    Write-Host "WARNING: winget not found (no App Installer?)." -ForegroundColor Yellow
}

# ---- Git Bash (shell + git) ----
$GitBash = "$env:ProgramFiles\Git\bin\bash.exe"
if (-not (Test-Path $GitBash)) {
    if ($Winget) {
        Write-Host "[1/3] Installing Git for Windows (winget)..."
        winget install --id Git.Git --silent --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -ne 0) {
            Write-Host "WARNING: winget Git install reported failure ($LASTEXITCODE)." -ForegroundColor Yellow
        }
    } else {
        # KTD3 fallback: no winget (older Windows) -> pinned Git-for-Windows
        # setup.exe, SHA-256 verified before silent install.
        Write-Host "[1/3] winget absent; installing pinned Git-for-Windows setup.exe (KTD3)..."
        $GitUrl = "https://github.com/git-for-windows/git/releases/download/v2.55.0.windows.3/Git-2.55.0.3-64-bit.exe"
        $GitSha = "af12577d0fdff74243a5988197aa49b957d5044edc17004f6ddf0768996f1dca"
        $TmpExe = Join-Path $env:TEMP "git-for-windows-pinned.exe"
        Invoke-WebRequest -Uri $GitUrl -OutFile $TmpExe -UseBasicParsing
        $ActualSha = (Get-FileHash -Algorithm SHA256 $TmpExe).Hash.ToLower()
        if ($ActualSha -ne $GitSha) {
            Write-Host "ERROR: SHA-256 mismatch for Git-for-Windows installer; refusing to run." -ForegroundColor Red
            exit 1
        }
        Start-Process -FilePath $TmpExe -ArgumentList "/VERYSILENT", "/NORESTART" -Wait
        Remove-Item $TmpExe -ErrorAction SilentlyContinue
    }
    if (-not (Test-Path $GitBash)) {
        Write-Host "WARNING: Git Bash not found at the expected path after install." -ForegroundColor Yellow
        Write-Host "        Install Git for Windows from https://gitforwindows.org and re-run." -ForegroundColor Yellow
    }
}
# Refresh PATH for the current session so git resolves below.
if (Test-Path "$env:ProgramFiles\Git\cmd") {
    $env:PATH = "$env:ProgramFiles\Git\cmd;$env:PATH"
}

# ---- uv (env manager, preferred) ----
# winget does not refresh the current session's PATH; prepend known dirs FIRST,
# then resolve. KTD7: Python is only a fallback when uv cannot run at all.
$env:PATH = "$env:USERPROFILE\.local\bin;$env:PATH"   # uv's install dir
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    if ($Winget) {
        Write-Host "[2/3] Installing uv (winget)..."
        winget install --id astral-sh.uv --silent --accept-package-agreements --accept-source-agreements
    }
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uv) {
        Write-Host "WARNING: uv still not found after install; retrying after a refresh." -ForegroundColor Yellow
        # Refresh the session PATH from the machine+user registries (winget writes there).
        $env:PATH = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                    [System.Environment]::GetEnvironmentVariable("Path", "User") + ";" + $env:PATH
        $uv = Get-Command uv -ErrorAction SilentlyContinue
    }
}

# ---- Python fallback (only when uv truly cannot run - KTD7) ----
$py = $null
if (-not $uv) {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if (-not $py) {
        Write-Host "    Installing Python 3.11 as fallback (winget)..."
        winget install --id Python.Python.3.11 --silent --accept-package-agreements --accept-source-agreements
        $py = Get-Command py -ErrorAction SilentlyContinue
    }
    if (-not $py) {
        Write-Host "ERROR: neither uv nor a usable Python was found - the setup cannot continue." -ForegroundColor Red
        Write-Host "       Install uv (https://docs.astral.sh/uv) or Python 3.11, then re-run." -ForegroundColor Red
        exit 1
    }
}

# ---- create the course env + run the Python setup ----
Write-Host "[3/3] Creating the course environment and running the student setup..."
$ArgsList = @()
if ($ci) { $ArgsList += "--ci" }
foreach ($a in $ForwardArgs) { $ArgsList += $a }

# conda path (BMLB_ENV_PATH=conda): run the setup with the conda base Python;
# it creates/updates the 'bmlb2627' conda env (no uv involved).
$CondaPy = $null
if ($env:BMLB_ENV_PATH -eq "conda") {
    $condaCmd = Get-Command conda -ErrorAction SilentlyContinue
    if (-not $condaCmd) { $condaCmd = Get-Command micromamba -ErrorAction SilentlyContinue }
    if ($condaCmd -and $condaCmd.Name -like "conda*") {
        try { $base = (& $condaCmd.Source info --base 2>$null | Select-Object -Last 1).Trim()
              if (Test-Path "$base\python.exe") { $CondaPy = "$base\python.exe" } } catch {}
    }
    if ($condaCmd -and -not $CondaPy) {
        $p = Get-Command python -ErrorAction SilentlyContinue
        if ($p) { $CondaPy = $p.Source }
    }
    if (-not $CondaPy) {
        Write-Host "WARNING: BMLB_ENV_PATH=conda but no conda (or its Python) found - using uv instead." -ForegroundColor Yellow
    }
}

if ($CondaPy) {
    & $CondaPy Scripts/setup_student_env.py @ArgsList
}
elseif ($uv) {
    uv sync --group dev
    if ($LASTEXITCODE -ne 0) { Write-Host "WARNING: uv sync reported failure ($LASTEXITCODE)." -ForegroundColor Yellow }
    uv run python Scripts/setup_student_env.py @ArgsList
}
else {
    Write-Host "WARNING: uv unavailable; running the setup with the system Python - the env will not match the course spec." -ForegroundColor Yellow
    py -3.11 Scripts/setup_student_env.py @ArgsList
}

# ---- will `uv` work in the terminal that started us? ----
$UvInOrigPath = $false
foreach ($d in ($OrigPath -split ';')) {
    if ($d -and (Test-Path (Join-Path $d "uv.exe"))) { $UvInOrigPath = $true; break }
}
Write-Host ""
Write-Host "=== Bootstrap complete. ==="
Write-Host "Start JupyterLab (from this folder) with:"
Write-Host "    powershell -ExecutionPolicy Bypass -File Scripts\start_jupyter.ps1" -ForegroundColor Green
Write-Host "and pick the 'Python 3.11 (bmlb2627)' kernel."
if ($uv -and -not $UvInOrigPath -and -not $CondaPy) {
    Write-Host ""
    Write-Host "NOTE: uv was installed/found at $($uv.Source), but THIS terminal does not know it yet." -ForegroundColor Yellow
    Write-Host "      Close this window and open a NEW PowerShell before typing 'uv ...' commands." -ForegroundColor Yellow
    Write-Host "      (Scripts\start_jupyter.ps1 works in this window already.)" -ForegroundColor Yellow
}
