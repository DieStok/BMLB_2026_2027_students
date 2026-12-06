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
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

Write-Host "=== BMLB 2026-2027 environment bootstrap (Windows) ==="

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

if ($uv) {
    uv sync --group dev
    if ($LASTEXITCODE -ne 0) { Write-Host "WARNING: uv sync reported failure ($LASTEXITCODE)." -ForegroundColor Yellow }
    uv run python Scripts/setup_student_env.py @ArgsList
}
else {
    Write-Host "WARNING: uv unavailable; running the setup with the system Python - the env will not match the course spec." -ForegroundColor Yellow
    py -3.11 Scripts/setup_student_env.py @ArgsList
}

Write-Host "=== Bootstrap complete. Select the 'Python 3.11 (bmlb2627)' kernel in JupyterLab. ==="
