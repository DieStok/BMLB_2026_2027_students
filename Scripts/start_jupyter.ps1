# BMLB 2026-2027 - start JupyterLab with the course environment (Windows)
#
# Usage (from the course folder, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File Scripts\start_jupyter.ps1
#
# Works without `uv` on this window's PATH (e.g. right after the bootstrap
# installed it) and finds the env the bootstrap actually created:
#   1. the uv env in .venv            (default bootstrap path)
#   2. the conda env 'bmlb2627'       (BMLB_ENV_PATH=conda path)
# It runs that env's own jupyter-lab directly, so it never re-syncs the env
# (an optional CUDA torch upgrade stays in place).
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot
$env:KERAS_BACKEND = "torch"
$EnvName = "bmlb2627"

# Windows 260-character path limit breaks JupyterLab widgets ('ChunkLoadError').
$LongPaths = $false
try {
    $LongPaths = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -ErrorAction Stop).LongPathsEnabled -eq 1
} catch {}
if (($RepoRoot.Length + 206 -gt 259) -and -not $LongPaths) {
    Write-Host "WARNING: the course folder path is $($RepoRoot.Length) characters long; widgets (sliders)" -ForegroundColor Yellow
    Write-Host "         will break. Move it to e.g. C:\BMLB, or enable long paths - see the bootstrap output." -ForegroundColor Yellow
}

if ($env:CONDA_DEFAULT_ENV -or $env:VIRTUAL_ENV) {
    Write-Host "note: another environment is active ($env:CONDA_DEFAULT_ENV$env:VIRTUAL_ENV) - that's fine,"
    Write-Host "      this launcher uses the course environment directly."
}

function Start-In([string]$EnvDir, [string]$Exe) {
    Write-Host "Starting JupyterLab with the course environment in: $EnvDir"
    Write-Host "(pick the 'Python 3.11 ($EnvName)' kernel; stop with Ctrl-C)"
    $env:PATH = "$EnvDir;$EnvDir\Scripts;$EnvDir\Library\bin;$env:PATH"
    & $Exe @args
    exit $LASTEXITCODE
}

function Find-CondaEnv {
    $exe = $null
    foreach ($c in "conda", "micromamba", "mamba") {
        $cmd = Get-Command $c -ErrorAction SilentlyContinue
        if ($cmd) { $exe = $cmd.Source; break }
    }
    if (-not $exe) {
        foreach ($base in "$env:USERPROFILE\miniforge3", "$env:USERPROFILE\miniconda3", "$env:USERPROFILE\anaconda3",
                          "$env:LOCALAPPDATA\miniforge3", "$env:LOCALAPPDATA\miniconda3", "$env:LOCALAPPDATA\anaconda3",
                          "$env:ProgramData\miniforge3", "$env:ProgramData\miniconda3", "$env:ProgramData\anaconda3") {
            if (Test-Path "$base\Scripts\conda.exe") { $exe = "$base\Scripts\conda.exe"; break }
        }
    }
    if (-not $exe) { return $null }
    try {
        $json = & $exe env list --json 2>$null | Out-String | ConvertFrom-Json
        return ($json.envs | Where-Object { (Split-Path $_ -Leaf) -eq $EnvName } | Select-Object -First 1)
    } catch { return $null }
}

$Marker = ""
if (Test-Path ".bmlb_env") { $Marker = [string](Get-Content ".bmlb_env" -TotalCount 1) }

$WantConda = $Marker.StartsWith("conda:") -or ($env:BMLB_ENV_PATH -eq "conda")
if ($WantConda) {
    $EnvDir = if ($Marker.StartsWith("conda:")) { $Marker.Substring(6) } else { Find-CondaEnv }
    if (-not ($EnvDir -and (Test-Path "$EnvDir\Scripts\jupyter-lab.exe"))) { $EnvDir = Find-CondaEnv }
    if ($EnvDir -and (Test-Path "$EnvDir\Scripts\jupyter-lab.exe")) { Start-In $EnvDir "$EnvDir\Scripts\jupyter-lab.exe" @args }
}
if (Test-Path ".venv\Scripts\jupyter-lab.exe") {
    Start-In "$RepoRoot\.venv" "$RepoRoot\.venv\Scripts\jupyter-lab.exe" @args
}
$EnvDir = Find-CondaEnv
if ($EnvDir -and (Test-Path "$EnvDir\Scripts\jupyter-lab.exe")) { Start-In $EnvDir "$EnvDir\Scripts\jupyter-lab.exe" @args }

Write-Host "ERROR: no course environment found." -ForegroundColor Red
Write-Host "  - no .venv folder with JupyterLab in $RepoRoot"
Write-Host "  - no conda environment named '$EnvName'"
Write-Host "Fix: run the setup first:   powershell -ExecutionPolicy Bypass -File Scripts\bootstrap_env.ps1"
Write-Host "If the setup failed, send its full output to the teacher."
exit 1
