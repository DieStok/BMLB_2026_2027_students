# BMLB 2026-2027 - get the latest course materials, keeping your own work (Windows)
#
# Usage (from the course folder, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File Scripts\update_materials.ps1
#   powershell -ExecutionPolicy Bypass -File Scripts\update_materials.ps1 --dry-run
#
# Files you changed that the teacher also changed are saved as
# <name>_mine_<date>.<ext>; see Scripts\update_materials.py for details.
# Close PowerPoint/Word/Acrobat files from the course folder first.
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$Py = $null
$PyArgs = @()

# 1. the course env (uv .venv, or the conda env recorded by the setup)
if (Test-Path "$RepoRoot\.venv\Scripts\python.exe") {
    $Py = "$RepoRoot\.venv\Scripts\python.exe"
} elseif (Test-Path "$RepoRoot\.bmlb_env") {
    $Marker = [string](Get-Content "$RepoRoot\.bmlb_env" -TotalCount 1)
    if ($Marker.StartsWith("conda:") -and (Test-Path "$($Marker.Substring(6))\python.exe")) {
        $Py = "$($Marker.Substring(6))\python.exe"
    }
}
# 2. any Python 3 (the 'py' launcher, then python; skips the Microsoft Store stub)
if (-not $Py) {
    foreach ($cand in @(@("py", "-3"), @("python"))) {
        $exe = $cand[0]
        $extra = @($cand | Select-Object -Skip 1)
        if (Get-Command $exe -ErrorAction SilentlyContinue) {
            & $exe @extra -c "import sys; sys.exit(sys.version_info < (3, 8))" 2>$null
            if ($LASTEXITCODE -eq 0) { $Py = $exe; $PyArgs = $extra; break }
        }
    }
}
if (-not $Py) {
    Write-Host "ERROR: no Python 3 found. Run the setup first:" -ForegroundColor Red
    Write-Host "  powershell -ExecutionPolicy Bypass -File Scripts\bootstrap_env.ps1"
    exit 1
}
& $Py @PyArgs "$ScriptDir\update_materials.py" @args
exit $LASTEXITCODE
