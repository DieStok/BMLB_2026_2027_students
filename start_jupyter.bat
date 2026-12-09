@echo off
rem BMLB - start JupyterLab with the course environment.
rem Windows: double-click this file (or type .\start_jupyter in PowerShell).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Scripts\start_jupyter.ps1" %*
if errorlevel 1 (
  echo.
  echo Something went wrong ^(see above^).
  pause
)
