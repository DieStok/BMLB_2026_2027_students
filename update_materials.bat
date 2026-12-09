@echo off
rem BMLB - get the latest course materials, keeping your own work.
rem Windows: double-click this file (or type .\update_materials in PowerShell).
rem Close PowerPoint/Word/PDF files from the course folder first.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Scripts\update_materials.ps1" %*
echo.
pause
