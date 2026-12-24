@echo off
REM AVEE V1 installer wrapper for Windows. Runs scripts\install_windows.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_windows.ps1"
if errorlevel 1 pause
