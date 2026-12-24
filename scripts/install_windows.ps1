# AVEE V1 installer for Windows (PowerShell 5+ / 7+).
# Creates .venv, installs PyTorch (CUDA build when an NVIDIA GPU is detected, otherwise CPU),
# installs FFmpeg into .\bin when missing, installs requirements, downloads and verifies models.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
Write-Host "== AVEE V1 install (Windows) =="

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
  Write-Host "Python 3.10+ is required: https://www.python.org/downloads/ (tick 'Add python.exe to PATH')"
  exit 1
}
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# FFmpeg
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
  if (Test-Path ".\bin\ffmpeg.exe") {
    Write-Host "Using .\bin\ffmpeg.exe"
  } else {
    Write-Host "Downloading FFmpeg (BtbN GPL build) into .\bin ..."
    New-Item -ItemType Directory -Force -Path .\bin | Out-Null
    $zip = Join-Path $env:TEMP "ffmpeg.zip"
    Invoke-WebRequest -Uri "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip" -OutFile $zip
    $tmp = Join-Path $env:TEMP "avee_ffmpeg"
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    Expand-Archive -Path $zip -DestinationPath $tmp
    $binDir = Get-ChildItem $tmp -Directory | Select-Object -First 1
    Copy-Item (Join-Path $binDir.FullName "bin\ffmpeg.exe") .\bin\
    Copy-Item (Join-Path $binDir.FullName "bin\ffprobe.exe") .\bin\
    Write-Host "FFmpeg installed in .\bin"
  }
}

# PyTorch: CUDA wheels when an NVIDIA GPU is present
$hasNvidia = $false
try { $hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue) } catch {}
if ($hasNvidia) {
  Write-Host "NVIDIA GPU detected: installing CUDA PyTorch (cu124) ..."
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
} else {
  Write-Host "No NVIDIA GPU detected: installing CPU PyTorch ..."
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
}
pip install -r requirements.txt
pip install lpips

python scripts\download_models.py
Write-Host ""
Write-Host "Install complete. Verify:  .\.venv\Scripts\python.exe main.py system"
Write-Host "Start web UI:              .\.venv\Scripts\python.exe main.py serve --host 0.0.0.0 --port 8000"
Write-Host "Then open http://<this-computer-ip>:8000 on the computer or an Android browser on the same Wi-Fi."
