#!/usr/bin/env bash
# AVEE V1 installer for Linux (Debian/Ubuntu and most distributions).
# Creates a local virtual environment, installs FFmpeg (static build when no system FFmpeg is found),
# installs Python dependencies and downloads + verifies all AI models.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
echo "== AVEE V1 install (Linux) =="

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then echo "Python 3.10+ is required"; exit 1; fi
"$PY" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip >/dev/null

# 1) FFmpeg / FFprobe: use system binaries if present, else download a static GPL build into ./bin
if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
  echo "Using system FFmpeg: $(ffmpeg -version | head -1)"
else
  echo "Downloading static FFmpeg (BtbN GPL build) into ./bin ..."
  mkdir -p bin
  ARCH="$(uname -m)"
  URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz"
  if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
    URL="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl.tar.xz"
  fi
  TMP="$(mktemp -d)"
  curl -L --fail --retry 3 "$URL" -o "$TMP/ffmpeg.tar.xz"
  tar -xJf "$TMP/ffmpeg.tar.xz" -C "$TMP"
  cp "$TMP"/ffmpeg-*/bin/ffmpeg "$TMP"/ffmpeg-*/bin/ffprobe bin/
  chmod +x bin/ffmpeg bin/ffprobe
  rm -rf "$TMP"
  echo "FFmpeg installed in ./bin"
fi

# 2) PyTorch: CPU wheels by default. For an NVIDIA GPU install CUDA wheels instead:
#    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
echo "Installing PyTorch (CPU build) and dependencies ..."
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt

# 3) Optional LPIPS for benchmark metrics (downloads AlexNet weights on first use)
pip install lpips || echo "LPIPS optional install failed; benchmarks will report LPIPS as unavailable"

# 4) Models (verified by SHA-256)
python scripts/download_models.py

echo
echo "Install complete. Verify:  . .venv/bin/activate && python main.py system"
echo "Start web UI:              python main.py serve --host 0.0.0.0 --port 8000"
echo "Then open http://<this-computer-ip>:8000 from a computer or Android browser on the same network."
