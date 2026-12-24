#!/usr/bin/env bash
# AVEE V1 installer for macOS (Intel and Apple Silicon).
# Uses Apple Metal (MPS) in PyTorch automatically when available.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== AVEE V1 install (macOS) =="

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then echo "Python 3.10+ is required (brew install python)"; exit 1; fi
"$PY" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip >/dev/null

if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
  echo "Using system FFmpeg: $(ffmpeg -version | head -1)"
else
  if command -v brew >/dev/null 2>&1; then
    echo "Installing FFmpeg with Homebrew ..."
    brew install ffmpeg
  else
    echo "FFmpeg is missing. Install Homebrew (https://brew.sh) then run: brew install ffmpeg"
    echo "Or download static builds from https://evermeet.cx/ffmpeg/ and put ffmpeg + ffprobe in ./bin"
    exit 1
  fi
fi

echo "Installing PyTorch and dependencies ..."
pip install torch torchvision
pip install -r requirements.txt
pip install lpips || echo "LPIPS optional install failed; benchmarks will report LPIPS as unavailable"

python scripts/download_models.py

echo
echo "Install complete. Verify:  . .venv/bin/activate && python main.py system"
echo "Start web UI:              python main.py serve --host 0.0.0.0 --port 8000"
