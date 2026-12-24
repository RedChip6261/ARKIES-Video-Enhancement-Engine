#!/usr/bin/env bash
# ARKIES AVEE V1 desktop launcher for macOS. Double-click in Finder.
cd "$(dirname "$0")/../.."
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="${PYTHON:-python3}"
fi
exec "$PY" app/desktop/avee_launcher.py "$@"
