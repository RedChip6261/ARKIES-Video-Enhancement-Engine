#!/usr/bin/env bash
# Optional: build Anime4KCPP (CPU/OpenCL ACNet implementation of Anime4K) so AVEE can use it
# with `--anime4k` or use_anime4k=true. AVEE works without it. This step is NOT needed for
# the Real-ESRGAN pipeline and was not executed on the AVEE test host (no cmake / OpenCL there).
set -euo pipefail
echo "== Anime4KCPP source build (optional) =="
if ! command -v git >/dev/null 2>&1; then echo "git required"; exit 1; fi
if ! command -v cmake >/dev/null 2>&1; then
  echo "cmake not found. Install CMake 3.16+ (e.g. 'pip install cmake' or your package manager), then re-run."
  exit 1
fi
TMP="$(mktemp -d)"
git clone --depth 1 https://github.com/TianZerL/Anime4KCPP.git "$TMP/Anime4KCPP"
cd "$TMP/Anime4KCPP"
cmake -B build -DAC_BUILD_CLI=ON -DAC_BUILD_CORE=ON -DAC_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc 2>/dev/null || echo 2)"
BIN="$(find build -type f -name 'ac' -o -type f -name 'ac-cli' | head -1)"
if [ -z "$BIN" ]; then echo "Build finished but CLI binary not found; inspect $TMP/Anime4KCPP/build"; exit 1; fi
mkdir -p "$(pwd)/../../bin" 2>/dev/null || true
install -D "$BIN" "$OLDPWD/bin/ac" 2>/dev/null || cp "$BIN" ./ac
echo "Anime4KCPP CLI built: $BIN"
echo "Put it on PATH as 'ac' or set AVEE_ANIME4K_BIN=/path/to/ac, then enable Anime4K in AVEE."
echo "NOTE: verify with a short clip before production use; AVEE marks this backend as experimental."
