"""Optional Anime4K backend through an installed Anime4KCPP CLI ('ac').

Evaluation result (AVEE V1):
  * Anime4K v4 / v3.2 (bloc97/Anime4K) are GPU GLSL shaders for mpv/MPC. They need a GPU shader host.
  * Anime4KCPP provides a CPU/OpenCL ACNet implementation, but publishes Windows binaries only.
    Linux/macOS need a source build (scripts/install_anime4k.sh).
  * AVEE never fakes Anime4K. If the user enables it and no Anime4KCPP binary is found, AVEE reports an error.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2


def find_anime4k_binary() -> str | None:
    env = os.environ.get("AVEE_ANIME4K_BIN")
    if env and Path(env).exists():
        return env
    for name in ("ac", "Anime4KCPP", "Anime4KCPP_CLI", "anime4k-cli"):
        p = shutil.which(name)
        if p:
            return p
    return None


class Anime4KUnavailable(RuntimeError):
    pass


class Anime4KBackend:
    """Frame-level Anime4K upscale via the external Anime4KCPP CLI.

    This wrapper is implemented but was NOT executed on the AVEE test host (no Anime4KCPP binary
    and no GPU). It is marked experimental until verified on a host with Anime4KCPP installed.
    """

    def __init__(self, filter_name: str = "acnet", extra_args: list[str] | None = None):
        self.binary = find_anime4k_binary()
        self.filter_name = filter_name
        self.extra_args = extra_args or []
        if not self.binary:
            raise Anime4KUnavailable(
                "Anime4K requested but Anime4KCPP CLI ('ac') was not found. Install Anime4KCPP "
                "(see scripts/install_anime4k.sh) or set AVEE_ANIME4K_BIN. AVEE will not substitute a different method.")

    @staticmethod
    def available() -> bool:
        return find_anime4k_binary() is not None

    def upscale(self, frame_bgr, zoom_factor: float) -> "cv2.Mat":
        with tempfile.TemporaryDirectory(prefix="avee_a4k_") as td:
            src = Path(td) / "in.png"
            dst = Path(td) / "out.png"
            cv2.imwrite(str(src), frame_bgr)
            cmd = [self.binary, "-i", str(src), "-o", str(dst), "--filter", self.filter_name,
                   "--zoom-factor", f"{zoom_factor:.4f}", *self.extra_args]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode != 0 or not dst.exists():
                raise RuntimeError(f"Anime4KCPP failed: {r.stderr.strip()[:300]}")
            return cv2.imread(str(dst), cv2.IMREAD_COLOR)
