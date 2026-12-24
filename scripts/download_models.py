#!/usr/bin/env python3
"""Download and verify all AVEE models (official pretrained weights).

Usage:  python scripts/download_models.py [--models name1,name2] [--verify-only]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model_manager import MODELS, download_all, ensure_model, status, verify_model, write_manifest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="Comma separated model names (default: all)")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    write_manifest()
    if a.verify_only:
        ok_all = True
        ms = status()
        for name, m in ms["models"].items():
            print(f"[{'OK' if m['available'] else 'FAIL'}] {name:<30} {m['state']}  ({m['source']})")
            ok_all = ok_all and m["available"]
        print("face cascades:", ms["face_cascades"])
        return 0 if ok_all else 1

    names = [n.strip() for n in a.models.split(",") if n.strip()] or list(MODELS)
    rc = 0
    for name in names:
        if name not in MODELS:
            print(f"Unknown model: {name}")
            rc = 2
            continue

        def cb(done, total, speed, _n=name):
            pct = 100.0 * done / total if total else 0.0
            print(f"\r  {_n}: {pct:5.1f}%  {speed / 1e6:5.1f} MB/s", end="", flush=True)

        try:
            ensure_model(name, progress_cb=cb)
            ok, msg = verify_model(name)
            print(f"\r  {name}: {msg}  sha256 OK  " + " " * 20)
            if not ok:
                rc = 1
        except Exception as e:
            print(f"\n  {name}: ERROR {e}")
            rc = 1
    # Face detector (YuNet) for face protection masks.
    try:
        from model_manager import ensure_face_cascades
        print("  face detector:", ensure_face_cascades() or "download failed")
    except Exception as e:
        print("  face detector: ERROR", e)
    return rc


if __name__ == "__main__":
    sys.exit(main())
