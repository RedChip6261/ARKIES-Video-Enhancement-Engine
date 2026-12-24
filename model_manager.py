"""Model registry, verified download and persistent model cache."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from config import MODELS_DIR, WEIGHTS_DIR

REGISTRY_FILE = MODELS_DIR / "manifest.json"

# SHA-256 values below were computed from the files downloaded during AVEE development.
MODELS = {
    "realesr-animevideov3": {
        "file": "realesr-animevideov3.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        "sha256": "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        "size": 2504012,
        "arch": "srvgg",
        "scale": 4, "num_feat": 64, "num_conv": 16,
        "role": "super_resolution",
        "license": "BSD-3-Clause (Real-ESRGAN, xinntao)",
        "source": "xinntao/Real-ESRGAN v0.2.5.0 (official pretrained weights)",
        "runtime": "pytorch",
        "description": "Compact anime video super-resolution model (Real-ESRGAN anime video v3).",
    },
    "RealESRGAN_x4plus_anime_6B": {
        "file": "RealESRGAN_x4plus_anime_6B.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "sha256": "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
        "size": 17938799,
        "arch": "rrdbnet",
        "scale": 4, "num_feat": 64, "num_block": 6, "num_grow_ch": 32,
        "role": "super_resolution",
        "license": "BSD-3-Clause (Real-ESRGAN, xinntao)",
        "source": "xinntao/Real-ESRGAN v0.2.2.4 (official pretrained weights)",
        "runtime": "pytorch",
        "description": "Higher quality RRDB anime model. About 7x slower than animevideov3 on CPU.",
    },
    "RealESRGAN_x4plus": {
        "file": "RealESRGAN_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "size": 67040989,
        "arch": "rrdbnet",
        "scale": 4, "num_feat": 64, "num_block": 23, "num_grow_ch": 32,
        "role": "super_resolution",
        "license": "BSD-3-Clause (Real-ESRGAN, xinntao)",
        "source": "xinntao/Real-ESRGAN v0.1.0 (official pretrained weights)",
        "runtime": "pytorch",
        "description": "General purpose Real-ESRGAN x4 model for realistic video.",
    },
    "RealESRGAN_x2plus": {
        "file": "RealESRGAN_x2plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
        "size": 67061725,
        "arch": "rrdbnet",
        "scale": 2, "num_feat": 64, "num_block": 23, "num_grow_ch": 32,
        "role": "super_resolution",
        "license": "BSD-3-Clause (Real-ESRGAN, xinntao)",
        "source": "xinntao/Real-ESRGAN v0.2.1 (official pretrained weights)",
        "runtime": "pytorch",
        "description": "General purpose Real-ESRGAN x2 model for realistic video.",
    },
    "rife49": {
        "file": "rife49.onnx",
        "url": "https://huggingface.co/yuvraj108c/rife-onnx/resolve/main/rife49_ensemble_True_scale_1_sim.onnx",
        "sha256": "76e4cef9ab42fa7dd4e8f6e4aba47462051e3faa969e4bca6479784fbab0ac6f",
        "size": 21458882,
        "arch": "rife-onnx",
        "scale": 1,
        "role": "frame_interpolation",
        "license": "MIT (RIFE, hzwer/ECCV2022-RIFE); ONNX conversion by yuvraj108c on Hugging Face",
        "source": "RIFE 4.9 ONNX export (community mirror, verified by SHA-256)",
        "runtime": "onnxruntime",
        "description": "RIFE 4.9 optical flow frame interpolation model (ONNX). Optional motion enhancement.",
    },
}

FACE_FILES = {
    "face_detection_yunet_2023mar.onnx": {
        "file": "face_detection_yunet_2023mar.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "size": 232589,
        "role": "face_detection",
        "license": "MIT (YuNet, OpenCV Zoo)",
        "description": "YuNet face detector (OpenCV FaceDetectorYN). Used for face protection masks.",
    },
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path(name: str) -> Path:
    return WEIGHTS_DIR / MODELS[name]["file"]


def face_path(name: str) -> Path:
    return MODELS_DIR / "face" / FACE_FILES[name]["file"]


def verify_model(name: str) -> tuple[bool, str]:
    meta = MODELS[name]
    p = model_path(name)
    if not p.exists():
        return False, "missing"
    if p.stat().st_size != meta["size"]:
        return False, f"size mismatch ({p.stat().st_size} != {meta['size']})"
    digest = sha256_file(p)
    if digest != meta["sha256"]:
        return False, f"sha256 mismatch ({digest[:12]}... != {meta['sha256'][:12]}...)"
    return True, "verified"


def _download(url: str, dest: Path, expected_size: int, progress_cb=None) -> None:
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "AVEE/1.0 model downloader"}
    with requests.get(url, stream=True, timeout=60, headers=headers, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or expected_size or 0)
        done = 0
        t0 = time.time()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if progress_cb:
                    progress_cb(done, total, done / max(time.time() - t0, 1e-6))
    if expected_size and tmp.stat().st_size != expected_size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded size {tmp.stat().st_size} != expected {expected_size}")
    tmp.replace(dest)


def ensure_model(name: str, progress_cb=None, allow_download: bool = True) -> Path:
    """Verify a model file; download it when missing and verify again."""
    if name not in MODELS:
        raise KeyError(f"Unknown model: {name}")
    ok, msg = verify_model(name)
    if ok:
        return model_path(name)
    meta = MODELS[name]
    dest = model_path(name)
    if dest.exists():
        # Existing file is corrupt; remove it before a fresh download.
        dest.unlink()
    if not allow_download:
        raise FileNotFoundError(f"Model {name} is not available ({msg}) and downloads are disabled")
    _download(meta["url"], dest, meta["size"], progress_cb=progress_cb)
    ok, msg = verify_model(name)
    if not ok:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Model {name} failed verification after download: {msg}")
    return dest


def ensure_face_cascades(allow_download: bool = True) -> list[str]:
    paths = []
    for name, meta in FACE_FILES.items():
        dest = face_path(name)
        if not dest.exists() or sha256_file(dest) != meta["sha256"]:
            if not allow_download:
                continue
            _download(meta["url"], dest, int(meta.get("size") or 0))
        if dest.exists():
            paths.append(str(dest))
    return paths


def status() -> dict:
    """Model availability summary (no network access)."""
    out = {}
    for name, meta in MODELS.items():
        ok, msg = verify_model(name)
        out[name] = {
            "available": ok, "state": msg, "role": meta["role"], "arch": meta["arch"],
            "scale": meta["scale"], "license": meta["license"], "source": meta["source"],
            "size": meta["size"], "url": meta["url"], "description": meta["description"],
            "runtime": meta["runtime"],
        }
    faces = {name: face_path(name).exists() for name in FACE_FILES}
    return {"models": out, "face_cascades": faces,
            "anime4k": {
                "integrated": "external Anime4KCPP CLI (optional, detected at runtime)",
                "available": _anime4k_detect(),
                "note": "Anime4K v4 ships as GPU GLSL shaders (mpv/MPC). Anime4KCPP has no Linux release binary. "
                        "Install Anime4KCPP (ac) and enable use_anime4k to use it.",
            }}


def _anime4k_detect() -> bool:
    import os
    return bool(shutil.which("ac") or shutil.which("Anime4KCPP") or os.environ.get("AVEE_ANIME4K_BIN"))


def download_all(progress_cb=None, include_face: bool = True) -> dict:
    res = {}
    for name in MODELS:
        try:
            ensure_model(name, progress_cb=lambda d, t, s: progress_cb(name, d, t, s) if progress_cb else None)
            res[name] = "verified"
        except Exception as e:
            res[name] = f"error: {e}"
    if include_face:
        try:
            ensure_face_cascades()
        except Exception as e:
            res["face_cascades"] = f"error: {e}"
    return res


def write_manifest() -> Path:
    manifest = {
        "project": "AVEE V1",
        "note": "Official pretrained weights. Files are verified by SHA-256 before use.",
        "models": {k: {kk: vv for kk, vv in v.items()} for k, v in MODELS.items()},
        "face_cascades": FACE_FILES,
    }
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return REGISTRY_FILE
