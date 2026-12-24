"""Hardware detection: CPU, RAM, GPU backends, encoders and device selection."""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from functools import lru_cache

import psutil

from config import ffmpeg_bin

_CACHE = None


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _torch_info() -> dict:
    try:
        import torch
    except Exception as e:  # pragma: no cover
        return {"error": str(e)}
    out = {"version": torch.__version__, "cuda": False, "mps": False, "fp16": False,
           "gpu_name": None, "vram_mb": 0}
    try:
        if torch.cuda.is_available():
            out["cuda"] = True
            props = torch.cuda.get_device_properties(0)
            out["gpu_name"] = props.name
            out["vram_mb"] = int(props.total_memory / (1024 * 1024))
            out["cuda_version"] = torch.version.cuda
    except Exception:
        out["cuda"] = False
    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            out["mps"] = True
            out["gpu_name"] = out["gpu_name"] or "Apple GPU (MPS)"
            out["fp16"] = True
    except Exception:
        pass
    out["fp16"] = out["fp16"] or out["cuda"]
    return out


def _encoders() -> dict:
    encs = {}
    try:
        r = subprocess.run([ffmpeg_bin(), "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20)
        text = r.stdout
    except Exception:
        return encs
    for name in ("libx264", "libx265", "libsvtav1", "h264_nvenc", "hevc_nvenc", "av1_nvenc",
                 "h264_qsv", "hevc_qsv", "h264_videotoolbox", "hevc_videotoolbox", "h264_amf", "hevc_amf", "aac"):
        encs[name] = bool(re.search(rf"\b{re.escape(name)}\b", text))
    return encs


def _vulkan_check() -> dict:
    """Check for a Vulkan loader and the optional Anime4KCPP binary. No Vulkan compute runtime is bundled."""
    libs = []
    for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib/libvulkan.so.1",
              "/usr/local/lib/libvulkan.so.1", "/usr/lib/aarch64-linux-gnu/libvulkan.so.1"):
        if os.path.exists(p):
            libs.append(p)
    tools = {n: shutil.which(n) for n in ("vulkaninfo", "ac", "Anime4KCPP", "ac-cli")}
    return {"vulkan_loader": bool(libs), "loader_paths": libs, "tools": {k: bool(v) for k, v in tools.items()},
            "ncnn_vulkan": False,
            "note": "NCNN Vulkan and Anime4K GPU shaders need a Vulkan capable GPU. Not present on this host."}


def _anime4k_available() -> bool:
    return bool(shutil.which("ac") or shutil.which("Anime4KCPP") or shutil.which("anime4k-cli")
                or os.environ.get("AVEE_ANIME4K_BIN"))


@lru_cache(maxsize=1)
def detect_hardware() -> dict:
    cpu_logical = psutil.cpu_count(logical=True) or 1
    cpu_physical = psutil.cpu_count(logical=False) or cpu_logical
    vm = psutil.virtual_memory()
    t = _torch_info()
    encs = _encoders()
    vk = _vulkan_check()
    best = "cpu"
    if t.get("cuda"):
        best = "cuda"
    elif t.get("mps"):
        best = "mps"
    try:
        import onnxruntime as ort
        ort_providers = ort.get_available_providers()
    except Exception:
        ort_providers = []
    info = {
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                     "python": platform.python_version()},
        "cpu": {"name": _cpu_name(), "logical_cores": cpu_logical, "physical_cores": cpu_physical},
        "ram": {"total_mb": int(vm.total / 1048576), "available_mb": int(vm.available / 1048576)},
        "torch": t,
        "gpu_available_for_torch": bool(t.get("cuda") or t.get("mps")),
        "best_device": best,
        "vulkan": vk,
        "onnxruntime": {"providers": ort_providers},
        "anime4k_external": _anime4k_available(),
        "encoders": encs,
        "recommended_encode_preset": "medium" if best == "cpu" else "fast",
    }
    return info


def refresh_hardware() -> dict:
    detect_hardware.cache_clear()
    return detect_hardware()


def resolve_torch_device(pref: str = "auto"):
    import torch
    hw = detect_hardware()
    if pref == "cuda" and hw["torch"].get("cuda"):
        return torch.device("cuda")
    if pref == "mps" and hw["torch"].get("mps"):
        return torch.device("mps")
    return torch.device("cpu")


def configure_threads(threads: int = 0) -> int:
    import torch
    hw = detect_hardware()
    n = int(threads) if threads and threads > 0 else int(hw["cpu"]["logical_cores"])
    n = max(1, min(n, 64))
    try:
        torch.set_num_threads(n)
    except Exception:
        pass
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    return n


def pick_hw_encoder(codec: str, hw: dict | None = None) -> tuple[str, str]:
    """Return (encoder_name, note). Falls back to software encoders; never silently changes codec family."""
    hw = hw or detect_hardware()
    encs = hw.get("encoders", {})
    codec = (codec or "h264").lower()
    table = {
        "h264": [("h264_nvenc", hw["torch"].get("cuda")), ("h264_videotoolbox", hw["torch"].get("mps")),
                 ("h264_qsv", False), ("libx264", True)],
        "h265": [("hevc_nvenc", hw["torch"].get("cuda")), ("hevc_videotoolbox", hw["torch"].get("mps")),
                 ("hevc_qsv", False), ("libx265", True)],
        "av1": [("av1_nvenc", hw["torch"].get("cuda")), ("libsvtav1", True)],
    }
    for name, allowed in table.get(codec, table["h264"]):
        if encs.get(name) and allowed:
            return name, "hardware" if "lib" not in name else "software"
    return ("libx264" if codec == "h264" else "libx265"), "software fallback"


def memory_snapshot() -> dict:
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    rss = proc.memory_info().rss / 1048576.0
    vram = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            vram = torch.cuda.max_memory_allocated() / 1048576.0
    except Exception:
        pass
    return {"rss_mb": round(rss, 1), "vram_mb": round(vram, 1),
            "system_available_mb": round(vm.available / 1048576.0, 1),
            "system_percent": round(vm.percent, 1)}


if __name__ == "__main__":
    import json
    print(json.dumps(detect_hardware(), indent=2))
