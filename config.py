"""AVEE configuration: paths, modes, settings and plan resolution."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
WEIGHTS_DIR = MODELS_DIR / "weights"
FACE_DIR = MODELS_DIR / "face"
PROFILES_DIR = ROOT / "profiles"
FRONTEND_DIR = ROOT / "frontend"
OUTPUT_DIR = ROOT / "output"
BIN_DIR = ROOT / "bin"
DOCS_DIR = ROOT / "docs"
STATE_DIR = ROOT / "avee_state"

VERSION = "1.0.0"
APP_NAME = "ARKIES Video Enhancement Engine"

for _d in (OUTPUT_DIR, STATE_DIR, WEIGHTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Short-side targets for standard output resolutions (portrait, landscape and square).
TARGET_SHORT_SIDE = {"1080p": 1080, "1440p": 1440, "4K": 2160, "4k": 2160}
TARGET_LABELS = {"1080p": "1080p", "1440p": "1440p", "4K": "4K"}
TARGET_FPS_OPTIONS = (24, 30, 48, 60)


def _find_bin(name: str) -> str:
    """Locate a binary: env override, project bin/, then PATH."""
    env = os.environ.get(f"AVEE_{name.upper()}")
    if env and Path(env).exists():
        return env
    local = BIN_DIR / name
    if local.exists():
        return str(local)
    w = shutil.which(name)
    return w or name


def ffmpeg_bin() -> str:
    return _find_bin("ffmpeg")


def ffprobe_bin() -> str:
    return _find_bin("ffprobe")


# Processing modes requested by the ARKIES production brief.
MODES = {
    "fast": {
        "label": "Level 1 - Fast",
        "summary": "540p to 1080p. Lowest compute and memory use.",
        "target": "1080p",
        "rest": 0.45, "detail": 0.40, "temporal": 0.35, "refine": 0.45, "finish": 0.45,
        "grain": 0.0, "grade": 0.0, "max_passes": 1, "segment_frames": 24,
    },
    "balanced": {
        "label": "Level 2 - Balanced",
        "summary": "720p to 1080p. Balanced quality and speed.",
        "target": "1080p",
        "rest": 0.55, "detail": 0.55, "temporal": 0.60, "refine": 0.65, "finish": 0.60,
        "grain": 0.0, "grade": 0.0, "max_passes": 1, "segment_frames": 24,
    },
    "ultra": {
        "label": "Level 3 - Ultra Detail",
        "summary": "480p to 1080p. Strong restoration and AI reconstruction.",
        "target": "1080p",
        "rest": 0.80, "detail": 0.80, "temporal": 0.80, "refine": 0.85, "finish": 0.75,
        "grain": 0.0, "grade": 0.0, "max_passes": 1, "segment_frames": 24,
    },
    "cinematic4k": {
        "label": "Level 4 - Cinematic 4K",
        "summary": "720p or higher to 4K. Strong SR plus temporal consistency.",
        "target": "4K",
        "rest": 0.65, "detail": 0.70, "temporal": 0.85, "refine": 0.80, "finish": 0.80,
        "grain": 0.20, "grade": 0.25, "max_passes": 2, "segment_frames": 12,
    },
    "maximum": {
        "label": "Level 5 - Maximum Restoration",
        "summary": "Severely compressed or low resolution sources. Heavy restoration.",
        "target": "1080p",
        "rest": 1.00, "detail": 0.90, "temporal": 0.90, "refine": 0.90, "finish": 0.80,
        "grain": 0.15, "grade": 0.10, "max_passes": 2, "segment_frames": 24,
    },
    "custom": {
        "label": "Custom",
        "summary": "All parameters are taken from the user settings.",
        "target": "1080p",
        "rest": 0.60, "detail": 0.60, "temporal": 0.60, "refine": 0.60, "finish": 0.60,
        "grain": 0.0, "grade": 0.0, "max_passes": 2, "segment_frames": 24,
    },
}

PROFILE_FILES = {
    "arkies_anime": "arkies_anime.json",
    "anime_general": "anime_general.json",
    "realistic": "realistic.json",
    "mixed": "mixed.json",
}


def load_profile(name: str) -> dict:
    """Load a content profile JSON from profiles/."""
    key = name if name in PROFILE_FILES else {
        "anime": "arkies_anime", "cel": "arkies_anime", "2.5d": "arkies_anime",
        "auto": "arkies_anime", "cel_animation": "arkies_anime",
        "anime_general": "anime_general", "realistic": "realistic", "mixed": "mixed",
        "arkies": "arkies_anime",
    }.get(name, "arkies_anime")
    path = PROFILES_DIR / PROFILE_FILES[key]
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["_key"] = key
    return data


@dataclass
class Settings:
    """All user-adjustable settings for one enhancement job."""

    input_path: str = ""
    output_path: str = ""
    job_id: str = ""
    mode: str = "balanced"              # fast | balanced | ultra | cinematic4k | maximum | custom
    profile: str = "auto"               # auto | arkies_anime | anime_general | realistic | mixed
    content_override: str = "auto"      # force content class: auto | anime | cel | realistic | mixed
    output_res: str = ""                # "" -> mode default; 1080p | 1440p | 4K | custom (target_width/height)
    target_width: int = 0               # used only when output_res == "custom"
    target_height: int = 0
    target_fps: float = 0.0             # 0 = keep source fps; 24 | 30 | 48 | 60

    # Per-operation strengths (0..1). Negative = use mode default.
    denoise: float = -1.0
    deblock: float = -1.0
    deband: float = -1.0
    deblur: float = -1.0
    detail: float = -1.0
    sharpen: float = -1.0
    temporal: float = -1.0
    refine: float = -1.0
    contrast: float = -1.0
    color: float = -1.0                 # cinematic grade + saturation
    grain: float = -1.0

    # Stage switches.
    use_restoration: bool = True
    use_temporal: bool = True
    use_refinement: bool = True
    use_finishing: bool = True
    use_interpolation: bool = False
    interpolate_model: str = "rife49"
    use_anime4k: bool = False           # optional external Anime4KCPP backend
    subtitle_protect: bool = True

    # Hardware / performance.
    device: str = "auto"                # auto | cpu | cuda | mps | vulkan
    tile_size: int = 0                  # 0 = auto
    tile_overlap: int = 16
    fp16: bool = True
    segment_frames: int = 0             # 0 = mode default
    cpu_threads: int = 0                # 0 = auto
    max_memory_mb: int = 0              # 0 = auto (percentage of RAM)

    # Audio / subtitles / container.
    keep_audio: bool = True
    keep_subtitles: bool = True
    subtitle_files: list = field(default_factory=list)
    subtitle_lang: str = "te"
    codec: str = "h264"                 # h264 | h265 | av1
    crf: float = 16.0
    encode_preset: str = "medium"
    audio_bitrate: str = "256k"

    # Job control.
    resume: bool = True
    qc_enabled: bool = True
    qc_retries: int = 2
    keep_temp: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (d or {}).items() if k in known})


def output_dimensions(src_w: int, src_h: int, res: str, custom_w: int = 0, custom_h: int = 0):
    """Return even (width, height) for the requested output resolution.

    Standard targets scale the short side to 1080/1440/2160 and keep the aspect ratio.
    Exact standard frames (16:9, 9:16, 1:1, 4:3) snap to standard dimensions.
    """
    if res == "custom" and custom_w > 0 and custom_h > 0:
        w, h = int(custom_w), int(custom_h)
        return (w + w % 2, h + h % 2)
    key = "4K" if str(res).lower() == "4k" else str(res)
    short = TARGET_SHORT_SIDE.get(key, 1080)
    aspect = src_w / float(src_h)
    table = {
        (16 / 9, short): (int(round(short * 16 / 9)), short),
        (9 / 16, short): (short, int(round(short * 16 / 9))),
        (1.0, short): (short, short),
        (4 / 3, short): (int(round(short * 4 / 3)), short),
        (3 / 4, short): (short, int(round(short * 4 / 3))),
    }
    for (a, s), dims in table.items():
        if abs(aspect - a) < 0.02 and short == s:
            w, h = dims
            return (w + w % 2, h + h % 2)
    if src_w >= src_h:
        h = short
        w = int(round(short * aspect))
    else:
        w = short
        h = int(round(short / aspect))
    return (w + w % 2, h + h % 2)


def _pick(val: float, default: float) -> float:
    return float(val) if val is not None and val >= 0 else float(default)


def resolve_plan(settings: Settings, analysis: dict, hw: dict) -> dict:
    """Turn settings + analysis + hardware into a concrete processing plan."""
    mode_key = settings.mode if settings.mode in MODES else "balanced"
    mode = MODES[mode_key]
    info = analysis["video"]
    src_w, src_h = int(info["width"]), int(info["height"])

    # Content class and profile.
    if settings.content_override and settings.content_override != "auto":
        content_class = settings.content_override
        content_conf = 1.0
    else:
        content_class = analysis["content"]["class"]
        content_conf = analysis["content"]["confidence"]

    if settings.profile and settings.profile != "auto":
        prof = load_profile(settings.profile)
    elif content_class == "realistic":
        prof = load_profile("realistic")
    elif content_class == "mixed":
        prof = load_profile("mixed")
    else:
        prof = load_profile("arkies_anime")
    prof_name = prof["_key"]

    # Output resolution.
    res = settings.output_res or mode["target"]
    out_w, out_h = output_dimensions(src_w, src_h, res, settings.target_width, settings.target_height)
    scale_x = out_w / float(src_w)
    scale_y = out_h / float(src_h)

    # Interpolation.
    src_fps = float(info.get("fps") or 24.0)
    target_fps = float(settings.target_fps or 0.0)
    interpolate = bool(settings.use_interpolation and target_fps > 0 and abs(target_fps - src_fps) > 0.01)
    if interpolate:
        out_fps = target_fps
    else:
        out_fps = src_fps

    has_gpu = hw.get("best_device") in ("cuda", "mps")
    is_anime = prof_name in ("arkies_anime", "anime_general") or content_class in ("anime", "cel")

    # Model selection.
    if is_anime:
        if mode_key in ("ultra", "maximum") and has_gpu:
            sr_model = "RealESRGAN_x4plus_anime_6B"
        else:
            sr_model = "realesr-animevideov3"
    else:
        sr_model = "RealESRGAN_x2plus" if max(scale_x, scale_y) <= 2.05 else "RealESRGAN_x4plus"

    from model_manager import MODELS
    model_scale = MODELS[sr_model]["scale"]
    needed = max(scale_x, scale_y)
    passes = 1
    while model_scale ** passes * 1.001 < needed and passes < mode["max_passes"]:
        passes += 1
    passes = min(passes, 2)

    # Stage strengths.
    p = prof["stages"]
    rest_w = mode["rest"] * prof.get("restoration_scale", 1.0)
    detail_w = mode["detail"] * prof.get("detail_scale", 1.0)
    temporal_w = mode["temporal"] * prof.get("temporal_scale", 1.0)
    refine_w = mode["refine"] * prof.get("refine_scale", 1.0)
    finish_w = mode["finish"] * prof.get("finish_scale", 1.0)

    denoise = _pick(settings.denoise, rest_w * p["restoration"]["denoise"])
    deblock = _pick(settings.deblock, rest_w * p["restoration"]["deblock"])
    deband = _pick(settings.deband, rest_w * p["restoration"]["deband"])
    deblur = _pick(settings.deblur, rest_w * p["restoration"]["deblur"])
    detail = _pick(settings.detail, detail_w)
    sharpen = _pick(settings.sharpen, finish_w * p["finishing"]["sharpen"])
    temporal = _pick(settings.temporal, temporal_w)
    refine = _pick(settings.refine, refine_w)
    contrast = _pick(settings.contrast, finish_w * p["finishing"]["contrast"])
    color = _pick(settings.color, max(mode["grade"], finish_w * p["finishing"]["grade"]))
    grain = _pick(settings.grain, max(mode["grain"], finish_w * p["finishing"]["grain"]))

    if not settings.use_restoration:
        denoise = deblock = deband = deblur = 0.0
    if not settings.use_temporal:
        temporal = 0.0
    if not settings.use_refinement:
        refine = 0.0
    if not settings.use_finishing:
        sharpen = contrast = color = grain = 0.0

    # Hardware-aware tiling and threads.
    device = settings.device if settings.device in ("cpu", "cuda", "mps") else hw.get("best_device", "cpu")
    if device in ("cuda", "mps") and not hw.get("gpu_available_for_torch", False):
        device = "cpu"
    if settings.tile_size > 0:
        tile = int(settings.tile_size)
    elif device == "cpu":
        tile = 256 if src_w * src_h <= 700_000 else 192
    else:
        tile = 512
    overlap = max(8, int(settings.tile_overlap))

    seg = int(settings.segment_frames or mode["segment_frames"])

    segment_frames_note = ""
    plan = {
        "mode": mode_key,
        "mode_label": mode["label"],
        "profile": prof_name,
        "profile_label": prof.get("label", prof_name),
        "content_class": content_class,
        "content_confidence": round(float(content_conf), 3),
        "is_anime": bool(is_anime),
        "src": {"width": src_w, "height": src_h, "fps": src_fps, "aspect": round(src_w / src_h, 4)},
        "target": {"width": out_w, "height": out_h, "resolution": res if res != "custom" else f"{out_w}x{out_h}",
                   "fps": out_fps, "scale_x": round(scale_x, 4), "scale_y": round(scale_y, 4)},
        "sr": {"model": sr_model, "native_scale": model_scale, "passes": passes,
               "downscale": float(scale_x / (model_scale ** passes)) if scale_x <= model_scale ** passes else 0.0,
               "tile_size": tile, "overlap": overlap, "device": device,
               "fp16": bool(settings.fp16 and device in ("cuda", "mps")),
               "backend": "pytorch"},
        "interpolation": {"enabled": interpolate, "model": settings.interpolate_model,
                          "src_fps": src_fps, "target_fps": out_fps,
                          "ratio": round(out_fps / src_fps, 4)},
        "anime4k": {"enabled": bool(settings.use_anime4k), "available": False},
        "stages": {
            "restoration": {"denoise": round(denoise, 4), "deblock": round(deblock, 4),
                            "deband": round(deband, 4), "deblur": round(deblur, 4),
                            "chroma_fix": round(rest_w * p["restoration"].get("chroma_fix", 0.3), 4),
                            "texture_keep": round(p["restoration"].get("texture_keep", 0.6), 4)},
            "detail": {"strength": round(detail, 4),
                       "edge_radius": p["detail"].get("edge_radius", 1.0),
                       "protect_flat": p["detail"].get("protect_flat", 0.6)},
            "temporal": {"strength": round(temporal, 4),
                         "flicker": round(temporal * p["temporal"].get("flicker", 0.5), 4),
                         "motion_aware": bool(p["temporal"].get("motion_aware", True)),
                         "scene_cut_threshold": p["temporal"].get("scene_cut_threshold", 0.32)},
            "refinement": {"strength": round(refine, 4),
                           "outline": p["refinement"].get("outline", 0.6),
                           "flat_protect": p["refinement"].get("flat_protect", 0.7),
                           "skin_protect": p["refinement"].get("skin_protect", 0.6),
                           "highlight_protect": p["refinement"].get("highlight_protect", 0.5)},
            "finishing": {"sharpen": round(sharpen, 4), "contrast": round(contrast, 4),
                          "color": round(color, 4), "grain": round(grain, 4),
                          "shadow_lift": round(finish_w * p["finishing"].get("shadow_lift", 0.2), 4),
                          "highlight_rolloff": round(finish_w * p["finishing"].get("highlight_rolloff", 0.35), 4),
                          "saturation": round(finish_w * p["finishing"].get("saturation", 0.15), 4)},
        },
        "subtitle_protect": bool(settings.subtitle_protect),
        "segment_frames": seg,
        "codec": settings.codec,
        "crf": float(settings.crf),
        "output_fps": out_fps,
        "source_fps": src_fps,
    }

    if settings.max_memory_mb > 0:
        plan["sr"]["tile_size"] = min(plan["sr"]["tile_size"], 192)

    # Estimated time: measured SRVGG CPU throughput is about 18-20 us/input-pixel for x4 on 2 cores.
    est = estimate_time(plan, analysis, hw)
    plan["estimate"] = est
    return plan


# Measured steady-state throughput (input pixels per second per SR model) by device class.
# CPU numbers were measured on a 2-core x86-64 container with PyTorch 2.16 (see benchmarks/).
THROUGHPUT_PX_PER_S = {
    "cpu": {"realesr-animevideov3": 50_000, "RealESRGAN_x4plus_anime_6B": 7_000,
            "RealESRGAN_x4plus": 1_800, "RealESRGAN_x2plus": 2_000},
    "gpu": {"realesr-animevideov3": 1_500_000, "RealESRGAN_x4plus_anime_6B": 180_000,
            "RealESRGAN_x4plus": 90_000, "RealESRGAN_x2plus": 100_000},
}


def estimate_time(plan: dict, analysis: dict, hw: dict) -> dict:
    """Rough processing time estimate in seconds (wide error bars on CPU)."""
    vid = analysis["video"]
    frames = int(vid.get("nb_frames") or 0)
    if frames <= 0:
        frames = int(round(float(vid.get("duration") or 0) * plan["source_fps"]))
    px = plan["src"]["width"] * plan["src"]["height"]
    dev = "gpu" if plan["sr"]["device"] in ("cuda", "mps") else "cpu"
    thr = THROUGHPUT_PX_PER_S[dev].get(plan["sr"]["model"], 30_000)
    sr_s = px / float(thr) * plan["sr"]["passes"]
    # CPU core scaling (measured table is for 2 threads).
    cores = max(1, int(hw.get("cpu", {}).get("logical_cores", 2)))
    if dev == "cpu" and cores != 2:
        sr_s *= 2.0 / max(1, min(cores, 16))
    stage_overhead = 0.12 if dev == "gpu" else 0.35
    per_frame = sr_s * (1.0 + stage_overhead)
    total = per_frame * frames * (plan["target"]["fps"] / plan["source_fps"])
    return {
        "frames": frames,
        "seconds_per_frame": round(per_frame, 3),
        "total_seconds": round(total, 1),
        "method": "throughput table measured on AVEE reference hardware; rough estimate only",
    }
