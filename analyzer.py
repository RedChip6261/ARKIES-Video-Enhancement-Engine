"""Stage 0 - Intelligent video analysis (Agent 1).

Uses FFprobe for container/stream facts and OpenCV on sampled frames for
artifact, content, motion, face, subtitle and scene-transition analysis.
"""
from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from config import ffprobe_bin
from hardware import detect_hardware
from model_manager import face_path, ensure_face_cascades

_FACE_CACHE = {}


def get_face_detector():
    """OpenCV YuNet detector (official OpenCV Zoo model), created once per process."""
    if "det" in _FACE_CACHE:
        return _FACE_CACHE["det"]
    p = face_path("face_detection_yunet_2023mar.onnx")
    if not p.exists():
        try:
            ensure_face_cascades(allow_download=True)
        except Exception:
            pass
    det = None
    if p.exists() and hasattr(cv2, "FaceDetectorYN_create"):
        try:
            det = cv2.FaceDetectorYN_create(str(p), "", (320, 320), 0.6, 0.3, 5000)
        except Exception:
            det = None
    _FACE_CACHE["det"] = det
    return det


def detect_faces(frame_bgr: np.ndarray) -> list[dict]:
    """Detect faces with YuNet. Returns pixel boxes {x, y, w, h, score}."""
    det = get_face_detector()
    if det is None:
        return []
    h, w = frame_bgr.shape[:2]
    try:
        det.setInputSize((w, h))
        ok, faces = det.detect(frame_bgr)
    except Exception:
        return []
    out = []
    if faces is None:
        return out
    for f in faces:
        x, y, bw, bh = [float(v) for v in f[:4]]
        score = float(f[-1])
        if bw < 8 or bh < 8 or bw > w * 0.98:
            continue
        out.append({"x": int(max(0, x)), "y": int(max(0, y)), "w": int(bw), "h": int(bh), "score": round(score, 3)})
    return out


def probe_media(path: str) -> dict:
    """Return parsed FFprobe data for the file."""
    cmd = [ffprobe_bin(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr.strip()[:400]}")
    return json.loads(r.stdout)


def _parse_fps(val: str) -> float:
    try:
        f = Fraction(val)
        return float(f) if f > 0 else 0.0
    except Exception:
        return 0.0


def _stream_facts(probe: dict) -> dict:
    v = None
    audio = []
    subs = []
    for s in probe.get("streams", []):
        ct = s.get("codec_type")
        if ct == "video" and v is None:
            v = s
        elif ct == "audio":
            audio.append({
                "index": s.get("index"), "codec": s.get("codec_name"), "channels": s.get("channels"),
                "sample_rate": int(s.get("sample_rate") or 0), "bit_rate": int(s.get("bit_rate") or 0),
                "language": (s.get("tags") or {}).get("language", ""), "title": (s.get("tags") or {}).get("title", ""),
                "duration": float(s.get("duration") or 0),
            })
        elif ct == "subtitle":
            subs.append({"index": s.get("index"), "codec": s.get("codec_name"),
                         "language": (s.get("tags") or {}).get("language", ""),
                         "title": (s.get("tags") or {}).get("title", ""),
                         "width": s.get("width"), "height": s.get("height")})
    if v is None:
        raise RuntimeError("No video stream found")
    fmt = probe.get("format", {})
    fps = _parse_fps(v.get("avg_frame_rate", "0/0")) or _parse_fps(v.get("r_frame_rate", "0/0")) or 24.0
    w, h = int(v["width"]), int(v["height"])
    duration = float(v.get("duration") or fmt.get("duration") or 0)
    nb_frames = int(v.get("nb_frames") or 0)
    if nb_frames <= 0 and duration > 0:
        nb_frames = int(round(duration * fps))
    # Rotation metadata (phones).
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if rot in (90, -90, 270, -270):
        w, h = h, w
    short = min(w, h)
    quality_label = ("240p" if short <= 280 else "360p" if short <= 400 else "480p" if short <= 520 else
                     "540p" if short <= 600 else "720p" if short <= 760 else "1080p+" if short <= 1100 else "high")
    return {
        "video": {
            "width": w, "height": h, "fps": round(fps, 4), "codec": v.get("codec_name"),
            "profile": v.get("profile"), "pix_fmt": v.get("pix_fmt"), "bit_rate": int(v.get("bit_rate") or fmt.get("bit_rate") or 0),
            "duration": round(duration, 4), "nb_frames": nb_frames, "aspect_ratio": round(w / float(h), 4),
            "orientation": "vertical" if h > w * 1.05 else "horizontal" if w > h * 1.05 else "square",
            "short_side": short, "resolution_label": quality_label,
            "color_space": v.get("color_space", ""), "color_transfer": v.get("color_transfer", ""),
            "rotation": rot, "bitrate_mbps": round(int(v.get("bit_rate") or fmt.get("bit_rate") or 0) / 1e6, 3),
        },
        "audio": {"streams": audio, "has_audio": len(audio) > 0},
        "subtitles": {"streams": subs, "has_streams": len(subs) > 0},
        "format": {"format_name": fmt.get("format_name"), "size": int(fmt.get("size") or 0),
                   "bit_rate": int(fmt.get("bit_rate") or 0), "duration": round(float(fmt.get("duration") or duration), 4)},
    }


# ---------------------------------------------------------------- frame metrics

def _luma(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)


def blockiness_metric(gray_u8: np.ndarray) -> float:
    """Ratio of gradient energy on 8x8 block boundaries vs interior (JPEG/H.264 blocking)."""
    g = gray_u8.astype(np.float32)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    bx = dx[:, 7::8]
    by = dy[7::8, :]
    ix_mask = np.ones(dx.shape[1], dtype=bool)
    ix_mask[7::8] = False
    iy_mask = np.ones(dy.shape[0], dtype=bool)
    iy_mask[7::8] = False
    boundary = (bx.mean() + by.mean()) * 0.5
    interior = (dx[:, ix_mask].mean() + dy[iy_mask, :].mean()) * 0.5
    ratio = boundary / max(interior, 1e-3)
    return float(np.clip((ratio - 1.0) / 1.2, 0.0, 1.0))


def noise_metric(gray_u8: np.ndarray) -> float:
    """Robust high-frequency noise estimate in flat areas."""
    g = gray_u8.astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    mu = cv2.blur(g, (5, 5))
    var = cv2.blur(g * g, (5, 5)) - mu * mu
    flat = var < 9.0
    if flat.sum() < 0.02 * flat.size:
        flat = var < np.percentile(var, 20)
    sigma = float(np.median(np.abs(lap[flat]))) * 1.4826 / 6.0
    return float(np.clip(sigma / 6.0, 0.0, 1.0))


def sharpness_metric(gray_u8: np.ndarray) -> float:
    """Variance of Laplacian on luma (higher = sharper edges)."""
    return float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())


def banding_metric(gray_u8: np.ndarray) -> float:
    """Gradient stepping in smooth regions (color banding / low bit depth)."""
    g = gray_u8.astype(np.float32)
    mu = cv2.blur(g, (7, 7))
    var = cv2.blur(g * g, (7, 7)) - mu * mu
    smooth = var < 4.0
    if smooth.sum() < 100:
        return 0.0
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    zero_x = (dx == 0)[smooth[:, :-1]]
    zero_y = (dy == 0)[smooth[:-1, :]]
    z = float(np.concatenate([zero_x, zero_y]).mean()) if (zero_x.size + zero_y.size) else 0.0
    return float(np.clip((z - 0.55) / 0.45, 0.0, 1.0))


def content_metrics(frame_bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gf = gray.astype(np.float32)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_blur = cv2.GaussianBlur(mag, (3, 3), 0)
    flat_ratio = float((mag_blur < 12.0).mean())
    edges = cv2.Canny(gray, 60, 160) > 0
    edge_density = float(edges.mean())
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    sat_mean = float(sat.mean())
    color_flat = float(((mag_blur < 12.0) & (hsv[:, :, 1] > 45)).mean())
    mu = cv2.blur(gf, (5, 5))
    var = cv2.blur(gf * gf, (5, 5)) - mu * mu
    texture_ratio = float((np.sqrt(np.maximum(var, 0)) > 9.0).mean())
    # Edge sharpness: mean gradient magnitude on strong edge pixels, normalised by image size.
    strong = mag > np.percentile(mag, 97.0)
    edge_strength = float(mag[strong].mean()) if strong.any() else 0.0
    return {
        "flat_ratio": flat_ratio, "edge_density": edge_density, "saturation": sat_mean,
        "color_flat_ratio": color_flat, "texture_ratio": texture_ratio,
        "edge_strength": edge_strength, "sharpness": sharpness_metric(gray),
        "blockiness": blockiness_metric(gray), "noise": noise_metric(gray), "banding": banding_metric(gray),
    }


def classify_content(frames: list[np.ndarray]) -> dict:
    """Classify content as anime, cel, realistic or mixed from sampled frames."""
    vals = [content_metrics(f) for f in frames]
    if not vals:
        return {"class": "mixed", "confidence": 0.0, "scores": {}}
    avg = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    flat_n = float(np.clip(avg["flat_ratio"] / 0.70, 0, 1))
    color_flat_n = float(np.clip(avg["color_flat_ratio"] / 0.55, 0, 1))
    noise_n = float(np.clip(avg["noise"] / 0.5, 0, 1))
    texture_n = float(np.clip(avg["texture_ratio"] / 0.55, 0, 1))
    contrast_n = float(np.clip(avg["edge_strength"] / 120.0, 0, 1))

    anime_score = 0.38 * flat_n + 0.24 * color_flat_n + 0.20 * (1 - noise_n) + 0.18 * (1 - texture_n)
    realistic_score = 0.34 * texture_n + 0.24 * noise_n + 0.24 * (1 - flat_n) + 0.18 * (1 - contrast_n) * texture_n
    mixed_score = max(0.0, 1.0 - abs(anime_score - realistic_score)) * 0.5 + 0.25 * texture_n * flat_n

    cel_signal = (avg["flat_ratio"] > 0.50 and avg["noise"] < 0.22 and avg["color_flat_ratio"] > 0.25)
    if anime_score >= 0.60 and anime_score > realistic_score + 0.08:
        cls = "cel" if cel_signal else "anime"
        conf = float(np.clip(0.55 + (anime_score - realistic_score), 0.5, 0.98))
    elif realistic_score >= 0.55 and realistic_score > anime_score + 0.05:
        cls = "realistic"
        conf = float(np.clip(0.55 + (realistic_score - anime_score), 0.5, 0.98))
    else:
        cls = "mixed"
        conf = float(np.clip(0.45 + 0.3 * (1 - abs(anime_score - realistic_score)), 0.4, 0.85))
    return {
        "class": cls, "confidence": round(conf, 3),
        "scores": {"anime": round(anime_score, 3), "cel_signal": bool(cel_signal),
                   "realistic": round(realistic_score, 3), "mixed": round(mixed_score, 3)},
        "metrics": {k: round(v, 4) for k, v in avg.items()},
    }


def detect_subtitle_band(frame_bgr: np.ndarray) -> dict:
    """Detect a burned-in subtitle band in the bottom 40% of the frame."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    y0 = int(h * 0.58)
    roi = gray[y0:, :]
    edges = cv2.Canny(roi, 70, 180) > 0
    bright = roi > 190
    dark = roi < 45
    row_edges = edges.mean(axis=1)
    row_bright = bright.mean(axis=1)
    row_dark = dark.mean(axis=1)
    # Text rows: many thin edges, some very bright glyph pixels and/or a dark caption box.
    score = row_edges + 0.6 * np.minimum(row_bright * 8, 0.5) + 0.3 * np.minimum(row_dark * 4, 0.4)
    base = float(np.percentile(row_edges, 35) + 1e-4)
    thresh = max(base * 2.2, 0.030)
    active = np.where((row_edges > thresh) & (row_bright > 0.012))[0]
    if active.size < max(6, int(h * 0.012)):
        return {"detected": False, "band": None, "confidence": 0.0}
    # Group rows into runs and keep the strongest run near the bottom.
    runs = []
    start = prev = int(active[0])
    for r in active[1:]:
        r = int(r)
        if r - prev > 4:
            runs.append((start, prev))
            start = r
        prev = r
    runs.append((start, prev))
    best = max(runs, key=lambda ab: float(score[ab[0]:ab[1] + 1].sum()))
    pad = max(3, int(h * 0.008))
    ty0 = max(0, y0 + best[0] - pad)
    ty1 = min(h, y0 + best[1] + pad)
    band_h = ty1 - ty0
    if band_h < h * 0.02:
        return {"detected": False, "band": None, "confidence": 0.0}
    conf = float(np.clip(row_bright[best[0]:best[1] + 1].mean() * 10 + 0.4, 0.3, 0.95))
    return {"detected": True, "band": [round(ty0 / h, 4), round(ty1 / h, 4)],
            "band_pixels": [int(ty0), int(ty1)], "confidence": round(conf, 3),
            "x_range": [round(max(0.0, 0.02), 4), 0.98]}


def _flow_stats(prev_gray: np.ndarray, gray: np.ndarray) -> dict:
    scale = 480.0 / max(prev_gray.shape[1], 1)
    if scale < 1.0:
        a = cv2.resize(prev_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        b = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        a, b = prev_gray, gray
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow = dis.calc(a, b, None)
    mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
    w = max(a.shape[1], 1)
    mean_mag = float(mag.mean())
    fast = float((mag > 0.025 * w).mean())
    return {"mean_flow_px": round(mean_mag, 3), "mean_flow_norm": round(mean_mag / max(w, 1), 4),
            "fast_motion_ratio": round(fast, 4), "p95_flow_norm": round(float(np.percentile(mag, 95)) / max(w, 1), 4)}


def _hist_corr(a_gray: np.ndarray, b_gray: np.ndarray) -> float:
    ha = cv2.calcHist([a_gray], [0], None, [32], [0, 256]).ravel()
    hb = cv2.calcHist([b_gray], [0], None, [32], [0, 256]).ravel()
    ha /= max(ha.sum(), 1)
    hb /= max(hb.sum(), 1)
    return float(np.sqrt(ha * hb).sum())


def detect_scene_cut(prev_bgr: np.ndarray, cur_bgr: np.ndarray, threshold: float = 0.32) -> tuple[bool, float]:
    """Scene cut test from luma histogram intersection and mean absolute difference."""
    a = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
    small_a = cv2.resize(a, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    small_b = cv2.resize(b, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    mad = float(np.abs(small_a - small_b).mean()) / 255.0
    hc = _hist_corr(cv2.resize(a, (160, 90)), cv2.resize(b, (160, 90)))
    dist = 0.55 * mad + 0.45 * (1.0 - hc)
    return bool(dist > threshold), round(dist, 4)


def analyze_video(path: str, samples: int = 16, hw: dict | None = None) -> dict:
    """Full analysis of one video file. Returns a JSON-serialisable dict."""
    hw = hw or detect_hardware()
    probe = probe_media(path)
    facts = _stream_facts(probe)
    vid = facts["video"]
    n = max(1, int(vid["nb_frames"]))
    duration = max(float(vid["duration"]), 0.001)
    fps = float(vid["fps"])

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {path}")
    cap_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or n)
    n = cap_frames if 0 < cap_frames < n * 3 else n

    k = min(samples, n)
    idxs = sorted({int(round(i * (n - 1) / max(k - 1, 1))) for i in range(k)})
    frames = {}
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if ok and fr is not None:
            frames[idx] = fr
    # Consecutive-frame pairs for motion and cut analysis.
    pairs = []
    grays = {}
    for idx in idxs:
        nxt = idx + 1
        if nxt <= idxs[-1] + 1:
            gray = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
            grays[idx] = gray
    for idx in idxs:
        if idx + 1 not in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx + 1)
            ok, fr = cap.read()
            if ok and fr is not None:
                frames[idx + 1] = fr
    for idx in idxs:
        if idx + 1 in frames and idx in frames:
            pairs.append((idx, idx + 1))
    cap.release()

    ordered = [frames[i] for i in sorted(idxs) if i in frames]
    if not ordered:
        raise RuntimeError("Analysis failed: no frames decoded")

    content = classify_content(ordered)

    # Quality metrics averaged over sampled frames.
    mvals = [content_metrics(f) for f in ordered]
    block = float(np.mean([m["blockiness"] for m in mvals]))
    noise = float(np.mean([m["noise"] for m in mvals]))
    banding = float(np.mean([m["banding"] for m in mvals]))
    sharp = float(np.mean([m["sharpness"] for m in mvals]))
    edge_strength = float(np.mean([m["edge_strength"] for m in mvals]))
    # Resolution-normalised blur estimate: compare sharpness with the expected value for this height.
    expected = 60.0 * (vid["height"] / 360.0) ** 1.4
    blur = float(np.clip(1.0 - sharp / max(expected, 1.0), 0.0, 1.0))
    compression = float(np.clip(0.52 * block + 0.30 * noise + 0.18 * banding, 0.0, 1.0))
    quality_label = ("low" if compression < 0.2 else "medium" if compression < 0.45 else
                     "high" if compression < 0.7 else "severe")

    # Motion and scene cuts.
    flows = []
    cuts = []
    for a_i, b_i in pairs:
        flows.append(_flow_stats(grays[a_i], cv2.cvtColor(frames[b_i], cv2.COLOR_BGR2GRAY)))
        cut, dist = detect_scene_cut(frames[a_i], frames[b_i])
        if cut:
            cuts.append({"sample_frame": a_i, "approx_frame": int(round(a_i / n * (n - 1))), "distance": dist})
    motion = {
        "mean_flow_px": round(float(np.mean([f["mean_flow_px"] for f in flows])), 3) if flows else 0.0,
        "mean_flow_norm": round(float(np.mean([f["mean_flow_norm"] for f in flows])), 4) if flows else 0.0,
        "fast_motion_ratio": round(float(np.mean([f["fast_motion_ratio"] for f in flows])), 4) if flows else 0.0,
        "p95_flow_norm": round(float(np.mean([f["p95_flow_norm"] for f in flows])), 4) if flows else 0.0,
        "cut_count_sampled": len(cuts),
        "cut_rate_per_sec": round(len(cuts) / max(duration * (len(pairs) / max(n, 1)), 1e-6) * (len(pairs) / max(duration, 1e-6)), 3) if pairs else 0.0,
    }
    # Approximate total cuts from sampled cut density.
    est_cuts = int(round(len(cuts) / max(len(pairs), 1) * max(n - 1, 1))) if pairs else 0

    # Faces (YuNet).
    face_frames = 0
    max_faces = 0
    face_boxes = []
    face_area = []
    det_available = get_face_detector() is not None
    if det_available:
        for idx in sorted(idxs):
            if idx not in frames:
                continue
            fr = frames[idx]
            fh, fw = fr.shape[:2]
            scale = 960.0 / max(fw, fh)
            small = cv2.resize(fr, None, fx=min(1.0, scale), fy=min(1.0, scale), interpolation=cv2.INTER_AREA) if scale < 1.0 else fr
            dets = detect_faces(small)
            sh, sw = small.shape[:2]
            if len(dets):
                face_frames += 1
                max_faces = max(max_faces, len(dets))
                for d in dets:
                    face_boxes.append({"frame": int(idx), "x": int(d["x"] / sw * fw), "y": int(d["y"] / sh * fh),
                                       "w": int(d["w"] / sw * fw), "h": int(d["h"] / sh * fh), "score": d["score"]})
                    face_area.append(float(d["w"] * d["h"]) / float(sh * sw))
    faces = {
        "detector": "OpenCV YuNet (face_detection_yunet_2023mar.onnx)" if det_available else "unavailable",
        "sampled_frames": len(ordered), "frames_with_face": face_frames, "max_faces": max_faces,
        "face_frame_ratio": round(face_frames / max(len(ordered), 1), 3),
        "avg_face_area_ratio": round(float(np.mean(face_area)), 4) if face_area else 0.0,
        "boxes": face_boxes[:64],
    }

    # Burned-in subtitle band.
    bands = [detect_subtitle_band(f) for f in ordered]
    det = [b for b in bands if b["detected"]]
    if det:
        y0s = [b["band"][0] for b in det]
        y1s = [b["band"][1] for b in det]
        subtitle_band = {
            "detected": True, "band": [round(float(np.median(y0s)), 4), round(float(np.median(y1s)), 4)],
            "confidence": round(float(np.mean([b["confidence"] for b in det])), 3),
            "frames_with_band": len(det), "sampled_frames": len(ordered),
        }
    else:
        subtitle_band = {"detected": False, "band": None, "confidence": 0.0,
                         "frames_with_band": 0, "sampled_frames": len(ordered)}

    details = {
        "edge_density": round(float(np.mean([m["edge_density"] for m in mvals])), 4),
        "background_complexity": round(float(np.clip(np.mean([m["edge_density"] for m in mvals]) / 0.12, 0, 1)), 3),
        "edge_strength": round(edge_strength, 2),
        "texture_ratio": round(float(np.mean([m["texture_ratio"] for m in mvals])), 4),
        "saturation": round(float(np.mean([m["saturation"] for m in mvals])), 4),
    }

    result = {
        "input": str(Path(path).resolve()),
        "video": vid,
        "audio": facts["audio"],
        "subtitles": {**facts["subtitles"], "burned_in": subtitle_band},
        "format": facts["format"],
        "quality": {
            "blockiness": round(block, 4), "noise": round(noise, 4), "banding": round(banding, 4),
            "blur": round(blur, 4), "sharpness": round(sharp, 2), "edge_strength": round(edge_strength, 2),
            "compression": round(compression, 4), "compression_label": quality_label,
        },
        "content": content,
        "motion": motion,
        "scenes": {"estimated_cuts": est_cuts, "sampled_cuts": cuts},
        "faces": faces,
        "details": details,
        "hardware": hw,
        "sampled_frames": [int(i) for i in sorted(idxs)],
    }
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(analyze_video(sys.argv[1]), indent=2)[:6000])
