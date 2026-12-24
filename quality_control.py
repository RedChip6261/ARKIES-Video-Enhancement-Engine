"""Stage 9 - Multi-agent quality control (Agents 1-8 as deterministic modules).

Agent 1 Video Analysis        -> analyzer.py
Agent 2 Restoration           -> restoration.py
Agent 3 Super-Resolution      -> super_resolution.py
Agent 4 Temporal Consistency  -> temporal.py + QA flicker/ghosting checks
Agent 5 Anime Refinement      -> anime_refinement.py
Agent 6 Performance           -> scheduler timing/memory + QA throughput check
Agent 7 Quality Assurance     -> this module (metrics, flags, retry policy, final report)
Agent 8 Final Encoding        -> encoder.py + audio.py (mux + stream verification)
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from image_ops import flat_mask, gradient_mag, smooth_mask, subtitle_mask


def _small_gray(frame_bgr: np.ndarray, width: int = 480):
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, width / float(w))
    if scale < 1.0:
        small = cv2.resize(frame_bgr, (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32), small.astype(np.float32)


def _detail(gray: np.ndarray) -> np.ndarray:
    return gray - cv2.GaussianBlur(gray, (0, 0), 1.2)


def _lapvar(gray: np.ndarray) -> float:
    g = gray.astype(np.float32) if gray.dtype != np.float32 else gray
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


class FrameMonitor:
    """Collects per-frame QA metrics during processing (bounded memory, sampling for speed)."""

    def __init__(self, plan: dict, analysis: dict):
        self.plan = plan
        self.band = (analysis.get("subtitles", {}).get("burned_in") or {}).get("band")
        self.records = []
        self.state = {"prev_out": None, "prev_base": None}
        self.subtitle_ratio = []
        self.seam_x = []
        self.seam_y = []
        st = plan["sr"]
        self.tile_stride = max(1, int(st["tile_size"]) - int(st["overlap"])) * int(st["native_scale"])

    def _seam_ratio(self, frame_bgr: np.ndarray) -> tuple[float, float]:
        """Tile boundary test: gradient on the boundary vs the two columns/rows next to it.

        Only a local step (seam) raises this ratio; ordinary image edges raise both sides equally.
        """
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = g.shape
        stride = self.tile_stride
        rx, ry = 1.0, 1.0
        if stride > 8 and w > stride * 1.2:
            dx = np.abs(np.diff(g, axis=1))
            cols = [c for c in range(stride, w - 2, stride) if 6 <= c < dx.shape[1] - 6]
            if cols:
                boundary = float(dx[:, [c - 1 for c in cols]].mean())
                near = float(np.mean([dx[:, [c - 5, c - 4, c - 3, c + 1, c + 2, c + 3]].mean() for c in cols]))
                rx = boundary / (near + 0.5)
            else:
                rx = 1.0
        if stride > 8 and h > stride * 1.2:
            dy = np.abs(np.diff(g, axis=0))
            rows = [r for r in range(stride, h - 2, stride) if 6 <= r < dy.shape[0] - 6]
            if rows:
                boundary = float(dy[[r - 1 for r in rows], :].mean())
                near = float(np.mean([dy[[r - 5, r - 4, r - 3, r + 1, r + 2, r + 3], :].mean() for r in rows]))
                ry = boundary / (near + 0.5)
            else:
                ry = 1.0
        return float(min(rx, 4.0)), float(min(ry, 4.0))

    def _subtitle_ratio(self, out_bgr: np.ndarray, base_bgr: np.ndarray) -> float | None:
        if not self.band:
            return None
        h, w = out_bgr.shape[:2]
        if base_bgr.shape[:2] != (h, w):
            base_bgr = cv2.resize(base_bgr, (w, h), interpolation=cv2.INTER_AREA)
        y0, y1 = int(self.band[0] * h), int(self.band[1] * h)
        if y1 - y0 < 4:
            return None
        go = cv2.cvtColor(out_bgr[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        gb = cv2.cvtColor(base_bgr[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        eo = float(gradient_mag(go).mean())
        eb = float(gradient_mag(gb).mean()) + 1e-3
        return eo / eb

    def update(self, src_bgr: np.ndarray, out_bgr: np.ndarray, baseline_bgr: np.ndarray, temporal_info: dict | None,
               encode_ms: float = 0.0, frame_time_ms: float = 0.0):
        go, so = _small_gray(out_bgr, 480)
        gb, sb = _small_gray(baseline_bgr, 480)
        rec = {"frame_time_ms": round(frame_time_ms, 2), "encode_ms": round(encode_ms, 2)}
        rec["sharp_ratio"] = round(_lapvar(go) / max(_lapvar(gb), 1.0), 4)
        rec["color_shift"] = round(float(np.abs(so.reshape(-1, 3).mean(axis=0) - sb.reshape(-1, 3).mean(axis=0)).mean()), 3)
        rec["luma_shift"] = round(float(go.mean() - gb.mean()), 3)
        rec["black"] = bool(go.mean() < 4.0)
        rec["base_black"] = bool(gb.mean() < 4.0)
        rec["cut"] = bool((temporal_info or {}).get("cut", False))
        rec["ghost_risk"] = float((temporal_info or {}).get("ghost_risk", 0.0))
        rec["blend"] = float((temporal_info or {}).get("blend", 0.0))

        if self.state["prev_out"] is not None:
            d_out = np.abs(go - self.state["prev_out"])
            d_base = np.abs(gb - self.state["prev_base"])
            rec["mad_out"] = round(float(d_out.mean()), 4)
            rec["mad_base"] = round(float(d_base.mean()), 4)
            rec["dup"] = bool(d_out.mean() < 0.35 and d_base.mean() >= 0.35)
            rec["base_dup"] = bool(d_base.mean() < 0.35)
            static = d_base < 1.5
            if static.sum() > 100 and not rec["cut"]:
                dd_out = _detail(go) - _detail(self.state["prev_go"])
                dd_base = _detail(gb) - _detail(self.state["prev_gb"])
                rec["flicker_out"] = float(np.abs(dd_out[static]).mean())
                rec["flicker_base"] = float(np.abs(dd_base[static]).mean())
                rec["flicker_ratio"] = round(rec["flicker_out"] / (rec["flicker_base"] + 0.03), 4)
                rec["static_fraction"] = float(static.mean())
        self.state["prev_out"] = go
        self.state["prev_base"] = gb
        self.state["prev_go"] = go
        self.state["prev_gb"] = gb

        rx, ry = self._seam_ratio(out_bgr)
        rec["seam_ratio"] = round(max(rx, ry), 4)
        sr = self._subtitle_ratio(out_bgr, baseline_bgr)
        if sr is not None:
            rec["subtitle_ratio"] = round(sr, 4)
            self.subtitle_ratio.append(sr)
        self.seam_x.append(rx)
        self.seam_y.append(ry)
        self.records.append(rec)


def evaluate_segment(records: list[dict], expected_out_frames: int, plan: dict, profile: str,
                     temporal_stats: dict | None = None) -> dict:
    """Agent 7: aggregate per-frame metrics into QA checks and flags with bounded retry advice."""
    n = len(records)
    if n == 0:
        return {"passed": False, "flags": ["no_frames"], "score": 1e9, "metrics": {}}
    is_real = profile == "realistic"
    # AI super-resolution legitimately produces sharper edges than Lanczos upscaling.
    sharp_limit = 3.8 if is_real else 3.4
    flicker_limit = 1.6
    seam_limit = 1.7

    def mean(key, default=0.0):
        vals = [r[key] for r in records if key in r]
        return float(np.mean(vals)) if vals else default

    def frac(key):
        return float(np.mean([1.0 if r.get(key) else 0.0 for r in records]))

    sr = mean("sharp_ratio", 1.0)
    fr = mean("flicker_ratio", 1.0)
    cs = mean("color_shift", 0.0)
    seam = float(np.mean([r.get("seam_ratio", 1.0) for r in records]))
    sub_ratio = mean("subtitle_ratio", 1.0) if any("subtitle_ratio" in r for r in records) else None
    dup_frac = frac("dup")
    base_dup_frac = frac("base_dup")
    black_frac = frac("black")
    base_black_frac = frac("base_black")
    ghost = float((temporal_stats or {}).get("ghost_risk", mean("ghost_risk", 0.0)))

    flags, details = [], {}
    if sr > sharp_limit:
        flags.append("excessive_sharpening")
        details["excessive_sharpening"] = f"sharpness ratio {sr:.2f} > {sharp_limit}"
    if fr > flicker_limit:
        flags.append("flicker")
        details["flicker"] = f"detail flicker ratio {fr:.2f} > {flicker_limit}"
    if ghost > 0.01:
        flags.append("ghosting_risk")
        details["ghosting_risk"] = f"ghost risk {ghost:.4f} > 0.01"
    if cs > 10.0 and not is_real:
        flags.append("color_shift")
        details["color_shift"] = f"mean colour shift {cs:.2f} > 10"
    if seam > seam_limit:
        flags.append("tile_boundaries")
        details["tile_boundaries"] = f"tile boundary gradient ratio {seam:.2f} > {seam_limit}"
    if sub_ratio is not None and (sub_ratio < 0.6 or sub_ratio > 1.6):
        flags.append("subtitle_corruption")
        details["subtitle_corruption"] = f"subtitle band edge ratio {sub_ratio:.2f} outside 0.60..1.60"
    if dup_frac > base_dup_frac + 0.05 and dup_frac > 0.0:
        flags.append("duplicate_frames")
        details["duplicate_frames"] = f"{dup_frac*100:.1f}% new duplicates (baseline {base_dup_frac*100:.1f}%)"
    if black_frac > 0.5 and base_black_frac < 0.1:
        flags.append("black_frames")
        details["black_frames"] = f"{black_frac*100:.0f}% near-black frames"
    if n != expected_out_frames:
        flags.append("missing_frames")
        details["missing_frames"] = f"got {n} of {expected_out_frames} frames"

    # Score: lower is better. Used to choose the best verified retry result.
    score = (max(0.0, sr - 1.0) * 2.0 + max(0.0, fr - 1.0) * 4.0 + cs / 10.0 + max(0.0, seam - 1.0) * 5.0
             + ghost * 300.0 + dup_frac * 5.0 + (0 if n == expected_out_frames else 10.0))
    metrics = {
        "frames": n, "expected_frames": expected_out_frames,
        "sharp_ratio_mean": round(sr, 3), "sharp_ratio_max": round(max(r["sharp_ratio"] for r in records), 3),
        "flicker_ratio_mean": round(fr, 3), "flicker_ratio_max": round(max(r.get("flicker_ratio", 0.0) for r in records), 3),
        "color_shift_mean": round(cs, 3), "tile_seam_ratio_max": round(max(r.get("seam_ratio", 1.0) for r in records), 3),
        "subtitle_edge_ratio": round(sub_ratio, 3) if sub_ratio is not None else None,
        "duplicate_fraction": round(dup_frac, 4), "baseline_duplicate_fraction": round(base_dup_frac, 4),
        "black_fraction": round(black_frac, 4), "ghost_risk": round(ghost, 5),
        "mean_frame_time_ms": round(mean("frame_time_ms", 0.0), 1),
        "mean_blend": round(mean("blend", 0.0), 4),
        "cuts": int(sum(1 for r in records if r.get("cut"))),
    }
    return {"passed": len(flags) == 0, "flags": flags, "details": details, "score": round(score, 4),
            "metrics": metrics, "retry_advice": retry_advice(flags)}


def retry_advice(flags: list[str]) -> dict:
    """Deterministic, bounded adjustment of stage strengths for a failed segment."""
    advice = {"detail_scale": 1.0, "sharpen_scale": 1.0, "refine_scale": 1.0, "temporal_bonus": 0.0}
    if "excessive_sharpening" in flags or "tile_boundaries" in flags:
        advice["detail_scale"] = 0.55
        advice["sharpen_scale"] = 0.5
        advice["refine_scale"] = 0.6
    if "flicker" in flags or "ghosting_risk" in flags:
        advice["temporal_bonus"] = 0.25
        advice["sharpen_scale"] = min(advice["sharpen_scale"], 0.65)
    if "color_shift" in flags:
        advice["refine_scale"] = min(advice["refine_scale"], 0.7)
    if "subtitle_corruption" in flags:
        advice["sharpen_scale"] = min(advice["sharpen_scale"], 0.3)
        advice["detail_scale"] = min(advice["detail_scale"], 0.5)
    return advice


AGENT_ROLES = [
    ("Agent 1 - Video Analysis", "analyzer.py", "Resolution, fps, codec, artifacts, noise, blur, scenes, faces, subtitles, content class, hardware"),
    ("Agent 2 - Restoration", "restoration.py", "Deblock, denoise, deband, controlled deblur, chroma fix, detail enhancement"),
    ("Agent 3 - Super-Resolution", "super_resolution.py", "Real-ESRGAN tiled inference with overlap blending"),
    ("Agent 4 - Temporal Consistency", "temporal.py", "Optical flow, scene cuts, flicker reduction, ghosting guards"),
    ("Agent 5 - Anime Refinement", "anime_refinement.py", "ARKIES cel-shaded refinement with outline, skin, flat and highlight protection"),
    ("Agent 6 - Performance", "scheduler.py, hardware.py", "Device selection, tiles, caching, streaming, memory and timing telemetry"),
    ("Agent 7 - Quality Assurance", "quality_control.py", "Frame metrics, flags, bounded retries, final verification"),
    ("Agent 8 - Final Encoding", "encoder.py, audio.py", "Segment encode, concat, audio/subtitle mux, verification"),
]


def build_final_report(*, job_id: str, settings: dict, plan: dict, analysis: dict, hw: dict, timing: dict,
                       memory: dict, segments: list[dict], segment_attempts: int, output: dict | None,
                       audio_check: dict | None, final_checks: dict, temporal_summary: dict | None,
                       resumed: bool, limitations: list[str] | None = None) -> dict:
    """Assemble the compact multi-agent QC report saved as qc_report.json."""
    seg_qas = [s.get("qa", {}) for s in segments]
    passed_segments = sum(1 for q in seg_qas if q.get("passed"))
    any_flags = sorted({f for q in seg_qas for f in q.get("flags", [])})
    agents = []
    def status_for(name):
        if name.startswith("Agent 1"):
            return "ok", f"class={analysis['content']['class']} ({analysis['content']['confidence']}), compression={analysis['quality']['compression_label']}"
        if name.startswith("Agent 6"):
            return "ok", f"{timing.get('mean_fps', 0):.3f} fps avg, s/frame={timing.get('seconds_per_frame', 0):.2f}, peak RSS={memory.get('peak_rss_mb', 0):.0f} MB"
        if name.startswith("Agent 7"):
            if not seg_qas:
                return "warning", "no QA data"
            return ("ok" if not any_flags else "warning"), f"segments {passed_segments}/{len(seg_qas)} passed" + (f", flags={','.join(any_flags)}" if any_flags else "")
        if name.startswith("Agent 8"):
            if final_checks.get("ok"):
                return "ok", f"output {output.get('width')}x{output.get('height')} {output.get('fps')} fps, audio={'copied' if (audio_check or {}).get('checks', {}).get('audio_codec_preserved') else 'n/a'}"
            return "failed", "; ".join(final_checks.get("failures", []))[:300]
        return "ok", "completed"
    for name, module, desc in AGENT_ROLES:
        st, note = status_for(name)
        agents.append({"agent": name, "module": module, "role": desc, "status": st, "note": note})
    return {
        "job_id": job_id,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "engine": "AVEE V1",
        "settings": settings,
        "plan": plan,
        "hardware": {k: hw.get(k) for k in ("platform", "cpu", "ram", "best_device", "torch", "encoders", "gpu_available_for_torch")},
        "limits": limitations or [],
        "agents": agents,
        "timing": timing,
        "memory": memory,
        "segments": [{"index": s["index"], "start": s["start"], "end": s["end"], "out_frames": s["out_frames"],
                      "attempts": s["attempts"], "encoded_by": s.get("encoder"),
                      "qa": s["qa"]} for s in segments],
        "segment_attempts_total": segment_attempts,
        "qa_summary": {
            "segments": len(seg_qas), "segments_passed": passed_segments,
            "flags": any_flags,
            "retries_used": sum(max(0, s.get("attempts", 1) - 1) for s in segments),
            "resumed": bool(resumed),
        },
        "temporal": temporal_summary or {},
        "output": output,
        "audio_subtitles": audio_check,
        "final_checks": final_checks,
        "diagnostics": {"analysis": analysis},
    }
