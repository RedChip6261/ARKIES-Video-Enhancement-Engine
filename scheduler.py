"""AVEE engine scheduler: streaming pipeline, bounded memory, checkpoints, QA retries, final assembly."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from analyzer import analyze_video
from anime_refinement import AnimeRefiner
from audio import mux_final, plan_audio_mux, verify_audio_preservation
from checkpoint import Checkpoint, file_identity, plan_hash
from color_grading import Finisher
from config import (MODES, OUTPUT_DIR, STATE_DIR, VERSION, Settings, ffprobe_bin, resolve_plan)
from encoder import (FrameEncoder, FrameReader, concat_segments, create_comparison_video, probe_output,
                     read_single_frame)
from hardware import configure_threads, detect_hardware, memory_snapshot
from interpolation import RIFEInterpolator
from quality_control import FrameMonitor, build_final_report, evaluate_segment
from restoration import Restoration
from super_resolution import SuperResolution
from temporal import TemporalProcessor


class CancelledError(Exception):
    pass


class JobControl:
    """Thread-safe pause / resume / cancel control for a running job."""

    def __init__(self):
        self._pause = threading.Event()
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    def pause(self):
        self._pause.set()

    def resume(self):
        self._pause.clear()

    def cancel(self):
        self._cancel.set()
        self._pause.clear()

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def wait(self):
        while self._pause.is_set() and not self._cancel.is_set():
            time.sleep(0.1)
        if self._cancel.is_set():
            raise CancelledError("cancelled by user")


class _MemorySampler(threading.Thread):
    def __init__(self, interval: float = 0.25):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_rss = 0.0
        self.peak_vram = 0.0
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                s = memory_snapshot()
                self.peak_rss = max(self.peak_rss, s["rss_mb"])
                self.peak_vram = max(self.peak_vram, s["vram_mb"])
            except Exception:
                pass
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=2)


def _atomic_write_json(path: Path, data: dict):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, default=str)
    os.replace(tmp, path)


class Engine:
    """Runs one enhancement job: analyze -> plan -> segments (with checkpoints) -> encode -> mux -> QC."""

    def __init__(self, settings: Settings, job_id: str | None = None, control: JobControl | None = None,
                 callbacks: dict | None = None, output_dir: str | None = None):
        self.settings = settings
        self.control = control or JobControl()
        self.callbacks = callbacks or {}
        self.output_root = Path(output_dir) if output_dir else OUTPUT_DIR
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.requested_job_id = job_id or settings.job_id or None
        self.job_dir: Path | None = None
        self.analysis: dict | None = None
        self.plan: dict | None = None
        self.ckpt: Checkpoint | None = None
        self.job_id: str | None = None
        self._t0 = 0.0
        self._last_emit = 0.0

    # ------------------------------------------------------------------ events
    def _emit(self, event: str, payload: dict):
        cb = self.callbacks.get(event)
        if cb:
            try:
                cb(payload)
            except Exception:
                pass
        g = self.callbacks.get("event")
        if g:
            try:
                g(event, payload)
            except Exception:
                pass

    def _log(self, msg: str):
        self._emit("log", {"time": time.strftime("%H:%M:%S"), "message": msg})

    # ------------------------------------------------------------------ prepare
    def _get_analysis(self, input_path: str, sha: str, hw: dict) -> dict:
        cache = STATE_DIR / "analysis_cache.json"
        try:
            data = json.load(open(cache, "r", encoding="utf-8"))
        except Exception:
            data = {}
        key = f"{sha[:20]}_{Path(input_path).stat().st_size}"
        if key in data:
            cached = data[key]
            # Reuse identity-dependent facts; keep current hardware block fresh.
            cached["hardware"] = hw
            return cached
        self._emit("stage", {"stage": "analysis", "message": "Analyzing video"})
        analysis = analyze_video(input_path, hw=hw)
        data[key] = analysis
        try:
            _atomic_write_json(cache, data)
        except Exception:
            pass
        return analysis

    def prepare(self) -> dict:
        st = self.settings
        if not st.input_path or not Path(st.input_path).exists():
            raise FileNotFoundError(f"Input not found: {st.input_path}")
        self._t0 = time.time()
        hw = detect_hardware()
        configure_threads(st.cpu_threads)
        ident = file_identity(st.input_path)
        analysis = self._get_analysis(st.input_path, ident["sha256"], hw)
        self.analysis = analysis
        self.hw = hw
        plan = resolve_plan(st, analysis, hw)
        if not plan["interpolation"]["enabled"]:
            st.use_interpolation = False
        self.plan = plan
        ph = plan_hash(plan, st.to_dict())
        if self.requested_job_id:
            self.job_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.requested_job_id)
        else:
            stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(st.input_path).stem).strip("_")[:40] or "video"
            self.job_id = f"{stem}_{plan['mode']}_{ph[:8]}"
        self.job_dir = self.output_root / "jobs" / self.job_id
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt = Checkpoint(self.job_dir, st.input_path, plan, st.to_dict(), analysis, identity=ident)
        _atomic_write_json(self.job_dir / "analysis.json", analysis)
        _atomic_write_json(self.job_dir / "plan.json", plan)
        return {"job_id": self.job_id, "job_dir": str(self.job_dir), "analysis": analysis, "plan": plan,
                "hw": hw, "resumed": self.ckpt.resumed}

    # ------------------------------------------------------------------ segment plan
    def _segments(self) -> tuple[list[tuple[int, int, int]], int, int]:
        n = int(self.analysis["video"]["nb_frames"])
        src_fps = float(self.plan["source_fps"])
        out_fps = float(self.plan["output_fps"])
        seg_frames = max(1, int(self.plan["segment_frames"]))
        total_out = int(round(n * out_fps / src_fps))
        segs = []
        idx = 0
        for s in range(0, n, seg_frames):
            e = min(n, s + seg_frames)
            segs.append((idx, s, e))
            idx += 1
        return segs, n, total_out

    def _out_range(self, start: int, end: int, n: int, total_out: int) -> tuple[int, int]:
        src_fps = float(self.plan["source_fps"])
        out_fps = float(self.plan["output_fps"])
        if abs(out_fps - src_fps) < 1e-6:
            return start, (total_out if end >= n else end)
        j0 = int(math.ceil(start * out_fps / src_fps - 1e-9))
        j1 = total_out if end >= n else int(math.ceil(end * out_fps / src_fps - 1e-9))
        return j0, j1

    # ------------------------------------------------------------------ progress
    def _progress(self, payload: dict, force: bool = False):
        now = time.time()
        if not force and now - self._last_emit < 0.35:
            return
        self._last_emit = now
        payload = dict(payload)
        payload["memory"] = memory_snapshot()
        payload["elapsed"] = round(now - self._t0, 2)
        self._emit("progress", payload)

    # ------------------------------------------------------------------ enhance one frame
    def _pipeline(self, frame: np.ndarray, rest: Restoration, sr: SuperResolution, temporal: TemporalProcessor,
                  refiner: AnimeRefiner, finisher: Finisher, a4k, detail_params: dict, timings: dict, stats: dict):
        t0 = time.time()
        f = rest.process(frame, detail_params) if rest else frame
        t1 = time.time()
        if a4k is not None:
            f = a4k.upscale(f, 1.0)
        up = sr.upscale_frame(f)
        t2 = time.time()
        up, tinfo = temporal.process(up)
        t3 = time.time()
        ref = refiner.process(up) if refiner else up
        t4 = time.time()
        out = finisher.process(ref) if finisher else ref
        t5 = time.time()
        timings["restoration"] += t1 - t0
        timings["sr"] += t2 - t1
        timings["temporal"] += t3 - t2
        timings["refinement"] += t4 - t3
        timings["finishing"] += t5 - t4
        stats["frames"] += 1
        return out, tinfo

    # ------------------------------------------------------------------ process one segment attempt
    def _process_segment(self, seg, attempt: int, advice: dict, progress_ctx: dict, sr, interpolator, a4k):
        idx, start, end = seg
        plan, st = self.plan, self.settings
        n = progress_ctx["n"]
        total_out = progress_ctx["total_out"]
        src_fps, out_fps = float(plan["source_fps"]), float(plan["output_fps"])
        j0, j1 = self._out_range(start, end, n, total_out)
        expected_out = j1 - j0
        if expected_out <= 0:
            return None

        # Source frames needed (including one lookahead frame for interpolation).
        src_pos_last = (j1 - 1) * src_fps / out_fps
        i_last = int(math.floor(src_pos_last + 1e-9))
        need_lookahead = (src_pos_last - i_last) > 1e-6
        src_last = min(n - 1, i_last + (1 if need_lookahead else 0))
        src_pos_first = j0 * src_fps / out_fps
        src_first = int(math.floor(src_pos_first + 1e-9))
        src_count = src_last - src_first + 1

        # Stage parameters with retry advice.
        stages = plan["stages"]
        rest_p = dict(stages["restoration"])
        detail_p = dict(stages["detail"])
        detail_p["strength"] = detail_p["strength"] * advice.get("detail_scale", 1.0)
        temporal_p = dict(stages["temporal"])
        temporal_p["strength"] = min(1.0, temporal_p["strength"] + advice.get("temporal_bonus", 0.0))
        temporal_p["flicker"] = min(1.0, temporal_p["flicker"] + advice.get("temporal_bonus", 0.3))
        refine_p = dict(stages["refinement"])
        refine_p["strength"] = refine_p["strength"] * advice.get("refine_scale", 1.0)
        finish_p = dict(stages["finishing"])
        finish_p["sharpen"] = finish_p["sharpen"] * advice.get("sharpen_scale", 1.0)
        finish_p["contrast"] = finish_p["contrast"] * advice.get("sharpen_scale", 1.0)

        band = (self.analysis.get("subtitles", {}).get("burned_in") or {}).get("band") if plan["subtitle_protect"] else None
        is_cel = plan["content_class"] in ("anime", "cel")
        rest = Restoration(rest_p, subtitle_band=band) if st.use_restoration else None
        temporal = TemporalProcessor(temporal_p, subtitle_band=band)
        refiner = AnimeRefiner(refine_p, subtitle_band=band, is_cel=is_cel) if (st.use_refinement and plan["profile"] != "realistic") else None
        finisher = Finisher(finish_p, subtitle_band=band, seed=1000 + idx * 17 + attempt) if st.use_finishing else None

        # Seed temporal state from the previous output frame so segments join smoothly on resume/retry.
        if src_first > 0:
            prev_frame = None
            prev_idx = src_first - 1
            for other in progress_ctx["segments"]:
                oi, os_, oe = other
                if os_ <= prev_idx < oe:
                    rec = self.ckpt.data["segments"].get(str(oi))
                    if rec and (self.job_dir / rec["file"]).exists():
                        prev_frame = read_single_frame(str(self.job_dir / rec["file"]), -1)
                    break
            if prev_frame is None:
                # Previous segment is not available (e.g., out-of-order run): reconstruct from the source frame.
                reader_prev = FrameReader(st.input_path, prev_idx, 1, int(self.analysis["video"]["width"]),
                                          int(self.analysis["video"]["height"]), src_fps)
                pf = reader_prev.read()
                reader_prev.close()
                if pf is not None:
                    prev_frame = sr.upscale_frame(pf)
            if prev_frame is not None:
                temporal.reset(prev_frame)

        seg_name = f"seg_{idx:05d}_a{attempt}.mp4"
        seg_path = self.job_dir / seg_name
        encoder = FrameEncoder(str(seg_path), plan["target"]["width"], plan["target"]["height"], out_fps,
                               codec=plan["codec"], crf=plan["crf"], preset=st.encode_preset,
                               gop=max(1, expected_out), hw=self.hw, threads=st.cpu_threads)
        monitor = FrameMonitor(plan, self.analysis)
        reader = FrameReader(st.input_path, src_first, src_count, int(self.analysis["video"]["width"]),
                             int(self.analysis["video"]["height"]), src_fps)
        timings = {"restoration": 0.0, "sr": 0.0, "temporal": 0.0, "refinement": 0.0, "finishing": 0.0,
                   "interpolation": 0.0, "decode": 0.0, "qa": 0.0, "encode": 0.0}
        stats = {"frames": 0}
        cache: dict[int, dict] = {}
        next_src = src_first
        processed_out = 0
        base_w, base_h = plan["target"]["width"], plan["target"]["height"]
        src_w, src_h = int(self.analysis["video"]["width"]), int(self.analysis["video"]["height"])
        temporal_stats = {}
        try:
            for j in range(j0, j1):
                self.control.wait()
                src_pos = j * src_fps / out_fps
                i = int(math.floor(src_pos + 1e-9))
                frac = src_pos - i
                need_far = (frac > 1e-6) and (i + 1 <= n - 1)
                last_need = i + 1 if need_far else i
                while next_src <= last_need:
                    td = time.time()
                    raw = reader.read()
                    timings["decode"] += time.time() - td
                    if raw is None:
                        break
                    out_f, tinfo = self._pipeline(raw, rest, sr, temporal, refiner, finisher, a4k, detail_p, timings, stats)
                    baseline = cv2.resize(raw, (base_w, base_h), interpolation=cv2.INTER_LANCZOS4) if (raw.shape[1] != base_w or raw.shape[0] != base_h) else raw
                    cache[next_src] = {"raw": raw, "out": out_f, "base": baseline, "tinfo": tinfo}
                    next_src += 1
                cur = cache.get(i)
                if cur is None:
                    # Decoder ended early: stop emitting this segment (QA reports missing frames).
                    break
                out_frame = cur["out"]
                if need_far:
                    nxt = cache.get(i + 1)
                    if nxt is not None and interpolator is not None:
                        ti = time.time()
                        out_frame = interpolator.interpolate(cur["out"], nxt["out"], float(frac))
                        timings["interpolation"] += time.time() - ti
                    elif nxt is None:
                        break
                tq = time.time()
                monitor.update(cur["raw"], out_frame, cur["base"], cur["tinfo"])
                timings["qa"] += time.time() - tq
                te = time.time()
                encoder.write(out_frame)
                timings["encode"] += time.time() - te
                processed_out += 1
                # Free frames no longer needed.
                for k in [k for k in cache if k < i]:
                    del cache[k]
                # Progress.
                progress_ctx["frames_done"] = progress_ctx["done_before"] + processed_out * (src_count / max(expected_out, 1)) if out_fps > src_fps else progress_ctx["done_before"] + (i - src_first + 1)
                progress_ctx["out_done"] = progress_ctx["out_done_before"] + processed_out
                el = time.time() - self._t0
                rate = progress_ctx["out_done"] / max(el, 1e-6)
                remaining = max(0, total_out - progress_ctx["out_done"])
                self._progress({
                    "state": "paused" if self.control.paused else "running",
                    "job_id": self.job_id, "stage": "processing",
                    "segment": idx, "segments_total": progress_ctx["segments_total"],
                    "segments_done": progress_ctx["segments_done"],
                    "attempt": attempt + 1,
                    "frames_done": int(min(progress_ctx["frames_done"], n)),
                    "frames_total": n,
                    "out_frames_done": progress_ctx["out_done"],
                    "out_frames_total": total_out,
                    "percent": round(100.0 * progress_ctx["out_done"] / max(total_out, 1), 2),
                    "fps": round(rate, 3), "eta_seconds": round(remaining / rate, 1) if rate > 0 else None,
                    "segment_fps": round(processed_out / max(sum(timings.values()), 1e-6), 3),
                    "device": plan["sr"]["device"], "model": plan["sr"]["model"],
                })
        except CancelledError:
            encoder.abort()
            reader.close()
            try:
                seg_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise
        except Exception:
            encoder.abort()
            reader.close()
            try:
                seg_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise
        reader.close()
        enc_info = encoder.close()
        temporal_stats = temporal.summary()
        qa = evaluate_segment(monitor.records, expected_out, plan, plan["profile"], temporal_stats)
        return {"qa": qa, "file": seg_name, "out_frames": processed_out, "timings": timings,
                "temporal": temporal_stats, "encoder": enc_info, "expected_out": expected_out,
                "stage_frames": stats["frames"]}

    # ------------------------------------------------------------------ assemble
    def _assemble(self, seg_files: list[Path]) -> dict:
        st, plan = self.settings, self.plan
        label = plan["target"]["resolution"] if plan["target"]["resolution"] != "custom" else f"{plan['target']['width']}x{plan['target']['height']}"
        stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(st.input_path).stem).strip("_") or "video"
        out_path = Path(st.output_path) if st.output_path else (self.job_dir / f"{stem}_avee_{label}.mp4")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() not in (".mp4", ".mkv", ".mov"):
            out_path = out_path.with_suffix(".mp4")
        list_path = self.job_dir / "segments.concat.txt"
        video_only = self.job_dir / ("video_only" + out_path.suffix)
        concat_segments([str(p) for p in seg_files], str(list_path), str(video_only))
        plan_mux = plan_audio_mux(st.input_path, str(out_path), keep_audio=st.keep_audio,
                                  keep_subtitles=st.keep_subtitles, subtitle_files=list(st.subtitle_files),
                                  audio_bitrate=st.audio_bitrate, subtitle_lang=st.subtitle_lang)
        plan_mux["_concat_list"] = str(list_path)
        mux = mux_final(st.input_path, str(video_only), str(out_path), plan=plan_mux)
        if mux["returncode"] != 0:
            _atomic_write_json(self.job_dir / "mux_error.json", mux)
            raise RuntimeError(f"Final mux failed: {mux['stderr'][-400:]}")
        final_plan = mux.get("plan", plan_mux)
        expect_subs = len([s for s in final_plan.get("subtitle_outputs", []) if s.get("codec") != "skip"])
        audio_check = verify_audio_preservation(st.input_path, str(out_path), expect_subs=expect_subs)
        output = probe_output(str(out_path))
        output["path"] = str(out_path)
        output["mux"] = {"audio_mode": final_plan.get("audio_mode"),
                         "subtitle_outputs": final_plan.get("subtitle_outputs"),
                         "subtitle_fallback": bool(mux.get("subtitle_fallback", False))}
        cmp_path = self.job_dir / f"{stem}_comparison.mp4"
        comparison = None
        try:
            cw, ch = plan["target"]["width"], plan["target"]["height"]
            if ch > 1600 or cw > 1600:  # 4K/1440p: keep the side-by-side preview compact
                cw, ch = (cw // 2) // 2 * 2, (ch // 2) // 2 * 2
            comparison = create_comparison_video(st.input_path, str(out_path), str(cmp_path),
                                                 cw, ch,
                                                 float(plan["output_fps"]),
                                                 labels=("Source + bicubic", f"AVEE {plan['mode_label']}"))
            comparison["relative"] = cmp_path.name
            comparison["panel_size"] = [cw, ch]
        except Exception as e:
            comparison = {"error": str(e)}
        return {"output": output, "audio_check": audio_check, "comparison": comparison,
                "out_path": str(out_path)}

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        prep = self.prepare()
        self._emit("prepared", prep)
        st, plan, hw = self.settings, self.plan, self.hw
        job_dir = self.job_dir

        if st.use_anime4k:
            from anime4k import Anime4KBackend, Anime4KUnavailable
            try:
                a4k = Anime4KBackend()
            except Anime4KUnavailable as e:
                raise RuntimeError(str(e))
            if a4k.binary is None:
                raise RuntimeError("Anime4K backend unavailable")
            plan["anime4k"] = {"enabled": True, "available": True}
        else:
            a4k = None

        # Already completed job: return the verified result.
        if self.ckpt.resumed and self.ckpt.data.get("status") == "completed":
            final = self.ckpt.data.get("final", {})
            if final.get("output", {}).get("path") and Path(final["output"]["path"]).exists():
                self._log("Job already complete; returning verified result")
                return {"job_id": self.job_id, "status": "completed", "cached": True, "job_dir": str(job_dir),
                        "plan": plan, **final}

        segs, n, total_out = self._segments()
        total_segments = len(segs)
        pending = self.ckpt.pending(total_segments)
        self._log(f"Job {self.job_id}: {n} source frames, {total_out} output frames, {total_segments} segments, "
                  f"{len(pending)} pending, model={plan['sr']['model']}, device={plan['sr']['device']}")

        sampler = _MemorySampler()
        sampler.start()
        t_run0 = time.time()
        stage_totals = {"restoration": 0.0, "sr": 0.0, "temporal": 0.0, "refinement": 0.0, "finishing": 0.0,
                        "interpolation": 0.0, "decode": 0.0, "qa": 0.0, "encode": 0.0, "assemble": 0.0}
        attempts_total = 0
        temporal_overall = {"frames": 0, "scene_cuts": 0, "mean_blend": 0.0, "mean_flow_px": 0.0, "ghost_risk": 0.0}
        temporal_n = 0
        processed_out = 0

        def _accum_temporal(ts):
            nonlocal temporal_n
            if not ts:
                return
            for k in ("frames", "scene_cuts", "mean_blend", "mean_flow_px", "ghost_risk"):
                temporal_overall[k] += ts.get(k, 0.0)
            temporal_n += 1

        try:
            self._emit("stage", {"stage": "super_resolution", "message": f"Loading model {plan['sr']['model']} on {plan['sr']['device']}"})
            sr = SuperResolution(plan)
            interpolator = RIFEInterpolator(st.interpolate_model) if plan["interpolation"]["enabled"] else None

            done_before = sum(self.ckpt.data["segments"][str(i)].get("out_frames", 0) for i in range(total_segments)
                              if str(i) in self.ckpt.data["segments"] and self.ckpt.is_done(i))
            frames_done_before = sum(self.ckpt.data["segments"][str(i)]["end"] - self.ckpt.data["segments"][str(i)]["start"]
                                     for i in range(total_segments) if str(i) in self.ckpt.data["segments"] and self.ckpt.is_done(i))
            segments_done = sum(1 for i in range(total_segments) if self.ckpt.is_done(i))
            processed_out = done_before
            progress_ctx = {"n": n, "total_out": total_out, "segments": segs, "segments_total": total_segments,
                            "segments_done": segments_done, "done_before": frames_done_before,
                            "out_done_before": done_before, "frames_done": frames_done_before, "out_done": done_before}

            for seg in segs:
                idx = seg[0]
                if self.ckpt.is_done(idx):
                    continue
                self.control.wait()
                self._emit("stage", {"stage": "processing", "message": f"Segment {idx + 1}/{total_segments}"})
                best = None
                advice = {}
                max_attempts = (max(0, int(st.qc_retries)) + 1) if st.qc_enabled else 1
                for attempt in range(max_attempts):
                    attempts_total += 1
                    res = self._process_segment(seg, attempt, advice, progress_ctx, sr, interpolator, a4k)
                    if res is None:
                        break
                    res["qa"]["attempt"] = attempt + 1
                    for k in stage_totals:
                        stage_totals[k] += res["timings"].get(k, 0.0)
                    _accum_temporal(res["temporal"])
                    qa = res["qa"]
                    if best is None:
                        best = res
                    elif qa["score"] < best["qa"]["score"]:
                        old = best
                        best = res
                        try:
                            (job_dir / old["file"]).unlink(missing_ok=True)
                        except Exception:
                            pass
                    else:
                        try:
                            (job_dir / res["file"]).unlink(missing_ok=True)
                        except Exception:
                            pass
                    if qa["passed"] or not st.qc_enabled:
                        break
                    if attempt < max_attempts - 1:
                        advice = qa.get("retry_advice", {})
                        self._log(f"Segment {idx}: QA flags {qa['flags']} -> retry {attempt + 2}/{max_attempts}")
                        self._emit("qa_retry", {"segment": idx, "attempt": attempt + 2, "flags": qa["flags"]})
                if best is None:
                    continue
                rec = self.ckpt.record_segment(idx, seg[1], seg[2], best["file"], best["out_frames"], best["qa"],
                                               attempts=qa_attempts(best, max_attempts),
                                               stage_times={k: round(v, 2) for k, v in best["timings"].items()})
                rec["encoder"] = best["encoder"]["encoder"]
                self.ckpt.save()
                segments_done += 1
                processed_out = done_before + sum(self.ckpt.data["segments"][str(i)].get("out_frames", 0)
                                                  for i in range(total_segments) if str(i) in self.ckpt.data["segments"] and self.ckpt.is_done(i))
                progress_ctx["segments_done"] = segments_done
                progress_ctx["out_done"] = processed_out
                progress_ctx["out_done_before"] = processed_out
                self._log(f"Segment {idx} done: QA {'pass' if best['qa']['passed'] else 'flags ' + ','.join(best['qa']['flags'])}")
                self._progress({"state": "running", "job_id": self.job_id, "stage": "processing",
                                "segment": idx, "segments_total": total_segments, "segments_done": segments_done,
                                "frames_done": min(n, seg[2] if len(segs) else n), "frames_total": n,
                                "out_frames_done": processed_out, "out_frames_total": total_out,
                                "percent": round(100.0 * processed_out / max(total_out, 1), 2),
                                "fps": round(processed_out / max(time.time() - self._t0, 1e-6), 3)}, force=True)

            # Anything missing (for example a segment with zero output)? Process until all exist.
            missing = [i for i in range(total_segments) if not self.ckpt.is_done(i)]
            if missing:
                raise RuntimeError(f"Segments missing after processing: {missing}")

            self.control.wait()
            self._emit("stage", {"stage": "final_encoding", "message": "Assembling and muxing output"})
            ta = time.time()
            seg_files = self.ckpt.segment_files(total_segments)
            asm = self._assemble(seg_files)
            stage_totals["assemble"] = time.time() - ta
            output = asm["output"]
            audio_check = asm["audio_check"]

            # Final verification (Agent 7 / Agent 8).
            failures = []
            if output["width"] != plan["target"]["width"] or output["height"] != plan["target"]["height"]:
                failures.append(f"resolution {output['width']}x{output['height']} != {plan['target']['width']}x{plan['target']['height']}")
            fps_out = 0.0
            try:
                num, den = output["fps"].split("/")
                fps_out = float(num) / float(den) if float(den) else 0.0
            except Exception:
                pass
            if abs(fps_out - float(plan["output_fps"])) > 0.05:
                failures.append(f"fps {fps_out:.3f} != {plan['output_fps']:.3f}")
            if abs(output["nb_frames"] - total_out) > 1:
                failures.append(f"frame count {output['nb_frames']} != {total_out}")
            if not audio_check.get("passed", False):
                failures.append("audio/subtitle verification failed: " + json.dumps(audio_check.get("checks", {}))[:200])
            final_checks = {"ok": len(failures) == 0, "failures": failures}

            sampler.stop()
            elapsed = time.time() - self._t0
            processing_time = sum(v for k, v in stage_totals.items() if k != "assemble")
            segments_meta = [self.ckpt.data["segments"][str(i)] for i in range(total_segments)]
            timing = {
                "total_seconds": round(elapsed, 2),
                "assembly_seconds": round(stage_totals["assemble"], 2),
                "processing_seconds": round(processing_time, 2),
                "seconds_per_output_frame": round(processing_time / max(total_out, 1), 3),
                "output_fps_mean": round(total_out / max(processing_time, 1e-6), 4),
                "seconds_per_source_frame": round(processing_time / max(n, 1), 3),
                "stage_seconds": {k: round(v, 2) for k, v in stage_totals.items()},
                "stage_share": {k: round(v / max(processing_time, 1e-6), 4) for k, v in stage_totals.items() if k != "assemble"},
                "segments": total_segments, "source_frames": n, "output_frames": total_out,
                "interpolation": plan["interpolation"],
            }
            memory_peak = {"peak_rss_mb": round(sampler.peak_rss, 1), "peak_vram_mb": round(sampler.peak_vram, 1),
                           "system_ram_mb": hw["ram"]["total_mb"], "final": memory_snapshot()}
            temporal_final = {}
            if temporal_n:
                temporal_final = {
                    "frames": temporal_overall["frames"], "scene_cuts": int(temporal_overall["scene_cuts"]),
                    "mean_blend": round(temporal_overall["mean_blend"] / temporal_n, 4),
                    "mean_flow_px": round(temporal_overall["mean_flow_px"] / temporal_n, 3),
                    "ghost_risk": round(temporal_overall["ghost_risk"] / temporal_n, 6),
                }
            limitations = []
            q = self.analysis["quality"]
            if q["compression_label"] == "severe":
                limitations.append("Source is severely compressed; detail beyond the source cannot be fully recovered.")
            if self.analysis["video"]["short_side"] < 300:
                limitations.append("Source resolution is very low (below 300p). Fine detail is reconstructed by the AI model and may differ from native renders.")
            if plan["sr"]["device"] == "cpu":
                limitations.append("CPU inference: no GPU was detected, so throughput is much lower than on a CUDA/MPS GPU.")
            if st.use_interpolation and not plan["interpolation"]["enabled"]:
                limitations.append("Interpolation was requested but the target FPS equals the source FPS; no interpolation was done.")
            if not st.use_anime4k:
                limitations.append("Anime4K was not used (optional, requires external Anime4KCPP binary).")
            report = build_final_report(
                job_id=self.job_id, settings=st.to_dict(), plan=plan, analysis=self.analysis, hw=hw,
                timing=timing, memory=memory_peak, segments=segments_meta, segment_attempts=attempts_total,
                output=output, audio_check=audio_check, final_checks=final_checks,
                temporal_summary=temporal_final, resumed=self.ckpt.resumed, limitations=limitations)
            report["comparison"] = asm.get("comparison")
            report_path = job_dir / "qc_report.json"
            _atomic_write_json(report_path, report)
            final = {
                "status": "completed" if final_checks["ok"] else "completed_with_warnings",
                "output": output, "comparison": asm.get("comparison"), "audio_check": audio_check,
                "final_checks": final_checks, "timing": timing, "memory": memory_peak,
                "report_path": str(report_path), "qa_summary": report["qa_summary"],
                "report": report,
            }
            self.ckpt.set_final(final)
            self.ckpt.set_status("completed")
            if not st.keep_temp:
                # Segments are no longer needed once the final file and checkpoint is verified.
                try:
                    self.ckpt.clear_intermediate()
                except Exception:
                    pass
            self._progress({"state": "completed", "job_id": self.job_id, "stage": "completed",
                            "percent": 100.0, "out_frames_done": total_out, "out_frames_total": total_out,
                            "frames_done": n, "frames_total": n, "fps": timing["output_fps_mean"],
                            "eta_seconds": 0}, force=True)
            return {"job_id": self.job_id, "job_dir": str(job_dir), "plan": plan, **final}
        except CancelledError:
            sampler.stop()
            self.ckpt.set_status("cancelled")
            self._log("Job cancelled; checkpoint kept for resume")
            self._emit("cancelled", {"job_id": self.job_id, "job_dir": str(job_dir), "plan": plan})
            return {"job_id": self.job_id, "status": "cancelled", "job_dir": str(job_dir), "plan": plan}
        except Exception as e:
            sampler.stop()
            try:
                self.ckpt.set_status("failed")
            except Exception:
                pass
            self._log(f"ERROR: {e}")
            self._emit("failed", {"job_id": self.job_id, "error": str(e)})
            raise


def qa_attempts(best: dict, max_attempts: int) -> int:
    return int(best.get("qa", {}).get("attempt", 1))
