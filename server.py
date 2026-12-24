"""AVEE local web server: job queue, progress streaming, previews and the web interface."""
from __future__ import annotations

import asyncio
import json
import queue
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from analyzer import analyze_video
from checkpoint import file_identity
from config import (APP_NAME, FRONTEND_DIR, MODES, OUTPUT_DIR, PROFILES_DIR, STATE_DIR, VERSION,
                    Settings, ffmpeg_bin, load_profile, resolve_plan)
from hardware import detect_hardware, refresh_hardware
from model_manager import ensure_face_cascades, status as model_status
from scheduler import Engine, JobControl

UPLOAD_DIR = OUTPUT_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REGISTRY = OUTPUT_DIR / "jobs_registry.json"

app = FastAPI(title=f"{APP_NAME} V{VERSION}")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@dataclass
class Job:
    id: str
    input_path: str
    settings: dict
    status: str = "queued"          # queued | running | paused | completed | completed_with_warnings | cancelled | failed | interrupted
    created: float = field(default_factory=time.time)
    started: float = 0.0
    finished: float = 0.0
    progress: dict = field(default_factory=dict)
    logs: list = field(default_factory=list)
    error: str = ""
    result: dict = field(default_factory=dict)
    control: Optional[JobControl] = field(default=None, repr=False)
    engine: Optional[Engine] = field(default=None, repr=False)

    def summary(self) -> dict:
        out = self.result.get("output", {}) if self.result else {}
        return {
            "id": self.id, "input_path": self.input_path, "name": Path(self.input_path).name,
            "status": self.status, "created": self.created, "started": self.started, "finished": self.finished,
            "progress": self.progress, "error": self.error, "logs": self.logs[-30:],
            "mode": self.settings.get("mode"), "output_res": self.settings.get("output_res"),
            "output": {k: out.get(k) for k in ("path", "width", "height", "fps", "duration", "nb_frames", "bitrate", "codec")} if out else None,
            "comparison": (self.result.get("comparison") or {}).get("path") if self.result else None,
            "job_dir": str(OUTPUT_DIR / "jobs" / self.id),
            "has_output": bool(out and out.get("path") and Path(out["path"]).exists()),
            "has_comparison": bool(self.result.get("comparison", {}).get("path") and Path(self.result["comparison"]["path"]).exists()),
            "qa_summary": self.result.get("qa_summary") if self.result else None,
            "timing": self.result.get("timing") if self.result else None,
            "final_checks": self.result.get("final_checks") if self.result else None,
        }

    def persist_dict(self) -> dict:
        d = self.summary()
        d["settings"] = self.settings
        d["result_brief"] = {k: self.result.get(k) for k in ("status", "timing", "output", "comparison", "audio_check", "final_checks", "qa_summary", "report_path", "memory")} if self.result else {}
        return d


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.order: list[str] = []
        self.q: "queue.Queue[str]" = queue.Queue()
        self.lock = threading.RLock()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()
        self._load()

    # ---------------------------------------------------------------- persistence
    def _load(self):
        if not REGISTRY.exists():
            return
        try:
            data = json.load(open(REGISTRY, "r", encoding="utf-8"))
        except Exception:
            return
        for d in data:
            status = d.get("status", "interrupted")
            if status in ("running", "queued"):
                status = "interrupted"
            job = Job(id=d["id"], input_path=d.get("input_path", ""), settings=d.get("settings", d.get("settings_dict", {})),
                      status=status, created=d.get("created", time.time()), started=d.get("started", 0.0),
                      finished=d.get("finished", 0.0), progress=d.get("progress", {}) or {},
                      error=d.get("error", ""))
            job.result = d.get("result_brief", {}) or {}
            self.jobs[job.id] = job
            self.order.append(job.id)

    def persist(self):
        try:
            data = [self.jobs[i].persist_dict() for i in self.order if i in self.jobs]
            tmp = REGISTRY.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1, default=str)
            tmp.replace(REGISTRY)
        except Exception:
            pass

    # ---------------------------------------------------------------- submit / control
    def submit(self, input_path: str, settings_dict: dict, job_id: str | None = None) -> Job:
        st = Settings.from_dict(settings_dict or {})
        st.input_path = str(Path(input_path).resolve())
        if not Path(st.input_path).exists():
            raise FileNotFoundError(f"Input not found: {input_path}")
        if st.mode not in MODES:
            st.mode = "balanced"
        jid = job_id or f"j{uuid.uuid4().hex[:8]}"
        with self.lock:
            if jid in self.jobs and self.jobs[jid].status in ("running", "queued", "paused"):
                raise RuntimeError("Job is already active")
            st.job_id = jid
            sdict = st.to_dict()
            job = Job(id=jid, input_path=st.input_path, settings=sdict, status="queued")
            self.jobs[jid] = job
            if jid not in self.order:
                self.order.append(jid)
            self.persist()
            self.q.put(jid)
        return job

    def pause(self, jid: str) -> Job:
        job = self._get(jid)
        if job.status == "running" and job.control:
            job.control.pause()
            job.status = "paused"
            self.persist()
        return job

    def resume(self, jid: str) -> Job:
        job = self._get(jid)
        if job.status == "paused" and job.control:
            job.control.resume()
            job.status = "running"
            self.persist()
            return job
        if job.status in ("cancelled", "failed", "interrupted"):
            return self.submit(job.input_path, job.settings, job_id=job.id)
        return job

    def cancel(self, jid: str) -> Job:
        job = self._get(jid)
        if job.status == "queued":
            job.status = "cancelled"
            job.finished = time.time()
            self.persist()
        elif job.status in ("running", "paused") and job.control:
            job.control.cancel()
            if job.status == "paused":
                job.status = "running"
        return job

    def delete(self, jid: str) -> bool:
        job = self._get(jid)
        if job.status in ("running", "queued", "paused"):
            raise RuntimeError("Cannot delete an active job")
        with self.lock:
            self.jobs.pop(jid, None)
            if jid in self.order:
                self.order.remove(jid)
            self.persist()
        return True

    def _get(self, jid: str) -> Job:
        job = self.jobs.get(jid)
        if not job:
            raise KeyError(jid)
        return job

    # ---------------------------------------------------------------- worker
    def _worker_loop(self):
        while True:
            jid = self.q.get()
            job = self.jobs.get(jid)
            if job is None or job.status != "queued":
                continue
            self._run_job(job)

    def _run_job(self, job: Job):
        st = Settings.from_dict(job.settings)
        st.job_id = job.id
        control = JobControl()
        job.control = control
        job.status = "running"
        job.started = time.time()
        job.error = ""
        job.logs = []

        def on_progress(p):
            job.progress = {k: v for k, v in p.items() if k not in ("report",)}
            if control.paused:
                job.progress["state"] = "paused"
            if int(p.get("percent", 0)) % 5 == 0:
                self.persist()

        def on_log(p):
            job.logs.append(p)
            if len(job.logs) > 200:
                job.logs = job.logs[-200:]

        def on_stage(p):
            job.progress = {**job.progress, "stage": p.get("stage"), "stage_message": p.get("message")}

        engine = Engine(st, job_id=job.id, control=control,
                        callbacks={"progress": on_progress, "log": on_log, "stage": on_stage})
        job.engine = engine
        try:
            res = engine.run()
            res.pop("report", None)
            job.result = res
            job.status = res.get("status", "completed")
            job.finished = time.time()
            job.progress = {**job.progress, "state": job.status, "percent": 100.0 if job.status.startswith("completed") else job.progress.get("percent", 0)}
        except Exception as e:
            job.status = "failed"
            job.error = f"{type(e).__name__}: {e}"
            job.finished = time.time()
            job.logs.append({"time": time.strftime("%H:%M:%S"), "message": f"ERROR: {job.error}"})
        finally:
            job.control = None
            job.engine = None
            self.persist()


manager = JobManager()


# -------------------------------------------------------------------- helpers

def _analysis_for(input_path: str) -> dict:
    hw = detect_hardware()
    ident = file_identity(input_path)
    cache = STATE_DIR / "analysis_cache.json"
    try:
        data = json.load(open(cache, "r", encoding="utf-8"))
    except Exception:
        data = {}
    key = f"{ident['sha256'][:20]}_{Path(input_path).stat().st_size}"
    if key in data:
        a = data[key]
        a["hardware"] = hw
        return a
    a = analyze_video(input_path, hw=hw)
    data[key] = a
    try:
        tmp = cache.with_suffix(".tmp")
        json.dump(data, open(tmp, "w", encoding="utf-8"), default=str)
        tmp.replace(cache)
    except Exception:
        pass
    return a


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).stem)[:60] or "video"
    return stem + Path(name).suffix.lower()[:8]


def _extract_frame(path: str, t: float) -> np.ndarray | None:
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, t):.3f}", "-i", path,
           "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    if r.returncode != 0 or not r.stdout:
        return None
    arr = np.frombuffer(r.stdout, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _job_plan(job: Job) -> dict | None:
    p = OUTPUT_DIR / "jobs" / job.id / "plan.json"
    if p.exists():
        try:
            return json.load(open(p, "r", encoding="utf-8"))
        except Exception:
            return None
    return None


# -------------------------------------------------------------------- API

@app.get("/", response_class=HTMLResponse)
def index():
    f = FRONTEND_DIR / "index.html"
    if not f.exists():
        return HTMLResponse("<h1>AVEE frontend missing</h1>", status_code=500)
    return HTMLResponse(f.read_text(encoding="utf-8"))


@app.get("/api/system")
def api_system():
    hw = detect_hardware()
    ms = model_status()
    profiles = {}
    for key in ("arkies_anime", "anime_general", "realistic", "mixed"):
        try:
            p = load_profile(key)
            profiles[key] = {"label": p["label"], "description": p.get("description", "")}
        except Exception:
            pass
    modes = {k: {"label": v["label"], "summary": v["summary"], "target": v["target"]} for k, v in MODES.items()}
    defaults = Settings().to_dict()
    return {"name": APP_NAME, "version": VERSION, "hardware": hw, "models": ms, "profiles": profiles,
            "modes": modes, "defaults": defaults,
            "fps_options": [0, 24, 30, 48, 60], "res_options": ["1080p", "1440p", "4K", "custom"]}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    name = _safe_name(file.filename or "video.mp4")
    dest = UPLOAD_DIR / f"{int(time.time())}_{uuid.uuid4().hex[:6]}_{name}"
    size = 0
    with open(dest, "wb") as f:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            size += len(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "Empty upload")
    return {"input_path": str(dest.resolve()), "name": name, "size": size}


@app.post("/api/analyze")
async def api_analyze(request: Request):
    body = await request.json()
    input_path = body.get("input_path", "")
    if not Path(input_path).exists():
        raise HTTPException(404, f"Input not found: {input_path}")
    try:
        ensure_face_cascades()
        hw = refresh_hardware()
        a = await asyncio.to_thread(_analysis_for, input_path)
        st = Settings.from_dict({**(body.get("settings") or {}), "input_path": input_path})
        plan = resolve_plan(st, a, hw)
        return {"analysis": a, "plan": plan, "hardware": hw}
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")


@app.post("/api/jobs")
async def api_create_job(request: Request):
    body = await request.json()
    input_path = body.get("input_path", "")
    try:
        ensure_face_cascades()
        job = manager.submit(input_path, body.get("settings") or {}, job_id=body.get("job_id"))
        return job.summary()
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/api/jobs")
def api_jobs():
    with manager.lock:
        return {"jobs": [manager.jobs[i].summary() for i in reversed(manager.order) if i in manager.jobs]}


@app.get("/api/jobs/{jid}")
def api_job(jid: str):
    try:
        return manager._get(jid).summary()
    except KeyError:
        raise HTTPException(404, "Job not found")


@app.post("/api/jobs/{jid}/pause")
def api_pause(jid: str):
    try:
        return manager.pause(jid).summary()
    except KeyError:
        raise HTTPException(404, "Job not found")


@app.post("/api/jobs/{jid}/resume")
def api_resume(jid: str):
    try:
        return manager.resume(jid).summary()
    except KeyError:
        raise HTTPException(404, "Job not found")
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/jobs/{jid}/cancel")
def api_cancel(jid: str):
    try:
        return manager.cancel(jid).summary()
    except KeyError:
        raise HTTPException(404, "Job not found")


@app.delete("/api/jobs/{jid}")
def api_delete(jid: str):
    try:
        manager.delete(jid)
        return {"deleted": jid}
    except KeyError:
        raise HTTPException(404, "Job not found")
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/api/jobs/{jid}/events")
async def api_events(jid: str, request: Request):
    try:
        manager._get(jid)
    except KeyError:
        raise HTTPException(404, "Job not found")

    async def gen():
        last = None
        idle = 0
        while True:
            if await request.is_disconnected():
                break
            job = manager.jobs.get(jid)
            if job is None:
                yield "event: end\ndata: {}\n\n"
                break
            snap = job.summary()
            key = (snap["status"], json.dumps(snap["progress"], sort_keys=True, default=str))
            if key != last:
                last = key
                yield f"data: {json.dumps(snap, default=str)}\n\n"
            if snap["status"] in ("completed", "completed_with_warnings", "cancelled", "failed"):
                yield "event: end\ndata: {}\n\n"
                break
            idle += 1
            await asyncio.sleep(0.4)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{jid}/preview/{kind}")
def api_preview(jid: str, kind: str, t: float | None = None):
    try:
        job = manager._get(jid)
    except KeyError:
        raise HTTPException(404, "Job not found")
    plan = _job_plan(job)
    out_path = (job.result.get("output") or {}).get("path")
    if not out_path or not Path(out_path).exists():
        raise HTTPException(409, "Job has no output yet")
    from encoder import probe_output
    if kind == "after":
        info = probe_output(out_path)
        tt = t if t is not None else float(info.get("duration", 1.0)) * 0.25
        frame = _extract_frame(out_path, tt)
    elif kind == "before":
        info = probe_output(out_path)
        tt = t if t is not None else float(info.get("duration", 1.0)) * 0.25
        frame = _extract_frame(job.input_path, tt)
        if frame is not None and (frame.shape[1], frame.shape[0]) != (info["width"], info["height"]):
            frame = cv2.resize(frame, (info["width"], info["height"]), interpolation=cv2.INTER_CUBIC)
    elif kind == "source":
        a = _analysis_for(job.input_path)
        tt = t if t is not None else float(a["video"]["duration"]) * 0.25
        frame = _extract_frame(job.input_path, tt)
    else:
        raise HTTPException(400, "kind must be before, after or source")
    if frame is None:
        raise HTTPException(500, "Frame extraction failed")
    # Keep previews manageable for the browser.
    h, w = frame.shape[:2]
    max_dim = 1600
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{jid}/file/{kind}")
def api_file(jid: str, kind: str):
    try:
        job = manager._get(jid)
    except KeyError:
        raise HTTPException(404, "Job not found")
    job_dir = OUTPUT_DIR / "jobs" / job.id
    if kind == "output":
        p = (job.result.get("output") or {}).get("path")
    elif kind == "comparison":
        p = (job.result.get("comparison") or {}).get("path")
    elif kind == "report":
        p = job.result.get("report_path") or str(job_dir / "qc_report.json")
        if not Path(p).exists():
            raise HTTPException(404, "Report not found")
        return JSONResponse(json.load(open(p, "r", encoding="utf-8")))
    elif kind == "analysis":
        p = str(job_dir / "analysis.json")
    elif kind == "plan":
        p = str(job_dir / "plan.json")
    elif kind == "source":
        p = job.input_path
    else:
        raise HTTPException(400, "Unknown file kind")
    if not p or not Path(p).exists():
        raise HTTPException(404, "File not found")
    suffix = Path(p).suffix.lower()
    media = {".mp4": "video/mp4", ".mkv": "video/x-matroska", ".mov": "video/quicktime",
             ".json": "application/json", ".srt": "text/plain; charset=utf-8"}.get(suffix, "application/octet-stream")
    return FileResponse(p, media_type=media, filename=Path(p).name)


@app.get("/api/health")
def health():
    return {"ok": True, "version": VERSION, "time": time.time()}
