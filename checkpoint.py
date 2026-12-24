"""Persistent checkpoint and recovery system."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from model_manager import sha256_file

CKPT_VERSION = 1


def file_identity(path: str) -> dict:
    p = Path(path)
    st = p.stat()
    return {"path": str(p.resolve()), "size": st.st_size, "mtime": round(st.st_mtime, 3),
            "sha256": sha256_file(p)}


def plan_hash(plan: dict, settings: dict) -> str:
    """Hash of everything that changes the output pixels or container."""
    key = {
        "mode": plan["mode"], "profile": plan["profile"], "sr": plan["sr"], "target": plan["target"],
        "interpolation": plan["interpolation"], "stages": plan["stages"],
        "subtitle_protect": plan["subtitle_protect"], "segment_frames": plan["segment_frames"],
        "output_fps": plan["output_fps"], "codec": plan["codec"], "crf": plan["crf"],
        "keep_audio": settings.get("keep_audio"), "keep_subtitles": settings.get("keep_subtitles"),
        "subtitle_files": settings.get("subtitle_files"), "subtitle_lang": settings.get("subtitle_lang"),
        "content_override": settings.get("content_override"), "profile_setting": settings.get("profile"),
        "anime4k": settings.get("use_anime4k"), "tile": plan["sr"]["tile_size"], "overlap": plan["sr"]["overlap"],
        "output_res": settings.get("output_res"), "target_fps": settings.get("target_fps"),
        "custom": [settings.get("target_width"), settings.get("target_height")],
    }
    blob = json.dumps(key, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


class Checkpoint:
    """Stores job state, completed segments and verified outputs for crash-safe resume."""

    def __init__(self, job_dir: Path, input_path: str, plan: dict, settings: dict, analysis: dict,
                 identity: dict | None = None):
        self.dir = Path(job_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "checkpoint.json"
        self.input_path = input_path
        self.plan = plan
        self.settings = settings
        self.analysis = analysis
        self.identity = identity or file_identity(input_path)
        self.phash = plan_hash(plan, settings)
        self.data = None
        self.resumed = False
        self.load_or_init()

    def load_or_init(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if (data.get("version") == CKPT_VERSION and data.get("plan_hash") == self.phash
                        and data.get("input", {}).get("sha256") == self.identity["sha256"]):
                    self.data = data
                    self.resumed = True
                    self.data["status"] = "in_progress"
                    self.data["resumed_count"] = int(self.data.get("resumed_count", 0)) + 1
                    # Verify existing segment files; drop corrupted records so they are reprocessed.
                    for key in sorted(list(self.data.get("segments", {}).keys())):
                        rec = self.data["segments"][key]
                        fp = self.dir / rec["file"]
                        if not self.verify_segment_file(fp, rec):
                            del self.data["segments"][key]
                    self.save()
                    return
            except Exception:
                pass
        self.data = {
            "version": CKPT_VERSION,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "status": "in_progress",
            "input": self.identity,
            "plan_hash": self.phash,
            "plan": self.plan,
            "settings": self.settings,
            "analysis_summary": {k: self.analysis.get(k) for k in ("video", "quality", "content", "motion",
                                                                   "subtitles", "audio", "faces")},
            "total_frames": int(self.analysis["video"]["nb_frames"]),
            "segments": {},
            "resumed_count": 0,
        }
        self.save()

    @staticmethod
    def verify_segment_file(path: Path, rec: dict) -> bool:
        try:
            if not path.exists():
                return False
            if rec.get("size") and path.stat().st_size != rec["size"]:
                return False
            if rec.get("sha256") and sha256_file(path) != rec["sha256"]:
                return False
            return True
        except Exception:
            return False

    def save(self):
        self.data["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1, default=str)
        os.replace(tmp, self.path)

    def is_done(self, index: int) -> bool:
        rec = self.data["segments"].get(str(index))
        if not rec:
            return False
        return self.verify_segment_file(self.dir / rec["file"], rec)

    def pending(self, total_segments: int) -> list[int]:
        return [i for i in range(total_segments) if not self.is_done(i)]

    def record_segment(self, index: int, start: int, end: int, file_name: str, out_frames: int, qa: dict,
                       attempts: int, stage_times: dict | None = None):
        fp = self.dir / file_name
        rec = {
            "index": index, "start": start, "end": end, "file": file_name, "out_frames": out_frames,
            "size": fp.stat().st_size, "sha256": sha256_file(fp), "qa": qa, "attempts": attempts,
            "stage_times": stage_times or {},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.data["segments"][str(index)] = rec
        self.save()
        return rec

    def remove_segment(self, index: int):
        rec = self.data["segments"].pop(str(index), None)
        if rec:
            (self.dir / rec["file"]).unlink(missing_ok=True)
            self.save()

    def segment_files(self, total_segments: int) -> list[Path]:
        return [self.dir / self.data["segments"][str(i)]["file"] for i in range(total_segments)]

    def set_status(self, status: str):
        self.data["status"] = status
        self.save()

    def set_final(self, info: dict):
        self.data["final"] = info
        self.save()

    def clear_intermediate(self, keep_final: bool = True):
        for p in self.dir.glob("seg_*.mp4"):
            p.unlink(missing_ok=True)
        for p in self.dir.glob("*.concat.txt"):
            p.unlink(missing_ok=True)
        for p in self.dir.glob("video_only.*"):
            p.unlink(missing_ok=True)
