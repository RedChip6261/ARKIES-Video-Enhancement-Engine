"""FFmpeg frame streaming: decode reader, segment encoder and final assembly."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from config import ffmpeg_bin, ffprobe_bin
from hardware import detect_hardware, pick_hw_encoder


class FrameReader:
    """Decode a frame range from a video through an FFmpeg rawvideo pipe (bounded memory)."""

    def __init__(self, path: str, start: int, count: int, width: int, height: int, fps: float):
        self.width, self.height = int(width), int(height)
        self.frame_bytes = self.width * self.height * 3
        self.frame_index = start
        self.end = start + count
        self.count = int(count)
        t = max(0.0, (start - 1) / float(fps) + 0.001) if start > 0 else 0.0
        cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error"]
        if start > 0:
            cmd += ["-ss", f"{t:.6f}"]
        cmd += ["-i", str(path), "-an", "-sn", "-dn", "-frames:v", str(int(count))]
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-fps_mode", "passthrough", "pipe:1"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.frame_bytes * 2)
        self._skip_first = start > 0  # -ss accuracy guard: align with requested index
        self._read = 0

    def read(self):
        buf = self.proc.stdout.read(self.frame_bytes)
        if buf is None or len(buf) < self.frame_bytes:
            return None
        frame = np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3).copy()
        idx = self.frame_index
        self.frame_index += 1
        return frame

    def close(self):
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def read_single_frame(path: str, index: int = -1 , width: int = 0, height: int = 0) -> np.ndarray | None:
    """Decode one frame (index -1 = last frame) with FFmpeg + OpenCV-free raw pipe."""
    duration = 0.0
    if index < 0:
        r = subprocess.run([ffprobe_bin(), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, timeout=60)
        try:
            duration = float(r.stdout.strip())
        except Exception:
            duration = 0.0
        cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-sseof", "-0.5", "-i", str(path), "-an", "-sn",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        r = subprocess.run(cmd, capture_output=True, timeout=120)
        if r.returncode != 0 or len(r.stdout) < 3:
            return None
        # Frame size unknown from probe; split using stream info.
        p = subprocess.run([ffprobe_bin(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60)
        try:
            w, h = [int(v) for v in p.stdout.strip().split(",")[:2]]
        except Exception:
            return None
        fsz = w * h * 3
        n = len(r.stdout) // fsz
        if n < 1:
            return None
        last = r.stdout[(n - 1) * fsz: n * fsz]
        return np.frombuffer(last, dtype=np.uint8).reshape(h, w, 3).copy()
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(path), "-an", "-sn",
           "-vf", f"select=eq(n\\,{index})", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    if r.returncode != 0 or len(r.stdout) < 3:
        return None
    p = subprocess.run([ffprobe_bin(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height", "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60)
    try:
        w, h = [int(v) for v in p.stdout.strip().split(",")[:2]]
    except Exception:
        return None
    fsz = w * h * 3
    if len(r.stdout) < fsz:
        return None
    return np.frombuffer(r.stdout[:fsz], dtype=np.uint8).reshape(h, w, 3).copy()


class FrameEncoder:
    """Encode raw BGR frames to a video segment through an FFmpeg pipe."""

    def __init__(self, path: str, width: int, height: int, fps: float, codec: str = "h264", crf: float = 16.0,
                 preset: str = "medium", gop: int = 24, hw: dict | None = None, threads: int = 0):
        self.path = str(path)
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.frames = 0
        hw = hw or detect_hardware()
        enc, kind = pick_hw_encoder(codec, hw)
        self.encoder = enc
        self.encoder_kind = kind
        self.codec = codec
        cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.width}x{self.height}",
               "-r", f"{self.fps:.6f}", "-i", "-", "-an"]
        crf_s = str(int(round(float(crf))))
        if enc == "libx264":
            cmd += ["-c:v", "libx264", "-preset", preset, "-crf", crf_s, "-pix_fmt", "yuv420p",
                    "-profile:v", "high", "-g", str(int(gop))]
        elif enc == "libx265":
            cmd += ["-c:v", "libx265", "-preset", preset, "-crf", crf_s, "-pix_fmt", "yuv420p",
                    "-x265-params", f"log-level=error:keyint={int(gop)}:min-keyint={int(gop)}"]
        elif enc == "libsvtav1":
            cmd += ["-c:v", "libsvtav1", "-preset", "8", "-crf", crf_s, "-pix_fmt", "yuv420p", "-g", str(int(gop))]
        elif enc.endswith("_nvenc"):
            cmd += ["-c:v", enc, "-preset", "p4", "-rc", "vbr", "-cq", crf_s, "-b:v", "0", "-pix_fmt", "yuv420p",
                    "-g", str(int(gop))]
        elif enc.endswith("_videotoolbox"):
            cmd += ["-c:v", enc, "-b:v", "40M", "-q:v", "65", "-pix_fmt", "yuv420p", "-g", str(int(gop))]
        elif enc.endswith("_qsv"):
            cmd += ["-c:v", enc, "-global_quality", crf_s, "-pix_fmt", "yuv420p", "-g", str(int(gop))]
        else:
            cmd += ["-c:v", "libx264", "-preset", preset, "-crf", crf_s, "-pix_fmt", "yuv420p", "-g", str(int(gop))]
        if threads > 0:
            cmd += ["-threads", str(int(threads))]
        cmd += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", self.path]
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, bufsize=self.width * self.height * 3)

    def write(self, frame_bgr_u8: np.ndarray):
        if frame_bgr_u8.shape[0] != self.height or frame_bgr_u8.shape[1] != self.width:
            raise ValueError(f"Frame size {frame_bgr_u8.shape[:2]} != encoder {(self.height, self.width)}")
        self.proc.stdin.write(np.ascontiguousarray(frame_bgr_u8).tobytes())
        self.frames += 1

    def close(self) -> dict:
        stderr = ""
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            stderr = self.proc.stderr.read().decode("utf-8", "ignore")
        except Exception:
            pass
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encoder failed ({self.encoder}): {stderr.strip()[-500:]}")
        return {"encoder": self.encoder, "encoder_kind": self.encoder_kind, "frames": self.frames, "returncode": rc}

    def abort(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass


def concat_segments(segment_files: list[str], list_path: str, output_path: str) -> None:
    with open(list_path, "w", encoding="utf-8") as f:
        for p in segment_files:
            f.write(f"file '{Path(p).resolve().as_posix()}'\n")
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
           "-i", list_path, "-c", "copy", output_path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"Segment concat failed: {r.stderr.strip()[-500:]}")


def probe_output(path: str) -> dict:
    cmd = [ffprobe_bin(), "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,avg_frame_rate,nb_read_frames,codec_name,pix_fmt,bit_rate:format=duration,size,bit_rate",
           "-of", "json", path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe output failed: {r.stderr[:300]}")
    d = json.loads(r.stdout)
    s = d["streams"][0]
    f = d["format"]
    return {
        "width": int(s["width"]), "height": int(s["height"]), "codec": s.get("codec_name"),
        "pix_fmt": s.get("pix_fmt"), "fps": s.get("avg_frame_rate"), "nb_frames": int(s.get("nb_read_frames") or 0),
        "duration": round(float(f.get("duration") or 0), 4), "size": int(f.get("size") or 0),
        "bitrate": int(f.get("bit_rate") or 0),
    }


def create_comparison_video(before_path: str, after_path: str, out_path: str, width: int, height: int,
                             fps: float, labels: tuple[str, str] = ("Source + bicubic", "AVEE"),
                             crf: float = 18.0) -> dict:
    """Side-by-side comparison video: left = source upscaled by bicubic, right = AVEE output."""
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    has_font = Path(font).exists()
    fs = max(16, int(height * 0.028))
    pad = max(8, int(height * 0.012))
    left = f"[0:v]fps={fps:.6f},scale={width}:{height}:flags=bicubic,setsar=1"
    right = f"[1:v]scale={width}:{height},setsar=1"
    if has_font:
        esc = lambda s: s.replace(":", "\\:").replace("'", "")
        left += (f",drawtext=fontfile={font}:text='{esc(labels[0])}':x={pad}:y={pad}:fontsize={fs}:"
                 f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw={pad}")
        right += (f",drawtext=fontfile={font}:text='{esc(labels[1])}':x={pad}:y={pad}:fontsize={fs}:"
                  f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw={pad}")
    fc = f"{left}[l];{right}[r];[l][r]hstack=inputs=2[v]"
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", before_path, "-i", after_path,
           "-filter_complex", fc, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264", "-preset", "fast",
           "-crf", str(int(crf)), "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"Comparison video failed: {r.stderr.strip()[-500:]}")
    return {"path": out_path, "labels": list(labels)}
