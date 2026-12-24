"""Stage 8 - Audio and subtitle preservation helpers."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from analyzer import probe_media
from config import ffmpeg_bin

# Codecs that can be stream-copied into common containers.
MP4_AUDIO_OK = {"aac", "mp3", "ac3", "eac3", "alac", "opus"}
MKV_AUDIO_OK = None  # Matroska accepts almost any audio codec.


def container_kind(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in (".mp4", ".m4v", ".mov", ".m4a"):
        return "mp4"
    if ext in (".mkv", ".webm"):
        return "mkv"
    return "other"


def subtitle_codecs(files: list[str]) -> list[dict]:
    out = []
    for f in files or []:
        p = Path(f)
        out.append({"path": str(p), "exists": p.exists(), "ext": p.suffix.lower()})
    return out


def plan_audio_mux(input_path: str, output_path: str, keep_audio: bool = True,
                   keep_subtitles: bool = True, subtitle_files: list[str] | None = None,
                   audio_bitrate: str = "256k", subtitle_lang: str = "te") -> dict:
    """Decide stream copy vs transcode for audio and subtitles for the target container."""
    probe = probe_media(input_path)
    kind = container_kind(output_path)
    audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
    sub_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "subtitle"]

    audio_mode = "none"
    audio_codec = None
    if keep_audio and audio_streams:
        audio_codec = audio_streams[0].get("codec_name")
        ok = True if kind == "mkv" else (audio_codec in MP4_AUDIO_OK)
        audio_mode = "copy" if ok else f"transcode:aac:{audio_bitrate}"

    subs = []
    for s in sub_streams:
        if not keep_subtitles:
            break
        codec = s.get("codec_name")
        lang = (s.get("tags") or {}).get("language", subtitle_lang) or subtitle_lang
        if kind == "mkv":
            subs.append({"source": "embedded", "index": s.get("index"), "codec": "copy", "language": lang})
        else:
            ok = codec in ("subrip", "srt", "mov_text", "webvtt")
            subs.append({"source": "embedded", "index": s.get("index"),
                         "codec": "mov_text" if ok else "skip", "language": lang, "original_codec": codec})
    for f in subtitle_files or []:
        p = Path(f)
        if not p.exists():
            continue
        ext = p.suffix.lower()
        if kind == "mkv":
            codec = "copy" if ext in (".srt", ".ass", ".ssa", ".vtt") else "srt"
        else:
            codec = "mov_text" if ext in (".srt", ".vtt") else ("mov_text" if ext == ".ass" else "mov_text")
        subs.append({"source": "file", "path": str(p), "codec": codec, "language": subtitle_lang})

    return {
        "container": kind,
        "input_audio_streams": len(audio_streams),
        "input_audio_codec": audio_codec,
        "audio_mode": audio_mode,
        "input_subtitle_streams": len(sub_streams),
        "subtitle_outputs": subs,
    }


def mux_command(input_path: str, video_input: str, output_path: str, plan: dict, fps: float) -> list[str]:
    """Build the final FFmpeg mux command.

    Input 0 = enhanced video (file or concat list), input 1 = original (audio + embedded subs),
    inputs 2.. = extra subtitle files. All codec options come after every input so they are never
    parsed as decoder options for a following input file.
    """
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error"]
    if plan.get("_concat_list"):
        cmd += ["-f", "concat", "-safe", "0", "-i", plan["_concat_list"]]
    else:
        cmd += ["-i", video_input]
    cmd += ["-i", input_path]
    out = ["-map", "0:v:0"]
    if plan["audio_mode"] != "none":
        out += ["-map", "1:a:0"]
    out += ["-c:v", "copy"]
    if plan["audio_mode"] == "none":
        out += ["-an"]
    elif plan["audio_mode"] == "copy":
        out += ["-c:a", "copy"]
    else:
        out += ["-c:a", "aac", "-b:a", "256k"]
    idx = 0
    next_input = 2
    for s in plan["subtitle_outputs"]:
        if s["codec"] == "skip":
            continue
        if s["source"] == "embedded":
            out += ["-map", f"1:s:{_embedded_sub_index(plan, s)}", "-c:s", s["codec"]]
        else:
            cmd += ["-i", s["path"]]
            out += ["-map", f"{next_input}:s:0", "-c:s", s["codec"]]
            next_input += 1
        out += [f"-metadata:s:s:{idx}", f"language={s.get('language', 'te')}"]
        idx += 1
    if plan["container"] == "mp4":
        out += ["-movflags", "+faststart"]
    cmd += out + [output_path]
    return cmd


def _embedded_sub_index(plan: dict, target: dict) -> int:
    n = 0
    for s in plan["subtitle_outputs"]:
        if s["source"] == "embedded":
            if s is target:
                return n
            n += 1
    return 0


def mux_final(input_path: str, video_only_path: str, output_path: str, plan: dict | None = None,
              subtitle_files: list[str] | None = None, keep_audio: bool = True, keep_subtitles: bool = True,
              audio_bitrate: str = "256k", subtitle_lang: str = "te") -> dict:
    plan = plan or plan_audio_mux(input_path, output_path, keep_audio, keep_subtitles, subtitle_files,
                                  audio_bitrate, subtitle_lang)
    cmd = mux_command(input_path, video_only_path, output_path, plan, 0)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    result = {"command": cmd, "returncode": r.returncode, "stderr": r.stderr.strip()[-600:]}
    if r.returncode != 0:
        # Retry without soft subtitles but keep audio; report the degradation clearly.
        plan2 = dict(plan)
        plan2["subtitle_outputs"] = []
        cmd2 = mux_command(input_path, video_only_path, output_path, plan2, 0)
        r2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=1800)
        result["subtitle_fallback"] = True
        result["returncode"] = r2.returncode
        result["stderr"] = r2.stderr.strip()[-600:]
        result["plan"] = plan2
    else:
        result["plan"] = plan
    return result


def slice_subtitle_file(path: str, start_s: float, end_s: float, out_path: str) -> dict:
    """Cut an SRT file to [start_s, end_s] and shift timestamps so it matches a clip that starts at 0.

    Keeps UTF-8 Telugu text intact. Works for SRT only; other formats are copied unchanged.
    """
    import re
    src = Path(path)
    text = src.read_text(encoding="utf-8-sig")
    if src.suffix.lower() != ".srt":
        Path(out_path).write_text(text, encoding="utf-8")
        return {"path": out_path, "cues": -1, "note": "non-SRT copied unchanged"}
    ts = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)")

    def to_s(m):
        h, mi, s, ms = m.groups()
        return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000.0

    def fmt(t):
        t = max(0.0, t)
        ms = int(round((t - int(t)) * 1000))
        s = int(t) + ms // 1000
        ms %= 1000
        return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d},{ms:03d}"

    blocks = re.split(r"\r?\n\r?\n", text.strip())
    out_blocks = []
    n = 0
    for b in blocks:
        lines = b.splitlines()
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None:
            continue
        a, bb = lines[idx].split("-->")[:2]
        ma, mb = ts.search(a), ts.search(bb)
        if not ma or not mb:
            continue
        t0, t1 = to_s(ma), to_s(mb)
        if t1 <= start_s or t0 >= end_s:
            continue
        t0, t1 = max(t0, start_s) - start_s, min(t1, end_s) - start_s
        n += 1
        out_blocks.append(f"{n}\n{fmt(t0)} --> {fmt(t1)}\n" + "\n".join(lines[idx + 1:]))
    Path(out_path).write_text("\n\n".join(out_blocks) + ("\n" if out_blocks else ""), encoding="utf-8")
    return {"path": out_path, "cues": n}


def verify_audio_preservation(input_path: str, output_path: str, expect_subs: int = 0) -> dict:
    """Compare audio and subtitle streams between input and output."""
    pin = probe_media(input_path)
    pout = probe_media(output_path)
    ain = [s for s in pin.get("streams", []) if s.get("codec_type") == "audio"]
    aout = [s for s in pout.get("streams", []) if s.get("codec_type") == "audio"]
    sin = [s for s in pin.get("streams", []) if s.get("codec_type") == "subtitle"]
    sout = [s for s in pout.get("streams", []) if s.get("codec_type") == "subtitle"]
    vin = next((s for s in pin.get("streams", []) if s.get("codec_type") == "video"), {})
    vout = next((s for s in pout.get("streams", []) if s.get("codec_type") == "video"), {})
    checks = {}
    if ain:
        checks["audio_present"] = len(aout) > 0
        if aout:
            checks["audio_codec_preserved"] = aout[0].get("codec_name") == ain[0].get("codec_name") or \
                (aout[0].get("codec_name") == "aac" and ain[0].get("codec_name") not in MP4_AUDIO_OK)
            checks["audio_channels_preserved"] = aout[0].get("channels") == ain[0].get("channels")
            checks["audio_sample_rate_preserved"] = int(aout[0].get("sample_rate", 0)) == int(ain[0].get("sample_rate", 0))
            din = float(ain[0].get("duration") or pin["format"].get("duration") or 0)
            dout = float(aout[0].get("duration") or pout["format"].get("duration") or 0)
            # Compare the audio and video stream durations, not the container duration: a soft
            # subtitle track that runs past the video legitimately extends the container.
            dvid = float(vout.get("duration") or 0) or float(pout["format"].get("duration") or 0)
            dvin = float(vin.get("duration") or 0) or float(pin["format"].get("duration") or dvid)
            checks["audio_duration_delta_s"] = round(abs(din - dout), 4)
            checks["av_duration_delta_s"] = round(abs(dout - dvid), 4)
            checks["video_duration_delta_s"] = round(abs(dvid - dvin), 4)
            checks["audio_sync_ok"] = bool(checks["audio_duration_delta_s"] <= max(0.12, 0.5 / 24)
                                            and checks["av_duration_delta_s"] <= max(0.15, 1.0 / 24)
                                            and checks["video_duration_delta_s"] <= max(0.15, 1.0 / 24))
            checks["audio_start_time_delta_s"] = round(abs(float(ain[0].get("start_time") or 0) - float(aout[0].get("start_time") or 0)), 4)
    else:
        checks["audio_present"] = len(aout) == 0
    checks["subtitle_streams_in"] = len(sin)
    checks["subtitle_streams_out"] = len(sout)
    checks["expected_soft_subtitles"] = expect_subs
    checks["soft_subtitles_ok"] = (len(sout) >= expect_subs) if expect_subs else True
    v_in = {"width": vin.get("width"), "height": vin.get("height")}
    v_out = {"width": vout.get("width"), "height": vout.get("height"), "codec": vout.get("codec_name"),
             "fps": vout.get("avg_frame_rate"), "nb_frames": vout.get("nb_frames"),
             "pix_fmt": vout.get("pix_fmt")}
    passed = all(v for k, v in checks.items() if isinstance(v, bool))
    return {"input_video": v_in, "output_video": v_out, "checks": checks, "passed": passed}
