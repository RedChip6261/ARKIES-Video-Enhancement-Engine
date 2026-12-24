"""AVEE command-line interface."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from config import (MODES, OUTPUT_DIR, TARGET_FPS_OPTIONS, TARGET_SHORT_SIDE, VERSION, APP_NAME, Settings)


def _settings_from_args(a) -> Settings:
    s = Settings(input_path=str(Path(a.input).resolve()))
    s.mode = a.mode
    s.profile = a.profile
    s.output_res = a.res or ""
    s.target_fps = a.fps
    s.output_path = a.output or ""
    s.device = a.device
    s.tile_size = a.tile
    s.tile_overlap = a.overlap
    s.cpu_threads = a.threads
    s.segment_frames = a.segment_frames
    for name in ("denoise", "deblock", "deband", "deblur", "detail", "sharpen", "temporal", "refine",
                 "contrast", "color", "grain"):
        v = getattr(a, name)
        if v is not None:
            setattr(s, name, float(v))
    if a.res and a.res.lower() == "custom":
        s.target_width, s.target_height = a.width, a.height
    s.use_temporal = not a.no_temporal
    s.use_restoration = not a.no_restoration
    s.use_refinement = not a.no_refinement
    s.use_finishing = not a.no_finishing
    s.use_interpolation = bool(a.interpolate or a.fps > 0)
    s.use_anime4k = bool(a.anime4k)
    s.subtitle_protect = not a.no_subtitle_protect
    s.keep_audio = not a.no_audio
    s.keep_subtitles = not a.no_subtitles
    s.subtitle_files = list(a.subtitle or [])
    s.subtitle_lang = a.subtitle_lang or "te"
    s.codec = a.codec
    s.crf = float(a.crf)
    s.encode_preset = a.preset
    s.resume = not a.no_resume
    s.qc_enabled = not a.no_qc
    s.qc_retries = int(a.qc_retries)
    s.keep_temp = bool(a.keep_temp)
    s.max_memory_mb = int(a.max_memory_mb or 0)
    s.job_id = a.job_id or ""
    s.content_override = a.content_class or "auto"
    return s


def cmd_system(args):
    from hardware import detect_hardware
    from model_manager import status
    hw = detect_hardware()
    ms = status()
    if args.json:
        print(json.dumps({"hardware": hw, "models": ms}, indent=2))
        return 0
    p = hw["platform"]
    print(f"{APP_NAME} V{VERSION}")
    print(f"Platform : {p['system']} {p['release']} ({p['machine']}), Python {p['python']}")
    print(f"CPU      : {hw['cpu']['name']} ({hw['cpu']['logical_cores']} logical cores)")
    print(f"RAM      : {hw['ram']['total_mb']} MB total, {hw['ram']['available_mb']} MB available")
    print(f"Torch    : {hw['torch'].get('version')}  CUDA={hw['torch'].get('cuda')}  MPS={hw['torch'].get('mps')}  FP16={hw['torch'].get('fp16')}")
    print(f"Best dev : {hw['best_device']}   ONNX providers: {', '.join(hw['onnxruntime']['providers']) or 'none'}")
    print(f"Vulkan   : loader={hw['vulkan']['vulkan_loader']}  NCNN Vulkan=False")
    print(f"Encoders : {', '.join(k for k, v in hw['encoders'].items() if v)}")
    print(f"Anime4K  : external CLI available={hw['anime4k_external']}")
    print("\nModels:")
    for name, m in ms["models"].items():
        print(f"  [{'OK' if m['available'] else '--'}] {name:<30} scale x{m['scale']}  {m['state']}  [{m['license']}]")
    return 0


def cmd_models(args):
    from model_manager import download_all, status, write_manifest
    write_manifest()
    if args.download:
        def cb(name, done, total, speed):
            pct = 100.0 * done / total if total else 0.0
            print(f"\r  {name}: {pct:5.1f}%  {speed/1e6:.1f} MB/s", end="", flush=True)
        res = download_all(progress_cb=cb)
        print()
        for k, v in res.items():
            print(f"  {k}: {v}")
        return 0 if all(not str(v).startswith("error") for v in res.values()) else 1
    ms = status()
    for name, m in ms["models"].items():
        print(f"[{'OK' if m['available'] else '--'}] {name:<30} {m['state']:<30} {m['source']}")
    return 0


def cmd_analyze(args):
    from analyzer import analyze_video
    from hardware import detect_hardware
    from config import resolve_plan
    from model_manager import ensure_face_cascades
    ensure_face_cascades()
    a = analyze_video(args.input, hw=detect_hardware())
    if args.json:
        print(json.dumps(a, indent=2, default=str))
        return 0
    v, q, c = a["video"], a["quality"], a["content"]
    print(f"Input        : {v['width']}x{v['height']} {v['fps']:.3f} fps, {v['codec']} {v['pix_fmt']}, {v['bitrate_mbps']} Mbps, {v['duration']:.2f}s, {v['nb_frames']} frames")
    print(f"Orientation  : {v['orientation']}  ({v['resolution_label']})")
    print(f"Content      : {c['class']} (confidence {c['confidence']})  scores={c['scores']}")
    print(f"Quality      : compression={q['compression']} ({q['compression_label']}) blockiness={q['blockiness']} noise={q['noise']} banding={q['banding']} blur={q['blur']}")
    print(f"Motion       : mean flow {a['motion']['mean_flow_px']} px/pair, fast-motion ratio {a['motion']['fast_motion_ratio']}")
    print(f"Scenes       : estimated cuts {a['scenes']['estimated_cuts']}")
    f = a["faces"]
    print(f"Faces        : {f['frames_with_face']}/{f['sampled_frames']} sampled frames, max {f['max_faces']} per frame ({f['detector']})")
    sub = a["subtitles"]["burned_in"]
    print(f"Subtitles    : burned-in={sub['detected']} band={sub['band']} confidence={sub['confidence']}; soft streams={len(a['subtitles']['streams'])}")
    print(f"Audio        : {len(a['audio']['streams'])} stream(s) {[s['codec'] for s in a['audio']['streams']]}")
    if args.plan:
        st = _settings_from_args(args)
        plan = resolve_plan(st, a, detect_hardware())
        print("\nPlan:")
        print(json.dumps({k: plan[k] for k in ("mode_label", "profile", "sr", "target", "interpolation", "estimate")}, indent=2))
    return 0


def _run_engine(settings: Settings, quiet: bool = False) -> dict:
    from scheduler import Engine
    last = {"pct": -1}

    def on_progress(p):
        if quiet:
            return
        pct = int(p.get("percent", 0))
        if pct != last["pct"] and (pct % 5 == 0 or pct >= 100 or p.get("state") != "running"):
            last["pct"] = pct
            eta = p.get("eta_seconds")
            eta_s = f"{eta:5.0f}s" if isinstance(eta, (int, float)) else "  --"
            mem = p.get("memory", {})
            print(f"  [{pct:3d}%] seg {p.get('segment', 0) + 1}/{p.get('segments_total', 0)}  "
                  f"frames {p.get('out_frames_done', 0)}/{p.get('out_frames_total', 0)}  "
                  f"fps {p.get('fps', 0):.2f}  ETA {eta_s}  RSS {mem.get('rss_mb', 0):.0f}MB", flush=True)

    def on_stage(p):
        if not quiet:
            print(f"[stage] {p.get('message')}", flush=True)

    def on_log(p):
        if not quiet:
            print(f"[{p.get('time')}] {p.get('message')}", flush=True)

    engine = Engine(settings, callbacks={"progress": on_progress, "stage": on_stage, "log": on_log})
    return engine.run()


def _print_result(res: dict):
    if res.get("status") == "cancelled":
        print("Cancelled. Re-run the same command to resume from the checkpoint.")
        return
    out = res.get("output", {})
    t = res.get("timing", {})
    print(f"\nJob        : {res.get('job_id')}  [{res.get('status')}]")
    print(f"Output     : {out.get('path')}")
    print(f"Video      : {out.get('width')}x{out.get('height')}  {out.get('fps')} fps  {out.get('nb_frames')} frames  {out.get('codec')}  {out.get('duration')}s  {out.get('bitrate', 0)/1e6:.2f} Mbps")
    if res.get("comparison") and res["comparison"].get("path"):
        print(f"Comparison : {res['comparison'].get('path')}")
    if t:
        print(f"Timing     : {t.get('total_seconds')}s total ({t.get('processing_seconds')}s processing), "
              f"{t.get('seconds_per_output_frame')} s/frame, {t.get('output_fps_mean')} output fps")
        print(f"Stages     : " + ", ".join(f"{k}={v}s" for k, v in t.get("stage_seconds", {}).items() if v > 0.01))
    mem = res.get("memory", {})
    if mem:
        print(f"Memory     : peak RSS {mem.get('peak_rss_mb')} MB, peak VRAM {mem.get('peak_vram_mb')} MB")
    chk = res.get("final_checks", {})
    print(f"Final check: {'PASS' if chk.get('ok') else 'FAIL ' + '; '.join(chk.get('failures', []))}")
    qa = res.get("qa_summary", {})
    if qa:
        print(f"QA         : segments {qa.get('segments_passed')}/{qa.get('segments')} passed, retries {qa.get('retries_used')}, flags {qa.get('flags')}")
    if res.get("report_path"):
        print(f"Report     : {res['report_path']}")


def cmd_enhance(args):
    from model_manager import ensure_face_cascades
    ensure_face_cascades()
    settings = _settings_from_args(args)
    if not Path(settings.input_path).exists():
        print(f"Input not found: {settings.input_path}", file=sys.stderr)
        return 2
    try:
        res = _run_engine(settings, quiet=args.quiet)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({k: v for k, v in res.items() if k not in ("report",)}, indent=2, default=str))
    else:
        _print_result(res)
    return 0 if res.get("status") in ("completed", "completed_with_warnings", "cancelled") else 1


def cmd_batch(args):
    from model_manager import ensure_face_cascades
    ensure_face_cascades()
    inputs = list(args.inputs or [])
    if args.queue:
        q = json.load(open(args.queue, "r", encoding="utf-8"))
        for item in q:
            inputs.append(item)
    results = []
    rc = 0
    for item in inputs:
        if isinstance(item, dict):
            st = Settings.from_dict(item)
        else:
            st = _settings_from_args(args)
            st.input_path = str(Path(item).resolve())
            if args.out_dir:
                st.output_path = str(Path(args.out_dir).resolve() / (Path(item).stem + "_avee.mp4"))
        print(f"\n=== {st.input_path} (mode={st.mode}, res={st.output_res or 'default'}) ===", flush=True)
        try:
            res = _run_engine(st, quiet=args.quiet)
            _print_result(res)
            results.append({"input": st.input_path, "status": res.get("status"), "job_id": res.get("job_id"),
                            "output": res.get("output", {}).get("path")})
            if res.get("status") not in ("completed", "completed_with_warnings"):
                rc = 1
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)
            results.append({"input": st.input_path, "status": "failed", "error": str(e)})
            rc = 1
    if args.report:
        Path(args.report).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return rc


def cmd_compare(args):
    from encoder import create_comparison_video, probe_output
    out = probe_output(args.after)
    res = create_comparison_video(args.before, args.after, args.output, out["width"], out["height"],
                                  float(args.fps or 24.0), labels=(args.left, args.right))
    print(f"Comparison video: {res['path']}")
    return 0


def cmd_benchmark(args):
    import subprocess
    script = Path(__file__).resolve().parent / "benchmarks" / "run_benchmarks.py"
    cmd = [sys.executable, str(script)] + (["--quick"] if args.quick else []) + (["--tests", args.tests] if args.tests else [])
    return subprocess.call(cmd)


def cmd_serve(args):
    import uvicorn
    uvicorn.run("server:app", host=args.host, port=args.port, log_level="info", workers=1)
    return 0


def cmd_arkies(args):
    from arkies_integration import main as arkies_main
    return arkies_main(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="avee", description=f"{APP_NAME} V{VERSION} - AI video enhancement engine")
    p.add_argument("--version", action="version", version=f"AVEE {VERSION}")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("system", help="Show hardware, encoders and model status")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_system)

    s = sub.add_parser("models", help="List, verify or download model files")
    s.add_argument("--download", action="store_true", help="Download missing models and verify SHA-256")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("analyze", help="Analyze a video and print the selected plan")
    s.add_argument("input")
    s.add_argument("--json", action="store_true")
    s.add_argument("--plan", action="store_true")
    s.add_argument("--mode", default="balanced", choices=list(MODES))
    s.add_argument("--profile", default="auto")
    s.add_argument("--res", default="")
    s.add_argument("--fps", type=float, default=0)
    s.add_argument("--device", default="auto")
    s.add_argument("--tile", type=int, default=0)
    s.add_argument("--overlap", type=int, default=16)
    s.add_argument("--threads", type=int, default=0)
    s.add_argument("--segment-frames", type=int, default=0)
    s.add_argument("--width", type=int, default=0)
    s.add_argument("--height", type=int, default=0)
    s.add_argument("--content-class", default="auto")
    for n in ("denoise", "deblock", "deband", "deblur", "detail", "sharpen", "temporal", "refine",
              "contrast", "color", "grain"):
        s.add_argument(f"--{n}", type=float, default=None)
    s.add_argument("--no-temporal", action="store_true")
    s.add_argument("--no-restoration", action="store_true")
    s.add_argument("--no-refinement", action="store_true")
    s.add_argument("--no-finishing", action="store_true")
    s.add_argument("--interpolate", action="store_true")
    s.add_argument("--anime4k", action="store_true")
    s.add_argument("--no-subtitle-protect", action="store_true")
    s.add_argument("--no-audio", action="store_true")
    s.add_argument("--no-subtitles", action="store_true")
    s.add_argument("--subtitle", action="append")
    s.add_argument("--subtitle-lang", default="te")
    s.add_argument("--codec", default="h264", choices=["h264", "h265", "av1"])
    s.add_argument("--crf", type=float, default=16.0)
    s.add_argument("--preset", default="medium")
    s.add_argument("--no-resume", action="store_true")
    s.add_argument("--no-qc", action="store_true")
    s.add_argument("--qc-retries", type=int, default=2)
    s.add_argument("--keep-temp", action="store_true")
    s.add_argument("--max-memory-mb", type=int, default=0)
    s.add_argument("--job-id", default="")
    s.add_argument("--output", default="")
    s.set_defaults(func=cmd_analyze)

    s = sub.add_parser("enhance", help="Enhance one video (resumable; same command resumes)")
    s.add_argument("input")
    s.add_argument("-o", "--output", default="")
    s.add_argument("--mode", default="balanced", choices=list(MODES))
    s.add_argument("--profile", default="auto", help="auto | arkies_anime | anime_general | realistic | mixed")
    s.add_argument("--res", default="", help="1080p | 1440p | 4K | custom")
    s.add_argument("--fps", type=float, default=0, help="Target fps: 24 | 30 | 48 | 60 (0 = keep source)")
    s.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    s.add_argument("--tile", type=int, default=0)
    s.add_argument("--overlap", type=int, default=16)
    s.add_argument("--threads", type=int, default=0)
    s.add_argument("--segment-frames", type=int, default=0)
    s.add_argument("--width", type=int, default=0, help="Custom output width (with --res custom)")
    s.add_argument("--height", type=int, default=0, help="Custom output height (with --res custom)")
    s.add_argument("--content-class", default="auto", choices=["auto", "anime", "cel", "realistic", "mixed"])
    for n in ("denoise", "deblock", "deband", "deblur", "detail", "sharpen", "temporal", "refine",
              "contrast", "color", "grain"):
        s.add_argument(f"--{n}", type=float, default=None, help=f"Strength 0..1 for {n} (default from mode/profile)")
    s.add_argument("--no-temporal", action="store_true")
    s.add_argument("--no-restoration", action="store_true")
    s.add_argument("--no-refinement", action="store_true")
    s.add_argument("--no-finishing", action="store_true")
    s.add_argument("--interpolate", action="store_true", help="Enable RIFE interpolation to --fps")
    s.add_argument("--anime4k", action="store_true", help="Use external Anime4KCPP backend (must be installed)")
    s.add_argument("--no-subtitle-protect", action="store_true")
    s.add_argument("--no-audio", action="store_true")
    s.add_argument("--no-subtitles", action="store_true")
    s.add_argument("--subtitle", action="append", help="Extra subtitle file (.srt/.ass/.vtt) to mux")
    s.add_argument("--subtitle-lang", default="te")
    s.add_argument("--codec", default="h264", choices=["h264", "h265", "av1"])
    s.add_argument("--crf", type=float, default=16.0)
    s.add_argument("--preset", default="medium")
    s.add_argument("--no-resume", action="store_true")
    s.add_argument("--no-qc", action="store_true")
    s.add_argument("--qc-retries", type=int, default=2)
    s.add_argument("--keep-temp", action="store_true")
    s.add_argument("--max-memory-mb", type=int, default=0)
    s.add_argument("--job-id", default="")
    s.add_argument("--quiet", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_enhance)

    s = sub.add_parser("batch", help="Process several videos sequentially or from a queue JSON")
    s.add_argument("inputs", nargs="*")
    s.add_argument("--queue", default="", help="JSON list of settings dicts or paths")
    s.add_argument("--out-dir", default="")
    s.add_argument("--report", default="")
    s.add_argument("--mode", default="balanced", choices=list(MODES))
    s.add_argument("--profile", default="auto")
    s.add_argument("--res", default="")
    s.add_argument("--fps", type=float, default=0)
    s.add_argument("--device", default="auto")
    s.add_argument("--tile", type=int, default=0)
    s.add_argument("--overlap", type=int, default=16)
    s.add_argument("--threads", type=int, default=0)
    s.add_argument("--segment-frames", type=int, default=0)
    s.add_argument("--width", type=int, default=0)
    s.add_argument("--height", type=int, default=0)
    s.add_argument("--content-class", default="auto")
    for n in ("denoise", "deblock", "deband", "deblur", "detail", "sharpen", "temporal", "refine",
              "contrast", "color", "grain"):
        s.add_argument(f"--{n}", type=float, default=None)
    s.add_argument("--no-temporal", action="store_true")
    s.add_argument("--no-restoration", action="store_true")
    s.add_argument("--no-refinement", action="store_true")
    s.add_argument("--no-finishing", action="store_true")
    s.add_argument("--interpolate", action="store_true")
    s.add_argument("--anime4k", action="store_true")
    s.add_argument("--no-subtitle-protect", action="store_true")
    s.add_argument("--no-audio", action="store_true")
    s.add_argument("--no-subtitles", action="store_true")
    s.add_argument("--subtitle", action="append")
    s.add_argument("--subtitle-lang", default="te")
    s.add_argument("--codec", default="h264")
    s.add_argument("--crf", type=float, default=16.0)
    s.add_argument("--preset", default="medium")
    s.add_argument("--no-resume", action="store_true")
    s.add_argument("--no-qc", action="store_true")
    s.add_argument("--qc-retries", type=int, default=2)
    s.add_argument("--keep-temp", action="store_true")
    s.add_argument("--max-memory-mb", type=int, default=0)
    s.add_argument("--job-id", default="")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_batch)

    s = sub.add_parser("compare", help="Create a side-by-side comparison video")
    s.add_argument("before")
    s.add_argument("after")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--fps", type=float, default=24.0)
    s.add_argument("--left", default="Source + bicubic")
    s.add_argument("--right", default="AVEE")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("benchmark", help="Run the validation and benchmark suite")
    s.add_argument("--quick", action="store_true")
    s.add_argument("--tests", default="", help="Comma separated test numbers, e.g. 1,2,4")
    s.set_defaults(func=cmd_benchmark)

    s = sub.add_parser("serve", help="Start the local web interface and job server")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("arkies", help="ARKIES Animation Studio integration commands")
    s.add_argument("arkies_cmd", nargs="?", default="info", choices=["info", "job", "enhance", "shot", "episode"])
    s.add_argument("--repo", default="", help="Path to ARKIES-Animation-Studio checkout")
    s.add_argument("--project", default="E001")
    s.add_argument("--input", default="")
    s.add_argument("--start", type=int, default=0, help="Start frame (ARKIES timeline fps, default 48)")
    s.add_argument("--end", type=int, default=-1, help="End frame (exclusive)")
    s.add_argument("--width", type=int, default=960)
    s.add_argument("--fps", type=float, default=24.0)
    s.add_argument("--mode", default="balanced", choices=list(MODES))
    s.add_argument("--res", default="1080p")
    s.add_argument("--output", default="")
    s.add_argument("--run-render", action="store_true", help="Call ARKIES render_studio.py to render the low-res shot first")
    s.set_defaults(func=cmd_arkies)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\nInterrupted. Checkpoint kept; re-run the same command to resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
