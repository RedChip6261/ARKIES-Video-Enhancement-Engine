"""ARKIES Animation Studio integration interface for AVEE V1.

AVEE is an independent module. It never edits or rebuilds the ARKIES renderer.

Workflow:
    ARKIES low-resolution render (tools/render_studio.py)
      -> AVEE analysis (analyzer.py)
      -> restoration -> AI super-resolution -> temporal refinement -> anime refinement -> finishing
      -> quality verification (quality_control.py)
      -> final 1080p / 4K export with Telugu audio and subtitles preserved.

Usage (CLI):
    python main.py arkies info --repo /path/to/ARKIES-Animation-Studio
    python main.py arkies shot --repo ... --project E001 --start 0 --end 2880 --width 960 --fps 24
    python main.py arkies episode --repo ... --project E001 --input renders/Nirbala_540p.mp4 --res 1080p
    python main.py arkies enhance --input renders/Nirbala_540p.mp4 --project E001 --mode balanced --res 4K
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from config import MODES, Settings

STUDIO_FPS = 48  # ARKIES timeline ticks per second


class ARKIESIntegration:
    def __init__(self, repo_path: str):
        self.repo = Path(repo_path).expanduser().resolve()
        if not self.repo.exists():
            raise FileNotFoundError(f"ARKIES repository not found: {self.repo}")
        self.renderer = self.repo / "tools" / "render_studio.py"
        self.projects_dir = self.repo / "projects"
        self.production_dir = self.repo / "production"
        self.renders_dir = self.repo / "renders"

    # ------------------------------------------------------------ inspection
    def available(self) -> bool:
        return self.renderer.exists()

    def projects(self) -> list[dict]:
        out = []
        if self.projects_dir.exists():
            for p in sorted(self.projects_dir.glob("*.json")):
                try:
                    with open(p, "r", encoding="utf-8") as fh:
                        d = json.load(fh)
                    out.append({"id": d.get("id", p.stem), "fps": d.get("fps", STUDIO_FPS),
                                "frames": d.get("frames"), "cuts": len(d.get("cuts", [])),
                                "status": d.get("status", ""), "path": str(p)})
                except Exception:
                    continue
        return out

    def subtitle_files(self, project: str) -> list[str]:
        """Return Telugu subtitle files that match the project id (prefer SRT, then ASS)."""
        out = []
        for ext in (".srt", ".ass", ".vtt"):
            p = self.production_dir / f"{project}{ext}"
            if p.exists():
                out.append(str(p))
        return out

    def renders(self) -> list[dict]:
        out = []
        if self.renders_dir.exists():
            for p in sorted(self.renders_dir.rglob("*.mp4")):
                out.append({"path": str(p), "size": p.stat().st_size})
        return out

    def info(self) -> dict:
        return {
            "repo": str(self.repo),
            "renderer": str(self.renderer),
            "renderer_available": self.available(),
            "projects": self.projects(),
            "renders": self.renders()[:40],
            "integration": {
                "entry": "python main.py arkies <info|job|enhance|shot|episode>",
                "explicit_render": "python main.py arkies episode --repo REPO --project E001 --res 1080p --run-render --start 0 --end 2880 --width 960 --fps 24",
                "module": "arkies_integration.ARKIESIntegration",
                "does_not_modify": ["studio/", "src/", "projects/", "baseline/", "qa/"],
            },
        }

    # ------------------------------------------------------------ ARKIES render interface
    def render_command(self, project: str, start: int = 0, end: int = -1, width: int = 960, fps: int = 24,
                       name: str | None = None, out_dir: str = "renders", chunk: int = 48,
                       extra_args: list[str] | None = None) -> list[str]:
        """Build the ARKIES low-resolution render command (48 Hz tick range, like the studio)."""
        cmd = [sys.executable, str(self.renderer), project, "--fps", str(int(fps)), "--width", str(int(width)),
               "--out", out_dir, "--chunk", str(int(chunk))]
        if name:
            cmd += ["--name", name]
        if start and start > 0:
            cmd += ["--start", str(int(start))]
        if end is not None and end >= 0:
            cmd += ["--end", str(int(end))]
        if extra_args:
            cmd += list(extra_args)
        return cmd

    def render_output_path(self, project: str, name: str | None = None, out_dir: str = "renders") -> Path:
        base = self.repo / out_dir
        stem = name or project
        return base / f"{stem}.mp4"

    def run_render(self, cmd: list[str]) -> dict:
        """Run the ARKIES renderer. Requires the ARKIES runtime (Playwright, Chromium, FFmpeg)."""
        if not self.available():
            raise RuntimeError("ARKIES renderer not found (tools/render_studio.py). Point --repo at the repository.")
        r = subprocess.run(cmd, cwd=str(self.repo), capture_output=True, text=True)
        return {"returncode": r.returncode, "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:], "command": cmd}

    # ------------------------------------------------------------ AVEE side
    def avee_settings(self, input_path: str, project: str | None = None, mode: str = "balanced",
                      res: str = "1080p", output: str = "", extra: dict | None = None,
                      attach_subtitles: bool = True) -> Settings:
        """Settings for an ARKIES render: ARKIES anime profile, Telugu subtitles, audio preserved."""
        st = Settings(input_path=str(Path(input_path).resolve()))
        st.mode = mode if mode in MODES else "balanced"
        st.profile = "arkies_anime"
        st.content_override = "anime" if extra and extra.get("force_anime") else "auto"
        st.output_res = res
        st.output_path = output
        st.subtitle_protect = True
        st.keep_audio = True
        st.keep_subtitles = True
        st.subtitle_lang = "te"
        if attach_subtitles and project:
            st.subtitle_files = self.subtitle_files(project)
        if extra:
            known = set(Settings.__dataclass_fields__)
            for k, v in extra.items():
                if k in known:
                    setattr(st, k, v)
        return st

    def build_job(self, input_path: str, project: str | None = None, mode: str = "balanced", res: str = "1080p",
                  output: str = "", extra: dict | None = None) -> dict:
        """Return a plain settings dict accepted by `main.py enhance --job-id?` / the web API / batch queue."""
        return self.avee_settings(input_path, project, mode, res, output, extra).to_dict()

    def enhance(self, input_path: str, project: str | None = None, mode: str = "balanced", res: str = "1080p",
                output: str = "", extra: dict | None = None, quiet: bool = False) -> dict:
        from scheduler import Engine
        from model_manager import ensure_face_cascades
        ensure_face_cascades()
        st = self.avee_settings(input_path, project, mode, res, output, extra)
        engine = Engine(st, callbacks={"log": (lambda p: None if quiet else print(f"[{p.get('time')}] {p.get('message')}", flush=True))})
        return engine.run()


# ---------------------------------------------------------------------- CLI

def main(args) -> int:
    cmd = getattr(args, "arkies_cmd", "info")
    repo = args.repo or ""
    if cmd in ("info", "job", "shot", "episode") and not repo:
        print("Pass --repo /path/to/ARKIES-Animation-Studio", file=sys.stderr)
        return 2
    try:
        ark = ARKIESIntegration(repo) if repo else None
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2

    if cmd == "info":
        print(json.dumps(ark.info(), indent=2))
        return 0

    extra = {"target_fps": float(args.fps) if getattr(args, "target_fps", 0) else 0.0,
             "use_interpolation": bool(getattr(args, "target_fps", 0))}
    if cmd == "job":
        # Print the ARKIES low-res render command and the AVEE enhancement queue item.
        name = getattr(args, "name", None) or f"{args.project}_{args.width}p"
        rcmd = ark.render_command(args.project, args.start, args.end, args.width, args.fps, name=name)
        lowres = str(ark.render_output_path(args.project, name))
        job = ark.build_job(lowres, args.project, args.mode, args.res, args.output)
        print(json.dumps({"arkies_render_command": " ".join(rcmd), "low_res_output": lowres,
                          "avee_job": job}, indent=2, default=str))
        return 0

    if cmd in ("shot", "episode"):
        name = getattr(args, "name", None) or f"{args.project}_{args.width}p"
        input_path = args.input
        if getattr(args, "run_render", False) or not input_path:
            rcmd = ark.render_command(args.project, args.start, args.end, args.width, args.fps, name=name)
            print("ARKIES render:", " ".join(rcmd), flush=True)
            rr = ark.run_render(rcmd)
            if rr["returncode"] != 0:
                print(rr["stderr_tail"] or rr["stdout_tail"], file=sys.stderr)
                if not input_path:
                    return 1
            else:
                input_path = str(ark.render_output_path(args.project, name))
                print("ARKIES low-res render:", input_path, flush=True)
        if not input_path:
            print("No input video: pass --input or use --run-render", file=sys.stderr)
            return 2
        res = ark.enhance(input_path, args.project, args.mode, args.res, args.output, extra)
        from cli import _print_result
        _print_result(res)
        return 0 if res.get("status") in ("completed", "completed_with_warnings") else 1

    if cmd == "enhance":
        if not args.input:
            print("Pass --input <low-res ARKIES render>", file=sys.stderr)
            return 2
        repo_for_subs = ark if ark else None
        if repo_for_subs:
            res = ark.enhance(args.input, args.project, args.mode, args.res, args.output, extra)
        else:
            from scheduler import Engine
            st = Settings(input_path=str(Path(args.input).resolve()), mode=args.mode, profile="arkies_anime",
                          output_res=args.res, output_path=args.output)
            res = Engine(st).run()
        from cli import _print_result
        _print_result(res)
        return 0 if res.get("status") in ("completed", "completed_with_warnings") else 1
    return 0


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="ARKIES <-> AVEE integration")
    p.add_argument("arkies_cmd", nargs="?", default="info", choices=["info", "job", "enhance", "shot", "episode"])
    p.add_argument("--repo", default="")
    p.add_argument("--project", default="E001")
    p.add_argument("--input", default="")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=-1)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--fps", type=float, default=24.0)
    p.add_argument("--mode", default="balanced", choices=list(MODES))
    p.add_argument("--res", default="1080p")
    p.add_argument("--output", default="")
    p.add_argument("--run-render", action="store_true")
    sys.exit(main(p.parse_args()))
