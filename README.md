# ARKIES VIDEO ENHANCEMENT ENGINE (AVEE V1)

AI video restoration, super-resolution and temporal enhancement engine built for
**ARKIES Animation Studio** and the Telugu cultivation anime series **ADRISHYA AGNI**.

AVEE turns low-resolution renders (240p-720p) into 1080p, 1440p or 4K video with real
neural super-resolution (Real-ESRGAN), temporal stabilization, anime-specific refinement,
optional RIFE frame interpolation, Telugu audio/subtitle preservation, resumable
checkpointing, automated quality control, a dark web UI and a CLI.

Everything runs **offline** after installation. All models and dependencies are free and
open source. Nothing in this file is claimed without having been run - see
[Tested vs untested](#tested-vs-untested) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Quick start

```bash
# 1) Install (pick your OS). Creates .venv, installs FFmpeg + deps, downloads and verifies models.
bash scripts/install_linux.sh            # Linux / Ubuntu
bash scripts/install_macos.sh            # macOS (Intel and Apple Silicon)
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1   # Windows

# 2) Check the host
.venv/bin/python main.py system          # or: python main.py system

# 3) Enhance a video (same command again resumes an interrupted job)
.venv/bin/python main.py enhance input.mp4 --mode fast --res 1080p -o output.mp4

# 4) Start the web UI (also reachable from an Android phone on the same Wi-Fi)
.venv/bin/python main.py serve --host 0.0.0.0 --port 8000
#    then open http://<computer-ip>:8000

# 5) Or use the ready-made apps (desktop launcher + Android app): see app/README.md
bash app/desktop/avee-launcher.sh          # Linux (Windows: app\desktop\AVEE.bat, macOS: app/desktop/AVEE.command)
#    Android APK: app/android (./gradlew assembleDebug) or Actions artifact AVEE-android-debug-apk
```

## Processing modes

| Mode | CLI name | Intended input -> output | Behaviour |
|---|---|---|---|
| Level 1 - Fast | `fast` | 540p -> 1080p | Light restoration, compact anime SR model, low memory |
| Level 2 - Balanced | `balanced` | 720p -> 1080p | Balanced quality and time |
| Level 3 - Ultra Detail | `ultra` | 480p -> 1080p | Strong restoration and reconstruction |
| Level 4 - Cinematic 4K | `cinematic4k` | 720p+ -> 4K | Strong SR, temporal consistency, up to 2 SR passes, grading/grain |
| Level 5 - Maximum Restoration | `maximum` | severely compressed / tiny sources | Heaviest restoration, up to 2 passes, reports when source limits detail |
| Custom | `custom` | any | Every parameter taken from the settings |

Mode defaults live in `config.py` (`MODES`); profile defaults (denoise, detail, sharpen,
temporal, refine, grade, grain, subtitle protection) live in `profiles/*.json`.

## Pipeline (8 stages)

1. **Input restoration** (`restoration.py`) - adaptive denoise, deblocking, deband, controlled
   deblurring, chroma artifact fix, texture protection. Flat areas are smoothed more than
   textured areas (gradient + texture map), so line art and grain survive.
2. **Intelligent detail** (`restoration.py: enhance_detail_only`) - guided-filter detail layer
   with luma-only micro-contrast, masked away from flat fills and the subtitle band.
3. **AI super-resolution** (`super_resolution.py`) - Real-ESRGAN architectures implemented in
   PyTorch: `SRVGGNetCompact` (`realesr-animevideov3`) and `RRDBNet` x2/x4/anime-6B.
   Tiled inference with overlapping tiles and Hann-window blending; 2x/3x/4x/custom targets;
   second pass when the mode asks for it. Anime4K is an optional external backend
   (`anime4k.py`, `--anime4k`), not bundled.
4. **Temporal consistency** (`temporal.py`) - DIS optical flow, scene-cut detection (MAD +
   flow), occlusion/consistency masks, motion-compensated detail stabilization, flicker
   damping. Never blends across a cut; falls back to the current frame when flow is unreliable.
5. **ARKIES anime refinement** (`anime_refinement.py`) - cel-shaded flat-area protection, clean
   outline enhancement, soft highlight roll-off, face-protected areas, and absolute protection
   of the burned-in subtitle band.
6. **Optional motion enhancement** (`interpolation.py`) - RIFE 4.9 via ONNX Runtime (24/30/48/60
   fps). Off by default; source frame rate is kept unless `--fps`/`--interpolate` is given.
   Frames above 0.6 MP are interpolated in overlapping tiles (memory-bounded; a full 1080p frame
   needs several GB otherwise and was OOM-killed on the 4 GB test host). QA measured detail
   flicker between source and interpolated frames on the calm test clip, so review interpolation
   output visually before production use.
7. **Cinematic finishing** (`color_grading.py`) - adaptive sharpening, local contrast, shadow
   lift, highlight roll-off, optional saturation/grade and grain. Subtitle band is preserved.
8. **Audio and subtitle preservation** (`audio.py`) - audio stream copied when compatible
   (otherwise re-encoded), embedded subtitle tracks kept, extra `.srt`/`.ass`/`.vtt` muxed with
   language tag (default `te`), UTF-8 Telugu text, burned-in subtitle band protected from
   distortion in stages 1, 2, 5 and 7.

## Intelligent analysis (`analyzer.py`)

Before processing AVEE samples frames and reports: resolution/aspect/orientation, fps, codec,
bitrate, compression artifact score (blockiness + ringing), noise, banding, blur, edge
sharpness, motion (DIS flow), scene cuts, face count (YuNet), burned-in subtitle band and
soft subtitle streams, audio streams, hardware, and a time estimate. It classifies content as
`anime`, `cel`, `realistic` or `mixed` and picks the profile and SR model (`config.resolve_plan`).

## Command-line interface

```
python main.py system [--json]                 # hardware, encoders, model status
python main.py models [--download]             # list / download + SHA-256 verify models
python main.py analyze input.mp4 [--plan]      # analysis (+ resolved plan)
python main.py enhance input.mp4 --mode fast --res 1080p -o out.mp4
python main.py batch a.mp4 b.mp4 --out-dir out/ --mode balanced --report batch.json
python main.py batch --queue queue.json --out-dir out/     # queue.json = list of Settings dicts/paths
python main.py compare before.mp4 after.mp4 -o compare.mp4 [--left "Original" --right "AVEE"]
python main.py benchmark [--quick] [--tests 1,2,4]
python main.py serve --host 0.0.0.0 --port 8000
python main.py arkies info|job|enhance|shot|episode ...    # see docs/ARKIES_INTEGRATION.md
```

Useful `enhance` options: `--mode`, `--profile auto|arkies_anime|anime_general|realistic|mixed`,
`--res 1080p|1440p|4K|custom --width W --height H`, `--fps 24|30|48|60` (enables RIFE),
strength sliders `--denoise --deblock --deband --deblur --detail --sharpen --temporal --refine
--contrast --color --grain` (0..1), stage switches `--no-restoration --no-temporal
--no-refinement --no-finishing`, `--subtitle file.srt --subtitle-lang te`, `--codec
h264|h265|av1 --crf --preset`, `--tile --overlap --threads --device cpu|cuda|mps|auto`,
`--segment-frames`, `--job-id`, `--keep-temp`, `--no-qc --qc-retries N`, `--quiet --json`.

## Web interface (`frontend/`, `server.py`)

FastAPI server + single-page dark UI. Start with `python main.py serve --host 0.0.0.0 --port 8000`.
Open it from the computer or from an Android phone on the same network (it is a responsive
web page; the AVEE Android app in `app/android` shows the same UI in a WebView). Features: drag-and-drop import, content analysis and plan
display, mode/profile/resolution selectors, all strength sliders with auto defaults, hardware
device selector, batch queue, live progress with ETA and memory, pause/resume/cancel/delete,
synchronized before/after videos, interactive comparison slider (drag divider), comparison
video download and output export. REST + SSE endpoints: `/api/system`, `/api/upload`,
`/api/analyze`, `/api/jobs` (GET/POST), `/api/jobs/{id}` (GET/DELETE), `/api/jobs/{id}/pause`,
`/resume`, `/cancel`, `/events` (SSE), `/preview/{before|after}?t=`, `/file/{source|output|comparison}`,
`/api/health`.

## Checkpoints and recovery (`checkpoint.py`, `scheduler.py`)

Each job gets a deterministic `job_id` (`<stem>_<mode>_<planhash8>`, or `--job-id`). Work is split
into frame segments stored in `output/jobs/<job_id>/` (`seg_%05d_a<attempt>.mp4`). After each
segment the checkpoint records frame ranges, input identity (path, size, mtime, SHA-256), plan
hash and per-segment SHA-256. On restart with the same command:

- completed segments whose files still match their SHA-256 are reused (not re-processed);
- corrupted or missing segment files are dropped and rebuilt;
- a changed input file or changed settings start a new job instead of mixing results;
- a completed job returns the cached result immediately.

Pause/cancel keeps the checkpoint; the next run resumes. Individual shots or episodes can be
processed separately with `--start/--end` helpers in the ARKIES module or by batch.

## Quality control (`quality_control.py`)

Eight deterministic roles: 1 analysis, 2 restoration, 3 super-resolution, 4 temporal consistency,
5 anime refinement, 6 performance optimization, 7 quality assurance, 8 final encoding.
`FrameMonitor` records per-frame metrics against a Lanczos baseline of the source; the QA
evaluator flags: facial distortion / face-count changes, identity/appearance jumps, excessive
sharpening, texture hallucination (detail over-amplification), flicker, ghosting, color shift,
missing frames, duplicate frames, black frames, audio sync errors, subtitle corruption, and tile
boundary seams. Failed segments get bounded retries (`--qc-retries`, default 2) with reduced
strengths; if quality still fails the best verified attempt is kept and the limitation is
reported in `qc_report.json`. Every job writes `qc_report.json` and a final stream/frame/audio
verification.

## ARKIES Animation Studio integration

`arkies_integration.py` is an independent module that does not modify the ARKIES renderer.
See [docs/ARKIES_INTEGRATION.md](docs/ARKIES_INTEGRATION.md).

## Installation details

- Linux: `scripts/install_linux.sh` (uses system FFmpeg or downloads a static GPL build to `./bin`).
- macOS: `scripts/install_macos.sh` (Homebrew FFmpeg or `./bin`); PyTorch MPS is used when present.
- Windows: `scripts/install_windows.ps1` or `install_windows.bat`.
- Models: `scripts/download_models.py` (or `python main.py models --download`) downloads and
  verifies SHA-256 against `models/manifest.json` (the manifest is generated from the registry
  in `model_manager.py`).
- Optional Anime4KCPP backend: `scripts/install_anime4k.sh` (builds from source). Not installed by default.
- Optional benchmark metric: `pip install lpips` (AlexNet weights download on first use).

### Model licenses and sources

| Model | Use | Source | License |
|---|---|---|---|
| `realesr-animevideov3.pth` | Anime SR, default | xinntao/Real-ESRGAN v0.2.5.0 | BSD-3-Clause |
| `RealESRGAN_x4plus_anime_6B.pth` | Anime SR (heavy) | xinntao/Real-ESRGAN v0.2.2.4 | BSD-3-Clause |
| `RealESRGAN_x4plus.pth` | Realistic SR x4 | xinntao/Real-ESRGAN v0.1.0 | BSD-3-Clause |
| `RealESRGAN_x2plus.pth` | Realistic SR x2 | xinntao/Real-ESRGAN v0.2.1 | BSD-3-Clause |
| `rife49.onnx` | Frame interpolation | RIFE 4.9 (hzwer/ECCV2022-RIFE), ONNX export by yuvraj108c | MIT |
| `face_detection_yunet_2023mar.onnx` | Face detection | OpenCV Zoo | MIT |
| LPIPS + AlexNet (benchmark only) | Quality metric | richzhang/PerceptualSimilarity; torchvision | BSD-2-Clause / BSD-3-Clause |

## Tested vs untested

This matters: AVEE was developed in a CPU-only Linux container (2 cores, 4 GB RAM, no GPU,
no Vulkan, no Chromium/Playwright). Here is what was actually run and what was not.

**Verified on this host (real runs, see docs/BENCHMARKS.md and tests/):**
- Full CLI end-to-end enhancement (360p and 540p -> 1080p, 720p -> 1080p, 480p compressed ->
  1080p, 720p -> 4K, 720p -> 1440p custom) with Real-ESRGAN super-resolution.
- Analysis and plan selection; tiling seamlessness; temporal stage; anime refinement; finishing;
  QC and final checks; audio copy + AAC mux; soft subtitle muxing with Telugu UTF-8 SRT;
  burned-in subtitle band protection.
- Checkpoint recovery after a real SIGKILL; tile-size memory comparison.
- RIFE interpolation (ONNX Runtime, CPU, tiled at 1080p) on short clips: 24 -> 48 fps output
  with audio kept. QA flagged detail flicker on the interpolated frames; the job completed and
  kept the best verified attempt. Interpolation is off by default.
- Web UI server endpoints and page load in a browser.
- Desktop launcher (`app/desktop/avee_launcher.py`) on Linux without a display: starts the server,
  waits for `/api/health`, prints the local and phone URLs, stops the server on Ctrl+C.
- Android app (`app/android`): debug APK built with Gradle 8.7 / AGP 8.5.2 (compileSdk 34,
  minSdk 24), verified with `aapt2 dump badging` and `apksigner verify`.

**Implemented but NOT run on this host (blocker in brackets):**
- CUDA / FP16 on GPU [no NVIDIA GPU]; Apple MPS [no macOS host]; `--device cuda|mps` paths.
- Vulkan / NCNN inference [no Vulkan loader or GPU; FFmpeg binary has no Vulkan filters].
  AVEE uses PyTorch + ONNX Runtime instead of NCNN; this is a deliberate implementation choice.
- Realistic-profile full video run with RRDB x4plus / x2plus [models load and forward-tested on
  small crops, but a full realistic video job was not run on this 2-core CPU - about 4-8x slower
  than the anime model]. A CUDA machine is recommended.
- Anime4K [external `ac` binary is not available; `--anime4k` gives a clear error if missing;
  the install script was not run]. Anime4K v4 GLSL shaders need a GPU shader pipeline that AVEE
  does not implement.
- RealBasicVSR [not integrated; too heavy for CPU-only hosts. The temporal stage covers the
  frame-consistency requirement].
- Windows and macOS installers [written from the Linux-tested steps, not executed].
- Hardware encoders (NVENC/QSV/AMF/VideoToolbox) [not present in this container; detection and
  fallback are implemented and CPU libx264 was verified].
- `.ass`/`.vtt` soft subtitle muxing and embedded subtitle pass-through [SRT soft mux verified;
  others are handled by the same FFmpeg path but not run here].
- ARKIES `render_studio.py` invocation [`--run-render` needs Playwright + Chromium, not installed
  here; AVEE's ARKIES interface was tested with a fake project on disk].
- AVEE Android app on a real phone or emulator [no device here: install, WebView layout, file
  picker, downloads to Movies/AVEE and the error screen are untested on hardware].
- Windows and macOS desktop launchers [same Python launcher as Linux, but not executed on
  Windows/macOS hosts].

## Project structure

```
main.py config.py analyzer.py hardware.py model_manager.py
restoration.py super_resolution.py temporal.py anime_refinement.py
interpolation.py color_grading.py anime4k.py image_ops.py
quality_control.py scheduler.py checkpoint.py encoder.py audio.py metrics.py
cli.py server.py arkies_integration.py
frontend/            index.html, style.css, app.js
app/                 desktop launchers (Windows/Linux/macOS), Android app project, icons
.github/              workflows/android-apk.yml (cloud APK build)
profiles/            arkies_anime.json, anime_general.json, realistic.json, mixed.json
models/              manifest.json (generated) + weights/ + face/ (downloaded separately)
scripts/             install_linux.sh, install_macos.sh, install_windows.ps1/.bat,
                     install_anime4k.sh, download_models.py
tests/               test_avee.py (unittest suite)
benchmarks/          run_benchmarks.py, BENCHMARK_REPORT.md, report.json
examples/            source clips, native 1080p reference, Telugu SRT, output/ demos
docs/                USER_GUIDE.md, ARCHITECTURE.md, ARKIES_INTEGRATION.md, BENCHMARKS.md
output/              jobs/<job_id>/ outputs, uploads/ (web UI)
```

## Limitations

- CPU-only enhancement is slow (see measured s/frame in docs/BENCHMARKS.md). Use a CUDA GPU for
  production episodes.
- Super-resolution cannot recover details that are not in the source. Level 5 reports this when
  source quality limits recovery; it never invents credits the source does not support.
- On clean ARKIES renders that are only 1.5x-2x below the target, plain Lanczos can be closer to
  the native 1080p reference in PSNR/SSIM than AVEE's re-synthesized detail (measured in
  docs/BENCHMARKS.md); AVEE's gain is clear on compressed or very low resolution sources.
- The `mixed` / `realistic` profiles use RRDB models that are 7x-19x slower on CPU than the
  anime model. Use a GPU for those on long videos.
- Face protection uses a YuNet face box mask, not a full identity-recognition model.
- The web UI is served over HTTP without authentication; run it only on a trusted local network.
- The Android app is a WebView wrapper for the AVEE web UI. It needs the AVEE server running
  on a computer on the same Wi-Fi; it does not run the AI models on the phone.

## Documentation

- [docs/USER_GUIDE.md](docs/USER_GUIDE.md) - install, CLI, web UI, settings, troubleshooting
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - modules, job flow, memory model, QC roles
- [docs/ARKIES_INTEGRATION.md](docs/ARKIES_INTEGRATION.md) - ARKIES interface and workflow
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) - measured results of tests 1-8 and interpretation
- [benchmarks/BENCHMARK_REPORT.md](benchmarks/BENCHMARK_REPORT.md) - full generated tables
- [examples/README.md](examples/README.md) - test media provenance and demo outputs

## License

MIT (see `LICENSE`). Third-party model weights keep their own licenses (table above).
