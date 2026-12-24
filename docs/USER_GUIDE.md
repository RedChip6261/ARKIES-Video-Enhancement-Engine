# AVEE V1 user guide

## 1. Install

| OS | Command | Notes |
|---|---|---|
| Linux | `bash scripts/install_linux.sh` | Uses system FFmpeg or downloads a static GPL build into `./bin`. CPU PyTorch by default; edit the script to install CUDA wheels (`--index-url https://download.pytorch.org/whl/cu124`). |
| macOS | `bash scripts/install_macos.sh` | Homebrew FFmpeg or `./bin`; PyTorch MPS is detected automatically. |
| Windows | `powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1` | or `scripts\install_windows.bat` |

The installer creates `.venv`, installs `requirements.txt`, installs LPIPS (optional), then runs
`scripts/download_models.py` which downloads every model and verifies its SHA-256.

Re-verify at any time:

```bash
python scripts/download_models.py --verify-only
python main.py models
```

If a model is missing or fails verification, AVEE stops with a clear error. It never silently
falls back to bicubic/Lanczos resizing.

## 2. First check

```bash
python main.py system            # hardware, devices, encoders, model status
python main.py analyze my_video.mp4 --plan
```

`analyze` prints: resolution/orientation, fps, codec, bitrate, compression/noise/banding/blur
scores, motion, scene cuts, faces, burned-in subtitle band, audio/subtitle streams, content
class and the selected plan (profile, SR model, target size, stages, time estimate).

## 3. Enhance

```bash
# Fast 540p -> 1080p anime
python main.py enhance render_540p.mp4 --mode fast --res 1080p -o render_1080p.mp4

# Balanced 720p -> 1080p
python main.py enhance render_720p.mp4 --mode balanced --res 1080p

# 480p compressed -> 1080p ultra detail
python main.py enhance old_480p.mp4 --mode ultra --res 1080p

# 720p -> 4K
python main.py enhance render_720p.mp4 --mode cinematic4k --res 4K

# Custom: 1440p, no temporal, stronger denoise, Telugu soft subtitle
python main.py enhance in.mp4 --mode custom --res 1440p --no-temporal --denoise 0.9 \
    --subtitle production/E001.srt --subtitle-lang te

# Interpolate 24 -> 48 fps (RIFE)
python main.py enhance in.mp4 --mode fast --res 1080p --fps 48

# Vertical, horizontal or square inputs keep their aspect ratio automatically
```

Output defaults to `output/jobs/<job_id>/<stem>_avee_<res>.mp4`. A `<stem>_comparison.mp4`
(before | after side by side, downscaled panels for >1600 px outputs) and `qc_report.json` are
written next to it.

### Strength sliders (0..1, default from mode + profile)

`--denoise --deblock --deband --deblur --detail --sharpen --temporal --refine --contrast
--color --grain`. `--color` is the cinematic grade + saturation amount; `--grain` adds
controlled film grain in finishing.

### Stage switches

`--no-restoration --no-temporal --no-refinement --no-finishing`. Super-resolution is always on.

### Hardware and performance

- `--device auto|cpu|cuda|mps`. `auto` chooses CUDA, then MPS, then CPU.
- `--tile N --overlap M`: SR tile size and overlap. Auto picks 256 (or 192 for large inputs) on CPU;
  larger tiles are faster but use more RAM.
- `--threads N`: CPU threads (0 = all logical cores).
- `--segment-frames N`: frames per checkpoint segment (mode defaults 24, 12 for 4K).
- `--max-memory-mb N`: memory ceiling (0 = auto). Used for adaptive tile reduction.
- FP16 is enabled automatically on CUDA/MPS only.

### Resumable jobs

Re-run the same command after a crash, Ctrl+C or `cancel` in the web UI. Completed segments
are verified by SHA-256 and reused. Use `--job-id my_shot` to name a job explicitly.
`--keep-temp` keeps the per-segment files after completion.

## 4. Batch processing

```bash
python main.py batch ep01.mp4 ep02.mp4 --out-dir enhanced/ --mode fast --res 1080p --report batch.json
python main.py batch --queue queue.json --out-dir enhanced/
```

`queue.json` is a list of paths or settings dicts (for example from `arkies_integration.build_job`).

## 5. Comparison video

```bash
python main.py compare original.mp4 enhanced.mp4 -o compare.mp4 --left "Original 540p" --right "AVEE 1080p"
```

## 6. Web UI

```bash
python main.py serve --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` on the same computer or `http://<computer-ip>:8000` from an Android
browser on the same Wi-Fi network. Steps in the UI:

1. Drop a video (or click to choose). The server stores it in `output/uploads/`.
2. Press **Analyze** to see content class, quality scores, subtitle band and the plan.
3. Pick mode, profile, resolution, fps, device and adjust the sliders (checkboxes enable manual
   values; unchecked sliders follow the mode/profile defaults).
4. Press **Enhance**. Progress, ETA, memory and per-segment state update live.
5. Use **Pause**, **Resume**, **Cancel**; cancelled jobs resume from the checkpoint.
6. When done: synchronized source/enhanced players, comparison slider, frame preview, and
   download buttons for the output and the comparison video.

The server has no login. Use it only on a trusted local network.

## 7. Checkpoints and QC files

`output/jobs/<job_id>/`:

| File | Content |
|---|---|
| `checkpoint.json` | Input identity, plan hash, settings, completed segments, frame ranges, SHA-256, resumed count |
| `qc_report.json` | Per-segment and per-frame metrics, QA flags, retries, best attempt, stage timings, memory, final checks |
| `analysis.json`, `plan.json` | Analysis and resolved plan used for the job |
| `seg_*.mp4` | Segment files (kept with `--keep-temp`, otherwise removed after completion) |

## 8. Troubleshooting

- **"Model missing or checksum mismatch"**: run `python scripts/download_models.py`.
- **"Anime4KCPP `ac` not found"**: `--anime4k` needs the external Anime4KCPP CLI; omit the flag or
  run `scripts/install_anime4k.sh` on a machine with a C++ toolchain and a GPU.
- **Slow on CPU**: the animevideov3 model is the only practical choice on CPU. Use `--mode fast`,
  CUDA when available, and smaller clips while tuning.
- **Output keeps a burned-in subtitle blurry/sharp mismatch**: AVEE protects the detected subtitle
  band. If detection missed it, pass `--no-subtitle-protect` only if subtitles should be enhanced
  like normal image content.
