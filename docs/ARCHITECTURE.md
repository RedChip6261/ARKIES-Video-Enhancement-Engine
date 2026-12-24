# AVEE V1 architecture

## Module map

| Module | Role |
|---|---|
| `main.py` | Entry point (`python main.py <command>`) |
| `config.py` | Paths, `MODES`, `Settings`, `output_dimensions`, `resolve_plan`, `estimate_time` |
| `hardware.py` | CPU/RAM/GPU (CUDA, MPS), ONNX providers, Vulkan/Anime4K checks, FFmpeg encoders, device choice, thread setup, hardware encoder pick, memory snapshot |
| `model_manager.py` | Model registry (URL, SHA-256, size, license), download, verify, persistent `ModelCache` (SR models stay loaded across segments), face detector path |
| `analyzer.py` | Video analysis: container stats, quality metrics, motion, scene cuts, YuNet faces, burned-in subtitle band, soft subtitle/audio streams, content classification |
| `image_ops.py` | Float/uint8 conversions, BGR<->YCrCb luma ops, guided filter, Gaussian/Laplacian detail, subtitle mask, flat/texture masks, color helpers |
| `restoration.py` | Stage 1 restoration (denoise, deblock, deband, deblur, chroma fix) and Stage 2 detail enhancement |
| `super_resolution.py` | `SRVGGNetCompact`, `RRDBNet` (x2 uses pixel-unshuffle before `conv_first`), `SRModel` (load, FP16, forward tile, device), `upscale_tiled` with Hann-window overlap blending, `upscale_to_target` (multi-pass, final Lanczos step for non-native ratios) |
| `anime_refinement.py` | Stage 5 ARKIES anime profile: outline enhancement, flat-fill protection, soft highlight, skin/face protection, absolute subtitle-band protection |
| `color_grading.py` | Stage 7 finishing: sharpening, local contrast, shadow lift, highlight roll-off, saturation/grade, grain, subtitle protection |
| `temporal.py` | Stage 4: DIS flow, scene-cut detector, occlusion/consistency masks, motion-compensated detail stabilization, flicker damping, state reset on cuts, lookahead for interpolation |
| `interpolation.py` | Stage 6: RIFE 4.9 ONNX Runtime interpolator (24/30/48/60 fps) |
| `anime4k.py` | Optional external Anime4KCPP `ac` CLI wrapper; clear `Anime4KUnavailable` error when missing |
| `metrics.py` | PSNR, SSIM, LPIPS (optional), temporal pair metrics (static flicker, delta error), sharpness, color shift |
| `quality_control.py` | `FrameMonitor` (per-frame metrics, face count, seam ratio, subtitle edge ratio), `evaluate_segment` (flags), `retry_advice`, final report builder, final checks |
| `checkpoint.py` | Input identity (path, size, mtime, SHA-256), plan hash, `Checkpoint` (load/save, segment state, resume count) |
| `encoder.py` | `FFmpegWriter` (raw rgb24 frames -> libx264/h265/av1 or hardware encoder), `FrameReader` (sequential decode at target size/fps), `concat_segments`, `probe_output`, `read_single_frame`, `create_comparison_video` |
| `audio.py` | `plan_audio_mux`, `mux_final` (audio copy/encode, embedded + extra subtitles, language tags, `-shortest`-safe handling), `slice_subtitle_file` (UTF-8 SRT slice/retime), `verify_audio_preservation` |
| `scheduler.py` | `Engine`: analyze -> plan -> segments -> retries -> assemble -> mux -> comparison -> report; pause/cancel controls; callbacks (progress/stage/log); cached completed-job return |
| `cli.py` | Argument parser and commands (`system`, `models`, `analyze`, `enhance`, `batch`, `compare`, `benchmark`, `serve`, `arkies`) |
| `server.py` | FastAPI app: upload, analyze, jobs, SSE events, pause/resume/cancel/delete, preview frames, file streaming |
| `arkies_integration.py` | ARKIES interface (see `ARKIES_INTEGRATION.md`) |

## Job flow

```
analyze_video() -> resolve_plan() -> checkpoint (resume / new job)
  for each segment (frame range, output pull model):
      for attempt in 1..1+qc_retries:
          read source frames -> restoration -> detail -> SR (tiled) -> temporal -> refine -> finish
          -> FFmpegWriter -> segment mp4 + per-frame metrics
          temporal state seeded from last frame of previous segment (no seam at joins)
          QA evaluate_segment -> pass ? next : retry_advice (lower strengths)
  concat segments -> mux audio + subtitles -> verify streams/frames/audio
  comparison video -> qc_report.json -> cleanup segments unless keep-temp
```

## Interpolation pull model

With interpolation to `target_fps`, segment `[start, end)` emits output frames
`j in [ceil(start*out/src), ceil(end*out/src))`, `total_out = round(N*out/src)`. A one-frame
source lookahead is read so the last output frame of a segment can be interpolated; the
temporal state is seeded from the last frame of the previous segment file.

## Model choice (`resolve_plan`)

- Anime/cel content: `realesr-animevideov3` on CPU. `RealESRGAN_x4plus_anime_6B` on CUDA/MPS for
  `ultra` and `maximum` modes.
- Realistic content: `RealESRGAN_x2plus` when the needed scale is <= 2.05x (one native pass),
  otherwise `RealESRGAN_x4plus`.
- Passes: ceil(log(scale)/log(native_scale)), capped by the mode's `max_passes` (2 for
  `cinematic4k`, `maximum`, `custom`; 1 otherwise). A final Lanczos resize reaches the exact
  target size when the ratio is not an exact model multiple.

## Memory model

- Streaming FFmpeg decode -> rgb24 frames one at a time; writer spawns one FFmpeg per segment.
- SR tiles are 256 px (CPU) or 384 px (CUDA) with 16 px overlap; tiles are blended on the fly.
- `--max-memory-mb` lowers the tile size when the measured RSS approaches the limit.
- Models are cached once per process (`ModelCache`); no per-frame loading.
- Segments are small MP4 files, not PNG sequences.

## Deterministic QC roles

1. Video analysis (`analyzer.py`)
2. Restoration (`FrameMonitor` noise/compression/sharpness before/after)
3. Super-resolution (detail gain, sharpening ratio, seam ratio)
4. Temporal consistency (static flicker, delta error, ghosting indicator, cuts respected)
5. Anime refinement (flat-zone deviation, subtitle edge ratio, color shift)
6. Performance optimization (timings per stage, peak RSS/VRAM, ETA calibration)
7. Quality assurance (`evaluate_segment` flags + `retry_advice` + best attempt kept)
8. Final encoding (`probe_output`, concat, audio/subtitle verification, final checks)
