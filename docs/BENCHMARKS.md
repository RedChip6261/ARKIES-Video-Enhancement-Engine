# AVEE V1 - measured benchmarks and validation

All numbers on this page come from real runs of `benchmarks/run_benchmarks.py` on the
development host. Raw data: `benchmarks/report.json`; the auto-generated tables are in
`benchmarks/BENCHMARK_REPORT.md`.

## Environment

| Item | Value |
|---|---|
| CPU | 2 logical cores (x86-64 container, no GPU) |
| RAM | 4096 MB |
| GPU / CUDA / MPS | none |
| Vulkan loader | not available |
| PyTorch | 2.16.0+cpu |
| ONNX Runtime | CPUExecutionProvider only (no CUDA/DirectML provider) |
| FFmpeg | static GPL build in `./bin` (libx264, libx265, libaom, AAC) |
| Models | realesr-animevideov3, RealESRGAN_x4plus_anime_6B, x4plus, x2plus, rife49.onnx, YuNet (all SHA-256 verified) |

Test material: ARKIES Animation Studio renders (vertical 9:16, 24 fps, Telugu).
`examples/reference/reference_arkies_1080p_2s.mp4` is a native 1080x1920 clip of
`BENCH15_Cinematic_L4.mp4`; low-resolution inputs are made from it with Lanczos downscaling and
compared against the original 1080p frames. Reproduce with:

```bash
python benchmarks/run_benchmarks.py --tests micro,tiling,1,2,3,4,5,6,7,8,interp
```

## Summary of results

| Test | Setup | Result |
|---|---|---|
| 1 | 540x960 -> 1080x1920, 24 frames, mode `fast` | Completed, 11.60 s/frame, peak RSS 1481 MB, QA passed, all final checks ok. PSNR 31.32 dB, SSIM 0.9347, LPIPS 0.0834 (Lanczos: 33.33 dB / 0.941 / 0.085) |
| 2 | 720x1280 -> 1080x1920, 8 frames, mode `balanced` | Completed, 17.56 s/frame, peak RSS 2006 MB, QA passed. PSNR 31.37 dB, SSIM 0.9414, LPIPS 0.0665 (Lanczos: 35.10 dB / 0.9555 / 0.0329) |
| 3 | 480x854 CRF 40 compressed -> 1080x1920, 8 frames, mode `ultra` | Completed, 6.82 s/frame (the pre-job analysis is not counted), QA passed. PSNR 25.25 dB, SSIM 0.8121, LPIPS 0.2680 (Lanczos: 25.45 dB / 0.7893 / 0.3942) |
| 4 | 540x960 fast motion -> 1080x1920, 12 frames, temporal ON vs OFF | ON: static flicker 0.8202, delta error 3.232, PSNR 31.34 dB. OFF: 0.8284, 3.268, 31.28 dB. ON is slightly better on all three |
| 5 | 360x640 Telugu clip -> 1080x1920, 12 frames, AAC + E001 Telugu SRT | Audio stream copied (AAC stereo 48 kHz), A/V duration delta 0.0 s, soft subtitle stream present (mov_text, language `te`), Telugu text extracted intact, burned-in subtitle edge ratio 1.03 (limit 0.6-1.6) |
| 6 | 8-frame job (2 segments of 4 frames), SIGKILL after the first segment, same command resumed | Killed at 35.1 s with status `in_progress` and segment 0 on disk. The same command resumed: segment 0 file unchanged (SHA-256 + mtime), only segment 1 processed (`segments_in_final_report: [0, 1]`), 8-frame 1080p output, final checks ok, `passed: true` |
| 7 | 360x640 -> 1080x1920, 4 frames, fixed anime profile, tile 96 vs 256 | tile 96: peak RSS 1073 MB, 7.57 s/frame. tile 256: peak RSS 1093 MB, 8.77 s/frame |
| 8 | 720x1280 -> 4K (2160x3840), 2 frames, mode `cinematic4k` | Completed, 2160x3840 24 fps H.264 output, 24.97 s/frame, peak RSS 2288 MB, 64 Mbps at CRF 16. No native 4K reference exists, so no PSNR/SSIM is claimed |
| extra | 540x960 6 frames (quick run: 4 frames), 24 -> 48 fps via RIFE, mode `fast` | 1080x1920 @ 48 fps, 8 frames, audio sync ok. QA flagged `flicker` on the interpolated frames; bounded retry kept the best attempt and the job completed |

## Quality metrics (against the native 1080p ARKIES reference)

### Test 1 - 540p -> 1080p (`fast`), 24 frames

| Method | PSNR (dB) | SSIM | LPIPS | Sharpness (Laplacian var) | Static flicker | Temporal delta error |
|---|---|---|---|---|---|---|
| AVEE (Real-ESRGAN anime video v3) | 31.32 | 0.9347 | 0.0834 | 370.3 | 0.639 | 3.100 |
| Lanczos | 33.33 | 0.9410 | 0.0850 | 63.6 | 0.521 | 2.117 |
| Bicubic | 33.20 | 0.9415 | 0.0882 | 61.9 | 0.485 | 2.146 |

### Test 2 - 720p -> 1080p (`balanced`), 8 frames

| Method | PSNR (dB) | SSIM | LPIPS | Sharpness | Static flicker | Temporal delta error |
|---|---|---|---|---|---|---|
| AVEE | 31.37 | 0.9414 | 0.0665 | 586.2 | 0.646 | 3.051 |
| Lanczos | 35.10 | 0.9555 | 0.0329 | 133.7 | 0.548 | 1.756 |
| Bicubic | 35.03 | 0.9565 | 0.0345 | 124.3 | 0.525 | 1.773 |

### Test 3 - 480p compressed (CRF 40) -> 1080p (`ultra`), 8 frames

| Method | PSNR (dB) | SSIM | LPIPS | Sharpness | Static flicker | Temporal delta error |
|---|---|---|---|---|---|---|
| AVEE | 25.25 | 0.8121 | 0.2680 | 239.1 | 0.517 | 6.107 |
| Lanczos | 25.45 | 0.7893 | 0.3942 | 27.6 | 0.309 | 5.999 |
| Bicubic | 25.47 | 0.7905 | 0.3953 | 28.2 | 0.294 | 5.990 |

### Test 4 - fast-motion clip (measured mean DIS flow 6.28 px/pair, fast-motion ratio 0.090), 12 frames

| Run | PSNR (dB) | SSIM | LPIPS | Sharpness | Static flicker | Temporal delta error |
|---|---|---|---|---|---|---|
| Temporal ON (strength 0.85) | 31.34 | 0.9249 | 0.0767 | 312.2 | 0.8202 | 3.232 |
| Temporal OFF | 31.28 | 0.9246 | 0.0776 | 324.7 | 0.8284 | 3.268 |
| Lanczos (baseline) | 33.72 | 0.9324 | 0.0688 | 53.3 | 0.667 | 2.390 |

## What these numbers mean (honest reading)

- **On clean synthetic ARKIES renders that are only 1.5x-2x below the target, plain Lanczos is
  closer to the native 1080p reference in PSNR/SSIM, and in Test 2 also in LPIPS.** AVEE's
  super-resolution re-synthesizes edges and textures; that raises sharpness 3-5x but moves pixels
  away from the reference that was downscaled with Lanczos. AVEE wins LPIPS in Test 1 only
  slightly (0.083 vs 0.085).
- **On a degraded source (Test 3) AVEE clearly wins the perceptual metrics**: SSIM 0.812 vs 0.789,
  LPIPS 0.268 vs 0.394, with block artifacts removed and edges reconstructed (see
  `docs/images/t3_lanczos_vs_avee_crop.png`).
- Note that the reference itself is a sharp cel render. Lanczos comparison flatters the baseline
  here more than on real compressed footage. For ARKIES use, this means: if a shot was rendered
  at 540p/720p from vector-like puppets and fidelity to that exact render matters, compare
  `--mode fast` against a plain render at 1080p; for older compressed episodes or 240p-480p
  sources, AVEE's restoration + SR gives the visible gain.
- **Temporal stage**: measured gain is small but consistent (flicker -0.008, delta error -0.036,
  PSNR +0.06 dB) on this clip; cost is about 0.28 s/frame of the 11.6 s/frame total. The stage is
  most useful on noisy/compressed sources and for longer shots.
- **QA checks** passed on every non-interpolated test (no seams, no excessive sharpening, no
  color shift, no duplicates, no missing frames, subtitle band preserved).
- **Time estimate** for Test 1: plan predicted 336 s, actual processing 278 s (ratio 0.83).
- **Memory**: peak RSS 1.5-2.3 GB on this host; SR tiles of 256 px on CPU and 1080p 4K output
  with 2 frames peaked at 2.29 GB.

## Model micro-benchmarks (CPU, 2 threads, single tiles)

| Model | Scale | Tile | Seconds/tile | us/input px | Extrapolated s per 1920x1080 frame (CPU) |
|---|---|---|---|---|---|
| realesr-animevideov3 (SRVGG) | x4 | 256x256 | 1.321 | 20.2 | 41.8 |
| RealESRGAN_x4plus_anime_6B (RRDB 6) | x4 | 128x128 | 2.211 | 135.0 | 279.9 |
| RealESRGAN_x4plus (RRDB 23) | x4 | 64x64 | 1.571 | 383.6 | 795.5 |
| RealESRGAN_x2plus (RRDB 23) | x2 | 64x64 | 0.420 | 102.5 | 212.6 |

- RIFE 4.9 ONNX: 1.71 s for a 960x540 pair (direct); memory-bounded tiled inference at 1080x1920
  measured 11.5 s per frame at 1080p with 620 MB RSS in a standalone check (before tiling was
  added the full-resolution run was OOM-killed on this 4 GB host).
- Tiling seam check: 192x192 crop of the reference, 9 tiles (96 px, overlap 16) vs single tile:
  mean abs difference 0.0 gray levels, max 1; QA seam ratio 0.97 / 0.86 (threshold 1.7).

## Video outputs produced by these tests

`examples/output/` (copied from the test runs):

| File | Content |
|---|---|
| `lowres_test_540p.mp4` | 540x960, 24 fps, 1.0 s, low-res test input |
| `enhanced_1080p_from_540p.mp4` | AVEE `fast` output, 1080x1920, 24 fps, H.264 CRF 16, 22.7 Mbps, audio kept |
| `comparison_540p_vs_1080p.mp4` | before (source + Lanczos) / after (AVEE) side by side |
| `enhanced_1080p_from_720p_balanced.mp4`, `comparison_720p_vs_1080p.mp4` | Test 2, 8 frames |
| `enhanced_1080p_from_480p_compressed_ultra.mp4`, `comparison_480p_vs_1080p.mp4` | Test 3, 8 frames |

Frame-level look at `enhanced_1080p_from_540p.mp4` (frame 12): character identity, line art,
skin tone, hair shape and the burned-in Telugu subtitle are preserved; the subtitle text is
sharper than Lanczos, no tile seams are visible, background texture is slightly richer than the
reference (`docs/images/t1_ref_bicubic_avee.png`, `docs/images/t1_crops_1to1.png`).

## Frame inspection

- `docs/images/t1_ref_bicubic_avee.png` - native 1080p reference | Lanczos of 540p | AVEE.
- `docs/images/t1_crops_1to1.png` - 1:1 pixel crops of the hair region.
- `docs/images/t3_lanczos_vs_avee_crop.png` - 1:1 crops of the heavily compressed 480p source:
  Lanczos (left) keeps 8x8 blocks and mosquito noise; AVEE (right) removes them and restores
  clean outlines, consistent with the metric gain.

## Not measured / not available here

- GPU (CUDA, MPS) speed and FP16 precision: no GPU in the container.
- Realistic-profile full video job: RRDB measured only on small tiles (table above); on this CPU
  it is 7x-19x slower than the anime model.
- Native 4K reference comparison: no 4K ARKIES render was available; Test 8 verifies output
  format, timing and memory only.
- Anime4K: external `ac` binary not available; no measurement.
- RIFE interpolation quality: QA flagged detail flicker on the interpolated frames of a calm
  clip (interpolated frames are slightly softer than the SR source frames). Interpolation is off
  by default; review its output visually before using it in production.
