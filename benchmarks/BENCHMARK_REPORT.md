# AVEE V1 - Benchmark and validation report

Generated: 2026-12-24 06:58:50 by `benchmarks/run_benchmarks.py` (all numbers measured, none estimated unless labelled).

## Test environment

- CPU: unknown · 2 logical cores
- RAM: 4096 MB
- GPU: none detected · MPS: False
- PyTorch 2.16.0+cpu · ONNX Runtime ['AzureExecutionProvider', 'CPUExecutionProvider']
- Vulkan loader: False · Anime4KCPP external: False
- All tests ran on CPU only in a container with 2 cores and 4 GB RAM. GPU speed was not measured.

## Summary

| Test | Status | Key measured result |
|---|---|---|
| Test 6 - Interrupted processing and checkpoint recovery (SIGKILL + resume) | completed | resumed=True, segment0 unchanged=True, frames=8 |
| Test 1 - 540p to 1080p anime enhancement (Level 1 Fast) | completed | PSNR 31.324 dB, SSIM 0.9347, LPIPS 0.0834 (AVEE); bicubic 33.196 dB / 0.9415 |
| Test 2 - 720p to 1080p anime enhancement (Level 2 Balanced) | completed | PSNR 31.368 dB, SSIM 0.9414, LPIPS 0.0665 (AVEE); bicubic 35.025 dB / 0.9565 |
| Test 3 - 480p heavily compressed restoration (Level 3 Ultra Detail) | completed | PSNR 25.252 dB, SSIM 0.8121, LPIPS 0.268 (AVEE); bicubic 25.472 dB / 0.7905 |
| Test 4 - Temporal consistency during fast movement (temporal ON vs OFF) | see details | temporal ON vs OFF: static flicker -0.0082 (ratio, lower is better), delta error -0.0357, PSNR +0.063 dB |
| Test 5 - Telugu audio and subtitle preservation | completed | audio copied=True, sync ok=True, soft subtitle tracks=1, burned-in subtitle edge ratio=[1.03] |
| Test 7 - Low-memory processing (adaptive tile sizes) | see details | tile_96: peak RSS 1073.3 MB, tile_256: peak RSS 1093.2 MB |
| Test 8 - 4K output (Level 4 Cinematic 4K, 720p to 2160p) | completed | output 2160x3840 24/1 fps, 2 frames, 24.971 s/frame |
| Extra - RIFE frame interpolation (24 fps to 48 fps) | completed | 1080x1920 @ 48/1 fps, 8 frames, audio sync ok=True; QA flagged detail flicker on RIFE frames (see qc_report) |

## Quality metrics per test (vs native 1080p reference)

### Test 1 - 540p to 1080p anime enhancement (Level 1 Fast)

| Method | PSNR (dB) | SSIM | LPIPS | Sharpness (Lap. var) | Static flicker | Temporal delta error |
|---|---|---|---|---|---|---|
| AVEE (AI) | 31.324 | 0.9347 | 0.0834 | 370.3 | 0.6386 | 3.1 |
| Lanczos resize | 33.328 | 0.941 | 0.085 | 63.6 | 0.5212 | 2.1171 |
| Bicubic resize | 33.196 | 0.9415 | 0.0882 | 61.9 | 0.4853 | 2.1464 |

Frames evaluated: 24. Lower LPIPS, higher PSNR/SSIM = closer to the native 1080p ARKIES reference.

- **timing**: `{"total_seconds": 289.79, "assembly_seconds": 2.96, "processing_seconds": 278.41, "seconds_per_output_frame": 11.601, "output_fps_mean": 0.0862, "seconds_per_source_frame": 11.601, "stage_seconds": {"restoration": 2.52, "sr": 254.28, "temporal": 6.71, "refinement": 4.52, "finishing": 8.89, "interpolation": 0.0, "decode": 0.16, "qa": 1.15, "encode": 0.19, "assemble": 2.96}, "stage_share": {"restoration": 0.0091, "sr": 0.9133, "temporal": 0.0241, "refinement": 0.0162, "finishing": 0.0319, "interpolation": 0.0, "decode": 0.0006, "qa": 0.0041, "encode": 0.0007}, "segments": 1, "source_frames": 24, "output_frames": 24, "interpolation": {"enabled": false, "model": "rife49", "src_fps": 24.0, "target_fps": 24.0, "ratio": 1.0}}`
- **memory**: `{"peak_rss_mb": 1480.7, "peak_vram_mb": 0.0, "system_ram_mb": 4096, "final": {"rss_mb": 1036.8, "vram_mb": 0.0, "system_available_mb": 2420.6, "system_percent": 40.9}}`
- **estimate_vs_actual**: `{"estimated_s": 335.9, "actual_processing_s": 278.41, "ratio": 0.83}`
- **plan**: `{"mode": "fast", "profile": "arkies_anime", "model": "realesr-animevideov3", "target": {"width": 1080, "height": 1920, "resolution": "1080p", "fps": 24.0, "scale_x": 2.0, "scale_y": 2.0}, "estimate_total_s": 335.9}`
- **output_probe**: `{"width": 1080, "height": 1920, "codec": "h264", "pix_fmt": "yuv420p", "fps": "24/1", "nb_frames": 24, "duration": 1.0, "size": 2840628, "bitrate": 22725024}`
- **final_checks**: `{"ok": true, "failures": []}`
- **comparison_video**: `"/workspace/chats/d24478a9e124cb0c586e5590/benchmarks/results/t1/jobs/bench_t1/t1_540p_comparison.mp4"`
- **runs**: `null`

### Test 2 - 720p to 1080p anime enhancement (Level 2 Balanced)

| Method | PSNR (dB) | SSIM | LPIPS | Sharpness (Lap. var) | Static flicker | Temporal delta error |
|---|---|---|---|---|---|---|
| AVEE (AI) | 31.368 | 0.9414 | 0.0665 | 586.2 | 0.6458 | 3.0505 |
| Lanczos resize | 35.097 | 0.9555 | 0.0329 | 133.7 | 0.5483 | 1.7555 |
| Bicubic resize | 35.025 | 0.9565 | 0.0345 | 124.3 | 0.5248 | 1.7733 |

Frames evaluated: 8. Lower LPIPS, higher PSNR/SSIM = closer to the native 1080p ARKIES reference.

- **timing**: `{"total_seconds": 145.23, "assembly_seconds": 1.39, "processing_seconds": 140.45, "seconds_per_output_frame": 17.556, "output_fps_mean": 0.057, "seconds_per_source_frame": 17.556, "stage_seconds": {"restoration": 1.45, "sr": 132.92, "temporal": 1.63, "refinement": 1.22, "finishing": 2.58, "interpolation": 0.0, "decode": 0.21, "qa": 0.37, "encode": 0.06, "assemble": 1.39}, "stage_share": {"restoration": 0.0103, "sr": 0.9464, "temporal": 0.0116, "refinement": 0.0087, "finishing": 0.0184, "interpolation": 0.0, "decode": 0.0015, "qa": 0.0026, "encode": 0.0004}, "segments": 1, "source_frames": 8, "output_frames": 8, "interpolation": {"enabled": false, "model": "rife49", "src_fps": 24.0, "target_fps": 24.0, "ratio": 1.0}}`
- **memory**: `{"peak_rss_mb": 2006.0, "peak_vram_mb": 0.0, "system_ram_mb": 4096, "final": {"rss_mb": 1612.2, "vram_mb": 0.0, "system_available_mb": 2167.6, "system_percent": 47.1}}`
- **plan**: `{"mode": "balanced", "profile": "arkies_anime", "model": "realesr-animevideov3", "target": {"width": 1080, "height": 1920, "resolution": "1080p", "fps": 24.0, "scale_x": 1.5, "scale_y": 1.5}}`
- **output_probe**: `{"width": 1080, "height": 1920, "codec": "h264", "pix_fmt": "yuv420p", "fps": "24/1", "nb_frames": 8, "duration": 0.3333, "size": 1183914, "bitrate": 28413964}`
- **comparison_video**: `"/workspace/chats/d24478a9e124cb0c586e5590/benchmarks/results/t2/jobs/bench_t2/t2_720p_comparison.mp4"`
- **runs**: `null`

### Test 3 - 480p heavily compressed restoration (Level 3 Ultra Detail)

| Method | PSNR (dB) | SSIM | LPIPS | Sharpness (Lap. var) | Static flicker | Temporal delta error |
|---|---|---|---|---|---|---|
| AVEE (AI) | 25.252 | 0.8121 | 0.268 | 239.1 | 0.5169 | 6.1068 |
| Lanczos resize | 25.451 | 0.7893 | 0.3942 | 27.6 | 0.3089 | 5.9988 |
| Bicubic resize | 25.472 | 0.7905 | 0.3953 | 28.2 | 0.2937 | 5.9904 |

Frames evaluated: 8. Lower LPIPS, higher PSNR/SSIM = closer to the native 1080p ARKIES reference.

- **timing**: `{"total_seconds": 57.7, "assembly_seconds": 1.2, "processing_seconds": 54.54, "seconds_per_output_frame": 6.817, "output_fps_mean": 0.1467, "seconds_per_source_frame": 6.817, "stage_seconds": {"restoration": 0.65, "sr": 48.04, "temporal": 1.56, "refinement": 1.25, "finishing": 2.56, "interpolation": 0.0, "decode": 0.08, "qa": 0.34, "encode": 0.07, "assemble": 1.2}, "stage_share": {"restoration": 0.0119, "sr": 0.8809, "temporal": 0.0286, "refinement": 0.0229, "finishing": 0.0469, "interpolation": 0.0, "decode": 0.0015, "qa": 0.0062, "encode": 0.0012}, "segments": 1, "source_frames": 8, "output_frames": 8, "interpolation": {"enabled": false, "model": "rife49", "src_fps": 24.0, "target_fps": 24.0, "ratio": 1.0}}`
- **memory**: `{"peak_rss_mb": 1612.2, "peak_vram_mb": 0.0, "system_ram_mb": 4096, "final": {"rss_mb": 1612.2, "vram_mb": 0.0, "system_available_mb": 2174.2, "system_percent": 46.9}}`
- **plan**: `{"mode": "ultra", "profile": "arkies_anime", "model": "realesr-animevideov3", "target": {"width": 1080, "height": 1920, "resolution": "1080p", "fps": 24.0, "scale_x": 2.25, "scale_y": 2.2482}}`
- **output_probe**: `{"width": 1080, "height": 1920, "codec": "h264", "pix_fmt": "yuv420p", "fps": "24/1", "nb_frames": 8, "duration": 0.3333, "size": 889084, "bitrate": 21338037}`
- **input_quality**: `{"blockiness": 0.2265, "noise": 0.0824, "banding": 0.587, "blur": 0.0, "sharpness": 440.01, "edge_strength": 476.71, "compression": 0.2482, "compression_label": "medium"}`
- **comparison_video**: `"/workspace/chats/d24478a9e124cb0c586e5590/benchmarks/results/t3/jobs/bench_t3/t3_480p_compressed_comparison.mp4"`
- **runs**: `null`

### Test 4 - Temporal consistency during fast movement (temporal ON vs OFF)

**temporal_on** - completed

| Method | PSNR (dB) | SSIM | LPIPS | Sharpness (Lap. var) | Static flicker | Temporal delta error |
|---|---|---|---|---|---|---|
| AVEE (AI) | 31.338 | 0.9249 | 0.0767 | 312.2 | 0.8202 | 3.2324 |
| Lanczos resize | 33.722 | 0.9324 | 0.0688 | 53.3 | 0.6668 | 2.39 |
| Bicubic resize | 33.608 | 0.9324 | 0.0718 | 51.5 | 0.6217 | 2.4187 |

**temporal_off** - completed

| Method | PSNR (dB) | SSIM | LPIPS | Sharpness (Lap. var) | Static flicker | Temporal delta error |
|---|---|---|---|---|---|---|
| AVEE (AI) | 31.275 | 0.9246 | 0.0776 | 324.7 | 0.8284 | 3.2681 |
| Lanczos resize | 33.722 | 0.9324 | 0.0688 | 53.3 | 0.6668 | 2.39 |
| Bicubic resize | 33.608 | 0.9324 | 0.0718 | 51.5 | 0.6217 | 2.4187 |

Difference (ON minus OFF): {'flicker_static': -0.0082, 'temporal_delta_error': -0.0357, 'psnr_db': 0.063}

- **motion_note**: `"Clip taken from the fast-motion window at the end of the 2 s example reference (ARKIES BENCH15 L4 1080p render, t=3.5-4.0 s; measured mean flow 6.25 px/pair at 540p)."`
- **temporal_on timing/memory**: `{"total_seconds": 130.48, "assembly_seconds": 1.61, "processing_seconds": 125.37, "seconds_per_output_frame": 10.447, "output_fps_mean": 0.0957, "seconds_per_source_frame": 10.447, "stage_seconds": {"restoration": 1.14, "sr": 115.37, "temporal": 2.26, "refinement": 1.81, "finishing": 4.07, "interpolation": 0.0, "decode": 0.12, "qa": 0.52, "encode": 0.08, "assemble": 1.61}, "stage_share": {"restoration": 0.0091, "sr": 0.9202, "temporal": 0.018, "refinement": 0.0144, "finishing": 0.0324, "interpolation": 0.0, "decode": 0.0009, "qa": 0.0042, "encode": 0.0006}, "segments": 1, "source_frames": 12, "output_frames": 12, "interpolation": {"enabled": false, "model": "rife49", "src_fps": 24.0, "target_fps": 24.0, "ratio": 1.0}}`
- **temporal_off timing/memory**: `{"total_seconds": 132.27, "assembly_seconds": 2.11, "processing_seconds": 128.15, "seconds_per_output_frame": 10.679, "output_fps_mean": 0.0936, "seconds_per_source_frame": 10.679, "stage_seconds": {"restoration": 1.24, "sr": 118.98, "temporal": 1.03, "refinement": 2.0, "finishing": 4.09, "interpolation": 0.0, "decode": 0.14, "qa": 0.56, "encode": 0.11, "assemble": 2.11}, "stage_share": {"restoration": 0.0097, "sr": 0.9285, "temporal": 0.008, "refinement": 0.0156, "finishing": 0.032, "interpolation": 0.0, "decode": 0.0011, "qa": 0.0043, "encode": 0.0008}, "segments": 1, "source_frames": 12, "output_frames": 12, "interpolation": {"enabled": false, "model": "rife49", "src_fps": 24.0, "target_fps": 24.0, "ratio": 1.0}}`

### Test 5 - Telugu audio and subtitle preservation

- **timing**: `{"total_seconds": 82.46, "assembly_seconds": 1.57, "processing_seconds": 79.05, "seconds_per_output_frame": 6.588, "output_fps_mean": 0.1518, "seconds_per_source_frame": 6.588, "stage_seconds": {"restoration": 0.61, "sr": 67.47, "temporal": 3.54, "refinement": 2.29, "finishing": 4.36, "interpolation": 0.0, "decode": 0.09, "qa": 0.58, "encode": 0.1, "assemble": 1.57}, "stage_share": {"restoration": 0.0078, "sr": 0.8535, "temporal": 0.0448, "refinement": 0.029, "finishing": 0.0552, "interpolation": 0.0, "decode": 0.0011, "qa": 0.0073, "encode": 0.0012}, "segments": 1, "source_frames": 12, "output_frames": 12, "interpolation": {"enabled": false, "model": "rife49", "src_fps": 24.0, "target_fps": 24.0, "ratio": 1.0}}`
- **audio_subtitles**: `{"input_video": {"width": 360, "height": 640}, "output_video": {"width": 1080, "height": 1920, "codec": "h264", "fps": "24/1", "nb_frames": "12", "pix_fmt": "yuv420p"}, "checks": {"audio_present": true, "audio_codec_preserved": true, "audio_channels_preserved": true, "audio_sample_rate_preserved": true, "audio_duration_delta_s": 0.0, "av_duration_delta_s": 0.0, "video_duration_delta_s": 0.0, "audio_sync_ok": true, "audio_start_time_delta_s": 0.0, "subtitle_streams_in": 0, "subtitle_streams_out": 1, "expected_soft_subtitles": 1, "soft_subtitles_ok": true}, "passed": true}`
- **burned_in_subtitle_edge_ratio**: `[1.03]`
- **subtitle_file_used**: `{"path": "/workspace/chats/d24478a9e124cb0c586e5590/benchmarks/assets/t5_telugu_clip.srt", "cues": 1, "source": "/workspace/chats/d24478a9e124cb0c586e5590/examples/subtitles/E001_telugu.srt", "cue_text": "1\n00:00:00,104 --> 00:00:01,000\n\u0c05\u0c02\u0c26\u0c30\u0c3f \u0c2e\u0c41\u0c02\u0c26\u0c41 \u0c07\u0c02\u0c15\u0c4b\u0c38\u0c3e\u0c30\u0c3f \u0c2a\u0c4d\u0c30\u0c2f\u0c24\u0c4d\u0c28\u0c3f\u0c38\u0c4d\u0c24\u0c3e.\n"}`
- **runs**: `null`

### Test 6 - Interrupted processing and checkpoint recovery (SIGKILL + resume)

- **output_probe**: `{"width": 1080, "height": 1920, "codec": "h264", "pix_fmt": "yuv420p", "fps": "24/1", "nb_frames": 8, "duration": 0.3333, "size": 1204416, "bitrate": 28906012}`
- **final_checks**: `{"ok": true, "failures": []}`
- **runs**: `null`
- **resumed_from_checkpoint**: `true`
- **segment0_file_unchanged**: `true`
- **resumed_count**: `1`

### Test 7 - Low-memory processing (adaptive tile sizes)

- **runs**: `{"tile_96": {"output": "/workspace/chats/d24478a9e124cb0c586e5590/benchmarks/results/t7/t7_tile96.mp4", "status": "completed", "peak_rss_mb": 1073.3, "timing": {"total_seconds": 32.03, "assembly_seconds": 1.04, "processing_seconds": 30.29, "seconds_per_output_frame": 7.574, "output_fps_mean": 0.132, "seconds_per_source_frame": 7.574, "stage_seconds": {"restoration": 0.2, "sr": 29.26, "temporal": 0.51, "refinement": 0.0, "finishing": 0.0, "interpolation": 0.0, "decode": 0.08, "qa": 0.19, "encode": 0.04, "assemble": 1.04}, "stage_share": {"restoration": 0.0065, "sr": 0.9659, "temporal": 0.0169, "refinement": 0.0, "finishing": 0.0, "interpolation": 0.0, "decode": 0.0027, "qa": 0.0064, "encode": 0.0015}, "segments": 1, "source_frames": 4, "output_frames": 4, "interpolation": {"enabled": false, "model": "rife49", "src_fps": 24.0, "target_fps": 24.0, "ratio": 1.0}}, "final_checks": {"ok": true, "failures": []}}, "tile_256": {"output": "/workspace/chats/d24478a9e124cb0c586e5590/benchmarks/results/t7/t7_tile256.mp4", "status": "completed", "peak_rss_mb": 1093.2, "timing": {"total_seconds": 36.95, "assembly_seconds": 1.15, "processing_seconds": 35.09, "seconds_per_output_frame": 8.773, "output_fps_mean": 0.114, "seconds_per_source_frame": 8.773, "stage_seconds": {"restoration": 0.23, "sr": 34.06, "temporal": 0.48, "refinement": 0.0, "finishing": 0.0, "interpolation": 0.0, "decode": 0.09, "qa": 0.18, "encode": 0.05, "assemble": 1.15}, "stage_share": {"restoration": 0.0065, "sr": 0.9705, "temporal": 0.0138, "refinement": 0.0, "finishing": 0.0, "interpolation": 0.0, "decode": 0.0026, "qa": 0.0051, "encode": 0.0016}, "segments": 1, "source_frames": 4, "output_frames": 4, "interpolation": {"enabled": false, "model": "rife49", "src_fps": 24.0, "target_fps": 24.0, "ratio": 1.0}}, "final_checks": {"ok": true, "failures": []}}}`
- **system_ram_mb**: `4096`

### Test 8 - 4K output (Level 4 Cinematic 4K, 720p to 2160p)

- **timing**: `{"total_seconds": 53.47, "assembly_seconds": 1.74, "processing_seconds": 49.94, "seconds_per_output_frame": 24.971, "output_fps_mean": 0.04, "seconds_per_source_frame": 24.971, "stage_seconds": {"restoration": 0.52, "sr": 38.27, "temporal": 2.37, "refinement": 2.86, "finishing": 5.51, "interpolation": 0.0, "decode": 0.13, "qa": 0.22, "encode": 0.06, "assemble": 1.74}, "stage_share": {"restoration": 0.0104, "sr": 0.7664, "temporal": 0.0474, "refinement": 0.0573, "finishing": 0.1104, "interpolation": 0.0, "decode": 0.0026, "qa": 0.0044, "encode": 0.0012}, "segments": 1, "source_frames": 2, "output_frames": 2, "interpolation": {"enabled": false, "model": "rife49", "src_fps": 24.0, "target_fps": 24.0, "ratio": 1.0}}`
- **memory**: `{"peak_rss_mb": 2288.1, "peak_vram_mb": 0.0, "system_ram_mb": 4096, "final": {"rss_mb": 1033.1, "vram_mb": 0.0, "system_available_mb": 2758.5, "system_percent": 32.7}}`
- **plan**: `{"mode": "cinematic4k", "profile": "arkies_anime", "model": "realesr-animevideov3", "passes": 1, "target": {"width": 2160, "height": 3840, "resolution": "4K", "fps": 24.0, "scale_x": 3.0, "scale_y": 3.0}, "tile": 192}`
- **output_probe**: `{"width": 2160, "height": 3840, "codec": "h264", "pix_fmt": "yuv420p", "fps": "24/1", "nb_frames": 2, "duration": 0.0833, "size": 668173, "bitrate": 64144864}`
- **final_checks**: `{"ok": true, "failures": []}`
- **runs**: `null`
- **note**: `"No native 4K reference exists for this ARKIES material, so PSNR/SSIM vs a native 4K render are not reported."`

### Extra - RIFE frame interpolation (24 fps to 48 fps)

- **timing**: `{"total_seconds": 273.94, "assembly_seconds": 1.17, "processing_seconds": 269.59, "seconds_per_output_frame": 33.699, "output_fps_mean": 0.0297, "seconds_per_source_frame": 67.398, "stage_seconds": {"restoration": 1.47, "sr": 136.05, "temporal": 3.47, "refinement": 2.75, "finishing": 5.52, "interpolation": 118.57, "decode": 0.32, "qa": 1.21, "encode": 0.24, "assemble": 1.17}, "stage_share": {"restoration": 0.0054, "sr": 0.5047, "temporal": 0.0129, "refinement": 0.0102, "finishing": 0.0205, "interpolation": 0.4398, "decode": 0.0012, "qa": 0.0045, "encode": 0.0009}, "segments": 1, "source_frames": 4, "output_frames": 8, "interpolation": {"enabled": true, "model": "rife49", "src_fps": 24.0, "target_fps": 48.0, "ratio": 2.0}}`
- **output_probe**: `{"width": 1080, "height": 1920, "codec": "h264", "pix_fmt": "yuv420p", "fps": "48/1", "nb_frames": 8, "duration": 0.1667, "size": 373467, "bitrate": 17926380}`
- **final_checks**: `{"ok": true, "failures": []}`
- **audio_subtitles**: `{"input_video": {"width": 540, "height": 960}, "output_video": {"width": 1080, "height": 1920, "codec": "h264", "fps": "48/1", "nb_frames": "8", "pix_fmt": "yuv420p"}, "checks": {"audio_present": true, "audio_codec_preserved": true, "audio_channels_preserved": true, "audio_sample_rate_preserved": true, "audio_duration_delta_s": 0.0, "av_duration_delta_s": 0.012, "video_duration_delta_s": 0.0, "audio_sync_ok": true, "audio_start_time_delta_s": 0.0, "subtitle_streams_in": 0, "subtitle_streams_out": 0, "expected_soft_subtitles": 0, "soft_subtitles_ok": true}, "passed": true}`
- **runs**: `null`
- **interpolation**: `{"enabled": true, "model": "rife49", "src_fps": 24.0, "target_fps": 48.0, "ratio": 2.0}`

## Model micro-benchmarks (CPU, 2 threads)

| Model | Scale | Tile | Seconds per tile | us per input pixel | Est. seconds per 1920x1080 frame (CPU, this host) |
|---|---|---|---|---|---|
| realesr-animevideov3 | x4 | 256x256 | 1.321 | 20.2 | 41.79 |
| RealESRGAN_x4plus_anime_6B | x4 | 128x128 | 2.211 | 135.0 | 279.88 |
| RealESRGAN_x4plus | x4 | 64x64 | 1.571 | 383.6 | 795.5 |
| RealESRGAN_x2plus | x2 | 64x64 | 0.42 | 102.5 | 212.64 |

- RIFE: `{"available": true, "seconds_540p_pair": 1.707, "model": "rife49 (ONNX)"}`

## Tiling seam verification

- realesr-animevideov3, 192x192 input crop, 9 tiles (tile 96, overlap 16) vs single tile: mean abs difference 0.0 gray levels, max 1 gray levels.
- QA tile-boundary gradient ratio: [0.973, 0.858] (tiled; x = vertical seams, y = horizontal seams). A visible seam would be a large local step (the QA failure threshold is 1.7).

## Production time note

- AVEE processing time is dominated by AI super-resolution (see stage_seconds in timing above).
- ARKIES README (v1.2.0) reports 1,440 pictures at 360x640 in 361 s for its original capture pass; that measurement is from a different machine and renderer, so it is not directly comparable to this container.
- On this 2-core CPU host, 1080p output from 540p costs about 13 s per frame; on a CUDA/MPS GPU the same stage is expected to be far faster, but no GPU was available to measure it here.
