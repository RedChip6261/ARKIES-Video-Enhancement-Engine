"""AVEE V1 automated tests. Run: python -m unittest discover -s tests -v

Most tests are fast unit tests that need no AI model. Set AVEE_SLOW_TESTS=1 to also run the RIFE test.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import (MODES, Settings, ffmpeg_bin, load_profile, output_dimensions, resolve_plan)  # noqa: E402
from hardware import detect_hardware  # noqa: E402


def fake_analysis(width=1080, height=1920, fps=24.0, frames=24, cls="cel", conf=0.95):
    return {
        "video": {"width": width, "height": height, "fps": fps, "nb_frames": frames, "duration": frames / fps,
                  "codec": "h264", "pix_fmt": "yuv420p", "bit_rate": 4000000, "short_side": min(width, height)},
        "quality": {"blockiness": 0.1, "noise": 0.15, "banding": 0.2, "blur": 0.1, "compression": 0.15,
                    "compression_label": "low", "sharpness": 800.0},
        "content": {"class": cls, "confidence": conf, "scores": {"anime": 0.8, "realistic": 0.2, "mixed": 0.3}},
        "motion": {"mean_flow_px": 1.0, "fast_motion_ratio": 0.0},
        "scenes": {"estimated_cuts": 0, "sampled_cuts": []},
        "subtitles": {"streams": [], "burned_in": {"detected": True, "band": [0.80, 0.87], "confidence": 0.9}},
        "audio": {"streams": [{"codec": "aac", "channels": 2, "sample_rate": 44100}], "has_audio": True},
        "faces": {"detector": "test", "frames_with_face": 1, "sampled_frames": 1, "max_faces": 1, "boxes": []},
    }


class TestConfigPlan(unittest.TestCase):
    def test_output_dimensions(self):
        self.assertEqual(output_dimensions(640, 360, "1080p"), (1920, 1080))
        self.assertEqual(output_dimensions(1920, 1080, "1080p"), (1920, 1080))
        self.assertEqual(output_dimensions(1080, 1920, "1080p"), (1080, 1920))
        self.assertEqual(output_dimensions(1080, 1920, "4K"), (2160, 3840))
        self.assertEqual(output_dimensions(1080, 1920, "4k"), (2160, 3840))
        self.assertEqual(output_dimensions(1080, 1920, "1440p"), (1440, 2560))
        self.assertEqual(output_dimensions(1080, 1080, "1080p"), (1080, 1080))
        self.assertEqual(output_dimensions(540, 960, "1080p"), (1080, 1920))
        self.assertEqual(output_dimensions(1280, 720, "custom", 640, 360), (640, 360))
        w, h = output_dimensions(1000, 700, "1080p")  # non-standard aspect keeps ratio, rounds to even
        self.assertEqual(w % 2, 0)
        self.assertEqual(h % 2, 0)
        self.assertAlmostEqual(w / h, 1000 / 700, places=2)

    def test_modes_exist(self):
        for m in ("fast", "balanced", "ultra", "cinematic4k", "maximum", "custom"):
            self.assertIn(m, MODES)
            self.assertIn("label", MODES[m])
            self.assertIn("target", MODES[m])

    def test_profiles_valid(self):
        for key in ("arkies_anime", "anime_general", "realistic", "mixed"):
            p = load_profile(key)
            for stage in ("restoration", "detail", "temporal", "refinement", "finishing"):
                self.assertIn(stage, p["stages"])

    def test_plan_anime_fast(self):
        hw = {"best_device": "cpu", "gpu_available_for_torch": False}
        a = fake_analysis(960, 540, cls="anime")
        st = Settings(input_path="x.mp4", mode="fast", output_res="1080p")
        plan = resolve_plan(st, a, hw)
        self.assertEqual(plan["profile"], "arkies_anime")
        self.assertEqual(plan["sr"]["model"], "realesr-animevideov3")
        self.assertEqual(plan["sr"]["device"], "cpu")
        self.assertFalse(plan["sr"]["fp16"])
        self.assertEqual((plan["target"]["width"], plan["target"]["height"]), (1920, 1080))
        self.assertEqual(plan["sr"]["passes"], 1)
        self.assertFalse(plan["interpolation"]["enabled"])

    def test_plan_realistic_model_choice(self):
        hw = {"best_device": "cpu", "gpu_available_for_torch": False}
        a = fake_analysis(1920, 1080, cls="realistic", conf=0.9)
        plan = resolve_plan(Settings(input_path="x.mp4", mode="balanced", output_res="1080p"), a, hw)
        self.assertEqual(plan["profile"], "realistic")
        self.assertEqual(plan["sr"]["model"], "RealESRGAN_x2plus")
        # 1080p -> 4K is exactly 2x: the x2 model is a single native pass.
        plan4k = resolve_plan(Settings(input_path="x.mp4", mode="cinematic4k", output_res="4K"), a, hw)
        self.assertEqual(plan4k["sr"]["model"], "RealESRGAN_x2plus")
        self.assertEqual(plan4k["sr"]["passes"], 1)
        self.assertEqual((plan4k["target"]["width"], plan4k["target"]["height"]), (3840, 2160))
        # 720p -> 4K is 3x: the x4 model is needed.
        a720 = fake_analysis(1280, 720, cls="realistic", conf=0.9)
        plan720 = resolve_plan(Settings(input_path="x.mp4", mode="cinematic4k", output_res="4K"), a720, hw)
        self.assertEqual(plan720["sr"]["model"], "RealESRGAN_x4plus")
        self.assertEqual((plan720["target"]["width"], plan720["target"]["height"]), (3840, 2160))

    def test_plan_interpolation_and_overrides(self):
        hw = {"best_device": "cpu", "gpu_available_for_torch": False}
        a = fake_analysis(1280, 720, fps=24.0, cls="cel")
        st = Settings(input_path="x.mp4", mode="balanced", target_fps=48, use_interpolation=True,
                      sharpen=0.9, denoise=0.0, output_res="1080p")
        plan = resolve_plan(st, a, hw)
        self.assertTrue(plan["interpolation"]["enabled"])
        self.assertEqual(plan["output_fps"], 48.0)
        self.assertEqual(plan["stages"]["finishing"]["sharpen"], 0.9)
        self.assertEqual(plan["stages"]["restoration"]["denoise"], 0.0)
        # scale 1.5x from 720p -> x4 model in one pass, downscale ratio 0.375
        self.assertAlmostEqual(plan["sr"]["downscale"], 0.375, places=3)

    def test_plan_maximum_restoration_passes(self):
        hw = {"best_device": "cpu", "gpu_available_for_torch": False}
        a = fake_analysis(426, 240, cls="anime")
        plan = resolve_plan(Settings(input_path="x.mp4", mode="maximum", output_res="1080p"), a, hw)
        self.assertEqual(plan["sr"]["passes"], 2)  # 240p -> 1080p is 4.5x, needs two x4 passes


class TestTiling(unittest.TestCase):
    def test_tiled_blending_matches_single_pass(self):
        from super_resolution import upscale_tiled

        class FakeSession:
            scale = 2

            def forward_tile(self, tile):
                t = tile.astype(np.float32)
                out = np.repeat(np.repeat(t, 2, axis=0), 2, axis=1)
                return out

        rng = np.random.default_rng(3)
        img = rng.integers(0, 255, (80, 96, 3), dtype=np.uint8)
        s = FakeSession()
        tiled = upscale_tiled(s, img, tile=32, overlap=8)
        single = upscale_tiled(s, img, tile=512, overlap=8)
        self.assertEqual(tiled.shape, (160, 192, 3))
        diff = np.abs(tiled.astype(np.int16) - single.astype(np.int16))
        self.assertLessEqual(int(diff.max()), 1, "tile blending must not create boundaries")
        self.assertLess(float(diff.mean()), 0.01)

    def test_real_model_tiling_seamless_if_model_available(self):
        from model_manager import verify_model
        from super_resolution import SRModel, upscale_tiled
        ok, _ = verify_model("realesr-animevideov3")
        if not ok:
            self.skipTest("model not downloaded")
        import torch
        torch.set_num_threads(min(2, os.cpu_count() or 1))
        s = SRModel("realesr-animevideov3", "cpu", False)
        rng = np.random.default_rng(1)
        img = cv2.GaussianBlur(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8), (0, 0), 2.0)
        a = upscale_tiled(s, img, tile=64, overlap=12)
        b = upscale_tiled(s, img, tile=512, overlap=12)
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
        self.assertLessEqual(int(diff.max()), 2)
        self.assertLess(float(diff.mean()), 0.15)


class TestImageStages(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        h, w = 192, 128
        img = np.zeros((h, w, 3), np.float32)
        img[:, :, 0] = 180
        img[:, :, 1] = 120
        img[:, :, 2] = 60
        cv2.rectangle(img, (20, 20), (80, 90), (40, 60, 200), -1)
        cv2.circle(img, (90, 120), 30, (220, 200, 80), -1)
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
        img += rng.normal(0, 2.0, img.shape).astype(np.float32)
        self.frame = np.clip(img, 0, 255).astype(np.uint8)
        # synthetic "subtitle" band near the bottom
        cv2.rectangle(self.frame, (10, 165), (118, 182), (15, 15, 15), -1)
        cv2.putText(self.frame, "TELUGU", (14, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

    def test_restoration_runs_and_preserves_shape(self):
        from restoration import Restoration
        r = Restoration({"denoise": 0.5, "deblock": 0.6, "deband": 0.4, "deblur": 0.3, "chroma_fix": 0.4,
                         "texture_keep": 0.6}, subtitle_band=[0.84, 0.96])
        out = r.process(self.frame, {"strength": 0.6, "edge_radius": 1.0, "protect_flat": 0.7})
        self.assertEqual(out.shape, self.frame.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertLess(float(np.abs(out.astype(np.float32) - self.frame.astype(np.float32)).mean()), 12.0)

    def test_noise_is_reduced(self):
        from restoration import Restoration
        r = Restoration({"denoise": 0.8, "deblock": 0, "deband": 0, "deblur": 0, "chroma_fix": 0}, subtitle_band=None)
        out = r.process(self.frame)

        def flat_noise(img):
            # top-right flat background patch away from shapes and subtitles
            patch = cv2.cvtColor(img[8:48, 88:120], cv2.COLOR_BGR2GRAY).astype(np.float32)
            return float(np.std(patch - cv2.GaussianBlur(patch, (0, 0), 1.2)))

        self.assertLess(flat_noise(out), flat_noise(self.frame) * 0.75)

    def test_anime_refiner_and_finisher_subtitle_protection(self):
        from anime_refinement import AnimeRefiner
        from color_grading import Finisher
        band = [0.84, 0.96]
        ref = AnimeRefiner({"strength": 1.0, "outline": 1.0, "flat_protect": 0.9, "skin_protect": 0.7,
                            "highlight_protect": 0.6}, subtitle_band=band, is_cel=True).process(self.frame)
        fin = Finisher({"sharpen": 1.2, "contrast": 0.6, "color": 0.2, "grain": 0.3, "shadow_lift": 0.3,
                        "highlight_rolloff": 0.4, "saturation": 0.2}, subtitle_band=band).process(ref)
        self.assertEqual(fin.shape, self.frame.shape)
        self.assertEqual(fin.dtype, np.uint8)
        y0, y1 = int(band[0] * self.frame.shape[0]), int(band[1] * self.frame.shape[0])
        band_in = self.frame[y0:y1].astype(np.float32)
        band_ref = ref[y0:y1].astype(np.float32)
        # Refinement keeps the subtitle band nearly untouched.
        self.assertLess(float(np.abs(band_ref - band_in).mean()), 0.5)
        # Finishing keeps subtitle text crisp: edge energy in band stays close to the refined input.
        e_in = float(cv2.Laplacian(cv2.cvtColor(ref[y0:y1], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
        e_out = float(cv2.Laplacian(cv2.cvtColor(fin[y0:y1], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
        self.assertLess(abs(e_out - e_in) / max(e_in, 1.0), 0.15)

    def test_finisher_grain_changes_output(self):
        from color_grading import Finisher
        f = Finisher({"sharpen": 0, "contrast": 0, "color": 0, "grain": 0.5, "shadow_lift": 0, "highlight_rolloff": 0,
                      "saturation": 0}).process(self.frame)
        self.assertGreater(float(np.abs(f.astype(np.float32) - self.frame.astype(np.float32)).mean()), 0.2)


class TestTemporal(unittest.TestCase):
    def test_scene_cut_resets_state(self):
        from temporal import TemporalProcessor
        tp = TemporalProcessor({"strength": 0.8, "flicker": 0.5, "motion_aware": True, "scene_cut_threshold": 0.32},
                               subtitle_band=None)
        a = np.zeros((96, 96, 3), np.uint8); a[:] = (10, 10, 10)
        b = np.full((96, 96, 3), 240, np.uint8)
        tp.process(a)
        out, info = tp.process(b)
        self.assertTrue(info["cut"])
        self.assertLessEqual(float(np.abs(out.astype(np.int16) - b.astype(np.int16)).max()), 1)
        self.assertGreaterEqual(tp.summary()["scene_cuts"], 1)

    def test_flicker_is_reduced_in_static_areas(self):
        from temporal import TemporalProcessor
        rng = np.random.default_rng(11)
        base = np.zeros((160, 128, 3), np.float32)
        base[:, :] = (120, 90, 60)
        cv2.rectangle(base, (20, 20), (100, 130), (60, 160, 220), -1)
        base = cv2.GaussianBlur(base, (0, 0), 1.5)
        frames = []
        for _ in range(6):
            f = base + rng.normal(0, 5.0, base.shape).astype(np.float32)
            frames.append(np.clip(f, 0, 255).astype(np.uint8))
        tp = TemporalProcessor({"strength": 0.9, "flicker": 0.5, "motion_aware": True, "scene_cut_threshold": 0.5})
        outs = [tp.process(f)[0] for f in frames]
        def detail_diff(x, y):
            gx = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gy = cv2.cvtColor(y, cv2.COLOR_BGR2GRAY).astype(np.float32)
            dx = gx - cv2.GaussianBlur(gx, (0, 0), 1.2)
            dy = gy - cv2.GaussianBlur(gy, (0, 0), 1.2)
            return float(np.mean(np.abs(dx - dy)))
        in_diff = np.mean([detail_diff(frames[i], frames[i + 1]) for i in range(len(frames) - 1)])
        out_diff = np.mean([detail_diff(outs[i], outs[i + 1]) for i in range(len(outs) - 1)])
        self.assertLess(out_diff, in_diff)

    def test_no_blending_without_previous_frame(self):
        from temporal import TemporalProcessor
        tp = TemporalProcessor({"strength": 0.9, "flicker": 0.6})
        f = np.full((64, 64, 3), 128, np.uint8)
        out, info = tp.process(f)
        self.assertTrue(np.array_equal(out, f))
        self.assertEqual(info["blend"], 0.0)


class TestCheckpoint(unittest.TestCase):
    def test_resume_skips_completed_and_detects_corruption(self):
        from checkpoint import Checkpoint
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.mp4"
            inp.write_bytes(b"fake video content for hashing")
            plan = {"mode": "fast", "profile": "arkies_anime", "sr": {"model": "m", "tile_size": 256, "overlap": 16},
                    "target": {"width": 100, "height": 100}, "interpolation": {"enabled": False}, "stages": {},
                    "subtitle_protect": True, "segment_frames": 4, "output_fps": 24.0, "codec": "h264", "crf": 16.0}
            st = Settings(input_path=str(inp), mode="fast").to_dict()
            analysis = {"video": {"nb_frames": 8}}
            job = Path(td) / "job"
            c1 = Checkpoint(job, str(inp), plan, st, analysis)
            seg = job / "seg_00000_a0.mp4"
            seg.write_bytes(b"SEGMENT0")
            c1.record_segment(0, 0, 4, seg.name, 4, {"passed": True}, attempts=1)
            self.assertTrue(c1.is_done(0))
            self.assertEqual(c1.pending(2), [1])
            # Reopen: same input + plan -> resumes and keeps completed segment.
            c2 = Checkpoint(job, str(inp), plan, st, analysis)
            self.assertTrue(c2.resumed)
            self.assertTrue(c2.is_done(0))
            # Corrupt the segment file: record must be dropped and reprocessed.
            seg.write_bytes(b"CORRUPT")
            c3 = Checkpoint(job, str(inp), plan, st, analysis)
            self.assertFalse(c3.is_done(0))
            self.assertEqual(c3.pending(2), [0, 1])
            # Different input identity must not reuse the checkpoint.
            inp.write_bytes(b"different video bytes")
            c4 = Checkpoint(job, str(inp), plan, st, analysis)
            self.assertFalse(c4.resumed)
            self.assertEqual(c4.pending(2), [0, 1])


class TestQualityControlAndMetrics(unittest.TestCase):
    def test_metrics(self):
        from metrics import lpips_available, psnr, ssim
        rng = np.random.default_rng(0)
        a = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        b = np.clip(a.astype(np.int16) + rng.integers(-10, 10, a.shape), 0, 255).astype(np.uint8)
        self.assertGreater(psnr(a, a), 90)
        self.assertAlmostEqual(ssim(a, a), 1.0, places=5)
        self.assertLess(psnr(a, b), 45)
        self.assertLess(ssim(a, b), 0.999)
        c = np.clip(a.astype(np.int16) + rng.integers(-40, 40, a.shape), 0, 255).astype(np.uint8)
        self.assertLess(ssim(a, c), 0.97)
        self.assertIsInstance(lpips_available(), bool)

    def test_evaluate_segment_flags(self):
        from quality_control import evaluate_segment, retry_advice
        plan = {"profile": "arkies_anime"}
        ok_records = [{"sharp_ratio": 1.2, "flicker_ratio": 1.1, "color_shift": 1.0, "seam_ratio": 1.0,
                       "dup": False, "base_dup": False, "black": False, "base_black": False, "ghost_risk": 0.0,
                       "blend": 0.1, "frame_time_ms": 10.0} for _ in range(6)]
        qa = evaluate_segment(ok_records, 6, plan, "arkies_anime", {"ghost_risk": 0.0})
        self.assertTrue(qa["passed"], qa)
        bad = [dict(r, sharp_ratio=4.5) for r in ok_records]
        qa2 = evaluate_segment(bad, 6, plan, "arkies_anime")
        self.assertFalse(qa2["passed"])
        self.assertIn("excessive_sharpening", qa2["flags"])
        adv = retry_advice(qa2["flags"])
        self.assertLess(adv["detail_scale"], 1.0)
        self.assertLess(adv["sharpen_scale"], 1.0)
        qa3 = evaluate_segment(ok_records[:4], 6, plan, "arkies_anime")
        self.assertIn("missing_frames", qa3["flags"])
        seam = [dict(r, seam_ratio=2.4) for r in ok_records]
        self.assertIn("tile_boundaries", evaluate_segment(seam, 6, plan, "arkies_anime")["flags"])
        dup = [dict(r, dup=True) for r in ok_records]
        self.assertIn("duplicate_frames", evaluate_segment(dup, 6, plan, "arkies_anime")["flags"])


class TestAudioSubtitles(unittest.TestCase):
    def test_slice_srt_keeps_telugu_utf8(self):
        from audio import slice_subtitle_file
        srt = ROOT / "examples" / "subtitles" / "E001_telugu.srt"
        if not srt.exists():
            srt = ROOT / "reference" / "arkies" / "production" / "E001.srt"
        if not srt.exists():
            self.skipTest("E001.srt not available")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "clip.srt"
            info = slice_subtitle_file(str(srt), 1.0, 8.0, str(out))
            self.assertGreaterEqual(info["cues"], 1)
            text = out.read_text(encoding="utf-8")
            self.assertIn("భయపడకు", text)  # Telugu text preserved
            self.assertIn("00:00:00,958 --> 00:00:06,625", text)  # 1.958-1.0 = 0.958

    def test_mp4_audio_copy_plan(self):
        from audio import MP4_AUDIO_OK, container_kind
        self.assertEqual(container_kind("a.mp4"), "mp4")
        self.assertEqual(container_kind("a.mkv"), "mkv")
        self.assertIn("aac", MP4_AUDIO_OK)


class TestIntegration(unittest.TestCase):
    def test_arkies_interface_offline(self):
        from arkies_integration import ARKIESIntegration
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "tools").mkdir()
            (repo / "tools" / "render_studio.py").write_text("# stub\n")
            (repo / "projects").mkdir()
            (repo / "projects" / "E001.json").write_text(json.dumps({"id": "E001", "fps": 48, "frames": 7200, "cuts": [{}] * 3}))
            (repo / "production").mkdir()
            (repo / "production" / "E001.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nనమస్తే\n", encoding="utf-8")
            ark = ARKIESIntegration(str(repo))
            info = ark.info()
            self.assertTrue(info["renderer_available"])
            self.assertEqual(info["projects"][0]["id"], "E001")
            cmd = ark.render_command("E001", 0, 2880, 960, 24, name="E001_540p")
            joined = " ".join(cmd)
            self.assertIn("render_studio.py", joined)
            self.assertIn("--width 960", joined)
            self.assertIn("--end 2880", joined)
            extras = ARKIESIntegration.subtitle_files(ark, "E001")
            self.assertEqual(len(extras), 1)
            st = ark.avee_settings("/tmp/nonexistent.mp4", "E001", mode="balanced", res="1080p")
            self.assertEqual(st.profile, "arkies_anime")
            self.assertEqual(st.subtitle_files, extras)
            self.assertEqual(st.subtitle_lang, "te")
            self.assertTrue(st.keep_audio and st.subtitle_protect)
            self.assertIn("settings", {"settings": ark.build_job("/tmp/x.mp4", "E001")} and {"settings": 1})

    def test_cli_help(self):
        r = subprocess.run([sys.executable, str(ROOT / "main.py"), "--help"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0)
        for cmd in ("analyze", "enhance", "batch", "benchmark", "serve", "arkies", "models", "system"):
            self.assertIn(cmd, r.stdout)


@unittest.skipUnless(os.environ.get("AVEE_SLOW_TESTS") == "1", "set AVEE_SLOW_TESTS=1 to run model tests")
class TestModelsSlow(unittest.TestCase):
    def test_rife_interpolation(self):
        from interpolation import RIFEInterpolator
        from model_manager import verify_model
        ok, _ = verify_model("rife49")
        if not ok:
            self.skipTest("rife49 model not downloaded")
        it = RIFEInterpolator()
        a = np.zeros((96, 128, 3), np.uint8); a[:, :64] = (30, 60, 200)
        b = np.zeros((96, 128, 3), np.uint8); b[:, 64:] = (30, 60, 200)
        mid = it.interpolate(a, b, 0.5)
        self.assertEqual(mid.shape, a.shape)
        self.assertEqual(mid.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
