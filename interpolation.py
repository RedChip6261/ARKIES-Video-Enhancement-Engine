"""Stage 6 - Optional motion enhancement with RIFE (ONNX Runtime, official RIFE 4.9 weights export)."""
from __future__ import annotations

import time

import numpy as np

from model_manager import ensure_model, model_path

_RIFE_SESSION = None

# Memory guard: a full-resolution 1080p pair needs several GB of activations in the RIFE network.
# Frames above this pixel count are interpolated in overlapping tiles (512 px inference patches)
# and blended, so interpolation also works on a 4 GB CPU-only machine.
DIRECT_MAX_PIXELS = 600_000
TILE = 448
TILE_OVERLAP = 64
TILE_CONTEXT = 32


def _get_session():
    global _RIFE_SESSION
    if _RIFE_SESSION is None:
        import onnxruntime as ort
        ensure_model("rife49")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 0
        _RIFE_SESSION = ort.InferenceSession(str(model_path("rife49")), sess_options=so,
                                             providers=["CPUExecutionProvider"])
    return _RIFE_SESSION


def _pad_to(x: np.ndarray, mult: int = 32):
    h, w = x.shape[:2]
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph or pw:
        x = np.pad(x, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    return x, h, w


def _ramp(n: int) -> np.ndarray:
    k = np.arange(1, n + 1, dtype=np.float32) / float(n)
    return 0.5 - 0.5 * np.cos(np.pi * k)


def _core_tiles(length: int, core: int, overlap: int):
    if length <= core:
        return [(0, length)]
    stride = core - overlap
    starts = list(range(0, length - core + 1, stride))
    if starts[-1] + core < length:
        starts.append(length - core)
    return [(s, s + core) for s in starts]


class RIFEInterpolator:
    """Generates an intermediate frame between two BGR frames at a fractional timestep (0..1)."""

    def __init__(self, model_name: str = "rife49"):
        self.model_name = model_name
        self.session = _get_session()
        self.calls = 0
        self.total_time = 0.0

    # -------------------------------------------------------------- single inference
    def _infer_rgb(self, a: np.ndarray, b: np.ndarray, timestep: float) -> np.ndarray:
        """a, b: float32 HWC RGB in 0..1. Returns float32 HWC RGB in 0..1 for the same size."""
        a_p, h, w = _pad_to(a)
        b_p, _, _ = _pad_to(b)
        feed = {
            "img0": np.ascontiguousarray(a_p.transpose(2, 0, 1))[None],
            "img1": np.ascontiguousarray(b_p.transpose(2, 0, 1))[None],
            "timestep": np.array([float(timestep)], dtype=np.float32),
        }
        out = self.session.run(None, feed)[0][0, :, :h, :w].transpose(1, 2, 0)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    # -------------------------------------------------------------- public API
    def interpolate(self, frame0_bgr: np.ndarray, frame1_bgr: np.ndarray, timestep: float) -> np.ndarray:
        t0 = time.time()
        h, w = frame0_bgr.shape[:2]
        if frame1_bgr.shape[:2] != (h, w):
            import cv2
            frame1_bgr = cv2.resize(frame1_bgr, (w, h), interpolation=cv2.INTER_AREA)
        if h * w <= DIRECT_MAX_PIXELS:
            a = frame0_bgr[:, :, ::-1].astype(np.float32) / 255.0
            b = frame1_bgr[:, :, ::-1].astype(np.float32) / 255.0
            out = self._infer_rgb(a, b, timestep)
        else:
            out = self._interpolate_tiled(frame0_bgr, frame1_bgr, timestep)
        frame = (out[:, :, ::-1] * 255.0 + 0.5).astype(np.uint8)
        self.calls += 1
        self.total_time += time.time() - t0
        return frame

    def _interpolate_tiled(self, frame0_bgr: np.ndarray, frame1_bgr: np.ndarray, timestep: float) -> np.ndarray:
        h, w = frame0_bgr.shape[:2]
        ys = _core_tiles(h, TILE, TILE_OVERLAP)
        xs = _core_tiles(w, TILE, TILE_OVERLAP)
        out = np.zeros((h, w, 3), np.float32)
        wsum = np.zeros((h, w, 1), np.float32)
        for (cy0, cy1) in ys:
            for (cx0, cx1) in xs:
                iy0, iy1 = max(0, cy0 - TILE_CONTEXT), min(h, cy1 + TILE_CONTEXT)
                ix0, ix1 = max(0, cx0 - TILE_CONTEXT), min(w, cx1 + TILE_CONTEXT)
                a = frame0_bgr[iy0:iy1, ix0:ix1, ::-1].astype(np.float32) / 255.0
                b = frame1_bgr[iy0:iy1, ix0:ix1, ::-1].astype(np.float32) / 255.0
                tile = self._infer_rgb(np.ascontiguousarray(a), np.ascontiguousarray(b), timestep)
                core = tile[cy0 - iy0:cy1 - iy0, cx0 - ix0:cx1 - ix0]
                ch, cw = core.shape[:2]
                wy = np.ones(ch, np.float32)
                wx = np.ones(cw, np.float32)
                if cy0 > 0:
                    r = _ramp(min(TILE_OVERLAP, ch))
                    wy[: len(r)] = r
                if cy1 < h:
                    r = _ramp(min(TILE_OVERLAP, ch))
                    wy[ch - len(r):] = 1.0 - r
                if cx0 > 0:
                    r = _ramp(min(TILE_OVERLAP, cw))
                    wx[: len(r)] = r
                if cx1 < w:
                    r = _ramp(min(TILE_OVERLAP, cw))
                    wx[cw - len(r):] = 1.0 - r
                win = (wy[:, None] * wx[None, :])[:, :, None]
                out[cy0:cy1, cx0:cx1] += core * win
                wsum[cy0:cy1, cx0:cx1] += win
        return np.clip(out / np.maximum(wsum, 1e-6), 0.0, 1.0)
