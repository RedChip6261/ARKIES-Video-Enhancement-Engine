"""Stage 1 (restoration) and Stage 2 (intelligent detail enhancement) at source resolution."""
from __future__ import annotations

import cv2
import numpy as np

from image_ops import (face_mask, flat_mask, gradient_mag, halo_limited_unsharp, set_luma,
                       skin_mask, smooth_mask, subtitle_mask, to_float)


class Restoration:
    """Compression artifact removal, noise reduction, deblocking, debanding and controlled deblur."""

    def __init__(self, params: dict, faces: list | None = None, subtitle_band=None, qc_scale: float = 1.0):
        self.p = dict(params)
        self.denoise = float(np.clip(self.p.get("denoise", 0.0) * qc_scale, 0, 1))
        self.deblock = float(np.clip(self.p.get("deblock", 0.0), 0, 1))
        self.deband = float(np.clip(self.p.get("deband", 0.0), 0, 1))
        self.deblur = float(np.clip(self.p.get("deblur", 0.0), 0, 1))
        self.chroma_fix = float(np.clip(self.p.get("chroma_fix", 0.0), 0, 1))
        self.texture_keep = float(np.clip(self.p.get("texture_keep", 0.6), 0, 1))
        self.faces = faces or []
        self.subtitle_band = subtitle_band

    # ---- individual operations -------------------------------------------

    def _deblock(self, frame: np.ndarray) -> np.ndarray:
        """Smooth only 8x8 block boundaries whose step exceeds the local interior gradient."""
        s = self.deblock
        if s <= 1e-4:
            return frame
        h, w = frame.shape[:2]
        y = frame[:, :, 1].copy()  # green channel as luma proxy for speed
        strength = 0.55 * s
        for axis in (0, 1):
            if axis == 1:
                y = np.ascontiguousarray(y.T)
            ww = y.shape[1]
            for b in range(7, ww - 3, 8):
                a0 = y[:, b - 1].copy()
                a1 = y[:, b].copy()
                a2 = y[:, b + 1].copy()
                a3 = y[:, b + 2].copy()
                step = np.abs(a2 - a1)
                outer = np.abs(a1 - a0) + np.abs(a3 - a2) + 1.0
                flat = np.abs(a0 - a3) < 14.0
                wgt = np.clip((step - outer * 0.75) / 12.0, 0.0, 1.0) * flat * strength
                if not np.any(wgt > 0.01):
                    continue
                avg = 0.5 * (a1 + a2)
                y[:, b - 1] = a0 + (avg - a0) * wgt * 0.25
                y[:, b] = a1 + (avg - a1) * wgt
                y[:, b + 1] = a2 + (avg - a2) * wgt
                y[:, b + 2] = a3 + (avg - a3) * wgt * 0.25
            if axis == 1:
                y = np.ascontiguousarray(y.T)
        delta = (y - frame[:, :, 1])[:, :, None]
        return np.clip(frame + delta, 0, 255)

    def _denoise(self, frame: np.ndarray, protect: np.ndarray) -> np.ndarray:
        s = self.denoise
        if s <= 1e-4:
            return frame
        u8 = np.clip(frame, 0, 255).astype(np.uint8)
        d = 5 if s < 0.6 else 7
        sc = 10.0 + 30.0 * s
        ss = 4.0 + 5.0 * s
        den = cv2.bilateralFilter(u8, d, sc, ss).astype(np.float32)
        # Blend back original texture in detailed regions and keep edges.
        keep = np.clip(protect * (0.35 + 0.65 * self.texture_keep), 0.0, 0.9)
        wgt = s * (1.0 - keep)
        return frame * (1.0 - wgt[:, :, None]) + den * wgt[:, :, None]

    def _deband(self, frame: np.ndarray, y: np.ndarray) -> np.ndarray:
        s = self.deband
        if s <= 1e-4:
            return frame
        fm = flat_mask(y, low=6.0, high=22.0)
        if fm.max() < 0.02:
            return frame
        blur = cv2.GaussianBlur(y, (0, 0), 1.6)
        # Dithered blend breaks 8-bit steps without visible noise.
        rng = np.random.default_rng(7 + int(y.shape[0]))
        dither = (rng.random(y.shape, dtype=np.float32) - 0.5) * 1.2
        w = fm * s * 0.65
        y2 = y * (1 - w) + (blur + dither) * w
        return set_luma(frame, y2)

    def _deblur(self, frame: np.ndarray, y: np.ndarray, protect: np.ndarray) -> np.ndarray:
        s = self.deblur
        if s <= 1e-4:
            return frame
        y2 = halo_limited_unsharp(y, strength=0.55 * s, sigma=1.1, mask=protect, limit=8.0, threshold=0.8)
        return set_luma(frame, y2)

    def _chroma_fix(self, frame: np.ndarray) -> np.ndarray:
        s = self.chroma_fix
        if s <= 1e-4:
            return frame
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        cr = cv2.GaussianBlur(ycrcb[:, :, 1], (0, 0), 1.1)
        cb = cv2.GaussianBlur(ycrcb[:, :, 2], (0, 0), 1.1)
        w = s * 0.7
        ycrcb[:, :, 1] = ycrcb[:, :, 1] * (1 - w) + cr * w
        ycrcb[:, :, 2] = ycrcb[:, :, 2] * (1 - w) + cb * w
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    # ---- pipeline --------------------------------------------------------

    def process(self, frame_u8: np.ndarray, detail_params: dict | None = None,
                title_frame: bool = False) -> np.ndarray:
        frame = to_float(frame_u8)
        h, w = frame.shape[:2]
        y = 0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]
        g = smooth_mask(gradient_mag(y), 1.2)
        protect = np.clip(g / 22.0, 0.0, 1.0)  # edges and texture: protect from smoothing
        sub = subtitle_mask((h, w), self.subtitle_band) if self.subtitle_band else None
        if sub is not None:
            protect = np.maximum(protect, sub)
        # Do not denoise inside detected faces as strongly (keeps features stable).
        if self.faces:
            fboxes = [b for b in self.faces if b.get("frame") in (None, 0)] or []
            if fboxes:
                fm = face_mask((h, w), [self.faces[0]])
                protect = np.maximum(protect, fm * 0.6)

        if self.deblock > 1e-4:
            frame = self._deblock(frame)
        if self.chroma_fix > 1e-4:
            frame = self._chroma_fix(frame)
        if self.denoise > 1e-4:
            frame = self._denoise(frame, protect)
        y = 0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]
        if self.deband > 1e-4:
            frame = self._deband(frame, y)
            y = 0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]
        if self.deblur > 1e-4:
            frame = self._deblur(frame, y, protect)

        if detail_params:
            frame = self.enhance_detail(frame, detail_params)
        return np.clip(frame + 0.5, 0, 255).astype(np.uint8)

    # ---- Stage 2: intelligent detail enhancement -------------------------

    def enhance_detail(self, frame: np.ndarray, dp: dict) -> np.ndarray:
        strength = float(dp.get("strength", 0.0))
        if strength <= 1e-4:
            return frame
        protect_flat = float(dp.get("protect_flat", 0.6))
        radius = float(dp.get("edge_radius", 1.0))
        h, w = frame.shape[:2]
        y = 0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]
        fm = flat_mask(y, low=5.0, high=20.0)
        # Mask: detail boost on existing structures only (never in flat fills).
        g = smooth_mask(gradient_mag(y), 1.0)
        edge_mask = np.clip(g / 18.0, 0.0, 1.0)
        mask = (1.0 - protect_flat * fm) * (0.25 + 0.75 * edge_mask)
        # Skin tone: softer to preserve skin texture and tone.
        skin = skin_mask(frame)
        mask *= (1.0 - 0.35 * skin)
        # Subtitles: never sharpen.
        if self.subtitle_band:
            mask *= (1.0 - 0.9 * subtitle_mask((h, w), self.subtitle_band))
        y2 = halo_limited_unsharp(y, strength=0.75 * strength, sigma=radius, mask=mask, limit=6.0, threshold=0.5)
        return set_luma(frame, y2)


def enhance_detail_only(frame_u8: np.ndarray, params: dict, subtitle_band=None) -> np.ndarray:
    r = Restoration({"denoise": 0, "deblock": 0, "deband": 0, "deblur": 0, "chroma_fix": 0}, subtitle_band=subtitle_band)
    out = r.process(frame_u8, detail_params=params)
    return out
