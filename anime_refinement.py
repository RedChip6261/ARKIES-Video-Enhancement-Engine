"""Stage 5 - ARKIES anime-specific refinement (cel shading, clean outlines, flat fill protection)."""
from __future__ import annotations

import cv2
import numpy as np

from image_ops import (flat_mask, gradient_mag, halo_limited_unsharp, set_luma, skin_mask,
                       smooth_mask, soft_highlight, subtitle_mask, to_float)


class AnimeRefiner:
    """Cel-shaded refinement: cleans outline contrast, protects flat fills, skin tones and highlights.

    Does not add texture to flat cel surfaces and does not create glowing outlines:
    luma changes are clamped near existing edges.
    """

    def __init__(self, params: dict, subtitle_band=None, is_cel: bool = True, qc_scale: float = 1.0):
        self.p = dict(params)
        self.strength = float(np.clip(self.p.get("strength", 0.0) * qc_scale, 0, 1))
        self.outline = float(np.clip(self.p.get("outline", 0.5), 0, 1))
        self.flat_protect = float(np.clip(self.p.get("flat_protect", 0.7), 0, 1))
        self.skin_protect = float(np.clip(self.p.get("skin_protect", 0.6), 0, 1))
        self.highlight_protect = float(np.clip(self.p.get("highlight_protect", 0.5), 0, 1))
        self.is_cel = is_cel
        self.subtitle_band = subtitle_band

    def process(self, frame_u8: np.ndarray) -> np.ndarray:
        if self.strength <= 1e-4:
            return frame_u8
        frame = to_float(frame_u8)
        h, w = frame.shape[:2]
        y = 0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]

        # Flat cel fills must stay clean: no texture invented, no contrast added.
        fm = flat_mask(y, low=6.0, high=24.0)
        g = smooth_mask(gradient_mag(y), 1.2)
        edge = np.clip(g / 26.0, 0.0, 1.0)

        # Subtitle band is fully protected from sharpening/contrast changes.
        sub = subtitle_mask((h, w), self.subtitle_band) if self.subtitle_band else np.zeros((h, w), np.float32)

        # 1) Outline cleanup: micro-contrast on existing dark line pixels only, no overshoot.
        # Dark line = darker than local median by a small margin.
        med = cv2.medianBlur(np.clip(y, 0, 255).astype(np.uint8), 5).astype(np.float32)
        line = np.clip((med - y - 3.0) / 18.0, 0.0, 1.0)
        outline_mask = np.clip(line * 1.4 + edge * 0.35, 0.0, 1.0) * (1.0 - 0.88 * sub)
        outline_strength = self.strength * self.outline * (0.60 if self.is_cel else 0.45)
        y_out = halo_limited_unsharp(y, strength=outline_strength, sigma=0.9, mask=outline_mask,
                                     limit=5.0, threshold=0.35)

        # 2) Colour-boundary crispness (chroma kept, edges tightened slightly by luma only).
        # 3) Skin-tone protection: reduce luma modification inside skin areas.
        if self.skin_protect > 1e-3:
            skin = skin_mask(frame)
            y_out = y_out * (1.0 - 0.55 * self.skin_protect * skin) + y * (0.55 * self.skin_protect * skin)

        # 4) Highlight protection (no clipped whites / bloom haze).
        if self.highlight_protect > 1e-3:
            y_out = soft_highlight(y_out, self.highlight_protect * 0.7 * self.strength, knee=205.0)

        # 5) Flat fill protection final guard: limit deviation from the source in flat regions.
        if self.flat_protect > 1e-3 and fm.max() > 0.01:
            w_flat = np.clip(fm * self.flat_protect * 0.9, 0.0, 0.95)
            y_out = y_out * (1 - w_flat) + y * w_flat

        # 6) Burned-in subtitle protection is absolute: keep the original luma inside the band.
        if self.subtitle_band:
            y_out = y_out * (1.0 - sub) + y * sub

        out = set_luma(frame, np.clip(y_out, 0, 255))
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)
