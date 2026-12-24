"""Stage 7 - Cinematic finishing: adaptive sharpening, local contrast, colour, shadows, highlights, grain."""
from __future__ import annotations

import cv2
import numpy as np

from image_ops import (add_grain, flat_mask, gradient_mag, halo_limited_unsharp, lift_shadows,
                       local_contrast, set_luma, smooth_mask, soft_highlight, subtitle_mask, to_float)


class Finisher:
    """All finishing operations are strength-adjustable and skip burned-in subtitle regions."""

    def __init__(self, params: dict, subtitle_band=None, seed: int = 1234):
        self.p = dict(params)
        self.sharpen = float(np.clip(self.p.get("sharpen", 0.0), 0, 1.5))
        self.contrast = float(np.clip(self.p.get("contrast", 0.0), 0, 1))
        self.color = float(np.clip(self.p.get("color", 0.0), 0, 1))
        self.grain = float(np.clip(self.p.get("grain", 0.0), 0, 1))
        self.shadow_lift = float(np.clip(self.p.get("shadow_lift", 0.0), 0, 1))
        self.highlight_rolloff = float(np.clip(self.p.get("highlight_rolloff", 0.0), 0, 1))
        self.saturation = float(np.clip(self.p.get("saturation", 0.0), 0, 1))
        self.subtitle_band = subtitle_band
        self.rng = np.random.default_rng(seed)

    def process(self, frame_u8: np.ndarray) -> np.ndarray:
        frame = to_float(frame_u8)
        h, w = frame.shape[:2]
        y = 0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]
        y_orig = y.copy()
        sub = subtitle_mask((h, w), self.subtitle_band, feather=4.0) if self.subtitle_band else np.zeros((h, w), np.float32)

        # 1) Adaptive sharpening: strong only where edges exist, none in flat fills or subtitles.
        if self.sharpen > 1e-4:
            fm = flat_mask(y, low=6.0, high=24.0)
            g = smooth_mask(gradient_mag(y), 1.0)
            mask = np.clip(g / 20.0, 0.0, 1.0) * (1.0 - 0.75 * fm) * (1.0 - 0.95 * sub)
            y = halo_limited_unsharp(y, strength=0.65 * self.sharpen, sigma=1.0, mask=mask, limit=6.0, threshold=0.5)

        # 2) Local contrast (shadow/mid-tone separation) with protection of flat fills.
        if self.contrast > 1e-4:
            fm = flat_mask(y, low=6.0, high=24.0)
            mask = (1.0 - 0.8 * fm) * (1.0 - 0.9 * sub)
            y = local_contrast(y, self.contrast, mask)

        # 3) Shadow detail recovery.
        if self.shadow_lift > 1e-4:
            y = lift_shadows(y, self.shadow_lift)

        # 4) Highlight preservation (soft shoulder).
        if self.highlight_rolloff > 1e-4:
            y = soft_highlight(y, self.highlight_rolloff, knee=198.0)

        # Burned-in subtitle band: keep the original luma exactly (tone curves never touch text).
        if self.subtitle_band:
            y = y * (1.0 - sub) + y_orig * sub

        if np.abs(y - y_orig).max() > 0.01:
            frame = set_luma(frame, np.clip(y, 0, 255))

        # 5) Colour correction: gentle grey-world balance + saturation control (subtitle band untouched).
        if self.color > 1e-4 or self.saturation > 1e-4:
            frame = self._color(frame, sub)

        # 6) Cinematic grade: subtle teal shadows / warm highlights.
        if self.color > 1e-4:
            frame = self._grade(frame, sub)

        # 7) Controlled grain preservation (no grain on subtitles, only if grain strength > 0).
        if self.grain > 1e-4:
            y2 = 0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]
            y3 = add_grain(y2, self.grain, self.rng, mask=sub)
            frame = set_luma(frame, np.clip(y3, 0, 255))

        return np.clip(frame + 0.5, 0, 255).astype(np.uint8)

    def _color(self, frame: np.ndarray, sub: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        # Smaller frame for statistics.
        small = cv2.resize(frame, (max(w // 8, 8), max(h // 8, 8)), interpolation=cv2.INTER_AREA)
        means = small.reshape(-1, 3).mean(axis=0)
        gray_mean = float(means.mean())
        corr = np.ones(3, np.float32)
        if gray_mean > 1.0:
            for c in range(3):
                # Limit correction to +-6% so existing colour design is preserved.
                corr[c] = float(np.clip(gray_mean / max(means[c], 1.0), 0.94, 1.06))
        gain_vec = 1.0 + (corr - 1.0) * min(1.0, self.color * 1.5 + self.saturation)
        out = frame * gain_vec[None, None, :]
        sat = 1.0 + 0.22 * self.saturation + 0.06 * self.color
        if abs(sat - 1.0) > 1e-4:
            y = 0.114 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.299 * out[:, :, 2]
            sat_adj = y[:, :, None] + (out - y[:, :, None]) * sat
            keep = sub[:, :, None]
            out = sat_adj * (1 - keep) + frame * keep
        return np.clip(out, 0, 255)

    def _grade(self, frame: np.ndarray, sub: np.ndarray) -> np.ndarray:
        """Cinematic split tone: cool shadows, warm highlights. Strength from color setting."""
        s = self.color * 0.10
        if s <= 1e-4:
            return frame
        y = 0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]
        yn = y / 255.0
        shadow = (1.0 - yn) ** 2
        high = yn ** 2
        out = frame.copy()
        # BGR: shadows get slight blue/teal, highlights slight warm.
        out[:, :, 0] += s * 14.0 * shadow - s * 5.0 * high
        out[:, :, 1] += s * 4.0 * shadow
        out[:, :, 2] += s * 7.0 * high - s * 4.0 * shadow
        keep = sub[:, :, None]
        out = out * (1 - keep) + frame * keep
        return np.clip(out, 0, 255)
