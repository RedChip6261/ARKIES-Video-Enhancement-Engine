"""Shared image operations for AVEE stages (float BGR in 0..255, YCrCb luma edits)."""
from __future__ import annotations

import cv2
import numpy as np


def to_float(frame_u8: np.ndarray) -> np.ndarray:
    return frame_u8.astype(np.float32)


def to_u8(frame_f: np.ndarray) -> np.ndarray:
    return np.clip(frame_f + 0.5, 0, 255).astype(np.uint8)


def luma(frame_f: np.ndarray) -> np.ndarray:
    return 0.114 * frame_f[:, :, 0] + 0.587 * frame_f[:, :, 1] + 0.299 * frame_f[:, :, 2]


def set_luma(frame_f: np.ndarray, new_y: np.ndarray) -> np.ndarray:
    """Replace luma and keep chroma. Works in YCrCb (full 0..255 float range)."""
    ycrcb = cv2.cvtColor(frame_f, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = new_y
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def gradient_mag(y: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def smooth_mask(mask: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)


def flat_mask(y: np.ndarray, low: float = 9.0, high: float = 26.0) -> np.ndarray:
    """1.0 in flat cel/paint areas, 0.0 on edges and textured regions."""
    g = smooth_mask(gradient_mag(y), 1.2)
    return np.clip((high - g) / max(high - low, 1e-3), 0.0, 1.0)


def subtitle_mask(shape, band, feather: float = 6.0) -> np.ndarray:
    """Soft 1.0 mask over a burned-in subtitle band given as [y0_frac, y1_frac]."""
    h, w = shape[:2]
    if not band:
        return np.zeros((h, w), np.float32)
    y0 = int(band[0] * h)
    y1 = int(band[1] * h)
    m = np.zeros((h, w), np.float32)
    m[max(0, y0):min(h, y1), :] = 1.0
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather)
    return m


def skin_mask(frame_f: np.ndarray) -> np.ndarray:
    """Soft skin-tone mask in YCrCb space."""
    ycrcb = cv2.cvtColor(frame_f, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    m = ((cr > 133) & (cr < 178) & (cb > 77) & (cb < 130) & (y > 50)).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 3.0)


def face_mask(shape, boxes, feather: float = 8.0) -> np.ndarray:
    """Soft mask over face boxes (pixel coordinates, at current frame resolution)."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.float32)
    for b in boxes or []:
        x, y, bw, bh = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])
        cv2.ellipse(m, (x + bw // 2, y + bh // 2), (int(bw * 0.62), int(bh * 0.68)), 0, 0, 360, 1.0, -1)
    if feather > 0 and m.any():
        m = cv2.GaussianBlur(m, (0, 0), feather)
    return m


def halo_limited_unsharp(y: np.ndarray, strength: float, sigma: float, mask: np.ndarray | None = None,
                         limit: float = 6.0, threshold: float = 0.6) -> np.ndarray:
    """Unsharp mask on luma with overshoot clamp (no white/black halos) and noise threshold."""
    if strength <= 1e-4:
        return y
    blur = cv2.GaussianBlur(y, (0, 0), sigma)
    detail = y - blur
    # Coring: ignore very small detail (noise) and keep real edges.
    ac = np.abs(detail)
    coring = np.clip((ac - threshold) / max(threshold, 1e-3), 0.0, 1.0)
    gain = strength * coring
    if mask is not None:
        gain = gain * mask
    out = y + gain * detail
    # Local min/max clamp so edges cannot ring beyond `limit` gray levels.
    k = np.ones((3, 3), np.uint8)
    lo = cv2.erode(y, k) - limit
    hi = cv2.dilate(y, k) + limit
    return np.clip(out, lo, hi)


def soft_highlight(y: np.ndarray, rolloff: float, knee: float = 200.0) -> np.ndarray:
    """Compress values above the knee smoothly to keep highlight detail."""
    if rolloff <= 1e-4:
        return y
    out = y.copy()
    hi = y > knee
    if hi.any():
        x = (y[hi] - knee) / (255.0 - knee)
        # Soft shoulder: compress toward 255 without clipping.
        comp = (1.0 - np.exp(-x * (1.0 + rolloff * 2.0))) / (1.0 - np.exp(-(1.0 + rolloff * 2.0)))
        out[hi] = knee + comp * (255.0 - knee)
    return out


def lift_shadows(y: np.ndarray, lift: float, pivot: float = 90.0) -> np.ndarray:
    """Recover shadow detail with a smooth curve that leaves midtones and highlights mostly intact."""
    if lift <= 1e-4:
        return y
    x = np.clip(y / pivot, 0.0, 1.0)
    curve = y + lift * 22.0 * (1.0 - x) ** 2 * x * 4.0 * 0.25
    return np.clip(curve, 0.0, 255.0)


def local_contrast(y: np.ndarray, strength: float, mask: np.ndarray | None = None) -> np.ndarray:
    """Local contrast enhancement via large-radius detail boost (no halo clamp; mask protects flat areas)."""
    if strength <= 1e-4:
        return y
    blur = cv2.GaussianBlur(y, (0, 0), 14.0)
    detail = y - blur
    gain = strength * 0.55
    if mask is not None:
        gain = gain * mask
    return np.clip(y + gain * detail, 0.0, 255.0)


def add_grain(y: np.ndarray, strength: float, rng: np.random.Generator, mask: np.ndarray | None = None) -> np.ndarray:
    """Controlled film grain: midtone weighted and spatially softened."""
    if strength <= 1e-4:
        return y
    h, w = y.shape[:2]
    noise = rng.standard_normal((h, w), dtype=np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.6)
    mid = 1.0 - np.abs(y / 255.0 - 0.5) * 2.0
    amp = strength * 7.0 * (0.35 + 0.65 * mid)
    if mask is not None:
        amp = amp * (1.0 - 0.9 * mask)
    return np.clip(y + noise * amp, 0.0, 255.0)
