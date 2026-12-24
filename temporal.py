"""Stage 4 - Temporal consistency: optical flow, scene cuts, flicker reduction, ghosting protection."""
from __future__ import annotations

import cv2
import numpy as np

from analyzer import detect_scene_cut
from image_ops import gradient_mag, set_luma, subtitle_mask, to_float


class TemporalProcessor:
    """Motion-aware detail stabilization at output resolution.

    Only the high-frequency detail layer is blended. The low-frequency (base) luma always comes from
    the current frame, so the stage cannot produce motion blur or double edges (ghosting).
    A forward-warped flow, a photometric confidence mask and a detail-presence mask control the blend.
    Scene cuts reset all state so frames never blend across transitions.
    """

    def __init__(self, params: dict, subtitle_band=None, qc_scale: float = 1.0):
        p = dict(params or {})
        self.strength = float(np.clip(p.get("strength", 0.0) * qc_scale, 0, 1))
        self.flicker = float(np.clip(p.get("flicker", 0.0) * qc_scale, 0, 1))
        self.motion_aware = bool(p.get("motion_aware", True))
        self.cut_threshold = float(p.get("scene_cut_threshold", 0.32))
        self.subtitle_band = subtitle_band
        self.prev_bgr = None
        self.prev_detail = None
        self.prev_y = None
        self.ema_mean = None
        self.cut_pending = False
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.stats = {"frames": 0, "cuts": 0, "mean_blend": 0.0, "ghost_risk": 0.0, "mean_flow": 0.0}

    def reset(self, prev_bgr_u8: np.ndarray | None = None):
        """Reset state. Optionally seed with the previous output frame (for resumed segments)."""
        self.prev_bgr = None
        self.prev_detail = None
        self.prev_y = None
        self.ema_mean = None
        self.cut_pending = False
        if prev_bgr_u8 is not None:
            self._set_prev(prev_bgr_u8)

    def _set_prev(self, frame_u8: np.ndarray):
        f = to_float(frame_u8)
        y = 0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]
        self.prev_bgr = frame_u8
        self.prev_y = y
        self.prev_detail = y - cv2.GaussianBlur(y, (0, 0), 1.2)
        self.ema_mean = float(y.mean()) if self.ema_mean is None else self.ema_mean

    def process(self, frame_bgr_u8: np.ndarray) -> tuple[np.ndarray, dict]:
        info = {"cut": False, "blend": 0.0, "flow": 0.0, "ghost_risk": 0.0}
        if self.strength <= 1e-4 and self.flicker <= 1e-4:
            self._set_prev(frame_bgr_u8)
            return frame_bgr_u8, info

        frame = to_float(frame_bgr_u8)
        h, w = frame.shape[:2]
        y = 0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]

        if self.prev_bgr is None:
            self._set_prev(frame_bgr_u8)
            self.stats["frames"] += 1
            return frame_bgr_u8, info

        cut, dist = detect_scene_cut(self.prev_bgr, frame_bgr_u8, self.cut_threshold)
        if cut:
            self.stats["cuts"] += 1
            self._set_prev(frame_bgr_u8)
            info["cut"] = True
            self.stats["frames"] += 1
            return frame_bgr_u8, info

        detail = y - cv2.GaussianBlur(y, (0, 0), 1.2)
        out_y = y

        if self.strength > 1e-4:
            # Optical flow at reduced resolution, then scaled to output resolution.
            sw = 480
            scale = min(1.0, sw / float(w))
            ws, hs = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
            prev_small = cv2.resize(self.prev_y, (ws, hs), interpolation=cv2.INTER_AREA)
            cur_small = cv2.resize(y, (ws, hs), interpolation=cv2.INTER_AREA)
            flow_s = self._dis.calc(np.clip(prev_small, 0, 255).astype(np.uint8),
                                    np.clip(cur_small, 0, 255).astype(np.uint8), None)
            fx = cv2.resize(flow_s[:, :, 0], (w, h), interpolation=cv2.INTER_LINEAR) * (w / float(ws))
            fy = cv2.resize(flow_s[:, :, 1], (w, h), interpolation=cv2.INTER_LINEAR) * (h / float(hs))
            mag = np.sqrt(fx * fx + fy * fy)

            grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            map_x = grid_x - fx
            map_y = grid_y - fy
            warped_prev_y = cv2.remap(self.prev_y, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            warped_prev_detail = cv2.remap(self.prev_detail, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            # Confidence 1: photometric consistency (occlusions / new content get low weight).
            photo_err = np.abs(y - warped_prev_y)
            conf = np.exp(-photo_err / 14.0)
            # Confidence 2: detail presence in the current frame (never invent detail where none exists).
            presence = np.abs(detail) / (np.abs(detail) + 1.5)
            # Confidence 3: motion-aware reduction (strong motion -> less cross-frame detail).
            flow_norm = mag / max(w, 1)
            motion_w = np.clip(1.0 - flow_norm * 22.0, 0.25, 1.0) if self.motion_aware else 1.0
            wgt = self.strength * 0.62 * conf * presence * motion_w
            # Sign agreement: if the warped detail opposes the current detail, reduce weight.
            agree = np.clip(1.0 + 0.5 * np.sign(detail * warped_prev_detail), 0.4, 1.0)
            wgt = wgt * agree
            if self.subtitle_band:
                sub = subtitle_mask((h, w), self.subtitle_band, feather=4.0)
                wgt = wgt * (1.0 - sub)
            new_detail = detail * (1.0 - wgt) + warped_prev_detail * wgt
            # Final guard: detail magnitude cannot exceed the local current detail by much (no ghost edges).
            lim = np.abs(detail) + 2.0
            new_detail = np.clip(new_detail, -lim, lim)
            out_y = (y - detail) + new_detail
            info["blend"] = float(wgt.mean())
            info["flow"] = float(mag.mean())
            info["ghost_risk"] = float(((wgt > 0.25) & (conf < 0.45) & (flow_norm > 0.02)).mean())
            self.stats["mean_blend"] += info["blend"]
            self.stats["ghost_risk"] += info["ghost_risk"]
            self.stats["mean_flow"] += info["flow"]

        # Global luminance flicker suppression (small, bounded, disabled on cuts).
        if self.flicker > 1e-4 and self.ema_mean is not None:
            cur_mean = float(out_y.mean())
            delta = np.clip(self.ema_mean - cur_mean, -1.8, 1.8) * self.flicker * 0.5
            if self.subtitle_band:
                sub = subtitle_mask((h, w), self.subtitle_band, feather=4.0)
                out_y = out_y + delta * (1.0 - sub)
            else:
                out_y = out_y + delta
        self.ema_mean = 0.86 * self.ema_mean + 0.14 * float(out_y.mean())

        out_frame = frame if out_y is y else set_luma(frame, np.clip(out_y, 0, 255))
        out_u8 = np.clip(out_frame + 0.5, 0, 255).astype(np.uint8)
        self._set_prev(out_u8)
        self.stats["frames"] += 1
        return out_u8, info

    def summary(self) -> dict:
        n = max(self.stats["frames"] - 1, 1)
        return {
            "frames": self.stats["frames"], "scene_cuts": self.stats["cuts"],
            "mean_blend": round(self.stats["mean_blend"] / n, 4),
            "mean_flow_px": round(self.stats["mean_flow"] / n, 3),
            "ghost_risk": round(self.stats["ghost_risk"] / n, 6),
        }
