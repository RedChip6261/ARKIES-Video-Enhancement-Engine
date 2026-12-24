"""Stage 3 - AI super-resolution with official Real-ESRGAN models and seamless tiled inference."""
from __future__ import annotations

import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_manager import MODELS, ensure_model, model_path

# --------------------------------------------------------------------------- architectures


class SRVGGNetCompact(nn.Module):
    """Compact VGG-style network used by realesr-animevideov3 (official Real-ESRGAN arch)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))

    def forward(self, x):
        # Official Real-ESRGAN SRVGGNetCompact: sequential convolutions, pixel shuffle,
        # then add the nearest-upsampled input as residual base.
        out = x
        for layer in self.body:
            out = layer(out)
        out = F.pixel_shuffle(out, self.upscale)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


def _pixel_unshuffle(x, scale):
    b, c, hh, hw = x.size()
    h, w = hh // scale, hw // scale
    return x.view(b, c, h, scale, w, scale).permute(0, 1, 3, 5, 2, 4).reshape(b, c * scale * scale, h, w)


class RRDBNet(nn.Module):
    """Residual-in-Residual Dense Block network (Real-ESRGAN x4plus / anime_6B / x2plus)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        if self.scale == 2:
            x = _pixel_unshuffle(x, 2)
        feat = self.conv_first(x)
        body_feat = self.body(feat)
        feat = feat + self.conv_body(body_feat)
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def build_model(name: str) -> nn.Module:
    meta = MODELS[name]
    if meta["arch"] == "srvgg":
        model = SRVGGNetCompact(3, 3, meta["num_feat"], meta["num_conv"], meta["scale"])
    elif meta["arch"] == "rrdbnet":
        model = RRDBNet(3, 3, meta["num_feat"], meta["num_block"], meta["num_grow_ch"], meta["scale"])
    else:
        raise ValueError(f"Unsupported model architecture: {meta['arch']}")
    sd = torch.load(str(model_path(name)), map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# --------------------------------------------------------------------------- session cache

_SESSIONS: dict = {}


class SRModel:
    """Persistent inference session. The model is loaded once and reused for all frames and tiles."""

    def __init__(self, name: str, device: str = "cpu", fp16: bool = False):
        self.name = name
        self.meta = MODELS[name]
        self.scale = int(self.meta["scale"])
        self.device = torch.device(device if device in ("cuda", "mps") else "cpu")
        self.fp16 = bool(fp16 and self.device.type in ("cuda", "mps"))
        if self.device.type == "cpu":
            self.fp16 = False
        # FP16 on CPU is slow and not used; bfloat16 is not supported by all ops -> keep FP32.
        ensure_model(name)
        self.model = build_model(name)
        self.model.to(self.device)
        if self.fp16:
            self.model.half()
        self.loaded_at = time.time()
        self.tile_calls = 0

    @torch.inference_mode()
    def forward_tile(self, tile_rgb: np.ndarray) -> np.ndarray:
        """tile_rgb: float32 HWC RGB in 0..1. Returns float32 HWC RGB in 0..1."""
        t = torch.from_numpy(np.ascontiguousarray(tile_rgb.transpose(2, 0, 1))).unsqueeze(0)
        t = t.to(self.device)
        if self.fp16:
            t = t.half()
        out = self.model(t)
        out = out.float().clamp_(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
        self.tile_calls += 1
        return out

    def release(self):
        try:
            self.model.to("cpu")
        except Exception:
            pass
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def get_session(name: str, device: str = "cpu", fp16: bool = False) -> SRModel:
    key = (name, device, bool(fp16))
    if key not in _SESSIONS:
        _SESSIONS[key] = SRModel(name, device, fp16)
    return _SESSIONS[key]


def clear_sessions():
    for s in _SESSIONS.values():
        s.release()
    _SESSIONS.clear()


# --------------------------------------------------------------------------- tiled inference

def _ramp(n: int) -> np.ndarray:
    """Raised-cosine ramp from 0..1 (exclusive of 0 and 1 endpoints at k=1..n)."""
    k = np.arange(1, n + 1, dtype=np.float32) / float(n)
    return 0.5 - 0.5 * np.cos(np.pi * k)


def _core_tiles(length: int, tile: int, overlap: int):
    """Return list of (core_start, core_end)."""
    if length <= tile:
        return [(0, length)]
    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return [(s, s + tile) for s in starts]


def upscale_tiled(session: SRModel, frame_bgr_u8: np.ndarray, tile: int = 256, overlap: int = 16,
                  progress=None) -> np.ndarray:
    """Upscale one BGR frame with overlapping tiles and raised-cosine blending.

    Each tile carries `overlap` pixels of surrounding context on every side, so network borders never
    reach the output. Neighbouring core tiles overlap and their weights sum to 1, which removes seams.
    """
    scale = session.scale
    img = cv2.cvtColor(frame_bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = img.shape[:2]
    tile = max(64, int(tile))
    overlap = max(4, min(int(overlap), tile // 2))
    # Memory guard: on CPU restrict tiles to the configured size; avoid oversized single tiles.
    ys = _core_tiles(h, tile, overlap)
    xs = _core_tiles(w, tile, overlap)
    out = np.zeros((h * scale, w * scale, 3), np.float32)
    wsum = np.zeros((h * scale, w * scale, 1), np.float32)
    n_tiles = len(ys) * len(xs)
    done = 0
    for (cy0, cy1) in ys:
        for (cx0, cx1) in xs:
            iy0, iy1 = max(0, cy0 - overlap), min(h, cy1 + overlap)
            ix0, ix1 = max(0, cx0 - overlap), min(w, cx1 + overlap)
            tile_in = img[iy0:iy1, ix0:ix1]
            tile_out = session.forward_tile(tile_in)
            oy0, oy1 = (cy0 - iy0) * scale, (cy1 - iy0) * scale
            ox0, ox1 = (cx0 - ix0) * scale, (cx1 - ix0) * scale
            core = tile_out[oy0:oy1, ox0:ox1]
            ch, cw = core.shape[:2]
            # Blend window in core space.
            wy = np.ones(ch, np.float32)
            wx = np.ones(cw, np.float32)
            ov = overlap * scale
            if cy0 > 0:
                r = _ramp(min(ov, ch))
                wy[: len(r)] = r
            if cy1 < h:
                r = _ramp(min(ov, ch))
                wy[ch - len(r):] = 1.0 - r
            if cx0 > 0:
                r = _ramp(min(ov, cw))
                wx[: len(r)] = r
            if cx1 < w:
                r = _ramp(min(ov, cw))
                wx[cw - len(r):] = 1.0 - r
            win = (wy[:, None] * wx[None, :])[:, :, None]
            dy0, dx0 = cy0 * scale, cx0 * scale
            out[dy0:dy0 + ch, dx0:dx0 + cw] += core * win
            wsum[dy0:dy0 + ch, dx0:dx0 + cw] += win
            done += 1
            if progress:
                progress(done, n_tiles)
    eps = 1e-6
    out = out / np.maximum(wsum, eps)
    out_u8 = (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)


def resize_to_exact(frame_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if (w, h) == (target_w, target_h):
        return frame_bgr
    if target_w <= w and target_h <= h:
        interp = cv2.INTER_AREA
    else:
        interp = cv2.INTER_LANCZOS4
    return cv2.resize(frame_bgr, (target_w, target_h), interpolation=interp)


class SuperResolution:
    """Plan-aware SR stage: model session cache, tiled x4/x2, downscale to exact target."""

    def __init__(self, plan: dict):
        sr = plan["sr"]
        self.name = sr["model"]
        self.device = sr["device"]
        self.fp16 = bool(sr["fp16"])
        self.tile = int(sr["tile_size"])
        self.overlap = int(sr["overlap"])
        self.passes = int(sr["passes"])
        self.target_w = int(plan["target"]["width"])
        self.target_h = int(plan["target"]["height"])
        self.session = get_session(self.name, self.device, self.fp16)
        self.model_scale = self.session.scale
        self.native_out = (0, 0)

    def upscale_frame(self, frame_bgr_u8: np.ndarray) -> np.ndarray:
        frame = frame_bgr_u8
        for p in range(self.passes):
            frame = upscale_tiled(self.session, frame, tile=self.tile, overlap=self.overlap)
            # Memory bound: between passes, shrink toward the final target if the intermediate is larger.
            if p < self.passes - 1:
                h, w = frame.shape[:2]
                if w > self.target_w * 2 or h > self.target_h * 2:
                    frame = resize_to_exact(frame, min(w, self.target_w * 2), min(h, self.target_h * 2))
        self.native_out = (frame.shape[1], frame.shape[0])
        if frame.shape[1] != self.target_w or frame.shape[0] != self.target_h:
            frame = resize_to_exact(frame, self.target_w, self.target_h)
        return frame
