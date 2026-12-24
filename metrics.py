"""Image and video quality metrics (PSNR, SSIM, LPIPS, temporal consistency)."""
from __future__ import annotations

import cv2
import numpy as np

_LPIPS_MODEL = None
_LPIPS_TRIED = False


def psnr(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    a = a_u8.astype(np.float32)
    b = b_u8.astype(np.float32)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-10:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def ssim(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    if a_u8.ndim == 3:
        return float(structural_similarity(a_u8, b_u8, channel_axis=2, data_range=255))
    return float(structural_similarity(a_u8, b_u8, data_range=255))


def lpips_available() -> bool:
    global _LPIPS_MODEL, _LPIPS_TRIED
    if _LPIPS_TRIED:
        return _LPIPS_MODEL is not None
    _LPIPS_TRIED = True
    try:
        import lpips  # noqa: F401
        import torch
        torch.set_num_threads(2)
        # lpips ships legacy (non-zip) weight files; PyTorch >= 2.6 defaults weights_only=True which
        # rejects them. These are the package's own bundled weights, so allow the legacy loader.
        orig_load = torch.load

        def _load(*a, **kw):
            kw.setdefault("weights_only", False)
            return orig_load(*a, **kw)

        torch.load = _load
        try:
            _LPIPS_MODEL = lpips.LPIPS(net="alex", verbose=False)
            _LPIPS_MODEL.eval()
        finally:
            torch.load = orig_load
    except Exception:
        _LPIPS_MODEL = None
    return _LPIPS_MODEL is not None


def lpips_distance(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    """LPIPS (AlexNet) distance. Lower is closer to the reference. Raises if unavailable."""
    import torch
    if not lpips_available():
        raise RuntimeError("LPIPS not available")
    model = _LPIPS_MODEL

    def prep(x):
        t = torch.from_numpy(x[:, :, ::-1].copy()).float().permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
        return t

    # Resize to a common size if needed (LPIPS requires equal shapes).
    if a_u8.shape != b_u8.shape:
        b_u8 = cv2.resize(b_u8, (a_u8.shape[1], a_u8.shape[0]), interpolation=cv2.INTER_AREA)
    with torch.inference_mode():
        d = model(prep(a_u8), prep(b_u8))
    return float(d.item())


def luma_u8(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def detail_layer(gray_u8: np.ndarray) -> np.ndarray:
    g = gray_u8.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 1.2)


def temporal_pair_metrics(prev_bgr: np.ndarray, cur_bgr: np.ndarray, prev_ref: np.ndarray | None = None,
                          cur_ref: np.ndarray | None = None) -> dict:
    """Temporal metrics for one consecutive frame pair.

    flicker: high-frequency detail change in areas that are static in the reference (or, without a
    reference, where both frames are nearly equal). Lower is more stable.
    delta_err: |(cur - prev) - (ref_cur - ref_prev)| mean absolute difference in luma.
    """
    p = luma_u8(prev_bgr).astype(np.float32)
    c = luma_u8(cur_bgr).astype(np.float32)
    diff = np.abs(c - p)
    out = {"mad": float(diff.mean())}
    if prev_ref is not None and cur_ref is not None:
        pr = luma_u8(prev_ref).astype(np.float32)
        cr = luma_u8(cur_ref).astype(np.float32)
        static = np.abs(cr - pr) < 1.5
        dd = detail_layer(luma_u8(cur_bgr)) - detail_layer(luma_u8(prev_bgr))
        out["flicker"] = float(np.abs(dd[static]).mean()) if static.sum() > 100 else 0.0
        out["delta_err"] = float(np.abs((c - p) - (cr - pr)).mean())
        out["static_fraction"] = float(static.mean())
    else:
        static = diff < 1.5
        dd = detail_layer(luma_u8(cur_bgr)) - detail_layer(luma_u8(prev_bgr))
        out["flicker"] = float(np.abs(dd[static]).mean()) if static.sum() > 100 else 0.0
    return out


def edge_sharpness(gray_u8: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
