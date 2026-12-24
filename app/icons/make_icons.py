#!/usr/bin/env python3
"""Generate the AVEE app icons (desktop + Android mipmaps) from one drawing.

Run:  .venv/bin/python app/icons/make_icons.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
ANDROID_RES = HERE.parent / "android" / "app" / "src" / "main" / "res"
S = 1024  # working size


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def find_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    # Pillow 10.1+ ships a scalable default font (Aileron).
    try:
        return ImageFont.load_default(size)
    except Exception:
        return ImageFont.load_default()


def draw_icon() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Rounded dark background with a vertical gradient.
    grad = Image.new("RGB", (S, S))
    gd = ImageDraw.Draw(grad)
    top, bottom = (26, 32, 44), (9, 11, 16)
    for y in range(S):
        gd.line([(0, y), (S, y)], fill=lerp(top, bottom, y / (S - 1)))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.22), fill=255)
    img.paste(grad, (0, 0), mask)

    # Orange glow ring.
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gdr = ImageDraw.Draw(glow)
    pad = int(S * 0.11)
    for w, alpha in ((int(S * 0.075), 60), (int(S * 0.045), 110)):
        gdr.ellipse([pad, pad, S - pad, S - pad], outline=(255, 122, 26, alpha), width=w)
    glow = glow.filter(ImageFilter.GaussianBlur(22))
    img = Image.alpha_composite(img, glow)

    d = ImageDraw.Draw(img)
    pad = int(S * 0.11)
    d.ellipse([pad, pad, S - pad, S - pad], outline=(255, 122, 26, 255), width=int(S * 0.030))
    inner = int(S * 0.175)
    d.ellipse([inner, inner, S - inner, S - inner], outline=(255, 176, 86, 120), width=int(S * 0.010))

    # "AG" monogram.
    font = find_font(int(S * 0.34))
    text = "AG"
    box = d.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    tx = (S - tw) // 2 - box[0]
    ty = (S - th) // 2 - box[1] - int(S * 0.012)
    d.text((tx + 4, ty + 8), text, font=font, fill=(0, 0, 0, 150))  # shadow
    d.text((tx, ty), text, font=font, fill=(255, 244, 230, 255))
    d.line([(S * 0.32, S * 0.72), (S * 0.68, S * 0.72)], fill=(255, 122, 26, 255), width=int(S * 0.016))
    return img


def save(img: Image.Image, path: Path, size: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((size, size), Image.LANCZOS).save(path, optimize=True)
    print(f"wrote {path.relative_to(HERE.parent.parent)} ({size}px)")


def main():
    master = draw_icon()
    master.resize((512, 512), Image.LANCZOS).save(HERE / "avee_icon_512.png", optimize=True)
    print("wrote app/icons/avee_icon_512.png (512px)")

    densities = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
    for name, px in densities.items():
        save(master, ANDROID_RES / f"mipmap-{name}" / "ic_launcher.png", px)
        save(master, ANDROID_RES / f"mipmap-{name}" / "ic_launcher_round.png", px)


if __name__ == "__main__":
    main()
