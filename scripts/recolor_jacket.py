"""
Surgically recolors the crimson/burgundy jacket in the lower torso region of
the 768x768 Sai sprites to a rich anime cel-shaded sapphire/cobalt blue while
preserving all dark ink lineart, cel-shading folds, skin tones, and facial blush.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
AVATARS_DIR = ROOT / "assets" / "avatars"


def recolor_jacket_blue(img: Image.Image, target_hue_deg: float = 216.0) -> Image.Image:
    """
    Convert crimson/burgundy jacket pixels (y >= 72% height) into deep anime cobalt blue
    with smooth anti-aliased blending along black ink seams.
    """
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    h, w, _ = arr.shape

    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]

    # Convert RGB -> HSV (OpenCV H in [0..179], S in [0..255], V in [0..255])
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    H = hsv[:, :, 0] * 2.0  # degrees [0..360)
    S = hsv[:, :, 1] / 255.0
    V = hsv[:, :, 2] / 255.0

    # Strict jacket zone (crimson jacket shoulders start below ~81% height, well below neck skin)
    y_grid = np.arange(h)[:, None]
    in_jacket_zone = y_grid >= int(h * 0.80)

    # Crimson/burgundy hue is near 320..360 or 0..8 degrees, strongly red-magenta, never warm peach skin
    r_f = rgb[:, :, 0].astype(np.float32)
    g_f = rgb[:, :, 1].astype(np.float32)
    b_f = rgb[:, :, 2].astype(np.float32)

    is_red_hue = (H >= 320.0) | (H <= 8.0)
    red_dominance = (r_f - g_f)
    # Soft mask in [0..1] for clean anti-aliased transitions along black outlines
    sat_weight = np.clip((S - 0.25) / 0.18, 0.0, 1.0)
    dom_weight = np.clip((red_dominance - 22.0) / 18.0, 0.0, 1.0)
    # Exclude skin tones completely (warm hues 8..45 or bright peach pixels)
    not_skin = ~((H >= 8.0) & (H <= 48.0)) & ~(V > 0.72)

    mask = (
        in_jacket_zone
        & is_red_hue
        & not_skin
        & (alpha > 10)
        & (V > 0.08)
    ).astype(np.float32) * sat_weight * dom_weight

    # Slightly feather the mask by 1px to avoid crisp seams on anti-aliased edges
    mask = cv2.GaussianBlur(mask, (3, 3), 0.6)
    mask = np.clip(mask, 0.0, 1.0)

    # Build recolored HSV: shift hue to rich cobalt/sapphire blue, keep original cel-shading value
    new_hsv = hsv.copy()
    new_hsv[:, :, 0] = (target_hue_deg / 2.0) % 180.0
    # Slight saturation & value balance so blue reads as rich anime jacket fabric (not neon)
    new_hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.02, 0, 235)
    new_hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.08, 0, 255)

    recolored_rgb = cv2.cvtColor(new_hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    blended_rgb = rgb.astype(np.float32) * (1.0 - mask[:, :, None]) + recolored_rgb * mask[:, :, None]

    out = arr.copy()
    out[:, :, :3] = np.clip(blended_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def main() -> None:
    for p in sorted(AVATARS_DIR.glob("*.png")):
        im = Image.open(p)
        out = recolor_jacket_blue(im)
        out.save(p, format="PNG", optimize=True)
        print(f"Recolored jacket blue -> {p.name}")


if __name__ == "__main__":
    main()
