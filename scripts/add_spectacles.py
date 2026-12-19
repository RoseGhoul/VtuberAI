"""
Renders studio-grade 4x-supersampled anime spectacles tailored to Sai's 3/4 head pose
and composites them cleanly onto normalized 768x768 transparent avatar PNGs.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
AVATARS_DIR = ROOT / "assets" / "avatars"


def _rounded_lens_polygon(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_rad: float,
    n_points: int = 72,
    squareness: float = 2.6,
    bottom_taper: float = 0.08,
) -> list[Tuple[float, float]]:
    """
    Superellipse lens contour (modern sleek anime rectangular-oval spectacles),
    with subtle downward taper and rotated to match the character's head tilt.
    """
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    pts: list[Tuple[float, float]] = []
    for i in range(n_points):
        t = 2.0 * math.pi * i / n_points
        ct = math.cos(t)
        st = math.sin(t)
        # Superellipse coordinates
        ux = math.copysign(abs(ct) ** (2.0 / squareness), ct)
        uy = math.copysign(abs(st) ** (2.0 / squareness), st)
        # Slightly wider on top brow, gently tapered on lower cheek
        if uy > 0:
            ux *= 1.0 - bottom_taper * uy
        lx = ux * rx
        ly = uy * ry
        # Rotate and translate
        wx = cx + lx * cos_a - ly * sin_a
        wy = cy + lx * sin_a + ly * cos_a
        pts.append((wx, wy))
    return pts


def _draw_thick_closed_curve(
    draw: ImageDraw.ImageDraw,
    pts: list[Tuple[float, float]],
    color: Tuple[int, int, int, int],
    width: int,
) -> None:
    closed = pts + [pts[0]]
    draw.line(closed, fill=color, width=width, joint="curve")
    # Smooth joins with circles at vertices
    r = width / 2.0
    for x, y in pts:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def _draw_upper_brow_accent(
    draw: ImageDraw.ImageDraw,
    pts: list[Tuple[float, float]],
    color: Tuple[int, int, int, int],
    width: int,
) -> None:
    """Slightly thicker upper rim (sleek anime browline look)."""
    n = len(pts)
    # Upper arc corresponds to angles around -pi .. 0 (second half of circle in screen coords)
    upper = pts[int(n * 0.52) : int(n * 0.98)]
    if len(upper) >= 2:
        draw.line(upper, fill=color, width=width, joint="curve")
        r = width / 2.0
        for x, y in upper:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def render_spectacles_layer(size: int = 768) -> Image.Image:
    """Build a 4x supersampled RGBA spectacles overlay aligned to Sai's 768x768 face."""
    S = 4
    W, H = size * S, size * S
    scale = (size / 768.0) * S

    # Head tilt angle from left eye (202, 386) -> right eye (334, 360)
    angle_rad = math.atan2(-26.0, 132.0)  # ~ -11.15 deg

    # Viewer's LEFT lens (slightly foreshortened for 3/4 perspective)
    l_cx, l_cy = 202.0 * scale, 386.0 * scale
    l_rx, l_ry = 45.0 * scale, 31.0 * scale

    # Viewer's RIGHT lens (closer to viewer, slightly wider)
    r_cx, r_cy = 335.0 * scale, 360.0 * scale
    r_rx, r_ry = 53.0 * scale, 33.0 * scale

    left_pts = _rounded_lens_polygon(l_cx, l_cy, l_rx, l_ry, angle_rad)
    right_pts = _rounded_lens_polygon(r_cx, r_cy, r_rx, r_ry, angle_rad)

    # 1. Soft cheek contact shadow beneath the lower rims
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    l_sh = [(x + 1.5 * scale, y + 6.0 * scale) for x, y in left_pts]
    r_sh = [(x + 1.5 * scale, y + 6.0 * scale) for x, y in right_pts]
    _draw_thick_closed_curve(sdraw, l_sh, (68, 38, 28, 42), int(4.2 * scale))
    _draw_thick_closed_curve(sdraw, r_sh, (68, 38, 28, 42), int(4.2 * scale))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=3.0 * scale))

    # 2. Translucent glass lenses + anime diagonal glare ribbons
    glass = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glass)
    gdraw.polygon(left_pts, fill=(210, 232, 255, 24))
    gdraw.polygon(right_pts, fill=(210, 232, 255, 24))

    # Clip crisp diagonal glare stripes inside each lens
    lens_mask = Image.new("L", (W, H), 0)
    mdraw = ImageDraw.Draw(lens_mask)
    mdraw.polygon(left_pts, fill=255)
    mdraw.polygon(right_pts, fill=255)

    glare = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gldraw = ImageDraw.Draw(glare)
    # Two clean diagonal sheen bands per lens
    for cx, cy in ((l_cx, l_cy), (r_cx, r_cy)):
        gldraw.line(
            [(cx - 32 * scale, cy + 36 * scale), (cx + 12 * scale, cy - 38 * scale)],
            fill=(255, 255, 255, 58),
            width=int(9.5 * scale),
        )
        gldraw.line(
            [(cx - 12 * scale, cy + 36 * scale), (cx + 30 * scale, cy - 38 * scale)],
            fill=(255, 255, 255, 42),
            width=int(3.8 * scale),
        )
    glare.putalpha(
        Image.fromarray(
            np.minimum(np.array(glare.getchannel("A")), np.array(lens_mask)),
            mode="L",
        )
    )

    # 3. Frame structure (outer dark ink outline + gunmetal charcoal frame + subtle top glint)
    frame = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(frame)

    ink_color = (16, 18, 24, 255)
    rim_color = (34, 38, 48, 255)
    highlight_color = (130, 145, 170, 145)

    # Right temple arm going from right hinge (387, 344) toward top of ear (432, 317)
    r_hinge = (385.0 * scale, 344.0 * scale)
    r_ear = (434.0 * scale, 317.0 * scale)
    fdraw.line([r_hinge, r_ear], fill=ink_color, width=int(5.6 * scale))
    fdraw.line([r_hinge, r_ear], fill=rim_color, width=int(3.2 * scale))

    # Short left hinge stub tucking behind left bangs
    l_hinge = (158.0 * scale, 391.0 * scale)
    l_stub = (146.0 * scale, 392.0 * scale)
    fdraw.line([l_hinge, l_stub], fill=ink_color, width=int(5.4 * scale))

    # Nose bridge connecting inner edges of the two lenses with a clean slight arch
    bridge_pts = [
        (244.0 * scale, 372.0 * scale),
        (256.0 * scale, 365.0 * scale),
        (269.0 * scale, 363.0 * scale),
        (283.0 * scale, 366.0 * scale),
    ]
    fdraw.line(bridge_pts, fill=ink_color, width=int(5.8 * scale), joint="curve")
    fdraw.line(bridge_pts, fill=rim_color, width=int(3.0 * scale), joint="curve")

    # Small subtle nose pad stems
    fdraw.line(
        [(246.0 * scale, 379.0 * scale), (252.0 * scale, 386.0 * scale)],
        fill=(70, 76, 92, 200),
        width=int(2.0 * scale),
    )
    fdraw.line(
        [(282.0 * scale, 372.0 * scale), (277.0 * scale, 381.0 * scale)],
        fill=(70, 76, 92, 200),
        width=int(2.0 * scale),
    )

    # Outer rims (dark ink + charcoal core + slightly bolder top browline)
    for pts in (left_pts, right_pts):
        _draw_thick_closed_curve(fdraw, pts, ink_color, int(5.4 * scale))
        _draw_thick_closed_curve(fdraw, pts, rim_color, int(3.0 * scale))
        _draw_upper_brow_accent(fdraw, pts, ink_color, int(6.8 * scale))
        _draw_upper_brow_accent(fdraw, pts, rim_color, int(4.0 * scale))

    # Tiny crisp metallic highlight along top-left edge of each frame
    for pts in (left_pts, right_pts):
        n = len(pts)
        hi = [(x, y - 0.8 * scale) for x, y in pts[int(n * 0.60) : int(n * 0.80)]]
        if len(hi) >= 2:
            fdraw.line(hi, fill=highlight_color, width=int(1.6 * scale))

    # Composite layers together and downsample 4x -> 1x with LANCZOS
    combined = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    combined = Image.alpha_composite(combined, shadow)
    combined = Image.alpha_composite(combined, glass)
    combined = Image.alpha_composite(combined, glare)
    combined = Image.alpha_composite(combined, frame)
    return combined.resize((size, size), Image.Resampling.LANCZOS)


def apply_spectacles_to_image(avatar: Image.Image, glasses_layer: Image.Image) -> Image.Image:
    """
    Composites the spectacles layer onto an avatar PNG, letting dark hair locks
    around the temple/ear naturally sit slightly over the temple arm for realism.
    """
    base = avatar.convert("RGBA")
    g = glasses_layer.copy()

    # Tuck the temple arm naturally behind dark hair strands around x > 388
    base_arr = np.array(base)
    g_arr = np.array(g)
    h, w, _ = base_arr.shape
    rgb = base_arr[:, :, :3].astype(np.int16)
    luma = (rgb[:, :, 0] * 3 + rgb[:, :, 1] * 6 + rgb[:, :, 2]) // 10
    is_dark_hair = (luma < 52) & (base_arr[:, :, 3] > 200)

    # Mask only the temple region (right side x > 386 and left stub x < 158) where hair overlaps arm
    temple_zone = np.zeros((h, w), dtype=bool)
    temple_zone[:, int(w * (386 / 768)) :] = True
    temple_zone[:, : int(w * (158 / 768))] = True
    occluded = temple_zone & is_dark_hair
    g_arr[occluded, 3] = 0

    return Image.alpha_composite(base, Image.fromarray(g_arr, mode="RGBA"))


def main() -> None:
    glasses = render_spectacles_layer(768)
    for p in sorted(AVATARS_DIR.glob("*.png")):
        im = Image.open(p)
        out = apply_spectacles_to_image(im, glasses)
        out.save(p, format="PNG", optimize=True)
        print(f"Added spectacles -> {p.name}")


if __name__ == "__main__":
    main()
