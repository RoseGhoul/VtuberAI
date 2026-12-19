"""
Normalize raw avatar emotion images into uniform, aligned transparent PNGs
suitable for OBS Browser Source overlays.

Removes pure/near-white background ONLY from pixels connected to the image
border (so white sclera in eyes and highlights inside the character are
100% preserved!), applies subtle edge anti-aliasing, and outputs 768x768 PNGs.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "assets" / "raw"
OUT_DIR = ROOT / "assets" / "avatars"
TARGET_SIZE = 768


def remove_border_white_bg(img: Image.Image, threshold: int = 238, soft_band: int = 24) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3].astype(np.int16)

    # Distance from pure white (max channel deviation + chroma)
    min_ch = rgb.min(axis=2)
    max_ch = rgb.max(axis=2)
    chroma = max_ch - min_ch
    is_bg_candidate = (min_ch >= threshold) & (chroma <= 22)

    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    # Seed flood fill from all border pixels that look like background
    for x in range(w):
        if is_bg_candidate[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if is_bg_candidate[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_bg_candidate[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if is_bg_candidate[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_candidate[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    # Also clear tiny trapped pure-white background gaps between hair strands & fur collar
    # while strictly protecting the eye/mouth region in the center of the face.
    pure_white = (min_ch >= 240) & (chroma <= 18) & (~visited)
    ys, xs = np.where(pure_white)
    seen_inner = np.zeros((h, w), dtype=bool)
    # Protected face box covering eyes and mouth (in relative image coordinates)
    fx0, fx1 = int(w * 0.20), int(w * 0.56)
    fy0, fy1 = int(h * 0.36), int(h * 0.66)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen_inner[sy, sx]:
            continue
        comp: list[tuple[int, int]] = []
        cq: deque[tuple[int, int]] = deque([(sy, sx)])
        seen_inner[sy, sx] = True
        in_face_box = False
        while cq:
            cy, cx = cq.popleft()
            comp.append((cy, cx))
            if fx0 <= cx <= fx1 and fy0 <= cy <= fy1:
                in_face_box = True
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and not seen_inner[ny, nx] and pure_white[ny, nx]:
                    seen_inner[ny, nx] = True
                    cq.append((ny, nx))
        if not in_face_box and len(comp) < (h * w * 0.02):
            for cy, cx in comp:
                visited[cy, cx] = True

    alpha = np.where(visited, 0, 255).astype(np.uint8)

    # Soften 1-2px fringe around the cutout for clean edges against dark OBS scenes
    alpha_img = Image.fromarray(alpha, mode="L")
    soft_alpha = alpha_img.filter(ImageFilter.GaussianBlur(radius=0.8))
    soft_arr = np.array(soft_alpha, dtype=np.uint8)
    # Keep solid interior fully opaque, only feather near background border
    final_alpha = np.where(visited, 0, np.minimum(alpha, np.where(soft_arr < 245, soft_arr, 255)))

    # Gently de-halo bright semi-transparent fringe pixels
    fringe = (final_alpha > 0) & (final_alpha < 220) & (min_ch > threshold - soft_band)
    final_alpha[fringe] = (final_alpha[fringe] * 0.5).astype(np.uint8)

    arr[:, :, 3] = final_alpha
    return Image.fromarray(arr, mode="RGBA")


def normalize_one(src: Path, dst: Path) -> None:
    img = Image.open(src)
    cut = remove_border_white_bg(img)
    # Resize cleanly to square TARGET_SIZE x TARGET_SIZE preserving aspect ratio bottom-anchored
    cut.thumbnail((TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (TARGET_SIZE, TARGET_SIZE), (0, 0, 0, 0))
    x_off = (TARGET_SIZE - cut.width) // 2
    y_off = TARGET_SIZE - cut.height
    canvas.paste(cut, (x_off, y_off), cut)
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, format="PNG", optimize=True)


def main(with_spectacles: bool = True, blue_jacket: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    glasses_layer = None
    if with_spectacles:
        from add_spectacles import apply_spectacles_to_image, render_spectacles_layer

        glasses_layer = render_spectacles_layer(TARGET_SIZE)
    recolor_fn = None
    if blue_jacket:
        from recolor_jacket import recolor_jacket_blue

        recolor_fn = recolor_jacket_blue

    if RAW_DIR.exists():
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            for p in sorted(RAW_DIR.glob(ext)):
                out = OUT_DIR / f"{p.stem}.png"
                normalize_one(p, out)
                im = Image.open(out)
                if recolor_fn is not None:
                    im = recolor_fn(im)
                if glasses_layer is not None:
                    im = apply_spectacles_to_image(im, glasses_layer)
                im.save(out, format="PNG", optimize=True)
                print(f"Normalized {p.name} -> {out}")

    # Ensure neutral fallback from sai_prof.jpg if neutral.png not yet generated
    neutral_out = OUT_DIR / "neutral.png"
    base_ref = ROOT / "sai_prof.jpg"
    if not neutral_out.exists() and base_ref.exists():
        normalize_one(base_ref, neutral_out)
        im = Image.open(neutral_out)
        if recolor_fn is not None:
            im = recolor_fn(im)
        if glasses_layer is not None:
            im = apply_spectacles_to_image(im, glasses_layer)
        im.save(neutral_out, format="PNG", optimize=True)
        print(f"Created fallback neutral.png from {base_ref.name}")


if __name__ == "__main__":
    main()
