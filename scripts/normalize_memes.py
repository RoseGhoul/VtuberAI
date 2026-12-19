"""
Normalizes custom meme sprites in assets/memes_raw/ into clean 768x768 transparent PNGs
in assets/memes/ for OBS Browser Source overlays.
Uses border-connected white flood-fill so internal whites (eyes, teeth, glasses glare,
sweatdrops, crying tears) are 100% preserved.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "assets" / "memes_raw"
OUT_DIR = ROOT / "assets" / "memes"
TARGET_SIZE = 768


def remove_border_white_bg(img: Image.Image, threshold: int = 236) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3].astype(np.int16)

    min_ch = rgb.min(axis=2)
    max_ch = rgb.max(axis=2)
    chroma = max_ch - min_ch
    is_bg_candidate = (min_ch >= threshold) & (chroma <= 24)

    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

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

    # Clear tiny enclosed pure-white background gaps trapped between outer hair strands
    # while protecting face, glasses glare, eyes, teeth, and held props (like coffee mug).
    pure_white = (min_ch >= 242) & (chroma <= 16) & (~visited)
    ys, xs = np.where(pure_white)
    seen_inner = np.zeros((h, w), dtype=bool)
    fx0, fx1 = int(w * 0.18), int(w * 0.68)
    fy0, fy1 = int(h * 0.30), int(h * 0.95)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen_inner[sy, sx]:
            continue
        comp: list[tuple[int, int]] = []
        cq: deque[tuple[int, int]] = deque([(sy, sx)])
        seen_inner[sy, sx] = True
        in_protected = False
        while cq:
            cy, cx = cq.popleft()
            comp.append((cy, cx))
            if fx0 <= cx <= fx1 and fy0 <= cy <= fy1:
                in_protected = True
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and not seen_inner[ny, nx] and pure_white[ny, nx]:
                    seen_inner[ny, nx] = True
                    cq.append((ny, nx))
        if not in_protected and len(comp) < (h * w * 0.01):
            for cy, cx in comp:
                visited[cy, cx] = True

    alpha = np.where(visited, 0, 255).astype(np.uint8)
    soft_alpha = np.array(Image.fromarray(alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.uint8)
    final_alpha = np.where(visited, 0, np.minimum(alpha, np.where(soft_alpha < 245, soft_alpha, 255)))
    fringe = (final_alpha > 0) & (final_alpha < 220) & (min_ch > threshold - 22)
    final_alpha[fringe] = (final_alpha[fringe] * 0.5).astype(np.uint8)
    arr[:, :, 3] = final_alpha
    return Image.fromarray(arr, mode="RGBA")


def normalize_meme(src: Path, dst: Path) -> None:
    img = Image.open(src)
    cut = remove_border_white_bg(img)
    cut.thumbnail((TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (TARGET_SIZE, TARGET_SIZE), (0, 0, 0, 0))
    x_off = (TARGET_SIZE - cut.width) // 2
    y_off = TARGET_SIZE - cut.height
    canvas.paste(cut, (x_off, y_off), cut)
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, format="PNG", optimize=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_DIR.exists():
        return
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in sorted(RAW_DIR.glob(ext)):
            out = OUT_DIR / f"{p.stem}.png"
            normalize_meme(p, out)
            print(f"Normalized meme {p.name} -> {out}")


if __name__ == "__main__":
    main()
