"""Stipple plates for Note 02, drawn from the E0 training logs.

    python3 art_note02.py results/apple-m3-max-36gb-b16 <out_dir>

hero.webp   a tuft: 90 runs rise from one root (step 0, identical loss). Height is the
            step, sideways distance is how far each run's loss has drifted from the
            mean of all runs at that step (signed power 0.8, so early drift shows a little).
plate.webp  the same 90 runs as loss curves against step, with the final stretch only.
Needs Pillow with WebP support.
"""
import math
import random
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

INK = (23, 23, 25)
PAPER = (255, 255, 255)
rng = random.Random(11)


def load(folder):
    out = {}
    for p in sorted((folder / "logs").glob("*.log")):
        txt = p.read_text().replace("\r", "\n")
        out[p.stem] = [float(x) for x in re.findall(r"step \d+ \([\d.]+%\) \| loss: ([\d.]+)", txt)]
    return out


def dot(d, x, y, r=0.9):
    d.ellipse([x - r, y - r, x + r, y + r], fill=INK)


def hero(cv, path, W=640, H=688):
    img = Image.new("RGB", (W * 2, H * 2), PAPER)
    d = ImageDraw.Draw(img)
    n = min(len(c) for c in cv.values())
    mean = [sum(c[k] for c in cv.values()) / len(cv) for k in range(n)]
    scale = W * 2 * 0.44 / max(abs(c[k] - mean[k]) for c in cv.values() for k in range(n)) ** 0.8
    for c in cv.values():
        for k in range(n):
            dev = c[k] - mean[k]
            x = W + math.copysign(abs(dev) ** 0.8, dev) * scale
            y = H * 2 - 40 - (k / (n - 1)) * (H * 2 - 90)
            for _ in range(2 if k < 40 else 1):
                if rng.random() < 0.75:
                    dot(d, x + rng.gauss(0, 2.2), y + rng.gauss(0, 2.2), 1.6)
    img.resize((W, H), Image.LANCZOS).save(path, "WEBP", quality=82, method=6)


def plate(cv, path, W=1200, H=600):
    img = Image.new("RGB", (W * 2, H * 2), PAPER)
    d = ImageDraw.Draw(img)
    k0 = 40
    n = min(len(c) for c in cv.values())
    lo = min(min(c[k0:n]) for c in cv.values())
    hi = max(max(c[k0:n]) for c in cv.values())
    for c in cv.values():
        for k in range(k0, n):
            x = 120 + (k - k0) / (n - 1 - k0) * (W * 2 - 240)
            y = H * 2 - 120 - (c[k] - lo) / (hi - lo) * (H * 2 - 240)
            if rng.random() < 0.55:
                dot(d, x + rng.gauss(0, 2.5), y + rng.gauss(0, 2.5), 1.6)
    img.resize((W, H), Image.LANCZOS).save(path, "WEBP", quality=82, method=6)


if __name__ == "__main__":
    cv = load(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    hero(cv, out / "hero.webp")
    plate(cv, out / "plate.webp")
    print(f"{len(cv)} runs -> {out}")
