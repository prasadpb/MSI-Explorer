"""Draw the MSI-Spa logo: spa stones whose surfaces are simulated ion images.

Usage: python tools/make_logo.py [out.png]   (simulated data only, fixed seed)
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse


def ion_image(n, seed, k=6):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] / n
    img = np.zeros((n, n))
    for _ in range(k):
        cx, cy = rng.random(2)
        s = 0.08 + 0.18 * rng.random()
        img += rng.random() * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    img += 0.08 * rng.random((n, n))  # pixel noise
    return (img - img.min()) / (np.ptp(img) + 1e-9)


def main(out):
    fig = plt.figure(figsize=(10.24, 10.24), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    # water ripples
    for i, (w, h, a) in enumerate([(9.4, 1.7, .25), (8.2, 1.4, .4), (7.0, 1.1, .6)]):
        ax.add_patch(Ellipse((5, 2.55), w, h, fill=False, ec="#2a9dbd", lw=3, alpha=a))
    # stones: (cx, cy, w, h, cmap, seed)
    stones = [(5.0, 3.35, 7.4, 2.3, "viridis", 1),
              (5.15, 5.35, 5.5, 1.9, "plasma", 2),
              (4.95, 6.95, 3.7, 1.5, "inferno", 3)]
    for cx, cy, w, h, cm, seed in stones:
        img = ion_image(32, seed)
        im = ax.imshow(img, extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2),
                       cmap=cm, interpolation="nearest", zorder=3, aspect="auto")
        clip = Ellipse((cx, cy), w, h, transform=ax.transData)
        im.set_clip_path(clip)
        ax.add_patch(Ellipse((cx, cy), w, h, fill=False, ec="#1b2a35", lw=5, zorder=4))
    # leaf on top (lens shape between two arcs)
    t = np.linspace(0, 1, 50)
    bx = 5.35 + 1.5 * t
    arc = 0.55 * np.sin(np.pi * t)
    ax.fill(np.r_[bx, bx[::-1]], np.r_[8.0 + 0.9 * t + arc, (8.0 + 0.9 * t - arc)[::-1]],
            color="#3aa17e", zorder=5)
    ax.plot([5.35, 6.85], [8.0, 8.9], color="#1f6f55", lw=3, zorder=6)
    ax.text(5, 0.95, "MSI-Spa", ha="center", va="center", fontsize=62,
            fontweight="bold", family="DejaVu Sans", color="#1b2a35")
    ax.text(5, 0.30, "Spatial Explorer for MALDI-MSI", ha="center", va="center",
            fontsize=22, family="DejaVu Sans", color="#4a5b66")
    fig.savefig(out, dpi=100, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logo.png")
