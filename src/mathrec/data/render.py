"""Render pen strokes to a fixed-size grayscale image."""
import re

import numpy as np
from PIL import Image, ImageDraw


def render(strokes, size=32, pad=2, scale=4, width=1.5):
    """Draw strokes centred in a size x size image, keeping the aspect ratio.
    Drawn at `scale` times the size and shrunk, which smooths the lines.
    Returns a uint8 array: white strokes (255) on black (0).

    Note: every symbol is scaled to fill the box, so '.', ',', '\\cdot' and '-'
    lose their real size. Keep the original width/height/aspect ratio as extra
    features (see `shape_features`)."""
    pts = np.concatenate(strokes)
    lo, hi = pts.min(0), pts.max(0)
    span = max((hi - lo).max(), 1e-6)
    big, inner = size * scale, (size - 2 * pad) * scale
    k = inner / span
    off = (big - (hi - lo) * k) / 2  # centre the shorter side
    img = Image.new("L", (big, big), 0)
    d = ImageDraw.Draw(img)
    w = max(1, int(round(width * scale)))
    for s in strokes:
        xy = [tuple(v) for v in ((s - lo) * k + off)]
        if len(xy) == 1:
            x, y = xy[0]
            d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=255)
        else:
            d.line(xy, fill=255, width=w, joint="curve")
    return np.asarray(img.resize((size, size), Image.LANCZOS))


def shape_features(sym_strokes, expr_strokes):
    """Size of a symbol relative to its whole expression: (w, h, aspect)."""
    s, e = np.concatenate(sym_strokes), np.concatenate(expr_strokes)
    ref = max(float((e.max(0) - e.min(0))[1]), 1e-6)  # expression height
    w, h = (s.max(0) - s.min(0)) / ref
    return float(w), float(h), float(w / max(h, 1e-6))


def safe(label):
    """Turn a LaTeX label into a folder name, e.g. '\\alpha' -> 'alpha', '(' -> 'u0028'."""
    s = label.lstrip("\\")
    return s if re.fullmatch(r"[A-Za-z0-9]+", s) else "_".join(f"u{ord(c):04x}" for c in label)
