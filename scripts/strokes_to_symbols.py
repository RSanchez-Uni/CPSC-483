"""Cut MathWriting equations into labeled symbol images.

Usage:
    python strokes_to_symbols.py DATA_DIR OUT_DIR [--size 32] [--pad 2]

DATA_DIR is the unpacked MathWriting folder (the excerpt or the full set).
Two sources of labeled symbols are produced:

  human/      Real handwriting. symbols.jsonl says which strokes of which
              train/ ink make up each symbol (6,423 symbols, 229 classes).
  synthetic/  Synthetic inks cut using synthetic-bboxes.jsonl. Each stroke
              is assigned to the LaTeX bounding box that contains most of
              its points.

Every image goes to OUT_DIR/<source>/<class>/<id>.png and a row is written
to OUT_DIR/labels.csv (path, label, source, ink_id).
Needs only numpy and Pillow.
"""
import argparse, csv, json, os, re, xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw

NS = {"ink": "http://www.w3.org/2003/InkML"}


def read_inkml(path):
    """Return (annotations dict, list of strokes). Each stroke is an (N, 2) array of x, y."""
    root = ET.parse(path).getroot()
    ann = {a.get("type"): (a.text or "") for a in root.findall("ink:annotation", NS)}
    strokes = []
    for tr in root.findall("ink:trace", NS):
        pts = [p.split() for p in tr.text.strip().split(",")]
        strokes.append(np.array([[float(p[0]), float(p[1])] for p in pts]))
    return ann, strokes


def render(strokes, size=32, pad=2, scale=4, width=1.5):
    """Draw strokes centred in a size x size image, keeping the aspect ratio.
    Drawn at `scale` times the size and shrunk, which smooths the lines.
    Returns a uint8 array: white strokes (255) on black (0)."""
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


def safe(label):
    """Turn a LaTeX label into a folder name, e.g. '\\alpha' -> 'alpha', '(' -> 'u0028'."""
    s = label.lstrip("\\")
    return s if re.fullmatch(r"[A-Za-z0-9]+", s) else "_".join(f"u{ord(c):04x}" for c in label)


def human_symbols(data, out, size, pad, writer):
    ink_cache = {}
    n = 0
    for line in open(os.path.join(data, "symbols.jsonl")):
        r = json.loads(line)
        path = os.path.join(data, "train", r["sourceSampleId"] + ".inkml")
        if not os.path.exists(path):
            continue  # the excerpt only has 100 of the 3,426 source inks
        if path not in ink_cache:
            ink_cache[path] = read_inkml(path)[1]
        strokes = [ink_cache[path][i] for i in r["strokeIndices"]]
        name = f"{r['sourceSampleId']}_{'-'.join(map(str, r['strokeIndices']))}"
        save(out, "human", r["label"], name, render(strokes, size, pad), r["sourceSampleId"], writer)
        n += 1
    return n


def synthetic_symbols(data, out, size, pad, writer):
    boxes = {}
    for line in open(os.path.join(data, "synthetic-bboxes.jsonl")):
        r = json.loads(line)
        boxes[r["label"]] = r["bboxes"]
    n = unsure = 0
    for f in sorted(os.listdir(os.path.join(data, "synthetic"))):
        ann, strokes = read_inkml(os.path.join(data, "synthetic", f))
        bb = boxes.get(ann["label"])
        if bb is None:
            continue  # no box list for this ink in this copy of the data
        groups = defaultdict(list)
        for s in strokes:
            inside = [((s[:, 0] >= b["xMin"] - 1) & (s[:, 0] <= b["xMax"] + 1) &
                       (s[:, 1] >= b["yMin"] - 1) & (s[:, 1] <= b["yMax"] + 1)).mean() for b in bb]
            best = int(np.argmax(inside))
            if inside[best] < 0.9:
                unsure += 1
            groups[best].append(s)
        for i, g in groups.items():
            save(out, "synthetic", bb[i]["token"], f"{f[:-6]}_{i}", render(g, size, pad), f[:-6], writer)
            n += 1
    return n, unsure


def save(out, source, label, name, arr, ink_id, writer):
    folder = os.path.join(out, source, safe(label))
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, name + ".png")
    Image.fromarray(arr).save(p)
    writer.writerow([os.path.relpath(p, out), label, source, ink_id])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--size", type=int, default=32); ap.add_argument("--pad", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["path", "label", "source", "ink_id"])
        h = human_symbols(a.data, a.out, a.size, a.pad, w)
        s, unsure = synthetic_symbols(a.data, a.out, a.size, a.pad, w)
    print(f"human symbols: {h}\nsynthetic symbols: {s} ({unsure} strokes had <90% of points inside their box)")
