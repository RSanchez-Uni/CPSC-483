"""Cut MathWriting into labeled symbol images (ported from scripts/strokes_to_symbols.py).

Usage:
    python -m mathrec.data.mathwriting [--root data/raw/mathwriting-2024] [--out data/interim/mathwriting] [--synthetic]

  human/      Real handwriting. symbols.jsonl says which strokes of which
              train/ ink make up each symbol (6,423 symbols, 229 classes).
              This is the project's external test set.
  synthetic/  (--synthetic only) Synthetic inks cut using synthetic-bboxes.jsonl.
              Each stroke goes to the LaTeX box that contains most of its points.
              Synthetic inks reuse the human glyphs, so never train on these
              while testing on human/ (the glyphs would leak).

Every image goes to OUT/<source>/<class>/<id>.png and a row is written to
OUT/labels.csv (path, label, source, ink_id). There are no writer IDs; use
ink_id as the group for any grouped split.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image

from mathrec import config
from mathrec.data.inkml import read_inkml
from mathrec.data.labels import normalize
from mathrec.data.render import render, safe


def human_symbols(data, out, size, pad, writer):
    ink_cache = {}
    n = 0
    with open(os.path.join(data, "symbols.jsonl")) as fh:
        for line in fh:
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
    with open(os.path.join(data, "synthetic-bboxes.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            boxes[r["label"]] = r["bboxes"]
    n = unsure = 0
    for f in sorted(os.listdir(os.path.join(data, "synthetic"))):
        ann, strokes = read_inkml(os.path.join(data, "synthetic", f))
        bb = boxes.get(ann.get("label"))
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
    label = normalize(label)
    folder = os.path.join(out, source, safe(label))
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, name + ".png")
    Image.fromarray(arr).save(p)
    writer.writerow([os.path.relpath(p, out), label, source, ink_id])


def extract(root, out, size=32, pad=2, synthetic=False):
    """Cut the human symbols (and optionally the synthetic inks) into OUT/labels.csv + PNGs."""
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "labels.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "source", "ink_id"])
        h = human_symbols(root, out, size, pad, w)
        print(f"human symbols: {h}")
        if synthetic:
            s, unsure = synthetic_symbols(root, out, size, pad, w)
            print(f"synthetic symbols: {s} ({unsure} strokes had <90% of points inside their box)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(config.MATHWRITING_DIR))
    ap.add_argument("--out", default=str(config.INTERIM / "mathwriting"))
    ap.add_argument("--size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--pad", type=int, default=config.IMG_PAD)
    ap.add_argument("--synthetic", action="store_true", help="also cut the synthetic inks")
    a = ap.parse_args()
    extract(a.root, a.out, a.size, a.pad, a.synthetic)
