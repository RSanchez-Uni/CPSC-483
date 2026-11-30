"""Cut CROHME 2023 InkML expressions into labeled symbol images.

Usage:
    python -m mathrec.data.crohme [--root data/raw/CROHME23] [--out data/interim/crohme] [--size 32]

Writes OUT/<split>/<class>/<file>_<sym>.png and OUT/labels.csv with columns
path, label, split, folder, ink_id, writer, expr, sym_id, x0, y0, x1, y1, w, h, aspect
(`expr` is the expression's ground-truth LaTeX, used for expression-level scoring).
Uses the ground-truth traceGroups, so no segmentation model is needed.
"""
import argparse
import csv
import os
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from mathrec import config
from mathrec.data.inkml import bbox, read_crohme_symbols
from mathrec.data.labels import normalize
from mathrec.data.render import render, safe, shape_features

COLUMNS = ["path", "label", "split", "folder", "ink_id", "writer", "expr", "sym_id",
           "x0", "y0", "x1", "y1", "w", "h", "aspect"]


def extract(root, out, splits, size, pad, limit=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    with open(out / "labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for split, folders in splits.items():
            for folder in folders:
                files = sorted((Path(root) / "INKML" / folder).glob("*.inkml"))[:limit]
                for f in tqdm(files, desc=f"{split}:{folder}"):
                    try:
                        ann, symbols = read_crohme_symbols(f)
                    except Exception:  # a few files fail to parse; skip them
                        skipped += 1
                        continue
                    if not symbols:
                        skipped += 1
                        continue
                    all_strokes = [s for sym in symbols for s in sym["strokes"]]
                    for i, sym in enumerate(symbols):
                        label = normalize(sym["label"])
                        d = out / split / safe(label)
                        d.mkdir(parents=True, exist_ok=True)
                        p = d / f"{f.stem}_{i}.png"
                        Image.fromarray(render(sym["strokes"], size, pad)).save(p)
                        w.writerow([os.path.relpath(p, out), label, split, folder, f.stem,
                                    ann.get("writer", ""), ann.get("truth", "").strip().strip("$").strip(), sym["sym_id"],
                                    *bbox(sym["strokes"]), *shape_features(sym["strokes"], all_strokes)])
                        n += 1
    print(f"symbols: {n}  files skipped (unparseable or unlabeled): {skipped}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=config.CROHME_DIR)
    ap.add_argument("--out", default=config.INTERIM / "crohme")
    ap.add_argument("--size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--pad", type=int, default=config.IMG_PAD)
    ap.add_argument("--limit", type=int, default=None, help="max files per folder (for quick tests)")
    a = ap.parse_args()
    extract(a.root, a.out, config.CROHME_SPLITS, a.size, a.pad, a.limit)
