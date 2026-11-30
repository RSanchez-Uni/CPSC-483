"""Read InkML files (CROHME and MathWriting both use this format)."""
import xml.etree.ElementTree as ET

import numpy as np

NS = {"ink": "http://www.w3.org/2003/InkML"}


def _parse_trace(text):
    """'x y [t], x y [t], ...' -> (N, 2) array of x, y. Extra channels are dropped."""
    pts = [p.split() for p in text.strip().split(",") if p.strip()]
    return np.array([[float(p[0]), float(p[1])] for p in pts])


def read_inkml(path):
    """Return (annotations, strokes) with strokes in file order.
    annotations maps annotation type -> text (e.g. 'truth', 'label', 'writer')."""
    root = ET.parse(path).getroot()
    ann = {a.get("type"): (a.text or "").strip() for a in root.findall("ink:annotation", NS)}
    strokes = [_parse_trace(tr.text) for tr in root.findall("ink:trace", NS)]
    return ann, strokes


def read_crohme_symbols(path):
    """Read a CROHME InkML file with its ground-truth stroke groups.

    Returns (annotations, symbols) where each symbol is a dict:
      label   : symbol class (traceGroup truth)
      sym_id  : annotationXML href, matches the IDs in the SymLG .lg files
      strokes : list of (N, 2) arrays
    Files without traceGroups return an empty symbol list.
    """
    root = ET.parse(path).getroot()
    ann = {a.get("type"): (a.text or "").strip() for a in root.findall("ink:annotation", NS)}
    traces = {tr.get("id"): _parse_trace(tr.text) for tr in root.findall("ink:trace", NS)}
    symbols = []
    outer = root.find("ink:traceGroup", NS)
    if outer is None:
        return ann, symbols
    for tg in outer.findall("ink:traceGroup", NS):
        truth = tg.find("ink:annotation[@type='truth']", NS)
        ref = tg.find("ink:annotationXML", NS)
        ids = [tv.get("traceDataRef") for tv in tg.findall("ink:traceView", NS)]
        strokes = [traces[i] for i in ids if i in traces]
        if truth is None or not strokes:
            continue
        symbols.append({
            "label": (truth.text or "").strip(),
            "sym_id": ref.get("href") if ref is not None else None,
            "strokes": strokes,
        })
    return ann, symbols


def bbox(strokes):
    """(xmin, ymin, xmax, ymax) of a list of strokes."""
    pts = np.concatenate(strokes)
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    return float(x0), float(y0), float(x1), float(y1)
