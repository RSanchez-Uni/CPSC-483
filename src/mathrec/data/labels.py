"""Normalize symbol labels so CROHME years and MathWriting agree.

CROHME's 2016 test spells some labels differently from 2019 (e.g. '>' vs '\\gt'),
and MathWriting has 229 classes vs CROHME's 101. Extend ALIASES as you find more.
"""

ALIASES = {
    ">": "\\gt",
    "<": "\\lt",
    "\\ldots": "\\dots",
    "\\cdots": "\\dots",
    "\\{": "\\lbrace",
    "\\}": "\\rbrace",
    "\\lbrack": "[",
    "\\rbrack": "]",
    "\\mid": "|",
    "\\vert": "|",
    "\\to": "\\rightarrow",
}


def normalize(label):
    label = label.strip()
    return ALIASES.get(label, label)


def shared_classes(labels_a, labels_b):
    """Classes present (after normalization) in both label collections."""
    return sorted({normalize(x) for x in labels_a} & {normalize(x) for x in labels_b})
