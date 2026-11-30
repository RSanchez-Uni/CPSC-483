"""Step 3: rebuild a LaTeX string from recognized symbols and their boxes.

Baseline: sort left to right. Optional layout rules mark a smaller, raised
symbol as a superscript and a long horizontal stroke with symbols above and
below as a fraction. Thresholds are starting guesses; tune them on validation.
"""
from dataclasses import dataclass


@dataclass
class Sym:
    label: str
    x0: float
    y0: float  # InkML y grows downward
    x1: float
    y1: float

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    @property
    def h(self):
        return self.y1 - self.y0


def left_to_right(symbols):
    return " ".join(s.label for s in sorted(symbols, key=lambda s: s.x0))


def _is_frac_bar(s, symbols):
    if s.label != "-":
        return False
    width = s.x1 - s.x0
    inside = [o for o in symbols if o is not s and s.x0 <= o.cx <= s.x1]
    above = [o for o in inside if o.cy < s.cy]
    below = [o for o in inside if o.cy > s.cy]
    return bool(above and below) and width > 1.5 * max(o.h for o in inside)


def with_layout(symbols, sup_ratio=0.75, sup_raise=0.3):
    """Left-to-right with simple fraction and superscript rules (no nesting beyond one level)."""
    symbols = sorted(symbols, key=lambda s: s.x0)
    used, out, prev = set(), [], None
    for s in symbols:
        if id(s) in used:
            continue
        if _is_frac_bar(s, symbols):
            num = [o for o in symbols if o is not s and s.x0 <= o.cx <= s.x1 and o.cy < s.cy]
            den = [o for o in symbols if o is not s and s.x0 <= o.cx <= s.x1 and o.cy > s.cy]
            used.update(id(o) for o in num + den)
            out.append(f"\\frac{{{with_layout(num)}}}{{{with_layout(den)}}}")
            prev = s
            continue
        if (prev is not None and prev.h > 0 and s.h < sup_ratio * prev.h
                and s.y1 < prev.cy and (prev.cy - s.cy) > sup_raise * prev.h):
            out.append(f"^{{{s.label}}}")
            continue  # keep `prev` as the base for a following superscript symbol
        out.append(s.label)
        prev = s
    return " ".join(out)
