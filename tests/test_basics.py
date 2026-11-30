import numpy as np

from mathrec.data.labels import normalize
from mathrec.data.render import render, safe
from mathrec.evaluate import edit_distance, expression_metrics, tokenize
from mathrec.reassemble import Sym, left_to_right, with_layout


def test_render_shape():
    img = render([np.array([[0, 0], [10, 10]]), np.array([[0, 10], [10, 0]])], size=32)
    assert img.shape == (32, 32) and img.dtype == np.uint8 and img.max() > 0


def test_labels():
    assert normalize(">") == "\\gt"
    assert safe("\\alpha") == "alpha" and safe("(") == "u0028"


def test_tokenize_and_metrics():
    assert tokenize("\\alpha^{2}+1") == ["\\alpha", "^", "{", "2", "}", "+", "1"]
    assert edit_distance(list("abc"), list("abd")) == 1
    m = expression_metrics(["x + 1", "y"], ["x + 1", "z"])
    assert m["exp_rate_le0"] == 0.5 and m["exp_rate_le1"] == 1.0


def test_reassemble_superscript():
    syms = [Sym("x", 0, 10, 10, 20), Sym("2", 11, 2, 16, 9), Sym("+", 20, 12, 28, 18)]
    assert left_to_right(syms) == "x 2 +"
    assert with_layout(syms) == "x ^{2} +"
