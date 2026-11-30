"""Step 4 metrics: symbol level and expression level."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def symbol_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def confusion(y_true, y_pred, n_classes):
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def tokenize(latex):
    """Very small LaTeX tokenizer: commands (\\alpha), braces and single characters."""
    toks, i = [], 0
    while i < len(latex):
        c = latex[i]
        if c.isspace():
            i += 1
        elif c == "\\":
            j = i + 1
            while j < len(latex) and latex[j].isalpha():
                j += 1
            toks.append(latex[i:max(j, i + 2)])
            i = max(j, i + 2)
        else:
            toks.append(c)
            i += 1
    return toks


def edit_distance(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return int(d[-1])


def expression_metrics(true_exprs, pred_exprs, max_errors=(0, 1, 2, 3)):
    """Expression rate allowing up to k token errors, and symbol error rate (SER)."""
    dists, lens = [], []
    for t, p in zip(true_exprs, pred_exprs):
        tt, pp = tokenize(t), tokenize(p)
        dists.append(edit_distance(tt, pp))
        lens.append(max(len(tt), 1))
    dists = np.array(dists)
    res = {f"exp_rate_le{k}": float((dists <= k).mean()) for k in max_errors}
    res["ser"] = float(dists.sum() / np.sum(lens))
    return res


def predicted_expr_rate(p, n):
    """Independence prediction: all n symbols right with per-symbol accuracy p."""
    return p ** n
