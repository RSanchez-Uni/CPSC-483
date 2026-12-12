"""Report-quality figures. Every function returns the matplotlib Figure and,
if `save=True`, writes it to OUTPUTS/figures/<name>.png (300 dpi) and .pdf.

Figure numbers match the final report (parts are those of notebooks/full_pipeline.ipynb):
  fig1  sample rendered symbols, CROHME vs MathWriting      (part 02)
  fig2  CNN training curves                                  (part 03)
  fig3  confusion matrix, 15 most-confused classes          (part 03)
  fig4  per-class F1, 15 largest drops, in- vs cross-dataset (part 04)
  fig5  expression accuracy vs length against p^n           (part 05)
  figA1 class frequencies in CROHME train (appendix)        (part 01)
  figA2 MathWriting failure sheet (appendix)                 (part 04)
  figA3 full confusion matrix, all classes (appendix)        (part 03)
  figA4 per-class F1, all shared classes (appendix)          (part 04)
"""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, NullFormatter, ScalarFormatter

# Fixed categorical order (colorblind-checked): series identity never depends on rank.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# Stamp every figure with this text, e.g. "FAKE DATA: layout preview only" (env var or set directly)
WATERMARK = os.environ.get("MATHREC_FIG_WATERMARK")


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 6,
    })


style()


def _out_dir():
    from mathrec import config
    d = Path(config.OUTPUTS) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(fig, name, out_dir=None):
    if WATERMARK:
        fig.text(0.5, 0.5, WATERMARK, ha="center", va="center", rotation=25,
                 fontsize=22, color="#d62728", alpha=0.35, weight="bold", zorder=100)
    d = Path(out_dir) if out_dir else _out_dir()
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}")
    return d / f"{name}.png"


def _finish(fig, name, save_it, out_dir):
    if save_it:
        print("saved", save(fig, name, out_dir))
    return fig


# ---------------------------------------------------------------- Figure 1
def symbol_samples(sets, n_cols=12, n_rows=3, seed=483, save_it=True, out_dir=None):
    """sets: {"CROHME train": (X, labels), "MathWriting": (X, labels)}; X uint8 (N, H, W).
    Draws dark ink on white (reads better in print than the stored white-on-black)."""
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(n_cols * 0.62, len(sets) * (n_rows * 0.82 + 0.4)))
    sub = fig.subfigures(len(sets), 1)
    for sf, (title, (X, labels)) in zip(np.atleast_1d(sub), sets.items()):
        sf.suptitle(title, x=0.01, ha="left", fontsize=11, weight="bold")
        axes = sf.subplots(n_rows, n_cols, gridspec_kw=dict(left=0.01, right=0.99, top=0.84, bottom=0.02,
                                                            wspace=0.15, hspace=0.35))
        idx = rng.choice(len(X), size=min(len(X), n_rows * n_cols), replace=False)
        for ax, i in zip(axes.flat, list(idx) + [None] * (axes.size - len(idx))):
            ax.axis("off")
            if i is None:
                continue
            ax.imshow(255 - X[i], cmap="gray", vmin=0, vmax=255)
            ax.set_title(str(labels[i]), fontsize=8, pad=2, color=INK2)
    return _finish(fig, "fig1_symbol_samples", save_it, out_dir)


# ---------------------------------------------------------------- Figure 2
def training_curves(history, best_epoch=None, save_it=True, out_dir=None):
    """history: DataFrame indexed by epoch with train_acc, val_accuracy, val_macro_f1."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    series = [("train_acc", "Training accuracy", BLUE),
              ("val_accuracy", "Validation accuracy", ORANGE),
              ("val_macro_f1", "Validation macro F1", AQUA)]
    for col, label, color in series:
        ax.plot(history.index, history[col], color=color, label=label, marker="o", markersize=3)
    if best_epoch is None:
        best_epoch = int(history["val_macro_f1"].idxmax())
    ax.set_ylim(0, 1.0)
    ax.axvline(best_epoch, color=INK2, linestyle=":", linewidth=1)
    ax.annotate(f"best epoch ({best_epoch})", (best_epoch, 0.02), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=INK2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
    ax.set_title("CNN training curves", loc="left", pad=22)
    return _finish(fig, "fig2_cnn_training_curves", save_it, out_dir)


# ---------------------------------------------------------- Figures 3 and A3
def confusion_matrix(cm, classes, title="CNN confusion matrix, CROHME2019_test (row-normalized)",
                     name="figA3_confusion_matrix", save_it=True, out_dir=None):
    cm = np.asarray(cm, dtype=float)
    norm = cm / cm.sum(1, keepdims=True).clip(1)
    k = len(classes)
    size = min(max(4.5, 0.11 * k + 2), 13)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.grid(False)
    fs = 9 if k <= 25 else max(4, 9 - k // 25)
    ax.set_xticks(range(k), classes, rotation=90, fontsize=fs)
    ax.set_yticks(range(k), classes, fontsize=fs)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(title, loc="left")
    if k <= 25:  # small matrices: print the share in each nonzero cell
        for i in range(k):
            for j in range(k):
                if norm[i, j] >= 0.01:
                    ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.6 else INK)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Share of true class")
    return _finish(fig, name, save_it, out_dir)


def confusion_top(cm, classes, n=15, save_it=True, out_dir=None):
    """Confusion matrix restricted to the n classes involved in the most errors (slide-sized)."""
    cm = np.asarray(cm)
    off = cm.copy(); np.fill_diagonal(off, 0)
    errors = off.sum(0) + off.sum(1)
    keep = np.sort(np.argsort(errors)[::-1][:n])
    return confusion_matrix(cm[np.ix_(keep, keep)], [classes[i] for i in keep],
                            title=f"Most-confused {len(keep)} classes, CROHME2019_test (row-normalized)",
                            name="fig3_confusion_top", save_it=save_it, out_dir=out_dir)


# ---------------------------------------------------------- Figures 4 and A4
def per_class_f1(per_class, a="CROHME2019_test", b="MathWriting", top=None,
                 name="figA4_per_class_f1", save_it=True, out_dir=None):
    """per_class: DataFrame indexed by class with columns a, b (F1) and optionally mw_support.
    Sorted by drop (a - b), largest drop at the top. top=N keeps only the N largest drops."""
    df = per_class.copy()
    df["drop"] = df[a] - df[b]
    df = df.sort_values("drop", ascending=False)
    if top:
        df = df.head(top)
    df = df.iloc[::-1]  # largest drop at the top of a barh chart
    h = max(2.5, 0.2 * len(df) + 1)
    fig, ax = plt.subplots(figsize=(6.5, h))
    y = np.arange(len(df))
    ax.barh(y + 0.2, df[a], height=0.38, color=BLUE, label=f"{a} (in-dataset)")
    ax.barh(y - 0.2, df[b], height=0.38, color=ORANGE, label=f"{b} (cross-dataset)")
    labels = df.index.astype(str)
    if "mw_support" in df:
        labels = [f"{c}  (n={int(s)})" for c, s in zip(labels, df["mw_support"])]
    ax.set_yticks(y, labels, fontsize=8 if len(df) <= 40 else 6)
    ax.set_xlim(0, 1); ax.set_xlabel("F1 score")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    ttl = f"Classes with the largest F1 drop (top {len(df)})" if top else "Per-class F1, sorted by drop"
    ax.set_title(ttl, loc="left", pad=24)
    return _finish(fig, name, save_it, out_dir)


def per_class_f1_top(per_class, n=15, save_it=True, out_dir=None, **kw):
    return per_class_f1(per_class, top=n, name="fig4_per_class_f1_top", save_it=save_it, out_dir=out_dir, **kw)


# ---------------------------------------------------------------- Figure 5
def expr_vs_length(by_n, p, save_it=True, out_dir=None):
    """by_n: DataFrame indexed by symbols-per-expression with columns mean (observed share) and size."""
    n = np.asarray(by_n.index)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(n, by_n["mean"], "o-", color=BLUE, label="Observed: every symbol right")
    nn = np.linspace(n.min(), n.max(), 200)
    ax.plot(nn, p ** nn, "--", color=ORANGE, label=f"Predicted $p^n$ ($p$ = {p:.3f})")
    for x, yv, s in zip(n, by_n["mean"], by_n["size"]):
        ax.annotate(f"{int(s)}", (x, yv), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=7, color=INK2)
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Symbols in expression"); ax.set_ylabel("Share of expressions")
    ax.legend(loc="upper right")
    ax.set_title("Expression accuracy vs length (small numbers = expressions at that length)", loc="left", fontsize=10)
    return _finish(fig, "fig5_expr_vs_length", save_it, out_dir)


# ---------------------------------------------------------------- Appendix
def class_counts(counts, save_it=True, out_dir=None):
    """counts: Series label -> count (training split), any order."""
    counts = counts.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(max(6.5, 0.1 * len(counts) + 1), 3.4))
    ax.bar(range(len(counts)), counts.values, color=BLUE, width=0.8)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ScalarFormatter())   # 10, 100, 1000 rather than 10^1 ...
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(len(counts)), counts.index.astype(str), rotation=90,
                  fontsize=6 if len(counts) > 40 else 8)
    ax.set_xlim(-0.6, len(counts) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Training symbols (log scale)")
    ax.set_title("CROHME training symbols per class", loc="left")
    return _finish(fig, "figA1_class_counts", save_it, out_dir)


def failure_sheet(X, y_true, y_pred, classes, n=36, n_cols=12, seed=483, save_it=True, out_dir=None):
    """Random misclassified symbols, titled 'true → predicted'."""
    wrong = np.flatnonzero(np.asarray(y_true) != np.asarray(y_pred))
    rng = np.random.default_rng(seed)
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False) if len(wrong) else []
    rows = max(1, int(np.ceil(len(pick) / n_cols)))
    fig, axes = plt.subplots(rows, n_cols, figsize=(n_cols * 0.62, rows * 0.82 + 0.5), squeeze=False,
                             gridspec_kw=dict(left=0.01, right=0.99, top=1 - 0.45 / (rows * 0.82 + 0.5),
                                              bottom=0.02, wspace=0.15, hspace=0.35))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, pick):
        ax.imshow(255 - X[i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{classes[y_true[i]]}→{classes[y_pred[i]]}", fontsize=7, pad=2, color=INK2)
    fig.suptitle("MathWriting symbols the CNN got wrong (true → predicted)", x=0.01, ha="left", fontsize=11)
    return _finish(fig, "figA2_failure_sheet", save_it, out_dir)


# ---------------------------------------------------------------- Tables
def save_table(df, name, out_dir=None, **kw):
    """Write a results table to OUTPUTS/tables/<name>.csv (numbers for the report's tables)."""
    from mathrec import config
    d = Path(out_dir) if out_dir else Path(config.OUTPUTS) / "tables"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", **kw)
    print("saved", d / f"{name}.csv")
    return df
