"""Load rendered symbol images (from labels.csv) as arrays or a PyTorch Dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def load_labels(folder):
    folder = Path(folder)
    df = pd.read_csv(folder / "labels.csv")
    df["path"] = df["path"].map(lambda p: str(folder / p))
    return df


def load_arrays(df, classes):
    """Images as float32 (N, H, W) in [0, 1] and integer targets for `classes`."""
    idx = {c: i for i, c in enumerate(classes)}
    df = df[df["label"].isin(idx)]
    X = np.stack([np.asarray(Image.open(p), dtype=np.float32) / 255.0 for p in df["path"]])
    y = df["label"].map(idx).to_numpy()
    return X, y


def to_npz(df, path, meta=("split", "ink_id", "writer", "expr", "x0", "y0", "x1", "y1", "w", "h", "aspect")):
    """Pack the images of `df` (uint8, N x H x W), their labels and any metadata
    columns into one compressed .npz. Much faster to copy to/from Drive than PNGs."""
    X = np.stack([np.asarray(Image.open(p), dtype=np.uint8) for p in df["path"]])
    extra = {}
    for c in meta:
        if c in df.columns:
            v = df[c].to_numpy()
            # text columns must be plain unicode arrays so the .npz loads without pickle
            extra[c] = v if np.issubdtype(v.dtype, np.number) else np.asarray(df[c].fillna("").astype(str).tolist(), dtype=str)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, label=np.asarray(df["label"].astype(str).tolist(), dtype=str), **extra)


def load_npz(path):
    """Return (X uint8 array, DataFrame with label + metadata columns)."""
    d = np.load(path, allow_pickle=False)
    X = d["X"]
    df = pd.DataFrame({k: d[k] for k in d.files if k != "X"})
    return X, df


def encode(labels, classes):
    """Labels -> integer targets; labels not in `classes` become -1."""
    idx = {c: i for i, c in enumerate(classes)}
    return np.array([idx.get(l, -1) for l in labels])


try:
    import torch
    from torch.utils.data import Dataset

    class SymbolDataset(Dataset):
        def __init__(self, df, classes, transform=None):
            self.paths = df["path"].tolist()
            idx = {c: i for i, c in enumerate(classes)}
            self.targets = df["label"].map(idx).tolist()
            self.transform = transform

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            img = Image.open(self.paths[i])
            x = self.transform(img) if self.transform else \
                torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)[None]
            return x, self.targets[i]

    class ArrayDataset(Dataset):
        """PyTorch dataset over a uint8 (N, H, W) array and integer targets."""

        def __init__(self, X, y, transform=None):
            self.X, self.y, self.transform = X, np.asarray(y), transform

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            x = torch.from_numpy(self.X[i].astype(np.float32) / 255.0)[None]
            if self.transform:
                x = self.transform(x)
            return x, int(self.y[i])
except ImportError:  # torch is optional for the HOG + SVM baseline
    pass
