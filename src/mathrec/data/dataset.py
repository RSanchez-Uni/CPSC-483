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
except ImportError:  # torch is optional for the HOG + SVM baseline
    pass
