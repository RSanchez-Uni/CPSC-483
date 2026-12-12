"""Project paths and shared settings.

Paths default to folders inside the project folder. On Colab (or anywhere else) override
them with environment variables *before* importing mathrec, e.g.

    os.environ["MATHREC_DATA"] = "/content/data"            # fast local disk
    os.environ["MATHREC_PROCESSED"] = "/content/drive/MyDrive/CPSC483/processed"
    os.environ["MATHREC_OUTPUTS"] = "/content/drive/MyDrive/CPSC483/outputs"

Part 00 of `notebooks/full_pipeline.ipynb` sets these for you.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(var, default):
    return Path(os.environ.get(var, default)).expanduser()


DATA = _path("MATHREC_DATA", ROOT / "data")
RAW = _path("MATHREC_RAW", DATA / "raw")
INTERIM = _path("MATHREC_INTERIM", DATA / "interim")
PROCESSED = _path("MATHREC_PROCESSED", DATA / "processed")
OUTPUTS = _path("MATHREC_OUTPUTS", ROOT / "outputs")

CROHME_DIR = _path("MATHREC_CROHME", RAW / "CROHME23")
MATHWRITING_DIR = _path("MATHREC_MATHWRITING", RAW / "mathwriting-2024")

# CROHME folders under INKML/ (see data/README.md for why these splits)
CROHME_SPLITS = {
    "train": ["train/CROHME2019"],
    "val": ["val/CROHME2016_test"],
    "test": ["test/CROHME2019_test"],
    "test2023": ["test/CROHME2023_test"],  # some writers overlap with CROHME2023_train
}

IMG_SIZE = 32  # or 45
IMG_PAD = 2
SEED = 483


def summary():
    """Print where mathrec will read and write, and whether each folder exists."""
    for name in ["DATA", "RAW", "INTERIM", "PROCESSED", "OUTPUTS", "CROHME_DIR", "MATHWRITING_DIR"]:
        p = globals()[name]
        print(f"{name:16s} {'ok     ' if p.exists() else 'MISSING'} {p}")
