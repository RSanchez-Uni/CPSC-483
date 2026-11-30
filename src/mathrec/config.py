"""Project paths and shared settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW, INTERIM, PROCESSED = DATA / "raw", DATA / "interim", DATA / "processed"
OUTPUTS = ROOT / "outputs"

CROHME_DIR = RAW / "CROHME23"
MATHWRITING_DIR = RAW / "mathwriting-2024"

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
