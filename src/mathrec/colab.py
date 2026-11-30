"""Helpers for running on Google Colab (also safe to import locally)."""
import os
import random
import shutil
import tarfile
import zipfile
from pathlib import Path

import numpy as np


def in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def device():
    """'cuda' if a GPU is available, else 'cpu'. Prints which one."""
    try:
        import torch
    except ImportError:
        print("torch not installed: CPU only")
        return "cpu"
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        return "cuda"
    print("No GPU. In Colab: Runtime > Change runtime type > T4 GPU")
    return "cpu"


def seed_everything(seed=483):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def unpack(archive, dest, marker=None, keep=None):
    """Copy a .zip/.tgz from Drive to local disk and extract it into `dest`.

    Reading thousands of small files straight from Drive is very slow, so
    keep the archive in Drive and unpack a local copy each session.
    Skips the work if `dest/marker` already exists. `keep(name) -> bool`
    extracts only matching members (tar archives only)."""
    archive, dest = Path(archive), Path(dest)
    if marker and (dest / marker).exists():
        print(f"already unpacked: {dest / marker}")
        return dest
    if not archive.exists():
        raise FileNotFoundError(f"{archive} not found. Upload it to Drive first (see data/README.md).")
    dest.mkdir(parents=True, exist_ok=True)
    local = Path("/tmp") / archive.name if in_colab() else archive
    if local != archive:
        print(f"copying {archive.name} to local disk ...")
        shutil.copy(archive, local)
    print(f"extracting into {dest} ...")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(local) as z:
            z.extractall(dest)
    else:
        with tarfile.open(local) as t:
            members = [m for m in t.getmembers() if keep is None or keep(m.name)]
            try:
                t.extractall(dest, members=members, filter="data")
            except TypeError:  # Python < 3.11.4 has no `filter`
                t.extractall(dest, members=members)
    if local != archive:
        os.remove(local)
    return dest


def _find(root, name, depth=3):
    """First folder under `root` (up to `depth` levels) that contains `name`."""
    root = Path(root)
    for d in [root] + [p for i in range(1, depth + 1) for p in root.glob("/".join(["*"] * i))]:
        if d.is_dir() and (d / name).exists():
            return d
    return None


def setup_data(drive_dir, need=("crohme", "mathwriting"), local_data="/content/data"):
    """Colab: point mathrec at Drive and unpack the datasets this notebook needs.

    Sets the MATHREC_* environment variables, so call it *before*
    `from mathrec import config` (or reload config afterwards).

    drive_dir/
      datasets/CROHME23.zip, datasets/mathwriting-2024.tgz   (uploaded once)
      processed/  outputs/                                   (kept between sessions)
    """
    drive_dir = Path(drive_dir)
    raw = Path(local_data) / "raw"
    os.environ["MATHREC_DATA"] = str(local_data)
    os.environ["MATHREC_PROCESSED"] = str(drive_dir / "processed")
    os.environ["MATHREC_OUTPUTS"] = str(drive_dir / "outputs")
    for d in [raw, drive_dir / "processed", drive_dir / "outputs"]:
        d.mkdir(parents=True, exist_ok=True)

    if "crohme" in need:
        dest = raw / "CROHME23"
        if _find(dest, "INKML") is None:
            unpack(drive_dir / "datasets" / "CROHME23.zip", dest)
        found = _find(dest, "INKML")
        if found is None:
            raise FileNotFoundError(f"No INKML/ folder found under {dest}")
        os.environ["MATHREC_CROHME"] = str(found)

    if "mathwriting" in need:
        dest = raw / "mathwriting-2024"
        if _find(dest, "symbols.jsonl") is None:
            # Only the human symbol set is needed: symbols.jsonl + the train/ inks it points to.
            unpack(drive_dir / "datasets" / "mathwriting-2024.tgz", dest,
                   keep=lambda n: "symbols" in n or "/train/" in n or n.endswith("/train"))
        found = _find(dest, "symbols.jsonl")
        if found is None:
            raise FileNotFoundError(f"No symbols.jsonl found under {dest}")
        os.environ["MATHREC_MATHWRITING"] = str(found)
