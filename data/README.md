# data/

Nothing in here is committed (see `.gitignore`). Both datasets are CC BY-NC-SA,
so keep them local.

| Folder | What goes here |
|---|---|
| `raw/` | Unpacked downloads: `raw/CROHME23/` (from `CROHME23.zip`) and `raw/mathwriting-2024/` |
| `interim/` | Rendered symbol PNGs plus `labels.csv`, written by the `mathrec.data` scripts |
| `processed/` | Final arrays/splits fed to the models (for example `.npz` files) |

## Downloads

- **CROHME 2023** (main dataset, 1.8 GB): https://zenodo.org/records/8428035 -> `CROHME23.zip`.
  Unzip so that `data/raw/CROHME23/INKML/train/CROHME2019/` exists.
- **MathWriting 2024** (external test set, 2.9 GB): https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz.
  Only `symbols/`, `symbols.jsonl` and `train/` are needed for the human symbol set.
  Unpack to `data/raw/mathwriting-2024/`.

## Splits (from the CROHME check)

- Train: `INKML/train/CROHME2019` (optionally `+ CROHME2023_train`)
- Val: `INKML/val/CROHME2016_test`
- Test: `INKML/test/CROHME2019_test` (writer-disjoint). Report `CROHME2023_test` separately:
  24 of its 112 writers are also in `CROHME2023_train`.
- External test: MathWriting human `symbols/`, restricted to classes shared with CROHME.
- Leave `train/Artificial_data` (synthetic) out at first.
