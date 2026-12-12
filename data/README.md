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

## On Google Colab

Upload the archives to Drive as they are (don't unzip them there):

```
MyDrive/CPSC483/
  code/           <- this project's code folder (src/, pyproject.toml, ...)
  datasets/CROHME23.zip
  datasets/mathwriting-2024.tgz
  processed/      <- written by part 02 of full_pipeline.ipynb, kept between sessions
  outputs/        <- models, metrics and figures, kept between sessions
```

Part 00 of `full_pipeline.ipynb` copies the archives to the Colab machine's local disk
(`/content/data/raw`) and unpacks them each session, because reading many small
files from Drive is very slow.
