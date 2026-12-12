# Reading Handwritten Math

CPSC 483 (Fall 2026) project: symbol-level recognition of online handwritten
mathematical expressions, tested across datasets.

The pipeline recognizes one handwritten symbol at a time, then rebuilds the
expression, so accuracy loss can be traced to a specific step:

1. **Cut**: group each expression's strokes into symbols with the dataset's ground-truth
   stroke groups and render each to a 32x32 image (`mathrec.data.crohme`, `mathrec.data.mathwriting`).
2. **Recognize**: classify each symbol image (~101 classes) with a CNN (`mathrec.models.cnn`);
   HOG + linear SVM is the baseline (`mathrec.models.hog_svm`).
3. **Reassemble**: order symbols left to right, with simple superscript/fraction rules (`mathrec.reassemble`).
4. **Score**: symbol accuracy, macro F1, confusion matrix; expression rate (<=0/1/2/3 errors) and
   symbol error rate (`mathrec.evaluate`).

## Datasets

| Dataset | Role | License |
|---|---|---|
| [CROHME 2023](https://zenodo.org/records/8428035) | Train / val / test (~119k labeled human symbols, 101 classes) | CC BY-NC-SA 3.0 |
| [MathWriting 2024](https://github.com/google-research/google-research/tree/master/mathwriting) | External test: 6,423 human symbols, restricted to shared classes | CC BY-NC-SA 4.0 |

Datasets are not committed. See [`data/README.md`](data/README.md) for download
locations, folder layout and the chosen splits.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .                # makes `import mathrec` work in notebooks and scripts
pytest                          # quick sanity tests
```

For GPU training, install the CUDA build of PyTorch from https://pytorch.org first.

## Usage

```bash
# 1. Cut CROHME into symbol images -> data/interim/crohme/{train,val,test,test2023}/ + labels.csv
python -m mathrec.data.crohme --limit 50     # quick test on 50 files per folder
python -m mathrec.data.crohme                # full run

# 2. Cut MathWriting human symbols -> data/interim/mathwriting/human/ + labels.csv
python -m mathrec.data.mathwriting
```

Then train and evaluate with `notebooks/full_pipeline.ipynb`.

### Google Colab

The final runs use free Colab. Upload this code folder (unzipped) to
`MyDrive/CPSC483/code/` and the dataset archives to `MyDrive/CPSC483/datasets/`
(see `data/README.md`), then open `notebooks/full_pipeline.ipynb` in Colab and
run all cells. Its part 00 mounts Drive, copies the code folder to the Colab
machine and installs `mathrec` from it, checks for a GPU, unpacks the datasets
to local disk and points `mathrec.config` at them; parts 01 to 05 then run the
experiments.

Data folders can be moved anywhere with environment variables (`MATHREC_DATA`,
`MATHREC_PROCESSED`, `MATHREC_OUTPUTS`, `MATHREC_CROHME`, `MATHREC_MATHWRITING`);
see `src/mathrec/config.py`.

## Layout

```
data/            raw/ interim/ processed/ (git-ignored)
notebooks/       exploration, training and figures for the report
outputs/         saved models, metrics, plots (git-ignored)
scripts/         strokes_to_symbols.py: the earlier MathWriting exploration script that
                 src/mathrec/data/mathwriting.py was ported from
src/mathrec/
  config.py      paths (overridable by env vars), splits, image size, seed
  colab.py       Colab helpers: GPU check, seeding, unpack datasets from Drive
  data/          InkML reading, rendering, label normalization, dataset cutting, loaders
  models/        cnn.py (main model), hog_svm.py (baseline)
  reassemble.py  symbols + boxes -> LaTeX
  figures.py     report figures (outputs/figures, PNG + PDF) and result tables (outputs/tables)
  evaluate.py    symbol- and expression-level metrics
tests/           pytest sanity checks
```

## Notes

- CROHME 2023 test shares 24 of 112 writers with CROHME 2023 train, so `CROHME2019_test`
  is the clean test set; report `CROHME2023_test` separately.
- Normalize labels before training (`mathrec.data.labels`); CROHME 2016 spells some symbols differently.
- MathWriting synthetic inks reuse the human glyphs. Don't train on them while testing on MathWriting human symbols.
- Rendering scales every symbol to fill the box, so `.`, `,`, `\cdot` and `-` can look alike;
  the cut scripts also save each symbol's relative width, height and aspect ratio for that reason.

## Citations

- Xie et al., "ICDAR 2023 CROHME: Competition on Recognition of Handwritten Mathematical Expressions", ICDAR 2023.
- Gervais, Fadeeva, Maksai, "MathWriting: A Dataset For Handwritten Mathematical Expression Recognition", 2024. arXiv:2404.10690.
