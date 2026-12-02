# notebooks/

Exploration and figures for the report. Keep reusable code in `src/mathrec/` and
import it here (`pip install -e .` from the repo root makes `import mathrec` work).

Run `00_colab_setup.ipynb` first on Colab. Every notebook also starts with a short setup cell, so each works on its own.

Notebooks:

0. `00_colab_setup.ipynb`: mount Drive, install the repo, check the GPU, unpack the datasets.
1. `01_explore_crohme.ipynb`: class counts, rare classes, symbols per expression, writer overlap.
2. `02_preprocessing.ipynb`: rendered symbol samples, aspect ratios, train/val/test sizes.
3. `03_train_cnn.ipynb`: training curves, accuracy, macro F1, confusion matrix.
4. `04_cross_dataset.ipynb`: CROHME-trained model on MathWriting symbols; per-class drops.
5. `05_expressions.ipynb`: reassembly, expression rate vs. length, flat vs. 2-D expressions.

All six in one: `full_pipeline.ipynb` runs parts 00 to 05 top to bottom in a single Colab session (one setup cell, one imports cell, full-data defaults).
