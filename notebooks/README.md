# notebooks/

Exploration and figures for the report. Keep reusable code in `src/mathrec/` and
import it here (`pip install -e .` from the repo root makes `import mathrec` work).

Suggested notebooks:

1. `01_explore_crohme.ipynb`: class counts, rare classes, symbols per expression, writer overlap.
2. `02_preprocessing.ipynb`: rendered symbol samples, aspect ratios, train/val/test sizes.
3. `03_train_cnn.ipynb`: training curves, accuracy, macro F1, confusion matrix.
4. `04_cross_dataset.ipynb`: CROHME-trained model on MathWriting symbols; per-class drops.
5. `05_expressions.ipynb`: reassembly, expression rate vs. length, flat vs. 2-D expressions.
