# notebooks/

`full_pipeline.ipynb` runs the whole project top to bottom in one Colab session.
Reusable code lives in `src/mathrec/` and is imported here (`pip install -e .`
from the project folder makes `import mathrec` work).

The notebook has six parts, each with its own numbered sections:

0. Part 00, Colab setup: mount Drive, install the code, check the GPU, unpack the datasets.
1. Part 01, Explore CROHME: class counts, rare classes, symbols per expression, writer overlap.
2. Part 02, Preprocessing: rendered symbol samples, aspect ratios, train/val/test sizes.
3. Part 03, Train the CNN: training curves, accuracy, macro F1, confusion matrix, HOG + SVM baseline.
4. Part 04, Cross-dataset test: CROHME-trained model on MathWriting symbols; per-class drops.
5. Part 05, Expressions: reassembly, expression rate vs. length, flat vs. 2-D expressions.
