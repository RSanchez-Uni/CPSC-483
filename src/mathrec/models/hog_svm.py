"""Fallback model: HOG features + linear SVM (cheap to train on a CPU)."""
import numpy as np
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def hog_features(X, pixels_per_cell=(4, 4), cells_per_block=(2, 2), orientations=9):
    """X: (N, H, W) images in [0, 1] -> (N, F) HOG feature matrix."""
    return np.stack([
        hog(img, orientations=orientations, pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block, feature_vector=True)
        for img in X
    ])


def make_model(C=0.01):
    """Standardize + linear SVM. C=1.0 converges very slowly on ~1,800 HOG features
    (minutes on a few thousand symbols, hours on 30k); C around 0.01 trains in seconds.
    Tune C on the validation split. dual=False is faster when samples > features."""
    return make_pipeline(StandardScaler(),
                         LinearSVC(C=C, class_weight="balanced", dual=False, max_iter=5000))
