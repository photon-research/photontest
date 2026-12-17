"""A scikit-learn style model outside ``sklearn`` for ``tests/test_learn_sk.py``: it forecasts the weighted mean of
the training labels plus ``shift``. Learn imports it only when ``PHOTONTEST_TRUSTED_COLUMN_MODULES`` lists this
module."""
from __future__ import annotations

import numpy as np


class MeanModel:
    def __init__(self, shift=0.0, random_state=None):
        self.shift = shift
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        self.mean_ = float(np.average(y, weights=sample_weight))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_ + self.shift)
