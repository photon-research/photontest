"""P3-D5 (core): purged & embargoed K-fold cross-validation (Lopez de Prado, AFML ch.7).

Leakage-free time-series CV: contiguous test folds, with the training set PURGED of samples
adjacent-before each test block and EMBARGOED for a gap after it, so serial correlation can't leak
information from test into train. Pure index math — recon-neutral, no engine calls, no dependency
beyond numpy. The optimizer (D1) can use these splits as an evaluation mode (a follow-on wires the
"score = mean OOS-fold objective" eval into optimize()).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def purged_kfold_indices(n_samples: int, n_splits: int = 5, *, embargo_frac: float = 0.0,
                         purge: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return [(train_idx, test_idx), ...] for purged+embargoed K-fold over n_samples ordered
    observations.

    - test folds are contiguous and PARTITION [0, n_samples) (each index tested exactly once);
    - the training set excludes the test block, the `purge` samples immediately BEFORE it, and the
      `embargo = round(embargo_frac * n_samples)` samples immediately AFTER it;
    - embargo_frac=0 and purge=0 reduces to standard contiguous K-fold (train = all non-test).
    """
    n = int(n_samples)
    k = int(n_splits)
    if n <= 0 or k < 2 or k > n:
        raise ValueError(f"need n_samples>0 and 2<=n_splits<=n_samples (got n={n}, k={k})")
    embargo = int(round(max(0.0, float(embargo_frac)) * n))
    purge = max(0, int(purge))
    indices = np.arange(n)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in np.array_split(indices, k):
        t0, t1 = int(fold[0]), int(fold[-1]) + 1  # test block [t0, t1)
        test_idx = indices[t0:t1]
        train_mask = np.ones(n, dtype=bool)
        train_mask[t0:t1] = False                      # drop the test block
        if purge > 0:
            train_mask[max(0, t0 - purge):t0] = False  # purge just-before
        if embargo > 0:
            train_mask[t1:min(n, t1 + embargo)] = False  # embargo just-after
        splits.append((indices[train_mask], test_idx))
    return splits
