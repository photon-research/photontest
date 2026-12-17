"""P3-D5 (core): purged + embargoed K-fold CV splits."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.research.cross_validation import purged_kfold_indices


def test_test_folds_partition_all_indices():
    n, k = 100, 5
    splits = purged_kfold_indices(n, k)
    assert len(splits) == k
    all_test = np.concatenate([te for _, te in splits])
    assert sorted(all_test.tolist()) == list(range(n))  # each index tested exactly once


def test_train_never_overlaps_test():
    for _, (train, test) in enumerate(purged_kfold_indices(120, 6, embargo_frac=0.05, purge=3)):
        assert set(train.tolist()).isdisjoint(set(test.tolist()))


def test_embargo_gap_after_test_excluded_from_train():
    n, k = 100, 5
    embargo_frac = 0.05  # => 5 embargoed samples after each test block
    splits = purged_kfold_indices(n, k, embargo_frac=embargo_frac)
    embargo = round(embargo_frac * n)
    for train, test in splits:
        t1 = int(test[-1]) + 1
        gap = set(range(t1, min(n, t1 + embargo)))
        assert gap.isdisjoint(set(train.tolist()))  # embargo zone removed from train


def test_purge_zone_before_test_excluded_from_train():
    n, k, purge = 100, 5, 4
    for train, test in purged_kfold_indices(n, k, purge=purge):
        t0 = int(test[0])
        zone = set(range(max(0, t0 - purge), t0))
        assert zone.isdisjoint(set(train.tolist()))


def test_no_embargo_no_purge_is_standard_kfold():
    n, k = 60, 6
    for train, test in purged_kfold_indices(n, k, embargo_frac=0.0, purge=0):
        # train is exactly the complement of test
        assert sorted(np.concatenate([train, test]).tolist()) == list(range(n))


def test_validation_errors():
    with pytest.raises(ValueError):
        purged_kfold_indices(10, 1)        # k < 2
    with pytest.raises(ValueError):
        purged_kfold_indices(3, 5)         # k > n
    with pytest.raises(ValueError):
        purged_kfold_indices(0, 2)         # n <= 0
