import numpy as np
import pytest

from photontest.engine.compiler import _gather_scheduled_rows


def test_scheduled_gather_common_clock_and_per_symbol_missing_rows():
    values = np.array([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]])
    common = np.array([-1, 0, 1], dtype=np.int32)
    np.testing.assert_array_equal(
        _gather_scheduled_rows(values, common, fill_value=np.nan),
        np.array([[np.nan, np.nan], [10.0, 11.0], [20.0, 21.0]]),
    )
    per_symbol = np.array([[-1, 1], [0, -1], [2, 0]], dtype=np.int32)
    np.testing.assert_array_equal(
        _gather_scheduled_rows(values, per_symbol, fill_value=-np.inf),
        np.array([[-np.inf, 21.0], [10.0, -np.inf], [30.0, 11.0]]),
    )


def test_scheduled_gather_preserves_boolean_dtype_and_strided_input():
    values = np.asfortranarray(
        [[True, False], [False, True], [True, True]]
    )
    source_rows = np.array([[2, -1], [-1, 0], [1, 1]], dtype=np.int32)
    actual = _gather_scheduled_rows(values, source_rows, fill_value=False)
    assert actual.dtype == np.bool_
    np.testing.assert_array_equal(
        actual,
        np.array([[True, False], [False, False], [False, True]]),
    )


def test_scheduled_gather_rejects_bad_per_symbol_maps():
    values = np.ones((2, 2))
    with pytest.raises(ValueError, match="scheduled source rows"):
        _gather_scheduled_rows(values, np.zeros((2, 1), dtype=np.int32), fill_value=0)
    with pytest.raises(IndexError):
        _gather_scheduled_rows(values, np.array([[0, 2], [-1, 1]], dtype=np.int32), fill_value=0)
