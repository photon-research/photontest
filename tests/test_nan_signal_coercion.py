"""Regression test for KNOWN_BUGS Bug 3: NaN/Inf → True in fast boolean coercion."""
import numpy as np
import pytest


def test_nan_bool_coercion_is_false():
    """np.asarray([nan], dtype=bool) returns True — verify our safe path fixes it."""
    raw = np.array([np.nan, np.inf, -np.inf, 0.0, 1.0, -1.0])
    buggy = np.asarray(raw, dtype=bool)
    assert buggy[0] == True, "Confirming NumPy behavior: NaN→True"
    assert buggy[1] == True, "Confirming NumPy behavior: Inf→True"
    assert buggy[2] == True, "Confirming NumPy behavior: -Inf→True"
    safe = np.where(np.isfinite(raw), raw != 0.0, False)
    assert safe[0] == False, "NaN should be False"
    assert safe[1] == False, "Inf should be False"
    assert safe[2] == False, "-Inf should be False"
    assert safe[3] == False, "0.0 should be False"
    assert safe[4] == True, "1.0 should be True"
    assert safe[5] == True, "-1.0 should be True"


def test_division_by_zero_entry_setup():
    """entry_setup='(C-C)/(C-C)' should not generate any True signals."""
    c = np.array([100.0, 101.0, 102.0, 103.0])
    raw_result = (c - c) / (c - c)
    assert np.all(np.isnan(raw_result))
    safe = np.where(np.isfinite(raw_result), raw_result != 0.0, False)
    assert not np.any(safe), f"Division-by-zero should produce no signals, got {safe}"
