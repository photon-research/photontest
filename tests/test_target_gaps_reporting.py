"""What a user sees when data is bad or the Rust core cannot run a script: the bad rows by name, a stale Rust core
named as the likely cause, and the fallback said the moment it happens."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_validation import validate_ohlcv_frame
from photontest.engine.rust import dispatch


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "Date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"] * 3),
        "Symbol": ["AAA"] * 3 + ["BBB"] * 3 + ["CCC"] * 3,
        "O": [1.0] * 9, "H": [2.0] * 9, "L": [0.5] * 9, "C": [1.0] * 9, "V": [100.0] * 9})


@pytest.mark.parametrize("layout", ["columns", "index"])
def test_the_bad_data_error_counts_and_names_the_bad_rows(layout) -> None:
    frame = _frame()
    frame.loc[[1, 4, 5], "H"] = 0.9  # high below the open: three bad rows
    if layout == "index":
        frame = frame.set_index(["Symbol", "Date"])
    with pytest.raises(ValueError) as error:
        validate_ohlcv_frame(frame)
    assert str(error.value) == ("data violates OHLC invariants: 3 rows, first: AAA 2020-01-03, BBB 2020-01-03, "
                                "BBB 2020-01-06")


def test_only_the_first_five_bad_rows_are_named_and_the_first_error_class_wins() -> None:
    frame = _frame()
    frame["H"] = 0.9
    frame.loc[8, "C"] = -1.0
    with pytest.raises(ValueError) as error:
        validate_ohlcv_frame(frame)
    assert str(error.value) == "data must contain positive prices: 1 row, first: CCC 2020-01-06"
    frame.loc[8, "C"] = 1.0
    with pytest.raises(ValueError) as error:
        validate_ohlcv_frame(frame)
    message = str(error.value)
    assert message.startswith("data violates OHLC invariants: 9 rows, first: AAA 2020-01-02, ")
    assert message.count(",") == 5  # the count's sentence, then five names


def test_warn_mode_warns_with_the_same_names() -> None:
    frame = _frame()
    frame.loc[2, "V"] = np.nan
    with pytest.warns(UserWarning, match="non-finite volume values: 1 row, first: AAA 2020-01-06"):
        assert not validate_ohlcv_frame(frame, mode="warn")


def test_a_refusal_from_a_core_built_from_other_sources_says_so(monkeypatch) -> None:
    from photontest import doctor

    def refuse(*_args):
        raise dispatch.RustUnsupported("a shape this core cannot run")

    monkeypatch.setattr(dispatch, "_run_rust", refuse)
    monkeypatch.setattr(dispatch, "_stale_note", None)
    monkeypatch.setattr(doctor, "source_root", lambda: doctor.Path(__file__).resolve().parents[1])
    monkeypatch.setattr(doctor, "rust_source_digest", lambda _root: "not-the-installed-one")
    pytest.importorskip("photon_rust_core")
    with pytest.raises(dispatch.RustFallbackRefused) as error:
        dispatch.run([], None, 1.0, {"core": "rust_only"}, lambda *a: None)
    assert str(error.value).endswith("a shape this core cannot run (the installed Rust core was built from different "
                                     "sources than rust_core/: run pip install ./rust_core and try again)")
    monkeypatch.setattr(dispatch, "_stale_note", None)
    monkeypatch.setattr(doctor, "source_root", lambda: None)  # an installed wheel: nothing to compare
    with pytest.raises(dispatch.RustFallbackRefused) as error:
        dispatch.run([], None, 1.0, {"core": "rust_only"}, lambda *a: None)
    assert str(error.value).endswith("a shape this core cannot run")
