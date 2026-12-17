from __future__ import annotations

import pandas as pd

from photontest.engine.run import _non_monotonic_dates_error


def _frame_from_pairs(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    idx = pd.MultiIndex.from_tuples(pairs, names=["date", "symbol"])
    return pd.DataFrame({"open": [1.0] * len(pairs)}, index=idx)


def test_non_monotonic_dates_error_allows_interleaved_monotonic_symbols() -> None:
    df = _frame_from_pairs(
        [
            ("2020-01-01", "AAA"),
            ("2020-01-01", "BBB"),
            ("2020-01-02", "AAA"),
            ("2020-01-02", "BBB"),
        ]
    )

    assert _non_monotonic_dates_error(df) is None


def test_non_monotonic_dates_error_reports_offenders_in_first_symbol_order() -> None:
    df = _frame_from_pairs(
        [
            ("2020-01-03", "BBB"),
            ("2020-01-03", "AAA"),
            ("2020-01-02", "BBB"),
            ("2020-01-02", "AAA"),
        ]
    )

    err = _non_monotonic_dates_error(df)

    assert err is not None
    assert "BBB, AAA" in str(err)


def test_non_monotonic_dates_error_treats_equal_dates_as_non_increasing() -> None:
    df = _frame_from_pairs(
        [
            ("2020-01-01", "AAA"),
            ("2020-01-01", "AAA"),
        ]
    )

    err = _non_monotonic_dates_error(df)

    assert err is not None
    assert "AAA" in str(err)
