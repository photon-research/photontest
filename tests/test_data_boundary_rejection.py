"""WS1.5 / Invariant I6: engine-boundary OHLC validation honors data_validation_mode.

P1.4: native/live default is 'strict' (options.py DEFAULT_PHOTON_CACHE_VALIDATION_MODE),
fail-closed. Contract locked here: default strict -> raises on invalid OHLC; explicit
warn -> surfaces+counts (no raise); off -> skips. Plus duplicate (date,symbol),
non-monotonic dates, non-warmup NaN.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest


def _strat():
    return AdvancedStrategy(name="b", side="long", entry_setup="C > C[1]",
                            exit_rule="bars_held >= 2", max_positions=1,
                            qty_type="percent", quantity=1.0)


def _bad_df(mutate) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=8, freq="D")
    rows = [(dt, "AAA", c - 0.1, c + 0.4, c - 0.4, c, 1000.0)
            for dt, c in ((d_, 10.0 + i) for i, d_ in enumerate(dates))]
    df = (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
          .set_index(["date", "symbol"]).sort_index())
    return mutate(df)


def _h_below_l(df):
    df.iloc[3, df.columns.get_loc("H")] = df.iloc[3, df.columns.get_loc("L")] - 5.0
    return df


def _close_above_high(df):
    df.iloc[4, df.columns.get_loc("C")] = df.iloc[4, df.columns.get_loc("H")] + 10.0
    return df


# --- Default = STRICT: raises on invalid OHLC (P1.4, fail-closed) ---

@pytest.mark.parametrize("mutate", [_h_below_l, _close_above_high])
def test_default_strict_rejects(mutate):
    with pytest.raises((ValueError, RuntimeError)):
        run_backtest([_strat()], _bad_df(mutate), initial_capital=100000.0)  # default strict


# --- Explicit warn: surfaces, does NOT raise (opt-in for research) ---

@pytest.mark.parametrize("mutate", [_h_below_l, _close_above_high])
def test_explicit_warn_surfaces_does_not_raise(mutate):
    res = run_backtest([_strat()], _bad_df(mutate), initial_capital=100000.0,
                       options={"data_validation_mode": "warn"})
    result = res[0] if isinstance(res, list) else res
    assert result["build_warning_details"], "explicit warn must surface the malformed bar"


# --- strict: raises ---

@pytest.mark.parametrize("mutate", [_h_below_l, _close_above_high])
def test_strict_mode_rejects(mutate):
    with pytest.raises((ValueError, RuntimeError)):
        run_backtest([_strat()], _bad_df(mutate), initial_capital=100000.0,
                     options={"data_validation_mode": "strict"})


# --- off: skips entirely (no surface, no raise) ---

def test_off_mode_opt_out_runs():
    res = run_backtest([_strat()], _bad_df(_h_below_l), initial_capital=100000.0,
                       options={"data_validation_mode": "off"})
    assert res is not None


# --- duplicate (date, symbol): must be flagged (warn) / rejected (strict), NOT silently collapsed ---

def _dup_df() -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=8, freq="D")
    rows = [(dt, "AAA", c - 0.1, c + 0.4, c - 0.4, c, 1000.0)
            for dt, c in ((d_, 10.0 + i) for i, d_ in enumerate(dates))]
    rows.append((dates[3], "AAA", 13.0, 13.5, 12.5, 13.2, 1000.0))  # duplicate (date,symbol)
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])

def test_duplicate_date_symbol_strict_rejects():
    with pytest.raises((ValueError, RuntimeError)):
        run_backtest([_strat()], _dup_df(), initial_capital=100000.0,
                     options={"data_validation_mode": "strict"})

def test_duplicate_date_symbol_warn_rejects_before_cache_construction():
    with pytest.raises(ValueError, match="duplicate semantic"):
        run_backtest([_strat()], _dup_df(), initial_capital=100000.0,
                     options={"data_validation_mode": "warn"})


# --- non-monotonic dates: descending/unsorted timestamps must be flagged/rejected ---

def _non_monotonic_df() -> pd.DataFrame:
    dates = list(pd.date_range("2021-01-01", periods=8, freq="D"))
    dates[5], dates[4] = dates[4], dates[5]  # swap -> non-increasing at that point
    rows = [(dt, "AAA", c - 0.1, c + 0.4, c - 0.4, c, 1000.0)
            for dt, c in ((d_, 10.0 + i) for i, d_ in enumerate(dates))]
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])

def test_non_monotonic_dates_strict_rejects():
    with pytest.raises((ValueError, RuntimeError)):
        run_backtest([_strat()], _non_monotonic_df(), initial_capital=100000.0,
                     options={"data_validation_mode": "strict"})


def test_interleaved_symbol_dates_are_validated_at_cache_boundary():
    from photontest.engine.run import coerce_to_cache

    dates = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "symbol"])
    frame = pd.DataFrame({"O": 10., "H": 11., "L": 9., "C": 10., "V": 100.}, index=index)
    cache = coerce_to_cache(frame, {"data_validation_mode": "strict"})
    assert cache.C.shape == (3, 2)
    # Swap only AAA's rows. BBB's clock remains increasing, and all keys
    # remain unique; the boundary must still report the offending symbol.
    bad = frame.iloc[[2, 1, 0, 3, 4, 5]]
    with pytest.raises(ValueError, match="non-monotonic.*AAA"):
        coerce_to_cache(bad, {"data_validation_mode": "strict"})


# --- non-warmup NaN: a NaN in a NON-leading bar must be flagged (warmup-leading NaN tolerated) ---

def _midstream_nan_df() -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=8, freq="D")
    rows = [(dt, "AAA", c - 0.1, c + 0.4, c - 0.4, c, 1000.0)
            for dt, c in ((d_, 10.0 + i) for i, d_ in enumerate(dates))]
    df = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()
    df.iloc[5, df.columns.get_loc("C")] = np.nan  # mid-stream NaN (not a leading warmup pad)
    return df

def test_non_warmup_nan_strict_rejects():
    with pytest.raises((ValueError, RuntimeError)):
        run_backtest([_strat()], _midstream_nan_df(), initial_capital=100000.0,
                     options={"data_validation_mode": "strict"})
