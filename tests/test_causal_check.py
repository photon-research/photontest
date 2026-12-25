"""Look-ahead checks for script columns (photontest.causal_check).

Each case is a small run closure over a synthetic dates x symbols panel, shaped like the closure the
Column adapter passes in: it takes a dict of O/H/L/C/V frames and returns a float array with the
first ``warmup`` own bars of each symbol missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import causal_check
from photontest.causal_check import CausalCheckError, check_column
from photontest.feature_providers import FeatureProviderError

SYMBOLS = ("AAA", "BBB", "CCC")


@pytest.fixture(autouse=True)
def _fresh_memo():
    causal_check._PASSED.clear()
    yield
    causal_check._PASSED.clear()


def _panel(rows: int = 300, *, late: int | None = None, gap: int | None = None) -> dict[str, pd.DataFrame]:
    """Seeded random-walk OHLCV. ``late``: CCC has no bars before that row. ``gap``: BBB misses that row."""
    dates = pd.date_range("2021-01-01", periods=rows, freq="D")
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, size=(rows, len(SYMBOLS))), axis=0))
    if late is not None:
        close[:late, 2] = np.nan
    if gap is not None:
        close[gap, 1] = np.nan
    frame = lambda values: pd.DataFrame(values, index=dates, columns=list(SYMBOLS))  # noqa: E731
    volume = np.where(np.isfinite(close), 1_000_000.0, np.nan)
    return {"O": frame(close * 0.999), "H": frame(close * 1.006), "L": frame(close * 0.994),
            "C": frame(close), "V": frame(volume)}


def _runner(fn, warmup: int = 0, calls: list | None = None, mask: bool = True):
    """A run closure like the Column adapter's: user function, then the own-bar warm-up mask."""
    def run(inputs):
        if calls is not None:
            calls.append(len(inputs["C"]))
        out = fn(inputs).to_numpy(dtype=float, copy=True)
        if mask:
            own = np.cumsum(np.isfinite(inputs["C"].to_numpy(dtype=float)), axis=0)
            out[own <= warmup] = np.nan
        return out
    return run


def _check(fn, inputs=None, *, warmup: int = 0, alias: str = "MomZ", key: str = "k", calls=None, mask=True):
    inputs = _panel() if inputs is None else inputs
    run = _runner(fn, warmup, calls, mask)
    full = run(inputs)
    if calls is not None:
        calls.clear()
    check_column(alias, run, inputs, full, warmup, key)


def _fails(fn, *, warmup: int = 0, inputs=None) -> str:
    with pytest.raises(CausalCheckError) as info:
        _check(fn, inputs, warmup=warmup)
    return str(info.value)


# Peeking columns


def test_shift_minus_one_fails_the_cut_test():
    message = _fails(lambda x: x["C"].shift(-1) / x["C"] - 1.0)
    assert "cut test" in message


def test_bfill_fails_the_cut_test():
    sparse = lambda x: x["C"][np.arange(len(x["C"])) % 7 == 0].reindex(x["C"].index).bfill()  # noqa: E731
    assert "cut test" in _fails(sparse)


def test_global_time_zscore_fails_the_cut_test():
    message = _fails(lambda x: (x["C"] - x["C"].mean()) / x["C"].std())
    assert "cut test" in message
    assert "identical history" not in message


def test_first_row_baseline_fails_only_the_short_history_test():
    # Same idea as tests/feature_provider_helpers.py _quality_matrix: subtract the first row.
    message = _fails(lambda x: x["C"] - x["C"].iloc[0])
    assert "short-history test" in message
    assert "raise warmup" in message


def test_ema_with_too_small_warmup_fails_with_the_raise_warmup_hint():
    message = _fails(lambda x: x["C"].ewm(span=20, adjust=False).mean(), warmup=10)
    assert "short-history test" in message
    assert "raise warmup" in message
    assert "warmup is 10" in message


def test_rolling_mean_with_too_small_warmup_fails_the_short_history_test():
    message = _fails(lambda x: x["C"].rolling(20).mean(), warmup=5)
    assert "short-history test" in message
    assert "raise warmup" in message


def test_unseeded_random_gets_the_identical_history_hint():
    noise = lambda x: pd.DataFrame(np.random.default_rng().normal(size=x["C"].shape))  # noqa: E731
    message = _fails(noise)
    assert "identical history" in message


def test_future_change_test_catches_a_peek_the_cuts_miss():
    # Prices peak early, so a whole-history maximum is the same at both cuts but moves when later prices change.
    inputs = _panel()
    peak = inputs["C"].copy()
    peak.iloc[:] = 100.0
    peak.iloc[50] = 130.0
    inputs = {key: peak * ratio for key, ratio in (("O", 0.999), ("H", 1.006), ("L", 0.994), ("C", 1.0))}
    message = _fails(lambda x: x["C"] / x["C"].max(), inputs=inputs)
    assert "future-change test" in message


def test_a_peek_only_on_the_second_to_last_bar_fails_the_cut_test():
    inputs = _panel()
    last_but_one = inputs["C"].index[-2]

    def peek(x):
        tomorrow = x["C"].shift(-1) / x["C"] - 1.0
        return tomorrow[x["C"].index == last_but_one].reindex(x["C"].index)

    message = _fails(peek, inputs=inputs)
    assert "cut test" in message
    assert last_but_one.strftime("%Y-%m-%d") in message


def test_a_peek_at_whether_the_next_bar_exists_fails_the_future_change_test():
    # Marks the last bar before a symbol disappears (a delisting peek); the end of the data counts as a bar.
    def last_bar_before_a_gap(x):
        has = x["C"].notna()
        return (has & ~has.shift(-1, fill_value=True)).astype(float)

    inputs, run = _panel(gap=200), _runner(last_bar_before_a_gap, 0, None, True)
    assert "cut test" in _fails(last_bar_before_a_gap, inputs=inputs)  # cut at the bar that says it
    with pytest.raises(CausalCheckError, match="future-change test"):
        check_column("MomZ", run, inputs, run(inputs), 0, "", tests=("future_change",))


def test_a_peek_that_sells_is_caught_where_it_sells():
    """Bought two thirds in and sold on the second-to-last bar, because the last one falls: a target of zero is a trade too."""
    inputs = _panel()
    sold = len(inputs["C"]) - 2

    def sells_before_a_fall(x):
        out = x["C"] * 0
        out.iloc[2 * sold // 3:] = 0.5
        if len(x["C"]) > sold + 1:
            out.iloc[sold] = 0.0
        return out

    assert "cut test" in _fails(sells_before_a_fall, inputs=inputs)


def test_the_future_change_test_blanks_later_bars_in_every_field():
    inputs = _panel()
    t = len(inputs["C"]) // 2
    changed = causal_check._changed_after(inputs, t)
    blank = changed["C"].isna().to_numpy()
    assert not blank[: t + 1].any()
    assert blank[t + 1].any()
    assert 0.05 < blank[t + 2:].mean() < 0.5
    for key, frame in changed.items():
        assert (frame.isna().to_numpy() == blank).all(), key
        assert frame.iloc[: t + 1].equals(inputs[key].iloc[: t + 1]), key


def test_failure_names_alias_symbol_date_and_fix():
    inputs = _panel()
    with pytest.raises(CausalCheckError) as info:
        _check(lambda x: x["C"].shift(-1), inputs, alias="MomZ")
    message = str(info.value)
    first_cut = inputs["C"].index[len(inputs["C"]) // 2]
    assert "'MomZ'" in message
    assert "AAA" in message
    assert first_cut.strftime("%Y-%m-%d") in message
    assert 'causal_check = "off"' in message
    assert isinstance(info.value, FeatureProviderError)


# Clean columns


def _rolling_mean(x):
    return x["C"].rolling(20).mean()


def _cross_sectional_z(x):
    momentum = x["C"] / x["C"].shift(20) - 1.0
    return momentum.sub(momentum.mean(axis=1), axis=0).div(momentum.std(axis=1), axis=0)


@pytest.mark.parametrize("fn", [_rolling_mean, _cross_sectional_z], ids=["rolling_mean", "cross_sectional_z"])
@pytest.mark.parametrize("awkward", [False, True], ids=["plain", "late_symbol_and_missing_bar"])
def test_causal_columns_pass(fn, awkward):
    inputs = _panel(late=120, gap=200) if awkward else _panel()
    _check(fn, inputs, warmup=20)


def test_a_causal_one_bar_return_passes_with_later_bars_missing():
    _check(lambda x: x["C"] / x["C"].shift(1) - 1.0, _panel(late=120, gap=200), warmup=1)


def _intraday_panel(rows: int = 20_000) -> dict[str, pd.DataFrame]:
    """Seeded 1-minute FX-like closes: price about 1.1, moves about 1e-4 a bar."""
    dates = pd.date_range("2024-01-01", periods=rows, freq="1min")
    rng = np.random.default_rng(2)
    close = pd.DataFrame(1.1 * np.exp(np.cumsum(rng.normal(0.0, 1e-4, size=(rows, 2)), axis=0)),
                         index=dates, columns=["EURUSD", "GBPUSD"])
    return {"O": close, "H": close, "L": close, "C": close}


def test_a_causal_rolling_zscore_on_long_low_volatility_data_passes():
    # Rolling variance rounding depends on where history starts, so the short-history test is looser (1e-6).
    _check(lambda x: (x["C"] - x["C"].rolling(20).mean()) / x["C"].rolling(20).std(), _intraday_panel(), warmup=20)


def test_the_cut_test_keeps_the_tight_tolerance():
    full_rows = len(_panel()["C"])
    message = _fails(lambda x: x["C"] * (1.0 if len(x["C"]) == full_rows else 1.0 + 1e-7))
    assert "cut test" in message


def test_short_history_compares_only_bars_past_each_symbols_own_warmup():
    # No mask from the closure here: the check itself skips each symbol's first warmup own bars of the short run.
    # CCC starts inside the short window, and BBB misses a bar there.
    _check(lambda x: x["C"].rolling(20).mean(), _panel(late=280, gap=290), warmup=19, mask=False)


# Memo, refusals and errors


def test_second_call_with_the_same_key_does_not_rerun():
    calls: list = []
    _check(_rolling_mean, warmup=20, key="same", calls=calls)
    assert len(calls) == 5
    calls.clear()
    _check(_rolling_mean, warmup=20, key="same", calls=calls)
    assert calls == []
    _check(_rolling_mean, warmup=20, key="other", calls=calls)
    assert len(calls) == 5


def test_a_failure_is_not_remembered():
    calls: list = []
    for _ in range(2):
        with pytest.raises(CausalCheckError):
            _check(lambda x: x["C"].shift(-1), key="peek", calls=calls)
    assert calls  # the second check ran the column again


def test_empty_key_is_never_remembered():
    calls: list = []
    _check(_rolling_mean, warmup=20, key="", calls=calls)
    calls.clear()
    _check(_rolling_mean, warmup=20, key="", calls=calls)
    assert len(calls) == 5


def test_too_short_history_refuses():
    with pytest.raises(CausalCheckError) as info:
        _check(_rolling_mean, _panel(rows=60), warmup=20)
    message = str(info.value)
    assert "'MomZ'" in message
    assert 'load more history or set causal_check = "off"' in message


def test_an_error_during_a_rerun_names_the_column():
    def needs_long_history(x):
        if len(x["C"]) < 200:
            raise ValueError("needs 200 rows")
        return x["C"]

    message = _fails(needs_long_history)
    assert "'MomZ'" in message
    assert "needs 200 rows" in message
    assert 'causal_check = "off"' in message


def test_a_rerun_with_the_wrong_shape_is_refused():
    inputs = _panel()
    full = inputs["C"].to_numpy(dtype=float)
    with pytest.raises(CausalCheckError, match="shape"):
        check_column("MomZ", lambda x: full[:, :1], inputs, full, 0, "k")



def _two_stocks(missing=()):
    """120 bars of two stocks; A lacks the rows ``missing``."""
    dates = pd.bdate_range("2024-01-01", periods=120)
    walk = np.random.default_rng(3).normal(0, 0.01, (120, 2)).cumsum(axis=0)
    close = pd.DataFrame(100 * np.exp(walk), index=dates, columns=["A", "B"])
    close.iloc[list(missing), 0] = np.nan
    return {key: close for key in "OHLC"}


@pytest.mark.parametrize("missing", [(), (91, 95, 99, 103, 107), range(60, 119, 2), range(5, 119)],
                         ids=["no gaps", "five gaps", "every other day", "two bars"])
def test_gaps_of_one_symbol_never_soften_the_short_history_test_for_another(missing):
    """A warm-up of 20 for a 22-bar average is caught in B, whatever A lacks; the honest 20-bar one passes, also where
    every symbol is scaled by what both did. The history is cut at the same row, 90 of 120, each time."""
    inputs, lengths = _two_stocks(missing), []

    def average(bars_of_b):
        def run(subset):
            lengths.append(len(subset["C"]))
            means = {name: column.dropna().rolling(20 if name == "A" else bars_of_b).mean() for name, column in subset["C"].items()}
            return pd.DataFrame(means).reindex(subset["C"].index).to_numpy()
        return run

    def scaled(subset):  # own bars, then one number for the row from both symbols
        own = subset["C"].apply(lambda column: column.dropna().rolling(15).mean() / column.dropna())
        return own.div(own.fillna(0.0).sum(axis=1).rolling(5).sum(), axis=0).to_numpy()

    with pytest.raises(CausalCheckError, match=r"short-history test.*For B on"):
        check_column("x", average(22), inputs, average(22)(inputs), 20, "", tests=("short_history",))
    assert min(lengths) == 30
    for honest in (average(20), scaled):
        check_column("x", honest, inputs, honest(inputs), 20, "", tests=("short_history",))
