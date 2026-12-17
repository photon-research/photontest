"""One indicator library (indicators_v2): equality with the former SharedIndicatorCache, and the
strategy-clock, forming-bar and Daily()/TF() builds that now use the run's indicator options."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import photontest.engine.mtf as mtf
import photontest.tf_resolve as tf_resolve
from photontest.engine.indicators import compute_indicators
from photontest.engine.run import run_backtest
from photontest.expr_parser import parse_expression
from photontest.indicators_v2 import IndicatorCacheV2
from photontest.shared_cache import SharedDataCache
from tests.test_strategy_clock_entry_skip import _intraday, _strategy


def _panel(dtype) -> SimpleNamespace:
    """OHLCV with a late listing, a delisting, gaps, a never-present symbol, a flat zero-volume
    stretch and tiny prices: the warm-up, missing-bar and degenerate-window cases."""
    rng = np.random.default_rng(3)
    D, N = 160, 7
    C = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (D, N)), axis=0))
    O = C * (1 + rng.normal(0, 0.004, (D, N)))
    H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.006, (D, N))))
    L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.006, (D, N))))
    V = rng.integers(0, 50000, (D, N)).astype(float)
    for a in (O, H, L, C, V):
        a[:40, 1] = np.nan
        a[120:, 2] = np.nan
        a[[60, 61, 90, 150], 3] = np.nan
        a[:, 6] = np.nan
    for a in (O, H, L, C):
        a[70:100, 4] = 50.0
        a[:, 5] *= 1e-3
    V[70:100, 4] = 0.0
    return SimpleNamespace(**{k: np.ascontiguousarray(v.astype(dtype)) for k, v in zip("OHLCV", (O, H, L, C, V))})


def _digest(matrix: np.ndarray) -> str:
    matrix = np.asarray(matrix)
    canonical = np.where(np.isnan(matrix), np.nan, matrix).astype(matrix.dtype)  # one NaN bit pattern
    return f"{matrix.dtype}:" + hashlib.sha256(np.ascontiguousarray(canonical).tobytes()).hexdigest()[:16]


# The families the main path built through the SharedIndicatorCache fallback before the libraries merged
# (and every one the strategy clocks built with it), one request each.
PORTED = {
    "wma": {10}, "vwma": {10}, "since_high": {10}, "since_low": {10},
    "down_days_in_row": {3}, "up_days_in_row": {3},
    "sumsq_base": {"C": {5}}, "kurtosis_base": {"C": {20}}, "skewness_base": {"V": {20}},
    "stderr_base": {"C": {20}}, "rsquared_base": {"H": {20}}, "slope_base": {"C": {10}},
    "linreg_base": {"L": {10}}, "correl_base": {("C", "V"): {20}}, "beta_base": {("C", "O"): {20}},
    "stderr_pair_base": {("C", "O"): {20}}, "spearman_base": {("C", "V"): {20}},
    "ta_names": {"ta__rsi__7b2261726773223a5b375d2c226669656c64223a6e756c6c2c226b7761726773223a5b5d7d"},
}
# Digests of SharedIndicatorCache.from_df(None, panel, requests, dtype, use_available_bars, include_defaults=False)
# for each name above, taken from shared_indicators.py before its removal (commit 1342df705 checked them against it).
PINNED: dict[str, str] = {
    "float32|False|beta_C_O_20": "float32:654c636960c834ef",
    "float32|False|correl_C_V_20": "float32:e246e594280e140c",
    "float32|False|down_days_in_row_3": "float32:71818d93445a99be",
    "float32|False|kurtosis_C_20": "float32:16cb212e84059dcf",
    "float32|False|linreg_L_10": "float32:028673f9a98568ea",
    "float32|False|rsquared_H_20": "float32:b852fb2c6c1b082e",
    "float32|False|since_high_10": "float32:61d426091ee20765",
    "float32|False|since_low_10": "float32:c84e87e41ceeef61",
    "float32|False|skewness_V_20": "float32:5e3783849323203a",
    "float32|False|slope_C_10": "float32:28fd809a84415418",
    "float32|False|spearman_C_V_20": "float32:3e85248aa13d3f9b",
    "float32|False|stderr_C_20": "float32:d15e4cfbb0b2953c",
    "float32|False|stderr_C_O_20": "float32:9b10f8b0e218cd01",
    "float32|False|sumsq_C_5": "float32:37091cbbdecc8a9b",
    "float32|False|ta__rsi__7b2261726773223a5b375d2c226669656c64223a6e756c6c2c226b7761726773223a5b5d7d": "float32:db55aa40fc97e3c9",
    "float32|False|up_days_in_row_3": "float32:f34d165a31858641",
    "float32|False|vwma_10": "float32:ea6a6a7b89195a86",
    "float32|False|wma_10": "float32:7f14f1334bf259af",
    "float32|True|beta_C_O_20": "float32:654c636960c834ef",
    "float32|True|correl_C_V_20": "float32:e246e594280e140c",
    "float32|True|down_days_in_row_3": "float32:71818d93445a99be",
    "float32|True|kurtosis_C_20": "float32:024d8b58830747df",
    "float32|True|linreg_L_10": "float32:028673f9a98568ea",
    "float32|True|rsquared_H_20": "float32:b852fb2c6c1b082e",
    "float32|True|since_high_10": "float32:61d426091ee20765",
    "float32|True|since_low_10": "float32:c84e87e41ceeef61",
    "float32|True|skewness_V_20": "float32:d1848c0b60575401",
    "float32|True|slope_C_10": "float32:28fd809a84415418",
    "float32|True|spearman_C_V_20": "float32:3e85248aa13d3f9b",
    "float32|True|stderr_C_20": "float32:d15e4cfbb0b2953c",
    "float32|True|stderr_C_O_20": "float32:9b10f8b0e218cd01",
    "float32|True|sumsq_C_5": "float32:b92d771cf1f49716",
    "float32|True|ta__rsi__7b2261726773223a5b375d2c226669656c64223a6e756c6c2c226b7761726773223a5b5d7d": "float32:db55aa40fc97e3c9",
    "float32|True|up_days_in_row_3": "float32:f34d165a31858641",
    "float32|True|vwma_10": "float32:ea6a6a7b89195a86",
    "float32|True|wma_10": "float32:7f14f1334bf259af",
    "float64|False|beta_C_O_20": "float64:31a80468e461e43e",
    "float64|False|correl_C_V_20": "float64:44c6b4784e496eee",
    "float64|False|down_days_in_row_3": "float64:19a2b86b9eadfea3",
    "float64|False|kurtosis_C_20": "float64:b44c118476fbb8cb",
    "float64|False|linreg_L_10": "float64:362c2fd06b229234",
    "float64|False|rsquared_H_20": "float64:90751b6f1312b7b6",
    "float64|False|since_high_10": "float64:f4e1671980edf175",
    "float64|False|since_low_10": "float64:93300dd7202f695b",
    "float64|False|skewness_V_20": "float64:1e5c5316d7db2465",
    "float64|False|slope_C_10": "float64:0898b4796a5cbef4",
    "float64|False|spearman_C_V_20": "float64:a22792679d61e816",
    "float64|False|stderr_C_20": "float64:ffe972f7dc64c02b",
    "float64|False|stderr_C_O_20": "float64:a1affea914832248",
    "float64|False|sumsq_C_5": "float64:f250b83de360d77d",
    "float64|False|ta__rsi__7b2261726773223a5b375d2c226669656c64223a6e756c6c2c226b7761726773223a5b5d7d": "float64:9ea23e4d82756040",
    "float64|False|up_days_in_row_3": "float64:5527f5e68d401266",
    "float64|False|vwma_10": "float64:ba88c818234004fc",
    "float64|False|wma_10": "float64:46b9c22284c1812d",
    "float64|True|beta_C_O_20": "float64:31a80468e461e43e",
    "float64|True|correl_C_V_20": "float64:44c6b4784e496eee",
    "float64|True|down_days_in_row_3": "float64:19a2b86b9eadfea3",
    "float64|True|kurtosis_C_20": "float64:9da23d520c05a645",
    "float64|True|linreg_L_10": "float64:362c2fd06b229234",
    "float64|True|rsquared_H_20": "float64:90751b6f1312b7b6",
    "float64|True|since_high_10": "float64:f4e1671980edf175",
    "float64|True|since_low_10": "float64:93300dd7202f695b",
    "float64|True|skewness_V_20": "float64:390f90342f2d232a",
    "float64|True|slope_C_10": "float64:0898b4796a5cbef4",
    "float64|True|spearman_C_V_20": "float64:a22792679d61e816",
    "float64|True|stderr_C_20": "float64:ffe972f7dc64c02b",
    "float64|True|stderr_C_O_20": "float64:a1affea914832248",
    "float64|True|sumsq_C_5": "float64:7faa205f95d7b714",
    "float64|True|ta__rsi__7b2261726773223a5b375d2c226669656c64223a6e756c6c2c226b7761726773223a5b5d7d": "float64:9ea23e4d82756040",
    "float64|True|up_days_in_row_3": "float64:5527f5e68d401266",
    "float64|True|vwma_10": "float64:ba88c818234004fc",
    "float64|True|wma_10": "float64:46b9c22284c1812d",
}


def _ported_outputs(dtype, use_available_bars: bool) -> dict[str, np.ndarray]:
    panel = _panel(dtype)
    out = {}
    for family, spec in PORTED.items():
        built = IndicatorCacheV2.from_cache(panel, {family: spec}, use_available_bars=use_available_bars,
                                            dtype=dtype).matrices
        out.update(built)
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("use_available_bars", [True, False])
def test_ported_families_equal_the_former_shared_indicator_cache(dtype, use_available_bars):
    outputs = _ported_outputs(dtype, use_available_bars)
    assert len(outputs) == 18
    for name, matrix in outputs.items():
        assert matrix.dtype == dtype
        key = f"{np.dtype(dtype).name}|{use_available_bars}|{name}"
        assert _digest(matrix) == PINNED[key], key


def _clock_call(monkeypatch, entry_setup: str, **options):
    """Run a 1h strategy clock on 5m bars; the last clock preparation call (frame, args, kwargs)."""
    frame = _intraday(days=12, symbols=("AAA", "BBB"))
    calls = []
    evaluate = tf_resolve.evaluate_tf_expressions

    def capture(tf_df, expressions, *args, **kwargs):
        calls.append((tf_df, args, kwargs))
        return evaluate(tf_df, expressions, *args, **kwargs)

    monkeypatch.setattr(tf_resolve, "evaluate_tf_expressions", capture)
    run_backtest(_strategy(decision_timeframe="1h", entry_setup=entry_setup), frame,
                 options=dict(timeframe="5m", liquidate_on_end=True, **options))
    monkeypatch.undo()
    return calls[-1]


@pytest.mark.parametrize(("expression", "name", "request_spec", "built_name", "available"), [
    # min(BarNum, n) on a clock reads the symbol's available bars, whatever the run's option says (B1, native)
    ("C > Highest(H, min(BarNum, 30)) * 0.999", "highest_H_30_avail", {"highest_base": {"H": {30}}},
     "highest_H_30", True),
    # names the former SharedIndicatorCache built on clocks with available bars whatever the option said
    ("C > bb_upper_20", "bb_upper_20", {"bb": {(20, 2.0)}}, "bbtop_20_2.0", False),
    ("C > LOW_10", "LOW_10", {"lowest": {10}}, "lowest_10", False),
    ("volume_ratio > 0.5", "volume_ratio", {"ma_volume": {20}}, "volume_ratio", False),
    # float64 like the approved families (formerly float32 wherever the float32 base build disagreed)
    ("RSI(C, 2) > 50", "rsi_2", {"rsi": {2}}, "rsi_2", False),
    ("C > EMA(C, 8)", "ema_8", {"ema": {8}}, "ema_8", False),
])
def test_strategy_clock_indicators_are_the_base_builders_with_the_run_options(
    monkeypatch, expression, name, request_spec, built_name, available,
):
    """rt_use_available_bars=False: every clock indicator equals compute_indicators on the clock's bars with the
    run's options, in float64, exactly."""
    tf_df, args, kwargs = _clock_call(monkeypatch, expression, rt_use_available_bars=False)
    assert kwargs["base_indicator_options"]["use_available_bars"] is False

    got = tf_resolve.evaluate_tf_expressions(tf_df, {"x": parse_expression(name)}, *args, **kwargs)["x"]
    complete = tf_df.dropna()
    cache = SharedDataCache.from_df(complete, dtype="float64")
    want = compute_indicators(cache, request_spec, use_available_bars=available, dtype=np.float64)[built_name]
    closes = tf_df["C"].unstack()
    got = pd.DataFrame(got, index=closes.index, columns=closes.columns).loc[cache.all_dates].to_numpy()

    assert np.isfinite(want).sum() >= 4
    np.testing.assert_array_equal(got, want)


def _daily_wrapper(monkeypatch, entry_setup: str, **options):
    frame = _intraday(days=12, symbols=("AAA", "BBB"))
    seen = {"htf": [], "lag0": []}
    evaluate, lag0 = mtf.evaluate_tf_expressions, mtf.evaluate_tf_lag0

    def capture(*args, **kwargs):
        seen["htf"].append((kwargs.get("base_indicator_options"), evaluate(*args, **kwargs)))
        return seen["htf"][-1][1]

    def capture_lag0(*args, **kwargs):
        seen["lag0"].append((kwargs.get("base_indicator_options"), lag0(*args, **kwargs)))
        return seen["lag0"][-1][1]

    monkeypatch.setattr(mtf, "evaluate_tf_expressions", capture)
    monkeypatch.setattr(mtf, "evaluate_tf_lag0", capture_lag0)
    run_backtest(_strategy(entry_setup=entry_setup), frame, options=dict(timeframe="5m", **options))
    monkeypatch.undo()
    return frame, seen


@pytest.mark.parametrize("use_available_bars", [True, False])
def test_daily_wrapper_builds_with_rt_use_available_bars(monkeypatch, use_available_bars):
    """Daily(MA(C, 5)): the daily bars' MA is the base builder's with the run's rt_use_available_bars
    (it was the SharedIndicatorCache's available-bar MA whatever the option said)."""
    frame, seen = _daily_wrapper(monkeypatch, "C > Daily(MA(C, 5))", rt_use_available_bars=use_available_bars)
    (options, values), = seen["htf"]
    assert options["use_available_bars"] is use_available_bars
    (daily,) = values.values()
    # 12 sessions: with full windows only the first four have no value.
    assert np.isnan(daily[:, 0]).sum() == (0 if use_available_bars else 4)


@pytest.mark.parametrize("use_available_bars", [True, False])
def test_forming_bar_builds_with_rt_use_available_bars(monkeypatch, use_available_bars):
    """Daily(MA(C, 5), 0): the forming day's MA is built per bar with the run's options (it was the
    SharedIndicatorCache's available-bar MA, plus its default indicator set, whatever the option said)."""
    frame, seen = _daily_wrapper(monkeypatch, "C > Daily(MA(C, 5), 0)", rt_use_available_bars=use_available_bars)
    (options, values), = seen["lag0"]
    assert options["use_available_bars"] is use_available_bars
    (forming,) = values.values()
    sessions = frame.index.get_level_values("date").unique().normalize()
    first_four = np.asarray(sessions < sessions.unique()[4])
    assert np.isfinite(forming[~first_four, 0]).all()
    assert np.isnan(forming[first_four, 0]).all() != use_available_bars


def test_python_strategy_indicators_never_replace_a_data_column():
    """Python order-mode strategies get the requested families only, and never over a data column
    (SharedIndicatorCache wrote its default set, RSI included, over same-named columns)."""
    from photontest.engine.python_portfolio import _ensure_indicators
    from photontest.python_strategy import PythonStrategy
    from tests.test_engine_protocol import make_test_cache

    class Wants(PythonStrategy):
        name = "wants"

        def indicator_requests(self):
            return ["ma_20", "rsi_14"]

    cache = make_test_cache(n_dates=60)
    own = np.full(cache.C.shape, 42.0, dtype=np.float32)
    cache.extra_matrices = {"RSI": own, "rsi_14": own}
    _ensure_indicators([Wants()], cache, {"dtype": "float32"})
    assert cache.extra_matrices["RSI"] is own and cache.extra_matrices["rsi_14"] is own
    expected = compute_indicators(cache, {"ma": {20}})["ma_20"]
    np.testing.assert_array_equal(cache.extra_matrices["ma_20"], expected)
    assert set(cache.extra_matrices) == {"RSI", "rsi_14", "ma_20"}


@pytest.mark.parametrize(("alias", "call"), [
    ("rsi", "RSI(C, 14)"), ("volume_ratio", "V / MA(V, 20)"), ("LOW_10", "Lowest(L, 10)"),
    ("HIGH_10", "Highest(H, 10)"), ("VolRank_20", "VolRank(20)"), ("bb_upper_20", "BBTop(20, 2)"),
])
def test_bare_indicator_names_resolve_on_the_base_clock(alias, call):
    """Names collect_indicator_requests maps onto a family resolve on the base clock too (they were
    unknown there and resolved only on strategy clocks, through SharedIndicatorCache)."""
    from tests.engine_fixtures import make_ohlcv
    from tests.test_strategy_clock_entry_skip import _trades

    frame = make_ohlcv(n_bars=120, symbols=("AAA", "BBB"), seed=7, start="2020-01-06", freq="B")

    def trades(expression):
        return _trades(run_backtest(_strategy(entry_time="this_close", entry_setup=f"C > O and {expression}"), frame))

    threshold = {"rsi": "> 50", "volume_ratio": "> 1", "VolRank_20": "> 50", "HIGH_10": "> C * 1.01"}.get(alias, "< C")
    expected = trades(f"{call} {threshold}")
    assert expected and trades(f"{alias} {threshold}") == expected
