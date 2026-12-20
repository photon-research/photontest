"""The weights tree (``photontest.tree``): hand-calculated folds on small frames, and the tree as a script column
(computed once, per-output warm-ups, full_history, inputs, the look-ahead checks)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest import causal_check, columns
from photontest import tree as t
from photontest.causal_check import CausalCheckError
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV, Column, full_history_notes
from photontest.feature_providers import (
    FeatureProviderError,
    compute_feature_providers,
    load_feature_providers,
    normalize_feature_provider_specs,
)
from tests import weight_tree_fixtures as fx

FIXTURES = "tests.weight_tree_fixtures"
DATES = pd.date_range("2026-01-05", periods=4, freq="B")


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())
    causal_check._PASSED.clear()
    yield
    causal_check._PASSED.clear()


def _bars(close: dict, open_: dict | None = None, dates=DATES) -> SimpleNamespace:
    c = pd.DataFrame(close, index=dates[: len(next(iter(close.values())))], dtype=float)
    o = c.copy() if open_ is None else pd.DataFrame(open_, index=c.index, dtype=float)
    return SimpleNamespace(C=c, O=o)


def _const(weights: dict):
    """A leaf holding fixed weights (a value may be a list, one per row)."""
    def leaf(bars):
        return pd.DataFrame({key: value for key, value in weights.items()}, index=bars.C.index, dtype=float)
    return leaf


FLAT = {"X": [100.0] * 4, "Y": [50.0] * 4, "Z": [20.0] * 4, "H": [10.0] * 4}


def _fold(*nodes, bars=None, event_overlays=(), **params):
    fn = t.column(t.book(*nodes, event_overlays=event_overlays))
    return fn(bars or _bars(FLAT), **params)


def _values(frame: pd.DataFrame, symbol: str) -> list[float]:
    return frame[symbol].tolist()


def _assert(frame: pd.DataFrame, symbol: str, expected: list[float]) -> None:
    np.testing.assert_allclose(_values(frame, symbol), expected, rtol=1e-12, atol=1e-15)


# --- combiners -------------------------------------------------------------------------------------------------------


def test_opposing_priority_tiers_share_the_budget_in_order():
    # tier 1: leaf X 1.2 (row 1: 3.0) times weight 0.5 -> 0.6 (1.5); tier 2: X -0.8, Y 0.4, weight 1, budget 1.0.
    # Row 0: g1 = 0.6, s1 = 1, remaining 0.4; g2 = 1.2 (opposite signs each use budget), s2 = 1/3;
    #        X = 0.6 - 0.8/3 = 1/3, Y = 0.4/3 = 2/15.
    # Row 1: g1 = 1.5 > 1, s1 = 2/3 -> X = 1.0, remaining 0; tier 2 scaled to 0 -> Y = 0.
    first = t.node("first", t.leaf(_const({"X": [1.2, 3.0, 1.2, 1.2]})), weight=0.5)
    second = t.node("second", t.leaf(_const({"X": -0.8, "Y": 0.4})), weight=1.0)
    out = _fold(t.node("core", first, second, slot="close_to_close", combine=t.priority(1.0)))
    _assert(out["book_close"], "X", [1 / 3, 1.0, 1 / 3, 1 / 3])
    _assert(out["book_close"], "Y", [2 / 15, 0.0, 2 / 15, 2 / 15])
    # node trackers stand alone: before the parent's weight and the priority budget
    _assert(out["first_close"], "X", [1.2, 3.0, 1.2, 1.2])
    _assert(out["second_close"], "X", [-0.8] * 4)


def test_priority_budget_is_a_node_parameter():
    first = t.node("first", t.leaf(_const({"X": 0.6})))
    second = t.node("second", t.leaf(_const({"X": -0.8, "Y": 0.4})))
    out = _fold(t.node("core", first, second, slot="close_to_close", combine=t.priority(1.0)), core__budget=0.3)
    # g1 = 0.6 > 0.3: s1 = 0.5 -> X = 0.3; tier 2 gets nothing
    _assert(out["book_close"], "X", [0.3] * 4)
    _assert(out["book_close"], "Y", [0.0] * 4)


# --- slots and event outputs ------------------------------------------------------------------------------------------


def test_a_close_to_close_holding_is_kept_across_both_auctions():
    out = _fold(t.node("hold", t.leaf(_const({"X": 0.5})), slot="close_to_close"))
    _assert(out["book_close"], "X", [0.5] * 4)
    assert out["book_open"]["X"].isna().all()  # NaN at the open: hold through it, no re-sizing
    _assert(out["book_close"], "Y", [0.0] * 4)  # not in the book: flat at the close
    assert out["book_open"]["Y"].isna().all()


def test_overnight_and_day_slots_net_into_one_open_target():
    out = _fold(
        t.node("hold", t.leaf(_const({"X": 0.5})), slot="close_to_close"),
        t.node("night", t.leaf(_const({"X": 0.3})), slot="overnight"),
        t.node("gap", t.leaf(_const({"X": 0.2, "Y": 0.1})), slot="day"),
    )
    _assert(out["book_close"], "X", [0.8] * 4)  # 0.5 + 0.3
    _assert(out["book_open"], "X", [0.7] * 4)  # 0.5 + 0.2: one open order of -0.1
    _assert(out["book_close"], "Y", [0.0] * 4)
    _assert(out["book_open"], "Y", [0.1] * 4)
    _assert(out["night_close"], "X", [0.3] * 4)
    _assert(out["night_open"], "X", [0.0] * 4)  # the overnight node alone exits at the open
    _assert(out["gap_open"], "X", [0.2] * 4)
    _assert(out["gap_close"], "X", [0.0] * 4)
    assert out["hold_open"]["X"].isna().all()


def test_zero_net_turnover_at_the_open_gives_no_open_targets():
    out = _fold(
        t.node("night", t.leaf(_const({"X": 0.3})), slot="overnight"),
        t.node("gap", t.leaf(_const({"X": 0.3})), slot="day"),
    )
    _assert(out["book_close"], "X", [0.3] * 4)
    assert out["book_open"].isna().all().all()


def test_missing_value_precedence():
    close = dict(FLAT, X=[100.0, 100.0, np.nan, 100.0])  # X has no bar on row 2
    out = _fold(
        t.node("hold", t.leaf(_const({"X": 0.5})), slot="close_to_close"),
        t.node("gap", t.leaf(_const({"X": 0.2, "Y": [0.2, np.nan, 0.2, 0.2]})), slot="day"),
        bars=_bars(close),
    )
    # 1. no bar: NaN in every output, even where open and close differ
    for name in ("book_open", "book_close", "hold_close", "gap_open", "gap_close"):
        assert np.isnan(out[name]["X"].iloc[2]), name
    _assert(out["book_close"], "X", [0.5, 0.5, np.nan, 0.5])
    _assert(out["book_open"], "X", [0.7, 0.7, np.nan, 0.7])
    # 2. a leaf's NaN counts as 0 (flatten): Y closes at 0 and opens at 0 on row 1
    # 3. ... and an open equal to the close is NaN (hold)
    _assert(out["book_close"], "Y", [0.0, 0.0, 0.0, 0.0])
    _assert(out["book_open"], "Y", [0.2, np.nan, 0.2, 0.2])


# --- node overlays ---------------------------------------------------------------------------------------------------


def test_vol_target_scales_by_realized_volatility_of_the_model_returns():
    # X closes 100, 101, 99.99, 100.9899: returns +1 %, -1 %, +1 %; the leaf holds 1, 2, 1, 1 close to close, so the
    # node's model returns (yesterday's weight times today's return) are 0, 1*0.01, 2*-0.01, 1*0.01. Lookback 2,
    # target 0.10, annualized by sqrt(252):
    # row 0: not enough returns -> 0 (flat); row 1: std(0, 0.01) = 0.01/sqrt(2) -> 2 * 0.890870806 (weight 2);
    # rows 2, 3: std(0.01, -0.02) = std(-0.02, 0.01) = 0.03/sqrt(2) -> 0.296956935 (weight 1).
    bars = _bars({"X": [100.0, 101.0, 99.99, 100.9899]})
    leaf = t.leaf(_const({"X": [1.0, 2.0, 1.0, 1.0]}))
    out = _fold(t.node("trend", leaf, slot="close_to_close", overlays=[t.vol_target(0.10, lookback=2)]), bars=bars)
    calm, wild = 0.1 / (0.01 / math.sqrt(2) * math.sqrt(252)), 0.1 / (0.03 / math.sqrt(2) * math.sqrt(252))
    np.testing.assert_allclose([calm, wild], [0.890870806, 0.296956935], rtol=1e-8)
    np.testing.assert_allclose(out["book_close"]["X"], [0.0, 2 * calm, wild, wild], rtol=1e-9)
    # max_scale caps it
    capped = _fold(t.node("trend", leaf, slot="close_to_close",
                          overlays=[t.vol_target(0.10, lookback=2, max_scale=0.5)]), bars=bars)
    np.testing.assert_allclose(capped["book_close"]["X"], [0.0, 2 * 0.5, wild, wild], rtol=1e-9)


def test_vol_target_on_a_day_node_uses_open_to_close_returns():
    # Opens 100 every day, closes 100, 101, 99, 101: the day returns C/O - 1 are 0, +1 %, -1 %, +1 % (the overnight
    # returns O/C(t-1) - 1 would be 0, 0, +1.0101 %, -0.9901 %). Weight 1, lookback 2, target 0.10: the same scales
    # as above, and the day weight shows at the open only.
    bars = _bars({"X": [100.0, 101.0, 99.0, 101.0]}, open_={"X": [100.0] * 4})
    out = _fold(t.node("gap", t.leaf(_const({"X": 1.0})), slot="day", overlays=[t.vol_target(0.10, lookback=2)]),
                bars=bars)
    calm, swing = 0.1 / (0.01 / math.sqrt(2) * math.sqrt(252)), 0.1 / (0.01 * math.sqrt(2) * math.sqrt(252))
    np.testing.assert_allclose(out["book_open"]["X"].fillna(0.0), [0.0, calm, swing, swing], rtol=1e-9)
    _assert(out["book_close"], "X", [0.0] * 4)


def test_drawdown_brake_from_the_running_peak_and_over_a_window():
    # Equity 1, 1.2, 0.9, 0.96 (closes 100, 120, 90, 96, weight 1); limit 0.5, floor 0.2: scale = 1 - 0.8 * dd/0.5.
    bars = _bars({"X": [100.0, 120.0, 90.0, 96.0]})
    full = _fold(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close",
                        overlays=[t.drawdown_brake(0.5, 0.2, full_history=True)]), bars=bars)
    # running peak 1.2: dd 0.25 -> 0.6; dd 0.2 -> 0.68
    _assert(full["book_close"], "X", [1.0, 1.0, 0.6, 0.68])
    window = _fold(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close",
                          overlays=[t.drawdown_brake(0.5, 0.2, lookback=2)]), bars=bars)
    # peak over the last 2 rows: row 0 unknown (flat); row 2 peak 1.2 -> 0.6; row 3 peak 0.96 (1.2 is older) -> 1
    _assert(window["book_close"], "X", [0.0, 1.0, 0.6, 1.0])


def test_a_model_loss_over_100_percent_holds_the_full_history_brake_at_its_floor():
    # Short 1 while X goes 100 -> 250 (+150 %): the model equity 1 -> 1 - 1.5 = -0.5, then -0.5 * (1 + 0.2) = -0.6.
    # Equity at or below 0 is a full drawdown from then on: scale = floor 0.2, weight -1 * 0.2.
    bars = _bars({"X": [100.0, 250.0, 200.0, 220.0]})
    out = _fold(t.node("core", t.leaf(_const({"X": -1.0})), slot="close_to_close",
                       overlays=[t.drawdown_brake(0.5, 0.2, full_history=True)]), bars=bars)
    _assert(out["book_close"], "X", [-1.0, -0.2, -0.2, -0.2])


def test_a_windowed_brake_holds_a_loss_over_100_percent_only_while_it_is_in_the_window():
    # Short 1 while X goes 100 -> 250 then stays flat: the model returns are 0, -1.5, 0, 0, 0, 0. Lookback 2: rows 1
    # and 2 have the -1.5 in their window (equity rebuilt there reaches -0.5: full drawdown, floor 0.2); from row 3
    # the window holds only flat returns and the brake is off again.
    bars = _bars({"X": [100.0, 250.0, 250.0, 250.0, 250.0, 250.0]}, dates=pd.date_range("2026-01-05", periods=6,
                                                                                         freq="B"))
    window = _fold(t.node("core", t.leaf(_const({"X": -1.0})), slot="close_to_close",
                          overlays=[t.drawdown_brake(0.5, 0.2, lookback=2)]), bars=bars)
    _assert(window["book_close"], "X", [0.0, -0.2, -0.2, -1.0, -1.0, -1.0])
    # through the look-ahead checks: a 150 % loss early in history does not make the short-history check fail
    cache, mats = _panel()
    mats["C"] = mats["C"].copy()
    mats["C"][60:, 0] *= 2.5
    out = _compute([Column(f"{FIXTURES}:SHORT_BRAKE", out="book_close", alias="S")], cache, mats)
    assert (out["S"][62:, 0] < -0.9).all()  # out of the window: near full size again, not held at the floor


# --- event overlays --------------------------------------------------------------------------------------------------


def test_a_hedge_adds_the_hedge_symbol():
    dates = pd.date_range("2026-01-05", periods=5, freq="B")
    moves = np.array([0.0, 0.01, -0.02, 0.03, 0.01])
    hedge_close = 50.0 * np.cumprod(1 + moves)
    x_close = 100.0 * np.cumprod(1 + 2 * moves)  # X moves twice the hedge symbol: beta 2
    bars = _bars({"X": x_close, "H": hedge_close}, dates=dates)
    out = _fold(t.node("trend", t.leaf(_const({"X": 1.0})), slot="close_to_close"), bars=bars,
                event_overlays=[t.hedge("H", lookback=3)])
    _assert(out["book_close"], "X", [1.0] * 5)
    # beta is known from row 3 (three returns): H gets -1.0 * 2 = -2.0; before that, no hedge
    np.testing.assert_allclose(out["book_close"]["H"], [0.0, 0.0, 0.0, -2.0, -2.0], rtol=1e-12, atol=1e-12)
    _assert(out["trend_close"], "H", [0.0] * 5)  # the node alone is not hedged
    # an existing hedge holding counts with beta 1: X 1 (beta 2) and H 0.5 -> H = 0.5 - (2 + 0.5) = -2
    held = _fold(t.node("trend", t.leaf(_const({"X": 1.0, "H": 0.5})), slot="close_to_close"), bars=bars,
                 event_overlays=[t.hedge("H", lookback=3)])
    np.testing.assert_allclose(held["book_close"]["H"], [0.5, 0.5, 0.5, -2.0, -2.0], rtol=1e-12, atol=1e-12)


def test_a_hedge_needs_the_hedge_symbol_in_the_data():
    with pytest.raises(ValueError, match="'SPY'"):
        _fold(t.node("trend", t.leaf(_const({"X": 1.0})), slot="close_to_close"),
              event_overlays=[t.hedge("SPY", lookback=2)])


def test_the_paired_interval_cap_uses_one_scale_and_margin_rates():
    # overnight holding = close_to_close + overnight = X 1, Y 1; requirement 1*1 + 1*0.5 = 1.5 (Y's rate 0.5)
    # day holding = close_to_close + day = X 1, Z 2; requirement 3. Scale = min(1, 1.2/1.5, 1.5/3) = 0.5 everywhere.
    out = _fold(
        t.node("hold", t.leaf(_const({"X": 1.0})), slot="close_to_close"),
        t.node("night", t.leaf(_const({"Y": 1.0})), slot="overnight"),
        t.node("gap", t.leaf(_const({"Z": 2.0})), slot="day"),
        event_overlays=[t.interval_cap(overnight=1.2, day=1.5, margin={"Y": 0.5})],
    )
    _assert(out["book_close"], "X", [0.5] * 4)
    _assert(out["book_close"], "Y", [0.5] * 4)
    _assert(out["book_close"], "Z", [0.0] * 4)
    assert out["book_open"]["X"].isna().all()  # 0.5 at both events: held
    _assert(out["book_open"], "Y", [0.0] * 4)
    _assert(out["book_open"], "Z", [1.0] * 4)
    # with day = 3.0 the overnight cap binds: 1.2 / 1.5 = 0.8 with Y's rate 0.5 (1.2 / 2 = 0.6 at rate 1)
    rated = _fold(
        t.node("hold", t.leaf(_const({"X": 1.0})), slot="close_to_close"),
        t.node("night", t.leaf(_const({"Y": 1.0})), slot="overnight"),
        t.node("gap", t.leaf(_const({"Z": 2.0})), slot="day"),
        event_overlays=[t.interval_cap(overnight=1.2, day=3.0, margin={"Y": 0.5})],
    )
    _assert(rated["book_close"], "X", [0.8] * 4)
    # an interval with no holding is unconstrained: day-only weights keep their size under overnight = 0
    day_only = _fold(t.node("gap", t.leaf(_const({"Z": 0.5})), slot="day"),
                     event_overlays=[t.interval_cap(overnight=0.0, day=1.0)])
    _assert(day_only["book_open"], "Z", [0.5] * 4)
    # under both caps nothing changes (the scale never raises exposure)
    loose = _fold(t.node("hold", t.leaf(_const({"X": 1.0})), slot="close_to_close"),
                  event_overlays=[t.interval_cap(overnight=5.0, day=5.0)])
    _assert(loose["book_close"], "X", [1.0] * 4)


# --- warm-ups and parameters -----------------------------------------------------------------------------------------


def _warmup_tree():
    fast = t.node("fast", t.leaf(_const({"X": 1.0}), warmup=5),
                  overlays=[t.overlay(lambda weights, returns, bars: weights, name="same")])
    slow = t.node("slow", t.leaf(_const({"X": 1.0}), warmup=lambda lookback: lookback, lookback=20),
                  overlays=[t.vol_target(0.1, lookback=10)])
    core = t.node("core", fast, slow, slot="close_to_close", overlays=[t.drawdown_brake(0.1, 0.5, lookback=4)])
    return t.column(t.book(core, event_overlays=[t.hedge("H", lookback=3)]))


def test_warmups_are_summed_along_paths_per_output():
    fn = _warmup_tree()
    # fast: leaf 5 + an overlay of warm-up 0 (+1 return lag) = 6; slow: leaf 20 + vol_target 10 (+1) = 31;
    # core: max(6, 31) + brake 4 (+1) = 36; book: + hedge 3 (+1)
    assert fn.__photontest_column__.warmup() == {
        "book_open": 40, "book_close": 40, "core_open": 36, "core_close": 36,
        "fast_open": 6, "fast_close": 6, "slow_open": 31, "slow_close": 31}
    moved = fn.__photontest_column__.warmup(slow__lookback=30, slow__vol_target__lookback=5)
    assert moved["slow_close"] == 36 and moved["core_close"] == 41 and moved["book_close"] == 45
    assert moved["fast_close"] == 6


def test_parameters_reach_the_leaves_and_overlays_by_node_name():
    seen = []

    def recording(bars, lookback=1):
        seen.append(lookback)
        return pd.DataFrame(1.0, index=bars.C.index, columns=["X"])

    fn = t.column(t.book(t.node("trend", t.leaf(recording, lookback=3), slot="close_to_close",
                                overlays=[t.vol_target(0.1, lookback=2)]),
                         event_overlays=[t.interval_cap(overnight=1.0, day=1.0)]))
    import inspect
    assert list(inspect.signature(fn).parameters) == [
        "bars", "trend__lookback", "trend__vol_target__lookback", "trend__vol_target__max_scale",
        "trend__vol_target__target", "interval_cap__day", "interval_cap__margin", "interval_cap__overnight"]
    fn(_bars(FLAT))
    fn(_bars(FLAT), trend__lookback=7)
    assert seen == [3, 7]
    capped = fn(_bars(FLAT), interval_cap__overnight=0.25, interval_cap__day=0.25)
    assert np.nanmax(capped["book_close"]["X"]) <= 0.25 + 1e-12
    with pytest.raises(TypeError, match="'trend__nope'"):
        fn(_bars(FLAT), trend__nope=1)


# --- structure checks ------------------------------------------------------------------------------------------------


def test_the_tree_refuses_bad_structures():
    leaf = t.leaf(_const({"X": 1.0}))
    with pytest.raises(ValueError, match="different slots"):
        t.book(t.node("mix", t.node("a", leaf, slot="day"), t.node("b", leaf, slot="overnight")))
    with pytest.raises(ValueError, match="inside a 'day' subtree"):
        t.book(t.node("outer", t.node("inner", leaf, slot="overnight"), slot="day"))
    with pytest.raises(ValueError, match="no slot"):
        t.book(t.node("loose", leaf))
    with pytest.raises(ValueError, match="used twice"):
        t.book(t.node("a", leaf, slot="day"), t.node("a", leaf, slot="day"))
    for bad in ("book", "a__b", "_a", "1a"):
        with pytest.raises(ValueError, match="node name"):
            t.book(t.node(bad, leaf, slot="day"))
    with pytest.raises(ValueError, match="slot must be one of"):
        t.node("a", leaf, slot="intraday")
    with pytest.raises(ValueError, match="'a__lookback' is defined twice"):
        t.book(t.node("a", t.leaf(fx.trend, lookback=5), t.leaf(fx.reversal, lookback=5), slot="day"))


def test_a_node_takes_its_childrens_common_slot():
    out = _fold(t.node("outer", t.node("inner", t.leaf(_const({"X": 0.4})), slot="overnight")))
    _assert(out["book_close"], "X", [0.4] * 4)
    _assert(out["outer_open"], "X", [0.0] * 4)


# --- the tree as a script column -------------------------------------------------------------------------------------


def _panel(n: int = 120, symbols=("AAA", "BBB", "CCC"), seed: int = 3, earn: bool = False):
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (n, len(symbols))), axis=0))
    mats = {"O": close * (1 + rng.normal(0.0, 0.002, close.shape)), "H": close * 1.01, "L": close * 0.99,
            "C": close, "V": np.full(close.shape, 1000.0)}
    if earn:
        mats["Earn"] = rng.normal(0.0, 1.0, close.shape)
    return SimpleNamespace(all_dates=dates, symbols=list(symbols)), mats


def _compute(specs, cache, mats):
    loaded = load_feature_providers(normalize_feature_provider_specs({"feature_providers": specs}),
                                    engine_mode="backtest")
    return compute_feature_providers(loaded, cache, mats, engine_mode="backtest", options={})[0]


def test_one_tree_is_computed_once_per_input_set_for_all_its_outputs():
    cache, mats = _panel()
    fx.CALLS.clear()
    out = _compute([Column(f"{FIXTURES}:COUNTED", out=name, alias=f"T_{name}")
                    for name in ("book_open", "book_close", "trend_close")], cache, mats)
    # one full run, then one rerun per altered history: 3 cuts, the future change and the short history
    assert len(fx.CALLS) == 6
    assert set(out) == {"T_book_open", "T_book_close", "T_trend_close"}
    np.testing.assert_array_equal(out["T_book_close"], out["T_trend_close"])
    assert np.isnan(out["T_book_close"][:10]).all() and np.isfinite(out["T_book_close"][10:]).all()
    assert np.isnan(out["T_book_open"]).all()  # close to close only: held through every open
    fx.CALLS.clear()
    _compute([Column(f"{FIXTURES}:COUNTED", out=name, alias=f"Again_{name}")
              for name in ("book_open", "book_close", "trend_close")], cache, mats)
    assert len(fx.CALLS) == 1  # the check pass is remembered (the tree's identity covers its leaves)
    fx.CALLS.clear()
    _compute([Column(f"{FIXTURES}:COUNTED", out="book_close", alias="Fewer")], cache, mats)
    assert len(fx.CALLS) == 1  # a tree's check compares all its outputs, so the same pass holds


def test_a_planted_shift_in_a_leaf_is_caught():
    cache, mats = _panel()
    with pytest.raises(CausalCheckError, match="cut test"):
        _compute([Column(f"{FIXTURES}:PEEK", out="book_close", alias="P")], cache, mats)


def test_a_day_weight_reading_the_open_it_trades_at_is_caught():
    cache, mats = _panel()
    with pytest.raises(CausalCheckError, match="cut test") as info:
        _compute([Column(f"{FIXTURES}:OPEN_LEAK", out="book_open", alias="G")], cache, mats)
    assert info.value.cell["output"] in {"book_open", "gap_open"}


def test_full_history_keeps_an_old_peak_and_the_short_history_check_still_catches_a_bad_part_beside_it():
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:BRAKE", out="book_close", alias="B")], cache, mats)
    assert np.isnan(out["B"][:11]).all() and np.isfinite(out["B"][11:]).all()  # warm-up 10 + 0 (+1 return lag)
    # only book_close is read, but a tree's check compares every output: the bad node's own output is caught
    with pytest.raises(CausalCheckError, match="short-history") as info:
        _compute([Column(f"{FIXTURES}:BRAKE_BESIDE_BAD", out="book_close", alias="Bad")], cache, mats)
    assert info.value.cell["output"] == "bad_close"
    with pytest.raises(CausalCheckError, match="short-history"):
        _compute([Column(f"{FIXTURES}:UNDECLARED_PEAK", out="book_close", alias="U")], cache, mats)


def test_the_check_compares_only_the_outputs_the_run_reads():
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:mean_and_peek", out="mean", alias="M")], cache, mats)  # peek unread: passes
    assert np.isfinite(out["M"][3:]).all()
    causal_check._PASSED.clear()
    with pytest.raises(CausalCheckError, match="output 'peek'"):
        _compute([Column(f"{FIXTURES}:mean_and_peek", out="mean", alias="M"),
                  Column(f"{FIXTURES}:mean_and_peek", out="peek", alias="P", causal_check="on")], cache, mats)
    # an item with the check off does not add its output to the checked ones
    _compute([Column(f"{FIXTURES}:mean_and_peek", out="mean", alias="M"),
              Column(f"{FIXTURES}:mean_and_peek", out="peek", alias="P", causal_check="off")], cache, mats)


def test_a_function_under_two_names_is_checked_as_one():
    cache, mats = _panel()
    with pytest.raises(CausalCheckError, match="output 'peek'"):
        _compute([Column(f"{FIXTURES}:mean_and_peek", out="mean", alias="M"),
                  Column(f"{FIXTURES}:same_mean_and_peek", out="peek", alias="P")], cache, mats)


def test_two_bound_methods_of_one_instance_are_checked_as_one_function():
    cache, mats = _panel()
    with pytest.raises(CausalCheckError, match="output 'peek'"):
        _compute([Column(f"{FIXTURES}:bound_a", out="mean", alias="M"),
                  Column(f"{FIXTURES}:bound_b", out="peek", alias="P")], cache, mats)


def test_an_input_made_by_another_provider_is_refused():
    cache, mats = _panel()
    with pytest.raises(FeatureProviderError, match="input 'Earn' is made by a feature provider"):
        _compute([Column(f"{FIXTURES}:two_means", out="fast", alias="Earn"),
                  Column(f"{FIXTURES}:EARNINGS", out="book_close", alias="E")], cache, mats)


def test_full_history_outputs_are_named_in_the_run_notes():
    specs = normalize_feature_provider_specs({"feature_providers": [
        Column(f"{FIXTURES}:BRAKE", out="book_close", alias="B"),
        Column(f"{FIXTURES}:SAMPLE", out="book_close", alias="S"),
        Column(f"{FIXTURES}:above_first_close", alias="Above")]})
    (note,) = full_history_notes(specs)
    assert "'B'" in note["message"] and "'Above'" in note["message"] and "'S'" not in note["message"]
    cache, mats = _panel()
    _compute([Column(f"{FIXTURES}:above_first_close", alias="Above")], cache, mats)  # declared: passes


def test_declared_inputs_are_read_checked_and_required():
    cache, mats = _panel(earn=True)
    out = _compute([Column(f"{FIXTURES}:EARNINGS", out="book_close", alias="E")], cache, mats)
    np.testing.assert_allclose(out["E"], (mats["Earn"] > 0) / 3.0)
    with pytest.raises(CausalCheckError, match="cut test"):  # inputs are cut and changed like prices
        _compute([Column(f"{FIXTURES}:next_earn", alias="N")], cache, mats)
    with pytest.raises(FeatureProviderError, match="not a declared input"):
        _compute([Column(f"{FIXTURES}:undeclared_input", alias="U", causal_check="off")], cache, mats)
    del mats["Earn"]
    with pytest.raises(FeatureProviderError, match="no column 'Earn'"):
        _compute([Column(f"{FIXTURES}:EARNINGS", out="book_close", alias="E")], cache, mats)


def test_warmup_per_output_masks_each_output():
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:two_means", out="fast", alias="F"),
                    Column(f"{FIXTURES}:two_means", out="slow", alias="S")], cache, mats)
    assert np.isnan(out["F"][:2]).all() and np.isfinite(out["F"][2:]).all()
    assert np.isnan(out["S"][:6]).all() and np.isfinite(out["S"][6:]).all()


def test_tree_parameters_reach_the_leaves_through_column():
    cache, mats = _panel()
    fx.CALLS.clear()
    short = _compute([Column(f"{FIXTURES}:COUNTED", out="book_close", alias="A", trend__lookback=3,
                             causal_check="off")], cache, mats)["A"]
    assert np.isfinite(short[10:]).all()
    default = _compute([Column(f"{FIXTURES}:COUNTED", out="book_close", alias="A", causal_check="off")],
                       cache, mats)["A"]
    assert not np.allclose(short[10:], default[10:])
    with pytest.raises(FeatureProviderError, match="does not take"):
        _compute([Column(f"{FIXTURES}:COUNTED", out="book_close", alias="A", lookback=3)], cache, mats)


def test_the_sample_book_passes_its_checks():
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:SAMPLE", out=name, alias=f"S_{name}")
                    for name in ("book_open", "book_close", "trend_close", "swing_open")], cache, mats)
    assert np.isfinite(out["S_book_close"][30:]).all()
