"""The weights tree (``photontest.tree``): hand-calculated folds on small frames, and the tree as a script column
(computed once, per-output warm-ups, full_history, inputs, the look-ahead checks)."""
from __future__ import annotations

import json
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
    _assert(out["book_open"], "Y", [0.0] * 4)  # and an explicit zero at the open (a missed closing exit retries)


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
    assert out["book_open"]["X"].isna().all()
    assert (out["book_open"].drop(columns="X") == 0.0).all().all()  # flat elsewhere: an explicit zero, no hold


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
    # 2. a leaf's NaN counts as 0 (flatten): Y closes at 0 and opens at 0 on row 1 (a zero stays an explicit zero)
    # 3. ... and a non-zero open equal to the close is NaN (hold)
    _assert(out["book_close"], "Y", [0.0, 0.0, 0.0, 0.0])
    _assert(out["book_open"], "Y", [0.2, 0.0, 0.2, 0.2])
    _assert(out["book_open"], "X", [0.7, 0.7, np.nan, 0.7])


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
    # Opens 100 every day, closes 100, 101, 99, 101. The shares are counted at the close before, so the day returns
    # (C(t) - O(t)) / C(t-1) are 0, +1/100, -1/101, +1/99 (the overnight returns O/C(t-1) - 1 would be 0, 0,
    # -0.9901 %, +1.0101 %). Weight 1, lookback 2, target 0.10; the day weight shows at the open only.
    bars = _bars({"X": [100.0, 101.0, 99.0, 101.0]}, open_={"X": [100.0] * 4})
    out = _fold(t.node("gap", t.leaf(_const({"X": 1.0})), slot="day", overlays=[t.vol_target(0.10, lookback=2)]),
                bars=bars)
    moves = [0.0, 1 / 100, -1 / 101, 1 / 99]
    scales = [0.1 / (abs(b - a) / math.sqrt(2) * math.sqrt(252)) for a, b in zip(moves, moves[1:])]
    np.testing.assert_allclose(out["book_open"]["X"].fillna(0.0), [0.0, *scales], rtol=1e-9)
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


def test_a_leaf_takes_its_column_marks_where_an_argument_is_left_out():
    """The same function reads the same way in ``t.leaf`` and in a script's ``Leaf(...)``."""
    @columns.column("w", warmup=lambda lookback=60: lookback, inputs=("Earn",), full_history=True)
    def marked(bars, lookback=60):
        return bars.C * 0.0

    part = t.leaf(marked, lookback=150)
    assert part.bars_needed({"lookback": 150}) == 150 and part.inputs == ("Earn",) and part.full_history
    own = t.leaf(marked, warmup=5, inputs=(), full_history=False)
    assert own.bars_needed({}) == 5 and own.inputs == () and not own.full_history
    with pytest.raises(ValueError, match="declares 2 outputs"):
        t.leaf(fx.two_means)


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
        "trend__vol_target__target", "interval_cap__day", "interval_cap__margin", "interval_cap__overnight",
        "interval_cap__separate", "trend__weight", "weight"]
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
    for bad in ("book", "a___b", "a__", "_a", "1a"):  # a__b is a nested weights script's node (<part>__<node>)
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
    _compute([Column(f"{FIXTURES}:COUNTED", out=name, alias=f"Default_{name}")
              for name in ("book_open", "book_close", "trend_close")], cache, mats)
    assert len(fx.CALLS) == 1  # backtest default: no look-ahead reruns
    fx.CALLS.clear()
    out = _compute([Column(f"{FIXTURES}:COUNTED", out=name, alias=f"T_{name}", causal_check="on")
                    for name in ("book_open", "book_close", "trend_close")], cache, mats)
    # one full run, then one rerun per altered history: 3 cuts, the future change and the short history
    assert len(fx.CALLS) == 6
    assert set(out) == {"T_book_open", "T_book_close", "T_trend_close"}
    np.testing.assert_array_equal(out["T_book_close"], out["T_trend_close"])
    assert np.isnan(out["T_book_close"][:10]).all() and np.isfinite(out["T_book_close"][10:]).all()
    held = out["T_book_close"] != 0  # close to close only: held through every open, a zero stays explicit
    flat = ~held & np.isfinite(out["T_book_close"])
    assert np.isnan(out["T_book_open"][held]).all() and (out["T_book_open"][flat] == 0).all()
    fx.CALLS.clear()
    _compute([Column(f"{FIXTURES}:COUNTED", out=name, alias=f"Again_{name}", causal_check="on")
              for name in ("book_open", "book_close", "trend_close")], cache, mats)
    assert len(fx.CALLS) == 1  # the check pass is remembered (the tree's identity covers its leaves)
    fx.CALLS.clear()
    _compute([Column(f"{FIXTURES}:COUNTED", out="book_close", alias="Fewer", causal_check="on")], cache, mats)
    assert len(fx.CALLS) == 1  # a tree's check compares all its outputs, so the same pass holds


def test_a_planted_shift_in_a_leaf_is_caught():
    cache, mats = _panel()
    with pytest.raises(CausalCheckError, match="cut test"):
        _compute([Column(f"{FIXTURES}:PEEK", out="book_close", alias="P", causal_check="on")], cache, mats)


def test_a_leak_on_the_days_a_part_trades_only_is_caught():
    """Weights taken at month ends from a leaf that reads the next close, and shares held in between."""
    cache, mats = _panel()
    with pytest.raises(CausalCheckError, match="node 'monthly'.*cut test"):
        _compute([Column(f"{FIXTURES}:MONTHLY_PEEK", out="book_close", alias="M", causal_check="on")], cache, mats)


def test_a_day_weight_reading_the_open_it_trades_at_is_caught():
    cache, mats = _panel()
    with pytest.raises(CausalCheckError, match="cut test") as info:
        _compute([Column(f"{FIXTURES}:OPEN_LEAK", out="book_open", alias="G", causal_check="on")], cache, mats)
    assert info.value.cell["output"] in {"book_open", "gap_open"}


def test_full_history_keeps_an_old_peak_and_the_short_history_check_still_catches_a_bad_part_beside_it():
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:BRAKE", out="book_close", alias="B", causal_check="on")], cache, mats)
    assert np.isnan(out["B"][:11]).all() and np.isfinite(out["B"][11:]).all()  # warm-up 10 + 0 (+1 return lag)
    # only book_close is read, but a tree's check compares every output: the bad node's own output is caught
    with pytest.raises(CausalCheckError, match="short-history") as info:
        _compute([Column(f"{FIXTURES}:BRAKE_BESIDE_BAD", out="book_close", alias="Bad", causal_check="on")],
                 cache, mats)
    assert info.value.cell["output"] in ("bad_open", "bad_close")  # its explicit zeros at the open differ first
    with pytest.raises(CausalCheckError, match="short-history"):
        _compute([Column(f"{FIXTURES}:UNDECLARED_PEAK", out="book_close", alias="U", causal_check="on")], cache, mats)


def test_the_check_compares_only_the_outputs_the_run_reads():
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:mean_and_peek", out="mean", alias="M", causal_check="on")],
                   cache, mats)  # peek unread: passes
    assert np.isfinite(out["M"][3:]).all()
    causal_check._PASSED.clear()
    with pytest.raises(CausalCheckError, match="output 'peek'"):
        _compute([Column(f"{FIXTURES}:mean_and_peek", out="mean", alias="M", causal_check="on"),
                  Column(f"{FIXTURES}:mean_and_peek", out="peek", alias="P", causal_check="on")], cache, mats)
    # an item with the check off (or default) does not add its output to the checked ones
    _compute([Column(f"{FIXTURES}:mean_and_peek", out="mean", alias="M", causal_check="on"),
              Column(f"{FIXTURES}:mean_and_peek", out="peek", alias="P", causal_check="off")], cache, mats)
    causal_check._PASSED.clear()
    _compute([Column(f"{FIXTURES}:mean_and_peek", out="mean", alias="M", causal_check="on"),
              Column(f"{FIXTURES}:mean_and_peek", out="peek", alias="P")], cache, mats)


def test_a_function_under_two_names_is_checked_as_one():
    cache, mats = _panel()
    with pytest.raises(CausalCheckError, match="output 'peek'"):
        _compute([Column(f"{FIXTURES}:mean_and_peek", out="mean", alias="M", causal_check="on"),
                  Column(f"{FIXTURES}:same_mean_and_peek", out="peek", alias="P", causal_check="on")], cache, mats)


def test_two_bound_methods_of_one_instance_are_checked_as_one_function():
    cache, mats = _panel()
    with pytest.raises(CausalCheckError, match="output 'peek'"):
        _compute([Column(f"{FIXTURES}:bound_a", out="mean", alias="M", causal_check="on"),
                  Column(f"{FIXTURES}:bound_b", out="peek", alias="P", causal_check="on")], cache, mats)


def test_an_input_made_by_another_provider_is_refused():
    cache, mats = _panel()
    with pytest.raises(FeatureProviderError, match="input 'Earn' is made by a feature provider"):
        _compute([Column(f"{FIXTURES}:two_means", out="fast", alias="Earn"),
                  Column(f"{FIXTURES}:EARNINGS", out="book_close", alias="E")], cache, mats)


def test_full_history_outputs_are_named_in_the_run_notes():
    default_specs = normalize_feature_provider_specs({"feature_providers": [
        Column(f"{FIXTURES}:BRAKE", out="book_close", alias="B"),
        Column(f"{FIXTURES}:above_first_close", alias="Above")]})
    assert full_history_notes(default_specs) == []  # default off: no check skipped
    column = Column(f"{FIXTURES}:above_first_close", alias="Above")
    audit = normalize_feature_provider_specs({"feature_providers": [column], "learn_audit": {}})
    assert "'Above'" in full_history_notes(audit)[0]["message"]
    assert column["config"]["causal_check"] is None  # an audit must not turn checks on for later backtests
    specs = normalize_feature_provider_specs({"feature_providers": [
        Column(f"{FIXTURES}:BRAKE", out="book_close", alias="B", causal_check="on"),
        Column(f"{FIXTURES}:SAMPLE", out="book_close", alias="S", causal_check="on"),
        Column(f"{FIXTURES}:above_first_close", alias="Above", causal_check="on")]})
    (note,) = full_history_notes(specs)
    assert "'B'" in note["message"] and "'Above'" in note["message"] and "'S'" not in note["message"]
    cache, mats = _panel()
    _compute([Column(f"{FIXTURES}:above_first_close", alias="Above", causal_check="on")], cache, mats)  # passes


def test_declared_inputs_are_read_checked_and_required():
    cache, mats = _panel(earn=True)
    out = _compute([Column(f"{FIXTURES}:EARNINGS", out="book_close", alias="E", causal_check="on")], cache, mats)
    np.testing.assert_allclose(out["E"], (mats["Earn"] > 0) / 3.0)
    with pytest.raises(CausalCheckError, match="cut test"):  # inputs are cut and changed like prices
        _compute([Column(f"{FIXTURES}:next_earn", alias="N", causal_check="on")], cache, mats)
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
    out = _compute([Column(f"{FIXTURES}:SAMPLE", out=name, alias=f"S_{name}", causal_check="on")
                    for name in ("book_open", "book_close", "trend_close", "swing_open")], cache, mats)
    assert np.isfinite(out["S_book_close"][30:]).all()


# --- live: the continuing book, the per-node hold, the logged rows (stage 2) -----------------------------------------


def _failing(name):
    def part(*args, **kwargs):
        raise RuntimeError(f"{name} failed")
    part.__name__ = name
    return part


def _live(held=None, force=None, has=lambda name: True):
    from photontest.tree._live import Hold

    return Hold(held=held or {}, has=has, force=force)


def test_the_continuing_book_is_the_event_overlays_on_the_close_to_close_slot_alone_in_a_live_full_run_only():
    # hold 0.8 X (close_to_close), night 0.6 Y (overnight); cap 1.0 overnight: the book scales by 1/1.4, the
    # continuing book alone needs 0.8, so it keeps 0.8. Backtests and look-ahead reruns do not make it: the event
    # overlays run once there.
    from photontest.tree._book import FOLD, FoldSettings

    calls = []

    def counted(slots, bars):
        calls.append(1)
        return dict(slots)

    tree = t.book(t.node("hold", t.leaf(_const({"X": 0.8})), slot="close_to_close"),
                  t.node("night", t.leaf(_const({"Y": 0.6})), slot="overnight"),
                  event_overlays=[t.overlay(counted), t.interval_cap(overnight=1.0, day=1.0)])
    for live, made in ((None, False), (_live(force=frozenset()), False), (_live(), True)):
        calls.clear()
        token = FOLD.set(FoldSettings(live=live))
        try:
            out = t.column(tree)(_bars(FLAT))
        finally:
            FOLD.reset(token)
        _assert(out["book_close"], "X", [0.8 / 1.4] * 4)
        assert "book_continuing" not in out and len(calls) == 1 + made
        assert live is None or (live.continuing is not None) is made
    _assert(live.continuing, "X", [0.8] * 4)
    _assert(live.continuing, "Y", [0.0] * 4)


def test_a_failed_parent_overlay_holds_only_the_parent_and_its_child_still_computes():
    from photontest.tree._book import FOLD, FoldSettings, _fold as fold

    tree = t.book(t.node("parent", t.node("child", t.leaf(_const({"X": 0.5}))), slot="close_to_close",
                         overlays=[t.overlay(_failing("brake"))]),
                  t.node("other", t.leaf(_const({"Y": 0.2})), slot="close_to_close"))
    live = _live(held={"parent": (["X", "Y"], [0.3, None])})
    token = FOLD.set(FoldSettings(live=live))
    try:
        out = fold(tree, _bars(FLAT), {})
    finally:
        FOLD.reset(token)
    assert set(live.failed) == {"parent"} and "brake failed" in live.failed["parent"]
    _assert(out["child_close"], "X", [0.5] * 4)  # the child computed
    _assert(out["book_close"], "X", [0.3] * 4)  # the parent's held row on every row
    _assert(out["book_close"], "Y", [0.2] * 4)  # the sibling computed
    with pytest.raises(RuntimeError, match="brake failed"):  # no hold outside a live step: it raises as always
        fold(tree, _bars(FLAT), {})


def test_a_held_node_is_not_run_in_a_rerun_and_a_new_failure_there_raises():
    from photontest.tree._book import FOLD, FoldSettings, _fold as fold

    tree = t.book(t.node("a", t.leaf(_failing("leaf_a")), slot="close_to_close"),
                  t.node("b", t.leaf(_failing("leaf_b")), slot="day"))
    token = FOLD.set(FoldSettings(live=_live(force=frozenset({"a"}))))
    try:
        with pytest.raises(RuntimeError, match="leaf_b failed"):
            fold(tree, _bars(FLAT), {})
    finally:
        FOLD.reset(token)


def test_an_infinite_weight_is_an_error_of_its_part_and_holds_the_node_in_live():
    """It became a zero target, which closed the holding. Inside a leaf's warm-up it is not used, so it is no error;
    a missing weight still counts as 0."""
    from photontest.tree._book import FOLD, FoldSettings, _fold as fold

    spike = _const({"X": [0.5, np.inf, 0.5, 0.5], "Y": [np.nan, 0.1, 0.1, 0.1]})
    tree = t.book(t.node("a", t.leaf(spike), slot="close_to_close"))
    with pytest.raises(ValueError, match="of node 'a': an infinite weight for X on 2026-01-06"):
        fold(tree, _bars(FLAT), {})
    live = _live(held={"a": (["X", "Y"], [0.3, 0.0])})
    token = FOLD.set(FoldSettings(live=live))
    try:
        out = fold(tree, _bars(FLAT), {})
    finally:
        FOLD.reset(token)
    assert "infinite weight" in live.failed["a"]
    _assert(out["book_close"], "X", [0.3] * 4)
    late = fold(t.book(t.node("a", t.leaf(spike, warmup=2), slot="close_to_close")), _bars(FLAT), {})
    _assert(late["book_close"], "X", [0.0, 0.0, 0.5, 0.5])
    blown = t.overlay(lambda weights, returns, bars: weights / 0.0, name="blown")
    with pytest.raises(ValueError, match="overlay 'blown' of node 'a': an infinite weight for X"):
        fold(t.book(t.node("a", t.leaf(_const({"X": 0.5})), slot="day", overlays=[blown])), _bars(FLAT), {})


def test_a_missing_input_holds_its_node_without_reading_it():
    from photontest.tree._book import FOLD, FoldSettings, _fold as fold

    read = []

    def leaf(bars):
        read.append(1)
        return bars["Earn"]

    tree = t.book(t.node("e", t.leaf(leaf, inputs="Earn"), slot="close_to_close"))
    live = _live(has=lambda name: False)
    token = FOLD.set(FoldSettings(live=live))
    try:
        out = fold(tree, _bars(FLAT), {})
    finally:
        FOLD.reset(token)
    assert read == [] and "'Earn' is not loaded" in live.failed["e"]
    _assert(out["book_close"], "X", [0.0] * 4)  # never good: adds nothing


def test_logged_rows_replace_the_traded_targets_and_a_failed_fold_gives_the_continuing_book():
    from photontest.tree._live import _weights_given

    index, names = DATES, ["X", "Y"]
    outputs = ("book_open", "book_close")
    full = {name: np.full((4, 2), 0.5) for name in outputs}
    blocks = [
        {"key": "k", "event": "close", "row": DATES[2].isoformat(), "symbols": ["Y", "X"], "book": [0.1, 0.2],
         "continuing": [0.0, 0.2], "nodes": {}, "reduce_only": False},
        {"key": "k", "event": "close", "row": DATES[3].isoformat(), "symbols": ["X"], "book": [0.4],
         "continuing": [0.3], "nodes": {}, "reduce_only": False},
    ]
    hold = _live()
    hold.continuing = np.full((4, 2), 0.5)
    given, block = _weights_given("k", "open", full, None, hold, blocks, outputs, index, names)
    np.testing.assert_allclose(given["book_close"][2], [0.2, 0.1])
    np.testing.assert_allclose(given["book_close"][3], [0.4, np.nan])  # Y was not in the block: no decision
    np.testing.assert_allclose(given["book_open"][3], [0.5, 0.5])  # the open of the last row is new
    assert block["event"] == "open" and block["book"] == [0.5, 0.5] and not block["reduce_only"]
    given, block = _weights_given("k", "open", None, "boom", hold, blocks, outputs, index, names)
    np.testing.assert_allclose(given["book_open"][3], [0.3, np.nan])  # the newest continuing book
    np.testing.assert_allclose(given["book_close"][3], [0.4, np.nan])  # the traded close target stays
    assert np.isnan(given["book_open"][1]).all()  # nothing else is known
    assert block["reduce_only"] and block["failed"] == "boom" and block["continuing"] == [0.3, None]
    given, block = _weights_given("k", "close", None, "boom", hold, [], outputs, index, names)
    assert np.isnan(given["book_close"]).all() and block["reduce_only"]  # nothing logged yet: no decision
    # The fold's open is missing on row 2 ("equal to the fold's close", 0.5): against the traded close (X 0.2,
    # Y 0.1) it is 0.5, so it trades; where the traded close is 0.5 it is held.
    full["book_open"][2] = np.nan
    blocks[0]["book"] = [0.1, 0.5]
    given, _ = _weights_given("k", "open", full, None, hold, blocks, outputs, index, names)
    np.testing.assert_allclose(given["book_open"][2], [np.nan, 0.5])


def test_a_held_row_starts_at_each_symbols_first_bar_so_the_check_sees_no_false_leak():
    """Live: node ``held`` fails and holds its logged row (AAA 0.5, NEW 0.5); NEW is listed on row 110. The held row
    counts from each symbol's first bar, as a computed node's row does, so the gross cap's scale before row 110 does
    not count NEW, and the look-ahead check (whose cut reruns do not know NEW yet) passes: the fold does not fail."""
    cache, mats = _panel(symbols=("AAA", "BBB", "NEW"))
    for key in ("O", "H", "L", "C"):
        mats[key][:110, 2] = np.nan
    target = f"{FIXTURES}:HELD_LATE"
    resolved = columns._resolved_params(columns._resolve("", target)[0], {}, "", target)
    block = {"key": f"{target}|{json.dumps(dict(resolved), sort_keys=True, default=repr)}", "event": "open",
             "row": "2000-01-03T00:00:00",
             "symbols": ["AAA", "BBB", "NEW"], "book": [None] * 3, "continuing": [None] * 3,
             "nodes": {"held": [0.5, 0.0, 0.5]}, "reduce_only": False}
    loaded = load_feature_providers(normalize_feature_provider_specs({"feature_providers": [
        Column(f"{FIXTURES}:HELD_LATE", out="book_close", alias="HeldLate")]}), engine_mode="backtest")
    out = compute_feature_providers(loaded, cache, mats, engine_mode="backtest", options={"weights_log": [block]})[0]
    np.testing.assert_allclose(out["HeldLate"][100], [0.5 / 1.1, 0.6 / 1.1, np.nan], rtol=1e-6)  # NEW not listed yet
    np.testing.assert_allclose(out["HeldLate"][115], [0.5 / 1.6, 0.6 / 1.6, 0.5 / 1.6], rtol=1e-6)


def test_a_symbol_listed_late_waits_for_its_leaf_only_not_for_the_books_longest_warmup():
    """The book's warm-up (leaf 5 + hedge 61) counts rows of the panel. A symbol listed on row 100 trades once its leaf
    knows it; before, the book left it out until it had 66 own bars, while the hedge and the caps counted it."""
    cache, mats = _panel(n=200, symbols=("AAA", "BBB", "CCC", "NEW"))
    for key in ("O", "H", "L", "C"):
        mats[key][:100, 3] = np.nan
    specs = [Column(f"{FIXTURES}:SHORT_LEAF_HEDGED", out=name, alias=name, causal_check="on")
             for name in ("book_close", "rev_close")]
    out = _compute(specs, cache, mats)
    assert np.isnan(out["book_close"][:66]).all() and np.isfinite(out["book_close"][66, :3]).all()
    assert np.isnan(out["book_close"][:100, 3]).all() and (out["book_close"][100:105, 3] == 0).all()
    np.testing.assert_allclose(out["book_close"][105:, 3], out["rev_close"][105:, 3])
    assert (out["book_close"][105:125, 3] != 0).any()


@pytest.mark.parametrize("book", ["LATE_REFERENCE", "LATE_HEDGE"])
def test_a_reference_symbol_listed_after_a_cut_date_passes_the_look_ahead_check(book):
    """NEW, the hedge and gate symbol, lists on row 170 of 200: in the check's run cut in the middle it is not known
    yet, so the blocks do what they do on those rows of the full run (no hedge, scale 1). A symbol the data never has
    is still refused by name."""
    cache, mats = _panel(n=200, symbols=("AAA", "BBB", "CCC", "NEW"))
    for key in ("O", "H", "L", "C"):
        mats[key][:170, 3] = np.nan
    specs = [Column(f"{FIXTURES}:{book}", out=name, alias=name, causal_check="on")
             for name in ("book_open", "book_close")]
    out = _compute(specs, cache, mats)
    assert (np.nan_to_num(out["book_close"][185:, 3]) != 0).any()  # hedged once known
    cache.symbols[3] = "OTHER"
    with pytest.raises(FeatureProviderError, match="no prices for 'NEW'"):
        _compute(specs, cache, mats)


def test_a_logged_row_of_this_event_keeps_its_target_and_flag_and_a_zero_open_stays():
    from photontest.tree._live import _weights_given

    index, names, hold = DATES, ["X", "Y"], _live()
    hold.continuing = np.full((4, 2), 0.5)
    outputs = ("book_open", "book_close")
    full = {name: np.full((4, 2), 0.5) for name in outputs}
    # A replayed open whose row is logged healthy: a fold failing now adds no flag, the logged target stands; a
    # logged flag stays on a healthy replay.
    opened = [{"key": "k", "event": "open", "row": DATES[3].isoformat(), "symbols": ["X", "Y"], "book": [0.2, None],
               "continuing": [0.1, 0.0], "nodes": {}, "reduce_only": False}]
    given, block = _weights_given("k", "open", None, "boom", hold, opened, outputs, index, names)
    assert not block["reduce_only"] and block["failed"] == "boom"
    np.testing.assert_allclose(given["book_open"][3], [0.2, np.nan])
    opened[0]["reduce_only"] = True
    assert _weights_given("k", "open", full, None, hold, opened, outputs, index, names)[1]["reduce_only"]
    # A second close of one session on the same row: the earlier close's targets stand for every symbol (a new signal
    # waits for the next open), and its flag with them.
    closed = [{"key": "k", "event": "close", "row": DATES[3].isoformat(), "symbols": ["X", "Y"], "book": [0.2, 0.3],
               "continuing": [0.1, 0.0], "nodes": {}, "reduce_only": True}]
    given, block = _weights_given("k", "close", full, None, hold, closed, outputs, index, names)
    np.testing.assert_allclose(given["book_close"][3], [0.2, 0.3])
    assert block["book"] == [0.2, 0.3] and block["reduce_only"]
    # An open of zero against a traded close of zero stays an explicit zero (a missed closing exit is retried); a
    # non-zero open equal to the traded close holds.
    full["book_open"][2] = [0.0, np.nan]
    traded = [{"key": "k", "event": "close", "row": DATES[2].isoformat(), "symbols": ["X", "Y"], "book": [0.0, 0.5],
               "continuing": [0.0, 0.0], "nodes": {}, "reduce_only": False}]
    given, _ = _weights_given("k", "open", full, None, hold, traded, outputs, index, names)
    np.testing.assert_allclose(given["book_open"][2], [0.0, np.nan])
