"""The weights-tree library (``photontest.tree``): each block on small frames against a hand calculation, its refusals
by name, combiners that read the bars, and one book of every block through the look-ahead checks."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest import causal_check, columns
from photontest import tree as t
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV, Column
from photontest.feature_providers import compute_feature_providers, load_feature_providers, \
    normalize_feature_provider_specs
from tests.engine_default_fixtures import real_engine_default  # noqa: F401  (a fixture)

FIXTURES = "tests.weight_tree_fixtures"
WEEK = pd.date_range("2026-01-05", periods=5, freq="B")  # Monday to Friday


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())
    causal_check._PASSED.clear()
    yield
    causal_check._PASSED.clear()


def _bars(close: dict, open_: dict | None = None, high: dict | None = None, low: dict | None = None,
          dates=WEEK, **inputs) -> SimpleNamespace:
    c = pd.DataFrame(close, index=dates[: len(next(iter(close.values())))], dtype=float)
    frame = lambda values: c.copy() if values is None else pd.DataFrame(values, index=c.index, dtype=float)
    return _Bars(inputs, C=c, O=frame(open_), H=frame(high), L=frame(low))


class _Bars(SimpleNamespace):
    """Prices as attributes, declared inputs by ``bars["Name"]``."""

    def __init__(self, inputs, **frames):
        super().__init__(**frames)
        self._inputs = inputs

    def __getitem__(self, key):
        return self._inputs[key]


def _const(weights: dict):
    def leaf(bars):
        return pd.DataFrame(weights, index=bars.C.index, dtype=float)
    return leaf


def _book(*nodes, bars, event_overlays=(), **params):
    return t.column(t.book(*nodes, event_overlays=event_overlays))(bars, **params)


def _close(values) -> np.ndarray:
    return 100.0 * np.cumprod(1.0 + np.asarray(values, dtype=float))


FLAT = {"X": [100.0] * 5, "Y": [50.0] * 5, "Z": [20.0] * 5, "H": [10.0] * 5}


def _near(actual, expected) -> None:
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), rtol=1e-12,
                               atol=1e-14)


# --- combiners -------------------------------------------------------------------------------------------------------


def _prices_combiner(children, weights, bars, lean=1.0):
    """Children summed, then each row times the share of symbols above their first close (reads the bars)."""
    up = (bars.C > bars.C.iloc[0]).mean(axis=1) * float(lean)
    return t.weighted_sum(children, weights).mul(up, axis=0)


def test_a_combiner_that_names_bars_gets_them_with_its_warmup_inputs_and_full_history():
    bars = _bars({"X": [10.0, 11.0, 9.0, 12.0, 12.0], "Y": [10.0, 12.0, 11.0, 9.0, 13.0]})
    combine = t.overlay(_prices_combiner, warmup=3, inputs=("Flag",), full_history=True, lean=0.5)
    node = t.node("core", t.leaf(_const({"X": 1.0})), t.leaf(_const({"Y": 1.0})), slot="close_to_close",
                  combine=combine)
    out = _book(node, bars=bars)
    # share above the first close: 0, 1, 0.5, 0.5, 1 (times lean 0.5)
    _near(out["book_close"]["X"], [0.0, 0.5, 0.25, 0.25, 0.5])
    info = t.column(t.book(node)).__photontest_column__
    assert info.warmup()["core_close"] == 3 and info.inputs == ("Flag",) and "core_close" in info.full_history
    # params given at the node keep the combiner's marks
    kept = t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close", combine=combine, lean=1.0)
    assert kept.combine.inputs == ("Flag",) and kept.combine.warmup == 3 and dict(kept.combine.params)["lean"] == 1.0


def test_priority_tiers_add_equal_numbers_and_run_from_the_highest():
    # tiers [1, 2, 2]: tier 2 = Y 0.6 + Z 0.6 = gross 1.2 (> budget 1.0) -> scale 1/1.2; remaining 0 -> X gets 0
    leaves = [t.leaf(_const({"X": 0.5})), t.leaf(_const({"Y": 0.6})), t.leaf(_const({"Z": 0.6}))]
    out = _book(t.node("core", *leaves, slot="close_to_close", combine=t.priority(1.0, tiers=[1, 2, 2])),
                bars=_bars(FLAT))
    _near(out["book_close"]["X"], [0.0] * 5)
    _near(out["book_close"]["Y"], [0.5] * 5)
    # one tier for all is a capped sum: gross 1.7 scaled to 1.0
    capped = _book(t.node("core", *leaves, slot="close_to_close", combine=t.priority(1.0, tiers=[0, 0, 0])),
                   bars=_bars(FLAT))
    _near(capped["book_close"]["X"], [0.5 / 1.7] * 5)
    with pytest.raises(ValueError, match="tiers has 2 numbers for 3 children"):
        _book(t.node("core", *leaves, slot="close_to_close", combine=t.priority(1.0, tiers=[1, 2])), bars=_bars(FLAT))


# --- node overlays ---------------------------------------------------------------------------------------------------


def test_gross_cap_scale_and_weekday_scale():
    leaf = t.leaf(_const({"X": 1.2, "Y": -0.6}))
    out = _book(t.node("core", leaf, slot="close_to_close", overlays=[t.gross_cap(1.2)]), bars=_bars(FLAT))
    _near(out["book_close"]["X"], [0.8] * 5)  # gross 1.8 -> times 1.2 / 1.8
    _near(out["book_close"]["Y"], [-0.4] * 5)
    loose = _book(t.node("core", leaf, slot="close_to_close", overlays=[t.gross_cap(2.0)]), bars=_bars(FLAT))
    _near(loose["book_close"]["X"], [1.2] * 5)
    sized = _book(t.node("core", leaf, slot="close_to_close", overlays=[t.scale(0.5)]), bars=_bars(FLAT),
                  core__scale__factor=0.25)
    _near(sized["book_close"]["X"], [0.3] * 5)
    friday = _book(t.node("core", leaf, slot="close_to_close", overlays=[t.weekday_scale({"Fri": 0.9, "mon": 0.5})]),
                   bars=_bars(FLAT))
    _near(friday["book_close"]["X"], [0.6, 1.2, 1.2, 1.2, 1.08])


def test_vol_ratio_scales_by_long_over_blended_volatility():
    moves = [0.0, 0.01, -0.02, 0.03, 0.01, -0.04, 0.02, 0.0]
    dates = pd.date_range("2026-01-05", periods=len(moves), freq="B")
    bars = _bars({"X": _close(moves)}, dates=dates)
    out = _book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close",
                       overlays=[t.vol_ratio(short=2, long=4, short_weight=0.5, min_scale=0.5, max_scale=1.5)]),
                bars=bars)
    # model returns: row 0 is 0, then the moves; std over 2 rows needs 2, over 4 rows needs max(2, 4 // 3) = 2
    returns = pd.Series([0.0] + moves[1:], index=dates)
    short, long = returns.rolling(2, min_periods=2).std(), returns.rolling(4, min_periods=2).std()
    expected = (long / (0.5 * short + 0.5 * long)).fillna(1.0).clip(0.5, 1.5)
    _near(out["book_close"]["X"], expected)
    assert expected.iloc[0] == 1.0 and (expected.iloc[1:] != 1.0).any()


def test_dispersion_scale_cuts_when_the_spread_z_score_is_high():
    rng = np.random.default_rng(4)
    calm = rng.normal(0.0, 0.001, (10, 3))
    wild = calm.copy()
    wild[-1] = [0.05, -0.05, 0.0]  # the assets move apart on the last row
    dates = pd.date_range("2026-01-05", periods=10, freq="B")
    closes = {name: 100.0 * np.cumprod(1 + wild[:, i]) for i, name in enumerate(("A", "B", "C"))}
    bars = _bars({**closes, "X": [10.0] * 10}, dates=dates)
    out = _book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close",
                       overlays=[t.dispersion_scale(["A", "B", "C"], period=2, threshold=1.0, strength=2.0,
                                                    window=6)]), bars=bars)
    spread = pd.DataFrame(closes, index=dates).pct_change().std(axis=1).rolling(2, min_periods=1).mean()
    mean, std = spread.rolling(6, min_periods=2).mean(), spread.rolling(6, min_periods=2).std()
    z = (spread - mean) / std
    expected = np.where(z > 1.0, 1.0 / (2.0 * z), 1.0)
    assert expected[-1] < 1.0
    _near(out["book_close"]["X"], expected)
    with pytest.raises(ValueError, match="no prices for 'D'"):
        _book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close",
                     overlays=[t.dispersion_scale(["A", "D"])]), bars=bars)


def test_atr_gate_averages_its_rules_on_the_range_ratio():
    close = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    high = [10.5, 10.5, 10.5, 10.5, 12.0, 10.5]
    low = [9.5, 9.5, 9.5, 9.5, 9.5, 9.5]
    dates = pd.date_range("2026-01-05", periods=6, freq="B")
    bars = _bars({"S": close, "X": close}, high={"S": high, "X": high}, low={"S": low, "X": low}, dates=dates)
    out = _book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close",
                       overlays=[t.atr_gate("S", short=1, long=4, rules=[[1.5, 0.5], [2.0, 0.2]])]), bars=bars)
    # true range 1, 1, 1, 1, 2.5, 1; ATR(1) / ATR(4, at least 2): -, 1, 1, 1, 2.5 / 1.375 = 1.818, 1 / 1.375
    # rule 1 (above 1.5 -> 0.5) fires on row 4 only, rule 2 never: scale (0.5 + 1) / 2 = 0.75 there
    _near(out["book_close"]["X"], [1.0, 1.0, 1.0, 1.0, 0.75, 1.0])


# --- event overlays --------------------------------------------------------------------------------------------------


def _hedge_bars():
    moves = np.array([0.0, 0.01, -0.02, 0.03, 0.01, -0.01])
    dates = pd.date_range("2026-01-05", periods=len(moves), freq="B")
    return _bars({"X": 100.0 * np.cumprod(1 + 2 * moves), "H": 50.0 * np.cumprod(1 + moves)}, dates=dates), moves


def test_a_hedge_with_a_threshold_keeps_the_beta_exposure_in_its_band():
    bars, moves = _hedge_bars()
    node = t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close")
    out = _book(node, bars=bars, event_overlays=[t.hedge("H", lookback=3, threshold=0.01, vol_lookbacks=[3],
                                                         vol_weights=[1.0])])
    # beta 2 from row 3: exposure 2; vol = std of the last 3 hedge moves; band = 0.01 / vol; hedge = -(2 - band)
    vol = pd.Series(moves).rolling(3, min_periods=2).std().to_numpy()
    band = 0.01 / vol
    expected = [0.0, 0.0, 0.0] + [-(2.0 - b) if b < 2.0 else 0.0 for b in band[3:]]
    assert any(value < 0 for value in expected)
    _near(out["book_close"]["H"], expected)
    _near(out["book_close"]["X"], [1.0] * 6)
    # the long exposure is outside a "short" hedge's side: no hedge
    short = _book(node, bars=bars, event_overlays=[t.hedge("H", lookback=3, threshold=0.01, side="short",
                                                           vol_lookbacks=[3], vol_weights=[1.0])])
    _near(short["book_close"]["H"], [0.0] * 6)
    # threshold 0 is full beta neutral, as before
    full = _book(node, bars=bars, event_overlays=[t.hedge("H", lookback=3)])
    _near(full["book_close"]["H"], [0.0, 0.0, 0.0, -2.0, -2.0, -2.0])


def test_a_default_hedge_keeps_every_other_symbol_in_its_slot():
    bars, _ = _hedge_bars()
    zero = pd.DataFrame(0.0, index=bars.C.index, columns=["X", "H"])
    slots = {"close_to_close": zero.assign(X=0.6), "overnight": zero.assign(X=-0.2), "day": zero.assign(X=0.2)}
    part = t.hedge("H", lookback=3)
    out = part.fn(slots, bars, **dict(part.params))
    # each slot hedged on its own (beta 2 from row 3): X stays 0.6 / -0.2 / 0.2, H gets -2 w in each slot
    for name, weight in (("close_to_close", 0.6), ("overnight", -0.2), ("day", 0.2)):
        _near(out[name]["X"], [weight] * 6)
        _near(out[name]["H"], [0.0, 0.0, 0.0] + [-2.0 * weight] * 3)


def test_a_dated_drawdown_ladder_reads_bars_with_a_time_zone():
    x = [100.0, 80.0, 85.0, 76.0, 72.0, 73.0]
    dates = pd.date_range("2026-01-05 16:00", periods=6, freq="B", tz="America/New_York")
    bars = _bars({"X": x}, open_={"X": [100.0] + x[:-1]}, dates=dates)
    ladder = t.drawdown_ladder(triggers=[0.05, 0.12], sizes=[0.5, 0.25], buffer=0.02, start="2026-01-07")
    out = _book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close"), bars=bars, event_overlays=[ladder])
    # the start is the first bar on or after midnight of the 7th in the bars' zone: Wed 16:00, as without a zone
    _near(out["book_close"]["X"], [1.0, 1.0, 1.0, 0.5, 0.25, 0.25])


def test_interval_cap_separate_scales_each_holding_on_its_own():
    out = _book(
        t.node("hold", t.leaf(_const({"X": 1.0})), slot="close_to_close"),
        t.node("night", t.leaf(_const({"Y": 1.0})), slot="overnight"),
        t.node("gap", t.leaf(_const({"Z": 2.0})), slot="day"),
        bars=_bars(FLAT), event_overlays=[t.interval_cap(overnight=1.2, day=1.5, margin={"Y": 0.5}, separate=True)],
    )
    # overnight need 1 + 0.5 = 1.5 -> x0.8; day need 1 + 2 = 3 -> x0.5
    _near(out["book_close"]["X"], [0.8] * 5)
    _near(out["book_close"]["Y"], [0.8] * 5)
    _near(out["book_open"]["X"], [0.5] * 5)
    _near(out["book_open"]["Z"], [1.0] * 5)


def test_symbol_caps_cap_each_event_by_class():
    leaf = t.leaf(_const({"X": 0.5, "Y": -0.5, "Z": 0.9, "H": 0.3}))
    caps = t.symbol_caps(long=0.2, short=0.1, classes={"funds": {"symbols": ["Z", "NOPE"], "long": 0.6},
                                                       "banned": {"symbols": ["H"], "long": 0.0, "short": 0.0}})
    out = _book(t.node("core", leaf, slot="close_to_close"), bars=_bars(FLAT), event_overlays=[caps])
    for symbol, value in (("X", 0.2), ("Y", -0.1), ("Z", 0.6), ("H", 0.0)):
        _near(out["book_close"][symbol], [value] * 5)
    with pytest.raises(ValueError, match="'Z' is in classes 'a' and 'b'"):
        t.symbol_caps(classes={"a": {"symbols": ["Z"]}, "b": {"symbols": ["Z"]}})


def test_pair_netting_holds_only_the_net():
    out = _book(t.node("core", t.leaf(_const({"X": 0.3, "Y": 0.1, "Z": 0.2})), slot="close_to_close"),
                bars=_bars(FLAT), event_overlays=[t.pair_netting([["X", "Y"], ["H", "Z"]])])
    for symbol, value in (("X", 0.2), ("Y", 0.0), ("H", 0.0), ("Z", 0.2)):
        _near(out["book_close"][symbol], [value] * 5)


def test_min_change_keeps_the_last_taken_row_per_slot():
    x = [0.10, 0.104, 0.12, 0.121, 0.30]
    y = [0.20, 0.20, 0.20, 0.30, 0.30]
    out = _book(t.node("core", t.leaf(_const({"X": x, "Y": y})), slot="close_to_close"), bars=_bars(FLAT),
                event_overlays=[t.min_change(absolute=0.005, relative=0.15)])
    # row 1: X moves 0.004 < 0.005: keep row 0. Row 2: X 0.02 (20 %): take. Row 3: X 0.001 no, Y 0.1 (50 %): take all.
    _near(out["book_close"]["X"], [0.10, 0.10, 0.12, 0.121, 0.30])
    _near(out["book_close"]["Y"], [0.20, 0.20, 0.20, 0.30, 0.30])


def test_event_window_cuts_near_each_symbols_event_date():
    def day(text):
        return float((pd.Timestamp(text) - pd.Timestamp("1970-01-01")).days)
    dates = pd.date_range("2026-01-05", periods=8, freq="B")  # Mon 5th to Wed 14th
    events = pd.DataFrame({"X": [day("2026-01-09")] * 8, "Y": [day("2026-01-16")] * 8, "Z": np.nan}, index=dates)
    bars = _bars({name: [10.0] * 8 for name in ("X", "Y", "Z")}, dates=dates, Earn=events)
    out = _book(t.node("core", t.leaf(_const({"X": 1.0, "Y": 1.0, "Z": 1.0})), slot="close_to_close"), bars=bars,
                event_overlays=[t.event_window("Earn", days_before=2, days_after=1, scale=0.5, symbols={"Y": 0.25})])
    # X's report Fri 9th: rows Wed 7th to Mon 12th (2 business days before, 1 after); Y's Fri 16th: from Wed 14th
    _near(out["book_close"]["X"], [1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0])
    _near(out["book_close"]["Y"], [1.0] * 7 + [0.25])
    _near(out["book_close"]["Z"], [1.0] * 8)
    assert t.column(t.book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close"),
                           event_overlays=[t.event_window("Earn")])).__photontest_column__.inputs == ("Earn",)


def test_stress_scale_maps_the_rank_of_the_ema_gap():
    level = [20.0, 20.0, 21.0, 25.0, 22.0, 18.0, 30.0]
    dates = pd.date_range("2026-01-05", periods=len(level), freq="B")
    bars = _bars({"V": level, "X": [10.0] * len(level)}, dates=dates)
    out = _book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close"), bars=bars,
                event_overlays=[t.stress_scale("V", span=2, window=3, center=0.5, low=0.75, high=1.1)])
    close = pd.Series(level, index=dates)
    gap = np.log(close / close.ewm(span=2, adjust=False, min_periods=2).mean())
    state = gap.rolling(3, min_periods=3).rank(method="max", pct=True)
    expected = np.where(state >= 0.5, 1 - 0.25 / 0.5 * (state - 0.5), 1 - 0.1 / 0.5 * (state - 0.5))
    expected = np.where(state.isna(), 1.0, np.clip(expected, 0.75, 1.1))
    assert expected[-1] == 0.75  # the newest gap is the highest of three: state 1
    _near(out["book_close"]["X"], expected)


def test_drawdown_ladder_steps_down_and_back_with_its_buffer():
    x = [100.0, 90.0, 85.0, 95.0, 99.0, 101.0]  # opens equal the previous close: all of a move is in the day
    open_ = [100.0] + x[:-1]
    bars = _bars({"X": x}, open_={"X": open_}, dates=pd.date_range("2026-01-05", periods=6, freq="B"))
    out = _book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close"), bars=bars,
                event_overlays=[t.drawdown_ladder(triggers=[0.05, 0.12], sizes=[0.5, 0.25], buffer=0.02)])
    # equity 1, 0.9 (d 10 %: size 0.5), x(1 - 0.5/18) = 0.875 (d 12.5 %: 0.25), x(1 + 0.25 * 10/85) = 0.90074
    # (d 9.9 %: 12 - 2 = 10 % reached? no, 9.9 % < 10 %: back to 0.5), x(1 + 0.5 * 4/95) = 0.91970 (d 8.0 %: 0.5)
    # x(1 + 0.5 * 2/99) = 0.92899 (d 7.1 %: still above 5 - 2 = 3 %: 0.5)
    _near(out["book_close"]["X"], [1.0, 0.5, 0.25, 0.5, 0.5, 0.5])


def test_drawdown_ladder_from_a_start_date_resets_equity_there():
    x = [100.0, 80.0, 85.0, 76.0, 72.0, 73.0]
    open_ = [100.0] + x[:-1]
    bars = _bars({"X": x}, open_={"X": open_}, dates=pd.date_range("2026-01-05", periods=6, freq="B"))
    ladder = t.drawdown_ladder(triggers=[0.05, 0.12], sizes=[0.5, 0.25], buffer=0.02, start="2026-01-07")
    out = _book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close"), bars=bars, event_overlays=[ladder])
    # size 1 through Wed 7th (the start: equity and peak 1 there, the 20 % fall before it does not count);
    # Thu: 76 / 85 - 1 = -10.6 % -> size 0.5; Fri: x(1 + 0.5 * (72/76 - 1)) -> d 13.2 % -> 0.25; Mon: still 0.25
    _near(out["book_close"]["X"], [1.0, 1.0, 1.0, 0.5, 0.25, 0.25])
    # without a start the first fall already cuts: -20 % -> 0.25
    whole = _book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close"), bars=bars,
                  event_overlays=[t.drawdown_ladder(triggers=[0.05, 0.12], sizes=[0.5, 0.25], buffer=0.02)])
    assert whole["book_close"]["X"].iloc[1] == 0.25


def test_a_run_time_value_the_constructor_refuses_is_refused_by_name():
    fn = t.column(t.book(t.node("core", t.leaf(_const({"X": 1.0})), slot="close_to_close",
                                overlays=[t.gross_cap(1.0), t.vol_target(0.1, lookback=3)])))
    with pytest.raises(ValueError, match="gross_cap: limit must be >= 0.0, not -0.5"):
        fn(_bars(FLAT), core__gross_cap__limit=-0.5)
    with pytest.raises(ValueError, match="vol_target: lookback must be a whole number >= 2, not 1"):
        fn(_bars(FLAT), core__vol_target__lookback=1)
    assert fn(_bars(FLAT), core__vol_target__lookback=2.0)["book_close"]["X"].notna().all()  # a whole float runs


def test_to_slots_keeps_the_event_targets():
    rng = np.random.default_rng(1)
    close, open_ = pd.DataFrame(rng.normal(size=(5, 4))), pd.DataFrame(rng.normal(size=(5, 4)))
    slots = t.to_slots(close, open_)
    pd.testing.assert_frame_equal(slots["close_to_close"] + slots["overnight"], close)
    pd.testing.assert_frame_equal(slots["close_to_close"] + slots["day"], open_)
    assert (slots["close_to_close"].abs() <= np.minimum(close.abs(), open_.abs())).all().all()
    assert ((slots["close_to_close"] * close) >= 0).all().all()


@pytest.mark.parametrize("make, match", [
    (lambda: t.gross_cap(-1), "gross_cap: limit must be >= 0.0"),
    (lambda: t.weekday_scale({"Friday": 0.9}), "weekday_scale: 'Friday' is no day"),
    (lambda: t.vol_ratio(5, 125, min_scale=1.2, max_scale=1.0), "vol_ratio: max_scale must be >= 1.2"),
    (lambda: t.dispersion_scale(["SPY"]), "dispersion_scale: symbols must list at least two"),
    (lambda: t.atr_gate("S", rules=[[1.2]]), r"atr_gate: each rule must be \[level, factor\]"),
    (lambda: t.hedge("H", 10, side="up"), "hedge: side must be both, long or short"),
    (lambda: t.hedge("H", 10, threshold=0.01, vol_lookbacks=[20], vol_weights=[0.5, 0.5]), "same nonzero length"),
    (lambda: t.interval_cap(1.0, 1.0, separate="yes"), "interval_cap: separate must be True or False"),
    (lambda: t.symbol_caps(classes={"a": {"symbols": ["X"], "cap": 1}}), "class 'a' has no field 'cap'"),
    (lambda: t.pair_netting([["X", "X"]]), "pair_netting: each pair must be two different symbols"),
    (lambda: t.min_change(), "min_change: give absolute, relative or both"),
    (lambda: t.event_window("Earn", days_before=-1), "event_window: days_before must be a whole number >= 0"),
    (lambda: t.stress_scale("V", low=1.2), "stress_scale: low must be >= 0.0 and <= 1.0"),
    (lambda: t.drawdown_ladder([0.1, 0.05], [0.5, 0.25]), "drawdown_ladder: triggers must rise strictly"),
    (lambda: t.drawdown_ladder([0.05], [0.5], buffer=0.05), "buffer must be below the first trigger"),
    (lambda: t.priority(-1.0), "priority: budget must be >= 0"),
    (lambda: t.priority(1.0, tiers=["a", 1]), "priority: each tier must be a number"),
    (lambda: t.vol_target(0.1, lookback=1), "vol_target: lookback must be a whole number >= 2"),
    (lambda: t.vol_target(0.0, lookback=20), "vol_target: target must be > 0"),
    (lambda: t.drawdown_brake(0.0, 0.5), "drawdown_brake: limit must be > 0"),
    (lambda: t.drawdown_brake(0.1, 1.5), "drawdown_brake: floor must be >= 0.0 and <= 1.0"),
    (lambda: t.drawdown_brake(0.1, 0.5, lookback=1), "drawdown_brake: lookback must be a whole number >= 2"),
    (lambda: t.drawdown_ladder([0.05], [0.5], start="soon"), "drawdown_ladder: start must be a date"),
    (lambda: t.inverse_vol(1), "inverse_vol: vol_lookback must be a whole number >= 2"),
    (lambda: t.rebalance("monthly"), "rebalance: when must be week_end, month_end or a whole number"),
    (lambda: t.rebalance(0), "rebalance: when must be a whole number >= 1"),
])
def test_invalid_block_input_is_refused_by_name(make, match):
    with pytest.raises(ValueError, match=match):
        make()


# --- parts weighted by risk, rebalance dates ------------------------------------------------------------------------


def test_inverse_vol_shares_are_in_proportion_to_one_over_the_volatility():
    """Over two rows the sample deviation is |a - b| / sqrt(2), so shares follow 1 / |a - b|."""
    bars = _bars({"X": _close([0, 0.01, 0.03, 0.02, 0.02]), "Y": _close([0, 0.02, -0.02, 0.04, 0.03])})
    parts = [t.leaf(_const({"X": [1.0] * 5})), t.leaf(_const({"Y": [1.0] * 5}))]
    out = _book(t.node("n", *parts, slot="close_to_close", combine=t.inverse_vol(2)), bars=bars)["n_close"]
    # rows 2, 3: 1/0.02 to 1/0.04 and 1/0.01 to 1/0.06; row 4: X did not vary (0.02 twice), Y takes the whole
    _near(out, [[0, 0], [0, 0], [2 / 3, 1 / 3], [6 / 7, 1 / 7], [0, 1]])
    budgets = [t.leaf(_const({"X": [1.0] * 5})), t.leaf(_const({"Y": [1.0] * 5}), weight=-3.0)]
    out = _book(t.node("n", *budgets, slot="close_to_close", combine=t.inverse_vol(2)), bars=bars)["n_close"]
    _near(out.iloc[2], [50 / 125, -75 / 125])  # risk budgets 1 and 3 (a negative weight sells the part)


def test_inverse_vol_measures_what_the_part_holds_now_in_its_slot():
    """Part one moves from X to Y on row 3 and is empty on row 4; the day slot reads close less open
    over the close before, at which its shares are counted (so its closes here are the opens of the next day)."""
    moves = {"X": [0, 0.01, 0.03, 0.02, 0.01], "Y": [0, 0.02, -0.02, 0.04, 0.03], "Z": [0, 0.01, 0.00, 0.01, 0.02]}
    one = t.leaf(_const({"X": [1, 1, 1, 0, 0], "Y": [0, 0, 0, 0.5, 0]}))
    two = t.leaf(_const({"Z": [1.0] * 5}))
    held = _bars({name: _close(values) for name, values in moves.items()})
    day = _bars({name: _close(values) for name, values in moves.items()},
                {name: np.r_[100.0, _close(values)[:-1]] for name, values in moves.items()})
    for bars, slot, key in ((held, "close_to_close", "n_close"), (day, "day", "n_open")):
        out = _book(t.node("n", one, two, slot=slot, combine=t.inverse_vol(2)), bars=bars)[key].fillna(
            pd.DataFrame({"X": 0.0, "Y": 0.0, "Z": 0.0}, index=WEEK))
        # row 3: half of Y varies by 0.5 * 0.06 = 0.03, Z by 0.01: shares 1/4 and 3/4; row 4: Z alone
        _near(out.iloc[3], [0, 0.5 / 4, 3 / 4])
        _near(out.iloc[4], [0, 0, 1])


def test_inverse_vol_needs_half_its_returns():
    """A part whose symbol lists late has no share until half of the lookback has returns."""
    bars = _bars({"X": _close([0, 0.01, 0.03, 0.02, 0.01]), "Y": [np.nan, np.nan, 50.0, 51.0, 50.0]})
    parts = [t.leaf(_const({"X": [1.0] * 5})), t.leaf(_const({"Y": [1.0] * 5}))]
    out = _book(t.node("n", *parts, slot="close_to_close", combine=t.inverse_vol(4)), bars=bars)["n_close"]
    assert out["Y"].iloc[3] == 0 and out["X"].iloc[3] == 1 and 0 < out["Y"].iloc[4] < out["X"].iloc[4]
    # of five returns at least half is three: Y's two on the last row are too few
    out = _book(t.node("n", *parts, slot="close_to_close", combine=t.inverse_vol(5)), bars=bars)["n_close"]
    assert out["Y"].iloc[4] == 0 and out["X"].iloc[4] == 1


@pytest.mark.parametrize("n, least", [(2, 2), (4, 2), (5, 3), (21, 11), (299, 150)])
def test_half_a_window_is_rounded_up(n, least):
    from photontest.tree import _library

    assert max(_library._half(n), 2) == _library._least(n) == least


def test_rebalance_takes_the_weights_on_its_dates_and_keeps_the_shares_between():
    dates = pd.bdate_range("2026-01-08", periods=4)  # Thursday, Friday, Monday, Tuesday
    bars = _bars({"X": [100, 100, 110, 121], "Y": [50, 50, 50, 25]}, dates=dates)
    wanted = _const({"X": [0.1, 0.6, 0.2, 0.3], "Y": [0.9, 0.3, 0.1, 0.0]})
    out = _book(t.node("n", t.leaf(wanted), slot="close_to_close", overlays=[t.rebalance("week_end")]), bars=bars)
    # Friday's 60 % X and 30 % Y; then 0.66 and 0.30 of an equity of 1.06, then 0.726 and 0.15 of 0.976
    _near(out["n_close"], [[0, 0], [0.6, 0.3], [0.66 / 1.06, 0.3 / 1.06], [0.726 / 0.976, 0.15 / 0.976]])
    assert out["n_open"].iloc[1:].isna().all(axis=None)  # held through every open
    night = _book(t.node("n", t.leaf(wanted), slot="overnight", overlays=[t.rebalance("week_end")]), bars=bars)
    _near(night["n_close"], [[0, 0], [0.6, 0.3], [0.6, 0.3], [0.6, 0.3]])  # traded every day: the same weights


def test_a_rebalanced_node_with_a_weight_keeps_its_shares_too():
    """The rest of the account is cash: 30 % X and 15 % Y (half of 60 % and 30 %), then what those shares are worth."""
    dates = pd.bdate_range("2026-01-08", periods=4)  # Thursday, Friday, Monday, Tuesday
    bars = _bars({"X": [100, 100, 110, 121], "Y": [50, 50, 50, 25]}, dates=dates)
    leaf = t.leaf(_const({"X": [0.1, 0.6, 0.2, 0.3], "Y": [0.9, 0.3, 0.1, 0.0]}))
    held = [[0, 0], [0.3, 0.15], [0.33 / 1.03, 0.15 / 1.03], [0.363 / 0.988, 0.075 / 0.988]]
    weekly = {"slot": "close_to_close", "overlays": [t.rebalance("week_end")]}
    scaled = {**weekly, "overlays": [t.scale(0.5), t.rebalance("week_end")]}
    for node in (t.node("n", leaf, weight=0.5, **weekly), t.node("n", leaf, **scaled),
                 t.node("p", t.node("n", leaf, **weekly), weight=0.5),  # a parent's weight, through a plain sum
                 t.node("p", t.node("n", leaf, weight=2.0, **weekly), weight=0.25)):
        _near(_book(node, bars=bars)["book_close"], held)
    _near(_book(t.node("n", leaf, weight=-0.5, **weekly), bars=bars)["book_close"].iloc[2], [-0.33 / 0.97, -0.15 / 0.97])
    # under another combiner a weight is no share of the account (here a risk budget): the node drifts on its own
    risk = t.node("p", t.node("n", leaf, weight=20.0, **weekly), combine=t.inverse_vol(2))
    _near(_book(risk, bars=bars)["n_close"].iloc[2], [0.66 / 1.06, 0.3 / 1.06])


def test_rebalance_dates_read_only_the_past_and_do_not_move_with_the_start():
    from photontest.tree._library import _rebalance_rows, _rebalance_warmup

    def dates(index, when):
        taken = _rebalance_rows(index, when)
        return [str(day.date()) for day in index[np.flatnonzero(np.diff(taken, prepend=-1) > 0)]]

    days = pd.bdate_range("2026-01-01", "2026-06-30").drop(pd.Timestamp("2026-04-03"))  # Good Friday
    assert dates(days, "month_end") == ["2026-01-30", "2026-02-27", "2026-03-31", "2026-04-30", "2026-05-29",
                                        "2026-06-30"]
    assert dates(days[days >= "2026-03-26"], "week_end")[:3] == ["2026-03-27", "2026-04-06", "2026-04-10"]
    assert dates(days, 5) == dates(days, "week_end")
    # the month's last weekday is a holiday: the next session
    assert dates(days.drop(pd.Timestamp("2026-05-29")), "month_end")[4] == "2026-06-01"
    every_day = pd.date_range("2025-01-01", "2027-12-31")  # a market open on weekends too
    for index in (days, every_day):
        for when in ("week_end", "month_end", 1, 3, 10, 21):
            full, late = dates(index, when), dates(index[40:], when)
            assert late == [day for day in full if day > str(index[40].date())]
            taken = _rebalance_rows(index, when)
            assert (np.arange(len(index)) - taken)[taken >= 0].max() < _rebalance_warmup(when)
            for cut in (50, 77, 100):
                np.testing.assert_array_equal(_rebalance_rows(index[:cut], when), taken[:cut])


def test_rebalance_dates_are_the_exchanges_sessions_with_a_calendar():
    from photontest.tree._library import _rebalance_rows, _rebalance_warmup

    def dates(index, when, calendar="XNYS"):
        taken = _rebalance_rows(index, when, calendar)
        return [str(day.date()) for day in index[np.flatnonzero(np.diff(taken, prepend=-1) > 0)]]

    holidays = ["2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04"]
    days = pd.bdate_range("2024-01-02", "2024-07-31").drop(pd.DatetimeIndex(holidays[1:]))
    # Good Friday ends March and its week: the Thursday before, not the Monday after
    assert dates(days, "month_end") == ["2024-01-31", "2024-02-29", "2024-03-28", "2024-04-30", "2024-05-31",
                                        "2024-06-28", "2024-07-31"]
    assert "2024-03-28" in dates(days, "week_end") and "2024-04-01" not in dates(days, "week_end")
    assert dates(days, "month_end", None)[2] == "2024-04-01"  # without a calendar a holiday is not known before it
    tens = [days.get_loc(day) for day in dates(days, 10)]
    assert set(np.diff(tens)) == {10}  # ten sessions apart, holidays or not
    for when in ("week_end", "month_end", 1, 3, 10, 21):
        full = dates(days, when)
        assert dates(days[40:], when) == [day for day in full if day > str(days[40].date())]
        taken = _rebalance_rows(days, when, "XNYS")
        assert (np.arange(len(days)) - taken)[taken >= 0].max() < _rebalance_warmup(when)
        for cut in range(55, 66):  # live, on each day around Good Friday: the same dates
            np.testing.assert_array_equal(_rebalance_rows(days[:cut], when, "XNYS"), taken[:cut])
    # a market open every day ends its week on Sunday; the last session missing in the data: the next row
    assert dates(pd.date_range("2024-03-01", "2024-03-20"), "week_end", "24/7") == ["2024-03-03", "2024-03-10", "2024-03-17"]
    assert dates(days.drop(pd.Timestamp("2024-03-28")), "month_end")[2] == "2024-04-01"


def test_a_run_rebalances_on_the_calendars_last_session_of_the_month():
    pytest.importorskip("photon_rust_core")
    import photontest as pt
    from photontest.data_sources.public_demo import daily_demo

    data = daily_demo("2024-01-02", "2024-05-10")  # the first 33 rows are warm-up
    holidays = pd.DatetimeIndex(["2024-01-15", "2024-02-19", "2024-03-29"])
    data = data[~data.index.get_level_values(0).isin(holidays)]

    def by_day(bars):  # another size each day
        return pd.DataFrame({name: bars.C.index.day / 100 for name in bars.C}, index=bars.C.index)

    sleeve = pt.weights("Core", t.book(t.node("n", t.leaf(by_day), slot="close_to_close",
                                              overlays=[t.rebalance("month_end")])))

    def traded(**options):
        result = pt.run_backtest_advanced_fast(sleeve, data, initial_capital=1e6, options={"core": "rust_only", **options})
        size: dict = {}
        for fill in result["target"]["external_fills"]:
            day = str(pd.Timestamp(result["bar_dates"][fill["bar_index"]]).date())
            size[day] = size.get(day, 0.0) + abs(fill["signed_quantity"] * fill["execution_price"])
        return [day for day, value in size.items() if value > 5_000]

    assert traded(calendar="XNYS", check_columns=True) == ["2024-02-21", "2024-02-29", "2024-03-28", "2024-04-30"]
    with pytest.warns(UserWarning, match="2024-04-01.*calendar"):
        assert traded() == ["2024-02-21", "2024-02-29", "2024-04-01", "2024-04-30"]
    # what to hold next, asked on that Thursday, are the new weights already
    asked = data[data.index.get_level_values(0) <= "2024-03-28"]
    now = pt.latest_weights(sleeve, asked, {"calendar": "XNYS"})["this_close"]
    np.testing.assert_allclose(now, 0.28)


@pytest.mark.parametrize("missing, kept", [(1, True), (4, True), (5, False)])
def test_a_symbol_without_a_bar_at_the_rebalance_keeps_its_target(missing, kept):
    """Its last own bar decides, for up to four sessions without one; after five the engine has closed the position."""
    from photontest.tree._book import FOLD, FoldSettings

    dates = pd.bdate_range("2024-02-26", "2024-04-05").drop(pd.Timestamp("2024-03-29"))
    end = dates.get_loc(pd.Timestamp("2024-03-28"))
    x = np.full(len(dates), 100.0)
    x[end - missing + 1: end + 1] = np.nan  # X has no bar up to and on the month's last session; back on April 1
    bars = _bars({"X": x, "Y": [50.0] * len(dates)}, dates=dates)

    def wanted(bars):  # as a rule that needs a price: nothing where there is none
        return bars.C.notna() * [0.25, 0.5]

    token = FOLD.set(FoldSettings(calendar="XNYS"))
    try:
        out = _book(t.node("n", t.leaf(wanted), slot="close_to_close", overlays=[t.rebalance("month_end")]), bars=bars)
    finally:
        FOLD.reset(token)
    back = out["n_close"].loc["2024-04-01"]
    _near(back, [0.25 if kept else 0.0, 0.5])
    assert np.isnan(out["n_close"].loc["2024-03-28", "X"])  # no decision without a bar


def test_a_held_symbol_that_misses_the_rebalance_bar_is_not_sold_and_the_checks_pass():
    pytest.importorskip("photon_rust_core")
    import photontest as pt
    from photontest.data_sources.public_demo import daily_demo

    data = daily_demo("2023-10-02", "2024-06-28")
    dates, symbols = (data.index.get_level_values(level) for level in (0, 1))
    data = data[~(dates == "2024-03-29")
                & ~((dates == "2024-03-28") & (symbols == "QQQ"))]
    book = t.book(t.node("n", t.leaf(lambda bars: bars.C.notna() * 0.25), slot="close_to_close",
                         overlays=[t.rebalance("month_end")]))
    options = {"core": "rust_only", "calendar": "XNYS", "check_columns": True}
    for end in ("2024-04-01", "2024-04-05", "2024-04-12", "2024-05-10", "2024-06-28"):  # the checks cut the history near the gap
        shown = data[data.index.get_level_values(0) <= end]
        result = pt.run_backtest_advanced_fast(pt.weights("Core", book), shown, initial_capital=1e6, options=options)
        sold = [f for f in result["target"]["external_fills"] if f["symbol"] == "QQQ" and f["signed_quantity"] < -1000]
        assert sold == []


def test_a_rebalance_on_minute_bars_is_refused_by_name():
    dates = pd.date_range("2024-03-28 09:30", periods=4, freq="5min").append(
        pd.date_range("2024-04-01 09:30", periods=4, freq="5min"))
    book = t.node("n", t.leaf(_const({"X": [0.5] * 8})), slot="close_to_close", overlays=[t.rebalance("month_end")])
    with pytest.raises(ValueError, match="rebalance.* daily bars.*several rows a day"):
        _book(book, bars=_bars({"X": [100.0] * 8}, dates=dates))


def test_a_rebalanced_node_that_loses_everything_holds_nothing():
    dates = pd.bdate_range("2026-01-08", periods=4)
    bars = _bars({"X": [100, 100, 40, 41]}, dates=dates)
    out = _book(t.node("n", t.leaf(_const({"X": [2.0] * 4})), slot="close_to_close",
                       overlays=[t.rebalance("week_end")]), bars=bars)
    _near(out["n_close"], [[0], [2], [0], [0]])


# --- the look-ahead checks -------------------------------------------------------------------------------------------


def _panel(n: int = 300, symbols=("AAA", "BBB", "CCC", "IDX")):
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (n, len(symbols))), axis=0))
    earn = np.tile(((dates + pd.Timedelta(days=10)) - pd.Timestamp("1970-01-01")).days.to_numpy(float)[:, None],
                   (1, len(symbols)))
    mats = {"O": close * (1 + rng.normal(0.0, 0.002, close.shape)), "H": close * 1.01, "L": close * 0.99,
            "C": close, "V": np.full(close.shape, 1000.0), "Earn": earn}
    return SimpleNamespace(all_dates=dates, symbols=list(symbols)), mats


def _compute(specs, cache, mats):
    loaded = load_feature_providers(normalize_feature_provider_specs({"feature_providers": specs}),
                                    engine_mode="backtest")
    return compute_feature_providers(loaded, cache, mats, engine_mode="backtest", options={})[0]


def test_a_book_of_every_block_passes_the_look_ahead_checks():
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:LIBRARY", out=name, alias=f"L_{name}", causal_check="on")
                    for name in ("book_open", "book_close", "trend_close", "swing_open")], cache, mats)
    assert np.isfinite(out["L_book_close"][80:]).all()
    assert np.abs(out["L_book_close"][80:]).sum() > 0


def test_risk_weights_and_rebalance_dates_pass_the_look_ahead_checks():
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:RISK_AND_DATES", out=name, alias=f"R_{name}", causal_check="on")
                    for name in ("book_open", "book_close", "monthly_close", "day_open")], cache, mats)
    assert np.abs(out["R_monthly_close"][80:]).sum(axis=1).min() > 0 and np.isfinite(out["R_day_open"][80:]).all()


def test_a_combiner_that_reads_a_later_bar_is_caught():
    from photontest.causal_check import CausalCheckError
    from photontest.feature_providers import FeatureProviderError

    cache, mats = _panel()
    with pytest.raises((CausalCheckError, FeatureProviderError), match="(?i)look-ahead|leak|later|future"):
        _compute([Column(f"{FIXTURES}:PEEKING_COMBINER", out="book_close", alias="P", causal_check="on")], cache, mats)


def test_the_library_example_runs(monkeypatch, capsys, real_engine_default):
    """examples/weight_books/library_book.py: the sample sleeves with more blocks, through a Rust backtest."""
    import runpy
    from pathlib import Path

    pytest.importorskip("photon_rust_core")
    folder = Path(__file__).resolve().parents[1] / "examples" / "weight_books"
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "library_book")
    runpy.run_path(str(folder / "library_book.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "Core   fills" in out and int(out.split("fills")[1].split()[0]) > 0


def test_a_second_block_of_one_kind_gets_its_own_parameter_names():
    book = t.book(t.node("n", t.leaf(_const({"X": 1.0})), slot="day", overlays=[t.scale(0.5), t.scale(0.4)]),
                  event_overlays=[t.hedge("X", 20), t.hedge("Y", 30)])
    values = {name: item.default for name, item in t.column(book).__signature__.parameters.items()}
    assert values["n__scale__factor"] == 0.5 and values["n__scale_2__factor"] == 0.4
    assert (values["hedge__symbol"], values["hedge_2__symbol"]) == ("X", "Y")


def test_a_leaf_may_return_its_one_declared_output_as_a_dict():
    """As ``Column(...)`` takes it."""
    @columns.column("weight")
    def half(bars):
        return {"weight": bars.C * 0.0 + 0.5}

    _near(_book(t.node("n", t.leaf(half), slot="close_to_close"), bars=_bars(FLAT))["book_close"]["X"], [0.5] * 5)


def test_a_block_made_for_another_place_is_refused_when_the_book_is_built():
    leaf = t.leaf(lambda bars: bars.C * 0.0)
    for build, text in (
            (lambda: t.node("n", leaf, slot="day", overlays=[t.hedge("X", 20)]), "hedge is an event overlay, not a node overlay"),
            (lambda: t.node("n", leaf, slot="day", combine=t.gross_cap(1.0)), "gross_cap is a node overlay, not a combiner"),
            (lambda: t.node("n", t.priority(1.0), slot="day"), "priority is a combiner, not a leaf"),
            (lambda: t.node("n", leaf, slot="day", combine=t.vol_target(0.1, 20)), "vol_target is an overlay, not a combiner"),
            (lambda: t.book(t.node("n", leaf, slot="day"), event_overlays=[t.gross_cap(1.0)]),
             "gross_cap is a node overlay, not an event overlay")):
        with pytest.raises(TypeError, match=text):
            build()


def test_vol_target_over_the_whole_book_sizes_every_slot_by_the_books_own_return():
    """Two slots, by hand: the overnight part over the night, the day part over the day, one scale for both."""
    rng = np.random.default_rng(4)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.02, 40))
    bars = _bars({"X": close}, open_={"X": np.r_[100.0, close[:-1]] * (1 + rng.normal(0, 0.01, 40))},
                 dates=pd.bdate_range("2026-01-05", periods=40))
    night = t.node("night", t.leaf(_const({"X": 0.6})), slot="overnight")
    day = t.node("day", t.leaf(_const({"X": 0.4})), slot="day")
    out = _book(night, day, bars=bars, event_overlays=[t.vol_target(0.1, lookback=10)])
    x, open_ = bars.C["X"], bars.O["X"]
    moves = 0.6 * (open_ / x.shift(1) - 1) + 0.4 * (x - open_) / x.shift(1)
    vol = moves.where(moves.notna(), 0.0).rolling(10).std() * 252 ** 0.5
    scale = (0.1 / vol).clip(upper=1.0).fillna(0.0)
    assert scale.iloc[11:].max() < 1
    _near(out["book_close"]["X"], 0.6 * scale)
    _near(out["book_open"]["X"], 0.4 * scale)
    _near(out["night_close"]["X"], [0.6] * 40)  # a part standing alone is not sized


def test_vol_target_counts_the_bars_a_year_it_is_told():
    """``bars_per_year`` is a parameter of the book only where it is stated, so a live log of an older book keeps its key;
    later dates (a weekend, say) never change an earlier weight."""
    rng = np.random.default_rng(6)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.03, 40))
    days = pd.date_range("2026-01-05", periods=40)
    bars, shorter = _bars({"X": close}, dates=days), _bars({"X": close[:33]}, dates=days)

    def table(bars, **said):
        return _book(t.node("n", t.leaf(_const({"X": 1.0})), slot="close_to_close", overlays=[t.vol_target(0.1, 10, **said)]),
                     bars=bars)["book_close"]["X"]

    unsaid, crypto = table(bars), table(bars, bars_per_year=365)
    _near(unsaid, table(bars, bars_per_year=252))
    _near(crypto[11:] / unsaid[11:], [(252 / 365) ** 0.5] * 29)
    for said in ({}, {"bars_per_year": 365}):
        _near(table(shorter, **said), table(bars, **said)[:33])
    assert dict(t.vol_target(0.1, 10).params) == {"lookback": 10, "max_scale": 1.0, "target": 0.1}
    assert dict(t.vol_target(0.1, 10, bars_per_year=365).params)["bars_per_year"] == 365
    with pytest.raises(ValueError, match="vol_target: bars_per_year must be > 0"):
        t.vol_target(0.1, 10, bars_per_year=0)
