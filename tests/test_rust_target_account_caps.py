"""Account net-exposure and invested caps beside target sleeves run on Rust (525 item 4): the planner reads the min/max
net caps, and every fill is checked against the max-net, invested and min-net-floor caps at its own prices, as
[PY] driver.py's target fill check does (an opening gap must not carry a planned book past a cap)."""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_rust_core_target import BASE, _assert_strict, _panel, _target
from tests.test_rust_target_volume import _target_row

pytest.importorskip("photon_rust_core")

WEIGHT = {**BASE, "exposure_mode": "weight"}
LONG = "If(C > C[2], 0.3, 0.15)"
MIXED = "If(C > C[2], 0.2, -0.25)"
SHARES = "If(C > C[3], 400, -300)"


def _gapped(gap=1.06, seed=5):
    """The panel with every fifth open gapped up, so a NextOpen fill prices above the close the plan was sized at."""
    frame = _panel(seed=seed)
    dates = frame.index.get_level_values("date").unique()
    for day in dates[5::5]:
        rows = frame.index.get_level_values("date") == day
        frame.loc[rows, "O"] *= gap
        frame.loc[rows, "H"] = np.maximum(frame.loc[rows, "H"], frame.loc[rows, "O"] * 1.001)
    return frame


@pytest.mark.parametrize("expr, caps", [
    (LONG, {"max_net_exposure": 0.4}),
    (MIXED, {"max_net_exposure": 0.05}),
    (MIXED, {"min_net_exposure": -0.1}),
    (MIXED, {"min_net_exposure": 0.0, "max_net_exposure": 0.2}),
], ids=["max_net_long", "max_net_mixed", "min_net", "net_band"])
@pytest.mark.parametrize("frame", ["plain", "gapped"])
def test_account_net_caps_with_target_sleeves(expr, caps, frame):
    data = _panel() if frame == "plain" else _gapped()
    strategies = [_target("t0", expr, "weight"), _target("t1", "If(C > C[1], 0.25, 0.1)", "weight")]
    _assert_strict(strategies, data, 100_000.0, {**WEIGHT, **caps})


def _reasons(result):
    return {a.get("execution_reason") for a in _target_row(result)["adjustments"]} - {None, ""}


def test_an_opening_gap_clips_the_fill_at_the_max_net_cap():
    # the plan fits the cap at the close; the gapped open would carry it past, so the fill clips (Codex 525 item 4)
    strategies = [_target("t0", "0.3", "weight"), _target("t1", "0.25", "weight")]
    _, rust = _assert_strict(strategies, _gapped(gap=1.15), 100_000.0, {**WEIGHT, "max_net_exposure": 0.5})
    assert "max_net_exposure" in _reasons(rust)


@pytest.mark.parametrize("caps", [{"max_invested": 40_000.0}, {"max_long_invested": 30_000.0},
                                  {"max_short_invested": 12_000.0}], ids=["invested", "long", "short"])
@pytest.mark.parametrize("mode", [BASE, WEIGHT], ids=["absolute", "weight"])
def test_account_invested_caps_with_target_sleeves(caps, mode):
    _, rust = _assert_strict([_target("t0", SHARES)], _gapped(), 100_000.0, {**mode, **caps})
    assert next(iter(caps)) in _reasons(rust)


def _late(lists=20):
    """The panel with CCC listing on bar `lists` (its rows before it are absent)."""
    frame = _panel()
    dates = frame.index.get_level_values("date").unique()
    late = (frame.index.get_level_values("symbol") == "CCC") & (frame.index.get_level_values("date") < dates[lists])
    return frame[~late]


@pytest.mark.parametrize("expr", ["If(EndOfMonth, 0.3, 0.15)", "If(DayOfWeek == 1, 0.25, 0.1) + 0.01 * DateMonth"],
                         ids=["end_of_month", "weekday_month"])
@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_calendar_target_formula_on_a_late_listing_symbol(expr, timing):
    # 525 item 2a: a calendar value comes from the grid's date, so the rows before CCC lists have one ([PY]'s dense
    # matrix); a lag across the listing still has no prior bar (Prelisting-Lag-1)
    _assert_strict([_target("t0", expr, "weight", timing)], _late(), 100_000.0, BASE)


@pytest.mark.parametrize("caps", [{"exposure_mode": "weight", "max_net_exposure": 0.12},
                                  {"exposure_mode": "weight", "min_net_exposure": -0.02},
                                  {"max_invested": 9_000.0}, {"max_long_invested": 8_000.0},
                                  {"max_short_invested": 2_000.0}],
                         ids=["max_net", "min_net", "invested", "long", "short"])
@pytest.mark.parametrize("seed", [5, 11])
def test_three_sleeves_netting_on_one_symbol(caps, seed):
    # the sleeves' legs on one symbol net at the fill; while the clip search scales the opening legs, the re-netted
    # leg is checked against every account cap ([PY] _target_account_cap_reason), not only long/short/gross
    sleeves = [_target("a", "If(C > C[4], 150, 60)", symbols=["AAA"]),
               _target("b", "If(C > C[1], 0, -50)", symbols=["AAA"]),
               _target("c", "If(C > C[2], -100, 40)", symbols=["AAA"])]
    _assert_strict(sleeves, _gapped(seed=seed), 100_000.0, {**BASE, "min_free_cash": 97_000.0, **caps})


def _flat(bars=12, price=100.0):
    import pandas as pd
    dates = pd.date_range("2024-01-01", periods=bars, freq="B", name="date")
    idx = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"])
    return pd.DataFrame({"O": price, "H": price, "L": price, "C": price, "V": 1e6}, index=idx)


@pytest.mark.parametrize("caps", [{"max_invested": 500.0}, {"max_short_invested": 500.0}],
                         ids=["invested", "short"])
def test_a_reduction_that_flips_the_net_meets_the_invested_cap(caps):
    # Codex 525 (a): (+10, -10, 0) -> (0, -10, +20) at $100. The clip search's reduction-only quote leaves a 10-share
    # short; that re-netted leg is new exposure, so the invested cap refuses it as Python does
    sleeves = [_target("a", "If(BarNum < 5, 10, 0)"), _target("b", "-10"), _target("c", "If(BarNum < 5, 0, 20)")]
    _assert_strict(sleeves, _flat(), 100_000.0, {**BASE, **caps})
