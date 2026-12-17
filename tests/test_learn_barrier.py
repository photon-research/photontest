"""The ``Barrier(up, down, bars)`` Learn target (``photontest/learn/targets.py``): parsing, labels on hand-built bars,
completion, delistings, the report's label text, and the audit's cut test on a script with a row condition.

Entry is the next open ``O[t+1]``. Bars ``t+1`` to ``t+bars`` are scanned in order with their High and Low: 1 when a
High reaches ``O[t+1] * (1 + up)`` before a Low reaches ``O[t+1] * (1 - down)``, each level rounded to the tick as
the engine rounds a bracket's levels; a bar that touches both is decided by the engine's same-bar rule (an open beyond
a level, else the bar shape; a flat bar is the stop); neither gives 0. The label completes ``bars`` bars after its row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest as pt
import photontest.learn.prepass as prepass
from photontest.learn.report import _label_text, audit_lines, learn_lines
from photontest.learn.spec import learn_specs
from photontest.engine.driver_fill_math import round_price_nearest_step
from photontest.learn.targets import labels, parse_target
from tests import learn_fixtures as lf

nan = np.nan
UP, DOWN, BARS = 0.05, 0.03, 3
TARGET = "Barrier(0.05, 0.03, 3)"


# --- parsing ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, context, canonical, k", [
    ("Barrier(0.05, 0.03, 10)", None, "Barrier(0.05, 0.03, 10)", 10),
    ("barrier( .05 , 0.03, 1 )", None, "Barrier(0.05, 0.03, 1)", 1),
    ("Barrier(Up, Down, Bars)", {"up": 0.1, "down": 0.05, "bars": 7}, "Barrier(0.1, 0.05, 7)", 7),
])
def test_barrier_parses_to_a_yes_no_target_complete_after_its_bars(text, context, canonical, k):
    target = parse_target(text, context)
    assert (target.kind, target.binary, target.k, target.n, target.canonical) == ("barrier", True, k, k, canonical)
    assert parse_target(target.canonical) == parse_target(canonical)


@pytest.mark.parametrize("text, problem", [
    ("Barrier(0.05, 0.03)", "Barrier takes up, down and bars"),
    ("Barrier(0, 0.03, 5)", "up must be above 0"),
    ("Barrier(0.05, 1, 5)", "down must be above 0 and below 1"),
    ("Barrier(0.05, -0.03, 5)", "down must be above 0 and below 1"),
    ("Barrier(0.05, 0.03, 0)", "bars must be a whole number of bars from 1"),
    ("Barrier(0.05, 0.03, 2.5)", "bars must be a whole number of bars from 1"),
    ("Barrier(0.05, 0.03, C)", "C is not a Parameters name"),
    ("Barrier(0.05, 0.03, 5) and FwdRet(5) > 0", "Barrier(...) is a whole target"),
    ("not Barrier(0.05, 0.03, 5)", "Barrier(...) is a whole target"),
    ("Barrier(0.05, 0.03, 5) > 0.5", "Barrier(...) is a whole target"),
])
def test_barrier_refusals_name_the_rule(text, problem):
    with pytest.raises(ValueError, match=problem.replace("(", r"\(").replace(")", r"\)").replace(".", r"\.")):
        parse_target(text)


# --- labels on hand-built bars ---------------------------------------------------------------------------------------


def _bars(cases: dict[str, dict[int, tuple[float, float]]], rows: int = 6):
    """Every open 100 and every bar High 101, Low 99, except the (High, Low) given per case column and row."""
    names = list(cases)
    O = np.full((rows, len(names)), 100.0)
    H, L = np.full_like(O, 101.0), np.full_like(O, 99.0)
    for j, name in enumerate(names):
        for row, (high, low) in cases[name].items():
            H[row, j], L[row, j] = high, low
    return names, O, H, L


def _label(names, O, H, L, member=None, meta=None, text=TARGET, dates=None):
    C = O.copy()
    dates = pd.bdate_range("2024-01-02", periods=len(O)) if dates is None else dates
    member = np.isfinite(C) if member is None else member
    return labels(parse_target(text), O, C, member, dates, names, meta, H=H, L=L)


def test_barrier_labels_on_hand_built_bars():
    names, O, H, L = _bars({
        "up_first": {1: (106, 99)},
        "down_first": {1: (104, 96), 2: (110, 99)},
        "both_on_one_bar": {1: (106, 96)},
        "neither": {1: (104, 98), 2: (104, 98), 3: (104.9, 97.1)},
        "up_on_the_last_bar": {3: (105, 99)},
        "down_on_the_last_bar": {3: (101, 97)},
        "after_the_window": {4: (120, 99)},
    })
    out = _label(names, O, H, L)
    np.testing.assert_array_equal(out.y[0], [1, 0, 0, 0, 1, 0, 0])
    assert out.k == BARS


def test_a_first_bar_low_below_the_stop_counts_as_the_stop():
    # The entry is the first bar's open, so its Low below the stop is a stop even when its High (or a later bar's)
    # passes the profit level: the bar touches both, or the stop comes first.
    names, O, H, L = _bars({"gap_down": {1: (100.5, 90)}, "wide_first_bar": {1: (130, 90)},
                            "stop_then_up": {1: (101, 96.9), 2: (200, 150)}})
    np.testing.assert_array_equal(_label(names, O, H, L).y[0], [0, 0, 0])


def test_levels_follow_the_next_open_not_the_signal_bar():
    names, O, H, L = _bars({"a": {}})
    O[0, 0] = 50.0          # the signal bar's own open is not the entry
    O[1, 0] = 200.0         # the entry: profit level 210, stop 194
    H[1:4, 0], L[1:4, 0] = 209.0, 195.0
    H[2, 0] = 210.0
    assert _label(["a"], O, H, L).y[0, 0] == 1.0


def test_a_missing_bar_before_the_outcome_gives_no_label_and_after_it_changes_nothing():
    names, O, H, L = _bars({"missing_first": {2: (nan, nan)}, "missing_after_up": {1: (106, 99), 2: (nan, nan)},
                            "missing_entry": {}})
    O[1, 2] = nan
    out = _label(names, O, H, L)
    assert np.isnan(out.y[0, 0]) and out.y[0, 1] == 1.0 and np.isnan(out.y[0, 2])


def test_the_label_completes_after_all_its_bars_even_when_a_level_was_reached_on_the_first():
    names, O, H, L = _bars({"a": {1: (106, 99)}, "b": {}})
    out = _label(names, O, H, L)
    # Six rows, bars 3: rows 0 to 2 complete (t + 3 <= 5), rows 3 to 5 are pending.
    assert np.isfinite(out.y[:3]).all() and np.isnan(out.y[3:]).all()
    assert out.counts["pending"] == 6 and out.counts["labels"] == 6
    # Prefix rule: a label complete by row 4 does not change when row 5 changes.
    H2 = H.copy()
    H2[5] = 500.0
    np.testing.assert_array_equal(_label(names, O[:5], H2[:5], L[:5]).y[:2], out.y[:2])


def test_labels_exist_only_for_members_on_the_signal_bar():
    names, O, H, L = _bars({"a": {1: (106, 99)}})
    member = np.ones(O.shape, dtype=bool)
    member[0, 0] = False
    out = _label(names, O, H, L, member=member)
    assert np.isnan(out.y[0, 0]) and np.isfinite(out.y[1, 0])


def test_a_barrier_needs_high_and_low():
    O = np.full((6, 1), 100.0)
    with pytest.raises(ValueError, match="needs the High and Low"):
        labels(parse_target(TARGET), O, O, np.ones(O.shape, dtype=bool), pd.bdate_range("2024-01-02", periods=6),
               ["a"])


def test_a_dated_delisting_ends_the_scan_and_an_unknown_ending_leaves_open_rows_missing():
    # Ten rows; the symbol's last bar is row 4. Rows 2 and 3 have bars past it (t + 3 > 4) and complete after the
    # delisting day (t + 3 >= 5): neither level by row 4 gives 0; a level before then gives its label.
    names, O, H, L = _bars({"DEL": {}, "END": {}, "UP": {3: (106, 99)}}, rows=10)
    for values in (O, H, L):
        values[5:] = nan
    dates = pd.bdate_range("2024-01-02", periods=10)
    day = dates[4].strftime("%Y-%m-%d")
    meta = {"DEL": {"delist_date": day}, "UP": {"delist_date": day}}
    O = np.concatenate([O, np.full((10, 1), 100.0)], axis=1)   # one full symbol, so the panel runs past row 4
    H = np.concatenate([H, np.full((10, 1), 101.0)], axis=1)
    L = np.concatenate([L, np.full((10, 1), 99.0)], axis=1)
    out = _label([*names, "AAA"], O, H, L, meta=meta, dates=dates)
    np.testing.assert_array_equal(out.y[:5, 0], [0, 0, 0, 0, nan])     # dated: rows 2 and 3 are valued at 0
    np.testing.assert_array_equal(out.y[:5, 1], [0, 0, nan, nan, nan])  # no date: they stay missing
    np.testing.assert_array_equal(out.y[:5, 2], [1, 1, 1, 0, nan])     # the High on row 3 reached first
    assert out.counts["delisting_valued"] == 4


def tick(price):
    return round_price_nearest_step(price, 0.01 if abs(price) >= 1 else 0.0001)


def test_on_a_random_panel_every_label_follows_the_scan_rule():
    panel = lf.walk(seed=4, days=120, symbols=8)
    out = labels(parse_target("Barrier(0.02, 0.015, 4)"), panel.O, panel.C, panel.member, panel.dates,
                 panel.symbols, H=panel.H, L=panel.L)
    d = len(panel.dates)
    for t in range(d):
        for j in range(len(panel.symbols)):
            if t + 4 > d - 1:
                assert np.isnan(out.y[t, j])
                continue
            entry, expected = panel.O[t + 1, j], 0.0
            for s in range(1, 5):
                # The engine's levels: FillPrice times the factor, rounded to the default tick (0.01 at or above 1);
                # FillPrice is the open on the entry bar and the entry booked at the tick later.
                base = entry if s == 1 else tick(entry)
                stop, profit = tick(base * (1 - 0.015)), tick(base * (1 + 0.02))
                o, c = panel.O[t + s, j], panel.C[t + s, j]
                stopped, reached = panel.L[t + s, j] <= stop, panel.H[t + s, j] >= profit
                if stopped and reached:   # the engine's same-bar rule (engine.rs ``ambiguity``), long side
                    expected = 0.0 if o <= stop else 1.0 if o >= profit else 0.0 if c >= o else 1.0
                    break
                if stopped or reached:
                    expected = float(reached)
                    break
            assert out.y[t, j] == expected, (t, j)
    assert 0.2 < np.nanmean(out.y) < 0.8


def test_the_report_says_how_a_barrier_label_is_made():
    text = _label_text(parse_target("Barrier(0.05, 0.03, 10)"))
    assert text == ("1 when a High in bars t+1 to t+10 reaches O[t+1] * 1.05 before a Low reaches O[t+1] * 0.97 (a bar "
                    "that touches both is decided by the engine's same-bar rule), else 0, known at the close of bar t+10")


# --- a run with a row condition and a Barrier target -----------------------------------------------------------------


def _run(panel, *, audit=False, model="logistic", rows="R"):
    specs = learn_specs({"learn": [pt.Learn("Barrier(0.01, 0.01, 3)", ["F"], alias="Pred", model=model, retrain=40,
                                            window=150, rows=rows)]})
    condition = (np.arange(len(panel.dates))[:, None] % 3 != 0) & (panel.feature > -0.01)
    features = {"__learn_feature__0_0": panel.feature, "__learn_rows__0": condition.astype(float)}
    options = {"trading_days_per_year": 252, **({"learn_audit": {}} if audit else {})}
    out = prepass.run_learn(specs, features, panel.O, panel.C, panel.member, panel.dates, list(panel.symbols),
                            options, H=panel.H, L=panel.L)
    return out, condition


def test_rows_and_barrier_forecast_only_where_the_condition_holds_and_the_report_names_it():
    panel = lf.planted_edge(seed=2, days=500, symbols=8)
    (outputs, block, _), condition = _run(panel)
    pred = outputs["Pred"]
    assert np.isnan(pred[~condition]).all()
    assert np.isfinite(pred[condition][len(panel.symbols) * 200:]).all()
    assert ((pred[np.isfinite(pred)] > 0) & (pred[np.isfinite(pred)] < 1)).all()
    (item,) = block["items"]
    assert item["rows_filter"] == "R" and item["output"] == "probability" and item["skill"]["dates"] > 100
    lines = learn_lines(block)
    assert lines[0].startswith("Learn Pred (rows: R): Learn(target = Barrier(0.01, 0.01, 3), features = [F], rows = R")


@pytest.mark.parametrize("model", ["logistic", "random_forest"])
def test_the_audit_cut_test_passes_with_rows_and_barrier(model):
    if model == "random_forest":
        pytest.importorskip("sklearn")
    panel = lf.planted_edge(seed=5, days=420, symbols=6)
    (_, block, _), _ = _run(panel, audit=True, model=model)
    (item,) = block["items"]
    assert item["audit"]["cut"]["status"] == "pass", audit_lines(block)


def test_an_exact_touch_of_either_level_counts():
    # Entry 100, Barrier(0.1, 0.1, 3): levels 110 and 90, which 100 * 1.1 and 100 * 0.9 miss by a last bit.
    names, O, H, L = _bars({"high_at_110": {1: (110.0, 99)}, "low_at_90_then_up": {1: (101, 90.0), 2: (130, 99)},
                            "just_short": {1: (109.99, 90.01), 2: (109.99, 90.01), 3: (109.99, 90.01)}})
    np.testing.assert_array_equal(_label(names, O, H, L, text="Barrier(0.1, 0.1, 3)").y[0], [1, 0, 0])
    names, O, H, L = _bars({"low_at_90_then_up": {1: (101, 90.01), 2: (130, 99)}})
    assert _label(names, O, H, L, text="Barrier(0.1, 0.1, 3)").y[0, 0] == 1   # a near miss of the stop is no stop


@pytest.mark.parametrize("dtype, profit", [(np.float32, [0, 0, 0, 1, 1]), (np.float64, [1, 0, 0, 1, 1])])
def test_levels_are_rounded_to_the_tick_and_compared_exactly_at_the_input_precision(dtype, profit):
    # Barrier(0.1, 0.1, 1), as the engine's bracket FillPrice * 1.1 and FillPrice * 0.9 (Codex M2 fix check 1): each
    # level is rounded to the default tick, 0.01. 10.10 -> 11.11 is reached at a High of 11.11 on 64-bit prices but
    # not on 32-bit ones (the engine's storage; 11.11 as 32 bits is below 11.11); 9.99 -> 8.991 rounds to a stop of
    # 8.99, which a Low of 8.991 misses; 100,000 -> 110,000 is missed at 109,999.95 and the stop 90,000 at 90,000.05;
    # 100.04 -> 110.044 rounds to 110.04, which a High of 110.04 reaches.
    O = np.tile([10.10, 9.99, 100000, 100000, 100.04], (2, 1)).astype(dtype)
    H, L = O.copy(), O.copy()
    H[1] = [11.11, 9.99, 109999.95, 110001, 110.04]
    L[1] = [10.10, 8.991, 100000, 90000.05, 100.04]
    names = ["profit", "missed_stop", "missed_profit", "profit_past_a_missed_stop", "rounded_profit"]
    np.testing.assert_array_equal(_label(names, O, H, L, text="Barrier(0.1, 0.1, 1)").y[0], profit)


def test_a_level_reached_before_a_delisting_does_not_wait_for_the_delisting_day():
    # Hourly bars, three a day. DEL's last bar is row 3 (the first bar of its delisting day); row 1 reaches the profit
    # level on row 2. An extra print later that day (row 4) must not change row 1's label, and neither may waiting for
    # the delisting day to end: the outcome was decided on row 2.
    dates = pd.DatetimeIndex([f"2024-01-0{day} {hour}:00" for day in (2, 3, 4) for hour in (10, 11, 12)])
    meta = {"DEL": {"delist_date": "2024-01-03"}}

    def run(last):
        names, O, H, L = _bars({"DEL": {2: (110, 99)}, "AAA": {}}, rows=9)
        for values in (O, H, L):
            values[last + 1:, 0] = nan
        return _label(names, O, H, L, meta=meta, dates=dates).y[:, 0]

    without, with_print = run(3), run(4)
    assert without[1] == with_print[1] == 1.0
    assert np.isnan(without[2])   # undecided by row 3: it still depends on the rest of the delisting day


def test_a_run_without_a_barrier_never_reads_high_and_low():
    class Untouchable:
        def __getitem__(self, key):
            raise AssertionError("read High or Low")

        def __array__(self, *args, **kwargs):
            raise AssertionError("copied High or Low")

    panel = lf.planted_edge(seed=2, days=300, symbols=6)
    specs = learn_specs({"learn": [pt.Learn("FwdRet(3)", ["F"], alias="Pred", model="ridge", retrain=40,
                                            window=150)]})
    outputs, _, _ = prepass.run_learn(specs, {"__learn_feature__0_0": panel.feature}, panel.O, panel.C, panel.member,
                                      panel.dates, list(panel.symbols), {"trading_days_per_year": 252},
                                      H=Untouchable(), L=Untouchable())
    assert np.isfinite(outputs["Pred"]).any()


# --- M1: the short side and levels as formulas ---------------------------------------------------------------------

SHORT = "Barrier(0.05, 0.03, 3, side = short)"


@pytest.mark.parametrize("text, canonical, side, levels", [
    ("Barrier(0.05, 0.03, 10, side = short)", "Barrier(0.05, 0.03, 10, side = short)", "short", None),
    ("Barrier(0.05, 0.03, 10, side = long)", "Barrier(0.05, 0.03, 10)", "long", None),
    ("barrier(0.05, 0.03, 10, Side = Short)", "Barrier(0.05, 0.03, 10, side = short)", "short", None),
    ("Barrier(2 * ATR(14) / C,  ATR(14)/C, 10)", "Barrier(2 * ATR(14) / C, ATR(14)/C, 10)", "long",
     ("2 * ATR(14) / C", "ATR(14)/C")),
    ("Barrier(Max(ATR(14) / C, 0.01), 0.03, 5, side = short)", "Barrier(Max(ATR(14) / C, 0.01), 0.03, 5, side = short)",
     "short", ("Max(ATR(14) / C, 0.01)", None)),
])
def test_side_and_formula_levels_parse_to_a_canonical_text_that_reads_back(text, canonical, side, levels):
    target = parse_target(text)
    assert (target.kind, target.side, target.levels, target.canonical) == ("barrier", side, levels, canonical)
    assert parse_target(target.canonical) == parse_target(canonical)
    assert parse_target(target.canonical).canonical == canonical


def test_an_existing_barrier_target_is_unchanged():
    target = parse_target("Barrier(0.05, 0.03, 10)")
    assert (target.side, target.levels, target.canonical) == ("long", None, "Barrier(0.05, 0.03, 10)")


@pytest.mark.parametrize("text, problem", [
    ("Barrier(0.05, 0.03, 5, side = sideways)", "side must be long or short"),
    ("Barrier(0.05, 0.03, 5, short)", "side must be long or short"),
    ("Barrier(1, 0.03, 5, side = short)", "up must be above 0 and below 1"),
    ("Barrier(0.05, 0, 5, side = short)", "down must be above 0"),
    ("Barrier(0.05, 0.03, 5, side = short, 1)", "Barrier takes up, down and bars"),
    ("Barrier(0.05, 0.03, ATR(14), side = short)", "bars must be a number or a Parameters name"),
])
def test_side_refusals_name_the_rule(text, problem):
    with pytest.raises(ValueError, match=problem):
        parse_target(text)


def test_short_barrier_labels_on_hand_built_bars():
    # Entry 100: the profit level is 95 (a Low reaches it), the stop 103 (a High reaches it).
    names, O, H, L = _bars({
        "profit_first": {1: (101, 94)},
        "stop_first": {1: (104, 99), 2: (101, 90)},
        "both_on_one_bar": {1: (104, 94)},
        "neither": {1: (102, 96), 2: (102.9, 95.1)},
        "profit_on_the_last_bar": {3: (101, 95)},
        "stop_on_the_last_bar": {3: (103, 99)},
        "after_the_window": {4: (101, 80)},
    })
    out = _label(names, O, H, L, text=SHORT)
    np.testing.assert_array_equal(out.y[0], [1, 0, 0, 0, 1, 0, 0])
    assert out.k == BARS and "bad_level" not in out.counts


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_short_levels_are_rounded_to_the_tick_and_compared_exactly(dtype):
    # Barrier(0.1, 0.1, 1, side = short): 10.10 -> 9.09 is the profit level, reached at a Low of 9.09 on 64-bit
    # prices only (9.09 as 32 bits is above 9.09); 9.99 -> 10.989 rounds to a stop of 10.99, which a High of 10.989
    # misses; 100,000 -> 90,000 is missed at 90,000.05 and the stop 110,000 at 109,999.95;
    # 100.04 -> 110.044 rounds to a stop of 110.04, which a High of 110.04 reaches.
    O = np.tile([10.10, 9.99, 100000, 100000, 100.04], (2, 1)).astype(dtype)
    H, L = O.copy(), O.copy()
    H[1] = [10.10, 10.989, 100000, 109999.95, 110.04]
    L[1] = [9.09, 9.99, 90000.05, 89999, 100.04]
    names = ["profit", "missed_stop", "missed_profit", "profit_past_a_missed_stop", "rounded_stop"]
    out = _label(names, O, H, L, text="Barrier(0.1, 0.1, 1, side = short)")
    np.testing.assert_array_equal(out.y[0], [float(dtype == np.float64), 0, 0, 1, 0])


def test_a_short_barrier_is_a_long_barrier_on_inverted_prices():
    # Unrounded levels (a SymInfo tick of 0): a tick on the inverted prices is a different grid.
    panel = lf.walk(seed=8, days=200, symbols=6)
    up, down = 0.02, 0.015
    meta = {symbol: {"tick_size": 0.0} for symbol in panel.symbols}
    short = labels(parse_target(f"Barrier({up}, {down}, 4, side = short)"), panel.O, panel.C, panel.member,
                   panel.dates, panel.symbols, meta, H=panel.H, L=panel.L)
    mirror = labels(parse_target(f"Barrier({up / (1 - up)!r}, {down / (1 + down)!r}, 4)"), 1 / panel.O, 1 / panel.C,
                    panel.member, panel.dates, panel.symbols, meta, H=1 / panel.L, L=1 / panel.H)
    np.testing.assert_array_equal(short.y, mirror.y)
    assert 0.2 < np.nanmean(short.y) < 0.8


def _formula_label(names, O, H, L, up, down, text="Barrier(U, D, 3)"):
    C = O.copy()
    dates = pd.bdate_range("2024-01-02", periods=len(O))
    return labels(parse_target(text), O, C, np.isfinite(C), dates, names, H=H, L=L,
                  levels={"up": np.asarray(up, dtype=float), "down": np.asarray(down, dtype=float)})


def test_formula_levels_are_read_per_row_on_the_signal_bar():
    names, O, H, L = _bars({"wide": {1: (104, 99)}, "tight": {1: (104, 99)}, "tight_stop": {1: (101, 98.5)}})
    up = np.full(O.shape, 0.05)
    down = np.full(O.shape, 0.03)
    up[0, 1] = 0.03          # tight: profit level 103, which the High 104 reaches
    down[0, 2] = 0.01        # tight_stop: stop 99, which the Low 98.5 reaches
    out = _formula_label(names, O, H, L, up, down)
    np.testing.assert_array_equal(out.y[0], [0, 1, 0])
    # A level on a later row never changes row 0's label.
    later_up, later_down = up.copy(), down.copy()
    later_up[1:], later_down[1:] = 0.001, 0.5
    np.testing.assert_array_equal(_formula_label(names, O, H, L, later_up, later_down).y[0], out.y[0])
    # The short side reads the same arrays.
    short = _formula_label(names, O, H, L, up, down, "Barrier(U, D, 3, side = short)")
    np.testing.assert_array_equal(short.y[0], [0, 0, 0])


def test_bad_levels_give_no_label_and_are_counted():
    names, O, H, L = _bars({"a": {1: (106, 99)}, "b": {1: (106, 99)}, "c": {}, "d": {}, "e": {}, "f": {}})
    up = np.full(O.shape, 0.05)
    down = np.full(O.shape, 0.03)
    up[0, 0], up[0, 1], up[0, 2] = nan, 0.0, -0.1
    down[0, 3], down[0, 4] = 1.0, np.inf
    down[1, 5] = 1.5
    out = _formula_label(names, O, H, L, up, down)
    assert np.isnan(out.y[0, :5]).all() and out.y[0, 5] == 0 and np.isnan(out.y[1, 5])
    assert out.counts["bad_level"] == 6
    # On the short side an up of 1 or more is bad and a down above 1 is fine.
    short_up, short_down = np.full(O.shape, 0.05), np.full(O.shape, 0.03)
    short_up[0, 0], short_down[0, 1] = 1.0, 1.5
    short = _formula_label(names, O, H, L, short_up, short_down, "Barrier(U, D, 3, side = short)")
    assert np.isnan(short.y[0, 0]) and short.y[0, 1] == 0 and short.counts["bad_level"] == 1


def test_formula_levels_need_their_values():
    names, O, H, L = _bars({"a": {}})
    with pytest.raises(ValueError, match="needs the values of its formula levels"):
        labels(parse_target("Barrier(U, 0.03, 3)"), O, O, np.ones(O.shape, dtype=bool),
               pd.bdate_range("2024-01-02", periods=len(O)), names, H=H, L=L)


def test_the_report_says_the_side_and_the_formula_levels():
    assert _label_text(parse_target("Barrier(0.05, 0.03, 10, side = short)")) == (
        "short: 1 when a Low in bars t+1 to t+10 reaches O[t+1] * 0.95 before a High reaches O[t+1] * 1.03 (a bar "
        "that touches both is decided by the engine's same-bar rule), else 0, known at the close of bar t+10")
    assert _label_text(parse_target("Barrier(2 * ATR(14) / C, 0.03, 5)")) == (
        "1 when a High in bars t+1 to t+5 reaches O[t+1] * (1 + up) before a Low reaches O[t+1] * 0.97 (a bar that "
        "touches both is decided by the engine's same-bar rule), else 0, with up = 2 * ATR(14) / C on bar t, known at "
        "the close of bar t+5")


# --- M1 specs, the run and the audit ---------------------------------------------------------------------------------


def test_a_spec_keeps_formula_levels_and_a_rebuild_keeps_them():
    spec = pt.Learn("Barrier(2 * ATR(14) / C, ATR(14) / C, 10, side = short)", ["C / O - 1"], alias="Pred",
                    model="logistic")
    assert spec["levels"] == {"up": "2 * ATR(14) / C", "down": "ATR(14) / C"}
    assert spec["target"] == "Barrier(2 * ATR(14) / C, ATR(14) / C, 10, side = short)"
    engine = {**spec, "levels": {"up": "2 * atr(14) / c", "down": "atr(14) / c"}}   # as rts_import rewrites them
    assert learn_specs({"learn": [engine]}) == [engine]
    plain = pt.Learn("Barrier(0.05, 0.03, 10, side = short)", ["C / O - 1"], alias="Pred", model="logistic")
    assert "levels" not in plain


@pytest.mark.parametrize("target, problem", [
    ("Barrier(FwdRet(3), 0.03, 5)", "level up (FwdRet(3)) reads FwdRet(...), which looks at future bars"),
    ("Barrier(0.05, Barrier(0.1, 0.1, 2), 5)", "level down (Barrier(0.1, 0.1, 2)) reads Barrier(...)"),
])
def test_a_forward_helper_written_in_a_level_is_refused(target, problem):
    with pytest.raises(ValueError, match=problem.replace("(", r"\(").replace(")", r"\)").replace(".", r"\.")):
        pt.Learn(target, ["C / O - 1"], alias="Pred", model="logistic")


def _level_run(panel, target, *, rows="C > C[3]", audit=False, library=None, extra=None, strategy_entry="Pred > 0.5"):
    import warnings

    from photontest.engine.run import run_backtest

    learn = pt.Learn(target, ["C / O - 1", "C / C[1] - 1"], alias="Pred", model="logistic", retrain=20, window=120,
                     rows=rows)
    strategy = pt.AdvancedStrategy(name="Q", side="long", entry_setup=strategy_entry, exit_rule="bars_held >= 2",
                                   setup_score="Pred", qty_type="percent", quantity=0.2, max_positions=3)
    options = {"allocator_mode": "realtest", "core": "python", "learn": [learn, *(extra or [])],
               "library": dict(library or {}), **({"learn_audit": {}} if audit else {})}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest([strategy], panel.frame(), 100_000.0, options)
    return result[0] if isinstance(result, list) else result


@pytest.mark.parametrize("target, library, extra, problem", [
    ("Barrier(UntilTrue(C > O, 5) / 100, 0.03, 5)", {}, None, "target Barrier(UntilTrue(C > O, 5) / 100, 0.03, 5): "
                                                             "Learn target"),   # the formula reader refuses it
    ("Barrier(0.05, Band, 5)", {"Band": "Peek / 100", "Peek": "UntilTrue(C > O, 5)"}, None,
     "level down (Band) through 'Band' -> 'Peek': UntilTrue(...) looks at future bars"),
    ("Barrier(Other / 10, 0.03, 5)", {}, "other", "level up (Other / 10): reads Learn 'Other'"),
    ("Barrier(0.05, Band, 5)", {"Band": "Other / 10"}, "other", "level down (Band) through 'Band': reads Learn 'Other'"),
    ("Barrier(0.05, Band, 5)", {"Band": "BarsHeld / 100"}, None, "level down (Band) through 'Band': 'barsheld' needs "
                                                                 "the run's positions"),
])
def test_a_level_that_cannot_be_read_is_refused_with_the_path(monkeypatch, target, library, extra, problem):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    others = [pt.Learn("FwdRet(5)", ["C / O - 1"], alias="Other", model="ridge")] if extra else None
    with pytest.raises(ValueError) as error:
        _level_run(lf.planted_edge(seed=2, days=160, symbols=6), target, library=library, extra=others)
    assert f"Learn 'Pred' {problem}" in str(error.value) or f"Learn 'Pred': {problem}" in str(error.value), \
        str(error.value)
    assert "untiltrue" in str(error.value).casefold() or "untiltrue" not in target.casefold()


def test_formula_levels_run_through_the_engine_and_name_bad_levels_in_the_report(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=2, days=320, symbols=6)
    row = _level_run(panel, "Barrier(2 * ATR(5) / C, ATR(5) / C, 5, side = short)")
    (item,) = row["learn"]["items"]
    assert item["target"] == "Barrier(2 * ATR(5) / C, ATR(5) / C, 5, side = short)"
    assert item["fits"] > 5 and item["first_forecast"] and row["trades"]
    # ATR(5) has no value on the first bars, so those rows have no label: the report counts and names them.
    assert item["rows"]["bad_level"] > 0
    assert any("level" in note and "no label" in note for note in item["warnings"]), item["warnings"]


def test_the_audit_cut_test_rebuilds_formula_levels_and_passes(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=5, days=420, symbols=6)
    row = _level_run(panel, "Barrier(2 * ATR(5) / C, ATR(5) / C, 5, side = short)", audit=True)
    (item,) = row["learn"]["items"]
    assert item["audit"]["cut"]["status"] == "pass", audit_lines(row["learn"])


def test_the_cut_test_with_formula_levels_fails_a_fit_that_peeks_one_row(monkeypatch):
    import photontest.learn.fit as fit_module

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    original = fit_module.walk_forward

    def peeking(features, labels, *args, **kwargs):
        import dataclasses

        y = np.asarray(labels.y, dtype=np.float64)
        ahead = np.full(y.shape, np.nan)
        step = int(labels.k) + 1
        ahead[:-step] = y[step:]
        return original(features, dataclasses.replace(labels, y=ahead), *args, **kwargs)

    monkeypatch.setattr(fit_module, "walk_forward", peeking)
    panel = lf.planted_edge(seed=5, days=420, symbols=6)
    row = _level_run(panel, "Barrier(2 * ATR(5) / C, ATR(5) / C, 5, side = short)", audit=True)
    (item,) = row["learn"]["items"]
    assert item["audit"]["cut"]["status"] == "fail", audit_lines(row["learn"])


def test_a_level_that_reads_the_test_end_date_is_refused(monkeypatch):
    # ?EndDate is the run's last test date: on history cut earlier it is another number, so the level (and every
    # label it gives) would depend on where the data ends. The run refuses it before fitting.
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=5, days=420, symbols=6)
    middle = int(panel.dates[260].strftime("%Y%m%d"))
    with pytest.raises(ValueError, match=r"Learn 'Pred' level up \(0\.01 \+ 0\.02 \* \(__rts_enddate > \d+\)\): "
                                         r"reads \?EndDate"):
        _level_run(panel, f"Barrier(0.01 + 0.02 * (__rts_enddate > {middle}), 0.01, 5)", audit=True)
    # The same level with a fixed number runs, and its cut test passes.
    row = _level_run(panel, "Barrier(0.01 + 0.02 * (C > 0), 0.01, 5)", audit=True)
    assert row["learn"]["items"][0]["audit"]["cut"]["status"] == "pass", audit_lines(row["learn"])


def test_a_run_learn_audit_without_a_rebuild_does_not_run_the_cut_test_for_formula_levels():
    panel = lf.planted_edge(seed=5, days=420, symbols=6)
    specs = learn_specs({"learn": [pt.Learn("Barrier(U, 0.01, 3)", ["F"], alias="Pred", model="logistic", retrain=40,
                                            window=150)]})
    features = {"__learn_feature__0_0": panel.feature, "__learn_level__0_up": np.full(panel.C.shape, 0.01)}
    _, block, _ = prepass.run_learn(specs, features, panel.O, panel.C, panel.member, panel.dates, list(panel.symbols),
                                    {"trading_days_per_year": 252, "learn_audit": {}}, H=panel.H, L=panel.L)
    cut = block["items"][0]["audit"]["cut"]
    assert cut["status"] == "not run" and "rebuilt" in cut["reason"]


def test_a_publication_with_a_short_formula_level_barrier_predicts_new_rows_as_the_backtest(tmp_path, monkeypatch):
    # Live is capable with no live code change: the publish run computes the levels, the features run ignores them.
    import warnings

    from photontest.engine.run import _run_backtest_scheduled
    from photontest.learn import fit as fit_module
    from photontest.learn.publish import decoded_fit, read, write

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    frame = lf.planted_edge(seed=7, days=300, symbols=5).frame()
    spec = pt.Learn("Barrier(2 * ATR(5) / C, ATR(5) / C, 5, side = short)", ["C / O - 1", "C / C[1] - 1"],
                    alias="Pred", model="logistic", rows="C > C[3]", retrain=20, window=150)
    strategy = pt.AdvancedStrategy(name="Q", side="long", entry_setup="Pred > 0.5", exit_rule="bars_held >= 2",
                                   setup_score="Pred", qty_type="percent", quantity=0.1, max_positions=4)
    options = {"allocator_mode": "realtest", "core": "python", "rt_source_lifecycle": True, "learn": [spec]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        published = _run_backtest_scheduled([strategy], frame, 1e5, dict(options), learn_only="publish")
        prepared = _run_backtest_scheduled([strategy], frame, 1e5, dict(options), learn_only="features")
    item = published["fits"]["Pred"]
    c = int(item["fits"][-1]["cutoff_row"])
    write(tmp_path, "Pred", spec=spec, kind=item["kind"], through="2017-01-01", fits=item["fits"],
          symbols=item["symbols"], dates=published["dates"][:c + 1], values=published["outputs"]["Pred"][:c + 1])
    found = read(tmp_path, "Pred")
    rows = slice(c + 1, None)
    features = [np.asarray(prepared["features"][f"__learn_feature__0_{j}"])[rows] for j in range(2)]
    held = np.asarray(prepared["features"]["__learn_rows__0"])[rows]
    forecast = fit_module.predict_rows(features, decoded_fit(found.fits[-1], prepared["symbols"]), kind=found.kind,
                                       rows=held)
    expected = np.asarray(published["outputs"]["Pred"])[rows]
    np.testing.assert_allclose(forecast, expected, rtol=1e-12, atol=0)
    assert np.isfinite(expected).any()


# --- M1 in RTS scripts -----------------------------------------------------------------------------------------------

from tests.test_learn_knobs import HEAD, _write, rts_folder  # noqa: E402,F401  (the fixture writes bars.csv)

LEVEL_SCRIPT = HEAD + """
Library:
    Span: Arg1 * ATR(5) / C

Data:
    IBS: (C - L) / (H - L)
    Fade: Learn(target = Barrier(Span(2),  ATR(5) / C, 5, side = short),
                features = [IBS, RSI(C, 2), C / MA(C, 20) - 1],
                rows = C < MA(C, 20),
                model = logistic, retrain = 20, window = 150)

Strategy: Odds
    Side: Short
    EntrySetup: Fade > 0.4
    ExitRule: BarsHeld >= 5
    SetupScore: Fade
    MaxPositions: 3
    QtyType: Percent
    Quantity: 30
"""


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_an_rts_run_labels_a_barrier_on_the_default_tick_and_a_python_api_run_does_not(rts_folder, monkeypatch, core):
    # Codex M2 fix check 1: the labels of an RTS run round the levels as the run's bracket does (no PriceRound:
    # RealTest's default tick, engine option rt_default_tick); a run through the Python API rounds nothing.
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    from photontest.learn import targets
    from photontest.realtest_execution import run_rts

    seen = []
    original = targets.labels

    def spy(*args, **kwargs):
        seen.append(kwargs.get("default_tick"))
        return original(*args, **kwargs)

    monkeypatch.setattr(targets, "labels", spy)
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    run_rts(_write(rts_folder, LEVEL_SCRIPT), engine_options={"core": core})
    assert seen == [True]
    seen.clear()
    _run(lf.planted_edge(seed=5, days=300, symbols=6))
    assert seen == [False]


def test_an_rts_level_formula_is_normalized_and_its_library_call_expanded(rts_folder):
    from photontest.learn.spec import parse_learn_item, pinned_line, resolve_settings
    from photontest.rts_import import import_rts

    config, notes = import_rts(_write(rts_folder, LEVEL_SCRIPT), read_bars=False)
    assert not [note for note in notes if note.level == "error"], notes
    (spec,) = config["engine_options"]["learn"]
    assert spec["target_text"] == "Barrier(Span(2), ATR(5) / C, 5, side = short)"
    assert set(spec["levels"]) == {"up", "down"}
    assert "span" not in spec["levels"]["up"].casefold() and "atr" in spec["levels"]["up"].casefold()
    assert "span" not in spec["target"].casefold() and spec["target"].endswith(", 5, side = short)")
    assert learn_specs({"learn": [spec]}) == [spec]
    line = pinned_line(resolve_settings(spec, intraday=False, trading_days_per_year=252, bars_per_session=1))
    again, problems = parse_learn_item("Fade", line)
    assert not problems and again["target"] == spec["target"]


def test_an_rts_level_refused_by_the_feature_rules_names_the_level(rts_folder):
    from photontest.rts_check import check_rts

    text = LEVEL_SCRIPT.replace("Barrier(Span(2),  ATR(5) / C, 5, side = short)", "Barrier(Fade / 10, 0.03, 5)")
    found = [item.message for item in check_rts(_write(rts_folder, text)) if item.severity == "error"]
    assert len(found) == 1 and "level up (Fade / 10): reads Learn 'Fade'" in found[0], found


def _rts_forecasts(monkeypatch, path, core="python"):
    from photontest.realtest_execution import run_rts

    seen = []
    original = prepass.run_learn

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append({alias: np.array(values) for alias, values in out[0].items()})
        return out

    monkeypatch.setattr(prepass, "run_learn", spy)
    result = run_rts(path, engine_options={"core": core})
    monkeypatch.setattr(prepass, "run_learn", original)
    return seen[-1], result


def test_a_library_call_in_a_level_gives_the_same_forecasts_as_the_written_out_formula(rts_folder, monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    called, _ = _rts_forecasts(monkeypatch, _write(rts_folder, LEVEL_SCRIPT))
    written = LEVEL_SCRIPT.replace("Barrier(Span(2),", "Barrier(2 * ATR(5) / C,")
    plain, _ = _rts_forecasts(monkeypatch, _write(rts_folder, written, "written.rts"))
    np.testing.assert_array_equal(called["Fade"], plain["Fade"])
    assert np.isfinite(called["Fade"]).sum() > 200


def test_formula_levels_give_the_same_forecasts_and_trades_on_both_cores(rts_folder, monkeypatch):
    pytest.importorskip("photon_rust_core")
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    path = _write(rts_folder, LEVEL_SCRIPT)
    python_forecasts, python = _rts_forecasts(monkeypatch, path, "python")
    rust_forecasts, rust = _rts_forecasts(monkeypatch, path, "rust_only")
    assert rust.core_path == "rust", rust.core_fallback
    np.testing.assert_array_equal(python_forecasts["Fade"], rust_forecasts["Fade"])
    assert len(python.results[0]["trades"]) > 5
    pd.testing.assert_frame_equal(pd.DataFrame(python.results[0]["trades"]), pd.DataFrame(rust.results[0]["trades"]))


# --- M2: the outcome of a Barrier row (the take or skip table) --------------------------------------------------------


def _outcome(cases, opens, closes, text=TARGET, rows=6, meta=None, dates=None):
    names, O, H, L = _bars(cases, rows=rows)
    for (row, j), value in opens.items():
        O[row, j] = value
    C = O.copy()
    for (row, j), value in closes.items():
        C[row, j] = value
    dates = pd.bdate_range("2024-01-02", periods=rows) if dates is None else dates
    return labels(parse_target(text), O, C, np.isfinite(C), dates, names, meta, H=H, L=L)


def test_a_long_barrier_outcome_is_the_bracket_payoff_with_the_gap_rule():
    # Entry O[1] = 100, profit level 105, stop 97. A level pays its return; a bar that opens beyond it pays its open
    # (the engine's stop and limit gap rule); neither pays the close of bar t+3 against the entry.
    out = _outcome({"profit": {1: (106, 99)}, "stop": {1: (104, 96)}, "both": {1: (106, 96)},
                    "gap_up": {2: (109, 107)}, "gap_down": {2: (96, 94)}, "neither": {}},
                   opens={(2, 3): 108, (2, 4): 95}, closes={(3, 5): 102})
    np.testing.assert_array_equal(out.y[0], [1, 0, 0, 1, 0, 0])
    np.testing.assert_allclose(out.outcome[0], [0.05, -0.03, -0.03, 0.08, -0.05, 0.02], rtol=0, atol=1e-12)
    assert np.isnan(out.outcome[3:]).all()   # pending rows have no label and no outcome


def test_a_short_barrier_outcome_mirrors_the_long_one():
    # Entry 100, profit level 95 (a Low reaches it), stop 103 (a High reaches it); a short gains when the price falls.
    out = _outcome({"profit": {1: (101, 94)}, "stop": {1: (104, 99)}, "gap_down": {2: (93, 91)},
                    "gap_up": {2: (107, 105)}, "neither": {}},
                   opens={(2, 2): 92, (2, 3): 106}, closes={(3, 4): 98}, text=SHORT)
    np.testing.assert_array_equal(out.y[0], [1, 0, 1, 0, 0])
    np.testing.assert_allclose(out.outcome[0], [0.05, -0.03, 0.08, -0.06, 0.02], rtol=0, atol=1e-12)


def test_a_delisted_barrier_row_pays_the_last_close():
    # DEL's last bar is row 4 (dated delisting); rows 2 and 3 scan past it and are valued at its close 98.
    names, O, H, L = _bars({"DEL": {}, "AAA": {}}, rows=10)
    for values in (O, H, L):
        values[5:, 0] = nan
    C = O.copy()
    C[4, 0] = 98.0
    dates = pd.bdate_range("2024-01-02", periods=10)
    out = labels(parse_target(TARGET), O, C, np.isfinite(C), dates, names,
                 {"DEL": {"delist_date": dates[4].strftime("%Y-%m-%d")}}, H=H, L=L)
    np.testing.assert_array_equal(out.y[:5, 0], [0, 0, 0, 0, nan])
    np.testing.assert_allclose(out.outcome[:5, 0], [0.0, -0.02, -0.02, -0.02, nan], rtol=0, atol=1e-12)


def test_a_barrier_outcome_exists_exactly_where_the_label_does():
    panel = lf.walk(seed=6, days=80, symbols=6)
    member = panel.member.copy()
    member[10:20, 0] = False
    out = labels(parse_target("Barrier(0.02, 0.015, 4)"), panel.O, panel.C, member, panel.dates, panel.symbols,
                 H=panel.H, L=panel.L)
    np.testing.assert_array_equal(np.isfinite(out.outcome), np.isfinite(out.y))
    won, lost = out.outcome[out.y == 1], out.outcome[out.y == 0]
    half = 0.005 / np.nanmin(panel.L)   # half the 0.01 tick the levels and fills are rounded to, as a return
    assert (won >= 0.02 - 2 * half).all() and won.size > 20 and (lost < 0.02 + 2 * half).all()


def test_a_bar_that_touches_both_levels_is_labelled_and_paid_as_the_engine_exit():
    # Codex M2 review 2: entry 100, profit level 105, stop 97. When one bar touches both, label and payoff follow the
    # engine's same-bar rule (rust_core engine.rs ``ambiguity``): an open beyond a level fills there at the open,
    # else a close above the open puts the Low first; a flat bar is the stop.
    out = _outcome({"gap_up": {2: (109, 96)}, "gap_down": {2: (106, 94)}, "high_first": {1: (106, 96)},
                    "low_first": {1: (106, 96)}, "flat": {1: (106, 96)}},
                   opens={(2, 0): 108, (2, 1): 95}, closes={(1, 2): 98, (1, 3): 102})
    np.testing.assert_array_equal(out.y[0], [1, 0, 1, 0, 0])
    np.testing.assert_allclose(out.outcome[0], [0.08, -0.05, 0.05, -0.03, -0.03], rtol=0, atol=1e-12)
    # Short: profit level 95 (a Low), stop 103 (a High); a close above the open puts the Low (the profit) first.
    out = _outcome({"gap_down": {2: (104, 91)}, "gap_up": {2: (107, 94)}, "low_first": {1: (104, 94)},
                    "high_first": {1: (104, 94)}, "flat": {1: (104, 94)}},
                   opens={(2, 0): 92, (2, 1): 106}, closes={(1, 2): 102, (1, 3): 98}, text=SHORT)
    np.testing.assert_array_equal(out.y[0], [1, 0, 1, 0, 0])
    np.testing.assert_allclose(out.outcome[0], [0.08, -0.06, 0.05, -0.03, -0.03], rtol=0, atol=1e-12)


def _adversarial(side: str) -> list[tuple[float, float, float, float, bool]]:
    """(open, high, low, close, delisted) of the deciding bar t+2 after an entry at 100.04, for Barrier(0.05, 0.03, 3).

    The engine's levels round to the tick: long 105.04 and 97.04, short 95.04 and 103.04. Each bar touches both
    levels and opens at a level, or one tick (0.01) either side of it, and closes above or below its open; a delisted
    symbol has that bar as its last (Codex M2 fix check 1: an open at a rounded level flipped the label)."""
    upper, lower = (105.04, 97.04) if side == "long" else (103.04, 95.04)
    cases = []
    for level in (upper, lower):
        for offset in (-0.01, 0.0, 0.01):
            o = round(level + offset, 2)
            for close in (o + 1.0, o - 1.0):
                cases.append((o, 110.0, 90.0, round(close, 2), False))
    cases += [(upper, 110.0, 90.0, upper + 1.0, True), (lower, 110.0, 90.0, lower - 1.0, True),
              (100.04, 110.0, 90.0, 101.0, True), (100.04, 110.0, 90.0, 99.0, True)]
    return cases


@pytest.mark.parametrize("core", ["rust_only", "python"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_a_barrier_outcome_equals_the_engine_bracket_exit(tmp_path, monkeypatch, side, core):
    # Codex M2 review 2 and fix check 1: each symbol buys (or sells short) at the open after its first bar with a 5%
    # profit order and a 3% stop, as a Barrier(0.05, 0.03, 3) row; every bar that decides it touches a level, often
    # both, often with a gap. 60 symbols enter at 100 on random bars; the adversarial ones enter at 100.04, so the
    # levels round to the tick, and open at or one tick around a level with both touched, some on their last bar
    # before a dated delisting. The engine's exit return is the row's outcome on both cores, and the row is 1 exactly
    # where it exits at the profit level. The labels read the bars as the engine stores them, 32-bit.
    pytest.importorskip("photon_rust_core")
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))
    rng = np.random.default_rng(11 if side == "long" else 12)
    rows, width = 6, 60
    extra = _adversarial(side)
    dates = pd.bdate_range("2024-01-02", periods=rows)
    O, C = np.full((rows, width + len(extra)), 100.0), np.full((rows, width + len(extra)), 100.0)
    H, L = np.full_like(O, 101.0), np.full_like(O, 99.0)
    for j in range(width):
        r = int(rng.integers(1, 4))   # the deciding bar: t+1 (the entry bar, opening at 100) to t+3
        O[r, j] = 100.0 if r == 1 else float(rng.choice([93.0, 96.0, 100.0, 104.0, 108.0]))
        C[r, j] = float(rng.choice([98.0, 100.0, 102.0, O[r, j]]))
        H[r, j] = max(O[r, j], C[r, j], float(rng.choice([101.0, 106.0, 110.0])))
        L[r, j] = min(O[r, j], C[r, j], float(rng.choice([99.0, 96.0, 92.0])))
        touched = (H[r, j] >= 105 or L[r, j] <= 97) if side == "long" else (H[r, j] >= 103 or L[r, j] <= 95)
        L[r, j] = L[r, j] if touched else 92.0
    symbols = [f"S{j:02d}" for j in range(width)] + [f"X{j:02d}" for j in range(len(extra))]
    meta = {}
    for j, (o, h, low, c, delisted) in enumerate(extra, start=width):
        O[1, j], H[1, j], L[1, j], C[1, j] = 100.04, 100.5, 99.5, 100.04
        O[2, j], H[2, j], L[2, j], C[2, j] = o, max(h, o, c), min(low, o, c), c
        if delisted:
            for values in (O, H, L, C):
                values[3:, j] = nan
            meta[symbols[j]] = {"delist_date": dates[2].strftime("%Y-%m-%d")}
    frame = pd.DataFrame({"Date": np.repeat(dates.strftime("%Y-%m-%d"), len(symbols)), "Symbol": symbols * rows,
                          "Open": O.ravel(), "High": H.ravel(), "Low": L.ravel(), "Close": C.ravel(),
                          "Volume": 100000})
    frame.dropna().to_csv(tmp_path / "bars.csv", index=False)
    profit, stop = ("1.05", "0.97") if side == "long" else ("0.95", "1.03")
    _write(tmp_path, HEAD + f"""
Strategy: Bracket
    Side: {side.capitalize()}
    Quantity: 10
    QtyType: Shares
    MaxPositions: {len(symbols)}
    EntrySetup: BarNum = 1
    ExitRule: BarsHeld >= 5
    ExitLimit: FillPrice * {profit}
    ExitStop: FillPrice * {stop}
""")
    from photontest.realtest_execution import run_rts

    result = run_rts(tmp_path / "case.rts", engine_options={"core": core, "instrument_metadata_by_symbol": meta})
    assert result.core_path == core.removesuffix("_only"), result.core_fallback
    trades = pd.DataFrame(result.results[0]["trades"])
    assert len(trades) == len(symbols)
    sign = 1.0 if side == "long" else -1.0
    engine = trades.set_index("symbol").loc[symbols]
    assert set(engine["exit_kind"]) <= {"limit", "stop", "market"}
    paid = sign * (engine["exit_price"].to_numpy() / engine["entry_price"].to_numpy() - 1.0)
    text = TARGET if side == "long" else SHORT
    O32, H32, L32, C32 = (values.astype(np.float32) for values in (O, H, L, C))
    out = labels(parse_target(text), O32, C32, np.isfinite(C), dates, symbols, meta, H=H32, L=L32)
    np.testing.assert_allclose(out.outcome[0], paid, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(out.y[0], (engine["exit_kind"] == "limit").to_numpy(dtype=float))
    both = ((H >= 105) & (L <= 97)) if side == "long" else ((H >= 103) & (L <= 95))
    assert both[1:4, :width].sum() > 15 and (np.abs(paid[:width]) > 0.06).sum() > 5   # many both-touch bars, gaps
    won = out.y[0, width:] == 1
    assert 5 < won.sum() < len(extra) - 5   # the adversarial bars go both ways



@pytest.mark.parametrize("core", ["rust_only", "python"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_a_barrier_row_that_reaches_no_level_pays_the_close_on_the_tick(tmp_path, monkeypatch, side, core):
    # Codex final review: with a 0.25 tick the engine books the entry at 100.04 -> 100.00 and the exit at the close
    # 100.07 -> 100.00, a flat trade, but the outcome used the raw close: +0.07% long, -0.07% short. The same for
    # the last close before a dated delisting (DEL ends on row 2). Both now round as the fill does.
    pytest.importorskip("photon_rust_core")
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))
    rows = 8
    dates = pd.bdate_range("2024-01-02", periods=rows)
    symbols = ["XYZ", "DEL"]
    O = np.full((rows, 2), 100.04)
    C = np.full((rows, 2), 100.07)
    C[2, 1] = 100.16   # DEL's last close rounds up to 100.25
    H, L = np.full_like(O, 100.20), np.full_like(O, 99.90)
    H[2, 1] = 100.20
    for values in (O, H, L, C):
        values[3:, 1] = nan
    meta = {"DEL": {"delist_date": dates[2].strftime("%Y-%m-%d")}}
    frame = pd.DataFrame({"Date": np.repeat(dates.strftime("%Y-%m-%d"), 2), "Symbol": symbols * rows,
                          "Open": O.ravel(), "High": H.ravel(), "Low": L.ravel(), "Close": C.ravel(),
                          "Volume": 100000})
    frame.dropna().to_csv(tmp_path / "bars.csv", index=False)
    (tmp_path / "info.csv").write_text("Symbol,Type,PointValue,TickSize,Margin\nXYZ,Futures,1,0.25,1000\n"
                                       "DEL,Futures,1,0.25,1000\n")
    limit, stop = ("1.03", "0.97") if side == "long" else ("0.97", "1.03")
    _write(tmp_path, f"""Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    BarSize: Daily
    SymInfoFile: info.csv
Settings:
    StartDate: Earliest
    EndDate: Latest
    AccountSize: 100000
Strategy: Bracket
    Side: {side.capitalize()}
    EntrySetup: BarNum = 1
    ExitRule: BarsHeld >= 2
    EntryTime: NextOpen
    ExitTime: ThisClose
    QtyType: Shares
    Quantity: 5
    MaxPositions: 2
    ExitLimit: FillPrice * {limit}
    ExitStop: FillPrice * {stop}
""")
    from photontest.realtest_execution import run_rts

    ticks = {symbol: {"tick_size": 0.25, **meta.get(symbol, {})} for symbol in symbols}
    result = run_rts(tmp_path / "case.rts", engine_options={"core": core, "instrument_metadata_by_symbol": ticks})
    assert result.core_path == core.removesuffix("_only"), result.core_fallback
    engine = pd.DataFrame(result.results[0]["trades"]).set_index("symbol").loc[symbols]
    assert (engine["entry_date"] == 1).all() and not engine["exit_kind"].isin(["limit", "stop"]).any()
    sign = 1.0 if side == "long" else -1.0
    paid = sign * (engine["exit_price"].to_numpy() / engine["entry_price"].to_numpy() - 1.0)
    assert paid[0] == 0.0 and paid[1] != 0.0
    text = "Barrier(0.03, 0.03, 3" + (", side = short)" if side == "short" else ")")
    O32, H32, L32, C32 = (values.astype(np.float32) for values in (O, H, L, C))
    out = labels(parse_target(text), O32, C32, np.isfinite(C), dates, symbols, ticks, H=H32, L=L32)
    np.testing.assert_array_equal(out.y[0], [0.0, 0.0])
    np.testing.assert_allclose(out.outcome[0], paid, rtol=0, atol=1e-6)


# --- review fixes: Learn inputs never read the test dates; a sealed holdout is invisible -----------------------------

FADE = "Barrier(Span(2),  ATR(5) / C, 5, side = short)"
DATE_LEVEL = "0.01 + 0.02 * (?EndDate > 20170102)"


@pytest.mark.parametrize("change, shown", [
    # Codex M1 fix check 2: each of these changed earlier forecasts with the data's end, and the audit passed.
    (lambda s: s.replace("[IBS, RSI(C, 2)", "[IF(?EndDate > 20170102, IBS, C / O - 1), RSI(C, 2)"),
     "feature 1 (IF(?EndDate > 20170102, IBS, C / O - 1)): reads ?EndDate"),
    (lambda s: s.replace("rows = C < MA(C, 20)", "rows = C < MA(C, 20) and ?StartDate > 20160101"),
     "rows (C < MA(C, 20) and ?StartDate > 20160101): reads ?StartDate"),
    (lambda s: s.replace("Data:\n", f"Data:\n    BarSize: Daily\n    StopWidth: {DATE_LEVEL}\n").replace(
        FADE, "Barrier(StopWidth, ATR(5) / C, 5, side = short)"),
     "level up (StopWidth) through 'StopWidth': reads ?EndDate"),
    (lambda s: s.replace("Library:\n", f"Library:\n    Late: {DATE_LEVEL}\n").replace(
        FADE, "Barrier(Late * 2, ATR(5) / C, 5, side = short)"),
     "level up (Late * 2) through 'Late': reads ?EndDate"),
    # Codex M1 fix check 3: a literal EndDate on the last bar is refused as EndDate: Latest is; no guessing.
    (lambda s: s.replace("EndDate: Latest", "EndDate: 08/11/2017").replace(
        FADE, f"Barrier({DATE_LEVEL}, ATR(5) / C, 5, side = short)"),
     "level up (0.01 + 0.02 * (__rts_enddate > 20170102)): reads ?EndDate"),
])
def test_a_backtest_refuses_a_learn_input_that_reads_the_test_dates(rts_folder, change, shown):
    # Their value moves with the end of the data (the last bar, a holdout, NumBars), so forecasts would read ahead.
    from photontest.realtest_execution import run_rts
    from photontest.rts_check import check_rts

    assert pd.read_csv(rts_folder / "bars.csv")["Date"].max() == "2017-08-11"
    path = _write(rts_folder, change(LEVEL_SCRIPT))
    found = [item.message for item in check_rts(path) if item.severity == "error"]
    assert len(found) == 1 and f"Learn 'Fade' {shown}" in found[0] and "backtests, live and paper" in found[0], found
    with pytest.raises(ValueError, match="reads [?](End|Start)Date"):
        run_rts(path, engine_options={"core": "python"})


def _holdout_run(folder, monkeypatch, text, mode, core, **kwargs):
    """(forecasts of each Learn fit, trades or Optimize rows) of ``text`` run on ``folder``'s bars.csv."""
    import warnings

    from photontest.realtest_execution import run_rts

    seen = []
    original = prepass.run_learn

    def spy(*args, **inner):
        out = original(*args, **inner)
        seen.append(np.array(out[0]["Fade"]))
        return out

    monkeypatch.setattr(prepass, "run_learn", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_rts(_write(folder, text, f"{mode}.rts"), mode=mode, engine_options={"core": core}, **kwargs)
    monkeypatch.setattr(prepass, "run_learn", original)
    assert result.core_path == core.removesuffix("_only"), result.core_path
    if mode == "test":
        return seen, pd.DataFrame(result.results[0]["trades"])
    return seen, result.tables["testlist"]


@pytest.mark.parametrize("core", ["python", "rust_only"])
@pytest.mark.parametrize("mode", ["test", "optimize"])
def test_bars_after_a_sealed_holdout_change_nothing_before_it(rts_folder, monkeypatch, mode, core):
    # Codex M1 fix check 1: with NumBars the test start (and ?StartDate) was counted back from the file's last bar,
    # hidden or not, so changing only the sealed tail moved every forecast and trade. Now the import counts from the
    # last bar before the holdout, as on a file cut there. A strategy rule reads ?StartDate and ?EndDate too.
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    bars = pd.read_csv(rts_folder / "bars.csv")
    days = sorted(bars["Date"].unique())
    cut = days[240]
    text = LEVEL_SCRIPT.replace("    EndDate: Latest", "    EndDate: Latest\n    NumBars: 150").replace(
        "EntrySetup: Fade > 0.4",
        f"EntrySetup: Fade > IF(?EndDate > {days[300].replace('-', '')} or ?StartDate > {days[100].replace('-', '')}, "
        "0.4, 0.3)")
    if mode == "optimize":
        text = text.replace("Library:", "    OptKeepNoTrades: True\n\nParameters:\n    Width: from 4 to 5 step 1 {x}\n\nLibrary:")
        text = text.replace("ExitRule: BarsHeld >= 5", "ExitRule: BarsHeld >= Width")
    runs = []
    for name, sample, holdout in (("long tail", bars, cut), ("short tail", bars[bars["Date"] < days[260]], cut),
                                  ("cut file", bars[bars["Date"] < cut], None)):
        folder = rts_folder / name.replace(" ", "_")
        folder.mkdir()
        sample.to_csv(folder / "bars.csv", index=False)
        runs.append(_holdout_run(folder, monkeypatch, text, mode, core,
                                 **({"holdout_start": holdout} if holdout else {})))
    (forecasts, table), *others = runs
    assert forecasts and len(table) > (5 if mode == "test" else 1)
    assert np.isfinite(forecasts[0]).sum() > 50
    for other_forecasts, other_table in others:
        assert len(other_forecasts) == len(forecasts)
        for mine, theirs in zip(forecasts, other_forecasts):
            np.testing.assert_array_equal(mine, theirs)
        pd.testing.assert_frame_equal(table, other_table)
