"""E2d: the sequential selector on the Rust core, exact against Python.

Ported: resting limit and stop entries, ExitStop and ExitLimit, trackers, a literal MaxSetups (0 is no limit there),
MaxPerTurn, a SetupSkip on data only, money quantities. Forms left out keep a named refusal. Each strict case asserts
the core used and equal trades and equity, by ==.
"""
from __future__ import annotations

import dataclasses
import re

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.core import corpus
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import ExpectedDifference, compare_results
from tests.depth import DEEP
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.rust_core_reference import python_close_rule_plus_one
from tests.test_rust_core_real_eod_row import _both, _items

pytest.importorskip("photon_rust_core")

BASE = dict(selector_mode="sequential", timeframe="1d", time_index_guard="off", liquidate_on_end=True,
            fee_model="commission", commission_fixed=1.0, slippage_bps=2.0, qty_round_step=0)
LONG = dict(side="long", entry_setup="C < C[1]", setup_score="-ROC(C, 3)", exit_rule="BarsHeld >= 3",
            qty_type="percent", quantity=0.2, max_positions=3)
SHORT = {**LONG, "side": "short", "entry_setup": "C > C[1]", "setup_score": "ROC(C, 3)"}


def _frame(seed=7, bars=110, symbols=6):
    index = pd.bdate_range("2023-01-02", periods=bars)
    return corpus._frame(np.random.default_rng(seed), index, symbols, gaps=False, nan_fields=False)


def _hourly(seed=7, days=30, symbols=5):
    index = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in pd.bdate_range("2024-01-02", periods=days)
                              for h in range(10, 17)])
    frame = corpus._frame(np.random.default_rng(seed), index, symbols, gaps=False, nan_fields=False)
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _exact(strategies, frame, options, **compare):
    reference, candidate = _both(strategies, frame, options, **compare)
    for left, right in zip(_items(reference), _items(candidate)):
        assert np.array_equal(np.asarray(left["equity_curve"], float), np.asarray(right["equity_curve"], float))
        assert len(left["trades"]) == len(right["trades"])
        for a, b in zip(left["trades"], right["trades"]):
            for key in ("symbol", "entry_date", "exit_date", "shares", "entry_price", "exit_price", "pnl"):
                assert a[key] == b[key], key
    return reference, candidate


def _trade_count(result):
    return sum(len(row["trades"]) for row in _items(result) if row.get("strategy_name", row.get("name")) != "PORTFOLIO")


FORMS = {
    "limit_rests": ([{**LONG, "name": "a", "entry_limit": "C * 0.99"}], dict(entry_order_days=3)),
    "stop_rests": ([{**LONG, "name": "a", "entry_stop": "C * 1.005"}], dict(entry_order_days=2)),
    "short_limit": ([{**SHORT, "name": "a", "entry_limit": "C * 1.005"}], {}),
    "short_stop": ([{**SHORT, "name": "a", "entry_stop": "C * 0.995"}], dict(entry_order_days=2)),
    "several_orders_one_bar": ([{**LONG, "name": "a", "quantity": 0.45, "entry_limit": "C * 1.01"},
                                {**LONG, "name": "b", "quantity": 0.45, "setup_score": "ROC(C, 2)"}],
                               dict(allow_multi_strategy_same_symbol=True)),
    "cash_clips_the_later_order": ([{**LONG, "name": "a", "quantity": 0.7, "max_positions": 4,
                                     "entry_limit": "C * 1.002"}], {}),
    "max_positions_one": ([{**LONG, "name": "a", "max_positions": 1, "entry_limit": "C * 0.995"}],
                          dict(entry_order_days=3)),
    "max_setups": ([{**LONG, "name": "a", "max_setups": 2, "max_positions": 5, "entry_limit": "C * 0.99"}],
                   dict(entry_order_days=3)),
    "max_setups_zero_is_no_limit": ([{**LONG, "name": "a", "max_setups": 0, "entry_limit": "C * 0.99"}], {}),
    "max_setups_keeps_refused_slots": ([{**LONG, "name": "a", "max_setups": 2, "max_positions": 1},
                                        {**LONG, "name": "b", "max_setups": 1, "setup_score": "ROC(C, 2)"}], {}),
    "max_per_turn": ([{**LONG, "name": "a", "max_per_turn": 1, "max_positions": 4}], {}),
    "max_per_turn_price": ([{**LONG, "name": "a", "max_per_turn": 1, "max_positions": 4, "entry_limit": "C * 1.01"},
                            {**SHORT, "name": "b", "max_per_turn": 2}], {}),
    "skip_on_data": ([{**LONG, "name": "a", "setup_skip": "V < 60000", "entry_stop": "C * 1.002"}], {}),
    "skip_during_warmup": ([{**LONG, "name": "a", "setup_skip": "C > MA(C, 10)"}], {}),
    "exit_levels": ([{**LONG, "name": "a", "exit_stop": "FillPrice * 0.98", "exit_limit": "FillPrice * 1.02",
                      "exit_rule": "BarsHeld >= 6"}], {}),
    "partial_exit_levels": ([{**LONG, "name": "a", "exit_stop": "FillPrice * 0.98", "exit_stop_qty": "0.5",
                              "exit_limit": "FillPrice * 1.02", "exit_limit_qty": "0.5",
                              "exit_rule": "BarsHeld >= 6"}], {}),
    "price_entry_and_exit_same_bar": ([{**LONG, "name": "a", "entry_limit": "C * 0.995",
                                        "exit_limit": "FillPrice * 1.01"}], dict(same_bar_entry_exit=True)),
    "tracker": ([{**LONG, "name": "t", "is_tracker": True, "entry_limit": "C * 0.995"},
                 {**LONG, "name": "a", "setup_score": "ROC(C, 2)"}], {}),
    "qty_round_formula": ([{**LONG, "name": "a", "quantity": 0.7, "max_positions": 4, "qty_round": "1 + 9 * (C > 18)"}],
                          {}),
    "money": ([{**LONG, "name": "a", "qty_type": "money", "quantity": 9000.0, "entry_limit": "C * 0.995"}], {}),
    "this_close_after_intrabar_exit": ([{**LONG, "name": "a", "exit_stop": "FillPrice * 0.99"},
                                        {**LONG, "name": "b", "entry_time": "this_close", "max_positions": 2,
                                         "exit_time": "this_close", "exit_rule": "BarsHeld >= 1"}],
                                       dict(allow_multi_strategy_same_symbol=True)),
}


@pytest.mark.parametrize("name", sorted(FORMS))
def test_sequential_form_is_exact(name):
    specs, updates = FORMS[name]
    build = [AdvancedStrategy(**spec) for spec in specs]
    reference, _ = _exact(build, _frame(), {**BASE, **updates})
    assert _trade_count(reference) > 0


def test_real_book_form_limit_entry_with_quantity_column():
    # the r35 / r46 research rounds: a limit from a column, a column size, exit at the close, a commission rate
    frame = _frame().copy()
    frame["signal"] = (frame["C"] < frame.groupby(level="symbol")["C"].shift(1)).astype(float)
    frame["score"] = frame["V"]
    frame["level"] = frame["C"] * 0.995
    frame["size_shares"] = 40.0
    for hold in (0, 1):
        st = AdvancedStrategy(name="r", side="long", entry_setup="signal > 0", setup_score="score", entry_limit="level",
                              exit_rule=f"bars_held >= {hold}", exit_time="this_close", qty_type="shares",
                              quantity_expr="size_shares", max_positions=20, entry_commission_rate=1,
                              exit_commission_rate=1)
        options = dict(use_prev_bar_for_entries=True, same_bar_entry_exit=True, fee_model="commission",
                       liquidate_on_end=True, account_ledger_audit=True, time_index_guard="off")
        reference, _ = _exact([st], frame, options)
        assert _trade_count(reference) > 0


@pytest.mark.parametrize("updates", [{}, {"entry_limit": "C * 0.995"}, {"exit_stop": "FillPrice * 0.99"},
                                     {"exit_limit": "FillPrice * 1.01", "exit_limit_qty": "0.5"}])
def test_daily_clock_on_hourly_bars(updates):
    st = AdvancedStrategy(**{**LONG, "name": "a", "decision_timeframe": "1d", **updates})
    reference, _ = _exact([st], _hourly(), {**BASE, "timeframe": "1h", "bar_label": "end"})
    assert _trade_count(reference) > 0


def _gap_frame():
    rows = []
    for symbol, base in (("A", 100.0), ("B", 50.0)):
        for k, day in enumerate(pd.bdate_range("2024-01-02", periods=12)):
            if symbol == "B" and k == 7:
                continue
            open_ = base + k
            rows.append((day, symbol, open_, open_ + 1.5, open_ - 1, open_ + 0.5, 1e6))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(
        ["date", "symbol"]).sort_index()


def test_allow_missing_bar_sizes_at_the_source_close():
    # the setup on B's row 6 carries over its missing row 7: the order was sent at row 6's close
    st = AdvancedStrategy(name="x", side="long", entry_setup="C == 56.5", exit_rule="BarsHeld >= 1",
                          entry_time="next_open", exit_time="next_open", qty_type="percent", quantity=0.01,
                          max_positions=1, symbols=["B"], allow_missing_bar=True)
    reference, _ = _exact([st], _gap_frame(), {**BASE, "commission_fixed": 0.0, "slippage_bps": 0.0})
    trade = _items(reference)[0]["trades"][0]
    assert trade["entry_date"] == 8 and trade["shares"] == pytest.approx(100_000 * 0.01 / 56.5)


def test_allow_missing_bar_without_entry_time_does_not_carry():
    st = AdvancedStrategy(name="x", side="long", entry_setup="C == 56.5", exit_rule="BarsHeld >= 1",
                          qty_type="percent", quantity=0.01, max_positions=1, symbols=["B"], allow_missing_bar=True)
    reference, _ = _exact([st], _gap_frame(), {**BASE, "commission_fixed": 0.0, "slippage_bps": 0.0})
    assert not _items(reference)[0]["trades"]


def _case(seed, variant):
    """corpus.selector_case on the sequential selector, without the options the core refuses for other reasons."""
    strategies, frame, options, capital = corpus.selector_case(seed)
    options = dict(options)
    options["selector_mode"] = "sequential"
    dropped = ("allocator_mode", "qty_lot_size", "data_validation_mode", "min_free_cash", "block_same_bar_reentry",
               "allow_exit_rule_on_entry_bar", "qty_round_mode", "entry_order_days", "max_invested",
               "max_long_invested", "max_short_invested", "max_new_entries", "max_new_entries_per_strategy",
               "max_gross_exposure", "max_long_net_exposure", "max_short_net_exposure", "entry_require_flat_prev_close",
               "min_net_exposure", "max_net_exposure", "exposure_mode", "stats_groups", "rt_group_caps",
               "max_symbol_exposure", "enable_leverage", "max_leverage")
    for key in list(options):
        if key.startswith("slippage_model") or key in dropped:
            options.pop(key)
    if any(getattr(x, "entry_commission_rate", None) is not None or getattr(x, "exit_commission_rate", None) is not None
           for x in strategies):
        options["fee_model"] = "commission"
    draws = np.random.default_rng([771, seed])
    if "days" in variant:
        options["entry_order_days"] = int(draws.integers(1, 4))
    if "sbx" in variant:
        options["same_bar_entry_exit"] = bool(draws.random() < 0.7)
    frame = frame.dropna(subset=[c for c in ("O", "H", "L", "C") if c in frame.columns])
    rng = np.random.default_rng([770, seed])
    feats = set(variant.split("+"))
    out = []
    for k, st in enumerate(strategies):
        ch = {"slippage": None, "commission": None, "exit_stop_time": None, "exit_limit_time": None,
              "entry_limit": None, "entry_stop": None, "exit_limit": None, "exit_stop": None,
              "max_setups": st.max_setups if "setups" in feats and not isinstance(st.max_setups, str) else None}
        if "Extern(" in (st.entry_setup or ""):
            text = re.split(r"\) and \(?Extern\(", st.entry_setup, maxsplit=1)[0]
            while text.count("(") > text.count(")"):
                text = text[1:]
            ch["entry_setup"] = text
        long = st.side == "long"
        if isinstance(st.qty_round, str):
            ch["qty_round"] = 1.0
        if isinstance(st.price_round, str) and st.decision_timeframe:
            ch["price_round"] = 0.01
        if "skip" not in feats:
            ch["setup_skip"] = None
        if "mpt" not in feats:
            ch["max_per_turn"] = 1_000_000
        if "exit" in feats:
            if rng.random() < 0.6:
                ch["exit_stop"] = "FillPrice * 0.97" if long else "FillPrice * 1.03"
            if rng.random() < 0.6:
                ch["exit_limit"] = "FillPrice * 1.04" if long else "FillPrice * 0.96"
        if "entry" in feats:
            draw = rng.random()
            if draw < 0.45:
                ch["entry_limit"] = "C * 0.995" if long else "C * 1.005"
                ch["entry_time"] = None if rng.random() < 0.6 else "intraday"
            elif draw < 0.8:
                ch["entry_stop"] = "C * 1.005" if long else "C * 0.995"
                ch["entry_time"] = None if rng.random() < 0.6 else "intraday"
        if "sskip" in feats and rng.random() < 0.6:
            ch["setup_skip"] = str(rng.choice(["V < 60000", "C > MA(C, 10)", "ROC(C, 3) > 0.01"]))
        if "money" in feats and rng.random() < 0.5:
            ch.update(qty_type="money", quantity=float(rng.choice([3000.0, 12000.0])), quantity_expr=None)
        if "mpt" in feats and rng.random() < 0.7:
            ch["max_per_turn"] = int(rng.integers(1, 3))
        if "tracker" in feats and k == 0 and len(strategies) > 1 and rng.random() < 0.6:
            ch["is_tracker"] = True
        if "setups" in feats and rng.random() < 0.5:
            ch["max_setups"] = int(rng.integers(1, 4))
        out.append(dataclasses.replace(st, **ch))
    return out, frame, options


# The cases that showed a silent difference while this port was built: the sizing anchor of a clocked or carried order,
# AllowMissingBar without an EntryTime, a dropped EntryScore cell in the re-entry pass, a Daily level after a blocked touch
@pytest.mark.parametrize("seed, variant", [(24, "plain"), (43, "plain"), (131, "plain"), (161, "plain"),
                                           (2, "exit"), (139, "exit"), (158, "exit"), (167, "exit"), (176, "exit"),
                                           (211, "exit"), (256, "exit"),
                                           (886, "exit+entry+tracker+setups+sskip+mpt+money+days+sbx")])
def test_found_mismatches_stay_fixed(seed, variant):
    strategies, frame, options = _case(seed, variant)
    if (seed, variant) in CASE3_EXIT:
        _, candidate = _exact(strategies, frame, options, python=python_close_rule_plus_one(strategies))
        name, symbol, entry, exit_ = CASE3_EXIT[seed, variant]
        trade = next(t for row in _items(candidate) if row["strategy_name"] == name for t in row["trades"]
                     if t["symbol"] == symbol and t["entry_timestamp"] == pd.Timestamp(entry))
        assert trade["exit_timestamp"] == pd.Timestamp(exit_)
    elif (seed, variant) in CASE5_BARS:
        name, symbol, entry, bars = CASE5_BARS[seed, variant]
        _exact(strategies, frame, options, rust_only=[ExpectedDifference(
            candidate_values={"bars_held": bars}, strategy=name, symbol=symbol, entry_timestamp=pd.Timestamp(entry))])
    else:
        _exact(strategies, frame, options)


# Rust-only hand values (KNOWN_BUGS Daily-Intraday-1). Case 3: a Daily NextClose rule `BarsHeld >= k` on hourly
# bars is read during the day's last row, which counts the closes held before it, so the exit closes a day after
# [PY]'s; [PY] runs the rule as k + 1 for the strict compare. 158: s2's S01 long from the 1/10 open has held 1/10,
# 1/11, 1/12, 1/15, 1/16 and 1/17 on 1/18's last row (`BarsHeld >= 6`); 256: s3's S01 long from the 1/17 open has
# held 1/17, 1/18, 1/19 and 1/22 on 1/23 (`BarsHeld >= 4`; its exit stop fills on that last bar first). Case 5: s0's
# S02 long holds the 2/12 and 2/13 closes before S02's data ends ([PY] counts every later decision day too).
CASE3_EXIT = {(158, "exit"): ("s2", "S01", "2024-01-10 09:00", "2024-01-18 16:00"),
              (256, "exit"): ("s3", "S01", "2024-01-17 09:00", "2024-01-23 16:00")}
CASE5_BARS = {(24, "plain"): ("s0", "S02", "2024-02-12 09:00", 2)}


def test_generated_sequential_books():
    # 16 of the 40 draws run on Rust, 6 of the first 14 (the sample outside the deep lane)
    variant = "exit+entry+tracker+setups+sskip+mpt+money+days+sbx"
    on_rust = 0
    for seed in range(40 if DEEP else 14):
        strategies, frame, options = _case(seed, variant)
        try:  # (a draw Python's compiler rejects must not run on the core either: it falls back and raises)
            probe = run_backtest(strategies, frame, 100_000.0, {**options, "core": "rust"})
        except ValueError:
            continue
        if _items(probe)[0].get("core_path") != "rust":
            continue
        _exact(strategies, frame, options)
        on_rust += 1
    assert on_rust >= (15 if DEEP else 6)


@pytest.mark.parametrize("updates, options, message", [
    ({"qty_round": "1 + 9 * (C > 40)", "allow_missing_bar": True, "entry_time": "next_open"}, {},
     "a QtyRound formula with AllowMissingBar"),
    ({"setup_skip": "NetExp > 0.5"}, {}, "a SetupSkip reading the book with the sequential selector"),
    ({"qty_type": "fraction", "quantity": 0.1}, {}, "QtyType fraction with the sequential selector"),
    ({}, {"stats_groups": [{"name": "g", "strategies": ["a"], "max_positions": 1}]},
     "sequential selector with StatsGroup caps other than MaxSameSym and MaxSameCat"),
])
def test_forms_left_out_keep_a_named_refusal(updates, options, message):
    st = AdvancedStrategy(**{**LONG, "name": "a", **updates})
    result = run_backtest([st], _frame(), 100_000.0, {**BASE, **options, "core": "rust"})
    row = _items(result)[0]
    assert row["core_path"] == "python"
    assert message in row["core_fallback"]["reason"]


def test_sequential_refused_entry_report_accepts_max_per_turn_covering_all_symbols():
    st = AdvancedStrategy(**{**LONG, "name": "a", "max_positions": 1, "max_per_turn": 2})
    frame = _frame(bars=20, symbols=2)
    options = {**BASE, "include_refused_entries": True}
    reference = run_backtest([st], frame.copy(), 100_000, {**options, "core": "python"})
    assert reference["trades"] and reference["refused_entries"]
    candidate = run_backtest([st], frame.copy(), 100_000, {**options, "core": "rust_only"})
    assert candidate["core_path"] == "rust"
    assert candidate["refused_entries"] == reference["refused_entries"]
    report = compare_results(reference, candidate, kind="case", exact=False)
    assert report.passed, report.text()


def _reports_on_rust(strategies, frame, options):
    """Rust (core_path rust) == the Python loop (bar_core off): trades, equity and refused-entry reports."""
    options = {**BASE, **options, "include_refused_entries": True}
    reference = run_backtest(strategies, frame.copy(), 100_000, {**options, "core": "python", "bar_core": "off"})
    candidate = run_backtest(strategies, frame.copy(), 100_000, {**options, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    assert np.array_equal(np.asarray(reference["equity_curve"], float), np.asarray(candidate["equity_curve"], float))
    assert candidate["trades"] == reference["trades"]
    assert candidate["refused_entries"] == reference["refused_entries"]
    return reference


# Row 41 (664bf980, core flag supports_max_per_turn_reports): the sequential selector reports the candidates its
# MaxPerTurn trim drops as Python does, so these two forms run on the core (they kept a refusal before).
def test_refused_entry_reports_with_max_per_turn_run_on_rust():
    reference = _reports_on_rust([AdvancedStrategy(**{**LONG, "name": "a", "max_per_turn": 1})], _frame(), {})
    assert any(row.get("cap_name") == "max_per_turn" for row in reference["refused_entries"])


def test_sequential_refused_entry_report_of_a_trimmed_candidate_runs_on_rust():
    st = AdvancedStrategy(**{**LONG, "name": "a", "entry_setup": "BarNum == 1", "setup_score": "C",
                            "max_positions": 3, "max_per_turn": 1})
    reference = _reports_on_rust([st], _frame(bars=20, symbols=2), {})
    assert any(row.get("cap_name") == "max_per_turn" for row in reference["refused_entries"])
