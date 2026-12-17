"""Exact Rust-versus-Python compares of the real strategies' end of data before trailing tracker-only Daily event rows.

[PY] driver real_eod_row (E.4): a tracker's Daily-only symbol inserts open/close event rows where the fine panel has no
bar. When such rows trail the real strategies' last row, liquidate_on_end flattens the real strategies on their own
last row, and symbol-end and data-ended closes after it reach only trackers. The core must do the same, bit for bit.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from photontest.engine.core import corpus
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.test_tracker_isolation_r5_coarse_eod import _by_name, _fine_frame, _real, _tracker
from tests.test_mixed_source_execution import _options
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.rust_core_reference import daily_last_row_bars_held

pytest.importorskip("photon_rust_core")


def _opts(**updates):
    # the RealTest selector: the core refuses trackers under the sequential selector
    return {**_options(), "allocator_mode": "realtest", "selector_mode": "realtest", "rt_selection_mode": "turns",
            "qty_round_step": 0, **updates}


def _items(result):
    return result if isinstance(result, list) else [result]


def _both(strategies, frame, options, capital=100_000.0, python=None, rust_only=()):
    # python: [PY]'s own copies of the strategies (python_close_rule_plus_one); rust_only: Rust-only hand values
    candidate = run_backtest(list(strategies), frame, capital, {**options, "core": "rust"})
    reference = run_backtest(list(python or strategies), frame, capital, {**options, "core": "python"})
    assert all(row["core_path"] == "rust" for row in _items(candidate)), _items(candidate)[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", exact=True, expected=[*case1, *rust_only])
    own = compare_results(reference, reference, kind="case", exact=True).accounting_errors
    if own:
        # an accounting identity Python's own result fails (a tracker beside account interest: the strategies' net
        # attribution leaves the account's interest out) is no core difference; everything else must be equal
        assert report.accounting_errors == own, report.text()
        assert report.first_difference is None and report.matched_events == report.reference_events, report.text()
        assert all(curve.get("matches", True) for curve in report.equity.values()), report.equity
    else:
        assert report.passed, report.text()
    for key in ("engine_warnings", "engine_warning_details"):
        assert [row.get(key) for row in _items(candidate)] == [row.get(key) for row in _items(reference)], key
    return reference, candidate


def _exits(result, name):
    return [(t["exit_kind"], t["exit_timestamp"]) for t in _by_name(result, name)["trades"]]


@pytest.mark.parametrize("updates", [
    dict(entry_time="next_open", exit_rule="C < O"),
    dict(entry_time="next_open", exit_rule="BarsHeld >= 2"),
    dict(entry_time="this_close", exit_rule="BarsHeld >= 2"),
    dict(entry_time="this_close", exit_rule="BarsHeld >= 5", qty_type="percent", quantity=0.5),
])
def test_trailing_row_liquidate_on_flattens_real_on_its_last_row(updates):
    frame = _fine_frame(drop_hours=(8, 10))  # the last session misses its 10:00 slot: the Daily close event trails
    reference, _ = _both([_tracker(), _real(**updates)], frame, _opts())
    kind, stamp = _exits(reference, "Real")[-1]
    assert kind == "eod" and stamp == pd.Timestamp("2025-01-08 09:30Z")  # the real last row, not the event row


@pytest.mark.parametrize("updates", [
    dict(exit_rule="BarsHeld >= 2"),
    dict(exit_rule="BarsHeld >= 9", entry_time="this_close"),
])
def test_trailing_row_liquidate_off_keeps_real_open(updates):
    frame = _fine_frame(drop_hours=(8, 10))
    reference, _ = _both([_tracker(), _real(**updates)], frame, _opts(liquidate_on_end=False))
    # no symbol-end close for a real strategy from real_eod_row on
    assert all(kind not in {"eod", "end_of_data"} for kind, _ in _exits(reference, "Real"))


def test_trailing_row_two_reals_two_fine_symbols():
    frame = _fine_frame(drop_hours=(8, 10), seed=7, symbols=("FA", "FB"))
    _both([_tracker(), _real("RealA", ("FA",)), _real("RealB", ("FB",), exit_rule="BarsHeld >= 1")], frame,
          _opts())


@pytest.mark.parametrize("liquidate", [True, False])
def test_tracker_still_closes_on_the_final_row(liquidate):
    holding = replace(_tracker(), exit_rule="BarDate == 20990101")
    reference, _ = _both([holding, _real(exit_rule="BarsHeld >= 9")], _fine_frame(drop_hours=(8, 10)),
                         _opts(liquidate_on_end=liquidate))
    if liquidate:
        assert _exits(reference, "Shadow")[-1] == ("eod", pd.Timestamp("2025-01-08 10:00Z"))
        assert _exits(reference, "Real")[-1] == ("eod", pd.Timestamp("2025-01-08 09:30Z"))


def test_real_symbol_ending_early_settles_before_the_trailing_rows():
    # FB's data ends a session early (an end_of_data settlement for the real strategy on FB's last row, before
    # real_eod_row); FA runs to the real last row.
    frame = _fine_frame(drop_hours=(8, 10), seed=3, symbols=("FA", "FB"))
    dates = frame.index.get_level_values("date")
    frame = frame[~((frame.index.get_level_values("symbol") == "FB") & (dates >= pd.Timestamp("2025-01-08", tz="UTC")))]
    frame.attrs.update(timeframe="30m", bar_label="end", session="short")
    holder = _real("Real", ("FA", "FB"), entry_setup="C > 0", exit_rule="BarsHeld >= 20", max_positions=2)
    for liquidate in (True, False):
        _both([_tracker(), holder], frame, _opts(liquidate_on_end=liquidate))


@pytest.mark.parametrize("drop_hours", [(), (8,)])
@pytest.mark.parametrize("liquidate", [True, False])
def test_no_trailing_row_unchanged(drop_hours, liquidate):
    # the last row has real prices: real_eod_row is the final row
    _both([_tracker(), _real(exit_rule="BarsHeld >= 2")], _fine_frame(drop_hours=drop_hours),
          _opts(liquidate_on_end=liquidate))


@pytest.mark.parametrize("seed", [23, 18])
@pytest.mark.parametrize("liquidate", [None, True, False])
def test_coarse_case_gaps_trailing_row(seed, liquidate):
    strategies, frame, options, capital = corpus.coarse_case(seed, "gaps")
    if liquidate is not None:
        options = {**options, "liquidate_on_end": liquidate}
    _both(strategies, frame, options, capital)


@pytest.mark.parametrize("liquidate", [True, False])
def test_known_delisting_on_the_real_last_row(liquidate):
    # FINE's delisting is known for its last date, the real last row: [PY] the symbol-end settlement skips real
    # strategies from real_eod_row on, so liquidate_on_end flattens it ("eod"), or it stays open
    reference, _ = _both([_tracker(), _real(entry_setup="C > 0", exit_rule="BarsHeld >= 99")],
                         _fine_frame(drop_hours=(8, 10)),
                         _opts(liquidate_on_end=liquidate,
                               instrument_metadata_by_symbol={"FINE": {"delist_date": "2025-01-08"}}))
    assert _exits(reference, "Real") == ([("eod", pd.Timestamp("2025-01-08 09:30Z"))] if liquidate else [])


def _long_frames(n_days: int, fb_days: int):
    """FA on every session, FB only on the first fb_days; the last session misses its 10:00 slot."""
    days = pd.bdate_range("2025-01-06", periods=n_days)
    rng = np.random.default_rng(5)
    parts = []
    for symbol, count in (("FA", n_days), ("FB", fb_days)):
        labels = pd.DatetimeIndex([day + pd.Timedelta(hours=h, minutes=m) for day in days[:count]
                                   for h, m in ((8, 30), (9, 0), (9, 30), (10, 0))]).tz_localize("UTC")
        close = 100 + np.cumsum(rng.normal(0, 1, len(labels)))
        parts.append(pd.DataFrame({"O": close - 0.2, "H": close + 0.5, "L": close - 0.5, "C": close, "V": 1000.0},
                                  index=pd.MultiIndex.from_product([labels, [symbol]], names=["date", "symbol"])))
    fine = pd.concat(parts).sort_index()
    fine = fine[fine.index.get_level_values("date") != pd.Timestamp(days[-1], tz="UTC") + pd.Timedelta(hours=10)]
    fine.attrs.update(timeframe="30m", bar_label="end", session="short")
    close = 100 + np.arange(n_days, dtype=float)
    daily = pd.DataFrame({"O": close - 1, "H": close + 2, "L": close - 2, "C": close, "V": 10_000.0},
                         index=pd.MultiIndex.from_product([days, ["COARSE"]], names=["date", "symbol"]))
    daily.attrs.update(timeframe="1d", bar_label="end", session="short")
    return fine, daily


@pytest.mark.parametrize("liquidate", [True, False])
def test_data_ended_symbol_beside_the_trailing_row(liquidate):
    # FB ends early without a delisting record: held at its last close, closed after 5 sessions without a bar
    # (data_ended, before real_eod_row); FA is flattened on the real last row, the holding tracker on the final row
    fine, daily = _long_frames(8, 2)
    holder = _real("Real", ("FA", "FB"), entry_setup="C > 0", exit_rule="BarsHeld >= 200", max_positions=2)
    tracker = replace(_tracker(), exit_rule="BarDate == 20990101")
    reference, _ = _both([tracker, holder], fine, _opts(liquidate_on_end=liquidate, tf_data={"1d": daily}))
    exits = [(t["symbol"], t["exit_kind"]) for t in _by_name(reference, "Real")["trades"]]
    assert exits == ([("FB", "data_ended"), ("FA", "eod")] if liquidate else [("FB", "data_ended")])


@pytest.mark.parametrize("drop_hours", [(8,), (8, 10), (10,)])
@pytest.mark.parametrize("analysis_start", [None, "2025-01-07"])
def test_balance_interest_skips_tracker_only_rows(drop_hours, analysis_start):
    # [PY] driver balance_account_rows: interest never posts on a Daily event row only trackers need (an 08:00 open
    # event before the real first bar moved the accrual date and the ThisClose percent sizing on the core)
    extra = {"account_interest_model": "balances_v1", "cash_interest_rate_annual": 3.65}
    if analysis_start:
        extra["analysis_start"] = analysis_start
    real = _real(entry_setup="BarTime == 900", entry_time="this_close", exit_rule="BarsHeld >= 1",
                 qty_type="percent", quantity=0.5)
    _both([_tracker(), real], _fine_frame(drop_hours=drop_hours), _opts(**extra))
