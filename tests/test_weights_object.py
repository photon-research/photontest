"""One object from research to live: ``pt.weights`` takes the ``t.book(...)`` itself, the sleeve carries its columns into
a run, ``pt.latest_weights`` reads the run's own fold, and a live deployment reads strategies and columns from the same
sleeve. Synthetic bars, textbook books."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest import columns
from photontest import tree as t
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.engine.run import run_backtest
from tests import weight_sleeve_fixtures as fixtures
from tests.test_weight_sleeve import CAPITAL, FIXTURES, _curve, _fills, _frame

pytest.importorskip("photon_rust_core")

RULES = dict(name="Dip", side="long", entry_setup="C < MA(C, 5)", exit_rule="bars_held >= 3", max_positions=1,
             qty_type="percent", quantity=0.2)


def _book() -> t.Book:
    return t.book(t.node("hold", t.leaf(fixtures.fixed, size=0.5), slot="close_to_close"),
                  t.node("night", t.leaf(fixtures.fixed, size=0.3), slot="overnight"),
                  t.node("gap", t.leaf(fixtures.fixed, symbol="BBB", size=0.2), slot="day"))


@pytest.fixture(autouse=True)
def _python_engine_default():
    """Overrides the conftest fixture of the same name: a user names no core."""


@pytest.fixture(autouse=True)
def _no_trust(monkeypatch):
    monkeypatch.delenv(TRUSTED_COLUMN_MODULES_ENV, raising=False)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())


def _run(strategies, frame=None, **options):
    return _rows(run_backtest(strategies, _frame() if frame is None else frame, CAPITAL, options))


def _rows(result):
    rows = result if isinstance(result, list) else [result]
    assert all(row.get("core_path") == "rust" for row in rows)
    return rows


def test_the_book_itself_runs_without_a_trust_step_or_options():
    core = pt.weights("Core", _book(), trackers=True)
    rows = _rows(pt.run_backtest_advanced_fast([core, pt.AdvancedStrategy(**RULES)], _frame(), initial_capital=CAPITAL))
    assert {row.get("strategy_name") for row in rows} >= {"Core", "Core_hold", "Core_night", "Core_gap", "Dip"}
    assert _fills(rows)
    alone = _rows(pt.run_backtest_advanced_fast(pt.weights("Core", _book()), _frame(), initial_capital=CAPITAL))
    assert _fills(alone)


def test_every_form_of_a_book_gives_the_same_run(monkeypatch):
    """The record, its column function, "module:NAME" of either, and the documented two-value form."""
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)
    monkeypatch.setattr(fixtures, "RECORD", _book(), raising=False)
    monkeypatch.setattr(fixtures, "FUNCTION", t.column(_book()), raising=False)
    given = [_book(), t.column(_book()), f"{FIXTURES}:RECORD", f"{FIXTURES}:FUNCTION"]
    runs = [_run(pt.weights("Core", book, hold__size=0.4)) for book in given]
    strategies, specs = pt.weights("Core", _book(), hold__size=0.4)
    runs.append(_run(strategies, feature_providers=specs))
    for rows in runs[1:]:
        assert _fills(rows) == _fills(runs[0])
        np.testing.assert_array_equal(_curve(rows), _curve(runs[0]))


def test_the_sleeve_is_the_documented_pair_and_prints_short():
    core = pt.weights("Core", _book(), trackers=True)
    strategies, specs = core
    assert strategies is core.strategies and specs is core.columns and core[0] is core.strategies
    assert repr(core) == "<weights sleeve 'Core': 1 strategy, 3 trackers, 8 columns>"


def test_one_fold_serves_the_open_and_the_close(monkeypatch):
    calls = []

    def counted(bars, size=0.5):
        calls.append(size)
        return fixtures.fixed(bars, size=size)

    core = pt.weights("Core", t.book(t.node("hold", t.leaf(counted), slot="close_to_close")))
    _run(core)
    assert len(calls) == 1
    record = _book()
    assert copy.deepcopy(record) is record  # a frozen record: the run's copy of its options keeps the one book


def test_what_is_no_book_is_refused_by_name():
    with pytest.raises(TypeError, match=r"'Core' needs a t\.book\(\.\.\.\).*not a Node"):
        pt.weights("Core", _book().nodes[0])
    with pytest.raises(TypeError, match="needs a t.book"):
        pt.weights("Core", fixtures.fixed)


def test_a_column_given_twice_is_refused_by_name():
    core = pt.weights("Core", _book())
    with pytest.raises(ValueError, match="sleeve 'Core' carries its own columns.*Core_book_open"):
        _run([core], feature_providers=core.columns)


def test_other_columns_stay_beside_the_sleeves(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)
    options = {"feature_providers": [pt.Column(f"{FIXTURES}:plain_column", alias="Mine")]}
    rules = pt.AdvancedStrategy(**{**RULES, "entry_setup": "Mine < MA(C, 5)"})
    rows = _run([pt.weights("Core", _book()), rules], **options)
    assert any(row.get("strategy_name") == "Dip" and row.get("trades") for row in rows)
    assert len(options["feature_providers"]) == 1  # the caller's options are not changed


def test_the_record_is_not_saved():
    with pytest.raises(TypeError):
        json.dumps(pt.weights("Core", _book()).columns)


# --- the latest weights ----------------------------------------------------------------------------------------------


def test_latest_weights_are_the_last_decisions_of_the_run():
    core, frame = pt.weights("Core", _book(), trackers=True), _frame()
    latest = pt.latest_weights(core, frame)
    # AAA: 0.5 held + 0.3 overnight at this close, 0.5 from the next open; BBB: only in the day
    assert list(latest.columns) == ["this_close", "next_open"] and latest.index.name == "symbol"
    assert latest.columns.name == str(frame.index.get_level_values("date").max().date())
    assert latest.loc["AAA"].tolist() == pytest.approx([0.8, 0.5]) and latest.loc["BBB"].tolist() == [0.0, 0.2]
    held = pt.latest_weights(pt.weights("Core", t.book(_book().nodes[0])), frame)
    assert held.loc["AAA"].tolist() == [0.5, 0.5]  # equal: held through the open


def test_latest_weights_equal_the_targets_the_run_plans_and_need_a_bar():
    """Bars that change the weights every day: on every cut of the data the last row equals what the run's own columns
    decide there, and a symbol without a bar on the last date has no decision."""
    def strength(bars):
        moves = bars.C / bars.C.shift(3) - 1
        return moves.div(moves.abs().sum(axis=1), axis=0)

    book = t.book(t.node("core", t.leaf(strength, warmup=3), slot="close_to_close", weight=0.6),
                  t.node("night", t.leaf(strength, warmup=3), slot="overnight", weight=0.4))
    core, frame = pt.weights("Core", book), _frame()
    full = _run(core, frame)
    planned = {(row["bar_index"], row["symbol"]): row["raw_target"]
               for row in next(row["target"] for row in full if row.get("target"))["adjustments"]
               if row.get("execution_boundary") == "this_close" or row.get("event") == "close"}
    dates = frame.index.get_level_values("date").unique()
    for bar in (10, 20, 30):
        latest = pt.latest_weights(core, frame.loc[:dates[bar]])
        for symbol in ("AAA", "BBB"):
            assert latest.at[symbol, "this_close"] == pytest.approx(planned[bar, symbol])
    gap = frame.drop((dates[-1], "BBB"))
    assert pt.latest_weights(core, gap).loc["BBB"].isna().all()


def test_latest_weights_leave_out_a_market_holiday_as_the_run_does():
    core, dates = pt.weights("Core", _book()), pd.bdate_range("2026-03-02", "2026-04-03")  # ends on Good Friday
    frame = pd.DataFrame({name: 10.0 for name in ("O", "H", "L", "C")} | {"V": 1e6},
                         index=pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "symbol"]))
    with pytest.warns(UserWarning, match="outside the XNYS calendar"):
        latest = pt.latest_weights(core, frame, {"calendar": "XNYS"})
    assert latest.columns.name == "2026-04-02"
    assert pt.latest_weights(core, frame).columns.name == "2026-04-03"


def test_latest_weights_needs_a_sleeve():
    with pytest.raises(TypeError, match=r"pt\.weights"):
        pt.latest_weights(_book(), _frame())


def test_the_summary_of_a_book_alone_does_not_say_that_nothing_traded():
    assert "entry signals" not in pt.summary(run_backtest(pt.weights("Core", _book()), _frame(), CAPITAL))


# --- the look-ahead note ---------------------------------------------------------------------------------------------


def _notes(rows):
    return [item["message"] for item in rows[0].get("build_warning_details") or () if item["handler"] == "causal_check_off"]


def test_a_book_that_ran_unchecked_says_so_once():
    (note,) = _notes(_run(pt.weights("Core", _book(), trackers=True)))
    assert note == ("look-ahead was not checked in the weights book columns 'Core_book_open', 'Core_book_close' and 6 "
                    "more: the check is opt-in in backtests; run once with the option check_columns=True")
    assert _notes(_run(pt.weights("Core", _book()), check_columns=True)) == []
    assert _notes(_run(pt.weights("Core", _book(), causal_check="on"))) == []


def test_the_summary_shows_the_look_ahead_note():
    core = pt.weights("Core", _book())
    assert "info: look-ahead was not checked" in pt.summary(run_backtest(core, _frame(), CAPITAL))
    assert "look-ahead" not in pt.summary(run_backtest(core, _frame(), CAPITAL, {"check_columns": True}))
