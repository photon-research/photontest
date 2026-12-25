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
from tests.test_weight_sleeve import CAPITAL, FIXTURES, _curve, _fills, _frame, _run_script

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
    assert "info: look-ahead check passed: 'Core_book_open', 'Core_book_close'" in pt.summary(
        run_backtest(core, _frame(), CAPITAL, {"check_columns": True}))


# --- the first trade ---------------------------------------------------------------------------------------------------


def _first_trade(rows):
    return [line for line in pt.summary(rows).splitlines() if line.startswith("info: first trade")]


def test_the_summary_says_how_long_a_book_waits_and_from_where_its_numbers_count(tmp_path, monkeypatch):
    waits = t.book(t.node("hold", t.leaf(fixtures.fixed, size=0.5, warmup=10), slot="close_to_close"))
    days = _frame().index.get_level_values(0).unique()
    (line,) = _first_trade(_run(pt.weights("Core", waits)))
    assert line == (f"info: first trade {days[10].date()}: the account waits 10 bars for it. The yearly return and the Sharpe count "
                    "those bars too; the same book as a script counts from the first trade")
    assert _first_trade(_run(pt.weights("Core", _book()))) == []  # it trades at once
    # The bars of the run, not of the data; a rule beside the book that trades earlier is the account's first trade.
    (line,) = _first_trade(_run(pt.weights("Core", waits), analysis_start=str(days[4].date())))
    assert line.startswith(f"info: first trade {days[10].date()}: the account waits 6 bars for it.")
    early = pt.AdvancedStrategy(name="Early", side="long", entry_setup="C > 0", exit_rule="bars_held >= 1",
                                max_positions=1, qty_type="percent", quantity=0.1)
    assert _first_trade(_run([pt.weights("Core", waits), early], analysis_start=str(days[4].date()))) == []

    leaves = "tests.rts_node_fixtures"
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, leaves)
    script = _run_script(tmp_path, "", f'Node: Hold\n    Slot: CloseToClose\n    Parts: Leaf("{leaves}:momentum", lookback = 10)\n\n'
                                       "Strategy: Core\n    Weights: Hold\n")
    (line,) = _first_trade(script)
    assert line == (f"info: first trade {days[10].date()}: the account waits 10 bars for it. The yearly return and the Sharpe count "
                    "from that trade")


# --- messages --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 2])
def test_an_error_inside_a_leaf_names_the_leaf_and_its_node(workers):
    def sectors(bars):
        return bars.C["XLF"]

    book = t.book(t.node("hold", t.leaf(fixtures.fixed), slot="close_to_close"),
                  t.node("rotate", t.leaf(sectors), slot="close_to_close"))
    with pytest.raises(ValueError, match="'Core_book_open'.* leaf 'sectors' of node 'rotate': KeyError: 'XLF'"):
        _run(pt.weights("Core", book), fold_workers=workers)


@pytest.mark.parametrize("given", [lambda: _book(), lambda: [_book()], lambda: t.column(_book())])
def test_a_book_run_as_a_strategy_says_what_to_write(given):
    with pytest.raises(TypeError, match=r'pt\.weights\("Core", book\)'):
        run_backtest(given(), _frame(), CAPITAL)


def test_what_one_part_adds_is_the_book_without_it():
    """The guide's recipe: the part's weight 0."""
    def book(*names):
        parts = {"hold": t.leaf(fixtures.fixed, size=0.5), "gap": t.leaf(fixtures.fixed, symbol="BBB", size=0.2)}
        return t.book(*(t.node(name, parts[name], slot="close_to_close") for name in names))

    without = _run(pt.weights("Core", book("hold", "gap"), gap__weight=0))
    assert _fills(without) == _fills(_run(pt.weights("Core", book("hold")))) != _fills(_run(pt.weights("Core", book("hold", "gap"))))


def test_a_parts_weight_is_a_parameter_of_the_book(tmp_path):
    """``<node>__weight`` gives the book that was written with that weight: nested, rebalanced, tracked, a script part."""
    path = tmp_path / "model.rts"
    path.write_text("Strategy: Hold\n    Side: Long\n    EntrySetup: C > 0\n    ExitRule: BarsHeld >= 3\n    QtyType: Percent\n"
                    "    Quantity: 30\n")

    def book(inner, gap, model):
        return t.book(
            t.node("outer", t.node("inner", t.leaf(fixtures.fixed, size=0.5), weight=inner), t.leaf(fixtures.everywhere, size=0.1),
                   slot="close_to_close", overlays=[t.rebalance("week_end")]),
            t.node("gap", t.leaf(fixtures.fixed, symbol="BBB", size=0.4), slot="day", weight=gap),
            t.script("model", str(path), weight=model))

    given = _run(pt.weights("Core", book(1.0, 1.0, 1.0), trackers=True, inner__weight=0.6, gap__weight=0.5, model__weight=0.3))
    written = _run(pt.weights("Core", book(0.6, 0.5, 0.3), trackers=True))
    assert _fills(given) == _fills(written) != _fills(_run(pt.weights("Core", book(1.0, 1.0, 1.0))))
    assert [_curve([row]).tolist() for row in given[1:]] == [_curve([row]).tolist() for row in written[1:]]
    for wrong in (None, True, "0.5", float("nan")):
        with pytest.raises(columns.FeatureProviderError, match="gap__weight.*must be a number"):
            _run(pt.weights("Core", book(1.0, 1.0, 1.0), gap__weight=wrong))


def test_optimize_sizes_a_part():
    from photontest.research.optimizer import optimize
    from photontest.shared_cache import SharedDataCache

    def build(config):
        strategies, specs = pt.weights("Core", _book(), **config)
        return strategies, {"feature_providers": specs}

    found = optimize(build, SharedDataCache.from_df(_frame(), dtype="float64"), {"hold__weight": [0, 0.5, 1.0]}, objective="Sharpe")
    assert [trial.status for trial in found.trials] == ["ok"] * 3 and len({trial.objective for trial in found.trials}) == 3


def test_a_blocks_own_parameter_named_weight_stays_its_own():
    def lean(children, weights, weight):
        return children[0] * weight

    book = t.book(t.node("hold", t.leaf(fixtures.fixed, size=0.5), slot="close_to_close", weight=0.5,
                         combine=t.overlay(lean, weight=0.8)))
    assert _fills(_run(pt.weights("Core", book, hold__weight=0.4)))[0][3] == 1000 * 0.5 * 0.5 * 0.4


def test_the_live_log_key_names_a_nodes_weight_only_when_it_is_changed():
    """A log written before node weights were parameters still fits its book."""
    def key(**params):
        return columns.weights_column_key(pt.weights("Core", _book(), **params).columns[0]["config"])

    before = {"gap__size": 0.2, "gap__symbol": "BBB", "hold__size": 0.5, "night__size": 0.3}
    assert key() == key(hold__weight=1.0) == "t.book(...)|" + json.dumps(before, sort_keys=True)
    assert "hold__weight" in key(hold__weight=0.5)


def test_vol_target_over_the_book_in_a_run_with_dates_trackers_and_a_sweep(tmp_path, monkeypatch):
    """The whole book at one volatility: checked for look-ahead, beside a rebalance, the same in a script, swept."""
    from photontest.research.optimizer import optimize
    from photontest.shared_cache import SharedDataCache
    from tests import rts_node_fixtures as nodes
    from tests.test_weight_next_open import _walk

    book = t.book(t.node("Hold", t.leaf(nodes.everywhere, size=0.3), slot="close_to_close", overlays=[t.rebalance("week_end")]),
                  t.node("Night", t.leaf(nodes.everywhere, size=0.2), slot="overnight"),
                  event_overlays=[t.vol_target(0.03, lookback=10), t.interval_cap(overnight=1.0, day=1.0)])
    plain = t.book(*book.nodes)
    rows = _run(pt.weights("Core", book, trackers=True), _walk(), check_columns=True)
    unsized = _run(pt.weights("Core", plain, trackers=True), _walk())

    def wobble(row):
        return np.std(np.diff(_curve([row])[20:]) / _curve([row])[20:-1]) * 252 ** 0.5

    account, before = (next(row for row in found if row["strategy_name"] == "Core") for found in (rows, unsized))
    assert wobble(before) > 0.05 and wobble(account) == pytest.approx(0.03, rel=0.25)
    tracked, alone = (next(row for row in found if row["strategy_name"] == "Core_Night") for found in (rows, unsized))
    assert _curve([tracked]).tolist() == _curve([alone]).tolist()  # a part alone is not sized

    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "tests.rts_node_fixtures")
    leaf = 'Leaf("tests.rts_node_fixtures:everywhere", size = {})'
    scripted = _fills(_run_script(tmp_path, "", f"""Node: Hold
    Slot: CloseToClose
    Parts: {leaf.format(0.3)}
    Overlays: Rebalance(when = "week_end")
Node: Night
    Slot: Overnight
    Parts: {leaf.format(0.2)}
Node: Root
    Parts: Hold, Night
    EventOverlays: VolTarget(target = 0.03, lookback = 10, bars_per_year = 252), IntervalCap(overnight = 1.0, day = 1.0)

Strategy: Core
    Weights: Root
"""))
    python = _fills(_run(pt.weights("Core", book)))
    assert len(scripted) == len(python) and all(a[:3] == b[:3] and abs(a[3] - b[3]) <= 1 for a, b in zip(scripted, python))

    def build(config):
        strategies, specs = pt.weights("Core", book, **config)
        return strategies, {"feature_providers": specs}

    found = optimize(build, SharedDataCache.from_df(_frame(), dtype="float64"), {"vol_target__target": [0.02, 0.05]},
                     objective="NetProfit")
    assert [trial.status for trial in found.trials] == ["ok"] * 2 and found.trials[0].objective != found.trials[1].objective
