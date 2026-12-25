"""The slot ``next_open`` of a weights book: decided at the close, traded at the next open, the timing of
``pt.backtest_weights``. A hand-calculated case, equality with that function on the same table, the look-ahead check, the
same book in a script, other bar sizes, and what is refused by name. Synthetic bars, textbook rules."""
from __future__ import annotations

import json
import math
from pathlib import Path
import runpy
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest import columns
from photontest import tree as t
from photontest.causal_check import CausalCheckError
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.engine.run import run_backtest
from photontest.feature_providers import FeatureProviderError, load_feature_providers, normalize_feature_provider_specs
from photontest.realtest_execution import run_rts
from photontest.tree._spec import book_from_spec
from photontest.shared_cache import SharedDataCache
from tests import rts_node_fixtures as nodes
from tests import weight_tree_fixtures as rules
from tests.test_rts_nodes import _records
from tests.test_weight_sleeve import CAPITAL, CLOSE, _curve, _fills, _frame, _run_script, _target

pytest.importorskip("photon_rust_core")

F = "tests.rts_node_fixtures"


@pytest.fixture(autouse=True)
def _python_engine_default():
    """Overrides the conftest fixture of the same name: a user names no core."""


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, F)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())


def _trend(**node):
    return t.node("trend", t.leaf(rules.trend, warmup=5, lookback=5), slot="next_open", **node)


def _run(sleeve, frame=None, **options):
    made = run_backtest(sleeve, _frame() if frame is None else frame, CAPITAL, options)
    rows = made if isinstance(made, list) else [made]
    assert all(row["core_path"] == "rust" for row in rows)
    return rows


def _walk(n=120, seed=5):
    """A random walk of two symbols with a gap at each open, long enough for the look-ahead checks."""
    rng, dates, parts = np.random.default_rng(seed), pd.bdate_range("2024-01-02", periods=n), []
    for symbol in sorted(CLOSE):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.004, n))
        parts.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * 1.002, "L": np.minimum(open_, close) * 0.998,
                                   "C": close, "V": 1e6},
                                  index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(parts).sort_index()


def _outputs(book, frame=None):
    """The fold's tables by output name."""
    wide = {key: table.unstack() for key, table in (_frame() if frame is None else frame).items()}
    return t.column(book)(SimpleNamespace(**wide))


def test_a_weight_decided_at_the_close_is_bought_at_the_next_open_and_sold_at_the_open_after():
    """50 % of AAA decided on rows 0 and 1, nothing from row 2 on: two share counts and one sale, by hand."""
    def two_days(bars):
        return pd.DataFrame({"AAA": [0.5, 0.5] + [0.0] * (len(bars.C) - 2)}, index=bars.C.index)

    fills = _fills(_run(pt.weights("Core", t.book(t.node("hold", t.leaf(two_days), slot="next_open")))))
    close = CLOSE["AAA"]
    opens = np.r_[close[0], close[:-1] * 1.001]
    first = math.trunc(0.5 * CAPITAL / close[0])  # sized at the close of row 0, filled at the open of row 1
    equity = CAPITAL + first * (close[1] - opens[1])
    second = math.trunc(0.5 * equity / close[1] - first)  # the same weight again trades the drift
    assert [(bar, when, name) for bar, when, name, *_ in fills] == [(1, "next_open", "AAA"), (2, "next_open", "AAA"),
                                                                   (3, "next_open", "AAA")][:len(fills)]
    assert [shares for *_, shares, _price, _fee in fills] == [first, second, -(first + second)]
    assert [price for *_, price, _fee in fills] == pytest.approx(opens[1:4])


def test_the_same_table_gives_the_run_of_backtest_weights():
    frame = _frame()
    wide = frame["C"].unstack()
    up = wide > wide.rolling(5).mean()
    table = up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)
    table.iloc[:5] = 0.0  # the leaf's warm-up
    by_table = pt.backtest_weights(table, frame, initial_capital=CAPITAL)
    exact = SharedDataCache.from_df(frame, dtype="float64")  # as backtest_weights reads its prices
    (row,) = _run(pt.weights("Core", t.book(_trend())), exact, qty_lot_size=1e-8)
    ours, theirs = _fills([row]), _fills([by_table])
    assert len(ours) > 20 and [fill[:3] for fill in ours] == [fill[:3] for fill in theirs]
    for mine, other in zip(ours, theirs):
        assert mine[3:] == pytest.approx(other[3:], rel=1e-9)
    assert _curve([row]) == pytest.approx(_curve([by_table]), rel=1e-12)


def test_the_check_lets_a_rule_read_the_final_close_and_catches_the_next_open():
    honest = t.book(_trend(overlays=[t.vol_target(0.1, lookback=5)]), event_overlays=[t.hedge("AAA", lookback=5)])
    summary = pt.summary(_run(pt.weights("Core", honest), _walk(), check_columns=True))
    assert "look-ahead check passed" in summary
    with pytest.raises(CausalCheckError, match="node 'early'"):
        _run(pt.weights("Core", t.book(t.node("early", t.leaf(rules.open_leak), slot="next_open"))), _walk(), check_columns=True)


def test_the_last_decision_is_in_latest_weights_and_in_the_order_sheet():
    from photontest.engine.orders_mode import emit_next_bar_orders

    sleeve, frame = pt.weights("Core", t.book(_trend(), t.node("rest", t.leaf(nodes.fixed, size=0.2), slot="next_open")),
                               weight=0.5), _walk()
    close = frame["C"].unstack()
    latest = pt.latest_weights(sleeve, frame)
    assert list(latest.columns) == ["next_open"]
    dates = frame.index.unique("date")
    before = pt.latest_weights(sleeve, frame.loc[:dates[-2]])["next_open"]
    fills = _fills(_run(sleeve, frame))
    assert fills[-1][0] == len(dates) - 1  # the last bar fills what the bar before decided, and its own decision waits
    held = {name: sum(fill[3] for fill in fills if fill[2] == name) for name in CLOSE}
    equity = _curve(_run(sleeve, frame.loc[:dates[-2]]))[-1]
    for name, weight in before.items():
        assert abs(held[name] - weight * equity / close[name].iloc[-2]) < 1
    sheet = emit_next_bar_orders(sleeve, frame, CAPITAL, {"core": "rust_only"}).orders
    assert len(sheet) and set(sheet["boundary"]) == {"open"}
    signed = sheet["quantity"].where(sheet["action"] == "entry", -sheet["quantity"])  # a long-only book
    after = {name: held[name] + signed[sheet["symbol"] == name].sum() for name in CLOSE}
    equity = _curve(_run(sleeve, frame))[-1]
    for name, weight in latest["next_open"].items():
        assert abs(after[name] - weight * equity / close[name].iloc[-1]) < 1


def test_trackers_blocks_and_a_nested_node():
    book = t.book(_trend(weight=0.6, overlays=[t.gross_cap(0.8)]),
                  t.node("outer", t.node("inner", t.leaf(nodes.everywhere, size=0.4)), slot="next_open", weight=0.5),
                  event_overlays=[t.interval_cap(overnight=0.5, day=0.4), t.symbol_caps(long=0.35)])
    rows = _run(pt.weights("Core", book, trackers=True))
    assert {row.get("strategy_name") for row in rows} >= {"Core", "Core_trend", "Core_outer", "Core_inner"}
    made = _outputs(book)
    assert set(made) == {"book_open", "trend_open", "outer_open", "inner_open"}
    assert made["inner_open"].iloc[-1].tolist() == [0.4, 0.4]
    # the smaller cap binds: the holding is there over the night and over the day
    assert made["book_open"].abs().sum(axis=1).max() == pytest.approx(0.4)


def test_the_model_return_is_the_night_on_the_old_holding_and_the_day_on_the_new():
    seen = {}

    def note(weights, returns, bars):
        seen["returns"] = returns.to_numpy()
        return weights

    def ramp(bars):
        return pd.DataFrame({"AAA": np.arange(len(bars.C)) / 100}, index=bars.C.index)

    _outputs(t.book(t.node("hold", t.leaf(ramp), slot="next_open", overlays=[t.overlay(note)])))
    close, w = CLOSE["AAA"], np.arange(len(CLOSE["AAA"])) / 100
    opens = np.r_[close[0], close[:-1] * 1.001]
    equity, shares = [1.0, 1.0], w / close  # shares per unit of the equity at each decision
    for row in range(2, len(w)):
        night = shares[row - 2] * equity[row - 2] * (opens[row] - close[row - 1])
        equity.append(equity[row - 1] + night + shares[row - 1] * equity[row - 1] * (close[row] - opens[row]))
    assert seen["returns"][2:] == pytest.approx(np.diff(equity)[1:] / equity[1:-1])


def test_the_drawdown_ladder_reads_that_return():
    book = t.book(t.node("hold", t.leaf(nodes.fixed, size=1.0), slot="next_open"),
                  event_overlays=[t.drawdown_ladder([0.05], [0.5])])
    dates = pd.bdate_range("2024-01-02", periods=6)
    opens, close = [100, 100, 100, 90, 90, 90], [100, 100, 100, 90, 90, 90]  # one gap down, into row 3
    frame = pd.DataFrame({"O": opens, "H": opens, "L": close, "C": close, "V": 1.0}, dtype=float,
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    assert _outputs(book, frame)["book_open"]["AAA"].tolist() == [1, 1, 1, 0.5, 0.5, 0.5]


def test_a_rebalanced_book_trades_on_its_dates():
    book = t.book(t.node("hold", t.leaf(nodes.everywhere, size=0.5), slot="next_open", overlays=[t.rebalance("week_end")]))
    frame = _walk()
    fills = _fills(_run(pt.weights("Core", book), frame, check_columns=True, target_policy={"drift_band": 0.01}))
    days = {frame.index.unique("date")[bar].day_name() for bar, *_ in fills[2:]}
    assert days <= {"Monday"} and len(fills) >= 2


def test_optimize_varies_it():
    from photontest.research.optimizer import optimize

    def build(config):
        strategies, specs = pt.weights("Core", t.book(_trend()), **config)
        return strategies, {"feature_providers": specs}

    found = optimize(build, SharedDataCache.from_df(_frame(), dtype="float64"), {"trend__lookback": [3, 5, 8]},
                     objective="Sharpe")
    assert [trial.status for trial in found.trials] == ["ok"] * 3
    assert len({trial.objective for trial in found.trials}) == 3


# --- bars ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("freq, options", [
    ("W-FRI", {"timeframe": "1w"}), ("ME", {"timeframe": "1mo"}), ("D", {"timeframe": "1d"}),
    ("h", {"timeframe": "1h"})], ids=["weekly", "monthly", "crypto days", "hourly"])
def test_it_runs_on_bars_of_any_size(freq, options):
    frame = _walk()
    index = pd.date_range("2020-01-01", periods=120, freq=freq)
    frame.index = pd.MultiIndex.from_product([index, sorted(CLOSE)], names=["date", "symbol"])
    fills = _fills(_run(pt.weights("Core", t.book(_trend())), frame, check_columns=True, **options))
    assert len(fills) > 10 and {when for _, when, *_ in fills} == {"next_open"}
    assert fills[0][0] == 6  # five bars of warm-up, decided on the next, bought at the open after it


def test_futures_with_a_point_value():
    fills = _fills(_run(pt.weights("Core", t.book(t.node("hold", t.leaf(nodes.fixed, size=0.5), slot="next_open"))),
                        point_value=50.0))
    assert fills[0][:4] == (1, "next_open", "AAA", 0.5 * CAPITAL / (100.0 * 50))


# --- a script --------------------------------------------------------------------------------------------------------

NODES = f"""
Node: Trend
    Slot: NextOpen
    Parts: Leaf("{F}:momentum", lookback = 3)
    Overlays: GrossCap(limit = 0.6)
Node: Rest
    Slot: next_open
    Parts: Leaf("{F}:everywhere", size = 0.2)
Node: Root
    Parts: 0.7 * Trend, 0.3 * Rest

"""
TWIN = t.book(t.node("Trend", t.leaf(nodes.momentum, lookback=3), slot="next_open", weight=0.7, overlays=[t.gross_cap(0.6)]),
              t.node("Rest", t.leaf(nodes.everywhere, size=0.2), slot="next_open", weight=0.3))


def test_a_script_says_it_too(tmp_path):
    scripted = _fills(_run_script(tmp_path, "", NODES + "Strategy: Book\n    Weights: Root\n"))
    python = _fills(_run(pt.weights("Book", TWIN)))
    held = [{name: np.cumsum([fill[3] * (fill[0] == bar and fill[2] == name) for bar in range(40) for fill in fills])[-1]
             for name in CLOSE} for fills in (scripted, python)]
    assert len(python) > 10 and all(abs(held[0][name] - held[1][name]) <= 1 for name in CLOSE)  # its prices are rounded
    spec = t.from_rts(tmp_path / "book.rts", "Root")
    assert [node["slot"] for node in spec["nodes"]] == ["next_open"] * 2
    assert _fills(_run(pt.weights("Book", spec))) == python


def test_a_script_reads_it_with_weights_only(tmp_path):
    from photontest.rts_check import check_rts

    _run_script(tmp_path, "", NODES + "Strategy: Book\n    Weights: Root\n")
    path = tmp_path / "four.rts"
    path.write_text("Settings:\n    DataFile: bars.csv\n\n" + NODES + "Strategy: Book\n    DynamicSizing: True\n"
                    "    QtyType: Weight\n    TargetNextOpen: Root\n    TargetThisClose: Root\n")
    messages = [item.message for item in check_rts(path) if item.severity == "error"]
    assert "write Weights: Root" in messages[0]


def test_the_order_sheet_of_a_script_has_the_orders_of_the_next_open(tmp_path, capsys):
    from photontest.cli import main

    _run_script(tmp_path, "", NODES + "Strategy: Book\n    Weights: Root\n")
    capsys.readouterr()
    assert main(["-orders", str(tmp_path / "book.rts"), "--output", str(tmp_path / "sheet"), "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["orders"] and not answer.get("undecided_at_close")


def test_a_weights_script_joins_a_book_of_the_same_slot_only(tmp_path):
    _run_script(tmp_path, "", NODES + "Strategy: Book\n    Weights: Root\n")
    part = t.script("Part", str(tmp_path / "book.rts"), weight=0.5)
    book = t.book(part, _trend(weight=0.5))
    assert [node["slot"] for node in t.describe(book)["nodes"]] == ["next_open"] * 3
    with pytest.raises(ValueError, match="'Part__Trend'.*next_open.*'hold'.*close_to_close"):
        t.book(part, t.node("hold", t.leaf(nodes.fixed), slot="close_to_close"))


# --- what is said and refused ----------------------------------------------------------------------------------------


def test_the_summary_names_the_slots():
    summary = pt.summary(_run(pt.weights("Core", t.book(_trend()))))
    assert "'Core'" in summary and "next_open (decided at the close, traded at the next open)" in summary
    two = t.book(t.node("a", t.leaf(nodes.fixed), slot="close_to_close"), t.node("b", t.leaf(nodes.fixed), slot="overnight"))
    summary = pt.summary(_run(pt.weights("Core", two, trackers=True)))
    assert summary.count("close_to_close (") == summary.count("overnight (") == 1


def test_a_book_that_asks_for_more_than_the_account_is_named():
    def book(aaa, bbb):
        return t.book(t.node("a", t.leaf(nodes.fixed, size=aaa), slot="next_open"),
                      t.node("b", t.leaf(nodes.fixed, symbol="BBB", size=bbb), slot="next_open"))

    cut, gross, quiet = (pt.summary(_run(pt.weights("Core", book(*sizes)))) for sizes in ((1.5, 0), (1.5, -1.5), (0.5, -0.4)))
    assert "'Core' asked for up to 150 % of the account" in cut and "opens. Lower the weights" in cut
    assert "'Core' asked for up to 300 % of the account, longs and shorts added up" in gross
    assert "asked for" not in quiet and "final close" not in quiet


def test_a_book_trades_at_the_next_open_with_all_its_parts_or_with_none(tmp_path):
    for slot in ("close_to_close", "overnight", "day"):
        with pytest.raises(ValueError, match=f"'trend' has slot next_open and node 'other' {slot}: .* or with none"):
            t.book(_trend(), t.node("other", t.leaf(nodes.fixed), slot=slot))
    with pytest.raises(ValueError, match="daily slot beside a part with decision times"):
        t.book(_trend(), t.node("other", t.leaf(nodes.fixed), slot=t.times("10:00")))
    path = tmp_path / "model.rts"
    path.write_text("Strategy: Hold\n    Side: Long\n    EntrySetup: C > 0\n    ExitRule: BarsHeld >= 3\n    Quantity: 10\n")
    with pytest.raises(ValueError, match="next_open and script part 'model' trades at opens and closes"):
        t.book(_trend(), t.script("model", str(path)))


def test_an_event_overlay_cannot_hold_for_the_night_alone():
    def only_nights(slots, bars):
        return {**slots, "overnight": slots["close_to_close"], "close_to_close": slots["day"]}

    with pytest.raises(FeatureProviderError, match="only_nights.*overnight.*next_open"):
        _run(pt.weights("Core", t.book(_trend(), event_overlays=[only_nights])))


def test_live_refuses_it_and_says_why():
    sleeve = pt.weights("Core", t.book(_trend()))
    with pytest.raises(FeatureProviderError, match="Core_book_open.*not live-safe.*next_open.*backtests only.*close_to_close"):
        load_feature_providers(normalize_feature_provider_specs({"feature_providers": sleeve.columns}), engine_mode="live")


def test_the_example_is_one_book_in_both_forms(tmp_path, monkeypatch, capsys):
    """examples/weight_books/next_open_book.py and next_open_book.rts."""
    folder = Path(__file__).resolve().parents[1] / "examples" / "weight_books"
    for name in ("next_open_book.py", "next_open_book.rts"):
        shutil.copy(folder / name, tmp_path / name)
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "next_open_book")
    monkeypatch.syspath_prepend(str(tmp_path))
    names = runpy.run_path(str(tmp_path / "next_open_book.py"), run_name="__main__")
    said = capsys.readouterr().out
    assert "look-ahead check passed" in said and "next_open (decided" in said
    path = tmp_path / "next_open_book.rts"
    script = run_rts(path)
    assert script.core_path == "rust"
    assert _records(book_from_spec(t.from_rts(path, "Evening"))) == _records(names["NEXT_OPEN_BOOK"])
    assert len(_fills(script.results)) > 100 and {fill[1] for fill in _fills(script.results)} == {"next_open"}
