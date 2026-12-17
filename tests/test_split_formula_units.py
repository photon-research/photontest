"""8b C: with raw prices and separate split processing, a formula evaluated for formula bar fb reads every position
and order value in fb's share units (FillPrice, shares, unrealized P&L, watermarks, PrevExitStop/Limit, strategy and
scope valuations), as its bar data; a price it sets for a later bar t (exit level, entry limit/stop) is divided by
R, the product of the split ratios on rows fb+1..t. AAA: 10 shares bought at 100 (bar 1 open), flat at 100, a 2:1
split at the bar-3 open (50 after). Nothing changes economically, so nothing may exit or fill on the split bar."""
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _frame():
    dates = pd.date_range("2025-01-06", periods=7, freq="B")
    px = [100.0, 100.0, 100.0, 50.0, 50.0, 50.0, 50.0]
    rows = [dict(date=d, symbol="AAA", O=p, H=p * 1.005, L=p * 0.995, C=p, V=1e6, split_ratio=(2.0 if k == 3 else 1.0))
            for k, (d, p) in enumerate(zip(dates, px))]
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _run(options, frame=None, **fields):
    base = dict(name="s", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["AAA"],
                entry_setup="BarNum == 1", entry_time="next_open", exit_rule="0")
    base.update(fields)
    result = run_backtest([AdvancedStrategy(**base)], _frame() if frame is None else frame, 100_000.0,
                          {"corporate_action_policy": "separate_actions", "liquidate_on_end": True, **options})
    port = result[-1] if isinstance(result, list) else result
    return [(t["entry_date"], t["exit_date"], t["shares"]) for t in port["trades"]], port


EXITS = [
    dict(exit_rule="C > FillPrice * 1.5", exit_time="next_open"),
    dict(exit_rule="UnrealizedPnL > 100", exit_time="next_open"),
    # absolute thresholds: true from the split close on (high since entry 50.25, 20 shares), so the exit is decided
    # at the bar-3 close and fills at the bar-4 open, never at the split open
    dict(exit_rule="HighSinceEntry < 90", exit_time="next_open", _exit=4),
    dict(exit_rule="position_shares > 15", exit_time="next_open", _exit=4),
    dict(exit_rule="StrategyM2M > 100", exit_time="next_open"),
    dict(exit_rule="C > FillPrice * 1.5", exit_time="next_close"),
    dict(exit_stop="C - 5", exit_stop_time="intraday"),
    dict(exit_stop="Max(PrevExitStop, C - 5)", exit_stop_time="intraday"),
    dict(exit_limit="FillPrice * 1.2", exit_limit_time="next_open"),
    dict(exit_stop="C - 5", exit_stop_time="next_close"),
]


@pytest.mark.parametrize("fields", EXITS, ids=lambda f: " ".join(f"{k}={v}" for k, v in f.items()))
@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_decision_before_a_split_reads_its_own_close_units(fields, bar_core):
    fields = dict(fields)
    expected_exit = fields.pop("_exit", 6)  # 6: held to the end of data
    trades, _ = _run({"bar_core": bar_core, "core": "python"}, **fields)
    assert [(entry, exit_) for entry, exit_, _ in trades] == [(1, expected_exit)]


def test_an_entry_limit_set_before_a_split_is_in_the_fill_bar_units():
    # decided at the bar-2 close: a buy limit at C - 1 = 99 there, 49.5 on the split bar (low 49.75): no fill
    trades, _ = _run({"bar_core": "off", "core": "python"}, entry_setup="BarNum == 3", entry_limit="C - 1",
                     entry_time=None)
    assert trades == []


RUST_CASES = [
    dict(exit_rule="C > FillPrice * 1.5", exit_time="next_open"),
    dict(exit_rule="HighSinceEntry < 90", exit_time="next_open"),
    dict(exit_rule="position_shares > 15", exit_time="next_open"),
    dict(exit_rule="FillQty > 15", exit_time="next_open"),
    dict(exit_rule="C > FillPrice * 1.5", exit_time="next_close"),
    dict(exit_stop="C - 5", exit_stop_time="intraday"),
    # decided at the bar-2 close: a buy limit at C - 1 = 99 there, 49.5 on the split bar (low 49.75): no fill
    dict(entry_setup="BarNum == 3", entry_limit="C - 1", entry_time=None),
    dict(entry_setup="BarNum == 3", entry_limit="C - 0.5", entry_time=None),
    # LimitExtra 0.4 at the decision bar is 0.2 on the split bar (low 49.25 through 49.5 by 0.25: a fill)
    dict(entry_setup="BarNum == 3", entry_limit="C - 1", limit_extra="0.4", entry_time=None, _low=49.25),
    # a NextOpen market order sized at its order bar's close (100 there, 50 on the split bar): 1,000 shares
    dict(entry_setup="BarNum == 3", qty_type="percent", quantity=0.5),
    dict(entry_setup="BarNum == 3", qty_type="percent", quantity=0.5, entry_time=None),
]
RUST = {"allocator_mode": "realtest", "selector_mode": "realtest"}


@pytest.mark.parametrize("fields", RUST_CASES, ids=lambda f: " ".join(f"{k}={v}" for k, v in f.items()))
def test_rust_converts_split_units_as_python(fields):
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results

    fields = dict(fields)
    low = fields.pop("_low", None)
    frame = _frame()
    if low is not None:
        frame.loc[(frame.index.get_level_values("date")[3], "AAA"), "L"] = low
    _, reference = _run({**RUST, "core": "python"}, frame, **fields)
    _, candidate = _run({**RUST, "core": "rust"}, frame, **fields)
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results([reference], [candidate], kind="case")
    assert report.passed, report.text()
    assert candidate.get("build_warning_details", []) == reference.get("build_warning_details", [])


def test_rust_refuses_a_quantity_reading_its_own_shares_across_a_split():
    # [PY] reads the held Shares in the formula bar's units but does not convert a shares-type output yet: refused
    pytest.importorskip("photon_rust_core")
    s = AdvancedStrategy(name="s", side="long", qty_type="shares", quantity=10,
                         quantity_expr="IIF(Shares > 0, Shares, 10)", max_positions=1, symbols=["AAA"],
                         entry_setup="BarNum == 1 or BarNum == 3", exit_rule="0", allow_pyramid=True, max_pyramid=2)
    result = run_backtest([s], _frame(), 100_000.0, {"corporate_action_policy": "separate_actions",
                                                    "liquidate_on_end": True, **RUST, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "python" and "across a split" in port["core_fallback"]["reason"]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_quantity_reads_its_own_position_in_the_formula_bar_units(bar_core):
    # a pyramid add decided at the bar-2 close (before the 2:1 split) sized at the held Shares: 10 there (20 after the
    # split), so the position ends at 20 + 10 = 30; the post-split 20 read against the bar-2 decision made it 40
    s = AdvancedStrategy(name="s", side="long", qty_type="shares", quantity=10,
                         quantity_expr="IIF(Shares > 0, Shares, 10)", max_positions=1, symbols=["AAA"],
                         entry_setup="BarNum == 1 or BarNum == 3", exit_rule="0", allow_pyramid=True, max_pyramid=2)
    result = run_backtest([s], _frame(), 100_000.0, {"corporate_action_policy": "separate_actions",
                                                    "liquidate_on_end": True, "bar_core": bar_core, "core": "python"})
    port = result[-1] if isinstance(result, list) else result
    assert [(t["entry_date"], t["exit_date"], t["shares"]) for t in port["trades"]] == [(1, 6, 30.0)]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_an_entry_limit_extra_set_before_a_split_is_in_the_fill_bar_units(bar_core):
    # decided at the bar-2 close: a buy limit at C - 1 = 99 needing 0.4 more (49.5 and 0.2 on the split bar). The
    # split bar's low of 49.25 trades through 49.5 by 0.25: it fills (with the unconverted 0.4 it did not)
    frame = _frame()
    frame.loc[(frame.index.get_level_values("date")[3], "AAA"), "L"] = 49.25
    trades, _ = _run({"bar_core": bar_core, "core": "python"}, frame, entry_setup="BarNum == 3",
                     entry_limit="C - 1", limit_extra="0.4", entry_time=None)
    assert [entry for entry, _, _ in trades] == [3]
