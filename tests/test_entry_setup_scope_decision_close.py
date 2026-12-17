"""8b A: a NextOpen EntrySetup is decided at the prior close, so a scope's account read through Extern (Cash, Equity,
S.M2M, PosCount, PendingCount, NetExp and its parts) is that close's book, never the account after the same open's
exits. The field contract refuses the bare names in EntrySetup; inside Extern(@scope, ...) they ran on the live
account. A (10 AAA bought at 100: cash 9,000 of 10,000) leaves at the next open; B decides at the same close.
Python loop and compiled core (which hands a book-reading EntrySetup to the loop); Rust refuses these reads."""
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _frame(stop_exit):
    dates = pd.date_range("2025-01-06", periods=6, freq="B")
    aaa = [100.0, 100.0, 85.0, 80.0, 80.0, 80.0] if stop_exit else [100.0, 100.0, 100.0, 150.0, 150.0, 150.0]
    rows = []
    for k, d in enumerate(dates):
        rows.append(dict(date=d, symbol="AAA", O=aaa[k], H=aaa[k] + 1, L=aaa[k] - 1, C=aaa[k], V=1e6))
        rows.append(dict(date=d, symbol="BBB", O=50.0, H=51.0, L=49.0, C=50.0, V=1e6))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _run(setup, options, *, stop_exit=False):
    # A sells at the bar-3 open: a market exit decided at the bar-2 close, at 150; or a NextOpen stop at 90 that the
    # bar-2 close of 85 qualifies, at 80 (it stays in that close's book: only a market exit leaves it)
    a = AdvancedStrategy(name="A", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["AAA"],
                         entry_setup="BarNum == 1", exit_rule="0" if stop_exit else "BarNum == 3",
                         **({"exit_stop": "90", "exit_stop_time": "next_open"} if stop_exit else {}))
    b = AdvancedStrategy(name="B", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["BBB"],
                         entry_setup=f"BarNum == 3 and {setup}", exit_rule="0")
    result = run_backtest([a, b], _frame(stop_exit), 10_000.0,
                          {"liquidate_on_end": True, "selector_mode": "realtest", "allocator_mode": "realtest",
                           **options})
    return {row["strategy_name"]: row for row in result}, result


CASES = [
    # (EntrySetup term, the stop exit, B buys): at the decision close the account's cash is 9,000, A's equity (half
    # of the account) 5,000 and its cash 4,000; A still holds
    ("Extern(@Combined, Cash) > 9500", False, False),   # live: 10,500 after the sale at 150
    ("Extern(@Combined, Cash) > 8500", False, True),
    ("Extern(@A, S.Equity) > 5200", False, False),      # live: 5,500
    ("Extern(@A, Cash) > 4500", False, False),          # live: 5,500
    ("Extern(@Combined, PosCount) == 0", True, False),  # live: 0 after the stop at the open
    ("Extern(@Combined, NetExp) == 0", True, False),
]


@pytest.mark.parametrize("setup,stop_exit,buys", CASES)
@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_next_open_entry_setup_reads_the_scope_account_at_the_decision_close(setup, stop_exit, buys, bar_core):
    rows, _ = _run(setup, {"bar_core": bar_core}, stop_exit=stop_exit)
    assert len(rows["A"]["trades"]) == 1 and rows["A"]["trades"][0]["exit_price"] == (80.0 if stop_exit else 150.0)
    assert len(rows["B"]["trades"]) == (1 if buys else 0)


@pytest.mark.parametrize("setup,stop_exit,buys", CASES)
def test_rust_refuses_a_scope_account_read_in_entry_setup(setup, stop_exit, buys):
    # every case runs on Python with its values; B's read alone refuses (the stop-exit cases also refuse A's NextOpen
    # stop, so B's read is checked beside a market exit as well)
    pytest.importorskip("photon_rust_core")
    rows, result = _run(setup, {"core": "rust"}, stop_exit=stop_exit)
    assert all(row["core_path"] == "python" for row in result)
    assert len(rows["B"]["trades"]) == (1 if buys else 0)
    _, alone = _run(setup, {"core": "rust"})
    assert all(row["core_path"] == "python" for row in alone)
    assert alone[-1]["core_fallback"]["reason"].startswith("B: entry_setup read")


# SetupScore (8b, the same bug): B ranks BBB (50) and CCC (60) by IIF(Extern(@Combined, Cash) > 9500, C, -C) and buys
# one. At the decision close the cash is 9,000, so the lower close ranks first: BBB. After A's sale at the next open
# of 150 the cash read 10,500 and B bought CCC.
def _score_frame():
    frame = _frame(False).reset_index()
    ccc = frame[frame.symbol == "BBB"].copy()
    ccc["symbol"] = "CCC"
    for col in ("O", "H", "L", "C"):
        ccc[col] = ccc[col] + 10.0
    return pd.concat([frame, ccc]).set_index(["date", "symbol"]).sort_index()


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_next_open_setup_score_reads_the_scope_account_at_the_decision_close(bar_core):
    a = AdvancedStrategy(name="A", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["AAA"],
                         entry_setup="BarNum == 1", exit_rule="BarNum == 3")
    b = AdvancedStrategy(name="B", side="long", qty_type="shares", quantity=10, max_positions=1,
                         symbols=["BBB", "CCC"], entry_setup="BarNum == 3",
                         setup_score="IIF(Extern(@Combined, Cash) > 9500, C, -C)", exit_rule="0")
    result = run_backtest([a, b], _score_frame(), 10_000.0,
                          {"liquidate_on_end": True, "selector_mode": "realtest", "allocator_mode": "realtest",
                           "bar_core": bar_core})
    rows = {row["strategy_name"]: row for row in result}
    assert [t["symbol"] for t in rows["B"]["trades"]] == ["BBB"]


def test_rust_refuses_a_scope_account_read_in_setup_score():
    pytest.importorskip("photon_rust_core")
    a = AdvancedStrategy(name="A", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["AAA"],
                         entry_setup="BarNum == 1", exit_rule="BarNum == 3")
    b = AdvancedStrategy(name="B", side="long", qty_type="shares", quantity=10, max_positions=1,
                         symbols=["BBB", "CCC"], entry_setup="BarNum == 3",
                         setup_score="IIF(Extern(@Combined, Cash) > 9500, C, -C)", exit_rule="0")
    result = run_backtest([a, b], _score_frame(), 10_000.0,
                          {"liquidate_on_end": True, "selector_mode": "realtest", "allocator_mode": "realtest",
                           "core": "rust"})
    assert all(row["core_path"] == "python" for row in result)
    assert "B: runtime SetupScore" in result[-1]["core_fallback"]["reason"]
    assert [t["symbol"] for t in {row["strategy_name"]: row for row in result}["B"]["trades"]] == ["BBB"]
