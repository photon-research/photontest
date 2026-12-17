import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def make_df():
    dates = pd.date_range("2021-07-01", periods=8, freq="D")
    symbols = ["AAA"]
    rows = []
    for s in symbols:
        base = 10
        for i, d in enumerate(dates):
            c = base + 0.5 * i
            rows.append((d, s, c - 0.2, c + 0.4, c - 0.4, c, 1000 + i))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()


def intervals(trades):
    return [(t['entry_date'], t['exit_date'], t['symbol']) for t in trades]


def overlaps(a, b):
    return a[2] == b[2] and not (a[1] < b[0] or b[1] < a[0])


def test_extern_blocks_when_other_holds():
    df = make_df()
    # s1 enters on up days
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="C > C[1]", exit_rule="C < C[1]", max_positions=1, qty_type="percent", quantity=0.5)
    # s2 only when s1 has no shares
    s2 = AdvancedStrategy(name="s2", side="long", entry_setup="Extern(@s1, Shares = 0) & (C > C[1])", exit_rule="C < C[1]", max_positions=1, qty_type="percent", quantity=0.5)

    results = run_backtest_advanced_fast([s1, s2], df, initial_capital=10000.0, options={"use_arrays_multi": True})
    t1 = intervals(results[0]['trades'])
    t2 = intervals(results[1]['trades'])
    # No overlapping intervals on the same symbol if Extern gating is respected
    for a in t1:
        for b in t2:
            assert not overlaps(a, b)


def test_direct_extern_shares_matches_general_scope_evaluation() -> None:
    df = make_df()
    leader = AdvancedStrategy(
        name="leader", side="long", entry_setup="C > 0",
        exit_rule="BarsHeld >= 2", max_positions=1,
        qty_type="percent", quantity=0.1,
    )

    def run(skip_expression: str):
        follower = AdvancedStrategy(
            name="follower", side="long", entry_setup="C > 0",
            entry_skip=skip_expression, exit_rule="BarsHeld >= 2",
            max_positions=1, qty_type="percent", quantity=0.1,
        )
        return run_backtest_advanced_fast(
            [leader, follower], df, initial_capital=10000.0,
            options={"use_arrays_multi": True},
        )

    direct = run("Extern(@leader, Shares) > 0")
    general = run("Extern(@leader, Shares + 0) > 0")
    assert [row["trades"] for row in direct] == [row["trades"] for row in general]
