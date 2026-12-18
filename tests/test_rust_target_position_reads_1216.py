"""A named sleeve's filled positions size a hedge at each decision close."""
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")

HEDGE = "-Extern(@Long, PositionSum(Shares * FillPrice * BETA))"


def _panel(partial=False):
    dates = pd.bdate_range("2024-01-02", periods=10)
    frames = []
    for symbol, opening, close, beta in (
        ("AAA", 10, [10, 11, 10, 10, 10, 9, 10, 10, 10, 10], [0, 0, 1, 2, 2, 3, 3, 3, 3, 3]),
        ("BBB", 20, [20, 20, 20, 21, 20, 20, 19, 20, 20, 20], [0, 0, 0, 0, 1.5, 2, 2, 2, 2, 2]),
        ("SPY", 10, [10] * 10, [9] * 10),
    ):
        volume = [100_000] * 10
        if partial and symbol == "AAA":
            volume[1] = 500  # 10% of the completed signal bar allows 50 of the 100 shares on row 2.
        index = pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])
        frames.append(pd.DataFrame({"O": opening, "H": [max(opening, c) for c in close],
                                    "L": [min(opening, c) for c in close], "C": close, "V": volume, "BETA": beta},
                                   index=index))
    return pd.concat(frames).sort_index()


def _run(core, *, partial=False, expr=HEDGE, timing="next_open", side="long", **options):
    source = AdvancedStrategy(name="Long", side=side, symbols=["AAA", "BBB"], entry_setup="C > O",
                              exit_rule="C < O", max_positions=2, qty_type="shares", quantity=100,
                              entry_time="next_open", exit_time="next_open")
    hedge = AdvancedStrategy(name="Hedge", side="short", symbols=["SPY"], entry_setup="", exit_rule="",
                             position_mode="target", qty_type="money", quantity_expr=expr,
                             entry_time=timing, exit_time=timing)
    options.update(core=core, bar_core="off", liquidate_on_end=False)
    if partial:
        options["max_volume_participation"] = 0.1
    result = run_backtest([source, hedge], _panel(partial), 100_000, options)
    portfolio = next(row for row in result if row["strategy_name"] == "PORTFOLIO")
    if core == "rust_only":
        assert portfolio["core_path"] == "rust"
    return portfolio["target"]


def _assert_targets(target, dollars, row_shift):
    # Adjustments are sparse. Changing beta gives a new size on both the fill bar and the bar after.
    adjustments = {a["bar_index"] - row_shift: (a["raw_target"], a["target_quantity"])
                   for a in target["adjustments"] if a["symbol"] == "SPY"}
    assert adjustments == {row: (value, value / 10) for row, value in dollars.items()}
    held = 0
    sizes = {}
    for fill in target["fills"]:
        assert fill["symbol"] == "SPY"
        held += fill["signed_quantity"]
        sizes[fill["bar_index"] - row_shift] = held
    assert sizes == {row: value / 10 for row, value in dollars.items()}


@pytest.mark.parametrize("core,timing", [("rust_only", "next_open"), ("rust_only", "next_close"),
                                        ("python", "next_open")])
@pytest.mark.parametrize("partial", [False, True], ids=["full", "partial"])
def test_hedge_reads_filled_positions_at_the_decision_close(core, timing, partial):
    aaa = 50 if partial else 100
    bbb = 100
    expected = {
        2: -aaa * 10 * 1,  # AAA fills at the open of row 2.
        3: -aaa * 10 * 2,
        4: -(aaa * 10 * 2 + bbb * 20 * 1.5),  # BBB fills at the open of row 4.
        5: -(aaa * 10 * 3 + bbb * 20 * 2),
        6: -bbb * 20 * 2,  # AAA exits at the open of row 6.
        7: 0,  # BBB exits at the open of row 7.
    }
    if core == "python":
        # The Python callback reads the active slots after the execution row's open exits.
        # It drops AAA on decision row 5 and BBB on row 6, one row early in both cases.
        expected[5] = -bbb * 20 * 2
        expected[6] = 0
        del expected[7]
        if expected[5] == expected[4]:
            del expected[5]  # No adjustment when the target stays at -4000.
    _assert_targets(_run(core, partial=partial, timing=timing), expected, row_shift=1)


@pytest.mark.parametrize("core", ["rust_only", "python"])
def test_this_close_reads_each_position_symbols_close_and_unsigned_shares(core):
    # Shares represents the held quantity for shorts too. The exit signals change C on rows 5 and 6.
    expected = {2: -100 * 10, 3: -100 * 10 * 2, 4: -(100 * 10 * 2 + 100 * 20 * 1.5),
                5: -(100 * 9 * 3 + 100 * 20 * 2), 6: -100 * 19 * 2, 7: 0}
    target = _run(core, expr="-Extern(@Long, PositionSum(Shares * C * BETA))", timing="this_close", side="short")
    _assert_targets(target, expected, row_shift=0)


@pytest.mark.parametrize(
    "expr, label",
    [("-Extern(@combined, PositionSum(Shares * FillPrice))", r"@combined, PositionSum"),
     ("-Extern(@Long, PositionSum(Shares, Symbol))", "requires one item expression"),
     ("-Extern(@Long, PositionSum(BarsHeld))", "position:bars_held")],
)
def test_rust_refuses_other_position_sum_reads_by_name(expr, label):
    with pytest.raises(RustFallbackRefused, match=label):
        _run("rust_only", expr=expr)


def test_rust_refuses_a_stats_group_position_sum_by_name():
    with pytest.raises(RustFallbackRefused, match=r"@stocks, PositionSum.*requires a named strategy"):
        _run("rust_only", expr="-Extern(@Stocks, PositionSum(Shares))",
             selector_mode="realtest", stats_groups={"Stocks": {"strategies": ["Long"]}})
