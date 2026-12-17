"""Wave S: every resting intrabar ExitStop/ExitLimit level and ExitQty of bar t is set from the account as it
stands when its order exists: a held position's (and one filled in the open phase) after the open phase and
before any of the bar's intrabar entry, spill or target close fill; an exit attached to an intrabar entry right
after that entry fills. Each control changes only a later event of the bar (whether an order fills there)
and checks that the original decision stays the same. A separate case checks that Rust rejects Cash."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation

D = 4


def _bars():
    o, h, low, c = (np.full((D, 2), 100.0) for _ in range(4))
    h += 1.0
    low -= 0.5
    return o, h, low, c


def _run(strategies, mats, *, bar_core, upto=2, initial_capital=10_000.0, options=None, **opts):
    base = {"V": np.full((D, 2), 1e6), "is_in_universe": np.ones((D, 2), dtype=bool),
            "false_mat": np.zeros((D, 2), dtype=bool)}
    portfolio = compile_portfolio(strategies, {**base, **mats},
                                  options={"use_prev_bar_for_entries": False, **(options or {})},
                                  initial_capital=initial_capital, symbols=["AAA", "BBB"])
    state = run_simulation(portfolio, selector_mode="sequential",
                           options={"bar_core": bar_core, "fee_bps": 0.0, "slippage_bps": 0.0, **opts})
    rows = [(si, t["symbol_idx"], t["entry_date"], t["exit_date"], t["exit_kind"], t["exit_price"],
             abs(float(t["shares"]))) for si, rows in enumerate(state.trades) for t in rows
            if t["exit_date"] <= upto]
    return rows, state.core_path


def _held_a(exit_stop, **kw):
    # A holds 10 AAA from bar 0
    entry = np.zeros((D, 2), dtype=bool)
    entry[0, 0] = True
    return AdvancedStrategy(name="a", side="long", entry_setup="entry_a", setup_score="1", exit_rule="false_mat",
                            exit_stop=exit_stop, max_positions=2, qty_type="shares", quantity=10.0,
                            symbols=["AAA"], **kw), entry


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_finding1_pending_orders_are_the_opening_ones(bar_core):
    # One strategy: its buy limit at 99 on BBB rests from bar 1 (B's low 99.5 misses it); on bar 2 it fills only
    # when B's low reaches it, and AAA is bought at the open. AAA's attached stop reads PendingCount: 1 after the
    # open phase either way, so it stays 50. (The finding's literal Extern(@b, PendingCount) is refused in an
    # exit level by the field contract; this is the pending book it reached.)
    entry_a = np.zeros((D, 2), dtype=bool)
    entry_a[2, 0] = True
    entry_b = np.zeros((D, 2), dtype=bool)
    entry_b[1, 1] = True
    s = AdvancedStrategy(name="a", side="long", entry_setup="entry_a or entry_b", setup_score="1",
                         entry_limit="if(entry_b, 99.0, 0)", exit_rule="false_mat",
                         exit_stop="if(PendingCount == 0, 101, 50)", max_positions=2, qty_type="shares",
                         quantity=10.0)
    out = {}
    for name, low_b in (("calm", 99.5), ("fill", 98.0)):
        o, h, low, c = _bars()
        low[1, 1] = 99.5
        low[2, 1] = low_b
        out[name] = _run([s], {"O": o, "H": h, "L": low, "C": c, "entry_a": entry_a, "entry_b": entry_b},
                         bar_core=bar_core, entry_order_days=5)
    assert [r for r in out["calm"][0] if r[1] == 0] == []
    assert [r for r in out["fill"][0] if r[1] == 0] == []
    assert out["fill"][1] == out["calm"][1] == ("core" if bar_core == "auto" else None)


def _target_b(qty, timing):
    return AdvancedStrategy(name="b", position_mode="target", side="long", entry_setup="", exit_rule="",
                            quantity_expr=qty, qty_type="shares", entry_time=timing, exit_time=timing,
                            symbols=["BBB"])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_finding2_equal_size_target_reversal_is_not_seen(bar_core):
    # A and target B each hold 10 at 100 (cash 8,000); on bar 2 B's NextClose target reverses +10 to -10 at
    # 100. A's bar-2 stop reads AccountEquity: 10,000 at the open, so it stays 50
    a, entry_a = _held_a("if(AccountEquity < 9000, 101, 50)")
    out = {}
    for name, flip in (("calm", False), ("fill", True)):
        o, h, low, c = _bars()
        tgt = np.full((D, 2), 10.0)
        if flip:
            tgt[1:, 1] = -10.0
        out[name] = _run([a, _target_b("tgt_b", "next_close")],
                         {"O": o, "H": h, "L": low, "C": c, "entry_a": entry_a, "tgt_b": tgt},
                         bar_core=bar_core, liquidate_on_end=False)
    assert out["calm"][0] == []
    assert out["fill"][0] == out["calm"][0]
    assert out["fill"][1] == out["calm"][1] == ("core" if bar_core == "auto" else None)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_finding4_spill_addition_to_a_held_position_is_not_seen(bar_core):
    # bar 1: A's 20-share buy limit at 99 fills 10 (10% of bar 0's volume of 100); the other 10 rest at 99.
    # On bar 2 the remainder fills only when the low reaches 99. A's bar-2 stop reads position_shares: 10 at
    # the open, so it stays 50
    entry = np.zeros((D, 2), dtype=bool)
    entry[1, 0] = True
    a = AdvancedStrategy(name="a", side="long", entry_setup="entry_a", setup_score="1", entry_limit="99.0",
                         exit_rule="false_mat", exit_stop="if(position_shares > 15, 101, 50)", max_positions=2,
                         qty_type="shares", quantity=20.0, symbols=["AAA"])
    out = {}
    for name, low_a in (("calm", 99.5), ("fill", 98.0)):
        o, h, low, c = _bars()
        low[1, 0] = 98.5
        low[2, 0] = low_a
        volume = np.full((D, 2), 1e6)
        volume[0, :] = 100.0
        out[name] = _run([a], {"O": o, "H": h, "L": low, "C": c, "V": volume, "entry_a": entry},
                         bar_core=bar_core, max_volume_participation=0.1, volume_overflow="spill",
                         entry_order_days=5)
    assert out["calm"][0] == []
    assert out["fill"][0] == out["calm"][0]
    assert out["fill"][1] == out["calm"][1] == ("core" if bar_core == "auto" else None)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_finding5_attached_stop_of_an_open_entry_does_not_see_a_later_intrabar_entry(bar_core):
    # bar 2: A buys 10 AAA at the open of 100 (cash 9,000); B's buy limit at 90 fills only when B's low reaches
    # it (cash 8,100). A's attached stop reads Cash: 9,000 after the open phase, so it stays 50
    entry_a = np.zeros((D, 2), dtype=bool)
    entry_a[2, 0] = True
    entry_b = np.zeros((D, 2), dtype=bool)
    entry_b[2, 1] = True
    a = AdvancedStrategy(name="a", side="long", entry_setup="entry_a", setup_score="1", exit_rule="false_mat",
                         exit_stop="if(Cash < 8500, 101, 50)", max_positions=2, qty_type="shares", quantity=10.0,
                         symbols=["AAA"])
    b = AdvancedStrategy(name="b", side="long", entry_setup="entry_b", setup_score="1", entry_limit="90.0",
                         exit_rule="false_mat", max_positions=2, qty_type="shares", quantity=10.0, symbols=["BBB"])
    out = {}
    for name, low_b in (("calm", 95.0), ("fill", 89.0)):
        o, h, low, c = _bars()
        low[2, 1] = low_b
        out[name] = _run([a, b], {"O": o, "H": h, "L": low, "C": c, "entry_a": entry_a, "entry_b": entry_b},
                         bar_core=bar_core)
    assert out["calm"][0] == []
    assert out["fill"][0] == out["calm"][0]
    assert out["fill"][1] == out["calm"][1] == ("core" if bar_core == "auto" else None)


BAR_DATA_TRADES = [(2, 99.427092, 3, "stop", 98.994211), (4, 99.032565, 5, "stop", 98.571863),
                   (6, 99.030201, 6, "limit", 99.426321), (7, 99.135615, 8, "limit", 99.532157)]


def _bar_data_run(low_b, bar_core):
    # Crypto-book-style levels read only bar data and the position's own fill: a limit entry, a stop at
    # FillPrice - 0.3 x a 3-bar average range and a limit at FillPrice x 1.004. B's limit entry on the same bars fills only
    # with the lower B lows; A's trades must be the same either way, on the loop and the core
    d = 10
    rng = np.random.default_rng(7)
    close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, (d, 2)), axis=0)
    o = np.vstack([close[:1], close[:-1]])
    h = np.maximum(o, close) + 0.6
    low = np.minimum(o, close) - 0.6
    low[5:, 1] -= low_b
    true_range = h - low
    atr3 = np.full((d, 2), np.nan)
    for row in range(2, d):
        atr3[row] = true_range[row - 2:row + 1].mean(axis=0)
    setup = np.zeros((d, 2), dtype=bool)
    setup[2:, 0] = True
    setup_b = np.zeros((d, 2), dtype=bool)
    setup_b[2:, 1] = True
    a = AdvancedStrategy(name="a", side="long", entry_setup="entry_a", setup_score="1", entry_limit="C[1] - 0.3",
                         exit_rule="false_mat", exit_stop="FillPrice - 0.3 * rng3", exit_limit="FillPrice * 1.004",
                         max_positions=2, qty_type="shares", quantity=10.0, symbols=["AAA"])
    b = AdvancedStrategy(name="b", side="long", entry_setup="entry_b", setup_score="1", entry_limit="C[1] - 2",
                         exit_rule="BarsHeld >= 1", max_positions=2, qty_type="shares", quantity=10.0,
                         symbols=["BBB"])
    mats = {"O": o, "H": h, "L": low, "C": close, "V": np.full((d, 2), 1e6),
            "is_in_universe": np.ones((d, 2), dtype=bool), "rng3": atr3, "entry_a": setup, "entry_b": setup_b,
            "false_mat": np.zeros((d, 2), dtype=bool)}
    portfolio = compile_portfolio([a, b], mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=10_000.0, symbols=["AAA", "BBB"])
    state = run_simulation(portfolio, selector_mode="sequential",
                           options={"bar_core": bar_core, "fee_bps": 0.0, "slippage_bps": 0.0})
    assert state.core_path == ("core" if bar_core == "auto" else None)
    rows = [(t["entry_date"], round(t["entry_price"], 6), t["exit_date"], t["exit_kind"], round(t["exit_price"], 6))
            for t in state.trades[0]]
    return rows, len(state.trades[1])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_bar_data_levels_are_unchanged(bar_core):
    calm, calm_b = _bar_data_run(0.0, bar_core)
    fill, fill_b = _bar_data_run(3.0, bar_core)
    assert fill_b > calm_b  # the control: B fills more with the lower lows
    assert fill == calm == BAR_DATA_TRADES  # the trades of main 80c43d647 (before Wave S)


def test_finding10_rust_refuses_an_extern_cash_read_in_an_exit_level():
    # Extern(@b, Cash) in an exit level: the Python field contract refuses it, so the Rust core must not run it
    # (it read B's cash after B's later entry on separate accounts); the run goes to Python, which refuses it
    import pandas as pd
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range("2024-09-03", periods=8)
    frame = pd.concat([pd.DataFrame(dict(O=100., H=100.5, L=99.5, C=100., V=1000.),
                                    index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
                       for symbol in ("A", "B")]).sort_index()
    strategies = [
        AdvancedStrategy(name="a", side="long", symbols=["A"], entry_setup="BarNum == 1", exit_rule="BarsHeld >= 9",
                         exit_stop="if(Extern(@b, Cash) < 4500, 101, 50)", qty_type="shares", quantity=10.),
        AdvancedStrategy(name="b", side="long", symbols=["B"], entry_setup="BarNum == 3", exit_rule="BarsHeld >= 9",
                         qty_type="shares", quantity=10.)]
    options = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
                   shared_cash=False, core="rust")
    with pytest.raises(ValueError, match="Extern"):
        run_backtest(strategies, frame, 10_000., options)


# P7-W: the same rule on the Rust core, strictly against Python (findings 1, 2 and 4 read PendingCount in an exit
# level, a target-mode strategy and volume spill, which the Rust core does not run; they fall back to Python)
def _rust_frame(columns):
    import pandas as pd

    dates = pd.bdate_range("2024-09-03", periods=len(next(iter(columns.values()))))
    return pd.concat([pd.DataFrame({name: values[:, k] for name, values in columns.items()},
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
                      for k, symbol in enumerate(("AAA", "BBB"))]).sort_index()


RUST = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True)


@pytest.mark.parametrize("low_b", [95.0, 89.0])
def test_rust_finding5_attached_stop_of_an_open_entry_does_not_see_a_later_intrabar_entry(low_b):
    from tests.test_r1_resting_stop_entry_lookahead import rust_strict

    o, h, low, c = _bars()
    low[2, 1] = low_b
    frame = _rust_frame({"O": o, "H": h, "L": low, "C": c, "V": np.full((D, 2), 1e6)})
    build = lambda: [
        AdvancedStrategy(name="a", side="long", symbols=["AAA"], entry_setup="BarNum == 2", exit_rule="BarsHeld >= 9",
                         exit_stop="if(Cash < 8500, 101, 50)", qty_type="shares", quantity=10.),
        AdvancedStrategy(name="b", side="long", symbols=["BBB"], entry_setup="BarNum == 2", entry_limit="90.0",
                         exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10.)]
    reference = rust_strict(build, frame, RUST)
    # A's attached stop stays at 50 on its entry bar 2 (Cash 9,000 after the open phase)
    assert [t["exit_date"] for t in reference["trades"] if t["strategy"] == "a"] == [3]
    assert len([t for t in reference["trades"] if t["strategy"] == "b"]) == (low_b < 90)  # the control


def test_rust_bar_data_levels_are_unchanged():
    # _bar_data_run on the Rust core: A's FillPrice/range levels do not depend on whether B's limit fills
    from tests.test_r1_resting_stop_entry_lookahead import rust_strict

    out = {}
    for low_b in (0.0, 3.0):
        d = 10
        rng = np.random.default_rng(7)
        close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, (d, 2)), axis=0)
        o = np.vstack([close[:1], close[:-1]])
        h = np.maximum(o, close) + 0.6
        low = np.minimum(o, close) - 0.6
        low[5:, 1] -= low_b
        true_range = h - low
        atr3 = np.full((d, 2), np.nan)
        for row in range(2, d):
            atr3[row] = true_range[row - 2:row + 1].mean(axis=0)
        frame = _rust_frame({"O": o, "H": h, "L": low, "C": close, "V": np.full((d, 2), 1e6), "rng3": atr3})
        build = lambda: [
            AdvancedStrategy(name="a", side="long", symbols=["AAA"], entry_setup="BarNum >= 2", entry_limit="C - 0.3",
                             exit_rule="BarsHeld >= 99", exit_stop="FillPrice - 0.3 * rng3",
                             exit_limit="FillPrice * 1.004", qty_type="shares", quantity=10.),
            AdvancedStrategy(name="b", side="long", symbols=["BBB"], entry_setup="BarNum >= 2", entry_limit="C - 2",
                             exit_rule="BarsHeld >= 1", qty_type="shares", quantity=10.)]
        reference = rust_strict(build, frame, RUST)
        out[low_b] = ([(t["entry_date"], t["exit_date"], t["exit_kind"], round(t["exit_price"], 6))
                       for t in reference["trades"] if t["strategy"] == "a"],
                      len([t for t in reference["trades"] if t["strategy"] == "b"]))
    assert out[3.0][1] > out[0.0][1]  # the control: B fills more with the lower lows
    assert out[3.0][0] == out[0.0][0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_8a_finding4_attached_stop_of_an_intrabar_entry_does_not_see_an_earlier_processed_intrabar_entry(bar_core):
    # bar 2: B (created first) buys 10 BBB at limit 90, then A buys 10 AAA at limit 99, in creation order. Nothing says
    # B's 90 traded before A's 99. A's attached stop reads Cash: 9,010 after its own fill on the opening account
    # (10,000), so it stays 50; the live account after B's fill (8,110) moved it to 101 and A stopped out at 99.
    entry_a = np.zeros((D, 2), dtype=bool)
    entry_a[2, 0] = True
    entry_b = np.zeros((D, 2), dtype=bool)
    entry_b[2, 1] = True
    b = AdvancedStrategy(name="b", side="long", entry_setup="entry_b", setup_score="1", entry_limit="90.0",
                         exit_rule="false_mat", max_positions=2, qty_type="shares", quantity=10.0, symbols=["BBB"])
    a = AdvancedStrategy(name="a", side="long", entry_setup="entry_a", setup_score="1", entry_limit="99.0",
                         exit_rule="false_mat", exit_stop="if(Cash < 8500, 101, 50)", max_positions=2,
                         qty_type="shares", quantity=10.0, symbols=["AAA"])
    out = {}
    for name, low_b in (("calm", 95.0), ("fill", 89.0)):
        o, h, low, c = _bars()
        low[2, 0] = 98.0
        low[2, 1] = low_b
        out[name] = _run([b, a], {"O": o, "H": h, "L": low, "C": c, "entry_a": entry_a, "entry_b": entry_b},
                         bar_core=bar_core)
    assert out["calm"][0] == []
    assert out["fill"][0] == out["calm"][0]
    assert out["fill"][1] == out["calm"][1] == ("core" if bar_core == "auto" else None)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_8b_attached_stop_counts_itself_but_not_an_earlier_processed_intrabar_entry(bar_core):
    # One strategy, bar 2: its BBB buy limit at 99 is processed after its AAA buy limit at 90 (symbol order). BBB's
    # attached stop reads PosCount: 1 on the opening account with its own fill (it counts itself), so it stays 50;
    # with AAA's fill seen (2) it moved to 101 and BBB stopped out at 99.
    entry = np.zeros((D, 2), dtype=bool)
    entry[2] = True
    lim = np.full((D, 2), 99.0)
    lim[:, 0] = 90.0
    a = AdvancedStrategy(name="a", side="long", entry_setup="entry_a", setup_score="1", entry_limit="lim",
                         exit_rule="false_mat", exit_stop="if(PosCount > 1, 101, 50)", max_positions=2,
                         qty_type="shares", quantity=10.0, symbols=["AAA", "BBB"])
    out = {}
    for name, low_a in (("calm", 95.0), ("fill", 89.0)):
        o, h, low, c = _bars()
        low[2, 0] = low_a
        low[2, 1] = 98.0
        out[name] = _run([a], {"O": o, "H": h, "L": low, "C": c, "entry_a": entry, "lim": lim}, bar_core=bar_core)
    assert out["calm"][0] == []
    assert out["fill"][0] == out["calm"][0]
    assert out["fill"][1] == ("core" if bar_core == "auto" else None)


def _counted_run(exit_stop, bar_core="off"):
    counters = {}
    entry = np.zeros((D, 2), dtype=bool)
    entry[2, 0] = True
    a = AdvancedStrategy(name="a", side="long", entry_setup="entry_a", setup_score="1", entry_limit="99.0",
                         exit_rule="false_mat", exit_stop=exit_stop, max_positions=2, qty_type="shares",
                         quantity=10.0, symbols=["AAA"])
    o, h, low, c = _bars()
    low[2, 0] = 98.0
    # the counters are a diagnostic sink, which the compiled core does not take: count on the loop only
    rows, core_path = _run([a], {"O": o, "H": h, "L": low, "C": c, "entry_a": entry}, bar_core=bar_core,
                           **({"_runtime_path_counters": counters} if bar_core == "off" else {}))
    return counters.get("ib_opening_account_copy", 0), core_path


def test_8b_a_price_only_attached_level_makes_no_account_copy():
    # FillPrice and bar data only: no opening copy, and the compiled core keeps the strategy
    assert _counted_run("FillPrice - 5") == (0, None)
    assert _counted_run("FillPrice - 5", "auto") == (0, "core")
    assert _counted_run("if(Cash < 8500, 101, 50)")[0] > 0


@pytest.mark.parametrize("low_b", [95.0, 89.0])
def test_rust_8b_finding4_attached_exit_of_an_intrabar_entry_reads_the_opening_account(low_b):
    # 8b B on the Rust core: bar 2, B's older limit (90) may fill before A's (99) in creation order; A's attached stop
    # reads the opening account with only its own fill (Cash 9,010 either way: opening + A's change, not B's), so it
    # stays 50
    from tests.test_r1_resting_stop_entry_lookahead import rust_strict

    o, h, low, c = _bars()
    low[2, 0] = 98.0
    low[2, 1] = low_b
    frame = _rust_frame({"O": o, "H": h, "L": low, "C": c, "V": np.full((D, 2), 1e6)})
    build = lambda: [
        AdvancedStrategy(name="b", side="long", symbols=["BBB"], entry_setup="BarNum == 2",
                         entry_limit="90.0", exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10.),
        AdvancedStrategy(name="a", side="long", symbols=["AAA"], entry_setup="BarNum == 2", entry_limit="99.0",
                         exit_rule="BarsHeld >= 9", exit_stop="if(Cash < 8500, 101, 50)", qty_type="shares",
                         quantity=10.)]
    reference = rust_strict(build, frame, RUST)
    assert [t["exit_date"] > 2 for t in reference["trades"] if t["strategy"] == "a"] == [True]
    assert len([t for t in reference["trades"] if t["strategy"] == "b"]) == (low_b < 90)  # the control
