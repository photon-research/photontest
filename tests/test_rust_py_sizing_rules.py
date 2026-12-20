"""Four Python sizing rules on the Rust core (loop and kernel fixes, Codex review findings 2, 5 and 6).

1. The running exposure a fill adds (the buying power the next fill reads) takes the price the fill paid, also under
   QtyPrice: OrderPrice; the caps still read the order price.
2. A leveraged commission fill leaves room for its commission: the fee clip's budget is the buying power left.
3. A route slippage formula that takes a positive price to zero or below refuses the fill (recorded, recoverable).
4. The leveraged buying-power clip floors to the order's QtyRound grid when it cuts, capital sizing included.

Each case runs on the Python engine and on ``core="rust_only"`` with the same expected numbers.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")

BASE = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
            bar_core="off", qty_round_step=1.)
CORES = ["python", "rust_only"]


def _frame(prices: dict[str, list[float]]) -> pd.DataFrame:
    n = len(next(iter(prices.values())))
    dates = pd.bdate_range("2024-01-02", periods=n)
    parts = []
    for symbol, price in prices.items():
        price = np.asarray(price, dtype=float)
        parts.append(pd.DataFrame({"O": price, "H": price + .01, "L": price - .01, "C": price, "V": 1e9},
                                  index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(parts).sort_index()


def _run(core: str, strategy: AdvancedStrategy, frame: pd.DataFrame, capital: float, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest([strategy], frame, capital, {**BASE, **options, "core": core})
    assert core == "python" or result["core_path"] == "rust"
    return result


def _entries(result):
    return sorted((t["symbol"], t["entry_date"], t["shares"]) for t in result["trades"])


def _two_gapped_orders(**fields):
    # Two 10-share market orders decided at the close 100 (bar 0) both open at 150 on bar 1.
    frame = _frame({"A": [100., 150., 150., 150.], "B": [100., 150., 150., 150.]})
    strategy = AdvancedStrategy(**{**dict(name="S", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                                          exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10.,
                                          max_positions=2), **fields})
    return strategy, frame


@pytest.mark.parametrize("core", CORES)
def test_an_order_price_fill_commits_its_fill_price_to_the_buying_power(core):
    """Rule 1. 1,000 at 2x: the first QtyPrice: OrderPrice fill spends 1,500 of the 2,000 of buying power; the second
    buys what is left, 500 at 150: 3. Committed at its order price (1,000), the first left room for 6 (2,400 of longs)."""
    strategy, frame = _two_gapped_orders(qty_price="order_price")
    result = _run(core, strategy, frame, 1_000., enable_leverage=True, max_leverage=2.)
    assert _entries(result) == [("A", 1, 10.), ("B", 1, 3.)]


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("options", [{"enable_leverage": True, "max_leverage": 2.},
                                     {"capital_factor": 2., "allow_negative_free_cash": False}],
                         ids=["leverage", "capital_sizing"])
def test_a_buying_power_clip_floors_to_the_quantity_grid(core, options):
    """Rule 4. The second order's 500 of buying power buys 3.33 at 150: floored to the 1-share grid, 3. Rust refused
    the run (an off-step leveraged clip)."""
    strategy, frame = _two_gapped_orders()
    result = _run(core, strategy, frame, 1_000., **options)
    assert _entries(result) == [("A", 1, 10.), ("B", 1, 3.)]


def _one_order(price, **fields):
    frame = _frame({"A": price})
    strategy = AdvancedStrategy(**{**dict(name="S", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                                          exit_rule="BarsHeld >= 9", qty_type="shares", quantity=1_000.,
                                          max_positions=1), **fields})
    return strategy, frame


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("open_slip, expected", [(None, 48.), ("1", 47.)])
def test_a_leveraged_fill_leaves_room_for_its_commission(core, open_slip, expected):
    """Rule 2. 1,000 at 2x, a 50 commission: at 40 the buying power buys 50, and 48 leave room for the commission
    (1,920 + 50); with OpenSlip 1 at 41 the clip keeps 48 and 47 leave room (1,927 + 50). Rust spent 2,050 and 2,018."""
    strategy, frame = _one_order([40., 40., 40., 40.], **({"open_slip": open_slip} if open_slip else {}))
    result = _run(core, strategy, frame, 1_000., enable_leverage=True, max_leverage=2., fee_model="commission",
                  commission_fixed=50.)
    trade = result["trades"][0]
    assert (trade["entry_date"], trade["shares"]) == (1, expected)
    assert trade["shares"] * trade["entry_price"] + 50. <= 2_000.


@pytest.mark.parametrize("core", CORES)
def test_a_route_slip_entry_priced_below_zero_is_refused(core):
    """Rule 3. OpenSlip -50 prices the 40 open at -10. The long filled 25 there and credited 250 to the cash; the fill is
    refused with a warning and nothing trades."""
    strategy, frame = _one_order([40., 40., 40., 40.], quantity=25., open_slip="-50")
    result = _run(core, strategy, frame, 10_000.)
    assert result["trades"] == []
    assert any(w["handler"] == "nonpositive_fill_price" for w in result["warning_events"])


@pytest.mark.parametrize("core", CORES)
def test_a_route_slip_exit_priced_below_zero_is_refused(core):
    """Rule 3 on exits. OpenSlip 50: the entry fills at the 100 open for 150; the exits at the 40 opens price at -10
    and are refused; the exit fills at the 100 open of bar 4, for 50."""
    strategy, frame = _one_order([100., 100., 40., 40., 100., 100.], quantity=5., open_slip="50",
                                 exit_rule="BarsHeld >= 1")
    result = _run(core, strategy, frame, 10_000.)
    assert [(t["entry_date"], t["entry_price"], t["exit_date"], t["exit_price"]) for t in result["trades"]][:1] == [
        (1, 150., 4, 50.)]
    assert any(w["handler"] == "nonpositive_fill_price" for w in result["warning_events"])


# Second round (a Codex review of the Python side): four more rules.

def _refused(strategy, frame, capital, match, **options):
    with pytest.raises(RustFallbackRefused, match=match):
        _run("rust_only", strategy, frame, capital, **options)


@pytest.mark.parametrize("core", CORES)
def test_same_bar_commissions_come_off_the_leveraged_buying_power(core):
    """1,000 at 2x, two buys of 10 at 100 on one bar, 60 commission each. The first spends 1,060; the 940 left buys 8
    with its own 60 (860). Counting only the first one's principal, the second bought 9 (2,020 in all)."""
    frame = _frame({"A": [100.] * 4, "B": [100.] * 4})
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                                exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10., max_positions=2)
    result = _run(core, strategy, frame, 1_000., enable_leverage=True, max_leverage=2., fee_model="commission",
                  commission_fixed=60.)
    assert _entries(result) == [("A", 1, 10.), ("B", 1, 8.)]


@pytest.mark.parametrize("core", CORES)
def test_a_capital_sized_leveraged_fill_leaves_room_for_its_commission(core):
    """1,000 with capital_factor 1.5 at 2x buys up to 3,000: 30 at 100 and the 50 commission spent 3,050; 29 fit."""
    strategy, frame = _one_order([100.] * 4, quantity=30.)
    result = _run(core, strategy, frame, 1_000., enable_leverage=True, max_leverage=2., capital_factor=1.5,
                  fee_model="commission", commission_fixed=50.)
    trade = result["trades"][0]
    assert (trade["entry_date"], trade["shares"]) == (1, 29.)


def test_a_leveraged_pyramid_add_runs_on_rust_and_capital_sizing_stays_refused():
    """Row 47: the add's leveraged clip runs on Rust as in Python. 1,000 at 2x: after the 10-share entry and its 50
    commission the buying power left (2 x 950 less the 1,000 long book) buys 9; the fee clip keeps 8. The add under
    capital sizing stays refused."""
    strategy, frame = _one_order([100.] * 6, quantity=10., allow_pyramid=True, max_pyramid=1, entry_setup="BarNum <= 2")
    options = dict(enable_leverage=True, max_leverage=2., fee_model="commission", commission_fixed=50.)
    trades = [[(t["entry_date"], t["shares"], t["entry_price"], t["pnl"]) for t in _run(core, strategy, frame, 1_000.,
                                                                                       **options)["trades"]]
              for core in CORES]
    assert trades[0] == trades[1]
    assert trades[0][0][1] == 18.
    _refused(strategy, frame, 1_000., "pyramiding with capital sizing", capital_factor=1.5,
             fee_model="commission", commission_fixed=50.)


@pytest.mark.parametrize("core", CORES)
def test_a_route_slip_estimate_below_zero_refuses_before_sizing(core):
    """A percent-sized FillPrice buy with OpenSlip -50 at a 40 open: the price before sizing is already -10. It sized
    to zero (qty_zero_after_sizing); it is a nonpositive fill price, warned."""
    strategy, frame = _one_order([40.] * 4, qty_type="percent", quantity=.1, qty_price="fill_price", open_slip="-50")
    result = _run(core, strategy, frame, 10_000.)
    assert result["trades"] == []
    assert any(w["handler"] == "nonpositive_fill_price" for w in result["warning_events"])


@pytest.mark.parametrize("core", CORES)
def test_sequential_caps_read_earlier_fills(core):
    """[PY] the sequential selector checks the caps at each fill against the earlier fills' cost (3,000 cash,
    MaxInvested 2,200, two OrderPrice buys of 10 at 100 filling at 150: the first commits 1,500, the second's 1,000
    at its order price breaks the cap). C19 (W4.4): Rust checks them at the fill too (engine.rs
    sequential_fill_label)."""
    strategy, frame = _two_gapped_orders(qty_price="order_price")
    result = _run(core, strategy, frame, 3_000., selector_mode="sequential", allocator_mode="sequential",
                  max_invested=2_200.)
    assert len(result["trades"]) == 1


# Codex review of the branch (2026-11-25): a refused price must not free a slot, inflate the buying power or drop a
# broker-reported exit.

@pytest.mark.parametrize("core", CORES)
def test_a_refused_close_exit_keeps_its_slot(core):
    """MaxPositions 1, Turns, ThisClose entries and exits: A's static ExitRule fires at the 40 close of bar 2, where
    CloseSlip 50 prices it at -10 and refuses it. The same-close release gave A's slot to B's entry, so both were held;
    a refused exit keeps its slot, so B does not enter."""
    frame = _frame({"A": [100., 100., 40., 100., 100.], "B": [100.] * 5})
    dates = frame.index.get_level_values("date").unique()
    frame["go"] = 0.
    frame.loc[(dates[0], "A"), "go"] = 1.
    frame.loc[(dates[2], "B"), "go"] = 1.
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="go > 0", entry_time="this_close",
                                exit_rule="C < 50", exit_time="this_close", qty_type="shares", quantity=1.,
                                max_positions=1, close_slip="50")
    result = _run(core, strategy, frame, 10_000., rt_selection_mode="turns")
    assert [t["symbol"] for t in result["trades"]] == ["A"]


@pytest.mark.parametrize("core", CORES)
def test_a_negative_price_fill_books_its_signed_value(core):
    """1,000 at 2x. S1's Slippage formula shorts 10 A at -100 at the open, a signed value of +1,000 that Python books
    on the long side; B (S2) then buys at the 250 open with 2,000 - 1,000 of buying power: 4. Rust took the -1,000 off
    the short side and bought 8. (A long filled at -100 likewise lands on the short side, not as long buying power.)"""
    frame = _frame({"A": [100.] * 4, "B": [250.] * 4})
    first = AdvancedStrategy(name="S1", side="short", entry_setup="BarNum == 1", entry_time="next_open",
                             exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10., max_positions=1,
                             symbols=("A",), slippage="If(FillPrice < 200, 200, 0)")
    second = AdvancedStrategy(name="S2", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                              exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10., max_positions=1,
                              symbols=("B",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest([first, second], frame, 1_000., {**BASE, "enable_leverage": True, "max_leverage": 2.,
                                                               "core": core})
    rows = result if isinstance(result, list) else [result]
    assert core == "python" or all(row["core_path"] == "rust" for row in rows)
    assert sorted((t["symbol"], t["entry_date"], t["shares"], t["entry_price"]) for t in rows[-1]["trades"]) == [
        ("A", 1, 10., -100.), ("B", 1, 4., 250.)]


@pytest.mark.parametrize("core", CORES)
def test_a_resting_limit_slip_reads_the_order_s_own_level(core):
    """A limit set at 100 on bar 0 rests (EntryOrderDays 5) and fills at the 95 gap open of bar 2, where the EntryLimit
    formula reads 105. LimitSlip/OpenSlip FillPrice / 100 read the order's own level, 100: 96.00 (Python read 105 and
    filled at 96.05; decided 2026-11-25, Codex review finding 3)."""
    dates = pd.bdate_range("2024-01-02", periods=6)
    o = [100., 102., 95., 100., 100., 100.]
    c = [100., 102., 100., 100., 100., 100.]
    h = [max(a, b) + 1 for a, b in zip(o, c)]
    low = [min(a, b) - 1 for a, b in zip(o, c)]
    low[1] = 101.
    frame = pd.DataFrame(dict(O=o, H=h, L=low, C=c, V=1e9),
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 1", entry_time="intraday",
                                entry_limit="If(BarNum == 1, 100, 105)", exit_rule="BarsHeld >= 9", qty_type="shares",
                                quantity=1., max_positions=1, limit_slip="FillPrice / 100",
                                open_slip="FillPrice / 100")
    result = _run(core, strategy, frame, 10_000., liquidate_on_end=True, entry_order_days=5)
    assert [(t["entry_date"], t["entry_price"]) for t in result["trades"]] == [(2, pytest.approx(96.))]


# Third round (61f3e2b90).

@pytest.mark.parametrize("core", CORES)
def test_a_close_exit_without_executable_volume_keeps_its_slot(core):
    """MaxPositions 1, Turns, ThisClose entries and exits, zero-volume fills skipped: A's ExitRule fires at the close of
    bar 2, a bar without volume, so the close holds the exit and A keeps its slot; B's entry there does not take it."""
    frame = _frame({"A": [100., 100., 40., 100., 100.], "B": [100.] * 5})
    dates = frame.index.get_level_values("date").unique()
    frame.loc[(dates[2], "A"), "V"] = 0.
    frame["go"] = 0.
    frame.loc[(dates[0], "A"), "go"] = 1.
    frame.loc[(dates[2], "B"), "go"] = 1.
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="go > 0", entry_time="this_close",
                                exit_rule="C < 50", exit_time="this_close", qty_type="shares", quantity=1.,
                                max_positions=1)
    result = _run(core, strategy, frame, 10_000., rt_selection_mode="turns", rt_skip_zero_volume_fills=True)
    assert [t["symbol"] for t in result["trades"]] == ["A"]


@pytest.mark.parametrize("core", CORES)
def test_a_pyramid_add_priced_below_zero_warns_nonpositive_fill_price(core):
    """A pyramid add at the 40 close of bar 2 that CloseSlip -50 prices at -10 is not added and is reported as a
    nonpositive fill price (the entry at the 100 close of bar 1 fills at 50)."""
    strategy, frame = _one_order([100., 100., 40., 100.], quantity=1., entry_setup="BarNum == 1 or BarNum == 3",
                                 entry_time="this_close", allow_pyramid=True, max_pyramid=1, close_slip="-50")
    result = _run(core, strategy, frame, 10_000.)
    assert [(t["entry_date"], t["shares"]) for t in result["trades"]] == [(0, 1.)]
    assert any(w["handler"] == "nonpositive_fill_price" for w in result["warning_events"])


def test_separate_accounts_under_capital_sizing_stay_refused():
    """[PY] subtracts a separate account's own same-bar entry commissions from its capital budget; Rust refuses
    capital sizing with separate strategy cash."""
    strategy, frame = _one_order([100.] * 4, quantity=10.)
    _refused(strategy, frame, 1_000., "capital sizing with separate strategy cash", capital_factor=1.5,
             shared_cash=False, fee_model="commission", commission_fixed=50.)


# Follow-up (Codex fix check, decided 2026-11-26): inside a slip formula, FillPrice is the raw price this
# fill executes at, before slip. Both Python cores (the loop and the Numba core) and Rust.

ALL_CORES = ["loop", "numba", "rust_only"]


def _run_all(core: str, strategy: AdvancedStrategy, frame: pd.DataFrame, capital: float, **options):
    from tests.test_step_inputs import _simulate

    settings = {**BASE, **options, "core": "rust_only" if core == "rust_only" else "python",
                "bar_core": "auto" if core == "numba" else "off"}
    if core == "rust_only":
        return _run("rust_only", strategy, frame, capital, **{**options, "bar_core": "off"})
    result, state, _ = _simulate([strategy], frame, settings, capital)
    assert state.core_path == ("core" if core == "numba" else None)
    return result


def _bars(o, h, low, c) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=len(o))
    return pd.DataFrame(dict(O=o, H=h, L=low, C=c, V=1e9),
                        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))


@pytest.mark.parametrize("core", ALL_CORES)
def test_a_pyramid_add_s_close_slip_reads_the_close_it_fills_at(core):
    """NextOpen, one add. The entry opens at 100 on bar 1; the add (setup on bar 2) fills at the 40 close of bar 3.
    CloseSlip -0.5 * FillPrice reads that close: 40 - 20 = 20, two shares. Python read the prior 100 close, priced the
    add at -10 and refused it."""
    strategy, frame = _one_order([100., 100., 100., 40., 100.], quantity=1., entry_setup="BarNum == 1 or BarNum == 3",
                                 allow_pyramid=True, max_pyramid=1, close_slip="-0.5 * FillPrice")
    result = _run_all(core, strategy, frame, 10_000.)
    assert [(t["entry_date"], t["shares"]) for t in result["trades"]] == [(1, 2.)]
    assert result["trades"][0]["entry_price"] == pytest.approx((100. + 20.) / 2)


@pytest.mark.parametrize("core", ALL_CORES)
@pytest.mark.parametrize("rest", [True, False], ids=["resting", "first bar"])
@pytest.mark.parametrize("limit", ["120", None], ids=["stop-limit", "plain stop"])
@pytest.mark.parametrize("bar, expected", [
    pytest.param((95., 103., 94., 100.), {"120": 101., None: 101.}, id="stop touched intraday"),
    pytest.param((105., 107., 104., 106.), {"120": 106.05, None: 106.05}, id="gap through the stop"),
    pytest.param((125., 127., 119., 126.), {"120": 121.2, None: 126.25}, id="gap past the limit"),
])
def test_a_stop_fill_s_slip_reads_the_price_it_executes_at(core, rest, limit, bar, expected):
    """EntryStop 100 (and EntryLimit 120), set on bar 0, fill on bar 1, or rest through bar 1 (high 95) and fill on
    bar 2. The slip formula (FillPrice / 100) reads the raw price the stop fill executes at: the stop level, 100, when
    touched (101); the open when the bar gaps through it, so OpenSlip scales with 105, not 100 (106.05;
    2026-11-26: until then both cores read the stop level there, 106). The limit only caps: past it the stop-limit fills at the limit and
    reads it (121.2), the plain stop at the 125 open (126.25). Python read the 120 limit before the fix check."""
    quiet = [[90.], [95.], [89.], [90.]] if rest else [[]] * 4
    o, h, low, c = ([100.] + quiet[0] + [bar[0]] + [100.] * 3, [101.] + quiet[1] + [bar[1]] + [101.] * 3,
                    [99.] + quiet[2] + [bar[2]] + [99.] * 3, [100.] + quiet[3] + [bar[3]] + [100.] * 3)
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 1", entry_time="intraday",
                                entry_stop="100", entry_limit=limit, exit_rule="BarsHeld >= 9", qty_type="shares",
                                quantity=1., max_positions=1, stop_slip="FillPrice / 100",
                                open_slip="FillPrice / 100", limit_slip="FillPrice / 100")
    result = _run_all(core, strategy, _bars(o, h, low, c), 10_000., entry_order_days=5)
    assert [(t["entry_date"], t["entry_price"]) for t in result["trades"]] == [(2 if rest else 1,
                                                                                pytest.approx(expected[limit]))]


@pytest.mark.parametrize("core", ["loop", "rust_only"])
def test_an_order_priced_pyramid_add_keeps_its_order_price(core):
    """QtyPrice: OrderPrice: the add's CloseSlip -0.5 * FillPrice reads its order price, the prior 100 close, and
    refuses the -10 add (the Numba core does not run this setup; the loop does). Rust reads the same order price
    (row 47, R4.5; it refused the shape by name before)."""
    strategy, frame = _one_order([100., 100., 100., 40., 100.], quantity=1., entry_setup="BarNum == 1 or BarNum == 3",
                                 allow_pyramid=True, max_pyramid=1, close_slip="-0.5 * FillPrice",
                                 qty_price="order_price")
    result = _run_all(core, strategy, frame, 10_000.)
    assert [(t["entry_date"], t["shares"]) for t in result["trades"]] == [(1, 1.)]
    assert any(w["handler"] == "nonpositive_fill_price" for w in result["warning_events"])
