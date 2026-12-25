"""The two rules for exits on the bar of the entry, in one book: an order filled inside the bar can leave by what the bar reached
after it (tests/test_entry_bar_exits.py), one filled at the close by nothing of that bar (tests/test_exit_after_entry.py)."""
from __future__ import annotations

import warnings

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.engine_corpus import result_items
from tests.test_entry_bar_exits import BARS, CORES, MODES

pytest.importorskip("photon_rust_core")
SHAPES = {f"{kind}: {name}": bar[:4] for kind, bars in BARS.items() for name, bar in bars.items()}  # 40-odd bars around an entry at 100
DATES = pd.bdate_range("2024-01-01", periods=5, name="date")


def _run(strategies, bars, side, core, bar_core, **options):
    """{(strategy, symbol): [(entry row, exit row, entry price, exit price, kind)]}; ``bars``: symbol -> {row: bar}, all others flat at 100."""
    mirror = (lambda p: p) if side == "long" else (lambda p: 200 - p)
    rows = []
    for symbol, own in bars.items():
        for row, date in enumerate(DATES):
            o, h, low, c = own.get(row, (100, 100, 100, 100))
            rows.append((date, symbol, mirror(o), mirror(h if side == "long" else low), mirror(low if side == "long" else h), mirror(c), 1e6))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategies, frame, 1e7, {"core": core, "bar_core": bar_core, "liquidate_on_end": False,
                                                       "allow_multi_strategy_same_symbol": True, **options})
    found = {}
    for item in result_items(result):
        for t in item["trades"] if item["name"] != "PORTFOLIO" else ():
            found.setdefault((item["name"], t["symbol"]), []).append(
                (int(t["entry_date"]), int(t["exit_date"]), t["raw_entry_price"], t["raw_exit_price"], t["exit_kind"]))
    return found


def _strategy(name, side, **fields):
    down, up = ("0.97", "1.03") if side == "long" else ("1.03", "0.97")
    return AdvancedStrategy(**{**dict(name=name, side=side, entry_setup="BarNum == 1", exit_rule="0", quantity=1, qty_type="shares",
                                      exit_stop=f"FillPrice * {down}", exit_limit=f"FillPrice * {up}", max_positions=99, max_setups=99,
                                      max_per_turn=99), **fields})


def _four(side):
    """Each buys on row 1: at 100 inside the bar, at its open, or at its close."""
    return [_strategy("limit", side, entry_limit="100"), _strategy("stop", side, entry_stop="100"), _strategy("open", side, entry_time="next_open"),
            _strategy("close", side, entry_time="this_close", entry_setup="BarNum == 2")]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("core,bar_core", CORES)
def test_four_ways_to_enter_one_bar_do_not_disturb_each_other(core, bar_core, mode, side):
    bars = {name: {1: bar} for name, bar in SHAPES.items()}
    book = _run(_four(side), bars, side, core, bar_core, ambiguity_mode=mode)
    alone = {}
    for strategy in _four(side):
        alone.update(_run([strategy], bars, side, core, bar_core, ambiguity_mode=mode))
    assert book == alone
    on_the_entry_bar = {name: sum(t[1] == t[0] for (who, _), trades in book.items() if who == name for t in trades) for name in ("limit", "stop", "open", "close")}
    assert on_the_entry_bar["close"] == 0 and min(on_the_entry_bar[name] for name in ("limit", "stop", "open")) > 0, on_the_entry_bar


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("core,bar_core", CORES)
def test_a_position_stopped_out_and_bought_again_at_that_close_is_not_stopped_twice(core, bar_core, side):
    """Bought at row 1's close (100). Row 2 falls to 96 and closes at 99: out at 97, in again at 99, and 96 is no loss of the second one."""
    strategy = _strategy("again", side, entry_time="this_close", entry_setup="BarNum == 2 or BarNum == 3")
    found = _run([strategy], {"AAA": {2: (100, 100, 96, 99), 3: (99, 99, 98, 98), 4: (98, 98, 95, 95)}}, side, core, bar_core,
                 block_same_bar_reentry=False)
    price, stop = ((lambda p: p), 0.97) if side == "long" else ((lambda p: 200 - p), 1.03)
    trades = found[("again", "AAA")]
    assert [(t[0], t[1], t[4]) for t in trades] == [(1, 2, "stop"), (2, 4, "stop")]
    assert [paid for t in trades for paid in t[2:4]] == pytest.approx([price(100.), price(100.) * stop, price(99.), price(99.) * stop])
