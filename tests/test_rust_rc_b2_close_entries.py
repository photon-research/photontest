"""Row 35: ThisClose / NextClose price entries on the Rust core, exactly as the Python loop (bar_core="off").

[PY] driver_entry_semantics.resolve_stop_limit_entry: a close-time limit or stop entry fills at the close iff the
close is at or through its level (a stop is tried before a limit); a close stop-limit fills only when the close meets
BOTH legs and is booked ("stop", "close") (R5.4). It never rests: a missed one is dropped as
unresolved_order_no_working_order. Its slip follows driver_fill_math.route_slippage_slot: a close exactly at the
trigger takes LimitSlip / StopSlip, a close through it CloseSlip (C6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.test_rust_core_target import _assert_refused, _assert_strict, _rows

pytest.importorskip("photon_rust_core")

RT = {"timeframe": "1d", "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True,
      "fee_model": "commission", "bar_core": "off", "include_refused_entries": True}
SLIPS = dict(open_slip="0.5", close_slip="0.75", limit_slip="0.25", stop_slip="1.25")


def _frame(level_close, bars=12, symbols=("A",)):
    """Closes at 110 / 90 away from the level except rows 2-5 (the setup row and the next, whether BarNum counts
    from 0 or 1), whose close is `level_close`; the opens sit away from every level, so only a close can fill."""
    dates = pd.bdate_range("2024-01-02", periods=bars)
    frames = []
    for symbol in symbols:
        closes = np.full(bars, 110.0 if level_close <= 105 else 90.0)
        closes[2:6] = level_close
        opens = np.full(bars, 120.0 if level_close <= 105 else 80.0)
        frames.append(pd.DataFrame({"O": opens, "H": np.maximum(opens, closes) + 1., "L": np.minimum(opens, closes) - 1.,
                                    "C": closes, "V": 1e6},
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


def _strategy(timing, side="long", **levels):
    return AdvancedStrategy(name="S", side=side, entry_setup="BarNum == 3", entry_time=timing,
                            exit_rule="BarsHeld >= 3", exit_time="next_open", qty_type="shares", quantity=10.,
                            max_positions=1, **levels, **SLIPS)


def _entries(result):
    return [(t["entry_date"], t["entry_price"]) for t in _rows(result)[0]["trades"]]


def _refusals(result):
    return [row.get("refused_entries") for row in _rows(result)]


def _strict(strategies, frame):
    reference, candidate = _assert_strict(strategies, frame, 100_000., RT)
    assert _refusals(reference) == _refusals(candidate)
    return reference


# (levels, close, expected raw fill or None, slip): equality -> the order's own route slip, through -> CloseSlip
CASES = [
    ("long", dict(entry_limit="100"), 100.0, 100.0, .25),
    ("long", dict(entry_limit="100"), 98.0, 98.0, .75),
    ("long", dict(entry_limit="100"), 101.0, None, None),
    ("long", dict(entry_stop="100"), 100.0, 100.0, 1.25),
    ("long", dict(entry_stop="100"), 103.0, 103.0, .75),
    ("long", dict(entry_stop="100"), 99.0, None, None),
    ("short", dict(entry_limit="100"), 100.0, 100.0, -.25),
    ("short", dict(entry_limit="100"), 102.0, 102.0, -.75),
    ("short", dict(entry_stop="100"), 97.0, 97.0, -.75),
    # R5.4: a close stop-limit needs both legs; booked as a stop at the close
    ("long", dict(entry_stop="100", entry_limit="102"), 103.0, None, None),   # stop met, limit not
    ("long", dict(entry_stop="100", entry_limit="102"), 99.0, None, None),    # limit met, stop not
    ("long", dict(entry_stop="100", entry_limit="102"), 101.0, 101.0, .75),   # through the stop: CloseSlip
    ("long", dict(entry_stop="100", entry_limit="102"), 100.0, 100.0, 1.25),  # at the stop: StopSlip
]


@pytest.mark.parametrize("timing", ["this_close", "next_close"])
@pytest.mark.parametrize("side,levels,close,raw,slip", CASES)
def test_close_price_entry_fills_at_the_close_as_python(timing, side, levels, close, raw, slip):
    reference = _strict([_strategy(timing, side, **levels)], _frame(close))
    entries = _entries(reference)
    if raw is None:
        assert entries == []  # a missed close order is gone (its refusal record is compared above)
    else:
        assert len(entries) == 1 and entries[0][1] == raw + slip


@pytest.mark.parametrize("timing", ["this_close", "next_close"])
def test_close_price_entries_beside_market_entries_and_a_slot_cap(timing):
    """Two symbols, one slot: A's limit misses at the close (101 above 100), B's would fill (98); a market close entry
    beside them. The slot cap binds on the two limit candidates."""
    frame = _frame(98.0, symbols=("A", "B"))
    frame.loc[(slice(None), "A"), "C"] = 101.0
    # keep the bars valid OHLC after moving A's closes
    frame["H"] = np.maximum(frame["O"], frame["C"]) + 1.
    frame["L"] = np.minimum(frame["O"], frame["C"]) - 1.
    limit = AdvancedStrategy(name="L", side="long", entry_setup="BarNum == 3", entry_time=timing,
                             entry_limit="100", exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.3,
                             max_positions=1, **SLIPS)
    market = AdvancedStrategy(name="M", side="long", entry_setup="BarNum >= 3", entry_time=timing,
                              exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.3, max_positions=1, **SLIPS)
    reference = _strict([limit, market], frame)
    # the slot binds: A's missed limit holds L's one slot at the close, so B is refused by max_positions
    own = [(r["symbol"], r["cap_name"]) for rows in _refusals(reference) if rows for r in rows if r["strategy"] == "L"]
    assert ("A", "unresolved_order_no_working_order") in own and ("B", "max_positions") in own



# ---- review follow-ups --------------------------------------------------------------------------------------------

def _closes_frame(closes, drop=()):
    """One row per close in `closes` (per symbol); opens 120 sit away from every level; `drop` removes (row, symbol)."""
    dates = pd.bdate_range("2024-01-02", periods=len(next(iter(closes.values()))))
    frames = []
    for symbol, values in closes.items():
        c = np.asarray(values, dtype=float)
        o = np.full(len(c), 120.0)
        frames.append(pd.DataFrame({"O": o, "H": np.maximum(o, c) + 1., "L": np.minimum(o, c) - 1., "C": c, "V": 1e6},
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    frame = pd.concat(frames).sort_index()
    return frame.drop(index=[(dates[row], symbol) for row, symbol in drop])


def _refused(result, strategy=None):
    return [(r["symbol"], r["cap_name"]) for rows in _refusals(result) if rows for r in rows
            if strategy is None or r["strategy"] == strategy]


@pytest.mark.parametrize("timing", ["this_close", "next_close"])
def test_close_price_entry_volume_spill_stays_refused(timing):
    """[PY] a spill leftover of a close-time limit/stop entry fills later as a market close order
    (_carry_spill_remainders keeps only its shares); the core would keep it a price order: refused by name."""
    frame = _frame(98.0)
    frame["V"] = 1000.0
    options = {**RT, "max_volume_participation": 0.005, "volume_overflow": "spill"}
    _assert_refused([_strategy(timing, entry_limit="100")], frame, 100_000., options,
                    "volume spill remainder of a close-time price entry")


@pytest.mark.parametrize("timing", ["this_close", "next_close"])
def test_missed_close_price_entry_checks_entry_skip_first(timing):
    """[PY] _fill_creation_time_entries: a close price order the close misses is checked after the batch's fills,
    EntrySkip before 'unresolved' (entry_skip_at_fill)."""
    strategy = _strategy(timing, entry_limit="100", entry_skip="C > 0")
    reference = _strict([strategy], _frame(101.0))
    assert ("A", "entry_skip_at_fill") in _refused(reference)
    assert ("A", "unresolved_order_no_working_order") not in _refused(reference)


@pytest.mark.parametrize("timing", ["this_close", "next_close"])
def test_missed_close_price_entry_reports_after_the_batch_fills(timing):
    """A misses (close 101 above the limit 100), B hits (98) but has no volume to fill: [PY] reports B (the fill
    loop, zero_volume) before A (the unresolved loop after it), though A is queued first."""
    frame = _closes_frame({"A": [110, 110, 101, 101, 101, 110, 110, 110], "B": [110, 110, 98, 98, 98, 110, 110, 110]})
    dates = frame.index.get_level_values("date").unique()
    frame.loc[(dates[1:7], "B"), "V"] = 0.0  # B's fill bars and the bars before them did not trade
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 3", entry_time=timing,
                                entry_limit="100", exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10.,
                                max_positions=2, **SLIPS)
    reference, candidate = _assert_strict([strategy], frame, 100_000., {**RT, "max_volume_participation": 0.01})
    assert _refused(reference) == [("B", "zero_volume"), ("A", "unresolved_order_no_working_order")]
    assert _refused(candidate) == _refused(reference)


def test_next_close_price_entry_without_a_fill_bar():
    """A NextClose limit decided on A's row 3 whose fill row has no bar for A."""
    frame = _closes_frame({"A": [110, 110, 110, 100, 100, 110, 110, 110], "B": [110] * 8}, drop=[(4, "A")])
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="C == 100", entry_time="next_close",
                                entry_limit="105", exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10.,
                                max_positions=1, **SLIPS)
    reference = _strict([strategy], frame)
    # [PY] the order is refused before the close batch (no price on the fill row), not as out_of_universe_at_fill
    assert _refused(reference) == [("A", "invalid_price")] and _entries(reference) == []


def test_next_close_limit_level_reads_the_decision_row():
    """The level formula differs by row: C + 0.5 is 100.5 on the decision row (close 100), 101.5 on the fill row
    (close 101). [PY] pins the decision row: the NextClose limit 100.5 misses the 101 close."""
    frame = _closes_frame({"A": [110, 110, 110, 100, 101, 110, 110, 110]})
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="C == 100", entry_time="next_close",
                                entry_limit="C + 0.5", exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10.,
                                max_positions=1, **SLIPS)
    reference = _strict([strategy], frame)
    assert _entries(reference) == [] and _refused(reference) == [("A", "unresolved_order_no_working_order")]


@pytest.mark.parametrize("timing", ["this_close", "next_close"])
def test_percent_sized_close_limit_entry_fills(timing):
    """A percent-sized close limit that fills (close 98 through the limit 100): [PY] sizes it at its order price (the
    limit: 0.3 x 100,000 / 100 = 300 shares, not / 98) and fills at the close plus CloseSlip."""
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 3", entry_time=timing,
                                entry_limit="100", exit_rule="BarsHeld >= 3", qty_type="percent", quantity=.3,
                                max_positions=1, **SLIPS)
    reference = _strict([strategy], _frame(98.0))
    trades = _rows(reference)[0]["trades"]
    assert len(trades) == 1 and trades[0]["entry_price"] == 98.0 + .75
    assert (trades[0].get("shares") or trades[0].get("quantity")) == 300.0
