"""P2-C3 Slice 2: fill latency for STOP/LIMIT working orders (byte-identity-preserving).

Slice 1 deferred MARKET entries via a dedicated latent queue. Slice 2 extends fill_latency_bars to
stop/limit working orders, which ride pend_entry: an order created on bar t becomes eligible to
trigger/fill at bar t+N (creation+N), staying dormant before that. The expiry threshold is extended by
N so the order survives its dormancy window. Default (fill_latency_bars=0) => byte-identical.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _strat(limit=None, stop=None, side="long"):
    class _S:
        pass
    s = _S()
    s.name = "s"
    s.side = side
    s.max_positions = 1
    s.qty_type = "shares"
    s.quantity = 10.0
    s.entry_setup = "entry"
    s.setup_score = "1"
    s.entry_limit = limit
    s.entry_stop = stop
    s.exit_rule = "0"
    return s


def _mats(d=8, n=1, signal_bar=0):
    C = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[signal_bar, :] = True
    return {"O": C.copy(), "H": C + 1.0, "L": C - 1.0, "C": C.copy(),
            "V": np.full((d, n), 1e9, dtype=np.float64),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}


def _run(*, limit=None, stop=None, latency=None, d=8, selector="realtest", wom="creation_time"):
    mats = _mats(d=d)
    p = compile_portfolio([_strat(limit=limit, stop=stop)], mats,
                          options={"use_prev_bar_for_entries": False, "working_orders_mode": wom},
                          initial_capital=1e7)
    opts = {"liquidate_on_end": True, "working_orders_mode": wom}
    if latency is not None:
        opts["fill_latency_bars"] = latency
    return run_simulation(p, selector_mode=selector, options=opts)


def _first(st):
    t = st.trades[0]
    return t[0] if t else None


# "150" = a long limit far above price (always triggers, fill at open); "50" = a long stop far below
# price (already broken out, always triggers). Both reliably fill each bar they are live.
ORDERS = [("limit", dict(limit="150")), ("stop", dict(stop="50"))]


@pytest.mark.parametrize("name,kw", ORDERS)
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
@pytest.mark.parametrize("wom", ["creation_time"])
def test_off_byte_identical(name, kw, selector, wom):
    on = _run(**kw, latency=0, selector=selector, wom=wom)
    bare = _run(**kw, latency=None, selector=selector, wom=wom)
    np.testing.assert_array_equal(on.equity_curves, bare.equity_curves)
    a, b = _first(on), _first(bare)
    assert (a is None) == (b is None)
    if a is not None:
        assert a["entry_date"] == b["entry_date"] and a["entry_price"] == b["entry_price"]


@pytest.mark.parametrize("name,kw", ORDERS)
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
@pytest.mark.parametrize("wom", ["creation_time"])
def test_latency_shifts_fill_bar_by_n(name, kw, selector, wom):
    base = _first(_run(**kw, latency=0, selector=selector, wom=wom))
    assert base is not None and str(base["entry_kind"]) == name
    base_bar = int(base["entry_date"])
    for n in (1, 2, 3):
        t = _first(_run(**kw, latency=n, selector=selector, wom=wom))
        assert t is not None, f"{name}/{selector}/{wom} latency={n} should still fill"
        assert int(t["entry_date"]) == base_bar + n   # fill bar = creation + N
        assert str(t["entry_kind"]) == name           # still a stop/limit fill, not a market default


@pytest.mark.parametrize("name,kw", ORDERS)
def test_dormant_does_not_fill_before_eligibility(name, kw):
    # latency=3 => the order must NOT fill on bars 0,1,2; first fill is bar 3.
    t = _first(_run(**kw, latency=3, d=10))
    assert t is not None and int(t["entry_date"]) == 3


@pytest.mark.parametrize("name,kw", ORDERS)
def test_latency_longer_than_backtest_no_fill(name, kw):
    # window extends past the run => never eligible => flushed at EOD => no trade.
    st = _run(**kw, latency=12, d=5)
    assert _first(st) is None
    assert np.all(np.isfinite(st.equity_curves))


def _run_halt(*, limit="150", latency=2, halt_bars=(), d=8, selector="realtest", wom="creation_time",
              entry_order_days=5):
    """Long limit + event_realism with HaltState set on `halt_bars` (event-realism blocks entries)."""
    mats = _mats(d=d)
    halt = np.zeros((d, 1), dtype=np.float64)
    for b in halt_bars:
        halt[b, 0] = 1.0
    z = np.zeros((d, 1), dtype=np.float64)
    mats["HaltState"] = halt
    mats["LuldState"] = z.copy()
    mats["SpreadBps"] = z.copy()
    mats["CanShort"] = np.ones((d, 1), dtype=np.float64)
    mats["BorrowFee"] = z.copy()
    mats["SsrActive"] = z.copy()
    p = compile_portfolio([_strat(limit=limit)], mats,
                          options={"use_prev_bar_for_entries": False, "working_orders_mode": wom},
                          initial_capital=1e7)
    opts = {"liquidate_on_end": True, "working_orders_mode": wom,
            "event_realism": True, "fill_latency_bars": latency, "entry_order_days": entry_order_days}
    return run_simulation(p, selector_mode=selector, options=opts)


@pytest.mark.parametrize("wom", ["creation_time"])
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
def test_halted_creation_bar_drops_order_not_defers(wom, selector):
    # Codex F1: a stop/limit on a HALTED creation bar must be DROPPED (as a non-latency run would),
    # not quietly turned into a working order that escapes the halt and fills later.
    st = _run_halt(halt_bars=(0,), latency=2, selector=selector, wom=wom)
    assert _first(st) is None


def test_halted_fill_bar_blocks_latency_fill():
    # Codex F3: an order deferred from an UNHALTED creation bar must not fill on a HALTED fill bar;
    # it fills once the halt clears (here bar 2 is halted, so the eligible fill slips past it).
    st = _run_halt(halt_bars=(2,), latency=2, d=10, entry_order_days=8)
    t = _first(st)
    assert t is not None and int(t["entry_date"]) != 2   # did not fill on the halted bar
    assert int(t["entry_date"]) >= 3


def test_market_entries_still_use_latent_queue():
    # a pure market entry (no stop/limit) is unaffected by the Slice-2 pend_entry gate — it defers via
    # the Slice-1 latent queue. (Sanity that the two paths stay independent.)
    base = _first(_run(latency=0, d=8))     # market (no limit/stop)
    lagged = _first(_run(latency=2, d=8))
    assert base is not None and lagged is not None
    assert int(lagged["entry_date"]) == int(base["entry_date"]) + 2
