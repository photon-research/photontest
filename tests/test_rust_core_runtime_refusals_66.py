"""543 rows 66a-66d: data-dependent shapes where the Rust core raised a run-time Err (a whole-run fallback to Python).

66d: capital sizing with an account equity at or below zero. [PY] driver.py sets new_exposure_blocked at three points
(the open equity before the allocation, again after the open's latent fills and NextOpen target batch, and the close
valuation after the main fill pass, before the intrabar exits), warns "capital_sizing_equity_nonpositive" once, sizes
every new entry zero before reading Quantity (the allocator reports zero_sizing, the sequential selector
qty_zero_after_sizing), refuses the fill of a RealTest order sized before (capital_sizing_equity_nonpositive); exits
keep running. The core now does the same.
66a-66c: the core's Errs need a formula bar the core never passes for the forms spec.py admits: OwnEquity and PrevExit
reads are refused before the run in any run with a Daily, Weekly or session clock (a clock plan makes every strategy
scheduled), and every OwnEquity/AccountEquity read gets a real bar. The test below pins the PrevExit refusal.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

RUIN = "capital_sizing_equity_nonpositive"


def _rows(result):
    return result if isinstance(result, list) else [result]


def _run(build, frame, capital, options, core_name):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _rows(run_backtest(build(), frame.copy(deep=True), capital, {**options, "core": core_name}))
    return result, [str(w.message) for w in caught if str(w.message) == RUIN]


def _strict(build, frame, options, capital=100_000.0):
    reference, ruin_py = _run(build, frame, capital, options, "python")
    candidate, ruin_rust = _run(build, frame, capital, options, "rust")
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    for left, right in zip(reference, candidate):
        assert right.get("refused_entries") == left.get("refused_entries")
        assert right.get("build_warning_details", []) == left.get("build_warning_details", [])
    assert ruin_rust == ruin_py
    return reference, ruin_py


# ---- 66d ------------------------------------------------------------------------------------------------------------

def _ruin_frame(intraday_drop=False, n=30):
    """A (held 2x levered) falls from 100 to 30 on row 8: at that open, or within the bar (open 100, close 30)."""
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for k, d in enumerate(dates):
        a = 100.0 if k < 8 else 30.0 if k < 20 else 32.0
        a_open = 100.0 if (intraday_drop and k == 8) else a
        b = 50.0 + 0.1 * k
        rows.append(dict(date=d, symbol="A", O=a_open, H=max(a_open, a) * 1.01, L=min(a_open, a) * 0.99, C=a, V=1e6))
        # B dips on row 9: a resting buy limit at 97% of a close fills only there
        rows.append(dict(date=d, symbol="B", O=b, H=b * 1.01, L=b * (0.95 if k == 9 else 0.99), C=b, V=1e6))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _ruin_book(entry_time="next_open", quantity_expr=None, entry_limit=None):
    b = dict(name="b", side="long", entry_setup="C > 0", symbols=["B"], qty_type="shares", quantity=10,
             max_positions=1, exit_rule="BarsHeld >= 2", entry_time=entry_time)
    if quantity_expr:
        b["quantity_expr"] = quantity_expr
    if entry_limit:
        b["entry_limit"] = entry_limit
    return lambda: [AdvancedStrategy(name="lev", side="long", entry_setup="BarNum == 3", symbols=["A"],
                                     qty_type="percent", quantity=1.0, max_positions=1, exit_rule="BarsHeld >= 12"),
                    AdvancedStrategy(**b)]


RUIN_OPTIONS = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
                    capital_factor=2.0, allow_negative_free_cash=True, include_refused_entries=True)


@pytest.mark.parametrize("entry_time,intraday,selector,limit", [
    ("next_open", False, "realtest", None),     # blocked at the open: every later B entry sizes zero (zero_sizing)
    ("this_close", True, "realtest", None),     # solvent open, ruined close: the admitted ThisClose order is refused
    ("next_open", False, "sequential", None),   # the sequential selector reports qty_zero_after_sizing
    # a resting limit sized at the solvent row-8 open fills on row 9, after the ruin at the row-8 close: refused at
    # its fill with its frozen size (the sequential selector takes no NextOpen price orders on Rust)
    ("next_open", True, "realtest", "C * 0.97"),
])
def test_capital_sizing_at_nonpositive_equity_blocks_entries_as_python(entry_time, intraday, selector, limit):
    options = {**RUIN_OPTIONS, "selector_mode": selector}
    if selector != "realtest":
        options["allocator_mode"] = "sequential"
    if limit:
        options.update(working_orders_mode="creation_time", entry_order_days=2)
    reference, ruin = _strict(_ruin_book(entry_time, entry_limit=limit), _ruin_frame(intraday), options,
                              capital=10_000.0)
    assert ruin == [RUIN]
    refused = [row for result in reference for row in result.get("refused_entries") or []]
    assert refused and all(row.get("strategy") == "b" for row in refused)
    # exits keep running: the levered position is closed by its rule after the ruin
    trades = [t for result in reference for t in result["trades"]]
    assert any(t.get("strategy") == "lev" and t.get("exit_date") == 15 for t in trades)


def test_ruin_skips_the_quantity_formula_as_python():
    # [PY] _compute_entry_shares returns zero before reading Quantity: a formula that would not be finite while
    # blocked makes no quantity_eval warning
    build = _ruin_book(quantity_expr="iif(BarNum > 9, nan, 10)")
    _strict(build, _ruin_frame(), RUIN_OPTIONS, capital=10_000.0)


# ---- 66c ------------------------------------------------------------------------------------------------------------

def _hourly(drop=(), days=10, hours=range(9, 16), symbols=("A", "B"), seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for symbol in symbols:
        c = 100.0
        for day in range(days):
            for hour in hours:
                c *= float(np.exp(rng.normal(0, 0.01)))
                if (symbol, day, hour) in drop:
                    continue
                rows.append(dict(date=pd.Timestamp(2025, 1, 6) + pd.Timedelta(days=day, hours=hour), symbol=symbol,
                                 O=c, H=c * 1.004, L=c * 0.996, C=c, V=1e6))
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


# A misses the session's last bar on four days and a whole day
GAPPY = tuple(("A", d, 15) for d in (2, 3, 5, 6)) + tuple(("A", 4, h) for h in range(9, 16))
SESSION = {"timeframe": "1h", "time_index_guard": "off", "liquidate_on_end": True, "selector_mode": "realtest",
           "allocator_mode": "realtest", "sessions": {"s": "09:00 - 16:00"}}


def _strategy(name, **fields):
    base = dict(name=name, side="long", entry_setup="C > O", qty_type="shares", quantity=10, max_positions=2)
    return AdvancedStrategy(**{**base, **fields})


@pytest.mark.parametrize("family", ["stop", "limit"])
def test_prev_exit_beside_a_clock_strategy_keeps_its_named_refusal(family):
    # 66c: the run-time Err (a named-clock level on a decision row without the symbol's bar while PrevExit reads are
    # on) cannot be reached: the clock plan makes the PrevExit reader scheduled, refused before the run
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import run

    level = {"stop": dict(exit_stop="C * 0.99"), "limit": dict(exit_limit="C * 1.01")}[family]
    prev = {"stop": dict(exit_stop="max(nz(PrevExitStop, 0), C * 0.97)"),
            "limit": dict(exit_limit="min(nz(PrevExitLimit, 1e9), C * 1.03)")}[family]
    build = lambda: [_strategy("x", decision_timeframe="1d", session="s", exit_rule="BarsHeld >= 3", **level),
                     _strategy("y", exit_rule="BarsHeld >= 6", **prev)]
    with pytest.raises(RustUnsupported, match=r"y: exit_(stop|limit) reading .*prevexit.* on a Daily, Weekly or session"):
        run(build(), _hourly(GAPPY), 100_000.0, SESSION)
