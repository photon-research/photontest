"""E0 (engine parity plan 2026-11-20): a MaxNewPos formula reads the account at the decision close.

A one-member StatsGroup's MaxNewPos formula is evaluated once per bar on the book at the decision close (PosCount,
PositionSum and OrderSum already read it). NetExp, LongExp, ShortExp, GrossExp and PendingCount, and their aliases
S.NetExp, S.LongExp, S.ShortExp, S.GrossExp and S.Pending, used to read zero there. They now read the same book:
the account's held positions at that close's marks over that close's equity, and the member's orders that OrderSum
counts (pending at the close, or rested through the decision bar and died unfilled at its close).

Every expected value is worked out by hand below. The Numba core keeps falling back for these formulas and the Rust
core keeps refusing them.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _frame(aaa_open3=150.0, bbb_low=None):
    """Bars 0..6. AAA closes at 100 through bar 2 and opens bar 3 at ``aaa_open3`` (then flat there); CCC flat 50;
    BBB flat 20 with low 19, or 14 on the bars in ``bbb_low``."""
    dates = pd.date_range("2025-01-06", periods=7, freq="B")
    rows = []
    for k, d in enumerate(dates):
        aaa = 100.0 if k < 3 else aaa_open3
        rows.append(dict(date=d, symbol="AAA", O=aaa, H=aaa + 1, L=aaa - 1, C=aaa, V=1e6))
        rows.append(dict(date=d, symbol="BBB", O=20.0, H=21.0, L=14.0 if k in (bbb_low or ()) else 19.0, C=20.0,
                         V=1e6))
        rows.append(dict(date=d, symbol="CCC", O=50.0, H=51.0, L=49.0, C=50.0, V=1e6))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _strategies(l_exit="0", l_stop=None, b_entry_time=None):
    """L buys 10 AAA and Sh shorts 10 CCC at the bar-1 open (100 and 50). B buys 10 BBB at the bar-3 open, decided at
    the bar-2 close, under its one-member group's MaxNewPos formula."""
    long_ = AdvancedStrategy(name="L", side="long", qty_type="shares", quantity=10, max_positions=1,
                             symbols=["AAA"], entry_setup="BarNum == 1", exit_rule=l_exit, exit_stop=l_stop)
    short_ = AdvancedStrategy(name="Sh", side="short", qty_type="shares", quantity=10, max_positions=1,
                              symbols=["CCC"], entry_setup="BarNum == 1", exit_rule="0")
    buy = AdvancedStrategy(name="B", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["BBB"],
                           entry_setup="BarNum == 3", exit_rule="0",
                           **({"entry_time": b_entry_time} if b_entry_time else {}))
    return [long_, short_, buy]


def _options(formula, **options):
    return {"liquidate_on_end": True, "selector_mode": "realtest", "allocator_mode": "realtest",
            "stats_groups": {"g": {"strategies": ["B"], "max_new_positions": formula}},
            "core": "python", "bar_core": "off", **options}


def _run(strategies, frame, options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategies, frame, 10_000.0, options)
    return result if isinstance(result, list) else [result]


def _trades(result, name):
    return [(t["entry_date"], t["entry_price"]) for row in result if row["strategy_name"] == name
            for t in row.get("trades") or []]


def _exactly(name, value):
    """A budget of one new position only when ``name`` reads ``value``, else none."""
    return f"IIF(Abs({name} - ({value})) < 0.000000001, 1, 0)"


# The decision close (bar 2): cash 10,000 - 1,000 (AAA) + 500 (CCC short) = 9,500; equity 9,500 + 1,000 - 500 =
# 10,000. AAA is valued at that close's 100, not the bar-3 open's 150: long 1,000, short -500.
DECISION_CLOSE = {"NetExp": 0.05, "LongExp": 0.1, "ShortExp": -0.05, "GrossExp": 0.15}
ALIASES = {"S.NetExp": "NetExp", "S.LongExp": "LongExp", "S.ShortExp": "ShortExp", "S.GrossExp": "GrossExp"}
NAMES = [*DECISION_CLOSE, *ALIASES]


@pytest.mark.parametrize("name", NAMES)
def test_max_new_pos_reads_the_exposure_at_the_decision_close(name):
    value = DECISION_CLOSE[ALIASES.get(name, name)]
    result = _run(_strategies(), _frame(), _options(_exactly(name, value)))
    assert _trades(result, "L") == [(1, 100.0)]
    assert _trades(result, "B") == [(3, 20.0)]


@pytest.mark.parametrize("name", ["NetExp", "LongExp", "GrossExp"])
def test_the_open_marks_and_zero_are_not_read(name):
    # The open marks would give long 1,500; zero was the old reading. Neither may pass.
    for wrong in (0.0, {"NetExp": 0.1, "LongExp": 0.15, "GrossExp": 0.2}[name]):
        result = _run(_strategies(), _frame(), _options(_exactly(name, wrong)))
        assert _trades(result, "B") == []


# A market exit decided at that close fills at the bar-3 open before the cap is read: the close's book holds it no
# more (exits first, then entries, as PosCount and PositionSum read it). Short -500 over the close's equity 10,000.
AFTER_MARKET_EXIT = {"NetExp": -0.05, "LongExp": 0.0, "ShortExp": -0.05, "GrossExp": 0.05}


@pytest.mark.parametrize("name", NAMES)
def test_a_market_exit_at_the_same_open_leaves_the_decision_close_book(name):
    value = AFTER_MARKET_EXIT[ALIASES.get(name, name)]
    result = _run(_strategies(l_exit="BarNum == 3"), _frame(), _options(_exactly(name, value)))
    rows = {row["strategy_name"]: row for row in result}
    assert [(t["entry_date"], t["exit_date"], t["exit_price"]) for t in rows["L"]["trades"]] == [(1, 3, 150.0)]
    assert _trades(result, "B") == [(3, 20.0)]


@pytest.mark.parametrize("name", NAMES)
def test_a_stop_exit_at_the_same_open_does_not_change_the_decision_close_values(name):
    # AAA gaps from a 100 close to a 90 open through L's 95 stop, which fills at that open. The decision was made at
    # the close, when L held AAA at 100: the values stay those of DECISION_CLOSE (the open's 90 would give long 900).
    value = DECISION_CLOSE[ALIASES.get(name, name)]
    result = _run(_strategies(l_stop="95"), _frame(aaa_open3=90.0), _options(_exactly(name, value)))
    rows = {row["strategy_name"]: row for row in result}
    assert [(t["exit_date"], t["exit_price"]) for t in rows["L"]["trades"]] == [(3, 90.0)]
    assert _trades(result, "B") == [(3, 20.0)]


def _limit_buyer():
    """B rests a buy limit at 15 on BBB from the bar-2 open on (decided at every close from bar 1); BBB's low is 19
    except on the bars the frame names. Each order lives one bar."""
    return AdvancedStrategy(name="B", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["BBB"],
                            entry_setup="BarNum >= 2", exit_rule="0", entry_limit="15")


@pytest.mark.parametrize("formula", ["IIF(PendingCount == 0, 1, 0)", "IIF(S.Pending == 0, 1, 0)",
                                     "IIF(OrderSum(1) == 0, 1, 0)"])
def test_pending_count_reads_the_orders_order_sum_counts(formula):
    # The order resting on bar 2 dies unfilled at its close, so the bar-2 close's book holds it: the count is 1 and B
    # places no order for bar 3. The bar-3 close holds none, so B rests one on bar 4. BBB dips to 14 on bars 3 and 4:
    # B buys at 15 on bar 4. Reading zero, B would rest an order every bar and buy on bar 3.
    result = _run([_limit_buyer()], _frame(bbb_low=(3, 4)), _options(formula))
    assert _trades(result, "B") == [(4, 15.0)]


def test_a_close_timed_member_formula_is_refused():
    # A this_close member decides and fills at the same close: the book at that close is not built yet when the
    # formula would be read, so the form is refused by name, like the several-member case.
    with pytest.raises(ValueError, match="MaxNewPos formula with a this_close member is not supported yet"):
        _run(_strategies(b_entry_time="this_close"), _frame(), _options(_exactly("NetExp", 0.05)))


@pytest.mark.parametrize("formula", ["IIF(NetExp > 0, 1, 0)", "IIF(PendingCount == 0, 1, 0)",
                                     "IIF(S.GrossExp > 0, 1, 0)"])
def test_the_numba_core_keeps_falling_back(formula, monkeypatch):
    import photontest.engine.core.bridge as bridge
    from photontest.engine.core import program as prog
    seen = []
    real = bridge.run_core

    def recorded(loc, begin, stop):
        seen.append(prog.census(loc))
        return real(loc, begin, stop)

    monkeypatch.setattr(bridge, "run_core", recorded)
    loop = _run(_strategies(), _frame(), _options(formula))
    core = _run(_strategies(), _frame(), _options(formula, bar_core="auto"))
    assert seen and all(any("MaxNewPos formulas are evaluated by the loop" in reason for reason in census)
                        for census in seen)
    assert [_trades(core, name) for name in ("L", "Sh", "B")] == [_trades(loop, name) for name in ("L", "Sh", "B")]


@pytest.mark.parametrize("name", ["NetExp", "LongExp", "ShortExp", "GrossExp", "PendingCount", "S.NetExp",
                                  "S.Pending"])
def test_the_rust_core_keeps_refusing(name):
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import run
    formula = f"IIF({name} > 0, 1, 0)"
    with pytest.raises(RustUnsupported, match=f"max_new_positions reads .*{name.lower()}"):
        run(_strategies(), _frame(), 10_000.0, _options(formula, core="rust"))
    candidate = _run(_strategies(), _frame(), _options(formula, core="rust"))
    assert all(row["core_path"] == "python" and "max_new_positions reads" in row["core_fallback"]["reason"]
               for row in candidate)
    reference = _run(_strategies(), _frame(), _options(formula))
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("name", ["NetExp", "S.GrossExp"])
def test_a_next_close_member_reads_the_decision_close(name):
    # B decides at the bar-2 close and fills at the bar-3 close: the formula reads the bar-2 close's book, as above.
    value = DECISION_CLOSE[ALIASES.get(name, name)]
    result = _run(_strategies(b_entry_time="next_close"), _frame(), _options(_exactly(name, value)))
    assert _trades(result, "B") == [(3, 20.0)]
    assert _trades(_run(_strategies(b_entry_time="next_close"), _frame(), _options(_exactly(name, 0.0))), "B") == []
