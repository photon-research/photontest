"""P1.6 regression: the optimizer must score the COMBINED portfolio curve.

`_select_portfolio_result` (optimizer.py) extracts the curve that `optimize()` scores. Photon emits a
named ``PORTFOLIO`` entry (`results.py`), and the selector prefers it — that path is the guard below.
The bug only bites when a result list has NO ``PORTFOLIO`` entry: the historical fallback picked the
single per-strategy entry with the *longest* ``equity_curve``, scoring ONE leg instead of the combined
book. The fix sums/aligns the per-strategy curves into a combined curve in that case.
"""
from __future__ import annotations

from photontest.research.optimizer import _select_portfolio_result


def _strat(name: str, curve: list[float]) -> dict:
    return {"name": name, "strategy_name": name, "equity_curve": list(curve), "engine": "photon"}


def test_fallback_no_portfolio_entry_scores_combined_curve():
    """No PORTFOLIO entry → selector must return the SUMMED combined curve, not the longest single leg."""
    a = _strat("alpha", [100.0, 110.0, 120.0])   # longest? same length, larger terminal
    b = _strat("beta", [100.0, 90.0, 130.0])
    results = [a, b]

    port = _select_portfolio_result(results)

    # The combined portfolio equity is the element-wise sum of the legs.
    assert port.get("equity_curve") == [200.0, 200.0, 250.0]
    # It must NOT be any single leg's curve.
    assert port.get("equity_curve") != a["equity_curve"]
    assert port.get("equity_curve") != b["equity_curve"]


def test_fallback_combined_differs_from_longest_single():
    """Even when one leg's curve is strictly longest, the fallback must combine, not pick that leg."""
    a = _strat("alpha", [100.0, 101.0, 102.0, 103.0])   # strictly longest
    b = _strat("beta", [100.0, 200.0])                   # shorter; holds terminal equity afterwards
    results = [a, b]

    port = _select_portfolio_result(results)
    curve = port.get("equity_curve")

    # Combined != the longest single leg (the historical buggy choice).
    assert curve != a["equity_curve"]
    # Length matches the longest leg; shorter leg forward-holds its terminal equity (200.0).
    assert len(curve) == 4
    assert curve == [200.0, 301.0, 302.0, 303.0]


def test_portfolio_entry_present_is_preferred_and_scored():
    """Guard: when a PORTFOLIO entry exists, it is returned verbatim (its curve IS the combined book)."""
    a = _strat("alpha", [100.0, 110.0, 120.0])
    b = _strat("beta", [100.0, 90.0, 130.0])
    combined = [200.0, 200.0, 250.0]
    port_entry = _strat("PORTFOLIO", combined)
    results = [a, b, port_entry]

    port = _select_portfolio_result(results)

    assert port is port_entry
    assert port.get("equity_curve") == combined


def test_single_dict_passthrough_unchanged():
    """A single result dict (no list) is returned as-is."""
    d = _strat("alpha", [100.0, 105.0])
    assert _select_portfolio_result(d) is d
