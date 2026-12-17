"""include_refused_entries is output only: the Numba core makes the same trades with it on or off, and both equal
the Python loop (bar_core='off'). Books: the R27 refusal generator, seeds 7 and 35 (a StatsGroup MaxEntries formula
under the RealTest selector), reported by the Rust session as moving core trades with the option on."""
from __future__ import annotations

import pytest

from tests.rust_core_refusal_books import book
from tests.test_core_handoff import _run as _run_core


def _result(seed, selector, bar_core, refused):
    build, frame, options = book(seed, selector)
    options = {**options, "core": "python", "include_refused_entries": refused}
    result, info = _run_core(lambda: (build(), frame, options, 100_000.), bar_core)
    return (result[-1] if isinstance(result, list) else result), info["path"]


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("seed", [7, 35])
def test_refused_entries_option_never_changes_core_trades(seed, selector):
    loop, loop_path = _result(seed, selector, "off", False)
    off, off_path = _result(seed, selector, "auto", False)
    on, on_path = _result(seed, selector, "auto", True)
    loop_on, _ = _result(seed, selector, "off", True)
    assert loop_path != "core" and off_path == on_path == "core"
    assert loop["trades"] and on["trades"] == off["trades"] == loop["trades"]
    assert on["equity_curve"] == off["equity_curve"] == loop["equity_curve"]
    assert "refused_entries" not in off and on["refused_entries"] == loop_on["refused_entries"]
