"""include_refused_entries is output only: the same trades with it on or off. Books: the R27 refusal generator, seeds 7 and 35 (a
StatsGroup MaxEntries formula under the RealTest selector)."""
from __future__ import annotations

import pytest

from photontest.engine.run import run_backtest
from tests.rust_core_refusal_books import book


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("seed", [7, 35])
def test_refused_entries_option_never_changes_trades(seed, selector):
    build, frame, options = book(seed, selector)
    off, on = (run_backtest(build(), frame, 100_000., {**options, "core": "python", "include_refused_entries": asked}) for asked in (False, True))
    off, on = (result[-1] if isinstance(result, list) else result for result in (off, on))
    assert off["trades"] and on["trades"] == off["trades"] and on["equity_curve"] == off["equity_curve"]
    assert "refused_entries" not in off and on["refused_entries"]
