"""The static-percent batch sizer drops the float dust its cash clip leaves (static_percent_sizing._size_candidates),
as every other sizing path does (driver.py _compute_entry_shares and _cash_clip_frozen, kernel _size_tail, the Rust
core's drop_dust). Found by P7-H seed 1 `start` (2026-11-21): after a fill spent the whole cash, the next bar's
candidate was sized to the cash's float leftover (about 1e-13 shares) and opened a dust position on the Python loop
only, taking a slot from later entries."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results


def _case():
    dates = pd.bdate_range("2024-01-02", periods=5)
    frames = []
    for k, base in enumerate([22.2, 31.7, 47.3]):
        px = base * (1 + .01 * np.arange(len(dates)))
        frames.append(pd.DataFrame(dict(O=px, H=px * 1.01, L=px * .99, C=px, V=1e6),
                                   index=pd.MultiIndex.from_product([dates, [f"S{k}"]], names=["date", "symbol"])))
    frame = pd.concat(frames).sort_index()
    strategies = [AdvancedStrategy(name="A", side="long", entry_setup="1", setup_score="-C", exit_rule="0",
                                   qty_type="percent", quantity=1., max_positions=3)]
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest", rt_selection_mode="turns",
                   liquidate_on_end=True, qty_round_step=0, slippage_bps=0.)
    return strategies, frame, options


def _run(**extra):
    strategies, frame, options = _case()
    result = run_backtest(strategies, frame, 100000., {**options, **extra})
    return result if isinstance(result, list) else [result]


def test_cash_leftover_dust_opens_no_position_on_the_python_loop():
    loop = _run(bar_core="off")
    # the first fill spends the whole cash; the later candidates size to nothing, not to its float leftover
    assert [t["symbol"] for t in loop[0]["trades"]] == ["S0"]
    assert all(t["shares"] > 1.0 for t in loop[0]["trades"])
    report = compare_results(_run(bar_core="auto"), loop, kind="case", exact=True)
    assert report.passed, report.text()


def test_loop_equals_the_rust_core_exactly():
    pytest.importorskip("photon_rust_core")
    rust = _run(core="rust")
    assert all(row["core_path"] == "rust" for row in rust), rust[0].get("core_fallback")
    report = compare_results(_run(bar_core="off"), rust, kind="case", exact=True)
    assert report.passed, report.text()
