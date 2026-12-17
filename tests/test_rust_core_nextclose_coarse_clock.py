"""R2 (Codex rust core review 2026-12-03): a NextClose entry on an intraday strategy clock coarser than the bars (4h
decisions over 1h bars) fills at the close of the next period's decision row (its last bar) in [PY]
(order_timing.build_next_close_source_rows); the core filled it at the next period's first bar. Such entries are now
refused by name (C18), so the run stays on Python and matches it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip('photon_rust_core')
if not hasattr(core, 'run_backtest'):
    pytest.skip('the installed Rust core has no engine', allow_module_level=True)

DATES = pd.date_range('2025-01-01 01:00', periods=48, freq='h')
CLOSE = 100. + np.arange(len(DATES))
FRAME = pd.DataFrame({'O': CLOSE - .5, 'H': CLOSE + 1, 'L': CLOSE - 1, 'C': CLOSE, 'V': 1e5,
                      'date': DATES, 'symbol': 'AAA'}).set_index(['date', 'symbol']).sort_index()
FRAME.attrs.update(timeframe='1h', bar_label='end')
OPTIONS = dict(timeframe='1h', bar_label='end', time_index_guard='off', allocator_mode='realtest',
               selector_mode='realtest', liquidate_on_end=True)


def test_nextclose_entry_on_a_coarser_intraday_clock_matches_python():
    def build():
        return [AdvancedStrategy(name='n', side='long', decision_timeframe='4h', entry_setup='C > 0',
                                 entry_time='next_close', exit_rule='False', qty_type='shares', quantity=1,
                                 max_positions=1)]

    reference = run_backtest(build(), FRAME, 1e5, dict(OPTIONS, core='python', bar_core='off'))
    candidate = run_backtest(build(), FRAME, 1e5, dict(OPTIONS, core='rust', bar_core='off'))
    # decided at the 04:00 period end; [PY] fills at the next period's last bar (the 08:00 close)
    assert [(t['entry_timestamp'], t['entry_price']) for t in reference['trades']] == [
        (pd.Timestamp('2025-01-01 08:00'), 107.)]
    assert candidate['core_path'] != 'rust'
    assert 'NextClose entries require the RealTest selector on the test clock' in candidate['core_fallback']['reason']
    comparison = compare_results(reference, candidate, kind='case', exact=True)
    assert comparison.passed, comparison.text()
