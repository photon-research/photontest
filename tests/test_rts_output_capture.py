import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run as engine
from photontest.engine.state_digest import state_digest


@pytest.mark.parametrize('core', ['off', 'auto'])
@pytest.mark.parametrize('liquidate', [False, True])
@pytest.mark.parametrize('tracker', [False, True])
def test_terminal_capture_does_not_change_results(monkeypatch, core, liquidate, tracker):
    dates = pd.date_range('2025-01-06', periods=6)
    index = pd.MultiIndex.from_product([dates, ['AAA', 'EARLY']], names=['date', 'symbol'])
    close = np.repeat(np.arange(100., 106.), 2)
    frame = pd.DataFrame({'O': close, 'H': close + 1, 'L': close - 1, 'C': close, 'V': 1000}, index=index)
    frame.loc[(dates[-1], 'EARLY'), ['O', 'H', 'L', 'C']] = np.nan
    strategies = [AdvancedStrategy(name='Hold', side='long', entry_setup='BarNum = 1', quantity=2, qty_type='shares', exit_rule='0')]
    if tracker:
        strategies.append(AdvancedStrategy(name='Tracker', side='long', entry_setup='BarNum = 2', quantity=1, qty_type='shares', exit_rule='0', is_tracker=True))
    paths = []
    real_simulate = engine.run_simulation
    def simulate(*args, **kwargs):
        state = real_simulate(*args, **kwargs)
        paths.append(state.core_path)
        return state
    monkeypatch.setattr(engine, 'run_simulation', simulate)
    options = dict(bar_core=core, liquidate_on_end=liquidate)
    expected = engine.run_backtest(strategies, frame, 10000, options)
    capture = {'positions_requested': True}
    actual = engine.run_backtest(strategies, frame, 10000, dict(options, _rts_output_capture=capture))
    assert state_digest(actual) == state_digest(expected)
    if core == 'auto':
        assert all(path == 'core' for path in paths), paths
    # Q5: EARLY's data just stops, so it is still held at its last close (was: closed at its last bar)
    assert {p['Symbol']: p['PriceNow'] for p in capture['positions']} == {'AAA': 105.0, 'EARLY': 104.0}
    assert {p['Strategy'] for p in capture['positions']} == ({'Hold', 'Tracker'} if tracker else {'Hold'})
