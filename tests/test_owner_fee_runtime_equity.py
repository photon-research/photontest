import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.normalize import normalize_expression
from photontest.rts_import import _map_equity_refs
from tests.test_core_handoff import _parts, _run
from photontest.engine.state_digest import state_digest


def _build(amount, expression, owner='owner_fees_in_out'):
    dates = pd.bdate_range('2025-01-06', periods=6)
    frame = pd.DataFrame({name: 100. for name in 'OHLCV'},
                         index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']))
    owner = AdvancedStrategy('Fees', 'long', 'BarDate == 20250108', '0',
                             entry_time='this_close', qty_type='shares', allocation=0.5,
                             quantity_expr=normalize_expression(_map_equity_refs(expression), source='realtest'),
                             **{owner: [['2025-01-07', amount]]})
    other = AdvancedStrategy('Other', 'long', '0', '0', allocation=0.5)
    return [owner, other], frame, {'allocator_mode': 'realtest', 'full_rt_compatibility': True,
                                 'use_prev_bar_for_entries': False, 'allow_negative_free_cash': True,
                                 'liquidate_on_end': True, 'account_ledger_audit': True}, 20000.


@pytest.mark.parametrize('mode', ['off', 'auto'])
@pytest.mark.parametrize('amount', [-1000., 1000.])
@pytest.mark.parametrize('expression', ['S.Equity / C', 'OwnEquity / C', 'Extern(@Fees, Equity) / C'])
def test_owner_fees_runtime_equity_sizes_from_current_owner_capital(mode, amount, expression):
    result, info = _run(lambda: _build(amount, expression), mode)
    assert info['path'] == ('core' if mode == 'auto' else None)
    assert len(result[0]['trades']) == 1
    assert result[0]['trades'][0]['shares'] == (10000. + amount) / 100.
    assert result[0]['equity_curve'][-1] == pytest.approx(10000. + amount)


def test_owner_fees_runtime_equity_handoff_and_resume():
    build = lambda: _build(-1000., 'Extern(@Fees, Equity) / C')
    loop_snaps, core_snaps = [], []
    loop, _ = _run(build, 'off', snapshot_row=3, snapshot_sink=loop_snaps.append)
    core, info = _run(build, 'auto', snapshot_row=3, snapshot_sink=core_snaps.append)
    assert info['path'] == 'core'
    assert core[0]['trades'][0]['shares'] == 90.
    assert state_digest(core) == state_digest(loop)
    assert _parts(core_snaps[0]) == _parts(loop_snaps[0])
    resumed, _ = _run(build, 'off', resume=core_snaps[0])
    assert state_digest(resumed) == state_digest(loop)


@pytest.mark.parametrize('mode', ['off', 'auto'])
@pytest.mark.parametrize('owner', ['owner_fees_in_out', 'owner_cash_in_out'])
def test_owner_cash_list_runtime_equity_sizes_and_is_an_external_flow(mode, owner, monkeypatch):
    """Wave V3 CashList: the owner's S.Equity and curve carry the deposit like a FeesList amount, but the
    account ledger books it as an external flow (no P&L), loop and core."""
    import photontest.engine.run as run_module
    states, original = [], run_module.run_simulation

    def capture(portfolio, **kwargs):
        states.append(original(portfolio, **kwargs))
        return states[-1]
    monkeypatch.setattr(run_module, 'run_simulation', capture)
    strategies, frame, options, capital = _build(1000., 'S.Equity / C', owner)
    result = run_module.run_backtest(strategies, frame, capital, dict(options, bar_core=mode))
    assert states[0].core_path == ('core' if mode == 'auto' else None)
    assert result[0]['trades'][0]['shares'] == 110.
    assert result[0]['equity_curve'][-1] == pytest.approx(11000.)
    events = [(e.component, e.cash_delta, e.pnl_delta) for e in states[0].account_ledger_events
              if e.component in {'external_flow', 'external_fee'}]
    assert events == ([('external_flow', 1000., 0.)] if owner == 'owner_cash_in_out'
                      else [('external_fee', 1000., 1000.)])


def test_owner_cash_list_handoff_and_resume():
    build = lambda: _build(-1000., 'Extern(@Fees, Equity) / C', 'owner_cash_in_out')
    loop_snaps, core_snaps = [], []
    loop, _ = _run(build, 'off', snapshot_row=3, snapshot_sink=loop_snaps.append)
    core, info = _run(build, 'auto', snapshot_row=3, snapshot_sink=core_snaps.append)
    assert info['path'] == 'core'
    assert core[0]['trades'][0]['shares'] == 90.
    assert state_digest(core) == state_digest(loop)
    assert _parts(core_snaps[0]) == _parts(loop_snaps[0])
    resumed, _ = _run(build, 'off', resume=core_snaps[0])
    assert state_digest(resumed) == state_digest(loop)
