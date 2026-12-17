"""Local conservation regressions for the bounded core integration review."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.test_step_inputs import _simulate, _digest


def _frame():
    index = pd.MultiIndex.from_product([pd.date_range('2025-01-06', periods=5), ['AAA']],
                                      names=['date', 'symbol'])
    return pd.DataFrame({'O': 100., 'H': 101., 'L': 99., 'C': 100., 'V': 10000.,
                         'entry': [True, False, False, False, False]}, index=index)


@pytest.mark.parametrize('cap,value', [('max_symbol_exposure', .15),
                                      ('max_category_invested', 1500.), ('min_free_cash', 8500.)])
def test_legacy_expiration_does_not_capture_deferred_close_books(cap, value, monkeypatch):
    from photontest.engine.core import program
    strategy = AdvancedStrategy('Pending', 'long', 'entry', '0', quantity=10.,
                                qty_type='shares', entry_limit='50')
    options = {'allocator_mode': 'realtest', 'use_prev_bar_for_entries': False,
               'entry_order_days': 1, 'liquidate_on_end': False,
               'stats_groups': {'Risk': {'strategies': ['Pending'], cap: value}}}
    captured = []
    original = program.make_scratch

    def sentinel_scratch(P):
        scratch = original(P)
        assert not P.DEFER and scratch.tc_bounded.shape == (0, 0, 0)
        # Safe red: valid backing storage detects a forbidden capture without
        # executing the review's unchecked write into an empty compiled array.
        sentinel = np.full((3, P.S, P.N), np.nan)
        captured.append(sentinel)
        return scratch._replace(tc_bounded=sentinel)

    with monkeypatch.context() as patch:
        patch.setattr(program, 'make_scratch', sentinel_scratch)
        _, state, _ = _simulate([strategy], _frame(), dict(options, bar_core='auto'), 10000.)
    assert state.core_path == 'core'
    assert captured and all(np.isnan(array).all() for array in captured)
    # The ordinary compiled path must keep the genuinely empty optional shape.
    _, core, _ = _simulate([strategy], _frame(), dict(options, bar_core='auto'), 10000.)
    _, loop, _ = _simulate([strategy], _frame(), dict(options, bar_core='off'), 10000.)
    assert not np.any(core.pend_entry)
    assert _digest(core) == _digest(loop)


@pytest.mark.parametrize('timing', ['next_open', 'this_close'])
@pytest.mark.parametrize('count_cap', ['max_positions', 'max_new_positions'])
@pytest.mark.parametrize('bounded', [False, True])
def test_account_reduce_cannot_bypass_group_count_cap(timing, count_cap, bounded):
    strategy = AdvancedStrategy('Reduced', 'long', 'entry', '0', quantity=10., qty_type='shares')
    strategy.entry_time = timing
    group = {'strategies': ['Reduced'], count_cap: 0.}
    if bounded:
        group['max_new_invested'] = 1500.
    options = {'allocator_mode': 'realtest', 'use_prev_bar_for_entries': False, 'reduce': True,
               'max_long_invested': 500., 'liquidate_on_end': True,
               'stats_groups': {'Risk': group}}
    _, loop, _ = _simulate([strategy], _frame(), dict(options, bar_core='off'), 10000.)
    _, core, _ = _simulate([strategy], _frame(), dict(options, bar_core='auto'), 10000.)
    assert core.core_path == 'core'
    assert not loop.trades[0]
    assert not core.trades[0]
    assert _digest(core) == _digest(loop)


@pytest.mark.parametrize('mode', ['weight', 'absolute'])
@pytest.mark.parametrize('timing', ['next_open', 'this_close'])
@pytest.mark.parametrize('side,bound,amount,expected', [
    # One-sided net band (owner decision 2026-11-15): a long is never resized by MinNetExp and a short never
    # blocked by MaxNetExp, so only MaxNewInv reduces them (native RealTest enlarges the long to 14, skips the short).
    ('long', 'min_net_exposure', 1400., 10.),
    ('short', 'max_net_exposure', -1400., 10.),
    ('long', 'max_net_exposure', 1400., 10.),
    ('short', 'min_net_exposure', -1400., 10.),
])
def test_bounded_reduce_rechecks_signed_account_bounds(mode, timing, side, bound, amount, expected):
    strategy = AdvancedStrategy('Reduced', side, 'entry', '0', quantity=20., qty_type='shares')
    strategy.entry_time = timing
    options = {'allocator_mode': 'realtest', 'use_prev_bar_for_entries': False,
               'reduce': True, 'exposure_mode': mode, 'liquidate_on_end': True,
               bound: amount / 10000. if mode == 'weight' else amount,
               'stats_groups': {'Risk': {'strategies': ['Reduced'], 'max_new_invested': 1000.}}}
    _, loop, _ = _simulate([strategy], _frame(), dict(options, bar_core='off'), 10000.)
    _, core, _ = _simulate([strategy], _frame(), dict(options, bar_core='auto'), 10000.)
    assert core.core_path == 'core'
    assert sum(trade['shares'] for trade in loop.trades[0]) == pytest.approx(expected)
    assert sum(trade['shares'] for trade in core.trades[0]) == pytest.approx(expected)
    assert _digest(core) == _digest(loop)


@pytest.mark.parametrize('timing', ['next_open', 'this_close'])
def test_reduced_entry_failing_min_net_reports_min_net_in_both_paths(timing):
    # a $1,000 short asked, MaxInvested reduces it to $500, which then fails MinNetExp (-$300; a
    # short meets only the net floor): the refusal names the cap that rejected the reduced
    # quantity, not the one that reduced it
    strategy = AdvancedStrategy('Reduced', 'short', 'entry', '0', quantity=10., qty_type='shares')
    strategy.entry_time = timing
    options = {'allocator_mode': 'realtest', 'use_prev_bar_for_entries': False, 'reduce': True,
               'max_invested': 500., 'min_net_exposure': -300., 'exposure_mode': 'absolute',
               'liquidate_on_end': True,
               'include_refused_entries': True}
    rows = {}
    for core in ('off', 'auto'):
        result, state, _ = _simulate([strategy], _frame(), dict(options, bar_core=core), 10000.)
        assert state.core_path == ('core' if core == 'auto' else None)
        assert not state.trades[0]
        rows[core] = [(row['cap_name'], row['cap_owner_type']) for row in result['refused_entries']]
    assert rows['off'] == [('min_net_exposure', 'account')]
    assert rows['auto'] == rows['off']
