"""Prepared-event roll clocks; these fixtures are not native provider receipts."""
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy as Strategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.futures_identity import (
    ContractObservation, RollCostPolicy, attach_prepared_roll_costs,
    build_roll_events, prepare_roll_cost_matrix,
)
from photontest.normalize import normalize_expression


def _hourly_matrices(labels, event_row, prices, *, symbols=('ES',)):
    dates = tuple(pd.to_datetime(labels, utc=True).to_pydatetime())
    observed = dates[-1] + timedelta(days=2)
    observations = (
        ContractObservation('ES', 'ESH6', dates[0], observed, 'fixture', 'v1', 'r1', multiplier='50'),
        ContractObservation('ES', 'ESM6', dates[event_row], observed, 'fixture', 'v1', 'r1', multiplier='50'),
    )
    events = build_roll_events(observations, max_observation_gap=timedelta(days=2),
        complete_transition_evidence=frozenset({('ES', 'ESH6', 'ESM6', dates[event_row])}),
        complete_transition_evidence_source='unit_test', complete_transition_evidence_revision='v1')
    prices = np.repeat(np.asarray(prices, dtype=float)[:, None], len(symbols), axis=1)
    prepared = prepare_roll_cost_matrix(events=events, dates=dates, symbols=symbols,
        reference_prices=prices, policy=RollCostPolicy(mode='synthetic_notional_bps', cost_bps=0),
        engine_point_value=50)
    mats = attach_prepared_roll_costs({**{name: prices.copy() for name in 'OHLC'},
        'V': np.full_like(prices, 1e6),
        'entry': np.repeat((np.arange(len(dates)) == 0)[:, None], len(symbols), axis=1),
        'is_in_universe': np.ones_like(prices, dtype=bool)}, prepared)
    return mats, dates


def _run(strategies, mats, dates, mode, *, completed_rows=None):
    plans = None
    source_starts = pd.DatetimeIndex(dates) - pd.Timedelta(hours=1)
    if completed_rows is not None:
        from photontest.engine.strategy_clock import build_interval_clock_plan
        from photontest.engine.run import _remap_clock_plan_rows
        source_ends = pd.DatetimeIndex(dates)
        observed = np.flatnonzero(completed_rows)
        # Build the owner's real observed intervals first, then use the public
        # runner's existing remap for the two execution-only rows in the gap.
        owner_plan = build_interval_clock_plan(source_starts[observed], source_ends[observed],
            source_starts, source_ends, '1h', 252 * 6)
        owner_plan = _remap_clock_plan_rows(owner_plan, old_to_new=observed,
            new_row_count=len(dates), event_rows={source_ends[row]: row
                for row in np.flatnonzero(~np.asarray(completed_rows, dtype=bool))})
        other_plan = build_interval_clock_plan(source_starts, source_ends,
            source_starts, source_ends, '1h', 252 * 6)
        plans = (owner_plan, other_plan)
    symbols = ['ES'] if mats['C'].shape[1] == 1 else ['ES', 'OTHER']
    portfolio = compile_portfolio(strategies, mats, dates=dates, symbols=symbols,
        initial_capital=100000, options={'timeframe': '1h', 'use_prev_bar_for_entries': False},
        strategy_clock_plans=plans, execution_bar_starts=source_starts if plans else None)
    portfolio.bar_dates = list(dates)
    if completed_rows is not None:
        owner = portfolio.strategies[0]
        assert owner.decision_mask.tolist() == completed_rows
        assert owner.execution_source_rows is not None
    state = run_simulation(portfolio, selector_mode='realtest', options={
        'bar_core': mode, 'timeframe': '1h', 'point_value': 50,
        'liquidate_on_end': True, 'account_ledger_audit': True})
    assert state.core_path == ('core' if mode == 'auto' else None)
    return state


@pytest.mark.parametrize('mode', ['off', 'auto'])
def test_completed_roll_stat_excludes_later_same_day_exit(mode):
    mats, dates = _hourly_matrices([
        '2026-03-19T09:00Z', '2026-03-19T10:00Z', '2026-03-19T11:00Z',
        '2026-03-19T12:00Z', '2026-03-19T13:00Z', '2026-03-19T14:00Z'],
        event_row=3, prices=[100, 100, 101, 100, 100, 100], symbols=('ES', 'OTHER'))
    mats['other_exit'] = np.repeat((np.arange(len(dates)) == 2)[:, None], 2, axis=1)
    roll = Strategy(name='roll', side='long', symbols=['ES'], quantity=2, qty_type='shares',
        entry_setup='entry', entry_time='this_close', exit_rule='0',
        roll_cost=normalize_expression('Extern(@other, S.WinAmt) + 1', source='realtest'))
    other = Strategy(name='other', side='long', symbols=['OTHER'], quantity=2, qty_type='shares',
        entry_setup='entry', entry_time='this_close', exit_rule='other_exit', exit_time='this_close')
    state = _run([roll, other], mats, dates, mode,
                 completed_rows=[True, True, False, False, True, True])
    assert state.trades[1][0]['exit_date'] == 2  # +100 at 11:00.
    assert state.trades[1][0]['pnl'] == 100
    assert state.trades[0][0]['roll_costs'] == 1  # Formula source remains 10:00.
    assert state.equity_curves[-1, 0] == 100099


@pytest.mark.parametrize('mode', ['off', 'auto'])
def test_intraday_roll_stat_keeps_earlier_closed_piece_in_current_day(mode):
    mats, dates = _hourly_matrices([
        '2026-03-18T15:00Z', '2026-03-19T09:00Z', '2026-03-19T10:00Z',
        '2026-03-19T11:00Z', '2026-03-19T12:00Z', '2026-03-19T13:00Z'],
        event_row=1, prices=[100] * 6)
    mats['roll_exit'] = (np.arange(len(dates)) == 2)[:, None]
    mats['observer_row'] = (np.arange(len(dates)) == 4)[:, None]
    roll = Strategy(name='roll', side='long', quantity=2, qty_type='shares',
        entry_setup='entry', entry_time='this_close', exit_rule='roll_exit',
        exit_time='this_close', roll_cost='56')
    observer = Strategy(name='reader', side='long', quantity=1, qty_type='shares',
        entry_setup=normalize_expression('observer_row and Extern(@roll, S.RollCosts) = 56', source='realtest'),
        entry_time='this_close', exit_rule='0')
    state = _run([roll, observer], mats, dates, mode)
    assert state.trades[0][0]['exit_date'] == 2
    assert state.trades[0][0]['roll_costs'] == 56
    assert state.trades[1][0]['entry_date'] == 4  # No close at 11:00 erases the Daily total.
    assert state.equity_curves[-1, 0] == 99944
