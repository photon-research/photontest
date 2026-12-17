"""Codex final review findings 6-9 (wave S2) on the loop and the Numba core.

6 (Q5): AccountEquity in a formula values a held position at the carried mark of the formula row (its last
  close after an unknown ending), not at its entry price.
7 (R4) is not reachable: exit_before_alloc is a refused look-ahead option (Wave Q4) on every entry point.
8 (D15): an accepted immediate long of the same planning pass counts in the frozen-order leverage budget.
9 (G4): a scoped Extern mark carries a gap without the source lifecycle on the core, as on the loop.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.test_step_inputs import _simulate, _digest

NAN = float('nan')
GAP = (NAN, NAN, NAN, NAN)


def _frame(rows, symbols, start='2025-01-06'):
    """rows: per date a dict symbol -> (O, H, L, C, {columns})."""
    records = []
    for k, row in enumerate(rows):
        for symbol in symbols:
            o, h, l, c, *extra = row[symbol]
            records.append(dict(date=pd.Timestamp(start) + pd.Timedelta(days=k), symbol=symbol,
                                O=o, H=h, L=l, C=c, V=1e6, **(extra[0] if extra else {})))
    return pd.DataFrame(records).set_index(['date', 'symbol']).sort_index()


def _both(strategies, frame, options, capital=10_000.):
    """Loop and core of the same inputs: same state, the core really ran."""
    _, loop, _ = _simulate(strategies, frame, dict(options, bar_core='off'), capital)
    _, core, portfolio = _simulate(strategies, frame, dict(options, bar_core='auto'), capital)
    assert core.core_path == 'core'
    return loop, core, portfolio


def _entries(state, si):
    return sorted((t['symbol_idx'], t['entry_date']) for t in state.trades[si])


# --- 6 (Q5): AccountEquity reads the carried mark ------------------------------------------------------

@pytest.mark.parametrize('lifecycle', [False, True])
def test_account_equity_values_an_ended_symbol_at_its_carried_close(lifecycle):
    # B buys 10 END at 100 (cash 9,000); END closes at 150 and its data ends unknown after day 3. On day 5
    # the account is 9,000 + 10 x 150 = 10,500 (Q5 carries the last close), so A's Quantity
    # (AccountEquity - 10,000) / 100 buys 5 shares. Valued at B's entry price (10,000) it bought none.
    rows = []
    for k in range(8):
        end = (100, 100, 100, 100) if k == 0 else (150, 150, 150, 150) if k <= 3 else GAP
        rows.append({'END': (*end, {'b': k == 0, 'a': False}),
                     'CTL': (200, 200, 200, 200, {'b': False, 'a': k == 5})})
    frame = _frame(rows, ('CTL', 'END'))
    b = AdvancedStrategy('B', 'long', 'b', '0', entry_time='this_close', quantity=10., qty_type='shares',
                         symbols=['END'])
    a = AdvancedStrategy('A', 'long', 'a', '0', entry_time='this_close', qty_type='shares',
                         quantity_expr='(AccountEquity - 10000) / 100', symbols=['CTL'])
    loop, core, portfolio = _both([b, a], frame, {'liquidate_on_end': False, 'rt_source_lifecycle': lifecycle})
    ctl = portfolio.symbols.index('CTL')
    for state in (loop, core):
        assert float(state.shares[1, ctl]) == pytest.approx(5.) and int(state.entry_bar_idx[1, ctl]) == 5
    assert _digest(core) == _digest(loop)


# --- 8 (D15): an immediate fill of the same pass holds its share of the frozen-order budget -------------

_LEVERAGE = {'allocator_mode': 'realtest', 'enable_leverage': True, 'max_leverage': 2.}


def test_frozen_order_budget_holds_the_same_pass_immediate_fill():
    # Buying power 2 x 10,000. M buys 15,000 at day 1's open (100); W's 15,000 limit order at 100 is created
    # in the same pass and never touched. W rests at the 5,000 left (50 shares), as the allocation sized it;
    # 150 shares would hold 30,000 against 20,000 of buying power.
    rows = [{'MMM': (100, 100, 100, 100, {'m': k == 0, 'w': False}),
             'WWW': (110, 111, 109, 110, {'m': False, 'w': k == 0})} for k in range(3)]
    frame = _frame(rows, ('MMM', 'WWW'))
    market = AdvancedStrategy('M', 'long', 'm', '0', entry_time='next_open', quantity=15000., qty_type='money')
    work = AdvancedStrategy('W', 'long', 'w', '0', entry_limit='100', quantity=15000., qty_type='money')
    loop, core, portfolio = _both([market, work], frame,
                                  dict(_LEVERAGE, entry_order_days=5, liquidate_on_end=False))
    m, w = portfolio.symbols.index('MMM'), portfolio.symbols.index('WWW')
    for state in (loop, core):
        assert float(state.shares[0, m]) == pytest.approx(150.)
        assert bool(state.pend_entry[1, w]) and float(state.pend_entry_shares[1, w]) == pytest.approx(50.)
    assert _digest(core) == _digest(loop)


# --- 9 (G4): scoped carried marks without the lifecycle ------------------------------------------------

@pytest.mark.parametrize('entry_time', ['next_open', 'this_close'])
def test_scoped_exposure_carries_a_gap_on_the_core_as_on_the_loop(entry_time):
    # B holds 10 BBB at 100; BBB's day 2 is wholly missing (a gap, no source lifecycle). A's setup on day 2
    # reads Extern(@B, LongExp): B's 1,000 at the carried 100 is above 5% of its equity. Valued at the missing
    # close it was 0 on the core and A did not enter.
    rows = []
    for k in range(5):
        bbb = GAP if k == 2 else (100, 100, 100, 100)
        rows.append({'BBB': (*bbb, {'b': k == 0, 'a': False}),
                     'AAA': (50, 50, 50, 50, {'b': False, 'a': k == 2})})
    frame = _frame(rows, ('AAA', 'BBB'))
    b = AdvancedStrategy('B', 'long', 'b', '0', entry_time='this_close', quantity=10., qty_type='shares',
                         symbols=['BBB'])
    a = AdvancedStrategy('A', 'long', 'a and Extern(@B, LongExp) > .05', '0', entry_time=entry_time,
                         quantity=1., qty_type='shares', symbols=['AAA'])
    if entry_time == 'next_open':
        # 8b A: a NextOpen EntrySetup reads a scope's exposure from the decision-close book, so the core hands it to
        # the loop (the scope view values the gap at the same carried mark)
        _, loop, portfolio = _simulate([b, a], frame, {'liquidate_on_end': False, 'bar_core': 'off'}, 10_000.)
        _, core, _ = _simulate([b, a], frame, {'liquidate_on_end': False, 'bar_core': 'auto'}, 10_000.)
        assert "read the book at the formula bar's close" in core.core_path
    else:
        loop, core, portfolio = _both([b, a], frame, {'liquidate_on_end': False})
    aaa = portfolio.symbols.index('AAA')
    for state in (loop, core):
        assert bool(state.active[1, aaa])
    assert _digest(core) == _digest(loop)
