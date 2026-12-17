"""R1 (Codex rust core review 2026-12-03): a formula StatsGroup cap reads the book at the decision close, as [PY]
(driver.py stats_group_cap_rules on _book_snapshot), not the allocator's view of this open's book. Before the fix the
core read the live view (no resting orders) unless a MaxNewPos formula or an EntrySetup/ExitRule book read turned the
close snapshots on."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip('photon_rust_core')
if not hasattr(core, 'run_backtest'):
    pytest.skip('the installed Rust core has no engine', allow_module_level=True)

DATES = pd.bdate_range('2024-01-02', periods=8)
FRAME = pd.DataFrame(dict(O=100., H=101., L=99., C=100., V=1e5),
                     index=pd.MultiIndex.from_product([DATES, ['AAA', 'BBB']], names=['date', 'symbol']))
OPTIONS = dict(timeframe='1d', liquidate_on_end=True, time_index_guard='off', allocator_mode='realtest',
               selector_mode='realtest', qty_round_step=0., fee_model='commission')


def test_formula_group_cap_reads_resting_orders_at_the_decision_close():
    # A's limit (half the price) never fills and rests on the book; B's entry, decided while A's order rests, is
    # capped to 0 by a formula that sees that order at the decision close (both cores), not admitted on this open's
    # empty order list
    def build():
        return [AdvancedStrategy(name='A', side='long', entry_setup='BarNum == 3', symbols=['AAA'], exit_rule='False',
                                 entry_limit='C * 0.5', qty_type='shares', quantity=10.),
                AdvancedStrategy(name='B', side='long', entry_setup='BarNum == 4', symbols=['BBB'], exit_rule='False',
                                 qty_type='shares', quantity=10.)]

    options = dict(OPTIONS, stats_groups={'G': {'members': ['B'],
                                                'max_positions': 'IIF(Combined(OrderSum(1)) > 0, 0, 2)'}})
    reference = run_backtest(build(), FRAME, 1e5, dict(options, core='python'))
    candidate = run_backtest(build(), FRAME, 1e5, dict(options, core='rust'))
    assert not any(row.get('trades') for row in reference[:-1])  # [PY]: the cap held B's entry
    assert all(row['core_path'] == 'rust' for row in candidate), candidate[0].get('core_fallback')
    comparison = compare_results(reference, candidate, kind='case', exact=True)
    assert comparison.passed, comparison.text()


def test_formula_group_cap_refuses_an_exit_reading_the_live_account():
    # E0 (commit 607c12910): a full NextOpen exit leaves the decision-close book a formula cap now reads (R1), so an
    # ExitRule reading the live account (Cash moves with the open's earlier fills) is refused by name, as beside a
    # MaxNewPos formula
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import run
    strategies = [AdvancedStrategy(name='A', side='long', entry_setup='BarNum == 1', symbols=['AAA'],
                                   exit_rule='BarNum == 3 and Cash > 1000', qty_type='shares', quantity=10.),
                  AdvancedStrategy(name='B', side='long', entry_setup='BarNum == 2', symbols=['BBB'], exit_rule='False',
                                   qty_type='shares', quantity=10.)]
    options = dict(OPTIONS, core='rust', stats_groups={'G': {'members': ['B'],
                                                             'max_positions': 'IIF(Combined(OrderSum(1)) > 0, 0, 2)'}})
    with pytest.raises(RustUnsupported, match=r"A: exit_rule reading the live account \['portfolio:cash'\] beside a "
                                              "formula StatsGroup cap is not supported yet"):
        run(strategies, FRAME, 1e5, options)
