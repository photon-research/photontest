from __future__ import annotations

import pytest

from photontest.engine.core.corpus import realtest_statistics_case, realtest_intraday_winamt_case
from photontest.engine.core.harness import run_parity


@pytest.mark.parametrize('seed', range(4))
@pytest.mark.parametrize('scope', ['own', 'extern', 'combined', 'group', 'start_tweq', 'previous'])
def test_source_statistics_match_at_every_bar_and_rewind(seed, scope):
    report = run_parity(lambda: realtest_statistics_case(seed, scope), rewind_splits=3)
    assert report.ok, report.mismatch


@pytest.mark.parametrize('seed', range(4))
@pytest.mark.parametrize('scope', ['own', 'extern', 'combined'])
def test_intraday_winamt_matches_at_every_bar_and_rewind(seed, scope):
    report = run_parity(lambda: realtest_intraday_winamt_case(seed, scope), rewind_splits=3)
    assert report.ok, report.mismatch


@pytest.mark.parametrize('scope', ['own', 'extern', 'combined'])
def test_source_statistics_orders_match_next_bar(scope):
    from dataclasses import replace
    from tests.test_orders_mode import self_check

    def build():
        strategies, frame, options, _ = realtest_statistics_case(0, scope)
        strategies = [replace(strategy, entry_time='next_open') for strategy in strategies]
        return strategies, frame, {**options, 'bar_core': 'auto', 'liquidate_on_end': False}

    checked = [self_check(build, 10000., cut) for cut in (5, 9, 13)]
    assert all(orders is not None for orders in checked)
    assert sum(len(orders) for orders in checked) > 0


@pytest.mark.parametrize('seed', range(4))
@pytest.mark.parametrize('scope', ['own', 'extern', 'combined'])
def test_held_missing_close_exposure_sizing_and_per_bar_rewind(seed, scope):
    from photontest.engine.core.corpus import realtest_exposure_missing_close_case
    from photontest.engine.run import run_backtest
    build = lambda: realtest_exposure_missing_close_case(seed, scope)
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, {**options, 'bar_core': 'off'})
    if isinstance(result, list):
        result = next(row for row in result if row['strategy_name'] == 'PORTFOLIO')
    assert [trade['shares'] for trade in result['trades']] == pytest.approx(
        [1., 1. + (10 + seed) / capital])
    report = run_parity(build, rewind_splits=3)
    assert report.ok and report.loop_error is None, report
