"""Sensitivity map over named Parameters and bootstrap ranges (B20 part 1)."""
import numpy as np
import pandas as pd
import pytest

from photontest.research import monte_carlo as mc
from photontest.research.script_robustness import _hl_sharpe, bootstrap_ranges, sensitivity_map

BARS = """Date,Symbol,Open,High,Low,Close,Volume
2025-01-06,AAA,100,102,99,101,10000
2025-01-07,AAA,102,104,101,103,10000
2025-01-08,AAA,101,106,100,100,10000
2025-01-09,AAA,106,108,105,107,10000
2025-01-10,AAA,108,110,107,109,10000
"""
SCRIPT = """Settings:
    StartDate: 2025-01-06
    EndDate: Latest
Parameters:
    Size: 10
    Thr: 50
    Len: from 5 to 10 step 1
Strategy: Hold
    Side: Long
    Quantity: Size
    QtyType: Shares
    EntrySetup: BarNum = 1 and C > Thr
    ExitRule: 0
"""


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv('PHOTONTEST_TRIAL_REGISTRY_PATH', str(tmp_path / 'trials.db'))
    (tmp_path / 'bars.csv').write_text(BARS)
    path = tmp_path / 'case.rts'
    path.write_text(SCRIPT)
    return path, str(tmp_path / 'bars.csv')


def test_bootstrap_dd_and_final_return_match_monte_carlo_returns():
    rets = np.random.default_rng(3).normal(0.0005, 0.012, 600)
    for block in (None, 1, 20):
        ours = bootstrap_ranges(rets, block_size=block, n_sims=300, seed=11)
        ref = mc.monte_carlo_returns(rets, block_size=block, n_sims=300, seed=11)
        for key in ('p5', 'p50', 'p95'):
            assert ours['max_dd'][key] == ref.max_dd_percentiles[key]
            assert ours['final_return'][key] == ref.final_return_dist[key]
        assert ours['block_size'] == (round(600 ** 0.5) if block is None else block)
    assert bootstrap_ranges(pd.Series(rets), n_sims=50, seed=1) == bootstrap_ranges(list(rets), n_sims=50, seed=1)


def test_bootstrap_sharpe_of_iid_normal_series():
    rets = np.random.default_rng(0).normal(0.001, 0.01, 50000)
    out = bootstrap_ranges(rets, n_sims=200, seed=0)
    assert out['sharpe']['p50'] == pytest.approx(0.1 * 252 ** 0.5, abs=0.25)
    assert out['sharpe']['p5'] < out['sharpe']['p50'] < out['sharpe']['p95']
    sample = rets.mean() / rets.std() * 252 ** 0.5
    assert out['sharpe']['p50'] == pytest.approx(sample, abs=0.05)


def test_hl_sharpe_weights_recent_years_and_needs_the_window():
    dates = pd.bdate_range('2015-01-01', '2022-12-30')
    half = len(dates) // 2
    rng = np.random.default_rng(5)
    rets = np.r_[rng.normal(-0.0005, 0.01, half), rng.normal(0.001, 0.01, len(dates) - half)]
    values = 100000 * np.cumprod(1 + rets)
    plain = np.diff(values) / values[:-1]
    plain = plain.mean() / plain.std() * 252 ** 0.5
    assert _hl_sharpe([d.date().isoformat() for d in dates], values.tolist()) > plain + 0.1
    short = dates[:500]
    assert _hl_sharpe([d.date().isoformat() for d in short], values[:500].tolist()) is None


def test_sensitivity_map_flat_parameter_and_moving_parameter(case):
    path, data = case
    out = sensitivity_map(path, ['Thr', 'size'], n=5, workers=1, data=data)
    thr = out['params']['Thr']
    assert thr['number'].startswith('thr@') and thr['base'] == 50
    assert [p['value'] for p in thr['points']] == [40, 45, 50, 55, 60]
    assert {p['status'] for p in thr['points']} == {'completed'}
    for key in ('Sharpe', 'CAGR', 'MaxDD'):
        assert len({p[key] for p in thr['points']}) == 1
    assert all(p['hl4y_sharpe'] is None for p in thr['points'])
    size = out['params']['size']['points']
    assert [p['value'] for p in size] == [8, 9, 10, 11, 12]
    assert [p['CAGR'] for p in size] == sorted(p['CAGR'] for p in size)
    assert size[0]['CAGR'] < size[-1]['CAGR']
    assert out['pair'] is None


def test_sensitivity_map_pair_grid(case):
    path, data = case
    out = sensitivity_map(path, [], n=3, pct=10, pair=('Size', 'Thr'), workers=2, data=data)
    assert out['params'] == {}
    grid = out['pair']
    assert (grid['x'], grid['y']) == ('Size', 'Thr')
    assert sorted((p['x'], p['y']) for p in grid['points']) == sorted(
        (x, y) for x in (9, 10, 11) for y in (45, 50, 55))
    assert {p['status'] for p in grid['points']} == {'completed'}


def test_unknown_and_unsupported_names_raise(case):
    path, data = case
    with pytest.raises(KeyError, match='Nope'):
        sensitivity_map(path, ['Nope'], data=data)
    with pytest.raises(KeyError, match='Valid'):
        sensitivity_map(path, ['Size'], pair=('Size', 'Missing'), data=data)
    with pytest.raises(ValueError, match='single number'):
        sensitivity_map(path, ['Len'], data=data)
    with pytest.raises(ValueError, match='two different'):
        sensitivity_map(path, [], pair=('Size', 'size'), data=data)
