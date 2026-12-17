import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def make_synth_df(n_symbols: int = 5, n_days: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2020-01-01', periods=n_days, freq='B')
    rows = []
    for s in range(n_symbols):
        sym = f"S{s:02d}"
        price = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=n_days)))
        O = price * (1 + rng.normal(0, 0.001, size=n_days))
        H = price * 1.01
        L = price * 0.99
        C = price
        V = rng.integers(1000, 5000, size=n_days)
        for i, d in enumerate(dates):
            rows.append((d, sym, O[i], H[i], L[i], C[i], V[i]))
    df = pd.DataFrame(rows, columns=['date','symbol','O','H','L','C','V']).set_index(['date','symbol']).sort_index()
    return df


@pytest.mark.parametrize('attr,val', [
    ('Shares', 0),
])
def test_extern_strategy_reference_bar_core_parity_shares(attr, val):
    df = make_synth_df(8, 250)
    # referenced strategy B: simple momentum
    strat_b = AdvancedStrategy(
        name='B', side='long',
        entry_setup='C > C[1]',
        exit_rule='bars_held >= 3',
        max_positions=4,
        qty_type='percent', quantity=0.2,
    )
    # strategy A depends on B via Extern(@B, Shares = 0)
    strat_a = AdvancedStrategy(
        name='A', side='long',
        entry_setup=f"(C > C[1]) and Extern(@B, {attr} = {val})",
        exit_rule='bars_held >= 3',
        max_positions=4,
        qty_type='percent', quantity=0.2,
    )
    opts_base = {'use_arrays_multi': True, 'shared_indicators': True}

    res_off = run_backtest_advanced_fast([strat_a, strat_b], df, options={**opts_base, 'bar_core': 'off'})
    res_on = run_backtest_advanced_fast([strat_a, strat_b], df, options={**opts_base, 'bar_core': 'auto'})

    # Compare key outputs per strategy
    for off, on in zip(res_off, res_on):
        assert len(off['trades']) == len(on['trades'])
        assert pytest.approx(off['final_equity'], rel=1e-6) == on['final_equity']
