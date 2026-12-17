import numpy as np
import pandas as pd
import pytest
from photontest.metrics.calculator import MetricsCalculator
from photontest.metrics.basic_metrics import BasicMetrics
from photontest.metrics.risk_metrics import RiskMetrics


@pytest.mark.parametrize('compounded', [False, True])
@pytest.mark.parametrize('periods', [252, 253, 300])
def test_native_ror_1y_excludes_flows_and_uses_reporting_basis(compounded, periods):
    profits = np.zeros(periods)
    if periods == 300:
        profits[1] = 2000.  # Older profit is outside the one-year window.
    profits[-2:] = [-100., 1100.]
    flows = np.zeros(periods)
    flows[-5] = 9000.
    equity = 10000. + np.cumsum(profits + flows)
    dates = pd.bdate_range('2024-01-02', periods=periods)
    result = {'equity_curve': equity, 'initial_capital': 10000., 'final_equity': equity[-1],
              'bar_dates': dates.tolist(), 'realtest_compounded': compounded,
              'realtest_start_equity': 10000., 'realtest_first_entry_date': dates[0],
              'realtest_period_profit': profits, 'realtest_period_allocation': np.full(periods, 10000.)}
    calc = MetricsCalculator(result)
    expected = (1. - .01) * (1. + .11) - 1. if compounded else .1
    basic = BasicMetrics(calc).calculate()
    assert basic['ROR_1y'] == pytest.approx(expected)
    assert basic['MAR_1y'] == pytest.approx(expected / (basic['MaxDD_1y'] / 100.))
    risk = RiskMetrics(calc)
    assert risk._ror_to_ulcer_1y() == pytest.approx(expected / (risk._ulcer_index_1y() / 100.))
