import numpy as np
import pandas as pd
import pytest
from tests.examples.test_ibs_mean_reversion import bars, run
from examples.strategy_library.rotation import spy_tlt_momentum_tilt as example


def test_friday_tilt_next_open_cash_clip_and_no_midweek_retries():
    dates = pd.bdate_range("2024-01-02", periods=10)
    data = bars(example.SYMBOLS, dates,
                [[100, 100, 100, 110, 120, 115, 110, 100, 100, 100], [100]*10])
    prepared = example.prepare_data(data, lookback_days=2)
    weights = prepared.b6_weight.unstack("symbol")
    assert weights.loc[dates[3], "SPY"] == .75
    assert weights.loc[dates[8], "SPY"] == .25  # tied returns favor TLT
    assert weights.loc[dates.day_of_week != 4].isna().all().all()
    assert np.allclose(weights.dropna().sum(axis=1), 1)
    result = run([example.create_strategy()], prepared)
    fills = [f for f in result["target"]["fills"]
             if f.get("record_type") == "target_attribution_fill"]
    assert {f["bar_index"] for f in fills} == {4, 9}
    assert {f["symbol"] for f in fills} == {"SPY", "TLT"}
    assert all(f["execution_price"] == pytest.approx(
        data.loc[(dates[f["bar_index"]], f["symbol"]), "O"] *
        (1.0001 if f["signed_quantity"] > 0 else .9999), rel=1e-6) for f in fills)
    assert result["account_summary"]["free_cash"] >= -1e-8
    # A Friday holiday does not move the decision to Thursday.
    no_friday = example.prepare_data(data.drop(dates[3], level="date"), lookback_days=2)
    assert no_friday.xs(dates[2]).b6_weight.isna().all()
