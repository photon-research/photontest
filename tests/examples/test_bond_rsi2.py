import numpy as np
import pandas as pd
from tests.examples.test_ibs_mean_reversion import bars, run
from examples.strategy_library.mean_reversion import bond_rsi2 as example


def test_trend_filtered_rsi_dip_entry_and_exit_at_explicit_close():
    dates = pd.bdate_range("2024-01-02", periods=208)
    data = bars(["TLT"], dates, [[50]*200 + [100, 90, 80, 75, 70, 68, 100, 100]])
    result = run([example.create_strategy()], example.prepare_data(data))
    trade = result["trades"][0]
    assert int(trade["entry_date"]) == 205
    assert int(trade["exit_date"]) == 206
    assert np.isclose(trade["entry_price"], 68*1.0001)
    assert np.isclose(trade["exit_price"], 100*.9999)
    assert len(result["trades"]) == 1  # no pyramiding during the other down closes
    expected = 1e6 + trade["shares"] * (100*.9999-68*1.0001)
    assert np.isclose(result["final_equity"], expected)
    assert result["account_summary"]["free_cash"] >= -1e-8

    below_trend = bars(["TLT"], dates, [[150]*200 + [100, 90, 80, 75, 70, 68, 100, 100]])
    flat = run([example.create_strategy()], example.prepare_data(below_trend))
    assert not flat["trades"] and max(flat["gross_exposure_frac"]) == 0

    short_history = example.prepare_data(data.loc[(dates[190:], slice(None)), :])
    assert short_history.b6_sma200.isna().all()
    assert not run([example.create_strategy()], short_history)["trades"]
