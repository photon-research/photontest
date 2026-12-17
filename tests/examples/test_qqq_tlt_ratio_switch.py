import numpy as np
import pandas as pd
import pytest
from tests.examples.test_ibs_mean_reversion import bars, run
from examples.strategy_library.rotation import qqq_tlt_ratio_switch as example


def test_ratio_direction_equality_warmup_and_next_open_gap():
    dates = pd.bdate_range("2024-01-02", periods=6)
    data = bars(example.SYMBOLS, dates, [[100, 100, 90, 110, 110, 110], [100]*6])
    prepared = example.prepare_data(data, ma_days=2)
    assert prepared.xs(dates[0]).b6_weight.isna().all()
    assert prepared.loc[(dates[1], "TLT"), "b6_weight"] == 1  # equality
    assert prepared.loc[(dates[2], "QQQ"), "b6_weight"] == 1  # below ratio of SMAs
    assert prepared.loc[(dates[3], "TLT"), "b6_weight"] == 1
    result = run([example.create_strategy()], prepared)
    fills = [f for f in result["target"]["fills"]
             if f.get("record_type") == "target_attribution_fill"]
    buys = [f for f in fills if f["signed_quantity"] > 0]
    assert [f["bar_index"] for f in buys[:3]] == [2, 3, 4]
    assert [f["symbol"] for f in buys[:3]] == ["TLT", "QQQ", "TLT"]
    assert buys[0]["execution_price"] == pytest.approx(100.3*1.0001, rel=1e-6)
    assert buys[1]["execution_price"] == pytest.approx(110.3*1.0001, rel=1e-6)
    assert result["account_summary"]["free_cash"] >= -1e-8
    assert np.isfinite(result["equity_curve"]).all()
    # EMA is a separate grid column, not EMA of the ratio.
    ema = example.prepare_data(data, ma_days=2, ma_type="EMA")
    assert ema.loc[(dates[2], "QQQ"), "b6_weight"] == 1
    with pytest.raises(ValueError, match="both assets"):
        example.prepare_data(data.drop((dates[2], "TLT")), ma_days=2)
