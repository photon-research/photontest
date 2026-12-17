import numpy as np
import pandas as pd
from examples.strategy_library.single_asset import futures_variants as example


def test_ibs_raw_contract_sizing_costs_and_overnight_roll():
    dates = pd.bdate_range("2024-01-02", periods=5)
    raw = pd.DataFrame({"O":[100,99,104,105,105], "H":[101,102,106,106,106],
        "L":[99,98.9,104,104,104], "C":[100,99,105,105,105], "V":1e6,
        "contract":["NQH24","NQH24","NQM24","NQM24","NQM24"]}, index=dates)
    raw["symbol"]="NQ"
    raw=raw.rename_axis("date").reset_index().set_index(["date","symbol"])
    # Map date is the old RTH day; actual switch to the new RTH contract is tomorrow.
    rolls=pd.DataFrame({"roll_date":[dates[1]],"prev_contract":["NQH24"],
        "next_contract":["NQM24"],"old_roll_price":[100.],"new_roll_price":[102.],
        "effective_date":[dates[2]],"old_quote_time":["2024-01-04T00:00:00Z"],
        "new_quote_time":["2024-01-04T00:00:00Z"]})
    prepared=example.prepare_data(raw,rolls,"NQ")
    assert prepared.loc[(dates[1],"NQ"),"C"] == 101
    assert prepared.loc[(dates[2],"NQ"),"futures_roll_cost"] == .9
    result=example.run(example.prepare_signals(prepared,"NQ"),"NQ",initial_capital=10_000.)
    trade=result["trades"][0]
    assert (trade["entry_date"],trade["exit_date"],trade["shares"]) == (1,2,5)
    # Explicit raw legs: (100-99)+(105-102)=4 points; $20/point once.
    # Two close sides: 5*$14*2; one held overnight roll: 5*$18.
    assert result["final_equity"] == 10_000 + 5*4*20 - 5*28 - 5*18
    # A later new-contract observation deletes real market movement; refuse it.
    import pytest
    rolls.loc[0,"new_quote_time"]="2024-01-04T00:23:00Z"
    with pytest.raises(ValueError,match="share one timestamp"):
        example.prepare_data(raw,rolls,"NQ")
