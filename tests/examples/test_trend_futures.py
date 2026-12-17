import pandas as pd
from examples.strategy_library.single_asset import futures_variants as example


def test_trend_next_open_raw_sizing_and_no_roll_charge_on_new_entry():
    dates=pd.bdate_range("2024-01-02",periods=6)
    raw=pd.DataFrame({"O":[100,101,110,112,104,102],"H":[101,103,112,113,105,103],
        "L":[99,100,109,109,102,100],"C":[100,102,111,110,103,101],"V":1e6,
        "contract":["ESH24","ESH24","ESM24","ESM24","ESM24","ESM24"]},index=dates)
    raw["symbol"]="ES"
    raw=raw.rename_axis("date").reset_index().set_index(["date","symbol"])
    rolls=pd.DataFrame({"roll_date":[dates[1]],"prev_contract":["ESH24"],
        "next_contract":["ESM24"],"old_roll_price":[103.],"new_roll_price":[108.],
        "effective_date":[dates[2]],"old_quote_time":["2024-01-04T00:00:00Z"],
        "new_quote_time":["2024-01-04T00:00:00Z"]})
    prepared=example.prepare_signals(example.prepare_data(raw,rolls,"ES"),"ES",ma_days=2)
    result=example.run(prepared,"ES",initial_capital=100_000.,start=dates[2])
    trade=result["trades"][0]
    # Sized from the decision bar's raw close: floor(100000 / (102 * 50)) = 19 (Wave Q4 refuses
    # fill_bar sizing, which read the fill bar's raw open 110 and bought 18).
    assert (trade["entry_date"],trade["exit_date"],trade["shares"]) == (2,4,19)
    # Buy the new contract at 110, sell at 104: native multiplier once.
    # No old holding exists at the roll; charge only two $7.75 fill sides.
    assert result["final_equity"] == 100_000 + 19*(104-110)*50 - 19*15.5
    assert trade.get("roll_cost",0) == 0
    # The fill bar's close cannot affect the size.
    alternative=prepared.copy()
    alternative.loc[(dates[2],"ES"),"C"] = 130
    alternate=example.run(alternative,"ES",initial_capital=100_000.,start=dates[2])
    assert alternate["trades"][0]["shares"] == 19
    # A buy/hold instruction is known before the window's first open, even without
    # an earlier dataset row. Explicit next_open would shift it and lose that day.
    benchmark=example.run(prepared,"ES",initial_capital=100_000.,benchmark=True)
    assert benchmark["open_position"]["entry_date"] == 0
    assert benchmark["open_position"]["shares"] == 20
    assert benchmark["open_position"]["entry_price"] == prepared.O.iloc[0]
    assert benchmark["equity_curve"][0] == 100_000 - 20*7.75
