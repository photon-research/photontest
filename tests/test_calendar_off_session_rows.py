"""With a declared exchange calendar, a stray row on a market holiday is dropped, so lookbacks count sessions."""
import warnings

import pandas as pd
import pytest

import photontest as pt


def test_holiday_row_is_dropped_with_one_warning():
    closes = {"AAA": [80, 100, 100, 110, 111, 113], "BBB": [100, 100, 100, 120, 121, 125]}
    dates = pd.to_datetime(["2024-01-11", "2024-01-12", "2024-01-15", "2024-01-16", "2024-01-17", "2024-01-18"])
    frame = pd.DataFrame([(d, s, c) for s, cs in closes.items() for d, c in zip(dates, cs)],
                         columns=["date", "symbol", "C"])  # 2024-01-15 is an NYSE holiday (MLK Day)
    frame = frame.assign(O=frame["C"], H=frame["C"], L=frame["C"], V=10_000).set_index(["date", "symbol"]).sort_index()
    strategy = pt.AdvancedStrategy(name="S", side="long", qty_type="shares", quantity=10, max_positions=1,
                                   entry_setup="Month == 1 and Day == 16", setup_score="C / C[2] - 1",
                                   exit_rule="Month == 1 and Day == 18", exit_time="this_close",
                                   entry_time="next_open")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = pt.run_backtest_advanced_fast(strategy, frame, initial_capital=100_000,
                                               options={"core": "rust_only", "calendar": "NYSE"})
    assert [t["symbol"] for t in result["trades"]] == ["AAA"]  # 110 / 80 - 1 over sessions 11, 12, 16
    assert result["final_equity"] == pytest.approx(100_020.0)
    dropped = [str(w.message) for w in caught if "outside the NYSE calendar" in str(w.message)]
    assert dropped == ["dropped 2 row(s) outside the NYSE calendar's sessions "
                       "(AAA: 1 row(s) on 2024-01-15; BBB: 1 row(s) on 2024-01-15)"]
