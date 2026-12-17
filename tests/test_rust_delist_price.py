"""A known delisting with a settlement price closes the position at that cash value on the delisting date."""
import pandas as pd
import pytest

import photontest as pt

pytest.importorskip("photon_rust_core")


def _frame():
    rows = [(d, "ABC", c) for d, c in [("2024-01-05", 20), ("2024-01-08", 20), ("2024-01-09", 21), ("2024-01-10", 19)]]
    rows += [(d, "MKT", 100) for d in ["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11",
                                       "2024-01-12"]]
    frame = pd.DataFrame(rows, columns=["date", "symbol", "C"]).assign(date=lambda f: pd.to_datetime(f["date"]))
    frame = frame.assign(O=frame["C"], H=frame["C"], L=frame["C"], V=10_000)
    return frame.set_index(["date", "symbol"]).sort_index()


@pytest.mark.parametrize("delist_price, exit_date, exit_price, equity", [
    (3.0, "2024-01-11", 3.0, 98_300.0),     # settles at the cash value on the delisting date, without a bar
    (0.0, "2024-01-11", 0.0, 98_000.0),     # a worthless delisting settles at zero
    (None, None, None, 99_900.0),           # no price: an unknown ending, held at the last close (Q5)
])
def test_delisting_settles_at_its_price_on_its_date(delist_price, exit_date, exit_price, equity):
    facts = {"delist_date": "2024-01-11"} | ({"delist_price": delist_price} if delist_price is not None else {})
    strategy = pt.AdvancedStrategy(name="S", side="long", qty_type="shares", quantity=100, max_positions=1,
                                   entry_setup="Year == 2024 and Month == 1 and Day == 5", exit_rule="0",
                                   entry_time="next_open", symbols=["ABC"])
    result = pt.run_backtest_advanced_fast(strategy, _frame(), initial_capital=100_000, options={
        "core": "rust_only", "instrument_metadata_by_symbol": {"ABC": facts}})
    assert result["core_path"] == "rust"
    assert result["final_equity"] == pytest.approx(equity)
    trades = [(str(result["bar_dates"][t["exit_date"]].date()), t["exit_price"]) for t in result["trades"]]
    assert trades == ([(exit_date, exit_price)] if exit_date else [])
