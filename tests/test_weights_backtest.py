"""photontest.backtest_weights: weights dated t are decided after close t and fill at open t+1."""
from __future__ import annotations

import pandas as pd
import pytest

import photontest
from photontest.weights_backtest import backtest_weights

DATES = pd.date_range("2024-01-01", periods=5, freq="B")


def _ohlc() -> pd.DataFrame:
    # Each open equals the prior close, so the sizing close and the fill open agree.
    closes = {"A": [100.0, 110.0, 121.0, 110.0, 100.0], "B": [50.0, 50.0, 55.0, 60.0, 66.0]}
    rows = []
    for symbol, close in closes.items():
        opens = [close[0], *close[:-1]]
        for date, o, c in zip(DATES, opens, close):
            rows.append({"date": date, "symbol": symbol, "O": o, "H": max(o, c), "L": min(o, c), "C": c})
    return pd.DataFrame(rows).set_index(["date", "symbol"])


def _weights(rows: dict[int, dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame([rows[i] for i in sorted(rows)], index=DATES[sorted(rows)])


def test_hand_computed_two_asset_rebalance() -> None:
    weights = _weights({0: {"A": 0.5, "B": 0.5}, 2: {"A": 0.0, "B": 1.0}})

    result = backtest_weights(weights, _ohlc())

    # Open bar 1: 50,000/100 = 500 A and 50,000/50 = 1,000 B. Day 1 is missing, so
    # both are held. After close 2 equity is 115,500: sell 500 A at 121 and buy
    # 115,500/55 - 1,000 = 1,100 B at 55 on open 3, leaving 2,100 B.
    assert result["equity_curve"] == pytest.approx(
        [100_000.0, 105_000.0, 115_500.0, 126_000.0, 138_600.0], rel=1e-9
    )
    assert result["final_equity"] == pytest.approx(138_600.0, rel=1e-9)


def test_weight_change_at_t_moves_pnl_only_from_t_plus_1() -> None:
    base = _weights({0: {"A": 0.5, "B": 0.5}})
    changed = _weights({0: {"A": 0.5, "B": 0.5}, 2: {"A": 0.0, "B": 1.0}})

    before = backtest_weights(base, _ohlc())["equity_curve"]
    after = backtest_weights(changed, _ohlc())["equity_curve"]

    assert after[:3] == before[:3]
    assert after[3] != pytest.approx(before[3])


def test_close_only_prices_fill_at_the_next_close() -> None:
    closes = pd.DataFrame({"A": [100.0, 110.0, 121.0]}, index=DATES[:3])
    weights = pd.DataFrame({"A": [0.5]}, index=DATES[:1])

    result = backtest_weights(weights, closes)

    # 500 shares bought at the close of bar 1 (110): flat on bar 1, +11 x 500 on bar 2.
    assert result["equity_curve"] == pytest.approx([100_000.0, 100_000.0, 105_500.0], rel=1e-9)


def test_number_and_dict_costs_charge_bps_per_side_in_the_fill() -> None:
    weights = _weights({0: {"A": 0.5}})
    free = backtest_weights(weights, _ohlc())["equity_curve"]
    for costs in (10, {"slippage_bps": 10.0}):
        charged = backtest_weights(weights, _ohlc(), costs=costs)["equity_curve"]
        # 500 shares bought at 100 x (1 + 10 bps): 50 of cost on bar 1.
        assert free[1] - charged[1] == pytest.approx(50.0, rel=1e-6)
    with pytest.raises(ValueError, match="unknown cost option"):
        backtest_weights(weights, _ohlc(), costs={"max_positions": 3})


def test_whole_shares_round_down_when_fractional_shares_is_off() -> None:
    closes = pd.DataFrame({"BTC": [40_000.0, 40_000.0, 44_000.0]}, index=DATES[:3])
    weights = pd.DataFrame({"BTC": [0.3]}, index=DATES[:1])

    fractional = backtest_weights(weights, closes)["equity_curve"]
    whole = backtest_weights(weights, closes, fractional_shares=False)["equity_curve"]

    assert fractional[-1] == pytest.approx(100_000.0 + 0.75 * 4_000.0, rel=1e-9)
    assert whole[-1] == 100_000.0  # 0.75 BTC rounds to zero whole units


def test_inputs_outside_the_price_table_are_refused() -> None:
    with pytest.raises(ValueError, match="without prices"):
        backtest_weights(_weights({0: {"A": 0.5, "C": 0.5}}), _ohlc())
    late = pd.DataFrame({"A": [0.5]}, index=[DATES[-1] + pd.Timedelta(days=1)])
    with pytest.raises(ValueError, match="without a price bar"):
        backtest_weights(late, _ohlc())


def test_dates_given_as_date_objects_or_text_match_the_price_dates() -> None:
    expected = backtest_weights(_weights({0: {"A": 0.5, "B": 0.5}}), _ohlc())["equity_curve"]
    for index in ([DATES[0].date()], [DATES[0].strftime("%Y-%m-%d")]):
        weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=index)
        assert backtest_weights(weights, _ohlc())["equity_curve"] == pytest.approx(expected, rel=1e-9)


def test_symbols_that_only_look_like_price_symbols_are_refused() -> None:
    # A numeric symbol would silently become an all-zero weight column; it must match
    # the price symbol exactly.
    closes = pd.DataFrame({"1": [100.0, 110.0, 121.0]}, index=DATES[:3])
    numeric_symbol = pd.DataFrame({1: [0.5]}, index=DATES[:1])
    with pytest.raises(ValueError, match="without prices"):
        backtest_weights(numeric_symbol, closes)


def test_sparse_reordered_weights_still_run() -> None:
    weights = pd.DataFrame({"B": [0.5], "A": [0.5]}, index=DATES[[0]])
    assert backtest_weights(weights, _ohlc())["equity_curve"][1] == pytest.approx(105_000.0, rel=1e-9)


def test_public_lazy_name() -> None:
    assert photontest.backtest_weights is backtest_weights
    assert "backtest_weights" in photontest.__all__
