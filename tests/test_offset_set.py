import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.metrics import calculate_metrics
from photontest.offset_set import (
    OffsetSpec, _daily_returns, _daily_view, _set_statistics, combine_offsets, curve_metrics, run_offset_set,
)
from photontest.result_helpers import summary


def _ts(text):
    return pd.Timestamp(text, tz="UTC")


def _marks(points, gross=None):
    index = pd.DatetimeIndex([_ts(t) for t, _ in points])
    frame = pd.DataFrame({"equity": [float(e) for _, e in points]}, index=index)
    if gross is not None:
        frame["gross_exposure_frac"] = gross
    return frame


# ---------------------------------------------------------------- combiner


@pytest.mark.parametrize("rebalance,after,exposure", [("continuous", 2250.0, 1 / 3), ("none", 2000.0, 0.5)])
def test_codex_midnight(rebalance, after, exposure):
    # Two 50/50 children start at 500 each. A doubles exactly at midnight; B is stale there and doubles at its next
    # close. A is 100% long and B flat at that mark.
    a = _marks([("2026-01-01 23:00", 500), ("2026-01-02 00:00", 1000), ("2026-01-02 01:00", 1000)],
               gross=[1.0, 1.0, 1.0])
    b = _marks([("2026-01-01 23:30", 500), ("2026-01-02 00:30", 1000)], gross=[0.0, 0.0])
    out = combine_offsets([a, b], [0.5, 0.5], 1000.0, rebalance)
    assert out.index.tolist() == [_ts("2026-01-01 23:30"), _ts("2026-01-02 00:00"), _ts("2026-01-02 00:30")]
    # A is seeded at the window start from its last mark before it (23:00)
    assert out["equity"].tolist() == pytest.approx([1000.0, 1500.0, after])
    assert out["gross_exposure_frac"].iloc[-1] == pytest.approx(exposure)


def test_one_curve_and_identical_curves_equal_the_child():
    rng = np.random.default_rng(1)
    times = pd.date_range("2026-01-01 00:40", periods=24 * 5, freq="1h", tz="UTC")
    child = pd.DataFrame({"equity": 1000.0 * np.cumprod(1 + rng.normal(0, 0.01, len(times)))}, index=times)
    expected = child["equity"] * (1000.0 / child["equity"].iloc[0])
    for rebalance in ("continuous", "none"):
        alone = combine_offsets([child], [1.0], 1000.0, rebalance)
        np.testing.assert_allclose(alone["equity"], expected, rtol=1e-12)
        pair = combine_offsets([child, child.copy()], [0.5, 0.5], 1000.0, rebalance)
        np.testing.assert_allclose(pair["equity"], expected, rtol=1e-12)


def test_combiner_refusals():
    a = _marks([("2026-01-01 00:00", 500), ("2026-01-01 01:00", 600)])
    b = _marks([("2026-01-01 02:00", 500), ("2026-01-01 03:00", 600)])
    with pytest.raises(ValueError, match="overlap"):
        combine_offsets([a, b], [0.5, 0.5], 1000.0)
    with pytest.raises(ValueError, match="positive"):
        combine_offsets([_marks([("2026-01-01 00:00", 500), ("2026-01-01 01:00", 0)])], [1.0], 1000.0)
    with pytest.raises(ValueError):
        combine_offsets([a], [1.0], 1000.0, "weekly")
    flat = _marks([("2026-01-01 00:00", 500), ("2026-01-02 01:00", 500)])
    for weights in ([0.8, 0.8], [0.5, -0.5 + 1.0 - 1e-3], [float("nan"), 0.5]):
        with pytest.raises(ValueError, match="sum to 1"):
            combine_offsets([flat, flat.copy()], weights, 1000.0)


def test_curve_metrics_use_day_end_samples_and_real_time():
    # a point exactly at midnight closes the day before it
    times = pd.DatetimeIndex([_ts("2026-01-01 12:00"), _ts("2026-01-02 00:00"), _ts("2026-01-02 12:00"),
                              _ts("2026-01-03 00:00")])
    curve = pd.Series([100.0, 110.0, 50.0, 121.0], index=times)
    metrics = curve_metrics(curve, 100.0)
    assert metrics["total_return"] == pytest.approx(0.21)
    assert metrics["max_drawdown"] == pytest.approx(50.0 / 110.0 - 1.0)
    years = 1.5 / 365.25
    assert metrics["cagr"] == pytest.approx(1.21 ** (1 / years) - 1)
    # day-end samples 110 (Jan 1) and 121 (Jan 2): one return, no Sharpe
    assert metrics["sharpe"] == 0.0


def test_daily_view_samples_day_ends_and_maps_trades_to_day_indices():
    times = pd.DatetimeIndex([_ts("2026-01-01 12:00"), _ts("2026-01-02 00:00"), _ts("2026-01-02 12:00"),
                              _ts("2026-01-03 00:00")])
    curve = pd.DataFrame({"equity": [100.0, 110.0, 50.0, 121.0], "gross_exposure_frac": [0.1, 0.2, 0.3, 0.4]},
                         index=times)
    trades = [{"entry_date": _ts("2026-01-01 13:00"), "exit_date": _ts("2026-01-02 00:00"), "pnl": 5.0},
              {"entry_date": pd.Timestamp("2026-01-02 06:00"), "exit_date": _ts("2026-01-05 06:00"), "pnl": -1.0}]
    view = _daily_view(curve, trades, 100.0)
    assert view["equity_curve"] == [110.0, 121.0] and view["gross_exposure_frac"] == [0.2, 0.4]
    assert view["bar_dates"] == [_ts("2026-01-01"), _ts("2026-01-02")]
    # a time exactly at midnight is the day before it; a naive time is UTC; past the window clips to the last day
    assert [(t["entry_date"], t["exit_date"]) for t in view["trades"]] == [(0, 0), (1, 1)]
    assert isinstance(trades[0]["entry_date"], pd.Timestamp)  # the merged list keeps its timestamps
    metrics = calculate_metrics(view, periods_per_year=365)
    assert {"NetProfit", "ROR", "MaxDD", "Sharpe", "Trades"} <= set(metrics)


def test_set_statistics_with_a_compare_run_outside_the_window():
    portfolio = pd.Series([1000.0, 1010.0, 1020.0],
                          index=pd.DatetimeIndex([_ts("2026-01-01 01:40"), _ts("2026-01-01 02:40"),
                                                  _ts("2026-01-01 03:40")]))
    member = _marks([("2026-01-01 01:40", 1000), ("2026-01-01 02:40", 1010), ("2026-01-01 03:40", 1020)])
    compare = _marks([("2026-01-02 01:00", 1000), ("2026-01-02 02:00", 1005)])
    stats = _set_statistics(portfolio, 1000.0, [OffsetSpec(-20)], [1.0], [member], compare)
    assert stats["compare"]["on_window"] is None and "no marks" in stats["compare"]["note"]
    assert stats["vs_compare"] is None
    assert stats["offsets"][0]["on_window"]["final_equity"] == pytest.approx(1020.0)


def test_compare_is_held_to_the_portfolio_window_end():
    # daily m20/m40 end on Jan 12; Compare m00's last mark is Jan 12 00:00 (Jan 11's close): it is held to the end
    portfolio = pd.Series([1000.0, 1010.0, 1030.0],
                          index=pd.DatetimeIndex([_ts("2026-01-10 23:40"), _ts("2026-01-11 23:40"),
                                                  _ts("2026-01-12 23:40")]))
    member = _marks([("2026-01-10 23:40", 1000), ("2026-01-11 23:40", 1010), ("2026-01-12 23:40", 1030)])
    compare = _marks([("2026-01-10 00:00", 1000), ("2026-01-11 00:00", 1000), ("2026-01-12 00:00", 1100)])
    stats = _set_statistics(portfolio, 1000.0, [OffsetSpec(-20)], [1.0], [member], compare)
    window = stats["compare"]["on_window"]
    # seeded at the start from Jan 11 00:00 (1000) and held at the end from Jan 12 00:00 (1100): the same span
    assert window["final_equity"] == pytest.approx(1100.0)
    assert window["cagr"] == pytest.approx(stats["portfolio"]["cagr"] - stats["vs_compare"]["cagr"])
    years = (portfolio.index[-1] - portfolio.index[0]) / pd.Timedelta(days=365.25)
    assert window["cagr"] == pytest.approx(1.1 ** (1 / years) - 1)


def test_a_series_with_only_older_marks_has_no_window_statistics():
    portfolio = pd.Series([1000.0, 1010.0],
                          index=pd.DatetimeIndex([_ts("2026-01-02 01:40"), _ts("2026-01-02 02:40")]))
    member = _marks([("2026-01-02 01:40", 1000), ("2026-01-02 02:40", 1010)])
    compare = _marks([("2026-01-01 01:00", 1000), ("2026-01-01 02:00", 1005)])
    stats = _set_statistics(portfolio, 1000.0, [OffsetSpec(-20)], [1.0], [member], compare)
    assert stats["compare"]["on_window"] is None and "no marks" in stats["compare"]["note"]
    assert stats["vs_compare"] is None


def test_curve_metrics_on_a_curve_shorter_than_a_day():
    # five minutes and +1%: annualized as one day, a finite number
    curve = pd.Series([100.0, 101.0], index=pd.DatetimeIndex([_ts("2026-01-01 00:05"), _ts("2026-01-01 00:10")]))
    metrics = curve_metrics(curve, 100.0)
    assert metrics["cagr"] == pytest.approx(1.01 ** 365.25 - 1)
    huge = pd.Series([100.0, 1e6], index=curve.index)
    assert np.isfinite(curve_metrics(huge, 100.0)["cagr"])


def test_curve_metrics_count_no_return_across_a_missing_day():
    # day ends 100, 110 (Jan 2), missing Jan 3, 150 (Jan 4), 165 (Jan 5): returns 10% and 10% only, not the 36%
    curve = pd.Series([100.0, 110.0, 150.0, 165.0],
                      index=pd.DatetimeIndex([_ts("2026-01-01 12:00"), _ts("2026-01-02 12:00"),
                                              _ts("2026-01-04 12:00"), _ts("2026-01-05 12:00")]))
    metrics = curve_metrics(curve, 100.0)
    assert metrics["volatility"] == pytest.approx(0.0, abs=1e-12) and metrics["sharpe"] == 0.0


def test_a_declared_5m_frame_with_gaps_is_refused_not_inferred_as_10m():
    fine = _fine(days=4, funding=False)
    gappy = fine[fine.index.get_level_values(0).minute % 10 == 0]
    gappy.attrs["timeframe"] = "5m"
    with pytest.raises(ValueError, match="not the declared 5 minutes"):
        run_offset_set(_config(funding=False), [OffsetSpec(-20)], gappy, bar="1h")


def test_correlation_returns_pair_only_consecutive_days():
    curve = pd.Series([100.0, 110.0, 121.0, 133.1],
                      index=pd.DatetimeIndex([_ts("2026-01-01 12:00"), _ts("2026-01-02 12:00"),
                                              _ts("2026-01-04 12:00"), _ts("2026-01-05 12:00")]))
    returns = _daily_returns(curve)
    assert len(returns) == 5
    # Jan 4 follows a missing Jan 3: no return there (not the two-day 10%)
    assert np.isnan(returns.iloc[3]) and returns.iloc[4] == pytest.approx(0.1)


# ---------------------------------------------------------------- runner (Rust core)


def _fine(days=20, symbols=("AAA", "BBB"), funding=True):
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=288 * days, freq="5min", tz="UTC")
    frames = []
    for symbol in symbols:
        price = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, len(dates))))
        frame = pd.DataFrame({"O": price, "H": price * 1.002, "L": price * 0.998, "C": price * 1.0005, "V": 1000.0},
                             index=pd.MultiIndex.from_arrays([dates, [symbol] * len(dates)], names=["date", "symbol"]))
        if funding:
            frame["funding_rate"] = np.where((dates.hour % 8 == 0) & (dates.minute == 0), 0.0005, 0.0)
        frames.append(frame)
    return pd.concat(frames).sort_index()


def _config(core="rust_only", capital=10000.0, funding=True):
    options = {"core": core, "market": "crypto", "trading_days_per_year": 365, "qty_round_step": 1e-8}
    if funding:
        options["accrue_funding"] = True
    return {
        "strategies": [AdvancedStrategy(name="trend", side="long", entry_setup="C > MA(C, Len)",
                                        exit_rule="bars_held >= 2", qty_type="percent", quantity=0.5,
                                        max_positions=2)],
        "initial_capital": capital,
        "parameters": {"Len": 6},
        "engine_options": options,
    }


def _children(result):
    rows = [entry["strategy_results"] for entry in result["offsets"]]
    if result.get("compare"):
        rows.append(result["compare"]["strategy_results"])
    return rows


def test_daily_set_unequal_weights_override_compare_and_funding():
    fine = _fine()
    specs = [OffsetSpec(-20, weight=0.3, params={"Len": 2}), OffsetSpec(-40, weight=0.7)]
    result = run_offset_set(_config(), specs, fine, bar="1d")
    for child in _children(result):
        assert child["core_path"] == "rust"
    assert result["bar_offset_minutes"] == [-20, -40]
    assert result["offset_weights"] == [0.3, 0.7]
    first, second = result["offsets"]
    # the capital each child really ran with, from its own result
    assert first["strategy_results"]["initial_capital"] == pytest.approx(3000.0)
    assert second["strategy_results"]["initial_capital"] == pytest.approx(7000.0)
    assert result["compare"]["strategy_results"]["initial_capital"] == pytest.approx(10000.0)
    assert {t.strftime("%H:%M") for t in first["result"]["bar_dates"]} == {"23:40"}
    assert {t.strftime("%H:%M") for t in second["result"]["bar_dates"]} == {"23:20"}
    assert {t.strftime("%H:%M") for t in result["compare"]["result"]["bar_dates"]} == {"00:00"}
    assert first["strategy_results"]["bar_offset_minutes"] == -20
    assert first["strategy_results"]["temporal_contract"]["bar_offset_minutes"] == -20
    # funding accrued on a nonzero funding column, in the members themselves
    assert all(abs(entry["strategy_results"].get("funding_cash_flow", 0.0)) > 0 for entry in result["offsets"])
    # the override took effect: the same offset with the base parameter trades differently
    base = run_offset_set({**_config(), "initial_capital": 3000.0}, [OffsetSpec(-20)], fine, compare=False)
    assert [t["entry_date"] for t in base["trades"]] != [t["entry_date"] for t in first["strategy_results"]["trades"]]
    # portfolio curve on the real clock, trades tagged and dated on their own child's bars
    assert result["equity_curve"][0] == pytest.approx(10000.0)
    assert len(result["equity_curve"]) == len(result["bar_dates"])
    assert {trade["offset"] for trade in result["trades"]} == {-20, -40}
    assert all(isinstance(trade["entry_date"], pd.Timestamp) for trade in result["trades"])
    for entry in result["offsets"]:
        child = entry["strategy_results"]
        merged = [t for t in result["trades"] if t["offset"] == entry["offset"]]
        assert len(merged) == len(child["trades"]) > 0
        for own, out in zip(child["trades"], merged):
            assert out["entry_date"] == pd.Timestamp(child["bar_dates"][own["entry_date"]])
            assert out["exit_date"] == pd.Timestamp(child["bar_dates"][own["exit_date"]])
    stats = result["offset_set"]
    assert [row["offset"] for row in stats["offsets"]] == [-20, -40]
    assert stats["compare"] is not None and set(stats["vs_compare"]) >= {"cagr", "sharpe", "max_drawdown"}
    assert stats["correlation"]["names"] == ["-20", "-40"]
    # the usual metric keys (daily view of the union curve); the exact real-clock numbers under offset_set
    assert set(result["metrics"]) >= {"NetProfit", "ROR", "MaxDD", "Sharpe", "Trades"}
    assert result["metrics"]["Trades"] == len(result["trades"])
    assert set(stats["portfolio"]) >= {"cagr", "sharpe", "max_drawdown"}
    assert "Sharpe" in summary(result)
    assert result["temporal_contract"]["bar_offset_minutes"] == [-20, -40]
    # Compare is its own run: changing a member's parameters does not move it
    other = run_offset_set(_config(), [OffsetSpec(-20, weight=0.3, params={"Len": 3}), OffsetSpec(-40, weight=0.7)],
                           fine, bar="1d")
    np.testing.assert_array_equal(other["compare"]["result"]["equity_curve"],
                                  result["compare"]["result"]["equity_curve"])
    assert other["offsets"][0]["result"]["equity_curve"] != first["result"]["equity_curve"]


def test_binance_provenance_turns_funding_on_by_default():
    fine = _fine(days=12)
    fine.attrs = {"data_provenance": {"provider": "binance_vision", "market": "um"}}
    result = run_offset_set(_config(funding=False), [OffsetSpec(-20)], fine, bar="1d", compare=False)
    assert result["core_path"] == "rust"
    assert abs(result.get("funding_cash_flow", 0.0)) > 0


def test_hourly_set_offsets_minus_20_and_minus_50():
    fine = _fine(days=6)
    result = run_offset_set(_config(), [OffsetSpec(-20), OffsetSpec(-50)], fine, bar="1h", rebalance="none")
    for child in _children(result):
        assert child["core_path"] == "rust"
    minutes = {t.strftime("%M") for t in result["bar_dates"]}
    assert minutes == {"40", "10"}
    assert result["offset_weights"] == [0.5, 0.5]
    # m80 named the same minute of the hour as m20 and used to be refused as a duplicate. It is refused one
    # step earlier now, by the range an hourly offset has: m00 to m55, so a duplicate cannot be built. The
    # refusal comes before any child folds: with no bars at all it is still the range that is reported, not
    # the fold complaining about the data.
    with pytest.raises(ValueError, match="m00 to m55"):
        run_offset_set(_config(), [OffsetSpec(-20), OffsetSpec(-80)], fine, bar="1h")
    with pytest.raises(ValueError, match="m00 to m55"):
        run_offset_set(_config(), [OffsetSpec(-20), OffsetSpec(-80)], None, bar="1h")


def test_an_offset_inside_a_set_equals_the_same_offset_alone():
    fine = _fine(days=12)
    specs = [OffsetSpec(-20, weight=0.25, params={"Len": 3}), OffsetSpec(-50, weight=0.75)]
    in_set = run_offset_set(_config(), specs, fine, bar="1h", compare=False)["offsets"][0]["strategy_results"]
    alone = run_offset_set({**_config(), "initial_capital": 2500.0}, [OffsetSpec(-20, params={"Len": 3})], fine,
                           bar="1h", compare=False)
    assert alone["core_path"] == "rust"
    np.testing.assert_array_equal(in_set["equity_curve"], alone["equity_curve"])
    assert in_set["trades"] == alone["trades"]


def test_runner_refusals():
    fine = _fine(days=4, funding=False)
    config = _config(funding=False)
    with pytest.raises(ValueError, match="unknown parameters"):
        run_offset_set(config, [OffsetSpec(-20, params={"Lenn": 2})], fine)
    with pytest.raises(ValueError, match="every offset"):
        run_offset_set(config, [OffsetSpec(-20, weight=1.0), OffsetSpec(-40)], fine)
    with pytest.raises(ValueError):
        run_offset_set(config, [OffsetSpec(-20, weight=0.3), OffsetSpec(-40, weight=0.3)], fine)
    with pytest.raises(ValueError):
        run_offset_set(config, [OffsetSpec(-20), OffsetSpec(-20)], fine)
    with pytest.raises(ValueError, match="not the declared 10 minutes"):
        run_offset_set(config, [OffsetSpec(-20)], fine, fine_minutes=10)
    # the engine applies a strategy's own parameters last, so an override of one would silently do nothing
    local = {**config, "strategies": [AdvancedStrategy(name="trend", side="long", entry_setup="C > MA(C, Len)",
                                                       exit_rule="bars_held >= 2", parameters={"Len": 6})]}
    with pytest.raises(ValueError, match="in its own parameters"):
        run_offset_set(local, [OffsetSpec(-20, params={"Len": 2})], fine)


def test_a_stale_source_clock_option_follows_the_folded_bar():
    fine = _fine(days=3, symbols=("AAA",), funding=False)
    config = _config(core="python", funding=False)
    config["strategies"][0].decision_timeframe = "1h"
    config["engine_options"]["flexdata_timeframe"] = "5m"
    result = run_offset_set(config, [OffsetSpec(-20)], fine, bar="1h", compare=False)
    assert len(result["equity_curve"]) > 24


def test_python_core_agrees_in_practice():
    fine = _fine(days=6, symbols=("AAA",), funding=False)
    specs = [OffsetSpec(-20)]
    rust = run_offset_set(_config(funding=False), specs, fine, compare=False)
    python = run_offset_set(_config(core="python", funding=False), specs, fine, compare=False)
    assert rust["core_path"] == "rust"
    assert len(python["trades"]) == len(rust["trades"])
    assert python["equity_curve"][-1] == pytest.approx(rust["equity_curve"][-1], rel=1e-4)


def test_both_cores_agree_on_an_hourly_offset_set():
    # The cores were compared on the default daily bar only. An hourly offset grid never ends at midnight, so
    # the Rust clock calls its days complete from the declared session bars instead (market: crypto = 24).
    fine = _fine(days=6, symbols=("AAA",), funding=False)
    specs = [OffsetSpec(-20)]
    rust = run_offset_set(_config(funding=False), specs, fine, bar="1h", compare=False)
    python = run_offset_set(_config(core="python", funding=False), specs, fine, bar="1h", compare=False)
    assert rust["core_path"] == "rust"
    assert len(python["trades"]) == len(rust["trades"])
    assert python["equity_curve"][-1] == pytest.approx(rust["equity_curve"][-1], rel=1e-4)


@pytest.mark.parametrize("bar", ["1d", "1h"])
def test_an_offset_set_refuses_a_second_clock(bar):
    # The RTS path refuses a second clock in an offset run (rts_offsets._unsupported): supplied timeframe bars
    # are on the round grid and would be mixed into a shifted book, whichever bar the book trades.
    # run_offset_set took tf_data without a word.
    fine = _fine(days=3, symbols=("AAA",), funding=False)
    config = _config(funding=False)
    config["engine_options"] = {**config["engine_options"], "tf_data": {"1d": "flexdata"}}
    with pytest.raises(ValueError, match="second clock"):
        run_offset_set(config, [OffsetSpec(-20)], fine, bar=bar, compare=False)


def test_an_offset_set_still_takes_engine_options_as_pairs():
    # engine_options reaches dict() on the way in, so a sequence of pairs is a valid caller. The tf_data guard
    # must read the normalised options, not call .get on whatever the caller passed.
    fine = _fine(days=3, symbols=("AAA",), funding=False)
    config = {**_config(core="python", funding=False),
              "engine_options": list(_config(core="python", funding=False)["engine_options"].items())}
    result = run_offset_set(config, [OffsetSpec(-20)], fine, bar="1h", compare=False)
    assert result["bar_offset_minutes"] == -20
