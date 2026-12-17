"""Synthetic half-hour sampled exits and lagged history smoke."""
import numpy as np
import pandas as pd
import pytest
from examples.strategy_library.intraday import noise_band_spy_es as example
from tests.examples.test_orb_qqq_nq import minute_data, actual_trades
from photontest.engine.run import run_backtest
from examples.strategy_library.intraday.orb_qqq_nq import engine_options


def test_noise_band_smoke():
    data = minute_data("SPY", days=20)
    # Quiet prior sessions exercise the explicit 4x cap.
    for key in ("O", "H", "L", "C"):
        data[key] = 100 + (data[key] - 100) * 0.02
    dates = data.index.get_level_values("date")
    last_day = dates.normalize().unique()[-1]
    mask = dates.normalize() == last_day
    # Large up trend breaks the historical band; reverse after 11:00.
    frame = data.loc[mask].copy()
    price = np.r_[np.linspace(100, 110, 90), np.linspace(110, 90, 300)]
    frame["O"] = np.r_[100, price[:-1]]
    frame["C"] = price
    frame["H"] = np.maximum(frame.O, frame.C) + 0.01
    frame["L"] = np.minimum(frame.O, frame.C) - 0.01
    data.loc[mask] = frame
    prepared = example.prepare_data(data)
    last = prepared.loc[prepared.index.get_level_values("date").normalize() == last_day.tz_localize("America/New_York")]
    assert last.noise_leverage.iloc[0] == 4
    assert last.checkpoint_close.iloc[29] == pytest.approx(frame.C.iloc[29])
    changed = data.copy()
    changed.loc[mask, "H"] += 1000
    changed.loc[mask, "C"] += 100
    altered = example.prepare_data(changed)
    # Same-day data cannot alter the historical band width or daily size.
    pd.testing.assert_series_equal(prepared.upper_band, altered.upper_band)
    pd.testing.assert_series_equal(prepared.noise_leverage, altered.noise_leverage)
    trades = actual_trades(example.run_example(data))
    assert trades
    last_trades = [t for t in trades if pd.Timestamp(t["entry_timestamp"]).date() == last_day.date()]
    assert {t["side"] for t in last_trades} == {"long", "short"}
    opening_equity = 1_000_000 + sum(t["pnl"] for t in trades if pd.Timestamp(t["exit_timestamp"]).date() < last_day.date())
    first_exposure = last_trades[0]["shares"] * last_trades[0]["entry_price"] / opening_equity
    assert 3.9 < first_exposure <= 4.0
    for trade in last_trades:
        entry, exit = pd.Timestamp(trade["entry_timestamp"]), pd.Timestamp(trade["exit_timestamp"])
        assert entry.minute in (0, 30)
        assert exit.minute in (0, 30, 59)
        assert entry.date() == exit.date()
        qty = trade["quantity"]
        assert trade["entry_commission"] == pytest.approx(qty * trade["entry_price"] * .25 / 10000)
        exit_bps = .25
        assert trade["exit_commission"] == pytest.approx(qty * trade["exit_price"] * exit_bps / 10000)
    # At 10:30, price can remain above the band but fall below VWAP. Exit
    # without reopening, and reject an already-flat entry in that state.
    probe = example.prepare_data(minute_data("SPY", days=2))
    probe["noise_decision"] = 0.0
    probe["noise_leverage"] = 1.0
    probe["upper_band"] = 101.0
    probe["lower_band"] = 99.0
    probe["session_vwap"] = 100.0
    probe["checkpoint_close"] = 102.0
    for i in (29, 59, 419):
        probe.iloc[i, probe.columns.get_loc("noise_decision")] = 1.0
    for i in (59, 419):
        probe.iloc[i, probe.columns.get_loc("session_vwap")] = 103.0
    options = engine_options("SPY")
    for key in ("open_slip_bps", "close_slip_bps", "stop_slip_bps", "limit_slip_bps"):
        options[key] = 0.0
    protected = actual_trades(run_backtest(example.create_strategies(), probe, 1_000_000, options=options))
    assert len(protected) == 1
    assert (protected[0]["entry_timestamp"].hour, protected[0]["entry_timestamp"].minute) == (10, 0)
    assert (protected[0]["exit_timestamp"].hour, protected[0]["exit_timestamp"].minute) == (10, 30)
    # Execute the ES extension too, including multiplier and per-contract fees.
    futures = data.rename(index={"SPY": "ES"}, level="symbol").copy()
    futures["contract"] = "ESH24"
    future_trades = actual_trades(example.run_example(futures, "ES"))
    assert future_trades
    for trade in future_trades:
        assert trade["shares"] == int(trade["shares"])
        gross = (1 if trade["side"] == "long" else -1) * (trade["exit_price"] - trade["entry_price"]) * trade["shares"] * 50
        fees = trade["entry_commission"] + trade["exit_commission"]
        assert trade["pnl"] == pytest.approx(gross - fees)
        assert trade["entry_commission"] == pytest.approx(trade["shares"] * 7.75)
    rolled = minute_data("ES", days=36)
    rolled.iloc[18 * 390:, rolled.columns.get_loc("contract")] = "ESM24"
    history = example.prepare_data(rolled, "ES")
    assert history.iloc[18 * 390:19 * 390].previous_session_close.isna().all()
    assert history.iloc[19 * 390:33 * 390].noise_leverage.notna().all()
    assert history.iloc[33 * 390:].noise_leverage.notna().all()


def test_noise_band_same_leverage_cap_and_isolated_bad_return():
    spy = minute_data('SPY', days=36)
    for key in ('O', 'H', 'L', 'C'):
        spy[key] = 100 + (spy[key] - 100) * .02
    es = spy.rename(index={'SPY': 'ES'}, level='symbol').copy()
    es['contract'] = 'ESH24'
    # Same normalized price process: instrument economics cannot change signals/cap.
    left = example.prepare_data(spy, 'SPY')
    right = example.prepare_data(es, 'ES')
    pd.testing.assert_series_equal(left.noise_leverage.reset_index(drop=True),
                                   right.noise_leverage.reset_index(drop=True))
    # An explicitly invalid previous close skips its own anchor/return; it must
    # not erase all following 14 sessions' available sizing observations.
    es.iloc[18 * 390:, es.columns.get_loc('contract')] = 'ESM24'
    rolled = example.prepare_data(es, 'ES')
    assert rolled.iloc[19 * 390:20 * 390].noise_leverage.notna().all()


def test_noise_etf_cost_row():
    data = minute_data('SPY', days=20)
    trades = actual_trades(example.run_example(data, etf_cost_bps=.25))
    assert trades
    for t in trades:
        assert t['entry_commission'] == pytest.approx(t['shares']*t['entry_price']*.25/10000)
        assert t['exit_commission'] == pytest.approx(t['shares']*t['exit_price']*.25/10000)


def test_noise_cash_dividend_anchor():
    data = minute_data('SPY', days=20)
    dates = data.index.get_level_values('date')
    day = dates.normalize().unique()[-1]
    mask = dates.normalize() == day
    # A gap down makes yesterday's close the upper anchor. Dividend correction
    # changes that anchor, while sizing continues to use raw daily returns.
    for column in ('O', 'H', 'L', 'C'):
        data.loc[mask, column] -= 10
    raw = example.prepare_data(data)
    data['cash_dividend'] = np.where(mask, 1.0, 0.0)
    adjusted = example.prepare_data(data)
    last = adjusted.index.get_level_values('date').normalize() == day.tz_localize('America/New_York')
    anchor = raw.previous_session_close.loc[last]
    np.testing.assert_allclose(adjusted.upper_band.loc[last],
                               raw.upper_band.loc[last] * (anchor - 1) / anchor)
    pd.testing.assert_series_equal(raw.noise_leverage, adjusted.noise_leverage)
    pd.testing.assert_series_equal(raw.upper_band.loc[~last], adjusted.upper_band.loc[~last])
