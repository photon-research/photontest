"""Synthetic timing, sizing and money checks; no vendor data."""
import numpy as np
import pandas as pd
import pytest
from examples.strategy_library.intraday import orb_qqq_nq as example


def minute_data(symbol="QQQ", days=3):
    rows = []
    for k, day in enumerate(pd.bdate_range("2024-01-08", periods=days)):
        dates = pd.date_range(day + pd.Timedelta(hours=9, minutes=30), periods=390, freq="min")
        base = (100.0 if symbol in ("QQQ", "SPY") else 5000.0) * (1 + 0.003 * np.sin(k))
        direction = 1 if k % 2 == 0 else -1
        opens = base + direction * np.arange(390) * 0.01
        close = opens + direction * 0.01
        for i, date in enumerate(dates):
            rows.append((date, symbol, opens[i], max(opens[i], close[i]) + 0.02,
                         min(opens[i], close[i]) - 0.02, close[i], 1000.0, "NQH24" if symbol == "NQ" else "ESH24"))
    data = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V", "contract"])
    return data.set_index(["date", "symbol"])


def actual_trades(results):
    trades = []
    for result in results:
        if result.get("strategy_name") in ("PORTFOLIO", "UNALLOCATED_CASH"):
            continue
        for raw in result.get("trades", []):
            trade = dict(raw)
            dates = result["bar_dates"]
            trade["entry_timestamp"] = dates[trade["entry_date"]]
            trade["exit_timestamp"] = dates[trade["exit_date"]]
            trade["quantity"] = trade["shares"]
            trades.append(trade)
    return sorted(trades, key=lambda t: t["entry_timestamp"])


def test_orb_smoke():
    for symbol in ("QQQ", "NQ"):
        data = minute_data(symbol)
        # Entry-minute stop must work, before a later recovery.
        data.loc[(pd.Timestamp("2024-01-08 09:35"), symbol), "L"] -= 1
        prepared = example.prepare_data(data, symbol)
        assert prepared.iloc[:4].orb_long_stop.isna().all()
        trades = actual_trades(example.run_example(data, symbol))
        assert len(trades) == 3
        assert {trade["side"] for trade in trades} == {"long", "short"}
        for trade in trades:
            entry, exit = pd.Timestamp(trade["entry_timestamp"]), pd.Timestamp(trade["exit_timestamp"])
            assert entry.hour == 9 and entry.minute == 35
            assert entry.date() == exit.date()
            assert trade["quantity"] == int(trade["quantity"])
        assert pd.Timestamp(trades[0]["exit_timestamp"]).minute == 35
        if symbol == "NQ":
            for trade in trades:
                sign = 1 if trade["side"] == "long" else -1
                gross = sign * (trade["exit_price"] - trade["entry_price"]) * trade["quantity"] * 20
                fees = trade["entry_commission"] + trade["exit_commission"]
                assert trade["pnl"] == pytest.approx(gross - fees, abs=0.01)
                assert trade["entry_commission"] == pytest.approx(trade["quantity"] * 6.5)
        # Mixed contracts are excluded before forming the opening range.
        if symbol == "NQ":
            mixed = data.copy()
            mixed.loc[(pd.Timestamp("2024-01-09 12:00"), symbol), "contract"] = "NQM24"
            filtered = example.prepare_data(mixed, symbol)
            assert filtered.attrs["mixed_contract_sessions"] == 1
            assert len(filtered) == 780
    # Future prices cannot influence an earlier completed opening range.
    changed = minute_data()
    changed.iloc[10:, changed.columns.get_loc("H")] += 100
    original = example.prepare_data(minute_data())
    pd.testing.assert_frame_equal(original.iloc[:10], example.prepare_data(changed).iloc[:10])
    boundary = minute_data("NQ")
    boundary.loc[(pd.Timestamp("2024-01-08 15:44"), "NQ"), "L"] -= 20
    boundary.loc[(pd.Timestamp("2024-01-09 15:45"), "NQ"), "H"] += 20
    boundary_trades = actual_trades(example.run_example(boundary, "NQ"))
    assert [t["exit_timestamp"].strftime("%H:%M") for t in boundary_trades] == ["15:44", "15:45", "15:59"]
    for trade, per_contract in zip(boundary_trades, [6.5, 9.0, 9.0]):
        assert trade["exit_commission"] == pytest.approx(trade["shares"] * per_contract)
    dirty = minute_data()
    dirty.loc[(pd.Timestamp("2024-01-09 12:00"), "QQQ"), "L"] = 0
    clean = example.prepare_data(dirty)
    assert clean.attrs["invalid_price_sessions"] == 1
    assert len(clean) == 780
    assert clean.iloc[390:].previous_session_close.isna().all()
    mapped = minute_data("NQ")
    mapped["roll_map_valid"] = 1.0
    mapped.iloc[390:780, mapped.columns.get_loc("roll_map_valid")] = 0.0
    checked = example.prepare_data(mapped, "NQ")
    assert checked.attrs["roll_map_mismatch_sessions"] == 1
    assert len(checked) == 780
    assert checked.iloc[390:].previous_session_close.isna().all()


def test_orb_etf_cost_row():
    data = minute_data()
    data.loc[(pd.Timestamp('2024-01-08 09:35'), 'QQQ'), 'L'] -= 1
    prepared = example.prepare_data(data)
    low = actual_trades(example.run_example(data, etf_cost_bps=.25))
    stress = actual_trades(example.run_example(data, etf_cost_bps=1.))
    assert len(low) == len(stress)
    for a,b in zip(low,stress):
        sign = 1 if a['side']=='long' else -1
        raw = data.loc[(pd.Timestamp(a['entry_timestamp']).tz_localize(None),'QQQ'),'O']
        assert a['entry_price'] == pytest.approx(raw*(1+sign*.25/10000))
        assert b['entry_price'] == pytest.approx(raw*(1+sign*1./10000))
        stamp = pd.Timestamp(a['exit_timestamp'])
        if stamp.minute == 35:
            field = 'orb_long_stop' if sign == 1 else 'orb_short_stop'
            exit_raw = prepared.loc[(stamp, 'QQQ'), field]
        else:
            exit_raw = data.loc[(stamp.tz_localize(None), 'QQQ'), 'C']
        assert a['exit_price'] == pytest.approx(exit_raw*(1-sign*.25/10000))
        assert b['exit_price'] == pytest.approx(exit_raw*(1-sign*1./10000))
    assert low[0]['exit_timestamp'].strftime('%H:%M') == '09:35'
