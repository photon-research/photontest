from __future__ import annotations

import numpy as np
import pandas as pd

import photontest as pt
from photontest.engine.run import run_backtest
from photontest.opening_session_features import build_opening_session_feature_pack
from photontest.shared_cache import SharedDataCache


def _make_intraday_opening_frame(*, sessions: int = 25, final_session_bar_count: int = 3) -> pd.DataFrame:
    days = pd.bdate_range("2026-01-05", periods=sessions, freq="B")
    full_times = ["09:35", "09:40", "09:45"]
    rows: list[dict[str, object]] = []
    symbols = ("ALPHA", "BETA")
    prev_close_by_symbol = {"ALPHA": 100.0, "BETA": 140.0}
    for day_idx, day in enumerate(days):
        session_times = full_times if day_idx < sessions - 1 else full_times[:final_session_bar_count]
        for symbol_idx, symbol in enumerate(symbols):
            prev_close = prev_close_by_symbol[symbol]
            gap = 0.01 + (0.0006 * day_idx) + (0.0015 * symbol_idx)
            session_open = prev_close * (1.0 + gap)
            last_close = prev_close
            for bar_idx, time_text in enumerate(session_times):
                ts = pd.Timestamp(f"{day.date()} {time_text}")
                intraday_gain = (bar_idx + 1) * (0.001 + (0.0001 * day_idx))
                close = session_open * (1.0 + intraday_gain + (0.0002 * symbol_idx))
                open_price = session_open if bar_idx == 0 else session_open * (1.0 + (bar_idx * 0.0005) + (0.0002 * symbol_idx))
                high = max(open_price, close) * 1.001
                low = min(open_price, close) * 0.999
                volume = 900_000 + (25_000 * day_idx) + (60_000 * bar_idx) + (40_000 * symbol_idx)
                rows.append(
                    {
                        "date": ts,
                        "symbol": symbol,
                        "O": open_price,
                        "H": high,
                        "L": low,
                        "C": close,
                        "V": volume,
                    }
                )
                last_close = close
            prev_close_by_symbol[symbol] = last_close
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _cache_and_matrices(df: pd.DataFrame) -> tuple[SharedDataCache, dict[str, np.ndarray]]:
    cache = SharedDataCache.from_df(df)
    matrices = {
        "O": cache.O,
        "H": cache.H,
        "L": cache.L,
        "C": cache.C,
        "V": cache.V,
    }
    matrices.update(cache.extra_matrices or {})
    return cache, matrices


def _strategy(*, entry_setup: str, setup_score: str) -> pt.AdvancedStrategy:
    return pt.AdvancedStrategy(
        name="OpeningWrapperStrategy",
        side="long",
        entry_setup=entry_setup,
        exit_rule="bars_held >= 1",
        setup_score=setup_score,
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )


def test_run_backtest_supports_opening_session_wrappers_in_strategy_fields() -> None:
    df = _make_intraday_opening_frame()
    wrapped = _strategy(
        entry_setup="OpeningReturn(5) > 0 & SameClockRVOL(5) > 0 & SessionBarNum >= 1",
        setup_score="OpeningRangeATR(5)",
    )
    raw = _strategy(
        entry_setup="open_5m_return > 0 & same_clock_rvol_5m > 0 & SessionBarNum >= 1",
        setup_score="or5_range_atr",
    )

    wrapped_result = run_backtest(wrapped, df, options={"timeframe": "5m"})
    raw_result = run_backtest(raw, df, options={"timeframe": "5m"})

    assert len(wrapped_result["trades"]) == len(raw_result["trades"])
    assert wrapped_result["final_equity"] == raw_result["final_equity"]


def test_opening_session_feature_pack_marks_half_day_15m_helpers_missing() -> None:
    df = _make_intraday_opening_frame(final_session_bar_count=2)
    cache, matrices = _cache_and_matrices(df)
    pack = build_opening_session_feature_pack(
        all_dates=cache.all_dates,
        matrices=matrices,
        timeframe="5m",
    )

    last_timestamp = sorted(pd.to_datetime(df.index.get_level_values("date")).unique())[-1]
    last_row = cache.date_to_row[pd.Timestamp(last_timestamp)]
    alpha_col = cache.symbol_to_col["ALPHA"]

    assert np.isfinite(pack.feature_matrices["open_5m_return"][last_row, alpha_col])
    assert np.isfinite(pack.feature_matrices["same_clock_rvol_5m"][last_row, alpha_col])
    assert np.isnan(pack.feature_matrices["open_15m_return"][last_row, alpha_col])
    assert np.isnan(pack.feature_matrices["same_clock_rvol_15m"][last_row, alpha_col])
    assert np.isnan(pack.feature_matrices["or15_range_atr"][last_row, alpha_col])


def test_opening_session_feature_pack_uses_rth_open_when_premarket_bars_exist() -> None:
    df = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-01-05 09:25:00"), "symbol": "ALPHA", "O": 95.0, "H": 96.5, "L": 94.5, "C": 96.0, "V": 1000.0},
            {"date": pd.Timestamp("2026-01-05 09:30:00"), "symbol": "ALPHA", "O": 100.0, "H": 101.5, "L": 99.5, "C": 101.0, "V": 1500.0},
            {"date": pd.Timestamp("2026-01-05 09:35:00"), "symbol": "ALPHA", "O": 101.0, "H": 102.5, "L": 100.5, "C": 102.0, "V": 1800.0},
        ]
    ).set_index(["date", "symbol"]).sort_index()
    cache, matrices = _cache_and_matrices(df)
    pack = build_opening_session_feature_pack(
        all_dates=cache.all_dates,
        matrices=matrices,
        timeframe="5m",
    )

    premarket_row = cache.date_to_row[pd.Timestamp("2026-01-05 09:25:00")]
    open_row = cache.date_to_row[pd.Timestamp("2026-01-05 09:30:00")]
    alpha_col = cache.symbol_to_col["ALPHA"]

    assert np.isnan(pack.feature_matrices["open_5m_return"][premarket_row, alpha_col])
    assert np.isclose(pack.feature_matrices["open_5m_return"][open_row, alpha_col], (101.0 / 100.0) - 1.0)
    assert not np.isclose(pack.feature_matrices["open_5m_return"][open_row, alpha_col], (96.0 / 95.0) - 1.0)


def test_opening_session_feature_pack_uses_first_observed_rth_bar_on_late_open() -> None:
    df = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-01-05 09:25:00"), "symbol": "ALPHA", "O": 95.0, "H": 96.5, "L": 94.5, "C": 96.0, "V": 1000.0},
            {"date": pd.Timestamp("2026-01-05 09:35:00"), "symbol": "ALPHA", "O": 100.0, "H": 101.5, "L": 99.5, "C": 101.0, "V": 1500.0},
            {"date": pd.Timestamp("2026-01-05 09:40:00"), "symbol": "ALPHA", "O": 101.0, "H": 102.0, "L": 100.5, "C": 101.5, "V": 1800.0},
        ]
    ).set_index(["date", "symbol"]).sort_index()
    cache, matrices = _cache_and_matrices(df)
    pack = build_opening_session_feature_pack(
        all_dates=cache.all_dates,
        matrices=matrices,
        timeframe="5m",
    )

    premarket_row = cache.date_to_row[pd.Timestamp("2026-01-05 09:25:00")]
    delayed_open_row = cache.date_to_row[pd.Timestamp("2026-01-05 09:35:00")]
    alpha_col = cache.symbol_to_col["ALPHA"]

    assert np.isnan(pack.feature_matrices["open_5m_return"][premarket_row, alpha_col])
    assert np.isclose(pack.feature_matrices["open_5m_return"][delayed_open_row, alpha_col], (101.0 / 100.0) - 1.0)
    assert np.isnan(pack.feature_matrices["open_15m_return"][delayed_open_row, alpha_col])
    assert np.isnan(pack.feature_matrices["same_clock_rvol_15m"][delayed_open_row, alpha_col])