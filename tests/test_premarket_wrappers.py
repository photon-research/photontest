from __future__ import annotations

import numpy as np
import pandas as pd

import photontest as pt
from photontest.engine.run import run_backtest
from photontest.premarket_features import build_premarket_feature_pack
from photontest.shared_cache import SharedDataCache


def _make_intraday_premarket_frame(
    *,
    sessions: int = 8,
    include_last_day_premarket: bool = True,
    last_day_rth_times: list[str] | None = None,
) -> pd.DataFrame:
    days = pd.bdate_range("2026-01-05", periods=sessions, freq="B")
    premarket_times = ["09:15", "09:20", "09:25"]
    rth_times = ["09:30", "09:35", "09:40"]
    rows: list[dict[str, object]] = []
    prev_close = 100.0
    for day_idx, day in enumerate(days):
        premarket_gap = 0.01 + (0.001 * day_idx)
        premarket_open = prev_close * (1.0 + (premarket_gap * 0.5))
        last_close = prev_close
        day_premarket_times = premarket_times
        if not include_last_day_premarket and day_idx == sessions - 1:
            day_premarket_times = []
        day_rth_times = rth_times if day_idx < sessions - 1 or last_day_rth_times is None else list(last_day_rth_times)
        for bar_idx, time_text in enumerate(day_premarket_times):
            ts = pd.Timestamp(f"{day.date()} {time_text}")
            close = prev_close * (1.0 + premarket_gap + (0.0004 * bar_idx))
            open_price = premarket_open if bar_idx == 0 else last_close
            rows.append(
                {
                    "date": ts,
                    "symbol": "ALPHA",
                    "O": open_price,
                    "H": max(open_price, close) * 1.002,
                    "L": min(open_price, close) * 0.998,
                    "C": close,
                    "V": 120_000 + (20_000 * day_idx) + (30_000 * bar_idx),
                }
            )
            last_close = close
        for bar_idx, time_text in enumerate(day_rth_times):
            ts = pd.Timestamp(f"{day.date()} {time_text}")
            close = last_close * (1.0 + 0.001 + (0.0002 * bar_idx))
            open_price = last_close if bar_idx == 0 else last_close * (1.0 + (0.0001 * bar_idx))
            rows.append(
                {
                    "date": ts,
                    "symbol": "ALPHA",
                    "O": open_price,
                    "H": max(open_price, close) * 1.001,
                    "L": min(open_price, close) * 0.999,
                    "C": close,
                    "V": 220_000 + (25_000 * day_idx) + (35_000 * bar_idx),
                }
            )
            last_close = close
        prev_close = last_close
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
        name="PremarketWrapperStrategy",
        side="long",
        entry_setup=entry_setup,
        exit_rule="bars_held >= 1",
        setup_score=setup_score,
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )


def test_run_backtest_supports_premarket_wrappers_in_strategy_fields() -> None:
    df = _make_intraday_premarket_frame()
    wrapped = _strategy(
        entry_setup="BarTime == 930 & PremarketGap() > 0",
        setup_score="PremarketVWAPDistance()",
    )
    raw = _strategy(
        entry_setup="BarTime == 930 & premarket_gap_pct > 0",
        setup_score="premarket_vwap_distance",
    )

    wrapped_result = run_backtest(
        wrapped,
        df,
        options={"timeframe": "5m", "bars_per_session": 6, "engine": "photon"},
    )
    raw_result = run_backtest(
        raw,
        df,
        options={"timeframe": "5m", "bars_per_session": 6, "engine": "photon"},
    )

    assert len(wrapped_result["trades"]) == len(raw_result["trades"])
    assert wrapped_result["final_equity"] == raw_result["final_equity"]


def test_premarket_feature_pack_marks_missing_premarket_data_as_nan() -> None:
    df = _make_intraday_premarket_frame(include_last_day_premarket=False)
    cache, matrices = _cache_and_matrices(df)
    pack = build_premarket_feature_pack(
        all_dates=cache.all_dates,
        matrices=matrices,
        timeframe="5m",
    )

    last_timestamp = sorted(pd.to_datetime(df.index.get_level_values("date")).unique())[-1]
    last_row = cache.date_to_row[pd.Timestamp(last_timestamp)]
    alpha_col = cache.symbol_to_col["ALPHA"]

    assert np.isnan(pack.feature_matrices["premarket_gap_pct"][last_row, alpha_col])
    assert np.isnan(pack.feature_matrices["premarket_vwap_distance"][last_row, alpha_col])


def test_premarket_feature_pack_preserves_freeze_semantics_across_dst() -> None:
    rows: list[dict[str, object]] = []
    for day_text, prev_close in (("2024-03-08", 100.0), ("2024-03-11", 102.0)):
        for time_text, close, volume in (
            ("09:15", prev_close * 1.01, 120_000.0),
            ("09:20", prev_close * 1.012, 140_000.0),
            ("09:25", prev_close * 1.014, 160_000.0),
            ("09:30", prev_close * 1.015, 220_000.0),
        ):
            ts = pd.Timestamp(f"{day_text} {time_text}").tz_localize("America/New_York")
            open_price = close / 1.001
            rows.append(
                {
                    "date": ts,
                    "symbol": "ALPHA",
                    "O": open_price,
                    "H": max(open_price, close) * 1.001,
                    "L": min(open_price, close) * 0.999,
                    "C": close,
                    "V": volume,
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    cache, matrices = _cache_and_matrices(df)
    pack = build_premarket_feature_pack(
        all_dates=cache.all_dates,
        matrices=matrices,
        timeframe="5m",
    )

    second_freeze_row = int(pack.freeze_rows[1])
    alpha_col = cache.symbol_to_col["ALPHA"]

    assert pd.Timestamp(cache.all_dates[second_freeze_row]).isoformat() == "2024-03-11T09:25:00-04:00"
    assert np.isfinite(pack.feature_matrices["premarket_gap_pct"][second_freeze_row, alpha_col])


def test_premarket_feature_pack_stays_stable_when_regular_session_is_shortened() -> None:
    df = _make_intraday_premarket_frame(last_day_rth_times=["09:30"])
    cache, matrices = _cache_and_matrices(df)
    pack = build_premarket_feature_pack(
        all_dates=cache.all_dates,
        matrices=matrices,
        timeframe="5m",
    )

    last_timestamp = sorted(pd.to_datetime(df.index.get_level_values("date")).unique())[-1]
    last_row = cache.date_to_row[pd.Timestamp(last_timestamp)]
    alpha_col = cache.symbol_to_col["ALPHA"]

    assert np.isfinite(pack.feature_matrices["premarket_gap_pct"][last_row, alpha_col])
    assert np.isfinite(pack.feature_matrices["premarket_vwap_distance"][last_row, alpha_col])