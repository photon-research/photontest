from __future__ import annotations

import pandas as pd
from pandas.testing import assert_frame_equal

from photontest.offset_bars import aggregate_offset_daily


OFFSET = -40


def _bars(*, sessions: list[int], symbol: str = "BTCUSDT") -> pd.DataFrame:
    frames = []
    for day, count in enumerate(sessions, start=1):
        timestamps = pd.date_range(
            f"2024-01-{day:02d} 23:20:00+00:00",
            periods=count,
            freq="5min",
        )
        frame = pd.DataFrame(
            {
                "O": range(count),
                "H": range(1, count + 1),
                "L": range(count),
                "C": range(1, count + 1),
                "V": [1.0] * count,
                "symbol": symbol,
            },
            index=timestamps,
        ).set_index("symbol", append=True)
        frame.index.names = ["date", "symbol"]
        frames.append(frame)
    return pd.concat(frames)


def test_partial_final_is_opt_in_and_default_output_is_exactly_unchanged():
    bars = _bars(sessions=[288, 287])

    default = aggregate_offset_daily(bars, OFFSET)
    explicit_default = aggregate_offset_daily(
        bars, OFFSET, include_partial_final=False
    )
    with_partial = aggregate_offset_daily(
        bars, OFFSET, include_partial_final=True
    )

    assert_frame_equal(default, explicit_default)
    assert default.attrs == explicit_default.attrs
    assert list(default["base_bar_count"]) == [288]
    assert list(with_partial["base_bar_count"]) == [288, 287]


def test_only_session_partial_is_retained_when_enabled():
    bars = _bars(sessions=[282], symbol="NEWUSDT")

    result = aggregate_offset_daily(bars, OFFSET, include_partial_final=True)

    assert list(result.index.get_level_values("symbol")) == ["NEWUSDT"]
    assert list(result["base_bar_count"]) == [282]


def test_leading_partial_sessions_remain_dropped_when_final_partial_is_enabled():
    bars = _bars(sessions=[282, 288, 287])

    result = aggregate_offset_daily(bars, OFFSET, include_partial_final=True)

    assert list(result["base_bar_count"]) == [288, 287]
