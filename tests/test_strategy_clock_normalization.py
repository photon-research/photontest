from __future__ import annotations

import pytest

from photontest.engine.strategy_clock import (
    normalize_decision_timeframe,
    resolve_strategy_timeframe,
    validate_timeframe_hierarchy,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1m", "1m"),
        ("m1", "1m"),
        ("2m", "2m"),
        ("m2", "2m"),
        ("5m", "5m"),
        ("m5", "5m"),
        ("10m", "10m"),
        ("15m", "15m"),
        ("m15", "15m"),
        ("20m", "20m"),
        ("30m", "30m"),
        ("m30", "30m"),
        ("1h", "1h"),
        ("h1", "1h"),
        ("hourly", "1h"),
        ("4h", "4h"),
        ("h4", "4h"),
        ("8h", "8h"),
        ("1d", "1d"),
        ("d1", "1d"),
        ("D", "1d"),
        ("daily", "1d"),
        ("1w", "1w"),
        ("w1", "1w"),
        ("weekly", "1w"),
        ("1mo", "1mo"),
        ("mo", "1mo"),
        ("monthly", "1mo"),
    ],
)
def test_normalize_decision_timeframe_returns_one_canonical_code(raw, expected):
    """Explicit decision clocks use canonical duration codes, including 2m."""
    assert normalize_decision_timeframe(raw) == expected


def test_normalize_decision_timeframe_preserves_absent_override():
    """None means no selected override and is distinct from an explicit daily code."""
    assert normalize_decision_timeframe(None) is None
    assert normalize_decision_timeframe("1d") == "1d"


@pytest.mark.parametrize("raw", ["", "   ", "quarterly", "yearly", "3m", "m3", 1, True])
def test_normalize_decision_timeframe_rejects_explicit_non_codes(raw):
    with pytest.raises(ValueError, match="decision_timeframe"):
        normalize_decision_timeframe(raw)


@pytest.mark.parametrize(
    ("raw", "bar_size"),
    [("1h", "weekly"), ("1d", "monthly"), ("1mo", "weekly"), ("1w", "monthly")],
)
def test_normalize_decision_timeframe_rejects_conflict_with_non_default_bar_size(raw, bar_size):
    with pytest.raises(ValueError, match="conflicts.*bar_size"):
        normalize_decision_timeframe(raw, bar_size=bar_size)


@pytest.mark.parametrize(
    ("raw", "bar_size", "expected"),
    [("1w", "weekly", "1w"), ("weekly", "weekly", "1w"),
     ("1mo", "monthly", "1mo"), ("monthly", "monthly", "1mo")],
)
def test_normalize_decision_timeframe_allows_equal_non_default_legacy_clock(
    raw, bar_size, expected
):
    assert normalize_decision_timeframe(raw, bar_size=bar_size) == expected


def test_resolve_strategy_timeframe_daily_is_a_daily_clock_and_unset_inherits_base():
    # L4.3 (2026-11-17): bar_size daily means Daily; only an unset bar_size takes the data's timeframe.
    assert resolve_strategy_timeframe("daily", None, base_timeframe="1h") == "1d"
    assert resolve_strategy_timeframe(None, None, base_timeframe="1h") == "1h"
    with pytest.raises(ValueError, match="conflicts with bar_size 'daily'"):
        resolve_strategy_timeframe("daily", "1h", base_timeframe="1d")


@pytest.mark.parametrize(
    ("bar_size", "base_timeframe", "expected"),
    [(None, "5m", "5m"), ("weekly", "1h", "1w"), ("monthly", "1h", "1mo")],
)
def test_resolve_strategy_timeframe_preserves_non_daily_legacy_meaning(
    bar_size, base_timeframe, expected
):
    assert resolve_strategy_timeframe(
        bar_size, None, base_timeframe=base_timeframe
    ) == expected


@pytest.mark.parametrize(
    ("bar_size", "decision_timeframe", "base_timeframe", "expected"),
    [(None, "1h", "1d", "1h"), ("weekly", "1w", "1h", "1w"),
     ("monthly", "monthly", "1h", "1mo"), ("daily", "daily", "1h", "1d")],
)
def test_resolve_strategy_timeframe_uses_explicit_decision_override(
    bar_size, decision_timeframe, base_timeframe, expected
):
    assert resolve_strategy_timeframe(
        bar_size, decision_timeframe, base_timeframe=base_timeframe
    ) == expected


@pytest.mark.parametrize("base_timeframe", [None, "", " ", "quarterly", "yearly", 1, True])
def test_resolve_strategy_timeframe_rejects_invalid_base_timeframe(base_timeframe):
    with pytest.raises(ValueError, match="base_timeframe"):
        resolve_strategy_timeframe("daily", None, base_timeframe=base_timeframe)


@pytest.mark.parametrize("bar_size", ["weekly", "monthly"])
def test_resolve_strategy_timeframe_validates_base_even_when_legacy_clock_is_retained(
    bar_size,
):
    with pytest.raises(ValueError, match="base_timeframe"):
        resolve_strategy_timeframe(bar_size, None, base_timeframe="quarterly")


def test_resolve_strategy_timeframe_rejects_explicit_conflict():
    with pytest.raises(ValueError, match="conflicts.*bar_size"):
        resolve_strategy_timeframe("weekly", "1h", base_timeframe="1h")


@pytest.mark.parametrize(
    ("source", "test", "strategy", "expected"),
    [
        ("m15", "1h", "1d", ("15m", "1h", "1d")),
        ("1m", "5m", "15m", ("1m", "5m", "15m")),
        ("1h", "1d", "1w", ("1h", "1d", "1w")),
        ("8h", "1d", "1d", ("8h", "1d", "1d")),
        ("daily", "weekly", "weekly", ("1d", "1w", "1w")),
        ("1d", "1mo", "1mo", ("1d", "1mo", "1mo")),
        ("5m", "20m", "1h", ("5m", "20m", "1h")),
        ("1d", "1d", "1w", ("1d", "1d", "1w")),
        ("1d", "1d", "1mo", ("1d", "1d", "1mo")),
    ],
)
def test_validate_timeframe_hierarchy_normalizes_and_accepts_supported_paths(
    source, test, strategy, expected
):
    assert validate_timeframe_hierarchy(source, test, strategy) == expected


@pytest.mark.parametrize(
    ("source", "test", "strategy", "reason"),
    [
        ("2m", "5m", "5m", "integer multiple"),
        ("2m", "10m", "15m", "integer multiple"),
        ("1d", "1h", "1h", "calendar source"),
        ("1w", "1d", "1d", "coarser"),
        ("1w", "1mo", "1mo", "calendar boundaries"),
        ("1h", "30m", "30m", "coarser"),
        ("5m", "20m", "15m", "coarser"),
        ("1h", "1d", "1h", "calendar source"),
        ("5m", "20m", "30m", "integer multiple"),
        ("1d", "1w", "1mo", "must match test_timeframe"),
        ("1d", "1mo", "1w", "must match test_timeframe"),
    ],
)
def test_validate_timeframe_hierarchy_rejects_unsupported_paths(
    source, test, strategy, reason
):
    with pytest.raises(ValueError, match=reason):
        validate_timeframe_hierarchy(source, test, strategy)


@pytest.mark.parametrize("values", [("1m", "1h", "quarterly"), (1, "1h", "1d"), ("1m", True, "1d")])
def test_validate_timeframe_hierarchy_rejects_unknown_or_non_code_inputs(values):
    with pytest.raises(ValueError):
        validate_timeframe_hierarchy(*values)
