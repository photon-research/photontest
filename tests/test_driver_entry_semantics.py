from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.driver_fill_math import build_trigger_equivalence_context
from photontest.engine.driver_entry_semantics import (
    entry_fill_class_priority,
    entry_time_allows_working_orders,
    pending_entry_latency_blocked,
    resolve_market_entry,
    resolve_scheduled_order_price_anchor,
    resolve_stop_limit_entry,
)


def test_entry_time_allows_working_orders_only_for_absent_or_intraday_modes():
    assert entry_time_allows_working_orders(None) is True
    assert entry_time_allows_working_orders("intraday") is True
    assert entry_time_allows_working_orders("this_close") is False
    assert entry_time_allows_working_orders("next_open") is False
    assert entry_time_allows_working_orders("next_close") is False
    assert entry_time_allows_working_orders("unsupported") is False


def test_entry_fill_class_priority_orders_open_intraday_close_then_unknown():
    assert entry_fill_class_priority("open") == 0
    assert entry_fill_class_priority("intraday") == 1
    assert entry_fill_class_priority("close") == 2
    assert entry_fill_class_priority("unsupported") == 99


def test_resolve_market_entry_maps_explicit_modes_to_open_or_close():
    assert resolve_market_entry(
        entry_time_mode="intraday",
        open_price=101.0,
        close_price=102.0,
        price_on_market="close",
    ) == (101.0, "market", "open")
    assert resolve_market_entry(
        entry_time_mode="next_open",
        open_price=101.0,
        close_price=102.0,
        price_on_market="close",
    ) == (101.0, "market", "open")
    assert resolve_market_entry(
        entry_time_mode="this_close",
        open_price=101.0,
        close_price=102.0,
        price_on_market="open",
    ) == (102.0, "market", "close")
    assert resolve_market_entry(
        entry_time_mode="next_close",
        open_price=101.0,
        close_price=102.0,
        price_on_market="open",
    ) == (102.0, "market", "close")


def test_resolve_market_entry_falls_back_to_price_on_market_for_omitted_modes():
    assert resolve_market_entry(
        entry_time_mode=None,
        open_price=101.0,
        close_price=102.0,
        price_on_market="open",
    ) == (101.0, "market", "open")
    assert resolve_market_entry(
        entry_time_mode=None,
        open_price=101.0,
        close_price=102.0,
        price_on_market="close",
    ) == (102.0, "market", "close")


def test_resolve_scheduled_order_price_anchor_prefers_limit_then_stop_prices():
    kwargs = {"side": 1, "price_round_step_ge1": 0.05, "price_round_step_lt1": 0.01}

    assert (
        resolve_scheduled_order_price_anchor(
            entry_limit_price=100.023,
            entry_stop_price=101.023,
            order_bar_price=99.0,
            fallback_price=98.0,
            **kwargs,
        )
        == 100.0
    )
    assert resolve_scheduled_order_price_anchor(
        entry_limit_price=float("nan"),
        entry_stop_price=101.023,
        order_bar_price=99.0,
        fallback_price=98.0,
        **kwargs,
    ) == pytest.approx(101.05)


def test_resolve_scheduled_order_price_anchor_uses_valid_order_bar_then_fallback():
    kwargs = {"side": -1, "price_round_step_ge1": 0.05, "price_round_step_lt1": 0.01}

    assert (
        resolve_scheduled_order_price_anchor(
            entry_limit_price=float("nan"),
            entry_stop_price=float("nan"),
            order_bar_price=103.0,
            fallback_price=98.0,
            **kwargs,
        )
        == 103.0
    )
    assert (
        resolve_scheduled_order_price_anchor(
            entry_limit_price=float("nan"),
            entry_stop_price=float("nan"),
            order_bar_price=0.0,
            fallback_price=98.0,
            **kwargs,
        )
        == 98.0
    )


def test_resolve_stop_limit_entry_close_modes_use_close_price_and_stop_precedence():
    assert resolve_stop_limit_entry(
        side=1,
        stop_price=100.0,
        limit_price=102.0,
        limit_extra=0.0,
        open_price=99.0,
        high_price=105.0,
        low_price=98.0,
        close_price=101.0,
        entry_time_mode="this_close",
        price_round_step_ge1=0.0,
        price_round_step_lt1=0.0,
    ) == (101.0, "stop", "close")


def test_resolve_stop_limit_entry_next_open_ignores_intraday_touch():
    assert resolve_stop_limit_entry(
        side=1,
        stop_price=float("nan"),
        limit_price=100.0,
        limit_extra=0.0,
        open_price=101.0,
        high_price=105.0,
        low_price=99.0,
        close_price=100.0,
        entry_time_mode="next_open",
        price_round_step_ge1=0.0,
        price_round_step_lt1=0.0,
    ) == (None, None, None)


def test_resolve_stop_limit_entry_intraday_stop_uses_open_when_gap_crossed_else_stop_price():
    kwargs = {
        "side": 1,
        "limit_price": float("nan"),
        "limit_extra": 0.0,
        "close_price": 100.0,
        "entry_time_mode": None,
        "price_round_step_ge1": 0.05,
        "price_round_step_lt1": 0.01,
    }

    assert resolve_stop_limit_entry(
        stop_price=100.023,
        open_price=100.10,
        high_price=101.0,
        low_price=99.0,
        **kwargs,
    ) == (100.10, "stop", "open")
    assert resolve_stop_limit_entry(
        stop_price=100.023,
        open_price=99.0,
        high_price=101.0,
        low_price=98.0,
        **kwargs,
    ) == (pytest.approx(100.05), "stop", "intraday")


def test_resolve_stop_limit_entry_never_rounds_market_to_tick_grid():
    base_kwargs = {
        "limit_extra": 0.0,
        "close_price": 1.0,
        "entry_time_mode": None,
        "price_round_step_ge1": 0.0,
        "price_round_step_lt1": 0.0,
    }

    assert resolve_stop_limit_entry(
        side=1,
        stop_price=float("nan"),
        limit_price=0.1515,
        open_price=0.16,
        high_price=0.17,
        low_price=float(np.float32(0.1515)),
        **base_kwargs,
    ) == (None, None, None)
    assert resolve_stop_limit_entry(
        side=-1,
        stop_price=0.1884,
        limit_price=float("nan"),
        open_price=0.19,
        high_price=0.20,
        low_price=float(np.float32(0.1884)),
        **base_kwargs,
    ) == (None, None, None)
    assert resolve_stop_limit_entry(
        side=1,
        stop_price=3.34,
        limit_price=float("nan"),
        open_price=3.30,
        high_price=float(np.float32(3.34)),
        low_price=3.20,
        **base_kwargs,
    ) == (None, None, None)
    assert resolve_stop_limit_entry(
        side=-1,
        stop_price=1.8199999540229328,
        limit_price=float("nan"),
        open_price=1.9390000104904175,
        high_price=1.9459999799728394,
        low_price=float(np.float32(1.82)),
        **base_kwargs,
    ) == (None, None, None)


def test_resolve_stop_limit_entry_accepts_proven_float32_source_touch() -> None:
    raw_order = 0.0031326276002801023
    step = float(np.float32(0.000001))
    trigger = float(np.round(raw_order / step) * step)
    context = build_trigger_equivalence_context(
        source_id="m40-csv",
        source_dtype="float32",
        symbol_index=16,
        bar_index=96,
        stop_trigger=float("nan"),
        limit_trigger=trigger,
        raw_stop_price=float("nan"),
        raw_limit_price=raw_order,
        explicit_tick_step=step,
        open_price=0.003242,
        high_price=0.003274,
        low_price=float(np.float32(0.003133)),
        close_price=0.003158,
    )
    assert context is not None
    assert resolve_stop_limit_entry(
        side=1,
        stop_price=float("nan"),
        limit_price=trigger,
        limit_extra=0.0,
        open_price=0.003242,
        high_price=0.003274,
        low_price=float(np.float32(0.003133)),
        close_price=0.003158,
        entry_time_mode=None,
        price_round_step_ge1=0.0,
        price_round_step_lt1=0.0,
        equivalence_context=context,
    ) == (pytest.approx(trigger), "limit", "intraday")


def test_resolve_stop_limit_entry_rejects_off_grid_market_with_context() -> None:
    context = build_trigger_equivalence_context(
        source_id="synthetic",
        source_dtype="float32",
        symbol_index=0,
        bar_index=0,
        stop_trigger=float("nan"),
        limit_trigger=100.0,
        raw_stop_price=float("nan"),
        raw_limit_price=100.2,
        explicit_tick_step=1.0,
        open_price=101.0,
        high_price=101.0,
        low_price=float(np.float32(100.49)),
        close_price=101.0,
    )
    assert context is not None
    assert resolve_stop_limit_entry(
        side=1,
        stop_price=float("nan"),
        limit_price=100.0,
        limit_extra=0.0,
        open_price=101.0,
        high_price=101.0,
        low_price=float(np.float32(100.49)),
        close_price=101.0,
        entry_time_mode=None,
        price_round_step_ge1=0.0,
        price_round_step_lt1=0.0,
        equivalence_context=context,
    ) == (None, None, None)


def test_resolve_stop_limit_entry_strict_touch_skips_equivalence_context() -> None:
    class _UnexpectedContext:
        def token_for(self, **kwargs):
            raise AssertionError("strict qualification must not inspect proof context")

    assert resolve_stop_limit_entry(
        side=1,
        stop_price=float("nan"),
        limit_price=100.0,
        limit_extra=0.0,
        open_price=99.0,
        high_price=101.0,
        low_price=98.0,
        close_price=100.0,
        entry_time_mode="next_open",
        price_round_step_ge1=0.0,
        price_round_step_lt1=0.0,
        equivalence_context=_UnexpectedContext(),  # type: ignore[arg-type]
    ) == (99.0, "limit", "open")


def test_equivalence_proof_does_not_apply_to_limit_extra_adjusted_trigger() -> None:
    base_trigger = 0.1516
    low = float(np.float32(0.1515))
    context = build_trigger_equivalence_context(
        source_id="synthetic-float32",
        source_dtype="float32",
        symbol_index=0,
        bar_index=0,
        stop_trigger=float("nan"),
        limit_trigger=base_trigger,
        raw_stop_price=float("nan"),
        raw_limit_price=float(np.float32(base_trigger)),
        explicit_tick_step=0.0,
        open_price=0.2,
        high_price=0.2,
        low_price=low,
        close_price=0.2,
    )
    assert context is not None
    assert resolve_stop_limit_entry(
        side=1,
        stop_price=float("nan"),
        limit_price=base_trigger,
        limit_extra=0.0001,
        open_price=0.2,
        high_price=0.2,
        low_price=low,
        close_price=0.2,
        entry_time_mode=None,
        price_round_step_ge1=0.0,
        price_round_step_lt1=0.0,
        equivalence_context=context,
    ) == (None, None, None)


def test_proven_stop_boundary_triggers_and_a_lower_limit_leaves_the_stop_limit_unfilled() -> None:
    """The float32 high equals the stop (the proven equivalence): a stop alone fills there.
    With a limit below the stop the stop-limit order would need the bar's path after the
    trigger, which native RealTest skips as ambiguous (sl_long_limit_below_stop 52a0e99c)."""
    stop_trigger = 3.34
    observed_high = float(np.float32(stop_trigger))
    context = build_trigger_equivalence_context(
        source_id="synthetic-float32",
        source_dtype="float32",
        symbol_index=0,
        bar_index=0,
        stop_trigger=stop_trigger,
        limit_trigger=3.30,
        raw_stop_price=observed_high,
        raw_limit_price=3.30,
        explicit_tick_step=0.0,
        open_price=3.32,
        high_price=observed_high,
        low_price=3.29,
        close_price=3.32,
    )
    assert context is not None
    kwargs = dict(
        side=1,
        stop_price=stop_trigger,
        limit_extra=0.0,
        open_price=3.32,
        high_price=observed_high,
        low_price=3.29,
        close_price=3.32,
        entry_time_mode=None,
        price_round_step_ge1=0.0,
        price_round_step_lt1=0.0,
        equivalence_context=context,
    )
    assert resolve_stop_limit_entry(limit_price=float("nan"), **kwargs) == (stop_trigger, "stop", "intraday")
    assert resolve_stop_limit_entry(limit_price=3.30, **kwargs) == (None, None, None)


def test_resolve_stop_limit_entry_limit_extra_requires_beyond_touch_and_is_symmetric():
    base_kwargs = {
        "stop_price": float("nan"),
        "open_price": 101.0,
        "close_price": 100.0,
        "entry_time_mode": None,
        "price_round_step_ge1": 0.0,
        "price_round_step_lt1": 0.0,
    }

    assert resolve_stop_limit_entry(
        side=1,
        limit_price=100.0,
        limit_extra=0.25,
        high_price=102.0,
        low_price=99.80,
        **base_kwargs,
    ) == (None, None, None)
    assert resolve_stop_limit_entry(
        side=1,
        limit_price=100.0,
        limit_extra=0.25,
        high_price=102.0,
        low_price=99.75,
        **base_kwargs,
    ) == (100.0, "limit", "intraday")
    assert resolve_stop_limit_entry(
        side=-1,
        limit_price=100.0,
        limit_extra=0.25,
        open_price=99.0,
        high_price=100.25,
        low_price=98.0,
        stop_price=float("nan"),
        close_price=100.0,
        entry_time_mode=None,
        price_round_step_ge1=0.0,
        price_round_step_lt1=0.0,
    ) == (100.0, "limit", "intraday")


def test_pending_entry_latency_allows_spill_remainders_without_rewaiting():
    assert (
        pending_entry_latency_blocked(
            volume_spill_enabled=True,
            pending_unfilled_qty=1.5,
            was_pending_at_bar_start=False,
            pending_age=1,
            fill_latency_bars=3,
        )
        is False
    )


def test_pending_entry_latency_blocks_new_orders_and_young_existing_orders():
    assert (
        pending_entry_latency_blocked(
            volume_spill_enabled=False,
            pending_unfilled_qty=0.0,
            was_pending_at_bar_start=False,
            pending_age=10,
            fill_latency_bars=3,
        )
        is True
    )
    assert (
        pending_entry_latency_blocked(
            volume_spill_enabled=False,
            pending_unfilled_qty=0.0,
            was_pending_at_bar_start=True,
            pending_age=2,
            fill_latency_bars=3,
        )
        is True
    )


def test_pending_entry_latency_unblocks_when_age_reaches_latency():
    assert (
        pending_entry_latency_blocked(
            volume_spill_enabled=False,
            pending_unfilled_qty=0.0,
            was_pending_at_bar_start=True,
            pending_age=3,
            fill_latency_bars=3,
        )
        is False
    )
