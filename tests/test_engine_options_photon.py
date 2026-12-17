from __future__ import annotations

import pytest

from photontest.engine.options import (
    resolve_cache_build_options,
    validate_photon_options,
)


def test_photon_options_strict_rejects_unknown_keys():
    with pytest.raises(ValueError):
        validate_photon_options({"engine": "photon", "ambiguty": "stop"}, strict=True)


def test_photon_options_entry_order_days_allows_zero():
    out = validate_photon_options({"engine": "photon", "entry_order_days": 0}, strict=True)
    assert out["entry_order_days"] == 0


def test_photon_options_accepts_setupskip_prev_close_equity():
    out = validate_photon_options(
        {"engine": "photon", "setupskip_uses_prev_close_equity": True},
        strict=True,
    )
    assert out["setupskip_uses_prev_close_equity"] is True


def test_photon_options_selector_mode_allows_turns():
    out = validate_photon_options({"engine": "photon", "selector_mode": "turns"}, strict=True)
    assert out["selector_mode"] == "turns"


def test_photon_options_rt_rank_mode_choices():
    assert validate_photon_options({"engine": "photon", "rt_rank_mode": "default"}, strict=True)["rt_rank_mode"] == "default"
    assert validate_photon_options({"engine": "photon", "rt_rank_mode": "realtest"}, strict=True)["rt_rank_mode"] == "realtest"


def test_photon_options_exit_order_expr_timing_defaults_to_prior_bar():
    assert validate_photon_options({})["exit_order_expr_timing"] == "prior_bar"


def test_photon_options_exit_order_expr_timing_honors_prior_bar_and_refuses_current_bar():
    assert validate_photon_options({"exit_order_expr_timing": "prior_bar"}, strict=True)[
        "exit_order_expr_timing"
    ] == "prior_bar"
    # Wave Q4: current_bar levels read the bar they trade in (look-ahead).
    with pytest.raises(ValueError, match="exit_order_expr_timing='current_bar'"):
        validate_photon_options({"exit_order_expr_timing": "current_bar"}, strict=True)


def test_photon_options_exit_order_expr_timing_strict_rejects_invalid():
    with pytest.raises(ValueError, match="exit_order_expr_timing"):
        validate_photon_options({"exit_order_expr_timing": "same_bar"}, strict=True)


def test_photon_options_exit_order_expr_timing_non_strict_falls_back_to_prior_bar():
    assert validate_photon_options({"exit_order_expr_timing": "same_bar"})[
        "exit_order_expr_timing"
    ] == "prior_bar"


def test_photon_options_accept_library_data_block_keys():
    out = validate_photon_options(
        {
            "engine": "photon",
            "parameters": {"vp": 30},
            "use_library_data_block": True,
        },
        strict=True,
    )
    assert out["parameters"] == {"vp": 30}
    assert out["use_library_data_block"] is True
    assert "use_legacy_helpers" not in out


def test_photon_options_quantity_expr_timing_defaults_to_setup_bar():
    out = validate_photon_options({"engine": "photon"}, strict=True)
    assert out["entry_quantity_expr_timing"] == "setup_bar"


@pytest.mark.parametrize("profile", ["full_rt_compatibility", "use_library_data_block"])
def test_photon_options_realtest_profiles_default_quantity_expr_timing_to_setup_bar(profile):
    # RealTest sizes entries from the setup bar (guide: Quantity uses EntrySetup's bar).
    out = validate_photon_options({"engine": "photon", profile: True}, strict=True)
    assert out["entry_quantity_expr_timing"] == "setup_bar"


def test_photon_options_accept_fill_bar_quantity_expr_timing():
    # Wave D5: fill_bar is checked per strategy at compile time (a formula reading the fill bar's
    # high, low, close or volume is refused there; tests/test_wave_d_misc.py), not refused outright.
    out = validate_photon_options(
        {"engine": "photon", "entry_quantity_expr_timing": "fill_bar"},
        strict=True,
    )
    assert out["entry_quantity_expr_timing"] == "fill_bar"


def test_photon_options_rejects_invalid_quantity_expr_timing():
    with pytest.raises(ValueError):
        validate_photon_options(
            {"engine": "photon", "entry_quantity_expr_timing": "tomorrow"},
            strict=True,
        )


def test_photon_options_accept_allocator_trace_diagnostics():
    out = validate_photon_options(
        {
            "engine": "photon",
            "allocator_trace_fields": ["C", "EntrySetup"],
            "allocator_trace_expressions": {"ma2": "MA(C, 2)"},
        },
        strict=True,
    )
    assert out["allocator_trace_fields"] == ["C", "EntrySetup"]
    assert out["allocator_trace_expressions"] == {"ma2": "MA(C, 2)"}


def test_photon_options_accept_feature_provider_keys():
    out = validate_photon_options(
        {
            "engine": "photon",
            "feature_providers": [
                {
                    "path": "tests.feature_provider_helpers:build_quality_provider",
                    "config": {"multiplier": 2.0},
                }
            ],
            "custom_matrices": ["tests.feature_provider_helpers:legacy_quality_matrix"],
        },
        strict=True,
    )
    assert out["feature_providers"][0]["path"] == "tests.feature_provider_helpers:build_quality_provider"
    assert out["custom_matrices"] == ["tests.feature_provider_helpers:legacy_quality_matrix"]


def test_photon_options_accept_event_realism_keys():
    out = validate_photon_options(
        {
            "engine": "photon",
            "event_realism": True,
            "event_realism_ambiguity_mode": "stop",
            "event_realism_spread_slippage_factor": 0.75,
            "event_realism_participation_bps": 40.0,
        },
        strict=True,
    )

    assert out["event_realism"] is True
    assert out["event_realism_ambiguity_mode"] == "stop"
    assert out["event_realism_spread_slippage_factor"] == 0.75
    assert out["event_realism_participation_bps"] == 40.0




def test_photon_options_accept_phase_timing_path_key():
    out = validate_photon_options(
        {
            "engine": "photon",
            "phase_timing_path": "phase_timing.json",
            "phase_timing_bar_interval": 1,
            "phase_timing_flush_policy": "final",
            "simulation_subphase_timing": True,
            "runtime_path_counters": True,
        },
        strict=True,
    )

    assert out["phase_timing_path"] == "phase_timing.json"
    assert out["phase_timing_bar_interval"] == 1
    assert out["phase_timing_flush_policy"] == "final"
    assert out["simulation_subphase_timing"] is True
    assert out["runtime_path_counters"] is True




def test_photon_options_validate_realtest_adx_seed_mode() -> None:
    assert validate_photon_options(
        {"engine": "photon", "rt_adx_seed_mode": "realtest"}, strict=True
    )["rt_adx_seed_mode"] == "realtest"
    with pytest.raises(ValueError, match="rt_adx_seed_mode"):
        validate_photon_options(
            {"engine": "photon", "rt_adx_seed_mode": "approximate"}, strict=True
        )














@pytest.mark.parametrize(
    "options",
    [
        {"realtest_allocator_impl": "sparse_compiled"},
        {"realtest_setupskip_guard_impl": "typed_compiled"},
        {"realtest_direct_sizing_impl": "compiled"},
        {"realtest_fast_profile": "future_fast_lane"},
        {"realtest_fast_path_trace_policy": "fast_equivalent"},
        {"realtest_fast_path_shadow_sample": -1},
        {"realtest_reentry_precheck": "sometimes"},
        {"realtest_fast_path_fail_on_shadow_mismatch": "sometimes"},
    ],
)
def test_photon_options_reject_invalid_fast_allocator_scaffolding_values(options):
    with pytest.raises((TypeError, ValueError)):
        validate_photon_options({"engine": "photon", **options}, strict=True)










@pytest.mark.parametrize("key", ["with_realtest_helpers", "use_legacy_helpers"])
def test_legacy_helper_options_are_removed(key) -> None:
    # 2026-11-16: the legacy helper layer overwrote a strategy's own CanTrade; turning it on is an error.
    with pytest.raises(ValueError, match="removed with the legacy RealTest helpers"):
        validate_photon_options({"engine": "photon", key: True}, strict=True)
    out = validate_photon_options({"engine": "photon", key: False, "rt_quantity_index_policy": "tradable_universe"},
                                  strict=True)
    assert key not in out and "rt_quantity_index_policy" not in out


@pytest.mark.parametrize(
    ("allocator_mode", "expected_selector_mode"),
    [
        ("fast", "sequential"),
        ("realtest", "realtest"),
    ],
)
def test_photon_options_maps_allocator_mode_to_selector_mode(allocator_mode, expected_selector_mode):
    out = validate_photon_options({"engine": "photon", "allocator_mode": allocator_mode}, strict=True)
    assert out["selector_mode"] == expected_selector_mode


def test_photon_options_does_not_override_explicit_selector_mode():
    out = validate_photon_options(
        {"engine": "photon", "allocator_mode": "realtest", "selector_mode": "turns"},
        strict=True,
    )
    assert out["selector_mode"] == "turns"
    # an explicit setting is not switched by the bundle, so the bundle record leaves it out
    assert "selector_mode" not in out["realtest_bundle"]


@pytest.mark.parametrize("old", ["realtest_like", "realtest_like_v2", "realtest_like_experimental"])
def test_old_allocator_mode_spellings_are_an_error_naming_realtest(old):
    with pytest.raises(ValueError, match="use 'allocator_mode=realtest'"):
        validate_photon_options({"engine": "photon", "allocator_mode": old})
    # callers that bypass validation (compiler, Rust glue) refuse them too
    from photontest.engine.compiler import _use_realtest_entry_time_defaults
    with pytest.raises(ValueError, match="use 'realtest'"):
        _use_realtest_entry_time_defaults({"allocator_mode": old})


def test_realtest_allocator_bundle_is_listed_in_resolved_options():
    out = validate_photon_options({"engine": "photon", "allocator_mode": "realtest"}, strict=True)
    assert out["realtest_bundle"] == {
        "switched_by": "allocator_mode=realtest",
        "allow_multi_strategy_same_symbol": True,
        "entry_time_default": "next_open market, intraday limit/stop",
        "entry_order_price_requires_full_lookback": False,
        "selector_mode": "realtest",
    }
    assert out["selector_mode"] == "realtest" and out["allow_multi_strategy_same_symbol"] is True
    # explicit settings win and drop out of the record; a resolved record passed back in is recomputed
    again = validate_photon_options({**out, "allow_multi_strategy_same_symbol": False})
    assert again["allow_multi_strategy_same_symbol"] is False
    assert "allow_multi_strategy_same_symbol" not in again["realtest_bundle"]
    full_rt = validate_photon_options({"engine": "photon", "full_rt_compatibility": True})
    assert full_rt["realtest_bundle"]["switched_by"] == "full_rt_compatibility"
    assert "selector_mode" not in full_rt["realtest_bundle"]
    assert "realtest_bundle" not in validate_photon_options({"engine": "photon", "allocator_mode": "fast"})


def test_resolve_cache_build_options_defaults_to_strict_validation_warn_symbol_skip():
    """P1.4: native/live default validation_mode is 'strict' (fail-closed);
    symbol_skip_mode stays 'warn'."""
    out = resolve_cache_build_options({})
    assert out["validation_mode"] == "strict"
    assert out["symbol_skip_mode"] == "warn"
    assert out["symbol_skip_threshold"] is None
    assert out["max_skipped_symbols"] is None


def test_resolve_cache_build_options_respects_explicit_modes():
    out = resolve_cache_build_options(
        {
            "data_validation_mode": "warn",
            "symbol_skip_mode": "off",
            "symbol_skip_threshold": 0.25,
            "max_skipped_symbols": 2,
        }
    )
    assert out == {
        "validation_mode": "warn",
        "symbol_skip_mode": "off",
        "symbol_skip_threshold": 0.25,
        "max_skipped_symbols": 2,
    }


def test_nonneg_bps_lets_genuine_bugs_propagate():
    # A bps coercion must swallow only real coercion failures (TypeError/ValueError),
    # not arbitrary bugs. An object whose __float__ raises KeyError simulates a latent
    # bug in a caller-supplied value; that KeyError must propagate, not be silently
    # masked into the default — even in the default non-strict mode.
    class _ExplodingFloat:
        def __float__(self) -> float:
            raise KeyError("latent bug in __float__")

    with pytest.raises(KeyError):
        validate_photon_options({"engine": "photon", "slippage_bps": _ExplodingFloat()})
