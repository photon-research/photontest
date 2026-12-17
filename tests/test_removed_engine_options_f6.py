"""All entry seams apply the same owner-approved option migration rule."""
from __future__ import annotations

import pytest

from photontest.app_services.services.engine_options_schema import (
    drop_removed_engine_options as drop_saved_options,
)
from photontest.engine.driver import run_simulation
from photontest.engine.options import REMOVED_OPTIONS, validate_photon_options


CASES = [
    ("rt_price_round_missing_field_fallback", "price_decimals"),
    ("sparse_selector_execution", True),
    ("sparse_selector_execution_mode", "unsupported"),
    ("realtest_fast_profile", "sparse_percent_v1"),
    ("realtest_allocator_impl", "sparse_fast"),
    ("realtest_allocator_impl", "sparse_shadow"),
    ("realtest_setupskip_guard_impl", "typed_fast"),
    ("realtest_setupskip_guard_impl", "typed_shadow"),
    ("realtest_direct_sizing_impl", "percent_fast"),
    ("realtest_reentry_precheck", True),
    ("realtest_fast_path_trace_policy", "fast_equivalent"),
    ("realtest_fast_path_shadow_sample", 1),
    ("realtest_fast_path_fail_on_shadow_mismatch", False),
    ("prior_materialized_attempt_selector_path", "native.csv"),
    ("identity_materialized_attempt_selector_path", "native.csv"),
    ("evaluated_working_order_selector_path", "native.csv"),
    ("setupscore_bottom_for_shorts", True),
    ("max_same_symbol_mode", "same_side"),
    ("rt_intraday_entry_exit_model_v2", True),
    ("defer_intraday_exit_fills", False),
]


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("key,unsupported", CASES)
def test_removed_defaults_are_dropped_at_native_and_saved_entry_seams(key, unsupported, strict):
    raw = {key: REMOVED_OPTIONS[key]}
    assert key not in validate_photon_options(raw, strict=strict)
    clean, errors = drop_saved_options(raw)
    assert clean == {} and errors == []
    assert raw == {key: REMOVED_OPTIONS[key]}


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("key,unsupported", CASES)
def test_removed_nondefaults_fail_at_native_and_saved_entry_seams(key, unsupported, strict):
    with pytest.raises(ValueError, match=key):
        validate_photon_options({key: unsupported}, strict=strict)
    clean, errors = drop_saved_options({key: unsupported})
    assert clean == {} and len(errors) == 1
    assert key in errors[0] and "removed" in errors[0]


@pytest.mark.parametrize("key,unsupported", CASES)
def test_direct_simulation_refuses_removed_nondefaults_before_execution(key, unsupported):
    with pytest.raises(ValueError, match=key):
        run_simulation(object(), options={key: unsupported})


@pytest.mark.parametrize("strict_exceptions", [False, True])
def test_direct_simulation_rejects_unknown_keys_before_execution(strict_exceptions):
    with pytest.raises(ValueError, match="Unknown photon option keys.*comission_rate"):
        run_simulation(
            object(), options={"comission_rate": 10.0, "strict_exceptions": strict_exceptions}
        )


@pytest.mark.parametrize("key", [
    "prior_materialized_attempt_selector_path", "identity_materialized_attempt_selector_path",
    "evaluated_working_order_selector_path",
])
def test_empty_selector_paths_drop_like_unset_paths(key):
    assert key not in validate_photon_options({key: ""}, strict=True)
    assert drop_saved_options({key: ""}) == ({}, [])
