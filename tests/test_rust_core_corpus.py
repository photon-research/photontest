"""Engine corpus on the Rust core: each case runs without fallback and matches the Python engine.

Phase 4 moves cases from ``PENDING`` to ``ON_RUST`` as the Rust core learns their features. A pending case
must still fall back cleanly (whole run on Python, reason recorded), never fail.
"""
from __future__ import annotations

import pytest

from tests.rust_core_reference import daily_last_row_bars_held, python_carry_reference  # noqa: F401

from tests.engine_corpus import CORPUS, result_items
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

# Cases that must run on the Rust core and match Python strictly.
ON_RUST: frozenset[str] = frozenset({
    "daily_turns_group_caps",
    "daily_extern_skip_pyramid_costs",
    "daily_weekly_clock_runtime_warnings",
    "daily_lifecycle_fill_time",
    "hourly_carry_missing_symbol_end",
    "hourly_first_observed_daily_clocks",
    *(f"entry_setup_offset_{family}" for family in ("daily", "next_open", "hourly", "zero", "count", "gap")),
    *(f"realtest_intraday_winamt_{scope}" for scope in ("own", "extern", "combined")),
    "calendar_holding_dates",
    *(f"realtest_statistics_{scope}" for scope in ("own", "extern", "combined", "previous")),
})
CASES = {case.name: case for case in CORPUS}
PENDING = sorted(set(CASES) - ON_RUST)
PENDING_REASONS = {}


def _run(case, core: str | None):
    strategies, frame, options = case.build()
    if core is not None:
        options = {**options, "core": core}
    return run_backtest(strategies, frame, case.initial_capital, options)


def _fallback(result) -> dict | None:
    return next((row.get("core_fallback") for row in result_items(result) if row.get("core_fallback")), None)


@pytest.mark.parametrize("name", sorted(ON_RUST))
def test_case_runs_on_rust_and_matches_python(name):
    case = CASES[name]
    candidate = _run(case, "rust")
    assert _fallback(candidate) is None
    reference = _run(case, None)
    _, frame, options = case.build()
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    if name in {"daily_extern_skip_pyramid_costs", "daily_weekly_clock_runtime_warnings"}:
        for expected, actual in zip(result_items(reference), result_items(candidate)):
            for key in ("warning_events", "fallback_events", "fallback_counts", "engine_warning_details", "engine_warnings"):
                assert actual.get(key, []) == expected.get(key, [])


@pytest.mark.parametrize("name", PENDING)
def test_pending_case_falls_back_with_a_reason(name):
    fallback = _fallback(_run(CASES[name], "rust"))
    assert fallback and fallback.get("reason")
    if name in PENDING_REASONS:
        assert PENDING_REASONS[name] in fallback["reason"]
