"""Runs of the Python loop that keep more than the result: the compiled portfolio, a snapshot, the engine of each run."""
from __future__ import annotations

import warnings

import photontest.engine.run as run_module
from tests.engine_cases import (
    alloc_order_case, allocation_case, beta_case, capital_case, category_case, coarse_case,
    dividend_case, entry_setup_case, excursion_case, exit_rule_case,
    fill_latency_case, fill_round_case, group_caps_case, funding_case, guard_case,
    hetero_session_case, interest_case, ledger_case, leverage_case, limit_extra_case,
    margin_case, materialization_case, mixed_clock_case, mode_case, next_close_case,
    partial_exit_case, prev_close_case, pyramid_case, quantity_case, roll_cost_case,
    selector_case, setup_skip_case, shared_cash_case, split_case, strategy_score_py_case,
    strategy_snapshot_case, subset_a_case, target_case, tracker_case, volume_cap_case,
)
from photontest.engine.state_digest import state_digest

# Loop-bound names rebound in every bar before any read, and the strategy runtime snapshot memo, a cache.
_NEUTRAL = {"_deferred_close_batches", "setupskip_account_exp_for_eval", "setupskip_gross_exp_for_eval",
            "setupskip_long_exp_for_eval", "setupskip_net_exp_for_eval", "setupskip_short_exp_for_eval"}
_CACHES = {"_snapshot_memo"}
_REAL = run_module.run_simulation


def _run(build, bar_core: str, **simulation_kwargs):
    strategies, frame, options, capital = build()
    captured: dict = {}

    def wrapper(portfolio, **kwargs):
        state = _REAL(portfolio, **kwargs, **simulation_kwargs)
        captured["portfolio"] = portfolio
        captured["path"] = state.core_path
        return state

    run_module.run_simulation = wrapper
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_module.run_backtest(strategies, frame, capital, dict(options, bar_core=bar_core))
    finally:
        run_module.run_simulation = _REAL
    return result, captured


def _parts(snapshot) -> dict[str, str]:
    payload = snapshot.payload
    out = {f"state.{name}": state_digest(value) for name, value in payload["state"].items()
           if name != "core_path"}
    out.update({f"carry.{name}": state_digest(value) for name, value in payload["carry"].items()
                if name not in _CACHES})
    out.update({f"loop.{name}": state_digest(value) for name, value in payload["loop"].items()
                if name not in _NEUTRAL})
    return out


_BUILDERS = [("subset_a", subset_a_case), ("modes", mode_case), ("sessions", hetero_session_case),
             ("selectors", selector_case), ("trackers", tracker_case),
             ("allocation", lambda seed: allocation_case(seed, "selector")),
             ("capital", lambda seed: capital_case(seed, "mode")),
             ("quantity", lambda seed: quantity_case(seed, "subset_a")),
             ("ledger", lambda seed: ledger_case(seed, "capital")),
             ("shared_cash", lambda seed: shared_cash_case(seed, "capital")),
             ("entry_setup", lambda seed: entry_setup_case(seed, "selector")),
             ("limit_extra", lambda seed: limit_extra_case(seed, "subset_a")),
             ("exit_rule", lambda seed: exit_rule_case(seed, "mode")),
             ("setup_skip", lambda seed: setup_skip_case(seed, "subset_a")),
             ("partial_exit", lambda seed: partial_exit_case(seed, "mode")),
             ("category", lambda seed: category_case(seed, "mode")),
             ("category_selector", lambda seed: category_case(seed, "selector")),
             ("guard", lambda seed: guard_case(seed, "subset_a")),
             ("fill_round", lambda seed: fill_round_case(seed, "mode")),
             ("leverage", lambda seed: leverage_case(seed, "subset_a")),
             ("latency", lambda seed: fill_latency_case(seed, "mode")),
             ("latency_selector", lambda seed: fill_latency_case(seed, "selector")),
             ("volume_cap", lambda seed: volume_cap_case(seed, "mode")),
             ("pyramid", lambda seed: pyramid_case(seed, "mode")),
             ("pyramid_tracker", lambda seed: pyramid_case(seed, "tracker")),
             ("group_caps", lambda seed: group_caps_case(seed, "mode")),
             ("funding", lambda seed: funding_case(seed, "mode")),
             ("funding_selector", lambda seed: funding_case(seed, "selector")),
             ("interest", lambda seed: interest_case(seed, "mode")),
             ("interest_cash", lambda seed: interest_case(seed, "cash")),
             ("coarse", lambda seed: coarse_case(seed, "gaps")),
             ("coarse_close", lambda seed: coarse_case(seed, "close")),
             ("excursion", lambda seed: excursion_case(seed, "mode")),
             ("prev_close", lambda seed: prev_close_case(seed, "capital")),
             ("next_close", lambda seed: next_close_case(seed, "mode")),
             ("next_close_hetero", lambda seed: next_close_case(seed, "hetero")),
             ("mixed_clock", lambda seed: mixed_clock_case(seed, "tracker")),
             ("mixed_clock_caps", lambda seed: mixed_clock_case(seed, "caps")),
             ("score", lambda seed: strategy_score_py_case(seed, "selector")),
             ("snapshot", lambda seed: strategy_snapshot_case(seed, "mode")),
             ("alloc_order", lambda seed: alloc_order_case(seed, "mode")),
             ("alloc_order_tracker", lambda seed: alloc_order_case(seed, "tracker")),
             ("beta", lambda seed: beta_case(seed, "mode")),
             ("target", lambda seed: target_case(seed, "subset_a")),
             ("target_mode", lambda seed: target_case(seed, "mode")),
             ("target_cash", lambda seed: target_case(seed, "cash")),
             ("target_runtime", lambda seed: target_case(seed, "subset_a", runtime=True)),
             ("materialization", lambda seed: materialization_case(seed, "subset_a")),
             ("materialization_clock", lambda seed: materialization_case(seed, "guard_clock"))]


def _run_paths(build, bar_core: str = "off"):
    """The result, and ``core_path`` of each simulation (None: the Python loop)."""
    strategies, frame, options, capital = build()
    paths: list[str | None] = []

    def wrapper(portfolio, **kwargs):
        state = _REAL(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    run_module.run_simulation = wrapper
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_module.run_backtest(strategies, frame, capital, dict(options, bar_core=bar_core))
    finally:
        run_module.run_simulation = _REAL
    return result, paths
