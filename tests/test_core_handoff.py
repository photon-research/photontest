"""With a snapshot row the core runs the bars before it and hands its state to the
loop through the resume path; the loop then takes the snapshot itself (plan 4.4, 10.2).

For seeded portfolios, a pure loop run and a core run, both taking a snapshot at the
same row, must give the same result and the same snapshot (every state field, carried
value and loop-bound value, except the loop-bound names the loop rebinds in each bar
before any read and one cache), and resuming from the core's snapshot must reproduce the result.
"""
from __future__ import annotations

import os
import sys
import warnings

import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest.engine.core.corpus import (
    alloc_order_case, allocation_case, beta_case, capital_case, category_case, coarse_case,
    dividend_case, entry_setup_case, event_realism_case, excursion_case, exit_rule_case,
    fill_latency_case, fill_round_case, group_caps_case, funding_case, guard_case,
    hetero_session_case, interest_case, ledger_case, leverage_case, limit_extra_case,
    margin_case, materialization_case, mixed_clock_case, mode_case, next_close_case,
    partial_exit_case, prev_close_case, pyramid_case, quantity_case, roll_cost_case,
    selector_case, setup_skip_case, shared_cash_case, split_case, strategy_score_py_case,
    strategy_snapshot_case, subset_a_case, target_case, tracker_case, volume_cap_case,
)
from tests.core_corpus_inputs import cash_flow_inputs, corporate_action_inputs, roll_cost_inputs, is_a_loop_path
from photontest.engine.state_digest import state_digest
from tests.depth import seeds

SEEDS = seeds(8, "CORE_HANDOFF_SEEDS")
# Loop-bound names rebound in every bar before any read, and the strategy runtime
# snapshot memo: a cache the exit paths fill eagerly with values no expression inside the
# core's scope reads (the core refuses the strategy-equity/drawdown operations).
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
_EVENT_REALISM = ("event_realism", lambda seed: event_realism_case(seed, "mode"))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("builder", [*_BUILDERS, _EVENT_REALISM], ids=lambda item: item[0])
def test_core_handoff_matches_the_loop_snapshot(builder, seed: int) -> None:
    build = lambda: builder[1](seed)  # noqa: E731
    try:
        full, info = _run(build, "off")
    except ValueError:
        if builder is not _EVENT_REALISM:
            raise
        pytest.skip("the loop stops on an event-realism input error; nothing to hand off")
    portfolio = info["portfolio"]
    start, d = int(portfolio.start_idx), len(portfolio.bar_dates)
    for row in sorted({start + (d - start) // 2, d - 2}):
        if not start < row < d:
            continue
        loop_snaps, core_snaps = [], []
        looped, _ = _run(build, "off", snapshot_row=row, snapshot_sink=loop_snaps.append)
        cored, info = _run(build, "auto", snapshot_row=row, snapshot_sink=core_snaps.append)
        # 8b A: a scope-account EntrySetup runs on the loop; digests and snapshots below still match
        assert info["path"] == "core" or is_a_loop_path(info["path"]), info["path"]
        assert state_digest(cored) == state_digest(looped) == state_digest(full)
        loop_parts, core_parts = _parts(loop_snaps[0]), _parts(core_snaps[0])
        differing = sorted(name for name in loop_parts if loop_parts[name] != core_parts.get(name))
        assert not differing, f"row {row}: snapshot differs in {differing}"
        resumed, _ = _run(build, "off", resume=core_snaps[0])
        assert state_digest(resumed) == state_digest(full)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("family", ["mode", "tracker"])
def test_core_handoff_matches_the_loop_snapshot_with_roll_cost(family: str, seed: int, monkeypatch) -> None:
    with roll_cost_inputs():  # _run calls _REAL, bound at import: point it at the hook
        monkeypatch.setattr(sys.modules[__name__], "_REAL", run_module.run_simulation)
        test_core_handoff_matches_the_loop_snapshot(("roll", lambda s: roll_cost_case(s, family)), seed)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("family", ["mode", "selector", "tracker", "exit_cap"])
def test_core_handoff_matches_the_loop_snapshot_with_futures_margin(family: str, seed: int, monkeypatch) -> None:
    with cash_flow_inputs():  # _run calls _REAL, bound at import: point it at the hook
        monkeypatch.setattr(sys.modules[__name__], "_REAL", run_module.run_simulation)
        test_core_handoff_matches_the_loop_snapshot(("margin", lambda s: margin_case(s, family)), seed)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", [dividend_case, split_case], ids=["dividend", "split"])
def test_core_handoff_matches_the_loop_snapshot_with_corporate_actions(case, seed: int, monkeypatch) -> None:
    with corporate_action_inputs():  # _run calls _REAL, bound at import: point it at the hook
        monkeypatch.setattr(sys.modules[__name__], "_REAL", run_module.run_simulation)
        test_core_handoff_matches_the_loop_snapshot(("action", lambda s: case(s, "mode")), seed)


class _SessionData:
    """A seeded case cut at an end date, run with the compiled core."""

    def __init__(self, build) -> None:
        self.build = build
        _, frame, _, _ = build()
        self.dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))

    def run(self, end):
        strategies, frame, options, capital = self.build()
        frame = frame[frame.index.get_level_values(0) <= end].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run_module.run_backtest(strategies, frame, capital, dict(options, bar_core="auto"))


@pytest.mark.parametrize("seed", seeds(4, "CORE_SESSION_STEP_SEEDS"))
@pytest.mark.parametrize("builder", _BUILDERS, ids=lambda item: item[0])
def test_step_session_on_the_core_equals_full_runs(builder, seed: int) -> None:
    """A session opened and advanced with the core (the handoff at the session's
    snapshot row) gives the same results as full runs."""
    from photontest.engine.session import StepSession

    data = _SessionData(lambda: builder[1](seed))
    base = int(len(data.dates) * 0.6)
    session = StepSession(data.run)
    session.advance(data.dates[base])
    assert state_digest(session.result) == state_digest(data.run(data.dates[base]))
    for index in (base + 1, base + 3, len(data.dates) - 1):
        report = session.advance(data.dates[index])
        # a bar inside an open decision period changes the clock plan early, and whole-history
        # extras (the Daily tf_data behind coarse bindings, the beta series) change with the
        # panel, so those sessions rerun from the start (their own rule, independent of the core)
        if builder[0] not in ("sessions", "coarse", "coarse_close", "next_close_hetero", "beta"):
            assert report.resumed_from is not None, report.fallback
        assert state_digest(session.result) == state_digest(data.run(data.dates[index]))


# "4" runs seeds 0-3, "4:8" seeds 4-7
CONTINUATION_SEEDS = range(*map(int, os.environ.get("CORE_CONTINUATION_SEEDS", str(len(seeds(4)))).split(":")))
# target programs resume with a non-empty target state, which the core does not load
_LOOP_ON_RESUME = {"target", "target_mode", "target_cash", "target_runtime"}


@pytest.mark.parametrize("seed", CONTINUATION_SEEDS)
@pytest.mark.parametrize("builder", [*_BUILDERS, _EVENT_REALISM], ids=lambda item: item[0])
def test_core_continuation_matches_the_loop(builder, seed: int) -> None:
    """L2c: resuming from a loop snapshot continues on the core, with or without a new
    snapshot row, and equals the loop's own resume and the full run; a snapshot is
    restored again after a later resume (a session rewind)."""
    build = lambda: builder[1](seed)  # noqa: E731
    try:
        full, info = _run(build, "off")
    except ValueError:
        if builder is not _EVENT_REALISM:
            raise
        pytest.skip("the loop stops on an event-realism input error; nothing to resume")
    expected = state_digest(full)
    portfolio = info["portfolio"]
    start, d = int(portfolio.start_idx), len(portfolio.bar_dates)
    rows = sorted({row for row in (start + (d - start) // 4, start + (d - start) // 2, d - 2)
                   if start < row < d - 1})
    snaps = {}
    for row in rows:
        kept: list = []
        _run(build, "off", snapshot_row=row, snapshot_sink=kept.append)
        snaps[row] = kept[0]
    for row in [*rows, rows[0]]:  # the first snapshot again after the later ones: a rewind
        resumed, info = _run(build, "auto", resume=snaps[row])
        if builder[0] in _LOOP_ON_RESUME:
            assert info["path"] == "unsupported: target continuation: core init does not restore FIFO lots, planner maps or audit records", info["path"]
        else:
            # 8b A: a scope-account EntrySetup runs on the loop; the digests below still match
            assert info["path"] == "core" or is_a_loop_path(info["path"]), (row, info["path"])
        assert state_digest(resumed) == expected, f"resume at {row}"
        later = (row + d) // 2
        if row < later < d - 1:  # the core runs to a new snapshot row and hands off
            loop_snaps, core_snaps = [], []
            _run(build, "off", resume=snaps[row], snapshot_row=later, snapshot_sink=loop_snaps.append)
            cored, _ = _run(build, "auto", resume=snaps[row], snapshot_row=later,
                            snapshot_sink=core_snaps.append)
            assert state_digest(cored) == expected
            loop_parts, core_parts = _parts(loop_snaps[0]), _parts(core_snaps[0])
            differing = sorted(name for name in loop_parts if loop_parts[name] != core_parts.get(name))
            assert not differing, f"resume {row} -> {later}: snapshot differs in {differing}"
            again, _ = _run(build, "auto", resume=core_snaps[0])
            assert state_digest(again) == expected


@pytest.mark.parametrize("seed", CONTINUATION_SEEDS)
@pytest.mark.parametrize("family", ["mode", "tracker"])
def test_core_continuation_matches_the_loop_with_roll_cost(family: str, seed: int, monkeypatch) -> None:
    with roll_cost_inputs():
        monkeypatch.setattr(sys.modules[__name__], "_REAL", run_module.run_simulation)
        test_core_continuation_matches_the_loop(("roll", lambda s: roll_cost_case(s, family)), seed)


@pytest.mark.parametrize("seed", CONTINUATION_SEEDS)
@pytest.mark.parametrize("family", ["mode", "selector", "tracker", "exit_cap"])
def test_core_continuation_matches_the_loop_with_futures_margin(family: str, seed: int, monkeypatch) -> None:
    with cash_flow_inputs():
        monkeypatch.setattr(sys.modules[__name__], "_REAL", run_module.run_simulation)
        test_core_continuation_matches_the_loop(("margin", lambda s: margin_case(s, family)), seed)


@pytest.mark.parametrize("seed", CONTINUATION_SEEDS)
@pytest.mark.parametrize("case", [dividend_case, split_case], ids=["dividend", "split"])
def test_core_continuation_matches_the_loop_with_corporate_actions(case, seed: int, monkeypatch) -> None:
    with corporate_action_inputs():
        monkeypatch.setattr(sys.modules[__name__], "_REAL", run_module.run_simulation)
        test_core_continuation_matches_the_loop(("action", lambda s: case(s, "mode")), seed)
