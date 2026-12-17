"""Approved owner decisions: diagnostics and retired allocation mode."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options
from photontest.engine.run import _BuildWarningCollector
from photontest.result_helpers import zero_trade_guidance


def _portfolio(*, n=1, q=None, **fields):
    c = np.full((4, n), 100.0)
    if q is None:
        q = np.full((4, n), np.nan)
    class S:
        name = "s"; side = "long"; max_positions = 1; qty_type = "shares"; quantity = 1.0
        entry_setup = "O > 0"; setup_score = "1"; exit_rule = "false"
        entry_limit = None; entry_stop = None
    for key, value in fields.items():
        setattr(S, key, value)
    p = compile_portfolio([S()], {
        "O": c.copy(), "H": c + 10, "L": c - 10, "C": c.copy(),
        "V": np.full_like(c, 1e6), "q": q,
        "is_in_universe": np.ones_like(c, dtype=bool),
    }, options={"use_prev_bar_for_entries": False}, initial_capital=10000.0)
    p.symbols = [f"SYM{j}" for j in range(n)]
    return p


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("strict_exceptions", [False, True])
def test_retired_cross_strategy_mode_always_errors(strict, strict_exceptions):
    with pytest.raises(ValueError, match="statsgroup_exited_this_bar_mode.*free.*blocked"):
        validate_photon_options({"statsgroup_exited_this_bar_mode": "cross_strategy",
                                 "strict_exceptions": strict_exceptions}, strict=strict)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_direct_driver_rejects_retired_mode(bar_core):
    with pytest.raises(ValueError, match="statsgroup_exited_this_bar_mode.*free.*blocked"):
        run_simulation(_portfolio(), options={"bar_core": bar_core,
                       "statsgroup_exited_this_bar_mode": "cross_strategy"})


@pytest.mark.parametrize("mode", ["free", "blocked"])
def test_supported_modes_and_legacy_alias_remain_valid(mode):
    assert validate_photon_options({"statsgroup_exited_this_bar_mode": mode})[
        "statsgroup_exited_this_bar_mode"] == mode
    assert validate_photon_options({"statsgroup_count_exited_this_bar": mode == "blocked"})[
        "statsgroup_exited_this_bar_mode"] == mode


def test_zero_count_guidance_qualifies_runtime_and_gated_signals():
    text = zero_trade_guidance(trade_count=0, entry_signal_matches=0)
    assert "compiled panel" in text
    assert "runtime" in text and "gated" in text
    assert "probe_signals" in text
    assert "No entry signals matched" not in text
    assert zero_trade_guidance(trade_count=1, entry_signal_matches=0) is None


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("kind", ["stop", "limit"])
@pytest.mark.parametrize("override", [False, True])
def test_exit_qty_warning_uses_the_field_whose_ast_was_evaluated(monkeypatch, bar_core, kind, override):
    fields = {f"exit_{kind}": "95" if kind == "stop" else "105", "exit_qty": "q"}
    if override:
        fields[f"exit_{kind}_qty"] = "q"
    p = _portfolio(**fields)
    # CompiledStrategy intentionally carries no formula source. Observe just the chosen
    # diagnostic field; this does not introduce formula retention into production.
    monkeypatch.setattr("photontest.engine.driver.runtime_expression_text", lambda obj, attr: attr)
    monkeypatch.setattr("photontest.engine.core.program.runtime_expression_text", lambda obj, attr: attr)
    collector = _BuildWarningCollector()
    st = run_simulation(p, selector_mode="realtest", options={
        "bar_core": bar_core, "_warning_sink": collector.emit})
    qty_warnings = [w for w in st.runtime_warnings if w["handler"] == "exit_qty_eval"]
    assert qty_warnings
    expected = f"exit_{kind}_qty" if override else "exit_qty"
    assert {w["expression"] for w in qty_warnings} == {expected}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("snapshot_only", [False, True])
def test_warning_publication_deduplicates_without_muting_snapshot(bar_core, snapshot_only):
    n = 2 if snapshot_only else 10
    q = np.zeros((4, n))
    if snapshot_only:
        # The second candidate's non-finite score prevents live evaluation;
        # its invalid SetupSkip is observed solely by the snapshot.
        q[:, 1] = np.inf
    else:
        # Infinity still warns; missing skip results intentionally skip silently.
        # RealTest evaluates this candidate in both the snapshot and live allocation.
        q[0, 3] = np.inf
    p = _portfolio(n=n, q=q, max_positions=1 if snapshot_only else 100,
                   setup_skip="q + 0 * NetExp", setup_score="q + 1" if snapshot_only else "1")
    collector = _BuildWarningCollector()
    selector = "realtest"
    st = run_simulation(p, selector_mode=selector, options={
        "bar_core": bar_core, "allocator_mode": selector, "_warning_sink": collector.emit})
    raw = [w for w in st.runtime_warnings if w["handler"] == "setup_skip_eval"]
    published = [w for w in collector.details if w["handler"] == "setup_skip_eval"]
    assert published
    assert len(published) == len({tuple(w.items()) for w in raw})
    if snapshot_only:
        assert all(w["symbol"] == "SYM1" for w in published)
        assert len(raw) == len(published) == 4
        assert st.active.tolist() == [[True, False]]
    else:
        assert len(raw) > len(published)


def test_warning_publication_preserves_distinct_contexts():
    collector = _BuildWarningCollector()
    warning = {"stage": "runtime", "handler": "setup_skip_eval", "strategy": "s",
               "symbol": "AAA", "bar": 0, "message": "non-finite"}
    collector.emit(warning)
    collector.emit(dict(warning))
    for field, value in [("symbol", "BBB"), ("bar", 1), ("message", "different")]:
        collector.emit({**warning, field: value})
    assert len(collector.details) == 4
    assert len(collector.summaries()) == 4
