"""Bounded imported equity MinFreeCash admission, using the native defect fixture."""
from __future__ import annotations

import json

import pytest

import photontest as pt
from photontest import AdvancedStrategy
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustUnsupported
from photontest.engine.rust.lower import lower
from photontest.engine.rust.normalize import normalize
from photontest.engine.rust.spec import _stats_groups, portfolio_spec
from tests.test_defect_d_default_margin_account import _fills, _run, _strategy

pytest.importorskip("photon_rust_core")


def _import_parity(tmp_path, monkeypatch, strategy, *, bars=None, expected_refusal=None):
    # Reuse the exact importer, input bars and execution call of the native-
    # measured defect case; inspect complete results before its trade adapter.
    run = pt.run_backtest_advanced_fast

    def compare(*args, **kwargs):
        reference = run(*args, **kwargs)
        candidate = run(*args, **{**kwargs, "options": {**kwargs["options"], "core": "rust"}})
        rows = candidate if isinstance(candidate, list) else [candidate]
        if expected_refusal is None:
            assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in rows), [
                row.get("core_fallback") for row in rows]
        else:
            assert all(row.get("core_path") == "python" and
                       expected_refusal in row.get("core_fallback", {}).get("reason", "") for row in rows), [
                row.get("core_fallback") for row in rows]
        report = compare_results(reference, candidate, kind="case")
        assert report.passed, report.text()
        return candidate

    monkeypatch.setattr(pt, "run_backtest_advanced_fast", compare)
    return _run(tmp_path, strategy, "off", bars=bars)


@pytest.mark.parametrize("reduce", [False, True])
def test_imported_min_free_cash_zero_skips_or_reduces(tmp_path, monkeypatch, reduce):
    trades = _import_parity(tmp_path, monkeypatch, _strategy(
        extra=f"    MinFreeCash: 0\n    Reduce: {reduce}\n"))
    assert _fills(trades) == ([("AAA", "2024-01-05", 1000.0, 100.0)] if reduce else [])


def test_imported_margin_without_floor_still_borrows(tmp_path, monkeypatch):
    trades = _import_parity(tmp_path, monkeypatch, _strategy())
    assert _fills(trades) == [("AAA", "2024-01-05", 5000.0, 100.0)]


def test_imported_uncompounded_allocation_policy_runs_on_rust(tmp_path, monkeypatch):
    # Compounded False also authors allocation_basis=start; that allocation
    # policy is independent of margin-account borrowing (E1: ported).
    trades = _import_parity(tmp_path, monkeypatch, _strategy(extra="    Compounded: False\n"))
    assert _fills(trades) == [("AAA", "2024-01-05", 5000.0, 100.0)]


def test_imported_margin_percent_gap_up_preserves_the_order_quantity(tmp_path, monkeypatch):
    gap = {("2024-01-05", "AAA"): {"O": 110.0, "H": 111.0, "L": 109.0, "C": 110.0}}
    trades = _import_parity(tmp_path, monkeypatch, _strategy("100", "Percent"), bars=gap)
    assert _fills(trades) == [("AAA", "2024-01-05", 1000.0, 110.0)]


@pytest.mark.parametrize("reduce, quantity", [(False, "1000"), (True, "5000")])
def test_selection_floor_does_not_reclip_a_margin_gap_fill(tmp_path, monkeypatch, reduce, quantity):
    gap = {("2024-01-05", "AAA"): {"O": 110.0, "H": 111.0, "L": 109.0, "C": 110.0}}
    trades = _import_parity(tmp_path, monkeypatch, _strategy(quantity,
        extra=f"    MinFreeCash: 0\n    Reduce: {reduce}\n"), bars=gap)
    assert _fills(trades) == [("AAA", "2024-01-05", 1000.0, 110.0)]


@pytest.mark.parametrize("change", ["floor", "name", "shared_cash", "cash_account", "positions", "side", "cost", "price_order", "caps", "multiple"])
def test_wider_min_free_cash_forms_take_the_general_form(change):
    # E2b: the general form runs these on Rust (tests/test_rust_core_e2b.py compares them with Python); separate
    # strategy cash keeps its named refusal
    fields = {"name": "S", "side": "long", "entry_setup": "1", "exit_rule": "0",
              "qty_type": "shares", "quantity": 5000, "max_positions": 1}
    options = {"selector_mode": "realtest", "allow_negative_free_cash": True,
               "stats_groups": {"__strategy_caps_0_S": {"strategies": ["S"], "min_free_cash": 0.0}}}
    cfg = options["stats_groups"]["__strategy_caps_0_S"]
    if change == "floor":
        cfg["min_free_cash"] = 100.0
    elif change == "name":
        options["stats_groups"] = {"generic": cfg}
    elif change == "shared_cash":
        options["shared_cash"] = False
    elif change == "cash_account":
        options["account_type"] = "cash"
    elif change == "positions":
        fields["max_positions"] = 2
    elif change == "side":
        fields["side"] = "short"
    elif change == "cost":
        fields["commission"] = "1"
    elif change == "price_order":
        fields["entry_limit"] = "C"
    elif change == "caps":
        cfg["max_gross_exposure"] = 1.0
    strategies = [AdvancedStrategy(**fields)]
    if change == "multiple":
        strategies.append(AdvancedStrategy(name="other", side="long", entry_setup="1", exit_rule="0"))
    if change == "shared_cash":
        with pytest.raises(RustUnsupported, match="MinFreeCash with separate strategy cash"):
            _stats_groups(strategies, options)
    else:
        assert _stats_groups(strategies, options)[0]["min_free_cash"] == cfg["min_free_cash"]


def test_reduce_without_the_bounded_floor_takes_the_ordinary_form():
    norm = normalize([AdvancedStrategy(name="S", side="long", entry_setup="1", exit_rule="0", qty_type="shares", quantity=5000,
                                       max_positions=1, reduce=True)],
                     {"timeframe": "1d", "selector_mode": "realtest", "allow_negative_free_cash": True})
    program = lower(norm.strategies, norm.library, base_timeframe="1d", options=norm.options)
    # E2c: ordinary Reduce (tests/test_rust_core_e2c.py compares it with Python)
    strategy = json.loads(portfolio_spec(norm.strategies, program, norm.options, 100_000))["strategies"][0]
    assert strategy["reduce_floor"] == 1.0 and not strategy["cash_floor_reduce"]
