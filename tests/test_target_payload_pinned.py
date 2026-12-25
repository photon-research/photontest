"""The ``target`` result payload (schema ``photontest.target-result.v1``) is pinned: every result's payload of a few
target books hashes to the digest recorded before the payload assembly was made faster (2026-12-18). The digest
covers the whole payload in order: every record, every key in its order, every value with its type and exact repr.

Books: a weights sleeve trading at the open and the close (event owner), the same with node trackers, a sleeve beside
a rules sleeve (mixed account), a hedged sleeve, a target strategy among ordinary ones, and seeded corpus target
books (clipped, suppressed and working targets) on the Rust core and the Python loop.

A digest changes only when the payload's content changes. If a change is meant (an engine fix or a new field),
check the new payload by hand, then record the new digest here with the reason. 0.12.0: ``corpus_cash_loop``, whose
approved_delta was a NumPy number and is a plain one now, as on the Rust core."""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest import columns
from photontest.advanced_strategy import AdvancedStrategy
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from tests.engine_cases import target_case
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")

FIXTURES = "tests.weight_sleeve_fixtures"


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())


def _panel(symbols=("AAA", "BBB", "CCC"), bars=60, seed=5):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=bars, freq="B", name="date")
    frames = []
    for k, symbol in enumerate(symbols):
        close = (40.0 + 7.0 * k) * np.exp(np.cumsum(rng.normal(0.0, 0.015, bars)))
        opening = close * np.exp(rng.normal(0.0, 0.004, bars))
        frames.append(pd.DataFrame({
            "O": opening, "H": np.maximum(opening, close) * 1.004, "L": np.minimum(opening, close) * 0.996, "C": close,
            "V": 1e6}, index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


def _weights(book, *, trackers=False, extra=(), **options):
    strategies, specs = pt.weights("Book", f"{FIXTURES}:{book}", trackers=trackers)
    return run_backtest(strategies + list(extra), _panel(("AAA", "BBB")), 100_000.0,
                        {"core": "rust_only", "feature_providers": specs, "fee_model": "commission",
                         "commission_rate": 1.0, **options})


def _mixed(core):
    def orders(name, **extra):
        fields = dict(entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", quantity_expr="10", qty_type="shares",
                      entry_time="next_open", exit_time="next_open")
        return AdvancedStrategy(name=name, side="long", **{**fields, **extra})

    target = AdvancedStrategy(name="t0", side="long", position_mode="target", entry_setup="", exit_rule="",
                              quantity_expr="If(C > C[3], 20, -15)", qty_type="shares", entry_time="next_open",
                              exit_time="next_open")
    strategies = [orders("o0"), target, orders("o1", entry_setup="C < C[2]", quantity_expr="5")]
    return run_backtest(strategies, _panel(), 100_000.0,
                        {"liquidate_on_end": True, "fee_model": "commission", "commission_fixed": 1.0, **core})


def _corpus(seed, family, core):
    strategies, frame, options, capital = target_case(seed, family)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame, capital, {**options, **core})


RUST, LOOP = {"core": "rust"}, {"core": "python"}
CASES = {
    "event_owner": (lambda: _weights("SLOTS"),
        "81c6bff9fc3a8cfd8592ea3fda61f12a381560b7da11aeed50b2a2d1ffabc0e5"),
    "trackers": (lambda: _weights("SLOTS", trackers=True),
        "5683af11ed0b1ffb84c982d22c23a741cb304631190c8e5ff681c08a9e14bc35"),
    "mixed_account": (lambda: _weights("HOLD", extra=[AdvancedStrategy(
        name="Dip", side="long", entry_setup="C < MA(C, 5)", exit_rule="bars_held >= 3", max_positions=1,
        qty_type="percent", quantity=0.2)]),
        "81cc94ea72049f8bf999319b54ebedf27e73307ba4233d28446fef4fe8abbb49"),
    "hedged": (lambda: _weights("HEDGED"),
        "6021c87074854fddefbaf8d8c942b16f7e71f8e9efb2757bdec45ad823dc3556"),
    "target_among_orders_rust": (lambda: _mixed({"core": "rust_only"}),
        "b6345e6e080c4d502c232f611af941920193cdc10b392d3b53ae4911c8a58acc"),
    "target_among_orders_loop": (lambda: _mixed(LOOP),
        "b6345e6e080c4d502c232f611af941920193cdc10b392d3b53ae4911c8a58acc"),
    "corpus_mode_rust": (lambda: _corpus(1, "mode", RUST),
        "eab15c94266b3e5134ca00a4d8521bab89a37eb2c488a880526313b70c9f594a"),
    "corpus_capital_loop": (lambda: _corpus(2, "capital", LOOP),
        "66fd959fb1a112718cd8fc03a8ade3c713f81968335b1fc4ae780e28f0a6ac42"),
    "corpus_cash_loop": (lambda: _corpus(3, "cash", LOOP),
        "6879dfd9b7950e57edaa9e1cc1a429695190e3a5d31cbe81a387b4c674a0bd2d"),
    "corpus_subset_a_loop": (lambda: _corpus(5, "subset_a", LOOP),
        "a21974d3dddb38b65fd4d6b3227eeab157ddc081bf3bbfe2caf8b44e091c2093"),
}


def payload_digest(result) -> str:
    """sha256 over every result's name and ``target`` payload, record by record (exact reprs, in order)."""
    rows = [result] if isinstance(result, dict) else list(result)
    digest = hashlib.sha256()
    for row in rows:
        target = row.get("target")
        digest.update(repr((row.get("strategy_name"), None if target is None else list(target))).encode())
        for key, value in (target or {}).items():
            if isinstance(value, list):
                digest.update(repr((key, len(value))).encode())
                for item in value:
                    digest.update(repr(item).encode())
            else:
                digest.update(repr((key, value)).encode())
    return digest.hexdigest()


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_target_payload_is_unchanged(case):
    run, expected = CASES[case]
    result = run()
    rows = [result] if isinstance(result, dict) else list(result)
    assert any(row.get("target") for row in rows)
    assert payload_digest(result) == expected


def _multi_target(core, *, policy=None):
    t0 = AdvancedStrategy(name="t0", side="long", position_mode="target", entry_setup="", exit_rule="",
                          quantity_expr="If(C > C[2], 15, -10)", qty_type="shares", entry_time="next_open",
                          exit_time="next_open")
    t1 = AdvancedStrategy(name="t1", side="long", position_mode="target", entry_setup="", exit_rule="",
                          quantity_expr="If(C < C[3], 12, 0)", qty_type="shares", entry_time="next_open",
                          exit_time="next_open")
    opts = {"liquidate_on_end": True, "fee_model": "commission", "commission_fixed": 1.0, **core}
    if policy is not None:
        opts["target_policy"] = dict(policy)
    return run_backtest([t0, t1], _panel(), 100_000.0, opts)


def _solo_target(core, *, return_portfolio=True, policy=None):
    t0 = AdvancedStrategy(name="t0", side="long", position_mode="target", entry_setup="", exit_rule="",
                          quantity_expr="If(C > C[2], 20, -15)", qty_type="shares", entry_time="next_open",
                          exit_time="next_open")
    opts = {"liquidate_on_end": True, "fee_model": "commission", "commission_fixed": 1.0,
            "return_portfolio": return_portfolio, **core}
    if policy is not None:
        opts["target_policy"] = dict(policy)
    return run_backtest([t0], _panel(), 100_000.0, opts)


@pytest.mark.parametrize("core_name, core", [("rust", {"core": "rust_only"}), ("python_loop", LOOP),
                                             ("python_loop", LOOP)])
@pytest.mark.parametrize("shape", ["solo_return_portfolio", "multi_target"])
def test_editing_one_result_does_not_mutate_other_results(core_name, core, shape):
    """Clearing lists or mutating fills, policy fields, orders, decisions, episodes or metrics on one returned
    result row leaves every other returned row (and every other adjustment's policy) unchanged."""
    import copy

    policy = {"min_trade_value": 10.0}
    if shape == "solo_return_portfolio":
        rows = _solo_target(core, return_portfolio=True, policy=policy)
    else:
        rows = _multi_target(core, policy=policy)

    target_rows = [row for row in rows if "target" in row]
    assert len(target_rows) >= 2
    assert any(row["strategy_name"] == "PORTFOLIO" for row in target_rows)
    snapshots = [copy.deepcopy(row["target"]) for row in target_rows]

    # 1. Mutate the first strategy row in place (policy, fill, external fill, order, decision, episode, metric, lists).
    first = target_rows[0]["target"]
    assert len(first["adjustments"]) >= 2
    assert first["adjustments"][0]["policy"] is not first["adjustments"][1]["policy"]
    first["adjustments"][0]["policy"]["min_trade_value"] = 999.0
    first["adjustments"][0]["policy"]["injected"] = True
    assert first["adjustments"][1]["policy"] == policy
    first["adjustments"][0]["policy"].clear()
    assert first["adjustments"][1]["policy"] == policy

    assert first["fills"]
    first["fills"][0]["execution_price"] = -1.0
    if first["external_fills"]:
        first["external_fills"][0]["execution_price"] = -2.0
    assert first["orders"]
    first["orders"][0]["quantity"] = -1.0
    first["orders"][0]["metadata"]["injected"] = True
    assert first["decisions"]
    first["decisions"][0]["status"] = "mutated"
    first["decisions"][0]["strategy_names"].append("INJECTED")
    if isinstance(first["decisions"][0].get("diagnostics"), dict):
        first["decisions"][0]["diagnostics"]["order_count"] = -1
    if first["trade_episodes"]:
        first["trade_episodes"][0]["gross_pnl"] = -999.0
    first["metrics"]["filled_notional"] = -1.0
    first["metrics"]["injected"] = 1
    for key in ("decisions", "adjustments", "orders", "fills", "external_fills", "trade_episodes"):
        first[key].clear()

    for idx in range(1, len(target_rows)):
        assert target_rows[idx]["target"] == snapshots[idx], (core_name, shape, target_rows[idx]["strategy_name"])

    # 2. Mutating PORTFOLIO on a fresh run leaves every strategy row unchanged.
    if shape == "solo_return_portfolio":
        rows2 = _solo_target(core, return_portfolio=True, policy=policy)
    else:
        rows2 = _multi_target(core, policy=policy)
    target_rows2 = [row for row in rows2 if "target" in row]
    snapshots2 = [copy.deepcopy(row["target"]) for row in target_rows2]
    port_idx = next(idx for idx, row in enumerate(target_rows2) if row["strategy_name"] == "PORTFOLIO")
    port = target_rows2[port_idx]["target"]
    assert len(port["adjustments"]) >= 2
    assert port["adjustments"][0]["policy"] is not port["adjustments"][1]["policy"]
    port["adjustments"][0]["policy"].clear()
    assert port["adjustments"][1]["policy"] == policy
    port["fills"][0]["execution_price"] = -3.0
    assert port["external_fills"]
    port["external_fills"][0]["execution_price"] = -4.0
    port["metrics"]["filled_notional"] = -5.0
    for key in ("decisions", "adjustments", "orders", "fills", "external_fills", "trade_episodes"):
        port[key].clear()

    for idx, row in enumerate(target_rows2):
        if idx == port_idx:
            continue
        assert row["target"] == snapshots2[idx], (core_name, shape, row["strategy_name"])


@pytest.mark.parametrize("core", [{"core": "rust_only"}, LOOP])
def test_solo_without_return_portfolio_keeps_per_adjustment_policy_dicts(core):
    """Even when return_portfolio is False, each adjustment owns its own policy dict."""
    result = _solo_target(core, return_portfolio=False, policy={"min_trade_value": 10.0})
    assert isinstance(result, dict)
    adjs = result["target"]["adjustments"]
    assert len(adjs) >= 2
    assert adjs[0]["policy"] is not adjs[1]["policy"]
    adjs[0]["policy"].clear()
    assert adjs[1]["policy"] == {"min_trade_value": 10.0}


def test_a_copied_decision_shares_no_nested_diagnostics():
    """Editing one result row's decision diagnostics (exposure or beta residuals, lists) never reaches another row."""
    from photontest.engine.results import _copy_decision

    decision = {"strategy_names": ["a"], "diagnostics": {
        "raw_exposure_residuals": {"x": 1.0}, "beta_exposure_residuals": {"net": 0.2}, "notes": ["n"], "count": 3}}
    copy = _copy_decision(decision)
    for key in ("raw_exposure_residuals", "beta_exposure_residuals"):
        copy["diagnostics"][key].clear()
    copy["diagnostics"]["notes"].append("m")
    copy["strategy_names"].append("b")
    assert decision == {"strategy_names": ["a"], "diagnostics": {
        "raw_exposure_residuals": {"x": 1.0}, "beta_exposure_residuals": {"net": 0.2}, "notes": ["n"], "count": 3}}
