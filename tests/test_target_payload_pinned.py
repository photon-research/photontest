"""The ``target`` result payload (schema ``photontest.target-result.v1``) is pinned: every result's payload of a few
target books hashes to the digest recorded before the payload assembly was made faster (2026-12-18). The digest
covers the whole payload in order: every record, every key in its order, every value with its type and exact repr.

Books: a weights sleeve trading at the open and the close (event owner), the same with node trackers, a sleeve beside
a rules sleeve (mixed account), a hedged sleeve, a target strategy among ordinary ones, and seeded corpus target
books (clipped, suppressed and working targets) on the Rust core, the Python bar core and the Python loop.

A digest changes only when the payload's content changes. If a change is meant (an engine fix or a new field),
check the new payload by hand, then record the new digest here with the reason."""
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
from photontest.engine.core.corpus import target_case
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


RUST, KERNEL, LOOP = {"core": "rust"}, {"core": "python", "bar_core": "auto"}, {"core": "python", "bar_core": "off"}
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
    "target_among_orders_kernel": (lambda: _mixed(KERNEL),
        "b6345e6e080c4d502c232f611af941920193cdc10b392d3b53ae4911c8a58acc"),
    "corpus_mode_rust": (lambda: _corpus(1, "mode", RUST),
        "eab15c94266b3e5134ca00a4d8521bab89a37eb2c488a880526313b70c9f594a"),
    "corpus_capital_kernel": (lambda: _corpus(2, "capital", KERNEL),
        "66fd959fb1a112718cd8fc03a8ade3c713f81968335b1fc4ae780e28f0a6ac42"),
    "corpus_cash_loop": (lambda: _corpus(3, "cash", LOOP),
        "6fcf093749b1c819d61f9fa2565ba4630cc529587f2707c9a9bc02aba04a9e21"),
    "corpus_subset_a_kernel": (lambda: _corpus(5, "subset_a", KERNEL),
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


@pytest.mark.parametrize("projected, delta", [(0.0, 10.0), (0.0, -10.0), (10.0, 5.0), (10.0, -4.0), (10.0, -10.0),
                                              (10.0, -25.0), (-10.0, 4.0), (-10.0, -5.0), (-10.0, 25.0)])
def test_an_order_record_is_the_planners_order(projected, delta):
    """The records builder writes the planner's order dict directly; it equals ``_order_for_adjustment(...).to_dict()``
    with the decision id and bar, keys in order, on every leg (open, adjust, reduce, flatten, reverse)."""
    from types import SimpleNamespace

    from photontest.engine.core import layout as L
    from photontest.engine.core.program import _order_record
    from photontest.target_planning import TargetAdjustment, _order_for_adjustment

    target = projected + delta
    closing = min(abs(delta), abs(projected)) if projected * delta < 0 else 0.0
    row = [0.0] * L.NTA
    row[L.TA_PROJ], row[L.TA_TGT], row[L.TA_APP] = projected, target, delta
    row[L.TA_CLOSE], row[L.TA_OPEN] = closing, abs(delta) - closing
    adjustment = TargetAdjustment(adjustment_id="a1", strategy_name="Book", symbol="AAA", projected_quantity=projected,
                                  target_quantity=target, requested_delta=delta, approved_delta=delta,
                                  close_quantity=closing, open_quantity=abs(delta) - closing, reason="planned")
    request = SimpleNamespace(owner_id="backtest", execution_boundary="next_open", session_id="7")
    expected = {**_order_for_adjustment(request, adjustment).to_dict(), "decision_id": "bar:7:next_open",
                "bar_index": 7}
    assert repr(_order_record("Book", "AAA", "next_open", 7, "a1", row)) == repr(expected)


def _oracle_target_payloads(raw, strategies, data, initial_capital, options):
    """Independent reference oracle built from ``raw['target_records']`` via ``program.target_records`` and
    ``TargetState``, without calling ``spec._target_payload``, ``results._prebuilt_target_result_payload``,
    ``results._target_result_payload``, or ``results.build_results_from_inputs``."""
    from types import SimpleNamespace

    from photontest.engine.core import layout as L
    from photontest.engine.core.program import target_records
    from photontest.engine.options import resolve_backtest_point_value
    from photontest.engine.results import TARGET_RESULT_SCHEMA_VERSION
    from photontest.engine.rust.spec import _is_target
    from photontest.engine.target_state import TargetState

    records = raw["target_records"]
    symbols = [str(x) for x in data["symbols"]]
    bar_dates = list(data.get("dates", pd.DatetimeIndex(data["grid"])))
    s, n = len(strategies), len(symbols)
    mask = np.asarray([_is_target(st) for st in strategies], dtype=np.bool_)
    is_tracker = [bool(getattr(st, "is_tracker", False)) for st in strategies]
    names_by_idx = [str(st.name) for st in strategies]

    I = np.full((L.NI, s, n), -1, dtype=np.int64)
    F = np.zeros((L.NF, s, n))
    I[L.I_TSIDE] = 0
    quantities = np.zeros((s, n))
    for si, j, side, shares in records["open"]:
        quantities[si, j] = side * shares
        if mask[si]:
            I[L.I_TSIDE, si, j] = int(side)
    for si, j, rank, value in records["prior"]:
        I[L.I_TPRIOR_SEQ, si, j] = rank
        F[L.F_TPRIOR, si, j] = value
    ai = np.zeros(L.NAI, dtype=np.int64)
    state = SimpleNamespace(I=I, F=F, LOT=np.zeros((0, L.NLT)), TD=records["td"], TS=records["ts"].reshape(-1, 1),
                            TA=records["ta"], TF=records["tf"], TE=records["te"], AI=ai)
    ai[L.AI_NTD], ai[L.AI_NTA], ai[L.AI_NTF], ai[L.AI_NTE] = (len(state.TD), len(state.TA), len(state.TF), len(state.TE))
    point_value = resolve_backtest_point_value(options, options.get("instrument_metadata_by_symbol"), symbols)
    target_state = TargetState.allocate(strategy_mask=mask, n_symbols=n)
    target_records(SimpleNamespace(TGT=mask), state, {
        "state": SimpleNamespace(target_state=target_state), "portfolio": SimpleNamespace(strategies=strategies),
        "target_symbol_names": symbols, "opts": dict(options), "point_value": point_value})
    last_prices = np.zeros(n)
    offsets = np.asarray(data["offsets"])
    close = np.asarray(data["C"], dtype=float)
    marks = records.get("marks")
    for j in range(n):
        if marks is not None and np.isfinite(marks[j]) and marks[j] > 0.0:
            last_prices[j] = marks[j]
            continue
        column = close[offsets[j]:offsets[j + 1]]
        finite = np.flatnonzero(np.isfinite(column))
        if finite.size:
            last_prices[j] = column[finite[-1]]

    all_adjustments = target_state.payload_adjustments()
    all_episodes = target_state.payload_episodes()
    held_positions = quantities != 0
    prior_targets = dict(target_state.prior_targets)
    all_real_target_names = {names_by_idx[i] for i in range(s) if mask[i] and not is_tracker[i]}
    account_rows = np.asarray([not flag for flag in is_tracker])

    def build_one(strategy_indices: set[int]) -> dict | None:
        if not any(mask[idx] for idx in strategy_indices):
            return None
        names = {names_by_idx[idx] for idx in strategy_indices if mask[idx]}
        adjustments = [dict(adj) for name, adj in all_adjustments if name in names]
        orders = [dict(order) for order in target_state.orders if str(order.get("strategy_name")) in names]
        fills = [
            dict(fill) for fill in target_state.fills
            if fill.get("strategy_index") is not None and int(fill["strategy_index"]) in strategy_indices
        ]
        external_fills = (
            [dict(fill) for fill in target_state.fills if fill.get("record_type") == "target_external_fill"]
            if names == all_real_target_names else []
        )
        episodes = [
            {
                **ep,
                "strategy_name": names_by_idx[int(ep["strategy_index"])],
                "symbol": symbols[int(ep["symbol_index"])],
                "net_pnl": float(ep["gross_pnl"] - ep["entry_commission"] - ep["exit_commission"] + ep["dividends"]),
                "record_role": "secondary_target_trade_episode",
            }
            for ep in all_episodes if int(ep["strategy_index"]) in strategy_indices
        ]
        decisions = [
            dict(dec) for dec in target_state.decisions
            if names.intersection(str(name) for name in dec.get("strategy_names", ()))
        ]
        for dec in decisions:
            boundary, bar = dec["execution_boundary"], int(dec["bar_index"])
            row = bar if boundary == "this_close" else bar - 1
            dec["event"] = "open" if boundary == "next_open" else "close"
            dec["decision_bar"] = pd.Timestamp(bar_dates[row]).isoformat() if 0 <= row < len(bar_dates) else None
        requested_notional = sum(
            abs(float(item["requested_delta"])) * float(item.get("reference_price", item.get("price", 0.0)))
            * float(item.get("point_value", 1.0))
            for item in adjustments
        )
        ordered_notional = sum(
            abs(float(item["approved_delta"])) * float(item.get("reference_price", item.get("price", 0.0)))
            * float(item.get("point_value", 1.0))
            for item in adjustments
        )
        metric_fills = (
            external_fills if names == all_real_target_names
            else [fill for fill in fills if fill.get("record_type") != "target_external_fill"]
        )
        filled_notional = sum(
            abs(float(fill["signed_quantity"])) * float(fill["execution_price"]) * float(fill.get("point_value", 1.0))
            for fill in metric_fills
        )
        pv = point_value if point_value is not None else float(fills[-1].get("point_value", 1.0) if fills else 1.0)
        account_quantities = np.sum(quantities[account_rows], axis=0)
        account_notionals = account_quantities * last_prices * pv
        external_long = float(np.nansum(np.maximum(account_notionals, 0.0)))
        external_short = float(np.nansum(np.maximum(-account_notionals, 0.0)))
        external_gross = external_long + external_short
        external_net = float(np.nansum(account_notionals))
        internal_gross = float(sum(
            abs(float(quantities[idx, sym_idx])) * float(last_prices[sym_idx])
            * (float(pv[sym_idx]) if isinstance(pv, np.ndarray) else pv)
            for idx in strategy_indices if mask[idx]
            for sym_idx in range(n) if held_positions[idx, sym_idx]
        ))
        tracking_error_notional = 0.0
        for idx in strategy_indices:
            if not mask[idx]:
                continue
            for sym_idx in range(n):
                actual = float(quantities[idx, sym_idx])
                target_val = float(prior_targets.get((idx, sym_idx), actual))
                if target_val == actual:
                    continue
                tracking_error_notional += (
                    abs(target_val - actual) * float(last_prices[sym_idx])
                    * (float(pv[sym_idx]) if isinstance(pv, np.ndarray) else pv)
                )
        capital = float(initial_capital)
        metrics = {
            "requested_notional": float(requested_notional),
            "ordered_notional": float(ordered_notional),
            "filled_notional": float(filled_notional),
            "turnover": float(filled_notional / capital) if capital > 0.0 else None,
            "tracking_error_notional": float(tracking_error_notional),
            "tracking_error_weight": float(tracking_error_notional / capital) if capital > 0.0 else None,
            "suppression_count": sum(1 for item in adjustments if item.get("reason") != "planned"),
            "decision_count": len(decisions),
            "adjustment_count": len(adjustments),
            "order_count": len(orders),
            "fill_count": len(metric_fills),
            "attribution_fill_count": sum(1 for fill in fills if fill.get("record_type") == "target_attribution_fill"),
            "error_count": sum(1 for dec in decisions if dec.get("status") == "error"),
            "external_long_notional": external_long,
            "external_short_notional": external_short,
            "external_gross_notional": external_gross,
            "external_net_notional": external_net,
            "internal_contributed_gross_notional": internal_gross,
        }
        return {
            "schema_version": TARGET_RESULT_SCHEMA_VERSION,
            "decisions": decisions,
            "adjustments": adjustments,
            "orders": orders,
            "fills": fills,
            "external_fills": external_fills,
            "trade_episodes": episodes,
            "metrics": metrics,
        }

    expected = {names_by_idx[i]: build_one({i}) for i in range(s)}
    real_indices = {i for i in range(s) if not is_tracker[i]}
    expected["PORTFOLIO"] = build_one(real_indices)
    return expected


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


ORACLE_CASES = {
    "event_owner_portfolio": lambda: _weights("SLOTS", return_portfolio=True),
    "trackers": lambda: _weights("SLOTS", trackers=True),
    "mixed_account": lambda: _weights("HOLD", extra=[AdvancedStrategy(
        name="Dip", side="long", entry_setup="C < MA(C, 5)", exit_rule="bars_held >= 3", max_positions=1,
        qty_type="percent", quantity=0.2)]),
    "target_among_orders_rust": lambda: _mixed({"core": "rust_only"}),
    "corpus_mode_rust": lambda: _corpus(1, "mode", RUST),
    "multi_target_rust": lambda: _multi_target({"core": "rust_only"}, policy={"min_trade_value": 10.0}),
}


@pytest.mark.parametrize("case", sorted(ORACLE_CASES))
def test_single_pass_assembly_matches_independent_oracle(case, monkeypatch):
    """Single-pass target assembly produces identical records (every key, value and order) to an independent
    TargetState oracle that does not call the new builder or results._target_result_payload."""
    import photontest.engine.rust.spec as spec

    captured: dict = {}
    orig_assemble = spec.assemble

    def spy_assemble(raw, strategies, data, initial_capital, options, *args, **kwargs):
        snap = {**raw, "target_records": dict(raw["target_records"])}
        new_results = orig_assemble(raw, strategies, data, initial_capital, options, *args, **kwargs)
        captured["new"] = new_results
        captured["oracle"] = _oracle_target_payloads(snap, strategies, data, initial_capital, options)
        return new_results

    monkeypatch.setattr(spec, "assemble", spy_assemble)
    ORACLE_CASES[case]()
    new_rows, oracle = captured["new"], captured["oracle"]
    for row in new_rows:
        name = row.get("strategy_name")
        if name == "UNALLOCATED_CASH":
            assert "target" not in row
            continue
        expected = oracle[name]
        assert ("target" in row) == (expected is not None), (case, name)
        if expected is None:
            continue
        nt = row["target"]
        assert list(nt) == list(expected), (case, name)
        assert repr(nt["metrics"]) == repr(expected["metrics"]), (case, name)
        for key in ("decisions", "adjustments", "orders", "fills", "external_fills", "trade_episodes"):
            assert len(nt[key]) == len(expected[key]), (case, name, key)
            for actual_item, expected_item in zip(nt[key], expected[key]):
                assert repr(actual_item) == repr(expected_item), (case, name, key)


@pytest.mark.parametrize("core_name, core", [("rust", {"core": "rust_only"}), ("python_kernel", KERNEL),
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


@pytest.mark.parametrize("core", [{"core": "rust_only"}, KERNEL])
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
