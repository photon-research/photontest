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
