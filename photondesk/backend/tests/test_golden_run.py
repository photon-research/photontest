"""Golden-run contract drift detector (R-0/F1).

Cures the "real-engine output ≠ frontend fixtures" failure mode by pinning the
SHAPE of a real ``demo_etf`` multi-strategy backtest. Runs the live engine and
asserts the committed snapshot's key set + per-key types still hold. If the
engine adds / renames / retypes a ``metrics`` or ``trades[]`` field, this fails
loudly — regenerate the snapshot with ``tests/golden/regenerate_golden.py`` and
update the frontend contract test if the change is intentional.

Values are deliberately NOT asserted (non-deterministic across engine tweaks);
only the structural contract is.

Run with the ROOT venv:
  cd photondesk/backend && \
    .venv/bin/python \
      -m pytest -q tests/test_golden_run.py
"""

import json

import pytest

from tests.golden.shape import (
    SNAPSHOT_PATH,
    metric_type_map,
    run_golden_backtest,
    trade_type_map,
)


@pytest.fixture(scope="module")
def snapshot() -> dict:
    assert SNAPSHOT_PATH.exists(), (
        f"golden snapshot missing at {SNAPSHOT_PATH}; "
        "regenerate with `python -m tests.golden.regenerate_golden`"
    )
    return json.loads(SNAPSHOT_PATH.read_text())


@pytest.fixture(scope="module")
def live_run():
    run = run_golden_backtest()
    assert run.status == "completed", f"golden backtest failed: {run.error_message}"
    return run


def test_golden_snapshot_is_multi_strategy(snapshot):
    """The pinned run must carry >1 strategy so the breakdown contract is real."""
    assert len(snapshot["strategy_names"]) >= 2
    assert len(snapshot["trade_types"]) > 0
    assert len(snapshot["metric_types"]) > 0


def test_live_metrics_match_snapshot_shape(live_run, snapshot):
    """Metric key SET + per-key TYPES must match the committed contract."""
    live = metric_type_map(live_run.metrics or {})
    expected = snapshot["metric_types"]

    missing = sorted(set(expected) - set(live))
    added = sorted(set(live) - set(expected))
    assert not missing, f"engine dropped metric keys vs golden: {missing}"
    assert not added, (
        f"engine added metric keys not in golden: {added}; "
        "regenerate the snapshot if intentional"
    )

    retyped = {k: (expected[k], live[k]) for k in expected if expected[k] != live[k]}
    # Missing winner statistics are null, while the seeded-noise demo can also
    # produce winners. Keep the stored structural golden in either case.
    if not any(float(t.get("pnl") or 0.) > 0 for t in live_run.trades):
        for key in ("AvgWin", "WinLen"):
            assert live[key] == "null"
            retyped.pop(key, None)
    assert not retyped, f"metric key types drifted (expected, got): {retyped}"


def test_live_trades_match_snapshot_shape(live_run, snapshot):
    """Trade item key SET + per-key TYPES must match the committed contract.

    Asserts "a trade with these keys exists" (union across all trades), NOT an
    ordering-dependent trades[0].
    """
    trades = live_run.trades or []
    assert trades, "golden run produced no trades"

    live = trade_type_map(trades)
    expected = snapshot["trade_types"]

    missing = sorted(set(expected) - set(live))
    added = sorted(set(live) - set(expected))
    assert not missing, f"engine dropped trade keys vs golden: {missing}"
    assert not added, (
        f"engine added trade keys not in golden: {added}; "
        "regenerate the snapshot if intentional"
    )

    retyped = {k: (expected[k], live[k]) for k in expected if expected[k] != live[k]}
    assert not retyped, f"trade key types drifted (expected, got): {retyped}"


def test_live_trades_carry_strategy_name(live_run, snapshot):
    """The normalization bridge surfaces strategy_name on every trade so the
    frontend breakdown never collapses to a single 'Portfolio'."""
    names = {t.get("strategy_name") for t in (live_run.trades or [])}
    assert None not in names
    assert names == set(snapshot["strategy_names"])


# The engine↔PhotonDesk trade-record contract (financial realism, P1.13/P1.15).
# ``point_value`` (contract multiplier), ``qty_in`` (entered quantity) and
# ``qty_out`` (exited quantity) are the keys the money-path normalization relies
# on (e.g. ``pnl_pct`` scales the notional basis by ``point_value`` so futures
# returns are not inflated). They are part of the pinned contract: the snapshot
# MUST declare them and the live engine MUST still emit them, both typed float.
TRADE_CONTRACT_KEYS = ("point_value", "qty_in", "qty_out")


def test_snapshot_declares_financial_realism_trade_keys(snapshot):
    """The committed contract pins the financial-realism trade keys as float."""
    expected = snapshot["trade_types"]
    for key in TRADE_CONTRACT_KEYS:
        assert key in expected, (
            f"golden snapshot missing financial-realism trade key {key!r}; "
            "regenerate with `python -m tests.golden.regenerate_golden`"
        )
        assert expected[key] == "float", (
            f"golden snapshot trade key {key!r} should be typed float, "
            f"got {expected[key]!r}"
        )


def test_live_trades_carry_financial_realism_keys(live_run):
    """The live engine still emits point_value/qty_in/qty_out as floats."""
    live = trade_type_map(live_run.trades or [])
    for key in TRADE_CONTRACT_KEYS:
        assert key in live, f"engine dropped financial-realism trade key {key!r}"
        assert live[key] == "float", (
            f"engine retyped trade key {key!r} (expected float, got {live[key]!r})"
        )
