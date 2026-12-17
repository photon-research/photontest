"""Helpers for the golden-run contract test (R-0/F1).

Runs ONE real ``demo_etf`` multi-strategy backtest and reduces it to a
JSON-serializable *shape* description: the set of ``metrics`` keys with their
types and the set of ``trades[]`` item keys with their types. Values are NOT
asserted on (they are non-deterministic across engine tweaks); only the
structural contract is — adding/renaming/retyping a field trips the drift test.

A small slice of REAL metric/trade values is also captured so the frontend
contract test can feed engine-shaped data through ``metricFormat`` /
``computeStrategyStats`` and prove no ``NaN``/``undefined`` renders.

The canonical config lives here so both ``test_golden_run.py`` and the
``regenerate_golden.py`` script stay in lock-step.
"""

from __future__ import annotations

from pathlib import Path

SNAPSHOT_PATH = Path(__file__).with_name("demo_run_shape.json")

# A real, locally-runnable demo_etf MULTI-strategy config (mirrors the
# test_run_manager / test_bars_api fixtures, which prove demo_etf runs here).
# Two strategies so the trade set carries >1 strategy_name (P0-4 breakdown).
GOLDEN_CONFIG: dict = {
    "name": "GoldenContract",
    "description": "",
    "strategies": [
        {
            "name": "RSI2",
            "side": "long",
            "entry_setup": "RSI(2) < 15",
            "exit_rule": "RSI(2) > 50",
            "max_positions": 5,
            "qty_type": "percent",
            "quantity": 0.2,
            "indicators": [],
        },
        {
            "name": "RSI5",
            "side": "long",
            "entry_setup": "RSI(5) < 25",
            "exit_rule": "RSI(5) > 60",
            "max_positions": 5,
            "qty_type": "percent",
            "quantity": 0.2,
            "indicators": [],
        },
    ],
    "initial_capital": 100000,
    "data_source": "demo_etf",
    "start_date": "2020-01-01",
    "end_date": "2022-01-01",
    "engine_options": {},
}


def _type_name(value: object) -> str:
    """Stable, JSON-friendly type label. bool before int (bool is an int)."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if value is None:
        return "null"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def metric_type_map(metrics: dict) -> dict[str, str]:
    """key -> type label for a metrics dict."""
    return {k: _type_name(v) for k, v in metrics.items()}


def trade_type_map(trades: list[dict]) -> dict[str, str]:
    """Union of trade keys -> type label, scanned across ALL trades so an
    occasionally-absent key still appears in the contract."""
    out: dict[str, str] = {}
    for t in trades:
        if not isinstance(t, dict):
            continue
        for k, v in t.items():
            out.setdefault(k, _type_name(v))
    return out


def run_golden_backtest():
    """Execute the canonical demo_etf multi-strategy run and return the RunOut.

    Uses the real photontest adapter (no mocks); requires the ROOT venv.
    """
    import tempfile

    from photondesk.db import get_connection, init_db
    from photondesk.services.run_manager import RunManager
    from photondesk.services.run_store import RunStore

    tmp = Path(tempfile.mkdtemp()) / "golden.db"
    init_db(tmp)
    conn = get_connection(tmp)
    try:
        conn.execute(
            "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("golden", "Golden", 0, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
        )
        conn.commit()
        manager = RunManager(RunStore(conn))
        return manager.execute_run("golden", GOLDEN_CONFIG)
    finally:
        conn.close()


def build_snapshot(run) -> dict:
    """Reduce a completed RunOut to the committed golden-snapshot dict.

    Captures (a) the structural contract (key -> type maps) and (b) a small
    slice of real values for the frontend formatter contract.
    """
    metrics = run.metrics or {}
    trades = run.trades or []
    # One representative trade per strategy so the frontend slice exercises the
    # multi-strategy grouping without bloating the fixture.
    sample_trades: list[dict] = []
    seen: set = set()
    for t in trades:
        name = t.get("strategy_name") or t.get("strategy")
        if name not in seen:
            seen.add(name)
            sample_trades.append(t)
    return {
        "_comment": (
            "Golden contract snapshot (R-0/F1). SHAPE not values: *_types are the "
            "structural contract checked by test_golden_run.py. 'metrics'/'trades' "
            "are a real slice the frontend contract test feeds through formatters. "
            "This is the engine<->PhotonDesk trade-record contract: trade_types "
            "includes the financial-realism keys point_value (contract multiplier), "
            "qty_in (entered quantity) and qty_out (exited quantity) that the "
            "money-path normalization depends on (P1.13/P1.15). Regenerate with "
            "tests/golden/regenerate_golden.py after an intended engine field change."
        ),
        "config": GOLDEN_CONFIG,
        "metric_types": metric_type_map(metrics),
        "trade_types": trade_type_map(trades),
        "strategy_names": sorted(
            {t.get("strategy_name") for t in trades if t.get("strategy_name")}
        ),
        "metrics": metrics,
        "trades": sample_trades,
    }
