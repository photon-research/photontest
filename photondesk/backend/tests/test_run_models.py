"""Tests for Run Pydantic models."""

from photondesk.models import RunSummary, RunOut


def test_run_summary_fields():
    s = RunSummary(
        id="r001",
        session_id="s001",
        run_number=1,
        status="completed",
        sharpe=1.42,
        created_at="2026-01-01T00:00:00Z",
        duration_ms=1500,
    )
    assert s.id == "r001"
    assert s.sharpe == 1.42
    assert s.duration_ms == 1500


def test_run_summary_defaults():
    s = RunSummary(
        id="r001",
        session_id="s001",
        run_number=1,
        status="pending",
        created_at="2026-01-01T00:00:00Z",
    )
    assert s.sharpe is None
    assert s.duration_ms is None
    assert s.error_message is None


def test_run_out_full():
    r = RunOut(
        id="r001",
        session_id="s001",
        run_number=1,
        portfolio_config={"name": "Test"},
        data_source="demo_etf",
        status="completed",
        metrics={"Sharpe": 1.42, "CAGR": 0.12},
        equity_series={"dates": ["2020-01-01"], "curves": {"Combined": [100000]}},
        trades=[{"symbol": "SPY", "pnl": 100}],
        duration_ms=1500,
        created_at="2026-01-01T00:00:00Z",
    )
    assert r.metrics["Sharpe"] == 1.42
    assert r.equity_series["dates"] == ["2020-01-01"]
    assert len(r.trades) == 1


def test_run_out_defaults():
    r = RunOut(
        id="r001",
        session_id="s001",
        run_number=1,
        status="pending",
        created_at="2026-01-01T00:00:00Z",
    )
    assert r.portfolio_config is None
    assert r.metrics is None
    assert r.equity_series is None
    assert r.trades is None
    assert r.error_message is None
