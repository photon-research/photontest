from __future__ import annotations

import pytest

from photondesk.db import get_connection, init_db
from photondesk.services.run_store import RunStore


@pytest.fixture()
def run_store(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    connection = get_connection(db_path)
    connection.execute(
        "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("sess1", "Test", 0, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
    )
    connection.commit()
    yield RunStore(connection)
    connection.close()


def test_completed_run_round_trips_canonical_benchmark_metrics(run_store) -> None:
    run = run_store.create_run("sess1", {}, "fixture")
    benchmark_metrics = {
        "status": "available",
        "benchmark_id": "fixture:BM",
        "benchmark_label": "Benchmark: BM",
        "periods_per_year": 365,
        "interval": {"start": "2025-01-01", "end": "2025-01-03", "observations": 3},
        "benchmark": {"CAGR": 0.2, "Sharpe": 1.1},
        "relative": {"Beta": 0.8},
    }
    run_store.complete_run(
        run.id,
        {"Sharpe": 1.2},
        {"dates": ["2025-01-01", "2025-01-02", "2025-01-03"], "curves": {}},
        [],
        10,
        benchmark_metrics=benchmark_metrics,
    )

    loaded = run_store.get(run.id)

    assert loaded is not None
    assert loaded.benchmark_metrics == benchmark_metrics


def test_old_daily_report_uses_canonical_backend_comparison(run_store) -> None:
    run = run_store.create_run(
        "sess1",
        {"engine_options": {"timeframe": "1d", "trading_days_per_year": 252}},
        "fixture",
    )
    run_store.complete_run(
        run.id,
        {"Sharpe": 1.2},
        {
            "dates": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-06"],
            "curves": {
                "Combined": [100.0, 101.0, 100.0, 104.0],
                "Benchmark: BM": [100.0, 100.5, 101.0, 102.0],
            },
        },
        [],
        10,
    )

    loaded = run_store.get(run.id)

    assert loaded is not None
    assert loaded.benchmark_metrics["status"] == "available"
    assert loaded.benchmark_metrics["periods_per_year"] == 252


def test_old_daily_report_without_annualization_metadata_is_unavailable(run_store) -> None:
    run = run_store.create_run("sess1", {}, "fixture")
    run_store.complete_run(
        run.id,
        {},
        {
            "dates": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "curves": {
                "Combined": [100.0, 101.0, 102.0],
                "Benchmark: BM": [100.0, 100.5, 101.0],
            },
        },
        [],
        10,
    )

    loaded = run_store.get(run.id)

    assert loaded is not None
    assert loaded.benchmark_metrics["status"] == "unavailable"
    assert "annualization metadata" in loaded.benchmark_metrics["diagnostic"]


def test_old_timestamped_report_without_session_metadata_is_unavailable(run_store) -> None:
    run = run_store.create_run("sess1", {}, "fixture")
    run_store.complete_run(
        run.id,
        {},
        {
            "dates": ["2025-01-01T09:00:00Z", "2025-01-01T10:00:00Z"],
            "curves": {
                "Combined": [100.0, 101.0],
                "Benchmark: BM": [100.0, 100.5],
            },
        },
        [],
        10,
    )

    loaded = run_store.get(run.id)

    assert loaded is not None
    assert loaded.benchmark_metrics["status"] == "unavailable"
    assert "session metadata" in loaded.benchmark_metrics["diagnostic"]
