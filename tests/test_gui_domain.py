"""Tests for the canonical app-services domain models."""
import pytest
import tempfile
from pathlib import Path
from datetime import datetime, timezone

from photontest.app_services.domain.models import RunSpec, RunRecord, RunStatus, ResultModel


class TestRunSpec:
    def test_create_basic(self):
        spec = RunSpec(
            portfolio_name="TestPortfolio",
            data_source="/path/to/data.csv",
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        assert spec.portfolio_name == "TestPortfolio"
        assert spec.initial_capital == 100_000.0
    
    def test_to_from_json(self):
        spec = RunSpec(
            portfolio_name="Test",
            data_source="test.csv",
            start_date="2024-01-01",
            end_date="2024-06-30",
            engine_options={"shared_cash": True},
            tags=["backtest", "test"],
        )
        json_str = spec.to_json()
        restored = RunSpec.from_json(json_str)
        assert restored.portfolio_name == spec.portfolio_name
        assert restored.engine_options == spec.engine_options
        assert restored.tags == spec.tags
    
    def test_fingerprint_stable(self):
        spec1 = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        spec2 = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        assert spec1.fingerprint() == spec2.fingerprint()
    
    def test_fingerprint_excludes_tags(self):
        spec1 = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31", tags=["a"])
        spec2 = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31", tags=["b"])
        assert spec1.fingerprint() == spec2.fingerprint()
    
    def test_fingerprint_differs_on_params(self):
        spec1 = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        spec2 = RunSpec("P", "d.csv", "2024-01-01", "2024-06-30")
        assert spec1.fingerprint() != spec2.fingerprint()


class TestRunRecord:
    def test_create(self):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = RunRecord.create(spec)
        assert record.status == RunStatus.PENDING
        assert len(record.run_id) == 12
        assert record.created_at is not None
    
    def test_to_from_row(self):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = RunRecord.create(spec)
        record.status = RunStatus.RUNNING
        record.started_at = datetime.now(timezone.utc)
        record.progress_pct = 50.0
        record.progress_phase = "backtest"
        row = record.to_row()
        restored = RunRecord.from_row(row)
        assert restored.run_id == record.run_id
        assert restored.status == RunStatus.RUNNING
        assert restored.progress_pct == 50.0


class TestResultModel:
    def test_to_from_json(self):
        result = ResultModel(
            run_id="abc123",
            portfolio_metrics={"CAGR": 0.15, "Sharpe": 1.2},
            strategy_metrics=[{"name": "S1", "CAGR": 0.15}],
            equity_curves={"Combined": [100000, 101000, 102000]},
            equity_dates=["2024-01-01", "2024-01-02", "2024-01-03"],
            drawdowns={"Combined": [0.0, -0.01, -0.005]},
            trades=[{"symbol": "TEST", "pnl": 1000}],
        )
        json_str = result.to_json()
        restored = ResultModel.from_json(json_str)
        assert restored.run_id == "abc123"
        assert restored.portfolio_metrics["Sharpe"] == 1.2
        assert len(restored.equity_curves["Combined"]) == 3

    def test_direct_serialization_refuses_non_finite_payloads(self):
        result = ResultModel(
            run_id="unsafe",
            portfolio_metrics={"ProfitFactor": float("inf")},
            strategy_metrics=[],
            equity_curves={"Combined": [100000.0]},
            equity_dates=["2024-01-01"],
            drawdowns={"Combined": [0.0]},
            trades=[],
        )

        with pytest.raises(ValueError, match="JSON"):
            result.to_persisted_json()


