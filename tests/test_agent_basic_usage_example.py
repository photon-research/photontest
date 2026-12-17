from __future__ import annotations

from pathlib import Path

from examples import agent_basic_usage


class FakeSession:
    outcome: dict
    instances: list[FakeSession] = []

    def __init__(self, _config) -> None:
        self.saved_path: Path | None = None
        self.instances.append(self)

    def list_datasets(self) -> list:
        return []

    def list_portfolios(self) -> list:
        return []

    def validate_portfolio(self, _config) -> dict:
        return {"valid": True, "errors": [], "warnings": []}

    def run_backtest_and_wait(self, **_kwargs) -> dict:
        return self.outcome

    def save(self, path: Path) -> Path:
        self.saved_path = path
        return path


def test_main_saves_to_requested_output_and_prints_metric_units(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    FakeSession.outcome = {
        "status": "completed",
        "metrics": {"NetProfit": 12_500.0, "ROR": 0.125, "MaxDD": -12.5},
    }
    monkeypatch.setattr(agent_basic_usage, "AgentSession", FakeSession)

    status = agent_basic_usage.main(output_dir=tmp_path / "scratch")

    output = capsys.readouterr().out
    assert status == 0
    assert "Total Return: 12.50%" in output
    assert "ROR: 12.50%" in output
    assert "Max Drawdown: -12.50%" in output
    assert "CAGR:" not in output
    assert FakeSession.instances[-1].saved_path == tmp_path / "scratch" / "session.json"


def test_main_returns_failure_for_failed_backtest(monkeypatch, tmp_path: Path) -> None:
    FakeSession.outcome = {"status": "failed", "metrics": {}, "error": "fixture failure"}
    monkeypatch.setattr(agent_basic_usage, "AgentSession", FakeSession)

    status = agent_basic_usage.main(output_dir=tmp_path)

    assert status == 1


def test_output_dir_cli_option() -> None:
    args = agent_basic_usage.parse_args(["--output-dir", "/tmp/example-output"])

    assert args.output_dir == Path("/tmp/example-output")
