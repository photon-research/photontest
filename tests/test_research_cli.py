from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from photontest.research.cli import main
from photontest.research import cli
from photontest.research.optimizer import OptimizeResult, Trial
from photontest.research.trial_registry import TrialRegistry


@pytest.fixture(autouse=True)
def _bound_test_build_identity(request, monkeypatch):
    if request.node.name in {
        "test_source_digest_fallback_is_not_constant_unknown",
        "test_dirty_source_checkout_disables_cli_checkpoint_identity",
        "test_resume_refuses_unknown_code_identity_without_explicit_digest",
    }:
        return
    monkeypatch.setattr(cli, "_git_revision", lambda _explicit=None: "explicit:test-build")


def _write_inputs(root: Path) -> Path:
    dates = pd.date_range("2024-01-01", periods=80, freq="D")
    close = [100.0 + i * 0.25 for i in range(len(dates))]
    pd.DataFrame({
        "date": dates,
        "open": [v - 0.1 for v in close],
        "high": [v + 0.2 for v in close],
        "low": [v - 0.2 for v in close],
        "close": close,
        "volume": [1000] * len(dates),
    }).to_csv(root / "bars.csv", index=False)
    config = {
        "mode": "sweep",
        "portfolio": {
            "schema_version": "photontest.portfolio.v1",
            "name": "phase_o_cli",
            "data_source": "bars.csv",
            "start_date": "2024-01-01",
            "end_date": "2024-04-01",
            # the commission_fixed grid is charged only under fee_model='commission' (L2: refused under
            # price_impact; before, every cell ran uncosted and identical)
            "engine_options": {"fee_model": "commission"},
            "strategies": [{
                "name": "trend",
                "side": "long",
                "entry_setup": "C > 0",
                "exit_rule": "bars_held >= 5",
                "max_positions": 1,
                "qty_type": "percent",
                "quantity": 0.5,
                "indicators": ["ma"],
            }],
        },
        "param_space": {"engine.commission_fixed": [0.0, 1.0, 2.0]},
        "objective": "sharpe",
        "direction": "max",
        "method": "grid",
        "seed": 13,
        "n_workers": 1,
        "code_digest": "test-build",
    }
    path = root / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_cli_writes_parquet_manifest_and_resume_is_byte_identical(tmp_path: Path) -> None:
    config = _write_inputs(tmp_path)
    partial = tmp_path / "partial"
    assert main(["--config", str(config), "--output", str(partial), "--stop-after", "1"]) == 0
    assert json.loads((partial / "manifest.json").read_text(encoding="utf-8"))["status"] == "partial"
    assert (partial / "results.parquet").is_file()

    assert main(["--config", str(config), "--output", str(partial), "--resume"]) == 0
    resumed_results = (partial / "results.parquet").read_bytes()
    resumed_manifest = (partial / "manifest.json").read_bytes()

    uninterrupted = tmp_path / "uninterrupted"
    assert main(["--config", str(config), "--output", str(uninterrupted)]) == 0
    assert resumed_results == (uninterrupted / "results.parquet").read_bytes()
    assert resumed_manifest == (uninterrupted / "manifest.json").read_bytes()
    manifest = json.loads((partial / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["n_completed"] == manifest["n_cells"] == 3
    assert manifest["provenance"]["schema_version"] == "photontest.research-provenance.v1"

def test_cli_wfo_writes_window_parquet_and_manifest(tmp_path: Path) -> None:
    config_path = _write_inputs(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["mode"] = "wfo"
    config["wfo"] = {
        "in_sample_bars": 20,
        "oos_bars": 10,
        "step_bars": 10,
        "anchored": True,
        "warmup_bars": 5,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "wfo"
    assert main(["--config", str(config_path), "--output", str(output)]) == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifact_type"] == "wfo"
    assert manifest["windows_used"]
    assert (output / "results.parquet").is_file()


@pytest.mark.parametrize("mode", ["sweep", "wfo"])
def test_cli_rejects_oos_labeled_objective_before_artifact_creation(
    tmp_path: Path, mode: str,
) -> None:
    config_path = _write_inputs(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["mode"] = mode
    config["objective"] = "sharpe_oos"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / f"invalid-{mode}"

    assert main(["--config", str(config_path), "--output", str(output)]) == 2
    assert not output.exists()


def test_cli_wfo_resumes_completed_window_prefix_byte_identically(tmp_path: Path) -> None:
    config_path = _write_inputs(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["mode"] = "wfo"
    config["wfo"] = {
        "in_sample_bars": 20, "oos_bars": 10, "step_bars": 10,
        "anchored": True, "warmup_bars": 5,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    resumed = tmp_path / "wfo-resumed"
    assert main([
        "--config", str(config_path), "--output", str(resumed), "--stop-after", "1",
    ]) == 0
    assert not (resumed / "manifest.json").exists()
    assert main(["--config", str(config_path), "--output", str(resumed), "--resume"]) == 0

    uninterrupted = tmp_path / "wfo-uninterrupted"
    assert main(["--config", str(config_path), "--output", str(uninterrupted)]) == 0
    assert (resumed / "results.parquet").read_bytes() == (
        uninterrupted / "results.parquet"
    ).read_bytes()
    assert (resumed / "manifest.json").read_bytes() == (
        uninterrupted / "manifest.json"
    ).read_bytes()


def test_cli_wfo_resume_refuses_changed_window_identity(tmp_path: Path) -> None:
    config_path = _write_inputs(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["mode"] = "wfo"
    config["wfo"] = {
        "in_sample_bars": 20,
        "oos_bars": 10,
        "step_bars": 10,
        "anchored": True,
        "warmup_bars": 5,
        "error_policy": "skip",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "wfo-mismatch"
    assert main([
        "--config", str(config_path), "--output", str(output), "--stop-after", "1",
    ]) == 0

    config["wfo"]["warmup_bars"] = 6
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert main(["--config", str(config_path), "--output", str(output), "--resume"]) == 2

def test_completed_trial_registry_is_content_addressed_and_reopenable(tmp_path: Path) -> None:
    path = tmp_path / "trials.sqlite3"
    first = TrialRegistry(path)
    first.record_completed_trial("config-a", "cell-a", {"status": "ok", "value": 3})
    assert first.get_completed_trial("config-a", "cell-a") == {"status": "ok", "value": 3}
    first.close()
    second = TrialRegistry(path)
    assert second.get_completed_trial("config-a", "cell-a") == {"status": "ok", "value": 3}
    assert second.get_completed_trial("config-a", "cell-b") is None
    second.close()


def test_resume_identity_refuses_changed_resolved_initial_capital(tmp_path: Path) -> None:
    config_path = _write_inputs(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["initial_capital"] = 100000
    config_path.write_text(json.dumps(config), encoding="utf-8")
    baseline = tmp_path / "baseline"
    assert main(["--config", str(config_path), "--output", str(baseline)]) == 0

    partial = tmp_path / "partial-capital"
    assert main([
        "--config", str(config_path), "--output", str(partial), "--stop-after", "1",
    ]) == 0
    config["initial_capital"] = 200000
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert main(["--config", str(config_path), "--output", str(partial), "--resume"]) == 2
    partial_manifest = json.loads((partial / "manifest.json").read_text(encoding="utf-8"))
    assert partial_manifest["execution_inputs"]["initial_capital"] == 100000.0


def test_resume_refuses_unknown_code_identity_without_explicit_digest(tmp_path: Path, monkeypatch) -> None:
    from photontest.research import cli

    config = _write_inputs(tmp_path)
    monkeypatch.setattr(cli, "_git_revision", lambda explicit_digest=None: "unknown")
    assert main([
        "--config", str(config), "--output", str(tmp_path / "out"), "--resume",
    ]) == 2


def test_source_digest_fallback_is_not_constant_unknown(monkeypatch) -> None:
    from photontest.research import cli, optimization_identity

    def fail_git(*_args, **_kwargs):
        raise OSError("git unavailable")

    monkeypatch.setattr(cli.subprocess, "run", fail_git)
    monkeypatch.setattr(
        optimization_identity,
        "resolve_implementation_identity",
        lambda **_kwargs: (None, False),
    )
    assert cli._git_revision().startswith("installed-source:")
    assert cli._git_revision("immutable-test-digest") == "explicit:immutable-test-digest"


def test_dirty_source_checkout_disables_cli_checkpoint_identity(monkeypatch) -> None:
    from photontest.research import optimization_identity

    monkeypatch.setattr(
        optimization_identity,
        "resolve_implementation_identity",
        lambda **_kwargs: ("git:abc:tree:def", True),
    )
    assert cli._git_revision() == "unknown"

def test_cli_resume_keeps_terminal_error_cells_and_rejects_retry_flag(
    tmp_path: Path, monkeypatch
) -> None:
    config = _write_inputs(tmp_path)
    calls = {"n": 0}

    def fake_optimize(build, cache, work_items, **kwargs):
        calls["n"] += 1
        item = work_items[0]
        trial = Trial(
            item.ordinal, dict(item.config), None, {}, "error", "synthetic failure",
        )
        return OptimizeResult(
            best=None, trials=[trial], n_trials=1,
            direction=str(kwargs.get("direction", "max")),
            method=str(kwargs.get("method", "grid")),
            seed=int(kwargs.get("seed", 0)),
        )

    monkeypatch.setattr(cli, "optimize_work_items", fake_optimize)
    output = tmp_path / "error-resume"
    assert main(["--config", str(config), "--output", str(output), "--stop-after", "1"]) == 0
    first = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert first["status"] == "partial"
    assert first["n_ok"] == 0
    assert first["n_error"] == 1

    assert main(["--config", str(config), "--output", str(output), "--resume"]) == 0
    assert calls["n"] == 3
    assert main([
        "--config", str(config), "--output", str(output), "--resume", "--keep-errors",
    ]) == 2
    assert calls["n"] == 3
    final = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert final["status"] == "failed"
    assert final["n_error"] == 3


def test_cli_sweep_dispatches_worker_sized_chunks_and_records_workers(
    tmp_path: Path, monkeypatch,
) -> None:
    config = _write_inputs(tmp_path)
    calls = []

    def fake_optimize(build, cache, work_items, **kwargs):
        calls.append((list(work_items), int(kwargs["n_workers"])))
        trials = [
            Trial(item.ordinal, dict(item.config), None, {}, "error", "synthetic failure")
            for item in work_items
        ]
        return OptimizeResult(
            best=None,
            trials=trials,
            n_trials=len(trials),
            direction=str(kwargs.get("direction", "max")),
            method=str(kwargs.get("method", "grid")),
            seed=int(kwargs.get("seed", 0)),
        )

    monkeypatch.setenv("PHOTONTEST_TRIAL_REGISTRY_PATH", str(tmp_path / "registry.db"))
    monkeypatch.setattr(cli, "optimize_work_items", fake_optimize)
    output = tmp_path / "chunked"

    assert main([
        "--config", str(config), "--output", str(output), "--workers", "2",
    ]) == 0

    assert [len(cells) for cells, _workers in calls] == [2, 1]
    assert all(workers == 2 for _cells, workers in calls)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["workers"] == 2
    assert manifest["n_completed"] == manifest["n_cells"] == 3


def test_cli_resume_refuses_environment_mismatch_without_override(
    tmp_path: Path, monkeypatch,
) -> None:
    config = _write_inputs(tmp_path)
    output = tmp_path / "env-resume"
    assert main(["--config", str(config), "--output", str(output), "--stop-after", "1"]) == 0
    original_fingerprint = cli._environment_fingerprint()
    changed = dict(original_fingerprint)
    changed["test_override"] = True
    monkeypatch.setattr(cli, "_environment_fingerprint", lambda: changed)
    assert main(["--config", str(config), "--output", str(output), "--resume"]) == 2
    assert main([
        "--config", str(config), "--output", str(output), "--resume",
        "--ignore-env-mismatch",
    ]) == 2


def test_cli_wfo_rejects_workers_until_nested_routing_exists(tmp_path: Path) -> None:
    config_path = _write_inputs(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["mode"] = "wfo"
    config["wfo"] = {
        "in_sample_bars": 20, "oos_bars": 10, "step_bars": 10,
        "anchored": True, "warmup_bars": 5,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert main([
        "--config", str(config_path), "--output", str(tmp_path / "wfo-workers"),
        "--workers", "2",
    ]) == 2


# --- P2: sealed holdout --------------------------------------------------------------------

def _holdout_rows(registry: Path, key: str = "phase_o_cli") -> list[dict]:
    reg = TrialRegistry(registry)
    try:
        return reg.holdout_opens(key)
    finally:
        reg.close()


def _manifest_inputs(output: Path) -> dict:
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))["execution_inputs"]


def test_holdout_start_seals_the_research_sample(tmp_path: Path, capsys) -> None:
    config_path = _write_inputs(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    args = cli.build_parser().parse_args(["--config", str(config_path), "--holdout-start", "2024-03-01"])
    _portfolio, _options, data, _digest, _raw, inputs = cli._load_inputs(config_path, config, args)
    assert data.index.get_level_values(0).max() == pd.Timestamp("2024-02-29")
    assert inputs["holdout_start"] == "2024-03-01"

    registry = tmp_path / "registry.db"
    output = tmp_path / "sealed"
    assert main(["--config", str(config_path), "--output", str(output), "--registry", str(registry),
                 "--holdout-start", "2024-03-01"]) == 0
    assert "holdout sealed from 2024-03-01" in capsys.readouterr().err
    assert _manifest_inputs(output)["holdout_start"] == "2024-03-01"
    assert _holdout_rows(registry) == []


def test_no_holdout_says_so_and_leaves_inputs_unchanged(tmp_path: Path, capsys) -> None:
    config_path = _write_inputs(tmp_path)
    registry = tmp_path / "registry.db"
    output = tmp_path / "plain"
    assert main(["--config", str(config_path), "--output", str(output), "--registry", str(registry)]) == 0
    assert "no holdout set" in capsys.readouterr().err
    inputs = _manifest_inputs(output)
    assert "holdout_start" not in inputs and "holdout_opened" not in inputs
    assert _holdout_rows(registry) == []


def test_holdout_opening_is_logged_once_and_a_second_look_needs_reopen(tmp_path: Path, capsys) -> None:
    config_path = _write_inputs(tmp_path)
    registry = tmp_path / "registry.db"
    base = ["--config", str(config_path), "--registry", str(registry), "--holdout-start", "2024-03-01"]

    assert main([*base, "--output", str(tmp_path / "open1"), "--open-holdout", "final check"]) == 0
    assert "OPENED" in capsys.readouterr().err
    rows = _holdout_rows(registry)
    assert [row["reason"] for row in rows] == ["final check"]
    assert rows[0]["holdout_start"] == "2024-03-01"
    assert rows[0]["data_end"].startswith("2024-03-20")
    assert _manifest_inputs(tmp_path / "open1")["holdout_opened"] is True

    # A retuned config (new param space, so a new trial key) is still the same holdout family.
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["param_space"] = {"engine.commission_fixed": [0.5, 1.5]}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert main([*base, "--output", str(tmp_path / "open2"), "--open-holdout", "peek"]) == 2
    err = capsys.readouterr().err
    assert "already opened" in err and "final check" in err and "--reopen" in err
    assert not (tmp_path / "open2").exists()
    assert len(_holdout_rows(registry)) == 1

    assert main([*base, "--output", str(tmp_path / "open3"), "--open-holdout", "peek", "--reopen"]) == 0
    assert [row["reason"] for row in _holdout_rows(registry)] == ["final check", "peek"]


def test_holdout_flags_need_a_holdout_start(tmp_path: Path) -> None:
    config_path = _write_inputs(tmp_path)
    assert main(["--config", str(config_path), "--output", str(tmp_path / "a"),
                 "--open-holdout", "why"]) == 2
    assert main(["--config", str(config_path), "--output", str(tmp_path / "b"),
                 "--holdout-start", "2024-03-01", "--reopen"]) == 2
