from __future__ import annotations

from dataclasses import replace
import subprocess

import numpy as np
import pytest

from photontest.research import optimizer as OPT
from photontest.research.optimization_identity import (
    OptimizationIdentityError,
    OptimizationIdentityMismatch,
    build_optimization_run_identity,
    require_matching_identity,
    resolve_implementation_identity,
)
from photontest.research.optimizer import (
    OptimizationWorkItem,
    freeze_optimization_plan,
    optimize_work_items,
)


def _engine(strategies, _cache, _initial_capital, options=None):
    value = float(strategies[0]["value"])
    curve = [100.0, 100.0 + value, 101.0 + value]
    return {
        "equity_curve": curve,
        "initial_capital": 100.0,
        "final_equity": curve[-1],
        "trades": [],
    }


def _build(config: dict):
    return [{"value": config["value"]}], {}


def _evidence(result) -> list[tuple]:
    return [
        (
            trial.trial_id,
            trial.config,
            trial.status,
            trial.objective,
            trial.returns,
            trial.candidate_id,
        )
        for trial in result.trials
    ]


def test_frozen_random_plan_preserves_duplicate_configs_as_distinct_ordinals() -> None:
    plan = freeze_optimization_plan(
        {"value": [1]}, method="random", n_iter=4, seed=7, max_trials=10
    )
    assert [item.ordinal for item in plan.work_items] == [0, 1, 2, 3]
    assert len({item.config_digest for item in plan.work_items}) == 1
    assert len({item.cell_digest for item in plan.work_items}) == 4
    assert plan.candidate_count == 4
    assert plan.digest == freeze_optimization_plan(
        {"value": [1]}, method="random", n_iter=4, seed=7, max_trials=10
    ).digest


def test_grid_plan_freezes_truncation_and_original_candidate_count() -> None:
    plan = freeze_optimization_plan(
        {"value": [1, 2, 3]}, method="grid", max_trials=2
    )
    assert plan.truncated is True
    assert plan.candidate_count == 3
    assert [dict(item.config) for item in plan.work_items] == [
        {"value": 1},
        {"value": 2},
    ]


@pytest.mark.parametrize("first_workers,resume_workers", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_split_work_items_match_uninterrupted_in_all_lane_directions(
    monkeypatch, first_workers: int, resume_workers: int
) -> None:
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", _engine)
    plan = freeze_optimization_plan(
        {"value": [1, 2, 3, 4]}, method="grid", seed=11, max_trials=10
    )
    uninterrupted = optimize_work_items(
        _build,
        object(),
        plan.work_items,
        objective=lambda _metrics, result: result["final_equity"],
        capture_returns=True,
        n_workers=1,
    )
    first = optimize_work_items(
        _build,
        object(),
        plan.work_items[:2],
        objective=lambda _metrics, result: result["final_equity"],
        capture_returns=True,
        n_workers=first_workers,
    )
    callbacks: list[int] = []
    resumed = optimize_work_items(
        _build,
        object(),
        plan.work_items,
        objective=lambda _metrics, result: result["final_equity"],
        capture_returns=True,
        n_workers=resume_workers,
        prior_trials=first.trials,
        on_trial_complete=lambda trial: callbacks.append(trial.trial_id),
    )
    assert _evidence(resumed) == _evidence(uninterrupted)
    assert sorted(callbacks) == [2, 3]


def test_subset_evaluation_retains_original_ordinals_and_direction(monkeypatch) -> None:
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", _engine)
    original = [
        OptimizationWorkItem(3, {"value": 3}),
        OptimizationWorkItem(7, {"value": 7}),
    ]
    result = optimize_work_items(
        _build,
        object(),
        original,
        objective=lambda _metrics, port: port["final_equity"],
        direction="min",
    )
    assert [trial.trial_id for trial in result.trials] == [3, 7]
    assert result.best.trial_id == 3


def _identity(**overrides):
    values = {
        "implementation_identity": "commit:abc",
        "implementation_dirty": False,
        "base_strategy_identity": "portfolio:1",
        "data_identity": "data:1",
        "sample_descriptor": {"role": "in_sample", "start": "2020-01-01"},
        "method": "grid",
        "parameter_space": {"a": [1, 2], "b": [3]},
        "seed": 9,
        "n_iter": 20,
        "max_trials": 100,
        "objective": "sharpe",
        "objective_identity": None,
        "direction": "max",
        "initial_capital": 100_000.0,
        "engine_options": {},
        "capture_returns": True,
        "cost_model": {"kind": "bps", "value": 2.0},
    }
    values.update(overrides)
    return build_optimization_run_identity(**values)


def test_identity_is_stable_and_reports_mismatched_fields() -> None:
    first = _identity()
    assert first.digest == _identity().digest
    changed = _identity(seed=10, data_identity="data:2")
    with pytest.raises(OptimizationIdentityMismatch) as exc:
        require_matching_identity(first, changed)
    assert exc.value.fields == ("data_identity", "seed")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("implementation_identity", "commit:def"),
        ("base_strategy_identity", "portfolio:2"),
        ("data_identity", "data:2"),
        ("method", "random"),
        ("ordered_parameter_space", (("a", (1, 3)), ("b", (3,)))),
        ("seed", 10),
        ("n_iter", 21),
        ("max_trials", 101),
        ("objective_identity", "sortino"),
        ("direction", "min"),
        ("initial_capital", 50_000.0),
        ("capture_returns", False),
        ("schema_version", 2),
    ],
)
def test_identity_mismatch_names_each_high_value_field(field, value) -> None:
    expected = _identity()
    actual = replace(expected, **{field: value})
    with pytest.raises(OptimizationIdentityMismatch) as exc:
        require_matching_identity(expected, actual)
    assert exc.value.fields == (field,)


def test_identity_detaches_nested_caller_values_and_binds_contract_versions() -> None:
    sample = {"bounds": {"start": "2020-01-01"}}
    engine_options = {"fees": [1.0, 2.0]}
    built = _identity(sample_descriptor=sample, engine_options=engine_options)
    original_digest = built.digest
    sample["bounds"]["start"] = "2030-01-01"
    engine_options["fees"].append(3.0)
    assert built.digest == original_digest
    assert built.document["engine_contract_version"] == "photon-engine-v3"
    assert built.document["research_contract_version"] == "research-optimizer-v1"


def test_identity_fails_closed_for_dirty_code_and_unidentified_callable() -> None:
    with pytest.raises(OptimizationIdentityError, match="stable, clean implementation"):
        _identity(implementation_dirty=True)
    with pytest.raises(OptimizationIdentityError, match="Callable objectives"):
        _identity(objective=lambda _metrics, _result: 1.0, objective_identity=None)
    with pytest.raises(OptimizationIdentityError, match="base strategy"):
        _identity(base_strategy_identity="")
    with pytest.raises(OptimizationIdentityError, match="data identity"):
        _identity(data_identity="")
    with pytest.raises(OptimizationIdentityError, match="sample descriptor"):
        _identity(sample_descriptor={})


def test_terminal_error_is_retained_and_not_scheduled_again(monkeypatch) -> None:
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", _engine)
    plan = freeze_optimization_plan(
        {"value": [1, 2]}, method="grid", max_trials=10
    )
    prior = OPT.Trial(0, {"value": 1}, None, {}, "error", error="boom")
    callbacks: list[int] = []
    result = optimize_work_items(
        _build,
        object(),
        plan.work_items,
        objective=lambda _metrics, port: port["final_equity"],
        prior_trials=[prior],
        on_trial_complete=lambda trial: callbacks.append(trial.trial_id),
    )
    assert [trial.status for trial in result.trials] == ["error", "ok"]
    assert callbacks == [1]


def test_incomplete_prior_trial_refuses_resume() -> None:
    item = OptimizationWorkItem(0, {"value": 1})
    prior = OPT.Trial(0, {"value": 1}, None, {}, "running")
    with pytest.raises(ValueError, match="not terminal"):
        optimize_work_items(
            _build,
            object(),
            [item],
            objective="Sharpe",
            prior_trials=[prior],
        )


def test_installed_release_identity_is_computed_and_explicit_pin_must_match(
    tmp_path, monkeypatch
) -> None:
    digest = "sha256:" + "a" * 64
    monkeypatch.setattr(
        "photontest.research.optimization_identity._installed_distribution_identity",
        lambda: digest,
    )

    assert resolve_implementation_identity(source_root=tmp_path) == (digest, False)
    assert resolve_implementation_identity(
        explicit_identity="release:abc", source_root=tmp_path
    ) == (None, True)
    assert resolve_implementation_identity(
        explicit_identity="sha256:" + "b" * 64, source_root=tmp_path
    ) == (None, True)
    assert resolve_implementation_identity(
        explicit_identity=digest, source_root=tmp_path
    ) == (digest, False)


def test_editable_or_unbound_install_refuses_resume_identity(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "photontest.research.optimization_identity._installed_distribution_identity",
        lambda: None,
    )

    assert resolve_implementation_identity(source_root=tmp_path) == (None, True)


def test_installed_distribution_identity_is_bound_to_payload_bytes(
    tmp_path, monkeypatch
) -> None:
    from pathlib import Path

    from photontest.research.optimization_identity import _installed_distribution_identity

    files = (
        Path("photontest/core.py"),
        Path("photontest-0.8.1.dist-info/METADATA"),
    )
    for relative, content in zip(files, (b"first", b"metadata"), strict=True):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    class FakeDistribution:
        def __init__(self) -> None:
            self.files = files

        def locate_file(self, entry):
            return tmp_path / entry

    monkeypatch.setattr(
        "photontest.research.optimization_identity.distribution",
        lambda _name: FakeDistribution(),
    )

    first = _installed_distribution_identity()
    (tmp_path / files[0]).write_bytes(b"second")
    second = _installed_distribution_identity()

    assert first is not None and first.startswith("sha256:")
    assert second is not None and second.startswith("sha256:")
    assert first != second


def test_explicit_implementation_identity_cannot_mask_dirty_source_checkout(tmp_path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "PhotonTest"], cwd=tmp_path, check=True)
    source = tmp_path / "photontest" / "module.py"
    source.parent.mkdir()
    source.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "photontest/module.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "baseline"], cwd=tmp_path, check=True)
    source.write_text("VALUE = 2\n", encoding="utf-8")

    implementation, dirty = resolve_implementation_identity(
        explicit_identity="release:abc", source_root=tmp_path
    )

    assert implementation is not None and implementation.startswith("git:")
    assert dirty is True
