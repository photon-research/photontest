"""Tests for SweepService — validation, config override, Cartesian product."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from photondesk.services.sweep_service import (
    apply_overrides,
    expand_range,
    validate_sweep_spec,
    generate_combinations,
    extract_params_from_config,
)
from photondesk.models import SweepSpec, SweepParam, SweepParamRange


def test_sweep_worker_returns_canonical_receipt(monkeypatch):
    from photondesk.services import run_manager, sweep_worker

    spec = SimpleNamespace(
        start_date="2020-01-01",
        end_date="2020-01-31",
        initial_capital=100_000,
        engine_options={},
        data_provenance={"provider": "demo"},
    )
    result = SimpleNamespace(
        portfolio_metrics={"Sharpe": 1.25},
        equity_dates=["2020-01-02"],
        equity_curves={"Portfolio": [100_000.0]},
        drawdowns={"Portfolio": [0.0]},
        trades=[],
    )
    adapter = SimpleNamespace(run_full_backtest=lambda _run_id, _spec: result)
    monkeypatch.setattr(run_manager, "_import_adapter", lambda: adapter)
    monkeypatch.setattr(
        sweep_worker,
        "_build_spec",
        lambda _adapter, _config: (spec, ["fixture warning"]),
    )

    payload = sweep_worker.run_combo("run-1", BASE_CONFIG)

    assert payload["status"] == "completed"
    assert payload["receipt"]["run_id"] == "run-1"
    assert payload["receipt"]["strategy"]["source_sha256"]
    assert payload["receipt"]["warnings"] == ["fixture warning"]


def test_sweep_parent_persists_worker_receipt():
    from photondesk.services.sweep_service import SweepService

    receipt = {"schema_version": "photontest.run-receipt.v1"}
    run_store = SimpleNamespace(complete_run=Mock())
    sweep_store = SimpleNamespace(increment_completed=Mock())
    service = SweepService(
        sweep_store,
        run_store,
        run_manager=SimpleNamespace(),
        max_workers=1,
    )

    service._record_payload(
        "sweep-1",
        "run-1",
        0,
        {
            "status": "completed",
            "metrics": {"Sharpe": 1.0},
            "equity_series": {},
            "trades": [],
            "duration_ms": 1,
            "receipt": receipt,
        },
        "Sharpe",
        False,
        {"run_id": None, "val": None},
    )

    assert run_store.complete_run.call_args.kwargs["receipt"] is receipt


# --- apply_overrides ---

def test_apply_overrides_top_level():
    config = {"initial_capital": 100000}
    result = apply_overrides(config, {"initial_capital": 50000})
    assert result["initial_capital"] == 50000
    assert config["initial_capital"] == 100000  # original unchanged


def test_apply_overrides_nested_dict():
    config = {"engine_options": {"commission": 0.001}}
    result = apply_overrides(config, {"engine_options.commission": 0.002})
    assert result["engine_options"]["commission"] == 0.002


def test_apply_overrides_array_index():
    config = {"strategies": [{"max_positions": 5, "quantity": 0.2}]}
    result = apply_overrides(config, {"strategies.0.max_positions": 10})
    assert result["strategies"][0]["max_positions"] == 10
    assert config["strategies"][0]["max_positions"] == 5  # original unchanged


def test_apply_overrides_multiple():
    config = {"strategies": [{"max_positions": 5, "quantity": 0.2}], "initial_capital": 100000}
    result = apply_overrides(config, {
        "strategies.0.max_positions": 10,
        "initial_capital": 50000,
    })
    assert result["strategies"][0]["max_positions"] == 10
    assert result["initial_capital"] == 50000


def test_apply_overrides_string_value():
    config = {"strategies": [{"entry_setup": "RSI(2) < 15"}]}
    result = apply_overrides(config, {"strategies.0.entry_setup": "RSI(3) < 20"})
    assert result["strategies"][0]["entry_setup"] == "RSI(3) < 20"


# --- expand_range ---

def test_expand_range_basic():
    r = SweepParamRange(min=0.1, max=0.5, step=0.1)
    values = expand_range(r)
    assert len(values) == 5
    assert abs(values[0] - 0.1) < 1e-9
    assert abs(values[-1] - 0.5) < 1e-9


def test_expand_range_integers():
    r = SweepParamRange(min=1, max=5, step=1)
    values = expand_range(r)
    assert values == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_expand_range_single_step():
    r = SweepParamRange(min=0.0, max=1.0, step=1.0)
    values = expand_range(r)
    assert len(values) == 2  # [0.0, 1.0]


# --- generate_combinations ---

def test_generate_combinations_single_param():
    params = [SweepParam(path="initial_capital", values=[50000, 100000])]
    combos = generate_combinations(params)
    assert len(combos) == 2
    assert combos[0] == {"initial_capital": 50000}
    assert combos[1] == {"initial_capital": 100000}


def test_generate_combinations_two_params():
    params = [
        SweepParam(path="strategies.0.max_positions", values=[3, 5]),
        SweepParam(path="strategies.0.quantity", values=[0.1, 0.2, 0.3]),
    ]
    combos = generate_combinations(params)
    assert len(combos) == 6  # 2 x 3
    # First combo: first value of each
    assert combos[0] == {"strategies.0.max_positions": 3, "strategies.0.quantity": 0.1}


def test_generate_combinations_with_range():
    params = [
        SweepParam(path="x", range=SweepParamRange(min=1, max=3, step=1)),
    ]
    combos = generate_combinations(params)
    assert len(combos) == 3
    assert combos[0] == {"x": 1.0}
    assert combos[2] == {"x": 3.0}


# --- validate_sweep_spec ---

BASE_CONFIG = {
    "initial_capital": 100000,
    "strategies": [
        {"name": "RSI2", "max_positions": 5, "quantity": 0.2, "entry_setup": "RSI(2) < 15"},
    ],
    "engine_options": {"commission": 0.001},
}


def test_validate_valid_spec():
    spec = SweepSpec(params=[
        SweepParam(path="strategies.0.max_positions", values=[3, 5, 10]),
        SweepParam(path="initial_capital", values=[50000, 100000]),
    ])
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert errors == []


def test_validate_invalid_path():
    spec = SweepSpec(params=[
        SweepParam(path="nonexistent.field", values=[1, 2]),
    ])
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert any("path" in e.lower() or "resolve" in e.lower() for e in errors)


def test_validate_both_values_and_range():
    spec = SweepSpec(params=[
        SweepParam(path="initial_capital", values=[1, 2], range=SweepParamRange(min=1, max=2, step=1)),
    ])
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert any("both" in e.lower() or "one of" in e.lower() for e in errors)


def test_validate_neither_values_nor_range():
    spec = SweepSpec(params=[
        SweepParam(path="initial_capital"),
    ])
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert len(errors) > 0


def test_validate_range_bad_step():
    spec = SweepSpec(params=[
        SweepParam(path="initial_capital", range=SweepParamRange(min=100, max=50, step=10)),
    ])
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert any("min" in e.lower() or "max" in e.lower() for e in errors)


def test_validate_too_many_runs():
    """More than 200 combinations is rejected."""
    spec = SweepSpec(params=[
        SweepParam(path="strategies.0.max_positions",
                   values=list(range(1, 22))),  # 21 values
        SweepParam(path="initial_capital",
                   values=list(range(50000, 60001, 1000))),  # 11 values
    ])
    # 21 x 11 = 231 > 200
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert any("200" in e or "limit" in e.lower() for e in errors)


def test_validate_single_value_rejected():
    """A param with only 1 value is rejected (sweep must have >= 2 runs)."""
    spec = SweepSpec(params=[
        SweepParam(path="initial_capital", values=[100000]),
    ])
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert len(errors) > 0


def test_validate_duplicate_paths():
    spec = SweepSpec(params=[
        SweepParam(path="initial_capital", values=[50000, 100000]),
        SweepParam(path="initial_capital", values=[75000, 125000]),
    ])
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert any("duplicate" in e.lower() for e in errors)


def test_validate_range_too_many_values():
    """Range that produces > 50 values per parameter is rejected."""
    spec = SweepSpec(params=[
        SweepParam(path="initial_capital",
                   range=SweepParamRange(min=1, max=100, step=1)),
    ])
    # 100 values > 50
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert any("50" in e for e in errors)


# --- coarse / random search (L8) ---

def test_grid_is_default_search_mode():
    """Default spec keeps full Cartesian grid behavior."""
    spec = SweepSpec(params=[
        SweepParam(path="strategies.0.max_positions", values=[3, 5]),
        SweepParam(path="initial_capital", values=[50000, 100000]),
    ])
    assert spec.search == "grid"
    combos = generate_combinations(spec)
    assert len(combos) == 4


def test_random_search_caps_to_max_runs_and_is_seeded():
    """Random search samples max_runs distinct combos deterministically by seed."""
    spec = SweepSpec(
        params=[
            SweepParam(path="strategies.0.max_positions", values=list(range(1, 11))),
            SweepParam(path="initial_capital", values=list(range(50000, 60001, 1000))),
        ],
        search="random",
        max_runs=12,
        seed=42,
    )
    # Full grid would be 10 x 11 = 110; random caps to 12.
    combos_a = generate_combinations(spec)
    assert len(combos_a) == 12
    # Distinct combos (no duplicates).
    keys = {tuple(sorted(c.items())) for c in combos_a}
    assert len(keys) == 12
    # Deterministic for the same seed.
    combos_b = generate_combinations(spec)
    assert combos_a == combos_b
    # Each sampled combo is a member of the full grid.
    full = {tuple(sorted(c.items())) for c in generate_combinations(
        SweepSpec(params=spec.params))}
    assert keys.issubset(full)


def test_random_search_smaller_than_max_returns_full_grid():
    """If the full grid is <= max_runs, random returns the whole grid."""
    spec = SweepSpec(
        params=[SweepParam(path="strategies.0.max_positions", values=[3, 5, 10])],
        search="random",
        max_runs=50,
        seed=1,
    )
    combos = generate_combinations(spec)
    assert len(combos) == 3


def test_coarse_search_subsamples_values_per_param():
    """Coarse search strides each param's values to shrink the grid."""
    spec = SweepSpec(
        params=[
            SweepParam(path="x", values=list(range(0, 20))),  # 20 values
            SweepParam(path="y", values=list(range(0, 20))),  # 20 values
        ],
        search="coarse",
        max_runs=25,
    )
    combos = generate_combinations(spec)
    # Full grid is 400; coarse must shrink within the cap.
    assert 2 <= len(combos) <= 25
    # Endpoints of each axis are preserved (coarse keeps the extremes).
    xs = {c["x"] for c in combos}
    assert 0 in xs and 19 in xs


# --- too-many-combos guidance (L8) ---

def test_validate_too_many_grid_runs_suggests_random_or_coarse():
    """Grid > 200 is rejected WITH guidance to switch to random/coarse search."""
    spec = SweepSpec(params=[
        SweepParam(path="strategies.0.max_positions", values=list(range(1, 22))),
        SweepParam(path="initial_capital", values=list(range(50000, 60001, 1000))),
    ])
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    joined = " ".join(errors).lower()
    assert "200" in joined
    assert "random" in joined or "coarse" in joined


def test_validate_random_search_accepts_large_grid():
    """Random search with a max_runs cap is allowed even when the full grid > 200."""
    spec = SweepSpec(
        params=[
            SweepParam(path="strategies.0.max_positions", values=list(range(1, 22))),
            SweepParam(path="initial_capital", values=list(range(50000, 60001, 1000))),
        ],
        search="random",
        max_runs=30,
        seed=7,
    )
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert errors == []


def test_validate_random_search_requires_max_runs_in_bounds():
    """Random/coarse max_runs must be within the 2..200 run bounds."""
    spec = SweepSpec(
        params=[SweepParam(path="initial_capital", values=list(range(50000, 60001, 1000)))],
        search="random",
        max_runs=500,
    )
    errors = validate_sweep_spec(spec, BASE_CONFIG)
    assert any("200" in e for e in errors)


# --- id-based (not positional) param mapping (L8) ---

def test_extract_params_from_config_resolves_swept_paths():
    """Params are read back from a run's own stored config, not by position."""
    base = copy.deepcopy(BASE_CONFIG)
    variant = apply_overrides(base, {
        "strategies.0.max_positions": 7,
        "initial_capital": 75000,
    })
    params = extract_params_from_config(
        variant, ["strategies.0.max_positions", "initial_capital"],
    )
    assert params == {"strategies.0.max_positions": 7, "initial_capital": 75000}


def test_extract_params_from_config_omits_unresolvable_paths():
    """A path that doesn't resolve is omitted rather than raising."""
    params = extract_params_from_config(BASE_CONFIG, ["does.not.exist"])
    assert params == {}


# --- R1.4: cancel during the pending window (before execute runs) ---


def _make_sweep_service(tmp_path, max_workers):
    """One SweepService wired to a fresh temp SQLite DB (mirrors the integrity-bugs harness)."""
    from photondesk.db import get_connection, init_db
    from photondesk.models import SessionCreate
    from photondesk.services.run_store import RunStore
    from photondesk.services.session_store import SessionStore
    from photondesk.services.run_manager import RunManager
    from photondesk.services.sweep_store import SweepStore
    from photondesk.services.sweep_service import SweepService

    db_path = tmp_path / "sweep_r14.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    run_manager = RunManager(run_store)
    sweep_store = SweepStore(conn)
    service = SweepService(sweep_store, run_store, run_manager, max_workers=max_workers)
    session = session_store.create(SessionCreate(
        name="T", portfolio_config=BASE_CONFIG, data_source="demo_etf",
        start_date="2020-01-01", end_date="2024-01-01",
    ))
    return service, sweep_store, run_store, session.id, conn


@pytest.mark.asyncio
async def test_cancel_during_pending_window_is_honored(tmp_path, monkeypatch):
    """R1.4: a cancel that lands while the sweep is still ``pending`` (BEFORE ``execute_sweep`` runs)
    must be honored — no combo computes and the sweep stays ``cancelled``.

    The legacy ``execute_sweep`` opened with an UNCONDITIONAL ``update_status('running')`` that
    clobbered a ``cancelled`` set in the pending window, so the sweep would run all its combos and
    finish ``completed`` despite a delivered cancel. We assert ``run_combo`` is NEVER entered and the
    terminal status is ``cancelled``.
    """
    import photondesk.services.sweep_service as sweep_service_mod

    ran = {"n": 0}

    def _counting_run_combo(*args, **kwargs):
        ran["n"] += 1
        raise AssertionError("run_combo entered despite a pending-window cancel")

    monkeypatch.setattr(sweep_service_mod, "run_combo", _counting_run_combo)

    service, sweep_store, run_store, session_id, conn = _make_sweep_service(tmp_path, max_workers=1)
    try:
        spec = SweepSpec(params=[SweepParam(
            path="strategies.0.max_positions", values=[1, 2, 3],
        )])
        sweep = service.create_sweep(session_id, BASE_CONFIG, spec)
        assert sweep_store.get(sweep.id).status == "pending"

        # Cancel while still pending (before execute_sweep ever runs).
        service.cancel_sweep(sweep.id)
        assert sweep_store.get(sweep.id).status == "cancelled"

        # Now drive execute_sweep(): it must short-circuit on the pre-set cancel.
        await service.execute_sweep(sweep.id, session_id, BASE_CONFIG, spec)

        assert ran["n"] == 0, "compute ran despite a cancel delivered in the pending window"
        assert sweep_store.get(sweep.id).status == "cancelled"
    finally:
        conn.close()
