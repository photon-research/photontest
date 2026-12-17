"""Unit tests for WalkForwardService."""

import json
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from photontest.app_services.adapters import photontest_adapter as real_adapter

from photondesk.db import get_connection, init_db
from photondesk.services.walk_forward import WalkForwardService, compute_windows, concatenate_oos_equity


@pytest.fixture()
def conn(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    now = "2026-01-01T00:00:00Z"
    conn.execute(
        "INSERT INTO sessions (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
        ("s1", "Test", now, now),
    )
    conn.execute(
        "INSERT INTO runs (id, session_id, run_number, status, created_at) VALUES (?, ?, ?, ?, ?)",
        ("r1", "s1", 1, "completed", now),
    )
    conn.commit()
    yield conn
    conn.close()


# --- Window generation tests ---

def _make_dates(n: int) -> list[str]:
    """Generate n sequential trading dates."""
    from datetime import date, timedelta
    dates = []
    d = date(2020, 1, 2)
    while len(dates) < n:
        if d.weekday() < 5:  # skip weekends
            dates.append(d.isoformat())
        d += timedelta(days=1)
    return dates


def test_compute_windows_basic():
    """Standard non-overlapping windows."""
    dates = _make_dates(500)
    windows = compute_windows(dates, in_sample_bars=200, oos_bars=50, step_bars=50)
    assert len(windows) >= 1
    for w in windows:
        assert w["oos_start"] > w["is_end"]
        assert w["is_start"] < w["is_end"]
        assert w["oos_start"] < w["oos_end"]


def test_compute_windows_count():
    """Correct number of windows for known parameters."""
    dates = _make_dates(500)
    windows = compute_windows(dates, in_sample_bars=200, oos_bars=50, step_bars=50)
    # offset starts at 0, needs offset+200+50 <= 500
    # offset can be 0, 50, 100, 150, 200, 250 -> max offset where offset+250<=500 is 250
    expected = 0
    offset = 0
    while offset + 200 + 50 <= 500:
        expected += 1
        offset += 50
    assert len(windows) == expected


def test_compute_windows_step_equals_oos():
    """When step_bars == oos_bars, OOS windows are non-overlapping."""
    dates = _make_dates(400)
    windows = compute_windows(dates, in_sample_bars=100, oos_bars=50, step_bars=50)
    if len(windows) >= 2:
        # Second window's OOS start should be >= first window's OOS end
        assert windows[1]["oos_start"] >= windows[0]["oos_end"]


def test_compute_windows_cap_at_50():
    """More than 50 windows raises ValueError with suggestion."""
    dates = _make_dates(2000)
    with pytest.raises(ValueError, match="Too many windows"):
        compute_windows(dates, in_sample_bars=100, oos_bars=10, step_bars=1)


def test_compute_windows_too_short():
    """Data shorter than IS+OOS produces zero windows."""
    dates = _make_dates(50)
    windows = compute_windows(dates, in_sample_bars=40, oos_bars=20, step_bars=20)
    assert len(windows) == 0


def test_compute_windows_dates_correct():
    """Window dates reference actual dates array entries."""
    dates = _make_dates(300)
    windows = compute_windows(dates, in_sample_bars=100, oos_bars=50, step_bars=50)
    for w in windows:
        assert w["is_start"] in dates
        assert w["is_end"] in dates
        assert w["oos_start"] in dates
        assert w["oos_end"] in dates


# --- OOS equity concatenation tests ---

def test_concatenate_oos_equity_basic():
    """Segments are rescaled so each starts where previous ended."""
    segments = [
        (["2020-01-02", "2020-01-03"], [100, 110]),
        (["2020-02-03", "2020-02-04"], [200, 220]),  # raw values, will be rescaled
    ]
    dates, values = concatenate_oos_equity(segments, initial_capital=100)
    assert len(dates) == 4
    assert len(values) == 4
    assert values[0] == pytest.approx(100)
    assert values[1] == pytest.approx(110)
    # Second segment should start at 110 (where first ended)
    assert values[2] == pytest.approx(110)
    # Second segment ratio: 220/200 = 1.1, so 110 * 1.1 = 121
    assert values[3] == pytest.approx(121)


def test_concatenate_oos_equity_single_segment():
    """Single segment starts at initial capital."""
    segments = [
        (["2020-01-02", "2020-01-03", "2020-01-06"], [50_000, 51_000, 52_000]),
    ]
    dates, values = concatenate_oos_equity(segments, initial_capital=50_000)
    assert values[0] == pytest.approx(50_000)
    assert values[-1] == pytest.approx(52_000)


def test_concatenate_oos_equity_empty():
    """Empty segments produce empty output."""
    dates, values = concatenate_oos_equity([], initial_capital=100_000)
    assert dates == []
    assert values == []


# --- Efficiency ratio tests ---

from photondesk.services.walk_forward import compute_efficiency_ratios


def test_efficiency_ratios_identical():
    """When WF == full sample, ratios are 1.0."""
    wf = {"sharpe": 1.5, "cagr": 0.15, "max_dd": -0.10}
    full = {"sharpe": 1.5, "cagr": 0.15, "max_dd": -0.10}
    ratios = compute_efficiency_ratios(wf, full)
    assert ratios["sharpe"] == pytest.approx(1.0)
    assert ratios["cagr"] == pytest.approx(1.0)
    assert ratios["max_dd"] == pytest.approx(1.0)


def test_efficiency_ratios_degradation():
    """WF worse than full sample produces ratios < 1."""
    wf = {"sharpe": 0.8, "cagr": 0.08, "max_dd": -0.15}
    full = {"sharpe": 1.5, "cagr": 0.15, "max_dd": -0.10}
    ratios = compute_efficiency_ratios(wf, full)
    assert ratios["sharpe"] < 1.0
    assert ratios["cagr"] < 1.0
    # MaxDD ratio: wf_maxdd/full_maxdd = 0.15/0.10 = 1.5 -> worse, but ratio is abs(full)/abs(wf)
    assert ratios["max_dd"] < 1.0


def test_efficiency_ratios_zero_denominator():
    """Zero in full sample metric produces 0 ratio instead of error."""
    wf = {"sharpe": 0.5, "cagr": 0.05, "max_dd": -0.05}
    full = {"sharpe": 0.0, "cagr": 0.0, "max_dd": 0.0}
    ratios = compute_efficiency_ratios(wf, full)
    assert ratios["sharpe"] == 0.0
    assert ratios["cagr"] == 0.0
    assert ratios["max_dd"] == 0.0


def test_walk_forward_defaults_engine_to_shared_default(conn, monkeypatch):
    service = WalkForwardService(conn)
    captured_engines = []

    class FakePortfolioConfig(SimpleNamespace):
        def to_json(self):
            return "{}"

    def fake_from_dict(payload):
        return FakePortfolioConfig(
            name=payload["name"],
            data_source=payload["data_source"],
            start_date=payload["start_date"],
            end_date=payload["end_date"],
            initial_capital=payload["initial_capital"],
        )

    def fake_runspec(**kwargs):
        return SimpleNamespace(**kwargs)

    fake_adapter = SimpleNamespace(
        PortfolioConfig=SimpleNamespace(from_dict=fake_from_dict),
        RunSpec=fake_runspec,
        load_data=lambda spec: object(),
        load_timeframe_sources=lambda spec: {},
        run_backtest=lambda spec, data, portfolio_config=None: captured_engines.append(spec.engine_options["engine"]) or {},
        calculate_metrics_safe=create_autospec(
            real_adapter.calculate_metrics_safe, return_value={"Sharpe": 1.0, "MaxDD": -0.1, "Trades": 1}
        ),
        convert_to_result_model=create_autospec(
            real_adapter.convert_to_result_model,
            return_value=SimpleNamespace(
                equity_dates=["2020-10-08", "2020-10-09"],
                equity_curves={"Combined": [100000.0, 101000.0]},
                trades=[],
            ),
        ),
    )

    monkeypatch.setattr("photondesk.services.run_manager._import_adapter", lambda: fake_adapter)

    job_id = "wf_job_default"
    service.create_job(job_id, "r1", {})
    service.run_walk_forward(
        job_id=job_id,
        run_id="r1",
        portfolio_config={
            "name": "WF",
            "strategies": [{"name": "S1", "entry_setup": "1", "exit_rule": "0", "max_positions": 1, "qty_type": "percent", "quantity": 0.5}],
            "initial_capital": 100000,
            "data_source": "demo_etf",
            "start_date": "2020-01-01",
            "end_date": "2020-12-31",
            "engine_options": {},
        },
        equity_series={"dates": _make_dates(300), "curves": {"Combined": [100000.0] * 300}},
        full_metrics={"Sharpe": 1.0, "CAGR": 0.1, "MaxDD": -10.0},
        in_sample_bars=100,
        oos_bars=50,
        step_bars=50,
    )

    assert captured_engines
    assert set(captured_engines) == {"photon"}


def test_walk_forward_preserves_explicit_engine_override(conn, monkeypatch):
    service = WalkForwardService(conn)
    captured_engines = []

    class FakePortfolioConfig(SimpleNamespace):
        def to_json(self):
            return "{}"

    def fake_from_dict(payload):
        return FakePortfolioConfig(
            name=payload["name"],
            data_source=payload["data_source"],
            start_date=payload["start_date"],
            end_date=payload["end_date"],
            initial_capital=payload["initial_capital"],
        )

    def fake_runspec(**kwargs):
        return SimpleNamespace(**kwargs)

    fake_adapter = SimpleNamespace(
        PortfolioConfig=SimpleNamespace(from_dict=fake_from_dict),
        RunSpec=fake_runspec,
        load_data=lambda spec: object(),
        load_timeframe_sources=lambda spec: {},
        run_backtest=lambda spec, data, portfolio_config=None: captured_engines.append(spec.engine_options["engine"]) or {},
        calculate_metrics_safe=create_autospec(
            real_adapter.calculate_metrics_safe, return_value={"Sharpe": 1.0, "MaxDD": -0.1, "Trades": 1}
        ),
        convert_to_result_model=create_autospec(
            real_adapter.convert_to_result_model,
            return_value=SimpleNamespace(
                equity_dates=["2020-10-08", "2020-10-09"],
                equity_curves={"Combined": [100000.0, 101000.0]},
                trades=[],
            ),
        ),
    )

    monkeypatch.setattr("photondesk.services.run_manager._import_adapter", lambda: fake_adapter)

    job_id = "wf_job_explicit"
    service.create_job(job_id, "r1", {})
    service.run_walk_forward(
        job_id=job_id,
        run_id="r1",
        portfolio_config={
            "name": "WF",
            "strategies": [{"name": "S1", "entry_setup": "1", "exit_rule": "0", "max_positions": 1, "qty_type": "percent", "quantity": 0.5}],
            "initial_capital": 100000,
            "data_source": "demo_etf",
            "start_date": "2020-01-01",
            "end_date": "2020-12-31",
            "engine_options": {"engine": "advanced_fast"},
        },
        equity_series={"dates": _make_dates(300), "curves": {"Combined": [100000.0] * 300}},
        full_metrics={"Sharpe": 1.0, "CAGR": 0.1, "MaxDD": -10.0},
        in_sample_bars=100,
        oos_bars=50,
        step_bars=50,
    )

    assert captured_engines
    assert set(captured_engines) == {"advanced_fast"}


def test_fixed_wfo_loads_warmup_and_slices_back_to_oos(conn, monkeypatch):
    service = WalkForwardService(conn)
    dates = _make_dates(300)
    captured_specs = []
    source_specs = []
    resolved_daily = object()

    class FakePortfolioConfig(SimpleNamespace):
        def to_json(self):
            return "{}"

    def fake_from_dict(payload):
        return FakePortfolioConfig(
            name=payload["name"],
            data_source=payload["data_source"],
            start_date=payload["start_date"],
            end_date=payload["end_date"],
            initial_capital=payload["initial_capital"],
        )

    def fake_runspec(**kwargs):
        return SimpleNamespace(**kwargs)

    def fake_run_backtest(spec, data, portfolio_config=None):
        captured_specs.append(spec)
        return {}

    def fake_load_timeframe_sources(spec):
        source_specs.append(spec)
        return {"1d": resolved_daily}

    def fake_convert_to_result_model(run_id, spec, results, metrics, emit_progress=None):
        spec = captured_specs[-1]
        result_dates = [
            value for value in dates
            if spec.start_date <= value <= spec.end_date
        ]
        return SimpleNamespace(
            equity_dates=result_dates,
            equity_curves={"Combined": [100000.0 + index for index in range(len(result_dates))]},
            trades=[],
        )

    fake_adapter = SimpleNamespace(
        PortfolioConfig=SimpleNamespace(from_dict=fake_from_dict),
        RunSpec=fake_runspec,
        load_data=lambda spec: object(),
        load_timeframe_sources=fake_load_timeframe_sources,
        run_backtest=fake_run_backtest,
        calculate_metrics_safe=create_autospec(
            real_adapter.calculate_metrics_safe, return_value={"Sharpe": 1.0, "MaxDD": -0.1, "Trades": 1}
        ),
        convert_to_result_model=create_autospec(
            real_adapter.convert_to_result_model, side_effect=fake_convert_to_result_model
        ),
    )
    monkeypatch.setattr("photondesk.services.run_manager._import_adapter", lambda: fake_adapter)

    job_id = "wf_job_warmup_slice"
    service.create_job(job_id, "r1", {})
    result = service.run_walk_forward(
        job_id=job_id,
        run_id="r1",
        portfolio_config={
            "name": "WF",
            "strategies": [],
            "initial_capital": 100000,
            "data_source": "demo_etf",
            "start_date": dates[0],
            "end_date": dates[-1],
            "engine_options": {
                "tf_data": {
                    "1d": {
                        "data_source": "daily.csv",
                        "start_date": "2019-01-01",
                        "end_date": dates[-1],
                    }
                }
            },
        },
        equity_series={"dates": dates, "curves": {"Combined": [100000.0] * len(dates)}},
        full_metrics={"Sharpe": 1.0, "CAGR": 0.1, "MaxDD": -10.0},
        in_sample_bars=100,
        oos_bars=50,
        step_bars=50,
    )

    assert result is not None
    assert source_specs
    assert source_specs[0] is not captured_specs[0]
    assert source_specs[0].engine_options["tf_data"]["1d"]["data_source"] == "daily.csv"
    assert captured_specs[0].engine_options["tf_data"]["1d"] is resolved_daily
    assert captured_specs[0].start_date == dates[40]
    assert captured_specs[0].end_date == dates[149]
    assert result["oos_equity"]["dates"][:50] == dates[100:150]
    assert len(result["oos_equity"]["dates"]) == 200
    # Adapter metrics cover warmup + OOS; published curve metrics must cover OOS only.
    assert result["windows"][0]["oos_sharpe"] != 1.0
    assert result["windows"][0]["status"] == "completed"
    assert result["status"] == "completed"


def test_fixed_wfo_preserves_window_failure_instead_of_faking_flat_performance(conn, monkeypatch):
    service = WalkForwardService(conn)
    dates = _make_dates(160)

    class FakePortfolioConfig(SimpleNamespace):
        def to_json(self):
            return "{}"

    fake_adapter = SimpleNamespace(
        PortfolioConfig=SimpleNamespace(
            from_dict=lambda payload: FakePortfolioConfig(
                name=payload["name"], data_source=payload["data_source"],
                start_date=payload["start_date"], end_date=payload["end_date"],
                initial_capital=payload["initial_capital"],
            )
        ),
        RunSpec=lambda **kwargs: SimpleNamespace(**kwargs),
        load_data=lambda spec: (_ for _ in ()).throw(RuntimeError("missing window data")),
    )
    monkeypatch.setattr("photondesk.services.run_manager._import_adapter", lambda: fake_adapter)

    job_id = "wf_job_explicit_failure"
    service.create_job(job_id, "r1", {})
    result = service.run_walk_forward(
        job_id=job_id,
        run_id="r1",
        portfolio_config={
            "name": "WF", "strategies": [], "initial_capital": 100000,
            "data_source": "demo_etf", "start_date": dates[0], "end_date": dates[-1],
            "engine_options": {},
        },
        equity_series={"dates": dates, "curves": {"Combined": [100000.0] * len(dates)}},
        full_metrics={"Sharpe": 1.0, "CAGR": 0.1, "MaxDD": -10.0},
        in_sample_bars=100,
        oos_bars=30,
        step_bars=30,
    )

    assert result is not None
    assert result["status"] == "incomplete"
    assert result["efficiency_ratios"] is None
    assert result["windows"][0]["status"] == "error"
    assert result["windows"][0]["oos_return"] is None
    assert result["windows"][0]["error"] == "missing window data"
