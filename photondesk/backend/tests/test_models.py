"""Test Pydantic session and sweep models."""

from photondesk.models import SessionCreate, SessionUpdate, SessionOut, SessionSummary
from photondesk.models import (
    SweepParamRange, SweepParam, SweepSpec, SweepCreate,
    SweepOut, SweepSummary as SweepSummaryModel, SweepRunResult, SweepDetail,
)


def test_session_create_defaults():
    s = SessionCreate()
    assert s.name is None
    assert s.workspace_id == 0
    assert s.portfolio_config is None
    assert s.data_source is None


def test_session_create_with_values():
    s = SessionCreate(name="My Session", data_source="flexdata:SPY")
    assert s.name == "My Session"
    assert s.data_source == "flexdata:SPY"


def test_session_update_partial():
    s = SessionUpdate(name="Renamed")
    assert s.name == "Renamed"
    assert s.portfolio_config is None


def test_session_out_has_all_fields():
    s = SessionOut(
        id="abc-123",
        name="Test",
        workspace_id=0,
        portfolio_config=None,
        data_source=None,
        start_date=None,
        end_date=None,
        engine_options=None,
        created_at="2026-03-26T10:00:00",
        updated_at="2026-03-26T10:00:00",
        run_count=0,
    )
    assert s.id == "abc-123"
    assert s.run_count == 0


def test_session_summary_fields():
    s = SessionSummary(
        id="abc-123",
        name="Test",
        workspace_id=0,
        run_count=3,
        last_sharpe=1.42,
        created_at="2026-03-26T10:00:00",
        updated_at="2026-03-26T10:00:00",
    )
    assert s.last_sharpe == 1.42
    assert s.run_count == 3


# --- Sweep model tests ---


def test_sweep_param_with_values():
    p = SweepParam(path="strategies.0.max_positions", values=[3, 5, 10])
    assert p.path == "strategies.0.max_positions"
    assert p.values == [3, 5, 10]
    assert p.range is None


def test_sweep_param_with_range():
    p = SweepParam(
        path="strategies.0.quantity",
        range=SweepParamRange(min=0.1, max=0.5, step=0.1),
    )
    assert p.range.min == 0.1
    assert p.range.max == 0.5
    assert p.range.step == 0.1
    assert p.values is None


def test_sweep_spec_defaults():
    spec = SweepSpec(
        params=[SweepParam(path="strategies.0.max_positions", values=[3, 5])]
    )
    assert spec.sort_by == "Sharpe"
    assert spec.sort_ascending is False


def test_sweep_create_roundtrip():
    sc = SweepCreate(
        sweep_spec=SweepSpec(
            params=[SweepParam(path="initial_capital", values=[50000, 100000])]
        )
    )
    d = sc.model_dump()
    assert d["sweep_spec"]["params"][0]["path"] == "initial_capital"


def test_sweep_out_model():
    s = SweepOut(
        id="abc123", session_id="s1", sweep_spec={}, status="pending",
        total_runs=9, completed_runs=0, failed_runs=0,
        best_run_id=None, created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    assert s.status == "pending"
    assert s.best_run_id is None


def test_sweep_summary_model():
    s = SweepSummaryModel(
        id="abc123", session_id="s1", status="completed",
        total_runs=9, completed_runs=9, failed_runs=0,
        created_at="2026-01-01T00:00:00Z", updated_at="2026-01-01T00:00:00Z",
    )
    assert s.total_runs == 9


def test_sweep_run_result_model():
    r = SweepRunResult(
        run_id="r1", run_number=1, status="completed",
        params={"strategies.0.max_positions": 5},
        metrics={"Sharpe": 1.42, "CAGR": 0.12},
        duration_ms=1200,
    )
    assert r.params["strategies.0.max_positions"] == 5


def test_sweep_detail_model():
    d = SweepDetail(
        sweep=SweepOut(
            id="abc123", session_id="s1", sweep_spec={}, status="completed",
            total_runs=2, completed_runs=2, failed_runs=0,
            best_run_id="r1", created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
        ),
        runs=[
            SweepRunResult(run_id="r1", run_number=1, status="completed",
                           params={"x": 1}, metrics={"Sharpe": 1.5}, duration_ms=100),
            SweepRunResult(run_id="r2", run_number=2, status="completed",
                           params={"x": 2}, metrics={"Sharpe": 1.2}, duration_ms=120),
        ],
    )
    assert len(d.runs) == 2


# --- Analysis model tests ---

from photondesk.models import (
    MonteCarloRequest,
    WalkForwardRequest,
    AnalysisJobOut,
    MonteCarloResult,
    WalkForwardResult,
)


def test_monte_carlo_request_defaults():
    req = MonteCarloRequest(method="trade_shuffle")
    assert req.n_simulations == 1000
    assert req.seed == 0


def test_monte_carlo_request_custom():
    req = MonteCarloRequest(method="returns_bootstrap", n_simulations=5000, seed=42)
    assert req.method == "returns_bootstrap"
    assert req.n_simulations == 5000
    assert req.seed == 42


def test_walk_forward_request_defaults():
    req = WalkForwardRequest(in_sample_bars=252, oos_bars=63)
    assert req.step_bars is None  # defaults to oos_bars at runtime


def test_analysis_job_out_minimal():
    job = AnalysisJobOut(
        job_id="abc123",
        type="monte_carlo",
        status="running",
        created_at="2026-01-01T00:00:00Z",
    )
    assert job.progress == 0
    assert job.duration_ms is None
    assert job.method is None


def test_monte_carlo_result_pending():
    result = MonteCarloResult(
        job_id="abc123",
        status="running",
        method="trade_shuffle",
        n_simulations=1000,
    )
    assert result.percentile_curves is None
    assert result.progress == 0


def test_monte_carlo_result_completed():
    result = MonteCarloResult(
        job_id="abc123",
        status="completed",
        method="trade_shuffle",
        n_simulations=100,
        duration_ms=500,
        progress=100,
        percentile_curves={"p5": [100.0], "p50": [100.0], "p95": [100.0]},
        original_curve=[100.0],
        metric_distributions={"sharpe": [1.0, 1.1]},
        summary_stats={"sharpe": {"mean": 1.05, "median": 1.05, "std": 0.07, "p5": 0.9, "p25": 1.0, "p75": 1.1, "p95": 1.2}},
        original_rank={"sharpe": {"value": 1.15, "percentile": 72}},
    )
    assert result.percentile_curves is not None
    assert result.original_rank["sharpe"]["percentile"] == 72


def test_walk_forward_result_pending():
    result = WalkForwardResult(
        job_id="abc123",
        status="running",
        n_windows=8,
    )
    assert result.windows is None
    assert result.efficiency_ratios is None


# --- Phase J: Annotation and journal models ---

from photondesk.models import (
    TradeAnnotationOut,
    TradeAnnotationUpdate,
    JournalEntryOut,
    JournalEntryCreate,
    JournalEntryUpdate,
)


def test_trade_annotation_out_defaults():
    a = TradeAnnotationOut(
        id="a1", run_id="r1", trade_index=0,
        content="good entry", tags=[], created_at="2026-01-01", updated_at="2026-01-01",
    )
    assert a.trade_index == 0
    assert a.tags == []


def test_trade_annotation_update_with_tags():
    u = TradeAnnotationUpdate(content="updated", tags=["momentum", "breakout"])
    assert u.content == "updated"
    assert u.tags == ["momentum", "breakout"]


def test_trade_annotation_update_default_tags():
    u = TradeAnnotationUpdate(content="simple note")
    assert u.tags == []


def test_journal_entry_out_nullable_run_id():
    j = JournalEntryOut(
        id="j1", session_id="s1", run_id=None,
        title="Observation", content="Market was volatile",
        entry_type="observation", created_at="2026-01-01", updated_at="2026-01-01",
    )
    assert j.run_id is None
    assert j.entry_type == "observation"


def test_journal_entry_create_defaults():
    c = JournalEntryCreate(title="Note", content="Body")
    assert c.run_id is None
    assert c.entry_type == "note"


def test_journal_entry_create_with_run():
    c = JournalEntryCreate(title="Run note", content="Body", run_id="r1", entry_type="hypothesis")
    assert c.run_id == "r1"
    assert c.entry_type == "hypothesis"


def test_journal_entry_update_partial():
    u = JournalEntryUpdate(title="New title")
    assert u.title == "New title"
    assert u.content is None
    assert u.entry_type is None


def test_session_out_includes_notes():
    s = SessionOut(
        id="s1", name="Test", workspace_id=0, portfolio_config=None,
        data_source=None, start_date=None, end_date=None, engine_options=None,
        created_at="2026-01-01", updated_at="2026-01-01",
    )
    assert s.notes == ""


def test_session_update_notes_field():
    u = SessionUpdate(notes="My research notes")
    assert u.notes == "My research notes"


def test_session_summary_includes_notes():
    s = SessionSummary(
        id="s1", name="Test", workspace_id=0,
        created_at="2026-01-01", updated_at="2026-01-01",
    )
    assert s.notes == ""
