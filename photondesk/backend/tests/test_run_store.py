"""Tests for RunStore — SQLite CRUD for runs."""

import sqlite3

import pytest

from photondesk.db import get_connection, init_db
from photondesk.services.run_store import RunStore


@pytest.fixture()
def store(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    # Insert a session for foreign key
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("sess1", "Test", 0, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
    )
    conn.commit()
    yield RunStore(conn)
    conn.close()


def test_create_run(store):
    run = store.create_run(
        session_id="sess1",
        portfolio_config={"name": "Test"},
        data_source="demo_etf",
    )
    assert run.session_id == "sess1"
    assert run.run_number == 1
    assert run.status == "pending"
    assert run.portfolio_config == {"name": "Test"}
    assert run.data_source == "demo_etf"


def test_create_run_increments_number(store):
    r1 = store.create_run("sess1", {"name": "A"}, "demo_etf")
    r2 = store.create_run("sess1", {"name": "B"}, "demo_etf")
    assert r1.run_number == 1
    assert r2.run_number == 2


def test_get_run(store):
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    fetched = store.get(created.id)
    assert fetched is not None
    assert fetched.id == created.id
    assert fetched.run_number == 1


def test_get_nonexistent_returns_none(store):
    assert store.get("nonexistent") is None


def test_list_runs(store):
    store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.create_run("sess1", {"name": "B"}, "demo_etf")
    runs = store.list_runs("sess1")
    assert len(runs) == 2
    # Ordered by run_number ascending
    assert runs[0].run_number == 1
    assert runs[1].run_number == 2


def test_a_listed_run_says_what_kind_it_is(store):
    for kind in (None, "rts_test", "rts_optimize"):
        run = store.create_run("sess1", {}, None, kind=kind)
        store.complete_run(run.id, metrics={}, equity_series={}, trades=[], duration_ms=1)
    assert [run.kind for run in store.list_runs("sess1")] == [None, "rts_test", "rts_optimize"]


def test_list_runs_empty(store):
    assert store.list_runs("sess1") == []


def test_complete_run(store):
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        run_id=created.id,
        metrics={"Sharpe": 1.42, "CAGR": 0.12},
        equity_series={"dates": ["2020-01-01"], "curves": {"Combined": [100000]}},
        trades=[{"symbol": "SPY", "pnl": 100}],
        duration_ms=1500,
    )
    run = store.get(created.id)
    assert run.status == "completed"
    assert run.metrics["Sharpe"] == 1.42
    assert run.duration_ms == 1500
    assert len(run.trades) == 1


def test_complete_run_round_trips_additive_target_result(store):
    created = store.create_run("sess1", {"name": "Target"}, "demo_etf")
    target = {
        "schema_version": "photontest.target-result.v1",
        "adjustments": [{"symbol": "SPY", "approved_delta": 2.0}],
    }
    store.complete_run(
        run_id=created.id,
        metrics={"Sharpe": 1.0},
        equity_series={"dates": [], "curves": {}},
        trades=[],
        duration_ms=10,
        target=target,
    )

    assert store.get(created.id).target == target


def test_target_activity_counts_are_separate_from_closed_trade_count(store):
    created = store.create_run("sess1", {"name": "Target"}, "demo_etf")
    target = {
        "schema_version": "photontest.target-result.v1",
        "fills": [{"signed_quantity": 1}, {"signed_quantity": -1}],
        "trade_episodes": [{"symbol": "SPY", "net_pnl": 10}],
        "metrics": {"fill_count": 2},
    }
    store.complete_run(
        created.id,
        metrics={"Trades": 0},
        equity_series={"dates": [], "curves": {}},
        trades=[],
        duration_ms=10,
        target=target,
    )

    result = store.get(created.id)
    summary = store.list_runs("sess1")[0]
    assert result.metrics["Trades"] == 0
    assert "_target_fill_count" not in result.metrics
    assert "_target_episode_count" not in result.metrics
    assert summary.trades == 0
    assert summary.target_fill_count == 2
    assert summary.target_episode_count == 1


def test_fail_run(store):
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.fail_run(created.id, "Something broke", duration_ms=500)
    run = store.get(created.id)
    assert run.status == "failed"
    assert run.error_message == "Something broke"
    assert run.duration_ms == 500


def test_list_runs_shows_sharpe(store):
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        created.id,
        metrics={"Sharpe": 1.42},
        equity_series={"dates": [], "curves": {}},
        trades=[],
        duration_ms=100,
    )
    runs = store.list_runs("sess1")
    assert runs[0].sharpe == 1.42


def test_cascade_delete(store):
    """Runs should be deleted when session is deleted."""
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store._conn.execute("DELETE FROM sessions WHERE id = ?", ("sess1",))
    store._conn.commit()
    assert store.get(created.id) is None
    assert store.list_runs("sess1") == []


def test_create_run_with_sweep_id(store):
    """create_run with sweep_id stores it and does not break existing flow."""
    run = store.create_run("sess1", {"name": "A"}, "demo_etf", sweep_id="sweep1")
    assert run.status == "pending"
    assert run.run_number == 1
    # Verify sweep_id stored in DB
    row = store._conn.execute("SELECT sweep_id FROM runs WHERE id = ?", (run.id,)).fetchone()
    assert row[0] == "sweep1"


def test_create_run_without_sweep_id_is_null(store):
    """create_run without sweep_id keeps NULL."""
    run = store.create_run("sess1", {"name": "A"}, "demo_etf")
    row = store._conn.execute("SELECT sweep_id FROM runs WHERE id = ?", (run.id,)).fetchone()
    assert row[0] is None


def test_list_runs_for_sweep(store):
    """list_runs_for_sweep returns only runs with matching sweep_id."""
    store.create_run("sess1", {"name": "A"}, "demo_etf", sweep_id="sweep1")
    store.create_run("sess1", {"name": "B"}, "demo_etf", sweep_id="sweep1")
    store.create_run("sess1", {"name": "C"}, "demo_etf")  # no sweep
    runs = store.list_runs_for_sweep("sweep1")
    assert len(runs) == 2
    assert runs[0].run_number < runs[1].run_number


def test_list_runs_for_sweep_empty(store):
    """list_runs_for_sweep returns empty list when no runs match."""
    assert store.list_runs_for_sweep("nonexistent") == []


def test_create_run_persists_optimization_id_and_lists(store):
    """create_run threads optimization_id end-to-end (store + RunOut + listing)."""
    r = store.create_run("sess1", {}, None, optimization_id="opt_abc123")
    got = store.get(r.id)
    assert got.optimization_id == "opt_abc123"
    rows = store.list_runs_for_optimization("opt_abc123")
    assert [x.id for x in rows] == [r.id]


def test_create_run_without_optimization_id_is_none(store):
    """create_run without optimization_id keeps it None on the RunOut."""
    r = store.create_run("sess1", {}, None)
    assert store.get(r.id).optimization_id is None


def test_optimization_trial_identity_is_unique(store):
    first = store.create_run(
        "sess1", {}, None, optimization_id="opt1", optimization_trial_id=7
    )
    assert store.get(first.id).optimization_trial_id == 7
    with pytest.raises(Exception, match="UNIQUE constraint failed"):
        store.create_run(
            "sess1", {}, None, optimization_id="opt1", optimization_trial_id=7
        )


def test_list_runs_for_optimization_empty(store):
    """list_runs_for_optimization returns empty list when no runs match."""
    assert store.list_runs_for_optimization("nonexistent") == []


def test_sweep_id_and_optimization_id_are_independent(store):
    """A run may carry sweep_id, optimization_id, both, or neither."""
    sweep_only = store.create_run("sess1", {}, None, sweep_id="sweep1")
    opt_only = store.create_run("sess1", {}, None, optimization_id="opt1")
    both = store.create_run("sess1", {}, None, sweep_id="sweep1", optimization_id="opt1")

    assert store.get(sweep_only.id).optimization_id is None
    assert store.get(opt_only.id).optimization_id == "opt1"

    assert [x.id for x in store.list_runs_for_sweep("sweep1")] == [sweep_only.id, both.id]
    assert [x.id for x in store.list_runs_for_optimization("opt1")] == [opt_only.id, both.id]


def test_cancel_run_marks_cancelled(store):
    """cancel_run flips a pending/running run to 'cancelled'."""
    run = store.create_run("sess1", {"name": "A"}, "demo_etf")
    assert store.cancel_run(run.id) is True
    assert store.get(run.id).status == "cancelled"


def test_cancel_run_nonexistent_returns_false(store):
    """cancel_run on an unknown id is a no-op returning False."""
    assert store.cancel_run("nonexistent") is False


def test_cancel_run_terminal_run_returns_false(store):
    """cancel_run does not touch a completed/failed run."""
    run = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        run.id, {"Sharpe": 1.0},
        {"dates": ["2020-01-01"], "curves": {"Portfolio": [100000]}}, [], 100,
    )
    assert store.cancel_run(run.id) is False
    assert store.get(run.id).status == "completed"


def test_cancel_wins_over_late_completion(store):
    run = store.create_run("sess1", {"name": "A"}, "demo_etf")
    assert store.mark_running(run.id) is True
    assert store.cancel_run(run.id) is True

    published = store.complete_run(
        run.id, {"Sharpe": 9.0}, {"dates": [], "curves": {}}, [], 1,
        receipt={"schema_version": "photontest.run-receipt.v1"},
    )

    assert published is False
    current = store.get(run.id)
    assert current.status == "cancelled"
    assert current.metrics is None


def test_recover_interrupted_runs_marks_orphaned(store):
    pending = store.create_run("sess1", {}, None)
    running = store.create_run("sess1", {}, None)
    assert store.mark_running(running.id)

    assert store.recover_interrupted_runs() == 2
    recovered_pending = store.get(pending.id)
    recovered_running = store.get(running.id)
    assert recovered_pending.status == "orphaned"
    assert recovered_running.status == "orphaned"
    assert recovered_pending.error_message == "Interrupted by application restart"
    assert recovered_running.error_message == "Interrupted by application restart"


def test_reclaim_terminal_runs_keeps_newest_and_protects_evidence(store):
    old = store.create_run("sess1", {"name": "old"}, "demo_etf")
    favorite = store.create_run("sess1", {"name": "favorite"}, "demo_etf")
    referenced = store.create_run("sess1", {"name": "journaled"}, "demo_etf")
    newest = store.create_run("sess1", {"name": "newest"}, "demo_etf")
    for run in (old, favorite, referenced, newest):
        store.complete_run(run.id, {"Sharpe": 1.0}, {"dates": []}, [], 1)
    store.set_run_favorite(favorite.id, True)
    store._conn.execute(
        "INSERT INTO journal_entries "
        "(id, session_id, run_id, title, content, entry_type, created_at, updated_at) "
        "VALUES ('j1', 'sess1', ?, '', '', 'note', '2026-01-01', '2026-01-01')",
        (referenced.id,),
    )
    store._conn.commit()

    preview = store.reclaim_terminal_runs(keep_latest=1, dry_run=True)
    assert preview["reclaimable_runs"] == 1
    assert store.get(old.id) is not None
    result = store.reclaim_terminal_runs(keep_latest=1)
    assert result["reclaimed_runs"] == 1
    assert store.get(old.id) is None
    assert store.get(newest.id) is not None
    assert store.get(favorite.id) is not None
    assert store.get(referenced.id) is not None


def test_reclaim_never_deletes_active_or_workflow_runs(store):
    active = store.create_run("sess1", {"name": "active"}, "demo_etf")
    workflow = store.create_run(
        "sess1", {"name": "workflow"}, "demo_etf", sweep_id="sweep-1"
    )
    store.complete_run(workflow.id, {"Sharpe": 1.0}, {"dates": []}, [], 1)
    result = store.reclaim_terminal_runs(keep_latest=0)
    assert result["reclaimed_runs"] == 0
    assert store.get(active.id) is not None
    assert store.get(workflow.id) is not None


def test_estimated_database_bytes_drops_when_pages_become_reusable(store):
    run = store.create_run("sess1", {"blob": "x" * 50_000}, "demo_etf")
    store.complete_run(
        run.id,
        {"Sharpe": 1.0},
        {"dates": [], "curves": {"Combined": [1.0] * 10_000}},
        [],
        1,
    )
    before = store.estimated_database_bytes()
    store.reclaim_terminal_runs(keep_latest=0)
    after = store.estimated_database_bytes()
    assert after < before


def test_completed_run_exposes_immutable_receipt(store):
    run = store.create_run("sess1", {}, None)
    receipt = {"schema_version": "photontest.run-receipt.v1", "receipt_sha256": "x"}
    assert store.mark_running(run.id)
    assert store.complete_run(
        run.id, {}, {"dates": [], "curves": {}}, [], 1, receipt=receipt
    )
    assert store.get(run.id).receipt == receipt


def _capture_sql(store):
    """Record every SQL statement the store executes via sqlite's trace hook."""
    captured: list[str] = []
    store._conn.set_trace_callback(captured.append)
    return captured


def test_list_runs_does_not_select_result_data(store):
    """N12: list_runs scopes columns and never fetches the result_data blob."""
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        created.id, {"Sharpe": 1.0},
        {"dates": ["2020-01-01"], "curves": {"Portfolio": [100000]}},
        [{"symbol": "SPY", "pnl": 100}], 100,
    )
    captured = _capture_sql(store)
    runs = store.list_runs("sess1")
    assert len(runs) == 1
    assert runs[0].sharpe == 1.0
    select_sql = " ".join(captured)
    assert "result_data" not in select_sql
    assert "SELECT *" not in select_sql.upper()


def test_list_active_runs_does_not_select_result_data(store):
    """N12: list_active_runs scopes columns and never fetches result_data."""
    store.create_run("sess1", {"name": "A"}, "demo_etf")
    captured = _capture_sql(store)
    runs = store.list_active_runs()
    assert len(runs) == 1
    select_sql = " ".join(captured)
    assert "result_data" not in select_sql
    assert "SELECT *" not in select_sql.upper()


def test_list_recent_runs_does_not_select_result_data(store):
    """N12: list_recent_runs scopes columns and never fetches result_data."""
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        created.id, {"Sharpe": 1.0, "CAGR": 0.1, "MaxDD": -0.05},
        {"dates": ["2020-01-01"], "curves": {"Portfolio": [100000]}},
        [{"symbol": "SPY", "pnl": 100}], 100,
    )
    captured = _capture_sql(store)
    runs = store.list_recent_runs()
    assert len(runs) == 1
    assert runs[0].session_name == "Test"
    assert runs[0].sharpe == 1.0
    select_sql = " ".join(captured)
    assert "result_data" not in select_sql
    assert "r.*" not in select_sql


def test_get_still_loads_result_data(store):
    """N12: get() keeps loading result_data (trades/equity) — list-only change."""
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        created.id, {"Sharpe": 1.0},
        {"dates": ["2020-01-01"], "curves": {"Portfolio": [100000]}},
        [{"symbol": "SPY", "pnl": 100}], 100,
    )
    run = store.get(created.id)
    assert run is not None
    assert run.trades == [{"symbol": "SPY", "pnl": 100}]
    assert run.equity_series["dates"] == ["2020-01-01"] and run.equity_series["curves"] == {"Portfolio": [100000]}
    assert run.equity_series["returns"] == {"Portfolio": [0.0]}


def test_list_runs_for_sweep_still_loads_result_data(store):
    """N12: list_runs_for_sweep keeps the blob (sweep best-pick needs it)."""
    created = store.create_run("sess1", {"name": "A"}, "demo_etf", sweep_id="sweep1")
    store.complete_run(
        created.id, {"Sharpe": 1.0},
        {"dates": ["2020-01-01"], "curves": {"Portfolio": [100000]}},
        [{"symbol": "SPY", "pnl": 100}], 100,
    )
    runs = store.list_runs_for_sweep("sweep1")
    assert len(runs) == 1
    assert runs[0].trades == [{"symbol": "SPY", "pnl": 100}]


# --- L4: denormalized indexed metric columns ---


def test_complete_run_populates_denormalized_metric_columns(store):
    """L4: complete_run writes sharpe/cagr/maxdd into real indexed columns."""
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        created.id,
        metrics={"Sharpe": 1.42, "CAGR": 0.12, "MaxDD": -0.08},
        equity_series={"dates": [], "curves": {}},
        trades=[],
        duration_ms=100,
    )
    row = store._conn.execute(
        "SELECT metric_sharpe, metric_cagr, metric_max_dd FROM runs WHERE id = ?",
        (created.id,),
    ).fetchone()
    assert row["metric_sharpe"] == pytest.approx(1.42)
    assert row["metric_cagr"] == pytest.approx(0.12)
    assert row["metric_max_dd"] == pytest.approx(-0.08)


def test_complete_run_missing_metrics_leave_columns_null(store):
    """L4: absent metric keys leave the denormalized columns NULL (sort last)."""
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        created.id,
        metrics={"Sharpe": 0.9},  # no CAGR / MaxDD
        equity_series={"dates": [], "curves": {}},
        trades=[],
        duration_ms=100,
    )
    row = store._conn.execute(
        "SELECT metric_sharpe, metric_cagr, metric_max_dd FROM runs WHERE id = ?",
        (created.id,),
    ).fetchone()
    assert row["metric_sharpe"] == pytest.approx(0.9)
    assert row["metric_cagr"] is None
    assert row["metric_max_dd"] is None


def test_list_recent_runs_sort_uses_denormalized_columns_not_json(store):
    """L4: sorting by sharpe/cagr/max_dd hits the indexed columns, not json_extract."""
    created = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        created.id, {"Sharpe": 1.0, "CAGR": 0.1, "MaxDD": -0.05},
        {"dates": [], "curves": {}}, [], 100,
    )
    for metric in ("sharpe", "cagr", "max_dd"):
        captured = _capture_sql(store)
        runs = store.list_recent_runs(sort=metric, order="desc")
        assert len(runs) == 1
        select_sql = " ".join(captured)
        assert "json_extract" not in select_sql, (
            f"sort={metric} still uses json_extract: {select_sql}"
        )


def test_list_recent_runs_sort_by_metric_orders_correctly(store):
    """L4: denormalized-column sort produces the correct ordering + NULLs last."""
    a = store.create_run("sess1", {"name": "A"}, "demo_etf")
    b = store.create_run("sess1", {"name": "B"}, "demo_etf")
    c = store.create_run("sess1", {"name": "C"}, "demo_etf")
    store.complete_run(a.id, {"Sharpe": 0.5}, {"dates": [], "curves": {}}, [], 1)
    store.complete_run(b.id, {"Sharpe": 2.5}, {"dates": [], "curves": {}}, [], 1)
    # c left with no Sharpe metric -> NULL column -> sorts last.
    store.complete_run(c.id, {"CAGR": 0.1}, {"dates": [], "curves": {}}, [], 1)

    runs = store.list_recent_runs(sort="sharpe", order="desc")
    ids = [r.id for r in runs]
    assert ids[0] == b.id  # 2.5
    assert ids[1] == a.id  # 0.5
    assert ids[2] == c.id  # NULL last


# --- X12: total-count pagination ---


def test_count_recent_runs_counts_all_rows(store):
    """count_recent_runs returns the unpaginated total across all sessions."""
    for _ in range(3):
        store.create_run("sess1", {"name": "A"}, "demo_etf")
    assert store.count_recent_runs() == 3


def test_count_recent_runs_ignores_limit_and_offset(store):
    """The total reflects the full filtered set, not the current page window."""
    for _ in range(5):
        store.create_run("sess1", {"name": "A"}, "demo_etf")
    # A single-row page still reports the full total.
    page = store.list_recent_runs(limit=1, offset=0)
    assert len(page) == 1
    assert store.count_recent_runs() == 5


def test_count_recent_runs_respects_filters(store):
    """count_recent_runs honours status/session/q filters identically to list."""
    a = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.fail_run(a.id, "boom", 10)
    store.create_run("sess1", {"name": "B"}, "demo_etf")
    store.create_run("sess1", {"name": "C"}, "demo_etf")

    assert store.count_recent_runs() == 3
    assert store.count_recent_runs(status="failed") == 1
    assert store.count_recent_runs(status="pending") == 2
    assert store.count_recent_runs(session_id="sess1") == 3
    assert store.count_recent_runs(session_id="other") == 0
    # q matches the joined session name ("Test").
    assert store.count_recent_runs(q="Test") == 3
    assert store.count_recent_runs(q="nope") == 0


# --- L14: promote/shortlist runs (favorite + tags) ---


def test_new_run_defaults_to_not_favorite_no_tags(store):
    """L14: a freshly created run is not favorited and carries no tags."""
    run = store.create_run("sess1", {"name": "A"}, "demo_etf")
    fetched = store.get(run.id)
    assert fetched.favorite is False
    assert fetched.tags == []


def test_set_run_favorite_toggles_flag(store):
    """L14: set_run_favorite flips the persisted favorite flag."""
    run = store.create_run("sess1", {"name": "A"}, "demo_etf")
    assert store.set_run_favorite(run.id, True) is True
    assert store.get(run.id).favorite is True
    assert store.set_run_favorite(run.id, False) is True
    assert store.get(run.id).favorite is False


def test_set_run_favorite_unknown_returns_false(store):
    """L14: favoriting an unknown run id is a no-op returning False."""
    assert store.set_run_favorite("nonexistent", True) is False


def test_set_run_tags_persists_list(store):
    """L14: set_run_tags stores the tag list (dedup/normalized by store)."""
    run = store.create_run("sess1", {"name": "A"}, "demo_etf")
    assert store.set_run_tags(run.id, ["alpha", "keep"]) is True
    assert store.get(run.id).tags == ["alpha", "keep"]
    # Replacing wholesale (not merging).
    store.set_run_tags(run.id, ["only"])
    assert store.get(run.id).tags == ["only"]


def test_set_run_tags_unknown_returns_false(store):
    """L14: tagging an unknown run id is a no-op returning False."""
    assert store.set_run_tags("nonexistent", ["x"]) is False


def test_favorite_and_tags_surface_in_recent_runs(store):
    """L14: list_recent_runs exposes favorite + tags on each item."""
    run = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.complete_run(
        run.id, {"Sharpe": 1.0}, {"dates": [], "curves": {}}, [], 1,
    )
    store.set_run_favorite(run.id, True)
    store.set_run_tags(run.id, ["promising"])
    items = store.list_recent_runs()
    assert items[0].favorite is True
    assert items[0].tags == ["promising"]


def test_list_recent_runs_favorite_filter(store):
    """L14: favorite=True restricts the list to shortlisted (favorited) runs."""
    a = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.create_run("sess1", {"name": "B"}, "demo_etf")
    store.set_run_favorite(a.id, True)
    favs = store.list_recent_runs(favorite=True)
    assert [r.id for r in favs] == [a.id]
    assert store.count_recent_runs(favorite=True) == 1
    # No filter still returns everything.
    assert len(store.list_recent_runs()) == 2


def test_recent_runs_favorite_filter_does_not_select_result_data(store):
    """L14: the favorite filter keeps the column-scoped (no result_data) query."""
    a = store.create_run("sess1", {"name": "A"}, "demo_etf")
    store.set_run_favorite(a.id, True)
    captured = _capture_sql(store)
    runs = store.list_recent_runs(favorite=True)
    assert len(runs) == 1
    select_sql = " ".join(captured)
    assert "result_data" not in select_sql


def test_standalone_recent_runs_leave_out_sweep_and_optimization_runs(store):
    plain = store.create_run("sess1", {}, None)
    swept = store.create_run("sess1", {}, None, sweep_id="sweep1")
    store.create_run("sess1", {}, None, optimization_id="opt1")
    ids = [r.id for r in store.list_recent_runs(standalone=True)]
    assert ids == [plain.id]
    assert store.count_recent_runs(standalone=True) == 1
    assert len(store.list_recent_runs()) == 3
    summaries = {r.id: r for r in store.list_runs("sess1")}
    assert summaries[swept.id].sweep_id == "sweep1"
    assert summaries[plain.id].sweep_id is None
