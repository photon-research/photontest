from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from tests.engine_fixtures import make_cache, make_ohlcv


def test_engine_advanced_fast_routes_to_photon_when_engine_photon():
    df = make_ohlcv(n_bars=12, symbols=("AAA", "BBB"), seed=1)
    strat = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out = run_backtest_advanced_fast(strat, df, 123.0, {"engine": "photon"})
    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "s0"
    assert out["name"] == "s0"
    assert isinstance(out["symbols"], list) and out["symbols"]
    assert isinstance(out["final_equity"], float)
    assert isinstance(out["initial_capital"], float)
    assert len(out["equity_curve"]) == 12
    # G-1: these are now two independently-computed series (account curve versus the
    # gross per-strategy attribution column) rather than one object under two keys. With
    # no costs they agree mathematically but not to the last ulp, so compare values.
    assert out["equity_curve_alloc"] == pytest.approx(out["equity_curve"], rel=1e-9)


def test_run_backtest_photon_returns_dict_for_single_and_list_for_multi():
    df = make_ohlcv(n_bars=10, symbols=("AAA",), seed=2)
    s0 = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    s1 = AdvancedStrategy(
        name="s1",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out1 = run_backtest_photon(s0, df, 1000.0, {"engine": "photon"})
    assert isinstance(out1, dict)
    assert out1["engine"] == "photon"
    assert out1["strategy_name"] == "s0"
    assert out1["equity_curve_alloc"] == pytest.approx(out1["equity_curve"], rel=1e-9)
    assert isinstance(out1["symbols"], list) and out1["symbols"]
    assert len(out1["equity_curve"]) == 10
    out2 = run_backtest_photon([s0, s1], df, 1000.0, {"engine": "photon"})
    assert isinstance(out2, list)
    assert len(out2) == 3
    assert out2[0]["engine"] == "photon"
    assert out2[0]["strategy_name"] == "s0"
    assert out2[0]["equity_curve_alloc"] == out2[0]["equity_curve"]
    assert out2[1]["strategy_name"] == "s1"
    assert out2[1]["equity_curve_alloc"] == out2[1]["equity_curve"]
    assert out2[2]["strategy_name"] == "PORTFOLIO"


def test_run_backtest_phase_timing_path_writes_completion_payload(tmp_path):
    timing_path = tmp_path / "phase_timing.json"
    df = make_ohlcv(n_bars=10, symbols=("AAA",), seed=20)
    strat = AdvancedStrategy(
        name="timed",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(
        strat,
        df,
        1000.0,
        {"engine": "photon", "phase_timing_path": str(timing_path)},
    )

    payload = json.loads(timing_path.read_text(encoding="utf-8"))
    phases = [record["phase"] for record in payload["records"]]
    assert out["engine"] == "photon"
    assert payload["status"] == "completed"
    assert "compile_portfolio" in phases
    assert "run_simulation" in phases
    assert "run_simulation_initialized" in phases
    # phase-level timing keeps the compiled core; per-bar checkpoints exist only on the loop
    assert "run_simulation_core" in phases
    path = [r for r in payload["records"] if r["phase"] == "simulation_path"][0]
    assert path["metadata"]["core_path"] == "core"
    assert "build_results" in phases
    completed = [r for r in payload["records"] if r["phase"] == "run_simulation"][0]
    assert completed["peak_rss_mb"] > 0

    plain = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})
    assert plain["trades"] == out["trades"]
    assert plain["equity_curve"] == out["equity_curve"]


def test_run_backtest_per_bar_subphase_timing_runs_the_loop(tmp_path):
    timing_path = tmp_path / "phase_timing.json"
    df = make_ohlcv(n_bars=10, symbols=("AAA",), seed=20)
    strat = AdvancedStrategy(
        name="timed", side="long", entry_setup="C > 0", exit_rule="0",
        max_positions=1, qty_type="percent", quantity=0.5,
    )
    out = run_backtest_photon(
        strat, df, 1000.0,
        {"engine": "photon", "phase_timing_path": str(timing_path), "simulation_subphase_timing": True},
    )
    payload = json.loads(timing_path.read_text(encoding="utf-8"))
    phases = [record["phase"] for record in payload["records"]]
    path = [r for r in payload["records"] if r["phase"] == "simulation_path"][0]
    assert path["metadata"]["core_path"].startswith("unsupported: diagnostic sinks")
    assert out["trades"] is not None
    assert "run_simulation_bar_done" in phases
    assert payload["aggregates"]["sim.bar_loop"]["count"] >= 1


def test_run_backtest_phase_timing_path_records_failed_runtime(monkeypatch, tmp_path):
    import photontest.engine.run as run_module

    def fail_runtime(*args, **kwargs):
        raise RuntimeError("simulated runtime failure")

    monkeypatch.setattr(run_module, "run_simulation", fail_runtime)

    timing_path = tmp_path / "phase_timing_failed.json"
    df = make_ohlcv(n_bars=10, symbols=("AAA",), seed=21)
    strat = AdvancedStrategy(
        name="timed_fail",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    with pytest.raises(RuntimeError, match="simulated runtime failure"):
        run_backtest_photon(
            strat,
            df,
            1000.0,
            {"engine": "photon", "phase_timing_path": str(timing_path)},
        )

    payload = json.loads(timing_path.read_text(encoding="utf-8"))
    runtime_records = [
        record for record in payload["records"] if record["phase"] == "run_simulation"
    ]
    assert payload["status"] == "failed"
    assert runtime_records[-1]["status"] == "failed"


def test_library_and_indicator_wiring_ma_c_5():
    df = make_ohlcv(n_bars=30, symbols=("AAA", "BBB"), seed=3)
    strat = AdvancedStrategy(
        name="ma_lib",
        side="long",
        entry_setup="C > my_ma",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out = run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "library": {"my_ma": "MA(C,5)"},
            "rt_use_available_bars": True,
        },
    )
    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "ma_lib"
    assert out["name"] == "ma_lib"
    assert isinstance(out["symbols"], list) and out["symbols"]
    assert isinstance(out["final_equity"], float)
    assert "portfolio" in out and "equity_curve" in out["portfolio"]
    assert len(out["equity_curve"]) == 30


def test_automatic_start_idx_respects_available_bar_policy(monkeypatch):
    import photontest.engine.run as run_module

    captured: list[int] = []

    def fake_compile_portfolio(
        strategies,
        matrices,
        options,
        initial_capital,
        dates=None,
        symbols=None,
        warning_sink=None,
        strategy_clock_plans=None,
        strategy_symbol_clock_plans=None,
        execution_bar_starts=None,
        strategy_clock_windows=None,
        strategy_symbol_clock_windows=None,
        default_execution_symbol_mask=None,
        coarse_execution_bindings=None,
        generated_definitions=None,
    ):
        captured.append(int(options["start_idx"]))
        return SimpleNamespace()

    monkeypatch.setattr(run_module, "compile_portfolio", fake_compile_portfolio)
    monkeypatch.setattr(
        run_module,
        "run_simulation",
        lambda *args, **kwargs: SimpleNamespace(allocator_trace=None),
    )
    monkeypatch.setattr(
        run_module,
        "build_results",
        lambda *args, **kwargs: [
            {
                "trades": [],
                "equity_curve": [1000.0] * 8,
                "order_history": [],
                "position_history": [0] * 8,
                "gross_exposure_frac": [0.0] * 8,
                "net_exposure_frac": [0.0] * 8,
                "long_exposure_frac": [0.0] * 8,
                "short_exposure_frac": [0.0] * 8,
                "final_equity": 1000.0,
                "initial_capital": 1000.0,
                "strategy_name": "warmup",
                "engine": "photon",
                "symbols": ["AAA"],
                "name": "warmup",
                "portfolio_equity_curve": [1000.0] * 8,
                "portfolio": {"equity_curve": [1000.0] * 8, "engine": "photon"},
            }
        ],
    )

    df = make_ohlcv(n_bars=8, symbols=("AAA",), seed=31)
    strat = AdvancedStrategy(
        name="warmup",
        side="long",
        entry_setup="C >= my_ma",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "library": {"my_ma": "MA(C,5)"},
            "use_available_bars": True,
        },
    )
    run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "library": {"my_ma": "MA(C,5)"},
            "rt_use_available_bars": False,
        },
    )

    assert captured == [0, 5]


def test_photon_allocator_trace_included_for_traced_strategy():
    df = make_ohlcv(n_bars=8, symbols=("AAA", "BBB"), seed=5)
    strat = AdvancedStrategy(
        name="trace_me",
        side="long",
        entry_setup="C > 0",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "selector_mode": "realtest",
            "include_allocator_debug": True,
            "trace_strategies": ["trace_me"],
        },
    )

    assert isinstance(out.get("allocator_trace"), list)
    assert out["allocator_trace"]
    first = out["allocator_trace"][0]
    assert first["strategy"] == "trace_me"
    assert first["selector_mode"] == "realtest"
    assert "candidates" in first
    assert "bar_date_key" in first
    assert "source_setup_bar_index" in first
    assert "source_setup_date_key" in first
    assert "setup_date_key" in first
    assert "fill_evaluation_date_key" in first
    decision_record = next(
        rec
        for rec in out["allocator_trace"]
        if rec.get("event_type") == "allocation" and rec.get("decision_trace")
    )
    assert "decision_trace" in decision_record
    assert isinstance(decision_record["decision_trace"], list)
    first_step = decision_record["decision_trace"][0]
    assert "decision_index" in first_step
    assert "remaining_slots_before" in first_step
    assert "entries_this_turn_before" in first_step
    assert "source_setup_bar_index" in first_step
    assert "source_setup_date_key" in first_step
    assert "setup_bar_index" in first_step
    assert "setup_date_key" in first_step
    assert "fill_evaluation_bar_index" in first_step
    assert "fill_evaluation_date_key" in first_step
    fill_record = next(rec for rec in out["allocator_trace"] if rec.get("event_type") == "fill")
    assert fill_record["sizing_qty_type"] == "percent"
    assert fill_record["sizing_quantity"] == pytest.approx(0.5)
    assert fill_record["sizing_quantity_source"] == "strategy_quantity"
    assert fill_record["sizing_price"] > 0.0
    assert fill_record["sizing_exec_price"] > 0.0
    assert fill_record["sizing_order_price_shares"] > 0.0
    assert fill_record["sizing_final_shares"] == pytest.approx(fill_record["filled_shares"])
    assert fill_record["sizing_equity_base"] == pytest.approx(1000.0)
    assert fill_record["sizing_cash_base"] == pytest.approx(1000.0)


def test_photon_allocator_trace_includes_requested_field_values():
    df = make_ohlcv(n_bars=8, symbols=("AAA",), seed=55)
    strat = AdvancedStrategy(
        name="trace_fields",
        side="long",
        entry_setup="C > MA(C, 2)",
        entry_limit="C * 1.10",
        exit_rule="bars_held >= 1",
        setup_score="C",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "selector_mode": "realtest",
            "include_allocator_debug": True,
            "trace_strategies": ["trace_fields"],
            "allocator_trace_start_date": "2020-01-03",
            "allocator_trace_end_date": "2020-01-06",
            "allocator_trace_fields": ["C", "EntrySetup", "EntryLimit", "SetupScore", "is_in_universe"],
            "allocator_trace_expressions": {"ma2": "MA(C, 2)"},
        },
    )

    candidates = [
        candidate
        for record in out["allocator_trace"]
        if record.get("event_type") == "allocation"
        for candidate in record.get("candidates", [])
        if candidate.get("trace_fields")
    ]
    assert candidates
    candidate = next(
        item
        for item in candidates
        if item["trace_fields"]["ma2"]["source_setup"]["status"] == "ok"
    )
    fields = candidate["trace_fields"]
    assert fields["C"]["basis"] == "matrix"
    assert fields["C"]["source_setup"]["status"] == "ok"
    assert fields["C"]["allocation"]["status"] == "ok"
    assert fields["ma2"]["field"].startswith("__allocator_trace_expr__")
    assert fields["ma2"]["source_setup"]["status"] == "ok"
    assert fields["EntrySetup"]["basis"] == "compiled_strategy_field"
    assert fields["EntrySetup"]["source_setup"]["status"] == "not_available_for_shifted_compiled_field"
    assert fields["EntrySetup"]["allocation"]["value"] is True
    assert fields["EntryLimit"]["allocation"]["status"] == "ok"
    assert fields["SetupScore"]["allocation"]["status"] == "ok"
    assert fields["is_in_universe"]["allocation"]["value"] is True


def test_dynamic_setup_skip_trace_reports_current_allocation_value():
    df = make_ohlcv(n_bars=4, symbols=("AAA",), seed=55)
    strat = AdvancedStrategy(
        name="skip_probe", side="long", entry_setup="O > 0",
        exit_rule="0", setup_score="1", setup_skip="NetExp >= 0",
        max_positions=1, qty_type="shares", quantity=1,
    )
    out = run_backtest_photon(
        strat, df, 1000.0,
        {
            "selector_mode": "realtest", "use_prev_bar_for_entries": False,
            "include_allocator_debug": True, "trace_strategies": ["skip_probe"],
            "allocator_trace_fields": ["SetupSkip"],
        },
    )
    candidates = [
        candidate
        for record in out["allocator_trace"]
        if record.get("event_type") == "allocation"
        for candidate in record.get("candidates", [])
    ]
    assert candidates
    assert all(candidate["setup_skip"] is True for candidate in candidates)
    assert all(
        candidate["trace_fields"]["SetupSkip"]["allocation"]["value"] is True
        for candidate in candidates
    )


def test_photon_python_realtest_allocator_trace_is_noninvasive_for_working_orders():
    df = make_ohlcv(n_bars=18, symbols=("AAA", "BBB"), seed=58)
    strat = AdvancedStrategy(
        name="trace_python_rt_working_orders",
        side="long",
        entry_setup="C > MA(C, 2)",
        entry_limit="C * 0.995",
        exit_rule="bars_held >= 1",
        setup_score="C",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    base_options = {
        "engine": "photon",
        "selector_mode": "realtest",
        "include_orders": True,
        "include_allocator_debug": True,
        "working_orders_mode": "creation_time",

    }

    untraced = run_backtest_photon(strat, df, 1000.0, dict(base_options))
    traced = run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            **base_options,
            "trace_strategies": ["trace_python_rt_working_orders"],
            "allocator_trace_start_date": "1900-01-01",
            "allocator_trace_end_date": "3000-01-01",
        },
    )

    assert traced.get("allocator_trace")
    assert traced["final_equity"] == untraced["final_equity"]
    assert traced["equity_curve"] == untraced["equity_curve"]
    assert traced["trades"] == untraced["trades"]
    assert traced.get("orders", []) == untraced.get("orders", [])


def test_photon_allocator_trace_can_be_date_bounded_without_truncating_run():
    df = make_ohlcv(n_bars=8, symbols=("AAA", "BBB"), seed=51)
    strat = AdvancedStrategy(
        name="trace_window",
        side="long",
        entry_setup="C > 0",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "selector_mode": "realtest",
            "include_allocator_debug": True,
            "trace_strategies": ["trace_window"],
            "allocator_trace_start_date": "2020-01-04",
            "allocator_trace_end_date": "2020-01-05",
        },
    )

    trace = out.get("allocator_trace")
    assert isinstance(trace, list)
    assert trace
    assert len(out["equity_curve"]) == 8
    dated_records = [rec for rec in trace if rec.get("bar_date_key")]
    assert dated_records
    assert {
        rec["bar_date_key"] for rec in dated_records
    } <= {"2020-01-04", "2020-01-05"}
    assert any(rec.get("bar_date_key") == "2020-01-04" for rec in dated_records)
    assert any(rec.get("event_type") == "fill" for rec in trace)


def test_photon_allocator_trace_writes_json_file(tmp_path):
    df = make_ohlcv(n_bars=6, symbols=("AAA", "BBB"), seed=6)
    strat = AdvancedStrategy(
        name="trace_file",
        side="long",
        entry_setup="C > 0",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out_path = tmp_path / "allocator-trace.json"

    run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "selector_mode": "realtest",
            "trace_strategies": ["trace_file"],
            "allocator_trace_start_date": "2020-01-03",
            "allocator_trace_end_date": "2020-01-04",
            "allocator_trace_path": str(out_path),
        },
    )

    assert out_path.exists()
    payload = json.loads(out_path.read_text())
    assert payload["engine"] == "photon"
    assert payload["trace_strategies"] == ["trace_file"]
    assert payload["allocator_trace_start_date"] == "2020-01-03"
    assert payload["allocator_trace_end_date"] == "2020-01-04"
    assert payload["records"]
    assert any(rec["strategy"] == "trace_file" for rec in payload["records"])
    assert any(rec.get("event_type") == "fill" for rec in payload["records"])
    dated_records = [rec for rec in payload["records"] if rec.get("bar_date_key")]
    assert dated_records
    assert {rec["bar_date_key"] for rec in dated_records} <= {"2020-01-03", "2020-01-04"}


def test_photon_allocator_trace_includes_same_symbol_blocker_context():
    df = make_ohlcv(n_bars=4, symbols=("AAA",), seed=8)
    blocker = AdvancedStrategy(
        name="blocker",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    traced = AdvancedStrategy(
        name="trace_me",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(
        [blocker, traced],
        df,
        1000.0,
        {
            "engine": "photon",
            "selector_mode": "sequential",
            "include_allocator_debug": True,
            "trace_strategies": ["trace_me"],
        },
    )

    traced_out = next(
        result for result in out if result.get("strategy_name") == "trace_me"
    )
    candidate = next(
        cand
        for rec in traced_out["allocator_trace"]
        if rec.get("event_type") == "allocation"
        for cand in rec["candidates"]
        if cand["symbol"] == "AAA" and cand["reason"] == "max_same_symbol"
    )

    assert candidate["reason"] == "max_same_symbol"
    assert candidate["same_symbol_scheduled_other_count"] == 1
    assert candidate["same_symbol_scheduled_other_strategies"] == ["blocker"]
    assert candidate["max_same_symbol_blocker_source"] == "global_symbol_taken"
    assert candidate["max_same_symbol_scheduled_blockers"] == ["blocker"]


def test_photon_allocator_trace_includes_self_active_blocker_detail():
    df = make_ohlcv(n_bars=6, symbols=("AAA",), seed=9)
    strat = AdvancedStrategy(
        name="trace_me",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "selector_mode": "realtest",
            "include_allocator_debug": True,
            "trace_strategies": ["trace_me"],
        },
    )

    record, candidate = next(
        (rec, cand)
        for rec in out["allocator_trace"]
        if rec.get("event_type") == "allocation"
        for cand in rec["candidates"]
        if cand["symbol"] == "AAA" and cand.get("active_before_alloc")
    )

    detail = candidate["self_active_position"]
    assert record["active_positions"]
    assert record["active_positions"][0]["symbol"] == "AAA"
    assert detail["strategy"] == "trace_me"
    assert detail["symbol"] == "AAA"
    assert detail["side"] == 1
    assert detail["entry_bar_index"] >= 0
    assert detail["bars_held"] >= 1
    assert detail["shares"] > 0
    assert detail["fill_price"] > 0


def test_use_library_data_block_adds_rt_compat_aliases(monkeypatch):
    import photontest.engine.run as run_module

    captured: dict[str, object] = {}

    def fake_compile_portfolio(
        strategies,
        matrices,
        options,
        initial_capital,
        dates=None,
        symbols=None,
        warning_sink=None,
        strategy_clock_plans=None,
        strategy_symbol_clock_plans=None,
        execution_bar_starts=None,
        strategy_clock_windows=None,
        strategy_symbol_clock_windows=None,
        default_execution_symbol_mask=None,
        coarse_execution_bindings=None,
        generated_definitions=None,
    ):
        captured["matrices"] = matrices
        return SimpleNamespace()

    def fake_run_simulation(portfolio, selector_mode, options):
        return SimpleNamespace()

    def fake_build_results(
        state, portfolio, include_orders=False, include_allocator_debug=False, include_portfolio_records=True
    ):
        return [
            {
                "trades": [],
                "equity_curve": [1000.0] * 12,
                "order_history": [],
                "position_history": [0] * 12,
                "gross_exposure_frac": [0.0] * 12,
                "net_exposure_frac": [0.0] * 12,
                "long_exposure_frac": [0.0] * 12,
                "short_exposure_frac": [0.0] * 12,
                "final_equity": 1000.0,
                "initial_capital": 1000.0,
                "strategy_name": "alias_mode",
                "engine": "photon",
                "symbols": ["AAA", "BBB"],
                "name": "alias_mode",
                "portfolio_equity_curve": [1000.0] * 12,
                "portfolio": {"equity_curve": [1000.0] * 12, "engine": "photon"},
            }
        ]

    monkeypatch.setattr(run_module, "compile_portfolio", fake_compile_portfolio)
    monkeypatch.setattr(run_module, "run_simulation", fake_run_simulation)
    monkeypatch.setattr(run_module, "build_results", fake_build_results)

    df = make_ohlcv(n_bars=12, symbols=("AAA", "BBB"), seed=7)
    strat = AdvancedStrategy(
        name="alias_mode",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "use_library_data_block": True,
            "library": {
                "quantity_multiplier": "1 + 0*C",
                "max_positions_multiplier": "2 + 0*C",
                "basemaxexposure": "0.8 + 0*C",
                "maxlongnetexposure": "1.2 + 0*C",
                "maxshortnetexposure": "0.6 + 0*C",
                "CanTrade": "C > 0",
            },
        },
    )

    matrices = captured["matrices"]
    assert matrices is not None
    for src, dst in {
        "quantity_multiplier": "quantity_multiplier_rt",
        "max_positions_multiplier": "max_positions_multiplier_rt",
        "basemaxexposure": "basemaxexposure_rt",
        "maxlongnetexposure": "maxlongnetexposure_rt",
        "maxshortnetexposure": "maxshortnetexposure_rt",
    }.items():
        np.testing.assert_allclose(matrices[dst], matrices[src])
    np.testing.assert_array_equal(matrices["CanTrade_like"], matrices["CanTrade"])


def test_library_rank_formulas_stay_authored_and_rank_window_option_is_forwarded(
    monkeypatch,
):
    import photontest.engine.run as run_module

    captured: dict[str, object] = {}

    def fake_resolve_library(lib_exprs, base_matrices, **kwargs):
        captured["lib_exprs"] = dict(lib_exprs)
        captured["resolve_kwargs"] = dict(kwargs)
        return dict(base_matrices)

    def fake_compile_portfolio(
        strategies,
        matrices,
        options,
        initial_capital,
        dates=None,
        symbols=None,
        warning_sink=None,
        strategy_clock_plans=None,
        strategy_symbol_clock_plans=None,
        execution_bar_starts=None,
        strategy_clock_windows=None,
        strategy_symbol_clock_windows=None,
        default_execution_symbol_mask=None,
        coarse_execution_bindings=None,
        generated_definitions=None,
    ):
        return SimpleNamespace()

    def fake_run_simulation(portfolio, selector_mode, options):
        return SimpleNamespace()

    def fake_build_results(
        state, portfolio, include_orders=False, include_allocator_debug=False, include_portfolio_records=True
    ):
        return [
            {
                "trades": [],
                "equity_curve": [1000.0] * 8,
                "order_history": [],
                "position_history": [0] * 8,
                "gross_exposure_frac": [0.0] * 8,
                "net_exposure_frac": [0.0] * 8,
                "long_exposure_frac": [0.0] * 8,
                "short_exposure_frac": [0.0] * 8,
                "final_equity": 1000.0,
                "initial_capital": 1000.0,
                "strategy_name": "rank_compat",
                "engine": "photon",
                "symbols": ["AAA", "BBB"],
                "name": "rank_compat",
                "portfolio_equity_curve": [1000.0] * 8,
                "portfolio": {"equity_curve": [1000.0] * 8, "engine": "photon"},
            }
        ]

    monkeypatch.setattr(run_module, "resolve_library", fake_resolve_library)
    monkeypatch.setattr(run_module, "compile_portfolio", fake_compile_portfolio)
    monkeypatch.setattr(run_module, "run_simulation", fake_run_simulation)
    monkeypatch.setattr(run_module, "build_results", fake_build_results)

    df = make_ohlcv(n_bars=30, symbols=("AAA", "BBB"), seed=9)
    df["Extra"] = 10.0
    df["VolRank_full"] = 3.0
    df["MarketCapRank_full"] = 5.0
    strat = AdvancedStrategy(
        name="rank_compat",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "use_library_data_block": True,
            "full_rt_compatibility": True,
            "rt_rank_inputs_require_full_window": True,
            "library": {
                "volrank": "#rank(MA(V*C, 25))",
                "marketcaprank": "#rank(Extra)",
            },
        },
    )

    lib_exprs = captured["lib_exprs"]
    assert lib_exprs is not None
    # 2026-11-16: no automatic rewrite to precomputed *_full columns (legacy helper layer removed).
    assert lib_exprs["volrank"] == "#rank(MA(V*C, 25))"
    assert lib_exprs["marketcaprank"] == "#rank(Extra)"
    assert captured["resolve_kwargs"]["rank_inputs_require_full_window"] is True


def test_strict_library_data_block_computes_explicit_available_aliases(monkeypatch):
    import photontest.engine.run as run_module

    captured: dict[str, object] = {}

    def fake_compute_indicators(
        cache,
        requests,
        use_available_bars=False,
        adx_use_available_bars=None,
        adx_realtest_seed=False,
        own_bar_ma=False,
        roc_use_available_bars=False,
    ):
        captured.setdefault("indicator_modes", []).append(bool(use_available_bars))
        value = 7.0 if use_available_bars else 3.0
        return {"highest_H_3": np.full(cache.C.shape, value, dtype=np.float64)}

    def fake_resolve_library(lib_exprs, base_matrices, **kwargs):
        captured["base_matrices"] = dict(base_matrices)
        captured["resolve_kwargs"] = dict(kwargs)
        return dict(base_matrices)

    def fake_compile_portfolio(
        strategies,
        matrices,
        options,
        initial_capital,
        dates=None,
        symbols=None,
        warning_sink=None,
        strategy_clock_plans=None,
        strategy_symbol_clock_plans=None,
        execution_bar_starts=None,
        strategy_clock_windows=None,
        strategy_symbol_clock_windows=None,
        default_execution_symbol_mask=None,
        coarse_execution_bindings=None,
        generated_definitions=None,
    ):
        return SimpleNamespace()

    def fake_run_simulation(portfolio, selector_mode, options):
        return SimpleNamespace()

    def fake_build_results(
        state, portfolio, include_orders=False, include_allocator_debug=False, include_portfolio_records=True
    ):
        return [
            {
                "trades": [],
                "equity_curve": [1000.0] * 5,
                "order_history": [],
                "position_history": [0] * 5,
                "gross_exposure_frac": [0.0] * 5,
                "net_exposure_frac": [0.0] * 5,
                "long_exposure_frac": [0.0] * 5,
                "short_exposure_frac": [0.0] * 5,
                "final_equity": 1000.0,
                "initial_capital": 1000.0,
                "strategy_name": "strict_avail_alias",
                "engine": "photon",
                "symbols": ["AAA"],
                "name": "strict_avail_alias",
                "portfolio_equity_curve": [1000.0] * 5,
                "portfolio": {"equity_curve": [1000.0] * 5, "engine": "photon"},
            }
        ]

    monkeypatch.setattr(run_module, "compute_indicators", fake_compute_indicators)
    monkeypatch.setattr(run_module, "resolve_library", fake_resolve_library)
    monkeypatch.setattr(run_module, "compile_portfolio", fake_compile_portfolio)
    monkeypatch.setattr(run_module, "run_simulation", fake_run_simulation)
    monkeypatch.setattr(run_module, "build_results", fake_build_results)

    df = make_ohlcv(n_bars=5, symbols=("AAA",), seed=12)
    strat = AdvancedStrategy(
        name="strict_avail_alias",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "use_library_data_block": True,
            "full_rt_compatibility": True,
            "use_available_bars": False,
            "rt_use_available_bars": False,
            "library": {"below_prior_high": "C < Highest(H, min(BarNum, 3))[1]"},
        },
    )

    assert captured["indicator_modes"] == [False, True]
    base_matrices = captured["base_matrices"]
    assert "highest_H_3" in base_matrices
    assert "highest_H_3_avail" in base_matrices
    assert float(base_matrices["highest_H_3"][0, 0]) == 3.0
    assert float(base_matrices["highest_H_3_avail"][0, 0]) == 7.0
    assert captured["resolve_kwargs"]["use_available_bars"] is False


def test_periodselected_injected_from_analysis_window_in_photon_run(monkeypatch):
    import photontest.engine.run as run_module

    captured: dict[str, object] = {}

    def fake_compile_portfolio(
        strategies,
        matrices,
        options,
        initial_capital,
        dates=None,
        symbols=None,
        warning_sink=None,
        strategy_clock_plans=None,
        strategy_symbol_clock_plans=None,
        execution_bar_starts=None,
        strategy_clock_windows=None,
        strategy_symbol_clock_windows=None,
        default_execution_symbol_mask=None,
        coarse_execution_bindings=None,
        generated_definitions=None,
    ):
        captured["matrices"] = matrices
        return SimpleNamespace()

    def fake_run_simulation(portfolio, selector_mode, options):
        return SimpleNamespace()

    def fake_build_results(
        state, portfolio, include_orders=False, include_allocator_debug=False, include_portfolio_records=True
    ):
        return [
            {
                "trades": [],
                "equity_curve": [1000.0] * 4,
                "order_history": [],
                "position_history": [0] * 4,
                "gross_exposure_frac": [0.0] * 4,
                "net_exposure_frac": [0.0] * 4,
                "long_exposure_frac": [0.0] * 4,
                "short_exposure_frac": [0.0] * 4,
                "final_equity": 1000.0,
                "initial_capital": 1000.0,
                "strategy_name": "period_window",
                "engine": "photon",
                "symbols": ["AAA", "BBB"],
                "name": "period_window",
                "portfolio_equity_curve": [1000.0] * 4,
                "portfolio": {"equity_curve": [1000.0] * 4, "engine": "photon"},
            }
        ]

    monkeypatch.setattr(run_module, "compile_portfolio", fake_compile_portfolio)
    monkeypatch.setattr(run_module, "run_simulation", fake_run_simulation)
    monkeypatch.setattr(run_module, "build_results", fake_build_results)

    df = make_ohlcv(n_bars=4, symbols=("AAA", "BBB"), seed=13, start="2024-01-02")
    strat = AdvancedStrategy(
        name="period_window",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "library": {"period_mask": "PeriodSelected"},
            "analysis_start": "2024-01-03",
            "analysis_end": "2024-01-04",
        },
    )

    matrices = captured["matrices"]
    expected = np.array([False, True, True, False], dtype=bool)
    np.testing.assert_array_equal(matrices["PeriodSelected"][:, 0], expected)
    np.testing.assert_array_equal(matrices["period_mask"][:, 0], expected)


def test_use_library_data_block_does_not_rewrite_bad_full_universe_rank_shape(
    monkeypatch,
):
    import photontest.engine.run as run_module

    captured: dict[str, object] = {}

    def fake_resolve_library(lib_exprs, base_matrices, **kwargs):
        captured["lib_exprs"] = dict(lib_exprs)
        return dict(base_matrices)

    def fake_compile_portfolio(
        strategies,
        matrices,
        options,
        initial_capital,
        dates=None,
        symbols=None,
        warning_sink=None,
        strategy_clock_plans=None,
        strategy_symbol_clock_plans=None,
        execution_bar_starts=None,
        strategy_clock_windows=None,
        strategy_symbol_clock_windows=None,
        default_execution_symbol_mask=None,
        coarse_execution_bindings=None,
        generated_definitions=None,
    ):
        return SimpleNamespace()

    def fake_run_simulation(portfolio, selector_mode, options):
        return SimpleNamespace()

    def fake_build_results(
        state, portfolio, include_orders=False, include_allocator_debug=False, include_portfolio_records=True
    ):
        return [
            {
                "trades": [],
                "equity_curve": [1000.0] * 8,
                "order_history": [],
                "position_history": [0] * 8,
                "gross_exposure_frac": [0.0] * 8,
                "net_exposure_frac": [0.0] * 8,
                "long_exposure_frac": [0.0] * 8,
                "short_exposure_frac": [0.0] * 8,
                "final_equity": 1000.0,
                "initial_capital": 1000.0,
                "strategy_name": "rank_shape",
                "engine": "photon",
                "symbols": ["AAA", "BBB"],
                "name": "rank_shape",
                "portfolio_equity_curve": [1000.0] * 8,
                "portfolio": {"equity_curve": [1000.0] * 8, "engine": "photon"},
            }
        ]

    monkeypatch.setattr(run_module, "resolve_library", fake_resolve_library)
    monkeypatch.setattr(run_module, "compile_portfolio", fake_compile_portfolio)
    monkeypatch.setattr(run_module, "run_simulation", fake_run_simulation)
    monkeypatch.setattr(run_module, "build_results", fake_build_results)

    df = make_ohlcv(n_bars=30, symbols=("AAA", "BBB"), seed=10)
    df["Extra"] = 10.0
    cache = run_module.coerce_to_cache(df)
    original_get_matrix = cache.get_matrix

    def fake_get_matrix(name: str):
        if name == "VolRank_full":
            return np.ones((2, 2), dtype=np.float32)
        return original_get_matrix(name)

    monkeypatch.setattr(cache, "get_matrix", fake_get_matrix)
    strat = AdvancedStrategy(
        name="rank_shape",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    run_backtest_photon(
        strat,
        cache,
        1000.0,
        {
            "engine": "photon",
            "use_library_data_block": True,
            "full_rt_compatibility": True,
            "library": {
                "VolRank": "#rank(MA(V*C, 25))",
            },
        },
    )

    lib_exprs = captured["lib_exprs"]
    assert lib_exprs is not None
    assert lib_exprs["VolRank"] == "#rank(MA(V*C, 25))"


def test_run_backtest_dedupes_build_warning_payloads(monkeypatch):
    import photontest.engine.run as run_module

    def fake_compile_portfolio(
        strategies,
        matrices,
        options,
        initial_capital,
        dates=None,
        symbols=None,
        warning_sink=None,
        strategy_clock_plans=None,
        strategy_symbol_clock_plans=None,
        execution_bar_starts=None,
        strategy_clock_windows=None,
        strategy_symbol_clock_windows=None,
        default_execution_symbol_mask=None,
        coarse_execution_bindings=None,
        generated_definitions=None,
    ):
        payload = {
            "stage": "compile",
            "handler": "max_setups",
            "strategy": "warn_me",
            "symbol": None,
            "bar": None,
            "expression": "bad(",
            "exception_type": "SyntaxError",
            "fallback_action": "ignore_invalid_max_setups_expression",
            "message": "unexpected EOF",
        }
        assert warning_sink is not None
        warning_sink(payload)
        warning_sink(dict(payload))
        return SimpleNamespace()

    def fake_run_simulation(portfolio, selector_mode, options):
        return SimpleNamespace(allocator_trace=None)

    def fake_build_results(
        state, portfolio, include_orders=False, include_allocator_debug=False, include_portfolio_records=True
    ):
        return [
            {
                "trades": [],
                "equity_curve": [1000.0] * 5,
                "order_history": [],
                "position_history": [0] * 5,
                "gross_exposure_frac": [0.0] * 5,
                "net_exposure_frac": [0.0] * 5,
                "long_exposure_frac": [0.0] * 5,
                "short_exposure_frac": [0.0] * 5,
                "final_equity": 1000.0,
                "initial_capital": 1000.0,
                "strategy_name": "warn_me",
                "engine": "photon",
                "symbols": ["AAA"],
                "name": "warn_me",
                "portfolio_equity_curve": [1000.0] * 5,
                "portfolio": {"equity_curve": [1000.0] * 5, "engine": "photon"},
            }
        ]

    monkeypatch.setattr(run_module, "compile_portfolio", fake_compile_portfolio)
    monkeypatch.setattr(run_module, "run_simulation", fake_run_simulation)
    monkeypatch.setattr(run_module, "build_results", fake_build_results)

    df = make_ohlcv(n_bars=5, symbols=("AAA",), seed=11)
    strat = AdvancedStrategy(
        name="warn_me",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert out["build_warnings"]
    assert len(out["build_warning_details"]) == 1
    detail = out["build_warning_details"][0]
    assert detail["stage"] == "compile"
    assert detail["handler"] == "max_setups"
    assert detail["strategy"] == "warn_me"
    assert detail["expression"] == "bad("
    assert detail["fallback_action"] == "ignore_invalid_max_setups_expression"


def test_run_backtest_warns_for_ta_large_universe(monkeypatch):
    import photontest.engine.run as run_module

    symbol_count = 2000
    rows = 3
    symbols = [f"SYM{i:04d}" for i in range(symbol_count)]
    shape = (rows, symbol_count)

    fake_cache = SimpleNamespace(
        O=np.ones(shape, dtype=np.float32),
        H=np.ones(shape, dtype=np.float32),
        L=np.ones(shape, dtype=np.float32),
        C=np.ones(shape, dtype=np.float32),
        V=np.ones(shape, dtype=np.float32),
        all_dates=np.arange(rows),
        symbols=symbols,
        extra_matrices=None,
    )

    monkeypatch.setattr(
        run_module, "coerce_to_cache", lambda *args, **kwargs: fake_cache
    )

    def fake_compute_indicators(
        cache,
        requests,
        use_available_bars=False,
        adx_use_available_bars=None,
        adx_realtest_seed=False,
        roc_use_available_bars=False,
    ):
        ta_names = list(requests.get("ta_names", []))
        assert ta_names
        return {
            ta_names[0]: np.ones(shape, dtype=np.float32),
            "ma_20": np.ones(shape, dtype=np.float32),
        }

    monkeypatch.setattr(run_module, "compute_indicators", fake_compute_indicators)
    monkeypatch.setattr(run_module, "resolve_library", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        run_module, "compile_portfolio", lambda *args, **kwargs: SimpleNamespace()
    )
    monkeypatch.setattr(
        run_module,
        "run_simulation",
        lambda *args, **kwargs: SimpleNamespace(allocator_trace=None),
    )
    monkeypatch.setattr(
        run_module,
        "build_results",
        lambda *args, **kwargs: [
            {
                "trades": [],
                "equity_curve": [1000.0] * rows,
                "order_history": [],
                "position_history": [0] * rows,
                "gross_exposure_frac": [0.0] * rows,
                "net_exposure_frac": [0.0] * rows,
                "long_exposure_frac": [0.0] * rows,
                "short_exposure_frac": [0.0] * rows,
                "final_equity": 1000.0,
                "initial_capital": 1000.0,
                "strategy_name": "ta_large",
                "engine": "photon",
                "symbols": symbols,
                "name": "ta_large",
                "portfolio_equity_curve": [1000.0] * rows,
                "portfolio": {"equity_curve": [1000.0] * rows, "engine": "photon"},
            }
        ],
    )

    strat = AdvancedStrategy(
        name="ta_large",
        side="long",
        entry_setup="ta.rsi(14) > 50",
        exit_rule="C < MA(C, 20)",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, None, 1000.0, {"engine": "photon"})

    assert out["build_warnings"]
    assert any(
        detail["handler"] == "ta_large_universe"
        for detail in out["build_warning_details"]
    )
    detail = next(
        detail
        for detail in out["build_warning_details"]
        if detail["handler"] == "ta_large_universe"
    )
    assert detail["stage"] == "performance"
    assert detail["fallback_action"] == "native_promotion_recommended"
    assert "2000 symbols" in detail["message"]


def test_run_backtest_records_runtime_warning_details_for_exit_price_fallbacks():
    df = make_ohlcv(n_bars=8, symbols=("AAA",), seed=13)
    strat = AdvancedStrategy(
        name="runtime_warn",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        exit_stop="pow(0 - C, 0.5)",  # NaN; C / 0 is 0 (divide_values)
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(
        strat,
        df,
        1000.0,
        {"engine": "photon", "start_idx": 0},
    )

    runtime_details = out["engine_warning_details"]
    assert runtime_details
    assert out["build_warning_details"] == runtime_details
    assert out["build_warnings"] == out["engine_warnings"]
    assert any(
        detail["stage"] == "runtime"
        and detail["handler"] == "exit_stop_level"
        and detail["strategy"] == "runtime_warn"
        and detail["symbol"] == "AAA"
        and detail["fallback_action"] == "skip_exit_order"
        for detail in runtime_details
    )


def test_run_backtest_strict_exceptions_raises_on_runtime_exit_price_fallback():
    df = make_ohlcv(n_bars=8, symbols=("AAA",), seed=14)
    strat = AdvancedStrategy(
        name="runtime_strict",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        exit_stop="pow(0 - C, 0.5)",  # NaN; C / 0 is 0 (divide_values)
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    with pytest.raises(RuntimeError, match="runtime/exit_stop_level"):
        run_backtest_photon(
            strat,
            df,
            1000.0,
            {"engine": "photon", "start_idx": 0, "strict_exceptions": True},
        )


def test_retired_basemaxexposure_matrix_does_not_override_canonical_signed_cap():
    df = make_ohlcv(n_bars=4, symbols=("AAA",), seed=15)
    cache = make_cache(df).with_extra(
        {
            "basemaxexposure": np.asarray(
                [[np.nan], [1.0], [1.0], [1.0]], dtype=np.float64
            )
        }
    )
    strat = AdvancedStrategy(
        name="cap_warn",
        side="long",
        entry_setup="O > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )

    out = run_backtest_photon(
        strat,
        cache,
        1000.0,
        {
            "engine": "photon",
            "start_idx": 0,
            "use_prev_bar_for_entries": False,
            "exposure_mode": "weight",
            "max_net_exposure": 1.0,
            "max_long_net_exposure": 1.0,
            "max_short_net_exposure": 1.0,
        },
    )

    assert "engine_warning_details" not in out
    assert out["trades"] == []


def test_retired_basemaxexposure_matrix_is_inert_under_strict_exceptions():
    df = make_ohlcv(n_bars=4, symbols=("AAA",), seed=16)
    cache = make_cache(df).with_extra(
        {
            "basemaxexposure": np.asarray(
                [[np.nan], [1.0], [1.0], [1.0]], dtype=np.float64
            )
        }
    )
    strat = AdvancedStrategy(
        name="cap_strict",
        side="long",
        entry_setup="O > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )

    out = run_backtest_photon(
        strat,
        cache,
        1000.0,
        {
            "engine": "photon",
            "start_idx": 0,
            "use_prev_bar_for_entries": False,
            "exposure_mode": "weight",
            "max_net_exposure": 1.0,
            "max_long_net_exposure": 1.0,
            "max_short_net_exposure": 1.0,
            "strict_exceptions": True,
        },
    )
    assert "engine_warning_details" not in out


def test_run_backtest_records_runtime_warning_details_for_invalid_exposure_option_values():
    df = make_ohlcv(n_bars=5, symbols=("AAA",), seed=17)
    strat = AdvancedStrategy(
        name="cap_option_warn",
        side="long",
        entry_setup="O > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )

    out = run_backtest_photon(
        strat,
        df,
        1000.0,
        {
            "engine": "photon",
            "start_idx": 0,
            "use_prev_bar_for_entries": False,
            "max_net_exposure": "bad",
        },
    )

    assert any(
        detail["stage"] == "runtime"
        and detail["handler"] == "exposure_option"
        and detail["expression"] == "max_net_exposure"
        and detail["fallback_action"] == "fallback_to_default_exposure_cap"
        for detail in out["engine_warning_details"]
    )


def test_run_backtest_strict_exceptions_raises_on_invalid_exposure_option_values():
    df = make_ohlcv(n_bars=5, symbols=("AAA",), seed=18)
    strat = AdvancedStrategy(
        name="cap_option_strict",
        side="long",
        entry_setup="O > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )

    with pytest.raises(RuntimeError, match="runtime/exposure_option"):
        run_backtest_photon(
            strat,
            df,
            1000.0,
            {
                "engine": "photon",
                "start_idx": 0,
                "use_prev_bar_for_entries": False,
                "max_net_exposure": "bad",
                "strict_exceptions": True,
            },
        )


@pytest.mark.parametrize("value", [3, 1.25, np.int64(7), np.float32(0.5), -0.0, 0.0,
                                  np.inf, -np.inf, np.nan])
def test_numeric_library_scalar_has_only_scalar_backing(monkeypatch, value):
    import photontest.engine.run as run_module

    captured = {}
    def capture(strategies, matrices, *args, **kwargs):
        captured.update(matrices)
        raise RuntimeError("captured scalar storage")
    monkeypatch.setattr(run_module, "compile_portfolio", capture)
    frame = make_ohlcv(n_bars=12, symbols=("AAA", "BBB"), seed=7)
    strategy = AdvancedStrategy(name="scalar", side="long", entry_setup="C > 0", exit_rule="0",
                                qty_type="shares", quantity=1)
    with pytest.raises(RuntimeError, match="captured scalar storage"):
        run_backtest_photon(strategy, frame, 1000., {"library": {"Scalar": value},
                                                   "use_library_data_block": True})
    plane = captured["Scalar"]
    assert plane.shape == (12, 2) and plane.dtype == np.float64
    assert plane.strides == (0, 0) and not plane.flags.writeable
    assert isinstance(plane.base, np.ndarray) and plane.base.nbytes == 8
    assert plane.tobytes() == np.full((12, 2), float(value), np.float64).tobytes()


def test_scalar_injection_preserves_existing_matrix_and_boolean_storage(monkeypatch):
    import photontest.engine.run as run_module

    captured = {}
    def capture(strategies, matrices, *args, **kwargs):
        captured.update(matrices)
        raise RuntimeError("captured scalar storage")
    monkeypatch.setattr(run_module, "compile_portfolio", capture)
    frame = make_ohlcv(n_bars=12, symbols=("AAA", "BBB"), seed=7)
    frame["Existing"] = np.arange(len(frame), dtype=np.float64)
    strategy = AdvancedStrategy(name="scalar", side="long", entry_setup="C > 0", exit_rule="0",
                                qty_type="shares", quantity=1)
    with pytest.raises(RuntimeError, match="captured scalar storage"):
        run_backtest_photon(strategy, frame, 1000., {
            "library": {"Existing": 99., "Truthy": True, "Falsy": False},
            "use_library_data_block": True,
        })
    expected = frame["Existing"].unstack("symbol").to_numpy().astype(captured["Existing"].dtype)
    assert captured["Existing"].tobytes() == expected.tobytes()
    for name, value in (("Truthy", True), ("Falsy", False)):
        plane = captured[name]
        assert plane.dtype == np.bool_ and plane.flags.c_contiguous
        assert plane.tobytes() == np.full((12, 2), value, np.bool_).tobytes()
