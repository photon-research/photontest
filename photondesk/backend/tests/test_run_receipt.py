from types import SimpleNamespace

from photondesk.services.run_receipt import build_run_receipt, receipt_hash


def test_receipt_is_stable_and_covers_reproducibility_identity():
    config = {
        "name": "Intraday",
        "source_text": "Strategy: Demo\nEntry: Close > Open",
        "strategies": [{"name": "Demo", "quantity": 0.2}],
        "data_source": "demo_intraday",
        "data_provenance": {
            "provider": "photontest-public-demo",
            "query": {"symbols": ["SPY"], "timeframe": "5m"},
            "content_sha256": "abc",
        },
        "session_policy": {"timezone": "America/New_York", "session": "rth"},
        "engine_options": {
            "engine": "photon",
            "commission_rate": 2.0,
            "commission_fixed": 0.5,
            "slippage_bps": 1.0,
            "cash_interest_rate_annual": 0.04,
            "annualization": 252,
        },
        "benchmark_source": "SPY",
    }
    spec = SimpleNamespace(
        start_date="2024-01-02",
        end_date="2024-01-31",
        initial_capital=100_000.0,
        engine_options=config["engine_options"],
        data_provenance=config["data_provenance"],
    )
    result = SimpleNamespace(
        portfolio_metrics={"Sharpe": 1.0},
        metric_states={"ProfitFactor": {"status": "positive_infinity"}},
        equity_dates=["2024-01-02"],
        equity_curves={"Combined": [100_100.0]},
        trades=[{
            "symbol": "SPY", "pnl": 100.0,
            "entry_date": "2024-01-03", "exit_date": "2024-01-04",
        }],
    )

    first = build_run_receipt("run1", config, spec, result, warnings=["partial"])
    second = build_run_receipt("run1", config, spec, result, warnings=["partial"])

    assert first == second
    assert first["schema_version"] == "photontest.run-receipt.v1"
    assert first["strategy"]["source_sha256"]
    assert first["data"]["content_sha256"] == "abc"
    assert first["timing"]["session"] == "rth"
    assert first["financial_model"]["fees"]["commission_rate"] == 2.0
    assert first["financial_model"]["fees"]["commission_fixed"] == 0.5
    assert first["financial_model"]["carrying_and_roll"]["cash_interest_rate_annual"] == 0.04
    assert first["benchmark_and_annualization"]["benchmark"] == "SPY"
    assert first["support_matrix"]["schema_version"].endswith("v1")
    assert first["result"]["identity_sha256"]
    assert first["result"]["metric_states"] == {
        "ProfitFactor": {"status": "positive_infinity"}
    }
    assert first["timing_trace"]["phase_value_counts"]["fill"] == 1
    assert first["timing_trace"]["phase_value_counts"]["realization"] == 1
    assert first["timing_trace"]["phase_value_counts"]["signal"] == 0
    assert first["timing_trace"]["status"] == "partial"
    assert receipt_hash(first) == first["receipt_sha256"]


def test_receipt_marks_trusted_local_python_without_sandbox_claim():
    config = {
        "name": "Python strategy",
        "strategy_type": "python",
        "python_source": "def build(): pass",
        "engine_options": {},
    }
    spec = SimpleNamespace(
        start_date="2024-01-01", end_date="2024-01-02",
        initial_capital=1_000.0, engine_options={}, data_provenance=None,
    )
    result = SimpleNamespace(
        portfolio_metrics={}, equity_dates=[], equity_curves={}, trades=[]
    )

    receipt = build_run_receipt("r", config, spec, result)

    assert receipt["strategy"]["execution_boundary"] == "trusted_local_code"
    assert receipt["strategy"]["sandboxed"] is False


def test_receipt_uses_executed_result_manifest_and_derives_preview():
    parent_manifest = {
        "manifest_id": "parent",
        "start_date": "2020-01-01",
        "end_date": "2020-01-31",
    }
    executed_manifest = {
        "manifest_id": "executed",
        "manifest_sha256": "executed-hash",
        "engine": "photon_v3",
        "start_date": "2021-01-01",
        "end_date": "2021-01-31",
        "timezone": "America/New_York",
        "session": "rth",
        "timeframe": "1d",
        "data_trust": {"pit_status": "verified"},
        "semantic_field_provenance": {"timeframe": "loader_fact"},
        "data_identity": {"provider": "fixture", "content_sha256": "data-hash"},
    }
    config = {
        "name": "Manifest test",
        "data_provenance": {"input_manifest": parent_manifest},
        "engine_options": {},
    }
    spec = SimpleNamespace(
        start_date="2020-01-01", end_date="2020-01-31",
        initial_capital=1000.0, engine_options={}, data_provenance=config["data_provenance"],
    )
    result = SimpleNamespace(
        portfolio_metrics={}, metric_states={}, equity_dates=[], equity_curves={}, trades=[],
        input_manifest=executed_manifest,
        run_identity={"declared_hash": "declared", "data_bound_hash": "bound"},
    )

    receipt = build_run_receipt("r", config, spec, result)

    assert receipt["data"]["input_manifest"] == executed_manifest
    assert receipt["data"]["run_identity"] == result.run_identity
    assert receipt["data"]["execution_preview"]["manifest_sha256"] == "executed-hash"
    assert receipt["timing"]["start_date"] == "2021-01-01"


def test_receipt_retains_result_temporal_contract_and_omits_absent_legacy_field():
    config = {"name": "Temporal", "engine_options": {}}
    spec = SimpleNamespace(
        start_date="2025-01-06",
        end_date="2025-01-07",
        initial_capital=1_000.0,
        engine_options={},
        data_provenance=None,
    )
    temporal_contract = {
        "schema_version": "photontest.temporal-result-contract.v1",
        "timeframe": "1h",
        "source_clock": {
            "source_timeframe": "1m",
            "test_timeframe": "1h",
            "bar_label": "end",
        },
        "test_clock": {"bar_size": "1h", "decision_rows": 2},
        "strategy_clocks": {"Hourly": {"bar_size": "1h", "decision_rows": 2}},
        "execution_sources": {
            "symbols": {
                "SYNTH": {"timeframe": "1m", "timing": "observed_interval"},
            },
        },
    }
    result = SimpleNamespace(
        portfolio_metrics={},
        metric_states={},
        equity_dates=[],
        equity_curves={},
        trades=[],
        temporal_contract=temporal_contract,
    )

    receipt = build_run_receipt("temporal", config, spec, result)

    assert receipt["temporal_contract"] == temporal_contract
    assert receipt_hash(receipt) == receipt["receipt_sha256"]

    legacy = build_run_receipt(
        "legacy",
        config,
        spec,
        SimpleNamespace(
            portfolio_metrics={},
            metric_states={},
            equity_dates=[],
            equity_curves={},
            trades=[],
        ),
    )
    assert "temporal_contract" not in legacy
