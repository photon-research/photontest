"""Select explicit dependent test shards from changed repository paths."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]


class UnknownCriticalPathError(ValueError):
    """A changed path could affect product behavior but has no reviewed mapping."""


def _test_files(*patterns: str) -> tuple[str, ...]:
    """The test files matching the patterns now, so a new test joins its shard without an edit here."""
    return tuple(sorted(path.relative_to(ROOT).as_posix() for pattern in patterns for path in ROOT.glob(pattern)))


PYTEST_BY_SHARD: dict[str, tuple[str, ...]] = {
    "financial": (
        "tests/test_account_models.py",
        "tests/test_account_ledger.py",
        "tests/test_accounting_identity.py",
        "tests/test_engine_realism_accounting_identity.py",
        "tests/test_result_contract.py",
        "tests/test_no_lookahead_property.py",
        "tests/test_determinism_golden.py",
    ),
    # Every live and scheduled test: no small subset covers the order path.
    "live": (
        *_test_files("tests/test_live_*.py", "tests/test_scheduled_*.py"),
        "tests/test_step_check_tool.py",  # rehearses every deploy; it imports the live code inside its functions
        "tests/test_moneypath_fail_closed.py",
        "tests/test_lint_no_silent_except.py",
    ),
    "dsl-compat": (
        "tests/test_pts_parser.py",
        "tests/test_rts_import.py",
        "tests/test_dsl_release_gate.py",
        "tests/test_realtest_gap_matrix.py",
        "tests/test_realtest_partial_family_decisions.py",
        "tests/test_realtest_compatibility_ledger.py",
        "tests/test_reconciliation_status_policy.py",
        "tests/test_reconciliation_manifest.py",
        "tests/test_support_registry_evidence_paths.py",
        "tests/test_realtest_production_subset_probes.py",
        "tests/test_engine_rt_daily_order_contract_photon.py",
    ),
    "futures": (
        "tests/test_futures_identity.py",
        "tests/test_futures_rolls_by_rule.py",
        "tests/test_futures_roll_cost_preparation.py",
        "tests/test_engine_futures_roll.py",
        "tests/test_engine_futures_margin_photon.py",
        "tests/test_futures_trade_contract_annotations.py",
    ),
    "python-strategy": (
        "tests/test_python_strategy_contract.py",
        "tests/test_python_strategy_discovery.py",
        "tests/test_python_worker_boundary.py",
    ),
    "intraday": (
        "tests/test_intraday_result_contract_photon.py",
        "tests/test_intraday_metrics.py",
        "tests/test_no_lookahead_property.py",
    ),
    # The loop's own grids on one seed (tests/depth.py); the deep lane runs every seed.
    "core": (
        "tests/test_core_materialization.py",
        "tests/test_step_inputs.py",
        "tests/test_target_step_inputs.py",
    ),
    # The optional Rust core (rust_core/, photontest/engine/rust/): its own tests; the default Python path is
    # guarded by the financial shard through engine/run.py and engine/results.py. The live replay and step-session
    # tests run Rust Orders through `core='rust_only'` and its refusals, so they ride with the core (11-25), as does
    # the pin of the feature-provider refusal (12-10).
    "rust-core": _test_files("tests/test_rust*.py") + (
        "tests/test_live_replay_core_1124.py",
        "tests/test_live_deferred_fills_1122.py",
        "tests/test_feature_provider_refusal_pin.py",
    ),
    "research": (
        "tests/test_research_portfolio_adapter.py",
        "tests/test_research_portfolio_adapter_app_services.py",
        "tests/test_product_capacity_benchmark.py",
    ),
    # The agent session and MCP server surface (photontest_agent/, photontest_mcp/).
    "agent-mcp": (
        "tests/test_agent_session.py",
        "tests/test_expression_reference.py",
        "tests/test_mcp_agent_answers.py",
        "tests/test_gui_data_catalog.py",
        "tests/test_mcp_http_auth.py",
        "tests/test_mcp_http_client_identity.py",
        "tests/test_mcp_metric_alias.py",
        "tests/test_mcp_overfit_gate.py",
        "tests/test_mcp_research_tools.py",
        "tests/test_mcp_research_wfo_cv.py",
        "tests/test_mcp_scripts.py",
        "tests/test_mcp_sensitivity.py",
        "tests/test_mcp_server.py",
        "tests/test_mcp_server_payload_caps.py",
        "tests/test_mcp_stdio_integration.py",
        "tests/test_mcp_stdio_structured.py",
        "tests/test_rts_variants.py",
    ),
    # Desk-backed sweeps and alone runs through the MCP tools; runs with the Desk backend on the path.
    "agent-mcp-desk": ("photondesk/backend/tests/test_script_sweeps.py",),
    "photondesk-backend": ("photondesk/backend/tests",),
    "docs-authority": (
        "tests/test_flexdata_beta_install_contract.py",  # reads docs/data/DATA_SOURCES.md and FLEXDATA_PLAYBOOK.md
        "tests/test_public_claims_honesty.py",
        "tests/test_public_product_claims.py",
        "tests/test_source_archive_guidance.py",
        "tests/test_first_run_docs.py",
    ),
    "packaging": (
        "tests/test_wheel_build_smoke.py",
        "tests/test_licensing_boundary.py",
        "tests/test_pyproject_metadata.py",
        "tests/test_extras_collapse.py",
        "tests/test_runtime_compatibility_contract.py",
        "tests/test_flexdata_beta_install_contract.py",
    ),
    "ci-routing": (
        "tests/test_changed_python_gate.py",
        "tests/test_select_test_gates.py",
        "tests/test_ci_gate_routing.py",
        "tests/test_ci_covers_photondesk.py",
        "tests/test_gitignore_hardening.py",
        "tests/test_terminal_command_gate.py",
        "tests/test_complete_suite_gate.py",
    ),
    "tooling": (
        "tests/test_changed_python_gate.py",
        "tests/test_terminal_command_gate.py",
        "tests/test_complete_suite_gate.py",
        "tests/test_product_capacity_benchmark.py",
    ),
}

_REALTEST_SHAPED_ENGINE_PATHS = {
    "photontest/engine/allocator.py",
    "photontest/engine/compiler.py",
    "photontest/engine/driver.py",
    "photontest/engine/driver_entry_semantics.py",
    "photontest/engine/driver_fill_math.py",
    "photontest/engine/driver_runtime.py",
    "photontest/engine/driver_selectors.py",
    "photontest/engine/exits.py",
    "photontest/engine/options.py",
    "photontest/engine/run.py",
}

_NATIVE_FIXTURE_TESTS = {
    "tests/fixtures/realtest_controls/p1_17/": "tests/test_review_p1_17_native_rules.py",
    "tests/fixtures/realtest_controls/own_bar_lookback/": "tests/test_own_bar_lookback.py",
    "tests/fixtures/extern_contract_hourly.csv": "tests/test_extern_audit_runtime_contract.py",
    "tests/fixtures/realtest_controls/tt_rules/": "tests/test_tt_rules_native.py",
    "tests/fixtures/realtest_controls/wave_d/": "tests/test_wave_d_costs.py",
    "tests/fixtures/realtest_controls/fillfraction/": "tests/test_review_fillfraction_denominator.py",
    "tests/fixtures/realtest_controls/w3_expr/": "tests/test_expr_evaluator_parity.py",
    "tests/fixtures/realtest_controls/gap_d/": "tests/test_group_equity_statistics.py",
    "tests/fixtures/realtest_controls/wave_v/": "tests/test_rts_wave_v.py",
    "tests/fixtures/realtest_controls/wave_v/exit_time_intraday/": "tests/test_rts_exit_time_intraday.py",
    "tests/fixtures/realtest_controls/wave_v/alloc_dynamic_trades/": "tests/test_rts_alloc_dynamic_trades.py",
    "tests/fixtures/realtest_controls/wave_v/close_exits/": "tests/test_rts_close_timed_exits.py",
    "tests/fixtures/realtest_controls/wave_v/stock_interest_pair/": "tests/test_rts_stock_interest.py",
    "tests/fixtures/realtest_controls/wave_v/cashlist/": "tests/test_rts_cashlist.py",
    "tests/fixtures/realtest_controls/wave_v/cashinout/": "tests/test_rts_cashinout.py",
    "tests/fixtures/realtest_controls/wave_v/mtm_false_": "tests/test_rts_mark_to_market_false.py",
    "tests/fixtures/rts_syntax_native/ws_cheap_file_bom": "tests/test_rts_cheap_compat.py",
    "tests/fixtures/realtest_controls/futures_econ/": "tests/test_realtest_futures_econ_controls.py",
    "tests/fixtures/realtest_controls/intraday_reports/": "tests/test_rts_intraday_reports.py",
    "tests/fixtures/realtest_costs_caps/native_costs/": "tests/test_realtest_costs_native_corpus.py",
    "tests/fixtures/rts_books/": "tests/test_rts_sleeve_files.py",
}

# Whole-engine checks: a real-book snapshot, RTS runs, warm-up pins and the compiled-kernel stamps. An indicator change
# that skipped them reached a release (2026-11-22, ROC), so every engine or indicator change runs them before landing.
_ENGINE_BEHAVIOR_PATHS = (
    "photontest/engine/",
    "photontest/expr_eval.py",
    "photontest/indicators_v2.py",
    "photontest/own_bars.py",
    "photontest/realtest_indicators.py",
    "photontest/tf_resolve.py",
    "rust_core/src/",
)
_ENGINE_BEHAVIOR_TESTS = (
    "tests/test_engine_expression_field_indicators.py",
    "tests/test_engine_run_photon.py",
    "tests/test_example_strategy_audit_gate.py",
    "tests/test_orders_mode.py",
    "tests/test_p7l_merit.py",
    "tests/test_public_indicator_golden_parity.py",
    "tests/test_public_indicator_warmup_policy.py",
    "tests/test_realtest_execution.py",
    "tests/test_review_p1_5_core.py",
    "tests/test_review_qty_step_rounding.py",
    "tests/test_tf_offset_vectorized_bitwise.py",
)

_FUTURES_ENGINE_PATHS = {
    "photontest/engine/driver.py",
    "photontest/engine/driver_accounting.py",
    "photontest/engine/driver_event_realism.py",
    "photontest/engine/driver_fill_math.py",
    "photontest/engine/results.py",
    "photontest/engine/run.py",
}


# Reviewed mappings for paths no prefix rule covers: (gates, dependent tests). The gates
# are the shards holding tests that import or read the path; the dependent tests import
# the module (or, for strategy_base, exercise the fields it defines) or read the fixture,
# and run in the "dependents" shard. photontest/__init__.py is imported by nearly every
# test; its own content is the version and re-exports, gated by the packaging and
# python-strategy shards (the full suite runs on push). A new path stays unknown until
# it is reviewed here.
DEPENDENTS_BY_PATH: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "examples/MANIFEST.yaml": ((), ("tests/test_examples_smoke.py",)),
    "examples/mean_reversion_strategies.py": (
        ("research",),
        ("tests/test_strategy_library_execution.py",),
    ),
    "photontest/advanced_strategy.py": (
        ("dsl-compat", "financial", "python-strategy"),
        ("tests/test_strategy_class.py", "tests/test_engine_protocol.py", "tests/test_lazy_public_api.py"),
    ),
    "photontest/strategy.py": (
        ("dsl-compat", "financial", "python-strategy"),
        ("tests/test_strategy_class.py",),
    ),
    "photontest/enhanced_strategy.py": (
        ("dsl-compat", "financial", "python-strategy"),
        ("tests/test_engine_protocol.py",),
    ),
    "photontest/__init__.py": (("packaging", "python-strategy"), ()),
    "photontest/ast_analysis.py": (
        (),
        (
            "tests/test_ast_analysis.py",
            "tests/test_phase2_features.py",
        ),
    ),
    "photontest/config_schema.py": (
        ("dsl-compat",),
        (
            "tests/test_adapter_portfolio_config.py",
            "tests/test_config_schema.py",
            "tests/test_day_tif_transport.py",
            "tests/test_decision_timeframe_config.py",
            "tests/test_include_lists_transport.py",
            "tests/test_loader.py",
            "tests/test_named_session_transport.py",
            "tests/test_pts_examples_e2e.py",
            "tests/test_pts_parser.py",
            "tests/test_realtest_import_formats_cB2.py",
            "tests/test_realtest_import_r3_cB2.py",
            "tests/test_realtest_import_windows.py",
            "tests/test_realtest_missing_execution_cF.py",
            "tests/test_realtest_mixed_csv_import.py",
            "tests/test_realtest_runtime_refusals_cD.py",
            "tests/test_realtest_source_models.py",
            "tests/test_rts_import.py",
            "tests/test_rts_import_settings_policy.py",
            "tests/test_rts_zero_quantity.py",
            "tests/test_strategy_clock.py",
            "tests/test_target_mode_config.py",
        ),
    ),
    "photontest/data.py": (
        ("python-strategy",),
        (
            "tests/test_adapter_engine_options_passthrough.py",
            "tests/test_crypto_data_loading.py",
            "tests/test_data.py",
            "tests/test_data_yfinance_synthetic_policy.py",
            "tests/test_flexdata_adapter.py",
            "tests/test_gui_adapter.py",
            "tests/test_injected_defaults_reach_the_manifest.py",
            "tests/test_live_offset_snapshot.py",
            "tests/test_live_ops_assets.py",
            "tests/test_managed_excursion_tracking.py",
            "tests/test_mixed_source_execution.py",
            "tests/test_offset_backtest_loader.py",
            "tests/test_python_strategy_contract.py",
            "tests/test_r10_run_preview.py",
            "tests/test_release_rehearsal.py",
            "tests/test_strategy_class.py",
            "tests/test_tf_resolve.py",
            "tests/test_yfinance_data.py",
        ),
    ),
    "photontest/data_value_files.py": (
        (),
        (
            "tests/test_data_value_files.py",
            "tests/test_indicator_kernel_rewrites.py",
            "tests/test_phase_review_fixes_gb2.py",
            *_test_files("tests/test_data_value_parquet.py"),
        ),
    ),
    "photontest/expr_analysis.py": (
        (),
        (
            "tests/test_bb_tr_calendar.py",
            "tests/test_counttrue_dayofweek.py",
            "tests/test_cross_stddev_indicators.py",
            "tests/test_engine_expression_field_indicators.py",
            "tests/test_percentrank_indicator.py",
            "tests/test_setup_column_blocks.py",
            "tests/test_shared_cache_slice2_high_value.py",
            "tests/test_sincetrue_indicators.py",
            "tests/test_sum_indicator.py",
            "tests/test_trueinrow_dateparts.py",
            "tests/test_v2_indicators.py",
        ),
    ),
    "photontest/expr_eval.py": (
        (),
        (
            "tests/test_account_settings_cG.py",
            "tests/test_clock_rows_runtime.py",
            "tests/test_counttrue_trueinrow_run.py",
            "tests/test_dsl_math_aliases_and_stubs.py",
            "tests/test_dsl_parity_constants.py",
            "tests/test_dsl_parity_extern.py",
            "tests/test_dsl_parity_functions.py",
            "tests/test_dsl_parity_vectorized.py",
            "tests/test_dsl_remaining_stat_functions.py",
            "tests/test_edge_case_fixes.py",
            "tests/test_engine_compiler_photon.py",
            "tests/test_expr_eval.py",
            "tests/test_expression_preparation.py",
            "tests/test_public_indicator_warmup_policy.py",
            "tests/test_realtest_catalogue_cC.py",
            "tests/test_realtest_data_inputs_cB2.py",
            "tests/test_realtest_nan_cF.py",
            "tests/test_realtest_runtime_statistics_cD.py",
            "tests/test_realtest_semantic_corrections.py",
            "tests/test_scheduled_expression_preparation.py",
            "tests/test_tf_expression_vectorized_parity.py",
        ),
    ),
    "photontest/expr_parser.py": (
        (),
        (
            "tests/test_account_settings_cG.py",
            "tests/test_ast_analysis.py",
            "tests/test_clock_rows_runtime.py",
            "tests/test_combined_clocks_native_regression.py",
            "tests/test_counttrue_trueinrow_run.py",
            "tests/test_cross_sectional_reducer_threads.py",
            "tests/test_dsl_math_aliases_and_stubs.py",
            "tests/test_dsl_parity_constants.py",
            "tests/test_dsl_parity_extern.py",
            "tests/test_dsl_parity_library_pipeline.py",
            "tests/test_dsl_parity_vectorized.py",
            "tests/test_edge_case_fixes.py",
            "tests/test_engine_compiler_photon.py",
            "tests/test_engine_exits_photon.py",
            "tests/test_engine_feature_phases.py",
            "tests/test_engine_ordersum_aggregate_reject_photon.py",
            "tests/test_engine_regression_fixes.py",
            "tests/test_expr_eval.py",
            "tests/test_expr_parser.py",
            "tests/test_expression_preparation.py",
            "tests/test_h3_exitnum_fillqty.py",
            "tests/test_h4_mae_mfe.py",
            "tests/test_indicator_registry.py",
            "tests/test_public_indicator_warmup_policy.py",
            "tests/test_realtest_catalogue_cC.py",
            "tests/test_realtest_data_inputs_cB2.py",
            "tests/test_realtest_import_r2_cB2.py",
            "tests/test_realtest_nan_cF.py",
            "tests/test_realtest_native_followups_cD.py",
            "tests/test_realtest_runtime_statistics_cD.py",
            "tests/test_realtest_semantic_corrections.py",
            "tests/test_runtime_review_defmerge.py",
            "tests/test_runtime_static_float32_parity.py",
            "tests/test_scheduled_expression_preparation.py",
            "tests/test_scheduled_market_execution.py",
            "tests/test_session_function_preparation.py",
            "tests/test_setup_tf_expressions.py",
            "tests/test_strategy_clock.py",
            "tests/test_strategy_clock_indicator_parity.py",
            "tests/test_tf_expression_vectorized_parity.py",
            "tests/test_tf_integration.py",
            "tests/test_tf_resolve.py",
        ),
    ),
    "photontest/fast_compile.py": (
        ("live",),
        (
            "tests/test_engine_protocol.py",
            "tests/test_package_export_surface.py",
        ),
    ),
    "photontest/financial_realism_support.py": (
        (),
        (
            "tests/test_financial_realism_support_matrix.py",
        ),
    ),
    "photontest/long_history.py": (
        (),
        (
            "tests/test_four_words.py",
            "tests/test_long_history.py",
        ),
    ),
    "photontest/memory_advice.py": (
        (),
        (
            "tests/test_memory_advice.py",
        ),
    ),
    "photontest/normalize.py": (
        (),
        (
            "tests/test_account_settings_cG.py",
            "tests/test_defmerge_importer_regressions.py",
            "tests/test_normalize.py",
            "tests/test_realtest_catalogue_cC.py",
            "tests/test_realtest_data_inputs_cB2.py",
            "tests/test_realtest_holding_calendar_cD.py",
            "tests/test_realtest_import_r2_cB2.py",
            "tests/test_realtest_nan_cF.py",
            "tests/test_realtest_native_final_cD.py",
            "tests/test_realtest_native_followups_cD.py",
            "tests/test_realtest_runtime_refusals_cD.py",
            "tests/test_realtest_runtime_statistics_cD.py",
            "tests/test_realtest_semantic_corrections.py",
        ),
    ),
    "photontest/bar_context.py": (
        ("intraday",),
        (
            "tests/test_bar_context.py",
            "tests/test_bb_tr_calendar.py",
            "tests/test_calendar_causality.py",
            "tests/test_dsl_strategy_e2e.py",
            "tests/test_first_observed_clock.py",
            "tests/test_intraday_basic.py",
            "tests/test_intraday_dsl_e2e.py",
            "tests/test_intraday_endofday_daily.py",
            "tests/test_intraday_representative_photon_e2e.py",
            "tests/test_mtf_strategies_e2e.py",
            "tests/test_named_session_windows.py",
            "tests/test_orders_mode.py",
            "tests/test_pts_examples_e2e.py",
            "tests/test_review_p1_11a_sessions_mtf.py",
            "tests/test_scheduled_expression_preparation.py",
            "tests/test_session_calendar_features.py",
            "tests/test_session_window_cache.py",
            "tests/test_source_clock.py",
            "tests/test_stocks_in_play_m1_compatibility_basket.py",
            "tests/test_stocks_in_play_m2_compatibility_basket.py",
            "tests/test_stocks_in_play_m3_compatibility_basket.py",
            "tests/test_stocks_in_play_m4_compatibility_basket.py",
            "tests/test_stocks_in_play_m6_compatibility_basket.py",
            "tests/test_strategy_clock_functions.py",
            "tests/test_tf_integration.py",
            "tests/test_tf_resolve.py",
        ),
    ),
    "photontest/order_timing.py": (
        (),
        (
            "tests/test_day_tif_transport.py",
            "tests/test_missing_bar_daily_entries.py",
            "tests/test_missing_bar_entry_routing.py",
            "tests/test_scheduled_market_execution.py",
        ),
    ),
    "photontest/reconciliation_manifest.py": (
        ("dsl-compat",),
        (
            "tests/test_capital_sizing_recording.py",
            "tests/test_include_lists_transport.py",
            "tests/test_manifest_provenance_legacy_pairing.py",
            "tests/test_manifest_semantic_provenance.py",
            "tests/test_offset_engine_options.py",
            "tests/test_r9_data_trust.py",
            "tests/test_realtest_production_subset_probes.py",
            "tests/test_realtest_reconciliation_history.py",
            "tests/test_reconciliation_manifest.py",
            "tests/test_run_data_contract_manifest.py",
            "tests/test_supplied_source_identity.py",
        ),
    ),
    "photontest/result_helpers.py": (
        (),
        (
            "tests/test_realtest_owner_cF.py",
        ),
    ),
    "photontest/rt_audit.py": (
        ("dsl-compat",),
        (
            "tests/test_dsl_special_form_contract.py",
            "tests/test_named_session_transport.py",
            "tests/test_realtest_balance_interest_cG2.py",
            "tests/test_realtest_benchmark_cE.py",
            "tests/test_realtest_runtime_refusals_cD.py",
            "tests/test_realtest_strategy_element_registry.py",
            "tests/test_realtest_workflow_inventory.py",
            "tests/test_rt_audit_cli.py",
            "tests/test_rts_import.py",
            "tests/test_rts_import_settings_policy.py",
        ),
    ),
    "photontest/own_bars.py": (
        (),
        (
            "tests/test_own_bar_lookback.py",
            "tests/test_expr_eval.py",
            "tests/test_clock_rows_runtime.py",
            "tests/test_counttrue_trueinrow_run.py",
            "tests/test_rust_core_evalcheck.py",
        ),
    ),
    "photontest/indicators_v2.py": (
        ("packaging",),
        (
            "tests/test_bb_tr_calendar.py",
            "tests/test_btc_regime_recipe.py",
            "tests/test_counttrue_dayofweek.py",
            "tests/test_counttrue_trueinrow_run.py",
            "tests/test_cross_stddev_indicators.py",
            "tests/test_dsl_parity_library_pipeline.py",
            "tests/test_dsl_parity_vectorized.py",
            "tests/test_edge_case_fixes.py",
            "tests/test_engine_aesd_photon.py",
            "tests/test_engine_chaikinvol_block_photon.py",
            "tests/test_engine_filtered_bollinger_block_photon.py",
            "tests/test_engine_kurtosis_photon.py",
            "tests/test_engine_rma_block_photon.py",
            "tests/test_engine_rrsi_block_photon.py",
            "tests/test_engine_rsquared_photon.py",
            "tests/test_engine_skewness_photon.py",
            "tests/test_engine_stderr_photon.py",
            "tests/test_engine_sumsq_photon.py",
            "tests/test_engine_volatility_channel_block_photon.py",
            "tests/test_indicator_kernel_rewrites.py",
            "tests/test_indicator_library.py",
            "tests/test_macd_linreg.py",
            "tests/test_pdi_mdi_obv.py",
            "tests/test_percentrank_indicator.py",
            "tests/test_perf_mean_abs_dev.py",
            "tests/test_realtest_indicator_semantics.py",
            "tests/test_rolling_extrema_kernel_parity.py",
            "tests/test_rt_use_available_bars.py",
            "tests/test_setup_column_blocks.py",
            "tests/test_shared_cache.py",
            "tests/test_shared_cache_slice2_high_value.py",
            "tests/test_sincetrue_indicators.py",
            "tests/test_stoc_wma_dema_tema.py",
            "tests/test_strategy_clock_indicator_parity.py",
            "tests/test_sum_indicator.py",
            "tests/test_tf_expression_vectorized_parity.py",
            "tests/test_tf_resolve.py",
            "tests/test_trueinrow_dateparts.py",
            "tests/test_v2_indicators.py",
            "tests/test_vwma_slope.py",
            "tests/test_wheel_build_smoke.py",
            "tests/test_wilder_kernel_parity.py",
        ),
    ),
    "photontest/strategy_base.py": (
        ("dsl-compat", "financial", "python-strategy"),
        (
            "tests/test_allocation_basis.py",
            "tests/test_combined_clocks_native_regression.py",
            "tests/test_day_tif_transport.py",
            "tests/test_engine_working_orders_photon.py",
            "tests/test_intraday_mtf_examples.py",
            "tests/test_mixed_timeframe_trackers.py",
            "tests/test_mtf_acceptance_boundaries.py",
            "tests/test_own_account_equity.py",
            "tests/test_owner18_fixes.py",
            "tests/test_python_strategy_contract.py",
            "tests/test_realtest_benchmark_cE.py",
            "tests/test_realtest_native_followups_cD.py",
            "tests/test_realtest_runtime_statistics_cD.py",
            "tests/test_rts_import.py",
            "tests/test_rts_import_reports_dropped_money_keys.py",
            "tests/test_scheduled_market_execution.py",
            "tests/test_target_planning.py",
        ),
    ),
    "photontest/ta_namespace.py": (
        (),
        (
            "tests/test_dsl_math_aliases_and_stubs.py",
            "tests/test_dsl_parity_library_pipeline.py",
            "tests/test_realtest_catalogue_cC.py",
            "tests/test_ta_semantic_drift.py",
        ),
    ),
    "photontest/target_planning.py": (
        ("financial", "python-strategy"),
        (
            "tests/test_python_strategy_contract.py",
            "tests/test_target_planning.py",
        ),
    ),
    "photontest/tf_resolve.py": (
        (),
        (
            "tests/test_account_settings_cG.py",
            "tests/test_combined_clocks_native_regression.py",
            "tests/test_indicator_kernel_rewrites.py",
            "tests/test_intraday_representative_photon_e2e.py",
            "tests/test_managed_timeframe_sources.py",
            "tests/test_session_function_preparation.py",
            "tests/test_setup_column_blocks.py",
            "tests/test_setup_tf_expressions.py",
            "tests/test_strategy_clock_indicator_parity.py",
            "tests/test_tf_expression_vectorized_parity.py",
            "tests/test_tf_integration.py",
            "tests/test_tf_resolve.py",
        ),
    ),
    "photontest/vars_substitute.py": (
        (),
        (
            "tests/test_review_p1_2_dsl.py",
            "tests/test_strategy_vars_every_field.py",
            "tests/test_tf_integration.py",
        ),
    ),
    "photontest_bootstrap/__init__.py": (
        ("packaging",),
        (
            "tests/test_release_rehearsal.py",
            "tests/test_research_optimizer_v3_parallel.py",
            "tests/test_setup_scheduler.py",
            "tests/test_wheel_build_smoke.py",
        ),
    ),
    "tests/fixtures/capital_sizing_golden_baseline.json": (
        (),
        (
            "tests/test_capital_sizing_core.py",
        ),
    ),
    "tests/fixtures/intraday_representative_baseline.json": (
        (),
        (
            "tests/test_intraday_representative_photon_e2e.py",
        ),
    ),
    "tests/fixtures/p5_golden.npz": (
        (),
        (
            "tests/test_p5_byte_identity.py",
        ),
    ),
    "tests/fixtures/realtest_balance_interest_native.json": (
        (),
        (
            "tests/test_phase_review_fixes_gb2.py",
            "tests/test_realtest_balance_interest_cG2.py",
        ),
    ),
    "tests/fixtures/realtest_benchmark_cE.json": (
        (),
        (
            "tests/test_realtest_benchmark_cE.py",
        ),
    ),
    "tests/fixtures/realtest_catalogue_cC.json": (
        (),
        (
            "tests/test_realtest_catalogue_cC.py",
        ),
    ),
    "tests/fixtures/realtest_data_inputs_cB2.json": (
        (),
        (
            "tests/test_core_data_inputs_cB2.py",
            "tests/test_realtest_data_inputs_cB2.py",
        ),
    ),
    "tests/fixtures/realtest_data_inputs_r3_cB2.json": (
        (),
        (
            "tests/test_realtest_import_r3_cB2.py",
        ),
    ),
    "tests/fixtures/realtest_dynamic_sizing_turns.json": (
        (),
        (
            "tests/test_target_mode_realtest_import.py",
        ),
    ),
    "tests/fixtures/realtest_ma_warmup_uab.json": (
        (),
        (
            "tests/test_account_settings_cG.py",
        ),
    ),
    "tests/fixtures/rts_compatibility/combined_dvf_bar_policies_steps.csv": (
        (),
        (
            "tests/test_combined_dvf_bar_policies.py",
        ),
    ),

}
# A carried loop value the core does not model shows up as a core-handoff snapshot difference; this small handoff test
# finds one before landing (test_step_inputs.py is nightly-only). 0.10.4 shipped one: daily_loss_limit's reference.
DEPENDENTS_BY_PATH["photontest/engine/driver.py"] = ((), ("tests/test_owner_fee_runtime_equity.py",))
# The guide runs its own blocks; a guide edit that breaks one showed up only nightly (12-18).
DEPENDENTS_BY_PATH["docs/guides/PORTFOLIO_BOOKS.md"] = ((), ("tests/test_portfolio_books_guide.py",))
DEPENDENTS_BY_PATH["tools/step_check.py"] = ((), ("tests/test_step_check_tool.py", "tests/test_live_deployment_check.py"))
DEPENDENTS_BY_PATH["photontest/step_rounding.py"] = (
    ("financial", "live"),
    ("tests/test_review_qty_step_rounding.py", "tests/test_static_percent_sizing.py",
     "tests/test_target_planning.py"),
)
# The grammar is part of the parser.
DEPENDENTS_BY_PATH["photontest/weights_backtest.py"] = (
    ("financial",),
    ("tests/test_weights_backtest.py", "tests/test_lazy_public_api.py"),
)
# Sleeve portfolios (photontest.sleeves): sizing and accounting of sleeve books.
DEPENDENTS_BY_PATH["photontest/sleeves.py"] = (
    ("financial",),
    ("tests/test_sleeves.py",),
)
# Offset portfolios: the fold, the set runner and the RTS Offsets runner.
DEPENDENTS_BY_PATH["photontest/offset_set.py"] = (
    ("financial",),
    ("tests/test_offset_set.py", "tests/test_offset_fold.py"),
)
DEPENDENTS_BY_PATH["photontest/rts_offsets.py"] = (
    ("financial",),
    ("tests/test_rts_offsets.py", "tests/test_rts_offsets_cli.py"),
)
DEPENDENTS_BY_PATH["photontest/research/next_session_orders.py"] = (
    ("research",),
    ("tests/test_r3_next_session_orders.py",),
)
DEPENDENTS_BY_PATH["photontest/research/cost_ladder.py"] = (
    ("research",),
    ("tests/test_research_cost_ladder.py", "tests/test_research_cli.py"),
)
DEPENDENTS_BY_PATH["photontest/expression_grammar.lark"] = DEPENDENTS_BY_PATH["photontest/expr_parser.py"]
DEPENDENTS_BY_PATH["photontest/expr_ast.py"] = DEPENDENTS_BY_PATH["photontest/expr_parser.py"]
# Explicit changed-example dependents for P2-2's portfolio-result metric callsites.
DEPENDENTS_BY_PATH["examples/strategy_library/_common.py"] = (
    ("research",),
    ("tests/test_strategy_library_execution.py", "tests/test_portfolio_report_metric_consistency.py"),
)
DEPENDENTS_BY_PATH["examples/strategy_library/showcase/complete_demo_portfolio.py"] = (
    ("research",),
    ("tests/test_examples_smoke.py", "tests/test_strategy_library.py"),
)
DEPENDENTS_BY_PATH["photontest/charts/equity_curves.py"] = (
    (),
    (
        "tests/test_charts_equity_curve.py",
        "tests/test_charts_portfolio_chart.py",
        "tests/test_charts_portfolio_equity_percent.py",
    ),
)
DEPENDENTS_BY_PATH["photontest/cli.py"] = (
    ("dsl-compat",),
    ("tests/test_rts_workflows_cli.py",),
)
# The B26/B27 no-new-keyword baseline (SHORTHAND_IMPL_PLAN S0) is read only by its guard.
for _baseline in ("hard_gate.json", "wide_corpus.json"):
    DEPENDENTS_BY_PATH[f"tests/fixtures/rts_shorthand/baseline/{_baseline}"] = (
        (), ("tests/test_rts_shorthand_identity.py",))
DEPENDENTS_BY_PATH["photontest/loader.py"] = (
    ("dsl-compat",),
    ("tests/test_loader.py", "tests/test_pts_parser.py", "tests/test_rts_import.py"),
)
# The CSV loader's disk cache runs inside every large single-file load: the loader's shard and the CSV import tests.
DEPENDENTS_BY_PATH["photontest/csv_cache.py"] = (
    ("dsl-compat",),
    ("tests/test_csv_cache.py", "tests/test_realtest_csv_import_options.py", "tests/test_realtest_csv_managed.py",
     "tests/test_doctor_cli.py"),
)
DEPENDENTS_BY_PATH["photontest/diagnostics.py"] = (
    (),
    ("tests/test_diagnostics_support_bundle.py",),
)
DEPENDENTS_BY_PATH["photontest/support_bundle.py"] = (
    (),
    ("tests/test_diagnostics_support_bundle.py",),
)
DEPENDENTS_BY_PATH["photontest/doctor.py"] = ((), ("tests/test_doctor_cli.py",))
DEPENDENTS_BY_PATH["photontest/corrections.py"] = ((), ("tests/test_corrections.py", "photondesk/backend/tests/test_old_results.py"))
DEPENDENTS_BY_PATH["photontest/exit_template.py"] = ((), ("tests/test_live_exit_template_library_1210.py", "tests/test_live_exit_template_fill_time_library_1210.py",
    "tests/test_live_check.py", "tests/test_live_script_days.py"))
DEPENDENTS_BY_PATH["photontest/live_check.py"] = ((), ("tests/test_live_check.py", "tests/test_live_script_portfolio.py",
                                                       "tests/test_live_script_runtime.py", "tests/test_live_census.py"))
DEPENDENTS_BY_PATH["photontest/cli_results.py"] = ((), ("tests/test_cli_results.py", "tests/test_rts_workflows_cli.py"))
# The share Worker (Cloudflare) has Node tests; test_share_service.py runs them and checks the client's page data.
for _share_file in ("share_service/worker.js", "share_service/schema.sql", "share_service/README.md",
                    "share_service/wrangler.toml.example", "share_service/test/worker.test.mjs",
                    "share_service/test/sample.mjs", "share_service/.gitignore"):
    DEPENDENTS_BY_PATH[_share_file] = ((), ("tests/test_share_service.py",))
# The `quick` lane's sample of the shards too slow to run after every edit; `changed` runs them whole before landing.
QUICK_BY_SHARD: dict[str, tuple[str, ...]] = {
    "live": (
        "tests/test_live_finite_order_contract.py",
        "tests/test_live_broker_submit_validation.py",
        "tests/test_live_ordered_startup.py",
        "tests/test_live_deployment_from_json.py",
        "tests/test_moneypath_fail_closed.py",
        "tests/test_lint_no_silent_except.py",
    ),
    "core": ("tests/test_core_materialization.py",),
    "rust-core": (
        "tests/test_rust_core_dispatch.py",
        "tests/test_rust_core_lower.py",
        "tests/test_rust_core_spec.py",
        "tests/test_rust_core_compare.py",
    ),
}

# The `changed` lane's part of the two slowest shards; the nightly `full` lane runs them whole (owner, 2026-11-26: a
# landing check targets 10 minutes). Measured 11-26 for an engine-file change at load 30, in worker-seconds: of 11,300,
# the grids test_core_parity (3,300, since deleted) and test_step_inputs (2,000) and the generated Rust-versus-Python
# books test_rust_core_e2c (1,550) and e2b (1,200) took 70%. A Rust source change still runs its shard whole.
_NIGHTLY_ONLY_TESTS = ("tests/test_step_inputs.py",
                       "tests/test_target_step_inputs.py", "tests/test_rust_core_e2b.py", "tests/test_rust_core_e2c.py")
LANDING_BY_SHARD: dict[str, tuple[str, ...]] = {
    shard: tuple(test for test in PYTEST_BY_SHARD[shard] if test not in _NIGHTLY_ONLY_TESTS)
    for shard in ("core", "rust-core")
}
_RUST_SOURCE_PATHS = ("rust_core/", "photontest/engine/rust/")

# Reached only through these modules, so they share their tests.
DEPENDENTS_BY_PATH["photontest/position_context.py"] = DEPENDENTS_BY_PATH["photontest/vars_substitute.py"]
DEPENDENTS_BY_PATH["photontest/_pandas_ta_compat.py"] = (
    ("dsl-compat",), DEPENDENTS_BY_PATH["photontest/ta_namespace.py"][1])
for _reference_file in ("photontest/reference_packs/demo.json", "photontest/reference_packs/demo_trend.rts",
                        "photontest/reference_packs/demo_trend_bars.csv"):
    DEPENDENTS_BY_PATH[_reference_file] = ((), ("tests/test_reference_pack.py", "tests/test_doctor_cli.py"))
DEPENDENTS_BY_PATH["photontest/reference.py"] = (
    (), ("tests/test_reference_pack.py", "tests/test_doctor_cli.py", "tests/test_reference_compare.py"))
DEPENDENTS_BY_PATH["photontest/reference_compare.py"] = ((), ("tests/test_reference_compare.py",))


# The scoreboard uses the same check path for all tracked RTS corpora.
for _scoreboard_dependency in (
    "photontest/rts_import.py", "photontest/rts_check.py", "photontest/rt_audit.py",
    "photontest/dsl_special_forms.py", "photontest/realtest_execution.py",
    "tools/rts_scoreboard.py", "tests/rts_scoreboard_known_gaps.txt",
):
    _gates, _tests = DEPENDENTS_BY_PATH.get(_scoreboard_dependency, ((), ()))
    DEPENDENTS_BY_PATH[_scoreboard_dependency] = (_gates, (*_tests, "tests/test_rts_scoreboard.py"))


# The B26/B27 no-new-keyword guard freezes import, check and CLI output (SHORTHAND_IMPL_PLAN S0/S1), and the
# additions registry is kept in step with its catalogues and docs by its drift tests.
for _identity_dependency in ("photontest/rts_import.py", "photontest/rts_check.py", "photontest/cli.py",
                             "photontest/rts_additions.py"):
    _gates, _tests = DEPENDENTS_BY_PATH.get(_identity_dependency, ((), ()))
    DEPENDENTS_BY_PATH[_identity_dependency] = (_gates, (*_tests, "tests/test_rts_shorthand_identity.py"))
for _registry_dependency in ("photontest/rts_additions.py", "photontest/rts_import.py", "photontest/rt_audit.py",
                             "photontest/realtest_strategy_elements.py", "photontest/realtest_compatibility_ledger.py",
                             "tools/generate_realtest_compatibility_ledger.py", "docs/RTS_LANGUAGE.md",
                             "docs/PHOTONTEST_AND_REALTEST.md"):
    _gates, _tests = DEPENDENTS_BY_PATH.get(_registry_dependency, ((), ()))
    DEPENDENTS_BY_PATH[_registry_dependency] = (_gates, (*_tests, "tests/test_rts_additions_registry.py"))


# Script columns (photontest/columns.py) and their look-ahead checks: the tests named for them. They run in both
# lanes, since a column's own tests may not import the module.
_COLUMN_TESTS = _test_files("tests/test_columns*.py", "tests/test_causal_check.py", "tests/test_rts_columns.py",
                            "tests/test_rust_columns.py", "tests/test_live_columns_refusal.py",
                            "tests/test_clocked_column_reads.py")
DEPENDENTS_BY_PATH["photontest/columns.py"] = (("financial", "rust-core"), _COLUMN_TESTS)
DEPENDENTS_BY_PATH["photontest/causal_check.py"] = (("financial",), _COLUMN_TESTS)
# The run's bars on the exchange clock: coarser finished bars (bars.tf) and the decision times of weights books.
DEPENDENTS_BY_PATH["photontest/bar_clock.py"] = (("financial",), (*_COLUMN_TESTS, *_test_files(
    "tests/test_decision_times.py", "tests/test_rts_decision_times.py")))
# Dated input series (photontest.series): read by the column adapter in backtests and live steps.
DEPENDENTS_BY_PATH["photontest/series.py"] = (("financial", "rust-core"), (
    *_COLUMN_TESTS, *_test_files("tests/test_series_inputs.py", "tests/test_live_series.py")))
for _column_dependency in ("photontest/rts_import.py", "photontest/rts_check.py"):
    _gates, _tests = DEPENDENTS_BY_PATH.get(_column_dependency, ((), ()))
    DEPENDENTS_BY_PATH[_column_dependency] = (
        _gates, (*_tests, *_test_files("tests/test_rts_columns.py", "tests/test_columns_guide.py",
                                       "tests/test_rts_learn.py")))

# Dependent tests by path prefix, for a whole folder (a DEPENDENTS_BY_PATH key is one exact path).
# The path keeps its own shards; the columns guide test checks the guide's blocks against the example files.
DEPENDENTS_BY_PREFIX: dict[str, tuple[str, ...]] = {
    "docs/guides/COLUMNS_AND_LEARN.md": _test_files("tests/test_columns_guide.py"),
    "examples/columns/": _test_files("tests/test_columns_guide.py", "tests/test_rts_check_indicator_sources.py"),
    # Learn (photontest/learn/, shards in _SHARDS_BY_MODULE): the tests named for it run in both lanes, as the column
    # tests do. The names are matched when the selector loads, so a learn test file that lands later needs no edit.
    "photontest/learn/": _test_files("tests/test_learn*.py", "tests/test_rts_learn.py", "tests/test_rust_learn.py",
                                     "tests/test_live_learn_refusal.py", "tests/test_clocked_column_reads.py"),
    # Weights trees (photontest/tree/) and their sleeve: the tests named for them, in both lanes.
    "photontest/tree/": _test_files("tests/test_weight*.py", "tests/test_live_weights_object.py",
                                    "tests/test_mcp_columns.py", "tests/test_rts_nodes.py",
                                    "tests/test_decision_times.py", "tests/test_rts_decision_times.py"),
    **dict.fromkeys(("docs/guides/WEIGHT_BOOK", "docs/reference/WEIGHT_BOOKS_REFERENCE.md"),
                    _test_files("tests/test_weight_books_guide.py")),
}
# tools/generate_llms_txt.py builds llms.txt and llms-full.txt from these docs; its test fails when they are stale.
for _llms_source in ("docs/reference/DSL_REFERENCE.md", "docs/reference/dsl/", "docs/RTS_LANGUAGE.md", "docs/agent/"):
    DEPENDENTS_BY_PREFIX[_llms_source] = _test_files("tests/test_generate_llms_txt.py")


_RETIRED_MODULES = {
    "photontest/aggregation_functions.py",
    "photontest/expression_evaluator.py",
    "photontest/expression_functions.py",
    "photontest/extern_parser.py",
    "photontest/offset_syntax.py",
    "photontest/owner_rts_trace_reconciliation.py",
    "photontest/realtest_helpers.py",  # deleted 2026-11-16 (legacy RealTest helper layer)
    # Deleted 2026-11-16 (legacy dead code, phase L3): no production callers.
    "photontest/ast_eval_bridge.py",
    "photontest/indicators.py",
    "photontest/risk_management.py",
}


_RUST_CORE_REFERENCE_PATHS = (
    "photontest/engine/",
    "photontest/expr",
    "photontest/expression_grammar.lark",
    "photontest/normalize.py",
    "photontest/rts",
    "photontest/realtest",
    "photontest/indicators",
    "photontest/order_timing.py",
    "photontest/account_models.py",
    "photontest/futures_identity.py",
    "photontest/futures_contracts.py",
    "photontest/data.py",
    "photontest/timeframe",
    "photontest/shared_cache.py",
    "photontest/user_frame.py",
)


# Product files no prefix rule covers: their shards, by exact path or package folder. The tests that import each one
# are found by _scanned_tests, so only the shard choice is reviewed here. A new path stays unknown until it is added.
_SHARDS_BY_MODULE: dict[str, tuple[str, ...]] = {
    "photontest/assets/": ("intraday",),
    "photontest/builtin_python_strategies.py": ("python-strategy",),
    "photontest/capital_sizing.py": ("financial", "rust-core"),
    "photontest/charts/": (),
    "photontest/data_identity.py": ("intraday", "research"),
    "photontest/quickstart/": ("research",),
    "photontest/shortcut.py": ("research",),  # PhotonDesk icon (Windows/macOS/Linux), from the installers
    "photontest/equity_session_model.py": ("intraday",),
    "photontest/examples/": ("research",),
    "photontest/expr_constants.py": ("dsl-compat",),
    "photontest/feature_providers.py": ("financial", "live", "rust-core"),
    "photontest/instrument_metadata.py": ("live",),
    "photontest/learn/": ("financial", "rust-core"),
    "photontest/tree/": ("financial", "rust-core"),
    "photontest/local_security.py": ("agent-mcp", "photondesk-backend"),
    "photontest/numeric_validation.py": ("live",),
    "photontest/offset_bars.py": ("financial", "intraday", "live"),
    "photontest/opening_session_features.py": ("intraday",),
    "photontest/orders/": ("live",),
    "photontest/premarket_features.py": ("intraday",),
    "photontest/rebalance_calendar.py": ("financial", "rust-core"),
    "photontest/reconciliation_status.py": ("dsl-compat",),
    "photontest/reduce.py": ("financial", "rust-core"),
    "photontest/release_attestation.py": (),
    "photontest/selectors/": ("financial", "intraday", "live"),
    "photontest/share.py": (),
    "photontest/share_cli.py": (),
    "photontest/share_rerun.py": (),
    "photontest/universe.py": ("intraday",),
    "photontest/utils/": ("dsl-compat", "intraday"),
}


def _module_key(path: str) -> str | None:
    if path in _SHARDS_BY_MODULE:
        return path
    return next((key for key in _SHARDS_BY_MODULE if key.endswith("/") and path.startswith(key)), None)


def _is_test_file(path: str) -> bool:
    parts = Path(path).parts
    return parts[0] == "tests" and parts[-1].startswith("test_") and path.endswith(".py") and "fixtures" not in parts


@lru_cache(maxsize=1)
def _test_sources() -> dict[str, str]:
    """The source of every Python file under tests/ except fixture data."""
    return {
        file.relative_to(ROOT).as_posix(): file.read_text(encoding="utf-8", errors="ignore")
        for file in (ROOT / "tests").rglob("*.py")
        if "fixtures" not in file.relative_to(ROOT).parts
    }


@lru_cache(maxsize=1)
def _test_importers() -> dict[str, frozenset[str]]:
    """For each file under tests/, the files there that import it or name its dotted module."""
    modules = {path[:-3].replace("/", "."): path for path in _test_sources() if not path.endswith("/__init__.py")}
    importers: dict[str, set[str]] = {}
    reference = re.compile(r"\b(tests(?:\.\w+)+)|\bfrom\s+(tests(?:\.\w+)*)\s+import\s+(\([^)]*\)|[^\n]*)")
    for path, source in _test_sources().items():
        for dotted, package, names in reference.findall(source):
            candidates = [dotted] if dotted else [f"{package}.{name}" for name in re.findall(r"\w+", names)]
            for candidate in candidates:
                while candidate and candidate not in modules:
                    candidate = candidate.rpartition(".")[0]
                if candidate and modules[candidate] != path:
                    importers.setdefault(modules[candidate], set()).add(path)
    return {path: frozenset(files) for path, files in importers.items()}


def _with_importers(paths: Iterable[str]) -> frozenset[str]:
    """The test files among these paths and everything that imports them, directly or through a helper."""
    importers = _test_importers()
    found = set(paths)
    pending = list(found)
    while pending:
        new = importers.get(pending.pop(), frozenset()) - found
        found |= new
        pending.extend(new)
    return frozenset(path for path in found if _is_test_file(path))


@lru_cache(maxsize=None)
def _tests_naming(pattern: str) -> frozenset[str]:
    compiled = re.compile(pattern)
    return _with_importers(path for path, source in _test_sources().items() if compiled.search(source))


def _scanned_tests(path: str) -> frozenset[str]:
    """Tests found from the source tree for a shared test file, a fixture, or a module in _SHARDS_BY_MODULE."""
    if path in DEPENDENTS_BY_PATH or path.startswith(tuple(_NATIVE_FIXTURE_TESTS)):
        return frozenset()
    if path.startswith("photontest/metrics/"):  # many surfaces report through these; 2026-11-21: 11 misses
        return _tests_naming(r"\bphotontest\.metrics\b|MetricsCalculator|calculate_stats|calculate_metrics|"
                             r"PortfolioReport|PortfolioMetrics|periods_per_year|monte_carlo|result_slic")
    key = _module_key(path)
    if key is not None:
        module = key.removesuffix("/").removesuffix(".py").replace("/", ".")
        package, _, name = module.rpartition(".")
        return _tests_naming(rf"\b{re.escape(module)}\b|\bfrom\s+{re.escape(package)}\s+import\s+"
                             rf"(?:\([^)]*|[^\n]*)\b{name}\b")
    if path.startswith("tests/fixtures/"):
        parts = path.removeprefix("tests/fixtures/").split("/")
        # "data" is too common a word to search for, so its files are found by their own folder or name.
        name = parts[1] if parts[0] == "data" and len(parts) > 1 else parts[0]
        return _tests_naming(rf"(?<![\w.-]){re.escape(name)}(?![\w-])")
    if not path.startswith("tests/"):
        return frozenset()
    if path in ("tests/conftest.py", "tests/__init__.py"):
        raise UnknownCriticalPathError(f"{path} is shared by every test")
    parts = path.split("/")
    if len(parts) > 2 and (parts[-1] in ("conftest.py", "__init__.py") or "fixtures" in parts):
        folder = "/".join(parts[:2]) + "/"
        return frozenset(file for file in _test_sources() if file.startswith(folder) and _is_test_file(file))
    return _with_importers((path,)) - {path} if path.endswith(".py") else frozenset()


def _classify(path: str) -> set[str]:
    normalized = path.replace("\\", "/")
    if normalized in {".gitignore", ".gitattributes"}:
        return {"ci-routing"}
    if normalized.startswith(tuple(_NATIVE_FIXTURE_TESTS)):
        return {"dsl-compat", "financial"}
    if normalized.startswith("tests/") and normalized not in DEPENDENTS_BY_PATH:
        tests = _scanned_tests(normalized)
        if not tests and not normalized.endswith(".py"):
            raise UnknownCriticalPathError(f"no test names this fixture: {normalized}")
        return ({"changed-tests"} if _is_test_file(normalized) else set()) | ({"dependents"} if tests else set())
    # skills/, .claude-plugin/ and .cursor-plugin/: the agent skill and the plugin marketplaces that offer it
    if normalized.startswith(("docs/", ".cursor/", ".claude/", "skills/", ".claude-plugin/", ".cursor-plugin/")) or normalized in {
            "AGENTS.md", "CHANGELOG.md", "CLAUDE.md", "CONTRIBUTING.md", "KNOWN_BUGS.md", "memory.md",
            "photondesk/README.md", "SETUP.md",
            "llms.txt", "llms-full.txt"}:
        return {"docs-authority"}
    if normalized.startswith(".github/"):
        return {"ci-routing"}
    if normalized.startswith(("tools/", "scripts/")):
        return {"tooling"}
    if normalized.startswith("photondesk/frontend/"):
        return {"photondesk-frontend"}
    if normalized.startswith("photondesk/backend/"):
        return {"photondesk-backend"}
    if normalized.startswith("photondesk/") and normalized.endswith(".md"):  # the Desk's own notes: no test reads them
        return set()
    if normalized.startswith("photontest_live/"):
        return {"live"}
    if normalized.startswith(("rust_core/", "photontest/engine/rust/")):
        return {"rust-core"}
    if normalized.startswith(("photontest_agent/", "photontest_mcp/")):
        return {"research", "agent-mcp", "agent-mcp-desk"}
    if normalized.startswith("photontest/research/"):
        return {"research"}
    if normalized.startswith("tests_playwright/"):  # retained for stale-branch diffs
        return {"photondesk-frontend"}
    if normalized in {"README.md", "install.sh", "install.ps1"}:  # the package's long description and its one-line installers
        return {"packaging", "docs-authority"}
    if normalized in {
        "pyproject.toml",
        "setup.py",
        "MANIFEST.in",
        "LICENSE",
        "photontest_live/pyproject.toml",
        "server.json",
        "glama.json",  # Glama MCP catalogue metadata (12-18)
    } or normalized.startswith(("requirements/", "constraints/")):  # install pins; 12-18: they asked for `full`
        return {"packaging"}
    if normalized in {
        "photontest/account_models.py",
        "photontest/futures_contracts.py",
        "photontest/futures_identity.py",
        "photontest/result_contract.py",
    } or normalized.startswith(
        (
            "photontest/engine/",
            "photontest/metrics/",
            "photontest/portfolio",
        )
    ):
        shards = {"financial"}
        if normalized == "photontest/account_models.py":
            shards.update(("dsl-compat", "live"))
        if normalized == "photontest/futures_contracts.py":
            shards.update(("futures", "live"))
        if normalized == "photontest/futures_identity.py":
            shards.update(("dsl-compat", "futures"))
        if normalized in _REALTEST_SHAPED_ENGINE_PATHS:
            shards.update(("dsl-compat", "core"))
        if normalized.startswith("photontest/engine/core/"):
            shards.add("core")
        if normalized == "photontest/engine/python_portfolio.py":
            shards.add("python-strategy")
        if normalized in _FUTURES_ENGINE_PATHS:
            shards.add("futures")
        return shards
    if normalized.startswith(
        (
            "photontest/dsl",
            "photontest/pts",
            "photontest/rts",
            "photontest/realtest",
            "photontest/indicators",
        )
    ):
        return {"dsl-compat"}
    if normalized.startswith(
        (
            "photontest/python_",
            "photontest/strategy_protocol.py",
        )
    ):
        return {"python-strategy", "financial"}
    if normalized.startswith(
        (
            "photontest/timeframe",
            "photontest/session",
            "photontest/intraday",
            "photontest/data_sources/",
            "photontest/shared_cache.py",
            "photontest/user_frame.py",
        )
    ):
        return {"intraday"}
    if normalized.startswith(
        (
            "photontest/app_services/",
            "photontest/optimization",
            "photontest/walk_forward",
            "photontest/cross_validation",
        )
    ):
        return {"research"}
    if normalized.startswith(("data/", "reconciliation_outputs/")):
        return {"dsl-compat"}
    if normalized.startswith(("examples/", "notebooks/")):
        return {"research"}
    if normalized.startswith("configs/"):  # deployment configs the live daemon loads
        return {"live"}
    if normalized.startswith("secrets/") and normalized.endswith(".env.example"):  # live daemons' env templates
        return {"live"}
    if normalized == "photontest/engine_advanced_fast.py":
        return {"python-strategy", "financial"}
    if normalized == "photontest/rt_compat.py":  # driver's exposure-cap lookups (*_rt alias names)
        return {"financial"}
    if normalized == "photontest/production_corpus.py":
        return {"financial"}
    if normalized == "photontest/data_validation.py":  # data checks for the cache and the engine
        return {"intraday", "financial"}
    if normalized in _RETIRED_MODULES:  # deleted modules: their removal touches the evaluator paths
        return {"dsl-compat", "financial"}
    if normalized in DEPENDENTS_BY_PATH:
        gates, tests = DEPENDENTS_BY_PATH[normalized]
        return set(gates) | ({"dependents"} if tests else set())
    module_key = _module_key(normalized)
    if module_key is not None:
        return set(_SHARDS_BY_MODULE[module_key]) | ({"dependents"} if _scanned_tests(normalized) else set())
    if normalized.startswith(("photontest/", "photondesk/", "photontest_live/")):
        raise UnknownCriticalPathError(f"unclassified critical path: {normalized}")
    raise UnknownCriticalPathError(f"unclassified repository path: {normalized}")


def select_test_gates(paths: Iterable[str], *, quick: bool = False) -> dict[str, object]:
    """The tests for these changes. ``quick`` (between edits) takes a small sample of the slow shards and leaves out
    the tests found by scanning; the plain selection is the check before landing, with LANDING_BY_SHARD's part of the
    slowest shards (the nightly `full` lane runs them whole)."""
    normalized_paths = sorted({path.replace("\\", "/") for path in paths if path})
    changed_tests = sorted(path for path in normalized_paths if _is_test_file(path))
    shards: set[str] = set()
    for path in normalized_paths:
        shards.update(_classify(path))
        # The optional Rust core is compared against the Python engine: a change to that reference must rerun the
        # Rust-core tests, or the Rust core silently falls back or diverges (2026-11-15: new inline indicator ops).
        if path.startswith(_RUST_CORE_REFERENCE_PATHS) and not path.startswith("photontest/engine/rust/"):
            shards.add("rust-core")

    dependent_tests = sorted(
        {
            test
            for path in normalized_paths
            for test in (
                DEPENDENTS_BY_PATH.get(path, ((), ()))[1]
                + tuple(test for prefix, test in _NATIVE_FIXTURE_TESTS.items() if path.startswith(prefix))
                + tuple(test for prefix, tests in DEPENDENTS_BY_PREFIX.items() if path.startswith(prefix)
                        for test in tests)
                + (() if quick else tuple(_scanned_tests(path)))
                + (_ENGINE_BEHAVIOR_TESTS if not quick and path.startswith(_ENGINE_BEHAVIOR_PATHS) else ())
            )
        }
    )
    rust_changed = any(path.startswith(_RUST_SOURCE_PATHS) for path in normalized_paths)
    pytest_by_shard = {
        shard: list(
            QUICK_BY_SHARD[shard] if quick and shard in QUICK_BY_SHARD
            else LANDING_BY_SHARD[shard] if not quick and shard in LANDING_BY_SHARD
            and not (shard == "rust-core" and rust_changed)
            else PYTEST_BY_SHARD.get(shard, ()))
        for shard in sorted(shards)
        if shard not in ("changed-tests", "dependents")
    }
    if changed_tests:
        pytest_by_shard["changed-tests"] = changed_tests
    if dependent_tests:
        pytest_by_shard["dependents"] = dependent_tests
    return {
        "schema": "photontest.changed-surface-test-gates.v1",
        "paths": normalized_paths,
        "shards": sorted(shards),
        "changed_tests": changed_tests,
        "pytest_by_shard": pytest_by_shard,
    }


def _changed_paths(repo_root: Path, base: str, head: str) -> list[str]:
    completed = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--diff-filter=ACMR",
            base,
            head,
            "--",
        ],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


# Per-file seconds from the last full local suite run (pytest --durations=0,
# summed per file; files under 2 s are omitted and count as DEFAULT_FILE_SECONDS).
DURATIONS_PATH = Path(__file__).with_name("test_file_durations.json")
DEFAULT_FILE_SECONDS = 2.0
SHARD_BUDGET_SECONDS = 240.0
MAX_SHARDS = 8
# Needs its own install step in CI, so it stays one job.
SEPARATE_SHARDS = ("photondesk-backend", "agent-mcp-desk")


def _balance(paths: list[str], durations: dict[str, float]) -> list[list[str]]:
    """Longest-first greedy packing of test files into duration-balanced shards."""
    weight = {path: float(durations.get(path, DEFAULT_FILE_SECONDS)) for path in paths}
    count = min(MAX_SHARDS, max(1, math.ceil(sum(weight.values()) / SHARD_BUDGET_SECONDS)))
    loads = [0.0] * count
    shards: list[list[str]] = [[] for _ in range(count)]
    for path in sorted(weight, key=lambda item: (-weight[item], item)):
        index = loads.index(min(loads))
        loads[index] += weight[path]
        shards[index].append(path)
    return [sorted(shard) for shard in shards if shard]


def _python_matrix(
    selection: dict[str, object], durations: dict[str, float] | None = None
) -> dict[str, list[dict[str, str]]]:
    pytest_by_shard = selection["pytest_by_shard"]
    assert isinstance(pytest_by_shard, dict)
    if durations is None:
        durations = json.loads(DURATIONS_PATH.read_text(encoding="utf-8"))
    include = [
        {"shard": shard, "pytest_paths": " ".join(pytest_by_shard[shard])}
        for shard in SEPARATE_SHARDS
        if pytest_by_shard.get(shard)
    ]
    pooled = sorted(
        {
            path
            for shard, paths in pytest_by_shard.items()
            if shard not in SEPARATE_SHARDS
            for path in paths
        }
    )
    for number, paths in enumerate(_balance(pooled, durations), start=1):
        include.append({"shard": f"python-{number}", "pytest_paths": " ".join(paths)})
    return {"include": include}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    selection = select_test_gates(_changed_paths(repo_root, args.base, args.head))
    selection["base"] = args.base
    selection["head"] = args.head
    matrix = _python_matrix(selection)
    selection["python_matrix"] = matrix
    args.output.write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.github_output is not None:
        with args.github_output.open("a", encoding="utf-8") as handle:
            handle.write(f"matrix={json.dumps(matrix, separators=(',', ':'))}\n")
            handle.write(
                f"shards={json.dumps(selection['shards'], separators=(',', ':'))}\n"
            )
            handle.write(
                f"has_python_shards={'true' if matrix['include'] else 'false'}\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
