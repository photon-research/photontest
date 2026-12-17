from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.engine.run import run_backtest
from photontest.selectors import (
    SelectorAliasError,
    SelectorCarryArtifactRow,
    bind_selector_aliases,
    build_selector_internal_matrix_name,
    build_selector_snapshot,
    build_strategy_selector_scope_id,
    normalize_selector_spec,
    strategy_selector_dependency_metadata,
)
from photontest.shared_cache import SharedDataCache


def _make_intraday_selector_frame(*, sessions: int = 25) -> pd.DataFrame:
    days = pd.bdate_range("2026-01-05", periods=sessions, freq="B")
    times = ["09:35", "09:40", "09:45", "09:50"]
    rows: list[dict[str, object]] = []
    symbols = ("ALPHA", "BETA")
    prev_close_by_symbol = {"ALPHA": 100.0, "BETA": 140.0}
    for day_idx, day in enumerate(days):
        for symbol_idx, symbol in enumerate(symbols):
            prev_close = prev_close_by_symbol[symbol]
            gap = 0.01 + (0.0006 * day_idx) + (0.0015 * symbol_idx)
            session_open = prev_close * (1.0 + gap)
            close = session_open
            for bar_idx, time_text in enumerate(times):
                ts = pd.Timestamp(f"{day.date()} {time_text}")
                intraday_gain = (bar_idx + 1) * (0.001 + (0.0001 * day_idx))
                close = session_open * (1.0 + intraday_gain + (0.0002 * symbol_idx))
                open_price = session_open if bar_idx == 0 else session_open * (1.0 + (bar_idx * 0.0005) + (0.0002 * symbol_idx))
                high = max(open_price, close) * 1.001
                low = min(open_price, close) * 0.999
                volume = 900_000 + (25_000 * day_idx) + (60_000 * bar_idx) + (40_000 * symbol_idx)
                is_in_universe = 1.0
                if symbol == "BETA" and day_idx == sessions - 1:
                    is_in_universe = 0.0
                rows.append(
                    {
                        "date": ts,
                        "symbol": symbol,
                        "O": open_price,
                        "H": high,
                        "L": low,
                        "C": close,
                        "V": volume,
                        "is_in_universe": is_in_universe,
                    }
                )
            prev_close_by_symbol[symbol] = close
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _selector_spec(*, strategy_name: str, strategy_index: int, **overrides: object):
    raw = {
        "freeze_time": "09:45",
        "universe": "is_in_universe",
        "score": "open_5m_return + overnight_gap_pct",
        "top_n": 1,
        "partial_input_policy": "exclude_symbol_with_artifact",
    }
    raw.update(overrides)
    return normalize_selector_spec(
        raw,
        scope_id=build_strategy_selector_scope_id(strategy_name, strategy_index),
        scope_kind="strategy",
        path=f"strategies[{strategy_index}].selector",
    )


def _strategy(name: str, selector_spec=None) -> pt.AdvancedStrategy:
    strategy = pt.AdvancedStrategy(
        name=name,
        side="long",
        entry_setup="SelectedToday",
        exit_rule="bars_held >= 1",
        setup_score="SelectionScore",
        setup_skip="~EligibleToday",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    if selector_spec is not None:
        strategy._selector_contract = selector_spec.to_dict()
    return strategy


def _cache_and_matrices(df: pd.DataFrame) -> tuple[SharedDataCache, dict[str, np.ndarray]]:
    cache = SharedDataCache.from_df(df)
    matrices = {
        "O": cache.O,
        "H": cache.H,
        "L": cache.L,
        "C": cache.C,
        "V": cache.V,
    }
    matrices.update(cache.extra_matrices or {})
    return cache, matrices


def test_selector_alias_matrices_are_hidden_until_freeze_row() -> None:
    cache, matrices = _cache_and_matrices(_make_intraday_selector_frame())
    spec = _selector_spec(strategy_name="orb", strategy_index=0)
    snapshot = build_selector_snapshot(
        spec,
        all_dates=cache.all_dates,
        symbols=cache.symbols,
        matrices=matrices,
        timeframe="5m",
    )
    _, bound_matrices, _ = bind_selector_aliases(
        [_strategy("OrbLong", selector_spec=spec)],
        matrices,
        {spec.scope_id: snapshot},
    )
    selected_name = build_selector_internal_matrix_name(spec.scope_id, "selected_today")
    selected_matrix = bound_matrices[selected_name]
    alpha_col = cache.symbol_to_col["ALPHA"]
    assert bool(selected_matrix[0, alpha_col]) is False
    assert bool(selected_matrix[1, alpha_col]) is False
    assert selected_matrix[2, alpha_col] == selected_matrix[3, alpha_col]


def test_selector_alias_binding_is_strategy_local_per_scope() -> None:
    cache, matrices = _cache_and_matrices(_make_intraday_selector_frame())
    long_spec = _selector_spec(strategy_name="long_bias", strategy_index=0, score="open_5m_return")
    short_spec = _selector_spec(strategy_name="short_bias", strategy_index=1, score="-open_5m_return")
    long_snapshot = build_selector_snapshot(
        long_spec,
        all_dates=cache.all_dates,
        symbols=cache.symbols,
        matrices=matrices,
        timeframe="5m",
    )
    short_snapshot = build_selector_snapshot(
        short_spec,
        all_dates=cache.all_dates,
        symbols=cache.symbols,
        matrices=matrices,
        timeframe="5m",
    )
    rewritten, bound_matrices, scope_map = bind_selector_aliases(
        [
            _strategy("LongBias", selector_spec=long_spec),
            _strategy("ShortBias", selector_spec=short_spec),
        ],
        matrices,
        {
            long_spec.scope_id: long_snapshot,
            short_spec.scope_id: short_snapshot,
        },
    )
    assert rewritten[0].entry_setup != rewritten[1].entry_setup
    assert scope_map[long_spec.scope_id]["SelectedToday"] != scope_map[short_spec.scope_id]["SelectedToday"]
    assert scope_map[long_spec.scope_id]["SelectionScore"] in bound_matrices
    assert scope_map[short_spec.scope_id]["SelectionScore"] in bound_matrices


def test_selector_internal_matrix_names_do_not_collapse_distinct_scope_ids() -> None:
    dashed = build_selector_internal_matrix_name("strategy::alpha-beta::0", "selected_today")
    underscored = build_selector_internal_matrix_name("strategy::alpha_beta::0", "selected_today")

    assert dashed != underscored


def test_selector_snapshot_summary_exposes_carry_artifacts_without_exposing_matrices() -> None:
    cache, matrices = _cache_and_matrices(_make_intraday_selector_frame())
    spec = _selector_spec(strategy_name="carry_summary", strategy_index=0)
    snapshot = build_selector_snapshot(
        spec,
        all_dates=cache.all_dates,
        symbols=cache.symbols,
        matrices=matrices,
        timeframe="5m",
    )
    snapshot.carry_artifacts = [
        SelectorCarryArtifactRow(
            source_session_date="2026-01-05",
            target_session_date="2026-01-06",
            symbol="ALPHA",
            selector_scope=spec.scope_id,
            source_selection_hash="abc123",
            source_freeze_timestamp="2026-01-05T09:45:00",
            selected_prev_session=True,
            eligible_prev_session=True,
            selection_rank_prev_session=1,
            selection_score_prev_session=1.25,
            carry_status="authoritative",
        )
    ]
    snapshot.carry_output_matrices = {
        "selected_prev_session": np.ones_like(cache.C, dtype=bool),
    }

    summary = snapshot.summary_dict()

    assert "carry_artifacts" in summary
    assert summary["carry_artifacts"][0]["carry_status"] == "authoritative"
    assert summary["carry_output_keys"] == ["selected_prev_session"]
    assert "carry_output_matrices" not in summary


def test_selector_alias_binding_supports_prev_session_aliases_when_carry_outputs_exist() -> None:
    cache, matrices = _cache_and_matrices(_make_intraday_selector_frame())
    spec = _selector_spec(strategy_name="carry_aliases", strategy_index=0)
    snapshot = build_selector_snapshot(
        spec,
        all_dates=cache.all_dates,
        symbols=cache.symbols,
        matrices=matrices,
        timeframe="5m",
    )
    snapshot.carry_output_matrices = {
        "eligible_prev_session": np.ones_like(cache.C, dtype=bool),
        "selection_score_prev_session": np.full_like(cache.C, 2.5, dtype=np.float64),
        "selection_rank_prev_session": np.full_like(cache.C, 1.0, dtype=np.float64),
        "selected_prev_session": np.ones_like(cache.C, dtype=bool),
    }
    strategy = pt.AdvancedStrategy(
        name="CarryAliases",
        side="long",
        entry_setup="SelectedPrevSession",
        exit_rule="bars_held >= 1",
        setup_score="SelectionScorePrevSession",
        setup_skip="~EligiblePrevSession",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    strategy._selector_contract = spec.to_dict()

    rewritten, bound_matrices, scope_map = bind_selector_aliases(
        [strategy],
        matrices,
        {spec.scope_id: snapshot},
    )

    selected_target = scope_map[spec.scope_id]["SelectedPrevSession"]
    score_target = scope_map[spec.scope_id]["SelectionScorePrevSession"]
    eligible_target = scope_map[spec.scope_id]["EligiblePrevSession"]
    assert rewritten[0].entry_setup == selected_target
    assert rewritten[0].setup_score == score_target
    assert rewritten[0].setup_skip == f"(~{eligible_target})"
    assert selected_target in bound_matrices
    assert score_target in bound_matrices
    assert bool(bound_matrices[selected_target][0, cache.symbol_to_col["ALPHA"]]) is True


def test_selector_alias_binding_requires_carry_outputs_only_when_requested() -> None:
    cache, matrices = _cache_and_matrices(_make_intraday_selector_frame())
    spec = _selector_spec(strategy_name="carry_missing", strategy_index=0)
    snapshot = build_selector_snapshot(
        spec,
        all_dates=cache.all_dates,
        symbols=cache.symbols,
        matrices=matrices,
        timeframe="5m",
    )
    snapshot = dataclasses.replace(
        snapshot,
        carry_output_matrices={},
        carry_artifacts=[],
    )
    strategy = pt.AdvancedStrategy(
        name="CarryMissing",
        side="long",
        entry_setup="SelectedPrevSession",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    strategy._selector_contract = spec.to_dict()

    with pytest.raises(SelectorAliasError, match="missing carry output matrix 'selected_prev_session'"):
        bind_selector_aliases(
            [strategy],
            matrices,
            {spec.scope_id: snapshot},
        )


def test_selector_dependency_metadata_accepts_compiled_selected_output_target() -> None:
    spec = _selector_spec(strategy_name="compiled_gate", strategy_index=0)
    compiled_selected_name = build_selector_internal_matrix_name(spec.scope_id, "selected_today")
    strategy = pt.AdvancedStrategy(
        name="CompiledSelectedGate",
        side="long",
        entry_setup=f"BarTime == 945 & {compiled_selected_name}",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    strategy._selector_contract = spec.to_dict()

    metadata = strategy_selector_dependency_metadata(
        strategy,
        selected_symbol_day_targets=[compiled_selected_name],
    )

    assert metadata["uses_selector_aliases"] is False
    assert metadata["selected_symbol_day_gated"] is True
    assert metadata["selected_symbol_day_gate_fields"] == ("entry_setup",)


def test_selector_alias_binding_rejects_existing_matrix_collision() -> None:
    cache, matrices = _cache_and_matrices(_make_intraday_selector_frame())
    spec = _selector_spec(strategy_name="collision", strategy_index=0)
    snapshot = build_selector_snapshot(
        spec,
        all_dates=cache.all_dates,
        symbols=cache.symbols,
        matrices=matrices,
        timeframe="5m",
    )
    colliding_matrices = dict(matrices)
    colliding_matrices["SelectedToday"] = np.zeros_like(cache.C, dtype=bool)
    with pytest.raises(SelectorAliasError, match="collides with selector alias name"):
        bind_selector_aliases(
            [_strategy("Collision", selector_spec=spec)],
            colliding_matrices,
            {spec.scope_id: snapshot},
        )


def test_selector_alias_binding_rejects_global_library_alias_usage() -> None:
    cache, matrices = _cache_and_matrices(_make_intraday_selector_frame())
    spec = _selector_spec(strategy_name="library_collision", strategy_index=0)
    snapshot = build_selector_snapshot(
        spec,
        all_dates=cache.all_dates,
        symbols=cache.symbols,
        matrices=matrices,
        timeframe="5m",
    )
    with pytest.raises(SelectorAliasError, match="strategy-local selector aliases"):
        bind_selector_aliases(
            [_strategy("LibraryAlias", selector_spec=spec)],
            matrices,
            {spec.scope_id: snapshot},
            library={"rank_filter": "SelectedToday"},
        )


def test_run_backtest_accepts_selector_aliases_in_normal_strategy_fields() -> None:
    df = _make_intraday_selector_frame()
    spec = _selector_spec(strategy_name="normal_fields", strategy_index=0)
    result = run_backtest(
        _strategy("NormalFields", selector_spec=spec),
        df,
        options={"timeframe": "5m"},
    )
    assert result["selector_scope_id"] == spec.scope_id
    assert result["trades"]


def test_run_backtest_supports_explicit_shared_selector_reuse() -> None:
    df = _make_intraday_selector_frame()
    shared_spec = normalize_selector_spec(
        {
            "freeze_time": "09:45",
            "universe": "is_in_universe",
            "score": "open_5m_return",
            "top_n": 1,
        },
        scope_id="shared::opening_drive",
        scope_kind="shared",
        path="selectors.opening_drive",
        selector_ref="opening_drive",
    )
    first = _strategy("OpenDriveA", selector_spec=shared_spec)
    second = _strategy("OpenDriveB", selector_spec=shared_spec)
    second.exit_rule = "bars_held >= 2"
    results = run_backtest([first, second], df, options={"timeframe": "5m"})
    assert results[0]["selector_scope_id"] == shared_spec.scope_id
    assert results[1]["selector_scope_id"] == shared_spec.scope_id
    assert results[0]["selector_snapshot"]["scope_id"] == shared_spec.scope_id
    assert results[1]["selector_snapshot"]["scope_id"] == shared_spec.scope_id


def test_run_backtest_rejects_selector_aliases_in_global_library() -> None:
    df = _make_intraday_selector_frame()
    spec = _selector_spec(strategy_name="library_guard", strategy_index=0)
    with pytest.raises(SelectorAliasError, match="strategy-local selector aliases"):
        run_backtest(
            _strategy("LibraryGuard", selector_spec=spec),
            df,
            options={
                "timeframe": "5m",
                "library": {"rank_filter": "SelectedToday"},
            },
        )


def test_run_backtest_keeps_selector_alias_scopes_isolated_per_strategy() -> None:
    df = _make_intraday_selector_frame()
    long_spec = _selector_spec(strategy_name="long_bias", strategy_index=0, score="open_5m_return")
    short_spec = _selector_spec(strategy_name="short_bias", strategy_index=1, score="-open_5m_return")
    results = run_backtest(
        [
            _strategy("LongBias", selector_spec=long_spec),
            _strategy("ShortBias", selector_spec=short_spec),
        ],
        df,
        options={"timeframe": "5m"},
    )
    assert results[0]["selector_scope_id"] != results[1]["selector_scope_id"]
    assert results[0]["trades"]
    assert results[1]["trades"]
    assert results[0]["trades"][0]["symbol"] != results[1]["trades"][0]["symbol"]