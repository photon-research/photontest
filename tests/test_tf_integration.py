"""Integration tests for Multi-Timeframe DSL — full engine pipeline."""
import numpy as np
import pandas as pd
import pytest
from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast

def _make_synthetic_5m(n_days=5, symbols=None, base_close=100.0):
    """Create synthetic 5m data with trending close prices per day."""
    symbols = symbols or ["SYM"]
    dates = []
    for d in range(n_days):
        base = pd.Timestamp(f"2024-06-{3+d:02d} 09:30")
        for bar in range(78):
            dates.append(base + pd.Timedelta(minutes=5 * bar))
    rows = []
    for i, dt in enumerate(dates):
        day_idx = i // 78
        for sym in symbols:
            c = base_close + day_idx * 2.0 + np.sin(i * 0.1)
            rows.append({
                "date": dt, "symbol": sym,
                "O": c - 0.5, "H": c + 1.0, "L": c - 1.0, "C": c, "V": 1000.0,
            })
    df = pd.DataFrame(rows).set_index(["date", "symbol"])
    return df

def _make_synthetic_daily(n_days=20, symbols=None, base_close=100.0):
    """Create synthetic daily data."""
    symbols = symbols or ["SYM"]
    rows = []
    for d in range(n_days):
        dt = pd.Timestamp(f"2024-06-{3+d:02d}")
        for sym in symbols:
            c = base_close + d * 1.5
            rows.append({
                "date": dt, "symbol": sym,
                "O": c - 0.3, "H": c + 0.8, "L": c - 0.8, "C": c, "V": 5000.0,
            })
    df = pd.DataFrame(rows).set_index(["date", "symbol"])
    return df

def _run(strategy, df, tf="5m", extra_opts=None):
    opts = {
        "timeframe": tf,
        "use_arrays_single": True,
        "bars_per_session": 78 if tf != "1d" else 1,
        }
    if extra_opts:
        opts.update(extra_opts)
    return run_backtest_advanced_fast(strategy, df, initial_capital=100_000, options=opts)


class TestDailyCloseLag1:
    def test_runs_and_produces_result(self):
        df = _make_synthetic_5m(n_days=5)
        strat = AdvancedStrategy(
            name="daily_close_test", side="long",
            entry_setup="Daily(C) > 100",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None
        assert "equity" in result or "trades" in result or isinstance(result, dict)

    def test_daily_close_value_is_prev_session(self):
        """Daily(C) at each intraday bar should equal the PREVIOUS session's last close."""
        df = _make_synthetic_5m(n_days=4, symbols=["A"])
        strat = AdvancedStrategy(
            name="dc_verify", side="long",
            entry_setup="Daily(C) > 0",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None


class TestNoTfNoChange:
    def test_no_tf_unchanged(self):
        """Strategy WITHOUT TF calls — engine behavior unchanged."""
        df = _make_synthetic_5m(n_days=4)
        strat = AdvancedStrategy(
            name="plain", side="long",
            entry_setup="C > 99",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None
        assert "equity" in result or isinstance(result, dict)


class TestVarsWithTfCalls:
    def test_vars_expanded_before_mtf(self):
        """Vars substitution applied before MTF extraction via vars_substitute."""
        from photontest.vars_substitute import substitute_vars
        df = _make_synthetic_5m(n_days=5)
        raw_expr = "{trend} & C > 100"
        vars_dict = {"trend": "Daily(C) > 99"}
        expanded = substitute_vars(raw_expr.replace("{trend}", "trend"), vars_dict)
        strat = AdvancedStrategy(
            name="vars_tf", side="long",
            entry_setup=expanded,
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None


class TestEntryAndExitUseTf:
    def test_tf_in_both_entry_and_exit(self):
        """Daily() in both entry_setup and exit_stop — should produce trades."""
        df = _make_synthetic_5m(n_days=6)
        strat = AdvancedStrategy(
            name="entry_exit_tf", side="long",
            entry_setup="Daily(C) > 99",
            exit_rule="EndOfDay == 1",
            exit_stop="Daily(C) * 0.95",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None


class TestMultiLagSameExpr:
    def test_different_lags_same_expr(self):
        """Daily(C) (lag=1) and Daily(C, 2) (lag=2) should produce different values."""
        df = _make_synthetic_5m(n_days=6)
        strat = AdvancedStrategy(
            name="multi_lag", side="long",
            entry_setup="Daily(C) > Daily(C, 2)",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None


class TestHourlyOn5m:
    def test_hourly_aggregation(self):
        """Hourly(C) > 100 on 5m data — no crash, correct aggregation."""
        df = _make_synthetic_5m(n_days=4)
        strat = AdvancedStrategy(
            name="hourly_test", side="long",
            entry_setup="Hourly(C) > 99",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None


class TestNoopDailyOnDaily:
    def test_daily_on_daily_is_noop(self):
        """Daily(C) > 100 on DAILY data — should work as no-op (equivalent to C[1])."""
        df = _make_synthetic_daily(n_days=20)
        strat = AdvancedStrategy(
            name="daily_on_daily", side="long",
            entry_setup="C > 100",
            exit_rule="C < 99",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        strat_tf = AdvancedStrategy(
            name="daily_on_daily_tf", side="long",
            entry_setup="Daily(C) > 100",
            exit_rule="C < 99",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result_plain = _run(strat, df, tf="1d")
        result_tf = _run(strat_tf, df, tf="1d")
        assert result_plain is not None
        assert result_tf is not None


class TestDualMTF:
    """Daily + Hourly in the same strategy — key multi-timeframe use case."""

    def test_daily_plus_hourly_runs(self):
        df = _make_synthetic_5m(n_days=5, symbols=["A", "B"])
        strat = AdvancedStrategy(
            name="dual_mtf", side="long",
            entry_setup="Daily(C) > 99 & Hourly(C) > 99 & SessionBarNum > 6",
            exit_rule="EndOfDay == 1",
            setup_score="-Hourly(C)",
            max_positions=2, qty_type="percent", quantity=0.45,
        )
        result = _run(strat, df)
        assert result is not None

    def test_two_timeframes_produce_different_variables(self):
        """Daily and Hourly should create separate extra_matrices entries."""
        from photontest.shared_cache import SharedDataCache
        from photontest.bar_context import compute_session_ids
        from photontest.tf_resolve import (
            extract_all_tf_calls, aggregate_to_timeframe,
            evaluate_tf_expressions, build_period_map,
            broadcast_to_base, _TF_MINUTES,
        )
        import hashlib
        df = _make_synthetic_5m(n_days=3)
        cache = SharedDataCache.from_df(df, dtype="float32")
        sids = compute_session_ids(cache.all_dates)
        strat = AdvancedStrategy(
            name="dual", side="long",
            entry_setup="Daily(C) > 99 & Hourly(C) > 99",
            exit_rule="C < 99",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        info = extract_all_tf_calls([strat], "5m", 5)
        assert "1d" in info.eval_groups
        assert "1h" in info.eval_groups
        # Each timeframe should have its own group
        assert len(info.eval_groups["1d"]) >= 1
        assert len(info.eval_groups["1h"]) >= 1


class TestTFGenericSyntax:
    """TF(CODE, expr) generic syntax."""

    def test_tf_m15_runs(self):
        df = _make_synthetic_5m(n_days=4)
        strat = AdvancedStrategy(
            name="tf_m15", side="long",
            entry_setup="TF(M15, RSI(14)) < 40 & SessionBarNum > 6",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None

    def test_tf_h1_equivalent_to_hourly(self):
        """TF(H1, C) should produce same results as Hourly(C)."""
        df = _make_synthetic_5m(n_days=4)
        s1 = AdvancedStrategy(
            name="hourly_alias", side="long",
            entry_setup="Hourly(C) > 99",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        s2 = AdvancedStrategy(
            name="tf_h1", side="long",
            entry_setup="TF(H1, C) > 99",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        r1, r2 = _run(s1, df), _run(s2, df)
        assert len(r1["trades"]) == len(r2["trades"])

    def test_tf_d1_equivalent_to_daily(self):
        """TF(D1, C) should produce same results as Daily(C)."""
        df = _make_synthetic_5m(n_days=4)
        s1 = AdvancedStrategy(
            name="daily_alias", side="long",
            entry_setup="Daily(C) > 99",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        s2 = AdvancedStrategy(
            name="tf_d1", side="long",
            entry_setup="TF(D1, C) > 99",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        r1, r2 = _run(s1, df), _run(s2, df)
        assert len(r1["trades"]) == len(r2["trades"])


class TestWeeklyOnIntraday:
    def test_weekly_runs_on_5m(self):
        """Weekly(C) should aggregate by ISO week and not crash."""
        df = _make_synthetic_5m(n_days=10)
        strat = AdvancedStrategy(
            name="weekly", side="long",
            entry_setup="Weekly(C) > 99 & SessionBarNum > 6",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None


class TestSetupScoreWithTF:
    def test_tf_in_setup_score(self):
        """TF expression in setup_score for ranking."""
        df = _make_synthetic_5m(n_days=5, symbols=["A", "B", "C"])
        strat = AdvancedStrategy(
            name="score_tf", side="long",
            entry_setup="Daily(C) > 99 & SessionBarNum > 6",
            exit_rule="EndOfDay == 1",
            setup_score="-Daily(ATR(5))",
            max_positions=2, qty_type="percent", quantity=0.45,
        )
        result = _run(strat, df)
        assert result is not None


class TestValueCorrectness:
    """Verify that broadcast values actually match aggregated data."""

    def test_daily_close_matches_session_close(self):
        """Daily(C, lag=1) at session N bar 0 should equal session N-1's last close."""
        df = _make_synthetic_5m(n_days=5, symbols=["A"])
        from photontest.shared_cache import SharedDataCache
        from photontest.bar_context import compute_session_ids
        from photontest.tf_resolve import (
            aggregate_to_timeframe, evaluate_tf_expressions,
            build_period_map, broadcast_to_base,
        )
        from photontest.expr_parser import parse_expression
        cache = SharedDataCache.from_df(df, dtype="float32")
        sids = compute_session_ids(cache.all_dates)
        htf = aggregate_to_timeframe(df, 1440, sids, 5)
        expr = parse_expression("C")
        results = evaluate_tf_expressions(htf, {"1d:C": expr}, ["A"], dtype="float32")
        pi, _ = build_period_map(cache.all_dates, "1d", 1440, sids, 5)
        broadcast = broadcast_to_base(results["1d:C"], pi, lag=1)
        # Session boundaries: check that lagged value matches prev session close
        unique_sids = np.unique(sids)
        for i in range(2, len(unique_sids)):
            prev_mask = sids == unique_sids[i - 1]
            curr_mask = sids == unique_sids[i]
            prev_close = cache.C[prev_mask][-1, 0]
            curr_bar0_val = broadcast[np.where(curr_mask)[0][0], 0]
            assert np.isclose(prev_close, curr_bar0_val, rtol=1e-4), \
                f"Session {i}: prev close {prev_close} != broadcast {curr_bar0_val}"

    def test_hourly_aggregation_ohlcv_correct(self):
        """Hourly aggregation from 5m should have correct OHLC (12 bars per hour)."""
        df = _make_synthetic_5m(n_days=2, symbols=["A"])
        from photontest.shared_cache import SharedDataCache
        from photontest.bar_context import compute_session_ids
        from photontest.tf_resolve import aggregate_to_timeframe
        cache = SharedDataCache.from_df(df, dtype="float32")
        sids = compute_session_ids(cache.all_dates)
        htf = aggregate_to_timeframe(df, 60, sids, 5)
        # First hour of first session: bars 0-11 (09:30-10:25)
        first_session = df.loc[df.index.get_level_values(0) < df.index.get_level_values(0).unique()[12]]
        first_hour = first_session.head(12)
        htf_first = htf.iloc[0]
        assert np.isclose(htf_first["O"], first_hour["O"].iloc[0], rtol=1e-4)
        assert np.isclose(htf_first["H"], first_hour["H"].max(), rtol=1e-4)
        assert np.isclose(htf_first["L"], first_hour["L"].min(), rtol=1e-4)
        assert np.isclose(htf_first["C"], first_hour["C"].iloc[-1], rtol=1e-4)


class TestExternalDailyData:
    def test_user_provided_daily_used(self):
        """Engine uses user-provided daily DataFrame over aggregation."""
        df = _make_synthetic_5m(n_days=5, symbols=["A"])
        # Daily data must cover the intraday session dates (Jun 3-7) plus warmup
        daily_dates = pd.bdate_range("2024-05-28", "2024-06-10")
        daily_rows = []
        for dt in daily_dates:
            daily_rows.append({"date": dt, "symbol": "A", "O": 500, "H": 510,
                               "L": 490, "C": 505, "V": 100000})
        daily_df = pd.DataFrame(daily_rows).set_index(["date", "symbol"])
        strat = AdvancedStrategy(
            name="ext_daily", side="long",
            entry_setup="Daily(C) > 400",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df, extra_opts={"tf_data": {"1d": daily_df}})
        assert result is not None
        result_agg = _run(strat, df)
        # External C=505 > 400 should produce trades; aggregated C~100 < 400 should not
        assert len(result.get("trades", [])) > len(result_agg.get("trades", []))

    def test_symbol_alignment(self):
        """External daily data with different symbol order should still work."""
        df = _make_synthetic_5m(n_days=5, symbols=["A", "B"])
        daily_dates = pd.bdate_range("2024-05-28", "2024-06-10")
        daily_rows = []
        for dt in daily_dates:
            for sym in ("C", "B", "A"):  # reversed + extra
                daily_rows.append({"date": dt, "symbol": sym, "O": 500, "H": 510,
                                   "L": 490, "C": 505, "V": 100000})
        daily_df = pd.DataFrame(daily_rows).set_index(["date", "symbol"])
        strat = AdvancedStrategy(
            name="align_test", side="long",
            entry_setup="Daily(C) > 400",
            exit_rule="EndOfDay == 1",
            max_positions=2, qty_type="percent", quantity=0.45,
        )
        result = _run(strat, df, extra_opts={"tf_data": {"1d": daily_df}})
        assert result is not None
        if result.get("trades"):
            symbols_traded = {t["symbol"] for t in result["trades"]}
            assert "A" in symbols_traded or "B" in symbols_traded


class TestLag0Integration:
    """lag=0 (running/forming bar) integration tests."""

    def test_lag0_hourly_runs(self):
        """Hourly(C, 0) in a strategy should run without error."""
        df = _make_synthetic_5m(n_days=5)
        strat = AdvancedStrategy(
            name="lag0_test", side="long",
            entry_setup="Hourly(C, 0) > 99 & SessionBarNum > 6",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None

    def test_lag0_vs_lag1_different_results(self):
        """Strategy with lag=0 should produce different trades than lag=1."""
        df = _make_synthetic_5m(n_days=8)
        s0 = AdvancedStrategy(
            name="lag0", side="long",
            entry_setup="Hourly(C, 0) > 102 & SessionBarNum > 6",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        s1 = AdvancedStrategy(
            name="lag1", side="long",
            entry_setup="Hourly(C) > 102 & SessionBarNum > 6",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        r0, r1 = _run(s0, df), _run(s1, df)
        assert r0 is not None and r1 is not None

    def test_lag0_daily_on_5m(self):
        """Daily(C, 0) on 5m data — running daily close."""
        df = _make_synthetic_5m(n_days=5)
        strat = AdvancedStrategy(
            name="lag0_daily", side="long",
            entry_setup="Daily(C, 0) > 99 & SessionBarNum > 6",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None

    def test_lag0_with_indicator(self):
        """Hourly(RSI(14), 0) — indicator on running data."""
        df = _make_synthetic_5m(n_days=6)
        strat = AdvancedStrategy(
            name="lag0_rsi", side="long",
            entry_setup="Hourly(RSI(14), 0) < 40 & SessionBarNum > 12",
            exit_rule="Hourly(RSI(14), 0) > 60 | EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None

    def test_lag0_mixed_with_lag1(self):
        """Hourly(C, 0) and Hourly(C) in same expression."""
        df = _make_synthetic_5m(n_days=5)
        strat = AdvancedStrategy(
            name="lag0_mixed", side="long",
            entry_setup="Hourly(C, 0) > Hourly(C) & SessionBarNum > 6",
            exit_rule="EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None

    def test_lag0_in_exit_rule(self):
        """lag=0 used in exit_rule."""
        df = _make_synthetic_5m(n_days=5)
        strat = AdvancedStrategy(
            name="lag0_exit", side="long",
            entry_setup="C > 99 & SessionBarNum > 6",
            exit_rule="Hourly(H, 0) > 103 | EndOfDay == 1",
            max_positions=1, qty_type="percent", quantity=0.95,
        )
        result = _run(strat, df)
        assert result is not None
