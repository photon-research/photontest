"""Tests for photontest.tf_resolve — multi-timeframe DSL resolution."""
import logging
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from photontest.expr_parser import parse_expression
from photontest.expr_ast import ast_to_string, Variable
from photontest.bar_context import compute_session_ids
from photontest.tf_resolve import (
    extract_tf_calls, validate_tf_calls, extract_all_tf_calls,
    aggregate_to_timeframe, build_period_map, evaluate_tf_expressions,
    evaluate_tf_lag0, broadcast_to_base, rewrite_expr_ast, resolve_tf_data,
    TFCall, TFCallGroup, TFCallsInfo, _EXPR_FIELDS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_5m_df(n_days=3, symbols=("A", "B")):
    """Create synthetic 5m equity data (78 bars/session, 09:30-15:55)."""
    rows = []
    for d in range(n_days):
        base = pd.Timestamp(f"2024-06-{3+d:02d} 09:30")
        for bar in range(78):
            dt = base + pd.Timedelta(minutes=5 * bar)
            for sym in symbols:
                val = 100.0 + d * 10 + bar * 0.1
                rows.append({"date": dt, "symbol": sym, "O": val, "H": val + 1,
                             "L": val - 1, "C": val + 0.5, "V": 1000.0})
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _session_ids_for_df(df):
    """Compute session_ids from a DataFrame's unique dates."""
    unique_dates = df.index.get_level_values("date").unique().sort_values()
    return compute_session_ids(unique_dates)


def _make_strategy(**kwargs):
    """Create a strategy-like object with expression fields."""
    defaults = {f: None for f in _EXPR_FIELDS}
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


# ---------------------------------------------------------------------------
# Extraction tests
# ---------------------------------------------------------------------------

class TestExtractTFCalls:
    def test_extract_daily_atr(self):
        ast = parse_expression("daily(atr(5))")
        calls = extract_tf_calls(ast)
        assert len(calls) == 1
        assert calls[0].timeframe == "1d"
        assert calls[0].lag == 1
        assert "atr(5)" in calls[0].canonical_key

    def test_extract_tf_code(self):
        ast = parse_expression("tf(m15, rsi(14))")
        calls = extract_tf_calls(ast)
        assert len(calls) == 1
        assert calls[0].timeframe == "15m"
        assert calls[0].lag == 1

    def test_extract_with_lag(self):
        ast = parse_expression("daily(atr(5), 2)")
        calls = extract_tf_calls(ast)
        assert len(calls) == 1
        assert calls[0].lag == 2

    def test_extract_in_compound(self):
        ast = parse_expression("daily(C > ma(C, 200)) & H > 100")
        calls = extract_tf_calls(ast)
        assert len(calls) == 1
        assert calls[0].timeframe == "1d"

    def test_nested_error(self):
        ast = parse_expression("daily(hourly(C))")
        calls = extract_tf_calls(ast)
        with pytest.raises(ValueError, match="Nested"):
            validate_tf_calls(calls, "5m", 5)

    def test_offset_on_tf_error(self):
        with pytest.raises(ValueError, match="lag parameter"):
            ast = parse_expression("daily(C)[2]")
            extract_tf_calls(ast)

    def test_offset_inside_tf_ok(self):
        ast = parse_expression("daily(atr(5)[1])")
        calls = extract_tf_calls(ast)
        assert len(calls) == 1

    def test_lower_tf_error(self):
        ast = parse_expression("tf(m1, C)")
        calls = extract_tf_calls(ast)
        with pytest.raises(ValueError, match="lower"):
            validate_tf_calls(calls, "5m", 5)

    def test_non_multiple_error(self):
        ast = parse_expression("tf(m15, C)")
        calls = extract_tf_calls(ast)
        with pytest.raises(ValueError, match="integer multiple"):
            validate_tf_calls(calls, "2m", 2)

    def test_position_var_error(self):
        ast = parse_expression("daily(high_since_entry)")
        calls = extract_tf_calls(ast)
        with pytest.raises(ValueError, match="high_since_entry"):
            validate_tf_calls(calls, "5m", 5)

    def test_variable_lag_error(self):
        with pytest.raises(ValueError, match="number"):
            ast = parse_expression("daily(C, x)")
            extract_tf_calls(ast)

    def test_same_tf_kept(self):
        """Same-TF calls are kept (aggregation=identity, lag still applies)."""
        ast = parse_expression("tf(m5, rsi(14))")
        calls = extract_tf_calls(ast)
        valid = validate_tf_calls(calls, "5m", 5)
        assert len(valid) == 1
        assert valid[0].timeframe == "5m"

    def test_dedup_eval(self):
        s = _make_strategy(
            entry_setup="daily(atr(5))",
            exit_rule="daily(atr(5), 2)",
        )
        info = extract_all_tf_calls([s], "5m", 5)
        assert "1d" in info.eval_groups
        groups = info.eval_groups["1d"]
        assert len(groups) == 1
        grp = list(groups.values())[0]
        assert grp.lags == {1, 2}

    def test_extract_all_multiple_strategies(self):
        s1 = _make_strategy(entry_setup="daily(atr(5))")
        s2 = _make_strategy(entry_setup="daily(atr(5), 2) & hourly(C)")
        info = extract_all_tf_calls([s1, s2], "5m", 5)
        assert "1d" in info.eval_groups
        assert "1h" in info.eval_groups
        daily_groups = info.eval_groups["1d"]
        assert len(daily_groups) == 1
        assert list(daily_groups.values())[0].lags == {1, 2}


# ---------------------------------------------------------------------------
# Aggregation tests
# ---------------------------------------------------------------------------

class TestAggregate:
    def test_aggregate_5m_to_1h(self):
        df = _make_5m_df(n_days=1, symbols=("A",))
        sids = _session_ids_for_df(df)
        result = aggregate_to_timeframe(df, 60, sids, 5)
        # 78 bars / 12 per hour = 6 full + 1 partial = 7 periods
        n_periods = len(result.index.get_level_values("date").unique())
        assert n_periods == 7
        # Verify OHLCV for first period (bars 0-11)
        first_period = result.iloc[0]
        src = df.iloc[:12]
        assert first_period["O"] == src["O"].iloc[0]
        assert first_period["H"] == src["H"].max()
        assert first_period["L"] == src["L"].min()
        assert first_period["C"] == src["C"].iloc[-1]
        assert first_period["V"] == src["V"].sum()

    def test_aggregate_session_boundary(self):
        df = _make_5m_df(n_days=2, symbols=("A",))
        sids = _session_ids_for_df(df)
        result = aggregate_to_timeframe(df, 60, sids, 5)
        dates = result.index.get_level_values("date")
        day1_end = pd.Timestamp("2024-06-03 16:00")
        day2_start = pd.Timestamp("2024-06-04 09:30")
        assert (dates <= day1_end).sum() == 7
        assert (dates >= day2_start).sum() == 7

    def test_aggregate_to_daily(self, caplog):
        df = _make_5m_df(n_days=2, symbols=("A",))
        sids = _session_ids_for_df(df)
        with caplog.at_level(logging.WARNING):
            result = aggregate_to_timeframe(df, 1440, sids, 5)
        assert "daily" in caplog.text.lower() or "auction" in caplog.text.lower()
        assert len(result.index.get_level_values("date").unique()) == 2

    def test_aggregate_output_valid_for_cache(self):
        from photontest.shared_cache import SharedDataCache
        df = _make_5m_df(n_days=2, symbols=("A", "B"))
        sids = _session_ids_for_df(df)
        result = aggregate_to_timeframe(df, 60, sids, 5)
        cache = SharedDataCache.from_df(result)
        assert cache.C.shape[1] == 2
        assert cache.C.shape[0] > 0


# ---------------------------------------------------------------------------
# Period map tests
# ---------------------------------------------------------------------------

class TestBuildPeriodMap:
    def test_period_map_daily(self):
        df = _make_5m_df(n_days=3, symbols=("A",))
        unique_dates = df.index.get_level_values("date").unique().sort_values()
        sids = compute_session_ids(unique_dates)
        pi, ps = build_period_map(unique_dates, "1d", 1440, sids, 5)
        assert pi[0] == 0
        assert pi[77] == 0      # last bar of day 1
        assert pi[78] == 1      # first bar of day 2
        assert pi[-1] == 2

    def test_period_map_15m(self):
        df = _make_5m_df(n_days=1, symbols=("A",))
        unique_dates = df.index.get_level_values("date").unique().sort_values()
        sids = compute_session_ids(unique_dates)
        pi, ps = build_period_map(unique_dates, "15m", 15, sids, 5)
        # 3 bars per 15m period
        assert pi[0] == pi[1] == pi[2] == 0
        assert pi[3] == 1

    def test_period_map_session_reset(self):
        df = _make_5m_df(n_days=2, symbols=("A",))
        unique_dates = df.index.get_level_values("date").unique().sort_values()
        sids = compute_session_ids(unique_dates)
        pi, ps = build_period_map(unique_dates, "1h", 60, sids, 5)
        # Day 1: 7 periods (0-6), Day 2: 7 periods (7-13)
        assert pi[77] != pi[78]
        assert pi[78] == 7

    def test_period_map_consistency(self):
        """Aggregate + period_map agree on indexing."""
        from photontest.shared_cache import SharedDataCache
        df = _make_5m_df(n_days=2, symbols=("A",))
        unique_dates = df.index.get_level_values("date").unique().sort_values()
        sids = compute_session_ids(unique_dates)
        agg = aggregate_to_timeframe(df, 60, sids, 5)
        pi, _ = build_period_map(unique_dates, "1h", 60, sids, 5)
        agg_cache = SharedDataCache.from_df(agg)
        assert pi.max() < agg_cache.C.shape[0]
        assert pi.min() >= 0


# ---------------------------------------------------------------------------
# Evaluate tests
# ---------------------------------------------------------------------------

class TestEvaluateTFExpressions:
    def test_evaluate_simple_close(self):
        from photontest.shared_cache import SharedDataCache
        df = _make_5m_df(n_days=3, symbols=("A", "B"))
        sids = _session_ids_for_df(df)
        daily = aggregate_to_timeframe(df, 1440, sids, 5)
        expr = parse_expression("C")
        results = evaluate_tf_expressions(daily, {"1d:C": expr}, ["A", "B"])
        assert "1d:C" in results
        cache = SharedDataCache.from_df(daily)
        np.testing.assert_array_almost_equal(results["1d:C"], cache.C, decimal=4)

    def test_evaluate_indicator(self):
        df = _make_5m_df(n_days=5, symbols=("A",))
        sids = _session_ids_for_df(df)
        daily = aggregate_to_timeframe(df, 1440, sids, 5)
        expr = parse_expression("ma(C, 2)")
        results = evaluate_tf_expressions(daily, {"1d:ma(C, 2)": expr}, ["A"])
        vals = results["1d:ma(C, 2)"]
        # MA(C,2) should have a valid value at bar index 1 (2nd day)
        assert np.isfinite(vals[1, 0])

    def test_evaluate_percentrank_of_derived_series(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        daily = pd.DataFrame(
            {
                "date": dates,
                "symbol": ["A"] * 5,
                "O": [10.0, 11.0, 10.0, 13.0, 11.0],
                "H": [10.0, 11.0, 10.0, 13.0, 11.0],
                "L": [10.0, 11.0, 10.0, 13.0, 11.0],
                "C": [10.0, 11.0, 10.0, 13.0, 11.0],
                "V": [1.0] * 5,
            }
        ).set_index(["date", "symbol"])
        expr = parse_expression("PercentRank((C[1] - C) / C[1], 3)")

        actual = evaluate_tf_expressions(
            daily, {"derived_rank": expr}, ["A"], dtype="float64", strict=True
        )["derived_rank"][:, 0]

        assert np.isnan(actual[:3]).all()
        np.testing.assert_allclose(actual[3:], [0.0, 100.0])


# ---------------------------------------------------------------------------
# Broadcast tests
# ---------------------------------------------------------------------------

class TestBroadcast:
    def test_broadcast_lag1(self):
        htf = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], dtype=np.float32)
        pi = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        out = broadcast_to_base(htf, pi, lag=1)
        assert np.isnan(out[0, 0])        # period 0 lagged → NaN
        assert np.isnan(out[1, 0])
        assert out[2, 0] == 10.0           # period 1 lagged → htf[0]
        assert out[3, 1] == 20.0
        assert out[4, 0] == 30.0           # period 2 lagged → htf[1]

    def test_broadcast_lag0(self):
        htf = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
        pi = np.array([0, 0, 1, 1], dtype=np.int32)
        out = broadcast_to_base(htf, pi, lag=0)
        assert out[0, 0] == 10.0
        assert out[2, 0] == 30.0

    def test_broadcast_lag_exceeds(self):
        htf = np.array([[10.0], [20.0], [30.0]], dtype=np.float32)
        pi = np.array([0, 1, 2], dtype=np.int32)
        out = broadcast_to_base(htf, pi, lag=10)
        assert np.all(np.isnan(out))


# ---------------------------------------------------------------------------
# Rewrite tests
# ---------------------------------------------------------------------------

class TestRewrite:
    def test_rewrite_daily(self):
        ast = parse_expression("daily(atr(5)) * 0.5")
        calls = extract_tf_calls(ast)
        var_map = {f"{calls[0].canonical_key}:{calls[0].lag}": "__tf_1d_abc"}
        rewritten = rewrite_expr_ast(ast, var_map)
        s = ast_to_string(rewritten)
        assert "__tf_1d_abc" in s
        assert "daily" not in s.lower()

    def test_rewrite_preserves_non_tf(self):
        ast = parse_expression("C > ma(C, 20)")
        rewritten = rewrite_expr_ast(ast, {})
        assert ast_to_string(rewritten) == ast_to_string(ast)

    def test_rewrite_multiple(self):
        ast = parse_expression("daily(C) & hourly(C)")
        calls = extract_tf_calls(ast)
        var_map = {}
        for c in calls:
            var_map[f"{c.canonical_key}:{c.lag}"] = f"__tf_{c.timeframe}_x"
        rewritten = rewrite_expr_ast(ast, var_map)
        s = ast_to_string(rewritten)
        assert "daily" not in s.lower()
        assert "hourly" not in s.lower()
        assert "__tf_1d_x" in s
        assert "__tf_1h_x" in s


# ---------------------------------------------------------------------------
# Resolve data tests
# ---------------------------------------------------------------------------

class TestResolveData:
    def test_user_provided_df(self):
        """User-provided daily DataFrame should be used directly."""
        df_5m = _make_5m_df(n_days=3)
        sids = _session_ids_for_df(df_5m)
        daily_rows = []
        for d in range(5):
            dt = pd.Timestamp(f"2024-06-{1+d:02d}")
            for sym in ("A", "B"):
                daily_rows.append({"date": dt, "symbol": sym, "O": 100+d,
                                   "H": 102+d, "L": 98+d, "C": 101+d, "V": 50000})
        daily_df = pd.DataFrame(daily_rows).set_index(["date", "symbol"])
        result, d2r = resolve_tf_data(
            "1d", ["A", "B"],
            pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-05"),
            {"1d": daily_df}, df_5m, sids, 5,
        )
        assert result is daily_df
        assert d2r is not None
        assert isinstance(d2r, dict)
        assert len(d2r) == 5

    def test_aggregate_fallback(self):
        """No config -> aggregate from base data, d2r is None."""
        df_5m = _make_5m_df(n_days=3)
        sids = _session_ids_for_df(df_5m)
        result, d2r = resolve_tf_data(
            "1d", ["A", "B"],
            pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-05"),
            {}, df_5m, sids, 5,
        )
        assert d2r is None
        assert len(result) > 0

    def test_intermediate_tf_always_aggregates(self):
        """For non-daily TFs (e.g. 1h), always aggregate even if no config."""
        df_5m = _make_5m_df(n_days=3)
        sids = _session_ids_for_df(df_5m)
        result, d2r = resolve_tf_data(
            "1h", ["A", "B"],
            pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-05"),
            {}, df_5m, sids, 5,
        )
        assert d2r is None
        assert len(result) > 0

    def test_user_df_for_hourly_no_d2r(self):
        """User-provided hourly DataFrame: used directly, but d2r is None (sub-daily)."""
        rows = []
        for d in range(3):
            base = pd.Timestamp(f"2024-06-{3+d:02d} 09:30")
            for h in range(7):
                dt = base + pd.Timedelta(hours=h)
                for sym in ("A", "B"):
                    rows.append({"date": dt, "symbol": sym, "O": 100, "H": 102,
                                 "L": 98, "C": 101, "V": 5000})
        hourly_df = pd.DataFrame(rows).set_index(["date", "symbol"])
        df_5m = _make_5m_df(n_days=3)
        sids = _session_ids_for_df(df_5m)
        result, d2r = resolve_tf_data(
            "1h", ["A", "B"],
            pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-05"),
            {"1h": hourly_df}, df_5m, sids, 5,
        )
        assert result is hourly_df
        assert d2r is None

    def test_flexdata_preserves_midnight_timestamp_as_exclusive_base_end(
        self, monkeypatch
    ):
        captured = {}
        rows = pd.DataFrame(
            {
                "date": [pd.Timestamp("2024-06-04"), pd.Timestamp("2024-06-05")],
                "symbol": ["A", "A"],
                "O": [1.0, 2.0], "H": [1.0, 2.0], "L": [1.0, 2.0],
                "C": [1.0, 2.0], "V": [1.0, 2.0],
            }
        ).set_index(["date", "symbol"])

        def fake_load_flexdata(*, end, **kwargs):
            captured["end"] = end
            dates = rows.index.get_level_values("date")
            return rows.loc[dates < end]

        monkeypatch.setattr("photontest.data.load_flexdata", fake_load_flexdata)
        base_end = pd.Timestamp("2024-06-05 00:00:00")

        result, date_to_row = resolve_tf_data(
            "1d", ["A"], pd.Timestamp("2024-06-03"), base_end,
            {"1d": "flexdata"}, None, np.array([], dtype=np.int64), 5,
        )

        assert isinstance(captured["end"], pd.Timestamp)
        assert captured["end"] == base_end
        assert result.index.get_level_values("date").tolist() == [
            pd.Timestamp("2024-06-04")
        ]
        assert date_to_row == {20240604: 0}


# ---------------------------------------------------------------------------
# Lag-0 (running aggregation) tests
# ---------------------------------------------------------------------------

class TestLag0:
    def _setup(self, n_days=2, symbols=("A",)):
        from photontest.shared_cache import SharedDataCache
        df = _make_5m_df(n_days=n_days, symbols=symbols)
        sids = _session_ids_for_df(df)
        cache = SharedDataCache.from_df(df, dtype="float32")
        htf = aggregate_to_timeframe(df, 60, sids, 5)
        pi, ps = build_period_map(cache.all_dates, "1h", 60, sids, 5)
        return df, cache, htf, pi, ps

    def test_lag0_close_varies_within_period(self):
        """Hourly(C, 0) running close should differ across bars in one period."""
        _, cache, htf, pi, ps = self._setup(n_days=2, symbols=("A",))
        expr = parse_expression("C")
        result = evaluate_tf_lag0(
            cache.O, cache.H, cache.L, cache.C, cache.V,
            htf, pi, ps, {"1h:C": expr}, ["A"], dtype="float32",
        )
        vals = result["1h:C"]
        # First hourly period has 12 bars (5m × 12 = 60m)
        first_period = vals[:12, 0]
        valid = first_period[np.isfinite(first_period)]
        assert len(valid) > 1, "Should have multiple valid values"
        assert not np.all(valid == valid[0]), \
            "lag=0 running close should vary within a period"

    def test_lag0_high_nondecreasing(self):
        """Hourly(H, 0) should be non-decreasing within each period."""
        _, cache, htf, pi, ps = self._setup(n_days=1, symbols=("A",))
        expr = parse_expression("H")
        result = evaluate_tf_lag0(
            cache.O, cache.H, cache.L, cache.C, cache.V,
            htf, pi, ps, {"1h:H": expr}, ["A"], dtype="float32",
        )
        vals = result["1h:H"]
        for p in np.unique(pi[pi >= 0]):
            mask = pi == p
            period_h = vals[mask, 0]
            valid = period_h[np.isfinite(period_h)]
            if len(valid) > 1:
                diffs = np.diff(valid)
                assert np.all(diffs >= -1e-6), \
                    f"Running H should be non-decreasing in period {p}: {diffs}"

    def test_lag0_vs_lag1_differ(self):
        """lag=0 and lag=1 should produce different values."""
        _, cache, htf, pi, ps = self._setup(n_days=3, symbols=("A",))
        expr = parse_expression("C")
        result0 = evaluate_tf_lag0(
            cache.O, cache.H, cache.L, cache.C, cache.V,
            htf, pi, ps, {"1h:C": expr}, ["A"], dtype="float32",
        )
        htf_results = evaluate_tf_expressions(htf, {"1h:C": expr}, ["A"], dtype="float32")
        result1 = broadcast_to_base(htf_results["1h:C"], pi, lag=1)
        finite = np.isfinite(result0["1h:C"]) & np.isfinite(result1)
        if finite.any():
            assert not np.allclose(result0["1h:C"][finite], result1[finite]), \
                "lag=0 and lag=1 should produce different values"

    def test_lag0_open_is_first_bar(self):
        """Running O should always equal the first bar's open in each period."""
        _, cache, htf, pi, ps = self._setup(n_days=1, symbols=("A",))
        expr = parse_expression("O")
        result = evaluate_tf_lag0(
            cache.O, cache.H, cache.L, cache.C, cache.V,
            htf, pi, ps, {"1h:O": expr}, ["A"], dtype="float32",
        )
        vals = result["1h:O"]
        for p in np.unique(pi[pi >= 0]):
            mask = pi == p
            period_o = vals[mask, 0]
            valid = period_o[np.isfinite(period_o)]
            if len(valid) > 1:
                # All should equal the first bar's open
                assert np.all(np.abs(valid - valid[0]) < 1e-5), \
                    f"Running O should be constant (first bar) in period {p}"

    def test_lag0_volume_nondecreasing(self):
        """Running V should be non-decreasing within each period."""
        _, cache, htf, pi, ps = self._setup(n_days=1, symbols=("A",))
        expr = parse_expression("V")
        result = evaluate_tf_lag0(
            cache.O, cache.H, cache.L, cache.C, cache.V,
            htf, pi, ps, {"1h:V": expr}, ["A"], dtype="float32",
        )
        vals = result["1h:V"]
        for p in np.unique(pi[pi >= 0]):
            mask = pi == p
            period_v = vals[mask, 0]
            valid = period_v[np.isfinite(period_v)]
            if len(valid) > 1:
                diffs = np.diff(valid)
                assert np.all(diffs >= -1e-6), \
                    f"Running V should be non-decreasing in period {p}"

    def test_lag0_multisymbol(self):
        """lag=0 should work with multiple symbols."""
        _, cache, htf, pi, ps = self._setup(n_days=2, symbols=("A", "B"))
        expr = parse_expression("C")
        result = evaluate_tf_lag0(
            cache.O, cache.H, cache.L, cache.C, cache.V,
            htf, pi, ps, {"1h:C": expr}, ["A", "B"], dtype="float32",
        )
        assert result["1h:C"].shape[1] == 2
        # Both columns should have finite values
        assert np.isfinite(result["1h:C"][:, 0]).any()
        assert np.isfinite(result["1h:C"][:, 1]).any()

    def test_lag0_plain_ohlcv_skips_indicator_rebuild(self, monkeypatch):
        """Pure OHLCV lag-0 expressions should stay on the fast path."""
        _, cache, htf, pi, ps = self._setup(n_days=2, symbols=("A",))
        expr = parse_expression("C")
        calls = {"count": 0}

        import photontest.engine.indicators as engine_indicators

        original = engine_indicators.compute_indicators

        def _counting_compute(*args, **kwargs):
            calls["count"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(engine_indicators, "compute_indicators", _counting_compute)

        result = evaluate_tf_lag0(
            cache.O, cache.H, cache.L, cache.C, cache.V,
            htf, pi, ps, {"1h:C": expr}, ["A"], dtype="float32",
        )

        assert np.isfinite(result["1h:C"]).any()
        assert calls["count"] == 0

    def test_lag0_indicator_expr_uses_indicator_rebuild(self, monkeypatch):
        """Indicator-based lag-0 expressions should use the slow rebuild path."""
        _, cache, htf, pi, ps = self._setup(n_days=2, symbols=("A",))
        expr = parse_expression("RSI(14)")
        calls = {"count": 0}

        import photontest.engine.indicators as engine_indicators

        original = engine_indicators.compute_indicators

        def _counting_compute(*args, **kwargs):
            calls["count"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(engine_indicators, "compute_indicators", _counting_compute)

        evaluate_tf_lag0(
            cache.O, cache.H, cache.L, cache.C, cache.V,
            htf, pi, ps, {"1h:rsi(14)": expr}, ["A"], dtype="float32",
        )

        assert calls["count"] > 0


class TestLag0MissingBars:
    """Daily(x, 0): the forming session is built from the symbol's bars that exist so far in it."""

    @staticmethod
    def _daily_lag0(df, keys, symbols=("A", "B"), validation_mode="strict"):
        from photontest.shared_cache import SharedDataCache
        sids = _session_ids_for_df(df)
        cache = SharedDataCache.from_df(df, dtype="float64", validation_mode=validation_mode)
        htf = aggregate_to_timeframe(df, 1440, sids, 5)
        pi, ps = build_period_map(cache.all_dates, "1d", 1440, sids, 5)
        out = evaluate_tf_lag0(cache.O, cache.H, cache.L, cache.C, cache.V, htf, pi, ps,
                               {key: parse_expression(key) for key in keys}, list(symbols), dtype="float64")
        return cache, out

    @staticmethod
    def _expected(df, cache, symbol):
        """Running O/H/L/C/V per base row from the symbol's own existing bars of the session (row ≤ r)."""
        own = df.xs(symbol, level="symbol")
        dates = pd.DatetimeIndex(cache.all_dates)
        rows = {name: np.full(len(dates), np.nan) for name in "OHLCV"}
        for r, date in enumerate(dates):
            seen = own[(own.index.normalize() == date.normalize()) & (own.index <= date)]
            if len(seen):
                rows["O"][r], rows["H"][r], rows["L"][r] = seen.O.iloc[0], seen.H.max(), seen.L.min()
                rows["C"][r], rows["V"][r] = seen.C.iloc[-1], seen.V.sum()
        return rows

    def _frame(self):
        df = _make_5m_df(n_days=3)
        rng = np.random.default_rng(5)
        df[["H", "L", "V"]] = df[["H", "L", "V"]] + rng.uniform(-.4, .4, (len(df), 3)) * [1., 1., 500.]
        return df

    def test_full_data_is_unchanged(self):
        df = self._frame()
        cache, out = self._daily_lag0(df, ["O", "H", "L", "C", "V"])
        for j, symbol in enumerate(("A", "B")):
            expected = self._expected(df, cache, symbol)
            for name in "OHLCV":
                np.testing.assert_allclose(out[name][:, j], expected[name], rtol=0, atol=1e-9)

    @pytest.mark.parametrize("miss", ["mid", "first"])
    def test_a_missing_bar_keeps_the_forming_session(self, miss):
        df = self._frame()
        dates = df.index.get_level_values("date").unique()
        drop = dates[78 + 20] if miss == "mid" else dates[78]  # the second session: bar 21, or its first bar
        df = df.drop([(drop, "B")])
        cache, out = self._daily_lag0(df, ["O", "H", "L", "C", "V", "MA(C, 2)"])
        expected = self._expected(df, cache, "B")
        session = slice(78, 156)
        for name in "OHLCV":
            np.testing.assert_allclose(out[name][session, 1], expected[name][session], rtol=0, atol=1e-9)
        assert np.isfinite(out["H"][155, 1]) and np.isfinite(out["V"][155, 1])  # not missing for the rest of it
        if miss == "first":
            assert np.isnan(out["O"][78, 1]) and out["O"][79, 1] == df.loc[(dates[79], "B"), "O"]
        # the forming session's MA(C, 2): the previous session's close and the forming close
        previous_close = df.xs("B", level="symbol").C.iloc[77]
        np.testing.assert_allclose(out["MA(C, 2)"][155, 1], (previous_close + expected["C"][155]) / 2, atol=1e-9)
        # A is untouched
        full = self._expected(df, cache, "A")
        np.testing.assert_allclose(out["H"][:, 0], full["H"], rtol=0, atol=1e-9)

    @pytest.mark.parametrize("keys", [["O", "H", "L", "C", "V"], ["O", "H", "L", "C", "V", "MA(C, 2)"]],
                             ids=["fast", "indicators"])
    def test_daily_columns_in_another_symbol_order(self, keys):
        """The daily frame lists B before A: each symbol still gets its own forming session."""
        from photontest.shared_cache import SharedDataCache
        df = self._frame()
        df = df.drop([(df.index.get_level_values("date").unique()[78], "B")])  # B opens late on day 2
        sids = _session_ids_for_df(df)
        cache = SharedDataCache.from_df(df, dtype="float64")
        htf = aggregate_to_timeframe(df, 1440, sids, 5).sort_index(level=["date", "symbol"], ascending=[True, False])
        assert SharedDataCache.from_df(htf, dtype="float64").symbols == ["B", "A"]
        pi, ps = build_period_map(cache.all_dates, "1d", 1440, sids, 5)
        out = evaluate_tf_lag0(cache.O, cache.H, cache.L, cache.C, cache.V, htf, pi, ps,
                               {key: parse_expression(key) for key in keys}, ["A", "B"], dtype="float64")
        for j, symbol in enumerate(("A", "B")):
            expected = self._expected(df, cache, symbol)
            for name in "OHLCV":
                np.testing.assert_allclose(out[name][78:, j], expected[name][78:], rtol=0, atol=1e-9)
        if "MA(C, 2)" in keys:
            previous_close = df.xs("B", level="symbol").C.iloc[77]
            np.testing.assert_allclose(out["MA(C, 2)"][155, 1], (previous_close + df.xs("B", level="symbol").C.iloc[-79]) / 2,
                                       atol=1e-9)

    @pytest.mark.parametrize("keys", [["O", "H", "L", "C", "V"], ["O", "H", "L", "C", "V", "MA(C, 2)"]],
                             ids=["fast", "indicators"])
    def test_a_missing_field_is_skipped_like_the_completed_session(self, keys):
        """A bar with one field missing: each field reduces over its own reported values, as the completed
        session (aggregate_to_timeframe) does; C stays the latest reported close."""
        df = self._frame()
        dates = df.index.get_level_values("date").unique()
        df.loc[(dates[78], "B"), "O"] = np.nan                               # the session's first open
        df.loc[(dates[100], "B"), ["H", "L", "V"]] = np.nan                  # a bar with only O and C
        df.loc[(dates[120], "B"), "C"] = np.nan                              # a bar with no close
        df.loc[(dates[120], "B"), ["H", "L", "V"]] = [500., 1., 1e6]
        with pytest.warns(UserWarning, match="partial OHLC"):  # warn-mode data keeps partial rows
            cache, out = self._daily_lag0(df, keys, validation_mode="warn")
        sids = _session_ids_for_df(df)
        for r in (78, 99, 100, 101, 119, 120, 121, 155):
            done = aggregate_to_timeframe(df[df.index.get_level_values("date") <= dates[r]], 1440,
                                          sids[:r + 1], 5).xs("B", level="symbol").iloc[-1]
            for name in "OHLV":
                np.testing.assert_allclose(out[name][r, 1], done[name], rtol=0, atol=1e-9, err_msg=f"{name} row {r}")
        np.testing.assert_allclose(out["C"][120, 1], df.loc[(dates[119], "B"), "C"], atol=1e-9)
        assert out["H"][155, 1] == 500. and out["L"][155, 1] == 1. and np.isnan(out["O"][78, 1])

    def test_a_padding_row_volume_is_not_counted(self):
        """A row with no prices (padding, accepted by strict validation) carries volume: neither the forming nor the
        completed session counts it."""
        df = self._frame()
        dates = df.index.get_level_values("date").unique()
        df.loc[(dates[78], "B"), ["O", "H", "L", "C", "V"]] = [np.nan, np.nan, np.nan, np.nan, 900.]
        cache, out = self._daily_lag0(df, ["V", "C"])
        b_volume = df.xs("B", level="symbol").V
        assert np.isnan(out["V"][78, 1]) and np.isnan(out["C"][78, 1])
        assert out["V"][79, 1] == b_volume[dates[79]]
        np.testing.assert_allclose(out["V"][155, 1], b_volume[dates[79]:dates[155]].sum(), rtol=0, atol=1e-6)
        done = aggregate_to_timeframe(df, 1440, _session_ids_for_df(df), 5).xs("B", level="symbol")
        np.testing.assert_allclose(done.V.iloc[1], out["V"][155, 1], rtol=0, atol=1e-6)

    def test_a_later_bar_does_not_change_an_earlier_value(self):
        df = self._frame().drop([(_make_5m_df(n_days=3).index.get_level_values("date").unique()[100], "B")])
        _, before = self._daily_lag0(df, ["H", "L", "V"])
        spiked = df.copy()
        when = spiked.index.get_level_values("date").unique()[140]
        spiked.loc[(when, "B"), ["H", "L", "V"]] = [1_000., 1., 1e9]
        _, after = self._daily_lag0(spiked, ["H", "L", "V"])
        for name in ("H", "L", "V"):
            np.testing.assert_array_equal(after[name][:140], before[name][:140])


# ---------------------------------------------------------------------------
# Weekly wrapper bars are dated by their closing day
# ---------------------------------------------------------------------------

class TestWeeklyClosingDay:
    """RealTest dates a non-daily bar by its closing date (BarDate)."""

    @staticmethod
    def _daily_df():
        # Three weeks; Fri 2024-01-12 is missing for everyone (holiday) and B
        # lacks Mon 2024-01-01, so first-day dating would split week 1.
        dates = [d for d in pd.bdate_range("2024-01-01", "2024-01-19")
                 if d != pd.Timestamp("2024-01-12")]
        rows = []
        for i, d in enumerate(dates):
            for j, sym in enumerate(("A", "B")):
                if sym == "B" and d == pd.Timestamp("2024-01-01"):
                    continue
                c = 100.0 + 3 * i + j + (i % 4)
                rows.append({"date": d, "symbol": sym, "O": c - 1, "H": c + 2,
                             "L": c - 2, "C": c, "V": 1000.0 + i})
        return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()

    @staticmethod
    def _oracle(df):
        frame = df.reset_index()
        iso = pd.DatetimeIndex(frame["date"]).isocalendar()
        frame["week"] = iso["year"].values * 100 + iso["week"].values
        close_day = frame.groupby("week")["date"].max()
        bars = frame.groupby(["week", "symbol"]).agg(
            O=("O", "first"), H=("H", "max"), L=("L", "min"), C=("C", "last"), V=("V", "sum"))
        return close_day, bars

    def test_aggregate_dates_weeks_by_shared_closing_day(self):
        df = self._daily_df()
        dates = df.index.get_level_values("date").unique()
        htf = aggregate_to_timeframe(df, 10080, compute_session_ids(dates), 1440)
        close_day, bars = self._oracle(df)
        assert list(htf.index.get_level_values("date").unique()) == list(close_day)
        assert [d.day_name() for d in close_day] == ["Friday", "Thursday", "Friday"]
        for (week, sym), row in bars.iterrows():
            got = htf.loc[(close_day[week], sym)]
            np.testing.assert_allclose(got[["O", "H", "L", "C", "V"]].to_numpy(float),
                                       row[["O", "H", "L", "C", "V"]].to_numpy(float))

    def test_weekly_wrapper_matches_closing_day_oracle(self):
        from photontest import AdvancedStrategy
        from photontest.engine.mtf import resolve_mtf
        from photontest.shared_cache import SharedDataCache

        df = self._daily_df()
        cache = SharedDataCache.from_df(df, dtype="float32")
        fields = ("C", "O", "H", "V", "DayOfWeek", "Day")
        setup = " and ".join(
            f"Weekly({f}) > -1 and Weekly({f}, 0) > -1" for f in fields)
        strategy = AdvancedStrategy(name="w", side="long", entry_setup=setup,
                                    exit_rule="bars_held >= 1")
        rewritten, _, injected, var_map = resolve_mtf([strategy], {}, cache, base_tf="1d")
        close_day, bars = self._oracle(df)
        dates = pd.DatetimeIndex(cache.all_dates)
        iso = dates.isocalendar()
        weeks = iso["year"].to_numpy() * 100 + iso["week"].to_numpy()
        order = list(close_day.index)
        by_key = {key.lower(): injected[name] for key, name in var_map.items()}
        for f in fields:
            lag1, lag0 = by_key[f"1w:{f.lower()}:1"], by_key[f"1w:{f.lower()}:0"]
            for r, d in enumerate(dates):
                w = order.index(weeks[r])
                for j, sym in enumerate(cache.symbols):
                    if w == 0:
                        assert np.isnan(lag1[r, j])
                    else:
                        prev = order[w - 1]
                        want = {"DayOfWeek": close_day[prev].day_of_week + 1,
                                "Day": close_day[prev].day}.get(f)
                        if want is None:
                            want = bars.loc[(prev, sym), f]
                        assert lag1[r, j] == pytest.approx(want), (f, d, sym)
                    # Forming week: calendar values are today's, never the
                    # week's future closing day; prices are the running bar.
                    if f in ("DayOfWeek", "Day"):
                        want0 = d.day_of_week + 1 if f == "DayOfWeek" else d.day
                        assert lag0[r, j] == want0, (f, d, sym)
                    elif f == "C" and np.isfinite(cache.C[r, j]):
                        assert lag0[r, j] == pytest.approx(float(cache.C[r, j]))

    def test_weekly_on_intraday_dated_by_last_session(self):
        df = _make_5m_df(n_days=5, symbols=("A",))  # Mon 2024-06-03 .. Fri 06-07
        dates = df.index.get_level_values("date").unique()
        htf = aggregate_to_timeframe(df, 10080, compute_session_ids(dates), 5)
        stamp = htf.index.get_level_values("date")[0]
        assert stamp.normalize() == pd.Timestamp("2024-06-07")
        assert float(htf["C"].iloc[0]) == pytest.approx(float(df["C"].iloc[-1]))
        assert float(htf["O"].iloc[0]) == pytest.approx(float(df["O"].iloc[0]))


class TestWeeklyCalendarNoLookahead:
    """Weekly calendar values never depend on bars after the evaluated one.

    Evaluating on data cut off at bar r must give bar r the same value as the
    full history (prefix invariance): what a live run at bar r sees.
    """

    FIELDS = ("BarDate", "DayOfWeek", "DateMonth", "DateYear", "Day", "BarTime",
              "SessionId", "TradingDayOfMonth", "DateBars", "BarsLeft", "SessionBarNum",
              "EndOfDay", "EndOfWeek", "EndOfMonth", "EndOfQuarter", "EndOfYear", "BarNum")

    @staticmethod
    def _values(df):
        from photontest import AdvancedStrategy
        from photontest.engine.mtf import resolve_mtf
        from photontest.shared_cache import SharedDataCache

        cache = SharedDataCache.from_df(df, dtype="float32")
        calls = [f"Weekly({f}, {lag})" for f in TestWeeklyCalendarNoLookahead.FIELDS for lag in (0, 1, 2)]
        strategy = AdvancedStrategy(name="w", side="long", entry_setup=" and ".join(
            f"{c} > -1e12" for c in calls), exit_rule="bars_held >= 1")
        _, _, injected, var_map = resolve_mtf([strategy], {}, cache, base_tf=_base_tf(df))
        by_key = {key.lower(): injected[name] for key, name in var_map.items()}
        return cache, {
            (f, lag): by_key[f"1w:{f.lower()}:{lag}"] for f in TestWeeklyCalendarNoLookahead.FIELDS
            for lag in (0, 1, 2)
        }

    def _assert_prefix_invariant(self, df, step=1):
        cache, full = self._values(df)
        dates = pd.DatetimeIndex(cache.all_dates)
        leaks = []
        for r in range(0, len(dates), step):
            cut = df[df.index.get_level_values("date") <= dates[r]]
            _, prefix = self._values(cut)
            for key, values in full.items():
                a, b = values[r], prefix[key][-1]
                if not np.array_equal(a, b, equal_nan=True):
                    leaks.append((str(dates[r]), key, a.tolist(), b.tolist()))
        assert not leaks, leaks[:5]

    def test_daily_base(self):
        # 2024-01-29..02-02 spans a month end; 2024-03-29 is a holiday Friday.
        dates = [d for d in pd.bdate_range("2024-01-15", "2024-04-05")
                 if d not in (pd.Timestamp("2024-02-19"), pd.Timestamp("2024-03-29"))]
        rows = [{"date": d, "symbol": s, "O": 10.0 + i, "H": 11.0 + i, "L": 9.0 + i,
                 "C": 10.5 + i, "V": 100.0} for i, d in enumerate(dates) for s in ("A", "B")]
        self._assert_prefix_invariant(pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index())

    def test_intraday_base(self):
        rows = []
        for i, day in enumerate(pd.bdate_range("2024-05-27", "2024-06-07")):
            for m in range(0, 390, 30):
                t = day + pd.Timedelta(hours=9, minutes=30 + m)
                rows.append({"date": t, "symbol": "A", "O": 10.0 + i, "H": 11.0 + i,
                             "L": 9.0 + i, "C": 10.5 + i, "V": 100.0})
        self._assert_prefix_invariant(pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index(), step=3)


def _base_tf(df):
    dates = df.index.get_level_values("date").unique().sort_values()
    return "1d" if (dates.normalize() == dates).all() else "30m"
