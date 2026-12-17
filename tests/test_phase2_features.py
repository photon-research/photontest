"""Tests for Phase 2 strategy language features.

Covers:
- vars_substitute: merge_vars, substitute_vars, validate_var_names
- Auto-indicator derivation: derive_indicator_requests
- AST validation: ast_validate_expression
- Config fields: StrategyConfig.vars, PortfolioConfig.library
"""
from __future__ import annotations


# ---------------------------------------------------------------------------
# vars_substitute tests
# ---------------------------------------------------------------------------


class TestVarsSubstitute:
    def test_basic_substitution(self):
        from photontest.vars_substitute import substitute_vars

        result = substitute_vars("C > fast", {"fast": "ma_10"})
        assert result == "C > ma_10"

    def test_multiple_vars(self):
        from photontest.vars_substitute import substitute_vars

        d = {"fast": "ma_10", "slow": "ma_50", "thresh": "1.02"}
        result = substitute_vars("C / fast > thresh & C > slow", d)
        assert result == "C / ma_10 > 1.02 & C > ma_50"

    def test_longer_name_matched_first(self):
        from photontest.vars_substitute import substitute_vars

        # "slow_ma" should not be partially replaced by "slow"
        d = {"slow": "ma_50", "slow_ma": "ema_100"}
        result = substitute_vars("C > slow_ma & C > slow", d)
        assert "ema_100" in result
        assert "ma_50" in result
        # slow_ma should NOT become ma_50_ma
        assert "ma_50_ma" not in result

    def test_word_boundary_matching(self):
        from photontest.vars_substitute import substitute_vars

        # "ma" should not replace "ma_20" partially
        d = {"ma": "ema_10"}
        result = substitute_vars("C > ma_20 & C > ma", d)
        # ma_20 should be unchanged, standalone "ma" should be replaced
        assert "ma_20" in result
        assert "ema_10" in result

    def test_empty_expr(self):
        from photontest.vars_substitute import substitute_vars

        assert substitute_vars("", {"fast": "ma_10"}) == ""
        assert substitute_vars(None, {"fast": "ma_10"}) is None

    def test_empty_vars(self):
        from photontest.vars_substitute import substitute_vars

        assert substitute_vars("C > ma_20", {}) == "C > ma_20"
        assert substitute_vars("C > ma_20", None) == "C > ma_20"

    def test_no_recursion(self):
        from photontest.vars_substitute import substitute_vars

        # Single-pass: "a" → "b", "b" → "c" should NOT chain
        d = {"a_var": "b_var", "b_var": "c_var"}
        result = substitute_vars("a_var + b_var", d)
        assert result == "b_var + c_var"  # NOT "c_var + c_var"


class TestMergeVars:
    def test_strategy_overrides_library(self):
        from photontest.vars_substitute import merge_vars

        lib = {"fast": "ma_10", "slow": "ma_50"}
        strat = {"fast": "ema_5"}
        merged = merge_vars(lib, strat)
        assert merged["fast"] == "ema_5"
        assert merged["slow"] == "ma_50"

    def test_empty_inputs(self):
        from photontest.vars_substitute import merge_vars

        assert merge_vars(None, None) == {}
        assert merge_vars({"a": "1"}, None) == {"a": "1"}
        assert merge_vars(None, {"b": "2"}) == {"b": "2"}


class TestValidateVarNames:
    def test_valid_names(self):
        from photontest.vars_substitute import validate_var_names

        errors = validate_var_names(["fast", "slow", "my_threshold"])
        assert errors == []

    def test_single_char_rejected(self):
        from photontest.vars_substitute import validate_var_names

        errors = validate_var_names(["x"])
        assert len(errors) == 1
        assert "2+ chars" in errors[0]

    def test_reserved_name_rejected(self):
        from photontest.vars_substitute import validate_var_names

        errors = validate_var_names(["close"])
        assert len(errors) == 1
        assert "collides" in errors[0].lower() or "built-in" in errors[0].lower()

    def test_rrsi_reserved_name_rejected(self):
        from photontest.vars_substitute import validate_var_names

        errors = validate_var_names(["rrsi"])
        assert len(errors) == 1
        assert "collides" in errors[0].lower() or "built-in" in errors[0].lower()

    def test_trailing_watermark_reserved_name_rejected(self):
        from photontest.vars_substitute import validate_var_names

        errors = validate_var_names(["high_since_entry", "trailing_high"])
        assert len(errors) == 2
        assert all("collides" in err.lower() or "built-in" in err.lower() for err in errors)

    def test_indicator_like_rejected(self):
        from photontest.vars_substitute import validate_var_names

        errors = validate_var_names(["ma_20"])
        assert len(errors) == 1
        assert "indicator" in errors[0].lower()

    def test_new_indicator_like_names_rejected(self):
        from photontest.vars_substitute import validate_var_names

        errors = validate_var_names(["rma_14", "natr_14", "dctop_20", "kctop_20_2"])
        assert len(errors) == 4
        assert all("indicator" in err.lower() for err in errors)

    def test_invalid_chars_rejected(self):
        from photontest.vars_substitute import validate_var_names

        errors = validate_var_names(["my-var"])
        assert len(errors) == 1

    def test_mixed_valid_and_invalid(self):
        from photontest.vars_substitute import validate_var_names

        errors = validate_var_names(["fast", "C", "ma_20", "good_name"])
        assert len(errors) == 2  # C (reserved), ma_20 (indicator-like)


# ---------------------------------------------------------------------------
# Auto-indicator derivation tests
# ---------------------------------------------------------------------------


class TestDeriveIndicatorRequests:
    def test_basic_indicators(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests(["C > ma_20 & rsi_14 > 40"])
        assert 20 in req["ma"]
        assert 14 in req["rsi"]

    def test_multiple_expressions(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests([
            "C > ma_20",
            "rsi_14 < 30",
            "atr_14 > 2",
        ])
        assert 20 in req["ma"]
        assert 14 in req["rsi"]
        assert 14 in req["atr"]

    def test_function_call_forms(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests(["C > MA(C, 20) & RSI(14) > 40"])
        assert 20 in req["ma"]
        assert 14 in req["rsi"]

    def test_rma_function_call_forms(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests(["RMA(14) > RMA(C, 20)"])
        assert 14 in req["rma"]
        assert 20 in req["rma"]

    def test_highest_lowest(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests(["C > highest_H_20 & C < lowest_L_10"])
        assert 20 in req["highest"]
        assert 10 in req["lowest"]
        assert "H" in req["highest_base"]
        assert 20 in req["highest_base"]["H"]

    def test_empty_expressions(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests([])
        # All period sets should be empty
        assert len(req["ma"]) == 0
        assert len(req["rsi"]) == 0

    def test_unparseable_skipped(self):
        from photontest.ast_analysis import derive_indicator_requests

        # Should not crash on garbage
        req = derive_indicator_requests(["((( broken", "C > ma_20"])
        assert 20 in req["ma"]

    def test_no_duplicates(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests(["ma_20 > 0 & ma_20 < 200"])
        assert req["ma"] == {20}

    def test_extended_volatility_channel_requests(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests([
            "NATR(14) > 0 & HVOL(20) >= 0 & DCTOP(20) >= DCBOT(20) & KCTOP(20, 2) >= KCBOT(20, 2)",
        ])
        assert req["natr"] == {14}
        assert req["hvol"] == {20}
        assert req["dctop"] == {20}
        assert req["dcbot"] == {20}
        assert req["kc"] == {(20, 2.0)}

    def test_volrank_and_tr_function_forms(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests(["VolRank(V, 20) > 80 & TR() > 0"])
        assert req["vol_rank"] == {20}
        assert req["truerange"] is True

    def test_high_value_slice2_function_forms(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests([
            "HMA(20) > KAMA(20) & AEMA(20) > ZLEMA(20) & MFI(14) > 0 & CMF(20) == CMF(20) & "
            "ADL() == ADL() & CRSI(3, 2, 20) >= 0 & STOCHRSI(14, 14, 3) >= 0 & "
            "SuperTrend(7, 3) == SuperTrend(7, 3) & SAR(0.02, 0.2) == SAR(0.02, 0.2)"
        ])

        assert req["hma"] == {20}
        assert req["kama"] == {20}
        assert req["aema"] == {20}
        assert req["zlema"] == {20}
        assert req["mfi"] == {14}
        assert req["cmf"] == {20}
        assert req["adl"] is True
        assert req["crsi"] == {(3, 2, 20)}
        assert req["stochrsi"] == {(14, 14, 3, 3)}
        assert req["supertrend"] == {(7, 3.0)}
        assert req["sar"] == {(0.02, 0.2)}

    def test_beta_base_pair_function_form(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests(["Beta(C, O, 20) > 0"])
        assert req["beta_base"] == {("C", "O"): {20}}

    def test_regression_statistics_public_function_forms(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests([
            "RSquared(C, 20) >= 0 & Spearman(C, O, 20) <= 1 & "
            "StdErr(C, 20) >= 0 & StdErr(C, O, 20) >= 0 & "
            "Skewness(C, 20) >= -10 & Kurtosis(C, 20) >= -10 & SumSQ(C, 20) >= 0"
        ])

        assert req["rsquared_base"] == {"C": {20}}
        assert req["spearman_base"] == {("C", "O"): {20}}
        assert req["stderr_base"] == {"C": {20}}
        assert req["stderr_pair_base"] == {("C", "O"): {20}}
        assert req["skewness_base"] == {"C": {20}}
        assert req["kurtosis_base"] == {"C": {20}}

    def test_helper_migration_function_forms(self):
        from photontest.ast_analysis import derive_indicator_requests

        req = derive_indicator_requests(["KER(10) > 0.3 & ATHC() >= ATHC()[1]"])

        assert req["ker"] == {10}
        assert req["athc"] is True


# ---------------------------------------------------------------------------
# AST validation tests
# ---------------------------------------------------------------------------


class TestAstValidateExpression:
    def test_valid_expression(self):
        from photontest.ast_analysis import ast_validate_expression

        errors = ast_validate_expression("C > ma_20")
        assert errors == []

    def test_syntax_error(self):
        from photontest.ast_analysis import ast_validate_expression

        errors = ast_validate_expression("C > > ma_20")
        assert len(errors) == 1
        assert "error" in errors[0].lower()

    def test_unknown_variable(self):
        from photontest.ast_analysis import ast_validate_expression

        errors = ast_validate_expression(
            "C > unknown_thing",
            available={"C", "O", "H", "L", "V", "ma_20"},
        )
        assert any("unknown_thing" in e.lower() for e in errors)

    def test_with_vars_substitution(self):
        from photontest.ast_analysis import ast_validate_expression

        # "fast" is not a known variable, but after substitution it becomes "ma_10"
        errors = ast_validate_expression(
            "C > fast",
            vars_dict={"fast": "ma_10"},
            available={"C", "O", "H", "L", "V", "ma_10"},
        )
        assert errors == []

    def test_empty_expression(self):
        from photontest.ast_analysis import ast_validate_expression

        assert ast_validate_expression("") == []
        assert ast_validate_expression(None) == []

    def test_complex_expression(self):
        from photontest.ast_analysis import ast_validate_expression

        errors = ast_validate_expression("(C > ma_20) & (rsi_14 < 70) & (C > L)")
        assert errors == []


# ---------------------------------------------------------------------------
# Config fields tests
# ---------------------------------------------------------------------------


class TestConfigFields:
    def test_strategy_config_vars(self):
        from photontest.app_services.domain.portfolio_config import StrategyConfig

        cfg = StrategyConfig(
            name="test",
            vars={"fast": "ma_10", "slow": "ma_50"},
        )
        assert cfg.vars == {"fast": "ma_10", "slow": "ma_50"}
        d = cfg.to_dict()
        assert d["vars"] == {"fast": "ma_10", "slow": "ma_50"}

    def test_strategy_config_vars_roundtrip(self):
        from photontest.app_services.domain.portfolio_config import StrategyConfig

        cfg = StrategyConfig(
            name="test",
            vars={"fast": "ma_10"},
        )
        d = cfg.to_dict()
        cfg2 = StrategyConfig.from_dict(d)
        assert cfg2.vars == {"fast": "ma_10"}

    def test_strategy_config_vars_default_none(self):
        from photontest.app_services.domain.portfolio_config import StrategyConfig

        cfg = StrategyConfig(name="test")
        assert cfg.vars is None

    def test_portfolio_config_library(self):
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

        pc = PortfolioConfig(
            name="test",
            strategies=[StrategyConfig(name="s1")],
            library={"above_trend": "C > ma_20"},
        )
        assert pc.library == {"above_trend": "C > ma_20"}

    def test_portfolio_config_library_roundtrip(self):
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

        pc = PortfolioConfig(
            name="test",
            strategies=[StrategyConfig(name="s1")],
            library={"above_trend": "C > ma_20"},
        )
        d = pc.to_dict()
        pc2 = PortfolioConfig.from_dict(d)
        assert pc2.library == {"above_trend": "C > ma_20"}


# ---------------------------------------------------------------------------
# Compilation pipeline integration tests
# ---------------------------------------------------------------------------


class TestVarsInConfigAdapter:
    def test_adapter_passes_vars(self):
        """build_advanced_strategy_from_config should pass vars field."""
        from photontest.app_services.domain.portfolio_config import StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import build_advanced_strategy_from_config

        cfg = StrategyConfig(
            name="test",
            entry_setup="C > fast",
            exit_rule="C < slow",
            vars={"fast": "ma_10", "slow": "ma_50"},
        )
        strat = build_advanced_strategy_from_config(cfg)
        assert strat.vars == {"fast": "ma_10", "slow": "ma_50"}
