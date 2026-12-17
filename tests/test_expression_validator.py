"""Tests for expression validator service."""
import pytest
from photontest.app_services.services.expression_validator import (
    validate_expression, get_expression_completions, get_all_functions,
    get_all_indicators, get_calendar_identifiers, get_position_identifiers,
    ExpressionValidator, ValidationResult, ErrorSeverity,
    CALENDAR_IDENTIFIERS, POSITION_IDENTIFIERS
)


class TestExpressionValidation:
    """Test expression validation."""
    
    def test_valid_simple_expression(self):
        """Test simple valid expression."""
        result = validate_expression("C > 100")
        assert result.valid
        assert len(result.errors) == 0
        assert 'C' in result.detected_columns
    
    def test_valid_indicator_expression(self):
        """Test expression with indicators."""
        result = validate_expression("C > ma_20 & rsi_14 < 30")
        assert result.valid
        assert 'ma_20' in result.detected_indicators
        assert 'rsi_14' in result.detected_indicators
    
    def test_valid_function_expression(self):
        """Test expression with function calls."""
        result = validate_expression("MA(20) > MA(50)")
        assert result.valid
        assert 'MA' in result.detected_functions

    def test_valid_rma_expression(self):
        result = validate_expression("RMA(14) > RMA(C - O, 20)")
        assert result.valid
        assert 'RMA' in result.detected_functions

    def test_valid_rsif_expression(self):
        result = validate_expression("RSIF(14) < 30 & RSIF(C - O, 20) == RSIF(C - O, 20)")
        assert result.valid
        assert 'RSIF' in result.detected_functions

    def test_valid_rrsi_expression(self):
        result = validate_expression("RRSI(2, If(C > O, 60, 40)) > 0")
        assert result.valid
        assert 'RRSI' in result.detected_functions

    def test_valid_clamp_expression(self):
        result = validate_expression("clamp(C, 10, 20) > 15")
        assert result.valid
        assert 'clamp' in result.detected_functions

    def test_valid_nz_expression(self):
        result = validate_expression("nz(C[1], 0) > 0")
        assert result.valid
        assert 'nz' in result.detected_functions

    def test_valid_power_operator_expression(self):
        result = validate_expression("C ** 2 > 100")
        assert result.valid

    def test_valid_floor_division_expression(self):
        result = validate_expression("bars_held // 2 >= 1")
        assert result.valid

    def test_valid_pow_function_expression(self):
        result = validate_expression("pow(C, 2) > 100")
        assert result.valid
        assert 'pow' in result.detected_functions

    def test_valid_highestbars_expression(self):
        result = validate_expression("HighestBars(H, 20) <= 3")
        assert result.valid
        assert 'HighestBars' in result.detected_functions

    def test_valid_lowestbars_expression(self):
        result = validate_expression("LowestBars(L, 20) <= 3")
        assert result.valid
        assert 'LowestBars' in result.detected_functions

    def test_valid_sqr_expression(self):
        result = validate_expression("Sqr(C) > 100")
        assert result.valid
        assert 'Sqr' in result.detected_functions

    def test_valid_truerange_aliases(self):
        assert validate_expression("TR() > 0").valid
        assert validate_expression("TrueRange() > 0").valid

    def test_valid_volrank_expression(self):
        result = validate_expression("VolRank(V, 20) > 80")
        assert result.valid
        assert 'VolRank' in result.detected_functions

    def test_valid_percentrankn_expression(self):
        result = validate_expression("PercentRankN(90, C, 10) > 0")
        assert result.valid
        assert 'PercentRankN' in result.detected_functions

    def test_valid_rankn_expression(self):
        result = validate_expression("RankN(1, C - O, 10) > 0")
        assert result.valid
        assert 'RankN' in result.detected_functions

    def test_valid_kurtosis_expression(self):
        result = validate_expression("Kurtosis(C - O, 20) > -10")
        assert result.valid
        assert 'Kurtosis' in result.detected_functions

    def test_valid_sumsq_expression(self):
        result = validate_expression("SumSQ(C - O, 20) >= 0")
        assert result.valid
        assert 'SumSQ' in result.detected_functions

    def test_valid_stderr_expression(self):
        result = validate_expression("StdErr(C - O, H - L, 20) >= 0")
        assert result.valid
        assert 'StdErr' in result.detected_functions

    def test_valid_cdf_expression(self):
        result = validate_expression("CDF(C - O) > 0.5")
        assert result.valid
        assert 'CDF' in result.detected_functions

    def test_valid_icdf_expression(self):
        result = validate_expression("ICDF(0.95) > 0")
        assert result.valid
        assert 'ICDF' in result.detected_functions

    def test_valid_minn_expression(self):
        result = validate_expression("MinN(2, C, O, H) > 0")
        assert result.valid
        assert 'MinN' in result.detected_functions

    def test_valid_beta_expression(self):
        result = validate_expression("Beta(C - O, H - L, 20) > 1")
        assert result.valid
        assert 'Beta' in result.detected_functions

    def test_valid_spearman_expression(self):
        result = validate_expression("Spearman(C - O, H - L, 20) > 0")
        assert result.valid
        assert 'Spearman' in result.detected_functions

    def test_valid_skewness_expression(self):
        result = validate_expression("Skewness(C - O, 20) >= -1")
        assert result.valid
        assert 'Skewness' in result.detected_functions

    def test_valid_rsquared_expression(self):
        result = validate_expression("RSquared(C - O, 20) > 0.5")
        assert result.valid
        assert 'RSquared' in result.detected_functions

    def test_valid_sincetrue_expression(self):
        result = validate_expression("SinceTrue(C, 10) >= 0")
        assert result.valid
        assert 'SinceTrue' in result.detected_functions

    def test_valid_cross_sectional_std_expression(self):
        result = validate_expression("#std(C) > 0")
        assert result.valid

    def test_valid_cross_sectional_percentile_expression(self):
        result = validate_expression("#percentile(C, 50) > 0")
        assert result.valid

    def test_valid_cross_sectional_public_expansion_expression(self):
        result = validate_expression(
            "#std(C) >= 0 & #median(C) == #median(C) & #pctrank(C) >= 0 & "
            "#zscore(C) == #zscore(C) & #percentile(C, 50) == #percentile(C, 50)"
        )
        assert result.valid

    def test_valid_cross_sectional_long_tail_expression(self):
        result = validate_expression("#denserank(C) >= 1 & #highest(C) >= #lowest(C)")
        assert result.valid

    def test_valid_slice2_indicator_expression(self):
        result = validate_expression("HMA(20) > KAMA(20) & MFI(14) > 50 & ADL() == ADL()")
        assert result.valid

    def test_valid_medium_oscillator_expression(self):
        result = validate_expression("WILLR(14) < -20 & CMO(14) == CMO(14) & TSI(25, 13) == TSI(25, 13) & TRIX(15) == TRIX(15) & PPO(12, 26) == PPO(12, 26) & UO(7, 14, 28) >= 0")
        assert result.valid

    def test_valid_medium_volume_expression(self):
        result = validate_expression("PVT() == PVT() & EOM(14) == EOM(14) & VO(12, 26) == VO(12, 26) & ChaikinOsc(3, 10) == ChaikinOsc(3, 10)")
        assert result.valid

    def test_valid_helper_promotion_expression(self):
        result = validate_expression("KER(10) >= 0 & ATHC() >= ATHC()[1]")
        assert result.valid

    def test_valid_fixed_volatility_expression(self):
        result = validate_expression("Variance(C - O, 20) >= 0 & ESD(C - O, 20) >= 0 & BBTrend(20, 50, 2) == BBTrend(20, 50, 2)")
        assert result.valid

    def test_valid_aesd_expression(self):
        result = validate_expression("AESD(C - O, 20) >= 0 & AESD(C - O, MA(5)) == AESD(C - O, MA(5))")
        assert result.valid
        assert 'AESD' in result.detected_functions

    def test_valid_chaikinvol_expression(self):
        result = validate_expression("ChaikinVol(10) == ChaikinVol(10)")
        assert result.valid
        assert 'ChaikinVol' in result.detected_functions

    def test_valid_remaining_volatility_channel_expression(self):
        result = validate_expression(
            "NATR(14) > 0 & HVOL(20) >= 0 & KCTOP(20, 2) >= KCBOT(20, 2) & "
            "KCMID(20, 2) == KCMID(20, 2) & DCTOP(20) >= DCBOT(20) & DCMID(20) == DCMID(20)"
        )
        assert result.valid
        assert 'NATR' in result.detected_functions
        assert 'HVOL' in result.detected_functions
        assert 'KCTOP' in result.detected_functions
        assert 'KCBOT' in result.detected_functions
        assert 'KCMID' in result.detected_functions
        assert 'DCTOP' in result.detected_functions
        assert 'DCBOT' in result.detected_functions
        assert 'DCMID' in result.detected_functions

    def test_valid_filtered_bollinger_expression(self):
        result = validate_expression("BBTopF(C - O, 20, 2) >= BBBotF(C - O, 20, 2) & BBPctF(C - O, 20, 2) == BBPctF(C - O, 20, 2) & BBWidthF(C - O, 20, 2) == BBWidthF(C - O, 20, 2) & BBTrendF(C - O, 20, 50, 2) == BBTrendF(C - O, 20, 50, 2)")
        assert result.valid
        assert 'BBTopF' in result.detected_functions
        assert 'BBBotF' in result.detected_functions
        assert 'BBPctF' in result.detected_functions
        assert 'BBWidthF' in result.detected_functions
        assert 'BBTrendF' in result.detected_functions

    def test_valid_sincehigh_explicit_series_expression(self):
        result = validate_expression("SinceHigh(H, 20) <= 3")
        assert result.valid
        assert 'SinceHigh' in result.detected_functions
    
    def test_valid_complex_expression(self):
        """Test complex expression with multiple elements."""
        result = validate_expression("Cross(C, MA(20)) & RSI(14) < 30 & C > Lowest(L, 10)")
        assert result.valid
        assert 'Cross' in result.detected_functions
        assert 'MA' in result.detected_functions
        assert 'RSI' in result.detected_functions
        assert 'Lowest' in result.detected_functions

    def test_ma_volume_indicator_no_warning(self):
        result = validate_expression("ma_volume_30 > 0")
        assert result.valid
        assert "ma_volume_30" in result.detected_indicators
        assert not any("Unknown identifier" in w.message for w in result.warnings)
    
    def test_unbalanced_parentheses(self):
        """Test unbalanced parentheses detection."""
        result = validate_expression("MA(20) > (C + H")
        assert not result.valid
        assert any("parenthesis" in e.message.lower() for e in result.errors)
    
    def test_unbalanced_brackets(self):
        """Test unbalanced brackets detection."""
        result = validate_expression("C[1 > C")
        assert not result.valid
    
    def test_invalid_offset_syntax(self):
        """Test invalid offset syntax detection."""
        result = validate_expression("C[abc]")
        assert not result.valid
        assert any("offset" in e.message.lower() for e in result.errors)

    def test_runtime_offset_uses_engine_grammar(self):
        for expression in ("H[BarsHeld]", "H[bars_held]", "ATR(24)[bars_held + 1]"):
            result = validate_expression(expression, field_name="exit_stop")
            assert result.valid, result.errors
    
    def test_assignment_instead_of_comparison(self):
        """Test detection of = instead of ==."""
        result = validate_expression("C = 100")
        assert not result.valid
        assert any("==" in e.message for e in result.errors)
    
    def test_double_ampersand_warning(self):
        """Test warning for && instead of &."""
        result = validate_expression("C > 100 && H > 100")
        # Should have warning about &&
        assert any("&&" in w.message for w in result.warnings)
    
    def test_double_pipe_warning(self):
        """Test warning for || instead of |."""
        result = validate_expression("C > 100 || H > 100")
        assert any("||" in w.message for w in result.warnings)
    
    def test_empty_expression(self):
        """Test empty expression is valid."""
        result = validate_expression("")
        assert result.valid
        result = validate_expression("   ")
        assert result.valid
    
    def test_offset_syntax(self):
        """Test valid offset syntax."""
        result = validate_expression("C[1] > C[2]")
        assert result.valid
    
    def test_function_argument_validation(self):
        """Test function argument count validation."""
        # MA needs at least 1 arg
        result = validate_expression("MA() > 100")
        assert not result.valid
        
        # Cross needs exactly 2 args
        result = validate_expression("Cross(C)")
        assert not result.valid
    
    def test_all_ohlcv_columns(self):
        """Test all OHLCV columns are recognized."""
        for col in ['O', 'H', 'L', 'C', 'V']:
            result = validate_expression(f"{col} > 0")
            assert result.valid
            assert col in result.detected_columns
    
    def test_case_insensitive_columns(self):
        """Test case insensitive column names."""
        result = validate_expression("close > open")
        assert result.valid
        # Should recognize them as valid columns (via aliases)


class TestAutocomplete:
    """Test autocomplete suggestions."""
    
    def test_column_completions(self):
        """Test column name completions."""
        completions = get_expression_completions("c")
        labels = [c['label'] for c in completions]
        assert 'C' in labels
        assert 'Cross' in labels  # Also matches

    def test_extra_column_completions(self):
        completions = get_expression_completions("q", available_columns={"QV", "quote_volume"})
        labels = [c["label"] for c in completions]
        assert "QV" in labels
    
    def test_function_completions(self):
        """Test function completions."""
        completions = get_expression_completions("ma")
        labels = [c['label'] for c in completions]
        assert 'MA' in labels
        assert 'MACD' in labels
    
    def test_indicator_completions(self):
        """Test indicator pattern completions."""
        completions = get_expression_completions("rsi")
        labels = [c['label'] for c in completions]
        assert 'RSI' in labels
        assert 'RSIF' in labels
        assert any('rsi_' in l for l in labels)
    
    def test_empty_prefix(self):
        """Test completions with empty prefix."""
        completions = get_expression_completions("")
        # Should return all columns and many functions
        labels = [c['label'] for c in completions]
        assert 'C' in labels
        assert 'MA' in labels

    def test_ta_namespace_completions(self):
        completions = get_expression_completions("ta.")
        labels = [c['label'] for c in completions]
        assert 'ta.rsi' in labels
        assert 'ta.kc' in labels
        assert all("pandas_ta" not in c.get("detail", "") for c in completions)
        assert any("pandas-ta-classic" in c.get("detail", "") for c in completions)

    def test_cross_sectional_completions(self):
        completions = get_expression_completions("#by")
        labels = [c['label'] for c in completions]
        assert '#bysect' in labels
        assert '#byindu' in labels

    def test_timeframe_wrapper_validation_no_unknown_function_warning(self):
        result = validate_expression("Daily(ta.rsi(14)) > 50")
        assert result.valid
        assert not any("Unknown function 'Daily'" in warning.message for warning in result.warnings)

    def test_opening_session_wrapper_validation_no_unknown_function_warning(self):
        result = validate_expression("OpeningReturn(5) > 0 & SameClockRVOL(5) > 1 & OpeningRangeATR(15) >= 0")
        assert result.valid
        assert not any("Unknown function 'OpeningReturn'" in warning.message for warning in result.warnings)

    def test_premarket_wrapper_validation_no_unknown_function_warning(self):
        result = validate_expression(
            "PremarketGap() > 0 & PremarketDollarVolVsADV() == PremarketDollarVolVsADV() & PremarketRangeATR() >= 0"
        )
        assert result.valid
        assert not any("Unknown function 'PremarketGap'" in warning.message for warning in result.warnings)

    def test_event_realism_matrix_validation_no_unknown_identifier_warning(self):
        result = validate_expression(
            "CanShort & (SsrActive == 0) & (HaltState == 0) & (LuldState == 0) & (BorrowFee >= 0) & (SpreadBps >= 0)"
        )
        assert result.valid
        assert not any("Unknown identifier" in warning.message for warning in result.warnings)


class TestFunctionRegistry:
    """Test function registry."""
    
    def test_get_all_functions(self):
        """Test getting all functions."""
        funcs = get_all_functions()
        assert 'MA' in funcs
        assert 'RSI' in funcs
        assert 'RSIF' in funcs
        assert 'RRSI' in funcs
        assert 'Cross' in funcs
        assert 'If' in funcs
        assert 'HighestBars' in funcs
        assert 'LowestBars' in funcs
        assert 'HMA' in funcs
        assert 'TR' in funcs
        assert 'PercentRankN' in funcs
        assert 'RankN' in funcs
        assert 'MinN' in funcs
        assert 'CDF' in funcs
        assert 'ICDF' in funcs
        assert 'SumSQ' in funcs
        assert 'StdErr' in funcs
        assert 'Kurtosis' in funcs
        assert 'Skewness' in funcs
        assert 'RSquared' in funcs
        assert 'Spearman' in funcs
        
        # Check structure
        ma_info = funcs['MA']
        assert len(ma_info) == 3  # (min_args, max_args, description)
    
    def test_get_all_indicators(self):
        """Test getting all indicator names."""
        indicators = get_all_indicators()
        assert 'ma' in indicators
        assert 'rsi' in indicators
        assert 'ema' in indicators
        assert 'atr' in indicators
        assert 'hma' in indicators
        assert 'tr' in indicators


class TestValidatorWithCustomColumns:
    """Test validator with custom columns."""
    
    def test_custom_columns(self):
        """Test validator accepts custom column names."""
        validator = ExpressionValidator(available_columns={'custom_col', 'another_col'})
        result = validator.validate("custom_col > 0")
        assert result.valid
    
    def test_unknown_identifier_warning(self):
        """Test warning for unknown identifiers."""
        result = validate_expression("unknown_var > 0")
        # Should have info/warning about unknown identifier
        assert len(result.warnings) > 0 or len(result.errors) > 0


class TestCalendarIdentifiers:
    """Test calendar and date identifiers."""
    
    def test_endofmonth_no_warning(self):
        """EndOfMonth should not produce warnings."""
        result = validate_expression("EndOfMonth == 1")
        assert result.valid
        assert not any("EndOfMonth" in w.message for w in result.warnings)
    
    def test_endofquarter_no_warning(self):
        """EndOfQuarter should not produce warnings."""
        result = validate_expression("EndOfQuarter == 1")
        assert result.valid
        assert not any("EndOfQuarter" in w.message for w in result.warnings)
    
    def test_dayofweek_no_warning(self):
        """DayOfWeek should not produce warnings."""
        result = validate_expression("DayOfWeek == 1")  # Monday
        assert result.valid
        assert not any("DayOfWeek" in w.message for w in result.warnings)
    
    def test_datemonth_no_warning(self):
        """DateMonth should not produce warnings."""
        result = validate_expression("DateMonth >= 6")  # June onwards
        assert result.valid
        assert not any("DateMonth" in w.message for w in result.warnings)
    
    def test_day_no_warning(self):
        """Day should not produce warnings."""
        result = validate_expression("Day <= 5")  # First 5 days of month
        assert result.valid
        assert not any("Day" in w.message for w in result.warnings)
    
    def test_barnum_bardate_no_warning(self):
        """BarNum and BarDate should not produce warnings."""
        result = validate_expression("BarNum > 100 & BarDate > 20240101")
        assert result.valid
        assert not any("BarNum" in w.message or "BarDate" in w.message for w in result.warnings)

    def test_session_identifiers_no_warning(self):
        """Session-aware identifiers should validate without warnings."""
        result = validate_expression("BarTime >= 930 & SessionHigh >= SessionOpen & SessionBarNum >= 1")
        assert result.valid
        assert not any(
            any(k in w.message for k in ("BarTime", "SessionOpen", "SessionHigh", "SessionLow", "SessionBarNum"))
            for w in result.warnings
        )

    def test_extended_calendar_identifiers_no_warning(self):
        """Extended calendar identifiers should validate without warnings."""
        result = validate_expression("PeriodSelected >= 0 & DateBars >= 1 & BarsLeft >= 0 & EndOfWeek >= 0 & EndOfYear >= 0")
        assert result.valid
        assert not any(
            any(k in w.message for k in ("PeriodSelected", "DateBars", "BarsLeft", "EndOfWeek", "EndOfYear"))
            for w in result.warnings
        )

    def test_nth_of_month_no_warning(self):
        """NthOfMonth should validate without warnings."""
        result = validate_expression("NthOfMonth(2) == 1")
        assert result.valid
        assert not any("NthOfMonth" in w.message for w in result.warnings)
    
    def test_all_calendar_identifiers_defined(self):
        """All calendar identifiers should be defined with descriptions."""
        cal_ids = get_calendar_identifiers()
        expected = [
            'PeriodSelected', 'EndOfDay', 'EndOfMonth', 'EndOfQuarter', 'BarTime', 'SessionOpen', 'SessionHigh', 'SessionLow',
            'SessionBarNum', 'Day', 'DateMonth', 'DateYear', 'DayOfWeek', 'BarNum', 'BarDate',
            'DateBars', 'BarsLeft', 'EndOfWeek', 'EndOfYear'
        ]
        for ident in expected:
            assert ident in cal_ids, f"Missing calendar identifier: {ident}"
            assert cal_ids[ident], f"Empty description for {ident}"


class TestPositionIdentifiers:
    """Test position-related identifiers (exit expressions)."""
    
    def test_bars_held_no_warning(self):
        """bars_held should not produce warnings in exit expressions."""
        result = validate_expression("bars_held >= 5")
        assert result.valid
        assert not any("bars_held" in w.message for w in result.warnings)
    
    def test_fill_price_no_warning(self):
        """fill_price should not produce warnings in exit expressions."""
        result = validate_expression("C > fill_price * 1.1")  # 10% profit
        assert result.valid
        assert not any("fill_price" in w.message for w in result.warnings)
    
    def test_position_identifiers_defined(self):
        """All position identifiers should be defined with descriptions."""
        pos_ids = get_position_identifiers()
        assert 'bars_held' in pos_ids
        assert 'fill_price' in pos_ids
        assert pos_ids['bars_held']
        assert pos_ids['fill_price']


class TestStrategyLibraryExpressions:
    """Test expressions used in strategy library examples validate cleanly."""
    
    def test_balanced_allocation_entry(self):
        """Test balanced allocation entry expression."""
        result = validate_expression("EndOfMonth == 1")
        assert result.valid
        assert len(result.warnings) == 0
    
    def test_breakout_trailing_stop_entry(self):
        """Test breakout entry expression."""
        result = validate_expression("C > HHV(H, 20)[1]")
        assert result.valid
        # HHV is a function, should be detected
        assert 'HHV' in result.detected_functions
    
    def test_breakout_trailing_stop_exit(self):
        """Test breakout exit expression with bars_held."""
        result = validate_expression("(C < HHV(C, bars_held+1) - 2 * atr_14) | (bars_held >= 60)")
        assert result.valid
        # bars_held should not cause warnings
        assert not any("bars_held" in w.message for w in result.warnings)
    
    def test_mean_reversion_entry(self):
        """Test mean reversion entry expression."""
        result = validate_expression("(rsi_14 < 30) & (C < ma_20)")
        assert result.valid
        assert 'rsi_14' in result.detected_indicators
        assert 'ma_20' in result.detected_indicators


class TestAutocompleteCalendar:
    """Test autocomplete includes calendar identifiers."""
    
    def test_endof_completions(self):
        """Test EndOf* completions."""
        completions = get_expression_completions("endo")
        labels = [c['label'] for c in completions]
        assert 'EndOfMonth' in labels
        assert 'EndOfQuarter' in labels
    
    def test_bars_completions(self):
        """Test bars_held completion."""
        completions = get_expression_completions("bars")
        labels = [c['label'] for c in completions]
        assert 'bars_held' in labels

    def test_session_completions(self):
        completions = get_expression_completions("sess")
        labels = [c["label"] for c in completions]
        assert "SessionOpen" in labels
        assert "SessionHigh" in labels
