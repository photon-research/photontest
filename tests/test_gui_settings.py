"""Tests for the metric catalog and metric formatting."""
from photontest.app_services.domain.settings import ALL_METRICS, format_metric_value


class TestAllMetrics:
    def test_all_metrics_defined(self):
        assert len(ALL_METRICS) > 20
        
        # Check required fields
        for key, meta in ALL_METRICS.items():
            assert "label" in meta
            assert "category" in meta
            assert "format" in meta


class TestFormatMetricValue:
    def test_alias_format(self):
        assert format_metric_value("Win Rate", 0.6) == "60.00%"

    def test_pct_decimal_format(self):
        # CAGR is pct_decimal - 0.15 should become 15.00%
        result = format_metric_value("CAGR", 0.15)
        assert result == "15.00%"
    
    def test_pct_already_format(self):
        # MaxDD is pct_already - 15.5 stays 15.50%
        result = format_metric_value("MaxDD", 15.5)
        assert result == "15.50%"
    
    def test_dollar_format(self):
        result = format_metric_value("NetProfit", 10000)
        assert "$" in result
        assert "10" in result or "10.0K" in result
    
    def test_dollar_format_large(self):
        result = format_metric_value("NetProfit", 1500000)
        assert "$1.50M" == result
    
    def test_int_format(self):
        result = format_metric_value("Trades", 150)
        assert result == "150"
    
    def test_ratio_format(self):
        result = format_metric_value("Sharpe", 1.234)
        assert result == "1.23"
    
    def test_none_value(self):
        result = format_metric_value("CAGR", None)
        assert result == "-"
    
    def test_nan_value(self):
        result = format_metric_value("Sharpe", float('nan'))
        assert result == "-"
    
    def test_inf_value(self):
        result = format_metric_value("ProfitFactor", float('inf'))
        assert result == "∞"


class TestGetMetricColorHint:
    def test_positive_sharpe(self):
        from photontest.app_services.domain.settings import get_metric_color_hint
        assert get_metric_color_hint("Sharpe", 1.5) == "positive"
    
    def test_negative_sharpe(self):
        from photontest.app_services.domain.settings import get_metric_color_hint
        assert get_metric_color_hint("Sharpe", -0.5) == "negative"
    
    def test_maxdd_is_negative_color(self):
        from photontest.app_services.domain.settings import get_metric_color_hint
        # MaxDD is "inverted" - any non-zero value shows as negative color
        assert get_metric_color_hint("MaxDD", 15.5) == "negative"
    
    def test_zero_is_neutral(self):
        from photontest.app_services.domain.settings import get_metric_color_hint
        assert get_metric_color_hint("Sharpe", 0) == "neutral"
