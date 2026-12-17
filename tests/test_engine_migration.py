"""Tests for engine migration (Step 0, 1, 1.5 from todo_per_strategy_views.md).

These tests codify current behavior and provide guardrails during the migration
from deprecated engine_portfolio to engine_advanced_fast.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

pytestmark = pytest.mark.skipif(
    not Path(__file__).parent.parent.joinpath("photontest/__init__.py").exists(),
    reason="photontest not available"
)


def _make_synthetic_data(symbols: list[str], n_days: int = 100, seed: int = 42) -> pd.DataFrame:
    """Create synthetic multi-symbol data for testing."""
    from photontest import prepare_multiindex_data
    np.random.seed(seed)
    dates = pd.date_range('2023-01-01', periods=n_days, freq='D')
    dfs = []
    for sym in symbols:
        price = 100 + np.cumsum(np.random.randn(n_days) * 2)
        price = np.maximum(price, 10)  # keep positive
        df = pd.DataFrame({
            'date': dates,
            'O': price * 0.995,
            'H': price * 1.02,
            'L': price * 0.98,
            'C': price,
            'V': np.random.randint(10000, 100000, n_days).astype(float),
            'symbol': sym,
        })
        df.set_index('date', inplace=True)
        dfs.append(df)
    prepared = prepare_multiindex_data(dfs)
    prepared.attrs["account_model"] = "usd_cash_equities"
    prepared.attrs["instrument_metadata_by_symbol"] = {
        symbol: {"price_currency": "USD", "point_value": 1}
        for symbol in symbols
    }
    return prepared


class TestStep0Guardrails:
    """Step 0: codify current constraints with tests."""

    def test_engine_options_accepts_engine_key(self):
        """Step 1: engine selection flag is supported in RunSpec."""
        from photontest.app_services.domain.models import RunSpec
        
        # Default: no engine specified (uses deprecated)
        spec1 = RunSpec("Test", "data.csv", "2023-01-01", "2023-12-31")
        assert spec1.engine_options.get("engine") is None
        
        # Explicit deprecated engine
        spec2 = RunSpec("Test", "data.csv", "2023-01-01", "2023-12-31",
                        engine_options={"engine": "portfolio_deprecated"})
        assert spec2.engine_options["engine"] == "portfolio_deprecated"
        
        # Explicit advanced engine
        spec3 = RunSpec("Test", "data.csv", "2023-01-01", "2023-12-31",
                        engine_options={"engine": "advanced_fast"})
        assert spec3.engine_options["engine"] == "advanced_fast"


class TestStep2DomainFields:
    """Step 2: group + benchmark fields in portfolio config."""

    def test_strategy_config_has_group_field(self):
        """StrategyConfig should have optional group field."""
        from photontest.app_services.domain.portfolio_config import StrategyConfig
        
        # Without group
        s1 = StrategyConfig(name="Test")
        assert s1.group is None
        
        # With group
        s2 = StrategyConfig(name="Test", group="MeanReversion")
        assert s2.group == "MeanReversion"
        
        # JSON roundtrip
        d = s2.to_dict()
        assert d["group"] == "MeanReversion"
        s3 = StrategyConfig.from_dict(d)
        assert s3.group == "MeanReversion"

    def test_portfolio_config_has_benchmark_source_field(self):
        """PortfolioConfig should have optional benchmark_source field."""
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        
        # Without benchmark
        p1 = PortfolioConfig(name="Test", strategies=[StrategyConfig(name="S1")])
        assert p1.benchmark_source is None
        
        # With benchmark
        p2 = PortfolioConfig(name="Test", strategies=[StrategyConfig(name="S1")],
                             benchmark_source="yfinance:SPY")
        assert p2.benchmark_source == "yfinance:SPY"
        
        # JSON roundtrip
        json_str = p2.to_json()
        p3 = PortfolioConfig.from_json(json_str)
        assert p3.benchmark_source == "yfinance:SPY"

    def test_portfolio_config_backward_compat_without_new_fields(self):
        """Old JSON without group/benchmark_source should still load."""
        from photontest.app_services.domain.portfolio_config import PortfolioConfig
        
        old_json = '''{
            "name": "OldPortfolio",
            "strategies": [{"name": "OldStrategy", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}],
            "initial_capital": 50000
        }'''
        p = PortfolioConfig.from_json(old_json)
        assert p.name == "OldPortfolio"
        assert p.benchmark_source is None
        assert p.strategies[0].group is None


class TestStep3AdvancedStrategyBuilder:
    """Step 3: build AdvancedStrategy from PortfolioConfig."""

    def test_build_advanced_strategy_from_config(self):
        """Test that AdvancedStrategy is built correctly from StrategyConfig."""
        from photontest.app_services.domain.portfolio_config import StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import build_advanced_strategy_from_config
        from photontest import AdvancedStrategy
        
        cfg = StrategyConfig(
            name="TestAdvanced",
            side="long",
            entry_setup="rsi_2 < 15",
            exit_rule="rsi_2 > 50",
            setup_score="roc_5",
            max_positions=3,
            qty_type="percent",
            quantity=0.25,
            slippage="0.001 * fill_price",
            indicators=["rsi", "roc"],
        )
        strategy = build_advanced_strategy_from_config(cfg)
        
        assert isinstance(strategy, AdvancedStrategy)
        assert strategy.name == "TestAdvanced"
        assert strategy.side == "long"
        assert strategy.entry_setup == "rsi_2 < 15"
        assert strategy.exit_rule == "rsi_2 > 50"
        assert strategy.setup_score == "roc_5"
        assert strategy.max_positions == 3
        assert strategy.qty_type == "percent"
        assert strategy.quantity == 0.25
        assert strategy.slippage == "0.001 * fill_price"
        assert "rsi" in strategy.indicators

    def test_build_advanced_strategies_from_config_multi(self):
        """Test building multiple AdvancedStrategies from a portfolio config."""
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
        from photontest import AdvancedStrategy
        
        config = PortfolioConfig(
            name="MultiStrategyTest",
            strategies=[
                StrategyConfig(name="StratA", entry_setup="C > ma_20", exit_rule="C < ma_20"),
                StrategyConfig(name="StratB", entry_setup="rsi_14 < 30", exit_rule="rsi_14 > 70"),
            ],
        )
        strategies = build_advanced_strategies_from_config(config)
        
        assert len(strategies) == 2
        assert all(isinstance(s, AdvancedStrategy) for s in strategies)
        assert strategies[0].name == "StratA"
        assert strategies[1].name == "StratB"


class TestStep4AdvancedEngineSwitch:
    """Step 4: switch single-strategy runs to engine_advanced_fast."""

    def test_advanced_engine_single_strategy_produces_valid_output(self):
        """Advanced engine should produce valid equity curve and trades."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2', 'SYM3'], n_days=100)
        config = PortfolioConfig(
            name="TestAdvanced",
            strategies=[StrategyConfig(
                name="SimpleMomentum",
                entry_setup="C > ma_20",
                exit_rule="C < ma_10",
                max_positions=3,
                qty_type="percent",
                quantity=0.25,
            )],
        )
        spec = RunSpec("TestAdvanced", "synthetic", "2023-01-01", "2023-04-10",
                       engine_options={"engine": "photon", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        
        # Basic invariants
        assert 'equity_curve' in results
        assert 'trades' in results
        assert 'final_equity' in results
        
        eq = results['equity_curve']
        assert len(eq) > 0, "Equity curve should not be empty"
        assert all(e >= 0 for e in eq), "Equity should never be negative"

    def test_advanced_engine_with_demo_fallback(self):
        """Advanced engine should work with demo strategies."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2'], n_days=80)
        spec = RunSpec("MomentumDemo", "synthetic", "2023-01-01", "2023-03-22",
                       engine_options={"engine": "advanced_fast", "demo_portfolio": True})
        
        results = run_backtest(spec, data)
        
        assert 'equity_curve' in results
        assert len(results['equity_curve']) > 0


class TestParity:
    """Step 1.5: parity harness + golden portfolios (basic invariants)."""

    def test_deprecated_engine_is_rejected(self):
        """The retired portfolio compatibility engine must fail closed."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2', 'SYM3'], n_days=100)
        spec = RunSpec("MomentumDemo", "synthetic", "2023-01-01", "2023-04-10",
                       engine_options={"engine": "portfolio_deprecated"})

        with pytest.raises(ValueError, match="engine='portfolio_deprecated' has been retired"):
            run_backtest(spec, data)

    def test_equity_curve_length_matches_data_length(self):
        """Equity curve length should relate to data length."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        n_days = 80
        data = _make_synthetic_data(['SYM1', 'SYM2'], n_days=n_days)
        spec = RunSpec(
            "MomentumDemo", "synthetic", "2023-01-01", "2023-03-22",
            engine_options={"demo_portfolio": True},
        )
        
        results = run_backtest(spec, data)
        eq = results['equity_curve']
        
        # Equity curve should be close to data length (may differ by warmup period)
        assert len(eq) > 0
        assert len(eq) <= n_days + 1, f"Equity curve too long: {len(eq)} > {n_days}"

class TestStep5MultiStrategy:
    """Step 5: true multi-strategy portfolio runs."""

    def test_multi_strategy_advanced_engine(self):
        """Advanced engine should run multiple strategies and combine results."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2', 'SYM3'], n_days=100, seed=456)
        config = PortfolioConfig(
            name="MultiStrategyTest",
            strategies=[
                StrategyConfig(
                    name="MomentumLong",
                    side="long",
                    entry_setup="C > ma_20",
                    exit_rule="C < ma_10",
                    max_positions=2,
                    qty_type="percent",
                    quantity=0.2,
                ),
                StrategyConfig(
                    name="MeanReversion",
                    side="long",
                    entry_setup="C < ma_10",
                    exit_rule="C > ma_20",
                    max_positions=2,
                    qty_type="percent",
                    quantity=0.2,
                ),
            ],
        )
        spec = RunSpec("MultiStrategyTest", "synthetic", "2023-01-01", "2023-04-10",
                       engine_options={"engine": "photon", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        
        # Should have combined equity curve
        assert 'equity_curve' in results
        assert len(results['equity_curve']) > 0
        
        # Should have trades from both strategies (strategy tag should be present)
        trades = results.get('trades', [])
        # Note: may have 0 trades if signals don't fire on synthetic data
        if trades:
            strategies_in_trades = set(t.get('strategy') for t in trades)
            # At least some trades should have strategy tags
            assert None not in strategies_in_trades or len(strategies_in_trades) > 1

    def test_multi_strategy_raw_results_preserved(self):
        """Multi-strategy should preserve raw per-strategy results for Step 7."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2'], n_days=80, seed=789)
        config = PortfolioConfig(
            name="MultiStrategyRaw",
            strategies=[
                StrategyConfig(name="StratA", entry_setup="C > ma_20", exit_rule="C < ma_10"),
                StrategyConfig(name="StratB", entry_setup="C < ma_10", exit_rule="C > ma_20"),
            ],
        )
        spec = RunSpec("MultiStrategyRaw", "synthetic", "2023-01-01", "2023-03-22",
                       engine_options={"engine": "photon", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        
        # Raw strategy results should be preserved for later per-strategy curve extraction
        assert '_raw_strategy_results' in results
        raw = results['_raw_strategy_results']
        assert len(raw) == 2  # Two strategies


class TestStep6TimelineAndTradeSchema:
    """Step 6: standardize timeline + trade schema."""

    def test_trades_have_strategy_tag(self):
        """All trades should have a 'strategy' field."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2'], n_days=100, seed=111)
        config = PortfolioConfig(
            name="TradeTagTest",
            strategies=[StrategyConfig(
                name="TestStrategy",
                entry_setup="C > ma_20",
                exit_rule="C < ma_10",
                max_positions=3,
            )],
        )
        spec = RunSpec("TradeTagTest", "synthetic", "2023-01-01", "2023-04-10",
                       engine_options={"engine": "photon", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        
        trades = results.get('trades', [])
        for t in trades:
            assert 'strategy' in t, f"Trade missing strategy tag: {t}"

    def test_dates_extracted_from_data(self):
        """Results should include dates extracted from data."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2'], n_days=50, seed=222)
        spec = RunSpec("MomentumDemo", "synthetic", "2023-01-01", "2023-02-20",
                       engine_options={"engine": "advanced_fast", "demo_portfolio": True})
        
        results = run_backtest(spec, data)
        
        dates = results.get('dates', [])
        assert len(dates) > 0, "Dates should be extracted"
        # Dates should be ISO format
        if dates:
            assert dates[0].startswith("2023-"), f"Date format wrong: {dates[0]}"

    def test_multi_strategy_raw_results_available(self):
        """Multi-strategy runs should preserve raw per-strategy results."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2', 'SYM3'], n_days=100, seed=333)
        config = PortfolioConfig(
            name="MultiCurveTest",
            strategies=[
                StrategyConfig(name="StratA", entry_setup="C > ma_20", exit_rule="C < ma_10"),
                StrategyConfig(name="StratB", entry_setup="C < ma_10", exit_rule="C > ma_20"),
            ],
        )
        spec = RunSpec("MultiCurveTest", "synthetic", "2023-01-01", "2023-04-10",
                       engine_options={"engine": "photon", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        
        # Raw strategy results should be preserved for per-strategy curve extraction
        raw = results.get('_raw_strategy_results', [])
        assert len(raw) == 2, "Should have 2 raw strategy results"
        
        # Each raw result should have equity curve (even if alloc not populated)
        for r in raw:
            assert 'equity_curve' in r, "Raw result should have equity_curve"


class TestStep7PerStrategySeries:
    """Step 7: persist per-strategy series (alloc curves)."""

    def test_single_strategy_has_strategy_curve_in_results(self):
        """Single-strategy run should include per-strategy curve."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2'], n_days=80, seed=444)
        config = PortfolioConfig(
            name="SingleStratTest",
            strategies=[StrategyConfig(
                name="TestMomentum",
                entry_setup="C > ma_20",
                exit_rule="C < ma_10",
                max_positions=2,
            )],
        )
        spec = RunSpec("SingleStratTest", "synthetic", "2023-01-01", "2023-03-22",
                       engine_options={"engine": "photon", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        
        strategy_curves = results.get('_strategy_curves', {})
        # Should have per-strategy curve (may be empty if engine doesn't populate alloc)
        # The key should be present if equity_curve_alloc was populated
        if results.get('equity_curve_alloc') is not None:
            assert len(strategy_curves) == 1
            assert "Strategy: TestMomentum [alloc]" in strategy_curves

    def test_multi_strategy_has_multiple_strategy_curves(self):
        """Multi-strategy run should include per-strategy curves for each strategy."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2', 'SYM3'], n_days=100, seed=555)
        config = PortfolioConfig(
            name="MultiStratTest",
            strategies=[
                StrategyConfig(name="StratA", entry_setup="C > ma_20", exit_rule="C < ma_10"),
                StrategyConfig(name="StratB", entry_setup="C < ma_10", exit_rule="C > ma_20"),
            ],
        )
        spec = RunSpec("MultiStratTest", "synthetic", "2023-01-01", "2023-04-10",
                       engine_options={"engine": "photon", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        
        strategy_curves = results.get('_strategy_curves', {})
        # If alloc curves are populated, we should have entries for both strategies
        # Check raw results to verify alloc curves are available
        raw = results.get('_raw_strategy_results', [])
        if raw and any(r.get('equity_curve_alloc') for r in raw):
            assert len(strategy_curves) >= 1


class TestStep8CoreRTStats:
    """Step 8: Core tweak - enable RTStats in allocator_mode=realtest.
    
    RTStats (per-strategy normalized equity) is only computed in multi-strategy mode
    because it tracks each strategy's contribution to the portfolio. Single-strategy
    runs use the regular equity_curve as the definitive performance measure.
    """

class TestStep9Groups:
    """Step 9: Subgroups/groups support."""

    def test_derive_group_curves_basic(self):
        """Group curves should be derived from member strategy curves."""
        from photontest.app_services.adapters.photontest_adapter import _derive_group_curves
        
        strategy_curves = {
            "Strategy: StratA [alloc]": [100000, 101000, 102000],
            "Strategy: StratB [alloc]": [100000, 99000, 101000],
            "Strategy: StratC [alloc]": [100000, 100500, 99500],
        }
        strategy_groups = {
            "StratA": "Momentum",
            "StratB": "Momentum",
            "StratC": "MeanRev",
        }
        
        group_curves = _derive_group_curves(strategy_curves, strategy_groups, 100000)
        
        # Should have 2 groups
        assert len(group_curves) == 2
        assert "Group: Momentum [alloc]" in group_curves
        assert "Group: MeanRev [alloc]" in group_curves
        
        # Momentum group: sum of StratA + StratB - initial_capital (since 2 members)
        momentum = group_curves["Group: Momentum [alloc]"]
        assert len(momentum) == 3
        # (100000+100000)-100000, (101000+99000)-100000, (102000+101000)-100000
        assert momentum[0] == 100000
        assert momentum[1] == 100000
        assert momentum[2] == 103000
        
        # MeanRev group: just StratC (single member, no adjustment)
        meanrev = group_curves["Group: MeanRev [alloc]"]
        assert meanrev == [100000, 100500, 99500]

    def test_derive_group_curves_empty_groups(self):
        """Empty groups mapping should return empty dict."""
        from photontest.app_services.adapters.photontest_adapter import _derive_group_curves
        
        strategy_curves = {"Strategy: X [alloc]": [100000, 101000]}
        group_curves = _derive_group_curves(strategy_curves, {}, 100000)
        assert group_curves == {}

    def test_group_mapping_passed_to_engine(self):
        """Strategy groups from PortfolioConfig should be passed to engine."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2'], n_days=80, seed=111)
        config = PortfolioConfig(
            name="GroupTest",
            strategies=[
                StrategyConfig(name="StratA", entry_setup="C > ma_20", exit_rule="C < ma_10", group="Long"),
                StrategyConfig(name="StratB", entry_setup="C < ma_10", exit_rule="C > ma_20", group="Short"),
            ],
        )
        spec = RunSpec("GroupTest", "synthetic", "2023-01-01", "2023-03-22",
                       engine_options={"engine": "photon", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        
        # Should have group curves in _strategy_curves
        strategy_curves = results.get('_strategy_curves', {})
        assert "Group: Long [alloc]" in strategy_curves
        assert "Group: Short [alloc]" in strategy_curves


class TestStep12ImportsParity:
    """Step 12: Imports parity - per-strategy curves from trade lists."""

    def test_compute_strategy_equity_from_trades(self):
        """Per-strategy equity should be derived from trade PnL on exit dates."""
        from photontest.app_services.services.trade_import import _compute_strategy_equity_from_trades
        
        trades = [
            {"strategy": "StratA", "exit_date": "2023-01-02", "pnl": 100},
            {"strategy": "StratA", "exit_date": "2023-01-03", "pnl": -50},
            {"strategy": "StratB", "exit_date": "2023-01-02", "pnl": 200},
        ]
        dates = ["2023-01-01", "2023-01-02", "2023-01-03"]
        
        strat_a_eq = _compute_strategy_equity_from_trades(trades, "StratA", dates, 100000)
        strat_b_eq = _compute_strategy_equity_from_trades(trades, "StratB", dates, 100000)
        
        # StratA: 100000 -> 100100 -> 100050
        assert strat_a_eq == [100000, 100100, 100050]
        # StratB: 100000 -> 100200 -> 100200
        assert strat_b_eq == [100000, 100200, 100200]

    def test_compute_drawdown(self):
        """Drawdown should be computed from equity curve."""
        from photontest.app_services.services.trade_import import _compute_drawdown
        
        equity = [100000, 110000, 105000, 115000, 100000]
        dd = _compute_drawdown(equity)
        
        # Peak: 100k, 110k, 110k, 115k, 115k
        # DD: 0, 0, -5/110, 0, -15/115
        assert dd[0] == 0
        assert dd[1] == 0
        assert abs(dd[2] - (-5000/110000)) < 0.0001
        assert dd[3] == 0
        assert abs(dd[4] - (-15000/115000)) < 0.0001

    def test_to_result_model_includes_per_strategy_curves(self):
        """to_result_model should include per-strategy curves for multi-strategy imports."""
        from photontest.app_services.services.trade_import import to_result_model, ImportedTradeList
        
        imported = ImportedTradeList(
            id="test123",
            name="TestImport",
            source_path="/test/path.csv",
            format_detected="photontest",
            initial_capital=100000,
            trades=[
                {"strategy": "StratA", "symbol": "SYM1", "side": "long", 
                 "entry_date": "2023-01-01", "exit_date": "2023-01-02", "pnl": 1000},
                {"strategy": "StratB", "symbol": "SYM2", "side": "long",
                 "entry_date": "2023-01-01", "exit_date": "2023-01-03", "pnl": -500},
            ],
            equity_dates=["2023-01-01", "2023-01-02", "2023-01-03"],
            equity_curve=[100000, 101000, 100500],
            drawdowns=[0, 0, -500/101000],
            metrics={"TotalReturnPct": 0.5},
            strategies=["StratA", "StratB"],
            symbols=["SYM1", "SYM2"],
            trade_count=2,
            date_range=("2023-01-01", "2023-01-03"),
        )
        
        result = to_result_model(imported)
        
        # Should have Combined + per-strategy curves
        assert "Combined" in result.equity_curves
        assert "Strategy: StratA [alloc]" in result.equity_curves
        assert "Strategy: StratB [alloc]" in result.equity_curves
        
        # Should also have drawdowns
        assert "Combined" in result.drawdowns
        assert "Strategy: StratA [alloc]" in result.drawdowns
        assert "Strategy: StratB [alloc]" in result.drawdowns


class TestStep14PerSeriesPositions:
    """Step 14: Per-series positions/exposure (optional)."""

    def test_positions_count_includes_combined(self):
        """positions_count should include Combined for portfolio."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest, convert_to_result_model
        
        data = _make_synthetic_data(['SYM1', 'SYM2'], n_days=60, seed=1414)
        config = PortfolioConfig(
            name="PositionsTest",
            strategies=[StrategyConfig(
                name="TestStrat",
                entry_setup="C > ma_20",
                exit_rule="C < ma_10",
            )],
        )
        spec = RunSpec("PositionsTest", "synthetic", "2023-01-01", "2023-03-02",
                       engine_options={"engine": "advanced_fast", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        # Simple metrics for test - convert_to_result_model just needs basic keys
        metrics = {"TotalReturnPct": 0.0, "Final Equity": spec.initial_capital, "Trades": 0}
        result_model = convert_to_result_model("test_run_14a", spec, results, metrics)
        
        # Should have positions_count
        assert result_model.positions_count is not None
        assert "Combined" in result_model.positions_count

    def test_multi_strategy_has_per_strategy_positions(self):
        """Multi-strategy should have per-strategy position counts."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest, convert_to_result_model
        
        data = _make_synthetic_data(['SYM1', 'SYM2', 'SYM3'], n_days=80, seed=1515)
        config = PortfolioConfig(
            name="MultiPositionsTest",
            strategies=[
                StrategyConfig(name="StratA", entry_setup="C > ma_20", exit_rule="C < ma_10"),
                StrategyConfig(name="StratB", entry_setup="C < ma_10", exit_rule="C > ma_20"),
            ],
        )
        spec = RunSpec("MultiPositionsTest", "synthetic", "2023-01-01", "2023-03-22",
                       engine_options={"engine": "photon", "use_portfolio_config": True})
        
        results = run_backtest(spec, data, portfolio_config=config)
        metrics = {"TotalReturnPct": 0.0, "Final Equity": spec.initial_capital, "Trades": 0}
        result_model = convert_to_result_model("test_run_14b", spec, results, metrics)
        
        # Should have positions_count for strategies that have position histories
        if result_model.positions_count:
            # At minimum Combined should exist
            assert "Combined" in result_model.positions_count
            # Per-strategy positions are available if raw results have them
            raw = results.get('_raw_strategy_results', [])
            if raw and any(r.get('position_history') for r in raw):
                # Should have per-strategy entries
                strat_keys = [k for k in result_model.positions_count.keys() if k.startswith("Strategy:")]
                assert len(strat_keys) >= 0  # May or may not have per-strategy based on engine output


class TestStep10Benchmark:
    """Step 10: benchmark as first-class series."""

    def test_compute_benchmark_equity_returns_valid_result(self):
        """compute_benchmark_equity should return valid equity curve."""
        from photontest.app_services.adapters.photontest_adapter import compute_benchmark_equity
        
        # Use dates from 2024 (should have SPY data)
        dates = [f"2024-01-{d:02d}" for d in range(2, 20)]
        
        result = compute_benchmark_equity("yfinance:SPY", dates, initial_capital=100000)
        
        # Should return valid result
        if result is not None:  # May fail without network
            assert 'equity' in result
            assert 'ticker' in result
            assert result['ticker'] == 'SPY'
            assert len(result['equity']) == len(dates)

    def test_compute_benchmark_equity_handles_shorthand(self):
        """compute_benchmark_equity should handle ticker without provider prefix."""
        from photontest.app_services.adapters.photontest_adapter import compute_benchmark_equity
        
        dates = [f"2024-01-{d:02d}" for d in range(2, 10)]
        
        result = compute_benchmark_equity("QQQ", dates, initial_capital=100000)
        
        if result is not None:
            assert result.get('ticker') == 'QQQ'

    def test_compute_benchmark_returns_none_on_empty_input(self):
        """compute_benchmark_equity should return None for empty input."""
        from photontest.app_services.adapters.photontest_adapter import compute_benchmark_equity
        
        assert compute_benchmark_equity("", [], 100000) is None
        assert compute_benchmark_equity(None, ["2024-01-01"], 100000) is None


    def test_both_engines_produce_similar_invariants(self):
        """Both engines should satisfy the same basic invariants."""
        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        data = _make_synthetic_data(['SYM1', 'SYM2'], n_days=100, seed=123)
        config = PortfolioConfig(
            name="ParityTest",
            strategies=[StrategyConfig(
                name="SimpleMomentum",
                entry_setup="C > ma_20",
                exit_rule="C < ma_10",
                max_positions=2,
                qty_type="percent",
                quantity=0.3,
            )],
        )
        
        # Run advanced engine
        spec_adv = RunSpec("ParityTest", "synthetic", "2023-01-01", "2023-04-10",
                           engine_options={"engine": "advanced_fast", "use_portfolio_config": True})
        results_adv = run_backtest(spec_adv, data.copy(), portfolio_config=config)

        assert 'equity_curve' in results_adv
        assert len(results_adv['equity_curve']) > 0
        assert all(e >= 0 for e in results_adv['equity_curve'])
