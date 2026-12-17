# PhotonTest Charts Module

## Overview

The PhotonTest Charts Module provides comprehensive interactive visualization capabilities for backtesting analysis using Plotly. It offers professional-grade charts for strategies, portfolios, and sub-portfolios with seamless integration into Jupyter notebooks, Python scripts, and web applications.

## Features

### ✅ Complete Implementation
- **Interactive Plotly Charts**: Professional, web-ready visualizations
- **Multi-Level Analysis**: Individual strategies, sub-portfolios, and full portfolios
- **Comprehensive Coverage**: Equity curves, drawdowns, returns, trades, risk analysis
- **Dashboard Integration**: Combined multi-chart performance dashboards
- **Engine Compatibility**: Works with all PhotonTest engines
- **Environment Flexible**: Jupyter, Python interactive, and web-app ready

### Chart Categories

#### 1. **Equity Curve Analysis**
- **Standard Equity Charts**: Equity curve with drawdown overlay
- **Multi-Strategy Comparison**: Normalized performance comparison
- **Rolling Performance**: Rolling metrics with configurable windows
- **Benchmark Comparison**: Strategy vs benchmark visualization

#### 2. **Drawdown Analysis**
- **Comprehensive Drawdown**: Equity peaks, underwater chart, duration analysis
- **Underwater Charts**: Focused drawdown period visualization
- **Drawdown Distribution**: Histogram and statistical analysis
- **Rolling Drawdown**: Time-varying maximum drawdown analysis

#### 3. **Returns Analysis**
- **Returns Distribution**: Histogram with normal overlay and Q-Q plots
- **Rolling Metrics**: Rolling Sharpe, volatility, skewness, kurtosis
- **Monthly Heatmaps**: Calendar-based returns visualization
- **Correlation Analysis**: Multi-strategy correlation matrices

#### 4. **Trade Analysis**
- **P&L Distribution**: Trade-level profit/loss analysis
- **Trade Sequence**: Cumulative P&L and win/loss streaks
- **Trade Timing**: Duration vs P&L, entry timing analysis
- **Win/Loss Comparison**: Separate analysis of profitable vs losing trades

#### 5. **Risk Analysis**
- **Risk Metrics Dashboard**: Sharpe, Sortino, VaR, volatility
- **VaR Analysis**: Value at Risk visualization
- **Volatility Analysis**: Rolling and cone analysis
- **Risk Attribution**: Component risk breakdown

#### 6. **Portfolio Charts**
- **Strategy Comparison**: Multi-strategy performance metrics
- **Combined Equity Curves**: Portfolio-level visualization
- **Correlation Matrices**: Strategy interdependence analysis
- **Risk Contribution**: Portfolio risk attribution

#### 7. **Performance Dashboards**
- **Comprehensive Dashboard**: All-in-one performance overview
- **Customizable Layout**: Configurable chart combinations
- **Key Metrics Display**: Integrated performance statistics
- **Interactive Elements**: Hover details and zoom capabilities

## Usage

### Basic Usage

```python
import photontest as pt

# Run a DSL strategy on the Photon V3 engine
results = pt.run_backtest_advanced_fast(strategy, df, initial_capital=100_000.0)

# Create individual charts
equity_fig = pt.create_equity_chart(results)
drawdown_fig = pt.create_drawdown_chart(results)
returns_fig = pt.create_returns_chart(results)
trade_fig = pt.create_trade_chart(results)

# Display in Jupyter
equity_fig.show()

# Save to HTML
equity_fig.write_html('equity_analysis.html')
```

### Dashboard Creation

```python
# Create comprehensive dashboard
dashboard = pt.create_dashboard(results, width=1400, height=1000)
dashboard.show()

# With custom metrics
metrics = pt.calculate_metrics(results)
dashboard = pt.create_dashboard(results, metrics, title='Custom Analysis')
```

### Portfolio Analysis

```python
# Multiple strategies
strategy_results = [results1, results2, results3]

# Portfolio comparison
portfolio_fig = pt.create_portfolio_chart(strategy_results)
portfolio_fig.show()

# Individual strategy analysis
for i, results in enumerate(strategy_results):
    fig = pt.create_equity_chart(results, title=f'Strategy {i+1}')
    fig.write_html(f'strategy_{i+1}.html')
```

### Advanced Usage

```python
from photontest.charts import EquityCurveChart, DrawdownChart, ChartTheme

# Custom theme
theme = ChartTheme.professional_theme()
chart = EquityCurveChart(theme=theme)

# Advanced equity chart with benchmark
fig = chart.create(results, benchmark=benchmark_results)

# Rolling performance analysis
rolling_fig = chart.create_rolling_performance(results, window=126)  # 6-month window

# Drawdown analysis
drawdown_chart = DrawdownChart(theme=theme)
underwater_fig = drawdown_chart.create_underwater_chart(results)
distribution_fig = drawdown_chart.create_drawdown_distribution(results)
```

## Architecture

```
photontest/charts/
├── __init__.py              # Public API and convenience functions
├── core.py                  # Base ChartEngine and ChartTheme classes
├── equity_curves.py         # Equity curve and performance charts
├── drawdown_analysis.py     # Drawdown and underwater charts
├── returns_analysis.py      # Returns distribution and analysis
├── trade_analysis.py        # Trade-level analysis charts
├── risk_analysis.py         # Risk metrics and analysis charts
├── portfolio_charts.py      # Portfolio comparison and attribution
└── dashboard.py             # Comprehensive dashboard creation
```

### Design Principles

1. **Plotly-First**: Interactive, web-ready visualizations
2. **Modular Design**: Independent chart types with consistent API
3. **Theme Support**: Professional styling with customizable themes
4. **Performance Optimized**: Efficient data processing and rendering
5. **Integration Ready**: Seamless metrics module integration

## Chart Types Reference

### Equity Curve Charts
- `create_equity_chart(results, metrics=None, benchmark=None, **kwargs)`
- `EquityCurveChart.create_multi_strategy(strategy_results, **kwargs)`
- `EquityCurveChart.create_rolling_performance(results, window=252, **kwargs)`

### Drawdown Charts
- `create_drawdown_chart(results, metrics=None, **kwargs)`
- `DrawdownChart.create_underwater_chart(results, **kwargs)`
- `DrawdownChart.create_drawdown_distribution(results, **kwargs)`
- `DrawdownChart.create_rolling_drawdown(results, window=252, **kwargs)`

### Returns Charts
- `create_returns_chart(results, metrics=None, **kwargs)`
- `ReturnsChart.create_returns_distribution(results, **kwargs)`
- `ReturnsChart.create_rolling_metrics(results, window=252, **kwargs)`
- `ReturnsChart.create_monthly_returns_heatmap(results, **kwargs)`
- `ReturnsChart.create_correlation_analysis(strategy_results, **kwargs)`

### Trade Charts
- `create_trade_chart(results, metrics=None, **kwargs)`
- `TradeChart.create_pnl_distribution(results, **kwargs)`
- `TradeChart.create_trade_sequence(results, **kwargs)`
- `TradeChart.create_trade_timing(results, **kwargs)`

### Dashboard
- `create_dashboard(results, metrics=None, **kwargs)`

### Portfolio Charts
- `create_portfolio_chart(portfolio_results, portfolio_metrics=None, **kwargs)`

## Theming and Customization

```python
from photontest.charts import ChartTheme

# Built-in themes
default_theme = ChartTheme()
dark_theme = ChartTheme.dark_theme()
professional_theme = ChartTheme.professional_theme()

# Custom theme
custom_theme = ChartTheme(
    primary_color='#003f5c',
    success_color='#2ca02c',
    danger_color='#d62728',
    font_family='Helvetica',
    default_width=1000,
    default_height=600
)

# Use with charts
from photontest.charts import EquityCurveChart
chart = EquityCurveChart(theme=custom_theme)
fig = chart.create(results)
```

## Integration with Metrics Module

The charts module seamlessly integrates with the metrics module:

```python
# Automatic metrics calculation
fig = pt.create_equity_chart(results)  # Calculates metrics internally

# Pre-calculated metrics (more efficient)
metrics = pt.calculate_metrics(results)
fig = pt.create_equity_chart(results, metrics)

# Portfolio-level integration
portfolio_metrics = pt.calculate_portfolio_metrics(strategy_results)
fig = pt.create_portfolio_chart(strategy_results, portfolio_metrics)
```

## Web Application Integration

Charts are designed for web applications:

```python
# Generate JSON for web apps
fig = pt.create_dashboard(results)
chart_json = fig.to_json()

# HTML embedding
html_div = fig.to_html(include_plotlyjs='cdn')

# Save for web deployment
fig.write_html('dashboard.html', include_plotlyjs='cdn')
```

## Performance Characteristics

- **Chart Generation**: ~50-200ms per chart depending on complexity
- **Data Processing**: Optimized for large datasets (10K+ periods)
- **Memory Usage**: Efficient data handling with pandas/numpy
- **Rendering**: Client-side Plotly rendering for smooth interaction

## Environment Compatibility

### Jupyter Notebooks
```python
fig = pt.create_equity_chart(results)
fig.show()  # Interactive display in notebook
```

### Python Scripts
```python
fig = pt.create_equity_chart(results)
fig.write_html('analysis.html')  # Save to file
fig.show()  # Open in browser
```

### Web Applications
```python
# Flask/Django integration
@app.route('/chart')
def chart_view():
    fig = pt.create_dashboard(results)
    return fig.to_html()
```

## Examples and Demos

See the following files for usage examples:
- `notebooks/`: Integration examples with strategy development
- `examples/`: Strategy examples with chart usage
- Documentation includes interactive examples

## Future Enhancements

### Phase 2 (Future)
- Real-time chart updates for live trading
- Advanced statistical overlays
- Custom indicator plotting
- Multi-timeframe analysis

### Phase 3 (Future)
- 3D visualization for portfolio analysis
- Machine learning model integration
- Advanced risk attribution charts
- Custom dashboard builder

---

**Status**: ✅ Production Ready (v0.8.0)  
**Chart Types**: 25+ comprehensive visualizations  
**Integration**: Full metrics module compatibility  
**Environments**: Jupyter, Python, Web applications  
**Technology**: Interactive Plotly charts
