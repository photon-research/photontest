# PhotonTest Metrics Module

## Overview

The PhotonTest Metrics Module provides a canonical performance-analysis contract for PhotonTest backtests. It calculates performance, risk, trade, and advanced-ratio metrics with explicit units and dependencies. Named RealTest comparisons are supported where documented; this is not a claim of universal RealTest metric parity.

## Features

### ✅ Complete Implementation
- **50+ Metrics**: Comprehensive coverage of all major performance statistics
- **RealTest Compatible**: Direct compatibility with RealTest metric definitions
- **Engine Agnostic**: Works with current PhotonTest outputs plus explicit legacy-compatibility results when provided
- **Portfolio Analysis**: Multi-strategy aggregation and correlation analysis
- **Test Coverage**: 39 comprehensive tests with 89% pass rate
- **Visualization**: Basic plotting capabilities for equity curves and analysis

### Key Metric Categories

#### 1. **Basic Performance Metrics**
- `NetProfit`: Total profit/loss
- `ROR`: Annualized return on investment  
- `ROR_1y`: Rolling 1-year return
- `MaxDD`: Maximum drawdown percentage
- `MAR`: Return/drawdown ratio
- `Periods`: Number of time periods

#### 2. **Risk Metrics**
- `Volatility`: Annualized volatility
- `Sharpe`: Sharpe ratio (risk-adjusted return)
- `Sortino`: Sortino ratio using downside deviation \( \sqrt{\mathbb{E}[\min(0, r_{\text{excess}})^2]} \)
- `VaR99`: Value at Risk (99th percentile)
- `Skew`: Return distribution skewness
- `UlcerIndex`: RMS of drawdowns

#### 3. **Trade Statistics**
- `Exits`: Total number of trades
- `PctWins`: Win rate percentage
- `Expectancy`: Average trade expectancy
- `ProfitFactor`: Gross profit / gross loss
- `AvgWin`: Average winning trade
- `AvgLoss`: Average losing trade
- `TharpSQN`: Van Tharp's System Quality Number

#### 4. **Advanced Metrics**
- `Calmar`: 3-year return/drawdown ratio
- `KRatio`: Lars Kestner K-Ratio variants (regression on log-equity when equity > 0)
- `R2`: R-squared of equity curve
- `InformationRatio`: Excess return / tracking error
- `TreynorRatio`: Return per unit of systematic risk
- `BurkeRatio`: Return / sqrt(sum of squared **drawdown episode depths**)

## Usage

### Basic Usage

```python
import photontest as pt

# Run a DSL strategy on the Photon V3 engine
results = pt.run_backtest(strategy, df, initial_capital=100_000.0)

# Calculate comprehensive metrics
metrics = pt.calculate_metrics(results, risk_free_rate=0.02)
print(metrics['PeriodsPerYear'])  # annualization basis: 252, 365 on 24/7 data, 52 on weekly bars, 12 on monthly ones

# Access key metrics
print(f"Return: {metrics['ROR']:.2%}")
print(f"Sharpe: {metrics['Sharpe']:.2f}")
print(f"Max DD: {metrics['MaxDD']:.2f}%")
print(f"Win Rate: {metrics['PctWins']:.1%}")
```

### Portfolio Analysis

```python
# Multiple strategy results
strategy_results = [results1, results2, results3]

# Calculate portfolio metrics
portfolio_metrics = pt.calculate_portfolio_metrics(strategy_results)

# Portfolio-level analysis
print(f"Portfolio Return: {portfolio_metrics['ROR']:.2%}")
print(f"Strategy Count: {portfolio_metrics['StrategyCount']}")
print(f"Average Correlation: {portfolio_metrics['StrategyCorrelations']['avg_correlation']:.3f}")
```

### Advanced Usage

```python
from photontest.metrics import MetricsCalculator

# Create calculator for custom analysis
calc = MetricsCalculator(results, risk_free_rate=0.03, periods_per_year=365)

# Access derived data
returns = calc.get_returns_series()
equity = calc.get_equity_series()
drawdowns = calc.get_drawdown_series()

# Calculate specific metric groups
from photontest.metrics.risk_metrics import RiskMetrics
risk = RiskMetrics(calc)
risk_metrics = risk.calculate()
```

### Annualization basis

Without an explicit `periods_per_year`, every metric surface (`MetricsCalculator`, `calculate_metrics`,
`calculate_stats`, `summary()`, the app adapter, PhotonDesk, the research helpers) annualizes on the data's own
calendar (`calendar_periods_per_year`), unless `trading_days_per_year` is set to something other than 252 or 365. Bars longer than
a day count themselves: 52 weeks, 12 months or 4 quarters a year. Else 365 periods a year on 24/7 data, where Saturdays and
Sundays are each at least 10% of the trading days (sessions, for intraday data); else the result's `trading_days_per_year` (252 by
default). CME or FX data with Sunday bars and night sessions with Saturday bars stay on 252. The `cm_vol20` cost-model
input stays on sqrt(252), the basis the model was fitted on. Intraday results annualize their daily sessions the same way. An explicit `periods_per_year` wins. The
basis is reported as `PeriodsPerYear`.

### One calculation for every output

`MetricsCalculator(row).table()` holds a result row by day (or bar): `equity` in money, and `return`, `growth` of 1 and
`drawdown_pct` on the money the row's percentages are of. A deposit or a withdrawal is no gain and no loss. The console,
`summary.csv`, `equity.csv`, `report.html`, a shared page, PhotonDesk and the agent tools all read it.
`photontest.trades_frame(result)` is the same for trades: dates, `commission` and `slippage_cost`, `closed_by`, and with
`track_excursions`, or a rule that reads `MAE` or `MFE`, the `worst_point` and `best_point` of each trade in money, its
exit included. A target strategy's trades are its closed positions. `MAE` and `MFE` are the worst and best point of any single trade in percent of the starting
money, and not available for a run that did not record them.

### What a strategy's percentages are of

In a run with several strategies, each strategy's return, drawdown, Sharpe and exposure are percentages of the money it
sizes its trades from, day by day. So a strategy shows about the same numbers alone or beside others.

- Strategies that share the account: each day's profit over the account that morning. Its drawdown is the fall it alone
  caused, in percent of the account.
- Separate cash, `StartPercent` or `use_combined_equity=False`: its own sleeve. A Python `allocation=` alone does not
  change what a strategy sizes from, so it stays on the account.
- An `allocation_basis` (RealTest's `Allocation` formula): that basis times its scale.
- A weight book: the part of the account its `allocation` gives it, as the engine sizes it.
- A tracker: its own capital.

The base is the account, or the strategy's part of it, before any leverage factor (`capital_factor`,
`fixed_sizing_capital`): at a factor of 2 the return on the account really doubles, and the percentages show it.
When the base is not above zero, the percentages are not available from that bar on.
A script with `Compounded: False` adds up its profits over the money it starts with, in every date range, year and month
table: the account, or a fixed `Allocation: 50000`. Only there the tables differ from the script's own formulas:
RealTest's `S.DDPct`, `Results` and `SaveTestListAs` divide by the account's start also when the `Allocation` is fixed.

Dollar figures (`NetProfit`, `final_equity`, `initial_capital`, the equity curves) stay the strategy's own. A result row
says which it is in `percent_base` (`"account"` or `"allocation"`); when the base is not the row's own curve,
`equity_curve_percent` holds that money grown at the strategy's returns from `percent_start`. Returns compound, so the
strategies' yearly returns add up to the book's only roughly. Script runs keep RealTest's own return definitions, also
with one strategy: with `Allocation: S.Equity / 2` the percentages are of half the account, and `-test`, `report.html`
and the Optimize table say "of its allocation". A PhotonDesk run saved before this rule keeps its numbers and is labelled an older run.

### Intraday aggregation behavior

For intraday engine results (`is_intraday=True` with `bar_dates` present), `MetricsCalculator` automatically aggregates bar-level equity to daily end-of-day snapshots before computing risk metrics.

- Risk metrics (Sharpe, Volatility, MaxDD, etc.) are computed on the daily aggregated curve.
- Trade metrics remain based on the original `trades` list (no trade aggregation).
- Aggregation adds helper fields such as `daily_dates`, `equity_curve_bars`, and `MaxDD_bars`.
- Average and maximum exposure use the original bar-level gross exposure fractions,
  including positions closed before the session ends. Last-year average exposure
  includes all bars in the most recent annualization-basis number of sessions.

Exact schema guarantees are documented in:
- [`INTRADAY_RESULT_CONTRACT.md`](./INTRADAY_RESULT_CONTRACT.md)

### Ratio units

`ROR` and `ROR_1y` are stored as fractions; drawdown and Ulcer Index are stored
in percentage points. ROR / Ulcer divides by `UlcerIndex / 100`, just as MAR
divides by `MaxDD / 100`. The last-year ratio uses the same `ROR_1y` definition
as the return metric, including simple annualization for samples shorter than a year.

The public `KRatio` is `KRatio2013`: the fitted log-equity slope divided by its
standard error, multiplied by `sqrt(periods_per_year) / observations`.
The slope standard error already incorporates the time-axis sum of squares;
it must not be adjusted for that axis a second time. See
[Kestner (2013)](https://m.cdn.blog.hu/vi/vilagbagoly/nonimage/k-ratio.pdf).

`UNALLOCATED_CASH` represents a material remainder after **net** strategy
attribution. A difference between gross curves and the account caused solely
by direct costs does not create a cash row with ratios on rounding noise.
It is money, not a strategy: PhotonDesk, share pages and `-test` show its net profit once
("cash outside strategies") and no return, drawdown, Sharpe or correlation.

### Target-position runs

Target-position runs preserve all ordinary performance metrics and the existing `trades` list.
They additionally expose requested/ordered/filled notional, turnover, end tracking error,
suppression/error counts, external net exposure, and internal contributed gross under the additive
`target` result payload. Orders and fills are authoritative; target trade episodes are secondary
round-trip analytics. See [`TARGET_POSITION_MODE.md`](TARGET_POSITION_MODE.md).

## Architecture

```
photontest/metrics/
├── __init__.py              # Public API
├── calculator.py            # Core MetricsCalculator class
├── basic_metrics.py         # Performance metrics
├── risk_metrics.py          # Risk and volatility metrics
├── trade_metrics.py         # Trade-level statistics
├── advanced_metrics.py      # Advanced ratios and indices
├── portfolio_metrics.py     # Portfolio aggregation
├── curve_metrics.py         # Metrics for a bare equity curve
├── benchmark.py             # Benchmark-relative metrics
├── intraday_aggregation.py  # Daily mark-to-market aggregation of intraday results
├── overfitting.py           # Deflated Sharpe and other overfitting statistics
└── reporting.py             # Multi-strategy / portfolio report helpers
```

### Design Principles

1. **Framework Purity**: Independent submodule, no breaking changes
2. **Engine Compatibility**: Handles all PhotonTest engine output formats
3. **RealTest Compatibility**: Direct mapping to RealTest metric definitions
4. **Performance**: Efficient numpy/pandas vectorized calculations
5. **Extensibility**: Easy to add new metrics and analysis

## Engine Compatibility

The metrics module automatically handles different PhotonTest engine outputs:

| Engine | Compatibility | Notes |
|--------|---------------|-------|
| `photontest.engine.run.run_backtest` | ✅ Full | Canonical Photon V3 engine |
| `pt.run_backtest` | ✅ Full | The public function, on Photon V3 (older name: `run_backtest_advanced_fast`) |
| `run_backtest_protocol` | ✅ Full | Trusted-local Python strategy protocol |

## RealTest Compatibility

Direct compatibility with RealTest metrics definitions:

| RealTest Metric | PhotonTest Equivalent | Formula |
|-----------------|----------------------|---------|
| `NetProfit` | `NetProfit` | Final - Initial - CashInOut |
| `ROR` | `ROR` | Annualized return |
| `MaxDD` | `MaxDD` | Maximum drawdown % |
| `Sharpe` | `Sharpe` | (Return - RiskFree) / StdDev |
| `PctWins` | `PctWins` | Wins / Total Trades |
| `Expectancy` | `Expectancy` | Average trade % |
| `ProfitFactor` | `ProfitFactor` | Gross Profit / Gross Loss |

## Testing

Comprehensive test suite with 39 tests:

```bash
# Run all metrics tests
pytest tests/test_metrics_*.py -v

# Run specific test categories
pytest tests/test_metrics_calculator.py -v  # Core functionality
pytest tests/test_metrics_basic.py -v      # Basic metrics
pytest tests/test_metrics_risk.py -v       # Risk metrics
pytest tests/test_metrics_integration.py -v # Engine integration
```

## Performance Characteristics

- **Calculation Speed**: ~1ms for 1000 periods with 100 trades
- **Memory Usage**: Linear with data size, optimized for large datasets
- **Metric Count**: 50+ comprehensive metrics per calculation
- **Engine Support**: All current and future PhotonTest engines

## Future Enhancements

### Phase 2 (Future)
- Interactive visualization with Plotly
- Monte Carlo analysis capabilities
- Benchmark comparison tools
- Custom metric definitions
- Real-time metric streaming

### Phase 3 (Future)  
- Machine learning performance attribution
- Risk factor decomposition
- Regime analysis and detection
- Advanced portfolio optimization metrics

## Examples

See the following files for usage examples:
- `tests/test_metrics_integration.py`: Comprehensive examples
- `examples/`: Strategy examples with metrics usage
- `notebooks/`: Integration with strategy development

## API Reference

### Main Functions

- `calculate_metrics(results, risk_free_rate=0.0, periods_per_year=None)`: Calculate all metrics (None: the data's calendar decides, see Annualization basis)
- `calculate_portfolio_metrics(portfolio_results, ...)`: Portfolio analysis
- `MetricsCalculator(results, ...)`: Advanced calculator class

### Metric Groups

- `BasicMetrics`: Performance and drawdown metrics
- `RiskMetrics`: Volatility and risk-adjusted returns  
- `TradeMetrics`: Trade-level statistics
- `AdvancedMetrics`: Sophisticated ratios and indices
- `PortfolioMetrics`: Multi-strategy aggregation

---

**Status**: Research beta; canonical metric contract v2
**Test Coverage**: 89% (39 tests)  
**RealTest Compatibility**: Named, tested metrics only; see the current compatibility ledger
**Engine Support**: All current engines

### Empty trade samples

Trade counts and trades per year are zero when there are no closed trades.
Win rate, expectancy, winner/loser averages and lengths, profit factor, SQN,
and trade excursions require observations and return NaN for an empty sample.
JSON result surfaces normalize NaN to null with an unavailable metric state,
so full-run, year, IS/OOS and custom-period tables display a blank. An empty
winner or loser subsample also has no average or holding length; SQN requires
at least two observations and nonzero variance. A real zero-return trade still
has zero expectancy. Equity and exposure statistics remain measurable from the
position book even when there are no exits.
