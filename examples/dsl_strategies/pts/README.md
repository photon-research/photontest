# PTS Format Examples

The `.pts` format is PhotonTest's text-based DSL for defining strategy portfolios. It maps to the same `PortfolioConfig` JSON structure but is more human-readable and supports features like named templates, inheritance chains, and reusable indicator definitions.

## Learning Path

Install PhotonTest from the [source checkout](../../../README.md#quick-start).
Parsing and inspecting the files needs no price data. When running a portfolio,
the Yahoo Finance examples download data. The PhotonData examples require
separate access to that provider or a change to the `Portfolio:` data source.

| File | Data for a backtest | Key features |
|---|---|---|
| `benchmark_beta_target.pts` | Supply generated bars with a `target` column | Benchmark beta and target exposure |
| `order_state_and_caps.pts` | Supply generated bars | Order state and position limits |
| `etf_trend_momentum.pts` | Yahoo Finance download | `Settings:` (UseArrays), `Data:` (expressions), unnamed `Template:`, `Parameters:` |
| `sp500_research_portfolio.pts` | PhotonData or your own daily data with historical membership | Named templates, template chains, strategy-to-strategy inheritance, `Data:` vs `Library:` |
| `long_short_equity.pts` | Yahoo Finance download | Long/short sleeves via a template chain, `Settings:` (SharedCash, AllocatorMode) |
| `intraday_opening_range.pts` | PhotonData or your own 5-minute bars | `Settings:` (Timeframe, BarsPerSession, EntryOnSameBar) |
| `realistic_equity_portfolio.pts` | Yahoo Finance download | Commission/fees, Ambiguity, MaxExposure, MaxSameSymbol, multi-template `Using:` |

## How to Use

### Parse and inspect

```python
from photontest.pts_parser import parse_pts_file

cfg, notes = parse_pts_file("examples/dsl_strategies/pts/etf_trend_momentum.pts")
print(cfg["name"])
print(cfg["engine_options"])
for s in cfg["strategies"]:
    print(f"  {s['name']}: {s['entry_setup']}")
```

### Load via the standard loader

```python
from photontest.loader import load

cfg = load("examples/dsl_strategies/pts/sp500_research_portfolio.pts")
```

### Validate via MCP

```
validate_portfolio(source="examples/dsl_strategies/pts/long_short_equity.pts")
```

## Section Reference

| Section | Purpose |
|---------|---------|
| `Portfolio:` | Name, capital, data source, dates, tags |
| `Settings:` | Engine options (timeframe, arrays, universe, fees, risk limits, etc.) |
| `Data:` | Reusable indicator/expression definitions (merge into library) |
| `Library:` | Scalar constants and shared values (merge into library) |
| `Parameters:` | Numeric parameters for expression substitution |
| `Template:` / `Template: Name` | Reusable strategy defaults; supports `Using:` for inheritance |
| `Strategy: Name` | Strategy definition; supports `Using:` for template or strategy inheritance |

## Settings Reference

| DSL Key | Engine Option | Type | Description |
|---------|--------------|------|-------------|
| `Timeframe` | `timeframe` | str | Bar timeframe (`1d`, `5m`, etc.) |
| `BarsPerSession` | `bars_per_session` | int | Bars in a trading session (intraday) |
| `TradingDaysPerYear` | `trading_days_per_year` | int | For annualization |
| `Universe` | `flexdata_universe` | str | PhotonData universe (`sp500`, etc.) |
| `PriceOnMarket` | `price_on_market` | str | `open` or `close` |
| `GapAwareExits` | `gap_aware_exits` | bool | Gap-aware exit fills |
| `EntryOnSameBar` | (inverted) `use_prev_bar_for_entries` | bool | Same-bar entry fills |
| `UseArrays` | `use_arrays_single`/`multi` | bool | Removed; ignored (never changed results) |
| `SharedCash` | `shared_cash` | bool | Pool cash across strategies |
| `AllocatorMode` | `allocator_mode` | str | Allocator mode (`fast` or `realtest`) |
| `Engine` | `engine` | str | Engine backend |
| `CommissionRate` | `commission_rate` | float | Legacy per-trade fee rate |
| `EntryFeeRate` | `entry_fee_rate` | float | Entry-specific fee rate |
| `ExitFeeRate` | `exit_fee_rate` | float | Exit-specific fee rate |
| `CommissionFixed` | `commission_fixed` | float | Fixed per-trade fee ($) |
| `FeeModel` | `fee_model` | str | `commission` or `price_impact` |
| `Ambiguity` | `ambiguity_mode` | str | Intrabar stop/limit resolution (`default`, `stop`, `target`, `neither`) |
| `MaxNetExposure` | `max_net_exposure` | float | Max net exposure (as fraction of capital) |
| `MaxGrossExposure` | `max_gross_exposure` | float | Max gross exposure |
| `AllowOppositeSameSym` | `allow_opposite_same_sym` | bool | Allow long+short on same symbol |
| `MaxSameSymbolSideAware` | `max_same_symbol_side_aware` | bool | Removed; only `false` is accepted (not implemented by Photon) |
| `EntryRequireFlatPrevClose` | `entry_require_flat_prev_close` | bool | Require flat at prior close for entry |
| `ParallelWorkers` | `max_workers` | int | Parallel computation workers |

## Expression Language & Built-in Indicators

Expressions in `EntrySetup`, `ExitRule`, `SetupScore`, etc. use PhotonTest's expression language. Built-in indicators like `ma_20`, `rsi_14`, `atr_14` are auto-computed from OHLCV data -- you can use them directly without defining them in `Data:` or `Library:`.

Common examples: `MA(C, 20)` = `ma_20`, `EMA(C, 20)` = `ema_20`, `RSI(14)` = `rsi_14`, `ROC(63)` = `roc_63`, `ATR(14)` = `atr_14`.

Full reference: [`docs/reference/DSL_REFERENCE.md`](../../../docs/reference/DSL_REFERENCE.md)

## Multi-Template Using

Strategies and templates can inherit from multiple parents using comma-separated `Using:`:

```
Template: Sizing
    Quantity: 10%
    MaxPositions: 5

Template: RiskControl
    ExitStop: fill_price * 0.92

Strategy: MyStrat
    Using: Sizing, RiskControl
    EntrySetup: C > MA(C, 200)
    ExitRule: C < MA(C, 200)
```

Fields are overlaid left-to-right (later templates win on collision). `Vars:` blocks are dict-merged across all parents. The strategy's own fields always take final precedence.
