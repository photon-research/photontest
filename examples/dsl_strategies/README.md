# DSL Strategy Examples

Classical trading strategies using PhotonTest's expression language.
Each file defines a strategy or portfolio. Follow the
[source install](../../README.md#quick-start) to set up PhotonTest before running these examples.

See the [expression language reference](../../docs/reference/DSL_REFERENCE.md).

## Directory structure

```
dsl_strategies/
├── qqq_rsi_meanrev.py          ← Start here: simplest MR
├── qqq_near_high.py            ← Start here: simplest trend
├── dual_ma_crossover.py        ← Start here: dual MA + stop
├── etf_meanrev.py              ← Start here: multi-symbol ranking
│
└── advanced/
    ├── daily/                  13 strategies — indicators, order types, calendar, SP500
    ├── intraday/                2 strategies — 5-min bars, session context
    ├── mtf/                     7 strategies — Daily/Hourly/Weekly higher-TF filters
    └── portfolios/              4 strategies — multi-strategy shared-capital
```

**New users**: start with the 4 files in the root — they cover the core DSL patterns
(RSI, MA, Highest, setup_score, bars_held) on simple universes.

For the canonical Photon trailing-watermark example, see examples/strategy_library/trend/breakout_trailing_stop.py, which uses `close_high_since_entry` instead of the older `HHV(..., bars_held+1)` workaround pattern.

## Basics (root)

| File | Strategy | Universe | Key DSL features |
|------|----------|----------|-----------------|
| `qqq_rsi_meanrev.py` | RSI(3) mean reversion | QQQ | `RSI(3)`, `bars_held` time exit |
| `qqq_near_high.py` | Buy near 52-week highs | QQQ | `Highest(C, 250)[1]` with lag |
| `dual_ma_crossover.py` | Dual MA crossover + pct stop | SPY QQQ | `MA()`, `exit_stop`, `ROC()` score |
| `etf_meanrev.py` | RSI(2) multi-ETF MR | SPY QQQ IWM DIA EFA | `setup_score` ranking, multi-position |

## Advanced — daily (`advanced/daily/`)

| File | Strategy | Universe | Key DSL features |
|------|----------|----------|-----------------|
| `donchian_breakout.py` | Donchian channel breakout (Turtle) | SPY QQQ GLD TLT | `Highest()`, `Lowest()`, `entry_stop`, `exit_stop` pct |
| `rsi_limit_entry.py` | RSI(2) + limit entry + stop/target | SPY QQQ IWM DIA EFA | `entry_limit`, `exit_stop`, `exit_limit` — all order types |
| `short_overbought_mr.py` | Short overbought RSI(2) MR | SPY QQQ IWM | `side="short"`, `exit_stop` buy-back |
| `bollinger_mr.py` | Bollinger Band mean reversion | SPY QQQ IWM DIA EFA | `StdDev()`, adaptive bands (arrays engine) |
| `volume_breakout.py` | Volume-confirmed breakout | SPY QQQ IWM | `V` (volume), `V[1]` offset (arrays engine) |
| `macd_trend.py` | MACD signal-line crossover | SPY QQQ | `MACD()`, `MACDS()`, `EMA()` (arrays engine) |
| `sector_momentum.py` | Sector momentum rotation | 7 SPDR sector ETFs | `EndOfMonth`, `MA(C,200)`, `ROC(60)` score |
| `cross_sectional_momentum.py` | Cross-sectional 12m momentum | 10 sector ETFs | `#rank(ROC(252))`, `EndOfMonth` rebalance |
| `end_of_month.py` | End-of-month calendar effect | SPY | `EndOfMonth` calendar, `bars_held` |
| `day_of_week_effect.py` | Turn-of-week (Monday buy) | SPY | `DayOfWeek` calendar variable |
| `sp500_momentum_rotation.py` | 12-month momentum rotation | **S&P 500 PIT** | `flexdata_universe="sp500"`, `ROC(252)`, `EndOfMonth` |
| `sp500_rsi_meanrev.py` | RSI(2) mean reversion | **S&P 500 PIT** | Large universe, `setup_score="-RSI(2)"` |
| `sp500_low_vol_momentum.py` | Low-volatility momentum | **S&P 500 PIT** | `ROC(126)/StdDev(C,60)` composite score |

> **Note**: `bollinger_mr`, `volume_breakout`, `macd_trend`, and SP500 strategies require the arrays engine.
> Pass `ENGINE_OPTIONS` (exported by each file) to the runner.

## Advanced — intraday (`advanced/intraday/`)

| File | Strategy | Universe | Key DSL features |
|------|----------|----------|-----------------|
| `intraday_opening_range.py` | Opening-range breakout | QQQ | `SessionHigh[1]`, `SessionBarNum`, `EndOfDay` |
| `intraday_rsi_mr.py` | RSI(14) mean reversion | SPY QQQ IWM | `EndOfDay` flatten, `setup_score` |

## Advanced — multi-timeframe (`advanced/mtf/`)

| File | Strategy | Higher TF | Key DSL features |
|------|----------|-----------|-----------------|
| `mtf_trend_breakout.py` | Daily trend + intraday breakout | `Daily()` | `Daily(C) > Daily(MA(C,20))`, `SessionHigh[1]` |
| `mtf_volatility_mr.py` | Daily ATR-scaled mean reversion | `Daily()` | `Daily(ATR(10))` adaptive threshold |
| `mtf_momentum_rsi.py` | Daily momentum + RSI dip-buy | `Daily()` | `Daily(RSI(14))` filter |
| `gap_fade_intraday.py` | Gap-down fade (gap reversion) | `Daily()` | `Daily(C)` yesterday close, `exit_limit` |
| `mtf_hourly_minute.py` | Hourly trend + 5m pullback | `Hourly()` | `Hourly(RSI(14))`, `Hourly(MA(C,10))` |
| `mtf_weekly_trend.py` | Weekly+Daily+5m triple alignment | `Weekly()` + `Daily()` | `Weekly(MA(C,10))`, triple-TF |
| `mtf_forming_bar.py` | Forming-bar intraday dip-buy | `Daily(C, 0)` | `lag=0` live/forming bar |

## Advanced — portfolios (`advanced/portfolios/`)

| File | Strategy | Universe | Key DSL features |
|------|----------|----------|-----------------|
| `portfolio_long_short.py` | Long momentum + short MR | SPY QQQ IWM DIA EFA | Multi-strategy, long+short sides |
| `portfolio_qqq_mr_trend.py` | RSI MR + near-high trend | QQQ | Complementary timing, single instrument |
| `portfolio_core_satellite.py` | Dual MA core + RSI(2) satellite | SPY QQQ IWM DIA EFA | Core+satellite, asymmetric sizing |
| `portfolio_sector_rotation.py` | Monthly rotation + dip re-entry | 7 SPDR sector ETFs | Dual rebalance frequencies |

## Usage

Supply your own price data for these Python files. Use adjusted daily bars
for the daily recipes and matching intraday bars for the intraday and multi-timeframe
recipes. The S&P 500 recipes also need historical membership as of each date.
For the text-based portfolio files, see the [PTS examples](pts/README.md).

Each file exports a `strategy` object or a `strategies` list for portfolios.
Here is a daily example that reads adjusted QQQ bars with a `(date, symbol)` index
and columns `O`, `H`, `L`, `C` and `V`.

```python
import pandas as pd
from photontest import run_backtest_advanced_fast
from examples.dsl_strategies.qqq_rsi_meanrev import strategy

df = pd.read_parquet("qqq_daily.parquet")
result = run_backtest_advanced_fast(
    strategy, df, initial_capital=100_000, options={"core": "rust_only"}
)
assert result["core_path"] == "rust"
```

For multi-strategy portfolios, pass a list and supply bars for all the symbols
in the portfolio. For this example, supply daily bars for SPY, QQQ, IWM, DIA and EFA.

```python
from examples.dsl_strategies.advanced.portfolios.portfolio_long_short import strategies

results = run_backtest_advanced_fast(
    strategies, df, initial_capital=100_000,
    options={"core": "rust_only", "allocator_mode": "fast"},
)
```
