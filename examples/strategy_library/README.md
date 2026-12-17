# PhotonTest Strategy Library

A source-checkout library of trading strategy examples implemented for PhotonTest.
Follow the [source install](../../README.md#quick-start) to run the Python source
files, which are not included in the wheel. The six PhotonDesk starter
configs, including the RSI mean-reversion and ATR trailing-stop library configs,
are serialized here for the frontend and installed example catalog. Wheel entries
retain their real data source: the first four use runnable synthetic fixtures,
while RSI and breakout use the explicit yfinance ETF baskets. `source_example`
points back to the source recipe. The two offline domain demos are also serialized
from this library but stay outside the starter gallery. Other presets are
source-checkout built-ins only. Installed users can inspect wheel examples with
`photontest.examples.example_catalog()` and use the public agent/MCP schemas in
`docs/agent/README.md`.

## Structure

- `allocation/` - Static and dynamic asset allocation strategies
- `crypto/` - Crypto-specific examples and recipe-driven strategy patterns
- `cross_sectional/` - Ranked multi-symbol equity portfolios
- `intraday/` - Session-aware examples with generated or user-supplied intraday bars
- `rotation/` - Momentum-based rotation strategies
- `trend/` - Trend following strategies
- `mean_reversion/` - Mean reversion strategies
- `relative_value/` - Cross-symbol relative-value and spread examples
- `showcase/` - Larger GUI-loadable portfolios extracted from notebook/demo surfaces

## Usage

Run a source example from the checkout root. For example, the balanced
allocation script downloads ETF prices with the `data` extra installed.

```bash
python -m examples.strategy_library.allocation.balanced_monthly
```

For examples with a preset, look it up with
`photontest.app_services.domain.portfolio_config.get_all_builtin_portfolios()`.

After changing a shared preset, regenerate and check the JSON used by PhotonDesk
and the installed example catalog.

```bash
python -m scripts.generate_strategy_library_catalog
python -m scripts.generate_strategy_library_catalog --check
```

## Examples

### Allocation
1. **BalancedAllocationMonthly** - Fixed-weight allocation rebalanced monthly
2. **BalancedAllocationDriftBand** - Fixed-weight allocation with drift-band rebalance concept
3. **TwoAssetAllocationSweep** - Two-asset allocation sweep (vary weights across runs)

### Cross-Sectional
4. **TopNMomentumLargeCap** - Rebalance monthly into the three strongest liquid large-cap names that remain above their 200-day trend filter
5. **TopNShortTermReversal** - Buy the three weakest recent large-cap pullbacks only while the higher-timeframe trend filter remains positive

### Rotation
6. **RiskOnRiskOffMomentumSwitch** - Two-sleeve risk-on / fallback rotation using shared cash and `Extern(@RiskOn_SPY, Shares = 0)` in [rotation/risk_on_risk_off.py](rotation/risk_on_risk_off.py)
7. **SectorRotationMomentum** - Rotate into top momentum sectors
8. **SectorRotationWithDefensiveFallback** - Rotate into the strongest qualified sector ETF and fall back to IEF when no sector passes the trend gate

### Trend
9. **LargeCapMomentumBasket** - Long top momentum large-caps
10. **BreakoutWithTrailingStop** - Breakout entry with ATR trailing stop using `close_high_since_entry` as the canonical Photon trailing watermark in [trend/breakout_trailing_stop.py](trend/breakout_trailing_stop.py)
11. **TrendFilterWithVolatilitySizing** - Trend following with volatility-based sizing
12. **TrendPullbackEntry** - Buy pullbacks below the 20-day mean only while the 200-day trend filter remains positive

### Intraday
13. **OpeningRangeBreakoutDailyFilter** - Trade a 5-minute opening-range breakout in QQQ only when the daily trend filter is constructive
14. **GapFadeWithRegimeFilter** - Fade downside intraday gaps in SPY and QQQ only when the higher-timeframe daily trend remains positive

### Mean Reversion
15. **MeanReversionRSILong** - Buy oversold, exit at recovery
16. **MeanReversionLimitEntry** - RSI mean reversion with limit entry + stop loss
17. **ShortOverboughtReversal** - Short only the most extreme failed bounces in XBI/SMH when the trend is already down, with a tight stop and fast cover

### Relative Value
18. **ETFPairsReversion** - Relative-value mean reversion between SPY and IWM using library-preprocessed ratio signals

### Crypto
19. **CryptoCrossSectionalMomentum** - Monthly ranking in a fixed list of major coins.

### Showcase
20. **CompleteDemoMultiStrategy** - SPY moving-average trend with volatility-scaled target weights, a monthly top-three ETF momentum rotation and a BIL reserve in one cash account, in `examples/strategy_library/showcase/complete_demo_portfolio.py` (RTS twin and results: `examples/rts/books/`)
21. **CoreSatelliteVolTarget** - Monthly core-satellite portfolio with a capped SPY core, volatility-aware sector satellite, and defensive IEF sleeve

### Crypto / Recipes
22. **BTCRegimeRecipe** - Use BTC above its 100-day moving average and an efficiency ratio above 0.4 to gate long entries. See [the recipe](crypto/btc_regime_recipe.py).

These crypto presets and the [Binance breakout example](crypto/binance_momentum.py)
expect you to supply `binancevision_um_top200_5y.parquet` with daily Binance USD-M bars.
Set the portfolio's `data_source` to use a different Parquet file. Include
`BTCUSDT` for the BTC regime example.

## Data Requirements

| Data | Examples |
|---|---|
| Generated | The first four PhotonDesk starter presets, both offline domain demos, and the intraday lessons [Premarket Gap and Go](intraday/selector_first_premarket_gap_and_go.py) and [Event Day Short Fade](intraday/selector_first_event_day_short_fade.py). |
| Yahoo Finance download | The stand-alone allocation, cross-sectional, rotation, trend, mean-reversion, pairs and showcase recipes listed above. The PhotonDesk RSI and ATR breakout starter presets also download Yahoo Finance data. |
| Supply your own files | Market-data intraday recipes, the crypto recipes and the research presets below. Set the preset's data source to your file or pass your own bars to the strategy in Python. |

## License

These are generic strategy implementations based on well-known concepts.


## Frozen research example set (October 2026)

These are backtest recipes that use market data you supply. The verdicts describe
which recipes are most useful as teaching examples. The crypto momentum
source recipe stays outside the preset catalog pending an engine fix.

Source-checkout built-ins below require a caller-prepared parquet, not a demo fixture. Replace `prepared_research.parquet` with your own path and configure instrument metadata for every symbol. Run the named module's `prepare_data()` on the full warmup history and **save that full history**; S1/S3 need raw adjusted union bars plus `pit_member`. Portfolio `start_date`/`end_date` bound the loaded history. `engine_options.analysis_start` delays execution while retaining earlier history for indicators. `analysis_end` supplies the upper bound for the DSL's `PeriodSelected` mask; **it does not stop the engine or truncate results**. To end a run, set the portfolio loader's `end_date` to the intended last date, or slice caller-supplied data before a direct native engine call. The presets already match `end_date` to `analysis_end`: the daily defaults load from 2006 and evaluate 2008–2017; C1 loads from 2019-09-13 and evaluates 2020–2022. When changing evaluation dates, update both end dates and retain enough earlier history for native indicators, including S3's 252-session high and S2's monthly score. C1 also needs actual funding and uses the USDT perpetual account model; the 4× noise-band preset uses margin equities. P1 uses adjusted daily bars for SPY, EFA, IEF, VNQ, DBC and QQQ. Prefer the native factories when adapting a universe. Intraday presets are the ETF small-cost variants (0.25 bp/side); native modules also support raw futures and the 1 bp ETF stress case. A1/A2 continuous-futures comparisons remain withheld.

```python
from examples.strategy_library.single_asset import ibs_mean_reversion as recipe
from photontest.app_services.domain.portfolio_config import get_all_builtin_portfolios

# bars: caller-supplied adjusted daily QQQ panel, including warmup
recipe.prepare_data(bars).to_parquet("prepared_research.parquet")
preset = get_all_builtin_portfolios()["IBS_QQQ"]
# Keep warmup in the load window and match the loader end_date to analysis_end.
```

Calendar/target helpers and intraday session/cost utilities have one shared home in `_data.py`; existing loaders and printers remain in `_common.py`. Existing synthetic PhotonDesk starters are unchanged.

### Daily stocks research examples

| Example / idea | Source | Features shown | Verdict | Built-in preset |
|---|---|---|---|---|
| [S1: RSI(2) dip buying in an uptrend](stocks/stock_mean_reversion.py) | Connors & Alvarez (2008) (full citation in source docstring) | PIT membership, ranking, MaxPositions, explicit close exits | keep | `StockMeanReversion` |
| [S2: Monthly 12–1 momentum with a SPY regime gate](stocks/stock_monthly_momentum.py) | Jegadeesh & Titman (1993), brief adaptation (full citation in source docstring) | Calendar-month score, PIT ranking, Extern, next-open orders | weak | `StockMonthlyMomentum` |
| [S3: 52-week closing-high breakout with ATR close watermark](stocks/stock_high_breakout.py) | George & Hwang (2004), brief adaptation (full citation in source docstring) | PIT membership, liquidity rank, trailing watermark | weak | `StockHighBreakout` |

### Single asset research examples

| Example / idea | Source | Features shown | Verdict | Built-in preset |
|---|---|---|---|---|
| [A1: QQQ internal-bar-strength mean reversion](single_asset/ibs_mean_reversion.py) | Pagonidis IBS (2013/2014), brief adaptation (full citation in source docstring) | Explicit close execution, one-position sizing | showcase | `IBS_QQQ` |
| [A2: SPY 200-day trend filter, otherwise cash](single_asset/trend_filter.py) | Faber (2007), daily variant (full citation in source docstring) | Full warmup, next-open timing, benchmark comparison | keep | `Trend_SPY` |
| [A5: TLT RSI(2) dip buying above SMA(200)](mean_reversion/bond_rsi2.py) | Connors (2009), brief thresholds (full citation in source docstring) | Native Wilder RSI, strict thresholds, explicit close orders | weak | `BondRSI2` |

### Allocation and rotation research examples

| Example / idea | Source | Features shown | Verdict | Built-in preset |
|---|---|---|---|---|
| [R1: SPY/EFA relative momentum with BIL gate and AGG fallback](rotation/equity_momentum_switch.py) | Antonacci (2014), ETF proxy (full citation in source docstring) | Native targets, monthly clock, cross-asset fallback | weak | `DualMomentum` |
| [R2: Five 20% ETF slots above their 10-month average](rotation/global_trend_allocation.py) | Faber (2007), GTAA ETF proxy (full citation in source docstring) | Native targets, inactive cash sleeves, deadband | keep | `GlobalTrendAllocation` |
| [R3: SPY/TLT/GLD/DBC monthly inverse 60-day volatility](allocation/risk_parity.py) | Round-number brief recipe (full citation in source docstring) | Native targets, volatility sizing, multiple rebalance clocks | showcase | `InverseVolatility` |
| [R4: QQQ/TLT ratio versus ratio of 10-day averages](rotation/qqq_tlt_ratio_switch.py) | BuildAlpha Free Friday #16, ETF adaptation (full citation in source docstring) | Aligned cross-symbol signals, native targets, next-open orders | keep | `QQQTLTRatioSwitch` |
| [R5: Friday 60-session relative momentum, 75/25 tilt](rotation/spy_tlt_momentum_tilt.py) | Antonacci principle, brief-defined illustration (full citation in source docstring) | Sparse weekly targets, cross-symbol returns | weak | `SPYTLTMomentumTilt` |

### Intraday research examples

| Example / idea | Source | Features shown | Verdict | Built-in preset |
|---|---|---|---|---|
| [I1: First five-minute candle direction on QQQ / raw NQ](intraday/orb_qqq_nq.py) | Zarattini & Aziz (2023), brief direction rule (full citation in source docstring) | Completed aggregation, entry-bar stop, EOD close, multiplier | weak | `OpeningRangeQQQ` |
| [I2: SPY / raw ES prior-observation noise band and VWAP](intraday/noise_band_spy_es.py) | Zarattini, Aziz & Barbon (2024), native approximation (full citation in source docstring) | Causal minute bands, daily volatility, sampled exits, 4x cap | weak | `NoiseBandSPY` |
| [I3: First-half-hour direction predicts last half hour on SPY / ES](intraday/last_half_hour_momentum.py) | Gao, Han, Li & Zhou (2018) (full citation in source docstring) | Daily-to-minute context, time-of-day entry, explicit EOD exit | weak | `LastHalfHourSPY` |

### Crypto research examples

| Example / idea | Source | Features shown | Verdict | Built-in preset |
|---|---|---|---|---|
| [C1: BTC/ETH prior-channel midpoint with 40% volatility target](crypto/trend_vol_target.py) | Moskowitz, Ooi & Pedersen (2012), brief illustration (full citation in source docstring) | Fractional native targets, daily funding, 24/7 calendar | weak; exposed check completed | `CryptoTrendVolTarget` |
| [Weekly top-five momentum in historical top-50 liquid perps](crypto/xs_momentum_top5.py) | Liu, Tsyvinski & Wu (2022), brief illustration (full citation in source docstring) | PIT quote-volume selection, BTC regime, Sunday/Monday timing | weak | `excluded` |

### Starter book research examples

| Example / idea | Source | Features shown | Verdict | Built-in preset |
|---|---|---|---|---|
| [P1: 40% R2 core and 30% A1 QQQ dips](showcase/starter_book.py) | Faber (2007) and Pagonidis (2013/2014) | Shared cash, sleeve allocation, account/symbol caps, attribution | showcase | `StarterBook` |
