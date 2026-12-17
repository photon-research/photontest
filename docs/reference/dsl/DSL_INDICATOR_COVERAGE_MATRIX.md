# DSL Indicator Coverage Matrix

Date: 2026-04-17  
Status: current public catalog  
Authority: family-level indicator coverage view for the current and intended Photon DSL surface

## Purpose

This file is the family-level public indicator catalog.

It exists to show, in one place, which canonical indicator families are:

- publicly supported now
- only partially/publicly inconsistently present
- internal-only today
- still missing but clearly intended by the complete-product spec

This is a catalog, not a planning ledger.

## Scope

This matrix includes:

- current public stock indicator families
- high-value internal-only families that already exist in code but are not public
- high-value intended indicator families explicitly called out by the complete-product spec

This matrix intentionally excludes:

- runtime field identifiers such as `fill_price` or `S.*`
- cross-sectional operators such as `#rank` and `#zscore`
- importer-only syntax rewrites such as `*_avail` compatibility forms
- the `ta.*` namespace as an exploded per-indicator catalog; `ta.*` is already public, but it is governed as one normalized external-backed namespace in the status ledger and reference rather than by adding 150+ family rows here
- per-family warmup, NaN, and parity-oracle closure details, which now live in `DSL_INDICATOR_SEMANTICS_MATRIX.md`

## Naming Rules

1. `canonical_name` is the Photon public family name to advertise.
2. `aliases` lists accepted RealTest or Photon synonyms that should normalize to the same family.
3. Multi-output or closely-related canonical families can share one row when they are naturally shipped together, for example `ADX/PDI/MDI` or the Bollinger family.
4. If a family is not yet public, the row still uses the intended Photon canonical name so future promotion does not require ID churn.
5. Row IDs are stable family IDs, not requirement IDs.

## Status Legend

### `current_repo_reality`

- `Public supported`: usable and intentionally surfaced today
- `Partially supported`: meaningful implementation exists, but public surface is incomplete or inconsistent
- `Internal only`: real implementation exists, but it is not a clean public family
- `Missing`: no honest implementation surface exists yet

### `public_support_status`

- `First-class public`
- `Not public`
- `Future first-class`

### `implementation_backing`

- `Native shared-indicator`
- `Native shared-indicator + runtime evaluator`
- `Engine analysis rewrite`
- `Mixed native + compat bridge`
- `None yet`

### `validator_status`

- `Validator + autocomplete`
- `Validator only`
- `Runtime only`
- `Missing`

### `docs_status`

- `DSL_REFERENCE`
- `Undocumented`
- `Spec only`
- `Stale claim`

### `test_status`

- `Core DSL coverage`
- `Targeted runtime tests`
- `No direct evidence found`

## Coverage Table

| ind_id | canonical_name | family | signature | aliases | outputs | required_inputs | current_repo_reality | public_support_status | implementation_backing | backend_source | live_policy | validator_status | docs_status | test_status | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IND-001 | MA family | Moving average | `MA(n)`; `MA(C,n)`; `MA(V,n)`; `MA(V*C,n)` | `SMA`; shorthand such as `MA20` | single series | `C` or `V` or `V*C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Available-bar `*_avail` forms are compatibility translations, not separate public rows. |
| IND-002 | EMA | Moving average | `EMA(n)`; `EMA(C,n)` | shorthand such as `EMA10` | single series | `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Core public family. |
| IND-003 | WMA | Moving average | `WMA(n)`; `WMA(C,n)` | none | single series | `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Current branch has real native support. |
| IND-004 | DEMA | Moving average | `DEMA(n)`; `DEMA(C,n)` | none | single series | `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Current branch has real native support. |
| IND-005 | TEMA | Moving average | `TEMA(n)`; `TEMA(C,n)` | none | single series | `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Current branch has real native support. |
| IND-006 | VWMA | Moving average | `VWMA(n)`; `VWMA(C,n)` | none | single series | `C`, `V` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Current branch has real native support. |
| IND-007 | RSI | Momentum | `RSI(n)`; `RSI(C,n)`; `RSIF(expr,n)` | shorthand such as `RSI14`; `RsiF` / `RSIF` alias | single series | `C` or arbitrary supported series | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Core public family; `RSIF` is the RealTest alias for applying the same Wilder RSI semantics to an arbitrary series. |
| IND-008 | ROC | Momentum | `ROC(n)`; `ROC(C,n)` | shorthand such as `ROC30` | single series | `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Core public family. |
| IND-009 | CCI | Momentum | `CCI(n)`; `CCI(C,n)` | shorthand such as `CCI20` | single series | `H`, `L`, `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Core public family. |
| IND-010 | ADX family | Trend | `ADX(n)`; `PDI(n)`; `MDI(n)` | none | `adx`, `di_plus`, `di_minus` | `H`, `L`, `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Grouped family row because the three public calls ship together. |
| IND-011 | STOC | Momentum | `STOC(len, smooth)` | none | single series | `H`, `L`, `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Current public stochastic family. |
| IND-012 | MACD family | Trend | `MACD(fast,slow)`; `MACDS(fast,slow,signal)`; `MACDH(fast,slow,signal)` | none | `macd`, `signal`, `histogram` | `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Grouped family row because the three public calls ship together. |
| IND-013 | OBV | Volume | `OBV(n)` | none | single series | `C`, `V` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Public today. |
| IND-014 | ATR / AvgTR | Volatility | `ATR(n)`; `AvgTR(n)` | `AvgTR` | single series | `H`, `L`, `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | `AvgTR` is a public alias for the same family. |
| IND-015 | StdDev | Volatility | `StdDev(series,n)` | `StDev` parser alias | single series | `C` or other supported series | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Public today. |
| IND-016 | Bollinger family | Volatility | `BBTOP(period,mult)`; `BBMID(period,mult?)`; `BBBOT(period,mult)`; `BBPct(period,mult)`; `BBWidth(period,mult)` | `BBTop`, `BBMid`, `BBBot` spellings | `upper`, `mid`, `lower`, `%B`, `width` | `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Public family is real; importer parity still lags on some spellings. |
| IND-017 | Highest-family lookbacks | Extremes | `Highest(series,n)`; `HHV(series,n)`; `HighestBars(series,n)`; `SinceHigh(series,n)` | `HHV` | level plus bars-since variants | `H` by default, other OHLCV series where supported | Public supported | First-class public | Native shared-indicator + runtime evaluator | `indicators_v2 + expr_eval` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Dynamic runtime-window forms exist in audited contexts. |
| IND-018 | Lowest-family lookbacks | Extremes | `Lowest(series,n)`; `LLV(series,n)`; `LowestBars(series,n)`; `SinceLow(series,n)` | `LLV` | level plus bars-since variants | `L` by default, other OHLCV series where supported | Public supported | First-class public | Native shared-indicator + runtime evaluator | `indicators_v2 + expr_eval` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Dynamic runtime-window forms exist in audited contexts. |
| IND-019 | Sum | Rolling statistic | `Sum(series,n)` | none | single series | supported series | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Public today. |
| IND-020 | PercentRank | Rolling statistic | `PercentRank(series,n)` | none | single series | supported series | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Public today. |
| IND-021 | Regression/statistics basics | Regression/statistics | `Slope(series,n)`; `LinReg(series,n)`; `Correl(a,b,n)`; `Median(series,n)` | none | single series per call | supported series | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Core DSL coverage | Grouped family row for the currently shipped regression/statistics subset. |
| IND-021a | Cross-universe correlation | Regression/statistics | `CorrelAvg(filter,expr,n[,spearman[,log]])`; `CorrelMed`; `CorrelMin`; `CorrelMax`; `CorrMinSym`; `CorrelMaxSym` | `CorrelMinSym` | aggregate or 1-based symbol number | shared universe matrices | Public supported | First-class public | Shared library evaluator | `engine.library` | Live use remains separately gated; `log=1` is refused | Validator | RealTest guide + compatibility spec | Numerical oracle + imported strategy | Pearson and Spearman forms are executable. The RealTest per-evaluation logging side effect is intentionally not emulated. |
| IND-022 | TrueRange / TR | Volatility | target public form `TR()` or `TrueRange()` | `TR`, `TrueRange` | single series | `H`, `L`, `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2 + expr_analysis + indicator_registry` | No explicit live restriction for matrix form | Validator + autocomplete | Spec matrices | Targeted runtime tests | The no-arg aliases are now first-class across registry/request derivation, validator/editor surfaces, and focused tests. |
| IND-023 | VolRank | Ranking/helper | `VolRank(period)`; `VolRank(V, period)` | `VolRank` | single series percentile rank | `V` | Public supported | First-class public for rolling form | Native shared-indicator | `indicators_v2 + indicator_registry + expr_analysis` | No explicit live restriction for rolling form | Validator + autocomplete | Spec matrices | Targeted runtime tests | This row covers the rolling `vol_rank_n` family now surfaced as DSL syntax. Separate helper-backed full-universe compat semantics are intentionally not collapsed into this row. |
| IND-024 | PercentRankN | Ranking/helper | `PercentRankN(pctl, expr, count)` | none | single series | static inner expression | Public supported | First-class public | Engine analysis rewrite | `engine.analysis + engine.run + engine.rt_funcs` | No explicit live contract | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused engine + validator + importer coverage | Current engine rewrites and computes this family, and the public validator/importer/default-Photon surfaces are now aligned. |
| IND-025 | KER | Helper indicator | `KER(10)`; `KER(C,10)` | `KER` | single series | `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Focused Photon + V2 + AST tests | KER is now first-class on the default Photon/shared-cache path and the V2 cache. |
| IND-026 | ATHC | Helper indicator | `ATHC()` | `ATHC` | single series | `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_REFERENCE | Focused Photon + V2 + AST tests | ATHC is now first-class on the default Photon/shared-cache path and the V2 cache. |
| IND-027 | HMA | Moving average | `HMA(series,n)` | `HAvg` | single series | `C` | Public supported | First-class public | Library-backed shared/V2 indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused shared-cache + V2 + analysis coverage | Hull MA now ships on the default Photon shared-cache path and the V2 cache with deterministic registry naming. |
| IND-028 | KAMA | Moving average | `KAMA(series,n)` | none | single series | `C` | Public supported | First-class public | Library-backed shared/V2 indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused shared-cache + V2 + analysis coverage | Kaufman Adaptive MA now ships on the default Photon shared-cache path and the V2 cache. |
| IND-029 | CRSI | Momentum | `CRSI(roc_rank_len, rsi_price_len, rsi_streak_len)` | none | single series | `C` | Public supported | First-class public | Library-backed shared/V2 indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused shared-cache + V2 + analysis coverage | Connors RSI now ships on the default Photon shared-cache path and the V2 cache. |
| IND-030 | SAR | Trend | `SAR(accel,max)` | `SarF` in RT docs | single series | `H`, `L`, `C` | Public supported | First-class public | Library-backed shared/V2 indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused shared-cache + V2 + analysis coverage | Parabolic SAR now ships on the default Photon shared-cache path and the V2 cache. |
| IND-031 | SuperTrend | Trend | `SuperTrend(len,mult)` | none | value plus direction-style family output | `H`, `L`, `C` | Public supported | First-class public | Library-backed shared/V2 indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused shared-cache + V2 + analysis coverage | SuperTrend now ships on the default Photon shared-cache path and the V2 cache with canonical `supertrend_period_multiplier` naming aligned to runtime matrices. |
| IND-032 | STOCHRSI | Momentum | `STOCHRSI(...)` | none | single series or fielded family depending final design | `C` | Public supported | First-class public | Library-backed shared/V2 indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused shared-cache + V2 + analysis coverage | Stochastic RSI now ships on the default Photon shared-cache path and the V2 cache. |
| IND-033 | MFI | Volume/momentum | `MFI(n)` | none | single series | `H`, `L`, `C`, `V` | Public supported | First-class public | Library-backed shared/V2 indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused shared-cache + V2 + analysis coverage | Money Flow Index now ships on the default Photon shared-cache path and the V2 cache. |
| IND-034 | Keltner Channel family | Volatility | `KCTOP(...)`; `KCBOT(...)`; `KCMID(...)` | `KBTop`, `KBBot` RT spellings | upper/lower/mid channel outputs | `H`, `L`, `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2 + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused engine + validator coverage | First-class Photon support now ships with deterministic naming aligned to compiler/runtime matrix keys. |
| IND-035 | HVOL / NATR | Volatility | `HVOL(n)`; `NATR(n)` | none | single series | `H`, `L`, `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused engine + validator + V2 coverage | Annualized log-return volatility and normalized ATR now ship on the default Photon path. |
| IND-036 | Donchian family | Volatility | `DCTOP(n)`; `DCBOT(n)`; `DCMID(n)` | `Donchian` family naming | upper/lower/mid channel outputs | `H`, `L`, `C` | Public supported | First-class public | Native shared-indicator | `indicators_v2` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused engine + validator coverage | First-class Photon support now ships for upper, lower, and mid channel forms. |
| IND-037 | Beta | Regression/statistics | `Beta(series, benchmark, n)` | none | single series | two aligned series plus lookback | Public supported | First-class public | Mixed request + analysis rewrite backing | `indicator_registry + indicators_v2 + engine.analysis + engine.run + engine.rt_funcs` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused engine + compiler + validator + importer coverage | Base-pair Beta lowers through the registry to shared/V2 matrices, and arbitrary static-expression Beta runs through the analysis-rewrite/runtime path on the default Photon engine. |
| IND-038 | Promoted regression/statistics subset | Regression/statistics | `RankN(rank, expr, n)`; `RSquared(series,n)`; `Spearman(series1, series2, n)`; `Skewness(series,n)`; `Kurtosis(series,n)`; `StdErr(series, {x_series,} n)`; `SumSQ(series,n)` | none | single series per call | static or base-backed series depending family | Public supported | First-class public | Mixed request + post-process + analysis rewrite backing | `indicator_registry + indicators_v2 + engine.analysis + engine.run + engine.rt_funcs` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused engine + compiler + AST + validator coverage | `RankN`, `Spearman`, and pair-form `StdErr` use analysis rewrites for arbitrary static expressions on the default Photon engine; `RSquared`, `Skewness`, `Kurtosis`, `StdErr(series,n)`, and `SumSQ` also lower to registry-backed matrices for simple base forms and support arbitrary static expressions through post-process dispatch. |
| IND-039 | ADL | Volume/money flow | `ADL()` | `AD` in some backends | single series | `H`, `L`, `C`, `V` | Public supported | First-class public | Library-backed shared/V2 indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused shared-cache + V2 + analysis coverage | Accumulation/Distribution Line now ships on the default Photon shared-cache path and the V2 cache. |
| IND-040 | CMF | Volume/money flow | `CMF(n)` | none | single series | `H`, `L`, `C`, `V` | Public supported | First-class public | Library-backed shared/V2 indicator | `indicators_v2 + engine_v2.indicators + indicator_registry` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused shared-cache + V2 + analysis coverage | Chaikin Money Flow now ships on the default Photon shared-cache path and the V2 cache. |
| IND-041 | Scalar statistical helpers | Scalar helpers | `CDF(value)`; `ICDF(value)`; `MinN(n, value1, value2, ...)` | none | scalar or row-wise value per call | arbitrary scalar or per-row expressions | Public supported | First-class public | Runtime evaluator + static compiler folding | `expr_eval + engine.library + engine.compiler` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused evaluator + compiler + engine + importer coverage | These are not shared-cache indicator families. They are public through the scalar/vector evaluator, compile to the default Photon static matrix path, and run cleanly in default-engine strategies. |
| IND-042 | Promoted medium volume subset | Volume/money flow | `PVT()`; `EOM(n)`; `VO(fast, slow)`; `ChaikinOsc(fast, slow)` | `VolumeOsc` product-spec naming | single series per call | `H`, `L`, `C`, `V` or subset depending on family | Public supported | First-class public | Runtime + V2 indicator | `engine_v2.indicators + expr_analysis + indicator_registry + engine.run` | No explicit live restriction | Validator + autocomplete | DSL_COMPLETE_PRODUCT_SPEC | Focused validator + engine + V2 coverage | `PVT`, `EOM`, `VO`, and `ChaikinOsc` are already real on the default Photon path and the V2 cache; this row closes the stale docs/traceability gap rather than a missing runtime implementation. |

## Notes

This catalog stays at the family level so it remains readable and maintainable.
- The matrix intentionally prioritizes:
  - what is public now
  - what is already in code but not public
  - the highest-value missing intended families from the complete-product spec
- The [DSL reference](../DSL_REFERENCE.md) lists the shipped indicators and the unsupported `Random` function.
- Semantic closure details now belong in `DSL_INDICATOR_SEMANTICS_MATRIX.md` so this file can remain a readable public catalog rather than a mixed catalog-and-test ledger.
- The current branch no longer has open truthfulness gaps inside the shipped first-class indicator family set; remaining program work sits in runtime/governance closure outside this catalog.
