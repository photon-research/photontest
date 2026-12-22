# RealTest To Photon Translation Guide

Date: 2026-04-16  
Status: current migration guide  
Authority: public translation guide for RealTest-style strategy migration into Photon DSL

## Purpose

This guide explains how to translate common RealTest-visible patterns into the current public Photon surface.

Use this file when you need to answer one of these questions:

- what is the Photon equivalent of a RealTest indicator or helper
- when does Photon support a pattern directly versus through translation versus through a recipe
- where are the current boundaries of the public contract

For supported features and PhotonTest's own rules, see
[PhotonTest and RealTest-style scripts](../../PHOTONTEST_AND_REALTEST.md).

## Translation Rules

### 1. Prefer direct first-class Photon names when they exist

Examples:

| RealTest-style form | Photon form | Notes |
|---|---|---|
| `TR` / `TrueRange` | `TR()` or `TrueRange()` | Direct public aliases. |
| `MA`, `EMA`, `WMA`, `DEMA`, `TEMA`, `VWMA` | Same names | Direct public support. |
| `HHV`, `LLV` | `Highest(...)`, `Lowest(...)` or same aliases | Direct public support. |
| `PercentRankN`, `RankN`, `Beta`, `Spearman`, `StdErr`, `SumSQ` | Same names | First-class public support on current Photon path. |
| `ADL`, `CMF`, `PVT`, `EOM`, `VO`, `ChaikinOsc` | Same names | Direct public support. |

### 2. Use Photon canonical forms when the importer translates legacy syntax

Examples:

| RealTest pattern | Photon canonical outcome | Notes |
|---|---|---|
| available-bars expressions like `MA(C, MIN(BarNum, 20))` | internal available-bar canonical forms | Supported through compatibility translation rather than a separate user-facing family. |
| alias-heavy imported scripts | canonical function/operator names | Importer normalization keeps the runtime surface smaller and more explicit. |

### 3. Use documented recipes for portfolio-specific helper behavior

These are intentionally not stock DSL primitives. The engine no longer injects any of them: the legacy helper layer and its `with_realtest_helpers` / `use_legacy_helpers` options were removed on 2026-11-16 (True is an error), so define each name in the Library, the data or a feature provider.

| RealTest/helper family | Photon path | Notes |
|---|---|---|
| Universe ranks, `CanTrade` and breadth | `library` plus `use_library_data_block=True` | Define the ranking and eligibility rules for your portfolio. |
| Cross-symbol regime filters | `Extern(SYMBOL, expr)` in the Library | Use a reference symbol's trend to gate entries in other symbols. |
| RealTest-style allocator aliases | recipe/data-block path | `use_library_data_block=True` still copies base names to the older `*_rt` aliases, but you define the base names. |

### 4. Respect audited bounded runtime surfaces

Some RealTest-visible runtime/state forms are public only in bounded audited contexts.

Examples:

| Family | Current Photon status |
|---|---|
| `S.M2M`, `S.MAE`, `S.MFE`, `S.DDPct`, `S.DDDlr`, `S.DDBars` | Public in audited active-position exit fields |
| `S.Entries`, `S.Exits`, `S.Wins`, `S.Losses`, `S.WinPct`, `S.LossPct`, `S.WinPctAlloc`, `S.LossPctAlloc` | Public in audited runtime-evaluated fields with prior-period semantics in entry-related fields and live current-period semantics in exit fields |
| `PositionSum(expr)` / `SetupSum(expr)` | Public in audited entry-side runtime fields |
| `TradeStatAvg/Min/Max/Sum` | Public on an audited closed-trade subset in runtime-evaluated fields |
| broader `S.*` and `Extern()` intrinsics | Static strategy, StatsGroup, and combined scopes are supported only over the audited state/aggregate catalog in promoted fields; dynamic, nested, or broader trade-lot state remains out of contract |

## Common Migration Patterns

### Trend breakout with trailing exit

RealTest-style idea:

```text
EntrySetup: C > Highest(H, 20)[1]
ExitRule: C < CloseHighSinceEntry - 2 * ATR(14)
```

Photon:

```text
entry_setup="C > Highest(H, 20)[1]"
exit_rule="C < close_high_since_entry - 2 * ATR(14)"
```

### Mean-reversion ranking

RealTest-style idea:

```text
SetupScore: -ROC(C, 3)
EntrySetup: RSI(2) < 10 and Shares = 0
```

Photon:

```text
setup_score="-ROC(C, 3)"
entry_setup="RSI(2) < 10"
```

Use `max_positions`, `setup_score`, `setup_skip`, and `quantity_expr` directly on the Photon strategy config.

### Rank-based eligibility

Define the eligible universe in the Library:

```python
library = {
    "LiquidityRank": "#rank(MA(C * V, 15))",
    "CanTrade": "LiquidityRank <= 30 and PeriodSelected",
}
```

Then enable:

```python
engine_options={"use_library_data_block": True}
```

Notes:

- `LiquidityRank` ranks only the symbols loaded for the run. To retain rankings from a wider universe, supply those ranks as a data column.
- `VolRank(period)` is a separate built-in indicator.

### BTC regime filters

Give every traded symbol access to BTC's trend using the Library:

```python
library = {
    "btc_above_average": "Extern(BTCUSDT, C > MA(C, 100))",
    "btc_trend_quality": "Extern(BTCUSDT, KER(15) > 0.4)",
}
```

### Extern migration rule

Portable public `Extern()` usage is intentionally narrow:

- `Extern(strategy_name)` for dependency markers in compiler fields
- `Extern(@strategy, Shares = 0)` for entry gating in supported contexts
- `Extern(SYMBOL, expr)` for the bounded cross-symbol cohort documented in `docs/reference/DSL_REFERENCE.md`

Treat this as the intended public boundary on this branch, not a temporary shorthand for broader runtime support.

Static `Extern(@strategy, ...)`, `Extern(@StatsGroup, ...)`, and `Extern(@combined, ...)`
are public only in the promoted fields and over the audited state/aggregate catalog. Dynamic or
nested scope switching and broader trade-lot state should not be assumed public.

### Ref migration rule

Portable public `Ref` usage is intentionally narrower than the broad RealTest helper story:

- Prefer ordinary `series[n]` lookbacks for standard historical access.
- `Ref(series, n)` is supported only as a lookback-only helper in the audited exit-field runtime fallback slice.
- Negative offsets or broader forward-looking/indirect `Ref` forms should not be assumed public.

## What Not To Translate As If It Already Exists

These remain intentionally deferred or bounded:

- broader causal/state families beyond the shipped public subset: `Peak` and `Trough` are already public, `UntilTrue` remains bounded/backtest-oriented, and `PeakBars` / `TroughBars` are implemented but still need explicit public-reference promotion before they should be treated as shipped migration defaults
- broader grouped metadata cross-sectional families beyond the shipped `#bysect(...)` and `#byindu(...)` wrappers

The public `ta.*` namespace does exist on the default Photon path, but treat it as an external-backed beta long-tail surface rather than as the preferred migration target for RealTest-first features that already have first-class or recipe-backed paths.

## Where To Look Next

- Use the [DSL reference](../../reference/DSL_REFERENCE.md) for function and operator syntax.
- Use the [field context matrix](../../reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md) to check where expressions can run.
- Use the [library and data-block cookbook](../dsl/DSL_LIBRARY_DATABLOCK_COOKBOOK.md) for more recipes.
- Use the [RealTest import guide](../IMPORT_REALTEST_SCRIPT.md) for a runnable example.
