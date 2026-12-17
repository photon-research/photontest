# DSL Library And Data-Block Cookbook

Date: 2026-04-16  
Status: current public recipe cookbook  
Authority: public cookbook for recipe-style library and data-block usage on the Photon DSL surface

## Purpose

This cookbook documents recipe patterns that are intentionally public on the library/data-block path rather than as stock DSL primitives.

Use this when a migration needs shared expressions, ranking recipes, regime filters, breadth formulas, or compatibility aliases that should remain outside the stock indicator/function catalog.

See the [DSL reference](../../reference/DSL_REFERENCE.md) for supported syntax.

## Core Rules

1. Prefer public first-class DSL features when a direct surface exists.
2. Use `library` for shared expressions and portfolio-level recipe logic.
3. Use `engine_options={"use_library_data_block": True}` when you need the documented data-block/compatibility recipe path.
4. Define every recipe name yourself. The legacy helper layer was removed on 2026-11-16: `with_realtest_helpers` and `use_legacy_helpers` set to True raise an error, and the engine no longer injects helper matrices or overwrites your `CanTrade`.

## Recipe 1: Eligible symbols and market breadth

```python
library = {
    "LiquidityRank": "#rank(MA(C * V, 15))",
    "CanTrade": "LiquidityRank <= 30 and PeriodSelected",
    "ReadyForBreadth": "CanTrade and C > 0 and MA(C, 50) > 0",
    "MarketBreadth": "#avg(if(ReadyForBreadth, C > MA(C, 50), nan))",
}

engine_options = {"use_library_data_block": True}
```

Notes:

- `MarketBreadth` is the share of eligible symbols with prices above their 50-day average. `#avg` skips rows without a valid price or average.
- `PeriodSelected` is the built-in mask for the active analysis date window.
- `#rank` ranks the loaded symbols. To keep ranks from a wider universe when loading a subset, compute them across that wider universe and supply the result as a data column.
- Matrices ending in `_full` are data inputs to compatibility recipes.

## Recipe 2: BTC Regime Filters

```python
library = {
    "btc_above_average": "Extern(BTCUSDT, C > MA(C, 100))",
    "btc_trend_quality": "Extern(BTCUSDT, KER(15) > 0.4)",
}

engine_options = {"use_library_data_block": True}
```

Notes:

- `BTCUSDT` must exist in the loaded universe.
- `KER(15)` measures how directly the price moved over 15 bars. The ratio is higher when the move has fewer reversals.

## Recipe 3: RealTest-Style Allocator Aliases

```python
library = {
    "quantity_multiplier": "1 + 0*C",
    "max_positions_multiplier": "0.9 + 0*C",
    "basemaxexposure": "1 + 0*C",
    "maxlongnetexposure": "1 + 0*C",
    "maxshortnetexposure": "1 + 0*C",
}

engine_options = {"use_library_data_block": True}
```

Notes:

- `use_library_data_block=True` copies these into the older `*_rt` alias names, which the allocator also accepts.
- Replace the placeholder formulas with portfolio-specific logic.
- Treat this as a documented recipe bundle, not as a public stock DSL family.

## Recipe 4: Volatility and position sizing

```python
library = {
    "RangeFraction": "ATR(14) / C",
    "AverageRange": "#avg(if(CanTrade and RangeFraction > 0, RangeFraction, nan))",
    "PositionWeight": "if(RangeFraction > AverageRange, 0.02, 0.04)",
}

engine_options = {"use_library_data_block": True}
```

Notes:

- Define `CanTrade` as in Recipe 1. Gate entries on `CanTrade and RangeFraction > 0` and use `PositionWeight` in `quantity_expr` with `qty_type="percent"`.
- The example assigns 2% of equity to symbols whose relative range exceeds the eligible-universe average, and 4% to the rest.

## Recipe 5: Shared Library Variables For Strategy Coordination

Use `library` to define reusable gates or ranking inputs once and consume them across multiple strategies.

```python
library = {
    "trend_ok": "C > MA(C, 200)",
    "risk_gate": "ATR(14) / C < 0.05",
    "rank_signal": "ROC(C, 20)",
}
```

Then reuse those names inside strategy fields such as `entry_setup`, `setup_score`, `setup_skip`, and `quantity_expr`.

## Recipe 6: Compatibility Aliases During Migration

When migrating an older RealTest-style config, prefer:

1. canonical Photon expressions in the strategy fields
2. recipe-layer compatibility names in `library`
3. `use_library_data_block=True` only where the recipe path explicitly needs it

That keeps the public stock DSL smaller while still giving a reproducible migration path.

## Current Boundaries

This cookbook does not make the following families stock DSL support:

- the matrices the removed legacy helper layer used to inject
- broad cross-strategy runtime intrinsics beyond the documented `Extern()` subset
- treating the public `ta.*` namespace as part of the recipe layer or as a substitute for first-class or recipe-backed migrations

See the [RealTest compatibility guide](../../reference/REALTEST_COMPATIBILITY.md) for support by feature.
