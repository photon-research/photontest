# DSL RealTest Migration Examples

Date: 2026-04-16  
Status: current migration example index  
Authority: curated example map for common RealTest-style migration patterns

## Purpose

This document points to concrete example files that demonstrate common RealTest-style migration patterns on the current Photon surface.

It is not a second reference manual. It is the example companion to:

- `DSL_REALTEST_TO_PHOTON_TRANSLATION_GUIDE.md`
- `DSL_LIBRARY_DATABLOCK_COOKBOOK.md`
- `DSL_REFERENCE.md`

## Example Map

| Migration pattern | Example | Notes |
|---|---|---|
| RealTest-style single-strategy translation basics | `examples/working_strategies.py` and `examples/mean_reversion_strategies.py` | Demonstrates direct Photon momentum, mean-reversion, RSI, and moving-average patterns without helper-era wrappers. |
| BTC regime recipe migration | `examples/strategy_library/crypto/btc_regime_recipe.py` | Demonstrates the documented recipe path for BTC regime helpers. |
| Shared-cash Extern gating | `examples/strategy_library/rotation/risk_on_risk_off.py` | Demonstrates current Photon shared-cash sleeve coordination with audited `Extern(@strategy, Shares = 0)` gating. |
| Portfolio/helper recipe migration | `docs/guides/dsl/DSL_LIBRARY_DATABLOCK_COOKBOOK.md` | Canonical recipe authority for `CanTrade`, `MarketCapRank`, breadth, and allocator-style helper migrations. |
| Canonical trailing-stop breakout pattern | `examples/strategy_library/trend/breakout_trailing_stop.py` | Demonstrates a common direct-DSL trend/trailing pattern without helper-bridge dependence. |
| Broad `S.*` state migration | This document, "Broad `S.*` State Migration" | Shows how to route audited `S.*` identifiers by field and avoid broad state claims. |
| `Extern()` migration boundaries | This document, "`Extern()` Migration Examples" | Shows promoted flat-position gating, cross-symbol recipe use, and live-rejected runtime-state reads. |
| Full-universe rank recipe | This document, "Full-Universe Rank Recipe" | Shows how to supply `MarketCapRank_full` / `VolRank_full` as data for exact full-universe semantics. |
| `Ref()` migration | This document, "`Ref()` Migration Examples" | Shows preferred `C[1]` lookbacks and the bounded `Ref(C, 1)` compatibility route. |
| EventList migration | This document, "EventList Migration" | Materializes point-in-time events as explicit input columns before execution. |
| Orders mode / Tomorrow's Orders | This document, "Orders Mode / Tomorrow's Orders" | Shows the bounded first-class order-sheet workflow from existing broker-neutral order artifacts. |

## Pattern Coverage

### Mean-reversion and ranking

- See `examples/mean_reversion_strategies.py` for direct mean-reversion entry and exit patterns on the current Photon surface.
- Use `DSL_LIBRARY_DATABLOCK_COOKBOOK.md` for ranking, allocator, and helper-style migrations; the older helper-era RealTest recreation demo remains legacy reference material rather than a current migration example.

### Portfolio-style helper migration

- Use `DSL_LIBRARY_DATABLOCK_COOKBOOK.md` as the canonical migration authority for recipe-backed helper logic like `CanTrade`, `MarketCapRank`, breadth gates, and allocator aliases.
- Use `examples/strategy_library/crypto/btc_regime_recipe.py` for a concrete documented helper-to-recipe migration pattern.

### Recipe-backed regime filters

- See `examples/strategy_library/crypto/btc_regime_recipe.py` for the documented BTC regime path.

### Direct canonical Photon patterns

- See `examples/working_strategies.py` for simple single-strategy momentum, RSI, and moving-average translations on the default Photon path.
- See `examples/strategy_library/rotation/risk_on_risk_off.py` for current shared-cash coordination and mutual-exclusion gating.
- See `examples/strategy_library/trend/breakout_trailing_stop.py` for a direct Photon pattern that replaces older workaround-heavy trailing logic.

### Broad `S.*` State Migration

Start every non-trivial `.rts` migration with:

```bash
photontest rt-audit path/to/strategy.rts
```

The audit class tells you whether the state reference is direct, translated, recipe-backed, live-rejected, or unsupported.

RealTest-style active-position exit state:

```text
ExitRule: S.M2M > 100 or S.MAE < -50
```

Photon migration:

```python
exit_rule = "S.M2M > 100 or S.MAE < -50"
```

This is a field-bound example: `S.M2M`, `S.MAE`, and `S.MFE` are part of the audited active-position exit surface. Do not move that same expression into `entry_setup`, `setup_score`, or entry-price fields.

RealTest-style strategy-period entry filter:

```text
EntrySetup: S.WinPct > 0.55 and C > MA(C, 50)
```

Photon migration:

```python
entry_setup = "C > MA(C, 50)"
setup_skip = "S.WinPct < 0.55"
```

`setup_skip` is evaluated at allocator time and is the right place for the audited prior-period `S.WinPct` gate. This is not blanket broad `S.*` support; only the documented field-specific subset should be used.

### `Extern()` Migration Examples

Promoted cross-strategy flat-position gate:

```text
EntrySetup: C > MA(C, 20) and Extern(@Leader, Shares = 0)
```

Photon migration:

```python
entry_setup = "C > MA(C, 20) and Extern(@Leader, Shares = 0)"
```

Cross-symbol regime or helper expression:

```python
library = {
    "spy_regime": "Extern(SPY, C > MA(C, 200))",
}
```

Manual-review / live-rejected broad runtime-state read:

```text
EntrySetup: Extern(@Leader, FillPrice > 0) and C > O
```

`Extern(@Leader, FillPrice > 0)` should be treated as `live-rejected` by the audit surface and should not be marketed as a promoted live path. Migrate it by rewriting the dependency into an audited state field, precomputed feature, or explicit Python strategy logic with tests.

### Full-Universe Rank Recipe

RealTest helper-style full-universe ranks should use the library/data-block recipe rather than stock DSL primitive assumptions:

```python
library = {
    "MarketCapRank": "#rank(Extra)",
    "VolRank": "#rank(MA(V*C, 25))",
    "CanTrade": "MarketCapRank <= 75 and VolRank <= 30 and PeriodSelected",
}

engine_options = {"use_library_data_block": True}
```

For exact RealTest-style full-universe semantics, supply precomputed full-universe ranks as data columns, for example `MarketCapRank_full` and `VolRank_full`, and point the Library names at them:

```python
library = {
    "MarketCapRank": "MarketCapRank_full",
    "VolRank": "VolRank_full",
    "CanTrade": "MarketCapRank <= 75 and VolRank <= 30 and PeriodSelected",
}
```

Photon no longer swaps `VolRank` or `MarketCapRank` for these columns by itself; that automatic rewrite was removed on 2026-11-16 with the legacy RealTest helpers.

If those columns are absent, the recipe ranks over the loaded universe subset. That is usable for Photon research, but it is not exact full-universe RealTest parity.

### `Ref()` Migration Examples

Prefer direct Photon lookbacks for normal historical access:

```text
RealTest: Ref(C, 1) > Ref(MA(C, 20), 1)
Photon:   C[1] > MA(C, 20)[1]
```

`Ref(C, 1)` remains a bounded compatibility helper, but `C[1]` is the clearer public form for ordinary lookbacks. Do not use negative offsets or broad indirect `Ref()` forms as if they were source-compatible RealTest parity.

### EventList Migration

Photon preserves RealTest `EventList` source metadata but does not execute the file's
join semantics. Materialize each point-in-time event into the resolved date/symbol input
before the run, preserving the event source and effective timestamp in data provenance.
For an input column named `earnings_event`, a strategy can then gate event dates with:

```python
strategy = {
    "setup_skip": "earnings_event != 0",
}
```

Missing event rows must remain missing or use a declared neutral value established by
the input contract; do not backfill future event knowledge. This is an explicit Photon
data recipe, not a lowering of RealTest `EventList` execution semantics.

### Orders Mode / Tomorrow's Orders

RealTest `Orders:` / Tomorrow's Orders scripts are still not imported as executable `.rts` source:

```text
Orders:
    Output: Tomorrow
```

Current `.rts` import status: `photontest rt-audit` should surface RealTest `Orders:` sections as `unsupported` rather than letting the script proceed to a misleading backtest run.

Current Photon order sheet: `photontest -orders SCRIPT` writes tomorrow's orders as a file and never sends one. PhotonLive Pro (a separate paid product) adds `photontest-live tomorrow-orders`, which turns an existing broker-neutral `OrderExport` artifact, or a JSON list of `PendingOrderSpec` records, into a deterministic CSV/JSON order sheet without starting the daemon or touching broker APIs.

```bash
photontest-live tomorrow-orders order_export.json --output tomorrow_orders.csv
photontest-live tomorrow-orders pending_orders.json --deployment-id dep1 --session-id 2026-06-22 --format json
```

This is first-class as an operator/export workflow, but it is deliberately bounded: it does not translate RealTest `Orders:` source, evaluate strategy data, fetch broker positions, submit/cancel broker orders, or certify live parity. Treat the input artifact as the audited handoff from a prior strategy evaluation or live dry-run.

## Migration Advice

Use these examples as pattern templates, not as proof that every RealTest function is already first-class.

When adapting a script:

1. Check the compatibility matrix first.
2. Prefer direct first-class indicators and operators.
3. Use the recipe cookbook for portfolio/helper families.
4. Use user-defined variables where the strategy logic is proprietary or intentionally not productized.
