# DSL RealTest Compatibility Matrix

Date: 2026-04-16  
Status: current compatibility inventory  
Authority: broad RealTest compatibility ledger for the complete-product DSL program

## Purpose

This file is the broad compatibility companion to `DSL_REALTEST_GAP_MATRIX.md`.

Use it when the question is not "what exact six-state repo reality applies?" but rather:

- is a RealTest-visible family supported now
- translated into a canonical Photon surface
- only partially covered
- or explicitly rejected

## Inputs

This matrix is derived from the current audited family inventory and the active repo surface, using:

- [RealTest documentation](https://mhptrading.com/docs/)
- importer normalization in `photontest/realtest_normalize.py` (the legacy helper layer, `photontest/realtest_helpers.py`, was removed on 2026-11-16)
- active strategy/library corpus examples under `examples/strategy_library/` and related parity fixtures
- current reconciliation/tests referenced by the traceability and gap ledgers

## Compatibility Classes

| compatibility_outcome | meaning |
|---|---|
| `Supported` | The family has a usable public path today, either directly or as a documented recipe with equivalent intended semantics. |
| `Translated` | The RealTest form is intentionally rewritten into a canonical Photon form. |
| `Partial` | The family is only partially covered today because support is narrow, audited only in bounded contexts, implemented-but-underdocumented, or still missing meaningful long-tail variants. |
| `Rejected` | The family is intentionally out of scope and should point to a tested workaround note. |

The more detailed six-state repo reality remains in `DSL_REALTEST_GAP_MATRIX.md`.

## Matrix

August 2026 additions: arbitrary `Correl`/`Beta`/`Spearman` pairs with static-symbol `Extern` are supported through the shared rolling kernel. Static runtime `Extern` strategy/StatsGroup/combined scopes, filled-only `PositionSum`, current-cycle `SetupSum`/`OrderSum`, and RTS `EntrySkip` are supported in their documented field cohort. These are bounded context semantics, not a general RealTest interpreter. Benchmark beta caps are Photon-native extensions rather than claimed RealTest equivalence.

| rt_id | family | compatibility_outcome | compatibility_mode | detailed_repo_reality | notes |
|---|---|---|---|---|---|
| RT-001 | Core moving-average and baseline momentum set | Supported | Direct | Public supported | Direct public first-class support. |
| RT-002 | Extended moving-average set | Supported | Direct | Public supported | Direct public first-class support. |
| RT-003 | Trend and oscillator baseline set | Supported | Direct | Public supported | Direct public first-class support. |
| RT-004 | Bollinger family | Supported | Direct | Public supported | Importer warning drift is closed on the public path. |
| RT-005 | True range alias group | Supported | Direct | Public supported | `TR()` / `TrueRange()` are public aliases. |
| RT-006 | Extreme-window family | Supported | Direct | Public supported | Includes audited runtime-scalar support in bounded contexts. |
| RT-007 | Rolling-stat basics | Supported | Direct | Public supported | Direct public support. |
| RT-008 | Count/streak family | Supported | Direct | Public supported | Direct public support. |
| RT-009 | SinceTrue and BarsSince-style family | Supported | Direct | Public supported | `BarsSince(...)` is the documented public alias and remains backed by the canonical `SinceTrue(...)` helper. |
| RT-010 | Cross and Ref helper family | Partial | Direct | Partial public support | `Cross` is aligned. `Ref` is intentionally bounded to lookback-only audited exit-field runtime fallback over matrix-backed series, with ordinary `series[n]` lookbacks remaining the preferred public form for standard history access. Replacement: use `series[n]` for ordinary history; `Ref` outside the audited exit-field fallback is not a shipped surface. |
| RT-011 | Available-bars compatibility rewrites | Translated | Translation | Importer-translated | Intentional compatibility rewrite surface. |
| RT-012 | PercentRankN | Supported | Direct | Public supported | Direct public first-class support. |
| RT-013 | VolRank | Partial | Direct | Public supported for rolling form | Rolling `VolRank(period)` is the only first-class public surface. Exact full-universe ranks are not computed by the engine and are not an implied pending stock primitive promotion. The automatic `VolRank` to `VolRank_full` rewrite was removed on 2026-11-16. Replacement: `VolRank(period)` for rolling rank; for exact full-universe rank, supply it as data (for example a precomputed `VolRank_full` column bound in the Library) or compute it in the Library. |
| RT-014 | MarketCapRank and full-universe rank compat | Supported | Recipe | Public supported | Documented library/data-block recipe path. |
| RT-015 | Universal former helper indicators | Supported | Direct | Public supported | `KER` / `ATHC` are first-class now; they no longer come from the legacy helper layer, which was removed on 2026-11-16. |
| RT-016 | BTC-specific regime helpers | Supported | Recipe | Public supported | Public recipe path rather than stock DSL primitive. |
| RT-017 | RealTest-style portfolio helper bundle | Supported | Recipe | Public supported | Public recipe/data-block path rather than stock DSL primitive. The engine no longer injects these names or overwrites a user's `CanTrade` (legacy helper layer removed on 2026-11-16). |
| RT-018 | Advanced moving-average gap | Supported | Direct | Public supported | High-value parity family is shipped. |
| RT-019 | High-value oscillator gap | Supported | Direct | Public supported | High-value parity family is shipped. |
| RT-020 | Secondary oscillator long tail | Supported | Direct | Public supported | Current first-class long-tail set is shipped. |
| RT-021 | Volatility expansion gap | Supported | Direct | Public supported | Keltner/HVOL/NATR/Donchian shipped. |
| RT-022 | Regression/statistics expansion gap | Supported | Direct | Public supported | Mixed-backing family is publicly shipped. |
| RT-023 | Cross-sectional public baseline | Supported | Direct | Public supported | Direct public support. |
| RT-024 | Cross-sectional expansion already in code | Supported | Direct | Public supported | Public docs/validator/runtime are aligned. |
| RT-025 | Cross-sectional long-tail selectors and grouped forms | Supported | Direct | Public supported | `#denserank`, `#highest`, `#lowest`, `#oneperdate`, `#onepersym`, `#bysect`, and `#byindu` are all shipped on the default Photon path. Broader grouping dimensions beyond the shipped sector and industry wrappers would be new scoped work rather than unresolved current-surface debt. |
| RT-026 | Narrow `S.*` allocator/runtime aliases | Supported | Direct | Public supported | Narrow alias set is public. |
| RT-027 | Broad `S.*` strategy/portfolio state | Partial | Direct | Partial public support | The audited strategy-state subset is the intended public boundary on this branch. Broader strategy-state identifiers remain explicit follow-on work rather than an implied pending expansion of the shipped surface. Replacement: none general — use the audited subset, or compute the quantity in a library/data-block entry. |
| RT-028 | `Extern()` family | Partial | Direct | Public supported | Static-symbol pure-market research expressions are supported across canonical matrix-backed fields with exact-date alignment and no forward fill. Dependency markers and the flat-strategy gate remain supported. Broader cross-strategy runtime state is rejected. The new research surface is Photon-native unless frozen RealTest evidence proves the exact semantics. |
| RT-029 | Basic calendar/session identifiers | Supported | Direct | Public supported | Direct public support. |
| RT-030 | `PeriodSelected` and advanced date/time helpers | Supported | Direct | Public supported | Current audited helper set is shipped. |
| RT-031 | `sqr()` math alias | Supported | Direct | Public supported | Direct public helper support. |
| RT-032 | Medium volume/money-flow expansion | Supported | Direct | Public supported | Direct public first-class support. |
| RT-033 | StatsGroup portfolio-wide constraints | Supported | Direct | Public supported | The normalized contract jointly enforces `MaxSameSym`, position/new-position, invested, and long/short/net/gross exposure caps. Unknown group keys fail visibly instead of being ignored. Frozen RealTest parity evidence covers the supported cap rows; live use remains separately gated. |
| RT-034 | Cross-universe correlation | Supported | Direct | Public supported | `CorrelAvg`, `CorrelMed`, `CorrelMin`, `CorrelMax`, `CorrMinSym`/`CorrelMinSym`, and `CorrelMaxSym` execute against shared universe matrices with Pearson or Spearman correlation. Symbol forms return stable 1-based symbol numbers. The optional RealTest individual-correlation logging side effect is refused rather than silently dropped. |

## Current Bottom Line

- No active family in this matrix is currently classified as `Rejected`.
- The remaining partial rows are the honest statement of what is still not complete on the RealTest-visible surface.
- The canonical six-state source of truth remains `DSL_REALTEST_GAP_MATRIX.md`.
