# Selector-First Bounded Workflow Quick Reference

This file is a supporting reference for the current selector-first workflow family.

`docs/reference/DSL_REFERENCE.md` remains the single public DSL authority for syntax and legality.

## Current-Session Frozen Selector Outputs

| Output | Meaning | Typical use |
|---|---|---|
| `SelectedToday` | the frozen selected-symbol-day gate for the current session | `entry_setup`, `setup_skip`, or `entry_skip` |
| `SelectionScore` | frozen selector score for the chosen symbol-day | `setup_score` or diagnostics |
| `SelectionRank` | frozen per-scope rank after tie-break | diagnostics or bounded rank-aware routing |
| `EligibleToday` | frozen boolean eligibility state before selection | `setup_skip` and diagnostics |

## Previous-Session Carry Outputs

| Output | Meaning | Typical use |
|---|---|---|
| `SelectedPrevSession` | fail-closed carried selected-symbol-day gate from the previous authoritative session for the same selector scope | next-session open or ORB entry gating |
| `SelectionScorePrevSession` | fail-closed carried selector score from the previous authoritative session for the same selector scope | diagnostics or bounded next-session ranking |
| `SelectionRankPrevSession` | fail-closed carried selector rank from the previous authoritative session for the same selector scope | diagnostics or bounded next-session routing |
| `EligiblePrevSession` | fail-closed carried boolean eligibility from the previous authoritative session for the same selector scope | next-session `setup_skip` and diagnostics |

## Helper Families And Inputs

| Slice | Current bounded names | Notes |
|---|---|---|
| `M1` opening-session helpers | `OpeningReturn(...)`, `SameClockRVOL(...)`, `OpeningRangeATR(...)` | bounded workflow helpers; not promoted into the public DSL reference yet |
| `M2` premarket helpers | `PremarketOpen()`, `PremarketHigh()`, `PremarketLow()`, `PremarketClose()`, `PremarketVolume()`, `PremarketDollarVol()`, `PremarketVWAP()`, `PremarketGap()`, `PremarketDollarVolVsADV()`, `PremarketRangeATR()`, `PremarketVWAPDistance()`, `PremarketCloseLocation()` | requires real extended-hours bars for realistic use |
| `M3` event-day realism matrices | `CanShort`, `BorrowFee`, `SsrActive`, `HaltState`, `LuldState`, `SpreadBps` | matrix-and-option based realism, not a new helper family |
| `M3` event-day realism options | `event_realism`, `event_realism_ambiguity_mode`, `event_realism_spread_slippage_factor`, `event_realism_participation_bps` | fill-path realism only |

## Support Surface Summary

| Workflow surface | Current support class | Important boundary |
|---|---|---|
| RTH selector-first opening workflow | bounded backtest public support | dense engine default |
| Premarket selector-first workflow | backtest-first preview | requires explicit extended-hours data contract |
| Event-day realism workflow | bounded backtest public support | backtest-only realism controls |
| Sparse selected-symbol-day replay | bounded backtest public support | opt-in, flat-by-session, selected-symbol-day gated only |
| Live selector provenance and named close-boundary cohorts | bounded live support | provenance inspection plus the named `equity_regular_session_proxy_close_market` and `equity_regular_session_exact_moc` late-day cohorts only |

## Canonical Examples

- `examples/strategy_library/intraday/selector_first_opening_shock_continuation.py`
- `examples/strategy_library/intraday/selector_first_premarket_gap_and_go.py`
- `examples/strategy_library/intraday/selector_first_event_day_short_fade.py`

## Inspection Surfaces

- GUI and MCP backtest results persist compact `selector_summaries`.
- `get_run_result_summary` in MCP returns those compact `selector_summaries` without the heavy raw artifact blob.
- `GET /deployments/{id}/snapshot` exposes a non-frozen deployment preview when live selector provenance is available.
- `GET /runs/{id}` exposes the frozen planned or approved selector provenance and input-contract hash.

## Non-Goals

- broad promotion of selector helper names into `docs/reference/DSL_REFERENCE.md`
- mixed dense and sparse portfolio routing
- multi-freeze or re-freeze session semantics
- broad live release claims beyond the named `equity_regular_session_proxy_close_market` and `equity_regular_session_exact_moc` cohorts
