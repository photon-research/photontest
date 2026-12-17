# Selector-First Guide

Status: user-facing guide for the current bounded selector-first intraday equities surface.

This guide is the shortest path to the shipped selector-first workflow.

Use it when you want to build a daily shortlist once per session, freeze it, and trade only the frozen names through ordinary Photon strategy fields.

This is a workflow guide, not a syntax authority. `docs/reference/DSL_REFERENCE.md` remains the single public DSL authority for shipped syntax and legality.

## Start Here

1. Start with the RTH opening workflow in `examples/strategy_library/intraday/selector_first_opening_shock_continuation.py`.
2. Move to the premarket workflow only when you have real extended-hours bars; use `examples/strategy_library/intraday/selector_first_premarket_gap_and_go.py` plus `docs/data/SELECTOR_FIRST_EXTENDED_HOURS_RECIPE.md`.
3. Use the event-day realism workflow only when you can also provide the required aligned realism matrices; start from `examples/strategy_library/intraday/selector_first_event_day_short_fade.py`.
4. Treat the live surface as bounded selector provenance plus the named `equity_regular_session_proxy_close_market` and `equity_regular_session_exact_moc` late-day cohorts only, not as a broad live release of the whole workflow family.

## Core Shape

The promoted workflow is always:

1. build a selector snapshot for the current session
2. freeze the shortlist once at the documented freeze time
3. consume the frozen selector outputs through normal strategy fields
4. inspect the frozen shortlist through standard result or live approval surfaces

The core current-session frozen outputs are:

- `SelectedToday`
- `SelectionScore`
- `SelectionRank`
- `EligibleToday`

The bounded previous-session carry outputs are:

- `SelectedPrevSession`
- `SelectionScorePrevSession`
- `SelectionRankPrevSession`
- `EligiblePrevSession`

## Minimal Strategy Shape

```json
{
  "name": "SelectorFirstOpeningShockContinuation",
  "side": "long",
  "entry_setup": "SelectedToday & BarTime == 945",
  "exit_rule": "EndOfDay == 1",
  "setup_score": "SelectionScore",
  "setup_skip": "~EligibleToday",
  "max_positions": 1,
  "qty_type": "percent",
  "quantity": 0.95,
  "selector": {
    "freeze_time": "09:45",
    "universe": "is_in_universe",
    "eligible": "OpeningReturn(5) == OpeningReturn(5) & SameClockRVOL(5) == SameClockRVOL(5)",
    "score": "OpeningReturn(5) + SameClockRVOL(5) + OpeningRangeATR(5)",
    "top_n": 1,
    "partial_input_policy": "exclude_symbol_with_artifact"
  }
}
```

What matters in that shape:

- dependencies are evaluated in source-universe, eligibility, then score order; a missing score is irrelevant for an out-of-universe or explicitly ineligible symbol, while a missing input at the symbol's active stage follows `partial_input_policy`
- the selector freezes once per session
- the actual entry gate uses `SelectedToday`
- the ranking and eligibility outputs stay frozen for the rest of the session
- normal strategy fields such as `setup_score` and `setup_skip` consume the frozen selector outputs instead of a separate screener runtime

## Choose A Starting Surface

| Workflow | Current support class | Use when | Canonical example |
|---|---|---|---|
| RTH opening shortlist | bounded backtest public support | you want the simplest promoted selector-first path | `examples/strategy_library/intraday/selector_first_opening_shock_continuation.py` |
| Premarket shortlist | backtest-first preview | you have real extended-hours bars and want a `09:29` pre-open freeze | `examples/strategy_library/intraday/selector_first_premarket_gap_and_go.py` |
| Event-day realism | bounded backtest public support | you need halt, spread, SSR, or borrow-aware realism | `examples/strategy_library/intraday/selector_first_event_day_short_fade.py` |
| Live selector provenance and named close-boundary cohorts | bounded live support | you need operator inspection of frozen selector provenance or the named `equity_regular_session_proxy_close_market` or `equity_regular_session_exact_moc` late-day planning paths | PhotonLive Pro (separate product) docs |

## Boundaries To Keep Explicit

- The helper names documented for selector-first workflows are still bounded workflow docs, not broad public DSL promotion.
- Mixed dense-only and sparse-eligible portfolios still fail closed instead of mixing routes silently.
- Multi-freeze or re-freeze semantics are still outside the promoted surface.
- Live deployment snapshots are non-frozen previews; live run detail is the frozen planned or approved provenance surface.
- Live late-day support is bounded to the named `equity_regular_session_proxy_close_market` and `equity_regular_session_exact_moc` cohorts only; `LOC` and other close-boundary cohorts remain unsupported.

## Next References

- `docs/guides/SELECTOR_FIRST_BOUNDED_WORKFLOW_QUICK_REFERENCE.md`
- `docs/data/SELECTOR_FIRST_EXTENDED_HOURS_RECIPE.md`
- `docs/guides/SELECTOR_FIRST_OPERATOR_INSPECTION.md`
