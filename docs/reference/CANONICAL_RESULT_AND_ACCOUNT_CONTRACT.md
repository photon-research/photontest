# Canonical Result and Account Contract

Status: current public contract
Result schema: `photontest.result.v3`
Persisted `ResultModel` payload version: `2`

## Additive P&L Diagnostics

Results may include `pnl_attribution`, the engine's authoritative bar-aligned
account P&L attribution object, and `refused_entries`, a compact list of entries
rejected by allocator caps. Both fields are optional for compatibility with
older results. Product adapters and PhotonDesk persist these values as supplied;
they do not recalculate attribution or infer refusal details. RTS Test results
expose the same fields. `include_pnl_attribution` and
`include_refused_entries` default to false; callers may opt into either option.
Both flags are excluded from canonical run identity, like tracing controls.

`pnl_attribution` contains aligned `dates`, `portfolio_pnl`, `by_strategy`,
`by_side`, `by_stats_group`, `account_residual`, and a `contributions` subobject.
P&L includes position marks, realized gains/losses, execution costs and position
carry (funding, dividends, roll costs and financing). On every bar, strategy
P&L plus `account_residual` equals `portfolio_pnl`; long plus short plus the same
residual also equals it, to the cent. Cash interest, account fees and rounding
remain in the explicit residual. `external_flows` reports deposits/withdrawals
separately; they are excluded from P&L. Trackers do not participate in account
attribution. StatsGroups sum their participating members and may overlap, so
group rows must not be summed as a partition of the account.

`contributions` are arithmetic daily P&L divided by prior daily portfolio equity,
cumulated (fractions, not percentage points or compounded equity). Intraday
points use the same prior daily close for all bars in that session; the aligned
`contribution_prior_equity` gives that denominator. Session boundaries follow
`session_boundary_time`. `basis` and `contribution_basis` label these definitions.
P&L and contribution series include open positions and partial exits; they are
not reconstructed from closed-trade P&L.

`exposure` gives each strategy's and each StatsGroup's closing exposure as a
share of book equity, one value per session (the session's last bar, intraday
runs too, from the analysis start's session as `daily_by_symbol`): closing notional
divided by that bar's closing account equity
(`basis` = `fraction_of_current_daily_portfolio_equity`). `dates` holds the
session dates; `by_strategy` and `by_stats_group` hold `long` (>= 0), `short`
(<= 0), `gross` (long minus short) and `net` (long plus short). Trackers are left
out; a group sums its members and groups may overlap, as above.

Both recording options currently use the existing Python bar loop. Compiled
kernel execution is unchanged when the options are off. This is why they are
opt-in; the workload measurements are recorded with the W4-A implementation.
The options are available through engine options, `run_rts` keywords and RTS
run request booleans in PhotonDesk/agent endpoints.

The 2026-11-14 local performance sample used the suite's `mixed_clock` and a large crypto
workload, enabling each option separately. The crypto workload took 100.76 s with P&L recording
and 97.52 s with refusal recording; the two reports-off runs took 52.38 s and
34.02 s. Both exceed the 3%/5% default-on thresholds despite baseline timing
spread. Mixed-clock took 1.13/0.99 s with recording versus 2.96/2.65 s off.
Trade/equity digests matched in every measured mode. The crypto workload produced 684,086
refusal rows. Large opted-in tables remain subject to Desk's existing result
payload limit; this sample did not exercise Desk persistence for that table.

Each refusal contains `date`, `strategy`, `symbol`, `reason_code`, `cap_name`,
`cap_owner`, and `cap_owner_type` (`strategy`, `stats_group`, or `account`).

## Curve Ownership

Every current Photon or protocol result labels `equity_curve_role`:

- `account` is the one authoritative shared-account curve;
- `strategy_attribution` is a strategy-owned cash-flow attribution curve.

For a multi-strategy shared account, PhotonTest returns one `PORTFOLIO` account row
and one attribution row per strategy. Strategy initial-capital buckets sum to account
initial capital, every bar's strategy attributions sum to account equity, and final
values remain closed with fees, shorts, open positions, and forced liquidation.
When explicit allocations leave capital unassigned, an `UNALLOCATED_CASH`
attribution row carries that residual rather than assigning it to a zero-allocation
strategy or silently losing it.
Unlabeled multi-strategy curves are ambiguous and the product adapter refuses to sum
them.

## Account Summary

Account-bearing results include `photontest.account-summary.v1` with initial/final
equity, free cash, position mark value, net PnL, cash-plus-marks closure residual, and
an optional canonical ledger evidence hash. All values must be finite. The summary is
a projection of engine state, not a second mutable account store.
Closure is calculated only when position marks are supplied independently by the
engine/ledger. Without independent marks the summary reports
`closure_status=not_verified` and a null residual; it never manufactures closure by
subtracting cash from equity. Residuals within `1e-8` are normalized to zero.

## Temporal Semantics

`photontest.temporal-result-contract.v1` records timeframe, bar/session counts,
annualization, bar label, session policy, and explicit signal, decision, order, fill,
valuation, and economic-realization phases. Intraday results must carry one session
label per bar plus session boundary, market, and timezone provenance. Missing or
misaligned intraday session provenance is rejected.

PhotonDesk and worker persistence retain the result schema, account summary, temporal
contract, session labels/policy, and full ISO timestamps. Date-only daily values stay
date-only; intraday or timezone-aware values are never truncated to calendar dates.

## Migration

Payload v2 is additive. The loader continues to read raw legacy payloads and v1
envelopes, leaving new fields `None` when the historical artifact did not contain
them. Unsupported, malformed, or future envelope versions fail with an actionable
migration diagnostic. New writes use v2. Consumers must not infer account or temporal evidence from a
missing field in an older artifact.
