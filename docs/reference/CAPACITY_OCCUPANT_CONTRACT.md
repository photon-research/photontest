# Capacity Occupant Contract

Status: implemented in Photon V3 (R-c normalized groups and the A0 caller-owned
capacity book)
Scope: `selector_mode=realtest` and `allocate_entries_realtest`; legacy selectors
and removed engines are outside this contract.

This document is the capacity contract. The executable contract tests are
`tests/test_phase1_occupant_contract_photon.py`,
`tests/test_occupant_lifecycle_contract.py`, and
`tests/test_stats_group_cap_lifecycle.py`. The RealTest lifecycle oracle is a frozen native expectation file kept with the
private reconciliation material (not in this repository).
It contains 20 rows across 8 scenarios and is checked by
`tests/golden/test_capacity_lifecycle_rt_parity.py`.

## 1. Occupants

A capacity occupant is a realized order-book item that consumes a capacity slot:

- an active position, represented by `state.active[si, j]`; or
- a carried nonzero working entry order, represented by `state.pend_entry[si, j]`
  when the selected allocator clock counts it.

A signal, candidate, rejected order, or zero-share pending order is not an occupant.
The contract tracks side, StatsGroup membership, shares/notional, age/expiry, and the
source phase (main allocation, materialization retry, or re-entry).

## 2. Capacity clocks and modes

The state machine keeps three decisions separate:

1. Allocation acceptance uses open-bar data and authored order type. It does not read
   intrabar high/low to make a future-bar decision.
2. An accepted entry reserves capacity for the remainder of the allocation pass. The
   reservation is visible to later candidates in deterministic turn/score order.
3. A carried working order occupies its represented capacity across bars from creation
   until it fills or expires. This is the only mode since 0.10.0 (`working_orders_mode`
   and its `fill_time` value were removed).

An accepted order can resolve as open, intraday, close, or none. Intrabar and close
resolution affects filling and re-entry; it does not let allocation inspect future
high/low data.

## 3. R-c normalized group contract

The R-c group contract is implemented. The canonical normalized membership field is
`strategies`, containing resolved strategy indices or names at the relevant boundary.
The importer may accept RealTest `Using` input and the legacy `members` spelling, but
normalized configuration emitted to and consumed by the engine uses `strategies`.

Each group declares a cap unit. Supported units include position count, same-symbol
position count, absolute long/short exposure, signed net exposure, gross exposure, and
invested dollars. The allocator does not silently convert one cap unit into another.
Every listed strategy belongs to every listed group, and every applicable finite cap is
checked before admission.

The implemented state model is side-aware. Active positions, new-entry reservations,
working orders, partial reductions, exits, dynamic sizing, and same-symbol adds update
the same aggregate book. Expired, cancelled, zero-share, and fully exited contributions
are released at their actual lifecycle boundary.

## 4. A0 aggregate capacity book

The A0 book is implemented with caller-owned arrays rather than a new heap object. This
is the persistent book crossing the driver/allocator boundary:

- `stats_group_cap_members[G, S]` is compiled group membership.
- `stats_group_cap_values[G, K]` is the immutable cap table using
  `RT_GROUP_CAP_INDEX`.
- `stats_group_cap_position_counts[G]` counts current position occupants.
- `stats_group_cap_new_counts[G]` counts per-bar accepted new-entry reservations.
- `stats_group_cap_long_values[G]` and `stats_group_cap_short_values[G]` hold aggregate
  notional, including `point_value` for futures.

The three helpers below are the only incremental mutation operations outside the
allocator's single accepted-candidate path:

1. `reserve_stats_group_cap` records the count, new-count, and side/notional
   contribution after the allocator has checked the applicable finite caps. A later
   candidate sees it immediately.
2. `adjust_stats_group_cap` replaces a provisional or prior contribution with the
   materialized contribution by applying the signed delta to the same arrays.
3. `release_stats_group_cap` removes a contribution on zero materialization, cancellation,
   expiry, full close, or the released part of a partial reduction.

The allocator's accepted-candidate path is the one additional incremental mutation
boundary: it updates its running accumulators directly inside the acceptance loop
and calls `reserve_stats_group_cap` for the caller-owned stats-cap arrays. Those
direct writes mirror the helper semantics for the candidate being accepted. The
driver also has explicit bar-boundary and exit-boundary rebuild paths that reset
and recompute derived arrays directly; those are reconstruction passes, not a
fourth incremental lifecycle operation.

A rejected candidate leaves the book unchanged. A candidate that was reserved and then
materializes as zero or partial updates the book before the next state that can observe
it. No allocator-local copy is treated as durable state. A finite compiled cap enables
the book; `rt_group_caps` records compatibility provenance and does not enable a cap by
itself.

## 5. Implemented lifecycle rules

- A zero-share materialization releases its occupant and notional contribution, while
  the frozen RealTest contract keeps the same-bar `MaxNewPos` reservation visible to a
  retry.
- A partial materialization preserves the realized first occupant and releases the
  unmaterialized notional; the retry is checked against the remaining cap state.
- A full exit releases count and notional. A partial exit keeps the position count while
  releasing the exited notional; a zero residual performs the full release.
- Intrabar exits and same-bar re-entry use the implemented event ordering and the same
  caller-owned book. The old occupant's departure and the replacement's new-entry count
  follow the frozen oracle rather than a convenient phase-local snapshot.
- Dynamic sizing changes the represented notional without inventing a second occupant
  for the existing strategy/symbol slot. A positive same-symbol add uses the same book.
- Pyramid count caps and pyramid notional caps are independent checks. A count delta is
  never substituted for a notional delta, and a notional delta is never substituted for
  a count delta.
- Reduce rechecks the aggregate cap at the reduced value. It cannot bypass the cap by
  clearing the original block.
- Free-run/cap-free configurations do not allocate a capacity book and retain their
  V3 regression identity.

## 6. Frozen RealTest lifecycle oracle

The oracle manifest is kept with the private reconciliation material.
It was promoted on 2026-08-02 after the RealTest output reproduced all 20 rows and its
self-checks passed. The current promotion status is `regression_required`: the oracle
is frozen and consumed by the parity test, while no separate Photon reduced fixture is
claimed by the manifest.

| Scenario | Rows | Frozen behavior covered |
| --- | ---: | --- |
| `admission_zero_retry` | 2 | zero quantity releases its realized contribution; retry is rejected by `MaxNewPos` |
| `admission_partial_retry` | 2 | partial first materialization remains; retry is rejected by `MaxInvested` |
| `intrabar_exit_reentry` | 3 | old position exits; same-bar replacements are rejected by `MaxPositions` |
| `dynamic_add_caps` | 2 | dynamic sizing is checked against invested notional |
| `dynamic_samebar_add_order` | 4 | same-bar dynamic add ordering and invested-cap rejection |
| `pyramid_count_add` | 2 | pyramid add is rejected by `MaxPositions` |
| `pyramid_notional_add` | 2 | pyramid add is rejected by `MaxInvested` |
| `partial_exit_reuse` | 3 | partial residual stays occupied; later candidate uses released capacity |

The parity test asserts the exact scenario set, exact row total of 20, decision traces,
fill events, trade rows, dates, quantities, reasons, and `BarsHeld`. It is not a sample
or a diagnostic-only probe.

## 7. Verification surfaces

- `tests/golden/test_capacity_lifecycle_rt_parity.py` compares every frozen row.
- `tests/test_stats_group_cap_lifecycle.py` exercises the reserve/adjust/release helpers,
  persistent state, dynamic and pyramid behavior, finite-cap enablement, cap-free mode,
  futures point value, and the Reduce cap boundary.
- `tests/test_phase1_occupant_contract_photon.py` covers occupants, working-order clocks,
  malformed selectors, determinism, no-future-bar behavior, and accounting identity.
- `tests/test_occupant_lifecycle_contract.py` covers lifecycle conservation and retries.

The contract is implemented by the existing arrays and helpers. A future dedicated
`OccupantBook` class is not part of the current product claim and is not needed to make
the current state durable.

## 8. Optional bounded economic books (WS_CAPS)

Ordinary RealTest allocation adds an optional eight-column table for signed net
dollars, selected-entry dollars/exposure, free cash, and gross symbol/category
dollars/exposure. The old ten-column table and its count/notional lifecycle are
unchanged. Only requested books are allocated: selected-entry values `[G]`,
symbol values `[G,N]`, category values `[G,K]`, and setup free cash `[G]`.
Absent features use empty arrays and no new bookkeeping pass. Default category
zero does not require a generated date/symbol category grid.

Selected-entry budgets retain the original admitted notional through unfilled
orders and zero/partial QtyFinal materialization. They reset at the next
execution bar, rather than the next calendar date; this is settled by the tiny
hourly native controls. Existing investment, gross symbol/category and cash
reservations release their unmaterialized or expired contribution at its
lifecycle boundary. Categories remain frozen at entry, including category zero.
Opposing logical entries consume gross symbol/category capacity even though
the physical account nets them.

Reduce must satisfy all count and monetary bounds after quantity rounding.
MinNetInv alone does not shrink an oversized short; an independent cap may
reduce it enough to satisfy the lower bound. Final signed net must remain in
range even when an entry reduces a pre-existing breach. Setup cash includes
short proceeds and candidate commission. Native's accepted setup reservation
adds commission, while actual account fill cash continues to debit it.

Every optional book and the execution-bar marker cross the existing core/loop
bridge and resume payload. Native parity, hourly prefix/handoff/continuation,
unfilled first orders, next-day continuation, and empty packed shapes are
checked by `tests/test_realtest_caps_native_corpus.py` and
`tests/test_realtest_caps_handoff.py`.
# Decision aggregates and carried orders

Capacity still counts the configured active, pending, reservation, and same-bar occupants. Formula collections are intentionally narrower: `PositionSum` contains filled open positions, while `OrderSum` contains only the current decision's frozen selection orders. A carried working order therefore continues to consume capacity and contribute to `PendingCount`, but it is absent from today's `OrderSum`. `EntrySkip` occurs after selection and does not release or reassign its selected slot.
