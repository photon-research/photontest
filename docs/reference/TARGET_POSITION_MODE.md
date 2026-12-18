# Target-position mode

Date: 2026-08-15
Status: shipped backtest/research contract; live execution enabled since L4T (2026-10), proven offline on the
stub broker only, not on paper; two open live defects (see Live boundary)

Target mode lets a strategy state its desired signed position on every decision row. The engine
translates the difference between projected and desired position into ordinary fills. Existing
order-mode strategies remain the default and retain their prior behavior.

## Authoring

```python
strategy = AdvancedStrategy(
    name="balanced",
    side="long",                 # retained for the common strategy contract
    entry_setup="",
    exit_rule="",
    position_mode="target",
    quantity_expr="If(C > MA(20), 0.60, -0.20)",
    qty_type="weight",
    entry_time="next_open",
    exit_time="next_open",
)

options = {
    "target_policy": {
        "min_delta_weight": 0.005,
        "min_trade_value": 250,
        "drift_band": 0.2,       # optional; 0 or omitted = off
    },
    "max_symbol_exposure": 0.25,
    "max_long_net_exposure": 1.0,
    "max_short_net_exposure": 1.0,
    "max_gross_exposure": 1.0,
    "max_net_exposure": 1.0,
}
```

`qty_type` accepts `shares`, `money`/`value`, and `percent`/`weight`/`fraction`. Percent,
weight, and fraction are decimal ratios: `0.25` means 25%. RealTest `Percent` input is divided by
100 during import. Positive targets are long, negative targets are short, zero flattens, and NaN
means no decision for that symbol and row.

Target strategies require an explicit `quantity_expr`. Their entry and exit timing must match and
must be `next_open`, `this_close`, or `next_close`. `next_close` evaluates the prior row's decision
and fills at the current close; the first bar has no prior decision. Order-entry/exit rules, stop/limit fields, pyramiding,
and partial-exit fields are rejected because they would create a second source of position intent.
Trackers are supported as separate analytic target books and do not participate in the physical account.

`Shares`, `Side`, and `FillPrice` describe the current attributed target position when a runtime
formula is evaluated. A reversal closes existing FIFO lots before opening the opposite side.
Splits, dividends, commissions, slippage, point value, lot size, exposure, cash, equity, and PnL use
the same engine accounting as ordinary fills.

## Policy and constraints

`target_policy` contains three target-specific deadbands:

- `min_delta_weight`: suppresses a small exposure increase as a fraction of account equity.
- `min_trade_value`: suppresses a small exposure increase in account currency.
- `drift_band`: holds a position that has drifted only a little from its target. With `b > 0`,
  a same-side change is skipped when the held quantity is within `b` times the target quantity of
  the target: `abs(target - held) <= b * abs(target)`. For example, with `b = 0.2` and a target of
  100 shares, any held quantity from 80 to 120 is kept as it is. Outside the band the leg trades all
  the way back to the target, not just to the band edge (caps still apply). The rule compares
  quantities, so it does not depend on price or capital. Opening from flat is never held.

All three default to zero (off). Ordinary same-side trims are suppressed by the deadbands just like
increases. A leg must pass the drift band and both value deadbands to trade; a skipped leg is recorded
with reason `below_target_minimum`. Explicit flattening, the close leg of a reversal, emergency
liquidation, and reductions required to repair an existing cap breach bypass them.
The planner used by backtests (Python loop and Numba kernel) and by live target owners is the same,
so the band behaves the same in both. The Rust core runs target mode and is the core to use for target books
(the Python engine has more open target bugs, see `docs/LIMITATIONS.md`). A target shape the Rust core does not
run yet is refused by name: the run falls back to the Python engine with that reason, or stops under
`core="rust_only"`; `photontest -check` lists these reasons before a run. General symbol, long, short, gross, net, StatsGroup, eligibility, and maintenance
constraints remain shared engine constraints. Reductions are considered before increases.

At an execution boundary, decreasing and closing legs fund the increasing legs. Target quantities
remain as planned at the causal decision row. All increasing legs share the largest common scale
factor that fits account buying power and account/strategy exposure, invested and per-symbol caps
at the quoted fill prices, including commissions and slippage. Increases round down to the lot
step or whole contracts. A fill-price symbol-cap breach clips the quantity instead of rejecting
the entire leg. Reductions release capacity first; an inherited cap breach may remain only to the
extent that the permitted reductions cannot remove it. Group caps retain ordinary pending-order
reservations and use the allocation bases of the strategies opening positions.

The existing adjustment audit records the binding limit (`cash_at_fill` or the cap name).
Cash- and cap-clipped shortfalls are discarded; the next target decision plans afresh.
Other permission or volume shortfalls and broker-reported partial fills retain their working
remainders. Broker-reported fills remain physical truth and keep their existing execution path.

The older `rebalance_mode` option remains a separate trim-only tool for ordinary open positions.
Use target mode for full allocation changes, additions, flattening, shorts, and reversals. The old
Photon-only `dynamic_sizing` field has been removed; authored configs using it now receive an
explicit migration error.

## RealTest and Python

RealTest `DynamicSizing: True` lowers to target mode with the authored `Quantity` formula. Supported
quantity units are normalized as above; omitted `Quantity` and incompatible fields are rejected.
This is a compatibility translation, not preservation of the former Photon `dynamic_sizing` field.

A registered `PythonStrategy` may declare `position_mode = "target"` and implement
`compile_targets(TargetContext)` for isolated research/backtests. It must return exactly one finite,
zero, or NaN target for every managed symbol. Python target hooks are intentionally not accepted by
the live adapter.

## Results and trade reporting

Ordinary `trades` retain their existing schema and meaning. A target run additionally returns
`target` with schema `photontest.target-result.v1`:

- decisions and sparse adjustments;
- desired orders, internal attribution fills, and broker-net external fills linked by decision and
  adjustment identity;
- `secondary_target_trade_episode` records for human round-trip analysis;
- requested, ordered, and filled notional; turnover; tracking error; suppression/error counts;
- external broker-net long/short/gross/net exposure and internal contributed gross.

A decision whose target formula raises, or that the planner refuses (for example a target that is
not finite), records `status: "error"`: the owners due at that boundary place no orders there and
their working orders are dropped; the run continues. All account owners due at one boundary are
planned together, so the error covers each of them. Each such owner also gets the runtime warning
`runtime/target_plan` (strategy, bar, error type and message; it raises under
`strict_exceptions`). Live reports it as `target_plan_failed:<owner>` (Warning) and trades the rest.

Orders and fills are the accounting authority. Trade episodes are secondary analytics because a
rebalance can trim, add, or reverse without matching the old one-entry/one-exit idea of a trade.
PhotonDesk shows this additive payload on its Rebalance tab. Ordinary results omit the target
payload entirely.

## Live boundary

The live engine executes target owners through the scheduled account batch. Their
orders are sent like ordinary engine orders, and their FIFO lots, prior targets and working
quantities continue across restarts and deploys.

Evidence is offline only, on the in-memory stub broker. No paper or live account has run a target
deployment; a paper period stays a separate gate.

- `tests/test_live_target_cycle.py`, `test_live_target_runtime.py`, `test_live_target_runoff.py` and
  `test_live_deploy_target_fifo.py`: fake-broker cycles, partial, missed and gap fills, restart from the
  cycle log, run-off of removed owners and deploy continuation.
- `tests/test_live_target_book_e2e.py` (B24 L1, 2026-11-19): a 40-symbol book with two weight sleeves
  and an ordinary sleeve, 30 daily events through the real runtime. With immediate fills every owner
  quantity equals `run_backtest` on the Python core; the submitted orders add up to exactly the
  planned change, with no duplicate; the owner allocations add up to the broker position after every
  event; a restart from the cycle log alone gives identical orders and positions; partial and missed
  fills are planned again from the real position; a stale symbol gets no order and an alert while
  the rest trades.

Known lot gaps (B24 L1), degraded to a named warning since L6 (2026-11-19). The batch rebuilds each
target owner's FIFO lots (the entry price and time of each part of its position) before the event's
market orders (`scheduled_batch.py` `_pre_market_rows`). It cannot yet do so exactly for:

- D2: a target owner that reverses through zero (for example 10 to -4);
- D1: a target owner that grows through an internal crossing with another owner of the same symbol
  (two sleeves trading one symbol in opposite directions in one event, or one sleeve opening
  against another sleeve's position).

Lots never size an order, so the event no longer stops there. It keeps that owner's stored lots,
saves its protection state, sends every order as planned, and reports
`target_fifo_unreconciled:<symbol> owner=<owner>` (Warning). The warning repeats
every event, and that owner's lot facts (entry prices and times) stay approximate, until it closes
the position. A deploy rebuilds such an owner as one lot at its recorded entry price and time and
logs a warning; the deploy continues. Owner quantities, broker truth and the owner-anchor check
(`protection_owner_mismatch`) are unchanged. Exact lots need the full fix
(not built; the design note is in the private research workspace, outside this repository); the strict xfail tests in
`tests/test_live_target_book_e2e.py` pin it.

Refused: a bounded StatsGroup cap on a target member (`engine/compiler.py`, stats group caps), in
backtest and live alike.

Speed: a session that continues target state (every live session after its opening) cannot use the
Numba kernel (`engine/core/program.py`, "target continuation"), so every live step runs the Python
loop. Measured live steps (B24 L3, 2026-11-19, synthetic books, 750 days, 5 steps each, laptop under
load of about 11 on 16 cores; script and results in the private research workspace):

| Book | Step wall time, p95 |
|---|---|
| two weight sleeves and an ordinary sleeve, 500 symbols | 28.0 s |
| 25 ordinary strategies, 640 symbols | 9.3 s |
| the same plus one weight sleeve on 200 symbols | 20.2 s |

In PhotonLive Pro the step timeout is 300 s (`ENGINE_STEP_TIMEOUT_SECONDS`); the
budget is 30 s. A live crypto book with a target sleeve is not measured.

One-way accounts net several target contributions in one physical position. A reversal of the
physical position is a close, a read of the flat position and then the opening order, all in the same
event; for a target owner the opening is sent too, and only its lots stay approximate (D2 above).
After a partial or missed fill the next event cancels the remainder and plans from the real position.

## Benchmark beta constraints

Target mode accepts the shared `beta_policy`. Requested signed targets are first processed by the existing raw notional constraints and then by reduction-only beta projection. Gross beta is bounded before the signed beta interval, and lower-priority owners are reduced first. Missing beta allows reductions and flattening but blocks risk-increasing or reversal-open legs. If fixed or unmanaged exposure makes a bound infeasible, the planner keeps the safest executable reduction and reports the remaining constraint residual rather than discarding the plan. See `BENCHMARK_BETA_POLICY.md` and `examples/benchmark_beta_target.py`.
