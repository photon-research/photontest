# Target-position mode

Backtests, research and, with PhotonLive Pro, live and paper trading. FIFO lots stay approximate in one live case (see
Live boundary).

To hold a ready-made table of weights use `pt.backtest_weights`; to blend several ideas, or hold only overnight or only
by day, use a weights book ([which one do I need](../guides/WEIGHT_BOOKS.md#which-one-do-i-need)). This page is for one
formula per strategy, and for the rules every form shares.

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
    "exposure_mode": "weight",   # the four caps below are parts of the account; without it they are money
    "max_symbol_exposure": 0.25,
    "max_long_net_exposure": 1.0,
    "max_short_net_exposure": 1.0,
    "max_gross_exposure": 1.0,
    "max_net_exposure": 1.0,
}
```

The account caps are amounts of money unless `exposure_mode` is `"weight"`: `"max_gross_exposure": 1.0` alone allows one
dollar, so nothing is bought (the run says so). `max_symbol_exposure` is always a part of the account.

`qty_type` accepts `shares`, `money`/`value`, and `percent`/`weight`/`fraction`. Percent,
weight, and fraction are decimal ratios: `0.25` means 25%. RealTest `Percent` input is divided by
100 during import. Positive targets are long, negative targets are short, zero flattens, and NaN
means no decision for that symbol and row.

Target strategies require an explicit `quantity_expr`. Their entry and exit timing must match and
must be `next_open`, `this_close`, or `next_close`. `next_close` evaluates the prior row's decision
and fills at the current close; the first bar has no prior decision. Order-entry/exit rules, stop/limit fields, pyramiding,
and partial-exit fields are rejected because they would create a second source of position intent.
Trackers are supported as separate analytic target books and do not participate in the physical account. Each
tracker plans alone, after the account's owners of the same boundary, on its own equity and book: it moves no
account cash and takes no account cap, cash factor or volume budget, so the account's results are the same with
trackers on, off or reordered. On the Rust core a tracker's next-open or next-close decision sizes from its equity at
the previous close (as the account's owners do), and no tracker's sizing reads another tracker's fills. A tracker's
target formula may not read the book, and a StatsGroup
with caps may not hold a target tracker (both refused by name).

A target decision is made only where its symbol is eligible on the decision row: it has a close there and, when
the data carries an `is_in_universe` membership column, it is a member there. Outside the universe a symbol may be
reduced or closed but not opened or added; a reversal through flat keeps only its closing leg, and a working
remainder keeps only the part that closes the actual holding. A formula reading `is_in_universe` reads the column.
On the Rust core the membership column is refused beside an ordinary (order-mode) strategy, whose entries would need
it too.

A symbol that lists late or drops out has no rows outside its own data. A target formula that reads a data or
provider column there reads NaN, which is no decision: the position is held, and nothing trades without a bar.

`Shares`, `Side`, and `FillPrice` describe the current attributed target position when a runtime
formula is evaluated. A reversal closes existing FIFO lots before opening the opposite side.
Splits, dividends, commissions, slippage, point value, lot size, exposure, cash, equity, and PnL use
the same engine accounting as ordinary fills.

What a target fill costs, in this order: the slippage, `slippage_model`, `impact_model` for the shares the account trades, `fee_bps`, then the
price step. A fill that opens or adds pays `OpenSlip` at the open and `CloseSlip` at the close; `FillPrice` in them is the close the decision was
made on. A reduction and the sale at the end of the data pay `Slippage` (native RealTest runs show this); a margin sale at the open pays
`OpenSlip`. Without these formulas `open_slip_bps`, else `slippage_bps`, is charged (at the end of the data `close_slip_bps`,
else `slippage_bps`). On the Rust core `impact_model`, `fee_bps` and the four slip
formulas run in tests only; the formulas read `FillPrice`, `Side`, `IsExit` and numbers.

## Event-timed targets

One target owner can trade at the open and at the close of the same bar. Give it `target_events`, a
mapping with exactly the two events `next_open` and `this_close`, each with its own target formula,
instead of `quantity_expr` and a timing:

```python
strategy = AdvancedStrategy(
    name="core", side="long", entry_setup="", exit_rule="",
    position_mode="target", qty_type="weight",
    target_events={"next_open": "W_open", "this_close": "W_close"},
)
```

Per bar t:

- Open event: the `next_open` formula on row t-1, exactly as a `next_open` owner. It decides on data up
  to the close of t-1, sizes from the book at that close (its prices and cash, before the open's fills
  and ex-date credits) and fills at the open of t. Bar 0 has no open event.
- Close event: the `this_close` formula on row t, exactly as a `this_close` owner. It sizes from the
  live book at this close and fills at the close of t, after the bar's intrabar exits.

At each event the owner trades the difference between its projected position and that event's
target, as one order per symbol: an overnight exit and a day entry at one open net into one order,
and a change from long to short is one reversal (FIFO lots close first). NaN means no decision for
that symbol at that event: the position is held, and a working remainder keeps working under the
usual remainder rule. Prior targets, working remainders and the `target_policy` deadbands carry
across events; each event is a new decision of the owner. The owner joins the account's existing
open batch and close batch, planned together with the other target owners due there. Every other
target field and option keeps its meaning.

Holding through an event is NaN there, not a repeated value: a target is converted to shares at
each event's own capital and price, so repeating a weight at the next event re-sizes the position.
The three holdings:

| Holding | `this_close` | `next_open` |
|---|---|---|
| close to close | w(t) | NaN |
| close to next open (overnight) | w(t) | 0 |
| open to close (day) | 0 | w(t), filled at the next open |

Each record of the `target` payload's `decisions` names its `event` (`open` or `close`; a NextClose
decision is `close`) and its `decision_bar`, the row label of the bar whose data its formulas read
(t-1 for the open and for NextClose, t for ThisClose). It is the label, not a computed time: when
that bar's close is known follows the data's `bar_label` convention (a start-labelled hourly bar
labelled 10:00 closes at 11:00). A backtest's close event decides on the bar's final close; the run
and `pt.summary` say so in one info note (live decisions see the forming bar).

A script writes it as `TargetNextOpen:` and `TargetThisClose:` on a `DynamicSizing: True` strategy. It runs on the Rust
core only; the limits are in [LIMITATIONS.md](../LIMITATIONS.md), "Event-timed targets". An event owner may be a
tracker. A one-key mapping is refused: one event is the ordinary form, `quantity_expr` with that `entry_time`.

Intraday decision times need no event owner: a single-event owner on intraday bars whose formula is
NaN outside the chosen bar times decides only at those times. A weights book that decides at the close and trades at the
next open says `slot="next_open"`, and one with clock times writes them as a slot
([decision times](WEIGHT_BOOKS_REFERENCE.md#decision-times-books-on-minute-bars)).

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
On the Rust core a StatsGroup with caps over a target sleeve and an ordinary (order-mode, rules) sleeve together is
refused by name (`StatsGroup '<name>' caps over target members beside ordinary (order-mode) members`): one shared
count and value book across the target batches and the ordinary allocator is not built. Put the two sleeves in
separate groups, or use the account caps, which both kinds share.

`MaxSameSym` of a `StatsGroup` or `Combined` counts how many of its strategies hold the same stock, or wait for an order in it. A strategy
that has its place may sell, shrink, grow or turn around, also when the group is full. Only a strategy without a place in that stock
is turned away; it asks again at its next decision. A place that is sold is free from the next decision on, as with `MaxPositions`.
Tests only: live and paper trading do not apply it to target strategies yet.

At an execution boundary, decreasing and closing legs fund the increasing legs. Target quantities
remain as planned at the causal decision row. When the money is short, all increasing legs are scaled down by one
common factor, at the quoted fill prices, including commissions and slippage. Increases round down to the lot
step or whole contracts.

**An account exposure cap is filled symbol by symbol, not shared.** `max_gross_exposure`, `max_net_exposure` and the
long and short caps are given to one increase after another, the higher `StrategyScore` and `SetupScore` first and equal
ones by symbol name, until the cap is used up. Weights of +0.6 and -0.6 under a gross cap of 1 become 0.6 in one symbol and 0.4 in the
other, and +1.5 and -1.5 become 1.0 in one and nothing in the other: a hedged book turns one-sided. To scale a weights
book as a whole, cap it inside the tree, where one factor multiplies every weight:
[`t.interval_cap`](WEIGHT_BOOKS_REFERENCE.md#event-overlays) for the book, `t.gross_cap` for one node. Keep the account
cap as a safety limit above it.

A fill-price symbol-cap breach clips the quantity instead of rejecting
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

## Futures: roll costs and FuturesMargin

A target book on continuous futures symbols backtests on the Rust core with roll costs and FuturesMargin.

- **Roll costs.** At a roll event each held target slot pays (long) or receives (short) the roll on its own side,
  in both forms: a supplied roll-cost matrix (`roll_cost_policy="apply"`, gap or absolute basis) and an authored
  `RollCost` formula (`Shares` reads the slot's contracts). The cash flow is a `roll_cost` ledger event, as for a
  rules sleeve, and cash, equity and the ledger carry it. Neither form is added to the target's trade episodes
  (their P&L is the price P&L, commissions and dividends), as on the Python engine; for an authored `RollCost` this
  differs from a rules sleeve, whose trades include it.
- **Which rolls the book has.** With a `root` per symbol in `instrument_metadata_by_symbol`
  (`{root: MES, point_value: 5, roll_days_before_expiry: 7}`) the result lists them as `futures_rolls`: the day the
  switch rule changes the contract, `from_contract`, `to_contract` and the net quantity of all target strategies after
  that day's trades. Live uses the same rule. The list moves no money: costs are charged only as above, on the days
  you supply.
- **FuturesMargin.** Target fills keep principal accounting: the cash moves by the full notional of each fill, so
  equity, P&L and capital sizing are unchanged. Each opened lot keeps the FuturesMargin per contract evaluated at its
  decision row (frozen, like a rules entry's) and read with the side the lot opens; a working remainder carried to a
  later bar without a new decision keeps that decision's value. A reduction releases the oldest lots first. The target cash check at
  the fill, a `Cash` read in a target formula (shared cash), and a StatsGroup `MinFreeCash` read the native futures free cash (the
  collateral view rules sleeves use), so the margin, not the notional, bounds the size. With `leverage` above 1 the
  long-value limit still applies to the notional. A FuturesMargin that is n/a at the decision row drops that
  adjustment's opening part (`futures_margin_unavailable`; its reduction still goes, the next decision plans afresh);
  an infinite one is an error. Without collateral (no FuturesMargin, or imported economics with margin 0) the plain
  cash is read, as before. The interest model and the `FuturesMargin` statistic read the
  frozen collateral too.
- **Maintenance.** The `futures_margin` maintenance model counts target slots; `schedule_conservative` liquidates
  a target slot at the next open with the target liquidation (lots FIFO). The same open's target batch then buys the
  position back when the target still asks for it, so a breach repeats each bar until the target or the account
  changes. This matches the Python engine.

Limits: the Python engine refuses FuturesMargin and an authored `RollCost` on a target strategy (its target cash
check also reads the plain cash beside a rules sleeve with collateral), Orders runs
refuse FuturesMargin and the `futures_margin` maintenance model with target owners (a seed carries no frozen lot
collateral), and live trading refuses FuturesMargin and RollCost.

## RealTest and Python

RealTest `DynamicSizing: True` lowers to target mode with the authored `Quantity` formula. Supported
quantity units are normalized as above; omitted `Quantity` and incompatible fields are rejected,
also `Side: Short`, `MaxPositions`, `MaxSetups`, `AllowNoVolume: False`, `Compounded: False`, an `Allocation` other than
the account and a `QtyRound` other than 0 or 1, which this mode does not apply. `MaxPerTurn` limits no day, as in RealTest
(native runs in `tests/fixtures/realtest_dynamic_sizing_turns.json`), so the importer does not pass it on.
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
planned together, so in a backtest the error covers each of them. Each such owner also gets the runtime
warning `runtime/target_plan` (strategy, bar, error type and message; it raises under
`strict_exceptions`). In a live step (Rust core) an owner whose own targets fail (a target that is not
finite, a bad allocation) gets its own error decision and warning (never raised, even under
`strict_exceptions`) and the other owners plan without it; a formula error or a batch-wide refusal still
covers every owner. Live reports it as `target_plan_failed:<owner>` (Warning) and trades the rest.

Orders and fills are the accounting authority. Trade episodes are secondary analytics because a
rebalance can trim, add, or reverse without matching the old one-entry/one-exit idea of a trade.
PhotonDesk shows this additive payload under Strategies, Weights. Ordinary results omit the target
payload entirely.

## Live boundary

The live engine executes target owners through the scheduled account batch. Their
orders are sent like ordinary engine orders, and their FIFO lots, prior targets and working
quantities continue across restarts and deploys.

What the tests cover, on an in-memory broker:

- `tests/test_live_target_cycle.py`, `test_live_target_runtime.py`, `test_live_target_runoff.py` and
  `test_live_deploy_target_fifo.py`: fake-broker cycles, partial, missed and gap fills, restart from the
  cycle log, run-off of removed owners and deploy continuation.
- `tests/test_live_target_book_e2e.py`: a 40-symbol book with two weight sleeves
  and an ordinary sleeve, 30 daily events through the real runtime. With immediate fills every owner
  quantity equals `run_backtest` on the Python core; the submitted orders add up to exactly the
  planned change, with no duplicate; the owner allocations add up to the broker position after every
  event; a restart from the cycle log alone gives identical orders and positions; partial and missed
  fills are planned again from the real position; a stale symbol gets no order and an alert while
  the rest trades.

Known lot gap, reported as a named warning. The batch rebuilds each
target owner's FIFO lots (the entry price and time of each part of its position) before the event's
market orders (`scheduled_batch.py` `_pre_market_rows`). It cannot yet do so exactly for D1: a target owner that
grows through an internal crossing with another owner of the same symbol (two sleeves trading one symbol in opposite
directions in one event, or one sleeve opening against another sleeve's position). A reversal through zero (D2, for
example 10 to -4) is no gap: until its new side fills, the owner holds 0 and keeps the closed side's lots in case the
close fills short, and nothing is reported.

Lots never size an order, so the event no longer stops there. It keeps that owner's stored lots,
saves its protection state, sends every order as planned, and reports
`target_fifo_unreconciled:<symbol> owner=<owner>` (Warning). The warning repeats
every event, and that owner's lot facts (entry prices and times) stay approximate, until it closes
the position. A deploy rebuilds such an owner as one lot at its recorded entry price and time and
logs a warning; the deploy continues. Owner quantities, broker truth and the owner-anchor check
(`protection_owner_mismatch`) are unchanged. Exact lots need the full fix
(not built); a strict xfail test in
`tests/test_live_target_book_e2e.py` pins it.

Refused: a bounded StatsGroup cap on a target member (`engine/compiler.py`, stats group caps), in
backtest and live alike.

### Target owners on futures

A book of daily `next_open` target owners can trade futures live through PhotonOMS on IBKR
(`docs/live/REFERENCE.md`, "Futures books"): the owners size continuous research symbols (`MES.n.0`) in whole
contracts of price x the point value declared in `instrument_metadata_by_symbol` (the same block in backtest and
live), and live trades the broker's dated contract behind each symbol. On paper a book rolls by
itself, with real money when `futures_roll: auto` is set (`docs/live/REFERENCE.md`, "The book rolls by itself").
Close-timed owners, weights sleeves and rules sleeves on futures are refused at activation by name.

### Target owners at the close

A target owner that decides at the close (a single-event `this_close` owner, or an event owner with
`target_events`) trades live through the close route of `docs/live/REFERENCE.md` ("Close-timed entries"):
a deployment with `portfolio_options.core: rust` and the close-entry rules (auction orders, the 15:47 decision or
an earlier one up to 15:30, the forming contract; its close target formula is a decision-bar read like a close
entry's setup). On the Rust
core only: the Python engine refuses it by name. Per close event:

- Decision. One provisional step decides the close on the forming row t. Its close batch is not capped by row
  t's fill feedback (the open's orders), and it plans from broker truth: the owner's working remainders of the
  day's earlier orders are dropped first (those orders ended at the broker). Each fill of that batch is a close
  decision: the close leg an exit of the old side (with its entry bar and price), the open leg an entry of the new
  side.
- Orders. The decisions become close legs, netted with the other owners into one MOC per symbol. A reversal (a
  day long to an overnight short, say) is one order through zero; its legs fill exits first.
- Settlement. The next step books each owner's proven fills of that close as one signed change per symbol at the
  native close: FIFO lots close first, then the new side opens; realized P&L and entry age as any target fill, no
  sizing, cap or volume rule, and a change of zero changes nothing. The account's true net of the symbol (every
  owner's settled legs, order-mode owners' too) is priced once; the target owners carry only their part of its
  costs, so a target owner's internal transfer with any other owner costs it nothing (an order-mode owner's leg keeps
  the order-mode settlement's own pricing). The final close of row t never
  decides again: an unfilled part leaves no working order (the next event plans from the real position), and a
  skipped close event traded nothing there. That rests on the fill feedback, which a live step gives for every bar it
  covers (a zero fill where nothing was sent); a run without fill feedback on that bar (an Orders sheet, a backtest)
  decides that close natively on the final data and books it as filled.
- Refused orders. A crossing close order that the venue refuses for its new side (a short with no borrow) still
  sends the exits it carried, exit-only; the owner ends flat. A proven fill whose bar has no close is booked on the
  symbol's next good bar (the target feedback path), held until then.
- Restarts replay such a book's records on Rust directly (a `target_events` tracker makes a book Rust-only too).

On every live step the broker's proven fills of a target owner are booked as filled (both cores): the symbol, account
and volume caps size orders when they are proposed, never a fill already made. Two owners sharing one partly filled
order take their parts in whole venue lots. A removed owner kept to run off its holdings (a deploy that drops it) only
reduces toward flat, on both cores.

Open flips. A target owner that reverses a symbol at the open (10 to -4, say) sends its close part and
its new side together with the open event, MOO on a route with opening-auction orders, market orders elsewhere. The
next step books the two orders' proven fills as one signed change, exit-first: FIFO lots close first and the new side
opens only from what is left (an internal crossing with another owner completes the exit first too), so a partly
filled flip (PhotonOMS shares one auction fill across both orders) never leaves a position the account does not hold.
A new side that did not fill is reported `entry_missed` and the next event plans the target again from the real
position. The same holds where other owners trade the symbol at that open (several sleeves on one symbol): their
entries on the close's side share the exit-first booking, and what the close did not close stays with the target
owners it cut, split by their exits.

Speed: a session that continues target state (every live session after its opening) cannot use the
Numba kernel (`engine/core/program.py`, "target continuation"), so every live step on the Python core
(`portfolio_options.core: python`; Rust is the default) runs the Python loop. Measured live steps (2026-11-19, synthetic books, 750 days, 5 steps each, laptop under
load of about 11 on 16 cores):

| Book | Step wall time, p95 |
|---|---|
| two weight sleeves and an ordinary sleeve, 500 symbols | 28.0 s |
| 25 ordinary strategies, 640 symbols | 9.3 s |
| the same plus one weight sleeve on 200 symbols | 20.2 s |

In PhotonLive Pro the step timeout is 300 s (`ENGINE_STEP_TIMEOUT_SECONDS`); the
budget is 30 s. A live crypto book with a target sleeve is not measured.

One-way accounts net several target contributions in one physical position. A reversal of the
physical position is a close, a read of the flat position and then the opening order, all in the same
event; for a target owner the opening is sent too, and only its lots stay approximate.
After a partial or missed fill the next event cancels the remainder and plans from the real position.

## Benchmark beta constraints

Target mode accepts the shared `beta_policy`. Requested signed targets are first processed by the existing raw notional constraints and then by reduction-only beta projection. Gross beta is bounded before the signed beta interval, and lower-priority owners are reduced first. Missing beta allows reductions and flattening but blocks risk-increasing or reversal-open legs. If fixed or unmanaged exposure makes a bound infeasible, the planner keeps the safest executable reduction and reports the remaining constraint residual rather than discarding the plan. See `BENCHMARK_BETA_POLICY.md` and `examples/benchmark_beta_target.py`.
