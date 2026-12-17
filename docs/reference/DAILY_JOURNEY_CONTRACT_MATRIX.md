# Daily journey — implementation and contract matrix

Date: 2026-07-28
Status: current contract reference for the eight daily-journey cases (spec R11)
Authority: the cited code governs. This file records *where* each contract lives and
whether it is implemented, so journey coverage can be written against real behaviour.

## Why this exists

Spec §16's R11 requires this matrix **before** any journey test is written, because the
classification decides R11's risk class: if any case were unimplemented, R11 would stop
being coverage work and become an economic engine slice under the one-branch `driver.py`
rule.

It also exists because two reviews reached opposite wrong conclusions about the same case.
I asserted "the engine implements all eight" without full evidence. An independent review
then found only `driver.py:8427` (which cancels *pending spill remainders*) and concluded
that held delisted positions were undefined, which would have reclassified the whole
requirement. Neither had found the actual contract. It is below.

## The matrix

| # | Case | Status | Where the contract lives |
|---|---|---|---|
| 1 | Long **and** short | **Implemented** | Per-strategy `sides` array threaded through entry, exit and marking (`photontest/engine/driver.py`, `sides[si]`) |
| 2 | **Shared** capital | **Implemented, default** | `shared_cash = bool(opts.get("shared_cash", True))` (`driver.py:1043`) → `init_state(portfolio, shared_cash=True)` (`:1068`) |
| 3 | **Independent** capital | **Implemented** | `init_state(..., shared_cash=False)` (`:300`, `:348`) with per-strategy books; `per_strat_init_arr` splits initial capital by `allocs` (`:2501-2513`) |
| 4 | Ranking **and** position limits | **Implemented** | `max_positions` per strategy (`:1272`), plus the global multiplier path (`:1426-1438`) and the `statsgroup_exited_this_bar_mode` adjustment |
| 5 | Working orders | **Implemented** | `pend_entry`, `pend_entry_age`, `pend_entry_stop_px`, `pend_entry_limit_px`, `pend_exit_mkt`, `latent_entry` state, with age-out and cancellation |
| 6 | Costs | **Implemented** | `fee_model` with per-strategy entry/exit rates and fixed commission, resolved once in `_commission_for(..., si_=...)` |
| 7 | Missing / **delisted held position** | **Implemented, and fails closed** | Two mechanisms — see below |
| 8 | Final liquidation | **Implemented, opt-in** | `liquidate_on_end` (`:1776`); flattens remaining exposure at the final close |
| 9 | Reopen identity | **Implemented, application-service layer** | Persistence/result store, *not* the engine. Already covered by `tests/test_public_research_journey.py::test_public_research_journey_runs_and_reopens_results` |

**Conclusion: R11 is coverage work.** No engine change is required, so it does not take the
economic-engine-slice protocol and does not contend for the `driver.py` branch lock.

## Case 7 in full, because it was the disputed one

The contract is two independent mechanisms, and the important one is a fail-closed guard.

**Held position whose mark price is unusable.** `data_validation_mode` (`driver.py:1789`)
governs it and **defaults to `"strict"` even when the caller leaves it unset** — the code
comments that this path "FAILS CLOSED". On a held position with a non-finite or `<= 0`
close on its mark bar (`:11613-11645`):

- `strict` (default) — raises `NonFiniteCloseViolation`, whose message states that the mark
  "cannot be valued and must not silently vanish from equity";
- `warn` — emits a structured runtime warning (`handler="held_position_nonfinite_close"`,
  `fallback_action="equity_falls_back_to_cash"`) and values equity at the cash floor;
- `off` — legacy silent behaviour, retained only for byte-identity work.

The failure mode being prevented is specific and worth stating: `np.nansum` turns a NaN mark
into `0`, and the end-of-day `_close_position` no-ops on a bad price, so without this guard a
held position would quietly disappear from equity rather than error.

**Symbol whose data ends.** `liquidate_on_symbol_end` (`:11553`) detects the last valid bar
per symbol — current close finite and `> 0` while the *next* close is non-finite or `<= 0` —
then liquidates the held position at that close and cancels every pending entry, latent
entry, spill remainder and pending exit for that symbol. Its default derives from
`full_rt_compatibility and use_available_bars` (`:1777-1782`), so it activates when
emulating RealTest's available-bars semantics.

Together: a delisted symbol either liquidates at its last good price, or the run refuses to
value it. Neither path silently drops the position.

## What coverage still has to prove

The engine implementing a case is not the same as the journey asserting it. Existing
coverage is scattered, and `tests/test_public_research_journey.py` holds only two tests
(runs-and-reopens, and the installed-wheel variant) over a single-symbol long-only strategy
(`photontest/examples/research_journey.py:23,:53`). So R11's test must assert **economics**,
not merely that a run completes:

- ledger closure — cash plus marked positions reconciles to reported equity;
- attribution residual within tolerance;
- exact reopen identity — a reopened result equals the original;
- for case 7 specifically, that `strict` really raises and `warn` really falls back, since a
  guard that silently stopped guarding is the whole risk here.

**Standing rule for R11: no engine change without a failing case first.** Anything that
looks like a behaviour bug while assembling coverage gets a test written and reported, not
fixed in passing.

## Result-shape traps found while writing that coverage

Every failing assertion in the first draft of `tests/test_daily_journey_contract.py` was my
own misreading of the result contract, not an engine defect. Recorded here because each one
produces a **confidently wrong** conclusion rather than an error, and I hit all four while
already familiar with the codebase. They are a real usability cost for anyone migrating.

| Trap | Reality | What the wrong guess produces |
|---|---|---|
| `run_backtest` return shape | **One strategy → a bare `dict`. N>1 → a list of N+1**: one result per strategy, then the aggregate whose `strategy_name` is `"PORTFOLIO"`, last | The common `res[0] if isinstance(res, list) else res` idiom selects *strategy zero*. My long/short journey "proved" the portfolio only ever traded long |
| Trade entry/exit keys | `entry_date` / `exit_date`, holding **integer bar indices**, not timestamps and not `entry_bar`/`exit_bar` | Guessed keys return `None` for every trade, which reads as "position never closed" — so a working final-liquidation test reported open exposure |
| `portfolio_equity_curve` | Present on a **solo** result; **absent** on the PORTFOLIO aggregate, which carries `equity_curve` and `final_equity` | `KeyError` on exactly the result you wanted. `final_equity` is the field both shapes share |
| Per-trade attribution | Trades carry **no** `strategy` key; attribution is at result level via `strategy_name` | Grouping trades by strategy silently yields one `None` bucket |

Two further behaviours that are correct but counter-intuitive, and cost time to establish:

- **`liquidate_on_end` does not change final equity.** Flattening at the final close turns a
  mark into cash at that same price. Its observable effect is `account_summary.closure_status`
  moving to `"closed"` with a zero `closure_residual`. Asserting on equity instead makes the
  flag look like a no-op.
- **The PORTFOLIO aggregate reports `closure_status: "not_verified"`** with `closure_residual`
  and `position_mark_value` as `None`, where a solo result verifies closure. Portfolio-level
  closure verification is therefore not automatic.

`_portfolio()`, `_entry_bar()`, `_exit_bar()` and `_final_equity()` in that test module are
the small accessors that make these explicit; prefer them over indexing by hand.
