# RealTest rules measured on native RealTest

One row per RealTest rule that was measured by running a small synthetic script on native RealTest.
Each row describes what RealTest and PhotonTest do and gives the comparison status.

Last revised: 2026-11-21. Native engine: RealTest 2.0.99.22 (engine SHA-256 `d02ba1f5...6efc4`)
unless a row says otherwise. These are rule controls on tiny made-up data, not market results.
A row settles only the form it tested. Overview: [PHOTONTEST_AND_REALTEST.md](../PHOTONTEST_AND_REALTEST.md).
Feature families and limits: [REALTEST_COMPATIBILITY.md](REALTEST_COMPATIBILITY.md).

**Status words**

| Status | Meaning |
|---|---|
| Same | PhotonTest gives RealTest's answer; no change was needed, or both refuse the form. |
| Fixed | PhotonTest was changed to give RealTest's answer. |
| Kept different | PhotonTest deliberately differs; the reason follows. "Refused" means the import stops with a line. |
| Native pending | Controls are ready but no native receipt exists yet. PhotonTest's current answer is shown. |

## 1. Sizing and allocation

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| A strategy's allocation (`S.Alloc`, the Percent base) is read at the start of the fill bar's date: the close of the bar before the fill bar. ThisClose uses the previous close. | Same on both engine paths. | Fixed |
| A scheduled NextClose entry sizes from the decision bar's close (NC-5). | Same. | Fixed |
| A DynamicSizing target sizes at the decision row's close (TGT-15). | Same. | Fixed |
| `QtyFinal` is in QtyType units: Percent 7.8 means 78 shares, Value 7.8 means 0 shares (SB-8). | Same. | Fixed |
| A strategy without `QtyRound` keeps whole shares even when another strategy sets `QtyRound`. Explicit `QtyRound: 0` keeps fractions. | Same (the importer used to drop the default). | Fixed |
| `Allocation` formulas: `Combined(S.Equity)*k`, `S.Equity*k` (own equity net of commission), `S.StartEquity*k` (fixed start). | Imported as `allocation_basis` and `allocation_scale`; same share counts. | Fixed |
| `Allocation: 25%` is a syntax error. | Refused. | Same |
| `Compounded: False` (no StartPercent) makes `S.Alloc` the fixed AccountSize. | Imported as the `start` basis; same quantity. | Fixed |
| On Daily bars `S.Equity` in a formula is the strategy's own equity and `Combined(S.Equity)` the account, both read live (exits at the fill bar's open count). | `OwnEquity` and `AccountEquity`; the importer maps both. | Fixed |
| On intraday bars both read later bars of the day. | Refused at import. | Kept different: look-ahead |
| Percent and Value size from the order price, not the fill price. `QtyPrice: FillPrice` sizes from the fill. | Same; the fill-price clip was removed and `QtyPrice: FillPrice` maps to `qty_price="fill_price"`. | Fixed |
| Two 75% entries in a compounded shared account both fill (15,000 of entries on 10,000 equity). | Same: imported `Compounded: True` without `MinFreeCash` allows negative free cash. | Same |
| With no `AccountType` the account is Margin with no cash floor: 5,000 shares at 100 fill on a 100,000 account. `MinFreeCash: 0` and `CashSameDay` skip it; Reduce shrinks it. | Omitted AccountType imports as Margin; static `MinFreeCash` is supported. | Fixed |
| With Reduce, `MinNetExp` enlarges a long up to the minimum, past upper caps and past the requested quantity (50 requested, 80 filled; MaxInvested 10 shares, 20 filled). | Never enlarges it: min(request, upper-cap headroom), then the ordinary MinNetExp check skips it (`min_net_exposure`). Both engines. | Kept different: RealTest bug (owner 2026-11-15) |
| A tracker's Reduce ignores account caps and keeps its own caps. | Same in both engines. | Same |
| Combined FillFraction sizes against the account allocation, not reporting sleeves. | Same; held fractions freeze the allocation used to size the order. | Fixed |
| A separate-account sleeve's long entry is clipped by the account's cash. | Same. | Fixed |
| No ruin block: an account below zero keeps opening trades. | PhotonTest stops new entries when the account is below zero. | Kept different: safety (owner 2026-10-02) |

## 2. Orders, limits and selection

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| A selected order counts against every limit from creation, whether or not it fills later. | `creation_time` reservation is the only behaviour (0.10.0). | Fixed |
| A stop or limit that is NaN on its decision row places no order and takes no slot. | Same. | Fixed |
| A rejected candidate is not retried in the same pass; rejected or expired orders are not carried. | Same. | Same |
| `MaxEntries` counts filled entries only; unfilled limits use no allowance; zero allows none. | Same (one-member StatsGroup entry limit). | Same |
| An order whose bar ended unfilled frees its slot before that bar's ThisClose selection. | Same; a Daily order on Hourly data expires at the session's last hour. | Fixed |
| All ordinary-order turns (market, NextClose included) come before any ThisClose turn. | Same on both engines. | Fixed |
| A Daily order on an Hourly script frees its slot in the morning if the full Daily bar shows it will not fill. | Holds the reservation until fill or expiry. | Kept different: look-ahead |
| A NextOpen exit decided at a bar's close cannot free a slot for that bar's open entries. | Same (the early release was removed). | Fixed |
| An entry stop or limit of exactly 0 is no level; with no level left it is a market order. Negative levels are literal. | Same. | Fixed |
| Stop plus limit is a stop-limit order: the stop triggers, the limit bounds the fill. | Same. | Fixed |
| In SetupSkip, `OrderSum` counts this pass's accepted orders plus the candidate; Combined counts all strategies. | Same, also for `OrderSum(Side * FillFraction)`. | Fixed |
| `MaxPositions` resolves fractions half up: 2.5, 3.2, 3.7 give 3, 3, 4. | Same. | Fixed |
| `MaxSetups: 2.5` selects three symbols, literal or formula. | Same: round half up in importer, compiler, loop and core. | Fixed |
| Percent StatsGroup and Combined limits divide the group's dollars, new order included, by the entering strategy's `S.Alloc` (CASH-8). | Same. | Fixed |
| A NaN `StrategyScore` counts as 0 (SSS-2). | Same. | Fixed |
| `StrategyScore` reads `S.Equity` at the decision bar's close (SSS-6). | Same. | Fixed |
| `S.Positions` in Quantity is the strategy's own count, net of exits at the same open (SB-3). | Same. | Fixed |
| MinNetExp/MaxNetExp check both bounds for every entry: a short that leaves net above a negative MaxNetExp is skipped; with `Reduce` a long is enlarged up to MinNetExp, past upper caps and the requested size. | Different on purpose: one-sided band (a long meets only MaxNetExp, a short only MinNetExp; never enlarged). Agrees with native for normal bounds (MaxNetExp > 0 > MinNetExp). Owner decisions 2026-11-15. | Different |
| Book reads at a close leave out positions whose market exit at the next open is decided at that close. | Same, both cores: EntrySetup, ExitRule and MaxNewPos book reads; an exit rule sees exits already taken earlier in the same open pass. | Same |
| `SetupSum` is a running count in symbol order: in EntrySetup without the current setup, in SetupScore with it (RES-6). | Same (EntrySetup and SetupScore; inside Extern/Combined in SetupScore: refused). Rust: refused (no SetupSum op). | Same (543 P1-b6, row 28) |
| Nonfilled orders hold no capacity; exits at the same open free capacity before new entries; overlapping groups bind. | Same. | Same |
| `Category: 1`, `MaxSameCat: 2`, three tied setups: two enter, the third is skipped as "max same category". | Same (native RealTest 2.0.32.0). | Same |

## 3. Exits, fills and rounding

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| A partial `ExitStop` fires once per day (PX-3). | Same. | Fixed |
| A NextClose exit rule marks `S.M2M` at the exit bar's own close. | Marks at the prior close. | Kept different: look-ahead |
| A gap through a long or short stop or target exits at the open (90/110), also at exact equality. | Same: the default checks opening gaps before bar shape. | Fixed |
| Default Ambiguity: bullish bar takes the stop, bearish bar the limit; on a doji neither fills; a gap opens through the stop; a NextOpen entry can stop out the same bar. | Same, except the doji: it takes the stop (wave Q8). | Doji kept different: RealTest bug |
| `PriceRound .01` rounds stop and limit levels to the nearest step (100.004 and 99.996 to 100). | Same. PhotonTest's extra directional price steps have no native counterpart. | Same |
| `QtyRound .1` keeps 0.3 at 0.3. | Same. | Same |
| Partial exit quantities round down by a fixed `QtyRound`; below-step quantities do not fill. | Same. | Same |
| With a `QtyRound` that changes after entry, partial exits are 12/12/6. | Refused: the capture and rounding rule is not settled. | Kept different: refused (unsettled) |
| Commission formulas reading `Shares`, `FillPrice`, `IsExit`; slippage on entry only. | Same economics (14.5979 and 13.4022 unrounded). | Same |
| A strategy without `ExitRule` holds to the end of the test. | Same (imports as `0` with a note). | Fixed |
| Hourly data that ends before the test: native closes on the first eligible bar of the last date. | Closes at the symbol's last bar close. | Kept different: owner's last-bar-close rule |

## 4. Missing bars and clocks

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| A Daily or Weekly bar is built from the bars the symbol has: first open, high, low, last close, summed volume. | Same for Daily, Weekly and Monthly clocks. | Fixed |
| A Daily NextOpen on hourly data with a missing first bar fills at the symbol's next bar; a Daily NextClose without the day's first bar places no order. With `AllowMissingBar: False` neither carries past the next day. | Same on both paths. | Fixed |
| A ThisClose or NextClose rule exit at a missing last bar fills at the symbol's last close of the period. | Same. | Fixed |
| A Weekly NextOpen fills at the first observed bar of the next week. | Same. | Fixed |
| `AllowNoVolume: False` skips a flat zero-volume bar but fills a nonflat bar with zero volume. | Same when the field is written. | Same |
| Each symbol starts recursive Data on its own first bar. | Same. | Same |
| A Daily clock derived from Hourly bars: native's Daily entry price moved when a later hourly bar changed. | A later bar cannot change an earlier entry. | Kept different: look-ahead |

## 5. Functions and expressions

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| Missing values in `and`/`or`/`not` follow RealTest's left-to-right result (CMP-05). | Same in every evaluator. | Fixed |
| `x/0` is 0; a comparison with a missing side is missing; an infinite side compares equal; `If()` with a missing condition is missing. | Same in every evaluator. | Fixed |
| `Min`/`Max` of missing bar data are missing (but skip an undefined `PrevExitStop`). With an infinite operand the native answer depends on argument order. | Imported RTS: same for missing bar data and previous levels (see the 2026-11-15 Min/Max controls); Python/PTS formulas skip a missing operand. Infinite operands unsettled. | Imported RTS fixed; infinite operands open (strict xfail) |
| `IF(NaN and 1,a,b)` and `not (NaN or 1)` are missing; `IF((NaN) and 1,11,22)` is 11; `5 or 7` is 5; `5 and 7` is 1. | Same for these forms; other nested missing conditions refuse. | Fixed |
| `&`, `\|`, `&&`, `\|\|` are syntax errors. | Refused. | Same |
| Percentile is the value at floor(p*(n-1)/100), ascending; missing physical bars are skipped. | Same: one shared kernel. | Fixed |
| Skewness is the population estimator: [1,2,3,9] gives 0.97940938. | Same. | Same |
| Trigonometry takes degrees: Sine(30) = 0.5. | Same. | Fixed |
| Regression uses X = 0..N-1; StdErr uses N-2. | Same. | Fixed |
| Cross-sectional rank ties are ordinal: [100,100,114] ranks [2,3,1]. | Same for imported scripts; PhotonTest's own default unchanged. | Same |
| `TradeStatAvg` and friends on an empty history are NaN. | Same for imported scripts. | Same |
| `RSI` is 0 when a window has gains but no losses (inline and stored). | 100 (Wilder); a flat window stays 0, as native. | Kept different: RealTest bug |
| `KAMA`, `AEMA`/`AESD`, `RRSI`/`RsiF` start-up and `ICDF` give values PhotonTest does not reproduce. | Refused. | Kept different: refused (not reproduced) |
| `RandomSeed`: same seed gives the same scan, another seed differs. | `Random` and `RandomSeed` refused. | Kept different: refused (RNG not reproduced) |
| `#OnePerSym` on a formula with bar references is a parse error. | Refused. | Same |
| `Sum` startup gives NaN in the first cells; `CDF(1)` differs by 5.6e-9. | Partial startup; PhotonTest's own CDF approximation. | Kept different: documented numerical difference |
| `Highest`, `Lowest`, `MA`, `PercentRank` with `min(BarNum, N)` use the bars available so far. | Same. | Fixed |
| A window count that changes by bar, like `Max(2, Min(BarNum, 4))`. | Refused. | Kept different: refused (no exact reproduction) |
| `MA` with `UseAvailableBars: True` averages the bars available; without it, it needs N bars. | Same on every evaluator path. | Fixed |
| Omitting `UseAvailableBars` means False: a Daily `Highest(H,50)` stays unavailable at BarNum 29, in EntryStop and value fields alike. | Same on every path (base, stop, Data and Library windows; Python and Rust cores); PhotonTest used to make base windows permissive when the setting was omitted. | Fixed |
| `Round(x, 0)` leaves x unchanged; `Round(4.5)` is 5. | Same (step 0 used to act as step 1). | Fixed |
| `Symbol = $BBB` in a Daily EntrySetup selects BBB. | Same (was an unknown variable). | Fixed |
| A string Data item never equals `Symbol`. | Refused. | Kept different: refused (no runtime strings) |
| Duplicate Data and Library names: the later definition wins with `AllowSameName`; repeated `Parameters` keep the last list. | Same; the Parameters rule was corrected. | Fixed |

## 6. Statistics

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| AvgWin, AvgLoss and Expectancy use per-trade capital returns; SQN uses the population standard deviation. | Same. | Fixed |
| A futures trade's capital includes the point value. | Same. | Fixed |
| Prior-period `WinAmt[1]`, `WinPct[1]`, `Exits[1]`, `Entries[1]`, `NetPct[1]`, compounded `TWEQ[1]`. | Same. | Fixed |
| Intraday `WinAmt` from pieces already closed in the current period. | Same; other intraday period statistics refuse. | Fixed |
| `DDPct[1]`, dollar `TWEQ`, start-allocation drawdown, group drawdown. | Refused. | Kept different: refused (state not carried) |
| `DaysPerYear` 252 or 365 sets `S.BPY`; zero gives `S.BPY` 0. | 252/365 same; zero and hourly refused. | Same (252/365); kept different: refused (zero, hourly) |

## 7. Account and interest

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| Cash interest posts once per calendar date from prior-close balances, calendar days over 365.25, compounding; the first test date earns zero; hourly posts once per date. | Same within 5.1e-7 on both engines (`balances_v1`). | Fixed |
| Margin interest is charged on negative free cash; none on the entry date. | Same. | Fixed |
| Short loan and short proceeds interest use the entry price, not moving closes. | Same. | Fixed |
| Bare `AccountType: Cash` and literal `RiskFreeRate` are parse errors. | Refused with RealTest's reason. | Same |
| `CashSameDay`/`CashNextDay` skip oversized entries. | Refused (PhotonTest would clip). | Kept different: refused (cash model not mapped) |
| `EndOfTestExits` and `UseAvailableBars`. | Same. | Same |

## 8. Settings, source and data

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| Settings and TestSettings apply in source order; the last value wins. | Same. | Fixed |
| `Ambiguity`, `QtyRound`, `Compounded`, `PriceRound` inside Settings are parse errors. | Refused with that reason. | Same |
| `DaysHeld` is a parse error. | Refused; `BarsHeld` is supported. | Same |
| Strategy, Benchmark and Template names lose their spaces; nested `Using` takes the first parent. | Same. | Fixed |
| An imported CSV keeps history before the test start for indicators. | Same. | Fixed |
| Daily `NumBars` takes the last N dates of the literal window; `DateSym` checks the symbol but does not filter the calendar; an unknown `DateSym` is an error. | Same for a single local Daily source; other shapes refused. | Fixed |
| A Parent Import excludes child-only symbols. | Same. | Fixed |
| CSV layout, delimiters, number formats, lists, folders, weekends, `RemoveLatest`, date formats, two-digit year pivot 49/50, windows. | 143 controls: 111 accepted, 14 refused, 18 unsettled. | Same (accepted forms) |
| `ExcludeIf` is decided on each symbol's last bar and drops its whole history. | Refused. | Kept different: look-ahead |
| DataValueFile dates with a time of day: the time is dropped. | Refused; date-only intraday values publish at the next midnight or the next date's first bar. | Kept different: look-ahead |
| DataValueFile with raw and aligned fields in the same CSV drops a gap value. | Refused (mixed shape). | Kept different: refused (native rule not found) |
| A daily event after the close is visible on the same date. | Visible from the next bar. | Kept different: look-ahead |
| An active Benchmark does not change a fixed-quantity strategy's trades. | Same (Daily/Weekly supported). | Same |
| Intraday Benchmark equity in sizing reads the entry bar's close. | Intraday Benchmark refused. | Kept different: look-ahead |
| `-orders` text lists and CSV baskets. | Byte-identical on 47 controls. | Same |
| Futures: supplied PointValue, TickSize default for PriceRound, entry-frozen FuturesMargin, Reduce on notional headroom. | Implemented from 48 native controls; provider roll timing and CSI exports unproved. | Fixed |

## 9. Native pending

These cases describe PhotonTest's current behavior. A matching native result is pending.

| Question | PhotonTest now | Status |
|---|---|---|
| Inline EMA/ATR/RSI/ADX: finite precision window or full-history recursion? | Ten scan rows of 396 values saved. | Native pending |
| ThisClose `BarsHeld` starts at zero? | Exits Jan 7 close with Bars=1. | Native pending |
| Exit levels from the prior bar or the current bar? | Exits Jan 10 at 85/115. | Native pending |
| A stop already passed at entry. | Exits immediately at 90. | Native pending |
| Price rounding ties after slippage: half up or to even? | Entries 100.01/100.25, exits 100. | Native pending |
| `#Sum` of all-missing values: NaN or zero? | NaN/100 sums, one trade. | Native pending |
| Turns: interleaved or batched; frozen or greedy ranking. | All four controls refuse `GreedyScoring`. | Native pending |
| Is an unfilled daily limit in `PositionSum`? | One closed morning H trade when touched, two when never touched. | Native pending |
| Commission inputs from the entry bar or the setup bar? | Nets 11.60 after 4.40 commission. | Native pending |
| Negative-exposure room reduces a short? | Shorts 20 shares. | Native pending |
| Reduce dollar floor after or before `QtyRound`? | AboveFloor 5.5, EqualFloor 5.5, others as listed in the README. | Native pending |
| An open Daily position counts toward Combined MaxExposure until its intraday exit fills. | Yes. | Native pending |
| A pending Daily limit entry is outside Combined and StatsGroup `PositionSum` until it fills. | Yes. | Native pending |
| Dated reference rates (`RiskFreeRateSym`): which date's rate applies. | Latest rate dated strictly before the account date. | Native pending |

See [Compare against native RealTest](../guides/COMPARE_WITH_NATIVE_REALTEST.md) to compare your own scripts.

## 2026-11-21 RTS import and Optimize controls (native 2.0.99.30b)

Engine SHA-256 `ac66c4a1...bf5fb51`.

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| `OptTimeUnit: Days` counts days that have bars, by calendar date, on Daily and hourly clocks alike. A weekend is not counted (length 2 from Friday ends Monday). Hourly bars on either side of midnight belong to their own calendar dates. `OptAnchor` holds as on Daily. | Same windows; each runs from the first bar of its first day to the last bar of its last day. | Fixed |
| With `OptTestLength: 1` and `OptTestInterval: 1`, native adds one last empty row dated the day after the last bar (`1/15/25 - 1/14/25`), with no trades, on Daily and hourly. It does not appear with length 2. | No empty row. The row has no bars and no trades. | Kept different |
| A `DataPath` file and `CSVFile` rows for one symbol, differing only in case, are one instrument with one continuous history. Its spelling comes from the first declared source: `aapl.csv` then `AAPL` rows trades `aapl`; the reverse order trades `AAPL`. | Same. | Fixed |
| A `DataPath` symbol keeps its file-stem spelling (`aapl`). A `CSVFile` symbol is upper-cased (`aapl` rows trade `AAPL`). | Same. | Same |
| A misspelled `Setings:` block placed after a Settings section is a parse error (`unrecognized setting name`). Native handling at the very start of a file is **not measured**: the service always writes its own Settings block first, so no job can put text there. | At file start: ignored with a visible warning naming the block; the script runs as it did before. | Native pending |

## 2026-11-15 Min/Max and timing controls (native 2.0.99.30b)

| Rule (native RealTest) | PhotonTest | Status |
|---|---|---|
| Min/Max propagates an unavailable price-history operand, in either argument position and nested; this suppresses unavailable Quantity and EntrySetup results. | Imported RTS uses `rt_min`/`rt_max`; Python/PTS Min/Max retains its skip rule. The importer-generated partial-exit clamp retains its existing rule. | Fixed |
| Direct previous protective-level operands seed with family-specific signed sentinel values; an unavailable new level preserves the last finite previous level. | Imported two-argument Min/Max previous operands use the measured stop/limit sentinels; RTS recurrence retains finite state across unavailable updates. Raw initial previous-level reporting is a separate pre-existing difference. | Fixed in the pinned protective forms |
| Unassigned-session Daily NextOpen market pricing reads the same day's last valid source open at/before22:00; a missing22 selects21, terminal coverage ending20 selects20. | Default remains causal. A private comparison scope can reproduce this reference, followed by authored costs/rounding. Public run_rts, Desk, MCP, optimize, sweeps and live refuse the option. | Kept different by default: native look-ahead |
