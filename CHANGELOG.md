# Changelog

## 0.10.6

- `photontest quickstart` and the free starter pack run again on a day Yahoo has lost. On 22 December 2026 Yahoo's list had no
  bar for any fund, and the first run stopped. Up to three such days are now left out for all nine ETFs, and the summary and
  the report name them. Nothing else changed.

### Known issues in 0.10.5 and 0.10.6 (Python only; scripts are not affected)

- **Bars inside the day without a declared bar size can see later prices.** A rule that contains `Hour`, `Minute`, `BarDateTime`, `SessionMin`, `SessionBar`, `RelVol` or
  `SameBarAvg` reads the whole day's bar, so in the morning `C` is already the day's last close. Say what your bars are before the run:
  `data.attrs.update(timeframe="30m", bar_label="start")` with your own bar size, and `"end"` when a bar carries the time it ends. The fix comes with 0.11.0.
- **A position bought at the close can leave the same day by a price from before the purchase.** It needs `entry_time="this_close"` with `exit_stop` or `exit_limit` and the
  default rules. Run it with `{"selector_mode": "realtest", "allocator_mode": "realtest"}` in the options. The fix comes with 0.11.0.

## 0.10.5

- Rust core: a Quantity formula that reads `AccountEquity` (RealTest's `Combined(S.Equity)`) or `S.M2M`
  (`StrategyM2M`) now runs on Rust, with the Python engine's orders and fills: both read the book at the formula
  bar's close, as `OwnEquity` does. Such runs fell back to Python; their results do not change. With pyramiding, a
  same-bar open entry, target mode, Orders mode, a Daily, Weekly or session clock over finer bars, `S.M2M` inside
  Extern, PositionSum, This or an offset, and under the sequential selector they stay on Python.
- Rust core, sequential selector: a Quantity formula that reads `OwnEquity` now runs on Python. The Python engine
  sizes each order at its fill, so a later entry of the bar sees the earlier fills' marks; the Rust core sized
  them all at allocation, so a bar with several entries could size them differently.
- `load_yfinance` / `load_yfinance_multiple`: a few Yahoo bars whose open or close sits outside their own high-low
  range (rounding in adjusted prices; SPY has some since 2006) no longer reject the whole download. The bar's high and low are
  widened to cover its open and close (same bar only, open and close unchanged), and a warning names the symbol, dates and
  values. Missing, non-finite and non-positive prices are still refused.
- Rust core: `allow_unresolved_group_members=True` now runs on Rust: a StatsGroup member name that matches no
  strategy is skipped with the same compile warning (`stats_group_membership`) as on the Python engine, and the group
  caps apply to the members that do match. Such runs fell back to Python; their results do not change. Without the
  option an unresolved name still raises the Python engine's error.
- Rust core: `fee_bps` (under the default `fee_model='price_impact'`) and `impact_model` ('linear', 'sqrt', with
  `impact_model_coef`) now run on Rust, with the Python engine's fill prices: the fee is one multiplication with
  `slippage_bps` when no cost formula, fill-type bps, cost model or rounding is on, else it comes after the slippage,
  the slippage model and the impact model, before PriceRound; the impact model prices each fill with its size, as
  `slippage_model='sqrt_impact'` does. Runs that used them fell back to the Python engine; their results do not
  change. Target mode, Orders mode, QtyPrice: FillPrice and an impact model with coefficient 0 stay on Python.
- Rust core: `price_on_market='close'` now runs on Rust: a market entry of a strategy without an EntryTime (and
  without the RealTest timing defaults of `allocator_mode='realtest'`) fills at its fill bar's close, after that
  bar's opening and intrabar fills and in the re-entry pass, as on the Python engine. Such runs fell back to Python;
  their results do not change. A strategy clock, a Session, Orders mode, volume spill, route slippage formulas
  (OpenSlip, ...), EntryTradeValue, day orders (`entry_order_days=0`), leverage, and under the sequential selector
  a price-order strategy or a ThisClose/NextClose strategy beside it stay on Python with the option.
- Rust core: a known delisting's cash payout (`delist_price`) now books at its declared price under
  `slippage_model='sqrt_impact'` and `impact_model` too, as without them (no slippage, fee, impact or rounding); the
  size-priced exit path used to price it again. Rust only: the Python engine ignores `delist_price`
  (KNOWN_BUGS Delist-Price-1).
- Rust core, target mode with separate strategy cash and balance interest: a NextOpen or NextClose target formula
  that reads `Cash` now sizes from the strategy's cash at the previous close, before the night's interest, as the
  Python engine does. The Rust core read it after the interest, so the target could differ by a few shares.
- Rust core, target mode: a ThisClose or NextClose target sleeve beside an ordinary sleeve with intraday ExitStop or
  ExitLimit now runs on Python. The Python engine runs the close target orders before the bar's intraday stop and
  limit exits, the Rust core after them, so a target could trade a bar apart when such an exit filled earlier in the
  bar (KNOWN_BUGS Target-Close-Order-1). The results are Python's until the Python order is fixed.
- Rust core, sequential selector: a Quantity formula that reads `Cash` (for example `IIF(Cash >= 9000, 20, 0)`) now
  runs on Python. The Python engine sizes each order at its fill, with the cash left after the bar's earlier fills;
  the Rust core read the cash at allocation, so a bar with several entries could size them differently. The RealTest
  selector (both engines size at allocation) and `QtyPrice: FillPrice` (both size again at the fill) stay on Rust.
- Rust core, volume spill (`volume_overflow: spill`) beside money caps: an entry whose EntryLimit/EntryStop is exactly
  0 on a bar is a market order, and its spilled remainder now hands the run to Python, as a plain market entry
  already did. The Rust core reserved the remainder at the order price, the Python engine at the position's fill
  price, so a later entry near a cap such as `max_invested` could be taken on one engine and refused on the other.
- Strategy-equity sizing (`use_combined_equity=False`, an allocation basis such as RTS `Compounded: False`) now runs
  on the Rust core beside percent StatsGroup/Combined caps (`MaxExposure`, `MaxNetExp`, `MinNetExp`, `MaxLongExp`,
  `MaxShortExp`, `MaxSymExp` and their formulas), `QtyPrice: OrderPrice` and `OrderSum(...)` in SetupSkip; it used
  to hand the whole run to Python. Rust now divides a group cap by the entering strategy's S.Alloc, an order's live
  `FillFraction` by the reading strategy's S.Alloc, and books an OrderPrice trade's allocation basis on the
  strategy's own S.Alloc, as the Python engine (RealTest: "percent of S.Alloc"). Results are unchanged; the runs move
  from Python to Rust. Still on Python: Reduce beside group exposure caps, scheduled NextClose entries with
  strategy-equity sizing, group caps over a target member, OrderSum with `setupskip_uses_prev_close_equity`.
  A tracker's OrderSum `FillFraction` reads its own S.Alloc beside combined equity too, as on Python (Rust read the
  account's there). (543 row 6)
- **Live: close entries and limit entries in one book.** A book that enters at the close (ThisClose market entries)
  may now also hold resting limit or stop entry strategies, for example a month-end buy at the close beside a
  next-session limit dip. Such a book's close event cancels its working limit and stop entries before it plans
  the close, so they work from the open to about 15:47 New York; a level touched only after that fills in the
  backtest and not live. Books without close entries keep their entries working to the close as before.
- Live: a script Parameter read on the close decision bar (for example `Ready[FillDelay]`) no longer refuses a
  close-entry book; the engine writes Parameters into the formulas as constants.
- **The quickstart book changed.** The Classic ETF Portfolio (`photontest quickstart`,
  `photontest/quickstart/classic_etf_portfolio.rts` and its Python twin in `examples/quickstart/`) drops its QQQ dip
  and weak-close parts and adds an IEF month-end part (20%: IEF over each month's last five sessions, like the TLT
  month-end part). It now runs at Leverage 1.5 with 1 bp slippage plus $0.0035 a share. On Yahoo prices to
  2026-12-17: 11.7% a year, Sharpe 1.01, worst drop 17.3% (the old book: 11.0%, 1.19, 11.6% at Leverage 1 and no
  commission). The report's sensitivity table now shows Leverage 1 instead of Leverage 1.5. A user's existing copy
  in `~/PhotonTest/scripts` is never replaced; delete it to get the new book.
- **Behaviour changes for existing books** in the weights-book batch, in one list:
  - Live: when owners share one partly filled reduction, each owner's part is whole venue lots (whole shares on an
    equities account whose venue gives no increment), no longer a fraction of a share.
  - A removed owner kept to run off its holdings (a deploy that drops it) only reduces on the Rust core too.
  - Target owners: when a symbol leaves the universe, only the closing part of its working remainder keeps working
    (an opening remainder is dropped).
  - Results: a book of trackers only reports zero account exposure; each target decision in the target payload
    names its event (`open` or `close`) and its decision bar.
  - Script columns: aliases of the same function with the same parameters share one evaluation and one look-ahead
    check, which also covers the other outputs the run reads.
  - MCP: new read tools `list_columns` and the per-strategy metrics of `get_rts_run` (`part: "strategies"`).
- Live target owners at the close (`this_close` and `target_events`) on the Rust core: a deployment with
  `portfolio_options.core: rust` sends their close as one net MOC per symbol, decided on the forming bar, and books
  the proven fills next step as one signed change per symbol (FIFO lots, exits first), so a day long to an overnight
  short is one close order; a crossing close order the venue refuses still sends its exits exit-only. Orders runs
  step `target_events` owners on Rust. **Behaviour changes:** the close planner no longer drops a target owner's
  re-entry on a symbol it exits (`close_reentry_refused` stays for order-mode owners); on a live close bar a target
  owner due at the close drops its working remainders and books only its settled fills; a target owner's proven
  fills on a live bar are booked as filled (no account, symbol or volume cap re-applied, both cores); on the Rust
  core a run-off target owner only reduces; two owners' shared partial opening sale is split in whole venue lots
  (whole shares on an equities account whose venue gives no increment); the close runs the open's failed-weight
  rule; a refused crossing close order goes exit-only only for a refusal of its new exposure.
- MCP: `photontest-mcp --python-dir PATH` (off by default) lets an agent write Python column and weights-tree modules
  into `PATH/agent_columns` (`write_column_module`, `delete_column_module`, at `write_safe` or above) and trusts those
  files in that server process only; runs that name them stay in the process even when PhotonDesk runs. Trusted local
  code with the user's rights, not a sandbox. `list_columns` marks them `agent: true`.
- PhotonDesk: the Rebalance tab shows each target change's event (open or close) and decision bar.

- Rust core: a formula that reads `is_in_universe` reads the supplied membership column, as the Python engine does, not "the row has a close". A run whose data marks a symbol as a member on a row without a price can now count it there (for example in `#Sum(1, is_in_universe)`).

- Script columns (`Column(...)`, weights books): **behaviour change:** a column is now missing on any row where the
  symbol has no bar (a gap after its first bar too), not the function's value there, so a target owner makes no
  decision on such a day, and cross-sectional counts over a column (for example `#Count`) no longer include a symbol
  on a day it has no bar.

- Engine: a run handed from the compiled core to the Python loop (a snapshot or a resume) now keeps the same
  `daily_loss_limit` reference as an unbroken loop run when the book has cash flows (CashInOut or an owner's
  CashList). The loop moved that reference by deposits and withdrawals even with the limit off; now it does so only
  with the limit on, where the run is always on the loop. No result changes: with the limit off the reference is
  never read. This closes the 0.10.4 known issue.

## 0.10.4

- Known issue: when a run's state is handed over between the Rust core and the Python loop (a live resume), the
  `daily_loss_limit` reference can differ with futures margin or owner cash flows. Backtests are not affected. The
  fix comes in the next release.
- Windows and macOS: one-line installers for Windows 10/11 (`install.ps1`, PowerShell, no admin rights) and macOS
  (Apple Silicon and Intel, the same `install.sh` as Linux). On Windows and macOS the installer runs the sample book
  and adds a PhotonDesk icon; `photontest shortcut` makes one later. photon-rust-core 0.1.2 ships prebuilt wheels for
  Linux x86-64, Windows x64 and both Macs.
- Share by link: `photontest share` pages show 12 key numbers, each with the benchmark's number and the gap, a
  one-line summary, a month-by-month heatmap with the benchmark's year, and the average trade after costs. Pages use
  the photonresearch.dev paper look; `--theme dark` (or the Desk Share dialog, or the MCP `theme` field) gives a
  dark page. Pages shared before keep working.
- PhotonDesk: a Paper theme beside Dark and Light (Settings, Theme). Cards show how far ahead or behind the benchmark
  each number is (+2.14%, 1.6x larger), and the monthly heatmap shows the benchmark's year next to the Year column.
- Package metadata: PyPI description, keywords and links point to photonresearch.dev/photontest; `glama.json` for the
  Glama MCP catalogue; GitHub release notes are made from this file.
- Docs: a Google Colab quick-start notebook, `examples/notebooks/photontest_quickstart.ipynb`, with an Open in Colab
  badge in the README. It installs PhotonTest from PyPI, runs `photontest quickstart` on free daily prices, shows the
  key numbers and an equity chart, then changes the rotation's score and compares the two runs.
- Rust core, Orders mode (owner 563, row 63): a book that buys at the close steps on Rust, as on Python. The live
  close step's `close_decision_bar` (ThisClose entries uncapped by the bar's fill feedback, the close decisions
  recorded) and `close_settlements` (named cells take no native close action; each leg closes or opens exactly its
  settled shares at the close and is reported) run in Rust Orders mode, and so does a deferred exit fill
  (`deferred_exit_ts`, booked at the next good bar's start, W5 #2). With either close input a released ThisClose
  entry is sized without the same-close exit proceeds, as on Python (research keeps the RealTest rule). Before, these
  inputs were refused on Rust, so such a book could not be enabled on the Rust core.
  A proven exit (a settled or deferred exit fill) books exactly its shares on Rust, as on Python. An
  `exit_stop_time` / `exit_limit_time` declared at a close without its formula now keeps a same-close slot on Rust (in
  research too) and gives a valid-empty close decision, as on Python. An explicit empty `close_settlements` is the
  live close step on Rust too.
- Live intraday US equities (2026-12-16): a US-equity book on 1, 2, 5, 10, 15 or 30-minute bars runs live with the
  script of its backtest. New: an equities intraday schedule on bar closes (`interval_minutes` equal to the
  timeframe, `settle_seconds` delay, events bound to their bar close, admitted until the next bar closes); market
  data `provider: alpaca` (completed regular-session bars, raw, New York start labels, `vwap`, `trade_count`); a
  resting entry (`entry_order_days` above 1) kept working at the broker across intraday events; exit timing
  `session_close` (both cores; live a MOC order on PhotonOMS equities books); a Rust target formula may read a named
  sleeve's positions (`Extern(@Strategy, PositionSum(...))`). **Behaviour changes:** a broker fill of our own limit or
  stop entry is booked on its bar when the bar misses the model's price test (it used to be adopted as a mismatch or
  held as `model_broker_drift`, on daily books too); intraday equity events keep the session's own bars (they were cut,
  so such a book never stepped); a daily-only market-data provider with an intraday timeframe is refused at
  validation, and an equities intraday schedule needs `provider: alpaca`; `session_close` with an `exit_qty` is
  refused on intraday clocks; live (daily books too) an intraday `exit_stop` or `exit_limit` sized to a part of the position
  (`exit_stop_qty`, `exit_limit_qty`, or `exit_qty` without them) is refused at activation, as scale-out targets and
  partial stops are not supported live yet (use a rule exit with `exit_qty`); a deploy or repin waits while a closing
  exit is pending; New York bar labels keep
  their wall time through the cycle log across DST.
- A symbol `Extern($SYM, f)` in a Data item on another clock (a `BarSize: Daily` block of an hourly book) whose
  formula has a value where SYM has no bar (`BarDate`, `BarDateTime`, a constant, `NoNaN(C, 2)`) runs on the Rust core
  (543 row 3, other clock; it used to hand the run to Python). Rust equals the Python loop: a period of that clock
  without any of SYM's bars (a missing day, before SYM lists, after it ends) is nan, a period with some of its bars has
  the value (RealTest guide 13158, 9531-9532). Still refused on Rust: such a formula with a lag or window when SYM
  misses a row after its first bar, and a time of day (`BarDateTime`, `BarTime`, `Hour`, `Minute`) inside such an
  Extern on a weekly or monthly clock (the two cores stamp those periods differently).

- PhotonDesk results screen:
  - Compare a finished run with a benchmark, without running it again. On Overview and Monthly, pick SPY, QQQ, DIA, IWM
    or type a symbol. It is bought at its first close on or after the run's first trade day (the first day for runs that
    are not scripts) and held. The chart draws it, the cards and the full table show its numbers with better or worse,
    and a card shows the correlation of returns. Limits: prices come only from the run's own parquet file or from
    PhotonData's files on this machine, never a download. Daily closes are matched by day, so inside a day the line can be
    ahead of the clock. There are no numbers when the prices do not cover the period or the script uses its own
    `Allocation` rule, and no benchmark Max DD and MAR for an intraday script Test.
  - The equity chart shades the three deepest falls from peak to recovery; a click on one, or on a row of the falls
    table, shows that period. **Falls** turns the shading off. The curve names sit above the chart; a click hides a curve.
  - Monthly has an average row and bold best and worst months, and with a benchmark it shows Strategy, benchmark and
    Difference in points. The yearly average uses full years only, and a script's averages start after its first trade.
    A script run with deposits or withdrawals shows no Difference, and no benchmark net profit and total return.
  - Overview shows the main charts on one page: equity, exposure, monthly returns, closed-trade P&L by symbol as winner and
    loser bars, and a histogram of closed-trade returns, all for the chosen period. Every chart has an Enlarge button. The
    phone shows the same page, with the period and benchmark choice. The Symbols tab leaves out tracker trades, which are not
    in the account, and a click on a symbol shows that symbol's trades only.
  - The label of a card or stats row opens its explanation by click, tap or Enter. Long decimals in script tables are
    rounded on screen, with the full value on hover; Orders tables keep every digit. A line under the run header names the
    run id, PhotonTest version, core and script hash, with Copy. A run's note can be edited in its header.

## 0.10.3

- Releases go to PyPI from a version tag: `pip install "photontest[data]" photon-rust-core` (the Rust core needs
  Python 3.12+; its first PyPI version is 0.1.1). The MCP server is listed in the MCP Registry as
  `io.github.photon-research/photontest`, started there with uvx on Python 3.12 with the Rust core and the data extra's packages (`server.json`). After the
  one-line install, `claude mcp add photontest -- photontest mcp` adds it to an agent.
- `photontest mcp` starts the MCP server, the same as `photontest-mcp`. The server now reports PhotonTest's version to
  MCP clients (it reported the MCP SDK's).
- Rust core, Orders mode (owner 563: everything on Rust): target-mode books step on Rust, as on Python. On the synthetic
  bar each target fill's FIFO legs are order rows (the close leg an exit, the open leg an entry); the seed carries each
  target position's lots and the planner's prior targets and working orders, and a seed with them runs on Rust; live
  fill feedback caps each target leg by its order's fill, books a target exit beyond the model as a target liquidation,
  and adopts a deferred target entry into the lots (a stale-symbol reversal books the old side's close first). Before,
  such a book was refused on Rust (and fell back to Python in research).
- Rust core seed import: a seed position without its lifecycle (as an owner or broker book seeds it: a
  portfolio-changing deploy, a rollback) is rebuilt from the history as Python does (BarsHeld, trailing marks,
  excursions, entry allocation); a supplied value still wins. Before, Rust refused such a seed, so a Rust book's
  deploy with one was refused. Without a FuturesMargin unit or, on a Daily clock over intraday bars, an entry kind, it
  is still refused by name.
- Rust core: `Weekly()`, `Hourly()` and `TF()` on an intraday test now run on Rust, and so do lag 0 (the period so
  far, up to the current bar only) and a fractional lag (cut to a whole number, as on Python). The Rust core reads
  the same prepared values as the Python engine, so trades and equity are the same. The same-bar look-ahead checks
  (a same-bar entry, `PriceRound`, `Slippage`, a fill-bar quantity) read the formula as written, as on Python.
  Still sent to Python by name: these helpers on a daily test, beside a strategy, Session or Data clock, with
  supplied timeframe bars (`tf_data`), with a Library item named C, an Extern inside them or them inside an Extern
  (Python rejects both), `Highest`/`Lowest`/`PercentRank` of them in a strategy formula (Python fails there), an
  offset, a window or a filtered `#` aggregate of them on a panel with missing bars, with strict warm-up, and when
  their columns would need more than 4 GiB (543 row 59).
- A runtime `StrategyScore`, `EntryScore` or `SetupScore` runs on the Rust core when it reads the settled strategy
  statistics (`S.TWEQ`, `S.NetPct[1]`, `S.DDPct`, also periods back) or, for StrategyScore and EntryScore, `NetExp`
  and its parts on the bar's opening book; a SetupScore reads them through `Extern(@Strategy, ...)` or
  `Extern(@Combined, ...)`. Rust equals the Python loop: a StrategyScore is scored once per bar for each strategy
  with a candidate (it keeps its last score otherwise) and orders the turns; EntryScore ranks a strategy's entries;
  SetupScore ranks its setups. Such runs used to hand the whole run to Python. On the Python loop a StrategyScore or
  EntryScore reading those statistics used to stop the run ("Source statistic and calendar runtime reads require AST
  evaluation"); it now runs. Still refused on Rust (the run goes to Python): scores reading `S.Positions`, `Cash`,
  `Equity`, `OrderSum` or other book state that moves between turns (RealTest re-scores at each turn, both cores
  once per bar), a StrategyScore reading market data, the sequential selector, strategy clocks, Sessions, NextClose
  entries and target mode. `SetupSum` in `SetupScore` now runs on the Python loop as RealTest measured it (RES-6):
  the running count of the bar's setups in symbol order, the scored one included; it used to raise. Inside
  `Extern`/`Combined` it is still refused, and Rust still refuses `SetupSum`. (543 P1-b6, rows 12, 27, 28)
- A strategy that is the first member of several StatsGroups with a `MaxNewPos` formula (for example its own
  `MaxNewPos` formula and a shared group budget) runs on the Rust core (543 P3-b7, row 30; it used to hand the run to
  Python, results are the Python loop's): each group's formula is evaluated on its own and checked against that
  group's count. **Behaviour change (Rust only):** a `MaxNewPos` formula reading the caller's own position
  memory (`BarsSinceEntry`, `BarsSinceExit`) is now refused on Rust; it read the best-ranked candidate's
  symbol, the Python loop cannot run it, and RealTest gives capacity formulas no symbol context (native probe
  pending). Still refused on Rust: a `MaxNewPos` formula with `ThisClose` entries or a close-entry first member
  (both cores), Cash or the equity statistics in one on a coarser or named clock, and entries decided at different
  closes in one bar.
- Rust core, capital sizing (`capital_factor` or `fixed_sizing_capital`) after the account equity falls to zero or
  below (543 rows 66a-66d): the run now stays on Rust and does what the Python loop does. New entries are blocked
  (an entry sizes zero and is reported as `zero_sizing`, or `qty_zero_after_sizing` with the sequential selector;
  a RealTest order sized earlier is refused at its fill as `capital_sizing_equity_nonpositive`), exits keep
  running, and the `capital_sizing_equity_nonpositive` warning comes once. The check runs at the open and at the
  close valuation before the bar's stop and limit exits, as in Python, and entries resume when the equity is
  positive again. Before, such a run fell back to Python as a whole (or, when only the close valuation was at or
  below zero, kept a close entry Python refuses). Target-mode books keep the fallback. The other three run-time
  refusals of this row (OwnEquity, AccountEquity or PrevExit on a row without the symbol's bar) stay: the forms
  the Rust core accepts do not reach them (PrevExit only in a rare tracker-on-a-clock shape, which falls back).

- An `ExitLimit` or `ExitStop` of exactly 0 is no price, as the RTS guide says and as for an entry leg, on
  Rust, the Python loop, the Python bar core, RTS Orders and live fill-time exits. `IF(switch, level, 0)` turns a
  target or stop off. **Behaviour change:** a long's target or a short's stop at 0 used to be a real level, through
  at once, so the position closed at the next open (or, live, at once after its fill). A long's stop and a short's
  target at 0 never fired, so they are unchanged. `PrevExitStop` and `PrevExitLimit` still read the 0.
- `photontest quickstart`: the first run (`photontest demo` still works). It downloads free daily prices for nine
  ETFs from Yahoo Finance (no key; saved in `~/PhotonTest/scripts/data`, reused later, `--refresh` for newer bars),
  runs the Classic ETF Portfolio (`photontest/quickstart/classic_etf_portfolio.rts`: six textbook rules in one
  margin account: a monthly ETF rotation, an SPY-or-TLT switch, a TLT and GLD trend, a QQQ dip, a weak-close rule
  on SPY and QQQ and TLT over each month's last five sessions; 1 bp slippage, no commission; borrowed cash at 5% a
  year) on the Rust core and writes a dark standalone HTML report: the book against SPY and an equal-weight mix,
  holdings and interest, drops, every year, higher costs, one session later, leverage 1.5, how the book was picked.
  `--json` for agents, `--offline` for made-up prices (labeled, own report folder). The MCP server has a matching
  `run_quickstart` tool (`run_demo` still works; saved run, inside the data root). A fresh PhotonDesk opens this
  book when its prices exist. `photontest doctor` ends with a pointer to it. The Starter Book's optional
  single-stock sleeve was removed. PhotonDesk's built frontend ships with the source, so `photondesk` runs without
  Node.js. `examples/strategy_library/rotation/dual_momentum.py` is now `equity_momentum_switch.py`.
- Live daemons, `portfolio_options.core: rust` (DECISIONS 563/576): no event reruns on Python any more. A Rust
  refusal or failure at an event fails that step (`engine_cycle_failed`, reduce-only, nothing sent; the two
  missed-open refusals still halt). Enable and deploy, which already refused a book the Rust core cannot run, also
  try a book that enters at the close in its close-event shape, so such a book is refused while it asks for Rust.
  A Rust book's opening (warm-up, activation and seed models, which the deploy compares and continues from) now
  runs on Rust too; it ran on Python. A portfolio rollback keeps the deployment's core; it dropped it, so a
  rolled-back Rust book stepped on the default core until the next restart.

- RTS tests with `MarkToMarket: False` or `EndOfTestExits: False` now run on the Rust core (543 row 4). Their reports
  read the per-bar dividends or the open positions at the end, which Rust did not return, so every such script
  fell back to the Python loop. Rust now returns both; trades, curves and reports equal the Python loop. No values
  change. `SavePositionsAs` with `EndOfTestExits: True` and `S.FuturesMargin`/`S.FreeCash`/`S.Interest` in reports
  still fall back.
- Exit levels run on the Rust core in more forms (543 P3-b2; they used to hand the run to Python, results are the
  Python loop's): `{TIF: Day}` on `ExitStop` / `ExitLimit` on the test clock (no effect there) and on a sub-daily
  strategy clock (the Day level is frozen for its logical session, a bar level for its owner period, each level on
  its own key); NetExp and its parts in a resting `ExitStop` / `ExitLimit` on a strategy clock or a Session; close- and
  open-qualified levels (`ExitStopTime` / `ExitLimitTime`) with pyramid adds; and `NextOpen` levels on a Daily,
  native or Session clock, which read the `NextOpen` rule's decision row and qualify on its close. Still refused on
  Rust: a Day exit level on a Daily or coarser clock or on a test-clock strategy beside a strategy clock, `ThisClose` / `NextClose` levels on a
  coarser clock, target and Orders mode. Book totals (`Combined(PositionSum(...))`, `OrderSum`) in an exit level
  stay refused by both cores (RealTest documents OrderSum for entry formulas only; native probe pending).
  Fixed on Rust (results are now the Python loop's): a `NextOpen` `ExitStop` / `ExitLimit` that fills at the open
  pays its own `StopSlip` / `LimitSlip` (read on the fill bar), not `OpenSlip`, also on the test clock; on a strategy
  clock or a Session its exit time is the execution bar's start (the open), not its end.
- Strategy-equity sizing (`use_combined_equity=False`, an allocation basis such as RTS `Compounded: False`) now runs
  on the Rust core beside percent StatsGroup/Combined caps (`MaxExposure`, `MaxNetExp`, `MinNetExp`, `MaxLongExp`,
  `MaxShortExp`, `MaxSymExp` and their formulas), `QtyPrice: OrderPrice` and `OrderSum(...)` in SetupSkip; it used
  to hand the whole run to Python. Rust now divides a group cap by the entering strategy's S.Alloc, an order's live
  `FillFraction` by the reading strategy's S.Alloc, and books an OrderPrice trade's allocation basis on the
  strategy's own S.Alloc, as the Python engine (RealTest: "percent of S.Alloc"). Results are unchanged; the runs move
  from Python to Rust. Reduce beside those caps runs on Rust too, its group headroom over the same S.Alloc.
  Still on Python: scheduled NextClose entries with strategy-equity sizing, group caps over a target member,
  OrderSum with `setupskip_uses_prev_close_equity`.
  A tracker's OrderSum `FillFraction` reads its own S.Alloc beside combined equity too, as on Python (Rust read the
  account's there). (543 row 6)
- Rust core: a working entry order under a PriceRound formula (`PriceRound: If(...)`) that rests past its bar
  (`entry_order_days > 1`) rounds its level again on each later bar with that bar's step, as the Python engine does.
  Under the RealTest selector the Rust core kept the step of the order's first bar, so a step that changed while the
  order rested could move a fill (price or bar); the sequential selector's run, which went to Python, now runs on
  Rust. A clocked or session working order under the sequential selector stays on Python.
- `Median(x, n)` follows RealTest's window rule on both cores. With `UseAvailableBars: False` (the RTS default, or
  `rt_use_available_bars: False`) it is missing until the symbol has n bars of its own; with available bars (the
  Python API default) it is the median of the bars so far, as before. A window longer than a symbol's bars, a late
  listing for example, no longer stops the run (both cores raised). Changed values: strict-window runs used to
  read partial medians on each symbol's first n - 1 bars; those rows are now missing, as in RealTest.
- `T.DateIn` and `T.DateOut` in strategy formulas (SetupSkip, exit fields, a `TradeStat` item) are now the trade's
  entry and exit date as a number yyyymmdd (`20240108`), as in RealTest, on the Python loop, the Python bar core and
  Rust; intraday it is the bar's date on the calendar `EntryDate` reads. They used to read the trade's grid row
  number on Python (so `T.DateOut == 20240108` was never true, and `T.DateOut - T.DateIn` counted rows, not a date
  difference) and were refused on Rust. **Behaviour change:** a formula that used them as row numbers now reads
  dates; no such formula was found. Data with integer bar dates refuses them. `TradeStat*(value, count, symbol)`,
  the third argument keeping the trades on one symbol (`Symbol`: its own), now runs on Rust too (it ran on the
  Python loop only; the Python bar core still hands such a run to the loop; a text or Extern filter such as `"SPY"` stays
  on Python, as does an RTS symbol reference, KNOWN_BUGS TradeStat-Symbol-RTS-1). **Behaviour change:** a filtered
  `TradeStat` over `T.QtyIn` or `T.NetPct` after partial exits now reads Rust's per-piece values on Rust (`T.QtyIn`
  the piece's own quantity, as RealTest; the Python loop reads the whole entry's, KNOWN_BUGS Trade-Record-1), as
  the unfiltered form already did. Rust refuses `T.DateIn`/`T.DateOut` on non-UTC calendar
  dates, as it does `EntryDate`.
- Strategy statistics read inside formulas (`S.TWEQ`, `S.NetPct`, `S.DDPct`, `S.DDDlr`, drawdowns, own, StatsGroup
  and Combined) now include the carry a strategy's positions earn or pay in a shared account (dividends, futures
  funding, roll costs, financing), as RealTest and the Rust core do and as `Graphs`/`Results` already showed
  (native `combined_dividends_statistics`). Behaviour change on the Python loop and Numba core: a shared-cash book
  that reads its own or a group's statistics in a formula and holds such carry now gets the carry-inclusive value.
  An own-basis strategy's statistics allocation now uses the same net previous row on every core (Rust too). (543 X1)
- Own-basis sizing in a shared account (`S.Equity` read in a formula, `Allocation: S.Equity * k` and its `S.Alloc`)
  now includes the carry the strategy's positions earn or pay (dividends, futures funding, roll costs, financing),
  as RealTest's per-strategy `S.Equity` does and as the strategy's `Graphs`/`Results` curve already showed. Behaviour
  change on every core (Python loop, Numba core, Rust): a book that sizes from its own equity beside other strategies
  in one account and holds such carry trades different sizes (the `combined_dividends_statistics` book with
  `Allocation: S.Equity * 0.5` buys 10, 50, 310 shares where it bought 10, 40, 170). A sole strategy's
  explicit `Allocation: S.Equity * k` now counts its positions' carry too (its `S.Equity` in a formula already read
  the account's postings). Where a run carries no RealTest compounding metadata (Python API strategies), an own-basis strategy's
  `S.NetPct` divides by that sizing allocation, so it moves too, and with it the compounded `S.TWEQ` and the
  percent drawdowns (`S.DDPct`, `S.MaxDDPct`). Separate accounts (`StartPercent`) and
  `Combined(S.Equity)` sizing are unchanged. Another strategy's equity read through `Extern(@name, S.Equity)` (and
  its `Cash`) includes that strategy's carry too, at the decision close for a NextOpen setup (Python loop and Numba
  core; Rust refuses a strategy scope's Equity/Cash read). (543 D1)
- `FeesList` / `CashList` owner flows run on the Rust core (it used to hand the whole run to Python). The amounts
  post at the start of their session, before its fills, so a same-day deposit can fund an order. The equity
  statistics read in formulas leave CashList amounts out (as native `wave_v/cashlist`); before, Python refused those
  reads. `S.DDDlr`/`S.MaxDDDlr` with a `FeesList` stay refused on every core until a native probe. (543 row 22)
- Rust core: runs that went to Python now run on Rust with the same results: `rt_rank_mode="realtest"`,
  `qty_type="fraction"` (the order's dollars are Quantity times the account's cash, or the strategy's own cash with
  separate cash; fraction under the sequential selector, with pyramiding, in Orders mode or on a strategy clock
  still goes to Python), `HVOL` on a symbol with a single bar (no return, so missing on both cores), and
  `S.Number`, `S.StartEquity` and `S.Exposure` in trading formulas on intraday bars (a day count, `S.Number`,
  `S.WinAmt`, `EntryDate` or `RTBarDate`, on a decision clock whose local bar dates differ from the UTC ones,
  e.g. a timezone declared only in the frame metadata, goes to Python). Changed on Rust (daily bars
  too): `S.Exposure` in a trading formula marks a held symbol at the formula bar's own close; on a malformed bar
  (`data_validation_mode` warn/off) that is the supplied close, or the fill price when the close is missing, as
  the Python loop does (Rust used to carry the last valid close). The trade-count statistics (`S.Entries`, `S.WinPct`, ...) stay refused on
  intraday bars on both cores until RealTest's intraday answer is measured.
- `accrue_funding=True` on perpetuals without a `funding_rate` column raises its error on the Rust path directly (the
  run no longer goes to Python to fail there). Changed: with `asset_class="crypto_linear_perp"` (or perpetual
  instrument metadata) and no `account_model`, the Rust core used to run such a backtest without funding; it now
  raises the same error as Python. A computed `funding_rate` (a Library or Data item, a feature provider output, a
  Learn forecast) still supplies the rates (that run goes to Python).
- StratData over a StatsGroup of more than one strategy stores the group equity statistics (`S.TWEQ`, `S.NetPct`,
  `S.DDPct`, ... and their `MaxDD` forms), the same values `Extern(@Group, S.DDPct)` reads. Such runs used to stop
  with "StratData cannot use unsettled statistics over a multi-strategy StatsGroup"; other statistics
  (`S.Entries`, `S.WinPct`, ...) keep that error, and so does a group of trackers only (it has no non-tracker P&L,
  as `Extern(@Group, S.NetPct)` refuses).
- RealTest's intraday bar size names after `~` now parse: `Extern(~4-Hour, x)`, `Extern(~30-Minute, x)` (any
  `~N-Hour` or `~N-Minute` with a PhotonTest clock); they used to stop both cores with "timeframe Extern requires a
  named timeframe". A size without a clock (`~2-Hour`) stops with the list of clocks. Data `BarSize`, Session and
  strategy clocks take the same names (`decision_timeframe="4-Hour"` used to be an error). An hourly book reading a
  4-hour Data item or `Extern(~4-Hour, x)` runs on the Rust core also without a 4-hour strategy.
- Rust core: `BarDateTime` (the bar's end as `YYYYMMDDHHMM`, also through `Extern(~Daily, ...)`, `Extern(~4-Hour,
  ...)` and on Session clocks) runs on Rust with Python's values; it fell back to Python. Still on Python: a data
  column named `BarDateTime` (the core read the column, Python its own value) and `Extern(~Daily, BarDateTime)` on
  intraday data whose days end before midnight without a declared session (Python stamps the day's last bar).
- Behaviour change: `Extern($SYM, x)` is now `NaN` on a row where SYM has no bar (a hole in its data, before it
  lists, after its data ends), whatever x is, in Data items and in strategy formulas, on every clock. The RealTest
  guide says a reference to a symbol on a date without its bar returns nan. Before, the Python engine gave x there
  when x had a value without the bar: `Extern($BTCUSDT, BarDateTime) = BarDateTime` was true on every row, also
  where BTCUSDT had no bar, and `Extern($SYM, NoNaN(C, 0))` was 0. Lags and windows in x count SYM's own bars, as
  before. Such Data items on the test's own clock now run on the Rust core with the same values; they fell back to
  Python. A native RealTest check follows.
- Rust core: a Data item whose lag or window reads values a symbol has before it lists (`NoNaN(C, 0)[5]`,
  `MA(NoNaN(C, 0), 20)`) runs on Rust on late-listed symbols, with Python's values; it fell back to Python. Still on
  Python: the same read in a recursive Data item, on a Data or Session clock other than the test's, over a
  cross-symbol rank or a Data value file with values before the listing, and in target mode.

- A cash flow taken back out of a statistics period (CashList, CashInOut) no longer leaves a float residual as
  profit: a deposit of 1000.01 on a flat book used to make `S.DDBars` 1 on every core while the report showed 0.
  A seed restored mid-run (Orders step inputs) books its corrected history against the previous row as the bar
  began, so a corrected fill loss counts in the statistics again (Python loop; Rust refuses S.* reads with a seed).
  (543 X1 review)
- `walk_forward_script(end=...)`: every run (candidates, stitched, baseline and the shared load) now hides the bars
  after `end` as a sealed holdout does, so `EndDate: Latest` and `NumBars` count from the last bar on or before `end`
  and the result equals a run on the file cut at `end` (bars after `end` used to move every window, and a long tail
  emptied the first). A tz-aware `end` keeps its whole calendar day. Hourly walk-forward works (session labels were
  read as 1970). An `Offsets:` script and a Parent `tf_data` source refuse `end` (Offsets used to run past it).
- Live and paper: a strategy that reads `Highest`, `Lowest`, `HHV` or `LLV` of a `Learn` output (`Highest(Pred, 3)`),
  or of a Library item that reads one, is no longer refused at the enable with "Unknown variable 'highest_PRED_3'".
  The Python core, which live trading steps on, read such a call as a prepared indicator that exists for price
  fields only; it now evaluates the call over the forecasts, as the Rust core of a backtest does, also inside a
  `RankN` or `PercentRankN` operand and beside a Data item with its own clock. Books without a `Learn` compile as
  before. Live admission now refuses reads the stale-forecast check cannot follow: `PercentRank` of a `Learn` (it
  skips missing forecasts, so it reads past any fixed number of bars), a lag inside a cross-symbol function
  (`#Avg(Pred[3])`, also through a Library item: it runs on symbols without the decision bar too), and a stats group
  limit that reads a `Learn` (a stale forecast blocks the strategies whose own formulas read it, not a group's
  members). With UseAvailableBars off it also refuses `MA`, `Highest`, `Lowest`, `HHV` and `LLV` of a `Learn` in a
  strategy formula or a Library item it reads (live takes them over the bars available, a backtest over full
  windows only). Still refused on the Python core, for any series:
  `Sum(x, n)` in a formula that reads the position (an ExitRule with `BarsHeld`); a Library item holding the call
  works there.
- Learn trade targets (meta-labeling from real trades): `TradeWon(Base)` (1 when a trade made a net profit) and
  `TradeRet(Base)` (its net P&L over its entry value) learn from the trades of a primary, a `Template` or `Strategy`
  of the script. Before the fits the run backtests the primary alone (the first pass) with the script's data,
  capital and costs, from the first loaded bar to the test end, on the core the run is on. Each trade's label sits
  on the bar where it was decided and is known at its last exit fill: every refit, its feature baseline and its
  search keep only the trades closed by the refit bar first, `TradeRet` is never clipped, and `weights = unique`
  spans each trade to its exit. Trades open at the test end, or closed only by its forced exit, have no label yet; an
  exit because the data ended follows the delisting rule. The report adds a `primary` line and the take or skip
  table with trade returns; the audit's cut test backtests the primary again on each cut and compares its known
  labels directly. Refused: primaries whose entries are not daily next-open market orders that cannot carry
  (`AllowMissingBar: True`, limit, stop or this-close entries, another clock, `entry_order_days` above 1, a volume
  cap with `volume_overflow = spill`), a Benchmark, an Ensemble block, a primary that scales in or reads any `Learn`,
  a primary that reads `?StartDate` or `?EndDate` (directly or through Data and Library items; a run binds them from
  its whole test window, so the first pass and the audit's cuts would read the full run's end), a first pass with
  futures roll costs applied (the roll cash is not in the trade record), a run that charges or credits interest on
  the primary's positions (`ShortLoanIntPct` and `ShortPrcdsIntPct` for a short primary, `MarginIntPct` or
  `RiskFreeRateSym` on a Margin account, `accrue_financing_interest` with the side's financing rate; the account
  books it, not the trade record; `CashIntPct` on idle cash stays allowed), `TradeRet` with a `budget`, and trade
  targets in live and paper trading (activation and `photontest learn fit --deployment`). `learn compare` keeps a
  left-out `Strategy` primary as the primary only. New example `examples/columns/learn_meta.rts`. Every other
  Learn item keeps its forecasts, trades, fit store keys and report. Guide: `docs/guides/COLUMNS_AND_LEARN.md`,
  sections 12, 13, 15, 17 and 21.
- Learn `weights = unique` (`pt.Learn(..., weights="unique")`): each training row's weight is also its average
  uniqueness, the mean over the bars its label spans of 1 over the number of the refit's training rows of that
  symbol spanning the bar, so a cluster of overlapping labels counts about as much as one label alone. Only the
  refit's own training rows count. The report adds `weights: unique (mean uniqueness ...)` (`weights` in the JSON)
  and the pinned line shows it. It works in live and paper trading. The audit's placebo spans each row over its
  shifted outcome (its fit store keys name the shift), and the count is done a block of symbols at a time, so a
  wide, sparse panel needs no dense bars by symbols matrices. The default, `weights = dates`, keeps every
  existing forecast, trade, fit store key and report. Guide: `docs/guides/COLUMNS_AND_LEARN.md`, sections 13 and 14.
- Learn: is the filter worth it? An item with `rows` or a `Barrier` target gets a take or skip table in its report
  (`filter` in the JSON): coverage counts first (setup signals, forecasts, completed labels, scored cells), then the
  hit rate and mean outcome of all scored cells, of those the model would take (forecast strictly above 0.5, 0 or
  50, so a tie skips) and of those it would skip, take minus all with a paired error, and five forecast buckets.
  Every error groups cells by date and allows for overlapping trades. A `Barrier` outcome is the bracket order's
  return before costs, with the engine's gap rule and, on a bar that touches both levels, the engine's same-bar
  rule, as the `Barrier` label now is too. An error needs cells on at least the horizon plus 3 dates, else it (and take minus all) shows n/a. New
  command `photontest learn compare SCRIPT [--strategies A,B]` runs each Strategy alone (a Template runs as its own
  baseline, with the script's Combined settings; a StatsGroup gets no row) on the same data, bindings and holdout
  and prints NetProfit, CAGR, MaxDD, Sharpe, MAR, Trades and the core. Rows on different cores (a Rust fallback)
  are an error, and the files a script saves never leave each run's temporary folder. New example
  `examples/columns/learn_filter.rts` (a setup alone, filtered and sized by a `Learn`). Other items keep their
  report, and `learn.csv` its columns. Guide: `docs/guides/COLUMNS_AND_LEARN.md`, section 15.
- Alone runs (each Strategy run by itself: `rts_variants.alone` in the Python API, MCP and PhotonDesk) keep a
  `StatsGroup` without `Using` as written. The engine puts no strategy in such a group, so its limits (such as
  `MaxPositions`) no longer apply to the alone run; before, the alone run listed the strategy in the group and
  applied them, unlike the full run. Scripts with such a group get different, now correct, alone rows.
- A sealed holdout on a CSV read by the generic reader (no Import recipe) with no declared date format: the reader
  picks day-first or month-first only from rows that lie before the holdout in both readings. Before, a sealed
  row with a day above 12 could turn a visible history whose dates fit both orders day-first, and change its dates,
  trades and forecasts (also for runs without `Learn`). Runs without a holdout read their bars as before.
- The test window of such a CSV (a `DataFile` with no Import recipe and no declared date format) comes from its
  dates read in the bar loader's one order: day-first or month-first for the whole file, with a sealed holdout from
  the visible rows alone. Before, the window reader read each row on its own, month first when it fit, so in a
  day-first file 09/06/2023 became 6 September: `StartDate: Earliest`, `EndDate: Latest`, `NumBars` and the
  `?StartDate` and `?EndDate` they bind could fall outside the file or count other days (also in runs without a
  holdout or `Learn`), and a sealed row such as 06/07/2023 (read as 7 June) moved the visible test end,
  its bars, trades and forecasts. Files with ISO dates or a declared `CSVDateFmt` read as before.
- Learn `Barrier` targets: `Barrier(up, down, bars, side = short)` labels a short sale (profit level below the next
  open, stop above it), and `up` and `down` may be formulas read on the signal bar, such as
  `Barrier(2 * ATR(14) / C, ATR(14) / C, 10)`. A level formula follows the feature rules and may call a Library
  function. A row whose level is missing or out of range has no label; the report counts it (`rows.bad_level`) and
  adds a note. The audit's cut test computes such an item's features and levels again on the cut data, and its
  cuts lie in the test window. An audit whose cut test cannot run fails (exit code 1). Backtests, `-check`, live
  activation and `photontest learn fit --deployment` refuse a Learn whose feature, `rows` or level reads
  `?StartDate` or `?EndDate` (their value moves with the data's end). With a sealed holdout, `EndDate: Latest`,
  `NumBars` and the `?StartDate` and `?EndDate` they set come from the last bar before the holdout, so the sealed
  bars change nothing before it (`-test` and `-optimize`); Import `RemoveLatest` drops the last day before the
  holdout. A cut test inside one refit's forecasts (a short test) cuts at its first forecast in the test window.
  `-check --mode optimize` refuses a test-date read that only another candidate's parameters keep. New example
  `examples/columns/learn_barrier_short.rts`. Learn
  items without these forms keep their forecasts, trades, fit store keys and report. Guide:
  `docs/guides/COLUMNS_AND_LEARN.md`, section 12.
- Live and paper trading run `Column(...)` and `Learn(...)` items on the daily base clock (ridge, logistic and
  trees). Guide: `docs/guides/COLUMNS_AND_LEARN.md`, section 21.
  - Learn never trains inside an order run. `photontest learn fit --deployment ID` trains the approved version on
    the deployment's committed bars and publishes the newest refit, the one before it and the history forecasts.
    The daemon runs it in the background after a run when a refit is due, with outside limits (30 minutes, 8 GB,
    `nice 10`) and one fit per machine at a time.
  - Each step forecasts its new bars with the published model. The forecasts and the model behind each bar are
    written to the cycle log, so replay, restart and a check after the fits are deleted read the same numbers.
    Books without `Column` or `Learn` write nothing new.
  - The first enable without a published fit is refused and starts the fit; enable again once it is done.
    A fit made on other bars than the opening uses (any revised input column, a corrected delisting date, or a
    dropped row) is refused too. One deployment version has at most one fit waiting or running.
  - A refit with no training rows is published as an empty model: its bars get no forecast, as in a backtest.
  - A strategy that reads an earlier bar's forecast (`Pred[1]`) stays blocked while any forecast it can read came
    from a stale fit. A deploy that removes a `Learn` item a holding strategy reads is refused.
  - An installed `Column` package runs from its own files: the approval pins the file of each module the column
    imports (source or compiled) and an enable refuses one that changed, such as a new compiled build of a helper.
    A new approved build of a module the daemon already imported, or one whose build is unknown, is refused until
    the service restarts.
  - New fault codes: `learn_refit_failed` (warning) and `learn_fit_stale` (that strategy opens no new positions;
    exits and stops go on).
  - `tools/live_learn_parity.py` compares a deployment's logged forecasts with a backtest over the same bars.
  - The engine takes the logged forecasts as given values (`learn_values`) and fits nothing; only then does
    Orders mode accept `Learn`.
- Script columns (backtests only): a `Column("module:function", ...)` Data item, `pt.Column(...)` and
  `@pt.column` let trusted Python or Rust code make a named column before the bar loop, on both cores.
  Trust comes from a `photontest.columns` entry point or `PHOTONTEST_TRUSTED_COLUMN_MODULES`. Each column
  passes look-ahead checks before use, and `causal_check = "off"` skips them with a note. Live and paper
  activation refuse scripts with columns. Guide: `docs/guides/COLUMNS_AND_LEARN.md`.
  - Look-ahead checks cut history at three dates (one is the second-to-last bar) and also remove some later bars.
  - The short-history check matches to about six significant digits; the others to about nine.
  - A remembered pass follows the column's own file and its parameters, defaults included.
  - The function sees only symbols with a bar by the test end; the column is missing before a symbol's first bar.
  - In `-orders`, a column is missing on the made-up order bar.
  - On the Rust core, a column's own error shows as is, with no fallback rerun, when every provider is a column.
  - `-test`, `--json`, `-optimize`, `-orders` and MCP `run_rts_script` show the `causal_check = "off"` note.
  - An empty `feature_providers` override (`None` or `""`) keeps a script's columns.
- Learn forecasts (backtests only): a `Learn(target = ..., features = [...])` Data item and `pt.Learn(...)` train a
  model walk-forward before the bar loop and make a column of its forecasts, on both cores. Strategies, Data items
  and formulas read it by name. Guide: `docs/guides/COLUMNS_AND_LEARN.md`, sections 11 to 18.
  - Targets: `FwdRet(n)` (next open to the open `n` bars later), `FwdRet(n, Close)`, `FwdVol(n)`,
    `#PercentRank FwdRet(n)` and yes/no comparisons of `FwdRet`. These forward names are allowed only as a `Learn`
    target; anywhere else they are an error.
  - Each refit trains only on rows whose outcome is known at its close and forecasts from the next bar. Fits and the
    report stop at the test end date; bars before the test start are training history.
  - Learn forecasts and script columns are known at the bar's close only, like `C`: a same-bar-open entry or an
    open or intrabar fill formula that reads one on its own bar is refused as look-ahead.
  - Models: `trees` (the default, LightGBM from the new `photontest[ml]` extra), `ridge` and `logistic` (built in).
    A missing LightGBM is a run error with the fix; `-check` warns. No model is swapped in silently.
  - Settings: `model`, `retrain`, `window`, `pool` and `seed`, with documented defaults. The report prints one
    pinned `Learn(...)` line with every setting filled in.
  - Report: rank correlation per date by year with an overlap-aware standard error, calibration for yes/no
    targets, QLIKE and error for volatility, and baselines picked on training dates, each next to the model's
    score on the same rows. `--json` (`learn`) and MCP `run_rts_script` show it; `learn.csv` and the PhotonDesk
    "Learn skill" table show the skill by period. `photontest learn export` writes the dated forecasts.
  - `-check`, `expand` and agent validation never train. `photontest doctor` shows the learners.
  - Refused for now, with the item named: live and paper activation, `-scan`, `-orders`, `Offsets:`, other clocks,
    and features that read ahead, read another `Learn`, `Extern`, position values or items on another clock.
  - `tools/perf_learn_bench.py` measures time and peak memory of a large panel on both cores, and fails when the
    forecasts or the trades differ between them.
  - Fits are stored on disk in safe formats (JSON numbers, LightGBM text; no pickle) and reused when nothing they
    used changed, so a second run trains nothing. `PHOTONTEST_LEARN_STORE` moves the store or turns it `off`, and
    `PHOTONTEST_LEARN_STORE_MAX_GB` (default 2) caps its size. `photontest learn clean` deletes it.
  - `photontest learn audit SCRIPT` runs a placebo (outcomes a year later) and the cut test on each `Learn`, and
    exits with code 1 when a cut test fails or cannot run. `#OnePerSym` is refused in `Learn` features. A fit store that
    cannot be opened, read or written gives one warning and the run goes on with fresh fits.
- Learn: more targets, learners and manual knobs. Live and paper run `Barrier`, `rows`, `recency` and `monotone`
  with ridge, logistic and trees; activation refuses a spec with another model, by name.
  Guide: `docs/guides/COLUMNS_AND_LEARN.md`, sections 12 to 14; example `examples/columns/learn_barrier.rts`.
  - `Barrier(up, down, bars)`: a yes/no target, 1 when a High reaches the profit level before a Low reaches the
    stop within `bars` bars, as a bracket order on the next open trades it. The entry is `O[t+1]` rounded to the
    tick as the backtest books it (the symbol's `TickSize` from a `SymInfoFile`, else 0.01, 0.0001 below a price
    of 1).
    The levels are the entry times `1 + up` and `1 - down`, each rounded to the tick (on the entry bar itself, the
    unrounded open times the factor). A bar that touches both is decided by the engine's default same-bar rule (an
    open beyond a level, else the bar's shape; a flat bar is the stop). The outcome in the take or skip table is
    the exit at the level reached, or at the open when the bar opened beyond it, else the close of bar `t+bars`
    (or of a delisting's last bar), each rounded to the tick, against the rounded entry. The label is known only at
    the close of bar `t+bars`. Like `FwdRet`, it is allowed only as a `Learn` target.
  - `rows = <condition>` trains and forecasts only where the condition holds; the report scores only those rows
    and names the condition.
  - `recency = <half-life in bars>` weights recent rows more; `monotone = [1, 0, -1]` keeps a forecast moving one
    way with a feature (`trees`, `xgboost`, `catboost`).
  - New models: `lasso`, `elastic_net`, `random_forest`, `extra_trees` and any `sk("module:Class", ...)`
    (scikit-learn, now in `photontest[ml]`; a module outside `sklearn.` needs the trust of a column module), and
    `xgboost` and `catboost` in the new `photontest[ml_more]` extra. Each uses one thread and the seed.
  - The fit store also keeps `xgboost` fits (its JSON model). Other new models are not stored and the report says
    so. Scripts without the new keywords give the same forecasts, report and pinned lines as before.
  - A `Barrier` level counts when a price touches it exactly, at the precision of the stored prices, and a level reached
    before a dated delisting decides the label without waiting for the delisting day. A refit window where no row
    passes `rows` leaves its forecasts missing for every model. `recency` weights stay finite for any half-life.
    CatBoost forecasts a weighted constant on one row, flat labels or features that cannot split, and prepares
    data and predicts on one thread. An `sk(...)` model
    sees the target as it is. High and Low are read only for a `Barrier` target.
- Learn auto search: `budget = normal | thorough` (`Learn(..., budget = ...)`, `pt.Learn(...,
  budget=...)`) makes each refit pick its model and settings from a fixed ladder and short grids, scored on the
  last 20% of its own training window after a gap as long as the horizon, on the observed outcomes. The previous
  pick stays unless the best beats it by more than one standard error; otherwise the simplest candidate within one
  standard error of the best wins. With `model` it searches that model's grid (every built-in model has one).
  `fast`, the default, searches nothing and changes nothing.
  The report adds the picks per refit and how often the pick changed; the held-out scores are stored, so a warm
  rerun makes the same picks without training. Guide section 20; example `examples/columns/learn_auto.rts`.
  Live and paper accept a budget only when every model it may pick is ridge, logistic or trees (`normal`, or any
  budget with one of them as the model); each live refit searches again as the backtest's refit does.
- `DataValueFile` also reads `.parquet` files in the same long layout as CSV (needs `photontest[parquet]`). A date
  or text DelistDate, Delist_Date, Currency or PointValue column there is read only as delisting evidence.
- Fix: one strategy passed on its own (not in a list) together with any feature provider crashed the Rust core
  with a TypeError before any fallback. It now runs on Rust, as a one-item list does.
- Target mode on the Rust core: a book is no longer refused for a symbol whose data starts later or ends earlier
  than the panel (a single stock, a young ETF) when no target strategy may trade that symbol, nor when a target
  formula reads `BarNum` or `Extern`. Such books ran on the Python core before. A calendar or data column, a
  cross-sectional value (`#rank` and friends) and another clock still refuse on a symbol's partial range.

## 0.10.2

First public snapshot of PhotonTest. Earlier history is not included.
