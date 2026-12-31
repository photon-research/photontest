# Changelog

## 0.14.0

Released 2026-12-31.

What is new on the engine runs in tests and order sheets, and most of it in live and paper trading too. What live refuses, and why, stands with the
other news of live and paper trading at the end of this version; the notes of a test name it in one line.

### Check your old results: new stocks with `KAMA`, `ChaikinOsc`, `MFI`, `SuperTrend` and others

- **A stock whose data begin after the first day of the test, or that was halted, was calculated wrong with some indicators,** in scripts and in Python,
  on both engines. It gets the values now that it has when tested alone. A list with stocks that join and leave can show other trades.
  - **`KAMA` and `ChaikinOsc`: such a stock was never bought.** The indicator had no value from the listing or the halt on.
  - **`MFI` and `SuperTrend`** gave values, and trades, before their window was full. `StochRSI`, `OBV`, `SAR`, `AEMA`, `KCTop`, `KCBot` and `NATR`
    had other first values.
  - After a day without a bar `HMA`, `CMO`, `WILLR`, `UO`, `PPO`, `CMF`, `EOM`, `ChaikinVol`, `ZLEMA`, `PVT` and those above count the days the stock traded.
- **A young stock has `KAMA`, `TSI`, `PPO` and `VO` as soon as its own bars give them.** Until a stock had 30 bars (`KAMA`) or some bars more than the window (the others),
  a live book saw no value where the test had one.

### Check your old results: `MaxSameSym` over `DynamicSizing` strategies

- **A group's `MaxSameSym` did nothing for `DynamicSizing` (target) strategies**, without a word: two of them could hold the same stock under
  `MaxSameSym: 1`. The limit holds now, on both engines.
- **You are affected if** a `StatsGroup` or `Combined` with two or more such strategies sets `MaxSameSym`. A live or paper
  book with `core: python` keeps the limit too: strategies that both hold the stock keep it, a further one is turned away.

### More scripts run on the fast engine

- **About 35 more indicators run on the fast engine in tests and order sheets**, among them `SuperTrend`, `KCTop`, `SAR`, `CRSI`, `StochRSI`, `TSI`, `Rank(x, n)`,
  `#DenseRank`, `#ZScore`, and `Slope`, `LinReg` and `Correl` of a formula such as `Slope(Log(C), 20)`. Scripts that combine them with `IdleCash`,
  `Currency` or `ShrinkToFit` run now; they stopped before. All of the test must use one bar size. The list is in
  docs/LIMITATIONS.md. With `UseAvailableBars: False`, `RMA(C, 20)` in a rule now waits for all its bars, as it does in a Data item.
- **Ranks inside a sector**, `#BySect #Rank ROC(C, 20)`, also `#ByIndu` and `#ByGroup`, run on the fast engine in tests and order sheets.
- **Lists of symbols:** `InList(1)`, `InList("Nasdaq")` and `ListNum`, and a `Session` with other hours for one list.
- **`EntrySkip` that reads past trades:** `EntrySkip: T.Profit < 0`. A trade that closes at the same open counts. `TradeStat...` has no value
  before the first trade and then skips the entry: write `NoNan(TradeStatSum(T.Profit, 3), 0) < 0`.
- **`EMAPrecision`** in Settings, and **`Sine`, `Cosine`, `Tangent`** of a price and **`TanH`**.
- **A no-trade band** in a script with one `DynamicSizing` strategy: `Quantity: IF(Abs(20 - 100 * Shares * C / S.Equity) > 2, 20, NaN)`.
  On a day a held stock has no bar it still counts in `S.Equity`, at its last close; the Python engine left it out, so a few old results move.
  With `StartPercent` below 100 it runs on the Python engine.
- **A `DynamicSizing` strategy that trades at the close beside a strategy with stops or limits.** Results of such a book change: stops and limits
  of the day now come first, then the close, so the money of a stopped position is there at the close. Before, it was missing until the next day.
- **`CashInOut`, `CashList` and `FeesList`** in a script with a `DynamicSizing` strategy.
- **The costs of `event_realism`** (half the spread, the size of the order against the day's volume, the fee to borrow), so its default settings
  run on the fast engine, with the same trades and prices.
- **Costs of `DynamicSizing` (target) strategies**: `OpenSlip`, `CloseSlip`, `LimitSlip` and `StopSlip`, and the options `fee_bps` and `impact_model`, run
  on the Rust core. The saved RealTest run gives the same prices.

### Limits for sectors and groups on the fast engine

- **`MaxSameCat` in a `StatsGroup` or in `Combined`** (at most N positions per sector for the whole group) runs on the Rust core. A group
  with a target strategy still runs on the slower Python engine.
- **`MaxNewExp`** (a limit on what one bar's new orders may add, in percent) runs on the Rust core, for a strategy, a `StatsGroup` and `Combined`.
- **`MaxNetInv` and `MinNetInv`** (limits on long less short in dollars) run on the Rust core, in the same places. A buy meets only `MaxNetInv`, a
  short only `MinNetInv`; `Reduce` never cuts a short to `MinNetInv`.
- **`MaxCatExp` and `MaxCatInv`** (limits on the money in one `Category`, such as a sector, in percent or dollars) run on the Rust core, in the same
  places. Longs and shorts add up, waiting orders count, and category 0 is a category like the others. `Reduce` cuts an order to the room
  left.
- **`MaxSameSym` of a `StatsGroup` or `Combined` with `DynamicSizing` strategies** runs on the Rust core. It turns away only a strategy that does not
  hold the stock yet, never a sale or a change of size.
- With `Reduce` and `QtyPrice: FillPrice` or `QtyFinal` the size is set again at the fill and can pass these limits, as it can pass the older ones
  (KNOWN_BUGS Reduce-Final-Size-1).

### Weekly, monthly and daily strategies on the fast engine

- **Weekly and monthly strategies run on the Rust core when a stock's data end early or a stock misses a day**, as they do in a list with stocks that left the
  market. Groups, `MaxEntries`, part exits and trades at the close included, with the same trades and much faster. Only a strategy that trades at the
  close beside a stock that misses a day in the middle still needs the Python engine, and the message says so.
  A daily strategy beside them with a setup that needs no price, such as `BarNum % 3 == 0`, no longer buys a stock on the strength of a day the stock missed.
- **`MACD`, `Cross`, `CountTrue`, `Median`, `Slope`, `Correl`, `HighestBars`, `WMA`, `DCTop`, `HVol(20)`, `Peak` and about 25 more run on the Rust core on a
  slower clock**: in a `Weekly` or `Monthly` strategy, in a `Daily` one on hourly bars, in `Extern(~Weekly, ...)` and in a Data item with its own `BarSize`.
  The trades are those of the Python engine.
- **`BarSize: Weekly` or `Monthly` works in a script on hourly or minute bars.** It stopped before. A week or month ends with its last bar, and the
  strategy trades at the next open or at that close.
- **`S.Equity` in the size of a `Weekly` or `Monthly` strategy** runs on the Rust core, `Combined(S.Equity)` too.
- **An ordinary `Weekly` or `Monthly` strategy beside `DynamicSizing` strategies** runs on the Rust core; each trades as it does alone.
- **`MaxNewPos` that reads `S.DDPct` in a strategy with its own `BarSize`**, for example a daily strategy on hourly bars that buys nothing in a drawdown,
  runs on the Rust core. It reads the account at the last closed bar of the test.

### Scripts that stopped before

- **`ExitStop: Highest(H, BarsHeld) * 0.97` runs** on both engines, for entries at the open and with a limit or stop order; before, it stopped the test.
  It starts at the price paid, like `HighSinceEntry * 0.97`. Also with `HHV`, `Lowest(L, BarsHeld)`, `LLV` and the closes.
- **`Cross(...)` beside another condition** (`C > 5 and Cross(C, MA(C, 50))`) runs. It stopped with a message about missing values.
- **The free Classic ETF Portfolio reads Yahoo's prices by itself** (`DataSource: Yahoo`), so your copy runs without a price file. On the same prices its
  results are the same. An older copy in `~/PhotonTest/scripts` goes on with its price file.
- `SMA(x, n)` is `MA(x, n)` in a script. `-check` names `OBV` without a length and `DayOfYear`, which stopped only the run before.

### From Python

- **`run_rts(..., slim_result=True)` for optimisation and batch runs** gives each strategy's profit at every bar and its trades as arrays,
  with the numbers of the full result, and builds nothing else. One symbol on 5-minute bars runs about six times faster and in a quarter
  of the memory.
- **Stop-limit entries in a Python strategy** (`entry_stop` with `entry_limit`) run on the Rust core with the default selector too.
- **`qty_type="fraction"`** (a part of the cash) runs on the Rust core with the default selector. Each order takes its part of the cash that the bar's
  earlier fills left: half of 100,000, then half of 50,000. Beside the limits of a `StatsGroup` it needs `selector_mode: realtest`.
- **`price_on_market="close"` in a strategy with `entry_limit` or `entry_stop`** runs on the Rust core with the default selector.
- **A default that you write out no longer sends the run to the Python engine**: `fill_latency_bars: 0`, `pyramid_trailing_stop_pct: 0.0`,
  `alloc_base_mode: portfolio_equity`, `alloc_minus_orders: False`, `exposure_groups: []`, `include_orders: False`, `symbol_skip_mode: warn`,
  `include_lists: {}`, `strat_data: {}`, `exit_stop_time: intraday` and `exit_limit_time: intraday`.
  `timeframe: daily` is read as `1d`, and the labels `missing_data_policy` and `split_policy`, which change nothing on either engine, no longer count.
- **Next-bar orders run on the Rust core by default**: `emit_next_bar_orders` and `build_next_session_orders` without `core`, with a `seed` too, and
  with `core: rust`. When the core cannot run them, the Python engine does, and a line says why. Before, they always used the Python engine.
  Live and paper trading name their core themselves and do not change.
- **A Python strategy says where it runs, and refuses what its engine would drop.** `pt.run_backtest_protocol` puts `core_path: "python"` on the result and
  stops at `currency`, `idle_cash`, `shrink_to_fit`, `core: "rust_only"` and a StatsGroup limit that needs `selector_mode: realtest`; before, it ignored
  them without a word. `pt.run_backtest` with a `PythonStrategy` made no trades; it stops now and names `run_backtest_protocol`.
- **A script with `StratData` says that it runs on the Python engine.** Before, the run said nothing and the summary blamed an unknown name.

### Live and paper trading

This part is about PhotonLive Pro, the separate paid product. Tests are not concerned.

- **A book straight on Alpaca sells what it holds.** It bought, and then never sold: every holding was taken for something PhotonTest does not trade, with the
  warning `unsupported_instrument_held` and, a day later, `exit_unfilled`. On bars inside the day a waiting entry order was cancelled and sent
  again at each run. **You are affected if** a book uses the broker type `alpaca`. The next run after the upgrade sends the sales that are due. Books over
  PhotonOMS always sold.
- **Live and paper trading take most of the engine's news of this version.** For each part a live book was opened, stepped every day, restarted and
  deployed again while it held a position, on a shorter history than the test: its orders were those of one long test. It takes
  - the indicators that Python computes once, such as `SuperTrend`, `SAR`, `RMA`, `CRSI`, `#DenseRank` and `#BySect #Rank`, in rules, sizes, scores, stops and targets,
    without `ADL`, `PVT` and `ATHC`;
  - `Cross`, `Median`, `Slope`, `MACD` and the like in a `Weekly` or `Monthly` strategy, in a `Daily` one on hourly bars and in a Data item with its own `BarSize`;
  - `BarSize: Weekly` or `Monthly` on bars inside the day, sized by `S.Equity` or beside target strategies on daily bars too, and a Session with other hours for one list;
  - the no-trade band of one `DynamicSizing` strategy, `MaxSameSym` over such strategies, and one that trades at the close beside stops;
  - `InList`, `ListNum`, and `MaxSameCat`, `MaxNewExp`, `MaxNetInv`, `MinNetInv`, `MaxCatExp` and `MaxCatInv` of a group;
  - `EMAPrecision`, `Sine`, `Cosine`, `Tangent`, `TanH`, written-out defaults, stop-limit entries with the default selector, and `fee_bps` and `impact_model` of target
    strategies, which count in the test alone: live pays what the broker charges.
- **It refuses the rest by name at the first start, and docs/live/LIMITATIONS.md says why**: the three indicators above, `EntrySkip` with past trades, `S.DDPct` in `MaxNewPos`,
  a part of the cash as size with the default selector,
  `timeframe: daily` in place of `1d`, and what exists in a test only: `event_realism`, `OpenSlip` of a target, deposits by date. A `.rts` script has
  a shorter list of its own; `photontest -check SCRIPT --live` names each line.
- **A `Monthly` book, and a `Weekly` one with a group's limit, part exits or trades at the close, goes on when one of its stocks ends or misses a day.** Every
  run failed from that day on, and its sales did not go out. The others trade; a stock without a bar on the day of the decision is sold a day later.
- **Three kinds of running books stop at the upgrade with "unexplained differences"** and change nothing until you explain them: a target for a part of the
  position behind a limit or stop entry, a daily strategy on bars inside the day whose stop or target reads a price or a Library item, and one with
  `KAMA`, `MFI` or another indicator of the first part above on a stock that listed late or was halted. See
  KNOWN_BUGS.md, Live-Upgrade-0-14-1.
- **A target that sells a part of the position counts from the price paid**, and so does the stop beside it, as in a test. A buy limit at 98 that was
  filled at 94 with `ExitLimit: FillPrice * 1.05` and `ExitLimitQty: 0.5` rested its target at 102.9; it rests at 98.7 now.
- **Shorts straight on Alpaca go in whole shares.** Alpaca refuses parts of a share there, so a book that sizes in per cent of the account ran its longs
  only. An order below one share is left out and said. Longs and what closes a position keep their parts. A short is cut
  the same way when another strategy of the book holds the stock. PhotonOMS trades whole shares anyway.
- **Paper results change from this start on, with PhotonLive's own PhotonOMS on a paper account: orders for the opening and closing auction fill now.**
  Alpaca's paper account fills only 10 to 20 % of them, so a paper run told another story than the test. They go as market orders at the auction there
  (`emulate_auctions`); `emulate_auctions: false` in the account block keeps the old way. Real accounts send real auction orders, as before.
- **A book straight on Alpaca keeps its account record while it holds a stock or an order.** Since the first buy the record stopped, the account page stood
  still until the next run, and the log filled with `report_failed: broker observation`.
- **`photontest-live validate` before the first `enable` no longer breaks a Python book at the next restart of the daemon.** The enable ran the copy of the
  book that the check had made in a temporary folder. After a restart the book skipped every run with `engine_activation_failed` and kept what it held.
  Scripts (`.rts`) without a Python part were not concerned.
- **PhotonLive with its own PhotonOMS on Alpaca confirms splits with the account's key.** Without that a real account with stocks rang a critical alarm on every
  trading day. For IBKR name `split_sources` yourself.
- **A book that trades on Alpaca directly saves its account while it holds a stock or has an open order.** Each read failed there
  (`UUID is not JSON serializable` in the log), so the account page kept the state of the last run. Orders were not concerned, nor books with PhotonOMS.
- **`confirm_before_send` on bars inside the day: a list that you lower or reject counts for the resting entry too.** The order approved a bar earlier went on
  working in its old size. Now it is cancelled at each run, and it goes again only with your yes.
- **Settings that live would trade differently from the test are refused by name** at the first start, at a deploy of a changed portfolio and in `validate`.
  A book that runs already goes on, at a restart and at an upgrade too.
  - **`engine_options` inside a portfolio file (JSON or YAML).** Live never used them: a file with three stocks at 30 % each and
    `max_gross_exposure: 0.35` bought all three. Copy them to `portfolio_options`.
  - **`max_volume_participation` beside an entry limit or stop.** The test bought 10 shares, and live sent the order for all 100.
  - **`entry_time: next_open` with an entry limit or stop.** The test did nothing after the open, and live bought hours later when the price came. It was
    refused only with both prices.
  - **`same_bar_entry_exit: false` with a market entry that has a stop or target.** Live placed them a bar later than the test: a stock bought at 100 with a
    stop at 95 that fell to 90 on that day was sold at the close or the next open.
  - **A registered Python strategy in a portfolio file (`strategy_type: python`).** Live traded the formulas left in the file, or `C > MA(C, 20)`.
  - **A schedule slower than the bars a strategy decides on**, such as `crypto_daily` with hourly bars. A test with 58 fills became 14 orders.
  - **`risk.symbols` that is no list of names**: `symbols: GE` traded the stocks G and E, and YAML reads `ON` without quotes as true. In a configuration
    file the daemon starts and warns, and that book keeps the configuration it has.
  - **`EndOfMonth` and similar words on daily stock bars without a calendar.** Every run was skipped, for the other strategies of the book too. Scripts were
    refused already.

## 0.13.1

Released 2026-12-29.

### Check your old results: stops and targets with `FillPrice` on the day of the buy

- **On the day of the buy a stop or target counts from the price paid**, on both engines and for market, limit and stop entries. Before, `FillPrice`
  was the last close there for a market entry, and the order's price for a limit or stop order that the open jumped past. With `ExitStop:
  FillPrice * 0.98` a stock that opened 3 percent lower was bought and sold at the same price at once. The price paid includes slippage, as it
  did from the second day on.
- **You are affected if** a strategy that buys at the open or with a limit or stop order names `FillPrice` in `ExitStop` or `ExitLimit`
  (a Python strategy: `fill_price`, also in a class). With stops of 7 percent and more little moves; with stops of 1 to 3 percent on
  single stocks 4 to 40 percent of the trades can end differently, for better or worse. Entries at the close were right; daily rules on
  hourly bars only left out the slippage of the entry. Test yours again.
- RealTest counts from the order's price on that day. PhotonTest differs on purpose. The order sheet says that a stop or target under a buy is an
  estimate until the buy fills.
- Live: the broker's stop and target already counted from the real fill, except for a limit or stop entry with a part target, where both count from
  the order's price; the test counts from the price paid now. Two gaps stay: that one (KNOWN_BUGS.md,
  Live-Part-Target-Price-1), and the engine inside live, which counts a market entry from the open of its bar (Live-Model-Decides-1). A running
  book whose log holds such a day stops at the upgrade with "unexplained differences".

### Check your old results: bands on funds that fell a million times, and averages of `ROC(V, 1)`

- **`StdDev`, the Bollinger words and `Variance` were wrong in the newest years of funds that fell by about 200,000 times or more**: UVXY, SOXS, TECS, FAZ,
  JDST, TOPS, SHIP, LUNC-USD, slightly SQQQ, BOIL and TZA, with a file that starts before about 2016 (LUNC-USD: before 2022). Remains of the first
  prices, in the billions, stayed in the running sums. The sums now begin anew after each window, on both engines, at the same speed. Right after an
  extreme jump inside the window itself a value can still be a little off. Other symbols move by less than a hundred-thousandth of the price.
- **One day without volume emptied `MA(ROC(V, 1), 20)` for good**, also `Sum`, `EMA` and `StdDev` of it. `ROC` from a value of 0 is missing now, not infinite, so the
  average comes back when that day has left the window. A plain `ROC(V, 1) > 50` was true on the day after a day without volume and is false now.
- **You are affected if** a script uses a band or a deviation of prices on one of these symbols, or `ROC` of the volume. Test it again.

### Check your old results: weekly and monthly strategies

- **A weekly or monthly strategy that trades at the close left a freed place empty for a week or a month** on the Rust core. With `BarSize: Weekly` or
  `Monthly`, `EntryTime: ThisClose`, `ExitTime: ThisClose` and all places taken, the next stock is now bought at the close that sells the old one, as the
  Python engine and daily strategies did. Such tests show more trades and are more fully invested.
- **A monthly stock strategy beside coins missed the months that begin on a weekend or holiday**, about a third of them. It buys at the stock's first
  open of the month now, as it does without the coins and as `BarSize: Weekly` did.
- **You are affected if** a script trades weekly or monthly at the close with a limit on its places, or buys stocks by the month in a list with coins.

### Check your old results: target strategies written in Python

- **`open_slip_bps` cost nothing in a target strategy** (`position_mode="target"`) and in `backtest_weights`. It is charged on every target fill now, at the open and
  at the close, as `slippage_bps` was. `close_slip_bps` counts only for positions closed because the data end, so `backtest_weights` no longer takes it.
- **A stop, target, entry or exit rule on a target strategy was thrown away without a word.** It is refused by name now: the target formula alone
  decides the position. Scripts and portfolio files were refused already.
- **A target strategy without `quantity_expr` put 95 percent into every symbol** on the Rust core. It is refused now, as on the Python engine.
  A fixed weight written as `quantity=0.3` worked on the Rust core only; write it `quantity_expr="0.3"`.
- **You are affected if** you write target strategies in Python and used one of these.

### Check your old results: the overfit check of a search

- **Settings that never trade no longer count in the overfit check** (PBO, the chance that a search's winner was luck). Each of them was
  "beaten" by the winner, so a search on pure noise with as many idle settings as active ones read 0 % instead of about 50 %.
- **You are affected if** a search had settings without a single trade, for example a strict corner of the grid. Run the check again: its
  verdict can go from "robust" or "suspect" to "overfit". Searches in which every setting trades read as before.

### Check your old results: the agent's report of an hourly run

- **The page that `generate_html_report` makes from a stored run on hourly or minute bars shows the run's own numbers.** It counted every
  bar as a day: a Sharpe of 2.8 read as 1.0, and the yearly return of a Python strategy could be many times too low.
- **You are affected if** an agent made you a page of a run on bars shorter than a day. Make the page again; the stored run, its own numbers,
  `photontest -test` and PhotonDesk were right.

### Check your old results: scans of lists with young stocks

- **A scan with a named average used it before it had its bars.** With `X: MA(C, 200)` and `Filter: C > X` a stock of 60 bars could be on the
  list; with `Filter: C > MA(C, 200)` it never was. Both leave it out now. `Highest`, `Lowest` and `StdDev` were concerned too; `RSI`, `ATR`,
  `EMA`, `Sum` and `ROC` were right.
- **You are affected if** you scan symbols with fewer bars than the average is long. A price file shorter than the window gives an empty list
  now, as in a test; `UseAvailableBars: True` brings the old rows back.

### Shared pages

- **A shared script could carry a family name:** of `C:\Users\Ann Lee\bars.csv` only `Ann` was cut. On Windows and Mac paths the whole name goes
  now. If you shared such a script, delete the page and share it again.

### Binance files (`binancevision:`)

- **A test on perpetuals says for which coins and dates no funding is stored**, for example "BTCUSDT after 2026-01-15". It was charged as 0
  without a word, which is what a price update without funding leaves behind. The numbers do not change; sync funding too and test again.
- **Perpetual files since 2022 and spot files since 2025 can be read.** Every download of those years stopped with an error.

### Scripts and the notes of a run

- **The slower engine is quick again with an average, RSI or ATR of a plain price in an exit rule** beside `BarsHeld`; since 0.12.0 its time grew with
  the square of the history (1,000 days of four stocks: 42 seconds, now 1.5). The trades are the same. A formula inside, such as
  `MA((H + L) / 2, 5)`, is still read day by day.
- **A pause after a sale that lets nothing in is said:** `EntrySkip: BarsSinceExit < 5` never buys, because `BarsSinceExit` has no value before
  a stock's first exit. `-check` and the run say what to write: `NoNan(BarsSinceExit, 99)`. The same for `SetupSkip` and `EntrySetup`.
- An `EntrySkip` that the slower engine cannot read, such as an average of `S.Equity`, skipped every entry without a word. The run's notes say so.
- **A script that holds stocks for more than twice the account says so**, with the day and how many times: without a `Quantity` each position
  takes the whole account, so eight stocks hold it eight times, and without `MarginIntPct` the borrowed money is free. `AccountType: Cash`
  stops borrowing. No result changes.
- **The order sheet of an `AccountType: Cash` script says when its limit and stop buys cost more than the money left** (`CASH:`), and to cancel
  the rest when the money is used. The orders and the broker file are the same.
- The first start of a script on paper says on how many mornings its test sells and buys the same stock at one open. On your own Alpaca account
  that buy is lost.
- A Python run that bought and still holds was told "no orders were accepted or filled". It says now that no trade was closed.

### PhotonDesk

- **Live, "By strategy": futures count with the value of a point.** Two MES with 10 points each showed 20,060 instead of 100. The profit of the
  whole book was right, and no order used the wrong number.
- **A `.py` file opened as a portfolio says in its notes that only its rules are sure to be read.** Its costs, options, capital, dates and data
  have to be set; before, a strategy could win only because its costs were gone.
- **"Delete script" says that the runs and notes of the script are deleted for good**, and that its file stays.
- **By symbol, the bars and the table, writes the account's currency** instead of "$" when the script sets `Currency`.
- After "Run each part alone", a sweep or an optimization a script opens on its own last run again, not on one of theirs.

### Charts

- `create_equity_chart` showed the worst fall 100 times too large (1004 % for 10.04 %) and called the yearly return "Total Return".
- The charts of the monthly returns (with pandas 3) and of the spread of returns stopped with an error. They are drawn again.

## 0.13.0

Released 2026-12-29.

### Check your old results: `UnrealizedPnL` in a rule of a futures strategy

- **`UnrealizedPnL` in a rule left out the point value of the contract**, on both engines. With one contract of 50 dollars a point, 9 points up,
  it read 9 and not 450, so `ExitRule: UnrealizedPnL > 100` never sold, without a word. It is the open profit in money now.
- **You are affected if** a strategy names `UnrealizedPnL` (`unrealized_pnl` in Python) and holds futures or other symbols with a point value
  other than 1. If you wrote the number in points to get around it, multiply it by the point value. `UnrealizedPct`, `S.M2M` and stocks were right.

### Interest on idle cash

- **`IdleCash: TBill` in Settings pays interest on the cash no position uses**, at the 13-week US Treasury bill rate of the day before (free
  from Yahoo). `IdleCash: TBill - 0.5` pays half a percent a year less, and `IdleCash: 4` a fixed 4 percent. The interest is in the account's
  curve and has its own line in the report, with the Sharpe of the returns above that rate.
- No strategy needs `Compounded: True` for it, and one with `Compounded: False` buys the same sizes as without the word. It counts in tests
  only: live, the broker pays its own interest.

### Longer history for young funds

- **`LongHistory: True` in an Import with `DataSource: Yahoo`** puts simulated daily bars before a fund's first real one, so a rule on TQQQ, UPRO
  or TMF can be seen in the falls of 2000 and 2008. 2x, 3x and inverse funds come from the fund they multiply, with interest and fee; SPY,
  QQQ, TLT, AGG, GLD, EFA, VNQ, IBIT and others from their index or an older mutual fund. Off unless written.
- It is always marked: the run's notes name each fund, its source, its last simulated day and how far the same sum is from the real fund. The
  report and PhotonDesk shade the simulated days, the key numbers stand beside those on real prices alone, and `trades.csv` says which
  trades were entered on simulated bars.
- Order sheets and live trading use real prices alone.

### Results after tax

- **`TaxRates: 37, 20` in Settings** (gains held up to one year, longer ones; or one number for all) adds
  the annual return and the worst fall after tax, the tax paid, a line in the account chart and a table by year. A year's
  net loss goes on into the next. Off unless you write it; no trade and no other number changes.

### An account in your own currency

- **`Currency: EUR` in Settings:** the account counts in euros, or any of about 30 currencies, and holds stocks quoted in others. Rules, stops and
  limits read the stock's own prices; sizes, cash, costs and profit are converted at the daily rates of the European Central Bank, which
  are free, or of a pair in the script's data. Each stock's currency comes from Yahoo or the `Currency` column of the symbol file, London's
  pence included. The report says how much of the profit the exchange rates made, and shows SPY in the account's money.
- `CommCurrency` works as in RealTest, `FxRatio` in formulas too, and `CurrencyCost: 3` charges 3 basis points for changing money.
- A run on Yahoo prices in several currencies without `Currency` says that they are counted as one.
- Needs the Rust core 0.1.8. Live and paper trading refuse the word: they count in the account's dollars.

### Live futures books roll by themselves

- **On its switch day a live futures book buys the new contract and then sells the old one**, after the day's own orders, from 09:35 New
  York. On paper it is on. With real money it stays off until you set `execution: {futures_roll: auto}`; `by_hand` keeps the
  message with the two orders. A crash or a restart between the orders goes on where it stopped; no order is sent twice.
- For a moment the book holds both contracts. The first order keeps the limit of 3 x the account and needs margin for both; when it is
  refused, the book keeps the old contract, says why and tries again at the next session. When the old contract is not sold after 2
  minutes, `futures_roll_half` rings and the book goes on trying.
- `photontest-live status` names a contract that is due to change, and the day's report the roll.
- A first activation refuses futures roots other than ES, MES, NQ, MNQ, RTY, M2K, YM and MYM: the switch rule is wrong for them. It also
  refuses a symbol named by a month, such as `MES.202706`: name it `MES.n.0`, live chooses the month; and a
  `roll_days_before_expiry` below 1, with which it would never roll. A book that runs already goes on.
- The message for a roll by hand also comes when the book has its own stop on the whole position. It was left out.

### Agent server

- Sweeps check engine options like the other tools do. A saved portfolio has a plain name, without `/` or `\`, and seed prices come from the
  data folders.
- **`run_parameter_sweep` charges a swept `commission_rate`** (basis points a side); it was left out before, so a cost sweep showed no change:
  run yours again. A row that failed says why and shows no numbers.
- **A portfolio runs on your own CSV or Parquet file and on Yahoo prices** without a list of facts for each stock, also in PhotonDesk. Futures,
  coins and an account in another currency still need it, and the message says how to write it.

### Data files

- **Day-first dates in a DataValueFile** (13/02/2021, 13.02.2021) are read day first in the whole file; before, 02/12 became 12 February, so
  values could come months early. A file that fits both ways is read month first as before, now with a warning.
- **Prices with a decimal comma (98,54) are never read as 9854 again:** the file is refused with the two lines that read it right.

### Scripts

- **Three slips that dropped a script's rules or limits without a word now stop it at their line:** a `Notes:` or `TradeList:` block inside a
  strategy, a comment that is never closed, and a StatsGroup with a limit and no `Using`.

### Walk-forward

- **The efficiency (test over training) is empty when the training lost**, 0 in PhotonDesk. A loss divided by a loss read as better than in training.

## 0.12.3

Not released on its own: 0.13.0 is the first release with these changes.

### Data and notes of a run

- **A CSV of prices saved from Yahoo loads:** a few adjusted bars have an open or close a hair outside high and low. They are widened with a
  warning, as in a download. More than 1 % off is still refused.
- A futures contract worth more than twice the account is said once in the run's notes, unless `MinFreeCash` makes the run check the margin.
- A Python strategy on daily stocks beside a coin is told when an average such as `MA(C, 20)` counts the stock's weekends, and what to write
  instead.
- A symbol marked with another currency than the dollar is said: prices are taken as they are, without conversion.

### PhotonDesk and agents

- **PhotonDesk, Strategies, Alone: "Trades in book" and "Net in book" show the real numbers.** They were 0 on every row when the job ran
  the full book itself, and the note "does nothing alone" stood at every part in every job. The other columns and the missed trades were right.
  "Net in book" is after funding, as "Net alone" is. A StatsGroup without `Using` holds no strategy and is no part any more.
  Run an old job again to fill the two columns.
- **The agent plugin has its own manifests for Claude and Cursor**, a README and a license, in `skills/photontest-backtest/`. Its MCP server
  now uses the folder it is started in as the data root (`--data-root .`), normally the open project. The skill installs with `pip`.

### Live

- **A cash script asks Alpaca at its first start whether the account may borrow** (Max Margin Multiplier) and says what to set. On paper it
  starts all the same.
- The warning about a missing daily bar says the way out.
- A script that puts more than 95 % into stocks is told that the account can owe a little after a high open.
- A run that could not be saved rings a live book. So does the record of a stop or of a planned order that could not be saved.
- The alarms look up orders with an index: with a long history they use much less processor time.

## 0.12.2

Released 2026-12-26.

### Check your old results: several programs at once right after an install or an upgrade

- **Two PhotonTest programs that started together on a new version could mix up their compiled code.** The Python engine keeps compiled
  functions on disk. Numba, which does that, could store one function under the name of another. A rule such as `C[1] == 9` was then
  answered with another comparison in every later run, without a word. It needs a first use by several programs at once, for example a
  sweep on the Python engine. Each function has a file of its own now, and code of an older version is never read for a new one.
- If you ran sweeps on the Python engine right after an upgrade, run the best one again.

### Check your old results: data in which a symbol misses bars

- **After a day without a bar an exit looked at the empty day.** A stock with a halt or a hole, or a stock beside crypto, has no bar on some
  rows. On its next bar these found nothing, and now read the stock's own last bar, on both engines:
  - an `ExitStop` or `ExitLimit` that reads data (`C - 5`, `FillPrice - 2 * Atr`): the order did not rest on that day;
  - an exit rule, stop or target at the next close: the exit was lost;
  - `ExitStopQty` or `ExitLimitQty` that reads data, and the lot of a part when `QtyRound` is a formula;
  - a commission or slip formula that reads data: it charged nothing;
  - `ExitTradeValue` of an exit at the open: the saved value was empty.
- Python strategies on the Python engine: an entry with `entry_time="next_close"` waits for the symbol's next bar with
  `allow_missing_bar=True`, and on intraday bars with `allow_missing_bar=False` too, as one at the next open does.
- **You are affected if** a symbol misses bars between its first and its last one, and a strategy has such an exit, cost, saved value or entry.
  A fixed price or one from the fill alone (`FillPrice * 0.95`), `BarsHeld` and rules for the next open were right.
- In live nothing changes: a bar that live did not get is no day without trading, and its value stays unknown.

### More scripts on the fast engine

- **These ran on the Python engine and run on the Rust core now**, with Python's results:
  - `StdDev` of a formula, a Data item or a Library item on a strategy's own larger bars, for example
    `StdDev(ROC(C, 1), 20)` of a Daily strategy on hourly bars.
  - `QtyType: Fraction` in the next orders of a book, live or on paper.
  - `photontest -orders` and `photontest evening` for a limit or stop entry with an `ExitStop` or `ExitLimit`: the core prices the stop
    and the target that go with a buy that has not filled.
  - A book, live or on paper, that learns late of an entry in a futures symbol with a margin from the symbol file.
  - The Library values of a stop or target that is set when an entry fills. Such a book no longer starts the Python engine for them.
  - `Round(x)` in a Python strategy: the nearest whole number, a half to the even one. `Round(x, digits)` stays on Python.
  - `PriceRound` and `QtyRound` on a value very far from its step (over 20 digits). The run stopped with
    "PriceRound decimal scale overflow".
- **A window over a formula with the symbol's number runs on a strategy's own larger bars** on the Python engine. It stopped with
  "'ClockRows' object has no attribute 'ndim'", for example a `StdDev` whose formula reads `Symbol`.
- `photon-rust-core` 0.1.7.

### The first report

- The report of `photontest quickstart` has a new look. Its numbers and tables are the same.

### Removed

- The module `photontest.realtest_evaluation` is gone, with `normalize_realtest_trades` and its helpers for comparing trades and statistics, such
  as `build_trade_match_table` and `compute_stats_from_trades`. Nothing in PhotonTest used them.

## 0.12.1

Not released by itself: it came out with 0.12.2.

### Check your old results: tests with a membership column (`is_in_universe`)

- **Rule strategies on data with changing members now run on the Rust core. Numbers move.** Until now such a test ran on the Python
  engine, which also entered a symbol that became a member only on the day of the fill, which nobody knows at
  the decision. Now a symbol is entered when it is a member on the decision row. An exit that reads an indicator also works for a
  symbol that has left; Python gave it no value there, so the position waited.
- **`#Rank`, `#Avg` and the like count members only, also for target strategies. Numbers move.** On the Rust core a target's rank counted
  the symbols outside too. A filter you write yourself, `#Rank(C, V > 0)`, stays the whole filter, as on Python.
- **The same inside `Daily(...)`, `Weekly(...)` and `TF(...)`, on both engines. Numbers move.** `Daily(#Avg(C))` counted every symbol, and
  `Daily(#Avg(C, is_in_universe > 0))` stopped with an error. This hits only tests on bars shorter than the period, with such a function inside
  the brackets. `Extern(~Daily, #Avg(C))` and a Data item with `BarSize: Daily` were right on Python.
- **A blank in the column counts as "no member" on the Rust core**, whatever the type of the column.
- **You are affected only if** your data has a column `is_in_universe` that is not 1 everywhere. Without it, or with members everywhere,
  no number changes.

### Live: a book on the exchange's own list goes on when a coin it holds leaves it

- A rule book on the Rust core decided nothing any more, in any coin, for as long as it held one that had left the exchange's list, or
  whose row there could not be read. Now the coin is not entered again, takes no position slot, and is sold by its rule. This holds for
  hourly books with daily strategies, daily ranks or a `DailySetup` too, and for `Daily(...)` read from a daily file.

### Live: a stop without a price keeps the shares and rings; it no longer sells

- **What changes for you:** a strategy with `symbols` of its own, whose stop formula gave no value (its data was missing) or 0, had its whole
  position sold at market at the next run. Now the shares are kept and `protection_uncovered` rings at the first run that finds it, on a
  live book as critical every three hours, until the formula gives a price and the stop is back. You decide meanwhile. Planned exits
  still go, a `disable` still sells such shares, and a stop with a price that the broker refuses still leads to the emergency sale.
- **To be sold in that case, say so in the script:** `ExitRule: IsNaN(Width)` beside `ExitStop: FillPrice - Width` sells in tests and live.
- For a strategy without `symbols` nothing changes: the shares are kept and nothing rings.
- Four sales on days without any fault end with it, all beside a strategy with a stop and `symbols` of its own: of shares another strategy
  had bought at the close, of what was just bought when `same_bar_entry_exit` is off, at the first run of a book started on shares it
  already held, and of shares you bought by hand in such a stock (direct brokers). `validate` no longer warns of the first. Shares
  bought by hand there ring `protection_uncovered` now, because no stop of the book covers them.

### Live: a locked database costs one run, not two

- When another program had locked a live book's database for more than 30 seconds, the run that was due failed, and the next one often failed
  too, long after the lock was gone ("cannot start a transaction within a transaction"). Now the next run starts normally.

### New

- **Futures: a backtest lists its rolls.** With a `root` per symbol in `instrument_metadata_by_symbol`, a target book's result
  has `futures_rolls`: the day, both contracts and the net quantity after that day's trades, by the rule live trades by. No
  number of a result moves; roll costs are charged as before, only when you supply them.
- **Live: a futures roll by hand, told step by step.** From the switch day each event names the two orders with their exact count
  (`futures_roll_due`; it rings as `futures_roll_overdue` from the last session before the broker's expiry block). After a
  half roll the next event says which orders are missing. `docs/live/REFERENCE.md`, "Rolling by hand", has each command. Do
  not roll in TWS: the new contract would stay outside the book.

### Fixes

- **Live: a daily futures book on PhotonData follows its adjusted continuous series when that changes contracts.** The stored
  bars and the model's entry prices move with it, as after a dividend. Before, the history kept a false jump of the price
  gap between the two contracts (about 0.5 to 1% for index futures) until the next deploy, and a rule on an average could decide
  otherwise than a backtest. Books already running follow after their next deploy.
- **Live on Binance: a cancelled stop is no longer asked for again in every run.** For as long as its coin was held, each run asked the
  exchange about each old stop, so runs grew longer every day. One that ended without a fill is let go after a day.
- Live: a futures book that holds a later contract than its rule names (rolled early, then `roll_days_before_expiry` lowered)
  keeps it. Before, it was told to roll back and its increases were refused.
- Live: a futures book with `roll_cost_policy: apply` starts too: the broker's own fills carry the cost.
- **Live: the flag `--drop-waiting-exits` is gone.** It was retired already and did nothing. A deploy or rollback request
  that still sends `drop_waiting_exits`, or any other field the daemon does not know, is refused.
- The example `futures_target_paper.yaml` names its series as PhotonData stores them; before, the book got no bars.
- Helpers of the live package that nothing called are gone: `send_async`, `notify_alert` and `notify_kill_switch` of the notifiers, `get_last_price` of the data providers.

### Live: the manual

- The live manual says what a trade by hand does (it is never undone), names seven price settings and explains the rule labels in the code.
- Eight old live pages, their two sample files and a check job without tests are gone.

## 0.12.0

Released 2026-12-25.

### Scripts: one check for every command

Every command now prepares a script in the same way. No script that a test ran stops now, and no result moves.

- **A script that cannot run is named with its file and line everywhere**: in a test, a report and `photontest robust`, and also in
  `load()` and the audit, which now refuse what `photontest -check` refuses: a bar to come (`C[-1]`), `Median(C * V, 5)`, or an item of
  Library or Data that reads its own last value beside an average (`On: If(C > MA(C, 200), 1, On[1])`).
- **Live refuses a rule that reads a bar to come** (`C > C[-1]`), as every test does. The live reader let it through.
- **`check: ok` now says that prices and history are checked by the test.** The check of an Optimize reads the trials that will run, and
  refuses a grid of more than 5,000 trials, as the run does.
- **These run now:** a Parameter, a Data item or a column of a Scan with the name `WalkForward`; `Reduce:` with a word such as `SessionVWAP`;
  the engine option `stats_groups` given as a list. A script with a `WalkForward:` section still stops, and the message says what to use.
- From Python, `import_rts` no longer refuses a function that PhotonTest does not know, because you may supply its values yourself. The
  check, `load()` and every run refuse it.

### PhotonDesk and live trading

- **"Can this script trade on paper?" in PhotonDesk is answered without PhotonLive too.** The window behind **Paper trade this** names
  what is in the way, with the line and what to write instead, or says what the script may buy: the answer of
  `photontest -check SCRIPT --live`.
- **When PhotonLive does not run, every `photontest-live` command that needs it says so first, and how to start it**: also `enable`,
  `disable`, `run`, `flatten` and `kill-switch activate` without `--yes`, and `photonoms`.

### More scripts on the fast engine

- **These ran on the Python engine and run on the Rust core now, with the same trades:** a Session of the whole day (`0:00 - 24:00`) beside
  `Hour`, `BarTime` or a date; `Hour` and `BarTime` read on a daily clock; `Extern(~Daily, ...)` in a 4-Hour strategy, and any slower clock read
  from another; `DailySetup` in a Daily or 4-Hour strategy.
- `photon-rust-core` 0.1.6. **It runs on Python 3.10 and 3.11 too**, where PhotonTest had only the Python engine before.

### One Python engine, nothing to prepare after an install

- **The Python engine had two versions of itself:** a plain loop, and a compiled copy that took about 10 minutes and several GB to build after
  each install. The copy is no longer used. Results do not change: both gave the same trades.
- **A run the Rust core cannot take starts at once**, and is slower than the prepared copy was: 3 to 77 seconds for ten ordinary runs, where the
  copy took up to 1.5. The run says that it uses the slower engine, and why. Of 853 ordinary scripts 14 still use it.
- **A sweep that needs the slower engine says how long it will take**, after its first test: "About 2 hours for the 199 tests left: this strategy
  uses the slower Python engine, because ...".
- `Avg(C, 1 + 2)` in a rule on a position: the plain loop stopped at a count written as arithmetic, where the copy ran it. It runs it now.
- `photontest warmup` stays as a command and has nothing to do. The option `bar_core` is accepted and has no effect.

## 0.11.2

Not released by itself: everything below came out with 0.12.0.

### Check your old results: numbers in a column of type "object" or "category"

- **Numbers stay numbers. Numbers move.** A column of your own that holds numbers but has the type `object` or `category`
  (`df.dtypes`) was taken for text: each value became its place in the alphabetical list, 10 below 9. So a threshold or a
  `#Rank` on it decided on wrong numbers, on both engines and live, without a word. Such a column comes from
  `np.where(condition, 1.0, None)`, from a database that returns `Decimal`, from `pd.Categorical([9, 10])`, or from a merge
  that mixes types.
- **You are affected only if** a formula reads such a column. Text keeps its codes, also numbers written as text ("10") and a column that mixes
  numbers and words. PhotonTest does not say so: turn it into numbers with `df["Signal"].astype(float)`.

### Check your old results: limits of a StatsGroup in Python strategies

- **A limit of a StatsGroup was left out without a word** in a strategy written in Python that did not set `selector_mode`, or set it to
  `"turns"` or `"global"`. Two strategies in a group with `max_positions` 5 held up to 10. It concerns `max_positions`,
  `max_new_positions`, `max_invested`, `max_long_invested`, `max_short_invested`, `max_long_exposure`, `max_short_exposure`,
  `max_net_exposure`, `min_net_exposure` and `max_gross_exposure`. The default selector now keeps them, on the fast engine. **Numbers
  move** for such a strategy: run its tests again. Where the Python engine runs it (`core="python"`, `"turns"`, `"global"`), the run stops,
  names the limit and says what to set. Scripts (`.rts`) and `selector_mode="realtest"` were right.
- **A misspelled limit in `stats_groups`** (`max_position`, `MaxSameSym`) was left out as well. The run stops now and names the right word.
- **Live with `core: python` is not cured yet:** such a book is still switched on and trades past the limit without a word.
  Set `selector_mode: realtest` under `portfolio_options`: then the limit is kept. `emit_next_bar_orders` leaves it out as
  well, with the same way round. On the Rust core, the default, a live book with such a limit was refused when it was switched
  on; it runs now and keeps the limit.

### Check your old results: weight books sized by their own return (`t.vol_target`, `t.drawdown_ladder`, `t.drawdown_brake`, `t.vol_ratio`, `t.inverse_vol`, your own blocks)

- **`t.drawdown_ladder` (`DrawdownLadder` in a script) added the night and the day up.** A stock held from 100 over an open at 110
  to a close at 121 has earned 21 %, and the ladder counted 10 % and 10 %. So a step could come a day early or late. It now
  counts the shares the account holds. In two of three made-up markets a book that trades at the close changed, by at most
  1.4 % of its curve; one with all three slots changed in all three, by at most 1.7 %.
- **A `day` part with `t.vol_target`, `t.drawdown_brake`, `t.vol_ratio` or `t.inverse_vol`** measured its day from the open, while
  its shares are counted at the close before. In the same markets books with `t.vol_target` or `t.inverse_vol` changed by at most
  0.08 % of the curve. A decision on a day without a bar no longer counts as a gain that the account did not have.
- **A gain or a loss over a missing bar now counts in `t.vol_target`, `t.drawdown_brake`, `t.vol_ratio` and `t.drawdown_ladder`.**
  They missed it, so a book of stocks and crypto in one run lost every Monday of its stocks. Check your old results if you hold
  stocks beside crypto, or stocks with halts or holes in their data, with one of these blocks. On made-up markets the curves of
  books beside crypto changed by 0.6 % to 4.6 % over four years, with the ladder by up to 5.9 %; with one day in 500 missing by at
  most 1.0 %, with the ladder by up to 3.5 %. `day` parts do not change.
- **The look-ahead check no longer raises a false alarm on such data.** A symbol that misses bars had too few of its own for its
  warm-up in the short history the check gives it. The check now fills such bars for that one test. Up to 6 of 14 books beside
  crypto were refused without reason. Data without missing bars is checked as before.
- **If such a book trades live or on paper, it can buy or sell a little at its first event after the upgrade**, because
  `t.vol_target`, `t.drawdown_brake`, `t.vol_ratio`, `t.drawdown_ladder`, a block of your own that reads `returns` and, in a
  `day` part, `t.inverse_vol` then size it by the corrected numbers. The upgrade report does not show it: it repeats the days
  already traded with the weights they were traded with.
- **A block of your own that reads `returns` changes as `t.vol_target` does**: in a `day` part, and in every part when a
  symbol misses bars. That is a function you give to `t.overlay(...)`, such as `kelly` or `var_cap` from our recipes. One that
  does not read `returns` gives the same results as before.
- Where every symbol has all its bars, `close_to_close` and `overnight` parts change only by the ladder. A book in which no
  block reads the book's return does not change.

### New

- **"Can live read this script?" is answered by PhotonTest alone: `photontest -check SCRIPT --live`.** It needs no server,
  account or keys. It reads the script as a live start would and names everything that is in the way, with the line and what
  to write instead. The start still tests the script on today's prices and looks at the account. `photontest-live paper
  SCRIPT`, and **Paper trade this** in PhotonDesk with PhotonLive, give the same answer. For `ExitStop`, `ExitLimit`,
  `EntryLimit` and `EntryStop` they say what works today, such as `ExitRule: C < FillPrice * 0.95`. When PhotonLive does not
  run, `photontest-live` says so and how to start it (`enable`, `disable`, `run` and `flatten` once you add `--yes`).
- **Three short scripts that work as they are,** in the test and on a paper account: the 200-day line with a band, buy the dip,
  and a monthly ETF rotation. `photontest quickstart` leaves them in your scripts folder, and **New script** in PhotonDesk offers
  them. A new script starts with `AccountType: Cash`, and with `Calendar: NYSE` on Yahoo's prices of US symbols.
- **"Does it hold up?" answers in one line per question.** `photontest robust SCRIPT`, the Robustness page of a run in
  PhotonDesk and the agent tool ask up to eight questions and answer each with "fine" or "look closer" and the number that
  says why. "No answer" gives the reason. `--tables` prints what stands behind each line; on the page a click opens it.
- **New question: its numbers, chosen by the past.** The script runs once more, and each January its numbers change to those
  of the nearby settings that were best until then. The line compares that result with the script as written. It needs about
  six years of trades.
- **PhotonDesk says when a saved result is out of date.** When a later version corrected something that the script or strategy
  uses, the run says what, and the list of runs shows a small clock. Test again to see whether it changes: the saved result
  stays in the list, and you can compare the two there. The list of corrections starts with 0.11.0.
- **"Paper trade this" asks for a new test** when a later version corrected something that the last test of the script used.
- **PhotonDesk says from which day a run and its benchmark count**, when the first trade comes after the first bar shown. Two
  scripts on the same prices could otherwise show two numbers for SPY without a reason.
- **Weights books: decide in the evening, trade at the next open.** `slot="next_open"` (in a script `Slot: NextOpen`) is the timing of
  `pt.backtest_weights` for a whole book: decided at the close, bought at the next open, held until the open after that. It needs no
  auction, so it runs on weekly, monthly and hourly bars, crypto and futures too. All parts of a book use it or none does;
  backtests only for now. `examples/weight_books/next_open_book.py` and `next_open_book.rts` are a complete book, and
  [the guide](docs/guides/WEIGHT_BOOKS.md#which-slot) has the four daily timings side by side.
- **A volatility target over the whole weights book**: `event_overlays=[t.vol_target(0.10, lookback=60)]` (in a script
  `EventOverlays: VolTarget(target = 0.10, lookback = 60)`) holds a book of several slots at one volatility.
- **`t.vol_target` takes the bars in a year of your data**: `t.vol_target(0.10, 60, bars_per_year=365)` for crypto days, 52 for
  weeks, 1764 for hourly stock bars; in a script `VolTarget(target = 0.10, lookback = 60, bars_per_year = 365)`. Without it the
  block counts 252 as before, and the line in the run's notes now names the number to write.
- **A part's weight is a parameter in Python too**, as it is in a script: `pt.weights("Core", book, trend__weight=0.5)`, in a sweep as
  well. `trend__weight=0` makes that part hold nothing, which shows what it adds (the book still waits for its warm-up); it no longer needs a `t.scale(1)` on
  every part.
- **`pt.summary` names the slots of a weights book**, because one table of weights gives different results by timing.

### Live trading

- **`photontest-live status` says "last run" and "next run", in New York time.** `preview` right after a run says when to ask again,
  and doubts the newest bar only until its close is final.
- **`photontest-live setup` asks where your phone should ring** and sends a first message there: a topic of the free ntfy app, or a
  chat's webhook. `validate` warns when there is no alert address. A webhook in your own configuration takes `format: text`.
  A webhook that answers with a redirect no longer counts as delivered.

### Smaller changes and fixes

- `LogFile` in an `Import` section is a note and no longer stops the script. PhotonTest writes no import log.
- `Year` and `Month` also work in a Python strategy with its own clock (`decision_timeframe`) on the slower Python engine.
- When a formula names a column that the data does not have, the run says so. It said that the fast engine lacks the name.
- `photontest -test` shows SPY, bought and held, from the first trade day on, as the account's yearly return counts and as
  PhotonDesk shows it. It counted SPY from the first day of the prices, so the two lines stood for different years.
- An option that is given as a table, such as `split_matrix`, stopped a run on the Rust core with "truth value of an array".
  Now `core="rust"` says that the table is not supported yet and runs on the Python engine; `rust_only` refuses it by name.

## 0.11.1

Not released by itself: everything below came out with 0.12.0.

### Check your old scripts: lines that did not count

A script line that PhotonTest did not understand or use could be left out without a word, so the test was not the one you wrote.
Such a line now stops the script, and the message gives its line number and what to write. Scripts without these forms give the
same results. 0.11.0 and earlier have the faults. `photontest -check SCRIPT` names every line that
stops now; the cases marked **Numbers move** run without an error.

- **The first line of a section without its colon was left out.** `Side Short` as the first line under `Strategy: Dip` gave a long
  strategy, and `MaxPositions 1` under a StatsGroup gave a group without the limit. Write `Side: Short`.
- **Two `Using:` lines in a StatsGroup: only the last one counted**, so the limit missed the other strategies. The lines are one list
  now, as in a Strategy. **Numbers move** for such a script.
- **An item written twice in one block:** a limit of a StatsGroup, a column of Results and similar kept the last line without a word.
  It stops now, as it did in a Strategy. Keep one. `MaxExposure` and `MaxGrossExp` are two names of one limit and count as one item.
- **`QtyType: Percent` without `Quantity` bought far too much**, about 2,000 times an account of 100,000 at a price of 50. `QtyType: Value` without
  `Quantity` bought almost nothing. Both now take 100% of the account, as RealTest does and as `Shares` did. **Numbers move** for such
  a script. A script that writes `Quantity` was right.
- **`Combined(Shares = 0)` in `EntrySetup` was always true**, and so was `Shares = 0` beside another condition in `Extern(@Name, ...)`. The
  entry did not wait for the other strategies. It stops now. Write `Extern(@Name, Shares = 0)` as a condition of its own, with the name
  of a strategy or a StatsGroup; that form was right.
- **`DynamicSizing: True` ignored `MaxPositions`, `MaxSetups`, `Side: Short`, `AllowNoVolume: False`, `Compounded: False`, an `Allocation` other than the
  account and a `QtyRound` other than 0 or 1.** Each stops now. To hold a few symbols only, give the others the target 0; a target below 0 is a
  short; a factor belongs in `Quantity`.
- **`DynamicSizing: True` over several symbols traded only one symbol a day** when `MaxPerTurn` was left out or 1. The others waited for the next
  day, or the next month with a month-end rule. In RealTest all symbols that are due trade on one day, whatever `MaxPerTurn` says, and now they do here.
  **Numbers move** for such a script; one with `MaxPerTurn: 0` was right. The order sheet had the same fault.
- **A second `Combined:` or a second StatsGroup of the same name replaced the first**, also from an Include file. It stops now and names both lines. Put
  the limits into one.
- **A section without its colon** (`Settings`, `Strategy Dip`) lost its block, **and text beside a section that takes no name**
  (`Combined: MaxPositions: 1`) was lost. Both stop now.
- **An empty `Quantity:` hid the size written in a template.** An empty `Quantity`, `QtyType`, `Side`, `MaxPositions`, `MaxSetups` or `AllowNoVolume` stops
  now. Give it a value or remove the line.

### Check your old results: walk-forward tests, fixed

Three faults in how a walk-forward test cut its windows. **Old walk-forward numbers change, and another setting can win:
run them again and choose again.** Ordinary tests, `-optimize`, live books and orders are not touched.

- **Walk-forward of an imported script: the numbers of a test window also counted the warm-up days before it.** One window
  showed a profit of 12,003 where its own days made 2,628. Sharpe, profit, worst fall and walk-forward efficiency were wrong; the
  window's curve and its return were right. The validation scores of cross-validation had the same fault.
  - **You were affected only if** you ran `walk_forward_optimize_portfolio`, `cross_validated_optimize_portfolio` or their agent
    tools on a script loaded into Python, or a walk-forward optimization on a portfolio saved from one.
- **A long average was tested as a shorter one.** A test window read only 60 days before it, and a rolling training window none, so
  `MA(C, 200)` was an average of 60 days at first. Short settings won too easily. Every window now reads all earlier bars, so an
  indicator has the value it has in one long run. Trading starts where it did: at the training window, and `warmup_bars` before
  the test window. Validation runs of a cross-validation do the same; its training runs still read only their own days, so held-out
  prices cannot move the choice.
  - **You were affected only if** a formula looks back further than 60 bars, or the training window was rolling (not anchored).
  - **It takes longer,** because every window reads all earlier bars: about a tenth longer with anchored windows, a third with rolling ones.
  - With `use_available_bars: False` an early window trades as soon as its entry rule has its values. A stop or a size that needs
    more days than there are yet is missing until then.
- **PhotonDesk, Robustness, fixed walk-forward: the first day of every window was lost**, from its return, Sharpe and worst fall and
  from the joined curve. With 21-day windows that was one day in 21. The app works an old answer out again when you ask for it.
- **Agents, `run_rolling_oos_test`: the first day of the run was missing** from its first window and from the whole-run Sharpe that the
  windows are compared with.
- **A training window counts its first day too**, as a test window does, so its score moves a little. `walk_forward_script` did so for all
  but the first day of the data; its windows were right otherwise.
- A walk-forward that was stopped in an older version cannot be resumed: start it again into a new output.
- `MetricsCalculator(...).table()` of a cut result showed its first return twice and left out the last one.

### Changed results and defaults

- **Three faults of stops, targets and sales in parts are fixed**, two of them known issues of 0.11.0:
  - A script that sells a part (`ExitQty`, `ExitLimitQty`, `ExitStopQty`) rounds to the nearest lot, as RealTest does. The last share
    used to stay and keep its place, which could make a result look much too good. Remove a `+ 0.5` that you added for it. `ExitNum`
    is 1 at the first exit, as in RealTest; it was 0.
  - A stop or limit exactly at a bar's high or low counts as reached.
  - On the bar of a limit or stop entry, a stop or target counts when the bar reached it after the entry. One that is already due at
    the entry price comes first, the stop before the target. `rt_same_bar_entry_exit_policy` chose the earlier rule and is dropped.
  - A stop or limit exit on the bar of its entry pays `StopSlip` or `LimitSlip`, also when its price is that bar's open. A bar that
    opens exactly at a level costs the same at every cent price; 9.79 paid another slip than 9.75.
  - `StopSlip` and `LimitSlip` formulas that read market data, such as `StopSlip: C * 0.001`, read the bar before the fill, as RealTest
    does. For an exit inside a bar they read that bar's own close, which was not known yet. **Numbers move** for such a script. On the
    day after a missing bar such a formula finds no value and charges nothing, so that result looks a little better than it is. Use a
    fixed slip, or data without holes (known bug).
  - A Python strategy with a `qty_round` formula and a part of a stop or limit exit no longer reads the formula on the bar it fills
    inside. It could read that bar's close. Use a number as `qty_round` there all the same (known bug).
  - **If you trade live:** orders for a part can have another size, and a target or stop touched exactly that the broker did not fill
    is now sold at that day's close.
- **Trade import: a cell that is no number is left out and counted.** `photontest import-trades` read an unreadable profit as 0 and
  counted it as a trade, took a missing side as long, and lost a symbol named NA. One reader for every format now leaves such a
  cell empty; the import leaves out a trade without a profit and says how many. `normalize_realtest_trades` refuses an
  unreadable profit.
- **The agent tool `run_regime_analysis` labels a day by the close of the day before.** It used the day's own close, so a fall made
  its own day a bear day: SPY itself read -115% a year in bear markets, and +30% with the new label. Ask again where you used its
  numbers. `detect_volatility_regimes` had the same fault.
- **31 formulas on the Rust core, which used the slower Python engine before:** `BBMid`, `BBWidth`, `BBPct`, `BBTrend`, `Variance`,
  `BBTopF`, `BBBotF`, `BBPctF`, `BBWidthF`, `MinN`, `MaxN`, `Stoc`, `TR` and `TrueRange`, `WMA`, `HMA`, `DEMA`, `TEMA`, `VWMA`, `WillR`, `CMF`, `CMO`, `PPO`, `UO`, `MFI`, `SumSQ`, `KCMid`,
  `Slope` and `LinReg` in scripts, and `Beta` and `StdErr` of two series in a Library or Data item. The values are the same, on the same bars, with two exceptions, both for the better:
  - On a day when a symbol has no bar and others trade, these formulas count the symbol's own bars. The Python engine counted the
    empty day in some (`BBWidth`, `Stoc`, `MFI`) and gave no value for the next bars in others (`WillR`, `HMA`, `UO`).
  - `MFI` of a symbol that lists later than others waits for its own bars. The Python engine counted the days before its listing.
  Some places still use the Python engine, and the run says so: `WMA`, `HMA`, `BBTopF` and the like on a clock slower than the test's
  bars, and `Beta` and `StdErr` of two series outside a Library or Data item.
- **Cost files for stocks: auction orders no longer pay a spread.** `write_cost_library` charged half a spread for orders in the
  opening and closing auction, about 28 bps at the open in a mid-sized stock. An auction order gets the official price: it now
  pays about 1 bp at the open and 0.3 at the close, plus a part that grows with the order's share of the auction. Stop orders cost
  1.1 times a midday market order, before 1.6 times. Write your `costs.rts` again to get the new numbers; an old file keeps its own.

### New

- **Since when do these trades differ, and why?** `photontest import-trades FILE --against SCRIPT`, `pt.compare_trades(result, FILE)`
  and **Compare with a file** beside a run's Export in PhotonDesk read a trade list of RealTest or PhotonTest, Alpaca's account
  activities, or any table with a day, a symbol, buy or sell, shares and a price. The answer is one sentence about the first
  order that differs, with the cause when it explains 19 of 20 such orders, and both sides' orders around that day. In the app
  nothing runs again and the file is not kept.
- **`photontest follow SCRIPT` freezes a script and watches it on new days.** `photontest evening` tests the frozen text again and
  adds each new day after your order sheets: the day, the result so far and the largest fall. A day that an old price changed is
  named with both values. In PhotonDesk, **Freeze and follow** stands under a Test's numbers.
- **The evening run starts by itself.** `photontest evening --auto`, or the switch in PhotonDesk's settings, lets the
  computer's own scheduler start it each hour (Linux, macOS and Windows). It works from 45 minutes after the US market has
  closed: until then Yahoo's closes can still move, by up to 0.044% on the day we measured. It makes the order sheets without
  a question when no order of yours can have filled since your last answer, and asks otherwise. With `--message ADDRESS` your
  phone gets one message when there are orders, a question or missing prices. `photontest evening --stop` ends it.
- **The signal report compares dated events with symbols that have none nearby.** Earnings come in seasons, so on the day of
  one the other symbols are full of events of their own, and against them a rise after the event looked like a fall. A
  condition that is true only on the days of an event file (`EventListFile`) is now compared with symbols without an event
  around those bars, and each column says how many days it compares. A price condition keeps its comparison.
- **Compare: how alike are these runs?** **Correlation** beside the equity chart shows how closely the daily returns of the chosen
  runs move together, and names the closest pair above 0.7. The guide
  [How much of each finished run](docs/guides/PORTFOLIO_BOOKS.md#how-much-of-each-finished-run) blends them in a few lines of Python.
- **The report of a Python run stands beside any symbol.** `pt.write_report(result, "results", data=data, benchmark="QQQ")`; SPY stays
  the default. A run without a trade says so in one sentence, a script's too.
- **The look-ahead check of a script runs everywhere.** `photontest -test SCRIPT --check-columns` runs it, and PhotonDesk
  and the agent tools take the run option `check_columns`; they refused it before. A run whose check passed says so in one
  line.
- **PhotonDesk: a tracker is no part of the account.** It trades beside the account, but its trades counted in the
  Account row of the Strategies tab, in the trade numbers of a chosen period, in the longest winning and losing streaks
  and in the shuffled trades of the Monte Carlo test; its profit had a share in "Contrib %" and in the stacked chart. It
  is left out of all of these now, for stored runs too, and shown as `Name (tracker)`. A shared page no longer lists it
  among the strategies. The agent tools' `n_trades` and HTML report count the account's trades alone too.
- **`pt.summary` says how long a weights book waits before its first trade** (its longest warm-up), and whether the yearly
  return and the Sharpe count those bars: a script's count from the first trade, a Python run's from the first bar, so the
  same book can show two numbers. It says so when the wait is at least 2 % of the run.
- **Weight books say what the account does with them**, each in one line of `pt.summary`, a script's too, with the way out:
  - the longs and the shorts add up to more than the account (150 % long with 150 % short runs at 300 %: only their difference is
    limited);
  - an account cap such as `max_gross_exposure: 1.0` is one *dollar* when the option `exposure_mode: "weight"` is missing. The
    example on the page about target positions had this mistake and bought nothing;
  - the book asks for a symbol on a day when it is not in the universe (`is_in_universe`);
  - `t.vol_target` counts 252 bars a year, also on crypto days, hours and weeks: with a target of 10 % such books ran at 12.4 %,
    14.7 % and 4.6 %. The line names the factor to multiply your target by. Nothing is computed differently.
  `pt.summary` also repeats that a backtest decides on the final close, and that trades at the close fill at that same close.
- **The order sheet of a weights book that trades at the close shows numbers.** `-orders` said only "unable to generate
  orders"; it now lists each symbol's part of the account and its shares at the last close, as `pt.latest_weights` gives
  them, marked `PROVISIONAL, no orders`: the next close decides anew. With `--json`: `weights_at_last_close`.
- **Weights books: clearer messages.** An error inside a leaf names the leaf and its node. `pt.run_backtest(book, data)`
  says to name the book with `pt.weights`. `pt.run_rts` takes `options` too, the name it has in `pt.run_backtest`. The
  agent's `language_guide` finds "Nodes" without its "(PhotonTest)" and lists the sections when it does not know one.
- **PhotonDesk: dates and settings you delete from a portfolio script no longer apply to its run.** Run pressed while the
  script is being saved runs your edit, and closing a tab or the page keeps the last thing you typed. A cloned script has a
  file of its own. Changing a date or the data right after typing in the script keeps what you typed.
- **Agent tools refuse an argument they do not know** and name it.
- **PhotonDesk: the Runs page leaves out runs without an equity curve** and says how many lines of a script differ. Results on made-up
  prices say so beside the numbers. Open file takes the pasted path of any script. Getting Started, the evening page and yellow notes
  are readable in the Light and Paper themes, and the report shows a loss in red.
- **Robustness counts nearby settings that never trade on their own, not as losers,** and asks to look closer when 1 in 10 or more never
  trade.
- **Scripts: `BBTop` and `BBBot` work in Data.** A `Benchmark:` no longer stops a script whose Data item reads its own earlier
  value. An average beside a self-reference is named, with what to write instead.

### Live trading

- **`photontest-live setup`.** It asks for the two keys of your Alpaca paper account, checks them and saves them in one file only you
  can read. After that `photontest-live start`, the other commands and PhotonDesk need no variables, no `sudo` and no `--config`.
  A variable you set still wins, and without the file nothing changes. `photontest doctor` says whether it is set up.
- **The Live page in PhotonDesk: Today, Positions, Problems and Log.** What is wrong now is on every tab in plain words, a missing
  stop first, with what PhotonLive does and what you do. When PhotonLive does not answer, the page keeps the last data and says
  since when. Older links open the tab that shows the same now.
- **The next event of a book, and its orders.** Today shows the day and time of the next event, and **Show the next orders** lists what
  the book would buy and sell: a daily book that trades at the open, from 20 minutes after the close. Nothing is sent. A preview
  now counts the fills since the last event; before, it showed a buy again on the evening after it.
  Each order says why: its strategy's rule, part by part, with the day's numbers. Name a symbol under **Why not?** to read what
  its rule lacks, or which limit keeps it out.
- **A book's trades as a file.** `photontest-live trades DEPLOYMENT_ID`, or **Trades as CSV** on the book's page, writes one row per
  round trip, first in, first out within a strategy, and what is still open. The result is after fees and, for a perpetual,
  funding; what is not known is empty and named. The file goes as it is into `photontest import-trades` and **Compare with a
  file**.
- **Live on a phone.** Below 768 pixels the bottom bar has Live: the books of every server, and of one book Today and Problems. The
  link in a message opens its book there. It reads, and it can halt a book.
- **PhotonDesk on your computer, PhotonLive on a server.** "Paper trade this", `photontest-live paper` and the agent tool send the
  script with its Includes as text, so the two need no common files.
- **A new version of a running script is approved in the app.** "Paper trade this" on a changed script shows what changes and what
  each strategy holds, and replaces it only after you approve exactly that list. On the command line:
  `photontest-live deploy DEPLOYMENT_ID --portfolio book.rts`.
- **A script may decide on weekly or monthly bars** (`BarSize: Weekly` in a strategy). `EntryTradeValue` and `ExitTradeValue` are notes
  in the test's trade list, and live leaves them out; a rule that reads one back is refused by name.
- **The phone rings when a person is needed.** The example settings for a new user send only critical faults, and the daily summary
  without a sound; fills and what PhotonLive settles by itself are in the summary and in PhotonDesk. Critical now: a
  book whose last two events decided nothing (`engine_not_stepping`, after 15 minutes) and, on a live deployment, a position without
  its stop, an order nobody can confirm, a close that could not be booked and a run before the close that was lost. PhotonDesk shows
  the same level as the phone. Your own routes stay as they are; only the summary loses its sound for everyone.
- **A start that finds no prices says why.** It names the symbols and the day Yahoo has not listed yet, a symbol Yahoo does not know
  or no longer prices, a refusal, or a missing internet connection, and what to do. Before, it told you to change your
  portfolio.
- **A new book waits when Yahoo lacks a day of much of it.** When Yahoo's list has no price of a day in the last two weeks for half of
  the symbols, or for one that the rules name, `photontest-live paper`, `validate` and the first `enable` name the day and the
  symbols, and say from which session on it starts without that day. Fewer symbols may not have traded: the book starts, and
  the list says which day it starts without. A book that runs goes on.
- **`deploy`, `rollback`, `flatten` and `preview` say what happened and what comes next.** A deploy of a script lists what changes in
  words (`Dip: Quantity 25 became 20`), as PhotonDesk does now, the orders the switch itself sends and what it leaves out,
  and says when nothing changed. `--json` gives the whole answer.
- **A symbol held because the broker and the book differ says what to do.** `photontest-live status` and Problems in PhotonDesk
  name both numbers and where to look first. A trade is named only for the case that somebody traded by hand, and never while an
  order of the book is open or filled late. Where the numbers look like a split (broker 200, book 100), it says not to
  trade, and to `flatten` and enable the book.
- **The guide is four pages:** Start (the install and your first script on paper), Daily use, Problems (every fault code) and
  Reference. Old links lead to the new places.
- **Live: the loss from the peak that stops buying is a setting of the deployment.** It was 25 % for every book. Now
  `peak_loss_limit: 0.60` in the deployment's `risk` block allows no new or larger position at 60 % below the highest value;
  without the line it stays 25 %. Exits go on as before, and `enable` starts it again. To change it, change the config file
  and restart the daemon: the version and the peak stay. `validate`, a deploy's report and PhotonDesk show it. A wrong value
  in the `risk` block is refused at the daemon's start, as a misspelled name is. How to choose it: "Loss from the peak" in
  `docs/live/REFERENCE.md`.
- **Live: a deploy acts on the report that was approved, also while it works.** Shares bought by hand while its first sale filled
  were sold with the second one, and an order placed meanwhile was cancelled. Now such an order is left to the next event and
  named, and a sale larger than the report showed, or beside an order it did not name, is refused.
- **Live: a deploy keeps the start money of a fixed Allocation.** A strategy with a fixed `Allocation` counts its trades from the
  money its book started with. Every deploy, also of a changed comment, counted it anew from the account's value of that day, so
  a book that had grown bought more from then on. Now the amount goes on through deploys, rollbacks, upgrades and history
  repairs, and the report shows it. `--start-money AMOUNT` sets another one. Strategies sized in percent of the account trade
  the same as before.
- **Live: after a history repair a script can be deployed again.** Where the order of its symbols differed from its
  configuration, the next deploy or enable said the configuration was not installed yet, until the daemon was restarted.
- **Live: `photontest-live backup` also copies the bars of each close decision** (`close_bars/`). It left them out, and no other file
  has them.
- **Live: flatten waits for its sales to be booked.** It looked at the account once, right after the last sale was accepted. A
  broker that books the fill a moment later still showed the shares, so flatten said `flatten_incomplete` and halted a book
  that was sold, and after the kill switch `enable` was refused. Now it looks again until everything is gone, for at most 10
  seconds, and puts a stop back only after the last look. A refused or unanswered sale is still reported at once.
- **Live: a run that failed is told.** When a run raised an error, or could not start because the database was locked or the
  disk was full, `photontest-live status` and PhotonDesk could go on saying that all is well. Now they say which run decided
  nothing, one message goes out, and the second such run in a row is critical. The next run that works clears it. When the
  lost run was the one before the close, they say that its planned sales may not have been sent, to look at the open orders
  first, and to flatten a book that had to sell today. Still open: a "Resolved" for an order nobody could confirm, or for a
  close that could not be booked, can come too early, so look at the order at the broker.
- **Live: a stock that waits after a split rings once, then once for each later day**, and the message says what ends it:
  `flatten`, then enable. A live book keeps its three-hour critical reminder; a stock without a stop on a live book rings
  every three hours until it is covered. `disable` says so when a waiting stock has no stop.
- **Live: `validate`, `enable` and a deploy warn of a known bug.** When a strategy with a stop lists its own symbols, and
  another strategy buys one of them at the close, those shares can be sold at the next open. The warning names both
  strategies. Leave `symbols` off the one with the stop.

### Smaller changes and fixes

- Weight book pages: "weight" and "rebalance" explained first, what cannot go live, walk-forward, a recipe for the members of an
  index, one way to trade a book in Python and one in a script. The page about target positions said that all buys share one
  factor under an account exposure cap; they are filled one symbol after another, and it says so now. `llms.txt` names the pages.
- Yahoo is asked again for a close it has not listed yet after 50 minutes instead of an hour.
- A stored run of a weights book or another target strategy keeps the bar its fills count from, so a trade file can be compared
  with it later.
- The sales of a `flatten` are in the book's trades. A book that was then left off had none of them, as only an event read them.
- `photontest-live enable` with an unknown deployment says so; it asked for `--yes`.
- `photontest-live preview` and `flatten` print sentences; a program that read their answer adds `--json`.
- `tools/step_check.py` rehearses the upgrade of a live book on Yahoo prices again; it stopped with an error.
- PhotonDesk: **New script** reads Yahoo prices of SPY when you have set no default data, so its Test can run at once.
- A data column of your own named `Year`, `Month`, `Day`, `DayOfWeek`, `DateYear` or `DateMonth` is read as your column on the Rust core
  too. It read the calendar instead, while the Python engine read your column. **Numbers move** for a strategy that reads such a column.
- `Year` and `Month` work in Python strategies on the slower Python engine too, as they do on the Rust core.
- Plainer errors: a Test whose dates lie outside the data, an `Extern` symbol that the data do not hold (the symbols it holds are
  named), and `Peak`, `Trough`, `Top` or `Ref` in a place where they do not work. `photontest quickstart` ends with the command that
  runs your changed copy.

## 0.11.0.post1

Released 2026-12-24.

- **Python 3.10 and 3.11: backtests run again.** In 0.11.0 every backtest stopped there with "f-string expression part cannot
  include a backslash". Upgrade as usual. On Python 3.12 and newer nothing changes, and no result changes anywhere.
- **Coming from 0.10.6 or older?** Everything new, the serious faults that are fixed and the known issues stand under 0.11.0 below.

## 0.11.0

Released 2026-12-24.

### Check your old results: serious faults, fixed

- **Python strategies on intraday bars: a rule with the time of day could read the day's last prices.** For example
  `C > O and Hour < 11` on hourly bars: at the first bar the whole rule, `C` too, came from the end of that day. Such a test looks far
  too good. Each bar now reads itself. What counts within a day (`SessionBar`, `RelVol`) stops and names the setting that it needs.
  - **You were affected only if all of this is true:** a strategy written in Python (scripts are right); several bars a day; no
    `timeframe` in the options or in the table's `attrs`, or a `timeframe` of `1d`; a formula with `Hour`, `Minute`, `BarDateTime`, `SessionMin`, `SessionBar`,
    `RelVol` or a `SameBar` function; and `result["core_path"]` says `python`. PhotonTest 0.10.5 has the fault too.
  - **To see it:** run the test again with 0.11.0. If its trades change, trust the new ones.
- **Python strategies that buy at the close: a stop or a target could sell on the same day, at a price from before the purchase.** A day
  opens at 98, falls to 90 and closes at 102. Bought at 102 with a 5% stop, the position was sold that same day at 96.90. An exit now
  uses only prices from after its entry; `high_since_entry`, `low_since_entry`, `mae` and `mfe` begin after it too.
  - **You were affected only if all of this is true:** a strategy written in Python with the default rules (scripts and
    `selector_mode="realtest"` are right); an entry at the close (`this_close`, `next_close` or `price_on_market="close"`); and an
    `exit_stop` or `exit_limit`, or a rule that reads one of those four. Both engines and PhotonTest 0.10.5 had the fault.
  - **To see it:** look for trades that leave on the day they were bought, by a stop or a target. The error went both ways: stops lost
    too often, targets won too often.
- **Scripts: `Symbol = SPY` without the dollar sign could trade another symbol.** With GLD, SHY and SPY in the data it bought SHY, the
  name before SPY in the alphabet, and only said that the run uses the slower engine. The check and the run now stop: "Unknown variable
  'spy'. Did you mean $SPY?" A data column with that name stays a column.
  - **You were affected only if** a script compares `Symbol` with a name that has no dollar sign and no quotes. `Symbol = $SPY` and
    `Symbol = "SPY"` were right, and so is `Symbol == SPY` in Python. PhotonTest 0.10.6 has the fault too.
    In Python, a symbol's name away from `Symbol` (`Symbol == SPY and C > SPY`) was a number too and now stops.
  - **To see it:** run the script again with 0.11.0. It stops at the place.
- **Python strategies: `$SPY` or `"SPY"` beside `Symbol` could trade another symbol or none.** `Symbol == $SPY` never traded, and with GLD,
  SHY and SPY in the data `InSet(Symbol, $GLD)` bought SHY on the Rust core. Both now mean the symbol, as `Symbol == SPY` does and as in
  a script, on both engines. A symbol that is not in the data stops the run and is named.
  - **You were affected only if** a strategy written in Python has `Symbol` beside a name with a dollar sign or in quotes. Scripts are right.

### Changed results and defaults

- **`BarTime`, `BarDate`, `DayOfWeek` and the other words for a bar's date name the moment the bar ends**, as `Hour` and `BarDateTime` do
  and as RealTest does. PhotonTest's Scan reads them as its Test does. With `BarTimes: Start` (or `bar_label="start"`) a rule on `BarTime` alone read the bar's start, and its end as
  soon as the script also used `Hour` or an `Extern(~Daily, ...)`. **Numbers move** for such intraday scripts: a rule `BarTime = 947` on
  1-minute bars now means the bar from 9:46 to 9:47. For the old trades write the time one bar later. Daily bars do not change. Bars
  stamped at their end do not change. Times stamped in another zone are read in the zone that the run declares, by `timezone` or by a
  calendar.
- **PhotonTest brings its own Rust core.** Installing PhotonTest on Python 3.12 or newer now installs the core it was built with
  (`photon-rust-core` 0.1.4). A run on another core stops and names the command that installs the right one, and
  `photontest doctor` says the same. Before, an older core ran without a word and could give other results. PhotonLive refuses
  an enable on another core and names the command; a running book goes on.
- **Each strategy's return, drawdown, Sharpe and exposure are now percentages of the money it sizes its trades from:** the
  account, or its own allocation. Dollar figures and trades do not change. `-test`, `report.html` and the Optimize table
  say "of its allocation" where that is not the account. Deposits count as neither profit nor loss. A script with
  `Compounded: False` adds its returns up in every table. Older PhotonDesk runs keep their numbers and are labelled.
- **One calculation behind every number.** The console, the CSV files, `report.html`, shared pages, Optimize, Python,
  PhotonDesk and the agent tools read the same returns, falls and trades of a run, so a word has one number everywhere.
  A weights book's sales are trades there too, closed by a target change; before, its trade list was empty.
  A trade carries its days in `entry_date` and `exit_date`; the bar numbers are in `entry_date_idx` and `exit_date_idx`.
  Deposits and withdrawals no longer count as profit or loss on shared pages, in `equity.csv` and in the app. A strategy with
  a fixed `Allocation: 50000` shows its percentages on that money; RealTest's own formulas (`S.DDPct`) and exports keep the
  account. **Numbers move** in these cases; trades, orders and dollars do not. A reference pack made earlier from a book with
  a fixed `Allocation` can fail for that reason: make it again with `photontest reference make SCRIPT --out PACK`.
- **The bar size of intraday bars is read from their times** when you do not say it (option `timeframe`, or the frame's own).
  Without it a run took every hour for a day: trades were the same, Sharpe and volatility were wrong, and only the Python engine
  said so. When the times do not make the size clear, both engines ask for it. **Numbers move** for such runs. A live book is
  not touched, and neither is a run with a clock of its own (`decision_timeframe`, a weekly strategy, a Data item, Extern on weeks):
  it runs as before and asks for the size.
- **Weekly and monthly bars: Sharpe, volatility and yearly returns count 52 weeks or 12 months a year.** They counted 252, so a weekly
  table showed a Sharpe 2.2 times too large, a monthly one up to 5.5 times, without a word. **Numbers move** for such tables; trades
  do not. A yearly interest rate on such a table is charged once a year; it was a fifth of that on weeks. A number of your own in
  `trading_days_per_year` still wins. `timeframe: 1w` and `1mo` run on the Rust core, and on
  daily bars they say what to write for a weekly strategy. A shared page counts 365 days for data that trades on weekends, as
  the run does.
- **Daily bars belong to their day.** A table of daily bars stamped at different hours (16:00 for one exchange, 17:00 for another)
  ran without a single trade and without a word: no two symbols shared a row. Such bars are now put on their days. A table with
  one hour for all, and bars inside the day, keep their times. The Python engine no longer prints "no explicit representation of
  timezones" for a table with a time zone.
- **A strategy without its own `BarSize` decides on the test's bars.** Under `Settings BarSize: Hourly` with 1-minute bars in
  Import it decided on every minute, on both engines. It decides once an hour now, as the documentation says and as a
  strategy with `BarSize: Hourly` always did: at the hour's end, filled at the next minute's open. `C[1]`, averages and
  Data items count hours. Only scripts whose Import has smaller bars than Settings change.
- **An Import without `BarSize` reads the size from the bars' times.** A minute file under `Settings BarSize: Daily` or `Hourly`
  was taken for days or hours, bar by bar. The run and `-check` say what was read and what follows: "Read as 1-minute bars; the
  strategy decides once an hour." Times that do not make the size clear stop the run and ask for `BarSize` in Import.
- **Import reads times in the `Date` column, and says which rows it leaves out.** A minute file with
  `2025-01-06 09:31:00` in `Date` and no `Time` column kept one bar a day without a word; all its bars are read now. A
  second row for the same date and symbol (the first is used), a row without a close, and a symbol of the `IncludeList`
  that the file does not have are named in the run's notes and by `-check`, which reads the file for it.
- Rust core (a fix): with data finer than the test, for example 1-minute bars under `BarSize: Hourly`, a strategy with its
  own `BarSize: Hourly` decided on every minute, and a `Daily` one did not trade when its bars ran around the clock or
  filled the declared `bars_per_session`. Both decide on whole hours and whole days now, as on the Python engine.
  A `BarSize: Daily` test on such data also decided on every minute. The Python engine, which decides once a day, runs it
  now, and the run says so; named Sessions and a declared session boundary stay on the Rust core.
  A `4-Hour`, `15-Minute` or similar test on smaller bars names that reason too, instead of the bars' start times.
- Hourly bars of US stocks stamped at their end (the last one, 16:00, holds half an hour) run under a Daily or 4-hour strategy.
  They stopped with "source intervals must not overlap". Only the last bar of a day may be shorter than the bar size.
- **`BarsHeld` counts the strategy's own bars** when the strategy is slower than its data (a Daily or 4-hour strategy on hourly bars): the
  bar the exit fills in, less the bar the entry filled in. After an entry at a close it counted the finished closes, so such a
  strategy left a day late or early. Daily strategies on daily bars, and any strategy on the data's own bars alone, do not change.
- **A resting limit or stop order waits through a break of its Session.** With a Session of 08:00-10:00 and 12:00-14:00 the Rust core
  filled it on a bar at 11:00.
- **A lunch break is no missing data.** On Tokyo or Hong Kong hours without a calendar a Daily, Weekly or Monthly strategy did not trade at
  all: every day seemed to have a hole at noon.
- **`allow_missing_bar=True` works without a written `entry_time`.** With the switch on, an entry waits for its symbol's next bar when the
  symbol has none on the next row (a stock beside crypto on a weekend, a halt). In a Python strategy that did not write
  `entry_time` as well, the switch did nothing, on both engines and without a word. The default is as before.
- **`AllowMissingBar: True` covers limit and stop orders of a strategy on larger bars** (five-minute decisions on one-minute data). Such an
  order was dropped when its first minute had no bar, although a market order there waited.
- **A run says how many entries it dropped for want of a bar.** Without that switch an entry is dropped when its symbol has no bar on the next
  row. One line now counts them, with up to three symbols and the first date, and says what to write: in the terminal, a
  script's notes, the report page and the app. It does not count a symbol that ended, one the strategy already held, an entry
  without a free slot, or a strategy that writes False. A weights target that stood only for such a missing bar is counted too.
  The Rust core has a new build for it.
- **More tables and files simply work**, the same on both engines: what `yf.download` gives (one or many symbols), dates and symbols in
  columns, symbol before date, small column names, a table without volume, and one symbol with the newest row first. A script's
  `DataFile` may be a CSV of one symbol without a Symbol column (the file's name is the symbol), and its columns may be called
  Datetime, Timestamp or Ticker. What cannot be read says the true reason and what to type: no rows, no dates, a missing
  column by name, semicolons, times with a time zone, rows out of order.
- **Dates written as numbers.** A table whose dates are 20240102 ran as a few nanoseconds of 1970: the trades were right, every
  date and yearly number was not. Such numbers are now read as days. Other numbers (seconds since 1970, row numbers) are refused
  with a sentence that says what to write.
- **Both engines say the same about your data.** On the Rust core nothing was said when a symbol's data ended before the test, or
  when the days hold another number of bars than their bar size gives (a half day, or extended hours). It is said now as on
  the Python engine, once a run, and the first three ended symbols are named.
- **A day that Yahoo's list has lost is said.** Now and then Yahoo's daily list lacks a whole day, and a backtest then left it out without
  a word. The bar this computer read before stays now until the list has the real one; every other such day stays out, and one
  sentence names the day and the symbols, in a run's notes and in live's log.
- **The first run works on a day Yahoo has lost.** On 22 December 2026 Yahoo's list had no bar for any fund, and `photontest quickstart`
  stopped. Up to three such days are now left out for all nine ETFs, and the summary and the report name them.
- **Changed values:** `S.Trades` and similar count a target strategy's closed positions (before 0). MAE and MFE are the worst
  and best point of a single trade, exit included, and `n/a` when the run did not record them. `load_yfinance` no longer returns
  today's unfinished daily bar, and with a list it stops when a symbol has no prices.
- Formulas (behaviour change): `clamp(x, lo, hi)` (and imported `Bound`) with a missing operand is missing on every path and both
  cores, as the DSL reference says. It returned a bound on the compiled Python path and the Rust core, so a target
  formula held a full position where it had no value; it now holds (no decision). `min()`/`max()` still skip a
  missing operand (documented).
- **MAE and MFE in a rule work by themselves.** `ExitRule: MAE < -0.02` read 0 for ever unless the option `track_excursions` was
  on. A script or strategy that reads them now gets them recorded; its trades change where such a rule was silent before.
- **Weights books: "at least half" of an odd window is rounded up.** `t.inverse_vol(5)` gave a part a share after two of
  five returns; it now waits for three, as its text says. The same in `t.dispersion_scale`, `t.atr_gate` and the band of
  `t.hedge`. Only the first dates of a symbol with few bars change.
- **Weights books at clock times: a decision never fills after the flat time or on the next day.** When no symbol had a
  bar between a decision and the flat time (or the close), it filled at the next open, whenever that was. It now expires
  like a day order, and the flat time or the next decision sets the position.
- **Weights books: `t.rebalance` counts the exchange's sessions.** With the run option `calendar` (`Calendar:` in a
  script), `"month_end"` and `"week_end"` are the last session of the month and the week, and a number counts sessions.
  It counted weekdays, so when Good Friday ended March the book traded in April. *Behaviour change* for a book with a
  `calendar`: the dates next to holidays move to the session before, and a number of days gives other dates (5 is no
  longer every Friday; write `"week_end"`). A book without a `calendar` trades as before, and a warning names a date that
  a holiday moved. Live follows the same option. On bars finer than a day the block is refused by name; it traded at the
  day's first bar. A symbol that has no bar on the rebalance date keeps the weight of its last bar; it was sold when it
  came back.
- **Series inputs: a value revised later no longer changes past rows.** When a series file had several stamped rows for
  one date, the newest one was used on that date's row whenever it was taken. A row now takes the newest value taken by
  the open it was last decided for (`at: open`: that day's open; `at: close`: the next session's open, so the final
  value of the evening still replaces the one taken before the close). Files with one row per date read as before.
- **Weights books: `t.leaf` uses the marks of an `@pt.column` function.** `warmup`, `inputs` and `full_history` left out
  now come from the function, as they always did in a script's `Leaf(...)`. Before, the Python book ignored them, so one
  leaf gave two results (a 200-bar average traded before it was ready). An argument you pass still wins. A book that
  left a marked warm-up out starts later now; one that relied on it being ignored passes `warmup=0`.
- **Weights books: a symbol listed late trades after its own leaf's warm-up.** It stayed out of the book until it had as
  many bars as the whole book's longest warm-up (a 500-bar volatility window of the hedge: about two years), while the
  hedge and the caps already counted it. Books with such symbols trade them earlier now, so their results change.
- RTS weights books (`DynamicSizing` with `TargetNextOpen` and `TargetThisClose`) no longer take RealTest's default
  `MaxPerTurn: 1`. It let the book trade one symbol per event, new entries and raises of held symbols alike, so the
  others waited for later events. A written `MaxPerTurn` still applies.
- Weights trees: **`t.hedge` results change where a symbol misses a bar.** A missing bar after a symbol's first now
  counts as an unchanged price, so a held symbol keeps its beta (before, its beta was 0 until a full window without
  gaps had passed, and its exposure went unhedged). The hedge also works on each event target (close and next open)
  instead of each slot; the targets are the same up to rounding.
- Rust core (a fix): a `session_close` exit still pending when the next session began (the symbol had no
  executable close after its decision) waited for that session's close; it now sells at the new session's first
  open. Plain `exit_time: "session_close"` books with such a carry-over change (rare: the decision row normally has
  a close the exit fills at).
- Rust core (a fix, look-ahead): a Weekly strategy on daily bars under the sequential selector sized its percent
  entries at the fill price when any symbol missed a day after its first bar, and at the decision close otherwise,
  so one missing bar late in the data changed entry sizes from the start of the run. It now sizes at the decision
  close in both cases (the fill price when that close is missing), as the Python engine does. Runs with a missing
  day under the sequential selector change; the RealTest selector, Daily and other clocks are unchanged.
- **Point values declared in `instrument_metadata_by_symbol` now apply on every path** (a fix). Before, the Python
  driver, the run path and the Rust spec read them only with an account model or imported economics, and refused a
  run whose declared values differed from the scalar `point_value`. Now each declared symbol takes its own value
  (a per-symbol vector when they differ) and the scalar is the value of undeclared symbols: runs that declared
  values without a scalar were refused and now run, and a run whose declared values matched the scalar is
  unchanged. An explicit scalar that differs from a declared value stays a refusal (a contradiction).
- Yahoo loader (a fix): `load_yfinance` and `load_yfinance_multiple` return daily, weekly and monthly bars with plain
  dates, like the CSV and flexdata loaders. They came back tied to the exchange's time zone, so a script that compared
  them with a plain date crashed, and the dual momentum example's month-end targets matched no date (a quiet 0%
  backtest). A `tz_localize(None, level="date")` line added as a workaround still runs. Intraday Yahoo bars keep the
  exchange time zone.
- **Script columns and weights books: look-ahead checks are now opt-in in backtests.** In backtests (and non-live
  Orders runs), `Column(...)` and `pt.weights(...)` no longer run the look-ahead checks by default (before: on by
  default, which reran a column or weights book 4 to 5 times). Pass `causal_check="on"` on the `Column(...)` item
  (RTS: `causal_check = "on"`) or `pt.weights(..., causal_check="on")` to run the look-ahead checks in a backtest.
  Because the check is off by default in backtests, a weights book's fold now keeps only the node outputs the run
  reads unless the check is on. Learn audits check columns by default.
  In live and paper trading the checks are always on. First activation checks the book before order cleanup.
  Activation refuses explicit `causal_check="off"`. Weights books run a quick cut check each step and a full
  check daily in a child process. `docs/guides/COLUMNS_AND_LEARN.md`
  section 6, `docs/guides/WEIGHT_BOOKS.md` sections 3 and 5.
- **`pt.run_backtest` and `pt.run_rts` are the documented names** for running a strategy and a script;
  `run_backtest_advanced_fast` still works. **Behaviour change:** `run_rts` refuses engine options it does not know in
  every mode. A `start_date` or `end_date` that no formula reads now gives a warning.

### Known issues

- Scripts that sell a part of a position (`ExitQty`, `ExitLimitQty`, `ExitStopQty`) round that part down. RealTest rounds to the nearest
  lot. When half of one share is due, nothing is sold, so the last share stays and keeps its place in `MaxPositions`. The result can
  look much too good: in one test book the profit was 45,224 instead of 29,049. To see it, look for positions sold in parts whose last
  trade is a single share that leaves by `ExitRule`. Earlier versions do the same. A later version fixes it. Until then add half a lot,
  for example `ExitLimitQty: Shares / 2 + 0.5`, and remove it when the changelog says that this is fixed.
- A position bought during the day by a limit or stop order, with an `ExitStop` or an `ExitLimit`: on the day of the purchase the stop
  is often not used, or the target is booked although the price reached the stop first. Single trades, holding times and drawdowns can
  be wrong; the wider the stop, the smaller the effect. There is no way around it. Entries at the open or at the close are not affected.
  A later version fixes it.
- When places in the book are limited (`MaxPositions` or a limit on exposure), a symbol that has no bar on the next day is passed over
  and the next candidate is bought. Nobody could know that the evening before, so the test looks ahead. It needs symbols with missing
  days, for example halted small stocks. There is no way around it. The orders for the next day are right.
- `QtyType: Percent` without a `Quantity` line buys about 2,000 times the account instead of 100 % of it. Write the line, for example
  `Quantity: 100`.
- The first line of a block without its colon is dropped without a word: `Side Short` right under `Strategy:` gives a long strategy,
  `MaxPositions 1` right under `StatsGroup:` gives no limit, and `-check` says ok. Check that the first line of each block has its
  colon.
- Two `Using:` lines in one `StatsGroup`: only the last one counts, so `MaxPositions` and the other limits miss the strategies of the
  first. Write all names on one line: `Using: A, B, D`.
- `Combined(Shares = 0)` in a rule is always true, and so is `Extern(@Other, ...)` when the part before `Shares = 0` has brackets of its
  own. Write one plain test for each strategy: `Extern(@A, Shares = 0) and Extern(@B, Shares = 0)`.
- A strategy with `DynamicSizing: True` and no `MaxPerTurn` line buys or raises only one symbol per bar; RealTest has no such limit.
  Write `MaxPerTurn: 0`. `MaxPositions` and `AllowNoVolume: False` do nothing in such a strategy, and nothing says so. Limit the number
  of positions by the size: `Quantity: IF(MyRank <= 2, 20, 0)`, with `MyRank: #Rank C` (your own ranking) in the `Data` section.
- About 35 indicators, among them `CCI`, `Stoc`, `WillR`, `HMA`, `BBPct` and `TR`, count the empty rows of a symbol that has no bar on
  some days, for example a stock beside a coin that also trades at weekends. A rule on SPY then went from 33 trades to 0. Test symbols
  with different trading days in separate runs. `MA`, `EMA`, `RSI`, `ATR`, `StdDev` and `Highest` are not affected.
- Walk-forward of an imported script: net profit, Sharpe and drawdown of an unseen window also count the warm-up days before it (one
  profit was shown as 12,003 instead of 2,628). The return of each window (`oos_return`) and its account curve (`oos_equity`) are right:
  use those.
- Walk-forward warms up 60 bars, so a 200-day average is computed from fewer days and another rule is tested. In Python, pass
  `warmup_bars=200`, or your longest look-back, and keep the anchored training window (the default). In the optimiser of PhotonDesk the
  field is "Warmup bars", in the agent tools `warmup_bars`.
- PhotonDesk: dates or settings that you delete from the text of a portfolio script still apply to its next run. Create a new portfolio
  with the same text.
- A stop or limit exactly at a bar's high or low can be missed. The order then fills on a later bar or not at all. Earlier versions do
  the same. A later version fixes it.
- The Python engine ignores the cash paid for a delisted stock (`delist_price`) and warns; the Rust core, the default, pays it.
- A stop or limit exit inside a bar does not free its slot for a `ThisClose` entry on the same bar. When `MaxPositions` of the strategy
  or its StatsGroup is reached, that entry is skipped; RealTest takes it. This happens in every script and in Python runs with
  `selector_mode` or `allocator_mode: "realtest"`, on both engines. To see it, run with `include_refused_entries: true`: the skipped entry
  is listed with `max_positions` and is not among the trades. Entries at the next open are not affected, and one more position in `MaxPositions` also takes the entry.

### New

- **`photontest robust` asks more of a result, most of it without another run.** New answers: *The same holdings, later* (what the
  closing holdings make 1 to 63 days later) and, for a script that names `EndOfMonth` or `EndOfWeek`, *Another day of the month or
  week*. Nearby settings are also read in two halves: what the best of the first half made in the second. *Market exposure*
  shows the benchmark held at the script's average net exposure and both in the benchmark's five deepest falls. New lines:
  without the best symbol, without the best year, the longest wait for a new high, and how often the account is bought and sold.
- **Why a run is slow, in plain words.** When the Python engine runs instead of the Rust core, the command line, Python and
  PhotonDesk say why with the name from your formula: "This run uses the slower Python engine: BBMid is not in the fast engine
  yet." PhotonDesk shows it beside the running clock. The first such run of an install says that it prepares itself once, about
  5 to 15 minutes. A misspelled name is only an error now. Five examples that ran on the Python engine run on the Rust core.
- **PhotonDesk: small strategies are visible beside the account.** With two or more strategies the overview chart has a switch,
  Strategies: As traded or Same risk. Same risk starts each one at the account's money and multiplies its returns (10 times at
  most) until it moves as much as the account; the legend names the multiple. Only the picture changes, and the choice is
  remembered. The account's line is thicker than its strategies.
- **`-test` prints SPY, bought and held, under your result** when the prices hold SPY.
- **`photontest quickstart --leverage 1`.** The Classic ETF Portfolio runs at Leverage 1.5, and articles often quote it at 1.
  The option runs the book at 1, 1.5 or 2 and writes a report of its own. Every quickstart report and the terminal summary now
  show both settings: 11.7% a year with a 17.3% worst drop at 1.5, 8.2% and 11.6% at 1 (prices to 2026-12-17).
- **A misspelled name gets a suggestion:** `Unknown variable 'barshedl'. Did you mean barsheld?`
- **`photontest -check` names a rule that reads a later bar**, such as `C[-1]`, with its place. Only the test itself refused it.
- **What PhotonTest adds to RealTest is no warning any more.** `Calendar: NYSE` or `AccountType: Cash` used to be yellow in the
  editor. `photontest -check --realtest` still lists every addition.
- **`photontest robust SCRIPT`** (`pt.robust`, agent tool `robustness_report`) asks five questions about one result: nearby
  settings, higher costs, without the best trades, resampled days, and what the market did. Each answer has its numbers,
  how they were made and, where the data give a reason, what to look at closer.
- **`photontest signal SCRIPT`** (`pt.signal`, agent tool `signal_report`) shows what prices did after a formula: by rank for a
  `SetupScore`, against other days for an `EntrySetup`. Entries are priced as the script would get them, errors allow for
  overlapping outcomes, and a formula that reads later bars is refused.
- **PhotonTest counts your tries.** A script's tests are counted across versions, and a result says how many there were.
  **Behaviour change:** the count line replaces the deflated Sharpe ratio (DSR) in the script output.
- **Set days aside.** `--holdout-start DATE` keeps the newest days out of every test, optimize and report of a script until
  you open them once with a reason (`--open-holdout "why"`).
- **Free Yahoo prices in any script.** `DataSource: Yahoo` with an `IncludeList` in the script, or
  `--data yahoo:SPY,QQQ` on the command line, for agents and as PhotonDesk's default data. Daily prices, adjusted for
  splits and dividends. They are saved after the first download and refreshed after a new market close; a shorter
  answer from Yahoo never replaces saved prices. A symbol Yahoo does not know stops the run, and the run names symbols
  whose last close is not published yet. `load_yfinance` also takes a list of symbols, and an end date alone loads the
  history up to it. `photontest reference make` refuses Yahoo prices: save them to a file first.
- **Yahoo's missing last close is filled.** On some mornings Yahoo's daily list lacks yesterday's close, although its quote has it.
  Tests, order sheets and live now take it from the quote when the quote is of that session, and say so. Before, the last day was
  missing until Yahoo listed it.
- **`photontest data check FILE`** (or a script, or `yahoo:SPY,QQQ`; also `pt.data_check`, the app's Quality tab and an agent tool)
  says in plain words what looks wrong in your prices: impossible or repeated bars, one odd bar, a split left in, prices that end
  early, missing days and bars, empty cells, a long list in which hardly any symbol ever ended. It changes nothing.
- **Optimize shows its answer.** `-optimize` says how many tests it will run, prints the 10 best and writes every test
  to `trials.csv`; PhotonDesk and the agent tools show the same table, with the score column also when the script
  defines it itself. Data with a time zone works. **Behaviour change:** a script that never uses `{x}` now varies every
  parameter that has several values; with nothing to vary it stops and says how.
- **Test and Scan output.** `-test` prints each year, and `-test --output DIR` adds `report.html`. Money outside the
  strategies is one line, not a strategy, also in `summary.csv`. Scan accepts Data names such as `Rsi2`. Result files
  never replace a file the run read; they get a name that starts with `photontest_` instead.
- **Order sheets (`-orders`).**
  - A book that trades at the close now gets a sheet. It is marked INCOMPLETE, lists what needs that close, and gets no
    broker CSV.
  - Sheets run on the Rust core, so the first one no longer waits for a compile. If Rust cannot run the script, the
    Python engine writes the sheet and says why.
  - A sheet made from old prices says so and gets no broker CSV. PhotonTest can tell with Yahoo prices and with a
    `Calendar` in the script.
  - Symbols that are not US stocks or ETFs are refused, NYSE holidays are skipped (with your own price file: those of
    the script's `Calendar`), and a sheet never replaces a file the script reads. Class shares such as BRK-B get the
    right broker symbol.
  - Sales of a target strategy say (Target). The percentage beside an entry follows the account's value when the size
    follows the account.
- **Order sheets say what they assume.** The first lines name a passed open, old prices, open decisions, an entry limit the
  broker does not know (also one that strategies share), and symbols that are no US stock or ETF; then there is no broker file.
  The sheet ends with the simulated account it sizes on and the net per symbol. No export replaces a file the script reads.
- **`photontest evening`: tomorrow's orders from what your broker really shows.** For people who place their orders by hand. One
  command asks one question for all your scripts, "What does your broker show now?", and writes the orders for the next open. It
  handles partial fills, forgotten orders, missed evenings, splits, dividends and halted stocks, and says what it cannot follow.
- **Order sheets: only one of two exits may fill.** A stop and a target for the same shares now say that they must be entered as
  one OCO order. A template without a column for a price or a link its orders need gets no broker file, and the sheet says which:
  the Chartist template is such a case when the sheet has a stop. A symbol whose prices ended while the book held it is named.
  Limit and stop entries without an exit stop or target get their sheet from the fast core.
- **One check before every run.** `-test`, `-optimize`, `-scan` and `-orders` start with what `-check` prints: all misspelled
  names at once, with their lines. The check asks the engine which names exist, so it is never stricter than a run.
- **How much money fits?** The sixth answer of `photontest robust` says at which account size the script's own orders become a
  noticeable part of what a symbol usually trades in a day, and which symbol is full first.
- **`pt.write_report(result, "results")`** writes the page and tables of a script Test for a run of Python strategies.
- **`AccountType: Cash` for scripts** (a PhotonTest addition): the account never borrows to buy. A buy that costs more than the
  free cash is cut to what the cash pays for. Without the line a script may borrow, as before.
- **Rule exits during the day, the closing auction at the close.** The engine option `flatten_exit:
  "session_close"` beside `flatten_bars_before_close: k` (Rust core; the Python engine refuses it by name) sends what
  is still held when the bar k bars before the close ends through the `session_close` route instead of the window's
  market exits: before close - 11:30 at the session close (the `close_auction` print when the data has it; live a
  MOC), until close - 3:00 at the next bar's open. A decision bar at or after close - 3:00 is refused, full and half
  days. Rule exits, stops and limits act until the closing exit is pending (live cancels the stop or limit when the
  MOC goes). Live: a PhotonOMS equities book with auction orders on the Rust core; exit stops and limits are refused
  only when sleeves share symbols, and a MOC decision needs 2 grid events before the MOC send deadline. Example: `examples/intraday/breakout_auction_close.py`. `"next_open"` (the default)
  is unchanged.
- **Optimize** ranks settings that never lost first (JSON says `"no losses"`), and the smallest average loss first. It names
  strategy and symbol, counts the closed positions of target strategies, and a parameter may be called `NetProfit`.
- **Scan knows the names a Test knows**: calendar names, the bar counter, session prices and `Symbol = $SPY`. `Date` and
  `Hour` inside the `Data:` section still work only in a Test.
- **New warning about week, month, quarter and year ends.** `-check` and the run notes warn when a daily script reads them
  without a `Calendar`.
- **PhotonDesk.** Script runs have a trade chart and "Why?", which explains why a trade was taken. Sweeps with even steps
  keep whole numbers whole.
- **PhotonDesk's first start.** It opens on working examples and your own scripts folder. Get free daily prices on the
  Data page. Optimize, Scan and Orders are buttons. Adding a folder twice no longer locks the database. With the Rust
  core there is no engine compile at the start, and a run that falls back to the Python engine says so at once. A Desk
  started again on the same `--port` works at once; before, a page kept by the browser could get 403 for every call.
- **PhotonDesk: six result tabs** (Overview, Trades, Strategies, Periods, Robustness, Runs); old links still work. SPY shows
  beside the key numbers when the data or the saved Yahoo prices hold it. New pages for the Robustness and Signal reports, and
  a line under the key numbers: tries, days set aside, best five trades, costs. "Why?" shows both rules and what the trade cost.
- **PhotonDesk keeps your running tests.** A second Desk on a busy port says so and stops before it touches the first one's
  runs, and two Desks on two ports can share one data folder. After Get Prices, a symbol that is a day behind is named.
- **PhotonDesk keeps very large runs.** An hourly run near the size limit is saved with daily values for its curves, a larger one
  without some parts, and the page says so; the key numbers always come from every bar. Before, such a run ended without a result.
- **Claude Code plugin and agent skill.** `/plugin marketplace add photon-research/photontest`, then
  `/plugin install photontest@photon-research`, adds the backtesting skill and the MCP server together.
- **Agent tools:** the files a script names must lie in the allowed folders too. An agent prepares a share page and publishes it only
  when the server was started with `--enable-sharing`. `sk(...)` in a script takes scikit-learn models or classes of your own
  trusted module, nothing else. Their HTML report is now the page that `-test --output` writes.
- **Agent tools (MCP).**
  - Regime analysis, trade patterns and `describe_dataset` work again.
  - **Behaviour change:** Monte Carlo resamples returns by default (`method="shuffle"` for the trade order), and no
    longer counts deposits and withdrawals as gains or losses.
  - Target strategies show their fills and turnover, and an Optimize run through PhotonDesk returns its ranked table.
  - A data path given to a tool must be inside the allowed folders, also when PhotonDesk is open.
  - The documented setup is now `photontest mcp --profile rts`.
- **Weights books on a part of the account.** `pt.weights("Core", BOOK, weight=0.45)` trades a book on 45 % of the
  account, beside your other strategies; `pt.latest_weights` and the live log show the weights after it. In a script, a
  StatsGroup `Budget: 45` now works on a strategy with `Weights` (or `TargetNextOpen` and `TargetThisClose`) and gives the
  same fills. It was refused with "no explicit Quantity to scale". See the
  [reference](docs/reference/WEIGHT_BOOKS_REFERENCE.md#4-the-sleeve).
- **Weights books on minute bars: decision times.** `slot=t.times("09:31", "every 5m 09:35-11:15", flat="11:20")` says when
  a part trades and when it is flat, and `bars.tf("5m", fn)` or `bars.tf("1d", fn)` reads the last finished coarser bar or
  day in a leaf or any column. In a script: `Slot: Times("09:31", "every 5m 09:35-11:15", flat = "11:20")` in a
  `Node:`, and `photontest -check` names a time that cannot work. MCP's
  `list_columns` and `t.describe` show the times of each part. Start with the guide
  ([a part that trades during the day](docs/guides/WEIGHT_BOOKS.md#a-part-that-trades-during-the-day)) and
  `examples/weight_books/opening_book.py`. Backtests only for now
  ([reference](docs/reference/WEIGHT_BOOKS_REFERENCE.md#decision-times-books-on-minute-bars)). *Behaviour change:* the
  `day` and `overnight` slots on bars finer than a day are refused; they silently traded at every bar's open and close.
- **Scripts: `Weights: Core` trades a `Node:`.** One strategy field in place of four (`DynamicSizing`, `QtyType`,
  `TargetNextOpen`, `TargetThisClose`), whatever the Node's slot. The four lines still work and give the same fills.
- **Weights books: pass the book you built.** `pt.weights("Core", t.book(...))` takes the book itself, with no trusted
  module and no environment variable, and returns one object that a run takes beside your other strategies:
  `pt.run_backtest_advanced_fast([core, dip], data)`. Its columns travel with it. `strategies, columns = pt.weights(...)`
  and `"module:NAME"` work as before, and `"module:NAME"` may now name a plain `t.book(...)`.
- **`pt.latest_weights(core, data)`: what to hold next.** One row per symbol with the weights after the last close and
  after the next open, from the same computation as a run.
- **Weights books: parts weighted by risk.** `combine=t.inverse_vol(60)` (`InverseVol` in a script) gives each part of a
  node a share by one over its volatility; the parts' weights are their risk budgets.
- **Weights books: rebalance dates.** `t.rebalance("month_end")`, `"week_end"` or a number of sessions (`Rebalance` in a
  script) takes a node's weights on those dates only and keeps the shares in between, also in a node with a `weight`
  (`weight=0.7`). Costs, other nodes and rules strategies beside it still cause small corrections; the
  [reference](docs/reference/WEIGHT_BOOKS_REFERENCE.md#node-overlays) says how to avoid them.
- **New run option `check_columns`.** `True` runs the look-ahead check of every script column and weights book of a
  backtest that does not set `causal_check` itself, so a book written only in a script (`Node:` sections) can be
  checked without Python.
- Weights books: `DynamicSizing` (target-mode) scripts run as script parts, such as `examples/rts/books/complete_demo.rts`
  (target owners beside rules sleeves), formula targets with `TargetNextOpen` and `TargetThisClose`, and weights
  scripts whose strategy changes how their Nodes trade (costs, caps, `MaxPerTurn`, drift bands, other strategies).
  Their next-open target is planned in the dry-run open at the decision close, as in their own run. Only a pure
  weights script still nests as its Nodes; a model one may not hold `Script(...)` parts in its own Nodes.
- Weights books: a whole RTS script as a part of a book (`Script("file.rts", Name = value)` as the only part of a
  `Node:`, `t.script(...)` in Python). The script runs as a model on its own capital on the book's daily bars (Rust
  core) and adds its weights after each close and next open: its holdings valued at the decision close over its own
  equity, the next open from a dry run priced at that close. It reads the book data's columns its own Columns
  declare as inputs and, with `Dividends: True`, the dividend column. Its Include and list files are embedded in the book's
  spec; the book's look-ahead check covers it; `-check` refuses what a script part cannot hold by name and warns once
  when its stops or limits would act only at an event (`docs/RTS_LANGUAGE.md`, "Scripts as parts"). A script that
  is a weights book itself nests as its Nodes (`<part>__<node>`, times the part's weight) instead of running, at any
  depth; its own strategy settings are refused by name. Paths in the spec are relative to the Node's file, an
  `Import` section in an `Include` file is refused, and live and paper refuse a script part without a `StartDate`
  inside the history.
- Weights trees: library blocks `gross_cap`, `scale`, `weekday_scale`, `vol_ratio`, `dispersion_scale`, `atr_gate`
  (node overlays), `symbol_caps`, `pair_netting`, `min_change`, `event_window`, `stress_scale`, `drawdown_ladder`
  (event overlays) and the helper `to_slots`; `priority(tiers=...)`, `interval_cap(separate=True)` and
  `hedge(threshold, side, vol_lookbacks, vol_weights)`; a combiner that names `bars` gets the bars. Each block, now
  `vol_target`, `drawdown_brake` and `priority` too, refuses invalid input by name (`lookback=1`, `limit=0` and
  negative budgets were accepted before), also for a value a sweep passes at run time. A `Node:` block value may be a
  mapping (`margin = {"SPY": 0.5}`): the reader no longer drops it as a brace comment. See
  `docs/guides/WEIGHT_BOOKS.md` section 2.
- **Real daily bars beside minute bars, on the Rust core and live.** `tf_data: {"1d": daily_frame}` on an intraday
  run feeds `Daily(x)` at lag 1 or more from the supplied rows (with their own history before the first minute bar,
  and their extra columns, `Daily(AtrZ)`); `Daily(x, 0)` stays built from the minutes. The Rust core now runs the
  plain form (one Daily frame with exactly the run's symbols and no strategy, Session or Data clock) with the Python
  engine's result; it fell back to Python before. Live and paper read the daily input
  from a file the data job writes, `portfolio_options.tf_data: {"1d": {"data_source": "/absolute/path"}}`, at each
  event; a symbol without the previous session's row is reported `symbol_data_stale` and enters nothing from
  `Daily()`. See `docs/reference/MIXED_TIMEFRAME_BACKTESTS.md`, "A daily input beside minute bars".
- **Weights books: parallel leaves.** The run option (and live `portfolio_options`) `fold_workers: N` forks N worker
  processes for a weights fold's leaves; the parent keeps the combiners, overlays, holds, script parts and event
  overlays, so the numbers equal the serial fold's bit for bit. Backtests, Orders runs, the look-ahead check's reruns
  and live steps use it; the live daily check's child folds serially. Linux with the fork start method only
  (elsewhere serial, one log line). A dead worker or a leaf stalled for 120 s finishes the fold serially with one
  warning, and the process's later folds are serial at once (live: Warning `weights_fold_serial`, digest only);
  workers die at the fold's end and at a live step's bound. Default 1 (today's serial fold). `docs/guides/WEIGHT_BOOKS.md`, "Parallel leaves".
- **New guide: [Scripts on one page](docs/guides/SCRIPTS_ON_ONE_PAGE.md)**: one complete script, the words used most, when orders
  fill, sizes, and the five mistakes the check finds most. A misspelled section (`Stratgy:`) is named with its line, and a
  script that holds only a Benchmark runs.
- **A lesson notebook: find the look-ahead.** `examples/notebooks/look_ahead.ipynb` runs one seasonal rule twice on random prices. The
  version whose averages include later years wins on all 100 sets of prices; the clean one does not. It ends with a test
  that catches the mistake and an exercise.
- **Docs: RealTest-style scripts.** `docs/PHOTONTEST_AND_REALTEST.md` now lists what PhotonTest reads, its additions,
  its own rules and what it does not support, without describing RealTest's own behaviour. The docs and import
  messages no longer cite RealTest build numbers. The guide to comparing against a RealTest install and the
  per-rule comparison pages left the public docs. Import messages that changed wording: `&`/`|`, `DaysHeld` and
  other parse errors, `AccountType: Cash`, `RiskFreeRate`, `RandomSeed`, TestScan statistics and a few refusals.
- **New page: [move a weight book from another framework](docs/guides/WEIGHT_BOOK_PORTING.md).** A complete example with a
  long and a short group, a regime switch, a volatility target, inverse volatility, monthly and daily parts and a part
  that trades during the day. It says which block does what, where you write a function yourself, what inverse
  volatility ignores, what minute books refuse and what can trade on paper.
- **Weight books guide: scripts and live setup.** The guide shows its daily book as a complete script, how a script book goes
  live and what a new account buys first; the reference shows what the daily panel file must look like. The
  recipe that copies a script's tree into a module prints Python now; the JSON it printed did not load with a `false`
  or `null` in it. The tree carries the strategy's `Budget`, so the book on paper has the size it has in the script.
- **The weight books guide is one page now**, with a table that says which form of weights you need, a separate
  [reference](docs/reference/WEIGHT_BOOKS_REFERENCE.md) and [recipes](docs/guides/WEIGHT_BOOK_RECIPES.md) for Kelly
  sizing, a rolling Sharpe weight, a value-at-risk cap and a beta target.
- **Docs.** New pages: supported platforms, "Can I trade my style with this?", and "Which way should I use?" with a
  glossary. Old internal pages left the public docs.

### Live trading

- **Live: the yes to a deploy is for the preview it answers, on every account.** For a JSON or Python book on an account live
  trades itself (Alpaca, Binance), `deploy ... --yes` did not compare the account with the report: an order that came in
  between was cancelled, and a position that had grown was sold whole. Now such a deploy, rollback or history repair is
  refused before anything is sent, and the refusal names the order or holding that differs. Scripts and PhotonOMS books had
  this already. A program that calls the API sends `preview_digest` with its `confirm: true`; the refusal says how.
- **Live: `deploy ID --yes` confirms the report you read, scripts included.** It used to fetch a new one and apply that at
  once, and a script needed a longer command. Now the command line keeps the report `deploy ID` or `rollback ID` showed, for
  half an hour and one yes. When something changed since, it shows the new report and stops. A `--yes` without a report shows
  one and stops too, so a job that ran `--yes` alone needs the command without it first.
- **Live: a strategy that shorts on a long-only PhotonOMS book is refused by name.** With `allow_short: false` on the book,
  PhotonOMS refused the first order or stop that could make it short, in the middle of an event. `validate`, the first
  enable and a deploy now name the book, the strategy and what to change. A weights strategy gets a warning. A deployment
  that already runs goes on, with `short_not_allowed` in its status.
- **The last lot of a shared coin is sold.** When one of several strategies left a coin, computer rounding could make its
  close one lot too small (12.85 - 12.5 = 0.34999999999999964, sold as 0.349). The lot left could never be sold, and another
  strategy's stop grew over the whole position. A size only float noise below a whole lot now goes to the broker as that lot.
- **A strategy with a stop and its own symbols list keeps what it bought.** The stop is set after the fill. The next event,
  or a disable before it, looked for it in the older plan only, took it for missing, cancelled it and sold the position at
  market. Now live knows this stop too, and sets it again if it is really gone. Strategies without a symbols list were not
  affected.
- **After a dividend a daily book decides as a new backtest does.** Yahoo lowers its whole history on an ex-date, and live kept the
  prices it had stored. At the first event after it the stored bars and the open positions of a book of market orders move to
  Yahoo's new scale. A book with stops, targets or limits keeps its stored prices, and `validate` and `deploy` say so.
- **Previews, restarts and deploys run on the book's own engine core.** The preview of a book on the Rust core
  now runs on Rust, so it shows what the next event decides; before, it ran on Python, and a book only Rust can run
  (`ValueWhen`, event-timed targets) had no preview. A restart from the cycle log and a deploy right after a restart
  replay each logged event on the core that decided it. If the installed Rust core cannot replay an event, Python's
  answer still counts when it is exactly the logged one; else the book halts as before (`engine_core_mismatch`).
- **Books with many Library items step and restart much faster.** A stop or target priced from the fill reads a few
  Library items; live now prepares only those and what they read, with the same values, not the whole Library. On an
  hourly book of 520 symbols and 131 items a restart from the cycle log took 20 seconds per event, before 240.
- **Live: an exit that is due goes at every event until a fill proves it.** An exit that was refused, filled in part,
  missed its event or died with the process was sent again at most once, and never when another strategy held the same
  symbol: its shares stayed at the broker as `unowned_position` or `model_broker_drift`, and the other strategy could
  take them over. The book now keeps one record of due exits, by strategy and shares, through restarts and deploys. The
  other strategy keeps its own shares, on the same or the opposite side. `exit_unfilled` says how many shares, of which
  strategy and since when, and pages as `exit_overdue` once two events and ten minutes could not close them.
- **Live: a stop that filled is not placed again beside another strategy in the same symbol.** At the next event live took it
  for missing and placed it again on the shares of the other strategy. With the price still through the stop, the other
  strategy's shares were sold too.
- **Live: a position keeps its stop while an event cancels resting entries.** Entries that rest on a position's exit side
  make its stop a plain order. Every event cancels those entries first, and the protection pass then swapped the stop for a
  reduce-only one at the same price, the old one first: seconds without a stop, once per event. The working stop now
  stays; the event's own protection decides again once its new entries are known.
- **Live: a flip at the close that is too large for the PhotonOMS book's size limit still sells the old side.** An order that
  turns a position round and is refused with `limit_exceeded` (`max_position_notional`, `max_order_notional`) now sends its
  exit alone, as after a refused short. The old position stayed until the next event.
- **Live: after a deploy the book knows the orders it has sent since.** When a deploy took the book over from its real
  holdings, orders of the events before the version's first new bar were not found: shares the next close event bought
  read as an unexplained split the morning after (`corporate_action_unexplained`) and stayed frozen, and an exit it
  sent did not count as tried. The opening now carries the broker's holdings and the last order recorded before it:
  every later one is the book's own, whenever its event was due, also through a restart. A first version that lost its
  cycle log no longer counts an older sale twice.
- **Live: a held symbol that is frozen pages.** When the price source restates a held symbol's stored bars, or sends no bar
  for five sessions, no exit goes from it. That was only a warning (`bar_restated`, `symbol_data_stale`);
  `frozen_symbol_held` now pages with the shares, their owners and whether a stop works at the broker.
- **Live: every day in money.** The daily report writes one line and one small file per book and day: what live made, what the
  backtest made on the same bars, the gap, and what made it (carried over, size, missed fills, fill price, costs, unexplained).
  A day reads OK, Look or Act. PhotonDesk opens a deployment on the new **Today** tab with it; the digest starts with the same
  sentence, `GET /deployments/{id}/days` serves the files, and agents have `get_day_report`. Daily books of US stocks and ETFs are
  compared; other books show their live side. The limit for the gap is `notifications.digest.gap_limit_bps` (default 20).
- **Live: the account's value over time** (`GET /deployments/{id}/equity`), from the snapshots the daemon stores anyway.
- **Live: the kill switch says what it does.** It stops scheduled exits too, so open positions stay open under their protective
  stops; the dialog and the guide say so. To get out, flatten as well.
- **Live: a book's first fills on a Friday are in Friday's report.** On direct brokers the first report could miss them.
- **Live: a weights book is written once.** A portfolio function returns `pt.weights(...)` as it is, and the deployment
  takes the strategies, columns and parameters from it; the config no longer lists the columns. Before, a parameter set
  in Python did not reach live unless it was copied into the config by hand. A config that lists the columns keeps
  working and keeps its version; columns given in both places are refused by name.
- **Faster live minute events.** One event of an intraday book asked the exchange calendar for the same sessions about
  ten times, 1.3 to 2.8 s in all. The answer is now kept.
- **Live: an `at: open` series works across an exchange holiday.** A daily deployment without
  `portfolio_options.calendar` looked for a value dated on the holiday and bought nothing on the next session. A US
  equities deployment with such a series now uses the `XNYS` calendar when it names none.
- **Live: a Python weights book that reads a script from disk is refused at a deploy.** A module that builds
  `t.script(...)` was archived without the `.rts` file, so an edited script would have traded without approval. The
  deploy now names the file and the way out (`Node:` sections with `t.from_rts`, whose tree holds the script's text).
- **Live: a close-entry book's scheduled exits go at an open without market data.** When the panel lacked the previous
  session at the open (`market_data_incomplete`), the engine did not step, so a position held only overnight stayed
  through the day. The open now steps on the forming bars the previous close event decided on. It stays reduce-only: the
  exits due at that open go, no entry is sent, and the fault is reported as before. The stepped row keeps its forming
  bar until the next repin (cycle record key `forming_symbols`, on such events only). After a restart since that close
  the open holds, as before. Events with their data are unchanged.
- **Live: a weights sleeve's day part exits at a close without market data.** With no forming bar for the book
  (`close_event_no_forming_bar`, `market_data_incomplete`) the close event sent nothing and the day part stayed
  overnight. The close now steps on the last stored bar with the weights fold taken as failed: only the weights owners'
  exits go, down to their continuing book. No entry is sent, and rules sleeves in the same book hold as before.
- **Live events look up the venue session once a day.** Every order of an event resolved the venue calendar again
  (about 60 ms each). The daemon now keeps the sessions it resolved (up to 1,024 days, half days and holidays
  included). Orders and deadlines are the same.
- **Live: a plan's order timeline is written in one commit.** Every order of a plan committed its own timeline row
  between the decision and the send. The decision rows now go into the store in one transaction, after the plan itself
  is committed and before the first order goes. The recorded rows are the same.
- **Live daily report: it runs on the core that decided the day.** The report replayed and re-ran every book on the
  Python core, so the report of a book with `target_events` (a weights sleeve, for example) failed. It now uses the
  core each event logged (Rust by default). A book stepped on Python reports as before.
- **Live: a daily look-ahead check that could not run is no longer kept as a leak.** When a rerun of a weights book
  failed inside the daily check (for example out of memory), its owner became reduce-only until a later check passed.
  Now the last result stands, with `weights_check_missed`, as `docs/guides/WEIGHT_BOOKS.md` section 8 says.
- **Live: no false `target_fifo_unreconciled` when a target position reverses at the open.** The warning compared
  the closed side's lots with an owner that is flat until its new side fills. Lots and orders are unchanged.
- **Live: a restart between the open fills and the close event keeps a target owner's lots.** The close event replaced
  the lots of a symbol that had filled at the last close with the engine's older ones, and reported
  `target_fifo_unreconciled` until the owner closed. Orders and quantities were not affected.
- **Live: an `.rts` script runs as it is.** A daily script of US stocks and ETFs that buys and sells at the open can be deployed
  by its file: `portfolio_path: /path/to/book.rts`. PhotonLive steps the same engine as the test, names each feature it cannot trade
  yet with its line, and starts only after you have read what it may buy. A script without `AccountType` may start when its test
  never borrowed: it is run both ways, and where the orders differ, day and symbol are named.
- **Live: "Paper trade this" in PhotonDesk** (also `photontest-live paper SCRIPT` and an agent tool) checks a tested script against
  your paper account and creates its deployment, not started. `configs/paper.yaml` replaces `configs/alpaca_paper.yaml`.
- **Live: Halt never waits for another book.** While one book was being started, Halt, disable, flatten and account reads of every
  other book on the same daemon waited until it was ready. They answer at once now. A kill switch, a disable or a halt that comes
  while a book prepares ends that start before it trades.
- **Live: paper or live is checked against the account.** A deployment marked `paper` whose keys belong to a real-money account is
  refused at its next enable, never while it runs. The mark can be corrected in the configuration without a new deployment. A
  daemon without a token answers only its own computer, and a token is never sent over plain http to a public address.
- **Live: a daemon that is busy starting a book** answers with one sentence instead of errors, and each event's helper thread closes
  its database connection (before, two files stayed open per event until the daemon stopped).
- **Live: a moved stop that is already through the market closes its position at once.** When an event moved a stop and
  the venue refused the new one as already triggered, the position was closed only after the event's other orders: more
  than three minutes without a stop on a book of many symbols. The close now goes first. A close that fills in part has
  the rest closed before the entries too. Alpaca's refusal of such a stop ("stop price must be less than current
  price") now counts as triggered as well (before: the position stayed open without a stop), and before the open the
  close goes into the opening auction. `photontest_live/README.md`, `stop_through_market`
- **Live: the second part of an emergency close is booked at its own price.** A close that filled in two parts, seen by two
  events, booked the second part at the average price of the whole order.
- **Live: today's volume before the close is a full-day estimate.** A daily stock book that decides before the close
  now reads the forming day's `V` as an estimate of the full day's volume (before: the volume traded so far, about 40%
  low at 15:45 New York). The estimate divides by the share of the day the stock has usually traded by that minute.
  Finished days, crypto, futures and backtests are unchanged. The log names one stock's traded and
  estimated volume per read. `photontest_live/README.md`
- **Live: the bars of each close decision are kept.** `close_bars/<deployment_id>/<session>.parquet` in the daemon's data
  folder holds the forming bars a close-entry book decided on, for the last 60 sessions.
- **Live: a large book needs far less memory and time per event.** Each event prepared the book's Library items two
  extra times and dropped the result, and a restart kept the opening's bars in memory twice while it warmed. On a
  517-symbol hourly book a restart plus one event now peaks at 5.4 GB (before: 10.2) and takes half the time. Orders
  are unchanged.
- **Live: a book that reads its previous exit levels or trade values can be deployed over held positions.** The saved
  state now carries each held position's `PrevExitStop`/`PrevExitLimit` level with the bar that set it, and its
  `EntryTradeValue`, on both cores. Before, a deploy, a history roll or a grown universe refused such a book as soon as
  it held a position, and so did a broker entry booked on a later bar. A trailing stop continues at its level. A
  position whose level the saved state does not know (its earlier version had no such rule) is still refused by name:
  close it before the new book takes over. A missing `EntryTradeValue` only leaves the trade record's value empty.
  Rust also no longer refuses two other books over held positions: one with a self-referencing `Data`/Library item
  (it was taken for a `PrevExitStop` read), and one with a stop or limit entry on a Daily clock over intraday bars.
  A stop or limit that a Daily clock set for the day keeps its price through a restart inside that day, on both cores;
  before, a partial exit could fill a second time that day. A strategy whose rules the new version changes sets its
  new stop and limit at once.
- **Live trading steps on the Rust core by default.** A live or paper deployment without `portfolio_options.core`
  now steps on Rust (before: Python). `core: python` keeps a deployment on the Python core. A running deployment
  without `core` whose session was decided on Python keeps Python through restarts and re-enables, and moves to Rust
  at its next deploy (an engine upgrade is a deploy): set `core: python` first to keep it where it is. `enable` and
  `deploy` refuse a book the Rust core cannot run (for example `Round(...)`), naming Rust's reason and `core: python`.
- **Live: sizes that read positions or the account step on Rust.** A `Quantity` (or target formula) that reads
  positions or the portfolio, for example a hedge sleeve's `quantity_expr: -Extern(@Long, PositionSum(Shares *
  FillPrice * BETA))` or `0.1 * Equity / C`, was refused live on the Rust core; it now steps there, as its backtest
  runs. The refusal guarded only a trade label: the Python engine sizes an ordinary entry again after its fill to mark
  the trade `reduced` (with `target_shares`), so the cores can label such a trade differently; orders, positions and
  accounting are the same. A hedge on Rust sizes from the positions filled at the decision close, so after the other
  sleeve's exit it follows one bar later than on the Python core.
- PhotonLive (legal text): `photontest-live accept-terms` shows the live trading terms version 2026-12-20, the same
  text as the Legal page. Enabling a real-money deployment asks for the new acceptance once; running deployments are
  not affected (the check runs only at enable).
- Live stop-limit entries: a book on a PhotonOMS route sends an entry with both a stop and a limit as one
  stop-limit order (IBKR STP LMT, Alpaca stop_limit, crypto STOP_LIMIT) that lives one bar (`entry_order_days` 1;
  another value, a direct route, or `QtyPrice: OrderPrice` refuses such a strategy at activation). Its fill feedback
  keeps the order's own key; a broker fill on a bar whose data missed the trigger is booked at the broker's price on
  both cores (the physical-fill recovery), as the limit it executed as. A direct route still drops a resolved
  stop-limit entry by name (`stop_limit_entry_unsupported`).
- Live session_close day trades: an owner whose exit rule is true from the entry bar with exit_time
  `session_close` is a day trade (as `this_close`); on an intraday book its resting entries stop at the session's last
  decision bar (the bar ending at close - 3:00 keeps none and sends none). The Rust trade record reads a book's
  exit_time default normalized (`SessionClose`).
- Live: **a deployment states its pre-open decision time** with the schedule key `pre_open_minutes` (whole minutes
  before the open, 5 to 60, default 15: 09:15), as `pre_close_minutes` does for the close. The open event decides as
  of that time, so an input written shortly before the open (a `series` with `at: open`) is read and later rows are
  ignored. A deployment that sets the key trades its pre-open entries only in the opening auction: an entry of the
  pre_open event too late for the MOO cutoff is skipped as `entry_missed` instead of going at market after the open;
  exits and intraday grid events are unchanged.
  Deployments without the key are unchanged.
- Live (a fix): a `pre_open_minutes` or `pre_close_minutes` changed by a deploy or a restart after that session's
  open or close step ran made a second trigger for the same session, which ran the step again (an auction order
  could be sent twice). The session's step that ran now holds the slot (`event_coalesced`); the new lead runs from
  the next session. A run holds the slot only with a committed step or an order that may have reached the broker; one
  whose cleanup failed before stepping holds nothing.
- Live (fixes to the above): a daily input file that does not read keeps the columns the book reads (missing), so
  only their readers hold and the other strategies step (a `Daily(Col)` reader stopped the whole step before); a
  session missing inside the file reads missing instead of an older day (only the minute bars' trading sessions
  count: no blank Sunday row for overnight futures); each cycle record logs the previous session's daily row it used
  (text columns as text, names matched without regard to case), and a replay or restart reads that row, so a later
  repair of yesterday's row never changes a logged decision (a repaired older row still can: the data job should not
  rewrite history); a pre-open entry that crosses the MOO cutoff during the final account read before the send is
  skipped as `entry_missed` there instead of going at market.
- Live (a fix, protection): an auction close that fills short (MOO, MOC, or the market resend of a missed one) now
  gives every owner it cut back the shares it did not close, once, each with its own stop, on a shared symbol too
  (before, only a flip or a sole owner's MOO kept its rest protected; a shared owner's rest had no stop until the
  next event). A stop PhotonOMS already restored for exactly an owner's rest is kept, not replaced. A symbol several
  owners close to zero at the open takes its stops off before the auction. A symbol no owner holds that the broker
  still holds is kept as it is and paged once while only reduce-only stops of ours on the reducing side work there,
  on every account family, through an event too and whatever drift is recorded (before, its stop was cancelled).
  A `flatten_exit: "session_close"` MOC that fills short gives the rest the stop it had before the MOC went.
- Live: a flip at the open on an auction route (PhotonOMS) no longer loses its new side to a reduce-only exit kept on
  the old side. Such exits are cancelled before the auction batch is sent; once confirmed gone the flip goes and the
  new side gets its protection after its fill (the old side is unprotected until the auction). A refused or uncertain
  cancel keeps the exit, and the new side is missed as before.
- Live: **futures books on PhotonOMS (IBKR)** (`broker_config.instrument_family: futures`). A book of daily
  `next_open` target owners trades continuous research symbols (`MES.n.0`) while the broker holds dated contracts:
  each symbol trades the one contract of its root the book holds, or the switch rule's current contract (the first
  quarterly contract expiring more than N days ahead, default 7) when flat; everything the broker reports is renamed
  1:1; nothing is stored. The per-order 3 x equity limit prices the contract multiplier; each contract is checked
  once against the broker's instrument read; two contracts in one root hold that root (`futures_contracts_conflict`);
  rolls are by hand until roll orders exist (`futures_roll_due`, `futures_roll_overdue`). See the live README,
  "Futures books", and `examples/live/futures_target_paper.yaml`.
- Live: a close-route book (close entries, target owners at the close, weights books) may decide its close earlier,
  a stopgap for a close step too slow for the window: `pre_close_minutes` from 13 (15:47, the default route) up to
  30, for example 15 (15:45). The forming data end D moves with the event (40 s after it; recorded in the forming
  row's `decision_end` and the plan's `times`); the entry freeze, the MOC deadline and the exit budget stay tied to
  the close. The cost is a less fresh forming bar. Books on 13 are unchanged. `tools/bench_live_close.py` takes
  `--pre-close-minutes` and reports `slack` (frozen plan to the entry freeze).
- Weights sleeves in live and paper: each event logs, per weights column, the target it traded, each node's
  row, the continuing book and a reduce-only flag (the close event's block with its frozen close plan); on rows the
  session already traded the book gives the logged targets, so a revised or final bar never rewrites a traded target.
  A failed node holds its last logged row (`weights_node_held`, Warning, subject `<owner>/<node>`); a failed fold gives
  the last continuing book and makes that owner reduce-only at that event (a failed open also on every rerun of its
  row; a replay keeps each logged row's flag) (`weights_fold_failed`, Degraded). The book gets a new output in live steps, `book_continuing` (the event overlays on
  the close_to_close slot alone). **Behaviour change:** a weights book's `book_open` is missing only where it equals a
  non-zero `book_close`; a zero stays an explicit zero (a closing exit that did not fill is retried at the open).
  Backtest results are otherwise unchanged; books without a weights tree are unchanged.
- Live fix: a close owner that buys a symbol at the close and sells it at the next open, two nights in a row, no
  longer gets `broker_positions_stale` at the second open (its overnight exit was skipped). A filled close order that
  adds or crosses zero now counts as our own later entry, like a filled open entry; a real stale list still holds
  the symbol. A reducing close order is now itself the last close the list is compared with (it records the
  position it was sized from), so a stale list after a close sale is never sold a second time; a later close from
  the same quantity that is confirmed unfilled leaves the close before it as the one compared with.
- `tools/bench_live_close.py` measures a weights book's live close event (stub broker, the real batch and runtime,
  a half day included): forming fetch, column, Rust core, step, planning and sending, with the p50 and p95. The
  weights-book guide gives the numbers (section 7): books up to about 300 symbols with 10 years of history fit the
  close window today.
- Live open flips: on a symbol an open event also reduces, an exposure-increasing market entry (a flip's new side,
  a same-side replacement) now goes with its event, MOO beside its close part on a route with opening-auction orders
  (direct Alpaca and crypto keep market orders), where it went as a day market order that PhotonOMS refused before
  the open. Whoever owns them (a target owner reversing itself, alone or beside other owners, a flip across owners, a
  same-side replacement, an order several owners share), the event's cleanup closes and the auction entries on their
  side are booked exit-first by fill feedback and the protection pass alike, and what an auction close did not close
  stays with the target owners it cut, split by the engine's owner weights; the protection pass applies a flip once
  its closes and entries are final (a close proven never sent holds nothing) and writes that correction with the
  finished entries. A target owner's entry fill (an internal crossing included) first completes its own unfinished
  exit.
- Live target owners at the close: a close settlement updates the owner's stored FIFO lots (from the engine's settled
  lots), so `target_fifo_unreconciled` no longer fires after a clean close fill.

### Smaller changes and fixes

- **Backtests: results are built faster.** Turning the trades into records takes about a third of the time it did, on both cores,
  and a run on many symbols starts faster. 500 symbols over 20 years: about 1.5 to 1.2 seconds; a run with 124,000 trades: about
  half the time. Every result is the same.
- **Agents: a review checklist** (`docs/agent/REVIEW_CHECKLIST.md`), ten checks with the command that gives the evidence.
- **Orders runs and live steps on the Rust core take `fee_bps` and `impact_model`.** Before, a book with either was
  refused live.
- **Orders runs on the Rust core take futures with margins from an imported symbol file.** Before, such a book was
  refused. A held position keeps the margin it was opened with; one taken over from the broker gets its symbol's margin.
- **A backtest of one symbol from Yahoo runs on the Rust core.** `run_backtest(strategy, load_yfinance("SPY"))`, a table by date only,
  stopped with an error when the core was installed. Both engines now read it the same way, and `write_report(..., data=...)` takes
  the same table.
- **`--write-stream` includes a weights book's fills.** The export of a run read fills from trades, and a weights book or
  another target strategy has fills but no trades. The equity was right, while its fills, holdings and fees were missing.
  All are in the files now, so a run of rules beside a weights book ends at the account's own positions, cash and fees.
- **`--write-stream` works on intraday runs.** Every session was dated 1970-01-01, so the export of any intraday run, with
  rules alone too, stopped with an error. No fill of an intraday run is labelled an auction. A delisting that paid
  nothing is exported at a price of 0.
- **The sample weights book shares its account with a sleeve of limit orders**, 60 % and 40 %, in Python and in the script,
  and the [guide](docs/guides/WEIGHT_BOOKS.md) shows both forms. It also says now that each strategy's percentages are of
  the whole account.
- **`photontest expand` writes `Weights:` as it was.** Beside another short form it also wrote the fields `Weights` stands
  for, and the result did not run.
- **Look-ahead checks cut the history where a column says something new.** A weights part that trades at month ends could
  read the next close and pass, because the three dates the history is cut at were days it did not trade. For each such
  date it is now also cut at the last bar before it where a target changed.
- **Weights books at clock times: the look-ahead check also catches a rule that compares two later prices.** It cuts the
  history at decisions of up to six clock times, targets of zero included, and moves each later price by its own amount.
  A check takes about a fifth longer.
- **Look-ahead checks: a remembered pass names the daily input a fold worker read.** With `fold_workers` above 1, new
  `tf_data` days beside the same minute bars could reuse an earlier pass in the same process.
- **Weights books need split-adjusted prices, and a run on raw ones says so.** On raw prices with a `split_ratio` column
  the blocks take a split for a price move. One info line, in `pt.summary` too, names the first split.
- **`pt.latest_weights` leaves out a row dated on a market holiday** when the options name a `calendar`, as the run does.
- **Scripts: an item named like a built-in is refused as such.** A parameter called `Days` got a list of naming rules; the
  message now says that `Days` is a built-in name.
- **Weights books: weights above the account's limit are named.** A book that asked for 150 % ran at 100 % without a
  word. One info line, in `pt.summary` too, now gives the size asked, the limit and the options that raise it
  (`enable_leverage`, `max_leverage`). The fills are as before.
- **Weights books: a failed look-ahead check names the part that reads ahead.** It named the book's open target and a
  symbol the leaking part never held (the hedge, say). It now names the first node that fails, before the nodes above it
  and the book, with its leaves and overlays and a symbol it holds.
- **A refused column or book parameter lists the valid names**, the nearest ones first.
- **Weights books: a run that did not check for look-ahead says so.** One line in the run's notes and in `pt.summary`
  names the option `check_columns=True`. `pt.summary` also no longer says that no entry signals matched when a target
  strategy traded.
- **Scripts as parts of a weights book: the check says how each one runs**, as its own Nodes or as a model on its own
  capital.
- **Weights books: the look-ahead check needs little more memory than the fold.** It held every node's outputs of the
  full run and of each rerun at once, several times the fold's own memory on a book with many nodes. It now makes each
  output only while it is compared; it compares the same outputs with the same tests. A live step also no longer keeps
  every node's whole table to log its last row.
- **Look-ahead checks: a remembered pass names when a series is known.** In one PhotonTest process, a pass with a series
  known at the close could skip the check of the same book and values known only before the next open.
- **Weights books: three small gaps between Python, `Node:` sections and `Column(...)` closed.** Two blocks of one kind
  (two hedges, say) work in `t.node` and `t.book`, the second as `hedge_2`; a leaf may return its one output as a dict,
  as a column may; and a script part's IncludeList and ExcludeList match the book's symbols in any letter case.
- **Weights books: a script part's own `Column(...)` can read a dated series.** The same column worked in a normal run
  and stopped the book with a `KeyError` inside `Script(...)` / `t.script(...)`.
- **Weights books: an infinite weight stops the run and names the part.** A leaf, combiner or overlay that divided by
  zero gave a zero target, which closed the holding. In live the node now holds its last good row, as for any part that
  fails. A missing weight still counts as 0, and a value inside a leaf's own warm-up is not used.
- **Weights books: a hedge or gate symbol that listed late passes the look-ahead check.** `hedge`, `atr_gate`,
  `stress_scale` and `dispersion_scale` stopped the check with "no prices for ..." when their symbol listed after one of
  the check's cut dates, so live could not activate the book. On history cut before the listing they now do what they do
  on those dates of the full run: no hedge, scale 1. A symbol the data never has is still refused.
- **Weights books: a backtest that reads an `at: open` series always runs the open-time look-ahead test.** Such a value
  is known only before the next open. A close target that used it (a leaf outside the `day` slot, or the one common
  scale of `interval_cap`) gave an excellent backtest with no warning, and live then refused the book. The run now stops
  and names the output. Use the `day` slot and `interval_cap(..., separate=True)`; `causal_check="off"` skips the test.
  With the checks on, the test now looks at a day the open targets trade, so a monthly part is tested too.
- **Weights books: a block in the wrong place is refused when the book is built, and `book_continuing` is no output.**
  `t.node(..., overlays=[t.hedge(...)])` built and then failed inside the run; `t.node` and `t.book` now name the
  mistake ("hedge is an event overlay, not a node overlay"). The continuing book a live step trades toward when its
  fold fails is logged as before (`continuing` in the weights block) and is no longer listed as a column output (no
  backtest could read it).
- **Files are safer.** An export of a script replaces only a file that begins like that export. PhotonDesk signs a browser in from
  its icon or the page `photondesk` names; the bare address asks for the start code. The app's database, script history, saved runs
  and share previews are readable by their owner only.
- **Smaller fixes:** rounding a fill to the price step is no longer shown as a cost. `PHOTONTEST_TRIAL_REGISTRY_PATH=off` keeps no
  count file anywhere, also in the app's optimizer and for agents. A failed reference pack says when only percentages of a fixed
  `Allocation` moved. The shipped crypto sample runs again.
- **Deposits and withdrawals are no profit** in the app's bootstrap, the regime analysis and the rolling test either.
- **Weights books:** `pt.summary` prints one line per strategy and node, and a book that was cut to what the account may
  hold says so.
- **Agent tools** refuse files outside the allowed folders also when engine options or a saved portfolio name them.
- **Smaller:** script stats files print `n/a` instead of `nan%`; runs of saved portfolios on Yahoo prices also name symbols
  whose last close is missing; the exposure of a strategy with an `Allocation` is measured on that allocation.
- **Target-mode result assembly: single-pass build and NumPy metrics.** Rust-core target runs now build the final
  `target` result records in one pass directly from the core's arrays (skipping intermediate dataclasses and payload
  copies), compute target notional and count metrics from NumPy, and skip building an unused `PORTFOLIO` target
  payload on single-strategy runs when `return_portfolio` is off. Every returned result row keeps its own lists,
  record dicts, policy dicts and metrics, and every key, value and order of `result["target"]` is unchanged.
- **Weights books: free cyclic fold garbage after a pooled fold.** When `fold_workers` is above 1, the fold now
  runs one garbage collection after its inner frame exits so cyclic fold closures promoted to generation 2 by the
  worker pool's `gc.freeze()` / `gc.unfreeze()` do not keep `bars` and declared-input frames alive through later
  engine phases.
- **Weights books: fold workers run further ahead.** With `fold_workers` above 1, the workers go on with later leaves
  while the fold waits for a slow leaf or runs its own combiners and overlays: up to 9 leaves per worker beyond the
  one the fold takes next (was 3), so the fold's process may hold up to 9 x workers finished leaf frames. Measured on
  a 96-node book (979 symbols, 2,756 rows, 2 workers): fold 88 -> 82 s, peak memory +0.4 GB; results identical.
- **Weights books: a backtest keeps only the node outputs it reads.** A backtest's fold keeps the book's own outputs
  and each tracker's node, and drops every other node's weights once its parent has combined them, so a book with
  many nodes no longer holds rows x symbols x 8 bytes twice per node, nor aligns each one for the engine. When the
  backtest opts into the look-ahead check, the fold keeps every output to compare every node. The outputs the run
  reads, and so every result, do not change. `docs/guides/WEIGHT_BOOKS.md`, section 3.
- Rust core (internal): an event-holdings model run (private option `_event_holdings`) records each row's holdings
  after its close and after a dry-run next open on a saved copy of the book, priced at the decision close and
  reading nothing of the next row; groundwork for whole scripts as parts of a weights book. Target-mode strategies
  are included: the dry run plans their NextOpen batch on a saved copy of the target book (a next-row split is not
  read). Other runs are unchanged.
- Rust core: target-mode futures backtests. A supplied roll-cost matrix now runs on Rust for target sleeves: each
  held target slot pays or receives the roll on its own side, as on the Python engine; such runs fell back to Python
  and their results do not change. An authored `RollCost` on a target strategy is new on Rust (the Python engine
  refuses it). FuturesMargin now runs with target sleeves
  on Rust: target fills keep principal accounting, each target lot freezes its FuturesMargin at its decision, also when a volume-capped
  remainder opens on a later bar (released oldest first), and the target cash check, a target formula's `Cash` and StatsGroup `MinFreeCash` read the
  futures free cash, so the margin bounds the size. A target sleeve beside a rules sleeve with FuturesMargin was
  refused on Rust and fell back to Python, whose target cash check reads the plain cash: on Rust such a book now
  sizes against the collateral view (a result change for those runs). FuturesMargin on a target strategy itself is
  new (the Python engine refuses it). The `futures_margin` maintenance model covers target slots, and
  `schedule_conservative` liquidates them with the target liquidation, as on Python (the same open's batch buys the
  position back while the target asks for it). An n/a FuturesMargin drops only that adjustment's opening part. Orders
  runs and live trading still refuse FuturesMargin and the maintenance model with target owners.
- Rust core: `SessionOpen`, `SessionHigh` and `SessionLow` run as direct operands of `+ - * /` in formulas (they
  fell back to Python, or refused with `core="rust_only"`).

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
  size-priced exit path used to price it again. Rust only: the Python engine ignores `delist_price`.
- Rust core, target mode with separate strategy cash and balance interest: a NextOpen or NextClose target formula
  that reads `Cash` now sizes from the strategy's cash at the previous close, before the night's interest, as the
  Python engine does. The Rust core read it after the interest, so the target could differ by a few shares.
- Rust core, target mode: a ThisClose or NextClose target sleeve beside an ordinary sleeve with intraday ExitStop or
  ExitLimit now runs on Python. The Python engine runs the close target orders before the bar's intraday stop and
  limit exits, the Rust core after them, so a target could trade a bar apart when such an exit filled earlier in the
  bar. The results are Python's until the Python order is fixed.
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
  account's there).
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
- Rust core, Orders mode: a book that buys at the close steps on Rust, as on Python. The live
  close step's `close_decision_bar` (ThisClose entries uncapped by the bar's fill feedback, the close decisions
  recorded) and `close_settlements` (named cells take no close action of their own; each leg closes or opens exactly its
  settled shares at the close and is reported) run in Rust Orders mode, and so does a deferred exit fill
  (`deferred_exit_ts`, booked at the next good bar's start). With either close input a released ThisClose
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
  (it used to hand the run to Python). Rust equals the Python loop: a period of that clock
  without any of SYM's bars (a missing day, before SYM lists, after it ends) is nan, a period with some of its bars has
  the value. Still refused on Rust: such a formula with a lag or window when SYM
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
- Rust core, Orders mode: target-mode books step on Rust, as on Python. On the synthetic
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
  their columns would need more than 4 GiB.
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
  entries and target mode. `SetupSum` in `SetupScore` now runs on the Python loop with a fixed rule:
  the running count of the bar's setups in symbol order, the scored one included; it used to raise. Inside
  `Extern`/`Combined` it is still refused, and Rust still refuses `SetupSum`.
- A strategy that is the first member of several StatsGroups with a `MaxNewPos` formula (for example its own
  `MaxNewPos` formula and a shared group budget) runs on the Rust core (it used to hand the run to
  Python, results are the Python loop's): each group's formula is evaluated on its own and checked against that
  group's count. **Behaviour change (Rust only):** a `MaxNewPos` formula reading the caller's own position
  memory (`BarsSinceEntry`, `BarsSinceExit`) is now refused on Rust; it read the best-ranked candidate's
  symbol, the Python loop cannot run it, and a capacity formula has no symbol of its own. Still refused on Rust: a `MaxNewPos` formula with `ThisClose` entries or a close-entry first member
  (both cores), Cash or the equity statistics in one on a coarser or named clock, and entries decided at different
  closes in one bar.
- Rust core, capital sizing (`capital_factor` or `fixed_sizing_capital`) after the account equity falls to zero or
  below: the run now stays on Rust and does what the Python loop does. New entries are blocked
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
- Live daemons, `portfolio_options.core: rust`: no event reruns on Python any more. A Rust
  refusal or failure at an event fails that step (`engine_cycle_failed`, reduce-only, nothing sent; the two
  missed-open refusals still halt). Enable and deploy, which already refused a book the Rust core cannot run, also
  try a book that enters at the close in its close-event shape, so such a book is refused while it asks for Rust.
  A Rust book's opening (warm-up, activation and seed models, which the deploy compares and continues from) now
  runs on Rust too; it ran on Python. A portfolio rollback keeps the deployment's core; it dropped it, so a
  rolled-back Rust book stepped on the default core until the next restart.

- RTS tests with `MarkToMarket: False` or `EndOfTestExits: False` now run on the Rust core. Their reports
  read the per-bar dividends or the open positions at the end, which Rust did not return, so every such script
  fell back to the Python loop. Rust now returns both; trades, curves and reports equal the Python loop. No values
  change. `SavePositionsAs` with `EndOfTestExits: True` and `S.FuturesMargin`/`S.FreeCash`/`S.Interest` in reports
  still fall back.
- Exit levels run on the Rust core in more forms (they used to hand the run to Python, results are the
  Python loop's): `{TIF: Day}` on `ExitStop` / `ExitLimit` on the test clock (no effect there) and on a sub-daily
  strategy clock (the Day level is frozen for its logical session, a bar level for its owner period, each level on
  its own key); NetExp and its parts in a resting `ExitStop` / `ExitLimit` on a strategy clock or a Session; close- and
  open-qualified levels (`ExitStopTime` / `ExitLimitTime`) with pyramid adds; and `NextOpen` levels on a Daily,
  native or Session clock, which read the `NextOpen` rule's decision row and qualify on its close. Still refused on
  Rust: a Day exit level on a Daily or coarser clock or on a test-clock strategy beside a strategy clock, `ThisClose` / `NextClose` levels on a
  coarser clock, target and Orders mode. Book totals (`Combined(PositionSum(...))`, `OrderSum`) in an exit level
  stay refused by both cores.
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
  account's there).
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
  on Python, as does an RTS symbol reference). **Behaviour change:** a filtered
  `TradeStat` over `T.QtyIn` or `T.NetPct` after partial exits now reads Rust's per-piece values on Rust (`T.QtyIn`
  the piece's own quantity, as RealTest; the Python loop reads the whole entry's), as
  the unfiltered form already did. Rust refuses `T.DateIn`/`T.DateOut` on non-UTC calendar
  dates, as it does `EntryDate`.
- Strategy statistics read inside formulas (`S.TWEQ`, `S.NetPct`, `S.DDPct`, `S.DDDlr`, drawdowns, own, StatsGroup
  and Combined) now include the carry a strategy's positions earn or pay in a shared account (dividends, futures
  funding, roll costs, financing), as RealTest and the Rust core do and as `Graphs`/`Results` already showed. Behaviour change on the Python loop and Numba core: a shared-cash book
  that reads its own or a group's statistics in a formula and holds such carry now gets the carry-inclusive value.
  An own-basis strategy's statistics allocation now uses the same net previous row on every core (Rust too).
- Own-basis sizing in a shared account (`S.Equity` read in a formula, `Allocation: S.Equity * k` and its `S.Alloc`)
  now includes the carry the strategy's positions earn or pay (dividends, futures funding, roll costs, financing),
  as RealTest's per-strategy `S.Equity` does and as the strategy's `Graphs`/`Results` curve already showed. Behaviour
  change on every core (Python loop, Numba core, Rust): a book that sizes from its own equity beside other strategies
  in one account and holds such carry trades different sizes (an example book with
  `Allocation: S.Equity * 0.5` buys 10, 50, 310 shares where it bought 10, 40, 170). A sole strategy's
  explicit `Allocation: S.Equity * k` now counts its positions' carry too (its `S.Equity` in a formula already read
  the account's postings). Where a run carries no RealTest compounding metadata (Python API strategies), an own-basis strategy's
  `S.NetPct` divides by that sizing allocation, so it moves too, and with it the compounded `S.TWEQ` and the
  percent drawdowns (`S.DDPct`, `S.MaxDDPct`). Separate accounts (`StartPercent`) and
  `Combined(S.Equity)` sizing are unchanged. Another strategy's equity read through `Extern(@name, S.Equity)` (and
  its `Cash`) includes that strategy's carry too, at the decision close for a NextOpen setup (Python loop and Numba
  core; Rust refuses a strategy scope's Equity/Cash read).
- `FeesList` / `CashList` owner flows run on the Rust core (it used to hand the whole run to Python). The amounts
  post at the start of their session, before its fills, so a same-day deposit can fund an order. The equity
  statistics read in formulas leave CashList amounts out; before, Python refused those
  reads. `S.DDDlr`/`S.MaxDDDlr` with a `FeesList` stay refused on every core.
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
  intraday bars on both cores.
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
  Python.
- Rust core: a Data item whose lag or window reads values a symbol has before it lists (`NoNaN(C, 0)[5]`,
  `MA(NoNaN(C, 0), 20)`) runs on Rust on late-listed symbols, with Python's values; it fell back to Python. Still on
  Python: the same read in a recursive Data item, on a Data or Session clock other than the test's, over a
  cross-symbol rank or a Data value file with values before the listing, and in target mode.

- A cash flow taken back out of a statistics period (CashList, CashInOut) no longer leaves a float residual as
  profit: a deposit of 1000.01 on a flat book used to make `S.DDBars` 1 on every core while the report showed 0.
  A seed restored mid-run (Orders step inputs) books its corrected history against the previous row as the bar
  began, so a corrected fill loss counts in the statistics again (Python loop; Rust refuses S.* reads with a seed).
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
