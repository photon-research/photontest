# Engine Options Quick Reference

Practical cheat sheet for `engine_options` knobs. For deeper context see [`ENGINE_ARCHITECTURE.md`](ENGINE_ARCHITECTURE.md).

Unknown Photon option keys raise `ValueError`, including when `strict_exceptions=False`.
Removed options follow their existing migration rules: values equal to the remaining
behavior are dropped; other values raise a migration error.

For RTS imports, use the [per-key Settings policy](../RTS_LANGUAGE.md#5-settings)
and [PhotonTest and RealTest-style scripts](../PHOTONTEST_AND_REALTEST.md) for what is read, what is
refused, and PhotonTest's own rules. The quick-reference notes
below call out only choices that affect engine options; detailed formula and
source-statistic semantics stay in the [DSL reference](DSL_REFERENCE.md#portfolio-variables-s).

## Engine selection

- **`engine`**: omit it — Photon V3 is the only engine (`"advanced_fast"` is a deprecated alias; `"v1"`/`"legacy"` raise: removed 2026-07-30).

| Value | Engine | Notes |
|-------|--------|-------|
| `"photon"` (or omit) | **Photon V3** | Default. Modular, fast, feature-complete |
| `"v1"` / `"legacy"` | — | Removed 2026-07-30; raises `ValueError` |

```python
# Photon (default — just omit engine)
result = pt.run_backtest(strategies, cache, options={})


# PortfolioConfig JSON
{"engine_options": {}}                  # Photon (default)

# .pts files
# Omit Engine to use Photon (default).
# Engine: v1 is rejected because V1 was removed.
```

- **Python strategies**: `run_backtest_protocol(...)` runs them on the Python engine with the same options, and the result says so.
  It refuses by name what only the Rust core does (`currency`, `idle_cash`, `shrink_to_fit`, `core: "rust_only"`) and a StatsGroup
  limit that needs `selector_mode="realtest"`. `pt.run_backtest` refuses a `PythonStrategy` and names this call.

## Test dates

- **`analysis_start`**: the first day the test may trade, for example `"2022-01-01"`. Earlier bars only warm up the
  indicators, and the result starts on this day.
- **End of the test**: the last bar in the data. Cut the data after the day you want, as in the
  [Quick start](../guides/QUICK_START.md). In a script, `StartDate` and `EndDate` do both.
- **`analysis_end`, `start_date`, `end_date`**: only set the `PeriodSelected` formula (`analysis_start` and
  `analysis_end` win) and the days a Learn item uses. They do not start or stop trading; `pt.run_backtest` warns when
  `start_date` or `end_date` is set and nothing reads it.

## Backtest core (`core`)

- **`core`**: `"rust"`, `"rust_only"` or `"python"`. Backtests default to `"rust"`: managed and
  PhotonDesk runs, RTS Test and Optimize, script sweeps, the research optimizers, the CLI, and
  `pt.run_backtest` when `core` is not set (since 2026-11-25).
  `"python"` is the reference engine. Scans and step sessions use Python without
  `core`, with no warning. Next-bar orders (`-orders`, `emit_next_bar_orders`, with a `seed` too) try Rust first and say when it cannot. Live trading steps on Rust by default
  (`portfolio_options.core: python` keeps a deployment on Python; since 2026-12-20).
- **Fallback**: when the Rust core cannot run a backtest exactly (for example `StratData`,
  or `photon_rust_core` not installed), the whole run goes to Python. Nothing is mixed
  inside one run. The run also issues a `CoreFallbackWarning`
  (`photontest.engine.rust.dispatch`) with the reason, once per reason per process, so a large
  optimization prints it once, not once per trial.
- **`"rust_only"`**: runs on the Rust core or stops with `RustFallbackRefused` (a `RuntimeError`)
  naming the reason; it never falls back. In an optimizer or sweep only the refused trial fails:
  the research optimizers record it as an error trial, and RTS Optimize reports its usual
  "RTS Optimize incomplete" error. An RTS Scan with `"rust_only"` is refused, since scans use the
  Python scan evaluator. The `-test`/`-optimize` CLI takes `--core rust_only`.
- **Result fields**: `core_path` is the core that ran (`"rust"` or `"python"`). `core_fallback` is
  `None`, or `{"requested": "rust", "reason": "..."}` after a fallback. An RTS Scan with Rust
  requested reports the fallback reason "the fast engine runs no scans". An RTS
  Optimize whose trials ran on both cores reports `core_path` `"python + rust"`.

```python
{"engine_options": {"core": "python"}}   # use the reference engine for this run
```

Design and file map: [Rust core](ENGINE_ARCHITECTURE.md#rust-core).

## Common execution knobs

- **`price_on_market`**: `"open"` (default) or `"close"`. Price used for market orders.
- **`gap_aware_exits`**: removed. A stop or limit exit that the open gaps through always fills at the open; `True` is dropped, `False` is an error.
- **`time_index_guard`**: `"warn"` (default), `"strict"`, or `"off"`. Validates input timestamp shape.
- **`bar_core`**: accepted and without effect since 0.12.0: the Python engine is one loop. The Rust core (`core`) is the fast engine.
- **`strat_data`**: `dict[name, formula]`, normally populated by RTS import. StratData runs on the Python engine. No new execution mode.
- **`incremental_preparation`**: `bool` (default `False`). Inside a step session (live cycles, session refresh) prepared formulas that depend only on current and past bars are evaluated on the new rows plus their look-back and spliced onto the stored rows; an overlap check and any input change before the stored rows fall back to full evaluation. Results are identical; outside a session it has no effect.
- **`session_boundary_time`**: `HH:MM` string. Session rollover for intraday.
- **`bars_per_session`**: integer. Override for custom calendars.
- **`calendar`**: exchange calendar name (`NYSE`, `XNYS`, `XLON`, ... any `pandas_market_calendars` name) or unset. When set, daily rows dated off that calendar's sessions (a stray holiday row) are dropped before the run, with one warning naming each symbol, its dates and the row count; that includes the weekend rows of a 24/7 symbol, so leave it unset for a book with one. Intraday bars are not checked.
  Gives period ends (`EndOfWeek`/`Month`/`Quarter`/`Year`) their holidays and, with `bar_label`, places intraday
  bars by timestamp. RTS `Settings Calendar:` sets it; a different value given both ways is an error.
- **`entry_order_calendar_days`**: integer. Calendar-days → bar-unit conversion for entry order lifetime.

A Daily position keeps its Combined exposure until its
intraday price exit fills; the engine exposes Daily entries to scoped PositionSum only
after filling. See [PhotonTest's own rules](../PHOTONTEST_AND_REALTEST.md#3-photontests-own-rules).

## Intraday / bar grid

- **`timeframe`**: `str` (e.g. `"5m"`, `"1h"`). Say it for intraday bars. Left out, a backtest reads it from the bars' times when they make
  it clear (`photontest.timeframe.bar_size`), and asks for it when they do not, or when a strategy or a formula has a bar size of its own.
- **`bars_per_session`**: integer override (auto-detected from `timeframe` if not set).
- **`sessions`**: optional named local-clock session definitions, including definitions carried by portfolio imports. Use this for per-session windows; see [PhotonTest's own rules](../PHOTONTEST_AND_REALTEST.md#3-photontests-own-rules).
- **`trading_days_per_year`**: integer (default `252`). Override for crypto (`365`).
- **`flatten_bars_before_close`**: integer `k >= 1` (default off). Flat by the close, on both cores. The last `k`
  bar slots of each session are the window, placed by timestamp on the declared `calendar` (crypto without a
  calendar: by `session_boundary_time`, in UTC). From the slot before the window no entry fills and working entry orders
  are cancelled. At each window bar's open every held position sells in full as a normal market exit (no `ExitQty`,
  no order hook). Refused on a daily clock, with `session_close` exits and in target mode. Trackers are exempt.
- **`flatten_exit`**: `"next_open"` (default: the window's market exits above) or `"session_close"` (Rust core
  only; the Python core refuses it by name). Needs `flatten_bars_before_close`. Rule exits act during the day as
  usual; the positions still held at the close of the decision bar (the bar that ends `k` bars before the close)
  leave through the `session_close` route instead of the window's market exits: a decision bar that ends before
  close - 11:30 sells at the session close (the official `close_auction` print when the data has it, else the last
  close; live: a MOC), one that ends before close - 3:00 at the next bar's open (live: a market order). A decision
  bar that ends at or after close - 3:00 is refused, on full and half days (its exit would wait for the next
  session's open), so on 1-minute bars `k` is at least 4. Once the closing exit is pending, rule exits no longer
  act on that position, and neither do its exit stop and limit (live cancels them when the MOC goes); a
  protective stop works until then. A session-close exit still pending when the next session begins (no
  executable close after the decision) sells at that session's first open, and so does an exit routed to the next
  bar's open when the symbol has no later bar that day, whatever the strategy's exit time. Refused beside
  `exit_volume_participation` (the per-bar cap would leave part of the closing exit open overnight). Entries stop from the cutoff as above. Example: `examples/intraday/breakout_auction_close.py`.
- **`daily_loss_limit`**: fraction `0 < X < 1` (default off). Backtest only, on both cores; live strips it. A seeded Orders run refuses it. The
  reference is the account equity at the prior session's last close (on the first session: the starting capital,
  before its fees), moved by deposits and withdrawals; fees count as losses. From a close with the account equity
  at or below reference x (1 - X), no entry fills for the rest of that session and working entry orders are
  cancelled; a rebound does not reopen it. Refused in target mode. Trackers are exempt.
  A session is the calendar's; on crypto without a calendar the UTC day from `session_boundary_time` (default 00:00).
  On a daily clock each bar is its own session, so the limit does nothing (warned once).

## Portfolio / allocator

- **`shared_cash`**: `bool` (default: `True`). Strategies share the cash pool when enabled.
- **`allocator_mode`**: `"fast"` or `"realtest"`. Compatibility input mapped to the Photon selector mode; prefer `selector_mode` in new configurations.
- **`selector_mode`** (Photon): `"sequential"` (default), `"turns"`, `"global"`, `"realtest"`.
- **`full_rt_compatibility`**: `bool`. Bundle of RT-oriented defaults: entry-time defaults, the
  `allow_multi_strategy_same_symbol=True` default, and SetupSkip exposure-guard stripping under the
  realtest selector. Since 2026-11-16 it no longer turns on the legacy RealTest helpers or
  RealTest-source normalization of strategy and Library text (see
  [the 2026-11-16 removals](#removed-on-2026-11-16-legacy-realtest-helpers)).
- **`use_library_data_block`**: `bool` (default `False`). Library data-block mode. It selects RealTest
  rank mode (`"realtest"` unique `#rank` ranks), the realtest allocator's SetupSkip exposure-guard
  stripping, the reverse `*_rt` aliases (base names such as `quantity_multiplier` copied to
  `quantity_multiplier_rt`, and `CanTrade` copied to `CanTrade_like`) and blanket `X_avail = X`
  aliases. Live sets it when a feature provider and a Library exist.
- **`return_portfolio`**: `bool` (default `False`). With one strategy, `run_backtest` returns the row list (the
  strategy row, then the account `PORTFOLIO` row) instead of the strategy's dict, on the Python and the Rust core.
  More than one strategy always returns the list. `run_rts` passes it through only when the caller sets it in
  `engine_options`; then a one-strategy Test result carries the `PORTFOLIO` row too, and its report tables still
  read the strategy's own row.

The RTS `GreedyScoring` strategy element is not supported and has no
engine-option equivalent. Runtime correlation selection filters also refuse;
see [Not supported](../PHOTONTEST_AND_REALTEST.md#4-not-supported).

`use_combined_equity=True` sizes participating strategies from shared equity;
RTS Compounded True without explicit StartPercent selects this with shared cash.
`stats_groups` also transports imported MaxEntries constraints. These count
actual entry fills on the group's common strategy clock; they are not pending
order limits. Keep per-strategy QtyPrice, rounding and bar policies on strategy
fields, not new global options. See [PhotonTest's own rules](../PHOTONTEST_AND_REALTEST.md#3-photontests-own-rules).
A `stats_groups` row may also give `max_fill_exposure` (a fraction of the decision equity, RTS `MaxFillExp` in
percent) and `fill_shrink` (the smallest kept fraction, RTS `FillShrink`): the members' open positions plus each
entry fill, checked at the fill, working orders never counted; a fill that does not fit is refused, or with
`fill_shrink` cut to the room left. Rust core only: the Python engine, live and paper trading refuse them. See
[PHOTONTEST_AND_REALTEST.md](../PHOTONTEST_AND_REALTEST.md#2-only-in-photontest).
Imported allocation bases and `OwnEquity`/`AccountEquity` formula mappings are
summarized in [What PhotonTest reads](../PHOTONTEST_AND_REALTEST.md#1-what-photontest-reads).

## Exposure caps

**Universal caps** (ordinary entries and target adjustments):
- **`exposure_mode`**: `"absolute"` (default) or `"weight"`. Controls how `max_*_exposure` values are interpreted.
- **`min_net_exposure`**, **`max_net_exposure`**: signed portfolio-net interval. For
  example, `[-0.4, 0.8]` permits up to 40% net short or 80% net long in weight mode.
- **`max_long_net_exposure`**, **`max_short_net_exposure`**, **`max_gross_exposure`**:
  directional and gross portfolio caps. When `exposure_mode="weight"`, values are equity
  ratios (e.g., `1.0` = 100% of equity).
- **`max_symbol_exposure`**: maximum absolute one-symbol exposure as an equity ratio. Reductions remain allowed when already above the cap.

**Target-position deadbands** (only `position_mode="target"`):
- **`target_policy.min_delta_weight`**: suppress small discretionary changes below this equity fraction.
- **`target_policy.min_trade_value`**: suppress small discretionary changes below this account-currency value.
- **`target_policy.drift_band`**: hold a same-side position while `abs(target - held) <= drift_band * abs(target)`
  (quantities); outside the band trade fully back to the target. PTS: `TargetDriftBand:`.
  All three default to zero. Same-side trims are subject to the bands; explicit flattening, reversal-close,
  emergency liquidation, and forced cap-breach reductions bypass them. See
  [`TARGET_POSITION_MODE.md`](TARGET_POSITION_MODE.md).

RealTest `MaxLongExp`, `MaxShortExp`, `MinNetExp`, `MaxNetExp`, and `MaxGrossExp` imports
normalize percentage points into these same canonical bounds. The former selector-only
`cap_long`, `cap_short`, `cap_net`, and `cap_gross` options are retired and rejected.

**Group-level caps** (all modes):
- **`stats_groups`** / **`exposure_groups`**: Group-specific caps and symbol concentration controls. A limit of a `stats_groups` row is
  kept with the default selector and with `selector_mode="realtest"`. The Python engine keeps `max_positions`, the exposure and the
  invested limits only with `"realtest"`: with another selector it stops and names the limit. An unknown name stops the run too.

## Constraint & capacity options (Phase B)

- **`exposure_groups`**: `list[dict]`. Each dict has `strategies` (strategy indices), `max_long`, `max_short`, `max_net`, `max_gross` (dollar caps, default `inf`; `max_net` bounds net to ±max_net one-sidedly: a long is refused only above +max_net, a short only below -max_net). B.1 exposure groups. The normalized group contract uses `strategies`; legacy importer `members` input is an adapter concern.
- **`symbol_categories`**: `dict[str, list[str]]`. Maps category name → list of symbols. B.2 categories.
- **`max_same_cat`**: `int` (default `0` = disabled). Max positions per category. B.2.
- **`max_invested`**, **`max_long_invested`**, **`max_short_invested`**: `float` (default `inf`). Dollar-based investment caps. B.3.
- **`min_free_cash`**: `float` (default `0.0`). Minimum cash reserve after entry. B.3. Under
  `selector_mode="realtest"` a positive value is not enforced on the frozen-share path (the
  order size freezes at selection and the fill does not re-check the cash); the engine emits
  one runtime warning per run stating this limitation.
- **`max_new_entries`**: `int` (default `inf`). Portfolio-wide per-bar entry cap. B.4.
- **`max_new_entries_per_strategy`**: `int` (default `inf`). Per-strategy per-bar entry cap. B.4.
- **`statsgroup_exited_this_bar_mode`** / **`sg_exited_mode`**: `"free"` (default) | `"blocked"`. B.5 StatsGroup exited-slot handling. Backtests reject the removed `"cross_strategy"` value with a `ValueError` naming `"free"` or `"blocked"`. The PhotonLive Pro allocator still accepts the old value pending its replacement under the live plan; that does not make it a supported backtest mode.

## Photon-specific options

These apply when using the Photon engine (default):

### Core execution
- **`use_prev_bar_for_entries`**: `bool` (default `True`). Entry formulas read the bar before the
  entry bar (the setup bar) to avoid lookahead: compiled entry matrices and runtime entry formulas
  alike (`quantity_expr`, `qty_final`, `setup_skip`, `entry_skip`, `entry_score`,
  `max_setups`, `strategy_score`). An explicit `entry_time` decides instead: `this_close` reads the entry bar,
  every other entry time reads the setup bar. Clocked strategies read their decision row. Account
  state (equity, cash, exposure, position counts) is read when the entry is processed.

  > ⚠️ Do NOT manually lag `entry_limit` with `[1]` when `use_prev_bar_for_entries=True` —
  > this double-lags the entry price and will produce incorrect fills.
  > Also, manual `[n]` slicing of 2D indicator matrices can produce non-contiguous (Fortran-order)
  > arrays that previously caused a Numba crash (fixed in engine v1.x, but still avoid manual lag).
  >
  > ```python
  > # ❌ WRONG — double-lags when use_prev_bar_for_entries=True
  > entry_limit = "BBBOT(20, 2)[1]"
  >
  > # ✅ CORRECT — engine auto-lags
  > entry_limit = "BBBOT(20, 2)"
  > engine_options = {"use_prev_bar_for_entries": True}
  > ```
- **`entry_quantity_expr_timing`**: `"setup_bar"` (default) | `"fill_bar"`.
  Controls whether an entry `quantity_expr`, compiled or evaluated at runtime, reads the
  setup bar like the other entry formulas or the fill/allocation bar. `"setup_bar"` is the
  default everywhere, including RTS imports. `"fill_bar"` is an explicit
  opt-in; it affects only `quantity_expr` (QtyFinal and the skips keep the setup bar).
- **`rt_use_available_bars`**: `bool` (default `True`). Allows partial-lookback indicators. When `False`, the run
  starts after the longest indicator lookback of the real strategies; tracker lookbacks do
  not move that start, and a tracker gets no entries before the start the longest lookback
  of all strategies (trackers included) would give.
- **`rt_execution_warmup`**: optional `bool` (default `True`). With `False`, strict windows do not delay
  the first executable bar: every bar runs and unavailable values propagate. The RTS importer always sets
  `False`: strict windows never delay the test start of an imported script.
- **`rt_adx_use_available_bars`**: optional `bool`. Selects ADX's Wilder warmup independently from other indicators.
- **`rt_adx_seed_mode`**: `"photon"` (default) | `"realtest"`. The `"realtest"` mode seeds first-bar true range from `H-L` while leaving first-bar directional movement unavailable, matching the original Wilder alignment. It is explicit so the public Photon ADX golden default remains unchanged.
- **`rt_ema_precision_pct`**: optional `float` >= 0 (unset = 0.005). PhotonTest extension, set by RTS `Settings EMAPrecision`. The RTS import reads it to size the inline EMA/ATR/RSI/ADX window, w = round(ln(p/100 × L/2) / ln(1 − 2/(L+1))); 0 reads the whole history. A non-default value is written into the imported formulas, so it must be set before import.
- **`rt_rank_mode`**: `"default"` | `"realtest"`. Affects `#rank` tie-breaking.
- **`ambiguity_mode`**: `"default"` | `"stop"` | `"target"` | `"neither"`.
  `.pts` `Settings: Ambiguity` and uniform/template `.rts` `Ambiguity` import
  here. Omitted `.rts` `Ambiguity` imports as `"default"`.
- **`same_bar_entry_exit`**: `bool` (default `True`). Whether a position that a limit or stop order opened inside a bar can leave by its
  own stop or target later in that bar. A level counts when the bar reached it after the entry: for certain when the order was
  moving towards it (a limit entry's stop, a stop entry's target), when it is already due at the entry price or when the bar
  closes at or beyond it; the other level as
  `ambiguity_mode` says: `stop` counts the stop, `target` the target, `neither` nothing, `default` follows the bar's shape (a rising
  bar made its low first, a doji counts the stop only). When both count, `default` takes one that is
  already due at the entry price (a stop at 101 for a purchase at 100), else the one the order was moving towards.
  An entry filled at the open holds the whole bar, as a market entry does. One filled at the close holds none of it, whatever this
  says: that bar's high and low reach none of its levels and are no part of its `high_since_entry`, `low_since_entry`, `mae` or `mfe`.
  `rt_same_bar_entry_exit_policy`, the switch of the earlier rule, is accepted and dropped.
- **`block_same_bar_reentry`**: `bool` (default `True`).
- **`entry_require_flat_prev_close`**: `bool` (default `False`).
- **`allow_multi_strategy_same_symbol`**: `bool` (default `False`).
- **`allow_opposite_same_sym`**: `bool` (default `False`).
- **`liquidate_on_end`**: `bool` (default `False`). Closes open positions on final bar.
- **`rt_source_lifecycle`**: `bool` (default `False`; enabled automatically by RTS import). Values held positions across wholly missing OHLC rows using the last observed close, without creating executable quotes. Daily strategies settle at their symbol’s final complete Daily boundary; Hourly strategies settle at test end when `liquidate_on_end` is enabled. Existing invalid-price validation remains active.
- **`exit_time`**: `"next_open"` (default), `"this_close"` or `"session_close"`. When exit rules fire.
  `"session_close"` (intraday clocks): an exit decided on a bar fills at the close of the symbol's last regular
  bar of that session (calendar sessions and half days); an earlier stop or limit exit fills first; on a daily
  clock it is `"this_close"`. Live it is one MOC order (`docs/live/REFERENCE.md`, "Intraday equity books"); not in target mode
  or RTS `ExitTime`. The
  default changed on 2026-07-30; set `exit_time="this_close"` to
  restore the old behavior.
- **`exit_order_expr_timing`**: `"prior_bar"` (default) or `"current_bar"`. Selects the
  formula and timed-order qualification bar for ExitStop/ExitLimit. The default changed
  on 2026-07-31; set `exit_order_expr_timing="current_bar"` to
  restore the old behavior.
- **`strict_exceptions`**: `bool` (default `False`). Recon/debug strict surfacing for build/compile fallback failures.
- **`include_allocator_debug`**: `bool` (default `False`). Include allocator trace records in returned results when `trace_strategies` is set.
- **`include_refused_entries`**: `bool` (default `False`). Adds `refused_entries`: each refused setup with the
  limit that refused it (`cap_name`, for example `max_positions`, `qty_zero_after_sizing`, `zero_sizing` under the
  `realtest` selector). An entry whose Quantity is NaN or infinite is refused as `qty_nonfinite`, apart from a
  Quantity that rounds to zero shares (A3c, 2026-11-19).
- **`nonfinite_quantity`** (result field, always on): on each strategy row, `{"count", "symbols", "first_date"}` for
  the entries refused as `qty_nonfinite` (one per setup and bar, the first 10 symbols, the first such date); absent
  when there were none. The entry is skipped as before; fills, trades and equity do not change. The RTS CLI prints
  one line per strategy with a count.
- **`trace_strategies`**: `list[str]` or `str`. Strategy names to trace for allocation/fill diagnostics.
- **`allocator_trace_start_date`** / **`allocator_trace_end_date`**: optional `YYYY-MM-DD` bounds. Limits allocator trace collection to a diagnostic date window without truncating the backtest data window.
- **`allocator_trace_path`**: optional path. Writes allocator trace JSON sidecar with trace strategy and date-window metadata.

### Setup on many cores
Indicator and formula preparation before the bar loop runs on a thread pool; results are
byte-identical at any worker count (one worker is the serial order).
- **`parallel_indicators`**: `bool` (default `True`). `False` runs setup on one worker.
- **`max_workers`**: `int >= 1` or `None` (default `None`: up to four physical cores; one
  worker inside the optimizer's and batch runner's pooled worker processes, which already run
  backtests in parallel). An explicit value always wins.
- **`setup_memory_fraction`**: number in `(0, 1]` (default `0.5`). A setup task starts only while
  the running tasks' estimated footprints (outputs plus temporaries, from shapes and dtypes) stay
  within this share of the memory available when its batch starts; a larger task runs alone.
- What runs in parallel: base-path and strategy-clock indicator builds (in blocks of symbols), strategy-clock
  formulas (formulas with offsets, which are Python-bound, share one task and one pass over the
  rows), clock broadcasts, and the row copies of compilation. Data loading and the
  input identity hash stay serial.
- None of these settings changes results or the run identity.
- **`fold_workers`**: `int >= 1` (default `1`). A weights book's fold (`t.column(book)`, `pt.weights`) forks this
  many worker processes for its leaves; the combiners, overlays, script parts and event overlays stay in the run's
  process, so results equal the serial fold's. Linux with the fork start method only (elsewhere serial). Live:
  `portfolio_options.fold_workers`. See `docs/reference/WEIGHT_BOOKS_REFERENCE.md`, "Parallel leaves".
- **`check_columns`**: `bool` (default `False`). `True` runs the look-ahead check of every script column of the run
  (`Column(...)` items, weights books and a script's `Node:` sections) that does not set `causal_check` itself. It is
  the way to check a book written only in a script. A backtest of a weights book that ran without the check says so once
  in its notes, and one that passed says that. For a script on the command line: `photontest -test SCRIPT
  --check-columns`. Live and paper trading always check. See
  `docs/guides/COLUMNS_AND_LEARN.md`, section 6.
- `parallel_backend` has been removed; do not set it. `max_workers` and
  `parallel_indicators` are the supported setup controls.

The same simulation path supports incremental `StepSession(run).advance(end)`
updates and Photon next-bar desired-order output. These are run interfaces, not
additional `engine_options`; see [engine architecture](ENGINE_ARCHITECTURE.md)
and the orders interface.

### Live step inputs
Run options for a live cycle on the backtest engine (`photontest/engine/step_inputs.py`). Each
acts inside its own bar.
A run without them is unchanged. Every timestamp must be a bar of the data before its last bar.
- **`seed`**: `{"bar", "positions", "account_value"}`. At the end of `bar` the book of the real
  orders strategies becomes the seed (`owner_key`, `symbol`, signed `quantity`, `entry_ts`,
  `entry_price`) without trades: an equal model position is kept, others are removed or created
  with bars held, trailing marks and excursions rebuilt from the entry bar and price history.
  Strategy equity is kept. Refused with target strategies, Daily-only symbols, or a split between
  entry and seed bar.
- **`fill_corrections`**: fills with `order_key` (Orders mode column), `filled_quantity` and
  `average_fill_price`, for every order sent for a bar (zero fills included). On such a bar an
  entry fills at most its order's filled quantity and an unsent entry fills nothing; exit fills
  beyond the model's exits of that position on that bar close the rest at their weighted price;
  an exit shortfall leaves the model flat.
- **`account_value`**: `{bar: value}`. At the end of the bar the account's cash moves to the
  value, split over the real strategies in proportion to their equity.
- **`stale_symbols`**: `{bar: [symbol, ...]}`. Reports data failures explicitly.
  A held reported symbol keeps its position without a symbol-end exit, receives no
  Orders output and is listed without a bar. A reported symbol must have no bar
  at that timestamp. An unreported missing tail retains
  backtest symbol-end behavior; staleness is not inferred from absent quotes.
- **`close_decision_bar`**: one bar ts (Stage 5, provisional close step). On that bar only a
  ThisClose entry is not capped or refused by fill feedback, and an Orders run returns the bar's
  close-phase decisions in `NextBarOrders.close_decisions` (entries, close-timed exits with the
  position's entry bar and price, and a quantity-0 row for each position a close-exit strategy
  held into the close with no exit). The orders frame gains no rows. `selector_mode="realtest"` required
  when the program has close entries.
- **`close_settlements`**: `{bar: [leg, ...]}`, a leg = `close_event`, `owner`, `symbol`,
  `action` (entry/exit), `side` (long/short), `settled`, `intended`, `order_key`. Only the named
  (owner, symbol) cells change: they take none of the engine's own close actions, an exit closes exactly
  `settled` shares at the close as a market exit, an entry commits exactly `settled` shares at the
  close through the engine's own entry commit (no cap, MaxPositions, group, volume or maintenance check;
  a vacant slot and a ThisClose owner are required). Each leg is reported in
  `basis["close_settlements"]` as applied or failed with a reason; a failed leg changes nothing.
  Both close inputs refuse pyramiding, rebalancing, volume spill, exit participation and fill latency.
- **`missed_open_rows`**: `[bar, ...]` without pre-open orders. The open-phase exit decisions there
  (NextOpen rule, limit and stop, all market orders at the open) stay pending market exits and fill
  at the next open that is not named; entries are left to fill coverage.

### Cost model (Phase A)
- **`slippage_bps`** / **`fee_bps`**: `float >= 0` (default `0.0`).
- **`fee_model`**: `"price_impact"` (default) | `"commission"`. Commission model deducts fees as separate cash charge.
- **`entry_fee_rate`** / **`exit_fee_rate`**: `float` (bps, default `0.0`). Per-side fee rates for commission model.
- **`commission_fixed`**: `float` (default `0.0`). Fixed per-trade commission.
- **Per-strategy overrides** (set on the strategy, not in `engine_options`):
  `commission_fixed`, `commission_rate`, `entry_commission_rate`, `exit_commission_rate`.
  Rates are bps applied to raw shares × price (without point-value scaling); `commission_fixed` is account currency per fill. Precedence is
  `entry`/`exit_commission_rate` → `commission_rate` → the global option above.
  `None` inherits the global; `0.0` overrides it **to zero**. Charged only under
  `fee_model="commission"` — declaring one under `"price_impact"` is reported in
  `engine_warning_details`, not silently dropped. The per-strategy `commission` formula is a
  signed account-currency amount per fill; negative formula results are allowed credits.
- **`open_slip_bps`**, **`close_slip_bps`**, **`stop_slip_bps`**, **`limit_slip_bps`**: `float` (default `0.0`). Per-fill-type slippage: market fills at the open and at the close (`open_slip_bps`, target strategies too), positions closed because the data end (`close_slip_bps`), stops, limits.
- **`rt_fillprice_pre_fee`**: `bool` (default `True`).
- **`rt_default_tick`**: `bool` (default `False`). Set by the RTS importer when a script states no `PriceRound` and supplies no tick metadata: strategies without their own `price_round` round order and fill prices to a default tick size, 0.01 at or above 1 and 0.0001 below, chosen by the price being rounded. Under any step a nonzero price that would round to 0 keeps its unrounded value (warning `sub_tick_price`).
- **`price_round_step_ge1`** / **`price_round_step_lt1`**: `float` (default `0.0`). Global directional order-level rounding step for prices >= 1 / < 1. It is applied before each strategy's `price_round`, which is the final rounding step. Imported `.rts` `PriceRound` is per strategy (scalar or prepared market/Data expression); an omitted value does not infer a uniform `TickSize`. See the Prices row in [What PhotonTest reads](../PHOTONTEST_AND_REALTEST.md#1-what-photontest-reads).
- **`qty_round_step`**: `float >= 0` (default `0.0`). Floor-round shares to step.
  Canonical `.rts` import maps uniform scalar `QtyRound` here and maps an omitted
  `QtyRound` to `1.0` (whole shares).
- **`qty_round_mode`**: `"floor"` (default) | `"ceil"` | `"round"`. How to round share quantities.
- **`qty_min`**: `float` (default `0.0`). Minimum shares; smaller orders rejected.
- **`qty_lot_size`**: `float` (default `0.0`). Lot-size rounding (overrides `qty_round_step`).

### Working orders (Phase A)
Every entry order counts against the limits from its creation until it fills, is cancelled or
expires, and its size and prices freeze at creation; a stop/limit candidate without a finite
order price on its decision row is no order and takes no slot. See the
[reservation contract](DSL_REFERENCE.md#working-entry-orders-and-limits-reservation-contract).
The removed `working_orders_mode` accepts and ignores `"creation_time"`; `"fill_time"` is an
error (see [removed options](#removed-in-0100)).
- **`entry_order_days`**: `int >= 0` (bars). `0` disables working entry orders.
- **`working_order_priority`**: `"none"` (default) | `"creation"` | `"score"`. Pending order fill priority.
- **`fill_latency_bars`**: `int >= 0` (default `0` = off). Delays entry fills by N bars: a
  signal/order decided on bar `t` fills on bar `t+N`. **Market** entries defer via a dedicated latent
  queue and fill at bar `t+N`'s open. **Stop/limit** working orders stay dormant for N bars
  then trigger/fill normally from bar `t+N` onward; their expiry window
  (`entry_order_days`/calendar-days) is extended by N so the order survives its dormancy. Off ⇒
  byte-identical.

### Bar-loop ordering & allocator (Phase C)
- **`exit_before_alloc`**: `bool` (default `False`). Process stop/limit exits before allocation. C.1.
- **`mtm_exposure_use_prev_close`**: retired (A3, 2026-11-15). Decision-time caps always value held positions at quantity × the decision-close mark and divide by that close's equity, whatever `QtyPrice` says; fill-time buying power keeps the open marks. `True` is accepted and ignored; `False` raises.
- **`selector_mode`**: `"sequential"` (default) | `"turns"` | `"global"` | `"realtest"`. Allocator mode.
- **`rt_stage_cap_to_free_slots`**: `bool` (default `False`). Freed slots expand effective capacity. C.5.
- **`reduce`**: `bool | float` or a per-strategy list/array (default `False`). Overrides strategy `reduce` values. Numbers must be finite and non-negative; False/0 disables Reduce. Any enabled value requires `selector_mode="realtest"` (including mapped `allocator_mode` aliases). Shrinks entries to fit continuous caps, including account `max_symbol_exposure`; count caps still skip. A numeric dollar floor applies only to an actual capacity shrink, after existing lot/QtyRound rounding, using shares × constraint price × point value. Below-floor entries skip; equality and full-size entries pass. True means a $1 floor. The account symbol cap retains signed netting; RTS/StatsGroup symbol caps use gross notional. C.6.

### Capital & sizing (Phase D)
- **`use_combined_equity`**: `bool` (default `True`). Percent sizing uses combined vs per-strategy equity.
- **`alloc_base_mode`**: `"portfolio_equity"` (default) | `"strategy_equity"` | `"cash"`. Sizing base mode. D.3.
- **`alloc_minus_orders`**: `bool` (default `False`). Subtract pending order notional from sizing base. D.4.
- **`alloc_uses_prev_close_equity`**: `bool` (default `False`). Size from prior close equity.
- **`cash_in_out`, `fees_in_out`**: input series, not engine options; passing them in `options` raises the unknown-key error. The engine reads them from the compiled matrices as 1-D arrays of length D (`cash_in_out`/`CashInOut`, `fees_in_out`/`FeesInOut`). For dated flows in a portfolio config use `owner_cash_in_out` and `owner_fees_in_out`. D.5.
- **`capital_factor`**: `float` in `(0, 10]` (default `1.0`). Scale each capital reference used for sizing and equity-relative exposure expressions. `1.0` is inactive; mutually exclusive with `fixed_sizing_capital` when non-default.
- **`fixed_sizing_capital`**: positive finite `float` (default unset). Use this constant for each sizing-capital reference; mutually exclusive with a non-default `capital_factor`.

Capital sizing changes the capital used to plan new exposure, not the ledger. Cash,
PnL, fees, interest, persisted state, `Cash`, and `StrategyEquity` remain raw. Active
sizing blocks new entries when real equity is non-positive; it does not model exchange
liquidation. In live, existing positions are not force-resized and the book converges
as positions turn over.

### Order / portfolio tail (P5)

**Pyramiding (E.3)** — add to an already-active position when its entry setup fires again. Set these on
the strategy object (read by the compiler); the engine honors them at runtime:
- **`allow_pyramid`**: `bool` (default `False`). Enable pyramiding for the strategy.
- **`max_pyramid`**: `int` (default `0`). Max *additional* adds per position lifetime (total lots = `max_pyramid + 1`).
- **`pyramid_trailing_stop_pct`**: engine option, `float >= 0` (default `0.0` = disabled). Close-based protective
  stop for *pyramided* positions: exit when the close retraces more than this percent from `pyramid_best_px`
  (the ratcheting best entry across lots — highest fill for long, lowest for short). Only fires once a
  position has added at least once.

  Adds execute at the signal bar's **close**, **blend** the cost basis (share-weighted average — so realized
  PnL is correct), respect exposure / dollar / group / min-free-cash caps (but not the new-position caps), and
  never fire on the position's own entry bar. An intraday ExitStop or ExitLimit that trades on the add's bar
  exits first, so a position it closed (or partly closed) takes no add that bar. Off (`allow_pyramid=False`) is byte-identical.
  This is PhotonTest's own aggregate-position model, not a model of independent
  same-symbol positions: importing strategy-level `MaxSameSym > 1` fails as `recipe-required`.
  > Follow-on: first-class exposure on the public `Strategy` dataclass + `.rts` DSL keyword is not yet wired
  > (the fields are read via `getattr`, like `max_positions`/`qty_type`).

**Scheduled rebalance (O3)** — periodically trim over-weight active positions back toward per-strategy
target weights for ordinary open positions. This remains trim-only and is separate from full
signed target-position mode. Engine options:
- **`rebalance_mode`**: `"none"` (default) | `"calendar"` | `"threshold"`. `none` disables it (byte-identical).
- **`rebalance_frequency`**: `"weekly"` | `"monthly"` (default) | `"quarterly"` — calendar-mode boundary
  (first trading bar of each new calendar period; needs `portfolio.bar_dates`, else it safely disables).
- **`rebalance_threshold_pct`**: `float >= 0` (default `5.0`). Threshold-mode band — a position is only
  acted on once its weight drifts more than this percent from target.
- **`rebalance_target_weights`**: `dict[strategy_name, float]` — target **gross-exposure fraction of
  equity** per strategy. Empty/omitted ⇒ equal-weight across non-tracker strategies. Each rebalanced
  strategy equal-weights its own active positions to its target.

  > v1 is **trim-only** (de-risk over-weight names via partial exit; reason `rebalance_trim`). Growing
  > under-weight positions on a schedule (deploying idle capital) and the per-position-vs-proportional
  > target split are flagged follow-ons (need a product decision / the blended-add path).
  Runs on both engines.

**Volume participation + spill** — cap fills by a fraction of bar volume:
- **`max_volume_participation`**: `float` (default `0.0` = off). Cap each fill at `participation × bar volume`.
- **`volume_overflow`**: `"truncate"` (default) | `"spill"`. `truncate` (C1a) hard-caps and drops the
  excess. `spill` (C1b) fills the bar's **remaining** participation budget (shared across concurrent
  fills — the occupancy contract), opens/extends the position (share-weighted-average basis), and
  **carries the unfilled remainder forward** as a working order until filled.
  > `spill` is an **opt-in** PhotonTest extension;
  > `truncate` is byte-identical. The remainder is the same working
  > order: it keeps its creation prices and its slot, and a ThisClose remainder fills in the close
  > phase also on a bar without new ThisClose orders. Remainders are
  > canceled on any exit and on delisting, but otherwise persist until filled or the EOD flush (a
  > max-carry-bars cap is a follow-on). Dynamic-sizing / pyramiding adds use the plain cap, not the
  > spill occupancy budget, in this slice.

**Leverage / buying power** — let the long book size above 1× cash:
- **`enable_leverage`**: `bool` (default `False`). **`max_leverage`**: `float` (default `1.0`;
  non-finite/≤0 ⇒ 1.0). With `enable_leverage` and `max_leverage>1`, a long entry is clipped by
  **remaining buying power** = `equity × max_leverage − current long exposure` (instead of cash), so
  total long exposure is capped at the leverage multiple and concurrent same-bar entries **share** the
  budget (no per-entry over-leverage). Off / `1×` ⇒ byte-identical. Non-positive buying power (equity≤0)
  blocks new longs with a one-shot warning; margin calls / liquidation are not modeled.
  > Scope (Phases 1–2): `shared_cash=True` + the sized (non-frozen) entry path **and `QtyFinal`** in the
  > `sequential`/`turns`/`global` selectors. Under `selector_mode="realtest"` (allocator sizes against
  > cash), `shared_cash=False`, and for pending/dynamic/pyramid sizing, leverage is **not** applied yet
  > (warns where relevant) — those are documented follow-ons (Phases 3–4). Shorts are unaffected.
  > Intraday equities (4x day buying power): use `enable_leverage: true`, `max_leverage: 4` (longs) plus
  > `exposure_mode: "weight"`, `max_gross_exposure: 4` (longs and shorts together). There is no automatic
  > 4x-day, 2x-overnight model. For overnight, flatten by the close, or cap the whole day with
  > `max_gross_exposure: 2` (the conservative form; `max_leverage: 2` does not cap shorts). Live, the broker
  > and PhotonOMS refuse an order past buying power (no pre-check); a PhotonOMS book needs its own book
  > `max_leverage: 4` to trade 4x. See docs/live/REFERENCE.md, "Intraday equity books".

**Dividend cash (G.2, B15)** — a cash flow on held positions on each ex-date:
- **`corporate_action_policy`**: `None` (default) / `"none"` / `"separate_actions"` /
  `"separate_cash_actions"` / `"raw_with_separate_actions"`. Any of the last three pays the data's
  **`dividend`** column (also read as `dividends`, `Dividends`, `DIV`; cash per share, on the ex-date
  row) at the start of that bar to the position held into it: a long receives
  `shares × dividend × point value`, a short pays it. Without the option a dividend column is only a
  formula input and moves no cash. The three on-values also apply a `split_ratio` column. RTS scripts
  turn it on with `Settings Dividends: True` (B15); an Import `EventListFile` turns it on too.
  `photontest.data_sources.dividends.dividend_cash(split_close, total_return_close, ...)` builds the
  column from split-adjusted and total-return closes (same vendor, or two vendors with both raw
  closes); steps above `special_above` (10%) stay unresolved (`dividend_known=False`, cash 0) unless
  `explicit_amounts` gives them.

**Futures roll cost** — a per-bar cash flow on held positions when a contract rolls (like a
dividend/funding accrual; NOT a fill, never re-bases entry price):
- **`futures_roll_cost`**: `(D,N)` matrix supplied in `mats` (opt-in **by presence**; dividend cash instead needs `corporate_action_policy`).
  Value at `[t,j]` = signed per-contract roll cost in **price points** (`front_price − back_price`);
  nonzero finite ⇒ a roll occurs. Cash delta = `−(front−back) × shares × side` (long pays a positive
  spread, short receives). `0`/`NaN`/absent ⇒ no cost (byte-identical).
- **`attribute_roll_per_trade`**: `bool` (default `False`). With the matrix present, attaches signed
  `roll_cost` + `pnl_incl_roll` fields to trade records (`pnl` itself stays roll-exclusive).
  > Limitation: applies `value × shares × side` with implicit multiplier 1 (matching the dividend
  > handler) — the upstream matrix must pre-bake any contract multiplier into the points value.

**Carry conventions (funding, financing, balance interest, dividends, roll)**:
- Funding and the separate per-position financing model retain their existing bar timing.
  `balances_v1` instead posts once at the first bar of each new date, before fills, dividends
  and other cashflows, from prior-close cash and open shorts; it does not accrue on the first
  test date. It uses calendar days since the prior date with bars divided by 365.25, regardless
  of timeframe or `DaysPerYear`. Its net cash posting compounds on later dates. Dividends and
  roll are charged at bar start to the positions held into the bar.
- Trackers (FUND-6) carry the position-level flows (dividends, roll, funding, financing)
  analytically in their own curves; balance interest (`balances_v1`) is account-level and skips
  them, since a tracker holds no cash balance.
- Trade records (DIV-8): `pnl` excludes every carry. Funding and roll can be attached per trade
  (`attribute_funding_per_trade`, `attribute_roll_per_trade`); dividends have no per-trade
  attribution and reach only the account and strategy equity.
- `ledger_component_totals` (FUND-10) sums the interest components only (margin debit, short
  borrow, cash credit, short-proceeds credit) and stays `None` without an interest model. The
  other flows are in `account_ledger_events` (with `account_ledger_audit`), one event per position
  for dividends, roll, funding and financing.

**RealTest-named margin / interest aliases** — RT-cased rates are **percent per year**
(`25.2` ⇒ `25.2%/yr`), converted to annual fractions before reaching the balance accrual.
PhotonTest's own snake-case balance-rate keys are already annual fractions. Explicit
`long_financing_rate_annual` and `short_borrow_rate_annual` with
`accrue_financing_interest` select the separate per-position, per-bar financing model.
Its `financing_periods_per_year` divisor defaults to the test timeframe's bars per year
(`252` on daily bars); an invalid value warns and uses that default (strict mode raises).
- **`AccountType`** (`account_type`): `"cash"` (default) | `"margin"`. Imported
  `MarginIntPct` balance interest applies only in a `"margin"` account.
- **`MarginIntPct`**: borrowed-cash balance debit rate, percent/yr → maps onto
  `margin_interest_rate_annual`; it applies only with `account_type="margin"`.
- **`ShortLoanIntPct`**: short-loan balance debit rate, percent/yr → maps onto
  `short_borrow_interest_rate_annual`.
- **`risk_free_rate_series`**: one dated `pandas.Series` with a `DatetimeIndex`, or
  date-to-rate mapping, of annual percentages (`5` means 5%). Group observations
  by calendar date in the run timezone (`timezone`, default UTC); each date's last
  observation is its close. It supplies the imported `RiskFreeRateSym` series and
  automatically selects `balances_v1`. Imported PhotonData `RiskFreeRateSym` is
  refused because provider loading does not supply pre-start history; use complete
  CSV inputs or this Python option. Provider no-reference behavior is unchanged.
  Account date D uses the latest rate date strictly before D, frozen for all of
  D's bars. Midnight-stamped daily rates cannot be used on their own date.
  `BarTimes: Start` labels keep their dates without availability conversion.
  Missing dates carry the prior known rate forward, with no backfill. A dated
  reference does not accrue until a prior close is known, and
  there is no first-test-date accrual. Existing shared-cash, no-StartPercent and
  stock `Compounded: True` constraints remain; no-reference literal results are
  unchanged.
- **`idle_cash`**: `"TBill"`, `"TBill - 0.5"` or a percent a year such as `4` (Settings `IdleCash`). Free cash earns the yield of the
  13-week US Treasury bill (Yahoo `^IRX`, read by itself; the last rate dated before the account's date), or the fixed rate, through
  `balances_v1`, which it selects. Refused beside another cash rate. Rust core only.
- **`account_interest_model`**: absent/`"off"` (default, normalized identically) or
  `"balances_v1"`. Nonzero RealTest named balance rates select `balances_v1` automatically;
  zero aliases leave the model unchanged. Nonzero aliases with explicit `"off"` raise a clear
  conflict error. The model
  accrues calendar-date interest from prior-close account state and records named component totals.
  This semantic change has no switch back to the old per-bar model.
- **`cash_interest_rate_annual` / `short_proceeds_interest_rate_annual`**: annual-fraction
  credit rates used by `balances_v1`. `CashIntPct` / `ShortPrcdsIntPct` are their RT percent/year
  aliases. Free cash subtracts open non-tracker short entry proceeds; short-proceeds credit is
  calculated separately, both using entry price basis.
- **`margin_interest_rate_annual` / `short_borrow_interest_rate_annual`**: annual-fraction
  debit rates used by `balances_v1`. Margin debit applies to negative free cash; short loan debit
  uses open shorts' entry execution price, remaining shares and point value. Interest posts before
  fills/dividends/cashflows at the first bar of each new date, using prior-close balances and
  `calendar_days / 365.25`; the first test date has no accrual. Missing rates are zero. A dated
  bar grid is required for nonzero balance rates. `balances_v1` rejects
  `financing_periods_per_year` and simultaneous `accrue_financing_interest`.
  Snake-case `long_financing_rate_annual` and `short_borrow_rate_annual` with
  `accrue_financing_interest` retain the separate per-position, per-bar model.
With `risk_free_rate_series`, omitted or zero `CashIntPct` disables cash interest;
nonzero cash interest uses `max(0, reference rate + CashIntPct)`. Signed cash or
margin spreads require the reference series. `MarginIntPct` is added to the
reference rate on borrowed cash only; zero or omitted spread still charges the
reference rate, and a negative effective margin rate is refused.
Nonzero `ShortPrcdsIntPct` / `short_proceeds_interest_rate_annual` with a dated
reference is refused. `ShortLoanIntPct` retains literal-rate behavior.

- **`account_ledger_audit`**: `bool` (default `False`). Emits canonical,
  ordered account events and a stable evidence hash for trade principal, fees,
  realized attribution, dividends, roll, external flows/fees, funding, and
  interest. Cash and PnL deltas are separate so realized attribution is never
  booked into cash twice. Audit-off leaves both result fields `None` and is
  behavior-identical.

**Futures initial margin + liquidation risk (WS3.2.c)** — opt-in margin posting with a
**warn-only default** and an explicit simulated lifecycle-liquidation mode:
- **`FuturesMargin`** (`futures_margin`): `float` (default `0.0` = off). Per-contract initial margin
  posted on futures positions. `0` ⇒ byte-identical.
- **`maintenance_margin_frac`**: `float` (default `0.5`). Maintenance fraction of posted margin. When
  end-of-bar equity falls below posted maintenance, a structured liquidation-risk **WARN** fires
  (warning de-duplicated, while maintenance is evaluated on every bar).
- **`maintenance_action_mode`**: `"warn_only"` (default) or
  `"propose_conservative"` or `"schedule_conservative"`. Proposal mode records immutable,
  reduction-only candidates ordered by maintenance relief per estimated
  liquidation cost with stable strategy/symbol ties. Scheduled mode cancels
  pending exposure, gates new exposure, and queues those reductions for the
  next bar through the normal exit lifecycle (costs, event-realism, volume and
  partial fills). The checker never mutates cash/shares directly.
- **`maintenance_max_attempts`**: positive integer (default `3`) bounding
  scheduled partial/blocked liquidation attempts. Exhaustion records a terminal
  state; end-of-data safety may still force the engine flat.
  Requested maintenance exposes `maintenance_decisions` and
  `maintenance_terminal_status` in every `run_backtest` result. Decisions serialize
  the existing policy/status/actions; sparse action symbol indexes refer to the
  full input panel. Terminal status is the latest value, including None when a
  breach clears. The keys are absent when maintenance is disabled.
  > `schedule_conservative` is a Photon simulation policy, not exchange/broker
  > liquidation parity and not forced live flattening. Broker/exchange
  > auto-liquidation remains **OPEN**. RT-cased `FuturesMargin` → snake
  > `futures_margin`; snake wins.

**Contract multiplier / point value (WS3.4.a)** — dollars-per-point for futures:
- **`PointValue`** (`point_value`): `float` (default `1.0`). Threads through the **entire money path** —
  value-based sizing (a `$X` order buys `X/(price × point_value)` contracts), the cash / leverage /
  min-free-cash clips, exposure accumulators, marks, realized/unrealized PnL, and per-contract
  funding/interest/dividend/roll cash flows. `1.0` ⇒ byte-identical for equities/crypto.
  > Commission/fee policy (`fee_bps`, `commission_fixed`, …) stays on **raw `shares × price`** (NOT
  > scaled by `point_value`) — an explicit, tested divergence (fees are per-share, not
  > per-contract-notional). RT-cased `PointValue` → snake `point_value`; snake wins.

**Tick rounding + roll-cost scale (WS3.4.c)** — RT-cased aliases over landed surfaces:
- **`TickSize`** (`tick_size`): `float`. **Pure alias** of `fill_price_round_step` (zero new fill math);
  explicit `fill_price_round_step` wins. RT-cased `TickSize` → snake `tick_size` → `fill_price_round_step`.
  Uniform scalar `.rts` `PriceRound` imports to the same final-fill rounding
  surface. Omitted `.rts` `PriceRound` does not infer tick-size
  defaults here unless a future metadata contract supplies the tick step explicitly.
- **`RollCostBps`** (`roll_cost_bps`): `float` (default unset = identity). A **multiplicative scale** on
  the supplied `futures_roll_cost` price-point matrix: `scale = roll_cost_bps / 1e4`, so `10000` bps ⇒
  `1.0×`, `20000` bps ⇒ `2.0×`. Unset/`None` ⇒ identity `1.0×`; an explicit `0` ⇒ no roll cost; a
  negative or non-finite value falls back to `1.0×` (with a warning, or an error under strict options).
  > This legacy option is only a scale on an already-supplied roll-cost matrix; it does **not**
  > activate PC2's bounded 3.4.b path. PC2 separately supports evidence-authorized
  > `synthetic_notional_bps` preparation for `observed_complete` contract transitions.
  > Installed-provider/exchange certification and automatic live held-position rolling remain open.
  > RT-cased `RollCostBps` → snake `roll_cost_bps`; snake wins.

**Partial-fill remainder policy (WS3.3.b)** — completes the volume-spill model:
- **`volume_overflow_remainder_policy`**: `"carry"` (default) | `"cancel"`. With `volume_overflow="spill"`
  on, `carry` keeps the unfilled remainder as a working order across bars (landed behavior, byte-identical);
  `cancel` drops the remainder once the order's **first** capped slice has filled (only the first-fill
  bar's slice fills, the rest is dropped). Inert unless spill is enabled.
  > Opt-in PhotonTest extension; `carry` preserves the landed
  > spill semantics.

**Named market-impact model (WS3.3.c)** — pluggable extra slippage as a function of participation
(`participation = |shares| / bar_volume`), composing additively with the landed `slippage_model`:
- **`impact_model`**: `"none"` (default) | `"linear"` | `"sqrt"`. `linear` ⇒ `coef × participation × 1e4`
  bps; `sqrt` ⇒ `coef × √participation × 1e4` bps (square-root market impact). `none` ⇒ byte-identical.
- **`impact_model_coef`**: `float` (default `0.0`). Impact coefficient. Inert (`0` bps) when
  `bar_volume` is non-finite/≤0 or shares unknown — impact never injects `NaN`.
  > Opt-in PhotonTest extension; off ⇒ byte-identical.

**Already expressible (no new option needed):**
- **MOC / market-on-close entry** = `entry_time="this_close"` (close-of-bar market fill). **LOC** = `this_close`
  + an `entry_limit` (the close is tested against the limit).
- **Cross-strategy dependency (Extern)** = the `Extern(...)` DSL (already live; see DSL reference).
- **Kelly / percent / volatility position sizing** = a `QtyFinal` expression (H.2) or the `quantity`/`qty_type`
  sizing fields — no dedicated "sizing-sugar" mode.

## Removed on 2026-11-16: legacy RealTest helpers

The legacy RealTest helper layer injected hard-coded matrices for eligibility,
ranking, and position sizing. It could also overwrite a strategy's own `CanTrade`.

- `with_realtest_helpers`, `use_legacy_helpers`: `False` is dropped. `True` raises
  "Engine option '<key>' was removed with the legacy RealTest helpers; define CanTrade, VolRank
  and the other names in the Library, the data or a feature provider instead."
- `rt_quantity_index_policy`: dropped with any value; only the helpers read it.
- `full_rt_compatibility` stays, but no longer turns on the helpers or RealTest-source
  normalization of strategy and Library text. Strategy and Library text is normalized as
  PhotonTest source; imported `.rts` text is still normalized by the importer.
- `VolRank` and `MarketCapRank` are no longer rewritten to precomputed `VolRank_full` /
  `MarketCapRank_full` matrices in any mode. Supply full-universe ranks as data or compute
  them in the Library.

To replace the helpers, define the names in the Library (see the recipes in
[`../agent/COOKBOOK.md`](../agent/COOKBOOK.md) and
[`../guides/dsl/DSL_LIBRARY_DATABLOCK_COOKBOOK.md`](../guides/dsl/DSL_LIBRARY_DATABLOCK_COOKBOOK.md)),
in the data, or in a feature provider.

## Removed in 0.10.0

Each of these options now has one fixed behaviour. The value that equals the
remaining behaviour is accepted and ignored (PhotonDesk, MCP and the agent drop it when they
load a saved portfolio or rerun a saved run); any other value is an error, under permissive
validation too.

| Option | Accepted value | Remaining behaviour |
|---|---|---|
| `working_orders_mode` | `"creation_time"` | working orders count from creation; `"fill_time"` sized and capped orders at the fill and could over-fill a limit |
| `materialization_aware_entry_price_blocker` | `True` | a stop/limit candidate without a finite order price places no order |
| `materialization_aware_stats_group_same_symbol` | `False` | an unfilled order counts against StatsGroup MaxSameSym; no retry |
| `materialization_aware_strategy_capacity_retry`, `materialization_aware_retry_max_passes` | `False`, `1` | no same-bar retry of a candidate a limit rejected |
| `capacity_rejected_price_orders_carry` | `False` | a rejected order is not carried to a later bar |
| `derive_prior_materialized_attempts_from_expired_lifecycle`, `derived_prior_provenance_path` | `False`, `None` | an expired order holds no capacity |

F6 also removes these variants, dead controls and legacy spellings. The accepted
values below are dropped through the same migration rule; other values raise.

| Option | Accepted value | Migration |
|---|---|---|
| `sparse_selector_execution`, `sparse_selector_execution_mode` | `False`, `"selected_symbol_days"` | use the ordinary engine |
| `realtest_fast_profile`, `realtest_allocator_impl` | `"off"`, `"python"` | use the remaining allocator |
| `realtest_setupskip_guard_impl`, `realtest_direct_sizing_impl` | `"runtime_fallback"`, `"off"` | use the remaining runtime behavior |
| `realtest_reentry_precheck` | `False` | remove the key |
| `realtest_fast_path_trace_policy`, `realtest_fast_path_shadow_sample`, `realtest_fast_path_fail_on_shadow_mismatch` | `"python_oracle"`, `0`, `True` | remove the keys |
| `prior_materialized_attempt_selector_path`, `identity_materialized_attempt_selector_path`, `evaluated_working_order_selector_path` | `None` or `""` | oracle selector inputs are removed |
| `setupscore_bottom_for_shorts`, `max_same_symbol_mode` | `False`, `"any"` | remove the keys |
| `rt_intraday_entry_exit_model_v2`, `rt_same_bar_entry_exit_policy` | any | one rule for exits on the entry's bar (`same_bar_entry_exit`) |
| `defer_intraday_exit_fills` | `True` | use `exit_before_alloc` |

The corresponding five reconciliation environment overrides for the quantity alias,
SetupSkip guard, fast profile, intraday alias and identity selector are retired
and raise whenever present.
`PT_PHOTON_RT_QUANTITY_INDEX_POLICY` went with `rt_quantity_index_policy` on 2026-11-16.

The PhotonDesk schema used to fill in these options although the Photon engine never read
them, so `strict_exceptions=True` refused every Desk run. Saved portfolios and runs that carry
them still load: the value below is dropped, any other value is a migration error.

| Option | Accepted value | Remaining behaviour |
|---|---|---|
| `use_arrays_single`, `use_arrays_multi` | any | speed switches of the removed V1 engine; never changed results |
| `max_same_symbol_side_aware` | `False` | legacy no-op; Photon uses authored strategy and StatsGroup constraints |
| `dtype` | `"float32"` (dropped on rerun) | still accepted for Python-strategy runs, which read it; Photon does not |

## V1-specific options

These were V1-engine knobs; the V1 engine was removed 2026-07-30. Those still listed below that have a Photon V3 implementation (see `photontest/engine/options.py`) work under the default engine; the rest are historical:

- **`rt_qty_round`**: removed; now an unknown-option error. Use `qty_round_step`.
- **`rt_price_round_missing_field_fallback`**: removed; only its empty value is accepted and dropped.
- **`apply_global_max_positions_multiplier`**: removed; dropped with a warning. Write the multiplication into MaxPositions.
- **`allocator_mode`** spellings `realtest_like`, `realtest_like_v2`, `realtest_like_experimental`: removed; an error that names `realtest`.

## Data-loader keys (GUI/MCP adapter)

When using `data_source="flexdata..."`:
- `flexdata_universe`, `flexdata_universe_kwargs`, `flexdata_kwargs`, `flexdata_timeframe`, `flexdata_market`, `flexdata_realtime`

See [`../data/DATA_SOURCES.md`](../data/DATA_SOURCES.md).
## Benchmark beta policy

`beta_policy` accepts `benchmark`, `lookback`, `min_periods`, optional `overrides`, and optional `min_net_beta_exposure`, `max_net_beta_exposure`, and `max_gross_beta_exposure`. The equivalent PTS settings are `BetaBenchmark`, `BetaLookback`, `BetaMinPeriods`, `BetaOverrides`, `MinNetBetaExposure`, `MaxNetBetaExposure`, and `MaxGrossBetaExposure`. Beta constraints require explicit `selector_mode="realtest"`; Photon rejects an omitted or different selector instead of changing allocation or cash semantics. See `BENCHMARK_BETA_POLICY.md`.

### Imported RTS behavior that does not need another option

- **Benchmark**: a named RTS `Benchmark` is an isolated analytic tracker funded from
  `AccountSize`, outside shared cash and aggregate portfolio statistics. Intraday
  Benchmark sizing, Benchmark `Combined`/Extern history, and unsupported tracker
  allocation forms remain refused.
  This does not enable `beta_policy`.
- **Allocation and equity formulas**: supported `Allocation` bases and daily
  `OwnEquity`/`AccountEquity` mappings use existing strategy/account sizing paths.
  Intraday forms that read future account state are refused. See [What PhotonTest reads](../PHOTONTEST_AND_REALTEST.md#1-what-photontest-reads).
- **Orders and missing bars**: imported `MaxEntries` is a filled-entry budget
  represented by a one-member `stats_groups` entry. Daily/Weekly decisions use the symbol's
  observed bars under PhotonTest's missing-bar rules; formulas that need unavailable
  current or future data remain refused. See the Missing bars row in [What PhotonTest reads](../PHOTONTEST_AND_REALTEST.md#1-what-photontest-reads).
- **Data and indicators**: `CSVDateFmt`, literal `Import` ranges, and the existing
  analysis bounds control source dates and history. Imported MA uses physical bars
  at startup only with `UseAvailableBars=True`; otherwise it requires the full
  physical window. The importer resolves an omitted `UseAvailableBars` to False
  and sets both `use_available_bars` and
  `rt_library_use_available_bars` from it, so omitted behaves exactly like explicit False. Supplied
  Daily parents expose completed periods only; an
  incomplete terminal session keeps the preceding completed value, and an
  unlagged imported parent-MA consumer is refused in that case. `DataValueFile` alignment does not add a Photon option:
  imported RTS is limited to supported Daily/intraday cases, while Photon-authored
  Weekly and Monthly value-file alignment retains its existing behavior. See
  [What PhotonTest reads](../PHOTONTEST_AND_REALTEST.md#1-what-photontest-reads).
- **Account interest**: qualifying nonzero RTS balance rates select `balances_v1`.
  It posts from prior-close balances by elapsed calendar days over 365.25, before
  fills; hourly data posts once per date. This is a deliberate change from the
  earlier per-bar model. See the Interest row in [What PhotonTest reads](../PHOTONTEST_AND_REALTEST.md#1-what-photontest-reads).
- **TestScan**: scan formulas are preserved as ignored output metadata; Photon does
  not run them as a scan. A script whose `scan.csv` is missing may
  produce an import warning for its unavailable output item. That warning does not
  make the corresponding trading formula a source error. See [PhotonTest's own rules](../PHOTONTEST_AND_REALTEST.md#3-photontests-own-rules).

Remaining limits are listed in [Not supported](../PHOTONTEST_AND_REALTEST.md#4-not-supported).
