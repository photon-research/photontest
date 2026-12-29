# RTS script analysis API

For an existing RTS session, `GET /api/sessions/{session_id}/script-numbers`
returns `{numbers: [{name, value, file, line, col, end_line, end_col}]}`.
Positions are 1-based and end-exclusive. Names use `scope.item@line:col`;
Parameters use their name, and included files prefix the name with their path.
Comments, quoted strings and calendar dates are excluded. Source edits preserve
all other authored characters; Include variants execute an expanded snapshot
with the original namespaces and relative data paths. Source files are never saved.

`POST /api/sessions/{session_id}/script-sweeps` accepts:

```json
{"numbers":["hold.quantity@6:15"],"mode":"random","pct":10,"n":50,"seed":42,"workers":2,"data":"/path/bars.csv"}
```

Use actual names from `script-numbers`. `list` takes `values: {name: [values]}`
(or a list for one number). `pct` creates an `n`-point grid from minus to plus
`pct` percent of each baseline value; with `n:1` it uses the baseline. `list`
and `pct` form the Cartesian grid. `random` draws `n` uniform variants in those
bounds, or samples the explicit values when supplied. Omitting `numbers` selects
all literals. Workers are bounded to 1–4; grids are bounded to 10,000 variants.
Every submitted configuration, including failed trials, is recorded in the shared
TrialRegistry. `n_trials` counts distinct scripts accumulated for the source
family and dataset identity across seeds/search spaces; reruns are deduplicated.
Authored output exports are redirected to temporary files for every variant.

`POST /api/sessions/{session_id}/alone-runs` accepts
`{workers: 1, data?: path|object, portfolio_run_id?: id}`. It runs the full book
unless a completed run of the current session source is supplied, then each
strategy and StatsGroup independently with its applicable caps and dependencies.
It keeps Data, Library and templates, and trims group membership to the remaining
strategies. Runs that cannot resolve references after isolation remain failed rows.
Missed trades are entries present alone and absent from the full book, compared
by entry timestamp, symbol and strategy (including repeated entries). If the full
run has refused-entry evidence for the same setup, the row carries its reason,
reason code and cap owner; otherwise its reason is `earlier trades differed`.
Refusal dates refer to the allocation opportunity bar, so they match the entry date; no signal-day shift is inferred.

Both POSTs return the existing `SweepOut` with status 201. Poll
`GET /api/sessions/{session_id}/script-sweeps/{sweep_id}` for
`{sweep, runs, analysis}`; cancel with the existing
`DELETE /api/sessions/{session_id}/sweeps/{sweep_id}`. Existing
`/ws/sweeps/{sweep_id}` emits `sweep_started`, `run_completed`/`run_failed`, and
`sweep_completed`. Child runs use `runs.sweep_id` and retain their source snapshot.

For sweeps, `analysis` contains `variants` (variant_id, numbers, status, metrics,
equity, trades, run_id), `n_trials`, `registry_key`, `seed`, `equity_fan`
(dates and percentile arrays keyed 5/25/50/75/95), `number_curves` (points where
other selected numbers equal baseline), and a two-number `grid` of x/y/metrics
points. Metrics are NetProfit, CAGR, MaxDD, Sharpe, MAR and Trades from the existing
calculator. Daily equity uses each reporting session's final mark (the existing intraday session aggregation); the random fan
uses only dates shared by completed variants, with no extrapolation. Undefined
metrics are null. Alone analysis contains `units` and `missed_trades`;
`in_book` of a unit has the trades and net profit of its strategies inside the full book.

MCP exposes `list_numbers`, `sweep_script` and `alone_runs`. Supply `session_id`
when Desk is running, or `path`/`source_text`. Runs use Desk when discovered and
return its sweep/session IDs; `wait` defaults to true, `wait_s` to 600 (0–600).
When Desk is absent they return the same analysis inline with `desk_running:false`.
Sweeps and alone jobs require `write_safe`; literal listing permits read-only.
See `photontest/rts_variants.py` for the Python API and response contract.
