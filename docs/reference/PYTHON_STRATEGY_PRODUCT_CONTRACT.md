# Registered Python strategy contract

PhotonTest supports bounded, trusted-local Python strategies. This is an escape hatch
for tested local code, not a plugin marketplace or security sandbox.

Use the top-level API:

```python
from photontest import (
    PythonParameter,
    PythonStrategy,
    register_python_strategy,
    run_backtest_protocol,
)

@register_python_strategy
class MyStrategy(PythonStrategy):
    strategy_id = "my_team.momentum"
    strategy_version = "1"
    required_timeframes = ("1d",)
    warmup_bars = 20
    parameter_schema = {
        "lookback": PythonParameter(int, 20, minimum=2, maximum=500),
    }
    # implement compile_entries() and evaluate_exit()
```

Registered strategies declare a stable ID, code/content identity, required timeframes,
warmup, validated parameters, deterministic seed policy, signal/decision timing and
versioned JSON state. `checkpoint()` binds state to the strategy ID/version/content and
parameters; restore rejects future state versions or identity drift.

Portfolio JSON/PTS uses `strategy_type: python`, `python_strategy_id`, and
`python_parameters`. PhotonDesk reads the same explicit registry. It never
accepts arbitrary uploaded/remote Python source. Strategy callbacks express decisions;
the engine owns pending orders, fills, costs, cash and account state. Product-managed
runs fail closed on callback exceptions and never publish a partial result as success.
Callback order prices, quantities, and slippage must be finite when supplied; invalid
values are contract errors. `strict_protocol_errors` defaults to `true`. Setting it to
`false` is an explicit legacy research-only compatibility opt-out that substitutes the
safe no-action/default value and must not be used as release or live evidence.

Order-mode and target-mode strategies run on the one engine (`engine/python_portfolio.py`), with
the engine's options, fills, costs, sizing and result records, on its Python loop (the compiled
core and the Rust glue refuse Python hooks); the result has `core_path: "python"`. Options that only the
Rust core keeps are refused by name, and so is a StatsGroup limit without `selector_mode="realtest"`. Order hooks decide at a bar's close and see the book,
equity and cash at that close; their orders fill from the next bar. Strategy fields the engine
supports (`max_setups`, `qty_price`, `qty_round`, `price_round`, `allow_missing_bar`,
`allow_no_volume`) apply as for DSL strategies. Mixed DSL/Python portfolios, data clocks,
named sessions, DailySetup and Day order duration are refused.

Product-managed Python runs execute callbacks in a spawned worker process by default.
`python_worker_timeout_seconds` is a finite positive timeout (300 seconds by default),
and `python_cancel_event` provides cooperative cancellation. Timeout or cancellation
terminates, then if necessary kills and reaps, the worker process and returns a typed
protocol error; PhotonDesk also owns a process group and cancels the complete worker
tree. `python_worker_boundary: diagnostic_in_process` is an explicit diagnostic
escape hatch only and marks the result degraded, so it cannot serve as release or live
evidence.

Current boundaries:

- trusted local code; process isolation is a lifecycle boundary, not a security sandbox;
- discovery is limited to registered strategies and, for script columns, the trust rule below;
  arbitrary plugin discovery and hot reload are unsupported;
- MCP and agents cannot supply or run Python source; an RTS script they run may name a
  trusted, installed column function (see Script columns below);
- live execution unsupported until a named broker/asset/timeframe cohort is separately
  certified;
- a strategy checkpoint covers strategy-owned state; the engine's durable live/account
  restart state remains governed by the separate live cohort ledger.

## Script columns

Script columns (`Column(...)` in an RTS Data section, `pt.Column(...)` in the Python API, and
functions marked with `@pt.column`) are trusted local code too, with their own boundary. The
[columns guide](../guides/COLUMNS_AND_LEARN.md) shows how to write and use them.

- Trust comes only from an installed package's `photontest.columns` entry point, or from the
  `PHOTONTEST_TRUSTED_COLUMN_MODULES` environment variable (comma-separated module names) of the
  process that runs the backtest. The named function must carry the `@pt.column` marker. A script,
  a saved config or an agent can name a column; none of them can make code trusted.
- Trust is checked before any import. `-check`, `expand` and MCP validation never import column code.
- `-test`, `-optimize`, `-orders` and MCP `run_rts_script` import and run trusted column code in the
  backtest's own process, not in the spawned worker that product-managed strategies use. There is no
  sandbox, and no separate timeout or cancellation inside a column call. PhotonDesk's per-run worker
  process still bounds a PhotonDesk run.
- PhotonDesk and the MCP server read `PHOTONTEST_TRUSTED_COLUMN_MODULES` from their own environment,
  so set it before starting them.
- Live and paper activation refuses a deployment with a script column until a later release.
