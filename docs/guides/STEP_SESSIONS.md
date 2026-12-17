# Step sessions

A step session repeats one backtest as new bars arrive, without simulating the
whole history again each time. Its result after every step equals a fresh full run
on the same data, and you can check that at any time.

Use it when you rerun the same portfolio again and again on growing data, for
example once per new bar. It needs only the installed package; the example below
uses made-up data.

## How it works

- You write a function `run(end)` that does one ordinary full run on the data up to
  `end` and returns its result.
- `session.advance(end)` calls that function. Loading, indicator preparation and
  result building run exactly as in a full run. Only the bar-by-bar simulation is
  shortened: if nothing changed before a saved snapshot, the simulation continues
  from that snapshot instead of from the first bar. Resumed advances use the
  compiled core when the run is core-eligible.
- The session compares the new run with the previous one first. If an earlier bar
  changed (a revised price, a different option or strategy), it resumes from an
  older snapshot or simply runs from the start. It never reuses state that the
  change could affect.
- `session.verify(end)` runs a plain full run on the same data and returns `True`
  when the two results are identical.

## Example

Save this as `step_session.py` and run it.

```python
import numpy as np
import pandas as pd
import photontest as pt
from photontest.engine.session import StepSession

# Five made-up symbols, 300 business days of random-walk prices.
rng = np.random.default_rng(7)
dates = pd.bdate_range("2023-01-02", periods=300)
frames = []
for symbol in ["AAA", "BBB", "CCC", "DDD", "EEE"]:
    close = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(dates))))
    open_ = close * (1 + rng.normal(0, 0.003, len(dates)))
    frames.append(pd.DataFrame({
        "date": dates, "symbol": symbol,
        "O": open_, "H": np.maximum(open_, close) * 1.005,
        "L": np.minimum(open_, close) * 0.995, "C": close, "V": 1_000_000.0,
    }))
data = pd.concat(frames).set_index(["date", "symbol"]).sort_index()

strategy = pt.AdvancedStrategy(
    name="TrendDemo", side="long",
    entry_setup="C > MA(C, 50) and ROC(C, 20) > 0", setup_score="ROC(C, 20)",
    exit_rule="C < MA(C, 50)", max_positions=3, qty_type="percent", quantity=0.3,
)

def run(end):
    """One ordinary full run on the data up to and including `end`."""
    visible = data[data.index.get_level_values("date") <= end]
    return pt.run_backtest_advanced_fast(strategy, visible, initial_capital=100_000)

session = StepSession(run)
first = session.advance(dates[249])          # an ordinary full run on 250 days
print("first:", first.fallback)

for end in dates[250:255]:                   # one new day at a time
    report = session.advance(end)
    print(end.date(), "resumed from row", report.resumed_from,
          f"in {report.seconds:.2f}s", "equity", round(session.result["final_equity"], 2))

print("same as a fresh full run:", session.verify(dates[254]))
```

The output looks like this (times vary):

```text
first: first run
2023-12-18 resumed from row 248 in 0.19s equity 108417.74
2023-12-19 resumed from row 249 in 0.05s equity 108518.97
2023-12-20 resumed from row 250 in 0.05s equity 108172.93
2023-12-21 resumed from row 251 in 0.07s equity 109139.74
2023-12-22 resumed from row 252 in 0.05s equity 110240.26
same as a fresh full run: True
```

Each step replays only the last few bars. `session.result` always holds the
latest result, in the same form a full run returns.

## The advance report

`advance()` returns an `AdvanceReport` and also appends it to `session.reports`:

| Field | Meaning |
|---|---|
| `bars`, `previous_bars` | Bars in this run and in the previous one. |
| `changed_row`, `changed_field` | The first bar where this run's inputs differ from the previous run, and what differed. |
| `resumed_from` | The snapshot bar the simulation continued from, or `None`. |
| `fallback` | Why the simulation ran from the start, or `None` when it resumed. |
| `seconds`, `simulation_seconds` | Time for the whole run and for its simulation part. |

Common `fallback` values: `first run`; `no snapshot at or before row N (...)` when
a change reaches back before the saved snapshot; `Python strategy hooks` (see
below); `no resumable simulation in this run` when `run` did not reach the engine's
simulation.

## Verify

`session.verify(end)` costs one more full run. It compares a fingerprint of the
whole result, so any difference in trades, equity, positions or warnings makes it
return `False`. It keeps only the fingerprint of the session's result while the
full run works, so memory use stays at one run. The session can keep advancing
afterwards.

Verify after you change how `run` builds its inputs, and from time to time in
long-running use.

## Limits

- Sessions live in memory only. Nothing is written to disk, and a new process
  starts with a full run.
- `run` must be deterministic: the same `end` must give the same data, strategies
  and options. The session detects changes in what the simulation sees, not
  changes to anything else your function does.
- Every advance still loads and prepares all of the data. Only the simulation is
  shortened, so the saving is largest when the simulation dominates.
- Strategies with Python hooks (`on_bar` or `compile_targets`) always run from the
  start (`fallback` is `Python strategy hooks`). The result is still correct.
- A short live-cycle replay stays on the Python loop because compiling its program
  costs about as much as replaying one or two new bars. Longer catch-ups use the
  compiled core when the run is eligible. There is no length threshold option.
