# Selector-First Extended-Hours Data Recipe

Chosen closure path: documented reproducible data recipe.

This repo closes the current extended-hours follow-through with a reproducible recipe instead of a checked-in market-data fixture.

Reason:

- realistic extended-hours bars are vendor-specific and often license-sensitive
- a documented recipe is easier to rerun on a user-owned local PhotonData store without committing a large artifact to the repo

## Target Scenario

Use this recipe for the canonical premarket workflow in `examples/strategy_library/intraday/selector_first_premarket_gap_and_go.py`.

Bounded recipe contract:

- symbols: `AAPL`, `NVDA`
- timeframe: `5m`
- market: equities
- backtest date span: `2024-07-08` through `2024-07-19`
- freeze contract: `09:29` pre-open freeze resolves to the last observed premarket bar before the RTH open
- session assumption: premarket bars exist before `09:29` and the regular session opens at `09:30` New York time

## Step 1: Ensure Local Extended-Hours Bars Exist

```python
import photondata as fd

fd.download(["AAPL", "NVDA"], start="2024-07-01", timeframe="5m")
bars = fd.get(
    ["AAPL", "NVDA"],
    start="2024-07-08",
    sync=False,
    realtime=False,
)
```

Notes:

- keep `sync=False` for reproducible reruns after the initial download
- keep `realtime=False` so the recipe never pulls partial “today” bars into the backtest
- if your PhotonData setup requires an explicit provider or source, record it alongside the run because it is part of selector provenance

## Step 2: Run The Bounded Premarket Workflow On Real Bars

Minimal PhotonTest-native shape:

```python
from photontest.data import load_flexdata
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from examples.strategy_library.intraday.selector_first_premarket_gap_and_go import create_strategy

symbols = ["AAPL", "NVDA"]
data = load_flexdata(
    symbols,
    start="2024-07-08",
    end="2024-07-19",
    market="equities",
    timeframe="5m",
    session="full",
    sync=False,
    realtime=False,
)

result = run_backtest_advanced_fast(
    create_strategy(symbols),
    data,
    initial_capital=100000.0,
    options={"engine": "photon", "timeframe": "5m", "bars_per_session": 6},
)
```

If you prefer GUI or MCP routing, keep the same bounded contract:

- `data_source="flexdata:AAPL,NVDA"`
- `start_date="2024-07-08"`
- `end_date="2024-07-19"`
- `engine_options={"engine": "photon", "timeframe": "5m", "flexdata_kwargs": {"sync": False, "realtime": False}}`

## Step 3: Regeneration Checks

Before calling the recipe “good enough,” verify these explicitly:

1. each chosen session has at least one premarket bar before `09:29`
2. the same dataset also contains the regular-session open at `09:30`
3. you record the market-data source or provider and the exact date span used
4. rerunning with `sync=False` reproduces the same selector provenance and input-contract identity

## When To Prefer A Shipped Fixture Later

Ship a checked-in fixture only if the team decides that:

- the data license allows redistribution
- the file stays bounded enough for normal test and example use
- the fixture becomes more valuable than the current documented recipe for repeated user onboarding
