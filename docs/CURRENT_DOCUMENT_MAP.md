# Current documentation map

Last revised: 2026-12-10
Role: navigation only

This file routes readers to the authority for each question. It does not repeat
runtime state, support claims, test counts, branch names, or deployment history.

## Getting started

Short task guides. Each runs from an installed package on made-up data, except the
native comparison, which needs a source checkout and access to a RealTest service, the
portfolio books guide, which builds its data file from your own prices and cost model, and
the columns guide, whose example packages are in the source checkout.

- [Quick start](guides/QUICK_START.md): install, compiled-core warmup and cache
  checking, a first backtest and its results.
- [Step sessions](guides/STEP_SESSIONS.md): extend a run as bars arrive and verify it
  against a fresh run.
- [Import a RealTest script](guides/IMPORT_REALTEST_SCRIPT.md): audit, refusals,
  effective options and running the import.
- [Compare against native RealTest](guides/COMPARE_WITH_NATIVE_REALTEST.md): the
  RealTest service, `tools/realtest_api.py` and trade comparison.
- [Portfolio books](guides/PORTFOLIO_BOOKS.md): several strategies in one account:
  volatility targeting, volume, symbol and trade limits, a drawdown brake, measured
  costs, dividends, earnings dates, per-sleeve exposure and variants from Python.
- [Columns from your own code and from Learn](guides/COLUMNS_AND_LEARN.md): a Python or Rust
  function as a named column in a script, its trust rule and look-ahead checks; `Learn`, a model
  trained walk-forward on the script's formulas whose forecasts are a column, its targets,
  defaults and report (both backtests only).

These guides route to the references below for details; they do not replace them.

## Current product truth

| Question | Authority |
|---|---|
| Where are live trading, the live daemon and broker order shapes documented? | In PhotonLive Pro, a separate paid product with a free trial; its docs ship with it. This repository writes order sheets (`photontest -orders`) and never sends orders. |
| What are the current product and research limitations? | [`LIMITATIONS.md`](LIMITATIONS.md) |
| What changed, and how do saved engine options migrate? | [`CHANGELOG.md`](../CHANGELOG.md) and [removed engine options](reference/ENGINE_OPTIONS_QUICK_REF.md#removed-in-0100) |

## Intraday and mixed-timeframe implementation

- [Mixed-timeframe backtest guide and examples](reference/MIXED_TIMEFRAME_BACKTESTS.md)
- [Native comparison through the RealTest service](guides/COMPARE_WITH_NATIVE_REALTEST.md)

The mixed-timeframe backtest and native comparison guides cover research.

## Photon V3 and research

- Engine architecture:
  [`ENGINE_ARCHITECTURE.md`](reference/ENGINE_ARCHITECTURE.md)
- Engine options:
  [`ENGINE_OPTIONS_QUICK_REF.md`](reference/ENGINE_OPTIONS_QUICK_REF.md)
- Public DSL:
  [`DSL_REFERENCE.md`](reference/DSL_REFERENCE.md)
- Field legality and timing:
  [`DSL_FIELD_CONTEXT_MATRIX.md`](reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md)
- Metrics:
  [`METRICS_README.md`](reference/METRICS_README.md)
- Catalog datasets (`StoreValue`, `Prices:`, `MinOrder:`), generated from PhotonData's catalog:
  [`DATASETS.generated.md`](reference/DATASETS.generated.md)
- RealTest compatibility:
  [`REALTEST_COMPATIBILITY.md`](reference/REALTEST_COMPATIBILITY.md)
- PhotonTest and RealTest in one page (same, PhotonTest-only, different on
  purpose, not supported): [`PHOTONTEST_AND_REALTEST.md`](PHOTONTEST_AND_REALTEST.md)
- Each RealTest rule measured on native RealTest, with its result and status:
  [`REALTEST_MEASURED_RULES.md`](reference/REALTEST_MEASURED_RULES.md)
- Target-position mode:
  [`TARGET_POSITION_MODE.md`](reference/TARGET_POSITION_MODE.md)
- Capacity contract:
  [`CAPACITY_OCCUPANT_CONTRACT.md`](reference/CAPACITY_OCCUPANT_CONTRACT.md)
- Selector-first workflow:
  [`SELECTOR_FIRST_GUIDE.md`](guides/SELECTOR_FIRST_GUIDE.md),
  [`SELECTOR_FIRST_BOUNDED_WORKFLOW_QUICK_REFERENCE.md`](guides/SELECTOR_FIRST_BOUNDED_WORKFLOW_QUICK_REFERENCE.md),
  [`SELECTOR_FIRST_EXTENDED_HOURS_RECIPE.md`](data/SELECTOR_FIRST_EXTENDED_HOURS_RECIPE.md),
  and [`SELECTOR_FIRST_OPERATOR_INSPECTION.md`](guides/SELECTOR_FIRST_OPERATOR_INSPECTION.md).
  These are supporting guides; `DSL_REFERENCE.md` remains the single public
  syntax authority.

Photon V3 is the only current engine. Research output never authorizes broker
submission.

## PhotonDesk and agents

- PhotonDesk product and startup guide:
  [`photondesk/README.md`](../photondesk/README.md)
- PhotonDesk architecture:
  [`photondesk/docs/ARCHITECTURE.md`](../photondesk/docs/ARCHITECTURE.md)
- Client agent guide (install, `.mcp.json`/Codex registration, the RTS loop, limits):
  [`agent/AGENTS.md`](agent/AGENTS.md); RTS tools in detail:
  [`MCP_RTS_WORKFLOW.md`](guides/MCP_RTS_WORKFLOW.md)
- External Agent and MCP entry points:
  [`photontest_agent/session.py`](../photontest_agent/session.py) and
  [`photontest_mcp/server.py`](../photontest_mcp/server.py)

The optional embedded PhotonDesk copilot is a smaller read-only session-aware
surface. The external Agent/MCP remain the automation surfaces.

## Historical material

Dated plans, reviews and receipts from development are not part of this public
tree. Recorded results in any dated receipt remain valid only for their named
candidate; old commands and support claims are not current.

Git history is the compatibility and rollback record. Do not keep retired
runtime paths active merely to match an old document.
