# Selector-First Operator Inspection Guide

Purpose: show exactly where selector summaries and frozen selector provenance are visible today across GUI, MCP, and live API surfaces.

## Fast Inspection Flow

1. For a backtest run, use MCP `get_run_result_summary` to inspect compact `selector_summaries`.
2. For a live deployment, open the GUI deployment detail page or call `GET /deployments/{id}/snapshot` to inspect the non-frozen selector preview.
3. After a live run is planned or approved, open the GUI run detail page or call `GET /runs/{id}` to inspect the frozen planned or approved selector provenance.
4. If the selector inspection block is missing, treat that as absence of valid selector provenance on that surface, not as proof that selectors were inactive.

## GUI Surfaces

### Live deployment detail

- Route: `/live/deployment/{deployment_id}`
- Source: `GET /deployments/{id}/snapshot`
- Card title: `Selector Preview`
- Meaning: current deployment portfolio contract preview only

Expected fields:

- `support_status=bounded_live_preview`
- `preview=yes`
- `frozen=no`
- `provenance_source=deployment_portfolio_contract`

If `selector_support` is absent from the API response, the GUI does not render the selector preview card.

### Live run detail

- Route: `/live/run/{run_id}`
- Source: `GET /runs/{id}`
- Card title: `Selector Support`
- Meaning: frozen planned or approved selector provenance on the canonical input-contract path

Expected fields:

- `support_status=bounded_live_preview`
- `preview=yes`
- `frozen=yes`
- `provenance_source=approved_input_contract` or `planned_input_contract`
- `input_contract_hash`

If the API omits `selector_support`, the GUI does not render the selector-support card.

## MCP Surfaces

### Compact inspection

- Tool: `get_run_result_summary`
- Field: `selector_summaries`

This is the preferred compact surface for selector-backed backtest runs. It returns small summary objects instead of the raw selector artifact blob.

### Full result inspection

- Tool: `get_run_result`
- Field: `selector_summaries`

Use this only when you also need the rest of the persisted run payload. `get_run_result_summary` is the normal inspection surface.

Fail-soft behavior:

- malformed selector summary items are filtered out of the compact MCP summary
- if no valid selector summaries remain, MCP returns an empty `selector_summaries` list rather than failing the whole summary call

## Live API Surfaces

### Deployment snapshot preview

- Endpoint: `GET /deployments/{id}/snapshot`
- Field: `selector_support`

Interpretation:

- this is a non-frozen current-config preview
- it is derived from the deployment portfolio reference
- it is not an approval artifact

The API emits this field only when selector provenance is present and mapping-shaped.

### Run detail frozen provenance

- Endpoint: `GET /runs/{id}`
- Field: `selector_support`

Interpretation:

- this is the frozen selector provenance used for planned or approved execution
- it carries `input_contract_hash` when available
- it is the operator-facing audit surface for the bounded live-preview selector slice

Fail-soft behavior:

1. the API prefers approved `input_contract` selector provenance when it is valid
2. if approved selector provenance is malformed, it falls back to the planned `input_contract`
3. if neither approved nor planned selector provenance is mapping-shaped and non-empty, the API omits `selector_support`

## Preview Versus Frozen

Never treat the two live surfaces as interchangeable.

- deployment snapshot preview: current config, non-frozen, useful before a run exists
- run detail: frozen planned or approved provenance, useful for approval audit and drift diagnosis

## Suggested Capture Sequence

If you want a repeatable operator walkthrough or screenshot set, capture these in order:

1. deployment detail page showing `Selector Preview`
2. dry-run or approval-created run detail page showing `Selector Support`
3. MCP `get_run_result_summary` output showing backtest `selector_summaries`
4. raw `GET /runs/{id}` response if you need the exact `input_contract_hash` and provenance source
