# PhotonDesk

A session-centric research GUI for [PhotonTest](../README.md) — strategy backtesting and analysis.

**Status:** v0.1.0 (pre-release)

## Quick Start

From a source checkout, follow the [source install](../README.md#quick-start).
Use a fresh virtual environment if you previously installed a wheel.
The built frontend ships with the source, so no Node.js is needed. From the repository root:

```bash
python -m pip install -e ".[gui]"
photondesk
```

After you change the frontend, rebuild it with `python -m scripts.build_photondesk_assets` (needs Node.js 20.19+
or 22.12+ and npm); the build is deterministic.

If you installed from a [beta release folder](../docs/guides/BETA_INSTALL.md),
activate the same environment and run these commands from that folder:

```bash
python -m pip install "$(ls photontest-*.whl)[gui]"
photondesk
```

A fresh PhotonDesk opens the Classic ETF Portfolio from `photontest quickstart` when it has saved its prices
(run `photontest quickstart` first). Without them it opens a starter script on a small synthetic dataset.

The launcher starts one same-origin loopback server on an available port,
protects API and WebSocket traffic with an ephemeral launch capability, and opens
the browser. The beta wheel includes the production React assets. Node.js is
only needed to build them from source.

For frontend development, install Node.js 20.19+ or 22.12+ and npm. From the
repository root:

```bash
npm --prefix photondesk/frontend ci
python -m scripts.photondesk_dev
# Frontend: http://127.0.0.1:3201
```

The development launcher starts the FastAPI backend on `http://127.0.0.1:3200` and the Vite frontend on `http://127.0.0.1:3201`. Use `python -m scripts.photondesk_dev --dry-run` to inspect the exact commands before starting processes.

The `photondesk` command is the supported product launcher; for source development,
use only `python -m scripts.photondesk_dev`. Direct Uvicorn and Vite launches are
unsupported, and the backend omits all live routes without a launcher capability.
The live screens are part of PhotonLive Pro, a separate paid product with a free trial:
without it the backend has no live routes and the Live button stays hidden.
Both supported launchers create the ephemeral local
capability used for API and WebSocket access. The installed same-origin launcher
delivers it through an HttpOnly cookie; the development launcher injects it at
the Vite proxy. Neither path exposes the capability to browser JavaScript or
accepts a separate browser bearer token. `PHOTONTEST_LIVE_API_TOKEN`, when
configured, remains an internal PhotonDesk-to-live-daemon credential and never
enters browser JavaScript.

## What It Does

PhotonDesk is the only supported GUI.

```
Edit strategy  -->  Run backtest  -->  Inspect results  -->  Iterate
```

**Key features:**
- **Sessions** — Each session bundles strategy config and run history. Runs are auto-versioned snapshots (#1, #2, #3...) so nothing is lost between iterations.
- **Dual-mode editor** — Guided form (field-by-field) or raw JSON, switchable mid-edit.
- **Expression language** — CodeMirror editors with syntax highlighting and autocomplete for PhotonTest expressions (`RSI(C,14) > 70`, `ma_20 > ma_50`).
- **Dockable tabs** — VS Code-style layout (flexlayout-react). Split, dock, rearrange.
- **4 workspaces** — Virtual desktops for parallel research themes (Alt+1..4).
- **Optional embedded copilot** — With `PHOTONDESK_EMBEDDED_AGENT=on` and valid shared LLM settings, one docked panel explains the active session. It is read-only; use the native controls or external MCP/`AgentSession` for work.
- **Run comparison** — Overlay equity curves + background-gradient stats table across experiments.
- **Data explorer** — Browse datasets, preview rows, run quality checks.
- **RealTest audit** — Pre-execution support-class findings for pasted RealTest source.
- **Command palette** — Ctrl+K for quick navigation and actions.

## Architecture Overview

```
Frontend (React 19 / Vite)          Backend (FastAPI / Python)
========================           ========================
Zustand stores                     Routes (REST + WebSocket)
  sessionStore                       /api/sessions
  agentStore                         /api/sessions/{id}/runs
  workspaceStore                     /api/sessions/{id}/agent
  themeStore                         /api/data, /api/workspaces
       |                             /ws/runs/{id}
       v                                   |
  API client layer  --- HTTP/WS --->  Services layer
  (src/api/)                           session_store.py
       |                               run_store.py
       v                               run_manager.py
  React components                     agent_service.py
  (layout, session,                         |
   results, compare,                        v
   data, agent)                       SQLite (WAL mode)
                                      photontest engine (adapter)
```

**Frontend:** React 19 + TypeScript + Tailwind CSS 4 + Zustand 5 + flexlayout-react + CodeMirror 6 + Plotly.js

**Backend:** FastAPI + Pydantic 2 + SQLite (sessions, runs, messages, layout, optimization and other feature stores; see backend startup for the current schema)

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed system design, invariants, and component reference.

### Optional embedded copilot

The server, not the browser build, controls this feature: set
`PHOTONDESK_EMBEDDED_AGENT=on` and restart PhotonDesk after changing the shared
`~/.local/share/photontest_gui/llm_settings.json` provider settings or environment
key override. The panel sends its chat text plus a bounded, redacted active-session
summary and latest metrics to that provider; it stores local user/assistant history.
It has no tools and cannot save, validate, run, probe, compare, optimize, or touch
live state. History reads/chat require ready provider settings, while history delete
remains available after disabling it. A request is one blocking JSON response; **Stop
waiting** only aborts the browser wait, so the provider turn may still finish.

## Project Structure

```
photondesk/
├── backend/
│   ├── photondesk/
│   │   ├── main.py              # FastAPI app, lifespan, CORS
│   │   ├── config.py            # DB_PATH, HOST, PORT
│   │   ├── db.py                # SQLite schema + connection
│   │   ├── models.py            # Pydantic request/response models
│   │   ├── routes/              # FastAPI routers, one per feature area
│   │   └── services/            # Stores, run manager, research and live-bridge services
│   ├── tests/                   # pytest + httpx
│   └── pyproject.toml
├── frontend/
│   ├── src/
│   │   ├── api/                 # HTTP + WS client layer
│   │   ├── stores/              # Zustand stores
│   │   ├── types/               # TypeScript interfaces
│   │   ├── components/          # React components
│   │   │   ├── layout/          # AppShell, FlexLayout, ActivityBar, Sidebar, AgentPanel
│   │   │   ├── session/         # SessionTab, StrategyEditor, ExpressionField, RunHistory
│   │   │   ├── results/         # ResultsPanel, TradesTable, equity charts
│   │   │   ├── compare/         # CompareTab, RunDiffView
│   │   │   ├── data/            # DataExplorer, DataQualityPanel
│   │   │   ├── agent/           # docked read-only chat components
│   │   │   ├── common/          # CommandPalette, ErrorBoundary
│   │   │   └── settings/        # ThemeToggle
│   │   ├── hooks/               # useRunProgress, useKeyboardShortcuts, useCommandRegistry
│   │   ├── codemirror/          # PhotonTest expression language (syntax + autocomplete)
│   │   └── utils/
│   ├── e2e/                     # Playwright tests
│   ├── package.json
│   └── vite.config.ts
└── docs/
    ├── 2026-03-26-photondesk-design.md    # Original design spec (historical)
    ├── ARCHITECTURE.md                     # System architecture reference
    └── historical_plans/                   # Past phase plans (historical)
```

## Development

### Running Tests

```powershell
# From the repository root

# Backend/API focused release gate
$env:PYTHONPATH=(Join-Path (Get-Location) 'photondesk\backend') + ';' + (Get-Location)
.venv\Scripts\python.exe -m pytest -q photondesk\backend\tests\test_runs_api.py photondesk\backend\tests\test_run_manager.py photondesk\backend\tests\test_validation_api.py photondesk\backend\tests\test_realtest_audit_api.py photondesk\backend\tests\test_ws.py
.venv\Scripts\python.exe -m pytest -q tests\test_photondesk_installed_runtime.py

# Frontend unit tests
cd photondesk\frontend
npm test

# Frontend E2E (Playwright starts isolated backend/frontend servers)
npm run test:e2e

# TypeScript project check
npm run typecheck

# Optional browser visual snapshots
cd ..\..
.venv\Scripts\python.exe -m pytest -q tests_playwright\
```

### API Health Check

With the development launcher running, use its capability-injecting frontend
proxy:

```bash
curl http://127.0.0.1:3201/api/health
# {"status": "ok", "version": "0.1.0"}
```

### Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `PHOTONDESK_DATA_DIRS` | (system default) | Comma-separated data directories for catalog |

### Database

SQLite at `~/.local/share/photondesk/photondesk.db`. Auto-created on first startup. WAL mode for concurrent reads.

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| Alt+1..4 | Switch workspace |
| Ctrl+K | Command palette (New RTS Script and every other action) |
| Ctrl+Enter | Run the script (Test for RTS), inside a script editor |
| Ctrl+Shift+Enter | Run the open script from anywhere (rebindable) |
| Ctrl+S | Save the script |
| Ctrl+E | Hide or show the editor |
| Ctrl+J | Toggle optional read-only copilot |
| Shift+? | All shortcuts (rebind in Settings) |

Ctrl+N is not used: the browser keeps it for a new window.
