# PhotonDesk Architecture

Status: current architecture reference for PhotonDesk (React + FastAPI). `docs/historical_plans/` and `SESSION_HANDOFF_2026-03-29.md` are historical context, not current authority.

Detailed system design, component reference, data flow, and invariants for PhotonDesk.

For quick start and usage, see the [README](../README.md).
For design rationale, see the design spec.

---

## Core Mental Model

**Session** is the first-class entity. A session bundles:
- Strategy/portfolio configuration (PortfolioConfig JSON)
- Data source + date range + engine options
- Run history (ordered, immutable snapshots)
- Agent conversation history

**Design principle:** "Feels like a REPL, remembers like a lab notebook."

Each **Run** creates an immutable snapshot of the config at execution time. Runs are numbered sequentially per session (#1, #2, #3...). Editing config after a run doesn't invalidate history — the snapshot preserves what was actually run.

**Workspaces** (4 slots) are virtual desktops. Each has independent tab layout, session list, and name. Switchable via Alt+1..4.

---

## System Architecture

```
                    Browser (localhost:3201)
                    =======================
    ┌──────┬────────────┬──────────────────────────┬──────────┐
    │ Act. │  Sidebar   │    FlexLayout Main        │  Agent   │
    │ Bar  │  Panel     │    (dockable tabs)         │  Panel   │
    │ 44px │  ~220px    │                            │  ~260px  │
    └──┬───┴─────┬──────┴────────────┬───────────────┴────┬─────┘
       │         │                   │                    │
       └─────────┴─────────┬─────────┴────────────────────┘
                           │
                    Zustand stores (4)
                    sessionStore, agentStore,
                    workspaceStore, themeStore
                           │
                    API client layer (src/api/)
                    apiFetch, apiGet, apiPost, apiPut, apiDelete
                           │
              ┌────────────┼────────────┐
              │ HTTP       │ WS
              ▼            ▼            ▼
         REST API     WebSocket
         /api/*     /ws/runs/{id}
              │            │            │
              └────────────┼────────────┘
                           │
                    FastAPI (localhost:3200)
                    =======================
                    Routes (one router per area)
                           │
                    Services layer
                    ┌──────┼──────────────────────┐
                    │      │                      │
              SessionStore RunManager       AgentService
              RunStore     (pub/sub)        (read-only LLM chat)
              WorkspaceStore                      │
              AgentMessageStore                   │
                    │                      photontest engine
                    ▼                      (via adapter import)
              SQLite (WAL mode)
              ~/.local/share/photondesk/photondesk.db
```

---

## Backend

### Application Lifecycle

`main.py` uses FastAPI's lifespan context manager:
1. **Startup:** Create data directory, initialize SQLite (schema + WAL mode), instantiate the service singletons as module globals in `main.py`
2. **Shutdown:** Close database connection

Services are module-level singletons in `main.py`; routes read them through small getters (for example `_get_run_manager()`).

### Database Schema

Core tables are below. Feature tables also hold sweeps, optimizations, experiments, analysis jobs, journal entries, trade annotations, library roots and saved comparisons (see `backend/photondesk/db.py` and the stores).

| Table | Primary Key | Purpose |
|-------|-------------|---------|
| `sessions` | `id` (TEXT, 12-char hex UUID) | Strategy config, workspace assignment, timestamps |
| `runs` | `id` (TEXT) | Immutable config snapshot + metrics + equity + trades |
| `agent_messages` | `id` (TEXT) | Conversation history per session |
| `workspace_layouts` | `workspace_id` (INT 0-3) | Workspace names + flexlayout JSON |

**Key constraints:**
- `runs.session_id` foreign key to `sessions.id` with CASCADE delete
- `agent_messages.session_id` foreign key to `sessions.id`
- `runs.run_number` auto-incremented per session (not global)
- WAL mode + `check_same_thread=False` for async compatibility

### Services

The core services are below. `backend/photondesk/services/` also holds the sweep, optimize, walk-forward, Monte Carlo, library, comparison and live-bridge services.

| Service | Responsibility |
|---------|---------------|
| `SessionStore` | CRUD for sessions table. Search with regex word-boundary matching. |
| `RunStore` | CRUD for runs table. Config snapshots are stored at run creation time. |
| `RunManager` | Runs each backtest in an isolated worker subprocess (`photontest.app_services.worker.worker_main`). Publishes progress events via asyncio.Queue pub/sub for WebSocket streaming. |
| `AgentService` | Optional read-only LLM copilot. Sends bounded, redacted active-session context with no tools or write/run/live authority. |
| `AgentMessageStore` | Persist/retrieve/clear local user and assistant conversation history per session. |
| `WorkspaceStore` | CRUD for workspace_layouts table (exactly 4 entries, IDs 0-3). |

### API Surface

Each feature area has one router in `backend/photondesk/routes/`, mounted under `/api` (sessions, runs, sweeps, optimizations, experiments, analysis, data, library, live, settings, and others). WebSocket progress is at `/ws/runs/{run_id}`. With the backend running, `/docs` lists every endpoint.

### Run Execution Pipeline

```
POST /api/sessions/{id}/run
    │
    ▼
RunManager.submit_run()
    ├── RunStore.create_run()           # Insert pending run, snapshot config
    └── background task: _run_worker_core()
            ├── wait for a free run slot
            ├── start worker_main (long-lived WorkerHost, or a fresh subprocess)
            │       └── run_full_backtest()   # load data, engine, metrics
            ├── publish worker progress events to the WebSocket
            └── RunStore: persist the result, or record the failure
```

### WebSocket Pub/Sub

Module-level `asyncio.Queue` per run_id. Not Redis — suitable for single-server deployment.

```python
_run_subscribers: dict[str, list[asyncio.Queue]] = {}

subscribe_run(run_id) -> Queue     # Register listener
unsubscribe_run(run_id, queue)     # Cleanup
_publish_run_event(run_id, event)  # Broadcast to all queues
```

The `/ws/runs/{run_id}` endpoint reads from the queue and sends JSON frames. 30-second keepalive pings.

---

## Frontend

### Component Hierarchy

```
App
└── AppShell                           # Root layout container
    ├── ActivityBar                     # Left icon strip + workspace buttons
    ├── SidebarPanel                    # Session list (sessions mode) or settings
    │   └── ThemeToggle                 # Light/dark switch
    ├── FlexLayoutContainer             # Dockable tab manager (flexlayout-react)
    │   └── TabContent                  # Routes tab type to component:
    │       ├── SessionTab              # Strategy editor + results
    │       │   ├── EditorToolbar       # Mode toggle, data picker, Run button
    │       │   │   └── DataSourcePicker
    │       │   ├── StrategyEditor      # Guided form mode
    │       │   │   ├── StrategyCard    # Per-strategy fields
    │       │   │   └── ExpressionField # CodeMirror with photontest-lang
    │       │   ├── RawJsonEditor       # Raw JSON mode
    │       │   ├── RunProgressBar      # WebSocket progress (0-100%)
    │       │   └── ResultsPanel        # Beside the editor (ResizablePanel)
    │       │       ├── RunHeader       # Period, benchmark; Details: runs, data, core, notes, log
    │       │       ├── KeyStrip        # The seven key numbers, seen from every tab
    │       │       └── TabBar + views  # Six tabs and their views (src/utils/resultViews.ts)
    │       ├── CompareTab              # Cross-session comparison
    │       │   └── RunDiffView         # Config/metrics diff
    │       ├── DataExplorerTab         # Data catalog browser
    │       │   └── DataQualityPanel    # Quality analysis
    ├── AgentPanel                      # Optional right docked copilot
    └── CommandPalette                  # Ctrl+K overlay
```

### State Management (Zustand)

4 stores, each with a clear responsibility:

| Store | State | Side Effects |
|-------|-------|-------------|
| `sessionStore` | sessions[], activeSessionId, loading, error | API calls for CRUD, filtered by workspace_id |
| `agentStore` | messages (per-session map), sending | One blocking JSON chat request and local history |
| `workspaceStore` | names[], activeIndex, loading | API calls for load/save |
| `themeStore` | theme ("dark"/"light") | localStorage + document attribute |

**Pattern:** Stores encapsulate API calls. Components consume via `useStore((s) => s.field)` selectors. No direct API calls from components.

### API Client Layer

Base client (`src/api/client.ts`) provides typed wrappers:
- `apiFetch<T>(path, options)` — Generic fetch with error handling
- Typed per-domain modules: `sessions.ts`, `runs.ts`, `agent.ts`, `data.ts`, `workspaces.ts`
- `ApiError` class with status code and message

Two transport types:
1. **HTTP REST** — Standard JSON request/response for all CRUD
2. **WebSocket** — `/ws/runs/{id}` for real-time run progress

### FlexLayout Integration

`FlexLayoutContainer` wraps `flexlayout-react` (VS Code-style docking):
- Layout model stored per workspace in localStorage
- Key is `workspace-{index}`, changes on workspace switch
- Exposed methods via ref: `addSessionTab()`, `addCompareTab()`, `addDataExplorerTab()`, `resetToDefault()`
- Tab deduplication: opening an already-open session activates existing tab
- `TabContent` routes tab type constant to React component

Tab types defined in `src/types/tabs.ts`:
```typescript
TAB_TYPES = { WELCOME, SESSION, COMPARE, DATA_EXPLORER }
```

### Expression Language (CodeMirror 6)

Custom stream parser in `src/codemirror/photontest-lang.ts`:

| Token Type | Examples |
|-----------|---------|
| Price variables | `O`, `H`, `L`, `C`, `V` |
| Position variables | `bars_held`, `fill_price`, `is_exit` |
| Bar context | `BarNum`, `EndOfDay` |
| Functions | `RSI()`, `MA()`, `EMA()`, `ATR()`, `Cross()` |
| Indicators | `ma_20`, `rsi_14`, `atr_10`, `macd_12_26` |
| Operators | `>`, `<`, `>=`, `<=`, `==`, `!=`, `&`, `|` |
| Lookback refs | `[1]`, `[2]`, `[N]` |
| Aggregate prefix | `all:`, `any:`, `sum:`, `avg:` |

Autocompletion via `@codemirror/autocomplete` — variables, functions with detail/info, indicator examples.

### Real-Time Progress

`useRunProgress` hook:
1. Opens WebSocket to `/ws/runs/{runId}` on mount
2. Parses message types: `started`, `progress`, `completed`, `failed`
3. Returns `{ phase, percent, done, error }`
4. `RunProgressBar` renders as thin indigo bar (green on complete, red on error)
5. Auto-closes WebSocket on unmount or runId change

### Theme System

- `themeStore` manages `"dark"` / `"light"` preference
- Stored in `localStorage("photondesk-theme")`
- Applied as `document.documentElement.setAttribute("data-theme", theme)`
- Initialized in `main.tsx` before React render to prevent flash
- CSS uses `[data-theme="dark"]` / `[data-theme="light"]` selectors

---

## Design Invariants

These are properties the system must maintain. Violating them is a bug.

### Session Invariants

1. **Runs are immutable.** Once created, a run's `portfolio_config`, `data_source`, `metrics`, `equity_series`, and `trades` never change. Only `status` transitions: `pending` -> `running` -> `completed|failed`.

2. **Run numbers are sequential per session.** `run_number` is `MAX(run_number) + 1` within a session, never global. Deleting runs doesn't renumber.

3. **Config snapshots are independent.** Editing session config after run #3 doesn't affect run #3's stored config. Each run is a self-contained record.

4. **Sessions belong to exactly one workspace.** `workspace_id` is an integer 0-3. Changing workspace clears active session selection and re-fetches the session list.

5. **Deleting a session cascades.** All runs and agent messages for that session are deleted.

### Workspace Invariants

6. **Exactly 4 workspaces exist.** IDs 0-3. Cannot create or delete workspaces, only rename them.

7. **Tab layout is per-workspace.** Switching workspace swaps the entire FlexLayout model. Each workspace's layout is independently persisted to localStorage.

8. **Workspace names persist to server.** Names are saved via `PUT /api/workspaces` and loaded on app mount.

### Agent Invariants

9. **Agent is session-scoped.** Each session has its own conversation. Switching active session switches agent context.

10. **Agent tools operate on the active session.** `run_backtest` runs the current session's config. `update_strategy` modifies the current session. Results are associated with the current session.

11. **Conversation history is persistent.** Messages survive browser refresh (stored in SQLite). `DELETE /history` is explicit.

### UI Invariants

12. **Debounced saves.** Config edits debounce to 1 second before hitting the backend. No save-on-every-keystroke.

13. **Error boundaries per tab.** A crash in one tab doesn't take down the whole app. `ErrorBoundary` wraps each `TabContent` render.

14. **Keyboard shortcuts skip input fields.** `useKeyboardShortcuts` ignores events when focus is in `INPUT`, `TEXTAREA`, or `contentEditable` elements.

15. **Theme applies before first render.** `main.tsx` reads localStorage and sets `data-theme` attribute synchronously before `createRoot`, preventing flash of wrong theme.

---

## Data Flow Diagrams

### Create Session -> Edit -> Run -> View Results

```
User clicks "New Session"
    │
    ├── sessionStore.createSession()
    │       POST /api/sessions  -->  SessionStore.create()  -->  SQLite INSERT
    │       <-- SessionOut (id, name="Untitled", run_count=0)
    │
    ├── AppShell.handleOpenSession(id, name)
    │       FlexLayoutContainer.addSessionTab(id, name)
    │
    ├── SessionTab mounts
    │       GET /api/sessions/{id}  -->  load full config
    │       GET /api/sessions/{id}/runs  -->  load run history (empty)
    │
    ├── User edits strategy (guided or raw mode)
    │       onChange (debounced 1s)  -->  PUT /api/sessions/{id}
    │
    ├── User clicks "Run"
    │       POST /api/sessions/{id}/run
    │       --> RunManager.submit_run()  (returns the pending run)
    │           --> worker subprocess: run_full_backtest
    │
    │   Parallel: useRunProgress subscribes to /ws/runs/{run_id}
    │       RunProgressBar shows 0% -> 10% -> 50% -> 95% -> 100%
    │
    └── ResultsPanel renders metrics table + equity curve + trades table
```

### Agent Interaction

```
User types message in the optional docked AgentPanel
    │
    ├── agentStore.sendMessage(sessionId, message)
    │       POST /api/sessions/{id}/agent/chat
    │       --> AgentService builds bounded, redacted session/metric context
    │       --> LLMClient.chat(..., tools=None)
    │       <-- one JSON assistant response
    │
    └── AgentPanel renders the returned explanation. Stop waiting only aborts
        the browser request; the one server turn remains guarded until its
        provider call returns or times out.
```

---

## Testing Architecture

### Backend (pytest)

- **Framework:** pytest + pytest-asyncio + httpx
- **Pattern:** Async tests using `httpx.AsyncClient` with `ASGITransport`
- **Fixtures:** Fresh SQLite database per test (temp directory)

```bash
cd backend && python -m pytest -v
```

### Frontend Unit (Vitest)

- **Framework:** Vitest + React Testing Library + happy-dom
- **Pattern:** Tests colocated in `__tests__/` directories next to source

```bash
cd frontend && npm test
```

### Frontend E2E (Playwright)

- **Framework:** Playwright
- **Setup:** Automatically starts both backend and frontend servers

```bash
cd frontend && npm run test:e2e
```

---

## Dependencies

### Backend

| Package | Version | Purpose |
|---------|---------|---------|
| fastapi | >=0.115.0 | HTTP + WebSocket framework |
| uvicorn[standard] | >=0.34.0 | ASGI server |
| pydantic | >=2.0 | Request/response validation |
| pytest | >=8.0 | Testing (dev) |
| httpx | >=0.28.0 | Async test client (dev) |
| pytest-asyncio | >=0.25.0 | Async test support (dev) |

**Required:** `photontest` (the backend imports `photontest.app_services`; PhotonDesk ships inside the photontest wheel)

### Frontend

| Package | Version | Purpose |
|---------|---------|---------|
| react | ^19.1.0 | UI framework |
| zustand | ^5.0.12 | State management |
| flexlayout-react | ^0.8.19 | Dockable tab layout |
| codemirror | ^6.0.2 | Code/expression editor |
| plotly.js-basic-dist-min | ^3.4.0 | Charts (equity curves, etc.) |
| tailwindcss | ^4.1.8 | Styling |
| typescript | ^5.8.3 | Type safety |
| vite | ^6.3.5 | Build tooling + HMR |
| vitest | ^4.1.1 | Unit testing |
| @playwright/test | ^1.58.2 | E2E testing |

---

## Configuration

| Setting | Location | Default |
|---------|----------|---------|
| Database path | `backend/photondesk/config.py` | `~/.local/share/photondesk/photondesk.db` |
| Backend port | `backend/photondesk/config.py` | 3200 |
| Frontend dev port | `frontend/vite.config.ts` | 3201 |
| Data directories | `PHOTONDESK_DATA_DIRS` env var | System default |
| Theme | `localStorage("photondesk-theme")` | `"dark"` |
| Tab layouts | `localStorage` per workspace key | Default welcome tab |
