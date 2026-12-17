# PhotonTest GUI — Design Principles

Status: historical design reference for the compatibility-frozen NiceGUI UI.

Scope: these principles and completion notes apply to the NiceGUI surface in
`photontest_gui/`. They are not a current product roadmap or live-certification
authority. PhotonDesk is the primary GUI; use
`photondesk/docs/WORKFLOW_MIGRATION_STATUS.md` for the workflow decision and
retirement gates.

The core loop for quant research is **Iterate → Inspect → Compare → Decide → Iterate**. Every UX decision minimizes friction in this loop.

---

## The 10 Principles

### 1. Run as Central Artifact ✅

> Every backtest is a first-class, immutable object.

**Implementation:**
- Run = RunSpec + Results (immutable once completed)
- Clone/Fork config → Run again (never modify existing)
- Every view is a projection of a selected Run
- Run header always visible (name, period, ID, portfolio)
- Primary actions: Clone, Edit Config, Re-run

### 2. Progressive Disclosure ✅

> Simple defaults for beginners, power tools for experts.

**Implementation:**
- Basic mode: 5-10 visible parameters
- Advanced mode: full parameter editor
- Command palette (Ctrl+K): type-to-action for experts
- Tooltips on all metrics with formulas/explanations

### 3. Workspace Model ✅

> Three-pane layout beats multi-page navigation for research workflows.

**Implementation:**
```
┌──────────┬────────────────────────────────┬───────────────────┐
│ NAVIGATOR│         WORKSPACE (Tabs)       │     INSPECTOR     │
│          │                                │                   │
│ ▸ Runs   │ ┌─────┬─────┬─────┬─────┐     │ Run: abc123       │
│ ▸ Folders│ │Over │Perf │Trade│Risk │     │ CAGR: 18.5%       │
│ ▸ Data   │ └─────┴─────┴─────┴─────┘     │ [Clone] [Re-run]  │
└──────────┴────────────────────────────────┴───────────────────┘
```
- Navigator: Runs, folders, portfolios, data
- Workspace: Tabbed analysis views
- Inspector: Context-sensitive details + actions

### 4. Two Primary Flows ✅

**Flow A: Run → Read → Decide**
- Create portfolio → set period → run → summary dashboard
- Every element clickable into deeper analysis

**Flow B: Compare → Explain Differences**
- Select runs → metric deltas, equity overlay, attribution diffs
- Config diff side-by-side
- Answer: "Is this improvement real, and what caused it?"

### 5. Semantic Ladder ✅

> Users need to know where they are.

**Hierarchy:**
```
Portfolio Run → Strategy → Symbol → Trade
```

**Implementation:**
- Breadcrumbs on analysis pages
- Consistent layout: summary → chart → table → distribution
- Click-to-drilldown on all aggregates

### 6. Explicit, Visible, Reversible State ✅

> Users should never wonder "why am I seeing this?"

**Implementation:**
- Filter bar shows all active filters
- Filter presets: save/restore filter combinations
- URL state: shareable links with view state
- Reset buttons on all filter controls

### 7. Separate Config from Exploration ✅

> Avoid mixing editing controls into analytic views.

**Implementation:**
- Exploration views are read-only + quick actions
- Editing in dedicated Config Editor
- On Save: new config revision
- On Run: new immutable run

### 8. Keyboard-Friendly & Fast ✅

> Power users live in this for hours.

**Implementation:**
- `Ctrl+K`: Command palette
- `Alt+D/P/R/A/C/S/G`: Page navigation
- `?`: Shortcuts overlay
- Background jobs with progress, cancel, notifications
- Lazy-load heavy views (Monte Carlo, etc.)

### 9. Explainability Everywhere ✅

> A powerful tool feels safe when it can explain itself.

**Implementation:**
- Every metric has tooltip: definition, formula, caveats
- Trade patterns: automated human-readable insights
- Walk-forward: consistency ratio, degradation analysis
- Regime analysis: per-regime performance breakdown

### 10. Portable Artifacts ✅

> Advanced users want to leave the GUI and continue in Python.

**Implementation:**
- Export: CSV (metrics, trades, equity), HTML reports
- Python snippets: copy code to load run in notebook
- JSON config export for reproducibility

---

## Implementation Status For `photontest_gui`

| Principle | Status |
|-----------|--------|
| 1. Run as Central Artifact | ✅ Complete |
| 2. Progressive Disclosure | ✅ Complete |
| 3. Workspace Model | ✅ Complete |
| 4. Two Primary Flows | ✅ Complete |
| 5. Semantic Ladder | ✅ Complete |
| 6. Explicit State | ✅ Complete |
| 7. Config/Explore Separation | ✅ Complete |
| 8. Keyboard-Friendly | ✅ Complete |
| 9. Explainability | ✅ Complete |
| 10. Portable Artifacts | ✅ Complete |

---

## Feature Matrix

| Feature | Principle | Implementation |
|---------|-----------|----------------|
| Command Palette | 2, 8 | `Ctrl+K` with fuzzy search |
| Run Folders | 1, 6 | Color-coded organization |
| Filter Presets | 6 | Save/restore filter combos |
| Walk-Forward | 9 | Window analysis, consistency |
| Regime Analysis | 9 | Bull/bear detection, per-regime stats |
| Trade Patterns | 9 | Time/streak/holding analysis |
| Monte Carlo | 9 | Shuffle/bootstrap simulations |
| HTML Reports | 10 | Dark/light themes, embedded charts |
| Python Snippets | 10 | Copy code for notebook |
| Bulk Operations | 1 | Multi-select, add to folder, delete |

---

## Key Insight

> If you implement only one meta-feature, make it this: **everything is a Run + Config diff + one-click clone/re-run**. That single decision drives clarity, makes comparisons natural, and prevents UX collapse as functionality grows.

---

*See also: `docs/GUI.md` for full documentation.*
