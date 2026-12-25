"""Pydantic models for PhotonDesk API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def validate_objective_label(value: str) -> str:
    if value.strip().lower().endswith("_oos"):
        raise ValueError(
            "optimization objectives cannot end in *_oos; use the unsuffixed metric. "
            "Ordinary optimization scores its full sample, while walk-forward applies the "
            "same metric to explicit in-sample and out-of-sample windows"
        )
    return value


def default_direction(objective: str) -> Literal["max", "min"]:
    """The objective's default direction. Same rule as the core's ``resolve_direction``, kept here
    because this module must import without photontest; tests/test_true_wfo.py pins the two."""
    return "min" if objective.strip() == "max_drawdown" else "max"


def fill_default_direction(model):
    """An omitted direction takes the objective's default, so a stored spec always says what ran."""
    if model.direction is None:
        model.direction = default_direction(model.objective)
    return model


class SessionCreate(BaseModel):
    name: str | None = None
    workspace_id: int = 0
    portfolio_config: dict | None = None
    data_source: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    engine_options: dict | None = None
    tags: list[str] = []
    notes: str | None = None
    source_text: str | None = None
    source_format: Literal["pts", "json", "rts"] | None = None
    source_sync_status: Literal["synced", "invalid"] | None = None
    source_diagnostics: list[dict] = []
    # X1: explicit authoring origin. None lets the store infer it (presence of
    # source_text => 'source', otherwise 'config').
    source_origin: Literal["config", "source"] | None = None
    # The .rts file an RTS session was opened from; its relative paths resolve here.
    origin_path: str | None = None
    # That file as it was read: encoding, newline, mtime_ns, size, sha256.
    origin_file: dict | None = None


class SessionUpdate(BaseModel):
    name: str | None = None
    workspace_id: int | None = None
    portfolio_config: dict | None = None
    data_source: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    engine_options: dict | None = None
    tags: list[str] | None = None
    favorite: bool | None = None
    notes: str | None = None
    source_text: str | None = None
    source_format: Literal["pts", "json", "rts"] | None = None
    source_sync_status: Literal["synced", "invalid"] | None = None
    source_diagnostics: list[dict] | None = None


class SessionOut(BaseModel):
    id: str
    name: str | None
    workspace_id: int
    portfolio_config: dict | None
    data_source: str | None
    start_date: str | None
    end_date: str | None
    engine_options: dict | None
    tags: list[str] = []
    favorite: bool = False
    notes: str = ""
    source_text: str | None = None
    source_format: Literal["pts", "json", "rts"] | None = None
    source_sync_status: Literal["synced", "invalid"] = "synced"
    source_diagnostics: list[dict] = []
    source_origin: Literal["config", "source"] = "config"
    origin_path: str | None = None
    origin_file: dict | None = None
    created_at: str
    updated_at: str
    run_count: int = 0
    # B17: engine options removed in 0.10, reported by GET /api/sessions/{id} only.
    removed_engine_options: list[dict] = []


class SessionSourceUpdate(BaseModel):
    source_text: str
    source_format: Literal["pts", "json", "rts"]


class SessionSummary(BaseModel):
    id: str
    name: str | None
    workspace_id: int
    run_count: int = 0
    last_sharpe: float | None = None
    tags: list[str] = []
    favorite: bool = False
    notes: str = ""
    origin_path: str | None = None  # the .rts file it was opened from
    created_at: str
    updated_at: str


class RunSummary(BaseModel):
    id: str
    session_id: str
    run_number: int
    status: str
    sharpe: float | None = None
    cagr: float | None = None
    max_dd: float | None = None
    trades: int | None = None
    target_fill_count: int | None = None
    target_episode_count: int | None = None
    error_message: str | None = None
    created_at: str
    duration_ms: int | None = None
    warning_count: int = 0
    favorite: bool = False
    tags: list[str] = []
    label: str | None = None
    notes: str = ""
    # Set when the run belongs to a sweep or an optimization (listed behind it).
    sweep_id: str | None = None
    optimization_id: str | None = None
    # "agent" for a run an external agent submitted (POST /api/rts/run).
    source_kind: str | None = None
    # A script's operation ("rts_test", "rts_optimize", ...); None for a backtest of a portfolio.
    kind: str | None = None
    # True for a script run that shows days its script has set aside: they are already viewed.
    shows_days_set_aside: bool = False


class RunListItem(BaseModel):
    id: str
    session_id: str
    session_name: str | None = None
    run_number: int
    status: str
    created_at: str
    duration_ms: int | None = None
    sharpe: float | None = None
    cagr: float | None = None
    max_dd: float | None = None
    cagr_mdd: float | None = None
    trades: int | None = None
    target_fill_count: int | None = None
    target_episode_count: int | None = None
    win_rate: float | None = None
    profit_factor: float | None = None
    warning_count: int = 0
    # L14: promote/shortlist a RUN.
    favorite: bool = False
    tags: list[str] = []
    label: str | None = None
    notes: str = ""
    sweep_id: str | None = None
    optimization_id: str | None = None
    source_kind: str | None = None


class RunPromoteUpdate(BaseModel):
    """Update a run's promotion state (L14): favorite flag and/or tags.

    Both fields are optional so a caller can flip the favorite flag without
    touching tags and vice versa.
    """

    favorite: bool | None = None
    tags: list[str] | None = None


class RunListPage(BaseModel):
    """Paginated envelope for GET /api/runs (X12).

    Carries the page of items plus the full filtered ``total`` so the UI can
    render accurate pagination without fetching every row.
    """

    items: list[RunListItem]
    total: int


class RunOut(BaseModel):
    id: str
    session_id: str
    run_number: int
    portfolio_config: dict | None = None
    data_source: str | None = None
    status: str
    error_message: str | None = None
    metrics: dict | None = None
    benchmark_metrics: dict | None = None
    equity_series: dict | None = None
    trades: list[dict] | None = None
    entry_signal_matches: int | None = None
    target: dict | None = None
    # The account's closed trades: best_five_share (of all winning trades' profit) and costs_paid; null when not known.
    trade_facts: dict | None = None
    duration_ms: int | None = None
    created_at: str
    logs: list[dict] | None = None
    optimization_id: str | None = None
    optimization_trial_id: int | None = None
    # L14: promote/shortlist a RUN.
    favorite: bool = False
    tags: list[str] = []
    label: str | None = None
    notes: str = ""
    receipt: dict | None = None
    started_at: str | None = None
    finished_at: str | None = None
    # v5: how the run's script was kept ('session', 'generated'); None before v5.
    source_kind: str | None = None
    # Set on a new run whose config equals the previous completed run's (its number).
    repeats_run_number: int | None = None
    # True when a run request returned this earlier run because nothing changed.
    reused: bool = False
    # True for a script run that shows days its script has set aside: they are already viewed.
    shows_days_set_aside: bool = False
    # None for an ordinary backtest; rts_test, rts_optimize, rts_scan or rts_orders otherwise.
    kind: str | None = None
    # RTS runs: {kind, tables: {name: {columns, rows}}, files: [{name, size}], warnings}.
    rts: dict | None = None


RunKind = Literal["backtest", "rts_test", "rts_optimize", "rts_scan", "rts_orders"]


class RunStart(BaseModel):
    kind: RunKind = "backtest"
    # Run even when nothing changed since the last run ("Run again anyway").
    rerun: bool = False
    include_pnl_attribution: bool | None = None
    include_refused_entries: bool | None = None
    engine_options: dict | None = None
    # rts_test only: show the days set aside alone, once, with the reason; reopen allows another look.
    open_holdout: str | None = None
    reopen: bool = False
    # rts_test only: the frozen script the portfolio's file is followed with (GET .../follow), instead of its text.
    follow: str | None = None


class OhlcBar(BaseModel):
    time: str  # ISO date string 'YYYY-MM-DD' (lightweight-charts v5 daily time)
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


class RunBarsOut(BaseModel):
    symbol: str
    bars: list[OhlcBar]
    note: str | None = None


class ProbeRequest(BaseModel):
    """Optional single-expression override for the one-click probe (X25)."""
    expression: str | None = None


class CompareFileRequest(BaseModel):
    """A trade file dropped on a run: its name and what it holds."""
    name: str
    text: str


class ExplainRequest(BaseModel):
    """One trade entry to explain (X-IDEA-01): strategy, symbol and allocation date.

    ``trade_index`` (into the run's trades) picks one of several entries on that day; without it, the first.
    """
    strategy: str
    symbol: str
    date: str
    trade_index: int | None = None


class ProbeStrategyOut(BaseModel):
    name: str
    entry_setup: str
    total_bars: int
    entry_matches: int
    match_rate: float
    symbols_with_matches: int
    total_symbols: int
    sampled: bool
    error: str | None = None


class ProbeOut(BaseModel):
    """Entry-signal match-rate probe across a session's strategies (X25)."""
    data_source: str
    max_dates: int
    strategies: list[ProbeStrategyOut]
    error: str | None = None


class CodeExportOut(BaseModel):
    """A runnable standalone Python script exported from a session/run (L13)."""
    filename: str
    code: str


class AgentMessageOut(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    created_at: str


class AgentChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


class AgentChatResponse(BaseModel):
    message: AgentMessageOut


# --- Library models ---


class LibraryRootOut(BaseModel):
    id: str
    label: str
    path: str
    builtin: bool
    accessible: bool


class LibraryRootCreate(BaseModel):
    path: str
    label: str


class LibraryFileMetadata(BaseModel):
    title: str
    description: str
    symbols: list[str] | None = None
    engine_options: dict | None = None
    strategy_count: int
    file_path: str


class LibraryEntry(BaseModel):
    name: str
    path: str
    type: Literal["dir", "file"]
    title: str | None = None
    description: str | None = None
    file_format: Literal["pts", "py", "rts"] | None = None
    strategy_count: int | None = None
    children: list["LibraryEntry"] | None = None


class LibraryLoadResult(BaseModel):
    portfolio_config: dict | None = None
    source_text: str
    source_format: Literal["pts", "py", "rts"]
    metadata: LibraryFileMetadata
    error: str | None = None
    # Absolute path of an .rts file (its relative paths resolve from here).
    origin_path: str | None = None
    # The .rts file as read (encoding, newline, mtime_ns, size, sha256).
    origin_file: dict | None = None
    # First-run starter only: still the shipped example, so Desk runs it once when it opens.
    run_on_open: bool = False


class DataFileOut(BaseModel):
    path: str
    name: str
    format: str
    size_mb: float
    modified: str | None = None
    rows: int | None = None
    columns: list[str] = []
    symbols: list[str] = []
    date_range: list[str] | None = None


class DataPreviewOut(BaseModel):
    path: str
    columns: list[str]
    rows: list[dict]
    row_count: int | None = None


class DataProviderOut(BaseModel):
    """A data source provider the engine accepts (see docs/data/DATA_SOURCES.md)."""
    id: str
    label: str
    # Whether the GUI can enumerate this provider's datasets/symbols in this
    # environment. When False, the UI offers a "browse by typing a symbol/
    # universe" affordance instead of a (fabricated) listing.
    browsable: bool
    # Whether the provider's backing library/catalog is importable/available
    # right now. Lets the UI show an honest disabled/empty state.
    available: bool
    # The `data_source` prefix used to reference this provider in a run config
    # (e.g. "flexdata:", "yfinance:"). None for the local-file provider.
    data_source_prefix: str | None = None
    # Short human hint for how to use the provider.
    hint: str = ""
    # L9: whether this provider's *symbols* can be enumerated in this environment
    # (distinct from `browsable`, which is file-listing). True only when the
    # backing library is importable AND exposes a symbol-enumeration API
    # (flexdata). The UI offers a "Browse symbols" affordance when True and the
    # type-a-symbol affordance otherwise.
    symbol_enumerable: bool = False


class DataSymbolsOut(BaseModel):
    """L9: enumerated symbols for a provider (when its library is installed).

    Always returns a 200 with an honest payload — when the backing library is
    missing or enumeration fails, `symbols` is empty and `reason` explains why,
    so the UI degrades to the type-a-symbol affordance instead of erroring.
    """
    provider: str
    # Whether the backing library is importable / enumeration is possible here.
    available: bool
    # Enumerated symbols (filtered by query, capped at limit).
    symbols: list[str] = []
    # Markets the provider can drill into (e.g. equities/futures/crypto) for
    # narrowing enumeration. Empty when not applicable.
    markets: list[str] = []
    # True when the listing was capped by `limit` (more symbols exist).
    truncated: bool = False
    # Human explanation when symbols is empty (library missing / not enumerable /
    # enumeration error). None when a normal listing was returned.
    reason: str | None = None


class WorkspaceLayout(BaseModel):
    workspace_id: int
    name: str
    layout_json: dict | None = None
    updated_at: str | None = None


# --- Sweep models ---


class SweepParamRange(BaseModel):
    min: float
    max: float
    step: float


class SweepParam(BaseModel):
    path: str
    values: list[int | float | str] | None = None
    range: SweepParamRange | None = None


class SweepSpec(BaseModel):
    params: list[SweepParam]
    sort_by: str = "Sharpe"
    sort_ascending: bool = False
    # Search strategy (L8). "grid" = full Cartesian product (default, original
    # behavior). "random" = sample `max_runs` distinct combos from the full grid
    # (seeded for reproducibility). "coarse" = stride each param's values so the
    # resulting grid stays within `max_runs` while keeping the extremes.
    search: Literal["grid", "random", "coarse"] = "grid"
    # Cap on resolved runs for random/coarse search. Ignored for grid.
    max_runs: int | None = None
    # Seed for reproducible random sampling. None -> a fixed default seed so a
    # given spec is still deterministic.
    seed: int | None = None


class SweepCreate(BaseModel):
    sweep_spec: SweepSpec


class SweepOut(BaseModel):
    id: str
    session_id: str
    sweep_spec: dict
    status: str
    total_runs: int
    completed_runs: int
    failed_runs: int
    best_run_id: str | None
    created_at: str
    updated_at: str


class SweepSummary(BaseModel):
    id: str
    session_id: str
    status: str
    total_runs: int
    completed_runs: int
    failed_runs: int
    created_at: str
    updated_at: str
    # "script" or "alone" for RTS script jobs (sweep_spec.kind); None for parameter sweeps.
    kind: str | None = None


class SweepRunResult(BaseModel):
    run_id: str
    run_number: int
    status: str
    params: dict[str, int | float | str]
    metrics: dict[str, float | None] | None
    duration_ms: int | None


class SweepDetail(BaseModel):
    sweep: SweepOut
    runs: list[SweepRunResult]


# --- Optimizer models (§4.a/§4.b) ---


class OptimizeParam(BaseModel):
    # target routing per spec §4.a: "engine.<opt>" | "strategy.<id>.<var>" | dot-path
    path: str
    values: list[int | float | str] | None = None
    range: SweepParamRange | None = None


class OptimizeSpec(BaseModel):
    params: list[OptimizeParam]
    objective: str = "sharpe"   # full-sample named preset OR safe expression (§4.a)
    direction: Literal["max", "min"] | None = None  # None: the objective's default
    method: Literal["grid", "random", "genetic", "bayesian"] = "grid"
    n_iter: int = 50
    seed: int = 0
    n_workers: int | None = None
    overfit_gate: bool = False
    max_trials: int = 5000

    @field_validator("objective")
    @classmethod
    def reject_false_oos_objective(cls, value: str) -> str:
        return validate_objective_label(value)

    @model_validator(mode="after")
    def default_direction(self):
        return fill_default_direction(self)


class OptimizeCreate(BaseModel):
    spec: OptimizeSpec


class WalkForwardOptimizeRequest(BaseModel):
    # TRUE walk-forward optimization (§4.b): re-optimize IS per window, freeze, apply OOS.
    params: list[OptimizeParam]
    objective: str = "sharpe"
    direction: Literal["max", "min"] | None = None  # None: the objective's default
    method: Literal["grid", "random", "genetic", "bayesian"] = "grid"
    n_windows: int = 3
    anchored: bool = True       # expanding IS; False = rolling
    # Bars the winner trades before each OOS window, so it opens with its positions (0 = flat). Mirrors the
    # research core DEFAULT_WFO_WARMUP_BARS=60; indicators read all earlier bars either way.
    warmup_bars: int = 60
    in_sample_bars: int | None = None  # windows_from_spec bridge (RealTest-style bar counts)
    oos_bars: int | None = None
    step_bars: int | None = None
    n_iter: int = 50
    seed: int = 0
    # R1.2b: capture the candidate x period OOS matrix so the overfit gate can compute honest
    # RC/SPA/PBO (and DSR); opt-in (default off) keeps the standard WFO path unchanged and the gate
    # then reports those stats as unavailable (explicit), not silently absent.
    capture_candidate_oos: bool = False
    error_policy: Literal["raise", "skip"] = "raise"

    @field_validator("objective")
    @classmethod
    def reject_false_oos_objective(cls, value: str) -> str:
        return validate_objective_label(value)

    @model_validator(mode="after")
    def default_direction(self):
        return fill_default_direction(self)


class OptimizationOut(BaseModel):
    id: str
    session_id: str
    spec: dict
    status: str
    total_trials: int
    completed_trials: int
    failed_trials: int
    best_run_id: str | None
    trial_summaries: list[dict]
    overfit: dict | None
    # Walk-forward optimization payload (per-window winners + paired IS/OOS metrics + WFE + stitched
    # OOS curve) for ``spec.method == 'wfo'`` rows; None for plain optimizations. Surfaced so the
    # OptimizeTab renders the WFO panel from the detail view rather than a separate fetch.
    wfo: dict | None = None
    research_provenance: dict | None = None
    error_message: str | None = None
    created_at: str
    updated_at: str


# --- Analysis models ---


class MonteCarloRequest(BaseModel):
    method: Literal["trade_shuffle", "returns_bootstrap", "block_bootstrap"]
    n_simulations: int = 1000
    seed: int = 0
    block_size: int | None = None  # block (stationary) bootstrap block length; None => sqrt(n)


class WalkForwardRequest(BaseModel):
    in_sample_bars: int
    oos_bars: int
    step_bars: int | None = None  # defaults to oos_bars at runtime


class AnalysisJobOut(BaseModel):
    job_id: str
    type: str
    method: str | None = None
    status: str
    progress: int = 0
    created_at: str
    duration_ms: int | None = None


class MonteCarloResult(BaseModel):
    job_id: str
    status: str
    method: str
    n_simulations: int
    duration_ms: int | None = None
    progress: int = 0
    percentile_curves: dict[str, list[float]] | None = None
    original_curve: list[float] | None = None
    metric_distributions: dict[str, list[float]] | None = None
    summary_stats: dict[str, dict[str, float]] | None = None
    original_rank: dict[str, dict[str, float | int]] | None = None


class WalkForwardResult(BaseModel):
    job_id: str
    status: str
    duration_ms: int | None = None
    progress: int = 0
    n_windows: int = 0
    windows: list[dict] | None = None
    oos_equity: dict | None = None
    full_sample_equity: dict | None = None
    wf_metrics: dict | None = None
    full_sample_metrics: dict | None = None
    efficiency_ratios: dict | None = None


# --- Phase J: Trade Annotations & Journal ---


class TradeAnnotationOut(BaseModel):
    id: str
    run_id: str
    trade_index: int
    content: str
    tags: list[str] = []
    created_at: str
    updated_at: str


class TradeAnnotationUpdate(BaseModel):
    content: str
    tags: list[str] = []


class JournalEntryOut(BaseModel):
    id: str
    session_id: str
    run_id: str | None
    title: str
    content: str
    entry_type: str
    created_at: str
    updated_at: str


class JournalEntryCreate(BaseModel):
    run_id: str | None = None
    title: str
    content: str
    entry_type: str = "note"


class JournalEntryUpdate(BaseModel):
    title: str | None = None
    content: str | None = None
    entry_type: str | None = None


# ---------------------------------------------------------------------------
# Comparison workbench (period stats, run labels)
# ---------------------------------------------------------------------------


class StatsRequest(BaseModel):
    """POST /api/stats: engine metrics for a date window of each run."""

    run_ids: list[str] = Field(min_length=1, max_length=50)
    period: Literal["full", "is", "oos", "year", "custom"] = "full"
    split_date: str | None = None
    start: str | None = None
    end: str | None = None
    baseline_run_id: str | None = None
    # "strategies": one row per strategy (plus a portfolio row) per run and window.
    scope: Literal["runs", "strategies"] = "runs"


class RunLabelUpdate(BaseModel):
    """PATCH /api/runs/{id}: a short run label and free-text notes."""

    label: str | None = Field(default=None, max_length=80)
    notes: str | None = Field(default=None, max_length=4000)


class RunSourceOut(BaseModel):
    """GET /api/runs/{id}/source: the script and resolved config a run used.

    ``source_kind`` is 'session' for the portfolio's own text at run time and
    'generated' when the text was written from the run's config (the source did
    not match the config, or the run predates kept scripts).
    """

    run_id: str
    session_id: str
    run_number: int
    label: str | None = None
    source_text: str | None = None
    source_format: str | None = None
    source_kind: str
    portfolio_config: dict | None = None


class SourceDiffLine(BaseModel):
    op: Literal["same", "del", "add", "gap"]
    a: int | None = None
    b: int | None = None
    text: str = ""


class RunSourceDiffOut(BaseModel):
    """GET /api/runs/{a}/source-diff/{b}: script lines and config changes, a -> b."""

    a: RunSourceOut
    b: RunSourceOut
    lines: list[SourceDiffLine]
    added: int
    removed: int
    config_changes: list[dict]


class SavedComparisonIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    session_id: str | None = None
    state: dict


class SavedComparisonUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    state: dict | None = None


class SavedComparisonOut(BaseModel):
    id: str
    name: str
    session_id: str | None = None
    state: dict
    created_at: str
    updated_at: str
