//! Strategies and portfolio settings as the glue (`photontest/engine/rust/spec.py`) sends them (JSON).
use serde::Deserialize;
use std::collections::HashMap;

/// Node ids of the most-read strategy fields (`StrategySpec::fields`), so the bar loop does not look them up by
/// name for every candidate (over 100M lookups on a full crypto book run).
#[derive(Debug, Clone, Default)]
pub struct FieldIds {
    pub entry_setup: Option<usize>,
    pub entry_limit: Option<usize>,
    pub entry_stop: Option<usize>,
    pub quantity_expr: Option<usize>,
    pub entry_score: Option<usize>,
    pub qty_round: Option<usize>,
    pub price_round: Option<usize>,
    pub setup_skip: Option<usize>,
    pub entry_skip: Option<usize>,
    pub max_setups: Option<usize>,
    pub exit_stop: Option<usize>,
    pub exit_limit: Option<usize>,
    /// E1c QtyFinal: the post-allocation quantity that replaces a positive size.
    pub qty_final: Option<usize>,
}

impl FieldIds {
    fn of(fields: &HashMap<String, usize, std::hash::BuildHasherDefault<crate::ir::NodeHasher>>) -> Self {
        FieldIds { entry_setup: fields.get("entry_setup").copied(), entry_limit: fields.get("entry_limit").copied(), entry_stop: fields.get("entry_stop").copied(), quantity_expr: fields.get("quantity_expr").copied(), entry_score: fields.get("entry_score").copied(), qty_round: fields.get("qty_round").copied(), price_round: fields.get("price_round").copied(), setup_skip: fields.get("setup_skip").copied(), entry_skip: fields.get("entry_skip").copied(), max_setups: fields.get("max_setups").copied(), exit_stop: fields.get("exit_stop").copied(), exit_limit: fields.get("exit_limit").copied(), qty_final: fields.get("qty_final").copied() }
    }
}

#[derive(Debug, Deserialize, Clone, Copy, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum QuantityRound {
    #[default]
    Floor,
    Ceil,
    Round,
}

#[derive(Debug, Deserialize, Clone)]
pub struct StrategySpec {
    pub name: String,
    pub tracker: bool,
    pub scheduled: bool,
    /// +1 long, -1 short.
    pub side: f64,
    /// Node id of each lowered field ("entry_setup", "exit_rule", "entry_limit", ...). Looked up by name throughout
    /// the bar loop, so the map uses the cheap node hasher rather than SipHash.
    pub fields: HashMap<String, usize, std::hash::BuildHasherDefault<crate::ir::NodeHasher>>,
    /// The fields the bar loop reads for every candidate, resolved once (`fields` by name).
    #[serde(skip)]
    pub ids: FieldIds,
    /// "percent" (fraction of equity), "shares" or "value".
    pub qty_type: String,
    /// Constant quantity when `fields` has no "quantity_expr".
    pub quantity: f64,
    #[serde(default)]
    pub qty_round_step: f64,
    #[serde(default)]
    pub qty_round_mode: QuantityRound,
    #[serde(default)]
    pub qty_round_explicit: bool,
    #[serde(default)]
    pub price_round_explicit: bool,
    /// 543 row 15 ([PY] _compute_fill_price's fast path): the fill price takes slippage_bps + fee_bps in one
    /// multiplication; otherwise the fee multiplies after the slippage and the cost models (`PortfolioSpec::fee_bps`).
    #[serde(default)]
    pub fee_fast: bool,
    /// [PY] D1 rt_default_tick: without its own PriceRound the step is RealTest's default TickSize, 0.01 at or
    /// above a price of 1 and 0.0001 below, chosen by the price being rounded.
    #[serde(default)]
    pub default_tick: bool,
    #[serde(default)]
    pub ignore_dividends: bool,
    #[serde(default)]
    pub commission_fixed: Option<f64>,
    /// Entry and exit commission rates in bps of shares x fill price, precedence already resolved.
    #[serde(default)]
    pub fee_rates: [f64; 2],
    #[serde(default)]
    pub native_compounded: bool,
    /// Imported drawdown compounding ([PY] driver.py rt_drawdown_compounded).
    #[serde(default)]
    pub native_dd_compounded: bool,
    /// The native statistics start: the sleeve plus [PY] alloc_own_offset.
    #[serde(default)]
    pub native_start: f64,
    /// [PY] alloc_own_offset: the native start less the sleeve.
    #[serde(default)]
    pub native_offset: f64,
    /// E2c ordinary Reduce: the dollar floor a reduced entry must reach (Reduce: True is 1); None: no Reduce.
    #[serde(default)]
    pub reduce_floor: Option<f64>,
    /// C12 batch B ([PY] driver.py realtest_reduce_qty_round_steps): a QtyRound declaration moves Reduce's rounding
    /// after the allocation pass: the allocator reduces unrounded and the order's shares are floored to the step.
    #[serde(default)]
    pub reduce_round_after: bool,
    /// E3b ([PY] driver.py rts_previous_exit_levels): a failed stop (0) / limit (1) level keeps the last finite one,
    /// as an imported Min/Max over a previous level does.
    #[serde(default)]
    pub prev_exit_keep: [bool; 2],
    /// Explicit QtyPrice OrderPrice uses the order anchor in reporting; the default uses the fill.
    pub order_price_explicit: bool,
    /// E1c QtyPrice: FillPrice: the order is sized again at its fill price ([PY] _fill_one_entry, kernel
    /// _fill_scheduled / _fill_pending QP_FILL).
    #[serde(default)]
    pub qty_price_fill: bool,
    /// E1 ([PY] driver.py alloc_basis_code): 0 none, 1 combined (the account), 2 own (net equity), 3 start; S.Alloc
    /// is that basis times `alloc_scale`.
    #[serde(default)]
    pub alloc_basis: u8,
    #[serde(default = "one")]
    pub alloc_scale: f64,
    /// [PY] alloc_combined_rows: S.Alloc is the account (use_combined_equity without an allocation basis); else
    /// the strategy's own equity basis (a tracker always sizes from its own).
    #[serde(default = "yes")]
    pub combined_sizing: bool,
    pub max_positions: i64,
    pub max_same_category: Option<i64>,
    /// 0 = unlimited.
    pub max_per_turn: i64,
    /// "next_open" for an ExitRule exit at the next bar's open.
    pub exit_time: String,
    /// A limit tested against the closing print, independently of the market exit's timing.
    #[serde(default)]
    pub exit_limit_this_close: bool,
    /// C17 (W4.5): when ExitStop / ExitLimit is tested: 0 intraday (the resting order), 1 this_close (this bar's
    /// level against this close), 2 next_close (the previous bar's level against this close), 3 next_open (the
    /// previous bar's level against the previous close, filled at this open); [PY] kernel _close_exits / _open_exits.
    #[serde(default)]
    pub exit_stop_at: u8,
    /// C8 (W4.5): a PriceRound formula on a strategy clock reading the bar's own H/L/C/V: its step is the value
    /// visible at the symbol's previous observed base bar ([PY] compiler _compile_round_step, Wave Q3).
    #[serde(default)]
    pub price_round_prior: bool,
    #[serde(default)]
    pub exit_limit_at: u8,
    /// [PY] driver.py exit_stop_times / exit_limit_times: an ExitStop or ExitLimit time declared at a close, with or
    /// without its formula (spec.py _close_timed_levels; a close decision's valid-empty exit row reads it).
    #[serde(default)]
    pub close_timed_levels: bool,
    /// "next_open", or a market entry deferred to this bar's close.
    pub entry_time: String,
    /// Legacy implicit market timing with unshifted entry context fills this row's open.
    #[serde(default)]
    pub same_bar_open: bool,
    /// 543 row 10 ([PY] resolve_market_entry, price_on_market='close' without an EntryTime): a market entry of this
    /// NextOpen strategy fills at its fill bar's close, as a close fill (re-entry pass, close watermarks).
    #[serde(default)]
    pub market_close: bool,
    /// [PY] D11: a next-open market entry sized and capped at the previous grid row's close (its fill bar's open
    /// when that close is missing): any such entry of the sequential selector, and one without EntryTime (no
    /// RealTest timing defaults) of the RealTest selector.
    #[serde(default)]
    pub setup_close_anchor: bool,
    pub initial_capital: f64,
    /// Own statistical starting basis may differ from attributed capital under default allocations.
    #[serde(default)]
    pub statistics_initial_capital: Option<f64>,
    /// An order whose next bar is missing executes on the symbol's next available bar (else: no order).
    pub allow_missing_bar: bool,
    /// AllowMissingBar is not explicitly False: a Daily market order on intraday bars may carry past the next day.
    #[serde(default)]
    pub missing_bar_carry: bool,
    /// A daily strategy on an intraday test (decision on each UTC day's last bar, orders rest the next day).
    #[serde(default)]
    pub daily: bool,
    /// [PY] intraday_daily_clock: a Daily clock on intraday bars (`daily` without Weekly/Monthly native clocks).
    #[serde(default)]
    pub intraday_daily_clock: bool,
    #[serde(default)]
    pub weekly: bool,
    /// The strategy's formula clock is coarser than the execution grid.
    #[serde(default)]
    pub coarse_clock: bool,
    /// A strategy clock of the test's intraday bar size ([PY] compiler.py carry_missing's test clock; a named Session
    /// of that bar size included): a written AllowMissingBar carries its entry (`allow_missing_bar`).
    #[serde(default)]
    pub test_clock: bool,
    /// The strategy's native clock has per-symbol plans (a symbol-qualified Session).
    #[serde(default)]
    pub symbol_plans: bool,
    #[serde(default)]
    pub clock_id: Option<usize>,
    /// 0 permits no-volume bars, 1 requires positive volume, 2 permits zero volume with a non-flat OHLC bar.
    #[serde(default)]
    pub volume_mode: u8,
    pub day_order: bool,
    /// A scheduled Day entry order's expiry row by creation row: the first row after its session ([PY]
    /// order_timing.build_scheduled_window_maps over the strategy's windows), also on a native clock; empty without
    /// a clock context (the core's own day: a daily test's next row).
    #[serde(default)]
    pub day_expiry: Vec<i64>,
    /// Row 23 {TIF: Day} on a resting ExitStop / ExitLimit of a scheduled strategy: the level is frozen per logical
    /// session (`day_session`, by grid row: [PY] compiler day_session_index from order_timing
    /// .build_scheduled_window_maps), not per owner period ([PY] driver.py _scheduled_exit_owner_key).
    #[serde(default)]
    pub exit_stop_day: bool,
    #[serde(default)]
    pub exit_limit_day: bool,
    #[serde(default)]
    pub day_session: Vec<i64>,
    /// DailySetup's Daily clock when it is [PY]'s own Daily plan (a native clock), else None (the core's UTC days).
    #[serde(default)]
    pub daily_gate_clock: Option<usize>,
    /// [PY] D5 entry_quantity_expr_timing='fill_bar': the static quantity formula is read on the execution row.
    #[serde(default)]
    pub quantity_fill_bar: bool,
    /// EntrySkipEachBar: a resting entry re-checks EntrySkip on the previous base bar before each fill bar.
    #[serde(default)]
    pub entry_skip_each_bar: bool,
    #[serde(default)]
    pub max_pyramid: usize,
    /// E8: an explicit NextOpen price order: it fills at the open when the open qualifies, never inside the bar.
    #[serde(default)]
    pub price_at_open: bool,
    /// [PY] driver.py _rt_next_open_exit_release_mask (kernel _release_mask), its static part (spec.py
    /// _close_release_flags): a held position whose ThisClose ExitRule fires at this bar's close gives its slot to the
    /// bar's ThisClose entries before allocation.
    #[serde(default)]
    pub close_release: bool,
    /// 8b B ([PY] CompiledStrategy.attached_levels_read_account): limit/stop entries whose resting ExitStop,
    /// ExitLimit or ExitQty read the account: an exit attached to such an entry filled after the open phase reads
    /// the opening account with only its own fill.
    #[serde(default)]
    pub attached_levels_read_account: bool,
    /// The symbols this strategy may trade (None: all).
    #[serde(default)]
    pub symbols: Option<Vec<String>>,
    /// E7: a target strategy (position_mode="target"; `target.rs`): no order candidates.
    #[serde(default)]
    pub target: Option<TargetStrategy>,
}

/// One target strategy's planner inputs ([PY] core/program.py _targets).
#[derive(Debug, Deserialize, Clone)]
pub struct TargetStrategy {
    /// 0 shares, 1 value, 2 weight.
    pub unit: u8,
    /// Decides at this bar's close and fills there; else on the previous row, filling at this open.
    pub this_close: bool,
    /// NextClose: decides on the previous row (from the previous close's book) and fills at this bar's close.
    #[serde(default)]
    pub next_close: bool,
    /// Event-timed targets (`target_events`): due at NextOpen and at ThisClose, each with its own formula
    /// (`target_next_open`, `target_this_close` in `fields`).
    #[serde(default)]
    pub events: bool,
    /// The strategy's allocation of the planning capital (0: the whole capital).
    pub allocation: f64,
    pub strategy_score: f64,
    pub max_per_turn: i64,
    /// The strategy name's rank among all strategies (a planner tie-break).
    pub name_rank: usize,
    /// A removed owner kept to run off its holdings in live ([PY] `_live_run_off`): its orders only reduce toward
    /// flat (an older core ignores the field and may open: spec.py sends it only for such an owner).
    #[serde(default)]
    pub run_off: bool,
    /// Decision rows (sorted) on which this owner only reduces (live: its weights fold failed there; the `eligibility`
    /// rule on every symbol, before the shared allocation). Sent only when non-empty.
    #[serde(default)]
    pub reduce_only_rows: Vec<usize>,
}

/// The run's target policy and constraints ([PY] core/program.py _targets).
#[derive(Debug, Deserialize, Clone)]
pub struct TargetPortfolio {
    /// Symbols by name, and each symbol's rank in that order.
    pub symbol_order: Vec<usize>,
    pub symbol_rank: Vec<usize>,
    pub lot: f64,
    pub min_delta_weight: f64,
    pub min_trade_value: f64,
    pub drift_band: f64,
    /// max_symbol_exposure, then the account's long, short, gross, min net, max net (None: no cap).
    pub caps: [Option<f64>; 6],
    /// The account's max_invested, max_long_invested and max_short_invested dollars, checked at each fill.
    #[serde(default)]
    pub invested: [Option<f64>; 3],
    /// exposure_mode="weight": caps are fractions of the planning capital; else dollars.
    pub weight_mode: bool,
    /// An account model without shorting closes a short target to flat.
    pub no_short: bool,
    /// FillPrice is the raw price (rt_fillprice_pre_fee).
    pub fill_pre_fee: bool,
    pub slippage_bps: f64,
    pub close_slip_bps: f64,
    /// [PY] _compute_fill_price fill-type bps for a broker-reported target exit (market, limit, stop), 0: generic.
    #[serde(default)]
    pub open_slip_bps: f64,
    #[serde(default)]
    pub limit_slip_bps: f64,
    #[serde(default)]
    pub stop_slip_bps: f64,
    pub min_free_cash: f64,
    /// The buying-power multiple of the cash check (1 without leverage).
    pub leverage: f64,
    /// The supplied is_in_universe input: a target's eligibility at its decision row beside a finite close there (a
    /// member: a value above 0; [PY] reads the column alone, KNOWN_BUGS Target-Universe-No-Close-1); None: a finite
    /// close there.
    #[serde(default)]
    pub universe_node: Option<usize>,
}

fn sorted_unique<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Vec<usize>, D::Error> {
    let mut members = Vec::<usize>::deserialize(deserializer)?;
    members.sort_unstable();
    members.dedup();
    Ok(members)
}

#[derive(Debug, Deserialize, Clone)]
pub struct StatsGroupSpec {
    pub name: String,
    /// Caps given as formulas (max_positions, max_gross_exposure, max_net_exposure, min_net_exposure): the strategy
    /// whose lowered group_<cap> field holds the formula; evaluated once per bar (a PhotonTest extension).
    #[serde(default)]
    pub formula_caps: std::collections::HashMap<String, usize>,
    /// Resolved strategy indices, in strategy order. A raw portfolio that lists a member twice counts it once, as the
    /// Python strategy API resolves members ([PY] spec.py sorted set).
    #[serde(deserialize_with = "sorted_unique")]
    pub members: Vec<usize>,
    /// 0 = unlimited.
    pub max_same_symbol: i64,
    /// MaxSameCat: the members' positions, working orders and this pass's cells in the
    /// candidate's Category ([PY] allocator.try_schedule); None = unlimited.
    #[serde(default)]
    pub max_same_category: Option<i64>,
    pub max_positions: Option<f64>,
    pub max_new_positions: Option<f64>,
    pub max_gross_exposure: Option<f64>,
    /// Gross invested in this symbol, as a fraction of allocation equity.
    pub max_symbol_exposure: Option<f64>,
    /// The MaxEntries allowance per open-position count of the members (a count past the end reads the last
    /// entry); frozen lazily at the period's first fill attempt.
    pub max_entries_available: Option<Vec<i64>>,
    /// A MaxEntries rule reading the book (row 7): the member whose lowered `group_max_entries` field holds it,
    /// evaluated on the live book at the period's first fill attempt instead of a table.
    #[serde(default)]
    pub max_entries_formula: Option<usize>,
    /// The budget's owner period per grid row ([PY] strategy_clock.entry_budget_owner_rows of the first member's
    /// clock), given when a late decision row (D17/Q6) belongs to the period it decides; else the core's own days.
    #[serde(default)]
    pub budget_owner: Option<Vec<i64>>,
    #[serde(default)]
    pub min_free_cash: Option<f64>,
    /// MaxNewInv: dollars the members' orders admitted on one bar may hold, at their order prices ([PY] the bounded
    /// cap row's max_new_invested, reset every bar).
    #[serde(default)]
    pub max_new_invested: Option<f64>,
    /// MaxNewExp: the same dollars as a fraction of allocation equity.
    #[serde(default)]
    pub max_new_exposure: Option<f64>,
    /// MaxNetInv for a long, MinNetInv for a short: the group's net dollars (long less short), either sign.
    #[serde(default)]
    pub max_net_invested: Option<f64>,
    #[serde(default)]
    pub min_net_invested: Option<f64>,
    /// MaxCatExp (a fraction of allocation equity) and MaxCatInv (dollars): the group's gross dollars in one Category,
    /// frozen at the entry; 0 is a category like the others.
    #[serde(default)]
    pub max_category_exposure: Option<f64>,
    #[serde(default)]
    pub max_category_invested: Option<f64>,
    /// Net (long - short) exposure band of positions, working orders and this call's orders, as fractions of
    /// allocation equity (MinNetExp / MaxNetExp).
    #[serde(default)]
    pub min_net_exposure: Option<f64>,
    #[serde(default)]
    pub max_net_exposure: Option<f64>,
    /// E2b: MaxInvested, MaxLongInv, MaxShortInv (dollars) and MaxLongExp, MaxShortExp (fractions of allocation
    /// equity), over the group's long and short books.
    #[serde(default)]
    pub max_invested: Option<f64>,
    #[serde(default)]
    pub max_long_invested: Option<f64>,
    #[serde(default)]
    pub max_short_invested: Option<f64>,
    #[serde(default)]
    pub max_long_exposure: Option<f64>,
    #[serde(default)]
    pub max_short_exposure: Option<f64>,
    /// A MaxNewPos formula: the member strategy and its lowered field holding this group's formula
    /// (`max_new_positions`, or `max_new_positions_<k>` when it heads several such groups), evaluated once per bar.
    #[serde(default)]
    pub max_new_positions_strategy: Option<(usize, String)>,
    /// MaxFillExp (a PhotonTest extension, off when None): checked at each entry fill of a member, the members' open
    /// positions plus the fill, gross, as a fraction of the decision equity; resting orders never count.
    #[serde(default)]
    pub max_fill_exposure: Option<f64>,
    /// FillShrink (with MaxFillExp): a fill that does not fit is cut to the room left, never above its order, and
    /// refused when less than this fraction of it fits; None refuses it whole.
    #[serde(default)]
    pub fill_shrink: Option<f64>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct FillFeedback {
    /// Sorted by (owner, symbol, order kind). A slot absent from a covered bar has a cap of zero.
    pub entries: Vec<(usize, usize, String, f64)>,
    /// Sorted by (owner, symbol, order kind), with broker-only shares and average execution price.
    #[serde(default)]
    pub physical_entries: Vec<(usize, usize, String, f64, Option<f64>)>,
    /// (owner, symbol, position side, dominant kind, total shares, weighted raw fill price).
    pub exits: Vec<(usize, usize, i8, String, f64, Option<f64>)>,
    /// Target owners' fills by order ([PY] step_inputs.py target_caps): (owner, symbol, "entry" or "exit", position
    /// side, order kind, filled shares). A target leg on a covered bar fills at most what its order filled.
    #[serde(default)]
    pub target: Vec<(usize, usize, String, i8, String, f64)>,
}

/// One owner's completed-boundary history in an Orders seed ([PY] step_inputs.py strategy_history): what the bar
/// loop restores. Trades, last trades, peaks and period counts are restored by spec.py around the run.
#[derive(Debug, Deserialize, Clone)]
pub struct SeedHistory {
    pub owner: usize,
    pub equity: f64,
    pub commission_paid: f64,
    pub analytic_carry: f64,
    /// (row, equity, net equity), oldest first; each holds until the next row named.
    pub curve: Vec<(usize, f64, f64)>,
}

/// [PY] step_inputs.py seed, resolved on the Rust grid.
#[derive(Debug, Deserialize, Clone)]
pub struct SeedInput {
    pub row: usize,
    /// The owners whose book the seed replaces: every real strategy and the trackers it names.
    pub owners: Vec<usize>,
    /// (owner, symbol, signed shares, entry row, entry execution price, entry kind, the lifecycle values in
    /// engine::SEED_VALUES order; None: not supplied).
    pub positions: Vec<(usize, usize, f64, usize, f64, Option<String>, Vec<Option<f64>>)>,
    pub history: Vec<SeedHistory>,
    pub per_owner_equity: Vec<(usize, f64)>,
    /// Target owners ([PY] step_inputs.py target_lots, prior_targets, working_orders): each seeded target position's
    /// FIFO lots as [quantity, opened row, execution price, formula price, commission, dividends], and the planner
    /// maps (owner, symbol, quantity) in seed order; None: the seed does not carry that map.
    #[serde(default)]
    pub target_lots: Vec<(usize, usize, Vec<[f64; 6]>)>,
    #[serde(default)]
    pub prior_targets: Option<Vec<(usize, usize, f64)>>,
    #[serde(default)]
    pub working_orders: Option<Vec<(usize, usize, f64)>>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct OrdersStepInputs {
    pub account_values: HashMap<usize, f64>,
    pub fill_corrections: HashMap<usize, FillFeedback>,
    #[serde(default)]
    pub seed: Option<SeedInput>,
    /// [PY] step_inputs.py stale_symbols: (row, symbol) cells, sorted, of a declared live feed miss, plus the Orders
    /// synthetic row for a miss on the newest real row ([PY] driver.py stale_mark_row). A held position there keeps
    /// its last finite, split-adjusted close.
    #[serde(default)]
    pub stale: Vec<(usize, usize)>,
    /// [PY] step_inputs.py deferred_entries: by booking row, the broker entry fills withheld while their symbol had no
    /// usable bar, adopted at that row's close after its fills ([PY] driver.py _apply_step_inputs).
    #[serde(default)]
    pub deferred_entries: HashMap<usize, Vec<DeferredEntry>>,
    /// [PY] step_inputs.py missed_open_rows, sorted: rows whose pre-open orders were never sent.
    #[serde(default)]
    pub missed_open: Vec<usize>,
    /// [PY] step_inputs.py close_decision_row: the provisional close decision row (ThisClose entries uncapped by fill
    /// feedback there; its close decisions are exported).
    #[serde(default)]
    pub close_decision_row: Option<usize>,
    /// [PY] step_inputs.py close_settlements: by row, the legs in input order.
    #[serde(default)]
    pub close_settlements: HashMap<usize, Vec<SettlementLeg>>,
    /// close_decision_bar or close_settlements given (the live close step): a released ThisClose entry is sized
    /// without the same-close exit proceeds, as [PY] (REVIEW 12:56 #1).
    #[serde(default)]
    pub close_inputs: bool,
    /// [PY] step_inputs.py deferred_exits: by booking row, the proven exits of an earlier no-close bar.
    #[serde(default)]
    pub deferred_exits: HashMap<usize, Vec<DeferredExit>>,
}

/// One close settlement leg ([PY] step_inputs.py SettlementLeg); `si`/`j` are -1 when unresolved and `failure` names
/// a static failure. The report strings stay with the glue, which reads the outcomes by input ordinal.
#[derive(Debug, Deserialize, Clone)]
pub struct SettlementLeg {
    pub action: String,
    pub settled: f64,
    pub intended: f64,
    pub si: i64,
    pub j: i64,
    pub failure: Option<String>,
    /// The account model refuses the position (`account_capability`, read in its turn after the slot and the close).
    #[serde(default)]
    pub account_refused: bool,
    /// The position side (+1 long, -1 short): a target owner's legs may be of either side (stage 1c).
    #[serde(default)]
    pub side: f64,
}

/// One deferred exit fill ([PY] step_inputs.py deferred_exits tuple): quantity and price in the units of
/// `execution_row` (-1: none known).
#[derive(Debug, Deserialize, Clone)]
pub struct DeferredExit {
    pub owner: usize,
    pub symbol: usize,
    pub side: f64,
    pub kind: String,
    pub quantity: f64,
    pub price: f64,
    pub execution_row: i64,
}

/// One deferred entry fill ([PY] step_inputs.py deferred_entries tuple). Quantities and prices are in the units of
/// their execution rows; `price` None is the model-open form (the booking row's open).
#[derive(Debug, Deserialize, Clone)]
pub struct DeferredEntry {
    pub owner: usize,
    pub symbol: usize,
    /// Signed by the position side.
    pub quantity: f64,
    pub entry_row: usize,
    pub price: Option<f64>,
    pub kind: Option<String>,
    #[serde(default)]
    pub before_bar: bool,
    #[serde(default)]
    pub in_gap: bool,
    /// (execution row, quantity, price) of each merged fill; empty for a single fill.
    #[serde(default)]
    pub parts: Vec<(usize, f64, Option<f64>)>,
}

fn deserialize_arc_plans<'de, D>(de: D) -> Result<Vec<std::sync::Arc<crate::clock::SessionPlan>>, D::Error>
where D: serde::Deserializer<'de> {
    let raw: Vec<crate::clock::SessionPlan> = Vec::deserialize(de)?;
    Ok(raw.into_iter().map(std::sync::Arc::new).collect())
}

#[derive(Debug, Deserialize, Clone)]
#[serde(untagged)]
pub enum NamedClockSpec {
    Shared {
        #[serde(deserialize_with = "deserialize_arc_plans")]
        plans: Vec<std::sync::Arc<crate::clock::SessionPlan>>,
        symbol_plan: Vec<usize>,
    },
    PerSymbol(#[serde(deserialize_with = "deserialize_arc_plans")] Vec<std::sync::Arc<crate::clock::SessionPlan>>),
}

impl NamedClockSpec {
    pub fn plan_for(&self, j: usize) -> std::sync::Arc<crate::clock::SessionPlan> {
        match self {
            NamedClockSpec::Shared { plans, symbol_plan } => plans[symbol_plan[j]].clone(),
            NamedClockSpec::PerSymbol(list) => list[j].clone(),
        }
    }
    pub fn unique_plans(&self) -> &[std::sync::Arc<crate::clock::SessionPlan>] {
        match self {
            NamedClockSpec::Shared { plans, .. } => plans,
            NamedClockSpec::PerSymbol(list) => list,
        }
    }
    pub fn symbol_indices(&self) -> Option<&[usize]> {
        match self {
            NamedClockSpec::Shared { symbol_plan, .. } => Some(symbol_plan),
            NamedClockSpec::PerSymbol(_) => None,
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
pub struct PortfolioSpec {
    #[serde(default)]
    pub named_clocks: Vec<NamedClockSpec>,
    /// [PY] track_excursions: each open trade's MAE/MFE from the bar's range, read by MAE/MFE and on the trades.
    #[serde(default)]
    pub track_excursions: bool,
    /// E8 ([PY] max_volume_participation): an entry fills at most this share of the symbol's previous completed bar's
    /// volume; the rest is dropped (truncate). 0: no cap.
    #[serde(default)]
    pub max_volume_participation: f64,
    /// E8 ([PY] volume_overflow='spill'): a capped entry fills the bar's remaining budget and its rest keeps working.
    #[serde(default)]
    pub volume_spill: bool,
    /// spec.py _check_volume_caps: volume spill beside a cap that reads the order reservations. [PY]
    /// _reserved_order_values reserves a market remainder at its position's fill price, the core at its anchor:
    /// spec.py refuses a strategy without entry legs; an exact 0 leg makes a market order at run time (refused there).
    #[serde(default)]
    pub spill_reserving_caps: bool,
    /// [PY] volume_overflow_remainder_policy='cancel': a remainder is dropped once a slice of the order has filled.
    #[serde(default)]
    pub spill_cancel: bool,
    /// E8 ([PY] exit_volume_participation): an unforced exit closes at most this share of the same volume, shared by
    /// the symbol's exits of the bar; a capped exit's rest drains at later closes. 0: no cap.
    #[serde(default)]
    pub exit_volume_participation: f64,
    /// The global slippage_bps (the drain's bps, as [PY] _compute_fill_price's generic path).
    #[serde(default)]
    pub generic_slippage_bps: f64,
    pub initial_capital: f64,
    pub allow_negative_free_cash: bool,
    /// W4.5: the account has no leverage (a spot account): buys never spend past the cash.
    #[serde(default)]
    pub cash_only: bool,
    #[serde(default = "shared_cash_default")]
    pub shared_cash: bool,
    /// Legacy bar-age lifetime of unscheduled working price orders (driver.py:18376-18390); >= 1.
    #[serde(default = "entry_order_days_default")]
    pub entry_order_days: usize,
    /// Refuse a held position without either an executable close or an available carried mark.
    #[serde(default)]
    pub held_close_check: bool,
    /// Warn/off accept malformed source prices as inputs to formulas but quarantine them from execution.
    #[serde(default)]
    pub mask_invalid_prices: bool,
    /// Per symbol, the first row from which a wholly missing bar is valued at the last valid close ([PY]
    /// carry_from_rows, kernel.py _valuation_rows): 0 with rt_source_lifecycle, else the first gap row (G4) or the
    /// row after an unknown ending (Q5), else never (the row count). Empty: never.
    #[serde(default)]
    pub carry_from: Vec<usize>,
    /// G4 ([PY] driver.py data_gap_table): (first row, symbol, last row) of each gap inside a symbol's data without
    /// rt_source_lifecycle, by first row; a gap a non-tracker position is held over warns once.
    #[serde(default)]
    pub data_gaps: Vec<(usize, usize, usize)>,
    /// F2 ([PY] driver.py entry_day_rest): each row's calendar SessionId on an intraday test; empty otherwise. An
    /// unscheduled Day entry order then rests until the first bar of a later session cancels it.
    #[serde(default)]
    pub session_ids: Vec<i64>,
    /// Regular session spans on the execution grid; false means the real Orders data ends before the close.
    #[serde(default)]
    pub session_close_ranges: Vec<(usize, usize, bool)>,
    #[serde(default)]
    pub session_close_pending: bool,
    /// engine.session_risk flatten_bars_before_close, per row: 0 open, 1 from the cutoff slot (no entry fills,
    /// working entry orders cancelled), 2 in the window (also a full-size market exit of every held position at the
    /// open). Empty: off.
    #[serde(default)]
    pub flatten_rows: Vec<u8>,
    /// flatten_exit "session_close": the window rows take no market exits; at the close of a cutoff row (the
    /// decision bar) every held position gets a session_close exit by that row's route.
    #[serde(default)]
    pub flatten_session_close: bool,
    /// engine.session_risk daily_loss_limit (0: off) and each row's session id.
    #[serde(default)]
    pub daily_loss_limit: f64,
    #[serde(default)]
    pub loss_sessions: Vec<i64>,
    /// Owner 608 ([PY] orders_mode.session_close_ranges): per execution row, how a session_close exit decided there
    /// fills: 0 at the session close, 1 at the next bar's open, 2 at the next session's open.
    #[serde(default)]
    pub session_close_routes: Vec<u8>,
    /// (row, symbol, price): the official close prints a timely session_close exit fills at.
    #[serde(default)]
    pub session_close_prints: Vec<(usize, usize, f64)>,
    /// Q5: symbols whose data ends before the test without a delisting record for that date. They are held at the
    /// last close (no settlement at the last bar; pending orders stay).
    #[serde(default)]
    pub held_endings: Vec<usize>,
    /// 1d ([PY] driver.py stale_close_rows, driver_runtime.stale_close_table): (row, symbol), by row, where a held
    /// position whose symbol has had no bar for 5 sessions closes at its carried close (data_ended).
    #[serde(default)]
    pub stale_closes: Vec<(usize, usize)>,
    /// Known delistings with a settlement price (instrument metadata delist_date + delist_price, spec.py
    /// _delistings): (row, symbol, price), by row. Every open position in the symbol closes at that price on that
    /// row (end_of_data), also when the symbol has no bar there. Such a symbol is a held ending until then.
    #[serde(default)]
    pub delistings: Vec<(usize, usize, f64)>,
    /// Row 22 owner flows ([PY] driver.py owner FeesList / CashList, compiler `owner_dated_values`): (row, strategy,
    /// fee, cash), by row then strategy, non-trackers only. Both post at the row's start (after dividends and
    /// rolls, before the open's fills) into the owner's equity and the account cash; the fee is P&L, the cash is a
    /// deposit or withdrawal that the statistics leave out.
    #[serde(default)]
    pub owner_flows: Vec<(usize, usize, f64, f64)>,
    /// [PY] driver real_eod_row (E.4): the last row that is not a tracker-only Daily event row. From it on, real
    /// strategies are at their end of data: liquidate_on_end flattens them on it, and symbol-end and data-ended
    /// closes after it reach only trackers. None: the last row.
    #[serde(default)]
    pub real_eod_row: Option<usize>,
    #[serde(default)]
    pub funding_node: Option<usize>,
    /// MinOrder: specs: the bound columns min_qty, market_min_qty and min_notional (spec.py), read at an entry's
    /// decision row (engine.rs `below_exchange_minimum`); None: no minimum-order rule.
    #[serde(default)]
    pub min_order_nodes: Option<[usize; 3]>,
    #[serde(default)]
    pub dividend_node: Option<usize>,
    /// event_realism's input nodes: the fill blocks' HaltState, LuldState, CanShort and SsrActive, then the costs'
    /// SpreadBps and BorrowFee (empty: off).
    #[serde(default)]
    pub event_realism: Vec<Option<usize>>,
    /// event_realism's cost factors: the share of SpreadBps each fill pays, and the bps at 100% of the `fill_volumes`
    /// volume.
    #[serde(default)]
    pub event_costs: [f64; 2],
    #[serde(default)]
    pub split_node: Option<usize>,
    /// The `is_in_universe` membership column (spec.py, target runs only): a target decision may open or add a
    /// symbol only where it is a member on the decision row (target.rs eligibility, read as
    /// `TargetPolicy.universe_node` when that is unset; spec.py hands the node to the target policy).
    #[serde(default)]
    pub universe_node: Option<usize>,
    #[serde(default)]
    pub balance_interest: Option<BalanceInterest>,
    #[serde(default)]
    pub financing_rates: [f64; 2],
    #[serde(default)]
    pub test_period_charge_mask: Vec<bool>,
    #[serde(default)]
    pub point_values: Vec<f64>,
    /// Currency: account money for one unit of each currency; the first is the account's own. Entry 0 is the rate before the
    /// first row, entry t + 1 that of row t's close: before its close, row t uses entry t.
    /// Empty: no conversion.
    #[serde(default)]
    pub rates: Vec<Vec<f64>>,
    /// Each symbol's currency in `rates`.
    #[serde(default)]
    pub rate_of: Vec<usize>,
    /// Futures in another currency: only their gain changes into the account's money, at the rate of the day.
    #[serde(default)]
    pub foreign_futures: Vec<bool>,
    #[serde(default)]
    pub commission_in_account: bool,
    /// The symbols whose purchases and sales change money: not pence in pounds, not a future.
    #[serde(default)]
    pub money_changed: Vec<bool>,
    #[serde(default)]
    pub currency_cost_bps: f64,
    #[serde(default)]
    pub symbol_margin: Vec<f64>,
    #[serde(default)]
    pub native_futures_cash: bool,
    #[serde(default)]
    pub commission_fixed: f64,
    #[serde(default)]
    pub futures_margin: f64,
    #[serde(default = "maintenance_fraction_default")]
    pub maintenance_margin_frac: f64,
    #[serde(default)]
    pub maintenance_action_mode: String,
    #[serde(default = "maintenance_attempts_default")]
    pub maintenance_max_attempts: usize,
    #[serde(default)]
    pub roll_cost_node: Option<usize>,
    #[serde(default)]
    pub roll_event_node: Option<usize>,
    #[serde(default)]
    pub roll_cost_absolute: bool,
    #[serde(default = "roll_scale_default")]
    pub roll_scale: f64,
    #[serde(default)]
    pub attribute_roll_per_trade: bool,
    /// Per-trade funding attribution ([PY] attribute_funding_per_trade with a funding matrix).
    #[serde(default)]
    pub attribute_funding_per_trade: bool,
    #[serde(default)]
    pub fill_price_round_step: f64,
    /// PRS-1 (batch B): the global directional order-price step at prices >= 1 and below 1 ([PY]
    /// driver_fill_math.round_order_price), applied to every entry and exit level before PriceRound.
    #[serde(default)]
    pub order_price_steps: [f64; 2],
    #[serde(default)]
    pub commission_fees: bool,
    #[serde(default)]
    pub account_ledger_audit: bool,
    /// The trades as arrays, one per field, instead of one dict per trade: output only.
    #[serde(default)]
    pub trade_columns: bool,
    /// Record refused entries ([PY] include_refused_entries): output only, no decision reads it.
    #[serde(default)]
    pub include_refused_entries: bool,
    /// Record the P&L attribution inputs ([PY] include_pnl_attribution): output only.
    #[serde(default)]
    pub include_pnl_attribution: bool,
    /// Per row: its report day (the engine session's index), and the first reported row ([PY] symbol_day,
    /// symbol_start_bar).
    #[serde(default)]
    pub pnl_days: Vec<usize>,
    #[serde(default)]
    pub pnl_start: usize,
    /// [PY] results.REFUSED_ENTRIES_MAX_ROWS
    #[serde(default = "refused_max_rows_default")]
    pub refused_entries_max_rows: usize,
    pub turns: bool,
    pub realtest: bool,
    #[serde(default)]
    pub statistics_time_offset_ms: i64,
    /// Row 57(b): each grid row's statistics date (YYYYMMDD, [PY] driver.py rt_calendar_dates: the bar's local
    /// calendar date) when the source's dates are not UTC dates; empty: the UTC date of the row's time + offset.
    #[serde(default)]
    pub statistics_dates: Vec<f64>,
    /// Python scheduled source rows select raw fill for attached entry-bar exits.
    #[serde(default)]
    pub clock_managed: bool,
    /// Declared source bars per observed day ([PY] source_clock._first_observed_session_bars): a day holding them
    /// is complete at its last bar (D17/Q6). None: only reaching midnight completes a day.
    #[serde(default)]
    pub day_session_bars: Option<usize>,
    #[serde(default)]
    pub start_row: usize,
    /// Round commissions to the cent (RealTest cost semantics).
    pub round_commission_cents: bool,
    pub liquidate_on_end: bool,
    /// The final row was appended by Orders mode to simulate next-bar market orders.
    #[serde(default)]
    pub orders_mode: bool,
    /// [PY] OrdersCapture.price_entry_children: each unfilled stop or limit entry exports the stop and target that go
    /// with it, priced as if it filled at its order price (spec.py _check_entry_children names what is refused).
    #[serde(default)]
    pub orders_entry_children: bool,
    /// Event holdings (private run option `_event_holdings`): record each row's holdings after its close and, after a dry-run
    /// open on a copy of the book priced at that row's close, after the next open (`engine::EventHoldings`).
    #[serde(default)]
    pub event_holdings: bool,
    /// Private run option `_item_row`: return these formulas, (strategy, node), on every symbol's bar of the last row.
    #[serde(default)]
    pub item_row: Vec<(usize, Option<usize>)>,
    #[serde(default)]
    pub orders_step_inputs: Option<OrdersStepInputs>,
    /// A strategy may enter a symbol another strategy holds on the other side.
    pub allow_opposite_same_sym: bool,
    /// Several strategies may enter the same symbol on the same bar.
    pub allow_multi_strategy_same_symbol: bool,
    /// A strategy holding the symbol at the previous close may not enter it.
    pub entry_require_flat_prev_close: bool,
    /// [PY] block_same_bar_reentry (default on): a strategy that exited a symbol this bar may not enter it again.
    #[serde(default = "yes")]
    pub block_same_bar_reentry: bool,
    /// C12 batch B ([PY] working_order_priority='creation'): the bar's entry fills of one class go in creation order,
    /// working and new orders together (the default puts working orders first).
    #[serde(default)]
    pub fills_by_creation: bool,
    /// [PY] allow_exit_rule_on_entry_bar (default on): an ExitRule may close a position on its entry's fill bar.
    #[serde(default = "yes")]
    pub allow_exit_rule_on_entry_bar: bool,
    /// C26 (W4.5): an intraday ExitStop/ExitLimit reads NetExp or its parts (engine.rs level_book).
    #[serde(default)]
    pub levels_read_book: bool,
    /// default | stop | target | neither (both exit levels touched in one bar).
    pub ambiguity_mode: String,
    /// Exits may fill on a limit/stop entry's own bar.
    pub same_bar_entry_exit: bool,
    #[serde(default)]
    pub stats_groups: Vec<StatsGroupSpec>,
    pub max_symbol_exposure: Option<f64>,
    /// Settings ShrinkToFit (a PhotonTest extension, off when None): an entry that would breach a StatsGroup
    /// exposure cap (MaxSymExp, MaxExposure, MaxNetExp, MinNetExp) is cut to the room left under the tightest one,
    /// never above its intended size, and refused as before when the room is below this fraction of the intended size.
    #[serde(default)]
    pub shrink_to_fit: Option<f64>,
    #[serde(default)]
    pub qty_min: f64,
    #[serde(default)]
    pub qty_lot_size: f64,
    /// Open/market, terminal close, limit and stop bps, with global fallback already resolved.
    #[serde(default)]
    pub slippage_bps: [f64; 4],
    #[serde(default)]
    pub fixed_slippage_bps: f64,
    /// [PY] slippage_model='sqrt_impact': each sized fill adds coef * sqrt(|shares| / volume) * 1e4 bps, the volume
    /// being the symbol's previous completed bar's (`fill_volumes`); 0 = off.
    #[serde(default)]
    pub sqrt_impact_coef: f64,
    /// 543 row 50b ([PY] impact_model, impact_models.impact_bps): 0 none, 1 linear (coef * participation * 1e4 bps),
    /// 2 sqrt (coef * sqrt(participation) * 1e4 bps), participation = |shares| / the `fill_volumes` volume.
    #[serde(default)]
    pub impact_model: u8,
    #[serde(default)]
    pub impact_coef: f64,
    /// 543 row 15 ([PY] fee_bps under fee_model='price_impact'): the fee in bps embedded in every fill price.
    #[serde(default)]
    pub fee_bps: f64,
    /// Long, short (absolute), gross account allocation caps, as equity fractions.
    #[serde(default)]
    pub exposure_caps: [Option<f64>; 3],
    /// E2b: MinNetExp and MaxNetExp (equity fractions, one-sided), MaxInvested, MaxLongInv, MaxShortInv (dollars).
    #[serde(default)]
    pub account_caps: [Option<f64>; 5],
    /// [PY] exposure_mode='absolute' (the Python default): the long, short, gross and net caps above are dollars, which
    /// the RealTest allocator reads as fractions of the decision equity (kernel _allocate: cap / equity, a nonpositive
    /// equity read as 1).
    #[serde(default)]
    pub exposure_absolute: bool,
    /// E2b: real admissions per allocation pass ([PY] allocator max_new_entries); None: no cap.
    #[serde(default)]
    pub max_new_entries: Option<i64>,
    #[serde(default)]
    pub max_leverage: Option<f64>,
    /// The account MinFreeCash floor (0: none): the pyramid add's cash check, the sequential selector's check at each
    /// entry fill (row 17 b); the RealTest selector's entries ignore it. Target fills read it from the target policy.
    #[serde(default)]
    pub min_free_cash: f64,
    /// E1b capital sizing ([PY] capital_sizing.effective_capital): sizing reads the equity times `capital_factor`, or
    /// `fixed_sizing_capital` when set (the two are exclusive).
    #[serde(default = "one")]
    pub capital_factor: f64,
    #[serde(default)]
    pub fixed_sizing_capital: Option<f64>,
    /// The order strategies take their allocation turns in (static StrategyScore, descending; script order).
    #[serde(default)]
    pub strategy_order: Vec<usize>,
    /// 543 P1-b6: each strategy's static StrategyScore (a runtime one, a `strategy_score` field, starts at 0); the
    /// bar's turn order ranks the runtime scores against these (engine.rs turn_order). Empty: all 0.
    #[serde(default)]
    pub strategy_scores: Vec<f64>,
    /// Some strategy carries imported RealTest Compounded metadata ([PY] driver.py rt_compounded.size).
    #[serde(default)]
    pub rt_compounded_metadata: bool,
    /// Scheduled trim-only rebalance (rebalance_mode; [PY] driver.py P5 Slice B, kernel.py _rebalance). None: off.
    #[serde(default)]
    pub rebalance: Option<Rebalance>,
    /// E7: the target policy of a run with target strategies.
    #[serde(default)]
    pub target: Option<TargetPortfolio>,
    pub strategies: Vec<StrategySpec>,
}

/// rebalance_mode="calendar" or "threshold": after the bar's close phase, each weighted strategy's over-weight open
/// positions are trimmed at the raw close to an equal share of its weight of the account equity.
#[derive(Debug, Deserialize, Clone)]
pub struct Rebalance {
    /// Threshold mode looks every bar and trims only positions outside the band; calendar mode trims on `boundary`.
    pub threshold_mode: bool,
    /// Calendar mode: per row, the first bar of a new week, month or quarter (rebalance_calendar.py).
    #[serde(default)]
    pub boundary: Vec<bool>,
    /// Per strategy: its target gross weight of the account equity; None: the strategy is not rebalanced.
    pub weights: Vec<Option<f64>>,
    /// Threshold mode: the band as an equity fraction (rebalance_threshold_pct / 100).
    pub threshold: f64,
    /// A trim takes the global slippage_bps, not a route's bps ([PY] _compute_fill_price's last branch).
    pub slippage_bps: f64,
}

#[derive(Debug, Deserialize, Clone)]
pub struct BalanceInterest {
    pub years: Vec<f64>,
    pub cash_rates: Vec<f64>,
    pub margin_rates: Vec<f64>,
    pub short_borrow_rate: f64,
    pub short_proceeds_rate: f64,
}

fn maintenance_fraction_default() -> f64 { 0.5 }
fn maintenance_attempts_default() -> usize { 3 }
fn roll_scale_default() -> f64 { 1.0 }
fn refused_max_rows_default() -> usize { 10_000 }

fn shared_cash_default() -> bool { true }
fn one() -> f64 { 1.0 }
fn yes() -> bool { true }
fn entry_order_days_default() -> usize { 1 }

impl PortfolioSpec {
    pub fn point(&self, j: usize) -> f64 { self.point_values.get(j).copied().unwrap_or(1.0) }
    pub fn rate(&self, j: usize, row: usize) -> f64 {
        if self.rates.is_empty() { 1.0 } else { self.rates[self.rate_of[j]][row] }
    }
    pub fn has_fees(&self) -> bool { self.commission_fees || self.currency_cost_bps > 0.0 }
    /// The account money of one point of a share or contract at `row`'s rate.
    pub fn money(&self, j: usize, row: usize) -> f64 { self.point(j) * self.rate(j, row) }

    /// [PY] size_priced_entries: a cost that depends on the fill size (sqrt_impact, impact_model, event_realism's
    /// participation) prices a sized fill again with its quantity.
    pub fn size_priced(&self) -> bool { self.sqrt_impact_coef > 0.0 || self.impact_model != 0 || self.event_costs[1] > 0.0 }

    pub fn apply_fixed_slippage(&self, price: f64, direction: f64) -> f64 {
        if self.fixed_slippage_bps > 0.0 {
            price * (1.0 + direction * (self.fixed_slippage_bps / 1e4))
        } else {
            price
        }
    }

    pub fn from_json(text: &str) -> Result<PortfolioSpec, String> {
        let mut spec: PortfolioSpec = serde_json::from_str(text).map_err(|e| format!("portfolio spec JSON: {e}"))?;
        if spec.strategy_order.is_empty() {
            spec.strategy_order = (0..spec.strategies.len()).collect();
        }
        for st in &mut spec.strategies { st.ids = FieldIds::of(&st.fields); }
        let mut sorted = spec.strategy_order.clone();
        sorted.sort_unstable();
        if sorted != (0..spec.strategies.len()).collect::<Vec<_>>() {
            return Err("strategy_order must list every strategy once".into());
        }
        if spec.rebalance.as_ref().is_some_and(|r| r.weights.len() != spec.strategies.len()) {
            return Err("rebalance weights must list every strategy once".into());
        }
        Ok(spec)
    }
}

#[cfg(test)]
mod named_clock_spec_tests {
    use super::*;

    #[test]
    fn shared_and_per_symbol_named_clock_specs_deserialize_and_share_arc() {
        let plan = r#"{"owner":[0,0],"available":[-1,0],"decision":[false,true],"next_execution":[1,-1],"expiry":[2,2],"starts":[0],"ends":[86400000],"complete":[true],"daily":true}"#;
        let shared_json = format!(r#"{{"plans":[{plan}],"symbol_plan":[0,0,0]}}"#);
        let shared: NamedClockSpec = serde_json::from_str(&shared_json).unwrap();
        assert_eq!(shared.unique_plans().len(), 1);
        assert!(std::sync::Arc::ptr_eq(&shared.plan_for(0), &shared.plan_for(2)));

        let legacy_json = format!(r#"[{plan},{plan}]"#);
        let legacy: NamedClockSpec = serde_json::from_str(&legacy_json).unwrap();
        assert_eq!(legacy.unique_plans().len(), 2);
        assert_eq!(legacy.plan_for(1).owner, vec![0, 0]);
    }
}
