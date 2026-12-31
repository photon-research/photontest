//! Chronological portfolio pass (SEMANTICS section 6): next-bar limit/stop entries, daily working orders,
//! allocation-time portfolio gates and caps, fill-time group entry budgets, and deferred ThisClose market entries.
//! Position exits, costs and accounting share the same path for every strategy. Unsupported forms are refused.
use std::collections::HashMap;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use rayon::prelude::*;

use crate::data::Symbol;
use crate::eval::SymbolEval;
use crate::ir::{Op, Program};
use crate::rt::{self, PosCtx};
use crate::strat::{PortfolioSpec, QuantityRound, StrategySpec};

#[path = "target.rs"]
pub mod target;

#[derive(Debug, Clone, Default)]
pub struct Trade {
    pub strategy: usize,
    pub symbol: usize,
    pub entry_row: usize,
    pub exit_row: usize,
    pub entry_price: f64,
    pub exit_price: f64,
    pub raw_entry_price: f64,
    pub raw_exit_price: f64,
    pub shares: f64,
    pub side: f64,
    pub entry_kind: &'static str,
    pub exit_kind: &'static str,
    /// The phase the exit filled in ("open", "close", "intraday", "feedback"); not part of the trade record.
    pub exit_boundary: &'static str,
    pub entry_commission: f64,
    pub exit_commission: f64,
    pub pnl: f64,
    pub net_pct: f64,
    /// What the piece cost and what it brought, in account money, and the exchange rates of the two fills.
    pub values: [f64; 2],
    pub rates: [f64; 2],
    pub bars: f64,
    pub allocation_basis: f64,
    /// Ordered fraction of the allocation ([PY] _stored_ordered_fraction): shares x order price / basis.
    pub fraction: f64,
    pub qty_in: f64,
    pub partial: bool,
    pub dividends: f64,
    pub point_value: f64,
    pub roll_costs: f64,
    /// The piece's share of the funding its position accrued ([PY] funding_accrual; attribute_funding_per_trade).
    pub funding: f64,
    pub value_in: f64,
    pub value_out: f64,
    /// The trade's MAE and MFE when it closed ([PY] track_excursions trade_rec mae / mfe).
    pub mae: f64,
    pub mfe: f64,
    /// The decision row (local index) of the entry; not part of the trade record.
    pub src: usize,
    /// [PY] trade_rec target_shares of a reduced entry (Orders mode only), else 0.
    pub target_shares: f64,
}

pub type MaintenanceRecord = (usize, &'static str, f64, f64, f64, &'static str,
    Vec<(usize, usize, f64, f64)>, Vec<&'static str>);
pub type AccountEvent = (usize, i64, i64, &'static str, f64, f64, f64, &'static str);
/// A refused entry ([PY] kernel _refuse): (row, strategy, symbol, reason code, cap name, owner: -2 the strategy,
/// -1 the account, g >= 0 StatsGroup g), in decision order.
pub type Refusal = (usize, usize, usize, i64, &'static str, i64);

/// (owner, symbol, signed shares, entry row, entry price, no synthetic bar).
pub type OrdersPosition = (usize, usize, f64, usize, f64, bool);
pub struct OrdersEvent {
    pub owner: usize,
    pub symbol: usize,
    pub action: &'static str,
    pub side: f64,
    pub shares: f64,
    pub price: Option<f64>,
    pub boundary: &'static str,
    pub synthetic: bool,
    pub stop: Option<f64>,
    pub limit: Option<f64>,
    pub attached: bool,
    /// Origin row (decision row for session-close exits), and bars from export to expiry.
    pub lifetime: Option<(usize, Option<usize>)>,
}

/// One held position at the completed boundary for the Orders seed, trackers included: (owner, symbol, signed shares,
/// entry row, execution fill price, entry kind, [`SEED_VALUES`] in that order).
pub type SeedPosition = (usize, usize, f64, usize, f64, &'static str, [f64; 30]);
/// The lifecycle values of a [`SeedPosition`] ([PY] step_inputs.py SEED_STATE_FIELDS and SEED_CARRY_FIELDS names, and
/// the rows of SEED_LEVEL_BARS: -1 for a position without a level yet).
pub const SEED_VALUES: [&str; 30] = ["entry_fill_qty", "exit_num", "bars_held", "fill_price", "high_since_entry",
    "low_since_entry", "close_high_since_entry", "close_low_since_entry", "trade_mae", "trade_mfe",
    "entry_commission_open", "raw_entry_open", "entry_allocation_open", "entry_fraction_allocation_open",
    "funding_accrued_open", "roll_accrued_open", "dividend_accrued_open", "futures_margin_unit",
    "entry_target_shares", "entry_was_reduced", "entry_qty_price_open", "entry_trade_value_open",
    "prev_exit_stop", "prev_exit_limit", "prev_exit_stop_row", "prev_exit_limit_row", "scheduled_exit_stop_px",
    "scheduled_exit_stop_qty_pct", "scheduled_exit_limit_px", "scheduled_exit_limit_qty_pct"];

pub struct OrdersExport {
    pub completed_cash: f64,
    pub positions: Vec<OrdersPosition>,
    pub events: Vec<OrdersEvent>,
    pub seed: Vec<SeedPosition>,
    /// Each strategy's commissions paid through the completed boundary ([PY] cum_commission_paid).
    pub commission_paid: Vec<f64>,
    /// Each strategy's dividends, rolls, funding and financing through the boundary ([PY] tracker_analytic_carry;
    /// spec.py refuses the separate-cash balance interest that the carry also holds).
    pub analytic_carry: Vec<f64>,
    /// Each strategy's new positions on the completed boundary row ([PY] prev_period_entries).
    pub period_entries: Vec<usize>,
    /// Target owners at the completed boundary ([PY] driver.py seed ``lots``, ``prior_targets``, ``working_orders``):
    /// (strategy, symbol, FIFO lots as [quantity, opened row, execution price, formula price, commission, dividends]),
    /// and (strategy, symbol, quantity) of the two planner maps, real owners only.
    pub target_lots: Vec<(usize, usize, Vec<[f64; 6]>)>,
    pub prior_targets: Vec<(usize, usize, f64)>,
    pub working_orders: Vec<(usize, usize, f64)>,
    /// [PY] driver.py _close_phase_end: the close decision row's decisions, in report order.
    pub close_decisions: Vec<CloseDecision>,
    /// [PY] driver.py _close_phase_end: each close settlement leg's outcome, (row, input ordinal, failure reason).
    pub settlements: Vec<(usize, usize, Option<String>)>,
}

/// One close decision ([PY] driver.py _close_phase_end decision_): row, owner, symbol, action, side, quantity,
/// price, held, entry row, entry price.
pub type CloseDecision = (usize, usize, usize, &'static str, f64, f64, f64, f64, usize, f64);

pub struct Outcome {
    pub trades: Vec<Trade>,
    /// Flat C-contiguous `[n_rows, s_count + 1]`
    pub equity: Vec<f64>,
    /// Flat C-contiguous `[n_rows, s_count]`
    pub net: Vec<f64>,
    /// Flat C-contiguous `[n_rows, s_count, 2]`
    pub exposure: Vec<f64>,
    pub final_cash: f64,
    pub entry_signals: Vec<usize>,
    pub open_positions: Vec<(usize, usize, usize)>,
    /// Row 4 (RTS positions capture), one per `open_positions` record in its order ([PY] driver.py final-row
    /// `positions`): shares, execution fill price, side, the stored ordered fraction of the held shares (NaN: none),
    /// the entry allocation (AllocIn) and the final valuation mark (PriceNow).
    pub open_position_values: Vec<(f64, f64, f64, f64, f64, f64)>,
    /// Row 4: each strategy's S.Alloc at the final close as the positions capture reads it (AllocNow).
    pub final_allocation: Vec<f64>,
    /// With currencies: per row and strategy the open profit and the cost of its long and of its short positions, and
    /// per `open_positions` record its entry rate.
    pub open_books: Vec<f64>,
    pub open_rates: Vec<f64>,
    /// Row 4 (RTS dividends capture): each dividend posting as (row, strategy, amount), trackers and target slots
    /// included ([PY] driver.py `rts_output_capture['dividends'][t, si] += div_cash`).
    pub dividend_events: Vec<(usize, usize, f64)>,
    /// (strategy, symbol, row, value, kind): 0 exit rule, 1 quantity, 2 commission, 3 commission lifetime term,
    /// 4 commission lifetime rows missing.
    pub warnings: Vec<(usize, usize, usize, f64, u8)>,
    /// Wave Q9: (strategy, 0 QtyRound / 1 PriceRound, symbol, row) for each non-finite step a fill read.
    pub round_missing: Vec<(usize, u8, usize, usize)>,
    /// D1: symbols with a price below half its PriceRound step (warning sub_tick_price).
    pub sub_tick: Vec<usize>,
    pub funding: Vec<f64>,
    pub account_events: Vec<AccountEvent>,
    pub interest: Vec<f64>,
    pub account_interest_curve: Vec<f64>,
    pub roll_costs: Vec<f64>,
    pub maintenance: Vec<MaintenanceRecord>,
    pub maintenance_terminal_status: Option<&'static str>,
    /// The compacted refused entries and the number of further ones (only with include_refused_entries).
    pub refused: (Vec<Refusal>, usize),
    /// A3c: (row, strategy, symbol) of each entry refused for a NaN or infinite Quantity, always recorded.
    pub nonfinite: Vec<(usize, usize, usize)>,
    /// (row, strategy, symbol) of each entry lost because its symbol had no bar on the row after the signal, always recorded.
    pub dropped_entries: Vec<(usize, usize, usize)>,
    /// The P&L attribution inputs (only with include_pnl_attribution).
    pub pnl: Option<PnlBook>,
    /// E7: the target-mode records (only with a target strategy).
    pub target: Option<target::TargetRecords>,
    pub orders: Option<OrdersExport>,
    /// `spec.item_row`: (formula, symbol) values, NaN without a node or the bar; else empty.
    pub item_row: Vec<f64>,
    /// Event holdings (`spec.event_holdings`).
    pub event_holdings: Option<EventHoldings>,
}

/// Event holdings: per row and symbol, the signed quantity summed over the non-tracker owners. `close`: after
/// the row's close phase. `open`: after a dry-run open of the next row on a copy of the book, the next row's bar read
/// as the synthetic Orders bar priced at this row's close (nothing of the next row is read); NaN on the last row (Python adds a synthetic last row with `_event_next_timestamp`).
pub struct EventHoldings {
    pub close: Vec<f64>,
    pub open: Vec<f64>,
    pub n_sym: usize,
    /// Rows that ran a dry-run open.
    pub dry_rows: usize,
}

/// [PY] the core's P&L recording (kernel PI/PP/SYM_*): position income from the ledger's P&L events per strategy and
/// side, and per symbol; each row's book adds the open positions' mark at the close.
/// Stored flat (`profit`: `[n_rows, s_count, 2]`, `symbol_profit`: `[n_pnl_days, n_sym]`) so Python transfer is
/// zero-copy via `PyArray1::from_vec(...).reshape(...)`.
#[derive(Default)]
pub struct PnlBook {
    pub income: Vec<[f64; 2]>,
    pub symbol_income: Vec<f64>,
    pub n_rows: usize,
    pub s_count: usize,
    pub n_pnl_days: usize,
    pub n_sym: usize,
    /// flat `[n_rows * s_count * 2]`
    pub profit: Vec<f64>,
    /// flat `[n_pnl_days * n_sym]` (each report day's last row)
    pub symbol_profit: Vec<f64>,
    pub symbol_baseline: Vec<f64>,
}

/// A strategy's own bars on a clock slower than the data ([PY] strategy_clock.strategy_bar_numbers): `periods[j][t]` the
/// periods of symbol `j`'s plan begun by row `t` and the ones over before it, `upto[j][n]` how many of the first `n` hold a
/// close of the symbol.
struct OwnBars { periods: Vec<std::sync::Arc<Vec<(u32, u32)>>>, upto: Vec<Vec<u32>> }

impl OwnBars {
    /// `owner(j)`: the period of each row, -1 outside every period, with a key equal for the symbols that share it.
    fn build(n_sym: usize, local: &Local, symbols: &[Symbol], n_rows: usize,
             owner: impl Fn(usize) -> (usize, Vec<i64>)) -> OwnBars {
        let mut shared: HashMap<usize, (std::sync::Arc<Vec<(u32, u32)>>, Vec<i64>)> = HashMap::new();
        let (mut periods, mut upto) = (Vec::with_capacity(n_sym), Vec::with_capacity(n_sym));
        for j in 0..n_sym {
            let (key, rows) = owner(j);
            let (begun, rows) = shared.entry(key).or_insert_with(|| {
                let (mut count, mut last) = (0u32, -1);
                let begun = rows.iter().map(|&o| {
                    if o >= 0 && o != last { count += 1; last = o; }
                    (count, count - (o >= 0) as u32)
                }).collect();
                (std::sync::Arc::new(begun), rows)
            });
            let mut has = vec![0u32; begun.last().map_or(0, |&(n, _)| n as usize) + 1];
            let b = symbols[j].execution();
            for t in (0..n_rows).filter(|&t| rows[t] >= 0) {
                let i = local.at(j, t);
                if i != usize::MAX && b.c(i).is_finite() && b.c(i).to_bits() != crate::own::STALE_CLOSE_BITS { has[begun[t].0 as usize] = 1; }
            }
            for n in 1..has.len() { has[n] += has[n - 1]; }
            periods.push(begun.clone());
            upto.push(has);
        }
        OwnBars { periods, upto }
    }
    /// The number of the bar begun last by row `t`.
    fn begun(&self, j: usize, t: usize) -> u32 { self.upto[j][self.periods[j][t].0 as usize] }
    /// The number of the bar the symbol's next open or close from row `t` on lies in.
    fn next(&self, j: usize, t: usize) -> u32 { self.upto[j][self.periods[j][t].1 as usize] + 1 }
}

#[derive(Debug, Clone)]
struct Pos {
    shares: f64,
    pyramid_level: usize,
    entry_qty: f64,
    exit_num: f64,
    category: i64,
    /// Execution price after slippage (FillPrice of later bars).
    fill_price: f64,
    /// Account money for one unit of the symbol's currency when it was bought (adds blend it by the money paid).
    rate: f64,
    raw_fill: f64,
    /// The order's level.
    anchor: f64,
    entry_row: usize,
    bars_held: f64,
    bars_prev: f64,
    entry_commission: f64,
    dividends: f64,
    roll_costs: f64,
    /// Funding accrued while open, for per-trade attribution ([PY] driver.py funding_accrued_open).
    funding: f64,
    margin_unit: f64,
    entry_trade_value: f64,
    entry_kind: &'static str,
    allocation_basis: f64,
    fraction: f64,
    fraction_basis: f64,
    exit_queued: bool,
    /// The queued market exit is due at the symbol's first open whatever the strategy's exit time (a closing exit
    /// routed or carried to an open).
    open_due: bool,
    session_close_decision: Option<usize>,
    queued_qty: f64,
    /// The decision row (local index) the order came from.
    src: usize,
    /// Daily strategies: exit levels frozen per day (the stop's and the limit's key: the owner period, or the logical
    /// session of a Day level, row 23), the levels, their ExitQty.
    level_day: (i64, i64),
    levels: (Option<f64>, Option<f64>),
    level_qty: (f64, f64),
    /// [PY] high/low/close-high/close-low since entry (the live watermarks) and their prior-close copy, which the
    /// open-phase and intrabar formulas read (Wave Q2); `crate::rt::SinceEntry` order.
    marks: [f64; 4],
    marks_prev: [f64; 4],
    /// [PY] track_excursions: the trade's MAE and MFE (0 at entry, kept through partial exits) and the prior close's.
    excursions: [f64; 2],
    excursions_prev: [f64; 2],
    /// E3b ([PY] state.prev_exit_stop/limit and their rows): the last calculated level of each family, in the units of
    /// the grid row that set it (-1: none yet).
    prev_exit: [f64; 2],
    prev_exit_row: [i64; 2],
    /// A target slot's own side (+1 or -1, the signed position's sign); 0 for an order-mode position (E7).
    tside: f64,
    /// E8 ([PY] pend_exit_drain): the fraction of the remaining position still owed on a capped exit.
    exit_drain: f64,
    /// E8 ([PY] pyramid_exit_num_open): the exit count at this bar's start; a position that exited since takes no add.
    exit_num_open: f64,
    /// [PY] entry_target_shares: the order's normal size when the fill was below it (Orders mode only), else 0.
    target_shares: f64,
    /// A seed position's closed pieces record the symbol's bars since entry ([PY] bars_held_asof), which its imported
    /// BarsHeld counter need not match; 0 for every other position.
    held_offset: f64,
    /// [PY] raw_entry_open of a target slot: the seed or adoption price that opened it (NaN for one a target fill
    /// opened); other positions export raw_fill.
    seed_raw: f64,
}

impl Pos {
    /// [PY] kernel _eside: a target slot's own side, else the strategy's.
    #[inline]
    fn side_of(&self, st: &StrategySpec) -> f64 { if self.tside != 0.0 { self.tside } else { st.side } }
    /// [PY] _opened_at_close: the entry filled at row `t`'s close (only such a fill starts the closes since the entry at once).
    /// The bar's path came before it: it touches none of the position's levels and is no high, low or excursion of it.
    fn opened_at_close(&self, t: usize) -> bool { self.entry_row == t && self.marks[2].is_finite() }
}

/// A resting entry order (daily strategies on intraday tests).
#[derive(Debug, Clone)]
struct Order {
    strategy: usize,
    category: i64,
    symbol: usize,
    src: usize,
    anchor: f64,
    raw_anchor: f64,
    sizing_basis: f64,
    price_step: f64,
    kind: &'static str,
    shares: f64,
    reduce_cut: bool,
    /// The size it rests with when it does not fill on its creation bar: [PY] sizes working orders at their
    /// order price, cash clip included (driver.py:7960-7995 _compute_frozen_pending_shares).
    rest_shares: f64,
    expiry_row: usize,
    priority: usize,
    created_row: usize,
    fill_allowed: bool,
    /// The candidate's static EntryScore (NaN when absent or dynamic).
    entry_score: f64,
    limit_extra: f64,
    margin_unit: f64,
    allocation_commission: f64,
    /// The candidate's Quantity value at its decision row (E1c: QtyPrice: FillPrice sizes it again at the fill).
    quantity: f64,
    // The rounded stop of a stop-limit. The order anchor is the limit.
    stop_limit: Option<f64>,
    remainder: bool,
    /// MinOrder's reference price of a price order: its limit, else its stop (a stop-limit keeps its limit when it
    /// fills as a stop); NaN for a market order, which takes its decision close at the fill.
    min_order_px: f64,
    /// Row 35: the close batch a close-time order belongs to ([PY] _deferred_close_batches: 0 main, 1 re-entry,
    /// 2 release); a batch reports its missed price orders after its fills.
    batch: u8,
}

impl Order {
    /// The price the order is sized at: a stop-limit's limit, also when its stop filled (`anchor` is the leg that filled).
    fn order_px(&self) -> f64 { if self.stop_limit.is_some() { self.min_order_px } else { self.anchor } }
}

/// A group's allowance is evaluated at its first fill attempt and frozen for its owner period.
#[derive(Clone, Default)]
struct EntryBudget {
    allowance: Option<i64>,
    filled: i64,
}

/// Numeric StatsGroup reservations live through all allocation passes of one bar.
/// Same-symbol occupancy is separate and follows the actual positions/orders.
struct NumericCapBook {
    positions: Vec<i64>,
    new_positions: Vec<i64>,
    /// The long value and the short value as a negative sum ([PY] stats_group_cap_long_values / _short_values).
    long: Vec<f64>,
    short: Vec<f64>,
    /// Per MinFreeCash group: its free cash less the working orders' and this bar's admissions' reservations
    /// ([PY] stats_group_cap_free_cash, set once per bar, then reserved through every pass).
    free_cash: Vec<f64>,
    /// Per group (MaxNewInv, MaxNewExp): the value this bar's admissions reserved ([PY] stats_group_cap_new_values,
    /// reset each bar, given back only by the ThisClose release pass).
    new_invested: Vec<f64>,
    /// This bar's MaxNewPos per group (a formula's value, else the static cap).
    new_caps: Vec<Option<f64>>,
    /// This bar's formula caps per group, in GROUP_CAPS order (only read for caps the group gives as formulas).
    formula_caps: Vec<[Option<f64>; 4]>,
    symbols: Vec<Vec<f64>>,
    /// The same dollars per Category, written where `symbols` is, for a group with MaxCatExp or MaxCatInv.
    categories: Vec<Option<HashMap<i64, f64>>>,
    /// (group, symbol) cells whose values may be non-zero (reset clears only these).
    touched: Vec<(usize, usize)>,
}

impl NumericCapBook {
    fn new(specs: &[crate::strat::StatsGroupSpec], symbols: usize) -> Self {
        let groups = specs.len();
        Self { positions: vec![0; groups], new_positions: vec![0; groups],
               long: vec![0.0; groups], short: vec![0.0; groups], free_cash: vec![0.0; groups],
               new_invested: vec![0.0; groups], new_caps: vec![None; groups], formula_caps: vec![[None; 4]; groups],
               symbols: vec![vec![0.0; symbols]; groups],
               categories: specs.iter().map(|g| caps_category_dollars(g).then(HashMap::new)).collect(),
               touched: Vec::new() }
    }

    fn reset(&mut self) {
        self.positions.iter_mut().for_each(|x| *x = 0);
        self.new_positions.fill(0);
        self.long.fill(0.0);
        self.short.fill(0.0);
        self.free_cash.fill(0.0);
        self.new_invested.fill(0.0);
        self.new_caps.fill(None);
        self.formula_caps.fill([None; 4]);
        for &(g, j) in &self.touched { self.symbols[g][j] = 0.0; }
        for by in self.categories.iter_mut().flatten() { by.clear(); }
        self.touched.clear();
    }

    /// A value joins the group's book on the strategy's side.
    fn add_value(&mut self, g: usize, side: f64, value: f64) {
        if side > 0.0 { self.long[g] += value; } else { self.short[g] -= value; }
    }

    /// [PY] kernel _sg_expo_blocked for one group: the invested and side exposure caps, then the one-sided net band
    /// and the gross cap, over the group's books with `value` more; `caps` reads a formula cap's bar value.
    fn exposure_label(&self, group: &crate::strat::StatsGroupSpec, g: usize, side: f64, value: f64, eq: f64,
                      caps: impl Fn(usize, Option<f64>) -> Option<f64>) -> Option<&'static str> {
        let (gl, gs) = (self.long[g], self.short[g]);
        let gross = gl - gs + value;
        let (first, first_cap, first_label, side_cap, side_label) = if side > 0.0 {
            (gl + value, group.max_long_invested, "max_long_invested", group.max_long_exposure, "max_long_exposure")
        } else {
            (gs.abs() + value, group.max_short_invested, "max_invested", group.max_short_exposure, "max_short_exposure")
        };
        if first_cap.is_some_and(|cap| cap_breached_above(first, cap)) { return Some(first_label); }
        if group.max_invested.is_some_and(|cap| cap_breached_above(gross, cap)) { return Some("max_invested"); }
        if side_cap.is_some_and(|cap| cap_breached_above(first / eq, cap)) { return Some(side_label); }
        // [PY] net_after = gl + gs +/- pos_val, gross_after = gl - gs + pos_val
        let net = (gl + gs + side * value) / eq;
        if side < 0.0 && caps(3, group.min_net_exposure).is_some_and(|cap| cap_breached_below(net, cap)) {
            return Some("min_net_exposure");
        }
        if side > 0.0 && caps(2, group.max_net_exposure).is_some_and(|cap| cap_breached_above(net, cap)) {
            return Some("max_net_exposure");
        }
        if caps(1, group.max_gross_exposure).is_some_and(|cap| cap_breached_above(gross / eq, cap)) {
            return Some("max_gross_exposure");
        }
        // MinNetInv refuses a short, it never cuts it: Reduce checks it again at the size the other caps left
        if side < 0.0 && group.min_net_invested.is_some_and(|cap| cap_breached_below(gl + gs - value, cap)) {
            return Some("min_net_invested");
        }
        None
    }

    /// [PY] driver.py _stats_group_cap_add_reason for a pyramid add of `value` (its magnitude): the group's position
    /// and new-entry counts with one more, then the invested and exposure caps over the long and short books, the
    /// net band one-sided; `eq` is the add's cap base.
    fn add_label(&self, group: &crate::strat::StatsGroupSpec, g: usize, side: f64, value: f64, eq: f64) -> Option<&'static str> {
        if group.max_positions.is_some_and(|cap| (self.positions[g] + 1) as f64 > cap) { return Some("max_positions"); }
        if group.max_new_positions.is_some_and(|cap| (self.new_positions[g] + 1) as f64 > cap) { return Some("max_new_positions"); }
        let (long, short) = if side > 0.0 { (self.long[g] + value, self.short[g]) } else { (self.long[g], self.short[g] - value) };
        let (gross, net) = (long - short, long + short);
        let above = [(group.max_long_invested, long, "max_long_invested"), (group.max_short_invested, -short, "max_short_invested"),
            (group.max_invested, gross, "max_invested"), (group.max_long_exposure, long / eq, "max_long_exposure"),
            (group.max_short_exposure, -short / eq, "max_short_exposure")];
        if let Some(&(_, _, label)) = above.iter().find(|(cap, after, _)| cap.is_some_and(|cap| cap_breached_above(*after, cap))) {
            return Some(label);
        }
        if side < 0.0 && group.min_net_exposure.is_some_and(|cap| cap_breached_below(net / eq, cap)) { return Some("min_net_exposure"); }
        if side > 0.0 && group.max_net_exposure.is_some_and(|cap| cap_breached_above(net / eq, cap)) { return Some("max_net_exposure"); }
        if group.max_gross_exposure.is_some_and(|cap| cap_breached_above(gross / eq, cap)) { return Some("max_gross_exposure"); }
        None
    }

    fn add_symbol(&mut self, g: usize, j: usize, category: i64, value: f64) {
        self.symbols[g][j] += value;
        if let Some(by) = &mut self.categories[g] { *by.entry(category).or_default() += value; }
        self.touched.push((g, j));
    }

    fn adjust(&mut self, spec: &PortfolioSpec, order: &Order, count: i64, new_count: i64, gross: f64, symbol: f64) {
        let si = order.strategy;
        for (g, group) in spec.stats_groups.iter().enumerate() {
            if !group.members.contains(&si) { continue; }
            self.positions[g] += count;
            self.new_positions[g] += new_count;
            if gross.is_finite() { self.add_value(g, spec.strategies[si].side, gross); }
            if symbol.is_finite() { self.add_symbol(g, order.symbol, order.category, symbol); }
        }
    }

    /// `filled`: the order became a position (marked); else a still-resting order keeps its order price.
    /// Row 24 (C4, [PY] driver.py _finalize_stats_group_cap_scheduled_reservations): a QtyFinal strategy's fill
    /// smaller than its order keeps the order's reserved value; an order its QtyFinal sizing took to zero
    /// (`qty_final_zero`) frees its position count and value but keeps its new-entry count.
    fn finalize(&mut self, cx: &Ctx, order: &Order, shares: Option<f64>, filled: bool, mark: f64,
                qty_final_zero: bool) {
        let (spec, pv) = (cx.spec, cx.pv_seen(order.symbol));
        let old = order.shares * order.anchor * pv;
        if shares.is_none() && qty_final_zero {
            self.adjust(spec, order, -1, 0, -old, -old);
            return;
        }
        let kept = filled && spec.strategies[order.strategy].ids.qty_final.is_some()
            && shares.is_some_and(|shares| shares + 1e-12 < order.shares);
        let new = if kept { old } else {
            shares.map_or(0.0, |shares| shares * if filled { mark } else { order.anchor } * pv)
        };
        let released = if shares.is_some() { 0 } else { -1 };
        self.adjust(spec, order, released, released, new - old, new - old);
    }
}

#[derive(Debug, Clone)]
struct Cand {
    strategy: usize,
    symbol: usize,
    src: usize,
    score: f64,
    /// Static entry values read at the decision row (limit, stop, quantity, EntryScore); NaN when absent or
    /// dynamic (then read through the runtime columns).
    entry: [f64; 4],
}

pub static ALLOC_NS: [std::sync::atomic::AtomicU64; 3] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
fn alloc_lap(slot: usize, since: &mut std::time::Instant) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("PHOTON_RUST_TIMING").is_some()) {
        return;
    }
    let now = std::time::Instant::now();
    ALLOC_NS[slot].fetch_add((now - *since).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    *since = now;
}

/// Lossless per-column storage for candidate fields: collapses all-identical columns to 0 bytes and exact float32
/// values (such as float32 Library items, small integers, and NaNs) to 4 bytes instead of 8, keeping full f64 when
/// any value would lose a single bit in f32.
enum CandVals {
    Const(f64),
    F32(Box<[f32]>),
    F64(Box<[f64]>),
}

impl CandVals {
    fn from_vec(v: Vec<f64>) -> Self {
        if v.is_empty() { return CandVals::Const(f64::NAN); }
        let first = v[0];
        if v.iter().all(|&x| x.to_bits() == first.to_bits() || (x.is_nan() && first.is_nan())) {
            return CandVals::Const(first);
        }
        if v.iter().all(|&x| x.is_nan() || ((x as f32) as f64).to_bits() == x.to_bits()) {
            let narrowed: Vec<f32> = v.into_iter().map(|x| x as f32).collect();
            return CandVals::F32(narrowed.into_boxed_slice());
        }
        CandVals::F64(v.into_boxed_slice())
    }
    #[inline(always)]
    fn at(&self, k: usize) -> f64 {
        match self {
            CandVals::Const(v) => *v,
            CandVals::F32(s) => s[k] as f64,
            CandVals::F64(s) => s[k],
        }
    }
    fn bytes(&self) -> usize {
        match self {
            CandVals::Const(_) => 0,
            CandVals::F32(s) => s.len() * 4,
            CandVals::F64(s) => s.len() * 8,
        }
    }
}

/// Structure-of-Arrays per-symbol candidate storage across the run.
/// `symbol` is implicit from the owning `sym_cands[j]` slot; `exec_row` is kept in a parallel `Vec<u32>` during
/// `per_symbol` and dropped immediately after building `row_refs`. Strategies with more than two non-constant entry
/// fields store their 3rd and 4th fields sparsely indexed by ascending candidate index `ov_cand`.
struct SymCands {
    src: Box<[u32]>,
    strategy: Box<[u16]>,
    score: CandVals,
    val0: CandVals,
    val1: CandVals,
    ov_cand: Box<[u32]>,
    ov0: CandVals,
    ov1: CandVals,
}

impl SymCands {
    #[inline]
    fn len(&self) -> usize { self.src.len() }
    fn bytes(&self) -> usize {
        self.src.len() * 4
            + self.strategy.len() * 2
            + self.score.bytes()
            + self.val0.bytes()
            + self.val1.bytes()
            + self.ov_cand.len() * 4
            + self.ov0.bytes()
            + self.ov1.bytes()
    }
    #[inline]
    fn overflow_at(&self, k: u32) -> [f64; 2] {
        let idx = self.ov_cand.binary_search(&k).expect("overflow candidate entry missing");
        [self.ov0.at(idx), self.ov1.at(idx)]
    }
}

/// Packed 6-byte row-to-candidate reference used when `n_sym <= u16::MAX` (25% smaller than `(u32, u32)`).
#[derive(Clone, Copy)]
#[repr(C, packed)]
struct RowRef16 {
    sym: u16,
    idx: u32,
}

enum RowRefs {
    Compact(Vec<RowRef16>),
    Wide(Vec<(u32, u32)>),
}

/// Per-strategy mapping from the 4 static entry fields (limit, stop, quantity, EntryScore) into `SymCands`.
#[derive(Clone, Copy)]
struct EntryLayout {
    const_vals: [f64; 4],
    /// 0 -> val0, 1 -> val1, 2 -> ov0, 3 -> ov1, 255 -> const_vals[f]
    slot_of: [u8; 4],
    needs_overflow: bool,
}

/// Allocation buffers reused across bars: only the entries a pass may have written are reset on the next pass.
/// `begin` records the slots of the open positions and working orders. Every other write to a per-slot field
/// (`resting`, `own_order_value`) must push its slot to `touched_k`, and every other write to a per-symbol field
/// (`symbol_shares`, `symbol_taken`, `sym_opp_held`, `sym_opp_taken`, `group_sym`) its symbol to `touched_j`:
/// recording every candidate's slot up front is simpler but cost about 0.25 s of a 45 s book.
struct Scratch {
    resting: Vec<bool>,
    own_order_value: Vec<Option<f64>>,
    group_sym: Vec<Vec<i64>>,
    symbol_shares: Vec<f64>,
    symbol_taken: Vec<bool>,
    sym_opp_held: Vec<[u32; 2]>,
    sym_opp_taken: Vec<[u32; 2]>,
    touched_k: Vec<usize>,
    touched_j: Vec<usize>,
    spare_book: Option<NumericCapBook>,
    /// Each strategy's candidate indices of the current pass (kept to reuse their buffers).
    per: Vec<Vec<usize>>,
    cursor: Vec<usize>,
    occupied: Vec<i64>,
    setup_used: Vec<i64>,
    max_setups: Vec<i64>,
    sequential_kept: Vec<i64>,
    py_slots: Vec<i64>,
    reservations: Vec<(usize, bool, f64)>,
    new_orders: Vec<Order>,
    close_orders: Vec<Order>,
    sequential_zero: Vec<(usize, usize, usize, usize, &'static str)>,
}

impl Scratch {
    fn new(slots: usize, n_sym: usize, groups: usize, s_count: usize) -> Scratch {
        Scratch {
            resting: vec![false; slots],
            own_order_value: vec![None; slots],
            group_sym: vec![vec![0; n_sym]; groups],
            symbol_shares: vec![0.0; n_sym],
            symbol_taken: vec![false; n_sym],
            sym_opp_held: vec![[0; 2]; n_sym],
            sym_opp_taken: vec![[0; 2]; n_sym],
            touched_k: Vec::new(),
            touched_j: Vec::new(),
            spare_book: None,
            per: vec![Vec::new(); s_count],
            cursor: vec![0; s_count],
            occupied: vec![0; s_count],
            setup_used: vec![0; s_count],
            max_setups: vec![i64::MAX; s_count],
            sequential_kept: vec![0; s_count],
            py_slots: Vec::new(),
            reservations: Vec::new(),
            new_orders: Vec::new(),
            close_orders: Vec::new(),
            sequential_zero: Vec::new(),
        }
    }

    /// Clear what the previous pass wrote, then remember the given slots (the pass records the rest it writes).
    fn begin(&mut self, slots: impl Iterator<Item = usize>, n_sym: usize) {
        for &k in &self.touched_k {
            self.resting[k] = false;
            self.own_order_value[k] = None;
        }
        for &j in &self.touched_j {
            self.symbol_shares[j] = 0.0;
            self.symbol_taken[j] = false;
            self.sym_opp_held[j] = [0, 0];
            self.sym_opp_taken[j] = [0, 0];
            for row in &mut self.group_sym { row[j] = 0; }
        }
        self.touched_k.clear();
        self.touched_j.clear();
        for k in slots {
            self.touched_k.push(k);
            self.touched_j.push(k % n_sym);
        }
    }
}

/// Position slots (strategy x symbol) plus the sorted list of the open ones: the bar loop visits only those.
#[derive(Clone)]
struct Book {
    slots: Vec<Option<Pos>>,
    active: Vec<usize>,
}

impl std::ops::Deref for Book {
    type Target = [Option<Pos>];
    fn deref(&self) -> &[Option<Pos>] {
        &self.slots
    }
}

/// `available` plus one held slot's part of the native futures free cash ([PY] _native_futures_free_cash): `price` is
/// its entry price and `margin` its collateral (shares times the margin unit). F1 ([PY] kernel.py _futures_cash): a
/// held short without collateral adds no cash, like a released position (a same-close slot release too, [PY]
/// driver.py _native_futures_free_cash release_).
fn collateral_add(mut available: f64, compounded: bool, side: f64, shares: f64, price: f64, pv: f64, margin: f64,
                  released: bool) -> f64 {
    let principal = side*shares*price*pv;
    let released = released || (margin == 0.0 && side < 0.0);
    if compounded { if margin != 0.0 || released { available += principal; } }
    else if margin == 0.0 && !released { available -= principal; }
    if margin != 0.0 && !released { available -= margin; }
    available
}

impl Book {
    fn new(n: usize) -> Book {
        Book { slots: vec![None; n], active: Vec::new() }
    }
    fn open(&mut self, k: usize, p: Pos) {
        if self.slots[k].is_none() {
            let at = self.active.partition_point(|&x| x < k);
            self.active.insert(at, k);
        }
        self.slots[k] = Some(p);
    }
    fn clear(&mut self, k: usize) {
        if self.slots[k].take().is_some() {
            if let Ok(at) = self.active.binary_search(&k) {
                self.active.remove(at);
            }
        }
    }
    fn get_mut(&mut self, k: usize) -> Option<&mut Pos> {
        self.slots[k].as_mut()
    }
    /// The open slots, in slot order (strategy, then symbol), as a snapshot the caller may hold while closing.
    fn open_slots(&self) -> Vec<usize> {
        self.active.clone()
    }
    /// Event holdings: the open positions only (a dry-run open puts them back with `restore`).
    fn keep(&self) -> Vec<(usize, Pos)> {
        self.active.iter().map(|&k| (k, self.slots[k].clone().unwrap())).collect()
    }
    fn restore(&mut self, kept: Vec<(usize, Pos)>) {
        for &k in &self.active { self.slots[k] = None; }
        self.active = kept.iter().map(|(k, _)| *k).collect();
        for (k, p) in kept { self.slots[k] = Some(p); }
    }
}

/// Event holdings: the run state a dry-run open can change, kept at the close before it and put back after it
/// (`Ctx::dry_save` holds the context's part). Append-only lists keep their length; the per-slot flags their set
/// slots (`held_list`, `exited_list`).
struct DryKeep<'a> {
    cx: Vec<Box<dyn FnOnce(&Ctx<'a>) + 'a>>,
    book: Vec<(usize, Pos)>,
    cash: f64,
    pending: Vec<Order>,
    last_dead: Vec<Order>,
    realized: Vec<f64>,
    cum_comm: Vec<f64>,
    mark: Vec<f64>,
    budgets: Vec<EntryBudget>,
    priority: usize,
    held_list: Vec<usize>,
    exited_list: Vec<usize>,
    trades: usize,
    dividends: usize,
    maintenance: usize,
    roll_totals: Vec<f64>,
    funding_totals: Vec<f64>,
    maintenance_pending: Vec<bool>,
    maintenance_attempts: Vec<usize>,
    maintenance_status: Option<&'static str>,
    owner_flow_at: usize,
    loss_latch: (f64, bool),
    own_prev: Vec<f64>,
    entry_signals: Vec<usize>,
    target: Option<target::TargetKeep>,
}

/// Entry fields whose static values are taken once per candidate, at its decision row.
const ENTRY_FIELDS: [&str; 4] = ["entry_limit", "entry_stop", "quantity_expr", "entry_score"];
const OPEN_COST: usize = 0;
const CLOSE_COST: usize = 1;
const LIMIT_COST: usize = 2;
const STOP_COST: usize = 3;
/// End-of-data and end-of-test closes: close-route bps, generic Slippage formula ([PY] D:5910, D:6003).
const EOD_COST: usize = 4;
/// Rebalance trims: the global slippage_bps, close-route formula ([PY] _close_position(..., fill_route_=1)).
const REBAL_COST: usize = 5;
/// An exit drain: the global slippage_bps, close-route formula ([PY] _close_position(..., "exit_drain", fill_route_=1)).
const DRAIN_COST: usize = 6;
/// A known delisting's cash payout (`delistings`): booked at its declared price with no slippage, fee, impact or
/// rounding, size-priced costs included (close() never prices it again; KNOWN_BUGS Delist-Price-1: Python has no
/// payout and ignores the price).
const PAYOUT_COST: usize = 7;
/// Ctx::proven: a proven fill at the model's price, and one at its own (actual) fill price.
const PROVEN_MODEL: u8 = 1;
const PROVEN_ACTUAL: u8 = 2;
/// Per-route slippage formulas (OpenSlip, CloseSlip, LimitSlip, StopSlip), by route slot.
const ROUTE_SLIP_FIELDS: [&str; 4] = ["open_slip", "close_slip", "limit_slip", "stop_slip"];
/// No route slot: the generic Slippage formula prices the fill.
const GENERIC_SLIP: usize = usize::MAX;

/// The route formula slot of a limit/stop fill ([PY] driver_fill_math.route_slippage_slot): an intraday touch takes
/// the order's own slot; a fill through the level at the open takes the open slot, at the close the close slot;
/// a fill exactly at the level at the open keeps its slot only for buy stops and sell limits. Exactly: as the prices are
/// stored (f32), as `reaches`. Class: 0 open, 1 intraday, 2 close; `transaction_side` is +1 for a buy.
fn route_slot(transaction_side: f64, kind: &str, class: u8, raw: f64, trigger: f64) -> usize {
    let slot = match kind { "limit" => LIMIT_COST, "stop" => STOP_COST, _ => return if class == 2 { CLOSE_COST } else { OPEN_COST } };
    if class == 1 { return slot; }
    if raw as f32 == trigger as f32 {
        if class == 0 {
            return if (kind == "stop" && transaction_side > 0.0) || (kind == "limit" && transaction_side < 0.0) { slot } else { OPEN_COST };
        }
        return slot;
    }
    if class == 2 { CLOSE_COST } else { OPEN_COST }
}

/// Each symbol's bars are one contiguous run of grid rows (spec.columnar): local index = row - first row.
pub struct Local {
    first: Vec<usize>,
    len: Vec<usize>,
    /// Event holdings: the row of the current dry-run open (usize::MAX between them). A symbol whose bars end on
    /// the row before it has its synthetic bar there, one past its last bar, as Orders mode gives it: the dry run
    /// never reads whether the next row has a bar.
    dry: std::sync::atomic::AtomicUsize,
}

impl Local {
    #[inline]
    pub fn at(&self, j: usize, r: usize) -> usize {
        let f = self.first[j];
        if r >= f && r - f < self.len[j] { r - f }
        else if r == self.dry.load(std::sync::atomic::Ordering::Relaxed) && self.len[j] > 0 && r == f + self.len[j] { self.len[j] }
        else { usize::MAX }
    }
}

fn field(spec: &StrategySpec, name: &str) -> Option<usize> {
    spec.fields.get(name).copied()
}

fn frontier(program: &Program, roots: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut seen = vec![false; program.nodes.len()];
    let mut stack: Vec<usize> = roots.to_vec();
    while let Some(id) = stack.pop() {
        if seen[id] {
            continue;
        }
        seen[id] = true;
        let node = &program.nodes[id];
        if matches!(node.op, Op::Const(_)) {
            continue;
        }
        if node.position || node.portfolio {
            stack.extend(node.args.iter().copied());
        } else {
            out.push(id);
        }
    }
    out
}


fn decimal_parts(value: f64) -> Result<(u128, i32), String> {
    // Scientific shortest-roundtrip formatting keeps the significand small;
    // the numeric decimal value is the same as Python's str(float(value)).
    let text = format!("{:e}", value.abs());
    let (digits, exponent) = text.split_once('e').ok_or("PriceRound decimal representation")?;
    let places = digits.split_once('.').map_or(0, |(_, fraction)| fraction.len() as i32);
    let coefficient = digits.replace('.', "").parse::<u128>().map_err(|_| "PriceRound significand overflow")?;
    let exponent = exponent.parse::<i32>().map_err(|_| "PriceRound exponent overflow")? - places;
    Ok((coefficient, exponent))
}

/// Python rounds exact decimal half intervals away from zero. All other
/// inputs retain np.round(x / step) * step, including its binary product bits.
pub fn round_step(x: f64, step: f64) -> Result<f64, String> {
    if !(step.is_finite() && step > 0.0) || !x.is_finite() {
        return Ok(x);
    }
    if x == 0.0 { return Ok(x); }
    // The decimal test below can only find an exact half interval when x / step is within rounding error of one:
    // the shortest decimals of x and step are within half an ulp of them, so the decimal ratio is within
    // 4e-16 * |q| of q. Farther away, the answer is the binary formula (and in this range the decimal
    // arithmetic below cannot overflow, so no error is skipped).
    let q = x / step;
    if (1e-6..1e12).contains(&q.abs()) && (q.abs().fract() - 0.5).abs() > 1e-12 + 1e-14 * q.abs() {
        return Ok(q.round_ties_even() * step);
    }
    if q.abs() < 0.25 { return Ok(q.round_ties_even() * step); }
    let (mut numerator, x_exponent) = decimal_parts(x)?;
    let (step_coefficient, step_exponent) = decimal_parts(step)?;
    let mut denominator = step_coefficient;
    let exponent = x_exponent - step_exponent;
    let scaled = 10u128.checked_pow(exponent.unsigned_abs()).and_then(|scale| if exponent >= 0 {
        numerator = numerator.checked_mul(scale)?;
        numerator.checked_mul(2)
    } else {
        denominator = denominator.checked_mul(scale)?;
        numerator.checked_mul(2)
    });
    let Some(twice) = scaled else {
        // x / step = c * 10^k / s with whole c and s, k > 0: 2c * 10^k / s is odd (a half interval) only if s holds the
        // k + 1 twos of the numerator. Without them the answer is the binary formula; [PY] stops past 50 digits.
        if exponent > 0 && step_coefficient.trailing_zeros() <= exponent as u32 && q.abs() < 1e49 {
            return Ok(q.round_ties_even() * step);
        }
        return Err("PriceRound decimal scale overflow".into());
    };
    if twice % denominator != 0 || (twice / denominator) % 2 == 0 {
        return Ok((x / step).round_ties_even() * step);
    }
    let interval = (twice / denominator) / 2 + 1;
    let product = interval.checked_mul(step_coefficient).ok_or("PriceRound decimal product overflow")?;
    let rounded = format!("{product}e{step_exponent}").parse::<f64>()
        .map_err(|_| "PriceRound decimal product representation")?;
    Ok(rounded.copysign(x))
}

/// [PY] driver_accounting.equity_at_px: the account's position marks (`(slot, value)`, slots ascending) summed in
/// NumPy's pairwise order over the real strategies' dense cells; tracker rows are dropped, not zeroed (E.4), so they
/// do not change the sum's grouping.
fn account_marks(cx: &Ctx, marks: &[(usize, f64)]) -> f64 {
    let n = cx.n_sym;
    let sum = match &cx.real_row {
        None => numpy_sum_sparse(cx.spec.strategies.len() * n, marks),
        Some(rows) => {
            let items: Vec<(usize, f64)> = marks.iter().filter(|(k, _)| rows[k / n] != usize::MAX)
                .map(|&(k, v)| (rows[k / n] * n + k % n, v)).collect();
            numpy_sum_sparse(rows.iter().filter(|&&r| r != usize::MAX).count() * n, &items)
        }
    };
    sum * cx.pv_factor.unwrap_or(1.0)
}

/// E1b ([PY] capital_sizing.effective_capital): the sizing capital of an equity reference.
fn effective_capital(spec: &PortfolioSpec, value: f64) -> f64 {
    spec.fixed_sizing_capital.unwrap_or(value * spec.capital_factor)
}

/// E1b ([PY] driver.py _eff_cap_strat): the strategies' sizing capital; a fixed capital is shared in proportion to
/// their bases, the real strategies among themselves and a tracker its share of the whole total.
fn effective_capital_strategies(spec: &PortfolioSpec, refs: &[f64]) -> Vec<f64> {
    let Some(fixed) = spec.fixed_sizing_capital else { return refs.iter().map(|r| r * spec.capital_factor).collect() };
    let total = numpy_sum(refs);
    let mut out: Vec<f64> = refs.iter().map(|r| if total > 0.0 { fixed * r / total } else { 0.0 }).collect();
    if spec.strategies.iter().any(|s| s.tracker) {
        let real: Vec<f64> = refs.iter().zip(&spec.strategies).filter(|(_, s)| !s.tracker).map(|(r, _)| *r).collect();
        let real_total = numpy_sum(&real);
        for (si, st) in spec.strategies.iter().enumerate() {
            if !st.tracker { out[si] = if real_total > 0.0 { fixed * refs[si] / real_total } else { 0.0 }; }
        }
    }
    out
}

/// [PY] E1 allocator.cap_breached_above: an entry landing exactly on an exposure or invested cap passes; an upper
/// cap blocks only beyond its magnitude times 1e-9.
fn cap_breached_above(after: f64, cap: f64) -> bool {
    after > if cap >= 0.0 { cap * (1.0 + 1e-9) } else { cap * (1.0 - 1e-9) }
}

/// [PY] kernel.py _allocate: the account caps a real candidate breaches with `value` more (`svc` the short book's
/// magnitude), the last one in [PY]'s order; the net band is one-sided. An unset MaxGrossExp is +inf, which a negative
/// decision equity turns into a block; exactly zero equity leaves no gross room.
/// The multiplier of an account exposure cap (MaxLongExp, MaxShortExp, MaxGrossExp, Min/MaxNetExp) at decision equity
/// `eq`: the equity for a weight cap; for a dollar cap ([PY] exposure_mode='absolute', kernel _allocate) the ratio
/// cap / equity times the equity, with a nonpositive or non-finite equity read as 1 in the ratio.
fn cap_equity(spec: &PortfolioSpec, eq: f64) -> f64 {
    if !spec.exposure_absolute { return eq; }
    eq / if eq.is_finite() && eq > 0.0 { eq } else { 1.0 }
}

fn account_cap_label(spec: &PortfolioSpec, side: f64, lvc: f64, svc: f64, value: f64, eq: f64, zero_eq: bool)
    -> Option<&'static str> {
    let eq = cap_equity(spec, eq);
    let [long, short, gross] = spec.exposure_caps;
    let [min_net, max_net, invested, long_invested, short_invested] = spec.account_caps;
    let gross = if zero_eq { 0.0 } else { gross.unwrap_or(f64::INFINITY) };
    let mut label = None;
    if side > 0.0 {
        if long.is_some_and(|cap| cap_breached_above(lvc + value, cap * eq)) { label = Some("max_long_exposure"); }
        if max_net.is_some_and(|cap| cap_breached_above(lvc + value - svc, cap * eq)) { label = Some("max_net_exposure"); }
        if cap_breached_above(lvc + value + svc, gross * eq) { label = Some("max_gross_exposure"); }
        if long_invested.is_some_and(|cap| cap_breached_above(lvc + value, cap)) { label = Some("max_long_invested"); }
        if invested.is_some_and(|cap| cap_breached_above(lvc + value + svc, cap)) { label = Some("max_invested"); }
    } else {
        if short.is_some_and(|cap| cap_breached_above(svc + value, cap * eq)) { label = Some("max_short_exposure"); }
        if min_net.is_some_and(|cap| cap_breached_below(lvc - svc - value, cap * eq)) { label = Some("min_net_exposure"); }
        if cap_breached_above(lvc + svc + value, gross * eq) { label = Some("max_gross_exposure"); }
        if short_invested.is_some_and(|cap| cap_breached_above(svc + value, cap)) { label = Some("max_short_invested"); }
        if invested.is_some_and(|cap| cap_breached_above(lvc + svc + value, cap)) { label = Some("max_invested"); }
    }
    label
}

/// [PY] kernel _fill_gate (the sequential selector's caps, checked at each entry fill): the account symbol cap on the
/// projected quantity of the real rows, then _expo_reason over the running book `lvc`/`svc` (the short book's
/// magnitude) plus the fill's signed value `value` at its exposure price. Weight caps scale by the decision equity
/// (a zero or non-finite one read as 1), dollar caps are as given; the net band is one-sided by the sign of `value`.
fn sequential_fill_label(spec: &PortfolioSpec, lvc: f64, svc: f64, value: f64, eq: f64, symbol_value: f64)
    -> Option<&'static str> {
    if spec.max_symbol_exposure.is_some_and(|cap| symbol_value.abs() > eq.max(0.0) * cap + 1e-12) {
        return Some("max_symbol_exposure");
    }
    let e = if spec.exposure_absolute || !(eq.is_finite() && eq != 0.0) { 1.0 } else { eq };
    let long_new = lvc + value.max(0.0);
    let short_new = svc + (-value).max(0.0);
    let net = long_new - short_new;
    let [long, short, gross] = spec.exposure_caps;
    let [min_net, max_net, invested, long_invested, short_invested] = spec.account_caps;
    if long.is_some_and(|cap| cap_breached_above(long_new, cap * e))
        || short.is_some_and(|cap| cap_breached_above(short_new, cap * e))
        || min_net.is_some_and(|cap| value < 0.0 && cap_breached_below(net, cap * e))
        || max_net.is_some_and(|cap| value > 0.0 && cap_breached_above(net, cap * e))
        || gross.is_some_and(|cap| cap_breached_above(long_new + short_new, cap * e)) {
        return Some("exposure_cap");
    }
    if invested.is_some_and(|cap| cap_breached_above(long_new + short_new, cap)) { return Some("max_invested"); }
    if long_invested.is_some_and(|cap| cap_breached_above(long_new, cap)) { return Some("max_long_invested"); }
    if short_invested.is_some_and(|cap| cap_breached_above(short_new, cap)) { return Some("max_short_invested"); }
    None
}

/// [PY] kernel _bounded_reserve: the free cash an order holds in its MinFreeCash groups, its collateral (or its signed
/// cash at the order price) less its commission quote.
fn cash_reservation(cx: &Ctx, o: &Order, pos: &[Option<Pos>]) -> Result<f64, String> {
    let st = &cx.spec.strategies[o.strategy];
    let amount = if o.margin_unit != 0.0 { o.shares * o.margin_unit } else { st.side * o.shares * o.anchor * cx.pv(o.symbol) };
    let ctx = PosCtx { shares:o.shares, fill_price:o.anchor, fill_value:o.shares*o.anchor*cx.pv(o.symbol), side:st.side,
                       ..PosCtx::default() };
    Ok(amount - cx.commission(o.strategy, o.symbol, Some(o.src), &ctx, pos)?)
}

/// [PY] allocator._compute_reduce_shares ([PY] kernel._reduce_shares): the most shares of
/// `full` that fit every continuous cap, the smallest dollar headroom (each clipped at zero) over the contract value,
/// floored to the strategy's quantity step; 0 below QtyMin. The account caps use the running book `lvc`/`svc` (the
/// short book's magnitude) and `symbol` (the signed quantity held and working in the symbol). A short's MinNetExp
/// does not reduce (the caller rechecks it). The StatsGroup money caps of `groups` read the group book (long, and
/// short as a negative sum), percent caps over `sg_eq`, the entering strategy's allocation ([PY] CASH-8); a group's
/// net band does not reduce (the caller rechecks it).
#[allow(clippy::too_many_arguments)]
fn reduce_shares(cx: &Ctx, si: usize, j: usize, px: f64, full: f64, eq: f64, lvc: f64, svc: f64, symbol: f64,
                 groups: &[usize], book: &NumericCapBook, sg_eq: f64) -> Result<f64, String> {
    let spec = cx.spec;
    let st = &spec.strategies[si];
    let (side, pv) = (st.side, cx.pv(j));
    let mut lim = f64::INFINITY;
    let mut limits = 0;
    let mut take = |headroom: f64| { lim = lim.min(headroom.max(0.0)); limits += 1; };
    if !st.tracker {
        if let Some(cap) = spec.max_symbol_exposure { take(eq.max(0.0) * cap - ((side * symbol) * px) * pv); }
        let [long, short, gross] = spec.exposure_caps;
        let [_, max_net, invested, long_invested, short_invested] = spec.account_caps;
        let inf = f64::INFINITY;
        let eq = cap_equity(spec, eq);
        let gross = if cx.decision_equity_zero.get() { 0.0 } else { gross.unwrap_or(inf) };
        if side > 0.0 {
            let (long, max_net) = (long.unwrap_or(inf), max_net.unwrap_or(inf));
            if long * eq < inf { take(long * eq - lvc); }
            if max_net * eq < inf { take(max_net * eq - lvc + svc); }
            if gross * eq < inf { take(gross * eq - lvc - svc); }
            if let Some(cap) = long_invested { take(cap - lvc); }
            if let Some(cap) = invested { take(cap - lvc - svc); }
        } else {
            let short = short.unwrap_or(inf).abs();
            if short * eq < inf { take(short * eq - svc); }
            if gross * eq < inf { take(gross * eq - lvc - svc); }
            if let Some(cap) = short_invested { take(cap - svc); }
            if let Some(cap) = invested { take(cap - lvc - svc); }
        }
    }
    for &g in groups {
        let group = &spec.stats_groups[g];
        let cap = |k: usize, fixed: Option<f64>| if cx.group_has_formula_cap[g][k] { book.formula_caps[g][k] } else { fixed };
        let (gl, gs) = (book.long[g], book.short[g]);
        let heads = if side > 0.0 {
            [group.max_invested.map(|c| c - gl + gs), group.max_long_invested.map(|c| c - gl),
             cap(2, group.max_net_exposure).map(|c| c * sg_eq - gl - gs),
             cap(1, group.max_gross_exposure).map(|c| c * sg_eq - gl + gs),
             group.max_long_exposure.map(|c| c * sg_eq - gl)]
        } else {
            [group.max_invested.map(|c| c - gl + gs), group.max_short_invested.map(|c| c - gs.abs()),
             cap(1, group.max_gross_exposure).map(|c| c * sg_eq - gl + gs),
             group.max_short_exposure.map(|c| c * sg_eq - gs.abs()), None]
        };
        for headroom in heads.into_iter().flatten() { if headroom.is_finite() { take(headroom); } }
    }
    if limits == 0 { return Ok(full); }
    let contract = px * pv;
    let mut shares = if contract > 0.0 { lim / contract } else { 0.0 };
    let step = reduce_step(spec, st);
    if step > 0.0 { shares = floor_quantity(shares, step)?; }
    if shares < spec.qty_min { return Ok(0.0); }
    Ok(shares.min(full))
}

/// [PY] driver.py realtest_reduce_qty_round_steps: Reduce's rounding step in the allocator (a lot size overrides the
/// step; none once a QtyRound declaration moves the rounding after the allocation pass).
fn reduce_step(spec: &PortfolioSpec, st: &crate::strat::StrategySpec) -> f64 {
    if st.reduce_round_after { 0.0 } else if spec.qty_lot_size > 0.0 { spec.qty_lot_size } else { st.qty_round_step }
}

/// [PY] allocator.bounded_group_cap_headroom over the bounded caps the core carries, in its index order MaxNetInv (a
/// long's), MaxNewExp and MaxNewInv (the cap less this bar's admissions), MinFreeCash, the group's
/// MaxSymbolExposure, then its MaxCatExp and MaxCatInv in the order's `category`: the group's dollar headroom (clipped
/// at zero) and its field, the first smallest winning; None when none limits it. MinNetInv only refuses
/// (exposure_label).
/// `requirement`: a futures order's collateral, its MinFreeCash test in place of the notional; an equity short
/// breaching the floor has no headroom.
#[allow(clippy::too_many_arguments)]
fn bounded_headroom(group: &crate::strat::StatsGroupSpec, book: &NumericCapBook, g: usize, j: usize, category: i64, side: f64,
                    alloc: f64, notional: f64, commission: f64, requirement: Option<f64>) -> Option<(f64, &'static str)> {
    let mut head: Option<(f64, &'static str)> = None;
    let mut take = |available: f64, field: &'static str| {
        let available = available.max(0.0);
        if head.is_none_or(|(h, _)| available < h) { head = Some((available, field)); }
    };
    let new_value = book.new_invested[g];
    if let Some(cap) = group.max_net_invested.filter(|_| side > 0.0) { take(cap - book.long[g] - book.short[g], "max_net_invested"); }
    if let Some(cap) = group.max_new_exposure { take(cap * alloc - new_value, "max_new_exposure"); }
    if let Some(cap) = group.max_new_invested { take(cap - new_value, "max_new_invested"); }
    if let Some(floor) = group.min_free_cash {
        let free = book.free_cash[g];
        let available = free - floor - commission;
        match requirement {
            Some(required) => if required > available { take(available, "min_free_cash"); },
            None if side < 0.0 => if free + notional - commission < floor { return Some((0.0, "min_free_cash")); },
            None => take(available, "min_free_cash"),
        }
    }
    if let Some(cap) = group.max_symbol_exposure { take(cap * alloc - book.symbols[g][j], "max_symbol_exposure"); }
    if let Some(by) = &book.categories[g] {
        let value = by.get(&category).copied().unwrap_or(0.0);
        if let Some(cap) = group.max_category_exposure { take(cap * alloc - value, "max_category_exposure"); }
        if let Some(cap) = group.max_category_invested { take(cap - value, "max_category_invested"); }
    }
    head
}

/// Settings ShrinkToFit: the value an entry of `side` in symbol `j` may add before one of the Combined (account-wide:
/// every non-tracker strategy is a member) exposure caps (MaxSymExp, MaxExposure, MaxNetExp for a long, MinNetExp for
/// a short) is breached; +inf without one. Other groups' caps refuse as before.
fn shrink_room(spec: &PortfolioSpec, numeric: &NumericCapBook, groups: &[usize], j: usize, side: f64, eq_mtm: f64) -> f64 {
    let traders = spec.strategies.iter().filter(|s| !s.tracker).count();
    // [PY] the group's gross is gl - gs and its net gl + gs (the short book is a negative sum)
    let mut room = f64::INFINITY;
    for &g in groups {
        let group = &spec.stats_groups[g];
        if group.members.len() != traders { continue; }
        let cap = |k: usize, fixed: Option<f64>| if group.formula_caps.contains_key(GROUP_CAPS[k]) {
            numeric.formula_caps[g][k] } else { fixed };
        if let Some(cap) = group.max_symbol_exposure { room = room.min(eq_mtm * cap - numeric.symbols[g][j]); }
        if let Some(cap) = cap(1, group.max_gross_exposure) { room = room.min(eq_mtm * cap - (numeric.long[g] - numeric.short[g])); }
        if side > 0.0 { if let Some(cap) = cap(2, group.max_net_exposure) { room = room.min(eq_mtm * cap - (numeric.long[g] + numeric.short[g])); } }
        if side < 0.0 { if let Some(cap) = cap(3, group.min_net_exposure) { room = room.min((numeric.long[g] + numeric.short[g]) - eq_mtm * cap); } }
    }
    room
}

/// [PY] E1 allocator.cap_breached_below: a floor (MinNetExp) blocks only beyond its magnitude times 1e-9.
fn cap_breached_below(after: f64, floor: f64) -> bool {
    after < if floor < 0.0 { floor * (1.0 + 1e-9) } else { floor * (1.0 - 1e-9) }
}

/// [PY] step_rounding.drop_dust: a quantity below DUST_FRACTION (1e-9) of its reference in size is a float artifact
/// (the cash left over after a fill that spent it all), so zero.
fn drop_dust(quantity: f64, reference: f64) -> f64 {
    if quantity.abs() < 1e-9 * reference.abs() { 0.0 } else { quantity }
}

/// A PriceRound step applied to a trade price: a nonzero price never rounds to 0 ([PY] D1: it keeps its unrounded
/// value, where RealTest fills it at 0).
/// PRS-1 ([PY] driver_fill_math.round_order_price, kernel _ostep): the global directional order-price step, a stop
/// against the strategy side and a limit in its favour; identity without a step.
fn order_step(steps: [f64; 2], px: f64, side: f64, is_stop: bool) -> f64 {
    let step = if px >= 1.0 { steps[0] } else { steps[1] };
    if !(step > 0.0) || !px.is_finite() { return px; }
    let mut q = px / step;
    let nearest = q.round_ties_even();
    if (q - nearest).abs() <= 1e-12 * q.abs().max(1.0) { q = nearest; }
    if (side > 0.0) == is_stop { q.ceil() * step } else { q.floor() * step }
}

fn price_round(x: f64, step: f64) -> Result<f64, String> {
    let rounded = round_step(x, step)?;
    Ok(if rounded == 0.0 && x != 0.0 { x } else { rounded })
}

/// Decimal-grid floor, including the binary64 cap correction in step_rounding.py.
fn floor_quantity(value: f64, step: f64) -> Result<f64, String> {
    quantize_quantity(value, step, QuantityRound::Floor)
}

/// Find a quantity whose actual commission fits after paying the principal.
/// Try the closest lots first, then bracket the affordability boundary. The
/// lower bound always carries a quote evaluated at that quantity.
fn cash_clip_with_fee(mut hi: f64, cash: f64, px: f64, pv: f64, step: f64, minimum: f64,
    mut quote: impl FnMut(f64) -> Result<f64, String>) -> Result<(f64, f64), String> {
    let requested = hi;
    for _ in 0..(if step > 0.0 { 8 } else { 0 }) {
        let shares = floor_quantity(hi.next_down(), step)?;
        if shares <= 0.0 || shares < minimum { return Ok((0.0, 0.0)); }
        let fee = quote(shares)?;
        if cash - shares * px * pv >= fee { return Ok((shares, fee)); }
        hi = shares;
    }
    let (mut lo, mut fee_at_lo) = (0.0, 0.0);
    for _ in 0..54 {
        let shares = floor_quantity(lo + (hi - lo) * 0.5, step)?;
        if shares <= lo || shares >= hi { break; }
        let fee = quote(shares)?;
        if cash - shares * px * pv >= fee {
            lo = shares;
            fee_at_lo = fee;
        } else {
            hi = shares;
        }
    }
    if lo < minimum || drop_dust(lo, requested) == 0.0 { Ok((0.0, 0.0)) } else { Ok((lo, fee_at_lo)) }
}

fn quantize_quantity(value: f64, step: f64, mode: QuantityRound) -> Result<f64, String> {
    if !value.is_finite() || step <= 0.0 { return Ok(value); }
    let mut scale = 1.0;
    let mut coefficient = step.round_ties_even();
    while coefficient / scale != step && scale < 1e15 {
        scale *= 10.0;
        coefficient = (step * scale).round_ties_even();
    }
    let units = value / step;
    if mode != QuantityRound::Round && value >= 0.0 && coefficient > 0.0 && coefficient / scale == step
        && units.is_finite() && units + 2.0 <= 2f64.powi(53) / coefficient {
        let mut count = units.floor();
        let mut rounded = count * coefficient / scale;
        if rounded > value { count -= 1.0; rounded = count * coefficient / scale; }
        let following = (count + 1.0) * coefficient / scale;
        if following <= value {
            count += 1.0;
            rounded = following;
        }
        return Ok(if mode == QuantityRound::Ceil && rounded < value {
            (count + 1.0) * coefficient / scale
        } else { rounded });
    }
    let (mut numerator, exponent) = decimal_parts(value)?;
    let (step_coefficient, step_exponent) = decimal_parts(step)?;
    let mut denominator = step_coefficient;
    let exponent = exponent - step_exponent;
    let scaled = 10u128.checked_pow(exponent.unsigned_abs()).and_then(|scale| if exponent >= 0 {
        numerator.checked_mul(scale).map(|up| numerator = up)
    } else {
        denominator.checked_mul(scale).map(|up| denominator = up)
    });
    if scaled.is_none() {
        // Both coefficients have 17 digits at most, so the value and its step are 21 orders apart: it holds no whole
        // step, or its nearest multiples are the value itself in binary64.
        let far = if exponent > 0 { value.abs() } else if mode == QuantityRound::Ceil { step } else { 0.0 };
        return Ok(far.copysign(value));
    }
    let mut count = numerator / denominator;
    let remainder = numerator % denominator;
    if mode == QuantityRound::Round {
        // Compare the decimal remainder with half the step without doubling it.
        let complement = denominator - remainder;
        if remainder > complement || (remainder == complement && count % 2 == 1) {
            count += 1;
        }
    } else if mode == QuantityRound::Ceil && remainder != 0 {
        count += 1;
    }
    let decimal_multiple = |count: u128| -> Result<f64, String> {
        let product = count.checked_mul(step_coefficient).ok_or("QtyRound decimal product overflow")?;
        format!("{product}e{step_exponent}").parse::<f64>().map_err(|_| "QtyRound decimal representation".into())
    };
    let rounded = decimal_multiple(count)?;
    if mode == QuantityRound::Round { return Ok(rounded.copysign(value)); }
    let following = decimal_multiple(count.checked_add(1).ok_or("QtyRound count overflow")?)?;
    let use_following = following <= value.abs() || (mode == QuantityRound::Ceil && rounded < value.abs());
    Ok((if use_following { following } else { rounded }).copysign(value))
}

/// Match NumPy 2.2.6's contiguous add.reduce with its default 8192-value buffer.
pub(crate) fn numpy_sum(values: &[f64]) -> f64 {
    values.chunks(8192).fold(0.0, |sum, block| sum + pairwise_sum(block))
}

/// `numpy_sum` over a vector of `len` values that are zero except at `items` (sorted by index), bit for bit: a block
/// with no non-zero value sums to +0.0 exactly as the dense pairwise tree does, so only touched blocks are computed.
fn numpy_sum_sparse(len: usize, items: &[(usize, f64)]) -> f64 {
    let mut sum = 0.0;
    let mut start = 0;
    while start < len {
        let end = (start + 8192).min(len);
        let a = items.partition_point(|x| x.0 < start);
        let b = items.partition_point(|x| x.0 < end);
        sum += if a == b { 0.0 } else { pairwise_sparse(start, end, &items[a..b]) };
        start = end;
    }
    sum
}

fn pairwise_sparse(start: usize, end: usize, items: &[(usize, f64)]) -> f64 {
    let n = end - start;
    if items.is_empty() {
        return 0.0;
    }
    if n <= 128 {
        let mut dense = [0.0f64; 128];
        for &(k, v) in items {
            dense[k - start] = v;
        }
        return pairwise_sum(&dense[..n]);
    }
    let middle = start + (n / 2) / 8 * 8;
    let split = items.partition_point(|x| x.0 < middle);
    pairwise_sparse(start, middle, &items[..split]) + pairwise_sparse(middle, end, &items[split..])
}

/// Inner grouping: numpy/_core/src/umath/loops_utils.h.src, pairwise_sum.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 { return values.iter().fold(-0.0, |sum, &value| sum + value); }
    if n > 128 {
        let middle = (n / 2) / 8 * 8;
        return pairwise_sum(&values[..middle]) + pairwise_sum(&values[middle..]);
    }
    let mut lanes: [f64; 8] = std::array::from_fn(|i| values[i]);
    let mut i = 8;
    while i + 8 <= n {
        for lane in 0..8 { lanes[lane] += values[i + lane]; }
        i += 8;
    }
    let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for &value in &values[i..] { sum += value; }
    sum
}

/// Whether a bar's price reaches the level of a stop or limit order that buys (`side` > 0) or sells: the one rule of
/// entries and exits (an exit trades against its position's side). Bars are stored as float32, so a level counts as
/// the price it is stored as: a stop at 9.79 is the bar price 9.789999961853027. The next float32 price is not it.
fn reaches(kind: &str, side: f64, market: f64, level: f64) -> bool {
    let above = (kind == "stop") == (side > 0.0);
    market.is_finite() && level.is_finite()
        && (if above { market >= level } else { market <= level } || (level as f32) as f64 == market)
}

/// One position or order as an aggregate item: its strategy, symbol and item variables (Side, Shares,
/// FillFraction, FillPrice, BarsHeld, StratNum).
#[derive(Clone, Copy)]
struct AggItem {
    strategy: usize,
    symbol: usize,
    side: f64,
    shares: f64,
    fill_fraction: f64,
    bars_held: f64,
    fill_price: f64,
    /// An order's dollars (|shares| x price x point value; NaN without a valid price, and for a position): the
    /// numerator of its FillFraction, which a live reader divides by its own S.Alloc (`Ctx::aggregate`).
    notional: f64,
}

impl AggItem {
    /// The item's formula context (kept compact: a book snapshot holds every position and order of a bar).
    fn ctx(&self) -> PosCtx {
        PosCtx { side: self.side, shares: self.shares, fill_fraction: self.fill_fraction, bars_held: self.bars_held,
                 fill_price: self.fill_price, strat_num: (self.strategy + 1) as f64, ..PosCtx::default() }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PositionSumKey {
    node: usize,
    strategy: usize,
    row: Option<usize>,
}

/// The positions and orders `PositionSum`/`OrderSum` see in the formula being evaluated, each list in strategy then
/// symbol order. Allocation SetupSkip: the open positions and the orders this allocation call accepted so far plus
/// the candidate (RealTest's live allocation).
#[derive(Default, Clone)]
struct AggView {
    positions: Vec<AggItem>,
    orders: Vec<AggItem>,
    /// Last symbol-independent PositionSum on these positions. An amended close clears it.
    position_sum: Cell<Option<(PositionSumKey, f64)>>,
    /// A decision-time snapshot (the book at a bar's close): S.Positions also reads it.
    snapshot: bool,
}

impl AggView {
    /// Insert an order item at its (strategy, symbol) place.
    fn insert_order(&mut self, item: AggItem) -> usize {
        let at = self.orders.partition_point(|o| (o.strategy, o.symbol) <= (item.strategy, item.symbol));
        self.orders.insert(at, item);
        at
    }
}

/// Formula StatsGroup caps, in NumericCapBook::formula_caps order (spec.py _GROUP_CAP_KEYS).
const GROUP_CAPS: [&str; 4] = ["max_positions", "max_gross_exposure", "max_net_exposure", "min_net_exposure"];

struct EvalEnv<'e, 'a> {
    cx: &'e Ctx<'a>,
    si: usize,
    j: usize,
    id: usize,
    bar: Option<usize>,
    /// The grid row aggregate items read (the formula bar's, or a book offset's earlier close).
    row: Option<usize>,
    ctx: PosCtx,
    pos: &'e [Option<Pos>],
}

/// The statistics scope an evaluation context reads (`own`: the one strategy when it is neither the account nor a group).
fn stat_scope<'a>(ctx: &PosCtx, own: &'a [usize; 1]) -> crate::stats::Scope<'a> {
    match (ctx.stat_group, ctx.stat_scope) {
        (Some(g), _) => crate::stats::Scope::Group(g),
        (None, Some(usize::MAX)) => crate::stats::Scope::Account,
        _ => crate::stats::Scope::Members(own),
    }
}

impl rt::Env for EvalEnv<'_, '_> {
    fn first_row(&self) -> Option<usize> { Some(self.cx.first_row[self.j]) }
    fn own_rows(&self) -> Option<&crate::own::OwnRows> { self.cx.own_rows[self.j].as_ref() }
    fn extern_at(&self, name: &str) -> Result<Option<PosCtx>, String> {
        self.cx.extern_ctx(self.si, self.j, self.id, self.bar, &self.ctx, self.pos, name)
    }
    /// StdDev(S.NetPct, n) ([PY] driver.py _eval_netpct_stddev): numpy's population std of the scope's S.NetPct over
    /// the last n completed rows (oldest first); NaN until n rows have completed since the start.
    fn netpct_stddev(&self, bars: usize, ctx: &PosCtx) -> Result<f64, String> {
        self.cx.netpct_stddev(self.si, bars, ctx)
    }
    fn aggregate(&self, agg: usize, _ctx: &PosCtx) -> Result<f64, String> {
        self.cx.aggregate(self, agg)
    }
    /// C55: the slot's last closed trade ([PY] OP_TRADE_VAR at I_LAST_TR[si, j]).
    fn trade_field(&self, field: u8, item: bool) -> Result<f64, String> {
        if item { return Err("a trade item field outside TradeStat".into()); }
        let last = if self.cx.trade_log_on { self.cx.last_trade.borrow()[self.si * self.cx.n_sym + self.j] } else { None };
        let log = self.cx.trade_log.borrow();
        Ok(rt::trade_field_value(last.map(|r| &log[r].2), field))
    }
    /// C55: [PY] core/exprs.py `_tradestat`: the item over the strategy's closed trades in close order (the last
    /// `count` when the count is finite and truncates to a value in 1..m), the finite values aggregated (none: 0;
    /// Sum, Avg and the population StdDev with NumPy's pairwise sums).
    fn tradestat(&self, id: usize) -> Result<f64, String> {
        let node = &self.cx.program.nodes[id];
        let Op::TradeStat { kind, counted, symbol } = node.op else { unreachable!() };
        let count = if counted {
            Some(rt::eval_with(self.cx.program, &self.cx.cols[self.j], node.args[1], self.bar, &self.ctx, self)?)
        } else { None };
        // Row 44 ([PY] driver.py _eval_tradestat): the trades on the symbol whose index is the filter truncated (as
        // int()); a missing filter reads 0
        let only = if symbol {
            let v = rt::eval_with(self.cx.program, &self.cx.cols[self.j], node.args[2], self.bar, &self.ctx, self)?;
            if !v.is_finite() { return Ok(0.0); }
            Some(v.trunc())
        } else { None };
        let log = self.cx.trade_log.borrow();
        let own: Vec<&[f64; rt::TRADE_FIELDS]> = log.iter()
            .filter(|(si, j, _)| *si == self.si && only.map_or(true, |s| *j as f64 == s)).map(|(_, _, r)| r).collect();
        let m = own.len();
        let mut skip = 0;
        if let Some(cnt) = count.filter(|c| c.is_finite()) {
            let c = if cnt.abs() < 9.0e18 { cnt.trunc() as i64 } else if cnt > 0.0 { m as i64 } else { 0 };
            if c > 0 && (c as usize) < m { skip = m - c as usize; }
        }
        let mut values = Vec::with_capacity(m - skip);
        for record in &own[skip..] {
            let v = rt::eval_with(self.cx.program, &self.cx.cols[self.j], node.args[0], self.bar, &self.ctx,
                                  &TradeItemEnv { record })?;
            if v.is_finite() { values.push(v); }
        }
        if values.is_empty() { return Ok(0.0); }
        Ok(match kind {
            2 => values.iter().copied().fold(values[0], |a, b| if b < a { b } else { a }),
            3 => values.iter().copied().fold(values[0], |a, b| if b > a { b } else { a }),
            _ => {
                let k = values.len() as f64;
                let total = numpy_sum(&values);
                match kind {
                    0 => total,
                    1 => total / k,
                    _ => {
                        let mean = total / k;
                        let squares: Vec<f64> = values.iter().map(|v| { let d = v - mean; d * d }).collect();
                        (numpy_sum(&squares) / k).sqrt()
                    }
                }
            }
        })
    }
    /// The book at the close of the row `bars` before the formula row (driver.py _eval_book_offset): items and
    /// market data read at that row; NaN before the first close the run keeps.
    fn book_offset(&self, x: usize, bars: usize, ctx: &PosCtx) -> Result<f64, String> {
        if let Op::PortfolioStat(stat) = self.cx.program.nodes[x].op {
            return self.cx.lagged_statistic(self.si, stat, bars, ctx);
        }
        let Some(row) = self.row.and_then(|r| r.checked_sub(bars)) else { return Ok(f64::NAN) };
        // The book counts back from the close it holds; the symbol's items and market data from the formula row.
        let Some(book_row) = self.cx.book_read_row.get().map_or(Some(row), |r| r.checked_sub(bars))
            else { return Ok(f64::NAN) };
        let view = self.cx.snapshots.borrow().iter().rev().find(|(r, _)| *r == book_row).map(|(_, v)| v.clone());
        let Some(view) = view else {
            if book_row + 1 < self.cx.spec.start_row { return Ok(f64::NAN); }  // before the run's first close
            return Err(format!("the book {bars} bars before the formula row is older than the {} closes kept", self.cx.snapshot_rows));
        };
        let bar = row.checked_sub(self.cx.first_row[self.j]);
        let env = EvalEnv { cx: self.cx, si: self.si, j: self.j, id: self.id, bar, row: Some(row), ctx: self.ctx,
                            pos: self.pos };
        let saved = self.cx.agg_view.replace(Some(view));
        let saved_row = self.cx.book_read_row.replace(Some(book_row));
        let out = rt::eval_with(self.cx.program, &self.cx.cols[self.j], x, bar, &self.ctx, &env);
        *self.cx.agg_view.borrow_mut() = saved;
        self.cx.book_read_row.set(saved_row);
        out
    }
}

/// C55: a TradeStat item's environment: the trade fields of one closed trade (the item reads nothing else).
struct TradeItemEnv<'r> {
    record: &'r [f64; rt::TRADE_FIELDS],
}

impl rt::Env for TradeItemEnv<'_> {
    fn trade_field(&self, field: u8, item: bool) -> Result<f64, String> {
        if !item { return Err("the last trade's fields inside a TradeStat item".into()); }
        Ok(rt::trade_field_value(Some(self.record), field))
    }
}

/// An aggregate item's environment: `This(x)` reads x in the evaluating symbol's context.
struct ItemEnv<'o, 'e, 'a> {
    outer: &'o EvalEnv<'e, 'a>,
}

impl rt::Env for ItemEnv<'_, '_, '_> {
    fn this(&self, x: usize) -> Result<f64, String> {
        let o = self.outer;
        rt::eval_with(o.cx.program, &o.cx.cols[o.j], x, o.bar, &o.ctx, o)
    }
}

struct RateScope<'r>(&'r Cell<usize>, usize);
impl Drop for RateScope<'_> { fn drop(&mut self) { self.0.set(self.1); } }

struct Ctx<'a> {
    /// The synthetic row and its capture, present only in Orders mode, and in an event-holdings run (the row of its
    /// current dry-run open, usize::MAX between them).
    orders: Option<(Cell<usize>, RefCell<OrdersExport>)>,
    agg_view: RefCell<Option<Rc<AggView>>>,
    /// The book at the close of recent rows (row, view), for formulas decided at a bar's close (EntrySetup,
    /// ExitRule, MaxNewPos): positions filled up to and including that bar, orders still resting after it.
    snapshots: RefCell<std::collections::VecDeque<(usize, Rc<AggView>)>>,
    /// For a Daily or Weekly strategy, per grid row: its clock's latest completed close before that row, the close
    /// whose book a carried entry decision reads ([PY] book_close_rows).
    book_closes: Vec<Option<Rc<Vec<i64>>>>,
    /// The close the current book view holds; a book total read k bars back counts from it ([PY] book_view_row).
    book_read_row: Cell<Option<usize>>,
    snapshot_on: bool,
    /// Book snapshots are recorded (also for book totals read bars back, which read the ring directly).
    keep_snapshots: bool,
    /// The closes the ring keeps: 65 ([PY] book_snapshots), or more when a Daily or Weekly strategy's latest
    /// completed close lies further back on an intraday grid.
    snapshot_rows: usize,
    /// The program has PositionSum/OrderSum aggregates (the allocation view is then built).
    agg_on: bool,
    program: &'a Program,
    spec: &'a PortfolioSpec,
    /// [PY] driver.py point_value_factor: a homogeneous point value scales the equity mark and open-PnL sums once,
    /// after the sum (equity_at_px); heterogeneous (imported) point values scale each term (None).
    pv_factor: Option<f64>,
    /// The entry of `spec.rates` that `pv` uses: `t`, the rate before row t, then `t + 1` from its close phase on.
    rate_row: Cell<usize>,
    /// Per owner, then for the account: the part of this close's cash that comes from its rate alone. Formulas read cash without it.
    close_shift: RefCell<Vec<f64>>,
    symbols: &'a [Symbol<'a>],
    cols: Vec<rt::KeptColumns<'a>>,
    names: HashMap<String, usize>,
    n_sym: usize,
    /// For each strategy: the StatsGroups it belongs to.
    groups_of: Vec<Vec<usize>>,
    /// Per node: the formula reads PosCount (only then is the strategy's open-position count needed).
    reads_poscount: Vec<bool>,
    /// PosCount as a StatsGroup MaxEntries rule reads it (the members' positions) while it is evaluated.
    group_poscount: Cell<Option<f64>>,
    /// Per node: the formula reads the strategy's own order fraction (OrderSum of its working orders).
    reads_own_fraction: Vec<bool>,
    statistics: RefCell<crate::stats::Statistics>,
    reads_statistics: Vec<bool>,
    /// Per node: the formula reads EntryDate, RTBarDate, ExitNum or the entry quantity.
    reads_dates: Vec<bool>,
    reads_symbol_count: Vec<bool>,
    reads_equity: Vec<bool>,
    runtime_quantity: Vec<bool>,
    /// Per strategy: its Category node, if any.
    category_field: Vec<Option<usize>>,
    /// Per strategy: the exit quantity node for market, stop and limit exits (specific fields override ExitQty).
    exit_qty_ids: Vec<[Option<usize>; 3]>,
    statistics_on: bool,
    /// C55: a formula reads closed trades (T.*, TradeStat): every close appends (strategy, symbol, fields) to
    /// `trade_log`, and `last_trade` holds each slot's latest entry there ([PY] St.TR, I_LAST_TR).
    trade_log_on: bool,
    trade_log: RefCell<Vec<(usize, usize, [f64; rt::TRADE_FIELDS])>>,
    last_trade: RefCell<Vec<Option<usize>>>,
    intraday: bool,
    /// The Daily plan's decision rows (the last row of each complete day).
    day_decision: Vec<bool>,
    /// The Weekly plan's decision rows (the last row of each complete week); empty without a Weekly strategy.
    week_decision: Vec<bool>,
    /// Per strategy in a run with clocks, its own bars (BarsHeld); None: the symbol's bars themselves.
    own_bars: Vec<Option<std::rc::Rc<OwnBars>>>,
    allocation: RefCell<Vec<f64>>,
    period_numbers: Vec<f64>,
    first_row: Vec<usize>,
    /// Each symbol's own bars on the base clock, when it has a hole between its first and last bar.
    own_rows: Vec<Option<crate::own::OwnRows>>,
    /// W18 BarsSinceEntry / BarsSinceExit: per strategy-symbol slot and kind (entry, exit), the grid rows of the
    /// latest fill and of the latest one on an earlier row (-1: none), so a formula bar before this row's fills reads
    /// the fill it saw.
    last_fill: RefCell<Vec<[[i64; 2]; 2]>>,
    grid_ms: Vec<i64>,
    row: Cell<usize>,
    strategy_cash: RefCell<Vec<f64>>,
    account_cash: Cell<f64>,
    /// The account cash at the previous close (before this bar's balance interest), and whether Cash reads it: a
    /// MaxNewPos formula and a formula StatsGroup cap read the decision-close book's cash ([PY] driver.py
    /// book_snapshots[t - 1][3] = state.cash[0], also with separate strategy cash).
    close_cash: Cell<f64>,
    on_close_cash: Cell<bool>,
    /// Row 24: per strategy, its cash before the bar's entry fills (taken before the main pass), the Cash a close
    /// entry's QtyFinal reads and the cap of its clamp ([PY] _preclose_cash_by_strategy); empty when no close-entry
    /// strategy has a QtyFinal.
    preclose_cash: RefCell<Vec<f64>>,
    /// Row 24 (C4): the cells whose order this bar sized to zero with a QtyFinal ([PY]
    /// stats_group_cap_zero_materialization); cleared with the bar's StatsGroup book.
    qty_final_zero: RefCell<Vec<usize>>,
    reads_cash: Vec<bool>,
    reads_position_shares: Vec<bool>,
    /// Per node: the formula reads a since-entry watermark (HighSinceEntry, ...).
    reads_marks: Vec<bool>,
    /// Per node: the formula reads MAE or MFE (filled from the position only with track_excursions).
    reads_excursions: Vec<bool>,
    /// E3b: per node, the formula reads PrevExitStop/Limit or the unrealized values.
    reads_prev_exit: Vec<bool>,
    /// Per strategy: one of its formulas reads PrevExitStop, PrevExitLimit.
    owner_reads_prev_exit: Vec<[bool; 2]>,
    reads_unrealized: Vec<bool>,
    /// E3b ([PY] state.prev_exit_*): a family's levels are remembered when any formula of the run reads it.
    prev_exit_on: [bool; 2],
    /// E3b OwnEquity ([PY] driver._own_equity_value): per node, the formula reads it; each strategy's realized P&L
    /// and commissions as they stand; the account's postings ([PY] cum_exogenous_carry); the one real strategy that
    /// starts with the whole shared account.
    reads_own_equity: Vec<bool>,
    reads_account_equity: Vec<bool>,
    reads_strategy_m2m: Vec<bool>,
    /// C26 (W4.5): Equity in a commission formula is the account cash ([PY] kernel _fill_commission A_CASH plus
    /// entry_principal_delta): `fee_equity` while a commission formula runs (None: no commission is running), set
    /// by the fill to the cash its principal leaves, else the account cash as it stands.
    fee_equity: Cell<Option<f64>>,
    /// C26 (W4.5) [PY] kernel _ib_open A_IB_*: the opening book a resting ExitStop/ExitLimit reads (long, short
    /// magnitude, the account equity at the open marks), taken at the end of the open phase; the bar's open marks.
    level_book: Cell<[f64; 3]>,
    /// [PY] kernel _exposure_context before _open_exits / _close_exits: the book a close- or open-qualified level
    /// reads (the positions then at the open or close marks over the account's equity there).
    phase_book: Cell<[f64; 3]>,
    levels_read_book: bool,
    bar_open_marks: RefCell<Vec<f64>>,
    fee_running: Cell<bool>,
    /// W4.5 sound (KNOWN_BUGS): the exposure the bar's exits took out of the running book since the decision
    /// (`event_exposure`), which the sequential fill gate leaves out; [PY] keeps an exited position in it.
    exited_exposure: Cell<[f64; 2]>,
    /// The marks `event_exposure` values the decision book at (the decision close; the open on the first bar).
    exposure_marks: RefCell<Vec<f64>>,
    own_realized: RefCell<Vec<f64>>,
    own_commission: RefCell<Vec<f64>>,
    /// Row 22 [PY] driver.py owner_fee_carry: each owner's FeesList and CashList amounts so far (non-trackers).
    owner_carry: RefCell<Vec<f64>>,
    account_postings: Cell<f64>,
    sole_owner: Option<usize>,
    /// E3b RTInvested ([PY] rt_investment): per node, the formula reads it; each strategy's long and short notionals
    /// at the last completed bar.
    reads_invested: Vec<bool>,
    invested: RefCell<Vec<[f64; 2]>>,
    /// The bar's decision equity is exactly zero (the caps then divide by the 1.0 guard): under the RealTest selector
    /// it leaves no gross room ([PY] kernel AI_EQ_ZERO, driver decision_equity_zero_).
    decision_equity_zero: Cell<bool>,
    /// The formulas read the live watermarks (from the bar's close-only update on: the close phase), else the
    /// prior close's ([PY] kernel prev_wm / live_wm).
    marks_live: Cell<bool>,
    /// The admitted floor shape has exactly one strategy, possibly in several groups.
    cash_floor: Option<f64>,
    carry: RefCell<Vec<f64>>,
    warnings: RefCell<Vec<(usize, usize, usize, f64, u8)>>,
    /// E1b: capital sizing is on (capital_factor != 1 or fixed_sizing_capital).
    cap_on: bool,
    /// The leverage multiplier of the long buying-power budget, when one clips long entries: the leverage, or under
    /// capital sizing without allow_negative_free_cash the applied leverage (1 without) ([PY] _active_entry_budget).
    bp_lev: Option<f64>,
    /// Long entries clip to the account cash ([PY] the cash clip: no negative free cash, no leverage or capital sizing).
    cash_clip: bool,
    /// W4.5 sound (KNOWN_BUGS Review-A-4): an account without leverage (spot) also clips the buying-power budget of
    /// capital sizing to its cash; [PY] spends the sizing capital past the cash.
    spot_cash: bool,
    /// With trackers: each strategy's row among the real strategies (usize::MAX for a tracker).
    real_row: Option<Vec<usize>>,
    /// The budget at admission counts this pass's admissions and the working-order reservations ([PY]
    /// sizing_uses_running_exposure, lev_reserved_long_: with leverage); capital sizing alone counts the opening book.
    bp_running: bool,
    exposure_caps_on: bool,
    /// the sequential selector with account exposure or symbol caps ([PY] kernel _fill_gate at each entry fill)
    sequential_caps: bool,
    /// Row 17 (a): the bar's real new-entry fills ([PY] driver.py new_entries_bar), read by the sequential selector's
    /// MaxNewEntries gate.
    new_entry_fills: Cell<i64>,
    /// A StatsGroup has MaxFillExp (a PhotonTest extension): commit_entry checks it at each member's entry fill.
    fill_caps: bool,
    /// commit_entry's last call refused its fill under MaxFillExp (read by the fill loop, which frees a new order's slot).
    fill_cap_refused: Cell<bool>,
    limit_extras: Vec<(Option<usize>, f64)>,
    open_equity: Cell<f64>,
    /// A3: the held longs' open less decision-close value, so buying power keeps the open marks.
    bp_long_offset: Cell<f64>,
    /// Open exposure plus committed fills, shared by allocation passes; intrabar exits do not refresh it.
    event_exposure: Cell<[f64; 2]>,
    /// The bar's opening book before any entry fill: [long value, short value, decision-cap equity] ([PY]
    /// driver.py net_exp_open and its parts, set once per bar); entry formulas read NetExp and its parts from it.
    open_book: Cell<[f64; 3]>,
    /// Whether a node reads a book total (PositionSum/OrderSum) anywhere below it.
    reads_aggregate: Vec<bool>,
    reads_this: Vec<bool>,
    quantity_constraints: Vec<bool>,
    account_events: RefCell<Vec<AccountEvent>>,
    /// Strategy-owned interest followed by shared account-owned balance interest.
    interest: RefCell<Vec<f64>>,
    margin_history: RefCell<Vec<Vec<f64>>>,
    maintenance_blocked: Cell<bool>,
    /// engine.session_risk: why no entry fills on this row (LossLatch::gate; trackers exempt), else None.
    entry_gate: Cell<Option<&'static str>>,
    /// 66d [PY] new_exposure_blocked: capital sizing with the account equity at or below zero sizes new entries zero
    /// and refuses their fills (trackers exempt); `exposure_warned`: its one-shot warning went out.
    exposure_blocked: Cell<bool>,
    exposure_warned: Cell<bool>,
    margin_nodes: Vec<Option<usize>>,
    margin_on: bool,
    roll_nodes: Vec<Option<usize>>,
    economics_history_on: bool,
    trade_value_ids: Vec<[Option<usize>; 2]>,
    /// [PY] E3 entry_order_dropped: an entry order was dropped at creation this bar (zero shares, or it can neither
    /// fill nor rest, such as a NextOpen limit the open missed), so the ThisClose release pass is due.
    order_dropped: Cell<bool>,
    /// The main pass's ThisClose/NextClose orders a non-finite EntryScore dropped this bar: the re-entry pass holds
    /// them (slot, group counts and money-cap reservation) as it holds the queued close orders ([PY] kernel W.dc_union,
    /// _drop_union, _queued_close_reserved).
    score_dropped_close: RefCell<Vec<Order>>,
    /// 543 P1-b6 (row 12): the order the strategies take their allocation turns in this bar (spec.strategy_order
    /// without a runtime StrategyScore), and each strategy's current StrategyScore ([PY] driver.py _strat_scores: a
    /// runtime one is evaluated once per bar for a strategy with a candidate, else it keeps its last value).
    turn_order: RefCell<Vec<usize>>,
    strategy_scores: RefCell<Vec<f64>>,
    /// MinOrder: specs: per symbol, the first row with a value of min_qty, market_min_qty and min_notional (usize::MAX:
    /// none), so `below_exchange_minimum`'s walk back to the last known value stops there.
    min_order_first: Vec<[usize; 3]>,
    /// MinOrder: specs: the last commit_entry refused its order below the exchange minimum (allocate_and_fill then
    /// cancels a working order).
    min_order_refused: Cell<bool>,
    /// MinOrder: specs: this bar's working orders cancelled that way; they release their reservations before the
    /// ThisClose release pass like the bar's dead orders ([PY] clears the pending cell, so its allocation sees none).
    min_order_cancelled: RefCell<Vec<Order>>,
    /// A proven fill ([PY] proven_shares_ / settled_: close_settlements, deferred_exit_ts): close() skips the volume,
    /// exit participation and nonpositive-price refusals (PROVEN_ACTUAL also books its raw price as the fill price);
    /// commit_entry commits the order's shares as given.
    proven: Cell<u8>,
    /// [PY] driver.py _settled_cells: this bar's (owner, symbol) cells close_settlements names (empty on a bar
    /// without legs); they take no native close-phase action.
    settled_cells: RefCell<Vec<bool>>,
    /// Refused entries, only with include_refused_entries (no work at all without it): this row's rows, then the
    /// compacted report (results._compact_refused_entries: the first row per row/strategy/symbol, at most
    /// refused_entries_max_rows, and the count of the further ones).
    refused: Option<RefCell<Vec<Refusal>>>,
    refused_kept: RefCell<(Vec<Refusal>, usize)>,
    /// A3c: the entries refused for a NaN or infinite Quantity (row, strategy, symbol), with or without the report.
    nonfinite: RefCell<Vec<(usize, usize, usize)>>,
    pnl: Option<RefCell<PnlBook>>,
    /// 8b C ([PY] driver split_cum): per symbol, sparse sorted `(row, cum_factor)` events where a split occurred
    /// (empty without a split): a live price times split_at(j, u) / split_at(j, fb) is in formula bar fb's share units.
    split_cum: Vec<Box<[(u32, f64)]>>,
    /// The grid row whose share units the live state is in ([PY] split_units_row: the bar's split applies at its
    /// open), usize::MAX before the first.
    units_row: Cell<usize>,
    /// The formula being evaluated reads its own position in its formula bar's units (the exit formulas: [PY]
    /// _eval_runtime_expr converts FillPrice, the shares, FillQty and the watermarks of exit_rule_eval,
    /// exit_<family>_level and exit_qty_eval).
    position_units: Cell<bool>,
    /// E8 ([PY] exit_volume_consumed): the shares this bar's exits took from each symbol's exit budget.
    exit_consumed: RefCell<Vec<f64>>,
    entry_consumed: RefCell<Vec<f64>>,
    spill_out: RefCell<HashMap<usize, Order>>,
    spill_cancelled: RefCell<Vec<usize>>,
    /// Precomputed per-strategy MinFreeCash floor groups (avoids Vec alloc per candidate).
    strat_floors: Vec<Vec<(usize, f64)>>,
    /// Precomputed per-group flags for `group.formula_caps.contains_key(GROUP_CAPS[k])`.
    group_has_formula_cap: Vec<[bool; 4]>,
    /// Precomputed per-symbol flag: has a supplied coarse clock.
    sym_is_coarse: Vec<bool>,
}

/// A grid row's statistics date (YYYYMMDD): the date period numbers, EntryDate/RTBarDate and T.DateIn/T.DateOut read
/// ([PY] driver.py rt_calendar_dates); the source's local dates when spec.py sends them (row 57(b)).
fn statistics_date(spec: &PortfolioSpec, grid_ms: &[i64], row: usize) -> f64 {
    match spec.statistics_dates.get(row) {
        Some(&date) => date,
        None => crate::eval::calendar_date(grid_ms[row] + spec.statistics_time_offset_ms),
    }
}

// [PY] codes.py rejection codes
const REJ_CAPACITY: i64 = 1;
const REJ_SAME_BAR_REENTRY: i64 = 2;
const REJ_HELD_PREV_CLOSE: i64 = 3;
const REJ_SETUP_SKIP: i64 = 4;
const REJ_EXTERN: i64 = 5;
const REJ_MAX_SAME_SYMBOL: i64 = 6;
const REJ_OPPOSITE_HELD: i64 = 7;
const REJ_MAX_SAME_CATEGORY: i64 = 8;
const OWNER_STRATEGY: i64 = -2;
const OWNER_ACCOUNT: i64 = -1;

impl<'a> Ctx<'a> {
    /// W18 fill memory: a fill of `kind` (0 entry, 1 exit) on grid row `t` for slot `k`.
    fn record_fill(&self, k: usize, kind: usize, t: usize) {
        let mut fills = self.last_fill.borrow_mut();
        if fills.is_empty() { return; }
        let slot = &mut fills[k][kind];
        if slot[0] != t as i64 { slot[1] = slot[0]; }
        slot[0] = t as i64;
    }
    #[inline]
    fn split_at(&self, j: usize, row: usize) -> f64 {
        let Some(events) = self.split_cum.get(j) else { return 1.0; };
        if events.is_empty() { return 1.0; }
        let pos = events.partition_point(|&(r, _)| (r as usize) <= row);
        if pos == 0 { 1.0 } else { events[pos - 1].1 }
    }
    /// E8, D8 ([PY] previous_completed_bar_values over the fill bars): the volume of the symbol's previous
    /// complete bar, or zero on a bar that did not trade, computed on demand without a `Vec<Vec<f64>>` table.
    #[inline]
    pub(crate) fn fill_volume_at(&self, j: usize, i: usize) -> f64 {
        let b = self.symbols[j].execution();
        // (a dry-run open's synthetic bar may be one past the symbol's last bar)
        if i > b.len() || (i == b.len() && self.carried(j, Some(i)) == Some(i)) || !(b.v(i).is_finite() && b.v(i) > 0.0) {
            return 0.0;
        }
        if self.sym_is_coarse[j] {
            // [PY] a Daily-only symbol's completed bars are its Daily closes (coarse bindings period_complete), each
            // row of a session carrying that session's Daily volume
            let b = &self.symbols[j].base;
            return (0..i).rev().find(|&k| b.c(k).is_finite() && b.c(k) > 0.0).map_or(f64::NAN, |k| b.v(k));
        }
        for k in (0..i).rev() {
            if [b.o(k), b.h(k), b.l(k), b.c(k)].iter().all(|px| px.is_finite() && *px > 0.0) {
                return b.v(k);
            }
        }
        f64::NAN
    }
    /// Event holdings: the run state in this context that a dry-run open can change, as the steps that put
    /// it back. Append-only logs are cut back to their length.
    fn dry_save(&self) -> Vec<Box<dyn FnOnce(&Ctx<'a>) + 'a>> {
        let mut out: Vec<Box<dyn FnOnce(&Ctx<'a>) + 'a>> = Vec::new();
        macro_rules! keep {
            (cell: $($c:ident),*; refcell: $($r:ident),*; log: $($l:ident),*) => {
                $( let v = self.$c.get(); out.push(Box::new(move |cx: &Ctx<'a>| cx.$c.set(v))); )*
                $( let v = self.$r.borrow().clone(); out.push(Box::new(move |cx: &Ctx<'a>| *cx.$r.borrow_mut() = v)); )*
                $( let n = self.$l.borrow().len(); out.push(Box::new(move |cx: &Ctx<'a>| cx.$l.borrow_mut().truncate(n))); )*
            };
        }
        keep!(cell: book_read_row, group_poscount, row, account_cash, close_cash, on_close_cash, fee_equity, level_book,
                    phase_book, fee_running, exited_exposure, account_postings, decision_equity_zero, marks_live,
                    new_entry_fills, fill_cap_refused, open_equity, bp_long_offset, event_exposure, open_book,
                    maintenance_blocked, entry_gate, exposure_blocked, exposure_warned, order_dropped, min_order_refused,
                    proven, units_row, position_units;
              refcell: agg_view, snapshots, statistics, last_trade, allocation, last_fill, strategy_cash, preclose_cash, qty_final_zero,
                    bar_open_marks, exposure_marks, own_realized, own_commission, owner_carry, invested, carry, interest,
                    score_dropped_close, turn_order, strategy_scores, min_order_cancelled, settled_cells, refused_kept,
                    exit_consumed, entry_consumed, spill_out, spill_cancelled;
              log: trade_log, warnings, account_events, margin_history, nonfinite);
        if let Some(refused) = &self.refused {
            let v = refused.borrow().clone();
            out.push(Box::new(move |cx: &Ctx<'a>| *cx.refused.as_ref().unwrap().borrow_mut() = v));
        }
        out
    }

    fn dry_restore(&self, steps: Vec<Box<dyn FnOnce(&Ctx<'a>) + 'a>>) {
        for step in steps { step(self); }
    }

    /// Event holdings: a static read (a column or a formula) on a dry-run open's synthetic bar reads the decision bar
    /// before it, as the synthetic Orders bar carries that bar's values; nothing of the next row is read.
    #[inline]
    fn carried(&self, j: usize, bar: Option<usize>) -> Option<usize> {
        match (bar, &self.symbols[j].base.dry) {
            (Some(b), Some((row, first))) if b + first == row.load(std::sync::atomic::Ordering::Relaxed) => b.checked_sub(1),
            _ => bar,
        }
    }

    fn orders_at(&self, row: usize) -> Option<&RefCell<OrdersExport>> {
        self.orders.as_ref().filter(|(last, _)| last.get() == row).map(|(_, export)| export)
    }

    fn orders_has_bar(&self, local: &Local, row: usize, j: usize) -> bool {
        let i = local.at(j, row);
        let b = &self.symbols[j].base;
        i != usize::MAX && [b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|v| v.is_finite() && *v > 0.0)
    }

    /// Compact the finished rows' refusals ([PY] results._compact_refused_entries), so a run that refuses millions of
    /// setups keeps only the report.
    fn compact_refused(&self) {
        let Some(rows) = &self.refused else { return };
        let mut rows = rows.borrow_mut();
        let mut kept = self.refused_kept.borrow_mut();
        if rows.is_empty() { return; }
        // every row here is of one bar: the cell (strategy, symbol) is the key
        let mut seen: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::with_capacity(rows.len());
        for row in rows.drain(..) {
            if !seen.insert((row.1, row.2)) { continue; }
            if kept.0.len() < self.spec.refused_entries_max_rows { kept.0.push(row); } else { kept.1 += 1; }
        }
    }
    /// [PY] kernel _refuse: one refused-entry record, only with include_refused_entries.
    fn refuse(&self, t: usize, si: usize, j: usize, code: i64, cap: &'static str, owner: i64) {
        if let Some(rows) = &self.refused { rows.borrow_mut().push((t, si, j, code, cap, owner)); }
    }
    /// [PY] kernel _fill_refuse: a fill-stage refusal; account caps carry the account as owner.
    fn fill_refuse(&self, t: usize, si: usize, j: usize, reason: &'static str) {
        if self.refused.is_none() { return; }
        let account = matches!(reason, "capital_sizing_equity_nonpositive" | "maintenance_exposure_gate"
            | "zero_volume" | "volume_exhausted" | "max_symbol_exposure" | "exposure_cap" | "max_invested"
            | "max_long_invested" | "max_short_invested" | "min_free_cash" | "max_new_entries" | "max_same_cat"
            | "exposure_group_cap" | "leverage_buying_power_exhausted");
        let code = if account || reason == "max_new_entries_per_strategy" { REJ_CAPACITY }
            else if reason == "reentry_guard_blocked" { REJ_SAME_BAR_REENTRY }
            else if matches!(reason, "not_in_universe" | "out_of_universe_at_fill") { REJ_EXTERN } else { REJ_SETUP_SKIP };
        let owner = if account && !(reason == "min_free_cash" && !self.spec.shared_cash) { OWNER_ACCOUNT } else { OWNER_STRATEGY };
        self.refuse(t, si, j, code, reason, owner);
    }
    /// 66d [PY] driver.py new_exposure_blocked = _cap_sizing_active and equity <= 0 (a non-finite equity reads the
    /// cash), with warnings.warn("capital_sizing_equity_nonpositive") once per run (runtime warning kind 17).
    fn ruin_check(&self, t: usize, equity: f64, cash: f64) {
        if !self.cap_on { return; }
        let equity = if equity.is_finite() { equity } else { cash };
        self.exposure_blocked.set(equity <= 0.0);
        if equity <= 0.0 && !self.exposure_warned.replace(true) {
            self.warnings.borrow_mut().push((usize::MAX, usize::MAX, t, equity, 17));
        }
    }
    fn session(&self, si: usize, j: usize) -> Option<&crate::clock::SessionPlan> {
        self.spec.strategies[si].clock_id.map(|id| self.symbols[j].named[id].plan.as_ref())
    }
    /// A scheduled strategy clock's decision row `r` decides symbol `j` only when the symbol has a bar of the clock in
    /// the period the row publishes: its own, or (D17/Q6) the period before ([PY] expression_preparation
    /// `__strategy_clock_decision_<size>` = decision mask & a finite period close, ANDed into the exit rule; an intraday
    /// period's bar needs every base bar). A test-clock strategy in a clock-managed run: the symbol's bar on the row
    /// (its one-row period). Other clocks: the decision row.
    fn decides(&self, si: usize, j: usize, r: usize) -> bool {
        let st = &self.spec.strategies[si];
        if let Some(id) = st.clock_id {
            let native = &self.symbols[j].named[id];
            let p = native.plan.available[r];
            return native.plan.decision[r] && p >= 0 && native.bars.c(p as usize).is_finite();
        }
        let sym = &self.symbols[j];
        let i = r.checked_sub(self.first_row[j]).filter(|&i| i < sym.base.len());
        if !st.daily { return st.weekly || !st.scheduled || i.is_some_and(|i| sym.base.c(i).is_finite()); }
        self.day_decision[r] && i.is_some_and(|i| sym.base_to_daily[i] >= 0 && sym.daily.c(sym.base_to_daily[i] as usize).is_finite())
    }
    /// The symbol's bar before local row `i`, for what is decided or paid with what was known then: its own last one on
    /// the data's bars ([PY] _bar_before). A strategy on a slower clock reads the grid row, whose period map already
    /// passes over rows without a bar.
    #[inline]
    fn bar_before(&self, si: usize, j: usize, i: usize) -> Option<usize> {
        let st = &self.spec.strategies[si];
        match &self.own_rows[j] {
            Some(own) if !(st.coarse_clock || st.daily || st.weekly || st.clock_id.is_some()) => own.before(i),
            _ => i.checked_sub(1),
        }
    }
    /// Row `r` is a decision row of the strategy's own Daily or Weekly clock ([PY] CompiledStrategy.decision_mask, the
    /// rows its scheduled source rows publish); a strategy on the test clock decides on every row.
    fn clock_decides(&self, si: usize, r: usize) -> bool {
        let st = &self.spec.strategies[si];
        if st.weekly { self.week_decision[r] } else if st.daily { self.day_decision[r] } else { true }
    }
    /// BarsHeld of a position as of row `t`, on or after its entry: the strategy bar of `t` minus the one of its entry
    /// ([PY] bars_held_asof). A strategy on the data's bars reads its counter, which covers this bar and a seed's offset.
    fn bars_held(&self, p: &Pos, si: usize, j: usize, t: usize) -> f64 {
        match &self.own_bars[si] {
            Some(own) => own.begun(j, t).saturating_sub(own.begun(j, p.entry_row)) as f64,
            None => p.bars_held - 1.0 + p.held_offset,
        }
    }
    /// The same for an exit that fills at the symbol's next open or close from row `t` on; None on the data's own bars.
    fn bars_at_next_fill(&self, p: &Pos, si: usize, j: usize, t: usize) -> Option<f64> {
        self.own_bars[si].as_ref().map(|own| own.next(j, t).saturating_sub(own.begun(j, p.entry_row)) as f64)
    }
    /// [PY] driver_event_realism.event_realism_fill_block_reason: a halted or LULD-paused bar takes no fill, and a
    /// short entry also needs CanShort and no active SSR. With a participation cost a bar without volume takes no fill
    /// either (EVT-1). A fill bar without a finite state is an error, as in [PY].
    fn event_block(&self, j: usize, i: Option<usize>, side: f64, is_entry: bool) -> Result<Option<&'static str>, String> {
        let ids = &self.spec.event_realism;
        if ids.is_empty() { return Ok(None); }
        let i = self.carried(j, i);
        let on = |slot: usize, name: &str| -> Result<bool, String> {
            let Some(id) = ids[slot] else { return Ok(false) };
            let v = i.map_or(f64::NAN, |i| self.cols[j][&id].at(i));
            if !v.is_finite() {
                return Err(format!("event_realism requires finite {name} at bar {} for symbol {}", self.row.get(),
                    self.symbols[j].name));
            }
            Ok(v != 0.0)
        };
        if on(0, "HaltState")? { return Ok(Some("halt_state_active")); }
        if on(1, "LuldState")? { return Ok(Some("luld_state_active")); }
        if is_entry && side < 0.0 {
            if !on(2, "CanShort")? { return Ok(Some("cannot_short")); }
            if on(3, "SsrActive")? { return Ok(Some("ssr_active")); }
        }
        if self.spec.event_costs[1] > 0.0 && !i.is_some_and(|i| self.symbols[j].execution().v(i) > 0.0) {
            return Ok(Some("zero_volume"));
        }
        Ok(None)
    }
    /// [PY] driver_event_realism.event_realism_extra_cost_bps in one multiplication, adverse to the fill: the spread
    /// share, the participation cost of a sized fill and a short entry's BorrowFee. A row without event state (a forced
    /// close after the data) has none.
    fn event_cost(&self, j: usize, bar: Option<usize>, px: f64, shares: f64, direction: f64, short_entry: bool) -> f64 {
        let ids = &self.spec.event_realism;
        let Some(i) = bar.filter(|_| !ids.is_empty()) else { return px };
        let input = |slot: usize| ids[slot].zip(self.carried(j, bar)).map_or(0.0, |(id, i)| self.cols[j][&id].at(i).max(0.0));
        let [spread, participation] = self.spec.event_costs;
        let mut bps = input(4) * spread;
        if participation > 0.0 && shares != 0.0 {
            let volume = self.fill_volume_at(j, i);
            if volume > 0.0 { bps += participation * shares.abs() / volume; }
        }
        if short_entry { bps += input(5); }
        px * (1.0 + direction * (bps / 1e4))
    }
    /// [PY] _close_position: a forced close on a row without event state (EVT-2, a wholly missing row) is not halted.
    fn event_exit_blocked(&self, j: usize, i: Option<usize>, forced: bool) -> Result<bool, String> {
        let ids = &self.spec.event_realism;
        if ids.is_empty() { return Ok(false); }
        let i = self.carried(j, i);
        if forced && !ids[..2].iter().flatten().all(|id| i.is_some_and(|i| self.cols[j][id].at(i).is_finite())) {
            return Ok(false);
        }
        // EVT-1: forced closes skip the volume gate, so zero volume does not hold them
        Ok(self.event_block(j, i, 1.0, false)?.is_some_and(|reason| !(forced && reason == "zero_volume")))
    }
    fn volume_ok(&self, si: usize, j: usize, i: usize) -> bool {
        let mode = self.spec.strategies[si].volume_mode;
        if mode == 0 { return true; }
        // H-70 ([PY] orders_bar_active): the synthetic Orders bar's copied volume never vetoes an order
        if self.orders_at(self.row.get()).is_some() { return true; }
        let b = self.symbols[j].execution();
        let v = b.v(i);
        if v.is_finite() && v > 0.0 { return true; }
        mode == 2 && v == 0.0 && [b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|v| v.is_finite())
            && !(b.o(i) == b.h(i) && b.h(i) == b.l(i) && b.l(i) == b.c(i))
    }
    /// [PY] slippage_model='sqrt_impact': coef * sqrt(|shares| / volume) * 1e4 bps, adverse to the fill; none without a
    /// size, on the symbol's first bar or on a bar that did not trade (`fill_volumes`, D8).
    fn sqrt_impact(&self, j: usize, bar: Option<usize>, px: f64, shares: f64, direction: f64) -> f64 {
        let coef = self.spec.sqrt_impact_coef;
        if !(coef > 0.0) || shares == 0.0 || !px.is_finite() { return px; }
        let volume = bar.map_or(0.0, |i| self.fill_volume_at(j, i));
        if !(volume.is_finite() && volume > 0.0) { return px; }
        let bps = coef * (shares.abs() / volume).sqrt() * 1e4;
        if bps > 0.0 { px * (1.0 + direction * (bps / 1e4)) } else { px }
    }
    /// 543 row 50b ([PY] impact_model, impact_models.impact_bps after the slippage model): coef * participation * 1e4
    /// (linear) or coef * sqrt(participation) * 1e4 (sqrt) bps, adverse to the fill; none without a size or a traded
    /// `fill_volumes` volume, or when the bps is not finite.
    fn impact(&self, j: usize, bar: Option<usize>, px: f64, shares: f64, direction: f64) -> f64 {
        let (model, coef) = (self.spec.impact_model, self.spec.impact_coef);
        let sh = shares.abs();
        if model == 0 || !(coef.is_finite() && coef > 0.0) || !(sh.is_finite() && sh > 0.0) || !px.is_finite() {
            return px;
        }
        let volume = bar.map_or(0.0, |i| self.fill_volume_at(j, i));
        if !(volume.is_finite() && volume > 0.0) { return px; }
        let part = sh / volume;
        let bps = if model == 1 { coef * part * 1e4 } else { coef * part.sqrt() * 1e4 };
        if bps.is_finite() && bps > 0.0 { px * (1.0 + direction * (bps / 1e4)) } else { px }
    }

    /// [PY] _refuse_nonpositive_fill: a size-priced cost, or any price of a strategy with a route slippage formula
    /// (OpenSlip, ...), took a positive price to zero or below (warning, two entries: the raw price, then the fill
    /// price).
    fn nonpositive(&self, si: usize, j: usize, t: usize, raw: f64, px: f64) -> bool {
        if !self.refuses_price(si, raw, px) { return false; }
        let mut warnings = self.warnings.borrow_mut();
        warnings.push((si, j, t, raw, 15));
        warnings.push((si, j, t, px, 16));
        true
    }

    /// Whether `nonpositive` refuses this price (no warning).
    fn refuses_price(&self, si: usize, raw: f64, px: f64) -> bool {
        raw > 0.0 && px <= 0.0 && (self.spec.size_priced()
            || ROUTE_SLIP_FIELDS.iter().any(|name| field(&self.spec.strategies[si], name).is_some()))
    }

    fn pv(&self, j: usize) -> f64 { self.spec.money(j, self.rate_row.get()) }
    fn rate(&self, j: usize) -> f64 { self.spec.rate(j, self.rate_row.get()) }
    /// `pv` for every limit, also at the close: the last rate known before the row, for holdings, orders and equity alike.
    fn pv_seen(&self, j: usize) -> f64 { self.spec.money(j, self.row.get()) }
    /// `pv` of a purchase against its budget: the buying power is a limit, cash is payment.
    fn pv_clip(&self, j: usize) -> f64 { if self.bp_lev.is_some() && !self.spot_cash { self.pv_seen(j) } else { self.pv(j) } }
    /// `pv` at the rate the position was bought at.
    fn pv_in(&self, j: usize, p: &Pos) -> f64 { self.spec.point(j) * p.rate }
    /// The position's entry price that, at the current rate, is worth what was paid.
    fn paid(&self, j: usize, p: &Pos) -> f64 { self.paid_at(j, p.fill_price, if self.future(j) { self.rate(j) } else { p.rate }) }
    fn future(&self, j: usize) -> bool { self.spec.foreign_futures.get(j) == Some(&true) }
    /// The price that values the position beside its cash. A future's principal never changed money: it stays at its first
    /// rate and only the gain takes the current one.
    fn worth(&self, j: usize, p: &Pos, mark: f64) -> f64 {
        if self.future(j) { mark - p.fill_price + p.fill_price * (p.rate / self.rate(j)) } else { mark }
    }
    fn paid_at(&self, j: usize, price: f64, rate: f64) -> f64 {
        if self.spec.rates.is_empty() { price } else { price * (rate / self.rate(j)) }
    }
    /// The position's rate after `add` more at `price` and the current rate: what was paid stays what was paid.
    fn blend(&self, j: usize, p: &Pos, add: f64, price: f64) -> f64 {
        if self.spec.rates.is_empty() { return p.rate; }
        let (held, more) = (p.shares * p.fill_price, add * price);
        (held * p.rate + more * self.rate(j)) / (held + more)
    }
    pub(super) fn paid_now(&self, si: usize, j: usize, cash: f64) {
        if self.spec.rates.is_empty() || self.rate_row.get() == self.row.get() || self.spec.strategies[si].tracker { return; }
        let moved = cash * (1.0 - self.spec.rate(j, self.row.get()) / self.rate(j));
        let mut shift = self.close_shift.borrow_mut();
        shift[si] += moved;
        *shift.last_mut().unwrap() += moved;
    }
    /// The rates of `row` until the returned scope ends.
    fn rates_of(&self, row: usize) -> RateScope<'_> { RateScope(&self.rate_row, self.rate_row.replace(row)) }
    /// What a formula may see: the rates of the row before, also in this row's close phase.
    fn rates_seen(&self) -> RateScope<'_> { self.rates_of(self.row.get()) }
    /// The point value inside an equity or open-PnL sum term (1 when the factor scales the sum, [PY] equity_at_px).
    fn pv_term(&self, j: usize) -> f64 { if self.pv_factor.is_some() { 1.0 } else { self.pv(j) } }

    /// A malformed observation takes the last executable close in the valuation row's units.
    fn valuation_close(&self, j: usize, row: usize) -> Option<f64> {
        let i = row.checked_sub(self.first_row[j])?;
        let symbol = &self.symbols[j];
        let closes = &symbol.execution().c;
        let close = closes.get(i)?;
        if !symbol.malformed_at(i) { return close.is_finite().then_some(close); }
        let prior = closes.rposition_before(i, |price| price.is_finite() && price > 0.0)?;
        let factor = if self.split_cum.is_empty() { 1.0 } else {
            self.split_at(j, row) / self.split_at(j, self.first_row[j] + prior)
        };
        Some(closes.at(prior) / factor)
    }

    /// [PY] kernel _scope_mark / _valuation_rows: the valuation close at a grid row, and on a wholly missing row from
    /// the symbol's carry row on (a gap, an unknown ending, every row with the lifecycle) the last valid close, in that
    /// row's units.
    fn carried_close(&self, j: usize, row: usize) -> Option<f64> {
        if let Some(close) = self.valuation_close(j, row) { return Some(close); }
        let i = row.checked_sub(self.first_row[j])?;
        if row < self.spec.carry_from.get(j).copied().unwrap_or(usize::MAX) { return None; }
        let symbol = &self.symbols[j];
        let closes = &symbol.execution().c;
        if i < closes.len() && !symbol.base.missing_ohlc(i) { return None; }
        let prior = closes.rposition_before(i.min(closes.len()), |price| price.is_finite() && price > 0.0)?;
        let factor = if self.split_cum.is_empty() { 1.0 } else {
            self.split_at(j, row) / self.split_at(j, self.first_row[j] + prior)
        };
        Some(closes.at(prior) / factor)
    }

    /// `unavailable`: at the entry decision an n/a (NaN) FuturesMargin is returned for the caller to drop the setup
    /// ([PY] kernel.py _futures_margin unavailable=True, F5); an infinite value is always an error.
    /// `held`: the cell's position before this fill, as Shares (a pyramid add's pre-add holding; 0 for an entry).
    /// `side`: the side the fill opens (the strategy's own side; a target lot's, E2).
    #[allow(clippy::too_many_arguments)]
    fn margin(&self, si: usize, j: usize, bar: usize, pos: &[Option<Pos>], unavailable: bool, held: f64, side: f64)
        -> Result<f64, String> {
        if !self.margin_on { return Ok(0.0); }
        let value = match self.margin_nodes[si] {
            Some(id) => self.eval(si, j, id, Some(bar), &PosCtx { side, shares: held,
                ..PosCtx::default() }, pos)?,
            None => self.spec.symbol_margin.get(j).copied().unwrap_or(0.0),
        };
        if !value.is_finite() {
            if unavailable && value.is_nan() { return Ok(value); }
            return Err(format!("{}: FuturesMargin must evaluate to a finite dollar amount", self.spec.strategies[si].name));
        }
        Ok(value * self.rate(j))
    }

    fn collateral_free_cash(&self, pos: &[Option<Pos>], cash: f64, release: Option<&[bool]>) -> f64 {
        let native = self.spec.native_futures_cash;
        if !native { return cash; }
        let compounded = self.native_compounded();
        let mut available = if compounded { cash } else { self.spec.initial_capital };
        for (k, p) in pos.iter().enumerate().filter_map(|(k,p)| p.as_ref().map(|p| (k,p))) {
            let si = k / self.n_sym;
            if self.spec.strategies[si].tracker { continue; }
            // [PY] _native_futures_free_cash: a target slot by its own side
            let side = p.side_of(&self.spec.strategies[si]);
            let released = release.is_some_and(|r| r[k]);
            available = collateral_add(available, compounded, side, p.shares, p.fill_price, self.pv_in(k%self.n_sym, p),
                                       p.shares.abs()*p.margin_unit, released);
        }
        available
    }

    /// The native futures view compounds (starts from the cash, not the initial capital).
    fn native_compounded(&self) -> bool { self.spec.strategies.iter().any(|s| !s.tracker && s.native_compounded) }

    /// StdDev(S.NetPct, n) ([PY] driver.py _eval_netpct_stddev): numpy's population std of the scope's S.NetPct over
    /// the last n completed rows (oldest first); NaN until n rows have completed since the start.
    fn netpct_stddev(&self, si: usize, bars: usize, ctx: &PosCtx) -> Result<f64, String> {
        let row = self.row.get();
        let start = self.spec.start_row;
        let Some(first) = row.checked_sub(bars).filter(|&first| first >= start) else { return Ok(f64::NAN) };
        let own = [ctx.stat_scope.unwrap_or(si)];
        let values = self.statistics.borrow().netpct_rows(first, row, start, stat_scope(ctx, &own))?;
        // numpy/_core/_methods.py _var: the mean, the squared deviations, their sum over the count
        let mean = numpy_sum(&values) / bars as f64;
        let squares: Vec<f64> = values.iter().map(|v| { let d = v - mean; d * d }).collect();
        Ok((numpy_sum(&squares) / bars as f64).sqrt())
    }

    /// An equity statistic `bars` periods back (spec.py: a lone statistic node; [PY] driver.py _eval_stat_offset): as
    /// settled after the row `bars` before the row being traded. Only completed rows: never the row being traded.
    fn lagged_statistic(&self, si: usize, stat: crate::stats::Stat, bars: usize, ctx: &PosCtx) -> Result<f64, String> {
        let row = self.row.get() as i64 - bars as i64;
        let own = [ctx.stat_scope.unwrap_or(si)];
        self.statistics.borrow().lagged(row, self.spec.start_row, stat_scope(ctx, &own), stat)
    }

    fn statistic_values(&self, members: &[usize], combined: bool, group: Option<usize>, j: usize,
                        bar: Option<usize>, exit: bool, pos: &[Option<Pos>]) -> [f64; crate::stats::COUNT] {
        let row = bar.map_or(self.row.get(), |b| self.first_row[j] + b);
        let _rates = self.rates_seen();
        let mut marks = Vec::new();
        for &si in members {
            for jj in 0..self.n_sym {
                let value = pos[si * self.n_sym + jj].as_ref().map_or(0.0, |p| {
                    // [PY] driver.py _realtest_runtime_values: the formula row's supplied close (a malformed bar's
                    // too, not the carried valuation close), else the position's fill price
                    // (a dry-run open's synthetic bar carries the close before it: `carried`)
                    let close = row.checked_sub(self.first_row[jj]).and_then(|i| self.carried(jj, Some(i)))
                        .and_then(|i| self.symbols[jj].base.c.get(i));
                    let mark = close.filter(|c| c.is_finite()).unwrap_or(p.fill_price);
                    p.shares.abs() * mark * self.pv(jj)
                });
                marks.push(value);
            }
        }
        let allocation = self.allocation.borrow();
        let basis = if combined { *allocation.last().unwrap() } else { members.iter().map(|&i| allocation[i]).sum() };
        let exposure = if basis != 0.0 { numpy_sum(&marks) / basis } else { f64::NAN };
        let mut values = self.statistics.borrow().values(members, combined, group, self.period_numbers[row], exposure, exit, self.intraday);
        if !self.economics_history_on { return values; }
        let margin_history = self.margin_history.borrow();
        let history_sum = |history: &Vec<Vec<f64>>, at: Option<usize>| -> f64 {
            at.and_then(|at| history.get(at)).map_or(0.0, |values| members.iter().map(|&si| values[si]).sum())
        };
        use crate::stats::Stat;
        values[Stat::FuturesMargin as usize] = if exit {
            members.iter().map(|&si| (0..self.n_sym).filter_map(|j| pos[si*self.n_sym+j].as_ref())
                .map(|p| p.shares.abs()*p.margin_unit).sum::<f64>()).sum()
        } else { history_sum(&margin_history, Some(row)) };
        values[Stat::PrevFuturesMargin as usize] = history_sum(&margin_history, row.checked_sub(1));
        values
    }

    fn position_dates(&self, j: usize, bar: Option<usize>, ctx: &mut PosCtx, p: Option<&Pos>) {
        let row = bar.map_or(self.row.get(), |b| self.first_row[j] + b);
        ctx.bar_date = statistics_date(self.spec, &self.grid_ms, row);
        ctx.entry_date = p.map_or(f64::NAN, |p| statistics_date(self.spec, &self.grid_ms, p.entry_row));
        if let Some(p) = p { ctx.exit_num = p.exit_num; ctx.fill_qty = p.entry_qty; }
    }

    /// `Extern(@name, ...)`: that scope's context on this symbol (`combined`: account statistics).
    fn extern_ctx(&self, si: usize, j: usize, id: usize, bar: Option<usize>, ctx: &PosCtx, pos: &[Option<Pos>],
                  name: &str) -> Result<Option<PosCtx>, String> {
        let outer_exit = ctx.is_exit != 0.0;
        // 8b C ([PY] _eval_scope_extern): a scope's Shares on this symbol in the formula bar's units
        let r = self.split_r(j, bar.map(|b| self.first_row[j] + b));
        if name == "combined" {
            let members: Vec<usize> = self.spec.strategies.iter().enumerate()
                .filter_map(|(i, s)| (!s.tracker || self.spec.strategies[si].tracker).then_some(i)).collect();
            let statistics = self.statistic_values(&members, true, None, j, bar, ctx.is_exit != 0.0, pos);
            // R9 ([PY] driver.py _eval_scope_extern): Combined(Shares) is the members' shares on this symbol, summed in
            // strategy order; spec.py lets Combined read no other position value.
            let held: Vec<f64> = members.iter()
                .map(|&m| pos[m * self.n_sym + j].as_ref().map_or(0.0, |p| p.shares.abs())).collect();
            let shares = if held.len() == 1 { held[0] } else { numpy_sum(&held) } / r;
            return Ok(Some(PosCtx { statistics, shares, position_shares: shares, stat_scope: Some(usize::MAX), stat_group: None, ..*ctx }));
        }
        if !self.names.contains_key(name) {
            if let Some((g, group)) = self.spec.stats_groups.iter().enumerate().find(|(_, g)| g.name.eq_ignore_ascii_case(name)) {
                // driver.py _eval_scope_extern: the group's shares on this symbol, summed over the members that hold
                // it in member order, and its statistics: a group of more than one strategy has its own equity
                // statistics, its other statistics are the members' summed; one strategy's group reads that
                // strategy's. spec.py lets a group scope read nothing else.
                let held: Vec<f64> = group.members.iter()
                    .map(|&m| pos[m * self.n_sym + j].as_ref().map_or(0.0, |p| p.shares.abs())).collect();
                let shares = if held.len() == 1 { held[0] } else { numpy_sum(&held) } / r;
                let multi = group.members.len() > 1;
                let mut out = PosCtx { shares, position_shares: shares, stat_scope: group.members.first().copied(),
                                       stat_group: multi.then_some(g), ..*ctx };
                if self.reads_statistics[id] {
                    out.statistics = self.statistic_values(&group.members, false, multi.then_some(g), j, bar, outer_exit, pos);
                }
                return Ok(Some(out));
            }
        }
        let &o = self.names.get(name).ok_or_else(|| format!("Extern(@{name}): unknown strategy"))?;
        let mut ctx = pos[o * self.n_sym + j].as_ref().map_or(PosCtx::default(), |p| PosCtx {
            bars_held: p.bars_held,
            fill_price: p.fill_price,
            shares: p.shares.abs() / r,
            fill_value: (p.shares * p.fill_price * self.pv_in(j, p)).abs(),
            is_exit: 0.0,
            side: p.side_of(&self.spec.strategies[o]),
            ..PosCtx::default()
        });
        ctx.stat_scope = Some(o);
        if self.reads_statistics[id] {
            ctx.statistics = self.statistic_values(&[o], false, None, j, bar, outer_exit, pos);
        }
        if self.reads_dates[id] { self.position_dates(j, bar, &mut ctx, pos[o * self.n_sym + j].as_ref()); }
        if self.reads_cash[id] { ctx.portfolio_cash = self.cash_value(o); }
        if self.reads_position_shares[id] {
            ctx.position_shares = pos[o * self.n_sym + j].as_ref().map_or(0.0, |p| p.shares.abs()) / r;
        }
        Ok(Some(ctx))
    }

    /// 8b C ([PY] driver _split_factor): a live price times this is in the units of grid row `fb` (a share count
    /// divides by it); 1 without a split between `fb` and the live state's row.
    fn split_r(&self, j: usize, fb: Option<usize>) -> f64 {
        if self.split_cum.is_empty() { return 1.0; }
        let u = self.units_row.get();
        match fb {
            Some(fb) if u != usize::MAX && fb < u => self.split_at(j, u) / self.split_at(j, fb),
            _ => 1.0,
        }
    }

    /// An exit formula (ExitRule, ExitStop/ExitLimit, ExitQty): its position values in its formula bar's units.
    fn eval_position(&self, si: usize, j: usize, id: usize, bar: Option<usize>, ctx: &PosCtx, pos: &[Option<Pos>]) -> Result<f64, String> {
        self.position_units.set(true);
        let out = self.eval(si, j, id, bar, ctx, pos);
        self.position_units.set(false);
        out
    }

    fn eval(&self, si: usize, j: usize, id: usize, bar: Option<usize>, ctx: &PosCtx, pos: &[Option<Pos>]) -> Result<f64, String> {
        let bar = self.carried(j, bar);
        let mut ctx = *ctx;
        if ctx.entry_bar.is_none() {
            ctx.entry_bar = pos[si * self.n_sym + j].as_ref().map(|p| p.src);  // W18 AtEntry
        }
        // W18 BarsSinceEntry / BarsSinceExit: the fill rows on the symbol's local base rows (as `bar`)
        let last_fill = self.last_fill.borrow();
        if !last_fill.is_empty() {
            let fills = last_fill[si * self.n_sym + j];
            ctx.last_fill = fills.map(|kind| kind.map(|row| usize::try_from(row).ok().and_then(|row| row.checked_sub(self.first_row[j]))));
        }
        drop(last_fill);
        if self.reads_cash[id] { ctx.portfolio_cash = self.cash_value(si); }
        if self.reads_position_shares[id] {
            ctx.position_shares = pos[si * self.n_sym + j].as_ref().map_or(0.0, |p| p.shares.abs());
        }
        if self.reads_equity[id] {
            ctx.portfolio_equity = if self.fee_running.get() {
                self.fee_equity.get().unwrap_or_else(|| self.account_cash.get())
            } else { self.allocation.borrow()[si] };
        }
        if self.reads_symbol_count[id] {
            for (o, st) in self.spec.strategies.iter().enumerate() {
                // a target slot counts on its own side ([PY] _effective_side)
                if let Some(p) = pos[o * self.n_sym + j].as_ref().filter(|_| !st.tracker) {
                    if p.side_of(st) > 0.0 { ctx.symbol_longs += 1.0; } else { ctx.symbol_shorts += 1.0; }
                }
            }
        }
        if self.reads_statistics[id] {
            ctx.statistics = self.statistic_values(&[si], false, None, j, bar, ctx.is_exit != 0.0, pos);
        }
        if self.reads_dates[id] { self.position_dates(j, bar, &mut ctx, pos[si * self.n_sym + j].as_ref()); }
        if self.reads_marks[id] {
            ctx.since_entry = crate::rt::SinceEntry(pos[si * self.n_sym + j].as_ref()
                .map_or([f64::NAN; 4], |p| if self.marks_live.get() { p.marks } else { p.marks_prev }));
        }
        if self.spec.track_excursions && self.reads_excursions[id] {
            // [PY] the open-phase and intrabar formulas read the prior close's excursions, the close phase the live
            // ones (kernel prev_wm and _exit_scalars; the live ones equal them until the bar's update)
            if let Some(p) = pos[si * self.n_sym + j].as_ref() {
                ctx.excursions = if self.marks_live.get() { p.excursions } else { p.excursions_prev };
            }
        }
        if self.reads_prev_exit[id] {
            ctx.prev_exit = pos[si * self.n_sym + j].as_ref().map_or([f64::NAN; 2], |p| {
                let mut values = p.prev_exit;
                if let (false, Some(b)) = (self.split_cum.is_empty(), bar) {
                    // 8b C ([PY] driver.py): kept in the units of the row that set it, read in the formula bar's
                    let row = self.first_row[j] + b;
                    for family in 0..2 {
                        let set = p.prev_exit_row[family];
                        if set != row as i64 {
                            // -1: a seed's level from before this run's first row, so before all its splits
                            let units = if set < 0 { 1.0 } else { self.split_at(j, set as usize) };
                            values[family] *= units / self.split_at(j, row);
                        }
                    }
                }
                values
            });
        }
        if self.reads_poscount[id] {
            ctx.portfolio_poscount = match (self.group_poscount.get(), self.agg_view.borrow().as_deref()) {
                (Some(count), _) => count,
                (None, Some(view)) if view.snapshot => view.positions.iter().filter(|p| p.strategy == si).count() as f64,
                _ => (0..self.n_sym).filter(|&j| pos[si * self.n_sym + j].is_some()).count() as f64,
            };
        }
        if self.position_units.get() && !self.split_cum.is_empty() {
            // 8b C ([PY] _eval_runtime_expr): FillPrice and the watermarks times R, the shares and FillQty over R
            let r = self.split_r(j, bar.map(|b| self.first_row[j] + b));
            if r != 1.0 {
                ctx.fill_price *= r;
                ctx.position_shares /= r;
                ctx.fill_qty /= r;
                for m in ctx.since_entry.0.iter_mut() { *m *= r; }
            }
        }
        if self.reads_own_equity[id] { ctx.own_equity = self.own_equity(si, j, bar, pos)?; }
        if self.reads_account_equity[id] { ctx.account_equity = self.account_equity(si, j, bar, pos)?; }
        if self.reads_strategy_m2m[id] { ctx.strategy_m2m = self.own_m2m(si, j, bar, pos)?.0; }
        if self.reads_invested[id] {
            let [long, short] = self.invested.borrow()[si];
            ctx.invested = [long, short, long + short];
        }
        if self.reads_unrealized[id] {
            let mark = bar.and_then(|b| self.valuation_close(j, self.first_row[j] + b)).unwrap_or(f64::NAN);
            // with currencies: worth now less what was paid, both in account money
            let _rates = self.rates_seen();
            let held = pos[si * self.n_sym + j].as_ref();
            let (shares, fill) = (ctx.position_shares, self.paid_at(j, ctx.fill_price, held.map_or(1.0, |p| if self.future(j) { self.rate(j) } else { p.rate })));
            ctx.unrealized = if shares == 0.0 || !fill.is_finite() || !mark.is_finite() { [0.0; 2] } else {
                [ctx.side * shares * (mark - fill) * self.pv(j), if fill == 0.0 { 0.0 } else { ctx.side * (mark / fill - 1.0) }]
            };
        }
        let env = EvalEnv { cx: self, si, j, id, bar, row: bar.map(|b| self.first_row[j] + b), ctx, pos };
        rt::eval_with(self.program, &self.cols[j], id, bar, &ctx, &env)
            .map_err(|e| format!("{}: node {id}, formula bar {bar:?}: {e}", self.spec.strategies[si].name))
    }

    /// `PositionSum(item)` / `OrderSum(item)` over the view the caller set (`agg_view`): each item in its own
    /// symbol's context at the formula row, in strategy then symbol order.
    fn aggregate(&self, env: &EvalEnv, agg: usize) -> Result<f64, String> {
        let node = &self.program.nodes[agg];
        let Op::Aggregate { orders, combined, symbol } = node.op else { unreachable!() };
        let item = node.args[0];
        let view = self.agg_view.borrow().clone();
        let view = view.as_deref().ok_or("PositionSum/OrderSum are not available in this formula yet")?;
        let row = env.row;
        // Without a symbol filter or This(), the caller's symbol cannot affect the result. The row
        // still matters for market data read on the aggregate items' symbols.
        let key = (!orders && !symbol && !self.reads_this[item])
            .then_some(PositionSumKey { node: agg, strategy: env.si, row });
        if let Some((saved, total)) = view.position_sum.get() {
            if Some(saved) == key { return Ok(total); }
        }
        let real_only = !self.spec.strategies[env.si].tracker;
        // 543 row 6 R2.7 ([PY] driver.py _accumulate_order eq_ref_): in the live allocation an order's FillFraction
        // is its dollars over the READER's S.Alloc (realtest_guide.txt 15301): a strategy sized from its own equity
        // divides by its own, as does a tracker beside combined equity ([PY] _ss_eq: combined only for a real
        // strategy); the items hold the account's (a combined real reader's), and a decision-close snapshot keeps its
        // own equity ([PY] book_snapshots)
        let reader = &self.spec.strategies[env.si];
        let reader_eq = (orders && !view.snapshot && !(reader.combined_sizing && !reader.tracker))
            .then(|| self.allocation.borrow()[env.si]);
        let item_env = ItemEnv { outer: env };
        let mut total = 0.0;
        for it in if orders { &view.orders } else { &view.positions } {
            if if combined { real_only && self.spec.strategies[it.strategy].tracker } else { it.strategy != env.si } { continue; }
            if symbol && it.symbol != env.j { continue; }
            let jj = it.symbol;
            let item_bar = row.and_then(|r| r.checked_sub(self.first_row[jj])).filter(|&b| b < self.symbols[jj].base.len());
            let mut ctx = it.ctx();
            if let Some(eq) = reader_eq {
                // (an unpriced order, NaN, and a zero or non-finite S.Alloc read 0, as the account's)
                ctx.fill_fraction = if it.notional.is_nan() || !eq.is_finite() || eq == 0.0 { 0.0 } else { it.notional / eq };
            }
            total += rt::eval_with(self.program, &self.cols[jj], item, item_bar, &ctx, &item_env)?;
        }
        if let Some(key) = key { view.position_sum.set(Some((key, total))); }
        Ok(total)
    }

    /// Evaluate `f` with aggregates reading the book at the close of grid row `row`.
    fn with_snapshot<R>(&self, row: usize, f: impl FnOnce() -> Result<R, String>) -> Result<R, String> {
        if !self.snapshot_on { return f(); }
        let view = self.snapshots.borrow().iter().rev().find(|(r, _)| *r == row).map(|(_, v)| v.clone())
            .ok_or_else(|| format!("the book at the close of row {row} is older than the {} closes kept", self.snapshot_rows))?;
        let saved = self.agg_view.replace(Some(view));
        let saved_row = self.book_read_row.replace(Some(row));
        let out = f();
        *self.agg_view.borrow_mut() = saved;
        self.book_read_row.set(saved_row);
        out
    }

    /// The close whose book an entry decision of strategy `si` with formula row `row` reads at this bar: its clock's
    /// latest completed close, also for a decision carried over the symbol's missing bars ([PY] _book_read_row).
    fn entry_book_row(&self, si: usize, j: usize, row: usize) -> Result<usize, String> {
        let t = self.row.get();
        if let Some(closes) = &self.book_closes[si] {
            return Ok(row.max(closes[t].max(0) as usize));
        }
        if let Some(plan) = self.session(si, j) {
            if plan.decision[row + 1..t].iter().any(|&due| due) {
                return Err("a decision carried over missing bars on a named clock that reads the book".into());
            }
            return Ok(row);
        }
        Ok(row.max(t.saturating_sub(1)))
    }

    /// A MaxNewPos formula or a formula StatsGroup cap: Cash reads the account cash at the previous close.
    fn eval_close_cash(&self, si: usize, j: usize, id: usize, bar: Option<usize>, pos: &[Option<Pos>]) -> Result<f64, String> {
        self.on_close_cash.set(true);
        let out = self.eval(si, j, id, bar, &PosCtx::default(), pos);
        self.on_close_cash.set(false);
        out
    }

    /// Mutate the allocation call's live aggregate view.
    fn live_view<R>(&self, f: impl FnOnce(&mut AggView) -> R) -> R {
        let mut slot = self.agg_view.borrow_mut();
        f(Rc::get_mut(slot.as_mut().expect("live aggregate view")).expect("unshared live aggregate view"))
    }

    fn cash_delta(&self, si: usize, delta: f64, account_cash: f64) {
        self.account_cash.set(account_cash);
        if !self.spec.shared_cash { self.strategy_cash.borrow_mut()[si] += delta; }
    }

    /// NetExp and its parts as the entry formulas read them: the bar's opening book over the decision-cap
    /// equity ([PY] net_exp_open = (long + short) / eq_mtm, long_exp_open, short_exp_open, gross_exp_open).
    /// C26 (W4.5): NetExp and its parts as a resting ExitStop/ExitLimit reads them ([PY] kernel _ib_set A_CTX_* =
    /// A_IB_*): the book at the end of the open phase at the open marks.
    fn level_exposure(&self, ctx: &mut PosCtx) { Self::book_exposure(self.level_book.get(), ctx); }

    /// NetExp and its parts of a book (long, short magnitude, equity).
    fn book_exposure(book: [f64; 3], ctx: &mut PosCtx) {
        let [long, short, equity] = book;
        ctx.portfolio_netexp = (long - short) / equity;
        ctx.portfolio_longexp = long / equity;
        ctx.portfolio_shortexp = -short / equity;
        ctx.portfolio_grossexp = (long + short) / equity;
    }

    fn open_exposure(&self, ctx: &mut PosCtx) {
        let [long, short, equity] = self.open_book.get();
        ctx.portfolio_netexp = (long - short) / equity;
        ctx.portfolio_longexp = long / equity;
        ctx.portfolio_shortexp = -short / equity;
        ctx.portfolio_grossexp = (long + short) / equity;
    }

    /// The long buying power before the committed longs ([PY] P1-B1 equity x leverage; E1b _active_entry_budget: the
    /// sizing capital of the open equity x the applied leverage), when a budget clips long entries.
    /// A buying-power budget left, clipped to the cash on a spot account (spot_cash).
    fn spot_clip(&self, budget: f64, cash: f64) -> f64 { if self.spot_cash { budget.min(cash.max(0.0)) } else { budget } }

    fn buying_power(&self) -> Option<f64> {
        let equity = self.open_equity.get();
        self.bp_lev.map(|lev| if self.cap_on { effective_capital(self.spec, equity) * lev } else { equity * lev })
    }

    /// [PY] calc_shares "fraction": the cash a QtyType fraction sizes from, the account's (`account`, the caller's
    /// running cash) or, with separate cash, the strategy's own (driver.py _compute_entry_shares cash_base).
    fn sizing_cash(&self, si: usize, account: f64) -> f64 {
        if self.spec.shared_cash { account } else { self.strategy_cash.borrow()[si] }
    }

    fn cash_value(&self, si: usize) -> f64 {
        if self.on_close_cash.get() { return self.close_cash.get(); }
        let shift = self.close_shift.borrow();
        if self.spec.shared_cash { self.account_cash.get() - shift[shift.len() - 1] } else { self.strategy_cash.borrow()[si] - shift[si] }
    }

    fn account_event(&self, si: i64, j: i64, component: &'static str, cash: f64, pnl: f64, mark: f64, bucket: &'static str) {
        let side = (si >= 0).then(|| self.spec.strategies[si as usize].side);
        self.account_event_on(si, j, component, cash, pnl, mark, bucket, side);
    }

    /// `account_event` with the position side its P&L counts on ([PY] _effective_side: a target slot's own side), or
    /// None when the caller records the income itself (a target fill splits it by leg).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn account_event_on(&self, si: i64, j: i64, component: &'static str, cash: f64, pnl: f64, mark: f64,
                                   bucket: &'static str, side: Option<f64>) {
        // [PY] kernel _ledger: a position's P&L event is its strategy's income on its side, and its symbol's
        if let (Some(book), Some(side)) = (&self.pnl, side) {
            if pnl != 0.0 && si >= 0 && j >= 0 {
                self.add_income(&mut book.borrow_mut(), si as usize, j as usize, side, pnl);
            }
        }
        if self.spec.account_ledger_audit || (component == "external_flow" && self.pnl.is_some()) {
            self.account_events.borrow_mut().push((self.row.get(), si, j, component, cash, pnl, mark, bucket));
        }
    }

    pub(super) fn add_income(&self, book: &mut PnlBook, si: usize, j: usize, side: f64, pnl: f64) {
        book.income[si][(side < 0.0) as usize] += pnl;
        if !self.spec.strategies[si].tracker { book.symbol_income[j] += pnl; }
    }

    fn interest_event(&self, si: i64, j: i64, component: &'static str, amount: f64) {
        self.account_event(si, j, component, amount, amount, 0.0,
            if component == "short_proceeds_interest_credit" { "segregated_short_proceeds" } else { "free_cash" });
    }

    fn fixed(&self, si: usize, j: usize, id: Option<usize>, bar: Option<usize>, pos: &[Option<Pos>]) -> Result<Option<f64>, String> {
        let Some(id) = id else { return Ok(None) };
        let node = &self.program.nodes[id];
        if let Op::Const(value) = node.op { return Ok(Some(value)); }
        if !node.position && !node.portfolio {
            if let Some(col) = self.cols[j].get(&id) {
                return Ok(Some(self.carried(j, bar).map_or(f64::NAN, |b| col.at(b))));
            }
        }
        Ok(Some(self.eval(si, j, id, bar, &PosCtx::default(), pos)?))
    }

    /// The PriceRound step for rounding `px` (D1: the default tick depends on the price).
    fn step(&self, si: usize, j: usize, bar: Option<usize>, px: f64, pos: &[Option<Pos>]) -> Result<f64, String> {
        let st = &self.spec.strategies[si];
        if st.default_tick { return Ok(if px.abs() >= 1.0 { 0.01 } else { 0.0001 }); }
        if st.price_round_prior && st.ids.price_round.is_some() {
            let Some(prior) = bar.and_then(|b| self.prior_observed(j, b)) else { return Ok(f64::NAN) };
            return Ok(self.fixed(si, j, st.ids.price_round, Some(prior), pos)?.unwrap_or(0.0));
        }
        Ok(self.fixed(si, j, st.ids.price_round, bar, pos)?.unwrap_or(0.0))
    }

    /// C8 (W4.5): the symbol's last base bar before `bar` with a positive open, high, low and close.
    fn prior_observed(&self, j: usize, bar: usize) -> Option<usize> {
        let b = &self.symbols[j].base;
        (0..bar.min(b.c.len())).rev().find(|&i| [b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|v| v.is_finite() && *v > 0.0))
    }

    /// E3b [PY] _own_equity_value over compute_strategy_runtime_snapshot: the strategy's open positions at the formula
    /// bar's close (in that bar's units; a missing close adds nothing) on its realized P&L or its own cash, net of its
    /// commission and with its carry on a shared account, with the account's postings for its sole owner, from its own
    /// start.
    fn own_equity(&self, si: usize, j: usize, bar: Option<usize>, pos: &[Option<Pos>]) -> Result<f64, String> {
        let st = &self.spec.strategies[si];
        let (m2m, value) = self.own_m2m(si, j, bar, pos)?;
        let commission = self.own_commission.borrow()[si];
        let mut equity = if st.tracker {
            st.initial_capital + (self.own_realized.borrow()[si] + self.carry.borrow()[si] - commission) + m2m
        } else if self.spec.shared_cash {
            // [PY] the snapshot's realized P&L carries the owner's FeesList and CashList amounts
            let realized = if self.spec.owner_flows.is_empty() { self.own_realized.borrow()[si] }
                else { self.own_realized.borrow()[si] + self.owner_carry.borrow()[si] };
            let equity = st.initial_capital + realized + m2m - commission;
            // D1 (543): its carry as it stands ([PY] tracker_analytic_carry); the sole owner's is in the postings below
            if self.sole_owner == Some(si) { equity } else { equity + self.carry.borrow()[si] }
        } else {
            self.strategy_cash.borrow()[si] + value
        };
        if self.sole_owner == Some(si) {
            equity += self.account_postings.get();
            // [PY] the account's postings less the owner's own amounts (already in its snapshot)
            if !self.spec.owner_flows.is_empty() { equity -= self.owner_carry.borrow()[si]; }
        }
        Ok(equity - self.close_shift.borrow()[si] + st.native_offset)
    }

    /// [PY] compute_strategy_runtime_snapshot: the strategy's mark-to-market (S.M2M) and position value at the formula
    /// bar's close, in that bar's units; a position without a finite close there adds nothing.
    fn own_m2m(&self, si: usize, j: usize, bar: Option<usize>, pos: &[Option<Pos>]) -> Result<(f64, f64), String> {
        let st = &self.spec.strategies[si];
        let Some(b) = bar else {
            return Err(format!("{}: OwnEquity or S.M2M on a row without the symbol's bar is not supported yet",
                               st.name));
        };
        let row = self.first_row[j] + b;
        let (mut m2m, mut value) = (0.0, 0.0);
        let _rates = self.rates_seen();
        for jj in 0..self.n_sym {
            let Some(p) = pos[si * self.n_sym + jj].as_ref() else { continue };
            let r = self.split_r(jj, Some(row));
            let (shares, fill) = (p.shares / r, self.paid(jj, p) * r);
            if shares == 0.0 || !fill.is_finite() { continue; }
            if let Some(mark) = self.valuation_close(jj, row) {
                let pv = if self.pv_factor.is_some() { 1.0 } else { self.pv(jj) };
                m2m += st.side * shares * (mark - fill) * pv;
                value += st.side * shares * self.worth(jj, p, mark) * pv;
            }
        }
        let scale = self.pv_factor.unwrap_or(1.0);
        Ok((m2m * scale, value * scale))
    }

    /// [PY] has_trade_values: a strategy of the run has an EntryTradeValue or ExitTradeValue.
    fn trade_values_on(&self) -> bool { self.trade_value_ids.iter().any(|ids| ids.iter().any(Option::is_some)) }

    /// W4.5 [PY] driver._account_equity_value: the account cash as it stands plus every real position at the formula
    /// bar's close (in that bar's units; a position without a close there at its fill price).
    fn account_equity(&self, si: usize, j: usize, bar: Option<usize>, pos: &[Option<Pos>]) -> Result<f64, String> {
        let Some(b) = bar else {
            return Err(format!("{}: AccountEquity on a row without the symbol's bar is not supported yet",
                               self.spec.strategies[si].name));
        };
        let row = self.first_row[j] + b;
        // W4.5 sound (KNOWN_BUGS): a same-bar open entry decides at this bar's open, so the book is marked at the
        // previous row's closes, as a next-open entry's is; [PY] marks it at this bar's close (look-ahead)
        let row = if self.spec.strategies[si].same_bar_open && !self.position_units.get() { row.checked_sub(1) } else { Some(row) };
        let mut value = 0.0;
        let _rates = self.rates_seen();
        for (k, p) in pos.iter().enumerate() {
            let Some(p) = p.as_ref() else { continue };
            let (s2, jj) = (k / self.n_sym, k % self.n_sym);
            let st = &self.spec.strategies[s2];
            if st.tracker { continue; }
            let r = self.split_r(jj, row);
            let mark = row.and_then(|row| self.carried_close(jj, row)).unwrap_or(p.fill_price * r);
            let pv = if self.pv_factor.is_some() { 1.0 } else { self.pv(jj) };
            let v = p.side_of(st) * (p.shares / r) * self.worth(jj, p, mark);
            if v.is_finite() { value += v * pv; }
        }
        Ok(self.account_cash.get() - self.close_shift.borrow().last().unwrap() + value * self.pv_factor.unwrap_or(1.0))
    }

    /// [PY] _eval_exit_level: one resting level (family 0 stop, 1 limit) of slot `k` on formula bar `fbar`, rounded in
    /// that bar's units and returned in this bar's. With PrevExit reads on, a row that already set the level keeps it
    /// without evaluating again, and a failed level is recorded unless the strategy keeps the last finite one.
    #[allow(clippy::too_many_arguments)]
    fn resting_level(&self, k: usize, family: usize, id: Option<usize>, fbar: Option<usize>, i: usize, t: usize,
                     ctx: &PosCtx, pos: &mut Book) -> Result<Option<f64>, String> {
        let Some(id) = id else { return Ok(None) };
        let (si, j) = (k / self.n_sym, k % self.n_sym);
        if self.prev_exit_on[family] && fbar == Some(usize::MAX) {
            return Err(format!("{}: PrevExit on a clock row without the symbol's bar is not supported yet",
                               self.spec.strategies[si].name));
        }
        let fb_row = fbar.map(|b| self.first_row[j] + b);
        let r = self.split_r(j, fb_row);
        // the formula row also without the symbol's bar there ([PY] keys on the grid row)
        let key = if self.prev_exit_on[family] { fb_row.or(t.checked_sub(1)) } else { None };
        if let (Some(row), Some(p)) = (key, pos[k].as_ref()) {
            if p.prev_exit_row[family] == row as i64 {
                let value = p.prev_exit[family];
                return Ok((value.is_finite() && value != 0.0).then(|| value / r));
            }
        }
        let v = self.eval_position(si, j, id, fbar, ctx, pos)?;
        if !v.is_finite() && fbar.is_some() { self.level_warning(si, j, t, v, id, 5 + family as u8); }
        let level = if v.is_finite() {
            let v = order_step(self.spec.order_price_steps, v, self.spec.strategies[si].side, family == 0);
            Some(price_round(v, self.step(si, j, Some(i), v, pos)?)?)
        } else { None };
        if let Some(row) = key {
            if level.is_some() || !self.spec.strategies[si].prev_exit_keep[family] {
                if let Some(p) = pos.get_mut(k) {
                    p.prev_exit[family] = level.unwrap_or(f64::NAN);
                    p.prev_exit_row[family] = row as i64;
                }
            }
        }
        // RTS_LANGUAGE.md section 9: a price of exactly 0 is no price, as for an entry leg (PrevExit keeps the 0)
        Ok(level.filter(|&x| x != 0.0).map(|value| value / r))
    }

    fn exit_qty(&self, k: usize, kind: &str, bar: Option<usize>, ctx: &PosCtx, pos: &[Option<Pos>]) -> Result<f64, String> {
        let (si, j) = (k / self.n_sym, k % self.n_sym);
        let [market, stop, limit] = self.exit_qty_ids[si];
        let Some(id) = (match kind { "stop" => stop, "limit" => limit, _ => market }) else { return Ok(1.0); };
        let mut ctx = *ctx;
        ctx.is_exit = 1.0;
        let value = self.eval_position(si, j, id, bar, &ctx, pos)?;
        if !value.is_finite() {
            // [PY] exit_qty_eval: a non-finite ExitQty warns (per exit kind)
            let code = match kind { "stop" => 12, "limit" => 13, _ => 11 };
            self.warnings.borrow_mut().push((si, j, self.row.get(), value, code));
        }
        // W2-0b R5: a failed target ExitQty drops the target (the stop stays); a stop or rule exit closes all
        Ok(if value.is_finite() { value.clamp(0.0, 1.0) } else if kind == "limit" { 0.0 } else { 1.0 })
    }

    /// Execution price from a raw fill: slippage formula ([PY] D:5935), then PriceRound.
    fn exec_price(&self, si: usize, j: usize, bar: usize, raw: f64, is_exit: bool, route: usize, slot: usize,
                  pos: &[Option<Pos>]) -> Result<f64, String> {
        self.exec_price_at(si, j, Some(bar), Some(bar), raw, raw, is_exit, route, slot, pos)
    }

    /// As `exec_price` with the slippage formula read on `formula_bar` (PriceRound on the fill bar; None: a carried
    /// mark's row without a bar, where the formulas read missing data, as [PY] on that row). A route
    /// formula (OpenSlip, ...) reads FillPrice = `anchor` (an entry's order price, [PY] D:5941) and a
    /// non-finite value is no slippage; otherwise the Slippage formula, then the route's bps.
    #[allow(clippy::too_many_arguments)]
    fn exec_price_at(&self, si: usize, j: usize, formula_bar: Option<usize>, bar: Option<usize>, raw: f64, anchor: f64,
                     is_exit: bool, route: usize, slot: usize, pos: &[Option<Pos>]) -> Result<f64, String> {
        self.exec_price_sized(si, j, formula_bar, bar, raw, anchor, is_exit, route, slot, 0.0, pos)
    }

    /// As `exec_price_at` for a fill of `shares` (0: size unknown): [PY] _compute_fill_price's
    /// slippage_model='sqrt_impact' term, after the slippage and before PriceRound.
    #[allow(clippy::too_many_arguments)]
    fn exec_price_sized(&self, si: usize, j: usize, formula_bar: Option<usize>, bar: Option<usize>, raw: f64,
                        anchor: f64, is_exit: bool, route: usize, slot: usize, shares: f64, pos: &[Option<Pos>])
                        -> Result<f64, String> {
        let st = &self.spec.strategies[si];
        let mut px = raw;
        let mut formula_price = false;
        let route_formula = ROUTE_SLIP_FIELDS.get(slot).and_then(|name| field(st, name));
        if let Some(id) = route_formula {
            let ctx = PosCtx { fill_price: anchor, is_exit: is_exit as i32 as f64, side: st.side, ..PosCtx::default() };
            let slip = self.eval(si, j, id, formula_bar, &ctx, pos)?;
            let slip = if slip.is_finite() { slip } else { 0.0 };
            px = raw + st.side * slip * if is_exit { -1.0 } else { 1.0 };
            formula_price = true;
        } else if let Some(id) = field(st, "slippage") {
            // [PY] driver.py _compute_fill_price: the Slippage formula reads the fill bar; FillPrice is this fill's
            // raw price on entries and exits (M1b).
            // BarsHeld (C30): 0 on an entry, the exit's bars_held_asof(t) on an exit (the test-clock counter covers
            // this bar; spec.py refuses BarsHeld here on other clocks)
            let bars_held = if is_exit {
                pos[si * self.n_sym + j].as_ref().map_or(0.0, |p| (p.bars_held - 1.0 + p.held_offset).max(0.0))
            } else { 0.0 };
            let mut ctx = PosCtx { fill_price: raw, is_exit: is_exit as i32 as f64, side: st.side, bars_held, ..PosCtx::default() };
            // [PY] _slippage_value: NetExp and its parts are the bar's opening book (A_NE_OPEN, as the entry formulas)
            self.open_exposure(&mut ctx);
            let slip = self.eval(si, j, id, bar, &ctx, pos)?;
            // [PY] _compute_fill_price: a non-finite Slippage falls back to the bps path with a warning
            if !slip.is_finite() { self.warnings.borrow_mut().push((si, j, self.row.get(), slip, 9)); }
            if slip.is_finite() {
                px = raw + st.side * slip * if is_exit { -1.0 } else { 1.0 };
                formula_price = true;
            }
        }
        // Bps follow the fill type ([PY] D:5996-6006): an end-of-data close takes the close bps.
        let bps = match route {
            EOD_COST => self.spec.slippage_bps[CLOSE_COST],
            REBAL_COST => self.spec.rebalance.as_ref().map_or(0.0, |r| r.slippage_bps),
            DRAIN_COST => self.spec.generic_slippage_bps,
            _ => self.spec.slippage_bps[route],
        };
        // 543 row 15 ([PY] _compute_fill_price): on the fast path the fee joins the slippage bps in one
        // multiplication (spec.py fee_fast: no cost formula, fill-type bps, cost model or rounding there)
        let fee = self.spec.fee_bps;
        let bps = if st.fee_fast { bps + fee } else { bps };
        if !formula_price && bps != 0.0 {
            px = raw * (1.0 + st.side * if is_exit { -bps / 1e4 } else { bps / 1e4 });
        }
        let direction = if is_exit { -st.side } else { st.side };
        let px = self.event_cost(j, bar, px, shares, direction, !is_exit && st.side < 0.0);
        let px = self.spec.apply_fixed_slippage(px, direction);
        let px = self.sqrt_impact(j, bar, px, shares, direction);
        let px = self.impact(j, bar, px, shares, direction);
        // [PY] the full path's fee: after the slippage, the cost models and the impact model, before PriceRound
        let px = if fee != 0.0 && !st.fee_fast { px * (1.0 + direction * (fee / 1e4)) } else { px };
        let px = price_round(px, self.step(si, j, bar, px, pos)?)?;
        let step = self.spec.fill_price_round_step;
        Ok(if step > 0.0 && !st.price_round_explicit && !st.default_tick { (px / step).round_ties_even() * step } else { px })
    }

    /// [PY] _calculate_exit_level: a non-finite exit stop (kind 5) or limit (6) level skips the order with a
    /// warning; a level without runtime reads is Python's precomputed matrix (kinds 7, 8: its own message).
    fn level_warning(&self, si: usize, j: usize, t: usize, value: f64, id: usize, kind: u8) {
        let node = &self.program.nodes[id];
        let kind = if node.position || node.portfolio { kind } else { kind + 2 };
        self.warnings.borrow_mut().push((si, j, t, value, kind));
    }

    /// Whether an exit of this kind is an order that rests inside the bar, not one decided at a close.
    fn resting_exit(&self, si: usize, kind: &str) -> bool {
        let st = &self.spec.strategies[si];
        (kind == "stop" && st.exit_stop_at == 0) || (kind == "limit" && !st.exit_limit_this_close && st.exit_limit_at == 0)
    }

    fn qty_step(&self, si: usize, j: usize, bar: usize, pos: &[Option<Pos>]) -> Result<f64, String> {
        let st = &self.spec.strategies[si];
        let step = self.fixed(si, j, st.ids.qty_round, Some(bar), pos)?.unwrap_or(st.qty_round_step);
        if step.is_finite() && step < 0.0 { return Err(format!("{}: QtyRound must be non-negative", st.name)); }
        if self.spec.qty_lot_size > 0.0 { return Ok(self.spec.qty_lot_size); }
        Ok(if step.is_finite() { step } else { 0.0 })
    }

    fn round_quantity(&self, si: usize, j: usize, bar: usize, shares: f64, pos: &[Option<Pos>]) -> Result<f64, String> {
        let step = self.qty_step(si, j, bar, pos)?;
        let shares = if step > 0.0 { floor_quantity(shares, step)? } else { shares };
        Ok(if shares < self.spec.qty_min { 0.0 } else { shares })
    }

    /// MinOrder: specs ([PY] driver._below_exchange_minimum): whether an entry or add of `shares` decided at row `src`
    /// is below the exchange minimum known there (the symbol's last value at or before `src`, so a decision row without
    /// the symbol's bar keeps it; the bound StoreValue columns are not changed): its quantity below `market_min_qty` (a
    /// market order, when present) or `min_qty`, or its notional below `min_notional`. The notional's price is a price
    /// order's `level` (limit, else stop), a market order's last close at or before `src` (`fallback` without one).
    /// A missing value checks nothing. Exits and reductions never come here.
    fn below_exchange_minimum(&self, j: usize, src: usize, shares: f64, market: bool, level: f64, fallback: f64) -> bool {
        let Some(ids) = self.spec.min_order_nodes else { return false };
        let at = |n: usize| match self.cols[j].get(&ids[n]) {
            Some(col) if self.min_order_first[j][n] <= src =>
                (self.min_order_first[j][n]..=src).rev().map(|row| col.at(row)).find(|v| v.is_finite()).unwrap_or(f64::NAN),
            _ => f64::NAN,
        };
        let minimum = if market { at(1) } else { f64::NAN };
        let minimum = if minimum.is_finite() { minimum } else { at(0) };
        if minimum.is_finite() && shares < minimum { return true; }
        let floor = at(2);
        if !floor.is_finite() { return false; }
        let reference = if market {
            let c = &self.symbols[j].execution().c;
            (0..=src.min(c.len().saturating_sub(1))).rev().map(|row| c.at(row)).find(|v| v.is_finite() && *v > 0.0)
                .map_or(f64::NAN, |close| close / self.split_r(j, Some(self.first_row[j] + src)))
        } else { level };
        let reference = if reference.is_finite() && reference > 0.0 { reference } else { fallback };
        reference.is_finite() && shares * reference * self.spec.point(j) < floor
    }

    /// Initial sizing may round up. Cash and buying-power clips, and Reduce, floor instead.
    fn size_quantity(&self, si: usize, j: usize, bar: usize, shares: f64, budget: Option<(f64, f64)>,
                     pos: &[Option<Pos>]) -> Result<f64, String> {
        let step = self.qty_step(si, j, bar, pos)?;
        let mode = self.spec.strategies[si].qty_round_mode;
        let mut rounded = quantize_quantity(shares, step, mode)?;
        if mode != QuantityRound::Floor && budget.is_some_and(|(money, notional)| rounded * notional > money) {
            rounded = floor_quantity(shares, step)?;
        }
        Ok(if rounded < self.spec.qty_min { 0.0 } else { rounded })
    }

    fn commission(&self, si: usize, j: usize, bar: Option<usize>, ctx: &PosCtx, pos: &[Option<Pos>]) -> Result<f64, String> {
        if !self.spec.has_fees() { return Ok(0.0); }
        if self.spec.rates.is_empty() { return self.commission_in(si, j, bar, ctx, pos); }
        // CommCurrency: the formula counts in the symbol's currency (FillValue too), else in the account's; the cost
        // of changing the money joins it
        let value = ctx.shares.abs() * ctx.fill_price * self.pv(j);
        let unit = if self.spec.commission_in_account { 1.0 } else { self.rate(j) };
        let change = if self.spec.money_changed[j] { value * self.spec.currency_cost_bps / 1e4 } else { 0.0 };
        let ctx = PosCtx { fill_value: ctx.fill_value / unit, ..*ctx };
        Ok(self.commission_in(si, j, bar, &ctx, pos)? * unit + change)
    }

    fn commission_in(&self, si: usize, j: usize, bar: Option<usize>, ctx: &PosCtx, pos: &[Option<Pos>]) -> Result<f64, String> {
        if !self.spec.commission_fees { return Ok(0.0); }
        let st = &self.spec.strategies[si];
        let fixed = st.commission_fixed.unwrap_or(self.spec.commission_fixed);
        // [PY] driver.py _commission_for: |shares| x price x point value x rate bps + fixed (D12), then cents.
        let rate = st.fee_rates[usize::from(ctx.is_exit != 0.0)];
        let pv = if self.spec.commission_in_account { self.pv(j) } else { self.spec.point(j) };
        let amount = if rate != 0.0 { ctx.shares.abs() * ctx.fill_price * pv * (rate / 1e4) + fixed } else { fixed };
        let scalar = if self.spec.round_commission_cents { round_step(amount, 0.01)? } else { amount };
        // [PY] driver.py _commission_for: a non-finite formula falls back to the scalar commission, with a warning
        // on the fill row (the collector keeps one per strategy, symbol, row and message).
        let fallback = |value: f64, kind: u8| { self.warnings.borrow_mut().push((si, j, self.row.get(), value, kind)); Ok(scalar) };
        match field(&self.spec.strategies[si], "commission") {
            Some(id) => {
                let _fee = FeeScope::enter(self);
                let mut ctx = *ctx;
                if let (Some(inner), Some(bar)) = (field(&self.spec.strategies[si], "commission_lifetime_sum"), bar) {
                    let count = ctx.bars_held.max(0.0) as usize;
                    let daily = self.spec.strategies[si].daily;
                    let sym = &self.symbols[j];
                    let eligible: Vec<usize> = (0..=bar).filter(|&i| {
                        if let Some(plan) = self.session(si, j) {
                            plan.decision[self.first_row[j] + i]
                        } else if daily {
                            sym.base_to_daily[i] >= 0 && (i == 0 || sym.base_to_daily[i] != sym.base_to_daily[i - 1])
                        } else if self.spec.strategies[si].scheduled { true }
                        else { sym.base.c(i).is_finite() }
                    }).rev().take(count).collect();
                    // [PY] D9: the Sum covers the rows that exist and a non-finite term is its neutral 0; the
                    // rest of the formula still counts. One warning per fill for each.
                    let warn = |value: f64, kind: u8| self.warnings.borrow_mut().push((si, j, self.row.get(), value, kind));
                    if eligible.len() != count { warn(f64::NAN, 4); }
                    let mut bad = None;
                    for &i in eligible.iter().rev() {
                        let term = self.eval(si, j, inner, Some(i), &ctx, pos)?;
                        if !term.is_finite() { bad = bad.or(Some(term)); continue; }
                        ctx.commission_lifetime_sum += term;
                    }
                    if let Some(term) = bad { warn(term, 3); }
                }
                let x = self.eval(si, j, id, bar, &ctx, pos)?;
                if !x.is_finite() { return fallback(x, 2); }
                // [PY] round_price_nearest_step(value, 0.01), as the scalar commission (np.round(x / 0.01) * 0.01:
                // 7.930000000000001, not 7.93): an own net equity basis carries the commissions' bits
                if self.spec.round_commission_cents { round_step(x, 0.01) } else { Ok(x) }
            }
            None => Ok(scalar),
        }
    }
}

/// Whether a level the bar of a limit or stop entry touches was reached after that entry. For certain: the level the
/// order was moving towards (a limit entry's stop, a stop entry's target), one already due at the entry price `start` and
/// one the bar closes at or beyond. The
/// other may have come before the entry, so Ambiguity decides: Stop counts the stop, Target the target, Neither
/// nothing, Default follows the bar's shape (a rising bar made its low first; a doji counts the stop only).
#[allow(clippy::too_many_arguments)]
fn reached_after_entry(entry: &str, exit: &str, level: f64, mode: &str, side: f64, start: f64, o: f64, c: f64) -> bool {
    entry != exit || reaches(exit, -side, start, level) || reaches(exit, -side, c, level) || match (mode, exit) {
        ("stop" | "target", _) => (mode == "stop") == (exit == "stop"),
        ("neither", _) => false,
        (_, "stop") => side * (c - o) <= 0.0,
        _ => side * (c - o) > 0.0,
    }
}

/// Both levels touched ([PY] exits.py resolve_ambiguity): (price, kind) or no exit. `entry`: the kind of a limit or
/// stop entry that filled inside this bar; the bar went on from there, so its open and shape before it say nothing.
/// `start`: that entry's price, else the open; a level the position starts at or beyond is due at once.
#[allow(clippy::too_many_arguments)]
fn ambiguity(side: f64, start: f64, o: f64, c: f64, stop: f64, limit: f64, mode: &str, entry: Option<&str>) -> Option<(f64, &'static str)> {
    match mode {
        "stop" => return Some((stop, "stop")),
        "target" => return Some((limit, "limit")),
        "neither" => return None,
        _ => {}
    }
    if reaches("stop", -side, start, stop) { return Some((stop, "stop")); }
    if reaches("limit", -side, start, limit) { return Some((limit, "limit")); }
    if !(o.is_finite() && c.is_finite()) || c == o {
        return Some((stop, "stop"));
    }
    let stop_first = entry.map_or((c > o) == (side > 0.0), |kind| kind == "limit");
    if stop_first { Some((stop, "stop")) } else { Some((limit, "limit")) }
}

pub fn run<'a>(program: &Program, spec: &PortfolioSpec, symbols: &'a [Symbol<'a>], first_rows: &[usize], n_rows: usize, bar_ms: i64)
    -> Result<Outcome, String> {
    let s_count = spec.strategies.len();
    let n_sym = symbols.len();
    if s_count > u16::MAX as usize { return Err("too many strategies".into()); }
    if n_rows > u32::MAX as usize { return Err("too many grid rows".into()); }
    let sym_is_coarse: Vec<bool> = symbols.iter()
        .map(|sym| sym.named.iter().any(|clock| clock.plan.supplied.is_some())).collect();
    let coarse_symbols: Vec<usize> = sym_is_coarse.iter().enumerate().filter_map(|(j, &c)| c.then_some(j)).collect();
    // grid, day plan and symbol layout first: the per-symbol pass below needs them
    let local = Local {
        first: first_rows.to_vec(),
        len: symbols.iter().map(|s| s.base.len()).collect(),
        dry: std::sync::atomic::AtomicUsize::new(usize::MAX),
    };
    let session_close_rows = crate::clock::session_close_rows(&spec.session_close_ranges, n_sym, |t, j| {
        let i = local.at(j, t);
        i != usize::MAX && symbols[j].execution().c(i).is_finite()
            && symbols[j].execution().c(i) > 0.0 && !symbols[j].malformed_at(i)
    });
    let session_close_prints: HashMap<(usize, usize), f64> =
        spec.session_close_prints.iter().map(|&(t, j, price)| ((t, j), price)).collect();
    let mut session_close_decision = vec![false; if spec.session_close_ranges.is_empty() { 0 } else { n_rows }];
    for &(first, stop, _) in &spec.session_close_ranges {
        session_close_decision[first..stop].fill(true);
    }
    let mut grid_ms = vec![0i64; n_rows];
    for j in 0..n_sym {
        let f = local.first[j];
        for (i, &t_ms) in symbols[j].base.t.iter().enumerate() {
            grid_ms[f + i] = t_ms;
        }
    }
    // Missing source rows do not change the declared bar cadence or daily-statistics period rules.
    let plan = crate::clock::DayPlan::build(&grid_ms, bar_ms, spec.day_session_bars);
    let weekly = spec.strategies.iter().any(|st| st.weekly).then(|| {
        let p = crate::clock::WeekPlan::build(&grid_ms);
        crate::clock::DayPlan { day_of_row: p.week_of_row, first_row: p.first_row,
            last_row: p.last_row, complete: p.complete, visible_day: p.visible_week, is_decision: p.is_decision }
    });
    let owner_plan = |st: &StrategySpec| if st.weekly { weekly.as_ref().unwrap() } else { &plan };
    // each symbol's last row with any price ([PY] source_last_rows)
    let last_row: Vec<usize> = (0..n_sym)
        .map(|j| {
            let b = &symbols[j].base;
            (0..b.len()).rev().find(|&i| [b.o(i), b.h(i), b.l(i), b.c(i)].iter().any(|x| x.is_finite()))
                .map_or(usize::MAX, |i| local.first[j] + i)
        })
        .collect();
    // Q5: an ending without a delisting record for its last date is held at the last close, not settled.
    let mut held_ending = vec![false; n_sym];
    for &j in &spec.held_endings { held_ending[j] = true; }
    // [PY] driver real_eod_row (E.4): from this row on, real strategies are at their end of data
    let real_eod = spec.real_eod_row.unwrap_or(n_rows - 1);
    // [PY] carry_from_rows: the first row whose wholly missing bar is valued at the last valid close.
    let carry_from: Vec<usize> = (0..n_sym).map(|j| spec.carry_from.get(j).copied().unwrap_or(usize::MAX)).collect();
    let carrying = carry_from.iter().any(|&r| r < n_rows);
    let mut own_by_clock: HashMap<(Option<usize>, bool, bool), std::rc::Rc<OwnBars>> = HashMap::new();
    let own_bars: Vec<Option<std::rc::Rc<OwnBars>>> = spec.strategies.iter().map(|st| {
        // beside a slower strategy one on the data's bars counts the same way, each row its own period
        let rows = st.scheduled && !st.daily && !st.weekly && st.clock_id.is_none();
        (st.clock_id.is_some() || st.daily || st.weekly || rows).then(|| own_by_clock.entry((st.clock_id, st.weekly, rows)).or_insert_with(|| {
            std::rc::Rc::new(OwnBars::build(n_sym, &local, &symbols, n_rows, |j| match st.clock_id {
                Some(id) => {
                    let plan = &symbols[j].named[id].plan;
                    (std::sync::Arc::as_ptr(plan) as usize, plan.owner.iter().map(|&o| o as i64).collect())
                }
                None if rows => (0, (0..n_rows as i64).collect()),
                None => (0, owner_plan(st).day_of_row.iter().map(|&o| o as i64).collect()),
            }))
        }).clone())
    }).collect();
    // Columns: only what the bar loop reads (static children of runtime formulas, and runtime-read fields) is kept
    // per symbol. Entry-side fields are read once per candidate in the per-symbol pass and then dropped.
    let is_static = |id: usize| !program.nodes[id].position && !program.nodes[id].portfolio;
    let mut runtime_roots: Vec<usize> = Vec::new();
    if let Some(id) = spec.funding_node { runtime_roots.push(id); }
    if let Some(id) = spec.target.as_ref().and_then(|x| x.universe_node) { runtime_roots.push(id); }
    if let Some(ids) = spec.min_order_nodes { runtime_roots.extend(ids); }
    if let Some(id) = spec.dividend_node { runtime_roots.push(id); }
    runtime_roots.extend(spec.event_realism.iter().flatten());
    if let Some(id) = spec.split_node { runtime_roots.push(id); }
    if let Some(id) = spec.universe_node { runtime_roots.push(id); }
    if let Some(id) = spec.roll_cost_node { runtime_roots.push(id); }
    if let Some(id) = spec.roll_event_node { runtime_roots.push(id); }
    runtime_roots.extend(spec.item_row.iter().filter_map(|&(_, node)| node));
    for st in &spec.strategies {
        for (name, &id) in &st.fields {
            let entry_side = name == "entry_setup" || name == "setup_score" || name == "daily_setup"
                || ENTRY_FIELDS.contains(&name.as_str());
            // E1c: a fill-priced order sizes again from its Quantity at a later fill bar
            if !(entry_side && is_static(id)) || (st.qty_price_fill && name == "quantity_expr") || st.target.is_some() {
                runtime_roots.push(id);
            }
        }
    }
    let needed = frontier(program, &runtime_roots);
    // A runtime EntrySetup `a and b and ...` evaluates its operands left to right and drops the candidate at the
    // first false or NaN one. Its leading static operands are read here, so a row they already refuse is no
    // candidate (the bar loop would evaluate the same values and drop it): most rows of such a setup. A runtime
    // `IIF(c, NaN, e)` (the missing-bar wrapper `IIF(IsNaN(C), nan, setup)`) evaluates a static c first, NaN unless c
    // is 0, then e: its c joins the prefix as "must be 0" and e's operands follow (each entry: id, must be 0).
    let setup_prefix: Vec<Vec<(usize, bool)>> = spec.strategies.iter().map(|st| {
        let Some(root) = st.ids.entry_setup.filter(|&id| !is_static(id)) else { return Vec::new() };
        let mut operands = Vec::new();
        let mut stack = vec![(root, false)];
        while let Some((id, zero)) = stack.pop() {
            let node = &program.nodes[id];
            if !zero && !is_static(id) && matches!(node.op, Op::And) {
                stack.push((node.args[1], false));
                stack.push((node.args[0], false));
            } else if !zero && !is_static(id) && matches!(node.op, Op::If) && is_static(node.args[0])
                && matches!(program.nodes[node.args[1]].op, Op::Const(v) if v.is_nan()) {
                stack.push((node.args[2], false));
                stack.push((node.args[0], true));
            } else {
                operands.push((id, zero));
            }
        }
        operands.into_iter().take_while(|&(id, _)| is_static(id)).collect()
    }).collect();
    // [PY] compiler.py routes a missing execution bar (build_missing_bar_source_rows) when any column's plan of the
    // clock has a period of several base rows (with per-symbol Session plans: any symbol's plan, 8c)
    let named_coarse: Vec<bool> = (0..symbols.first().map_or(0, |s| s.named.len())).map(|id| symbols.iter()
        .any(|s| s.named[id].plan.owner.windows(2).any(|w| w[0] >= 0 && w[0] == w[1]))).collect();
    let started = std::time::Instant::now();
    let process_started = crate::prof::process_cpu();
    // Test trigger only (tests/test_rust_length_checks.py): with PHOTON_RUST_TEST_PANIC=1, a symbol of that name
    // panics in the parallel per-symbol stage below
    let test_panic = std::env::var_os("PHOTON_RUST_TEST_PANIC").is_some_and(|v| v == "1");
    let any_observed_daily_gate = spec.strategies.iter()
        .any(|st| field(st, "daily_setup").is_some() && st.daily_gate_clock.is_none());
    // Precompute the UTC day timestamp of each observed day once (used by per-symbol DailySetup gates).
    let plan_day_ms: Vec<i64> = if any_observed_daily_gate {
        (0..plan.days()).map(|k| ((grid_ms[plan.first_row[k]] + bar_ms - 1).div_euclid(crate::data::DAY_MS)) * crate::data::DAY_MS).collect()
    } else { Vec::new() };

    enum EntryCol<'a> {
        Const(f64),
        Base(&'a [f64]),
        Daily(&'a [f64], &'a [i32], &'a crate::data::FloatBuf<'a>),
        Weekly(&'a [f64], &'a [i32]),
        Named(&'a [f64], &'a [i32]),
        Owned(Vec<f64>),
    }
    impl<'a> EntryCol<'a> {
        #[inline(always)]
        fn at(&self, i: usize) -> f64 {
            match self {
                EntryCol::Const(v) => *v,
                EntryCol::Base(s) => s[i],
                EntryCol::Daily(col, map, c) => { let d = map[i]; if d >= 0 && c.at(d as usize).is_finite() { col[d as usize] } else { f64::NAN } }
                EntryCol::Weekly(col, map) | EntryCol::Named(col, map) => { let p = map[i]; if p >= 0 { col[p as usize] } else { f64::NAN } }
                EntryCol::Owned(v) => v[i],
            }
        }
        fn from_primed(program: &Program, sym: &'a Symbol<'a>, ev: &'a SymbolEval<'a>, id: usize) -> EntryCol<'a> {
            if let Op::Const(v) = program.nodes[id].op { return EntryCol::Const(v); }
            let col = ev.primed(id);
            let clock = program.nodes[id].clock;
            if let Some(read) = sym.read_on_base(clock, col) { return EntryCol::Owned(read); }
            match clock {
                crate::ir::Clock::Base => EntryCol::Base(col),
                crate::ir::Clock::Daily => EntryCol::Daily(col, &sym.base_to_daily, &sym.daily.c),
                crate::ir::Clock::Weekly => EntryCol::Weekly(col, &sym.base_to_weekly),
                crate::ir::Clock::Named(k) => EntryCol::Named(col, &sym.named[k].available),
            }
        }
    }
    enum DailyGate {
        None,
        Observed(Vec<bool>),
        Named(usize, Vec<bool>),
    }

    // Precompute how each strategy's 4 static entry fields (limit, stop, quantity, EntryScore) pack into 32-byte SymCand.
    let entry_layouts: Vec<EntryLayout> = spec.strategies.iter().map(|st| {
        let mut const_vals = [f64::NAN; 4];
        let mut slot_of = [255u8; 4];
        let mut next_slot = 0u8;
        for f in 0..4 {
            if let Some(id) = field(st, ENTRY_FIELDS[f]).filter(|&id| is_static(id)) {
                if let Op::Const(v) = program.nodes[id].op {
                    const_vals[f] = v;
                } else {
                    slot_of[f] = next_slot;
                    next_slot += 1;
                }
            }
        }
        EntryLayout { const_vals, slot_of, needs_overflow: next_slot > 2 }
    }).collect();

    struct SymOut<'a> {
        keep: rt::KeptColumns<'a>,
        cands: SymCands,
        exec_rows: Vec<u32>,
        signals: Vec<usize>,
        /// (row, strategy) of each setup whose symbol has no bar on the next row, and that does not wait for a later one.
        barless: Vec<(usize, usize)>,
        phantoms: Vec<(usize, Cand)>,
        /// Event holdings: candidates of a dry-run open whose symbol has no bar on that row (see `dry_rows`).
        dry_cands: Vec<(usize, Cand)>,
    }

    // Pin runtime-needed frontier roots (`needed`), while counting each strategy's entry roots so
    // `SymbolEval::release_root` evicts strategy-only buffers back to `VecPool` right after each strategy finishes.
    let mut counted_roots: Vec<usize> = Vec::new();
    let mut strat_release_ids: Vec<Vec<usize>> = Vec::with_capacity(s_count);
    for st in &spec.strategies {
        let mut ids = Vec::new();
        if st.target.is_none() {
            if let Some(id) = st.ids.entry_setup { if is_static(id) { ids.push(id); } }
            if let Some(id) = field(st, "daily_setup") { ids.push(id); }
            if let Some(id) = field(st, "setup_score") { if is_static(id) { ids.push(id); } }
            for name in ENTRY_FIELDS {
                if let Some(id) = field(st, name) { if is_static(id) { ids.push(id); } }
            }
        }
        counted_roots.extend_from_slice(&ids);
        strat_release_ids.push(ids);
    }
    let use_counts = crate::eval::node_use_counts_with_extra(program, &needed, &counted_roots);
    let kept_map = rt::KeptColumns::build_map(&needed);
    let kept_fallback_nodes = needed.iter().max().map_or(0, |&id| id + 1);
    let needs_tradable = spec.strategies.iter().any(|st| st.target.is_none() && st.clock_id.is_none() && (st.daily || st.weekly));

    let per_symbol: Vec<SymOut> = (0..n_sym)
        .into_par_iter()
        .map_init(crate::eval::VecPool::default, |pool, j| {
            let symbol_started = if crate::prof::on() { crate::prof::thread_cpu() } else { 0.0 };
            let mut ev = SymbolEval::with_pool(program, &symbols[j], std::mem::take(pool), &use_counts);
            let result = (|| -> Result<_, String> {
            let sym = &symbols[j];
            if test_panic && sym.name == "PHOTON_RUST_TEST_PANIC" { panic!("test panic in the per-symbol stage"); }
            // Coarser-clock columns stay on their own clock and are read through the base row's visible index.
            // Base columns already owned by `sym` (OHLCV or panel inputs) are borrowed directly without copying.
            let mut keep = rt::KeptColumns::with_map(kept_map.clone(), needed.len(), kept_fallback_nodes);
            for &id in &needed {
                let clock = program.nodes[id].clock;
                if clock == crate::ir::Clock::Base {
                    if let Some(slice) = ev.symbol_slice(id) {
                        keep.insert(id, rt::Kept::borrowed(slice));
                        continue;
                    }
                    if let Some(slice32) = ev.symbol_slice_f32(id) {
                        keep.insert(id, rt::Kept::borrowed32(slice32));
                        continue;
                    }
                }
                let col = ev.column(id)?;
                if let Some(read) = sym.read_on_base(clock, col) {
                    keep.insert(id, rt::Kept::base(read));  // a symbol with a hole reads its last own period (B4)
                    continue;
                }
                keep.insert(id, match clock {
                    crate::ir::Clock::Base => rt::Kept::from_base_slice(col),
                    // a day without the symbol's bar publishes NaN (eval.rs ClockRead)
                    crate::ir::Clock::Daily => rt::Kept::mapped((0..col.len())
                        .map(|d| if sym.daily.c(d).is_finite() { col[d] } else { f64::NAN }).collect(), &sym.base_to_daily),
                    crate::ir::Clock::Weekly => rt::Kept::from_mapped_slice(col, &sym.base_to_weekly),
                    crate::ir::Clock::Named(k) => rt::Kept::from_mapped_slice(col, &sym.named[k].available),
                });
            }
            let keep_done = if crate::prof::on() { crate::prof::thread_cpu() } else { 0.0 };
            let mut strategy_cols = 0.0;
            let mut cand_src: Vec<u32> = Vec::new();
            let mut cand_strat: Vec<u16> = Vec::new();
            let mut cand_score: Vec<f64> = Vec::new();
            let mut cand_val0: Vec<f64> = Vec::new();
            let mut cand_val1: Vec<f64> = Vec::new();
            let mut exec_rows: Vec<u32> = Vec::new();
            let mut ov_cand: Vec<u32> = Vec::new();
            let mut ov0: Vec<f64> = Vec::new();
            let mut ov1: Vec<f64> = Vec::new();
            // [PY]'s shifted setup is also a candidate on the grid row right after its bar when the symbol has no bar
            // there (kernel _cand_push SHIFTED); it is refused (invalid_price, the sequential selector's extern), never
            // admitted, but may keep a MaxSetups slot. Not with AllowMissingBar (a crypto book's LUNAUSDT ending).
            let mut phantoms: Vec<(usize, Cand)> = Vec::new();
            let mut dry_cands: Vec<(usize, Cand)> = Vec::new();
            let mut signals = vec![0usize; s_count];
            let mut barless: Vec<(usize, usize)> = Vec::new();
            // Precompute observed-day -> sym.daily index once per symbol (avoids binary_search per hourly bar).
            let day_to_sym_daily: Vec<i32> = if any_observed_daily_gate {
                plan_day_ms.iter().map(|&ms| sym.daily.t.binary_search(&ms).map(|d| d as i32).unwrap_or(-1)).collect()
            } else { Vec::new() };
            let mut strat_cands: Vec<(usize, usize)> = Vec::new();
            let mut strat_phantoms: Vec<(usize, usize)> = Vec::new();
            let mut strat_dry: Vec<(usize, usize)> = Vec::new();
            // The symbol's first tradable bar (finite, positive O/H/L/C) at or after each of its rows.
            let tradable: Vec<u32> = if needs_tradable {
                let b = sym.execution();
                let mut next = vec![u32::MAX; b.len() + 1];
                for q in (0..b.len()).rev() {
                    next[q] = if [b.o(q), b.h(q), b.l(q), b.c(q)].iter().all(|v| v.is_finite() && *v > 0.0) { q as u32 }
                              else { next[q + 1] };
                }
                next
            } else { Vec::new() };
            // == (from..=last).find(|&row| available(row)): rows outside the symbol's contiguous run are unavailable.
            let next_available = |from: usize, last: usize| -> Option<usize> {
                let first = local.first[j];
                let q = from.saturating_sub(first);
                let found = *tradable.get(q)?;
                if found == u32::MAX { return None; }
                let row = first + found as usize;
                (row <= last).then_some(row)
            };
            for (si, st) in spec.strategies.iter().enumerate() {
                if st.target.is_some() { continue; }  // E7: a target strategy has no order candidates
                let setup = st.ids.entry_setup.ok_or("a strategy without EntrySetup")?;
                if let Some(id) = st.ids.qty_round {
                    // A formula that lowers to a constant (a Library alias) is never kept (frontier skips constants).
                    let negative = match program.nodes[id].op {
                        Op::Const(v) => v < 0.0,
                        _ => keep[&id].iter().any(|v| v.is_finite() && v < 0.0),
                    };
                    if negative {
                        return Err(format!("{}: QtyRound must be non-negative", st.name));
                    }
                }
                if st.symbols.as_ref().is_some_and(|list| !list.iter().any(|x| x == &sym.name)) {
                    for &rid in &strat_release_ids[si] { ev.release_root(rid); }
                    continue;
                }
                let cols_started = if crate::prof::on() { crate::prof::thread_cpu() } else { 0.0 };
                let static_field_id = |name: &str| -> Option<usize> {
                    field(st, name).filter(|&id| is_static(id))
                };
                let setup_id = static_field_id("entry_setup");
                let score_id = static_field_id("setup_score");
                let entry_ids: [Option<usize>; 4] = std::array::from_fn(|f| static_field_id(ENTRY_FIELDS[f]));
                // Every symbol the strategy may trade computes these formulas, with or without a setup, so a formula
                // that fails on any symbol's data stops the run.
                for id in setup_id.into_iter().chain(score_id).chain(entry_ids.into_iter().flatten()) {
                    if !matches!(program.nodes[id].op, Op::Const(_)) { ev.column(id)?; }
                }
                // DailySetup gates entries on their execution row: the previous complete UTC day's value, false
                // when the symbol has no bar that day ([PY] expression_preparation.py:2150-2177).
                let daily_gate: DailyGate = match field(st, "daily_setup") {
                    Some(id) if st.daily_gate_clock.is_some() => {
                        let k = st.daily_gate_clock.unwrap();
                        let native = &sym.named[k];
                        let periods = native.plan.ends.len();
                        let const_v = match program.nodes[id].op {
                            Op::Const(v) => Some(v),
                            _ if program.nodes[id].clock == crate::ir::Clock::Named(k) => { ev.column(id)?; None }
                            _ => return Err(format!("{}: DailySetup off its Daily clock", st.name)),
                        };
                        let col = const_v.is_none().then(|| ev.primed(id));
                        let mut first = vec![usize::MAX; periods];
                        for (r, &o) in native.plan.owner.iter().enumerate() {
                            if o >= 0 && (o as usize) < periods { first[o as usize] = first[o as usize].min(r); }
                        }
                        let period_ok: Vec<bool> = (0..periods).map(|o| {
                            if first[o] == usize::MAX { return false; }
                            let start = grid_ms[first[o]];
                            let p = native.plan.ends.partition_point(|&e| e <= start);
                            if p == 0 || !native.plan.complete[p - 1] { return false; }
                            let val = match const_v { Some(v) => v, None => col.unwrap()[p - 1] };
                            native.bars.c(p - 1).is_finite() && val.is_finite() && val != 0.0
                        }).collect();
                        DailyGate::Named(k, period_ok)
                    }
                    Some(id) => {
                        if matches!(program.nodes[id].clock, crate::ir::Clock::Named(_)) {
                            return Err(format!("{}: DailySetup on a native clock without its gate plan", st.name));
                        }
                        let col = ev.column(id)?;
                        let day_ok: Vec<bool> = (0..plan.days()).map(|k| {
                            if k == 0 || !plan.complete[k - 1] { return false; }
                            let d = day_to_sym_daily[k - 1];
                            if d < 0 { return false; }
                            let d = d as usize;
                            sym.daily.c(d).is_finite() && col[d].is_finite() && col[d] != 0.0
                        }).collect();
                        DailyGate::Observed(day_ok)
                    }
                    None => DailyGate::None,
                };
                let setup_col = match setup_id {
                    Some(id) => EntryCol::from_primed(program, sym, &ev, id),
                    None => EntryCol::Const(1.0),
                };
                let score_col = score_id.map(|id| EntryCol::from_primed(program, sym, &ev, id));
                let entry_cols: [Option<EntryCol>; 4] = std::array::from_fn(|f| {
                    entry_ids[f].map(|id| EntryCol::from_primed(program, sym, &ev, id))
                });
                if crate::prof::on() { strategy_cols += crate::prof::thread_cpu() - cols_started; }
                strat_cands.clear();
                strat_phantoms.clear();
                strat_dry.clear();
                let prefix_ok = |i: usize| setup_prefix[si].iter().all(|&(id, zero)| {
                    let v = match program.nodes[id].op { Op::Const(v) => v, _ => keep[&id].at(i) };
                    if zero { v == 0.0 } else { !v.is_nan() && v != 0.0 }
                });
                let push = |i: usize, exec_row: usize, out: &mut Vec<(usize, usize)>| {
                    if !prefix_ok(i) { return; }
                    match &daily_gate {
                        DailyGate::None => {}
                        DailyGate::Observed(day_ok) => {
                            if local.at(j, exec_row) == usize::MAX || !day_ok[plan.day_of_row[exec_row]] { return; }
                        }
                        DailyGate::Named(k, period_ok) => {
                            if local.at(j, exec_row) == usize::MAX { return; }
                            let o = sym.named[*k].plan.owner[exec_row];
                            if o < 0 || (o as usize) >= period_ok.len() || !period_ok[o as usize] { return; }
                        }
                    }
                    out.push((i, exec_row));
                };
                let b = sym.execution();
                // An entry for a next bar is dropped when its symbol has none from the row it is due on to `last`, but one later,
                // and the strategy did not ask for that. (A close entry waits for no bar in any setting.)
                let drops_silently = !st.allow_missing_bar && st.missing_bar_carry && !st.tracker
                    && !matches!(st.entry_time.as_str(), "this_close" | "next_close");
                let lost = |due: usize, last: usize| -> bool {
                    let bar = |row: usize| { let q = local.at(j, row); q != usize::MAX && b.c(q).is_finite() };
                    drops_silently && due >= spec.start_row && is_static(setup) && local.at(j, due) != usize::MAX
                        && !(due..=last).any(bar) && (last + 1..n_rows).take_while(|&row| local.at(j, row) != usize::MAX).any(bar)
                };
                if let Some(id) = st.clock_id {
                    let native = &sym.named[id];
                    let plan = &native.plan;
                    let market = st.ids.entry_limit.is_none() && st.ids.entry_stop.is_none();
                    // [PY] compiler.py carry_missing: AllowMissingBar True on a Daily clock, or written on a clock of the
                    // test's bar size (a native clock of a named Session, 8c), routes an entry to the symbol's first bar
                    // from its execution row; so does True for a price order on any coarser clock (a market order there has its
                    // own route below)
                    let amb_route = (st.daily || st.test_clock || !market) && st.allow_missing_bar;
                    // Each period's first and last row: an AllowMissingBar decision needs a bar of the symbol in the
                    // period it decides, from the period's first row to the decision row, or (published on the next
                    // period's first row, D17/Q6) to the decided period's last row ([PY] order_timing.decision_period_rows).
                    let (mut period_first, mut period_last): (Vec<usize>, Vec<i64>) = (Vec::new(), Vec::new());
                    if amb_route {
                        let size = plan.owner.iter().copied().max().map_or(0, |m| (m + 1).max(0) as usize);
                        (period_first, period_last) = (vec![usize::MAX; size], vec![-1; size]);
                        for (q, &o) in plan.owner.iter().enumerate() {
                            if o >= 0 {
                                period_first[o as usize] = period_first[o as usize].min(q);
                                period_last[o as usize] = q as i64;
                            }
                        }
                    }
                    let coarse = st.daily || named_coarse[id];
                    let tradable = |q: &usize| { let q = local.at(j, *q); q != usize::MAX
                        && [b.o(q), b.h(q), b.l(q), b.c(q)].iter().all(|v| v.is_finite() && *v > 0.0) };
                    let has_period_bar = |q: usize| -> bool {
                        let p = plan.available[q];
                        let (first, last) = if p >= 0 && (p as usize) < period_first.len() {
                            let last = if p != plan.owner[q] { period_last[p as usize] } else { q as i64 };
                            (period_first[p as usize].min(q), last)
                        } else { (q, q as i64) };
                        last >= 0 && (first..=last as usize).any(|row| tradable(&row))
                    };
                    for (r, &due) in plan.decision.iter().enumerate() {
                        if !due { continue; }
                        let i = local.at(j, r);
                        if i == usize::MAX { continue; }
                        // A decision reads the period it publishes: its own, or (D17/Q6) the period before the next
                        // period's first row it is published on ([PY] expression_preparation decision validity).
                        let p = plan.available[r];
                        if p < 0 || !native.bars.c(p as usize).is_finite() { continue; }
                        let v = setup_col.at(i);
                        if !(v.is_finite() && v != 0.0) { continue; }
                        // Event holdings: an order for the next open is a dry-run candidate there whether or not the
                        // symbol has a bar on that row (as on the test clock below)
                        let mut dry_next = spec.event_holdings && st.entry_time != "this_close"
                            && plan.next_execution[r] == r as i32 + 1;
                        let exec = 'exec: {
                        let e = if st.entry_time == "this_close" { r as i32 } else { plan.next_execution[r] };
                        if e < 0 { break 'exec None; }
                        let mut e = e as usize;
                        // A Daily AllowMissingBar price order takes the same route as a market order ([PY] compiler.py
                        // carry_missing covers every NextOpen entry, as the observed-day clock below).
                        if (market || amb_route) && st.entry_time != "this_close" {
                            let owner = plan.owner[e];
                            let has_open = |q: &usize| { let q = local.at(j, *q); q != usize::MAX && b.o(q).is_finite() };
                            // Unless AllowMissingBar is False, a Daily market order carries past a period without the
                            // symbol's bar; one published on the next period's first row (D17/Q6) not past the next
                            // decision row ([PY] order_timing._missing_bar_source_rows).
                            // [PY] compiler.py build_missing_bar_source_rows covers every coarse clock (a period of several
                            // base rows: Daily, or an intraday clock such as 4h over hourly bars), AllowMissingBar True
                            // included on an intraday clock (its carry_missing route is Daily or the test clock).
                            let carry_to = (coarse && st.missing_bar_carry).then(|| if plan.available[r] != plan.owner[r] {
                                (r + 1..n_rows).find(|&q| plan.decision[q]).unwrap_or(n_rows - 1)
                            } else { n_rows - 1 });
                            let found = if amb_route {
                                // AllowMissingBar: a bar of the symbol in the decided period, then its first bar from
                                // the execution row on; a later decision of the symbol before that carried bar
                                // supersedes the order ([PY] order_timing._next_open_source_rows_per_symbol).
                                if !has_period_bar(r) { dry_next = false; break 'exec None; }
                                let found = (e..n_rows).find(tradable);
                                if let Some(carried) = found.filter(|&carried| carried != e) {
                                    if (r + 1..carried).any(|q| plan.decision[q] && has_period_bar(q)) { break 'exec None; }
                                }
                                found
                            } else {
                                (e..n_rows).take_while(|&q| plan.owner[q] == owner).find(has_open)
                                    .or_else(|| carry_to.and_then(|last| (e..=last).find(has_open)))
                            };
                            if let Some(found) = found { e = found; } else { break 'exec None; }
                        }
                        if local.at(j, e) == usize::MAX { break 'exec None; }
                        if e >= spec.start_row && is_static(setup) { signals[si] += 1; }
                        // As on the observed-day clock below: a symbol without a bar on the execution row places no
                        // order there (a market order has already moved to its first bar). A supplied Daily source's
                        // execution events are its own.
                        // A Daily price order over intraday bars rests from the session's first row as on the
                        // observed-day clock below (`rests_from_first_row`). An AllowMissingBar order is left out: its
                        // route above already moved `e` to the symbol's first bar, so it holds no slot before that bar
                        // (RUST_CORE_SEMANTICS 4.3). The observed-day site below takes the same route in its own
                        // AllowMissingBar branch, whose `e` is a bar of the symbol, so its rest never applies there.
                        let rests_from_first_row = !market && !amb_route && st.daily && st.intraday_daily_clock
                            && st.entry_time != "this_close";
                        if plan.supplied.is_none() && !b.c(local.at(j, e)).is_finite() && !rests_from_first_row {
                            break 'exec None;
                        }
                        Some(e)
                        };
                        // (a market order on a coarser clock goes on to a later bar by itself; a Daily price order rests its day)
                        if let Some(due) = usize::try_from(plan.next_execution[r]).ok().filter(|_| !(market && coarse) && plan.supplied.is_none()) {
                            let rests = st.daily && st.intraday_daily_clock;
                            let last = if rests { (due..n_rows).take_while(|&q| plan.owner[q] == plan.owner[due]).last().unwrap_or(due) } else { due };
                            if lost(due, last) { barless.push((due, si)); }
                        }
                        if dry_next && exec != Some(r + 1) { push(i, r + 1, &mut strat_dry); }
                        if let Some(e) = exec { push(i, e, &mut strat_cands); }
                    }
                } else if st.daily || st.weekly {
                    let plan = owner_plan(st);
                    for k in 0..plan.days() {
                        if !plan.complete[k] {
                            continue;
                        }
                        let r = plan.last_row[k];
                        // a next-day market order executes on the symbol's first available bar of the next day
                        // ([PY] order_timing.py:325); a ThisClose order on the decision row itself
                        let market = st.ids.entry_limit.is_none() && st.ids.entry_stop.is_none();
                        let available = |row: usize| { let q = local.at(j, row); q != usize::MAX
                            && [b.o(q), b.h(q), b.l(q), b.c(q)].iter().all(|v| v.is_finite() && *v > 0.0) };
                        let i = local.at(j, r);
                        if i == usize::MAX { continue; }
                        let v = setup_col.at(i);
                        let d = if st.weekly { sym.base_to_weekly[i] } else { sym.base_to_daily[i] };
                        let producer = if st.weekly { &sym.weekly } else { &sym.daily };
                        let valid = d >= 0 && {
                            let d = d as usize;
                            [producer.o(d), producer.h(d), producer.l(d), producer.c(d)].iter().all(|x| x.is_finite() && *x > 0.0)
                        };
                        if !(v.is_finite() && v != 0.0 && valid) {
                            continue;
                        }
                        // Event holdings: an order for the next open is a dry-run candidate there whether or not the
                        // symbol has a bar on that row (as on the test clock below)
                        let mut dry_next = spec.event_holdings && st.entry_time != "this_close"
                            && plan.next_execution_row(k) == Some(r + 1);
                        let exec = 'exec: {
                        let e = if st.entry_time == "this_close" {
                            Some(r)
                        } else if st.daily && st.allow_missing_bar {
                            // AllowMissingBar: the symbol needs a bar in the day up to its decision row; the order
                            // starts on its first bar from the next day's first row on ([PY] compiler.py carry_missing,
                            // order_timing.decision_period_rows, _next_open_source_rows_per_symbol). A later decision
                            // cannot precede that bar here: its day starts after the next day's first row.
                            if !(plan.first_row[k]..=r).any(|q| available(q)) { dry_next = false; break 'exec None; }
                            plan.next_execution_row(k).and_then(|first| next_available(first, n_rows - 1))
                        } else if !market {
                            // price orders: created on the next day's first row (rests the day; [PY] parity)
                            plan.next_execution_row(k)
                        } else if k + 1 < plan.days() {
                            // Unless AllowMissingBar is False, a Daily or Weekly market order carries past a missing
                            // next period ([PY] order_timing._missing_bar_source_rows, carry_periods).
                            let last = if (st.daily || st.weekly) && st.missing_bar_carry { n_rows - 1 } else { plan.last_row[k + 1] };
                            next_available(plan.first_row[k + 1], last)
                        } else {
                            None
                        };
                        let Some(e) = e else { break 'exec None };
                        let ie = local.at(j, e);
                        if ie == usize::MAX { break 'exec None; }
                        if e >= spec.start_row && is_static(setup) { signals[si] += 1; }
                        // A price order rests the next day from its first row and holds its slot there whether or
                        // not the symbol has a bar on that row: a symbol whose first bar of the day comes later fills
                        // it there (native fixture daily_last_hour_fill ONEBARUSDT), and one without any bar that day
                        // keeps it unfilled to the day's end (causal: no later bar decides at the open who trades;
                        // native drops that order, daily_first_bar_slot). Market and close orders keep their routes.
                        let rests_from_first_row = !market && st.daily && st.entry_time != "this_close"
                            && st.intraday_daily_clock && plan.next_execution_row(k).is_some_and(|first| first == e);
                        if !b.c(ie).is_finite() && !rests_from_first_row {
                            break 'exec None;
                        }
                        Some(e)
                        };
                        if let Some(due) = plan.next_execution_row(k).filter(|_| !market && k + 1 < plan.days()) {
                            let last = if st.daily && st.intraday_daily_clock { plan.last_row[k + 1] } else { due };
                            if lost(due, last) { barless.push((due, si)); }
                        }
                        if dry_next && exec != Some(r + 1) { push(i, r + 1, &mut strat_dry); }
                        if let Some(e) = exec { push(i, e, &mut strat_cands); }
                    }
                } else {
                let same_row = st.entry_time == "this_close" || st.same_bar_open;
                // (event holdings also read the symbol's last bar: its next-open order is a dry-run candidate)
                for i in 0..b.len().saturating_sub((!same_row && !spec.event_holdings) as usize) {
                    // a declared feed miss is no decision, also beside a Weekly strategy (not the refusal below)
                    if sym.base.c(i).to_bits() == crate::own::STALE_CLOSE_BITS { continue; }
                    let v = setup_col.at(i);
                    // [PY] M2: no bar on a row means no setup on that row.
                    let valid = [b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|x| x.is_finite() && *x > 0.0);
                    // A supplied close can inform a later decision even when its own bar cannot fill; not on the
                    // scheduled carry route, whose decisions need a bar ([PY] order_timing
                    // _next_open_source_rows_per_symbol: decision_available is the bar availability there)
                    let decision = valid || (!same_row && !(st.scheduled && st.allow_missing_bar)
                        && sym.malformed_at(i) && sym.base.c(i).is_finite() && sym.base.c(i) > 0.0);
                    // [PY] compiler.py applies M2 only without a clock plan, and a Weekly strategy gives every strategy
                    // of the run a plan: a setup true on a row without a whole, positive bar can then order on the next
                    // bar. That breaks [PY]'s own rule (RealTest evaluates a symbol only on its bars): refused, not copied.
                    if weekly.is_some() && v.is_finite() && v != 0.0 && !decision {
                        return Err(format!("{}: an entry setup true on a row without a bar, beside a Weekly strategy", st.name));
                    }
                    if !(v.is_finite() && v != 0.0 && decision) {
                        continue;
                    }
                    let r_i = local.first[j] + i;
                    // Event holdings: the dry-run open after row r_i gives every symbol with a bar there its synthetic
                    // bar, so the order is a candidate there whether or not the symbol has a bar on the next row.
                    let dry_candidate = spec.event_holdings && !same_row && r_i + 1 < n_rows;
                    if i + 1 == b.len() && !same_row {
                        if dry_candidate { push(i, r_i + 1, &mut strat_dry); }
                        continue;
                    }
                    if r_i + usize::from(!st.same_bar_open) >= spec.start_row && is_static(setup) { signals[si] += 1; }
                    let has_bar = |k: usize| b.c(k).is_finite();
                    let exec = if same_row {
                        Some(r_i)
                    } else if has_bar(i + 1) {
                        Some(r_i + 1)
                    } else if st.allow_missing_bar {
                        match (i + 2..b.len()).find(|&k| has_bar(k)) {
                            // On the test clock (not the scheduled path of a clock-managed run) a malformed row before
                            // the carried bar whose own setup is true supersedes the carried order: that row's decision
                            // orders there instead ([PY] compiler.py carry_from_malformed_setup, one source row per
                            // cell, the latest)
                            Some(k) if !st.scheduled => {
                                let mut superseded = false;
                                for q in i + 1..k {
                                    if !(sym.malformed_at(q) && sym.base.c(q).is_finite() && sym.base.c(q) > 0.0) { continue; }
                                    // a row whose static setup prefix is false makes no candidate: nothing to carry
                                    if !is_static(setup) && prefix_ok(i) {
                                        // [PY] decides on a static stand-in for a runtime setup (its most selective
                                        // data conjunct); the runtime value is not known here
                                        return Err(format!("{}: an AllowMissingBar entry carried past a malformed row \
                                            with a runtime EntrySetup is not supported yet", st.name));
                                    }
                                    if is_static(setup) && setup_col.at(q).is_finite() && setup_col.at(q) != 0.0 { superseded = true; break; }
                                }
                                (!superseded).then(|| local.first[j] + k)
                            }
                            found => found.map(|k| local.first[j] + k),
                        }
                    } else {
                        None
                    };
                    if exec.is_none() && lost(r_i + 1, r_i + 1) { barless.push((r_i + 1, si)); }
                    // (AllowMissingBar carries the setup to the symbol's next bar instead: no candidate on the missing row)
                    if (spec.include_refused_entries || (spec.realtest && st.ids.max_setups.is_some()))
                        && !same_row && !st.allow_missing_bar && r_i + 1 < n_rows
                        && exec.is_none_or(|row| row > r_i + 1) {
                        push(i, r_i + 1, &mut strat_phantoms);
                    }
                    if dry_candidate && exec != Some(r_i + 1) {
                        push(i, r_i + 1, &mut strat_dry);
                    }
                    if let Some(row) = exec {
                        push(i, row, &mut strat_cands);
                    }
                }
                }
                // A candidate's SetupScore and entry fields (a phantom's too): read on its decision row, the
                // quantity on its execution row with quantity_fill_bar. A static nonfinite quantity stays NaN or
                // infinite here: the sizing makes it zero shares and reports it (A3c qty_nonfinite).
                let entry_values = |i: usize, exec_row: usize| -> (f64, [f64; 4]) {
                    let score = score_col.as_ref().map_or(0.0, |c| c.at(i));
                    let entry = std::array::from_fn(|f| match &entry_cols[f] {
                        None => f64::NAN,
                        Some(col) if f == 2 && st.quantity_fill_bar => {
                            let e = local.at(j, exec_row);
                            if e == usize::MAX { f64::NAN } else { col.at(e) }
                        }
                        Some(col) => col.at(i),
                    });
                    (score, entry)
                };
                let layout = entry_layouts[si];
                let extra = strat_cands.len();
                cand_src.reserve(extra);
                cand_strat.reserve(extra);
                cand_score.reserve(extra);
                cand_val0.reserve(extra);
                cand_val1.reserve(extra);
                exec_rows.reserve(extra);
                if layout.needs_overflow {
                    ov_cand.reserve(extra);
                    ov0.reserve(extra);
                    ov1.reserve(extra);
                }
                for &(i, exec_row) in &strat_cands {
                    let (score, entry) = entry_values(i, exec_row);
                    let mut vals = [f64::NAN; 4];
                    for f in 0..4 {
                        if layout.slot_of[f] != 255 { vals[layout.slot_of[f] as usize] = entry[f]; }
                    }
                    let k = cand_src.len() as u32;
                    if layout.needs_overflow {
                        ov_cand.push(k);
                        ov0.push(vals[2]);
                        ov1.push(vals[3]);
                    }
                    cand_src.push(i as u32);
                    cand_strat.push(si as u16);
                    cand_score.push(score);
                    cand_val0.push(vals[0]);
                    cand_val1.push(vals[1]);
                    exec_rows.push(exec_row as u32);
                }
                for &(i, exec_row) in &strat_phantoms {
                    let (score, entry) = entry_values(i, exec_row);
                    phantoms.push((exec_row, Cand { strategy: si, symbol: j, src: i, score, entry }));
                }
                for &(i, exec_row) in &strat_dry {
                    let (score, entry) = entry_values(i, exec_row);
                    dry_cands.push((exec_row, Cand { strategy: si, symbol: j, src: i, score, entry }));
                }
                drop(setup_col);
                drop(score_col);
                drop(entry_cols);
                for &rid in &strat_release_ids[si] { ev.release_root(rid); }
            }
            if crate::prof::on() {
                crate::prof::add("per-symbol: keep columns", keep_done - symbol_started);
                crate::prof::add("per-symbol: strategy entry columns", strategy_cols);
                crate::prof::add("per-symbol: candidate loops", crate::prof::thread_cpu() - keep_done - strategy_cols);
            }
            let cands = SymCands {
                src: cand_src.into_boxed_slice(),
                strategy: cand_strat.into_boxed_slice(),
                score: CandVals::from_vec(cand_score),
                val0: CandVals::from_vec(cand_val0),
                val1: CandVals::from_vec(cand_val1),
                ov_cand: ov_cand.into_boxed_slice(),
                ov0: CandVals::from_vec(ov0),
                ov1: CandVals::from_vec(ov1),
            };
            Ok(SymOut { keep, cands, exec_rows, signals, barless, phantoms, dry_cands })
            })();
            *pool = ev.into_pool();
            if crate::prof::on() { crate::prof::add("stage: per-symbol closure (thread cpu)", crate::prof::thread_cpu() - symbol_started); }
            result
        })
        .collect::<Result<_, String>>()?;
    if crate::prof::on() { crate::prof::add("stage: per-symbol pass (process cpu)", crate::prof::process_cpu() - process_started); }
    if std::env::var_os("PHOTON_RUST_TIMING").is_some() {
        eprintln!("rust timing: per-symbol formulas and candidates {:.2}s", started.elapsed().as_secs_f64());
    }
    if crate::prof::on() {
        let kept: usize = per_symbol.iter().map(|s| s.keep.values().map(rt::Kept::bytes).sum::<usize>()).sum();
        let cands: usize = per_symbol.iter().map(|s| s.cands.len()).sum();
        let cand_bytes: usize = per_symbol.iter().map(|s| s.cands.bytes()).sum();
        eprintln!("rust profile: needed nodes {} kept {:.2} GB candidates {} ({:.2} GB)", needed.len(), kept as f64 * 1e-9,
                  cands, cand_bytes as f64 * 1e-9);
    }
    let started = std::time::Instant::now();
    let process_started = crate::prof::process_cpu();
    let mut cols = Vec::with_capacity(n_sym);
    // Candidates stay in their symbol's compressed SoA `SymCands`; each row keeps (symbol, position) references.
    // `exec_rows` is consumed here and immediately dropped.
    let mut row_start = vec![0usize; n_rows + 1];
    for s in &per_symbol {
        for &row in &s.exec_rows { row_start[row as usize + 1] += 1; }
    }
    for r in 0..n_rows { row_start[r + 1] += row_start[r]; }
    if per_symbol.iter().any(|s| s.cands.len() > u32::MAX as usize) || n_sym > u32::MAX as usize {
        return Err("too many entry candidates for one symbol".into());
    }
    let total_cands = row_start[n_rows];
    let mut row_refs = if n_sym <= u16::MAX as usize {
        RowRefs::Compact(vec![RowRef16 { sym: 0, idx: 0 }; total_cands])
    } else {
        RowRefs::Wide(vec![(0u32, 0u32); total_cands])
    };
    let mut fill = row_start.clone();
    let mut sym_cands: Vec<SymCands> = Vec::with_capacity(n_sym);
    let mut entry_signals = vec![0usize; s_count];
    // (also without reports for a RealTest MaxSetups strategy: such a candidate can keep a slot, decision)
    let phantoms_on = spec.include_refused_entries || (spec.realtest && spec.strategies.iter().any(|s| s.ids.max_setups.is_some()));
    let mut phantom_rows: Vec<Vec<Cand>> = if phantoms_on { vec![Vec::new(); n_rows] } else { Vec::new() };
    let mut dry_rows: Vec<Vec<Cand>> = if spec.event_holdings { vec![Vec::new(); n_rows] } else { Vec::new() };
    let mut barless: Vec<(usize, usize, usize)> = Vec::new();
    for (j, s) in per_symbol.into_iter().enumerate() {
        cols.push(s.keep);
        barless.extend(s.barless.into_iter().map(|(row, si)| (row, si, j)));
        for (row, c) in s.phantoms { phantom_rows[row].push(c); }
        for (row, c) in s.dry_cands { dry_rows[row].push(c); }
        for (si, n) in s.signals.into_iter().enumerate() {
            entry_signals[si] += n;
        }
        match &mut row_refs {
            RowRefs::Compact(refs) => {
                let sym16 = j as u16;
                for (k, &row) in s.exec_rows.iter().enumerate() {
                    let r = row as usize;
                    refs[fill[r]] = RowRef16 { sym: sym16, idx: k as u32 };
                    fill[r] += 1;
                }
            }
            RowRefs::Wide(refs) => {
                let sym32 = j as u32;
                for (k, &row) in s.exec_rows.iter().enumerate() {
                    let r = row as usize;
                    refs[fill[r]] = (sym32, k as u32);
                    fill[r] += 1;
                }
            }
        }
        drop(s.exec_rows);
        sym_cands.push(s.cands);
    }
    drop(fill);
    crate::release_freed_memory();
    // per row: strategies in script order, then symbols, then decision rows
    match &mut row_refs {
        RowRefs::Compact(refs) => {
            let mut rows: Vec<&mut [RowRef16]> = Vec::with_capacity(n_rows);
            let mut rest: &mut [RowRef16] = refs;
            for r in 0..n_rows {
                let (row, tail) = rest.split_at_mut(row_start[r + 1] - row_start[r]);
                rows.push(row);
                rest = tail;
            }
            rows.par_iter_mut().for_each(|row| row.sort_by_key(|rr| {
                let j = rr.sym as usize;
                let k = rr.idx as usize;
                let c = &sym_cands[j];
                (c.strategy[k], rr.sym, c.src[k])
            }));
        }
        RowRefs::Wide(refs) => {
            let mut rows: Vec<&mut [(u32, u32)]> = Vec::with_capacity(n_rows);
            let mut rest: &mut [(u32, u32)] = refs;
            for r in 0..n_rows {
                let (row, tail) = rest.split_at_mut(row_start[r + 1] - row_start[r]);
                rows.push(row);
                rest = tail;
            }
            rows.par_iter_mut().for_each(|row| row.sort_by_key(|&(j, k)| {
                let c = &sym_cands[j as usize];
                (c.strategy[k as usize], j, c.src[k as usize])
            }));
        }
    }
    let mut row_candidates: Vec<Cand> = Vec::new();
    let mut accepted_buf: Vec<bool> = Vec::new();
    let names = spec.strategies.iter().enumerate().map(|(i, s)| (s.name.to_ascii_lowercase(), i)).collect();
    let groups_of: Vec<Vec<usize>> = (0..s_count).map(|si| spec.stats_groups.iter().enumerate()
        .filter_map(|(g, x)| x.members.contains(&si).then_some(g)).collect()).collect();
    let strat_floors: Vec<Vec<(usize, f64)>> = (0..s_count).map(|si| groups_of[si].iter()
        .filter_map(|&g| spec.stats_groups[g].min_free_cash.map(|floor| (g, floor))).collect()).collect();
    // Arguments precede their nodes; a self-reference is treated as reading PosCount (its root comes later).
    let reads = |leaf: fn(&Op) -> bool| {
        let mut out = vec![false; program.nodes.len()];
        for (id, node) in program.nodes.iter().enumerate() {
            out[id] = leaf(&node.op) || matches!(node.op, Op::SelfRef(_)) || node.args.iter().any(|&a| out[a]);
        }
        out
    };
    let reads_poscount = reads(|op| matches!(op, Op::PortfolioPosCount));
    let reads_own_fraction = reads(|op| matches!(op, Op::PortfolioOwnOrderFraction));
    let reads_statistics = reads(|op| matches!(op, Op::PortfolioStat(_)));
    let reads_dates = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::EntryDate | crate::ir::PosVar::BarDate
        | crate::ir::PosVar::ExitNum | crate::ir::PosVar::FillQty)));
    let reads_symbol_count = reads(|op| matches!(op, Op::PortfolioSymbolSideCount(_)));
    let reads_equity = reads(|op| matches!(op, Op::PortfolioEquity));
    let reads_cash = reads(|op| matches!(op, Op::PortfolioCash));
    let reads_position_shares = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::PositionShares
        | crate::ir::PosVar::Unrealized(_))));
    let reads_prev_exit = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::PrevExit(_))));
    let reads_unrealized = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::Unrealized(_))));
    let reads_own_equity = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::OwnEquity)));
    let reads_account_equity = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::AccountEquity)));
    let reads_strategy_m2m = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::StrategyM2M)));
    let reads_invested = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::Invested(_))));
    let sole_owner = {
        // [PY] driver.py sole_account_owner
        let mut real = (0..spec.strategies.len()).filter(|&si| !spec.strategies[si].tracker);
        match (real.next(), real.next()) {
            (Some(si), None) if spec.shared_cash && ((spec.strategies[si].initial_capital + spec.strategies[si].native_offset)
                - spec.initial_capital).abs() <= 1e-9 * spec.initial_capital.abs().max(1.0) => Some(si),
            _ => None,
        }
    };
    let prev_exit_on = [0, 1].map(|family| program.nodes.iter().any(|node|
        matches!(node.op, Op::Position(crate::ir::PosVar::PrevExit(f)) if f == family)));
    // `reads` marks every formula inside a self-referencing item; a strategy's own fields need the exact answer
    let prev_exit_nodes = [0, 1].map(|family| {
        let mut out = vec![false; program.nodes.len()];
        for (id, node) in program.nodes.iter().enumerate() {
            out[id] = matches!(node.op, Op::Position(crate::ir::PosVar::PrevExit(f)) if f == family)
                || node.args.iter().any(|&a| out[a]);
        }
        out
    });
    let owner_reads_prev_exit = spec.strategies.iter()
        .map(|st| [0, 1].map(|family| st.fields.values().any(|&id| prev_exit_nodes[family][id]))).collect();
    let reads_this = reads(|op| matches!(op, Op::This));
    let reads_marks = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::SinceEntry(_))));
    let reads_excursions = reads(|op| matches!(op, Op::Position(crate::ir::PosVar::Excursion(_))));
    // The Orders seed exports the since-entry watermarks of every held position.
    let marks_on = reads_marks.iter().any(|&v| v) || spec.track_excursions || spec.orders_mode;
    let equity_on = reads_equity.iter().any(|&v| v);
    let runtime_quantity = spec.strategies.iter().map(|st| st.ids.quantity_expr
        .is_some_and(|id| !is_static(id))).collect();
    let category_field: Vec<Option<usize>> = spec.strategies.iter().map(|s| field(s, "category")).collect();
    let limit_extras = spec.strategies.iter().map(|s| match field(s, "limit_extra") {
        Some(id) => match program.nodes[id].op { Op::Const(v) => (None, v), _ => (Some(id), 0.0) },
        None => (None, 0.0),
    }).collect();
    let exit_qty_ids: Vec<[Option<usize>; 3]> = spec.strategies.iter().map(|s| {
        let shared = field(s, "exit_qty");
        [shared, field(s, "exit_stop_qty").or(shared), field(s, "exit_limit_qty").or(shared)]
    }).collect();
    let statistics_on = program.nodes.iter().any(|n| matches!(n.op, Op::PortfolioStat(_) | Op::NetPctStdDev(_)));
    let trade_log_on = program.nodes.iter().any(|n| matches!(n.op, Op::TradeField { .. } | Op::TradeStat { .. }));
    // the rows of statistics kept for reads periods back: 65, or the largest StdDev(S.NetPct, n) or statistic offset k
    // (543 row 18 a) and a margin
    let history_rows = program.nodes.iter().filter_map(|n| match n.op {
        Op::NetPctStdDev(bars) => Some(bars + 6),
        Op::Offset(k) if matches!(program.nodes[n.args[0]].op, Op::PortfolioStat(_)) => Some(k + 6),
        _ => None,
    }).fold(65, usize::max);
    let capitals: Vec<f64> = spec.strategies.iter().map(|s| s.statistics_initial_capital.unwrap_or(s.initial_capital)).collect();
    let mut number = 0.0;
    let mut period_numbers: Vec<f64> = (0..n_rows).map(|t| {
        if t == 0 || statistics_date(spec, &grid_ms, t) != statistics_date(spec, &grid_ms, t - 1) { number += 1.0; }
        number
    }).collect();
    let start_number = period_numbers.get(spec.start_row).copied().unwrap_or(1.0);
    for value in &mut period_numbers { *value -= start_number - 1.0; }
    let margin_nodes: Vec<_> = spec.strategies.iter().map(|st|field(st,"futures_margin")).collect();
    let margin_on = margin_nodes.iter().any(Option::is_some) || spec.symbol_margin.iter().any(|&m|m!=0.0);
    let roll_nodes: Vec<_> = spec.strategies.iter().map(|st|field(st,"roll_cost")).collect();
    let economics_history_on = program.nodes.iter().any(|n| matches!(n.op, Op::PortfolioStat(
        crate::stats::Stat::FuturesMargin | crate::stats::Stat::PrevFuturesMargin)));
    let agg_on = program.nodes.iter().any(|n| matches!(n.op, Op::Aggregate { .. }));
    let mut reads_aggregate = vec![false; program.nodes.len()];
    for (id, node) in program.nodes.iter().enumerate() {
        reads_aggregate[id] = matches!(node.op, Op::Aggregate { .. }) || node.args.iter().any(|&a| reads_aggregate[a]);
    }
    // A MaxNewPos formula and a formula StatsGroup cap always read the book at the previous close (S.Positions and
    // resting orders included), as in Python (driver.py book_reads_on, stats_group_cap_rules).
    // A book total read k bars back (spec.py, a PhotonTest extension) reads the same snapshots.
    let book_offset_on = program.nodes.iter().any(|n| matches!(n.op, Op::Offset(k) if k > 0)
        && (n.position || n.portfolio) && reads_aggregate[n.args[0]]);
    let snapshot_on = spec.stats_groups.iter().any(|group| !group.formula_caps.is_empty()
        || group.max_new_positions_strategy.is_some())
        || spec.strategies.iter().any(|st|
        ["entry_setup", "exit_rule"].iter().any(|name| field(st, name).is_some_and(|id| reads_aggregate[id])));
    // 8b C ([PY] driver split_cum = cumprod(where(split == 0, 1, split)), built only when a ratio other than 1 and
    // 0 exists): store sparsely as sorted `(row, cum_factor)` events per symbol instead of dense `[n_sym][n_rows]`.
    let split_cum: Vec<Box<[(u32, f64)]>> = match spec.split_node {
        Some(id) if (0..n_sym).any(|j| (0..local.len[j]).any(|i| {
            let r = cols[j][&id].at(i);
            r.is_finite() && r != 1.0 && r != 0.0
        })) => (0..n_sym).map(|j| {
            let mut cum = 1.0;
            let mut events = Vec::new();
            let first = local.first[j];
            for i in 0..local.len[j] {
                let r = cols[j][&id].at(i);
                if r.is_finite() && r != 0.0 && r != 1.0 {
                    cum *= r;
                    events.push(((first + i) as u32, cum));
                }
            }
            events.into_boxed_slice()
        }).collect(),
        _ => Vec::new(),
    };
    let cap_on = spec.capital_factor != 1.0 || spec.fixed_sizing_capital.is_some();
    let bp_lev = if cap_on { (!spec.allow_negative_free_cash).then(|| spec.max_leverage.unwrap_or(1.0)) }
        else { spec.max_leverage };
    let latest_close = |decided: &[bool]| -> Rc<Vec<i64>> {
        let mut last = -1i64;
        Rc::new(decided.iter().enumerate().map(|(r, &due)| {
            let before = last;
            if due { last = r as i64; }
            before
        }).collect())
    };
    let day_closes = latest_close(&plan.is_decision);
    let week_closes = weekly.as_ref().map(|w| latest_close(&w.is_decision));
    let book_closes: Vec<Option<Rc<Vec<i64>>>> = spec.strategies.iter().map(|st| {
        if st.clock_id.is_some() { None }
        else if st.weekly { week_closes.clone() }
        else if st.daily { Some(day_closes.clone()) }
        else { None }
    }).collect();
    // The ring covers the oldest close a book read can ask for: the clock lag of a Daily/Weekly strategy's latest
    // completed close or a named/native clock's decision row before its execution, plus the largest book offset k.
    let max_offset = program.nodes.iter().filter_map(|n| match n.op {
        Op::Offset(k) if k > 0 && (n.position || n.portfolio) && reads_aggregate[n.args[0]] => Some(k as usize),
        _ => None,
    }).max().unwrap_or(0);
    let mut clock_lag = book_closes.iter().flatten().flat_map(|closes| closes.iter().enumerate()
        .filter(|&(_, &c)| c >= 0).map(|(t, &c)| t - c as usize)).max().unwrap_or(1);
    if snapshot_on || book_offset_on {
        for id in spec.strategies.iter().filter_map(|st| st.clock_id).collect::<std::collections::BTreeSet<_>>() {
            for symbol in symbols {
                let plan = &symbol.named[id].plan;
                for (r, &due) in plan.decision.iter().enumerate() {
                    if due && plan.next_execution[r] > r as i32 { clock_lag = clock_lag.max(plan.next_execution[r] as usize - r); }
                }
            }
        }
    }
    let snapshot_rows = (clock_lag + max_offset + 1).max(65);
    let own_rows: Vec<_> = symbols.iter().map(|symbol| crate::own::OwnRows::of_buf(&symbol.base.c)).collect();
    let orders = (spec.orders_mode || spec.event_holdings).then(|| (Cell::new(if spec.orders_mode { n_rows - 1 } else { usize::MAX }), RefCell::new(OrdersExport {
        completed_cash: spec.initial_capital, positions: Vec::new(), events: Vec::new(), seed: Vec::new(),
        commission_paid: Vec::new(), analytic_carry: Vec::new(), period_entries: vec![0; spec.strategies.len()],
        target_lots: Vec::new(), prior_targets: Vec::new(), working_orders: Vec::new(),
        close_decisions: Vec::new(), settlements: Vec::new(),
    })));
    let min_order_first: Vec<[usize; 3]> = match spec.min_order_nodes {
        Some(ids) => cols.iter().map(|kept| ids.map(|id| kept.get(&id)
            .and_then(|col| col.iter().position(f64::is_finite)).unwrap_or(usize::MAX))).collect(),
        None => Vec::new(),
    };
    let reads_since_fill = program.nodes.iter().any(|n| matches!(n.op, Op::Position(crate::ir::PosVar::SinceFill(_))));
    let cx = Ctx { orders, agg_view: RefCell::new(None), agg_on, snapshots: RefCell::new(Default::default()), snapshot_on,
        book_closes, book_read_row: Cell::new(None),
        keep_snapshots: snapshot_on || book_offset_on, snapshot_rows, program, spec,
        rate_row: Cell::new(0),
        close_shift: RefCell::new(vec![0.0; s_count + 1]),
        pv_factor: if !spec.rates.is_empty() { None } else if spec.point_values.windows(2).all(|w| w[0] == w[1]) { Some(spec.point_values.first().copied().unwrap_or(1.0)) } else { None },
        symbols, cols, names, n_sym, groups_of, reads_poscount, group_poscount: Cell::new(None), reads_own_fraction,
        statistics: RefCell::new(crate::stats::Statistics::new(capitals, spec.initial_capital, spec.rt_compounded_metadata.then(|| {
            // [PY] driver.py: the account compounds when any real strategy does; its start is the account.
            let real = |f: &dyn Fn(&crate::strat::StrategySpec) -> bool| spec.strategies.iter().any(|s| !s.tracker && f(s));
            let mut compounded: Vec<bool> = spec.strategies.iter().map(|s| s.native_compounded).collect();
            let mut dd_compounded: Vec<bool> = spec.strategies.iter().map(|s| s.native_dd_compounded).collect();
            let mut start: Vec<f64> = spec.strategies.iter().map(|s| s.native_start).collect();
            compounded.push(real(&|s| s.native_compounded));
            dd_compounded.push(real(&|s| s.native_dd_compounded));
            start.push(spec.initial_capital);
            crate::stats::Native { compounded, dd_compounded, start }
        }), spec.stats_groups.iter().map(|group| group.members.iter().copied()
            .filter(|&m| !spec.strategies[m].tracker).collect()).collect(), history_rows)),
        reads_statistics, reads_dates, reads_symbol_count, reads_equity, runtime_quantity, category_field, exit_qty_ids, statistics_on, trade_log_on, trade_log: RefCell::new(Vec::new()),
        last_trade: RefCell::new(if trade_log_on { vec![None; s_count * n_sym] } else { Vec::new() }), intraday: bar_ms < crate::data::DAY_MS,
        day_decision: plan.is_decision.clone(),
        week_decision: weekly.as_ref().map_or_else(Vec::new, |w| w.is_decision.clone()),
        own_bars,
        allocation: RefCell::new(vec![spec.initial_capital; s_count + 1]), period_numbers, first_row: local.first.clone(), own_rows,
        last_fill: RefCell::new(if reads_since_fill { vec![[[-1, -1]; 2]; s_count * n_sym] } else { Vec::new() }),
        grid_ms: grid_ms.clone(), row: Cell::new(0),
        strategy_cash: RefCell::new(spec.strategies.iter().map(|s| s.initial_capital).collect()),
        account_cash: Cell::new(spec.initial_capital), close_cash: Cell::new(spec.initial_capital),
        on_close_cash: Cell::new(false), preclose_cash: RefCell::new(Vec::new()), qty_final_zero: RefCell::new(Vec::new()),
        reads_cash, reads_position_shares,
        reads_marks, reads_excursions, reads_prev_exit, owner_reads_prev_exit, reads_unrealized, prev_exit_on,
        reads_own_equity, reads_account_equity, reads_strategy_m2m, fee_equity: Cell::new(None), level_book: Cell::new([0.0, 0.0, 1.0]), phase_book: Cell::new([0.0, 0.0, 1.0]), levels_read_book: spec.levels_read_book,
        bar_open_marks: RefCell::new(Vec::new()), fee_running: Cell::new(false),
        exited_exposure: Cell::new([0.0; 2]), exposure_marks: RefCell::new(Vec::new()), own_realized: RefCell::new(vec![0.0; s_count]), own_commission: RefCell::new(vec![0.0; s_count]),
        owner_carry: RefCell::new(vec![0.0; s_count]), account_postings: Cell::new(0.0), sole_owner, reads_invested, invested: RefCell::new(vec![[0.0; 2]; s_count]),
        marks_live: Cell::new(false), decision_equity_zero: Cell::new(false),
        cash_floor: spec.stats_groups.iter().filter_map(|group| group.min_free_cash).reduce(f64::max),
        carry: RefCell::new(vec![0.0; s_count]), warnings: RefCell::new(Vec::new()),
        cap_on, bp_lev, cash_clip: !spec.allow_negative_free_cash && bp_lev.is_none() && !cap_on,
        spot_cash: spec.cash_only && bp_lev.is_some(),
        bp_running: spec.max_leverage.is_some(),
        real_row: spec.strategies.iter().any(|s| s.tracker).then(|| {
            let mut next = 0;
            spec.strategies.iter().map(|s| if s.tracker { usize::MAX } else { next += 1; next - 1 }).collect()
        }),
        sequential_caps: !spec.realtest && (spec.max_symbol_exposure.is_some()
            || spec.exposure_caps.iter().chain(&spec.account_caps).any(Option::is_some)),
        new_entry_fills: Cell::new(0),
        fill_caps: spec.stats_groups.iter().any(|group| group.max_fill_exposure.is_some()),
        fill_cap_refused: Cell::new(false),
        exposure_caps_on: spec.exposure_caps.iter().chain(&spec.account_caps).any(Option::is_some) || bp_lev.is_some()
            || program.nodes.iter().any(|node| matches!(node.op, Op::PortfolioNetExp | Op::PortfolioLongExp
                | Op::PortfolioShortExp | Op::PortfolioGrossExp)),
        limit_extras, open_equity: Cell::new(spec.initial_capital), bp_long_offset: Cell::new(0.0), event_exposure: Cell::new([0.0; 2]),
        open_book: Cell::new([0.0, 0.0, 1.0]), reads_aggregate: reads_aggregate.clone(), reads_this,
        quantity_constraints: spec.strategies.iter().map(|st| spec.qty_lot_size > 0.0 || st.qty_round_step > 0.0 || spec.qty_min > 0.0
            || st.ids.qty_round.is_some()).collect(),
        account_events: RefCell::new(Vec::new()), interest: RefCell::new(vec![0.0; s_count + 1]),
        margin_history: RefCell::new(Vec::new()), maintenance_blocked: Cell::new(false), entry_gate: Cell::new(None),
        exposure_blocked: Cell::new(false), exposure_warned: Cell::new(false),
        margin_nodes, margin_on, roll_nodes, economics_history_on,
        trade_value_ids: spec.strategies.iter().map(|st|
            [field(st, "entry_trade_value"), field(st, "exit_trade_value")]).collect(), order_dropped: Cell::new(false),
        score_dropped_close: RefCell::new(Vec::new()),
        turn_order: RefCell::new(spec.strategy_order.clone()),
        strategy_scores: RefCell::new(if spec.strategy_scores.len() == s_count { spec.strategy_scores.clone() }
                                      else { vec![0.0; s_count] }),
        min_order_first, min_order_refused: Cell::new(false), min_order_cancelled: RefCell::new(Vec::new()),
        proven: Cell::new(0), settled_cells: RefCell::new(Vec::new()),
        refused: spec.include_refused_entries.then(|| RefCell::new(Vec::new())),
        refused_kept: RefCell::new((Vec::new(), 0)),
        nonfinite: RefCell::new(Vec::new()),
        pnl: spec.include_pnl_attribution.then(|| {
            let n_pnl_days = spec.pnl_days.last().map_or(0, |d| d + 1);
            RefCell::new(PnlBook {
                income: vec![[0.0; 2]; s_count],
                symbol_income: vec![0.0; n_sym],
                n_rows,
                s_count,
                n_pnl_days,
                n_sym,
                profit: vec![0.0; n_rows * s_count * 2],
                symbol_profit: vec![0.0; n_pnl_days * n_sym],
                symbol_baseline: vec![0.0; n_sym],
            })
        }),
        split_cum, units_row: Cell::new(usize::MAX), position_units: Cell::new(false),
        exit_consumed: RefCell::new(vec![0.0; n_sym]),
        entry_consumed: RefCell::new(vec![0.0; n_sym]), spill_out: RefCell::new(HashMap::new()),
        spill_cancelled: RefCell::new(Vec::new()),
        strat_floors,
        group_has_formula_cap: spec.stats_groups.iter()
            .map(|g| std::array::from_fn(|k| g.formula_caps.contains_key(GROUP_CAPS[k]))).collect(),
        sym_is_coarse };
    // [PY] D1 sub_tick_price: a symbol with a valid bar whose low is below half its PriceRound step (the default
    // tick's 0.0001 below a price of 1); such prices keep their unrounded value. Each formula step is read once.
    let sub_tick_started = std::time::Instant::now();
    let sub_tick: Vec<usize> = {
        let mut sub_tick = vec![false; n_sym];
        let mut seen_steps = Vec::new();
        let mut no_positions: Option<Book> = None; // lazily built only for dynamic price_round, dropped immediately after scan
        for (si, st) in spec.strategies.iter().enumerate() {
            let id = st.ids.price_round;
            if id.is_none() && !st.default_tick { continue; }
            if let Some(id) = id { if seen_steps.contains(&id) { continue; } seen_steps.push(id); }
            // [PY] compiler.py _compile_round_step: a PriceRound formula negative on any row raises, a row the run
            // never fills on included (the shifted Wave Q3 form checks its unshifted values in eval.rs PriorObserved)
            let validate = id.is_some_and(|id| !matches!(program.nodes[id].op, Op::PriorObserved));
            for j in 0..n_sym {
                if sub_tick[j] && !validate { continue; }
                let b = symbols[j].execution();
                for i in 0..b.len() {
                    let valid = [b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|v| v.is_finite() && *v > 0.0);
                    if !valid && !validate { continue; }
                    let value = match id {
                        None => 0.0001,
                        Some(id) if st.price_round_prior => {
                            let empty = no_positions.get_or_insert_with(|| Book::new(s_count * n_sym));
                            cx.fixed(si, j, Some(id), Some(i), empty)?.unwrap_or(0.0)
                        }
                        Some(id) => match (&program.nodes[id].op, cx.cols[j].get(&id)) {
                            (Op::Const(v), _) => *v,
                            (_, Some(col)) => col.at(i),
                            _ => {
                                let empty = no_positions.get_or_insert_with(|| Book::new(s_count * n_sym));
                                cx.eval(si, j, id, Some(i), &PosCtx::default(), empty)?
                            }
                        },
                    };
                    if validate && value.is_finite() && value < 0.0 {
                        return Err(format!("strategy '{}': price_round must be non-negative", st.name));
                    }
                    if !valid || sub_tick[j] { continue; }
                    let step = if id.is_some() && st.price_round_prior {
                        let empty = no_positions.get_or_insert_with(|| Book::new(s_count * n_sym));
                        cx.step(si, j, Some(i), 1.0, empty)?
                    } else { value };
                    if b.l(i) < step / 2.0 {
                        sub_tick[j] = true;
                        if !validate { break; }
                    }
                }
            }
        }
        (0..n_sym).filter(|&j| sub_tick[j]).collect()
    };
    if std::env::var_os("PHOTON_RUST_TIMING").is_some() {
        eprintln!("rust timing: sub_tick_price scan {:.3}s", sub_tick_started.elapsed().as_secs_f64());
    }
    let mut pos = Book::new(s_count * n_sym);
    let mut target_book = spec.target.as_ref().map(|_| target::TargetBook::new(spec, n_sym, &cx.reads_aggregate));
    if let Some(book) = target_book.as_mut() { book.prepare(&cx, &local, n_rows)?; }
    let mut held_list: Vec<usize> = Vec::new();
    let mut scratch = Scratch::new(s_count * n_sym, n_sym, spec.stats_groups.len(), s_count);
    let mut exited_list: Vec<usize> = Vec::new();
    let mut cash = spec.initial_capital;
    let mut funding_totals = vec![0.0; s_count];
    let mut open_books = if spec.rates.is_empty() { Vec::new() } else { vec![0.0; n_rows * s_count * 3] };
    let mut roll_totals = vec![0.0; s_count];
    let maintenance_on = spec.futures_margin > 0.0;
    let mut maintenance = Vec::new();
    let mut maintenance_pending = if maintenance_on { vec![false; s_count * n_sym] } else { Vec::new() };
    let mut maintenance_attempts = if maintenance_on { vec![0usize; s_count * n_sym] } else { Vec::new() };
    let mut maintenance_terminal_status = None;
    barless.sort_unstable();
    let mut barless = barless.into_iter().peekable();
    let mut dropped_entries = Vec::new();
    let roll_on = spec.roll_cost_node.is_some() || spec.roll_event_node.is_some();
    let mut account_interest_curve = Vec::new();
    let account_interest_on = spec.balance_interest.is_some() && spec.shared_cash;
    let mut account_mark = 0.0;
    let financing_on = spec.financing_rates.iter().any(|&v| v > 0.0);
    let carry_on = spec.funding_node.is_some() || spec.dividend_node.is_some()
        || spec.roll_cost_node.is_some() || spec.roll_event_node.is_some()
        || financing_on || (spec.balance_interest.is_some() && !spec.shared_cash);
    let mut realized = vec![0.0; s_count];
    let mut cum_comm = vec![0.0; s_count];
    let mut owner_flow_at = spec.owner_flows.partition_point(|flow| flow.0 < spec.start_row);
    let mut mark = vec![f64::NAN; n_sym];
    let mut open_marks_buf = vec![f64::NAN; n_sym];
    let mut close_marks_buf = vec![f64::NAN; n_sym];
    let mut marks_buf: Vec<(usize, f64)> = Vec::new();
    let mut open_items_buf: Vec<Vec<(usize, f64)>> = vec![Vec::new(); s_count];
    let mut strategy_marks_buf: Vec<Vec<(usize, f64)>> = vec![Vec::new(); if spec.shared_cash { 0 } else { s_count }];
    let mut exp_sides_buf: [Vec<(usize, f64)>; 2] = [Vec::new(), Vec::new()];
    let mut long_at_open_buf: Vec<(usize, f64)> = Vec::new();
    let (real_rows_count, real_row_of): (usize, Vec<usize>) = {
        let mut r = 0usize;
        let v = (0..s_count).map(|si| if spec.strategies[si].tracker { usize::MAX } else { let x = r; r += 1; x }).collect();
        (r, v)
    };
    let has_seed = spec.orders_step_inputs.as_ref().is_some_and(|inputs| inputs.seed.is_some());
    // Rows with a complete positive bar since the start row ([PY] last_observed_close_marks).
    let mut valid_seen = vec![false; n_sym];
    let mut prev_close_equity = spec.initial_capital;
    let mut loss_latch = LossLatch { reference: spec.initial_capital, latched: false };
    let mut prev_gross: Vec<f64> = spec.strategies.iter().map(|s| s.initial_capital).collect();
    let own_basis_on = spec.strategies.iter().any(|s| s.alloc_basis == 2 || (!s.tracker && !s.combined_sizing));
    let mut own_prev: Vec<f64> = prev_gross.clone();
    let mut trades = Vec::new();
    let mut dividend_events: Vec<(usize, usize, f64)> = Vec::new();
    let mut equity: Vec<f64> = Vec::with_capacity(n_rows * (s_count + 1));
    let mut net: Vec<f64> = Vec::with_capacity(n_rows * s_count);
    let mut exposure: Vec<f64> = Vec::with_capacity(n_rows * s_count * 2);
    let mut held_prev_close = vec![false; s_count * n_sym];
    let mut exited_this_bar = vec![false; s_count * n_sym];
    let mut pending: Vec<Order> = Vec::new();
    // Orders that rested through the previous bar and died unfilled at its close (book snapshots count them).
    let mut last_dead: Vec<Order> = Vec::new();
    let mut priority = 0usize;
    let mut budgets = vec![EntryBudget::default(); spec.stats_groups.len()];
    // with any strategy on its own clock, or a run on the scheduled clock context (Data/Extern clocks, P7-V sweep),
    // [PY] gives every strategy a decision map: an intraday strategy then counts every grid row as held
    // (bars_held_asof, _bars_held_due), not only rows with a bar
    let clock_context = spec.strategies.iter().any(|s| s.daily || s.weekly || s.scheduled);
    // [PY] _bars_held_due: a held position counts one more bar at the start of row t
    let held_due = |si: usize, j: usize, t: usize| -> bool {
        match &cx.own_bars[si] {
            Some(own) => own.begun(j, t) > if t > 0 { own.begun(j, t - 1) } else { 0 },
            None => { let i = local.at(j, t); i != usize::MAX && symbols[j].execution().c(i).is_finite() }
        }
    };
    let bars_asof = |p: &Pos, si: usize, j: usize, t: usize| -> f64 {
        let bars = cx.bars_held(p, si, j, t);
        if cx.own_bars[si].is_some() { return bars; }
        // the counter covers this bar; an earlier row (RollCost's completed formula bar) drops the symbol's bars after it
        let b = symbols[j].execution();
        let later = (t + 1..=cx.row.get()).filter(|&r| {
            let i = local.at(j, r);
            i != usize::MAX && b.c(i).is_finite()
        }).count() as f64;
        (bars - later).max(0.0)
    };

    let timing = std::env::var_os("PHOTON_RUST_TIMING").is_some();
    let mut tm = [0f64; 6]; // bar start + open exits, open marks, main allocation, intrabar + re-entry, close side, mark
    let mut clock = std::time::Instant::now();
    let mut lap = |slot: usize, clock: &mut std::time::Instant| {
        if timing {
            let now = std::time::Instant::now();
            tm[slot] += (now - *clock).as_secs_f64();
            *clock = now;
        }
    };
    let setup_static: Vec<bool> = spec.strategies.iter()
        .map(|s| s.ids.entry_setup.is_none_or(&is_static)).collect();
    let all_setup_static = setup_static.iter().all(|&s| s);
    // 543 P1-b6 (row 27): a runtime SetupScore is read per candidate, static setups or not (R3.4)
    let runtime_setup_score: Vec<Option<usize>> = spec.strategies.iter()
        .map(|s| if s.target.is_some() { None } else { field(s, "setup_score").filter(|&id| !is_static(id)) }).collect();
    let any_runtime_setup_score = runtime_setup_score.iter().any(Option::is_some);
    // 543 P1-b6 (row 12): a runtime StrategyScore (spec.py lowers only those into the strategy's fields)
    let runtime_strategy_score: Vec<Option<usize>> = spec.strategies.iter().map(|s| field(s, "strategy_score")).collect();
    let any_runtime_strategy_score = runtime_strategy_score.iter().any(Option::is_some);
    let pyramiding = spec.strategies.iter().any(|s| s.max_pyramid > 0);
    let close_release_on = spec.strategies.iter().any(|s| s.close_release);
    let qty_final_close = spec.realtest && spec.strategies.iter()
        .any(|s| s.ids.qty_final.is_some() && matches!(s.entry_time.as_str(), "this_close" | "next_close"));
    let native_statistics = cx.statistics.borrow().native().cloned();
    let stats_lag_on = program.nodes.iter().any(|n| matches!(n.op, Op::Offset(k) if k > 0)
        && matches!(program.nodes[n.args[0]].op, Op::PortfolioStat(_)) || matches!(n.op, Op::NetPctStdDev(_)));
    // Event holdings: after row t's close, the next row first runs as a dry-run open on a copy of the book
    // (its bar read as the synthetic Orders bar at row t's close), its holdings are recorded, the copy is dropped
    // and the row runs for real.
    let dry_row = symbols.iter().find_map(|sym| sym.base.dry.as_ref().map(|(row, _)| row.clone()));
    if spec.event_holdings {
        let refused = [(spec.orders_mode, "Orders mode"), (cx.pnl.is_some(), "P&L attribution"),
            (spec.futures_margin > 0.0 || spec.symbol_margin.iter().any(|&m| m != 0.0)
                || spec.strategies.iter().any(|st| st.fields.contains_key("futures_margin")), "futures margin"), (cx.intraday, "intraday bars"),
            (spec.orders_step_inputs.is_some(), "live step inputs"), (dry_row.is_none(), "no symbols")];
        if let Some((_, what)) = refused.iter().find(|(on, _)| *on) {
            return Err(format!("event holdings do not support {what} yet"));
        }
    }
    // a target owner deciding at the open (NextOpen, or both events) may open from flat: every row gets a dry run
    let open_targets = spec.strategies.iter()
        .any(|st| st.target.as_ref().is_some_and(|x| x.events || !(x.this_close || x.next_close)));
    let mut ev_close = vec![0.0; if spec.event_holdings { n_rows * n_sym } else { 0 }];
    let mut ev_open = vec![f64::NAN; ev_close.len()];
    let mut dry_count = 0usize;
    let mut dry = false;
    let mut dry_keep = None;
    let mut t = 0usize;
    while t < n_rows {
        cx.row.set(t);
        cx.rate_row.set(t);
        cx.close_shift.borrow_mut().fill(0.0);
        // [PY] driver.py B.4: the account's new-entry count belongs to the bar (no test clock context: spec.py)
        cx.new_entry_fills.set(0);
        // [PY] split_units_row: the live state is in the previous row's units until this bar's split (H.5)
        cx.units_row.set(t.wrapping_sub(1));
        cx.order_dropped.set(false);
        cx.score_dropped_close.borrow_mut().clear();
        cx.min_order_cancelled.borrow_mut().clear();
        cx.compact_refused();
        let legs = spec.orders_step_inputs.as_ref().and_then(|inputs| inputs.close_settlements.get(&t))
            .filter(|legs| !legs.is_empty());
        {
            let mut named = cx.settled_cells.borrow_mut();
            named.clear();
            if let Some(legs) = legs {
                named.resize(s_count * n_sym, false);
                for leg in legs.iter().filter(|leg| leg.failure.is_none()) { named[leg.si as usize * n_sym + leg.j as usize] = true; }
            }
        }
        let named = |k: usize| cx.settled_cells.borrow().get(k).copied().unwrap_or(false);
        // Intraday S.WinAmt includes only pieces already closed on this execution-end calendar date
        // (driver.py:3974-3982); midnight belongs to the new date, independently of owner-period clocks.
        if cx.statistics_on || equity_on {
            let new_day = t == 0 || cx.period_numbers[t] != cx.period_numbers[t - 1];
            if cx.statistics_on { cx.statistics.borrow_mut().begin_row(new_day); }
        }
        if t < spec.start_row {
            // [PY] driver.py 17209-17221: a consumed seed restores a held symbol's last close divided by the splits
            // after it, warm-up rows included (the loop below divides from the seed row on)
            let warm_split = spec.split_node.filter(|_| has_seed);
            for j in 0..n_sym {
                let i = local.at(j, t);
                if i == usize::MAX { continue; }
                if let Some(id) = warm_split {
                    let ratio = cx.cols[j][&id].at(i);
                    if ratio.is_finite() && ratio != 0.0 && ratio != 1.0 { mark[j] /= ratio; }
                }
                if symbols[j].execution().c(i).is_finite() { mark[j] = symbols[j].execution().c(i); }
            }
            equity.push(spec.initial_capital);
            equity.extend(spec.strategies.iter().map(|s| s.initial_capital));
            net.extend(spec.strategies.iter().map(|s| s.initial_capital));
            exposure.resize(exposure.len() + s_count * 2, 0.0);
            if account_interest_on { account_interest_curve.push(0.0); }
            if economics_history_on {
                cx.margin_history.borrow_mut().push(vec![0.0;s_count]);
            }
            t += 1;
            continue;
        }
        let orders = cx.orders_at(t);
        if let Some(orders) = orders.filter(|_| spec.orders_mode) {
            let mut export = orders.borrow_mut();
            if spec.session_close_pending {
                for &k in &pos.active {
                    let (si, j) = (k / n_sym, k % n_sym);
                    let st = &spec.strategies[si];
                    let p = pos[k].as_ref().unwrap();
                    // a decision of a session that has ended goes at this open instead (the open exits below)
                    if let Some(decision) = p.session_close_decision
                        .filter(|&d| !st.tracker && !close_session_ended(spec, d, t)) {
                        export.events.push(OrdersEvent {
                            owner: si, symbol: j, action: "exit", side: st.side, shares: p.shares,
                            price: None, boundary: "session_close", synthetic: false, stop: None, limit: None,
                            attached: false, lifetime: Some((decision, None)),
                        });
                    }
                }
            }
            export.completed_cash = cash;
            export.positions = pos.active.iter().filter_map(|&k| {
                let (si, j) = (k / n_sym, k % n_sym);
                let st = &spec.strategies[si];
                if st.tracker { return None; }
                let p = pos[k].as_ref().unwrap();
                let without_bar = !cx.orders_has_bar(&local, t, j);
                Some((si, j, p.side_of(st) * p.shares, p.entry_row, p.fill_price, without_bar))
            }).collect();
            // [PY] driver.py the Orders seed at the same completed boundary, trackers included
            export.seed = pos.active.iter().map(|&k| {
                let (si, j) = (k / n_sym, k % n_sym);
                let st = &spec.strategies[si];
                let p = pos[k].as_ref().unwrap();
                let (mae, mfe) = if spec.track_excursions { (p.excursions[0], p.excursions[1]) } else { (f64::NAN, f64::NAN) };
                // [PY] fill_price is the raw fill under rt_fillprice_pre_fee (spec.py refuses the other setting);
                // roll_accrued_open is the signed cash flow, the core keeps the cost
                // [PY] a target slot never sets raw_entry_open (NaN: left out of the seed)
                let raw_entry = if p.tside != 0.0 { p.seed_raw } else { p.raw_fill };
                let level = |family: usize, value: f64| if cx.prev_exit_on[family] { value } else { f64::NAN };
                // the level a clock froze for the period of the completed row (a stale one is set again anyway)
                let keys = t.checked_sub(1).and_then(|row| frozen_level_keys(&cx, si, j, &plan, row));
                let rests = resting_exit_ids(st).map(|id| id.is_some());
                let (stop_kept, limit_kept) = keys.map_or((false, false),
                    |k| (rests[0] && k.0 == p.level_day.0, rests[1] && k.1 == p.level_day.1));
                let kept = |on: bool, value: f64| if on { value } else { f64::NAN };
                let values = [p.entry_qty, p.exit_num, p.bars_held, p.raw_fill,
                    p.marks[0], p.marks[1], p.marks[2], p.marks[3], mae, mfe, p.entry_commission, raw_entry,
                    p.allocation_basis.max(0.0), p.fraction_basis.max(0.0), p.funding,
                    0.0 - p.roll_costs, p.dividends, p.margin_unit,
                    p.target_shares, if p.target_shares > 0.0 { 1.0 } else { 0.0 },
                    // [PY] entry_qty_price_open: the price a QtyPrice: OrderPrice entry was sized at, NaN otherwise
                    if st.order_price_explicit { p.anchor } else { f64::NAN },
                    // only in a run that reads them (NaN: left out of the seed)
                    if cx.trade_values_on() { p.entry_trade_value } else { f64::NAN },
                    level(0, p.prev_exit[0]), level(1, p.prev_exit[1]),
                    level(0, p.prev_exit_row[0] as f64), level(1, p.prev_exit_row[1] as f64),
                    kept(stop_kept, p.levels.0.unwrap_or(f64::NAN)), kept(stop_kept, p.level_qty.0),
                    kept(limit_kept, p.levels.1.unwrap_or(f64::NAN)), kept(limit_kept, p.level_qty.1)];
                (si, j, p.side_of(st) * p.shares, p.entry_row, p.fill_price, p.entry_kind, values)
            }).collect();
            export.commission_paid = cum_comm.clone();
            export.analytic_carry = cx.carry.borrow().clone();
            if let Some(book) = target_book.as_ref() {
                (export.target_lots, export.prior_targets, export.working_orders) = book.orders_seed(&cx, &pos);
            }
        }
        cx.close_cash.set(cash);
        if spec.volume_spill { cx.entry_consumed.borrow_mut().fill(0.0); }
        if spec.exit_volume_participation > 0.0 { cx.exit_consumed.borrow_mut().fill(0.0); }
        // [PY] _runtime_net_previous: separate cash and tracker curves already include their fees and carry; a shared
        // real strategy's own basis is its net equity with its carry (D1 543, as the net curve and RealTest's S.Equity)
        if own_basis_on {
            let carry = cx.carry.borrow();
            for (si, st) in spec.strategies.iter().enumerate() {
                own_prev[si] = if spec.shared_cash && !st.tracker { prev_gross[si] - cum_comm[si] + carry[si] }
                    else { prev_gross[si] };
            }
        }
        // Balance interest belongs to the previous close, before splits, actions and fills. It posts for the night
        // after that close, so the prior-close book a target decision reads is the cash before it.
        let decision_close_cash = cash;
        if let Some(book) = target_book.as_mut() { book.snapshot_strategy_cash(&cx); }
        if let Some(interest) = &spec.balance_interest {
            // (a dry-run open reads nothing of the next row: no interest for the night after the decision close)
            if interest.years[t] > 0.0 && !dry {
                balance_interest(&cx, &pos, &mut cash, interest, t)?;
            }
        }
        if cx.keep_snapshots && t > 0 {
            // Nothing of row t has happened yet: this is the book at the close of row t - 1, including the orders
            // whose life ended with that bar (a daily order still counts at its day's last close).
            let positions = pos.active.iter().map(|&k| position_item(&cx, k, pos[k].as_ref().unwrap())).collect();
            // in (strategy, symbol) order, equal cells in insertion order (as insert_order places them)
            let items: Vec<AggItem> = pending.iter().chain(last_dead.iter())
                .map(|o| order_item(&cx, o.strategy, o.symbol, o.shares, o.anchor, prev_close_equity)).collect();
            let mut order: Vec<usize> = (0..items.len()).collect();
            order.sort_by_key(|&n| (items[n].strategy, items[n].symbol));
            let view = AggView { positions, orders: order.into_iter().map(|n| items[n]).collect(), snapshot: true,
                                 ..AggView::default() };
            let mut ring = cx.snapshots.borrow_mut();
            ring.push_back((t - 1, Rc::new(view)));
            if ring.len() > cx.snapshot_rows { ring.pop_front(); }  // [PY] book_snapshots keeps 65 closes
        }
        if let Some(book) = target_book.as_mut() { book.snapshot_positions(&cx, &pos); }
        // [PY] the prior-close copies of the since-entry watermarks, taken before the bar's splits
        cx.marks_live.set(false);
        if marks_on {
            for k in pos.open_slots() {
                let p = pos.get_mut(k).unwrap();
                p.marks_prev = p.marks;
                p.excursions_prev = p.excursions;
            }
        }
        // (the synthetic bar of a dry-run open has no corporate actions, rolls or owner flows)
        if let Some(id) = spec.split_node.filter(|_| !dry) {
            for j in 0..n_sym {
                let i = local.at(j, t);
                if i == usize::MAX { continue; }
                let ratio = cx.cols[j][&id].at(i);
                if !ratio.is_finite() || ratio == 0.0 || ratio == 1.0 { continue; }
                mark[j] /= ratio;
                // the target book's valuation marks follow the split, as `mark` above
                if let Some(book) = target_book.as_mut() { book.split_marks(j, ratio); }
                for si in 0..s_count {
                    if let Some(book) = target_book.as_mut().filter(|book| book.is_target[si]) {
                        // [PY] TargetState.adjust_split: the lots follow the canonical shares
                        book.split_lots(si * n_sym + j, ratio);
                    }
                    if let Some(p) = pos.get_mut(si * n_sym + j) {
                        p.shares *= ratio;
                        p.entry_qty *= ratio;
                        p.target_shares *= ratio;
                        p.fill_price /= ratio;
                        p.raw_fill /= ratio;
                        p.anchor /= ratio;
                        p.levels.0 = p.levels.0.map(|x| x / ratio);
                        p.levels.1 = p.levels.1.map(|x| x / ratio);
                        // [PY] a finite watermark and its prior-close copy are prices
                        for m in 0..4 {
                            if p.marks[m].is_finite() { p.marks[m] /= ratio; p.marks_prev[m] /= ratio; }
                        }
                    }
                }
                for order in pending.iter_mut().filter(|o| o.symbol == j) {
                    order.shares *= ratio;
                    order.anchor /= ratio;
                    order.raw_anchor /= ratio;
                    order.limit_extra /= ratio;
                    order.min_order_px /= ratio;
                    // Row 36 ([PY] pend_entry_stop_px / ratio): a stop-limit's stop leg is a price too
                    if let Some(stop) = order.stop_limit.as_mut() { *stop /= ratio; }
                }
            }
        }
        // (a dry-run open skips the split above: the book stays in the previous row's units)
        if !dry { cx.units_row.set(t); }
        // [PY] kernel _valuation_rows comes after the bar's splits (a carried mark is in the new units)
        if let Some(book) = target_book.as_mut() { book.begin_bar(&cx, &local, t); }
        for &k in &held_list {
            held_prev_close[k] = false;
        }
        held_list = pos.open_slots();
        for &k in &held_list {
            held_prev_close[k] = true;
        }
        for &k in &exited_list {
            exited_this_bar[k] = false;
        }
        exited_list.clear();
        pending.retain(|o| o.expiry_row > t);
        if t > 0 && !spec.session_ids.is_empty() && spec.session_ids[t] != spec.session_ids[t - 1] {
            // F2 ([PY] driver.py entry_day_rest): the first bar of a later session cancels the unscheduled Day
            // entry orders before they can fill
            pending.retain(|o| { let st = &spec.strategies[o.strategy]; st.scheduled || !st.day_order });
        }
        loss_latch.begin_row(&cx, t, prev_close_equity, &mut pending);
        for (gi, group) in spec.stats_groups.iter().enumerate() {
            if group.max_entries_available.is_none() && group.max_entries_formula.is_none() { continue; }
            let daily = spec.strategies[group.members[0]].daily;
            let reset = match &group.budget_owner {
                // [PY] driver.py group_entry_counts: the owner period of each row, a late decision row's being the
                // period it decides (strategy_clock.entry_budget_owner_rows, D17/Q6)
                Some(owner) => owner[t] >= 0 && (t == 0 || owner[t] != owner[t - 1]),
                None => !daily || t == 0 || plan.day_of_row[t] != plan.day_of_row[t - 1],
            };
            if reset {
                budgets[gi] = EntryBudget::default();
            }
        }
        for k in pos.open_slots() {
            if let Some(p) = pos.get_mut(k) {
                let (si, j) = (k / n_sym, k % n_sym);
                p.bars_prev = p.bars_held;
                p.exit_num_open = p.exit_num;
                if held_due(si, j, t) {
                    p.bars_held += 1.0;
                }
            }
        }
        // E7: the previous close's book, before the ex-date credits and the open (a NextOpen decision sizes from it)
        if let Some(book) = target_book.as_mut() { book.snapshot(&cx, &pos, decision_close_cash, &realized, &cum_comm); }
        let mut deferred_booked = vec![false; spec.orders_step_inputs.as_ref()
            .and_then(|inputs| inputs.deferred_exits.get(&t)).map_or(0, Vec::len)];
        let mut deferred_rescaled: HashMap<usize, f64> = HashMap::new();
        deferred_exits(&cx, t, &local, &mut pos, false, &mut deferred_booked, &mut deferred_rescaled, &bars_asof,
            (&mut exited_this_bar, &mut exited_list), &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
        // Ex-date entitlement is the position held at bar start, including open-phase exits.
        if let Some(id) = spec.dividend_node.filter(|_| !dry) {
            for k in pos.open_slots() {
                let (si, j) = (k / n_sym, k % n_sym);
                let st = &spec.strategies[si];
                let i = local.at(j, t);
                if st.ignore_dividends || i == usize::MAX { continue; }
                let dividend = cx.cols[j][&id].at(i);
                if !dividend.is_finite() || dividend == 0.0 { continue; }
                let p = pos[k].as_ref().unwrap();
                // E7 ([PY] kernel _eside): a target slot's own side; its FIFO lots carry the dividend to its episodes
                let side = p.side_of(st);
                let amount = p.shares * dividend * side * cx.pv(j);
                dividend_events.push((t, si, amount));
                match target_book.as_mut().filter(|book| book.is_target[si]) {
                    Some(book) => book.accrue_dividend(k, dividend, cx.pv(j)),
                    None => pos.get_mut(k).unwrap().dividends += amount,
                }
                cx.carry.borrow_mut()[si] += amount;
                if !st.tracker {
                    cash += amount;
                    cx.account_postings.set(cx.account_postings.get() + amount);
                    cx.cash_delta(si, amount, cash);
                    cx.account_event_on(si as i64, j as i64, "dividend", amount, amount, 0.0, "free_cash", Some(side));
                }
            }
        }
        if roll_on && !dry {
            let mut cells = vec![Vec::new(); s_count];
            let mut amounts = vec![0.0; s_count];
            for &k in &pos.active {
                let (si,j) = (k/n_sym,k%n_sym);
                let i = local.at(j,t);
                if i == usize::MAX { continue; }
                let p = pos[k].as_ref().unwrap();
                let st = &spec.strategies[si];
                let amount = if let Some(id) = cx.roll_nodes[si] {
                    if spec.roll_event_node.is_none_or(|event| cx.cols[j][&event].at(i) == 0.0 || !cx.cols[j][&event].at(i).is_finite()) { continue; }
                    let prior = (0..i).rev().find(|&b| symbols[j].execution().c(b).is_finite()
                        && cx.session(si,j).map_or(!(st.daily || st.weekly) || owner_plan(st).is_decision[local.first[j] + b], |plan| plan.decision[local.first[j] + b]))
                        .ok_or("RollCost requires a completed strategy formula bar before the roll event")?;
                    let ctx = PosCtx { shares:p.shares.abs(), fill_price:p.fill_price,
                        fill_value:(p.shares*p.fill_price*cx.pv_in(j, p)).abs(),
                        bars_held:bars_asof(p,si,j,local.first[j] + prior), side:p.side_of(st), ..PosCtx::default() };
                    let value = cx.eval(si,j,id,Some(prior),&ctx,&pos)?;
                    if !value.is_finite() { return Err(format!("{}: RollCost must evaluate to a finite dollar amount",st.name)); }
                    -value * cx.rate(j)
                } else if let Some(id) = spec.roll_cost_node {
                    let cost = cx.cols[j][&id].at(i);
                    if !cost.is_finite() || cost == 0.0 { continue; }
                    let basis = cost*p.shares*cx.pv(j)*if spec.roll_cost_absolute {1.0} else {spec.roll_scale};
                    // a target slot on its own side ([PY] kernel _eside)
                    if spec.roll_cost_absolute { -basis.abs() } else { -basis*p.side_of(st) }
                } else { continue; };
                if !amount.is_finite() || amount == 0.0 { continue; }
                cells[si].push((k,amount)); amounts[si]+=amount;
            }
            for si in 0..s_count {
                if !amounts[si].is_finite() {
                    if cx.roll_nodes[si].is_some() { return Err("RollCost must evaluate to a finite total dollar amount".into()); }
                    continue;
                }
                for &(k,amount) in &cells[si] {
                    // (a target slot's roll stays out of its episodes; its Pos fields do not follow FIFO reductions)
                    if (spec.attribute_roll_per_trade || cx.roll_nodes[si].is_some())
                        && !target_book.as_ref().is_some_and(|book| book.is_target[si]) {
                        pos.get_mut(k).unwrap().roll_costs -= amount;
                    }
                    if !spec.strategies[si].tracker { cx.account_event(si as i64,(k%n_sym) as i64,"roll_cost",amount,amount,0.0,"free_cash"); }
                }
                roll_totals[si] -= amounts[si];
                cx.carry.borrow_mut()[si] += amounts[si];
                if !spec.strategies[si].tracker {
                    cash+=amounts[si];
                    cx.account_postings.set(cx.account_postings.get() + amounts[si]);
                    cx.cash_delta(si,amounts[si],cash);
                }
            }
        }
        // Maintenance reductions are queued at the prior close, then execute at the next available open.
        if maintenance_on && spec.maintenance_action_mode == "schedule_conservative" {
            let mut gave_up = false;
            for k in 0..maintenance_pending.len() {
                if !maintenance_pending[k] { continue; }
                let (si,j) = (k/n_sym,k%n_sym);
                // G3: a cell waits on every row without an open, past the symbol's last row too (an unknown ending is
                // held, Q5; the engine cannot know no later bar comes); a known delisting settles and clears it
                if pos[k].is_none() { maintenance_pending[k]=false; maintenance_attempts[k]=0; continue; }
                let i=local.at(j,t);
                if i == usize::MAX || !symbols[j].execution().o(i).is_finite() || symbols[j].execution().o(i) <= 0.0 { continue; }
                if maintenance_attempts[k] >= spec.maintenance_max_attempts {
                    maintenance_pending[k]=false; gave_up=true; continue;
                }
                maintenance_attempts[k]+=1;
                let raw=symbols[j].execution().o(i);
                if let Some(book) = target_book.as_mut().filter(|book| book.is_target[si]) {
                    // [PY] _process_target_liquidation(..., "maintenance_liquidation"): the slot's lots at the open
                    let mut money = target::Money { cash: &mut cash, realized: &mut realized, cum_comm: &mut cum_comm,
                        exited: &mut exited_this_bar, exited_list: &mut exited_list };
                    book.maintenance_liquidate(&cx, &mut pos, &mut money, &local, t, si, j, raw)?;
                } else {
                    let px=cx.exec_price(si,j,i,raw,true,OPEN_COST,OPEN_COST,&pos)?;
                    let bars=bars_asof(pos[k].as_ref().unwrap(),si,j,t);
                    close(&cx,&mut pos,k,t,Some(i),raw,px,Quote(Some(i),Some(i),OPEN_COST,OPEN_COST),"maintenance_liquidation","open",bars,1.0,&mut trades,&mut cash,&mut realized,&mut cum_comm)?;
                }
                if pos[k].is_none() {
                    maintenance_pending[k]=false; maintenance_attempts[k]=0;
                    // [PY] _close_position marks a full maintenance close as this bar's exit (mark_exited): no
                    // same-bar re-entry of the cell, and the symbol makes the bar's re-entry pass due (a target
                    // liquidation marks its own)
                    if !target_book.as_ref().is_some_and(|book| book.is_target[si]) { exited_this_bar[k]=true; exited_list.push(k); }
                }
                else if maintenance_attempts[k]>=spec.maintenance_max_attempts { maintenance_pending[k]=false; gave_up=true; }
            }
            if gave_up && !maintenance_pending.iter().any(|&v|v) {maintenance_terminal_status=Some("max_attempts_exhausted");}
            cx.maintenance_blocked.set(maintenance_terminal_status.is_some() || maintenance_pending.iter().any(|&v|v));
        }
        // Row 22 [PY] driver.py owner flows, after the dividends, rolls and queued maintenance closes: each owner's FeesList
        // (P&L) and CashList (a deposit or withdrawal) amount joins its equity and the account cash before the open's fills.
        while !dry && owner_flow_at < spec.owner_flows.len() && spec.owner_flows[owner_flow_at].0 <= t {
            let (_, si, fee, flow) = spec.owner_flows[owner_flow_at];
            owner_flow_at += 1;
            let amount = fee + flow;
            if amount == 0.0 && fee == 0.0 { continue; }
            cx.owner_carry.borrow_mut()[si] += amount;
            loss_latch.reference += flow;
            cash += amount;
            cx.account_postings.set(cx.account_postings.get() + amount);
            cx.cash_delta(si, amount, cash);
            if fee != 0.0 { cx.account_event(si as i64, -1, "external_fee", fee, fee, 0.0, "free_cash"); }
            if flow != 0.0 { cx.account_event(si as i64, -1, "external_flow", flow, 0.0, 0.0, "free_cash"); }
        }
        // open exits: ExitRule at the next open (formula bar t-1)
        if cx.levels_read_book {
            let marks: Vec<f64> = (0..n_sym).map(|j| {
                let i = local.at(j, t);
                if i != usize::MAX && symbols[j].execution().o(i).is_finite() { symbols[j].execution().o(i) } else { mark[j] }
            }).collect();
            cx.phase_book.set(book_at(&cx, &pos, &marks, cash));
        }
        // missed_open_rows: no pre-open order went out, so a decided exit waits for the next open that is not named.
        // Only a NextOpen rule exit can get here: spec.py refuses a NextOpen ExitStop/ExitLimit in Orders mode (C17).
        // Lifting that refusal needs a queue separate from a NextClose rule's.
        let missed_open = spec.orders_step_inputs.as_ref().is_some_and(|inputs| inputs.missed_open.binary_search(&t).is_ok());
        if spec.flatten_rows.get(t) == Some(&2) && !missed_open && !spec.flatten_session_close {
            flatten_exits(&cx, t, &local, &bars_asof, &mut pos, &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
        }
        for k in pos.open_slots() {
            let Some(mut p) = pos[k].clone() else { continue };
            let (si, j) = (k / n_sym, k % n_sym);
            let st = &spec.strategies[si];
            // a session_close exit still pending when a new session has begun (no executable close after its
            // decision) is a market exit at this open, never held to the new session's close
            let carried = !st.tracker && p.session_close_decision.is_some_and(|d| close_session_ended(spec, d, t));
            if carried {
                let held = pos.get_mut(k).unwrap();
                (held.session_close_decision, held.exit_queued, held.open_due, held.queued_qty) = (None, true, true, 1.0);
                p = held.clone();
            }
            // flatten_exit session_close: a pending closing exit takes no open exit. A closing exit routed or carried
            // to an open (`open_due`) is due at the symbol's first open, and a queued exit fills at a window open,
            // whatever the strategy's exit time.
            if spec.flatten_session_close && p.session_close_decision.is_some() { continue; }
            let queued = carried || queued_at_open(st, &p) || (p.exit_queued && p.open_due)
                || (spec.flatten_session_close && p.exit_queued && !st.tracker && spec.flatten_rows.get(t) == Some(&2));
            let mut fire = queued;
            // [PY] bars_held_open: on a clock of its own the bar this exit fills in, else the prior close's counter
            let open_bars = cx.bars_at_next_fill(&p, si, j, t).unwrap_or(p.bars_prev);
            // a source row without the symbol's bar (a held unknown ending, Q5) has no formula bar
            let fbar = if let Some(plan) = cx.session(si, j) { plan.source(t).map(|r| local.at(j, r)).filter(|&b| b != usize::MAX) }
                else if t > 0 && local.at(j, t - 1) != usize::MAX
                && (st.weekly || st.daily || symbols[j].base.c(local.at(j, t - 1)).is_finite()) { Some(local.at(j, t - 1)) } else { None };
            let rule_due = cx.session(si, j).map_or_else(|| !(st.daily || st.weekly) || (t > 0 && owner_plan(st).is_decision[t - 1] && cx.decides(si, j, t - 1)),
                |plan| fbar.is_some() && plan.source(t).is_some_and(|r| cx.decides(si, j, r)));
            // [PY] allow_exit_rule_on_entry_bar=False (kernel _exit_rule_hit): no rule exit on the entry's fill bar
            if !fire && rule_due && (spec.allow_exit_rule_on_entry_bar || p.entry_row != t) {
                if let (Some(rule), true) = (field(st, "exit_rule"), st.exit_time == "next_open") {
                    let ctx = PosCtx { bars_held: open_bars, fill_price: p.fill_price, shares: p.shares,
                        fill_value: (p.shares * p.fill_price * cx.pv_in(j, &p)).abs(), is_exit: 1.0, side: st.side, ..PosCtx::default() };
                    let v = match fbar {
                        Some(b) => cx.with_snapshot(cx.first_row[j] + b, || cx.eval_position(si, j, rule, fbar, &ctx, &pos))?,
                        None => f64::NAN,
                    };
                    let runtime = cx.program.nodes[rule].position || cx.program.nodes[rule].portfolio;
                    if !v.is_finite() && runtime && fbar.is_some() {
                        cx.warnings.borrow_mut().push((si, j, t, v, 0));
                    }
                    // [PY] also evaluates a runtime rule on a previous bar without a close (a gap, or the rows after
                    // a held ending) and warns when it is not finite; such a bar does not fire here. On the scheduled
                    // clock path [PY] ANDs the rule with __strategy_clock_decision_<size> (expression_preparation:
                    // the symbol has a valid bar), which is 0 on that bar: no warning there.
                    if fbar.is_none() && runtime && !st.scheduled && cx.session(si, j).is_none() && t > 0
                        && local.at(j, t - 1) != usize::MAX {
                        let b = local.at(j, t - 1);
                        let missing = cx.with_snapshot(cx.first_row[j] + b, || cx.eval_position(si, j, rule, Some(b), &ctx, &pos))?;
                        if !missing.is_finite() { cx.warnings.borrow_mut().push((si, j, t, missing, 0)); }
                    }
                    fire = v.is_finite() && v != 0.0;
                }
            }
            // C17 [PY] kernel _open_exits: a next_open ExitStop / ExitLimit sets its level on the previous bar, is
            // tested against that bar's close and fills at this open, stop before limit before the rule. Row 34 [PY]
            // _next_open_exit_formula_bar: on a scheduled plan the level reads the NextOpen rule's formula bar (the
            // decision row whose next execution row is this one, next_open_source_rows), on no other row.
            let level_bar = if queued || !(st.exit_stop_at == 3 || st.exit_limit_at == 3) { None }
                else if cx.session(si, j).is_some() { fbar }
                else if st.daily && !(t > 0 && owner_plan(st).is_decision[t - 1]) { None }
                else { Some(local.at(j, t)).filter(|&i| i != usize::MAX).and_then(|i| cx.bar_before(si, j, i)) };
            if let Some(fb) = level_bar {
                let i = local.at(j, t);
                let open = if i != usize::MAX { symbols[j].execution().o(i) } else { f64::NAN };
                let qualify = symbols[j].execution().c(fb) / cx.split_r(j, Some(cx.first_row[j] + fb));
                if open.is_finite() && open > 0.0 && qualify.is_finite() {
                    let mut ctx = PosCtx { bars_held: open_bars, fill_price: p.fill_price, shares: p.shares,
                        fill_value: (p.shares * p.fill_price * cx.pv_in(j, &p)).abs(), is_exit: 1.0, side: st.side,
                        ..PosCtx::default() };
                    if cx.levels_read_book { Ctx::book_exposure(cx.phase_book.get(), &mut ctx); }
                    let limit = if st.exit_limit_at == 3 {
                        cx.resting_level(k, 1, st.ids.exit_limit, Some(fb), i, t, &ctx, &mut pos)?
                    } else { None };
                    let stop = if st.exit_stop_at == 3 {
                        cx.resting_level(k, 0, st.ids.exit_stop, Some(fb), i, t, &ctx, &mut pos)?
                    } else { None };
                    let hit = if stop.is_some_and(|s| reaches("stop", -st.side, qualify, s)) { Some(("stop", STOP_COST)) }
                        else if limit.is_some_and(|l| reaches("limit", -st.side, qualify, l)) { Some(("limit", LIMIT_COST)) }
                        else { None };
                    if let Some((kind, cost)) = hit {
                        let qty = cx.exit_qty(k, kind, Some(fb), &ctx, &pos)?;
                        if qty > 0.0 {
                            // [PY] _eval_open_target_exits fill_route_ -1: _compute_fill_price infers the level's
                            // own route (StopSlip / LimitSlip), read on the fill bar (the prior bar after a NextClose
                            // entry); a native-compounded stop takes generic Slippage (-2)
                            let slot = if spec.rt_compounded_metadata && kind == "stop" { GENERIC_SLIP } else { cost };
                            let cost_bar = cx.bar_before(si, j, i);
                            let slip_bar = if st.entry_time == "next_close" { cost_bar } else { Some(i) };
                            let px = cx.exec_price_at(si, j, slip_bar, Some(i), open, open, true, cost, slot, &pos)?;
                            let bars = bars_asof(pos[k].as_ref().unwrap(), si, j, t);
                            close(&cx, &mut pos, k, t, cost_bar, open, px, Quote(slip_bar, Some(i), cost, slot), kind, "open",
                                  bars, qty, &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
                        }
                        // [PY] _open_exits: the qualified level takes the bar's exit kind, so a zero ExitQty also
                        // skips the ExitRule on this bar
                        continue;
                    }
                }
            }
            if !fire {
                continue;
            }
            let ctx = PosCtx { bars_held: open_bars, fill_price: p.fill_price, shares: p.shares,
                fill_value: (p.shares * p.fill_price * cx.pv_in(j, &p)).abs(), side: st.side, ..PosCtx::default() };
            let qty = if p.exit_queued { p.queued_qty } else { cx.exit_qty(k, "market", fbar, &ctx, &pos)? };
            if qty <= 0.0 { pos.get_mut(k).unwrap().exit_queued = false; continue; }
            // A position whose full market exit at this open was decided at a close is out of that close's book
            // (RealTest: exits first, then entries; S.Positions = PositionSum(Not(exit rule))), whether or not the
            // open fills it (exit participation, a zero-volume or missing bar): the book a decision-close formula
            // reads (MaxNewPos, EntrySetup, a later exit rule) never depends on a fill after that close. Exit rules
            // evaluated later in this pass (later strategies/symbols) see it gone, as do this bar's entry formulas.
            // The decision close is the rule's formula bar (older than t - 1 on a scheduled clock); a queued exit
            // (decided at an earlier open without a price) is not amended. [PY] amends only after a full fill
            // (KNOWN_BUGS MaxNewPos-Book-1). At a named open the order was never sent: the book is not amended.
            if cx.keep_snapshots && !queued && !missed_open
                && (qty >= 1.0 || drop_dust(p.shares - p.shares * qty, p.shares) == 0.0) {
                if let Some(b) = fbar {
                    let decision = cx.first_row[j] + b;
                    let mut ring = cx.snapshots.borrow_mut();
                    if let Some((_, view)) = ring.iter_mut().rev().find(|(row, _)| *row == decision) {
                        let view = Rc::make_mut(view);
                        view.positions.retain(|it| !(it.strategy == si && it.symbol == j));
                        view.position_sum.set(None);
                    }
                }
            }
            let i = local.at(j, t);
            let open = if i != usize::MAX { symbols[j].execution().o(i) } else { f64::NAN };
            if missed_open || !open.is_finite() {
                pos.get_mut(k).unwrap().exit_queued = true;
                pos.get_mut(k).unwrap().queued_qty = qty;
                continue;
            }
            // open fills read their cost formulas on the previous bar ([PY] D:5918, D:9811)
            let cost_bar = cx.bar_before(si, j, i);
            let px = cx.exec_price_at(si, j, cost_bar, Some(i), open, open, true, OPEN_COST, OPEN_COST, &pos)?;
            let bars = bars_asof(pos[k].as_ref().unwrap(), si, j, t);
            let filled = trades.len();
            close(&cx, &mut pos, k, t, cost_bar, open, px, Quote(cost_bar, Some(i), OPEN_COST, OPEN_COST), "market", "open", bars, qty, &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
            if trades.len() > filled { if let Some(p) = pos.get_mut(k) { (p.exit_queued, p.open_due) = (false, false); } }
        }
        // [PY] the open-phase update: the held positions' highs and lows take this bar's (read live from the close
        // phase on; the open and intrabar formulas read the prior close's)
        if marks_on { update_marks(&cx, &mut pos, &local, t, false); }
        // S.Alloc of this bar (the previous close), set after the open exits: until then the maintenance
        // liquidations, roll costs and open exits read the previous bar's ([PY] driver.py eq_base_* after
        // _eval_open_target_exits, kernel A_EQ_BASE / SF_EQ_BASE in _open_context after _open_exits)
        // E1 ([PY] driver.py eq_base_combined / eq_base_strat, _alloc_basis_values): the account, or the strategy's
        // own basis (a tracker's gross equity; an allocation basis times its scale), also its sizing equity
        // E1b: capital sizing sizes from the effective capital of both (an allocation basis is refused with it)
        let eq_base = if cx.cap_on { effective_capital(spec, prev_close_equity) } else { prev_close_equity };
        {
            let capital_strat = cx.cap_on.then(|| effective_capital_strategies(spec, &prev_gross));
            let mut allocation = cx.allocation.borrow_mut();
            for si in 0..s_count {
                let st = &spec.strategies[si];
                allocation[si] = if st.combined_sizing && !st.tracker { eq_base } else {
                    match st.alloc_basis {
                        1 => prev_close_equity * st.alloc_scale,
                        2 => (own_prev[si] + st.native_offset) * st.alloc_scale,
                        3 => (st.initial_capital + st.native_offset) * st.alloc_scale,
                        _ => capital_strat.as_ref().map_or(prev_gross[si], |values| values[si]),
                    }
                };
            }
            allocation[s_count] = eq_base;
        }
        // E7 ([PY] kernel _bar): target mode's NextOpen decisions fill before the allocation
        if let Some(book) = target_book.as_mut() {
            let mut money = target::Money { cash: &mut cash, realized: &mut realized, cum_comm: &mut cum_comm,
                exited: &mut exited_this_bar, exited_list: &mut exited_list };
            book.boundary(&cx, &mut pos, &mut money, &local, t, target::NEXT_OPEN)?;
        }
        lap(0, &mut clock);
        // allocation and fills ("main"), intrabar exits, then the re-entry pass when something exited intrabar
        open_marks_buf.copy_from_slice(&mark);
        // A3: the decision close's marks (before this bar's open), for the decision-time caps.
        close_marks_buf.copy_from_slice(&mark);
        // A supplied Daily source publishes its opening mark at its open event;
        // intervening fine rows carry that mark until the real Daily close.
        for &j in &coarse_symbols {
            let i = local.at(j, t);
            if i != usize::MAX && symbols[j].execution().o(i).is_finite() { mark[j] = symbols[j].execution().o(i); }
        }
        for j in 0..n_sym {
            let i = local.at(j, t);
            if i != usize::MAX && symbols[j].execution().o(i).is_finite() { open_marks_buf[j] = symbols[j].execution().o(i); }
        }
        marks_buf.clear();
        for &k in &pos.active {
            let p = pos[k].as_ref().unwrap();
            let value = p.side_of(&spec.strategies[k / n_sym]) * p.shares * cx.worth(k % n_sym, p, open_marks_buf[k % n_sym]) * cx.pv_term(k % n_sym);
            marks_buf.push((k, if value.is_nan() || spec.strategies[k / n_sym].tracker { 0.0 } else { value }));
        }
        let eq_mtm = cash + account_marks(&cx, &marks_buf);
        // Fill-time buying power keeps the executable open equity; the decision-time caps read the decision close
        // (equity and marks before this bar's next-open exits and their costs; the open on the first bar), as
        // Python's _decision_cap_equity and _exp_px.
        cx.open_equity.set(eq_mtm);
        // 66d [PY] new_exposure_blocked at the open equity, before the allocation and its pending fills (the second
        // [PY] point, after the latent fills and the NextOpen target batch, reads the same book here)
        if cx.cap_on && target_book.is_some() && !(eq_mtm > 0.0) {
            return Err("capital sizing with a nonpositive account equity in target mode is not supported yet".into());
        }
        cx.ruin_check(t, eq_mtm, cash);
        let fill_marks: &[f64] = &open_marks_buf;
        if cx.levels_read_book { cx.bar_open_marks.replace(open_marks_buf.clone()); }
        let (eq_mtm, open_marks): (f64, &[f64]) = if t > spec.start_row { (prev_close_equity, &close_marks_buf) } else { (eq_mtm, &open_marks_buf) };
        if cx.sequential_caps {
            cx.exposure_marks.replace(open_marks.to_vec());
            cx.exited_exposure.set([0.0; 2]);
        } else if cx.fill_caps {
            cx.exposure_marks.replace(open_marks.to_vec());
        }
        // [PY] _decision_cap_equity: the caps and exposure reads divide by the decision equity's sizing capital
        let eq_mtm = if cx.cap_on { effective_capital(spec, eq_mtm) } else { eq_mtm };
        cx.bp_long_offset.set(0.0);
        if cx.exposure_caps_on {
            // A3: quantity x the decision-close mark, whatever QtyPrice says. NumPy's pairwise sums over the real
            // rows' dense cells, as kernel._mark_sums groups them.
            exp_sides_buf[0].clear();
            exp_sides_buf[1].clear();
            long_at_open_buf.clear();
            for &k in &pos.active {
                let st = &spec.strategies[k / n_sym];
                if st.tracker { continue; }
                let p = pos[k].as_ref().unwrap();
                let cell = real_row_of[k / n_sym] * n_sym + k % n_sym;
                let value = p.shares * open_marks[k % n_sym] * cx.pv(k % n_sym);
                let side = p.side_of(st);
                if value.is_finite() && value != 0.0 { exp_sides_buf[(side < 0.0) as usize].push((cell, value)); }
                let at_open = p.shares * fill_marks[k % n_sym] * cx.pv(k % n_sym);
                if side > 0.0 && at_open.is_finite() && at_open != 0.0 { long_at_open_buf.push((cell, at_open)); }
            }
            let cells = real_rows_count * n_sym;
            let values = [numpy_sum_sparse(cells, &exp_sides_buf[0]), numpy_sum_sparse(cells, &exp_sides_buf[1])];
            cx.event_exposure.set(values);
            if cx.bp_lev.is_some() && t > spec.start_row {
                cx.bp_long_offset.set(numpy_sum_sparse(cells, &long_at_open_buf) - values[0]);
            }
        }
        cx.decision_equity_zero.set(eq_mtm == 0.0);
        let eq_mtm = if eq_mtm == 0.0 { 1.0 } else { eq_mtm };
        { let [long, short] = cx.event_exposure.get(); cx.open_book.set([long, short, eq_mtm]); }
        lap(1, &mut clock);
        let mut transient: Vec<Order> = Vec::new();
        let mut deferred: Vec<Order> = Vec::new();
        let mut numeric_caps: Option<NumericCapBook> = None;
        // Runtime EntrySetup reads the pre-allocation book once for this row, before any strategy fills
        // (driver.py:16055-16189). Static historical operands still read their own formula row.
        // The row's candidates are expanded from compressed SoA SymCands into row_candidates, then filtered in place.
        row_candidates.clear();
        let expand_cand = |ju: usize, k: u32| -> Cand {
            let ku = k as usize;
            let c = &sym_cands[ju];
            let si = c.strategy[ku] as usize;
            let layout = &entry_layouts[si];
            let ov = if layout.needs_overflow { c.overflow_at(k) } else { [f64::NAN; 2] };
            let entry: [f64; 4] = std::array::from_fn(|f| match layout.slot_of[f] {
                0 => c.val0.at(ku),
                1 => c.val1.at(ku),
                2 => ov[0],
                3 => ov[1],
                _ => layout.const_vals[f],
            });
            Cand { strategy: si, symbol: ju, src: c.src[ku] as usize, score: c.score.at(ku), entry }
        };
        match &row_refs {
            RowRefs::Compact(refs) => row_candidates.extend(
                refs[row_start[t]..row_start[t + 1]].iter().map(|rr| expand_cand(rr.sym as usize, rr.idx))
            ),
            RowRefs::Wide(refs) => row_candidates.extend(
                refs[row_start[t]..row_start[t + 1]].iter().map(|&(j, k)| expand_cand(j as usize, k))
            ),
        }
        if dry {
            if !dry_rows[t].is_empty() {
                // the dry-run open's orders on symbols without a bar on this row, in the rows' (strategy, symbol) order
                row_candidates.extend(dry_rows[t].iter().cloned());
                row_candidates.sort_by_key(|c| (c.strategy, c.symbol, c.src));
            }
            // A dry-run open holds no close entries: a ThisClose entry is decided at this row's close (W6), and the
            // sequential selector fills a NextClose entry at the close in this pass (the RealTest selector defers it).
            row_candidates.retain(|c| match spec.strategies[c.strategy].entry_time.as_str() {
                "this_close" => false,
                "next_close" => spec.realtest,
                _ => true,
            });
        }
        if !all_setup_static || any_runtime_setup_score {
            let mut kept = 0;
            for n in 0..row_candidates.len() {
                let c = &row_candidates[n];
                let (si, j, src) = (c.strategy, c.symbol, c.src);
                if !setup_static[si] {
                    let setup = spec.strategies[si].ids.entry_setup.unwrap();
                    let v = cx.with_snapshot(cx.entry_book_row(si, j, cx.first_row[j] + src)?,
                        || cx.eval(si, j, setup, Some(src), &PosCtx::default(), &pos))?;
                    if !v.is_finite() || v == 0.0 { continue; }
                    entry_signals[si] += 1;
                }
                if let Some(id) = runtime_setup_score[si] {
                    row_candidates[n].score = runtime_setup_score_at(&cx, si, j, src, id, &pos)?;
                }
                row_candidates.swap(kept, n);
                kept += 1;
            }
            row_candidates.truncate(kept);
        }
        // [PY] E2: a constant StrategyScore (Rust takes only those) is static, and a strategy without a candidate
        // no longer evaluates its score, so no strategy_score_eval warning arises here.
        // Refused-entry reports only: this row's candidates on a missing bar follow the real ones.
        let phantom_from = row_candidates.len();
        // (a dry-run open has no refused next-bar phantoms: each is a dry-run candidate above)
        if !phantom_rows.is_empty() && !dry {
            for c in &phantom_rows[t] {
                if !setup_static[c.strategy] {
                    let setup = spec.strategies[c.strategy].ids.entry_setup.unwrap();
                    let v = cx.with_snapshot(cx.entry_book_row(c.strategy, c.symbol, cx.first_row[c.symbol] + c.src)?,
                        || cx.eval(c.strategy, c.symbol, setup, Some(c.src), &PosCtx::default(), &pos))?;
                    if !v.is_finite() || v == 0.0 { continue; }
                }
                let mut c = c.clone();
                if let Some(id) = runtime_setup_score[c.strategy] {
                    c.score = runtime_setup_score_at(&cx, c.strategy, c.symbol, c.src, id, &pos)?;
                }
                row_candidates.push(c);
            }
        }
        if any_runtime_strategy_score { rank_strategies(&cx, &runtime_strategy_score, &row_candidates, &pos)?; }
        let candidates = &row_candidates;
        // [PY] driver.py _rt_next_open_exit_release_mask, static part (kernel _release_mask): a held position of a
        // close_release strategy (spec.py) whose ThisClose ExitRule fires at this close, on a bar with a complete
        // positive OHLC ([PY] valid_close_mask), not entered this bar, is no occupant for this bar's allocation passes
        // (MaxPositions, the same cell and symbol, opposite side, categories, StatsGroup counts and values,
        // MaxSymbolExposure), so the bar's ThisClose entries can take its slot; the account exposure keeps it. The
        // test mirrors the close exits below, so a released position exits before the deferred entries fill.
        // (a dry-run open stops before the close, whose entries alone take a released slot)
        let release: Option<Vec<bool>> = if close_release_on && !dry {
            let mut mask = vec![false; s_count * n_sym];
            let mut any = false;
            for &k in &pos.active {
                let (si, j) = (k / n_sym, k % n_sym);
                let st = &spec.strategies[si];
                if !st.close_release { continue; }
                let p = pos[k].as_ref().unwrap();
                let i = local.at(j, t);
                if p.entry_row == t || p.exit_queued || i == usize::MAX || !cx.decides(si, j, t) { continue; }
                let b = symbols[j].execution();
                if ![b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|v| v.is_finite() && *v > 0.0) { continue; }
                if cx.session(si, j).map_or(st.daily && !plan.is_decision[t], |p| !p.decision[t]) { continue; }
                let Some(rule) = field(st, "exit_rule") else { continue; };
                if coarse_symbols.contains(&j) {
                    return Err("a same-close slot release on a Daily-only coarse symbol is not supported yet".into());
                }
                let ctx = PosCtx { bars_held: bars_asof(p, si, j, t), fill_price: p.fill_price, shares: p.shares,
                    fill_value: (p.shares * p.fill_price * cx.pv_in(j, p)).abs(), is_exit: 1.0, side: st.side, ..PosCtx::default() };
                let v = cx.eval_position(si, j, rule, Some(i), &ctx, &pos)?;
                if !(v.is_finite() && v != 0.0) { continue; }
                // [PY] a refused exit keeps its slot (released only when the exit fills): the close exit below holds on
                // a bar without executable volume and refuses a price at or below zero; a price that cannot be
                // evaluated here keeps the release
                if !cx.volume_ok(si, j, i) || matches!(cx.event_block(j, Some(i), st.side, false), Ok(Some(_))) { continue; }
                let raw = b.c(i);
                let px = if spec.size_priced() {
                    cx.exec_price_sized(si, j, Some(i), Some(i), raw, raw, true, OPEN_COST, CLOSE_COST, p.shares, &pos)
                } else { cx.exec_price(si, j, i, raw, true, OPEN_COST, CLOSE_COST, &pos) };
                if px.is_ok_and(|px| cx.refuses_price(si, raw, px)) { continue; }
                mask[k] = true; any = true;
            }
            any.then_some(mask)
        } else { None };
        accepted_buf.clear();
        accepted_buf.resize(candidates.len(), false);
        let mut accepted = accepted_buf.as_mut_slice();
        // Wave S: the main pass sets the held positions' resting exit levels at the end of the open phase and an
        // intrabar or close entry's attached ones right after its fill
        let mut rest = Resting { opened: false, orders: Vec::new(),
                                 want_account: false, account: None };
        if qty_final_close {
            // Row 24 ([PY] _preclose_cash_by_strategy, after the main allocation, before its fills)
            *cx.preclose_cash.borrow_mut() = (0..s_count)
                .map(|si| if spec.shared_cash { cash } else { cx.strategy_cash.borrow()[si] }).collect();
        }
        allocate_and_fill(&cx, &candidates, &mut accepted, t, eq_base, &local, &mut pos, &held_prev_close,
            &exited_this_bar, None, &mut pending, &mut priority, &plan, &mut transient, &mut cash, &mut cum_comm,
            &open_marks, eq_mtm, &mut deferred, &mut budgets, None, &prev_gross, &mut numeric_caps, &mut scratch,
            Some(&mut rest), phantom_from, release.as_deref())?;
        if dry {
            // The dry-run open of row t (decided at row t - 1's close) is done: record, then put the book back.
            let base = (t - 1) * n_sym;
            ev_open[base..base + n_sym].fill(0.0);
            for &k in &pos.active {
                let st = &spec.strategies[k / n_sym];
                if !st.tracker { ev_open[base + k % n_sym] += pos[k].as_ref().unwrap().side_of(st) * pos[k].as_ref().unwrap().shares; }
            }
            let kept: DryKeep = dry_keep.take().unwrap();
            cx.dry_restore(kept.cx);
            pos.restore(kept.book);
            for &k in &held_list { held_prev_close[k] = false; }
            for &k in &kept.held_list { held_prev_close[k] = true; }
            for &k in &exited_list { exited_this_bar[k] = false; }
            for &k in &kept.exited_list { exited_this_bar[k] = true; }
            (held_list, exited_list) = (kept.held_list, kept.exited_list);
            (cash, pending, last_dead, realized, cum_comm, mark) =
                (kept.cash, kept.pending, kept.last_dead, kept.realized, kept.cum_comm, kept.mark);
            (budgets, priority, roll_totals, funding_totals) = (kept.budgets, kept.priority, kept.roll_totals, kept.funding_totals);
            trades.truncate(kept.trades);
            dividend_events.truncate(kept.dividends);
            maintenance.truncate(kept.maintenance);
            (maintenance_pending, maintenance_attempts, maintenance_terminal_status) =
                (kept.maintenance_pending, kept.maintenance_attempts, kept.maintenance_status);
            owner_flow_at = kept.owner_flow_at;
            (loss_latch.reference, loss_latch.latched) = kept.loss_latch;
            (own_prev, entry_signals) = (kept.own_prev, kept.entry_signals);
            if let (Some(book), Some(keep)) = (target_book.as_mut(), kept.target) { book.dry_restore(keep); }
            dry = false;
            dry_row.as_ref().unwrap().store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
            local.dry.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
            let (row, export) = cx.orders.as_ref().unwrap();
            row.set(usize::MAX);
            export.borrow_mut().events.clear();
            continue;
        }
        // [PY] after the main fill pass, before the intrabar exits: the positions it opened (at the open, intrabar
        // or, under the sequential selector, at the close) take this bar's high and low; later fills do not
        if marks_on { update_marks(&cx, &mut pos, &local, t, false); }
        if spec.track_excursions {
            // [PY] H.4 / kernel _excursions: every open trade's worst and best move from its execution fill to the
            // bar's low and high, once per bar after the main fill pass (a NaN never replaces; a non-positive fill
            // is skipped)
            for k in pos.open_slots() {
                let j = k % n_sym;
                let i = local.at(j, t);
                let side = spec.strategies[k / n_sym].side;
                let (h, l) = if i == usize::MAX { (f64::NAN, f64::NAN) } else { (symbols[j].execution().h(i), symbols[j].execution().l(i)) };
                let p = pos.get_mut(k).unwrap();
                let entry = cx.paid(j, p);
                if !(entry > 0.0) || p.opened_at_close(t) { continue; }
                let (worst, best) = if side > 0.0 { (l, h) } else { (h, l) };
                let pw = (worst / entry - 1.0) * side;
                let pb = (best / entry - 1.0) * side;
                if pw < p.excursions[0] { p.excursions[0] = pw; }
                if pb > p.excursions[1] { p.excursions[1] = pb; }
            }
        }
        if cx.cap_on && target_book.is_none() {
            // 66d [PY] the close-valuation new_exposure_blocked, after the main fill pass and before the intrabar exits:
            // it governs the pyramid adds, the re-entry pass and the close phase
            let items: Vec<(usize, f64)> = pos.active.iter().map(|&k| {
                let (si, j) = (k / n_sym, k % n_sym);
                let i = local.at(j, t);
                let close = if i != usize::MAX && symbols[j].execution().c(i).is_finite() { symbols[j].execution().c(i) } else { mark[j] };
                let p = pos[k].as_ref().unwrap();
                let value = p.side_of(&spec.strategies[si]) * p.shares * cx.worth(j, p, close) * cx.pv_term(j);
                (k, if value.is_nan() || spec.strategies[si].tracker { 0.0 } else { value })
            }).collect();
            cx.ruin_check(t, cash + account_marks(&cx, &items), cash);
        }
        lap(2, &mut clock);
        // (exited_list also holds the bar's maintenance closes)
        let stopped = intrabar_exits(&cx, t, &local, &mut pos, &mut exited_this_bar, &mut exited_list, rest,
            &coarse_symbols, &mark, &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
        // E7: target mode's NextClose, then ThisClose decisions fill at the close, after the bar's stop and limit exits
        // (they filled at the open or intrabar, before the close: their cash and book are known there). Sound rule,
        // Rust first: [PY] kernel _bar runs the close target batches before the intrabar exits (KNOWN_BUGS
        // Target-Close-Order-1).
        if let Some(book) = target_book.as_mut() {
            let mut money = target::Money { cash: &mut cash, realized: &mut realized, cum_comm: &mut cum_comm,
                exited: &mut exited_this_bar, exited_list: &mut exited_list };
            book.boundary(&cx, &mut pos, &mut money, &local, t, target::NEXT_CLOSE)?;
            book.boundary(&cx, &mut pos, &mut money, &local, t, target::THIS_CLOSE)?;
        }
        let any_exit = stopped || !exited_list.is_empty();
        // Adds use the already shifted setup, after intrabar exits, and fill at the close
        // without resetting the entry identity or holding clock (driver.py:17838-18230).
        if pyramiding {
            let _rates = cx.rates_of(t + 1);
            // Row 47 ([PY] driver.py pyramid block): the account's real book at this close's marks (after the bar's
            // fills and intrabar exits) and its equity, for the add's account caps, buying power and StatsGroup
            // percent caps; each add updates the book and the close's add commissions (`add_fee`)
            let add_book_on = !spec.stats_groups.is_empty() || spec.max_symbol_exposure.is_some() || cx.bp_lev.is_some()
                || spec.exposure_caps.iter().chain(&spec.account_caps).any(Option::is_some);
            let (mut add_book, mut add_eq, mut add_fee) = ([0.0f64; 2], 0.0f64, 0.0f64);
            if add_book_on {
                let _rates = cx.rates_seen();
                let close_at = |j: usize| {
                    let i = local.at(j, t);
                    if i != usize::MAX && symbols[j].execution().c(i).is_finite() { symbols[j].execution().c(i) } else { mark[j] }
                };
                let (mut sides, mut marks): ([Vec<(usize, f64)>; 2], Vec<(usize, f64)>) = ([Vec::new(), Vec::new()], Vec::new());
                for &k in &pos.active {
                    let st = &spec.strategies[k / n_sym];
                    if st.tracker { continue; }
                    let (p, j) = (pos[k].as_ref().unwrap(), k % n_sym);
                    let side = p.side_of(st);
                    let value = side * p.shares * close_at(j) * cx.pv(j);
                    if value.is_finite() && value != 0.0 { sides[(value < 0.0) as usize].push((real_row_of[k / n_sym] * n_sym + j, value)); }
                    let term = side * p.shares * cx.worth(j, p, close_at(j)) * cx.pv_term(j);
                    marks.push((k, if term.is_nan() { 0.0 } else { term }));
                }
                let cells = real_rows_count * n_sym;
                add_book = [numpy_sum_sparse(cells, &sides[0]), numpy_sum_sparse(cells, &sides[1])];
                add_eq = cash + account_marks(&cx, &marks);
                if !add_eq.is_finite() || add_eq == 0.0 { add_eq = cash.max(1.0); }
            }
            for si in 0..s_count {
                let st = &spec.strategies[si];
                if st.max_pyramid == 0 { continue; }
                if !st.tracker && cx.entry_gate.get().is_some() { continue; }
                for c in candidates[..phantom_from].iter().filter(|c| c.strategy == si) {
                    let j = c.symbol;
                    let k = si * n_sym + j;
                    let Some(p) = pos[k].as_ref() else { continue; };
                    // [PY] PYR-6: no add while an exit is queued or draining, or after an exit fired this bar
                    if p.entry_row == t || p.exit_queued || p.session_close_decision.is_some()
                        || p.exit_drain > 0.0 || p.exit_num != p.exit_num_open
                        || p.pyramid_level >= st.max_pyramid { continue; }
                    let i = local.at(j, t);
                    if i == usize::MAX || cx.event_block(j, Some(i), st.side, true)?.is_some() { continue; }
                    let raw = symbols[j].execution().c(i);
                    if !raw.is_finite() || raw <= 0.0 { continue; }
                    // R4.5 ([PY] _scheduled_order_price_anchor): under QtyPrice: OrderPrice a route slip formula reads
                    // the order price, the decision row's close in this bar's units (the add's close without one)
                    let anchor = if st.order_price_explicit {
                        let close = symbols[j].execution().c(c.src);
                        if close.is_finite() && close > 0.0 { close / cx.split_r(j, Some(cx.first_row[j] + c.src)) } else { raw }
                    } else { raw };
                    let px = cx.exec_price_at(si, j, Some(i), Some(i), raw, anchor, false, OPEN_COST, CLOSE_COST, &pos)?;
                    // [PY] a route formula's add estimate at or below zero warns nonpositive_fill_price
                    if !px.is_finite() || px <= 0.0 { cx.nonpositive(si, j, t, raw, px); continue; }
                    let q = cand_value(&cx, c, 2, &pos)?.unwrap_or(st.quantity);
                    if !q.is_finite() {
                        if cx.runtime_quantity[si] {
                            cx.warnings.borrow_mut().push((si, j, t, q, 1));
                        }
                        continue;
                    }
                    let basis = cx.allocation.borrow()[si];
                    // [PY] _compute_entry_shares: a long add clips to the buying power left (leverage: the open equity
                    // times the leverage less the close book's long value and this close's add commissions), else
                    // to the account cash unless negative free cash is allowed
                    let long_budget = if st.tracker || st.side <= 0.0 { None }
                        else if let Some(power) = cx.buying_power() { Some((power - (add_book[0] + add_fee)).max(0.0)) }
                        else if !spec.allow_negative_free_cash { Some(cash.max(0.0)) } else { None };
                    let size_add = |px: f64| -> Result<f64, String> {
                        let mut add = match st.qty_type.as_str() {
                            "percent" => (basis * q).max(0.0) / (raw * cx.pv(j)),
                            "shares" => q,
                            "money" | "value" => q / (raw * cx.pv(j)),
                            _ => unreachable!(),
                        };
                        let mut rounding_budget = None;
                        if let Some(budget) = long_budget {
                            // [PY] the sizing tail's cash clip: the cash left after an all-cash fill buys dust, no trade
                            let notional = px * cx.pv_clip(j);
                            add = drop_dust(add.min(budget / notional), add);
                            rounding_budget = Some((budget, notional));
                        }
                        if cx.quantity_constraints[si] {
                            // [PY] the add's QtyRound row is its entry signal's (the decision row)
                            add = cx.size_quantity(si, j, c.src, add, rounding_budget, &pos)?;
                        }
                        Ok(add)
                    };
                    // E8 ([PY] the add's volume cap): its share of the previous completed bar's volume; under spill
                    // (R4.2) what the symbol's earlier fills this bar left of it, and the add debits what it takes
                    let cap_add = |add: f64| if !st.tracker && spec.max_volume_participation > 0.0 && add.is_finite() && add > 0.0 {
                        let volume = cx.fill_volume_at(j, i);
                        let budget = if volume.is_finite() && volume > 0.0 { volume } else { 0.0 } * spec.max_volume_participation;
                        add.min(if spec.volume_spill { (budget - cx.entry_consumed.borrow()[j]).max(0.0) } else { budget })
                    } else { add };
                    // the add before its volume cap: MinOrder checks the whole add, as an entry
                    let mut whole = size_add(px)?;
                    let mut add = cap_add(whole);
                    if !add.is_finite() || add <= 0.0 { continue; }
                    // [PY] the add is priced again with its size (sqrt_impact) and sized again at that price
                    let mut px = px;
                    if spec.size_priced() {
                        let repriced = cx.exec_price_sized(si, j, Some(i), Some(i), raw, anchor, false, OPEN_COST, CLOSE_COST, add, &pos)?;
                        if repriced.is_finite() && (repriced - px).abs() > 1e-12 {
                            if cx.nonpositive(si, j, t, raw, repriced) { continue; }
                            px = repriced;
                            whole = size_add(px)?;
                            add = cap_add(whole);
                            if !add.is_finite() || add <= 0.0 { continue; }
                        }
                    }
                    // MinOrder: specs: an add is a market order decided at this close ([PY] the pyramid add's check),
                    // reported with the refused entries
                    if cx.below_exchange_minimum(j, i, whole, true, f64::NAN, raw) {
                        cx.fill_refuse(t, si, j, "below_exchange_minimum");
                        continue;
                    }
                    let quote = |shares: f64| {
                        let ctx = PosCtx { shares, fill_price: px, fill_value: shares * px * cx.pv(j), side: st.side, ..PosCtx::default() };
                        cx.commission(si, j, Some(c.src), &ctx, &pos)
                    };
                    if let Some(budget) = long_budget.filter(|_| cx.bp_lev.is_some()) {
                        // [PY] the leveraged add's principal and commission fit the budget its sizing used
                        let fee = quote(add)?;
                        if fee != 0.0 && budget - add * px * cx.pv_clip(j) < fee {
                            let pre_fee = add;
                            add = cash_clip_with_fee(add, budget, px, cx.pv_clip(j), cx.qty_step(si, j, c.src, &pos)?,
                                                     spec.qty_min, quote)?.0;
                            if add <= 0.0 { continue; }
                            if pre_fee == whole && cx.below_exchange_minimum(j, i, add, true, f64::NAN, raw) {
                                cx.fill_refuse(t, si, j, "below_exchange_minimum");
                                continue;
                            }
                        }
                    }
                    let add_value = st.side * add * px * cx.pv_seen(j);
                    if !st.tracker && add_book_on {
                        // [PY] the add's account exposure and dollar caps over the close book, then the symbol cap on
                        // the post-add value (PYR-4), at the add's execution price
                        let held: f64 = (0..s_count).filter(|&s2| !spec.strategies[s2].tracker)
                            .filter_map(|s2| pos[s2 * n_sym + j].as_ref().map(|p| p.side_of(&spec.strategies[s2]) * p.shares)).sum();
                        let symbol_value = (held + st.side * add) * px * cx.pv_seen(j);
                        if sequential_fill_label(spec, add_book[0], -add_book[1], add_value, add_eq, symbol_value).is_some() { continue; }
                    }
                    if let Some(book) = numeric_caps.as_ref() {
                        // [PY] _stats_group_cap_add_reason: an add counts as a position and a new entry of each group
                        let base = if st.combined_sizing { add_eq } else { let b = cx.allocation.borrow()[si]; if b != 0.0 { b } else { 1.0 } };
                        if let Some((cap, g)) = (0..spec.stats_groups.len()).filter(|&g| spec.stats_groups[g].members.contains(&si))
                            .find_map(|g| book.add_label(&spec.stats_groups[g], g, st.side, add * px * cx.pv_seen(j), base).map(|cap| (cap, g))) {
                            cx.refuse(t, si, j, REJ_CAPACITY, cap, g as i64);
                            continue;
                        }
                    }
                    let comm = quote(add)?;
                    let own_cash = if spec.shared_cash { cash } else { cx.strategy_cash.borrow()[si] };
                    // [PY] the add's cash check on the strategy's own bucket: under leverage the buying-power clip
                    // binds, not the cash; the account MinFreeCash floor applies with allow_negative_free_cash too
                    // (spec.py refuses capital sizing with pyramiding)
                    let (cost, floor) = (add * px * cx.pv(j) + comm, spec.min_free_cash);
                    if !st.tracker && cx.bp_lev.is_none() && cost > 0.0 && (!spec.allow_negative_free_cash || floor > 0.0)
                        && own_cash - cost < floor {
                        continue;
                    }
                    // R4.6 ([PY] _futures_margin_for): the add's FuturesMargin reads Shares as the pre-add holding in
                    // its formula row's units
                    let held = pos[k].as_ref().map_or(0.0, |p| p.shares.abs()) / cx.split_r(j, Some(cx.first_row[j] + c.src));
                    let unit = cx.margin(si, j, c.src, &pos, false, held, spec.strategies[si].side)?;
                    let p = pos.get_mut(k).unwrap();
                    let total = p.shares + add;
                    let weighted_unit = (p.shares * p.margin_unit + add * unit) / total;
                    if (p.margin_unit == 0.0) != (unit == 0.0) || (p.margin_unit != 0.0 && weighted_unit == 0.0) {
                        return Err("FuturesMargin add mixes principal fallback and collateral or cancels signed collateral; native behavior is unsettled".into());
                    }
                    p.margin_unit = weighted_unit;
                    p.rate = cx.blend(j, p, add, px);
                    p.fill_price = (p.shares * p.fill_price + add * px) / total;
                    p.raw_fill = (p.shares * p.raw_fill + add * raw) / total;
                    // Stored fractions retain their allocation denominator, while the
                    // reference quantity and default price follow the blended entry.
                    let new_price = if st.order_price_explicit { p.anchor } else { p.fill_price };
                    if p.fraction_basis > 0.0 { p.fraction = total * new_price * cx.pv_in(j, p) / p.fraction_basis; }
                    p.shares = total;
                    p.entry_qty = total;
                    p.entry_commission += comm;
                    p.pyramid_level += 1;
                    if spec.volume_spill && !st.tracker { cx.entry_consumed.borrow_mut()[j] += add.abs(); }
                    cum_comm[si] += comm; cx.own_commission.borrow_mut()[si] = cum_comm[si];
                    if let Some(book) = numeric_caps.as_mut() {
                        for g in 0..spec.stats_groups.len() {
                            if spec.stats_groups[g].members.contains(&si) {
                                book.positions[g] += 1; book.new_positions[g] += 1;
                                book.add_value(g, st.side, (add * px * cx.pv_seen(j)).abs());
                            }
                        }
                    }
                    if !st.tracker {
                        if add_value > 0.0 { add_book[0] += add_value; } else { add_book[1] += add_value; }
                        add_fee += comm;
                        if cx.exposure_caps_on {
                            let mut values = cx.event_exposure.get();
                            values[(st.side < 0.0) as usize] += add * px * cx.pv_seen(j);
                            cx.event_exposure.set(values);
                        }
                        // [PY] driver.py pyramid add: the principal, then the commission (two posts)
                        let principal = -st.side * add * px * cx.pv(j);
                        cash += principal;
                        cx.cash_delta(si, principal, cash);
                        cash -= comm;
                        cx.cash_delta(si, -comm, cash);
                        cx.paid_now(si, j, if cx.future(j) { -comm } else { principal - comm });
                        cx.account_event(si as i64, j as i64, "trade_principal", -st.side * add * px * cx.pv(j), 0.0, 0.0, "free_cash");
                        // [PY] a pyramid add posts no fee event for a zero commission
                        if spec.has_fees() && comm != 0.0 { cx.account_event(si as i64, j as i64, "fee", -comm, -comm, 0.0, "free_cash"); }
                    }
                }
            }
        }
        // (with refused entries also for a cell admitted and exited this bar, which [PY]'s pass reports)
        if any_exit && (accepted[..phantom_from].iter().any(|a| !a) || !pending.is_empty()
            || ((cx.refused.is_some() || !spec.block_same_bar_reentry) && candidates.iter().zip(accepted.iter())
                .any(|(c, &a)| a && exited_this_bar[c.strategy * n_sym + c.symbol]))) {
            // [PY] re-entry pass: everything is allocated again, but only symbols with an exit this bar may fill
            let mut guard = vec![false; s_count * n_sym];
            for &k in &exited_list {
                if spec.strategies[k / n_sym].tracker { guard[k] = true; }
                else {
                    for si in 0..s_count {
                        if !spec.strategies[si].tracker { guard[si * n_sym + k % n_sym] = true; }
                    }
                }
            }
            allocate_and_fill(&cx, &candidates, &mut accepted, t, eq_base, &local, &mut pos, &held_prev_close,
                &exited_this_bar, Some(&guard), &mut pending, &mut priority, &plan, &mut transient, &mut cash, &mut cum_comm,
            &open_marks, eq_mtm, &mut deferred, &mut budgets, None, &prev_gross, &mut numeric_caps, &mut scratch, None, phantom_from,
            release.as_deref())?;
        }
        lap(3, &mut clock);
        if spec.volume_spill { spill_carry(&cx, &pos, &mut pending, &mut transient, t, &plan); }
        // Snapshot working prices before expiry releases their reservations. Emit them after
        // the close phase, as the Python Orders capture does for entries that can rest.
        let orders_working = orders.map(|_| -> Result<Vec<OrdersEvent>, String> {
            let short_lived = transient.iter().filter(|_| spec.entry_order_days > 0);
            let mut events = Vec::new();
            for (o, shares) in pending.iter().map(|o| (o, o.shares)).chain(short_lived.map(|o| (o, o.rest_shares))) {
                let has_bar = cx.orders_has_bar(&local, t, o.symbol);
                if !has_bar && pos[o.strategy * n_sym + o.symbol].is_some() { continue; }
                // [PY] the Orders bar reports the levels it checked: a working order's rounded again (resting_check)
                let check = resting_check(&cx, o, t, local.at(o.symbol, t), &pos)?;
                if let Some(event) = orders_entry(&cx, check.as_ref().unwrap_or(o), shares, has_bar) {
                    push_entry(&cx, &mut events, event, t, &local, &mut pos)?;
                }
            }
            Ok(events)
        }).transpose()?;
        // Dead price orders release their reservations before the final ThisClose allocation pass.
        let mut dead_orders: Vec<Order> = pending.iter().filter(|o| o.expiry_row <= t + 1)
            .chain(transient.iter()).cloned().collect();
        if cx.keep_snapshots { last_dead = dead_orders.clone(); }
        // MinOrder: specs: a working order cancelled this bar is gone from the books ([PY] clears it at once) but
        // releases its reservation like a dead order
        dead_orders.append(&mut cx.min_order_cancelled.borrow_mut());
        let pending_before = pending.len();
        pending.retain(|o| o.expiry_row > t + 1);
        // [PY] E3: an order dropped at creation (zero shares, or a NextOpen price order the open missed) freed the
        // slot it won (already released when the bar's reservations were finalized), so the pass runs for it too.
        let released = pending.len() != pending_before || !transient.is_empty() || cx.order_dropped.get();
        transient.clear();
        if released && spec.realtest {
            // [PY] _tc_queued / _tc_cands: a cell close_settlements names keeps its queued order and takes no part
            let is_this_close = |si: usize, j: usize| spec.strategies[si].entry_time == "this_close" && !named(si * n_sym + j);
            let release_candidates: Vec<Cand> = candidates[..phantom_from].iter()
                .filter(|c| is_this_close(c.strategy, c.symbol)).cloned().collect();
            if !release_candidates.is_empty() {
                let original = std::mem::take(&mut deferred);
                let prior_orders: HashMap<_, _> = original.iter().filter(|o| is_this_close(o.strategy, o.symbol))
                    .map(|o| ((o.strategy, o.symbol), o)).collect();
                deferred.extend(original.iter().filter(|o| !is_this_close(o.strategy, o.symbol)).cloned());
                if let Some(book) = numeric_caps.as_mut() {
                    for order in &dead_orders {
                        let value = order.shares * order.anchor * cx.pv(order.symbol);
                        // Only orders created today reserved today's new-position quota (driver.py:18473-18490).
                        book.adjust(spec, order, -1, if order.created_row == t { -1 } else { 0 }, -value, -value);
                        // [PY] _tc_bounded_releases: the order's free cash returns to its MinFreeCash groups
                        if cx.cash_floor.is_some() {
                            let reservation = cash_reservation(&cx, order, &pos)?;
                            for &g in &cx.groups_of[order.strategy] {
                                if spec.stats_groups[g].min_free_cash.is_some() { book.free_cash[g] += reservation; }
                            }
                        }
                    }
                    for order in original.iter().filter(|o| is_this_close(o.strategy, o.symbol)) {
                        let value = order.shares * order.anchor * cx.pv(order.symbol);
                        book.adjust(spec, order, -1, -1, -value, -value);
                        // [PY] _tc_queued: the queued close order gives back its MaxNewInv and MaxNewExp budget (a dead order keeps it)
                        for &g in &cx.groups_of[order.strategy] { book.new_invested[g] -= value; }
                        let cash = if order.margin_unit != 0.0 { order.shares * order.margin_unit }
                            else { spec.strategies[order.strategy].side * value };
                        for &g in &cx.groups_of[order.strategy] {
                            if spec.stats_groups[g].min_free_cash.is_some() {
                                book.free_cash[g] += cash - order.allocation_commission;
                            }
                        }
                    }
                }
                let mut release_accepted = vec![false;release_candidates.len()];
                let other_close_orders = deferred.len();
                allocate_and_fill(&cx,&release_candidates,&mut release_accepted,t,eq_base,&local,&mut pos,
                    &held_prev_close,&exited_this_bar,None,&mut pending,&mut priority,&plan,&mut transient,
                    &mut cash,&mut cum_comm,&open_marks,eq_mtm,&mut deferred,&mut budgets,Some(&prior_orders),&prev_gross,&mut numeric_caps,&mut scratch,None,release_candidates.len(),
                    release.as_deref())?;
                let selected: std::collections::HashSet<_> = release_candidates.iter().zip(release_accepted)
                    .filter(|(_, keep)| *keep).map(|(c, _)| (c.strategy, c.symbol)).collect();
                let new_orders = deferred.drain(other_close_orders..).collect::<Vec<_>>();
                deferred.clear();
                deferred.extend(original.into_iter().filter(|o| {
                    !is_this_close(o.strategy, o.symbol) || selected.contains(&(o.strategy, o.symbol))
                }));
                deferred.extend(new_orders);
            }
        }
        for j in 0..n_sym {
            let i = local.at(j, t);
            if i != usize::MAX && symbols[j].execution().c(i).is_finite() {
                mark[j] = symbols[j].execution().c(i);
            }
        }
        // [PY] the close-only update after the re-entry and release passes, before the close exits: every open
        // position's close high and low take this bar's close; the close phase reads the live watermarks
        if marks_on {
            update_marks(&cx, &mut pos, &local, t, true);
            cx.marks_live.set(true);
        }
        // [PY] driver.py _close_phase_begin: the book (slot: shares, entry row) and the trade count at the start of a
        // close decision or settlement row's close phase
        let phase_start: Option<(HashMap<usize, (f64, usize)>, usize)> = spec.orders_step_inputs.as_ref()
            .filter(|inputs| inputs.close_decision_row == Some(t) || legs.is_some())
            .map(|_| (pos.active.iter().map(|&k| (k, (pos[k].as_ref().unwrap().shares, pos[k].as_ref().unwrap().entry_row)))
                .collect(), trades.len()));
        // each leg's failure reason (None: applied), in input order
        let mut outcomes: Vec<Option<String>> = legs.map_or_else(Vec::new, |legs| legs.iter().map(|leg| leg.failure.clone()).collect());
        // Stage 1c: the target owners' legs were settled by the target book at its close boundary
        if let Some(book) = target_book.as_mut().filter(|_| legs.is_some()) {
            for (n, why) in std::mem::take(&mut book.settle_report) { outcomes[n] = why; }
        }
        let target_leg = |leg: &crate::strat::SettlementLeg| leg.si >= 0 && spec.strategies[leg.si as usize].target.is_some();
        let mut settled_exits: HashMap<usize, f64> = HashMap::new();
        let close_px = |j: usize| {
            let i = local.at(j, t);
            if i == usize::MAX { f64::NAN } else { symbols[j].execution().c(i) }
        };
        // Close ExitRule fills occur after allocation and before deferred close entries (SEMANTICS 6.19-20).
        if cx.levels_read_book { cx.phase_book.set(book_at(&cx, &pos, &mark, cash)); }
        // from here on this row's close fills and marks: this row's rates
        cx.rate_row.set(t + 1);
        // [PY] driver.py _settle_close_exits: each exit leg closes exactly its settled shares as a market exit at the
        // close, before the close-timed exits
        for (n, leg) in legs.into_iter().flatten().enumerate() {
            if leg.action != "exit" || leg.failure.is_some() || target_leg(leg) { continue; }
            let (si, j) = (leg.si as usize, leg.j as usize);
            let k = si * n_sym + j;
            let raw = close_px(j);
            let held = pos[k].as_ref().map_or(0.0, |p| p.shares);
            outcomes[n] = if !(raw.is_finite() && raw > 0.0) { Some("no_close_price".into()) }
                else if leg.settled > held { Some("settled_above_held".into()) }
                else if leg.settled > 0.0 {
                    let i = local.at(j, t);
                    let px = cx.exec_price(si, j, i, raw, true, OPEN_COST, CLOSE_COST, &pos)?;
                    let bars = bars_asof(pos[k].as_ref().unwrap(), si, j, t);
                    let booked = trades.len();
                    cx.proven.set(PROVEN_MODEL);
                    let done = close(&cx, &mut pos, k, t, Some(i), raw, px, Quote(Some(i), Some(i), OPEN_COST, CLOSE_COST),
                        "market", "close", bars, leg.settled, &mut trades, &mut cash, &mut realized, &mut cum_comm);
                    cx.proven.set(0);
                    done?;
                    if trades.len() > booked { settled_exits.insert(k, leg.settled); None } else { Some("exit_not_filled".into()) }
                } else { None };
        }
        for k in pos.open_slots() {
            if named(k) { continue; }  // [PY] _eval_close_target_exits settled_cells_
            let p = pos[k].as_ref().unwrap();
            // flatten_exit session_close: a pending closing exit is the position's only exit (flatten_close_exits)
            if spec.flatten_session_close && p.session_close_decision.is_some() { continue; }
            let (si, j) = (k / n_sym, k % n_sym);
            let st = &spec.strategies[si];
            let session_close = st.exit_time == "session_close";
            let session_last = session_close && session_close_rows.contains(&(t, j));
            // W2-0b R6: a session_close rule decided on a bar a close-qualified level fills reads the position as it
            // stood before that fill (ExitNum, shares; [PY] evaluates the rule first, docs/LIMITATIONS.md)
            let mut before_level: Option<Pos> = None;
            // C17 [PY] kernel _close_exits: close-qualified ExitStop / ExitLimit (this bar's level for this_close, the
            // previous bar's for next_close) against this close, stop before limit before the rule; filled at the
            // close with generic slippage. A queued NextClose rule exit fills first.
            let close_levels = [st.exit_stop_at, st.exit_limit_at].iter().any(|m| matches!(m, 1 | 2));
            if close_levels && !(p.exit_queued && st.exit_time == "next_close") {
                let i = local.at(j, t);
                let raw = if i == usize::MAX { f64::NAN } else { symbols[j].execution().c(i) };
                if raw.is_finite() {
                    let prev = cx.bar_before(si, j, i);
                    let fbar = |mode: u8| if mode == 1 { Some(i) } else { prev };
                    let bars = bars_asof(p, si, j, t);
                    let mut ctx = PosCtx { bars_held: bars, fill_price: p.fill_price, shares: p.shares,
                        fill_value: (p.shares * p.fill_price * cx.pv_in(j, p)).abs(), is_exit: 1.0,
                        side: st.side, ..PosCtx::default() };
                    if cx.levels_read_book { Ctx::book_exposure(cx.phase_book.get(), &mut ctx); }
                    // [PY] a next_close level needs the grid's previous row (none on the first row)
                    let level_on = |mode: u8| mode == 1 || (mode == 2 && t > 0);
                    let limit = if level_on(st.exit_limit_at) {
                        cx.resting_level(k, 1, st.ids.exit_limit, fbar(st.exit_limit_at), i, t, &ctx, &mut pos)?
                    } else { None };
                    let stop = if level_on(st.exit_stop_at) {
                        cx.resting_level(k, 0, st.ids.exit_stop, fbar(st.exit_stop_at), i, t, &ctx, &mut pos)?
                    } else { None };
                    let hit = if stop.is_some_and(|s| reaches("stop", -st.side, raw, s)) { Some(("stop", STOP_COST, st.exit_stop_at)) }
                        else if limit.is_some_and(|l| reaches("limit", -st.side, raw, l)) { Some(("limit", LIMIT_COST, st.exit_limit_at)) }
                        else { None };
                    if let Some((kind, cost, mode)) = hit {
                        if session_close { before_level = pos[k].clone(); }
                        let qty = cx.exit_qty(k, kind, fbar(mode), &ctx, &pos)?;
                        if qty > 0.0 {
                            let px = cx.exec_price(si, j, i, raw, true, cost, GENERIC_SLIP, &pos)?;
                            close(&cx, &mut pos, k, t, Some(i), raw, px, Quote(Some(i), Some(i), cost, GENERIC_SLIP), kind,
                                  "close", bars, qty, &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
                        }
                        // [PY] _close_exits: the qualified level takes the bar's exit kind, so a zero ExitQty also
                        // skips the ExitRule on this bar. A session_close rule is still routed (driver.py: an
                        // open-routed exit stays queued, a decision stays held), and a close due at this close sells
                        // what the level left (W2-0b R7). When the level closed the position the slot is gone, and
                        // its routing with it.
                        if !session_close { continue; }
                    }
                }
            }
            let Some(p) = pos[k].as_ref() else { continue };
            if st.exit_limit_this_close && !session_close {
                let i = local.at(j, t);
                if i == usize::MAX || !cx.decides(si, j, t) { continue; }
                let raw = symbols[j].execution().c(i);
                if !raw.is_finite() || raw <= 0.0 { continue; }
                let bars = bars_asof(p, si, j, t);
                let ctx = PosCtx { bars_held: bars, fill_price: p.fill_price, shares: p.shares,
                    fill_value: (p.shares * p.fill_price * cx.pv_in(j, p)).abs(), is_exit: 1.0,
                    side: st.side, ..PosCtx::default() };
                let limit = cx.resting_level(k, 1, st.ids.exit_limit, Some(i), i, t, &ctx, &mut pos)?;
                if let Some(export) = orders {
                    if let Some(price) = limit.filter(|_| !st.tracker && cx.orders_has_bar(&local, t, j)) {
                        let qty = cx.exit_qty(k, "limit", Some(i), &ctx, &pos)?;
                        let shares = pos[k].as_ref().unwrap().shares;
                        export.borrow_mut().events.push(OrdersEvent {
                            owner: si, symbol: j, action: "exit", side: st.side, shares: shares * qty,
                            price: None, boundary: "close", synthetic: true, stop: None, limit: Some(price),
                            attached: false, lifetime: None,
                        });
                    }
                    continue;
                }
                if limit.is_some_and(|price| reaches("limit", -st.side, raw, price)) {
                    let qty = cx.exit_qty(k, "limit", Some(i), &ctx, &pos)?;
                    if qty <= 0.0 { continue; }
                    let px = cx.exec_price(si, j, i, raw, true, LIMIT_COST, GENERIC_SLIP, &pos)?;
                    close(&cx, &mut pos, k, t, Some(i), raw, px, Quote(Some(i), Some(i), LIMIT_COST, GENERIC_SLIP), "limit", "close", bars, qty, &mut trades,
                          &mut cash, &mut realized, &mut cum_comm)?;
                }
                continue;
            }
            // [PY] driver close exits: a queued NextClose rule exit (its close was missing) fills at the symbol's next
            // close, on any row; only a calendar clock with period rows (period_close_start_rows: Daily/Weekly/Monthly
            // without per-symbol plans) waits for a later period end
            let queued_close = p.exit_queued && st.exit_time == "next_close" && !((st.daily || st.weekly) && !st.symbol_plans);
            // owner 608: a session_close exit queued for an open fills there, not at this close (as does a closing exit
            // routed or carried to an open, also after a missed open)
            if (session_close || p.open_due) && p.exit_queued { continue; }
            let pending_session_close = p.session_close_decision.is_some();
            let this_close_rule = st.exit_time == "this_close" || session_close;
            if session_close && !session_close_decision.get(t).copied().unwrap_or(false) { continue; }
            if !matches!(st.exit_time.as_str(), "this_close" | "next_close" | "session_close")
                || (!(queued_close || pending_session_close) &&
                cx.session(si, j).map_or(st.daily && !plan.is_decision[t], |p| !p.decision[t])) { continue; }
            let Some(rule) = field(st, "exit_rule") else { continue; };
            let i = local.at(j, t);
            if i == usize::MAX { continue; }
            // [PY] build_next_close_source_rows(exits=True): a NextClose rule decided on a decision row fills at the close
            // of the next decision row, past periods without one (8c)
            let source_row = if this_close_rule { Some(t) } else if let Some(p) = cx.session(si, j) {
                (0..t).rev().find(|&r| p.decision[r])
            } else if st.daily {
                (0..t).rev().find(|&r| plan.is_decision[r])
            } else { cx.bar_before(si, j, i).map(|b| cx.first_row[j] + b) };
            // [PY] a close-time rule is decided only where the symbol has a bar of the clock in the period its row
            // publishes (expression_preparation ANDs the clock's decision gate into the ExitRule); a queued exit stays
            if this_close_rule && !pending_session_close && !cx.decides(si, j, t) { continue; }
            if !spec.allow_exit_rule_on_entry_bar && !p.exit_queued && p.entry_row == t { continue; }
            let Some(fbar) = source_row.map(|r| local.at(j, r)).filter(|&i| i != usize::MAX) else { continue; };
            let decided = source_row.is_some_and(|r| cx.decides(si, j, r));
            if !decided && !p.exit_queued && !pending_session_close { continue; }
            let b = symbols[j].execution();
            // [PY] a close-time rule on a coarse calendar clock fills at the symbol's last close in the period when it
            // lacks the period's last bar (compiler period_close_start_rows), except under a symbol-qualified Session
            // (no period rows there: it waits for a close)
            // a declared feed miss on this row has no close: hold until the next real close (owner, 11-29)
            let raw = if b.c(i).is_finite() { b.c(i) } else if st.daily && !st.symbol_plans && !symbols[j].malformed_at(i)
                && b.c(i).to_bits() != crate::own::STALE_CLOSE_BITS {
                // the period of the strategy's clock (a Weekly/Monthly native clock: its week or month), not the day
                let first = cx.session(si, j).map_or(plan.first_row[plan.day_of_row[t]], |p| {
                    let o = p.owner[t];
                    (0..=t).rev().take_while(|&r| p.owner[r] < 0 || p.owner[r] >= o)
                        .filter(|&r| p.owner[r] == o).last().unwrap_or(t)
                });
                (first..=t).rev().find_map(|r| {
                    let q = local.at(j, r);
                    (q != usize::MAX && b.c(q).is_finite()).then(|| b.c(q))
                }).unwrap_or(f64::NAN)
            } else { f64::NAN };
            let bars = cx.bars_at_next_fill(p, si, j, t).unwrap_or_else(|| bars_asof(p, si, j, t));
            let ctx = PosCtx { bars_held: bars, fill_price: p.fill_price, shares: p.shares,
                fill_value: (p.shares * p.fill_price * cx.pv_in(j, p)).abs(), is_exit: 1.0, side: st.side, ..PosCtx::default() };
            let v = if pending_session_close { 1.0 } else if let Some(before) = before_level.take() {
                let shares = before.shares;
                let paid = cx.pv_in(j, p);
                let after = std::mem::replace(&mut pos.slots[k], Some(before));
                let ctx = PosCtx { shares, fill_value: (shares * ctx.fill_price * paid).abs(), ..ctx };
                let v = cx.eval_position(si, j, rule, Some(fbar), &ctx, &pos);
                pos.slots[k] = after;
                v?
            } else { cx.eval_position(si, j, rule, Some(fbar), &ctx, &pos)? };
            let p = pos[k].as_ref().unwrap();
            // [PY] _exit_rule_hit warns a non-finite runtime rule it evaluates: not a queued exit, nor a ThisClose rule
            // on a bar without a close (kernel _close_exits skips both before the rule)
            if !p.exit_queued && !pending_session_close && !v.is_finite() && (raw.is_finite() || st.exit_time == "next_close")
                && (cx.program.nodes[rule].position || cx.program.nodes[rule].portfolio) {
                cx.warnings.borrow_mut().push((si, j, t, v, 0));
            }
            if p.exit_queued || (v.is_finite() && v != 0.0) {
                let qty = if session_close { 1.0 }
                    else if p.exit_queued { p.queued_qty } else { cx.exit_qty(k, "market", Some(fbar), &ctx, &pos)? };
                if qty <= 0.0 { pos.get_mut(k).unwrap().exit_queued = false; continue; }
                if !raw.is_finite() {
                    if st.exit_time == "next_close" {
                        let p = pos.get_mut(k).unwrap();
                        p.exit_queued = true;
                        p.queued_qty = qty;
                    }
                    continue;
                }
                let raw = if session_close {
                    match session_close_route(spec, pos.get_mut(k).unwrap(), t, session_last) {
                        Some(()) => session_close_prints.get(&(t, j)).copied().unwrap_or(raw),
                        None => continue,
                    }
                } else { raw };
                let px = cx.exec_price(si, j, i, raw, true, OPEN_COST, CLOSE_COST, &pos)?;
                let filled = trades.len();
                close(&cx, &mut pos, k, t, Some(i), raw, px, Quote(Some(i), Some(i), OPEN_COST, CLOSE_COST), "market", "close", bars, qty, &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
                if trades.len() > filled { if let Some(p) = pos.get_mut(k) { (p.exit_queued, p.open_due) = (false, false); } }
            }
        }
        if spec.flatten_session_close {
            flatten_close_exits(&cx, t, &local, &session_close_rows, &session_close_prints, &bars_asof, &mut pos,
                                &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
        }
        // [PY] driver.py _settle_close_entries: each entry leg commits exactly its settled shares at the native close
        // price and cost model, after the close-timed exits and before the queued close entries; it needs a vacant slot
        for (n, leg) in legs.into_iter().flatten().enumerate() {
            if leg.action != "entry" || leg.failure.is_some() || target_leg(leg) { continue; }
            let (si, j) = (leg.si as usize, leg.j as usize);
            let k = si * n_sym + j;
            let raw = close_px(j);
            outcomes[n] = if pos[k].is_some() || pending.iter().any(|o| o.strategy == si && o.symbol == j) {
                Some("slot_occupied".into())
            } else if !(raw.is_finite() && raw > 0.0) { Some("no_close_price".into()) }
            else if leg.settled > 0.0 && leg.account_refused { Some("account_capability".into()) }
            else if leg.settled > 0.0 {
                let i = local.at(j, t);
                let category = match cx.category_field[si] {
                    Some(id) => cx.eval(si, j, id, Some(i), &PosCtx::default(), &pos)?,
                    None => 0.0,
                };
                let category = if category.is_finite() { category.round_ties_even() as i64 } else { 0 };
                // a settled entry opens a vacant slot: no held shares for the margin, no close batch, no resting check
                let order = Order { margin_unit: cx.margin(si, j, i, &pos, false, 0.0, spec.strategies[si].side)?, allocation_commission: 0.0,
                    strategy: si, category, symbol: j, src: i, anchor: raw, raw_anchor: raw,
                    sizing_basis: cx.allocation.borrow()[si], price_step: 0.0, kind: "market", shares: leg.settled,
                    reduce_cut: false, rest_shares: leg.settled, expiry_row: t + 1, priority: 0, created_row: t,
                    fill_allowed: true, entry_score: f64::NAN, limit_extra: 0.0, quantity: f64::NAN, stop_limit: None,
                    remainder: false, min_order_px: f64::NAN, batch: 0 };
                cx.proven.set(PROVEN_MODEL);
                let filled = commit_entry(&cx, &order, t, i, raw, Some(i), 2, None, &mut pos, &mut cash, &mut cum_comm,
                    &mut budgets, eq_base, prev_gross[si]);
                cx.proven.set(0);
                if filled? {
                    // a partial proven fill records its intended size, as a reduced fill does
                    if leg.intended > leg.settled + 0.01 { pos.get_mut(k).unwrap().target_shares = leg.intended; }
                    None
                } else { Some("not_filled".into()) }
            } else { None };
        }
        // E8 ([PY] _close_phase, SPILL-4): the close-time strategies' working remainders fill first, by priority
        if spec.volume_spill {
            spill_cancels(&cx, &mut pending);
            let mut due: Vec<Order> = pending.iter().filter(|o| o.remainder
                && matches!(spec.strategies[o.strategy].entry_time.as_str(), "this_close" | "next_close")).cloned().collect();
            due.sort_by_key(|o| o.priority);
            for order in due {
                let k = order.strategy * n_sym + order.symbol;
                let i = local.at(order.symbol, t);
                let gone = i == usize::MAX || !symbols[order.symbol].execution().c(i).is_finite();
                let filled = !gone && symbols[order.symbol].execution().c(i) > 0.0 && commit_entry(&cx, &order, t, i,
                    symbols[order.symbol].execution().c(i), Some(i), 2, None, &mut pos, &mut cash, &mut cum_comm, &mut budgets, eq_base,
                    prev_gross[order.strategy])?;
                if gone || filled { pending.retain(|o| o.strategy * n_sym + o.symbol != k); }
            }
        }
        let close_spill = spec.volume_spill;
        // Row 35 ([PY] _fill_creation_time_entries per close batch): a price order the close misses (or without a bar)
        // has no fill candidate; the batch reports it after its fills, in creation order, checking the re-entry
        // guard, the live cell and EntrySkip before 'unresolved' (the open pass's class-3 order). It never rests.
        let mut missed: Vec<Order> = Vec::new();
        let report_missed = |missed: &mut Vec<Order>, pos: &Book, pending: &[Order],
                             numeric_caps: &mut Option<NumericCapBook>| -> Result<(), String> {
            missed.sort_by_key(|o| o.priority);
            for o in missed.drain(..) {
                let k = o.strategy * n_sym + o.symbol;
                if !o.fill_allowed {
                    cx.fill_refuse(t, o.strategy, o.symbol, "reentry_guard_blocked");
                } else if pos[k].is_none() && !pending.iter().any(|p| p.strategy * n_sym + p.symbol == k) {
                    let reason = if entry_skipped(&cx, &o, pos)? { "entry_skip_at_fill" }
                        else { "unresolved_order_no_working_order" };
                    cx.fill_refuse(t, o.strategy, o.symbol, reason);
                }
                if let Some(book) = numeric_caps.as_mut() { book.finalize(&cx, &o, None, false, f64::NAN, false); }
            }
            Ok(())
        };
        for order in deferred {
            if missed.last().is_some_and(|o| o.batch != order.batch) {
                report_missed(&mut missed, &pos, &pending, &mut numeric_caps)?;
            }
            let k = order.strategy * n_sym + order.symbol;
            if named(k) {
                // [PY] the close batch's fill mask leaves a named cell out (no fill, no missed report); its StatsGroup
                // finalizer still reads the cell
                if let Some(book) = numeric_caps.as_mut() {
                    let shares = pos[k].as_ref().filter(|p| p.entry_row == t).map(|p| p.shares);
                    let zero = cx.qty_final_zero.borrow().contains(&k);
                    book.finalize(&cx, &order, shares, shares.is_some(), mark[order.symbol], zero);
                }
                continue;
            }
            let i = local.at(order.symbol, t);
            let fill = if order.kind == "market" || i == usize::MAX { None } else { entry_fill(&cx, &order, t, i, false) };
            if order.kind != "market" && fill.is_none() { missed.push(order); continue; }
            if i == usize::MAX || !order.fill_allowed {
                // [PY] the re-entry batch's close orders the guard blocks report at the close
                if !order.fill_allowed && i != usize::MAX && symbols[order.symbol].execution().c(i).is_finite() {
                    cx.fill_refuse(t, order.strategy, order.symbol, "reentry_guard_blocked");
                }
                if let Some(book) = numeric_caps.as_mut() { book.finalize(&cx, &order, None, false, f64::NAN, false); }
                continue;
            }
            let mut raw = symbols[order.symbol].execution().c(i);
            // Row 35 ([PY] resolve_stop_limit_entry at the close): a close price order fills at the close only when the
            // close is at or through its level (a stop-limit: through both legs, booked as a stop; a broker fill the
            // bar cannot place executed as the limit, [PY] _resolve_stop_limit W2-4 R3)
            let resolved;
            let order = if order.kind == "market" { &order } else {
                let (_, px, physical_cap) = fill.unwrap();
                raw = px;
                resolved = match order.stop_limit {
                    Some(_) if physical_cap.is_some() => Order { kind: "limit", ..order.clone() },
                    Some(stop) => Order { kind: "stop", anchor: stop, ..order.clone() },
                    None => order.clone(),
                };
                &resolved
            };
            let filled = commit_entry(&cx, order, t, i, raw, Some(i), 2, fill.and_then(|f| f.2), &mut pos, &mut cash, &mut cum_comm, &mut budgets, eq_base, prev_gross[order.strategy])?;
            if close_spill {
                let k = order.strategy * n_sym + order.symbol;
                if let Some(rest) = cx.spill_out.borrow_mut().get_mut(&k) { priority += 1; rest.priority = priority; }
            }
            if let Some(book) = numeric_caps.as_mut() {
                // [PY] close_=True: the realized shares at the close mark (a QtyFinal fill may be smaller)
                let k = order.strategy * n_sym + order.symbol;
                let shares = if !filled { None } else if spec.strategies[order.strategy].ids.qty_final.is_some() {
                    pos[k].as_ref().map(|p| p.shares.abs()) } else { Some(order.shares) };
                let zero = cx.qty_final_zero.borrow().contains(&k);
                book.finalize(&cx, order, shares, true, mark[order.symbol], zero);
            }
        }
        report_missed(&mut missed, &pos, &pending, &mut numeric_caps)?;
        if let (Some((start, traded)), Some((_, export))) = (phase_start, cx.orders.as_ref()) {
            close_phase_end(&cx, t, &pos, &trades[traded..], &start, &outcomes, &local, &mut export.borrow_mut());
        }
        if let (Some(export), Some(working)) = (orders, orders_working) {
            export.borrow_mut().events.extend(working);
        }
        if spec.volume_spill { spill_carry(&cx, &pos, &mut pending, &mut transient, t, &plan); }
        // [PY] P5 Slice B scheduled rebalance (kernel.py _rebalance): after the bar's exits and close phase, on a
        // calendar boundary or every bar in threshold mode, each weighted strategy's open positions above an equal
        // share of its weight of the account equity are trimmed at the raw close (trim only).
        if let Some(rb) = spec.rebalance.as_ref().filter(|rb| rb.threshold_mode || rb.boundary.get(t) == Some(&true)) {
            // R4.1: a target holding marks by its own side ([PY] _account_equity's effective side rows)
            let marks: Vec<(usize, f64)> = pos.active.iter().map(|&k| {
                let value = pos[k].as_ref().unwrap().side_of(&spec.strategies[k / n_sym]) * pos[k].as_ref().unwrap().shares
                    * cx.worth(k % n_sym, pos[k].as_ref().unwrap(), mark[k % n_sym]) * cx.pv_term(k % n_sym);
                (k, if value.is_nan() || spec.strategies[k / n_sym].tracker { 0.0 } else { value })
            }).collect();
            let mut eq = cash + account_marks(&cx, &marks);
            if !(eq.is_finite() && eq > 0.0) { eq = cash; }
            if eq.is_finite() && eq > 0.0 {
                for si in 0..s_count {
                    let Some(w) = rb.weights[si].filter(|w| w.is_finite()) else { continue; };
                    let held = (0..n_sym).filter(|&j| pos[si * n_sym + j].is_some()).count();
                    if held == 0 { continue; }
                    let tw = w / held as f64;
                    let tn = tw * eq;
                    for j in 0..n_sym {
                        let k = si * n_sym + j;
                        let Some(p) = pos[k].as_ref() else { continue; };
                        let i = local.at(j, t);
                        let raw = if i == usize::MAX { f64::NAN } else { symbols[j].execution().c(i) };
                        if !(raw.is_finite() && raw > 0.0) { continue; }
                        let sh = p.shares;
                        if sh <= 0.0 { continue; }
                        if rb.threshold_mode && ((sh * raw * cx.pv(j)) / eq - tw).abs() <= rb.threshold { continue; }
                        let target = tn / (raw * cx.pv(j));
                        if target < sh - 1e-9 {
                            let pct = ((sh - target) / sh).min(1.0).max(0.0);
                            if pct > 0.0 {
                                let bars = bars_asof(p, si, j, t);
                                let px = cx.exec_price(si, j, i, raw, true, REBAL_COST, CLOSE_COST, &pos)?;
                                close(&cx, &mut pos, k, t, Some(i), raw, px, Quote(Some(i), Some(i), REBAL_COST, CLOSE_COST), "rebalance_trim", "close", bars, pct, &mut trades,
                                      &mut cash, &mut realized, &mut cum_comm)?;
                            }
                        }
                    }
                }
            }
        }
        // Funding settles on post-trade holdings, before terminal settlement (driver.py:18705-18755).
        if let Some(id) = spec.funding_node {
            let mut accrued: Vec<(usize, f64)> = Vec::new();
            for si in 0..s_count {
                let mut funding = 0.0;
                accrued.clear();
                for &k in pos.active.iter().filter(|&&k| k / n_sym == si) {
                    let j = k % n_sym;
                    let i = local.at(j, t);
                    if i == usize::MAX { continue; }
                    let rate = cx.cols[j][&id].at(i);
                    let p = pos[k].as_ref().unwrap();
                    // E7 ([PY] kernel _funding_charge): a target slot pays on its own side at the valuation close
                    let (side, price) = match target_book.as_ref().filter(|book| book.is_target[si]) {
                        Some(book) => (p.tside, book.carried_price(j)),
                        None => (spec.strategies[si].side, mark[j]),
                    };
                    let value = price * p.shares * cx.pv(j);
                    if rate.is_finite() && rate != 0.0 && value.is_finite() && value != 0.0 {
                        let amount = -side * value * rate;
                        funding += amount;
                        if spec.attribute_funding_per_trade { accrued.push((k, amount)); }
                        if !spec.strategies[si].tracker {
                            // [PY] _record_account_event: the income counts on the position's own side (_effective_side)
                            cx.account_event_on(si as i64, j as i64, "funding", amount, amount, 0.0, "free_cash", Some(side));
                        }
                    }
                }
                // [PY] per-trade attribution accrues each position's funding, unless the strategy's sum overflowed
                if funding.is_finite() {
                    for &(k, amount) in &accrued { pos.get_mut(k).unwrap().funding += amount; }
                }
                if funding.is_finite() && funding != 0.0 {
                    cx.carry.borrow_mut()[si] += funding;
                    funding_totals[si] += funding;
                    if !spec.strategies[si].tracker {
                        cash += funding;
                        cx.account_postings.set(cx.account_postings.get() + funding);
                        cx.cash_delta(si, funding, cash);
                    }
                }
            }
        }
        if financing_on && (spec.test_period_charge_mask.is_empty() || spec.test_period_charge_mask[t]) {
            for si in 0..s_count {
                let st = &spec.strategies[si];
                // E7 ([PY] kernel _financing_interest): a target slot by its own side, at the valuation close
                let book = target_book.as_ref().filter(|book| book.is_target[si]);
                let mut amount = 0.0;
                let mut cells = Vec::new();
                for &k in pos.active.iter().filter(|&&k| k / n_sym == si) {
                    let j = k % n_sym;
                    let p = pos[k].as_ref().unwrap();
                    let (side, price) = book.map_or((st.side, mark[j]), |book| (p.tside, book.carried_price(j)));
                    let rate = spec.financing_rates[(side < 0.0) as usize];
                    if rate <= 0.0 { continue; }
                    let value = (price * p.shares.abs() * cx.pv(j)).abs();
                    if !value.is_finite() || value == 0.0 { continue; }
                    let delta = -value * rate;
                    amount += delta;
                    cells.push((j, delta, side));
                }
                if !amount.is_finite() { continue; }
                if !st.tracker {
                    for (j, delta, side) in cells {
                        cx.account_event_on(si as i64, j as i64,
                            if side > 0.0 { "margin_interest_debit" } else { "short_borrow_debit" }, delta, delta, 0.0,
                            "free_cash", Some(side));
                    }
                }
                if amount != 0.0 {
                    cx.carry.borrow_mut()[si] += amount;
                    cx.interest.borrow_mut()[si] += amount;
                    if !st.tracker {
                        cash += amount;
                        cx.account_postings.set(cx.account_postings.get() + amount);
                        cx.cash_delta(si, amount, cash);
                    }
                }
            }
        }
        // Retry the unfilled portion of a capped exit at the raw close, after carry.
        if spec.exit_volume_participation > 0.0 {
            let mut draining: Vec<usize> = pos.active.iter().copied()
                .filter(|&k| pos[k].as_ref().is_some_and(|p| p.exit_drain > 0.0)).collect();
            draining.sort_unstable();
            for k in draining {
                let (si, j) = (k / n_sym, k % n_sym);
                let i = local.at(j, t);
                if i == usize::MAX { continue; }
                // [PY] close_eligible_bar: a complete bar, a Daily-only symbol's Daily close row
                let b = if cx.sym_is_coarse[j] { &symbols[j].base } else { symbols[j].execution() };
                let eligible = if cx.sym_is_coarse[j] { b.c(i).is_finite() && b.c(i) > 0.0 }
                    else { [b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|v| v.is_finite() && *v > 0.0) };
                if !eligible { continue; }
                let raw = b.c(i);
                let p = pos[k].as_ref().unwrap();
                let bars = bars_asof(p, si, j, t);
                let pending = p.exit_drain;
                let px = cx.exec_price(si, j, i, raw, true, DRAIN_COST, CLOSE_COST, &pos)?;
                close(&cx, &mut pos, k, t, Some(i), raw, px, Quote(Some(i), Some(i), DRAIN_COST, CLOSE_COST), "exit_drain", "close", bars, pending, &mut trades, &mut cash,
                      &mut realized, &mut cum_comm)?;
            }
        }
        // a symbol whose data ends before the test with a known delisting settles on its last bar ([PY] D:18752);
        // an unknown ending is held at its last close (Q5)
        if t + 1 < n_rows {
            // [PY] E.4: from real_eod_row on, only trackers reach their symbols' end of data here
            let late = t >= real_eod;
            for j in 0..n_sym {
                if last_row[j] != t || held_ending[j] {
                    continue;
                }
                pending.retain(|o| o.symbol != j || (late && !spec.strategies[o.strategy].tracker));
                let i = local.at(j, t);
                let close_px = symbols[j].execution().c(i);
                if !close_px.is_finite() {
                    continue;
                }
                for si in 0..s_count {
                    let k = si * n_sym + j;
                    if pos[k].is_none() || (late && !spec.strategies[si].tracker) {
                        continue;
                    }
                    if let Some(book) = target_book.as_mut().filter(|book| book.is_target[si]) {
                        // [PY] kernel: a target slot settles here only at a valid close
                        let b = symbols[j].execution();
                        if [b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|v| v.is_finite() && *v > 0.0) {
                            let mut money = target::Money { cash: &mut cash, realized: &mut realized, cum_comm: &mut cum_comm,
                                exited: &mut exited_this_bar, exited_list: &mut exited_list };
                            book.liquidate(&cx, &mut pos, &mut money, &local, t, si, j, close_px, target::KIND_END, false)?;
                        }
                        continue;
                    }
                    let px = cx.exec_price(si, j, i, close_px, true, EOD_COST, GENERIC_SLIP, &pos)?;
                    let bars = bars_asof(pos[k].as_ref().unwrap(), si, j, t);
                    close(&cx, &mut pos, k, t, Some(i), close_px, px, Quote(Some(i), Some(i), EOD_COST, GENERIC_SLIP), "end_of_data", "close", bars, 1.0, &mut trades, &mut cash,
                        &mut realized, &mut cum_comm)?;
                }
            }
        }
        // 1d ([PY] driver.py stale_close_rows): a held symbol without a bar for 5 sessions: a position closes at
        // the carried close (data_ended), costs as at end of data; working entry orders stay
        let first_stale = spec.stale_closes.partition_point(|c| c.0 < t);
        for &(_, j) in spec.stale_closes[first_stale..].iter().take_while(|c| c.0 == t) {
            let i = local.at(j, t);
            let missing = i == usize::MAX || symbols[j].base.missing_ohlc(i);
            let px_raw = mark[j];
            if !(missing && t >= carry_from[j] && px_raw.is_finite() && px_raw > 0.0) {
                continue;
            }
            let bar = (i != usize::MAX).then_some(i);
            for si in 0..s_count {
                let k = si * n_sym + j;
                // after real_eod_row (E.4) only trackers hold positions here
                if pos[k].is_none() || (t > real_eod && !spec.strategies[si].tracker) {
                    continue;
                }
                if let Some(book) = target_book.as_mut().filter(|book| book.is_target[si]) {
                    if book.is_carried(j) {
                        let raw = book.carried_price(j);
                        let mut money = target::Money { cash: &mut cash, realized: &mut realized, cum_comm: &mut cum_comm,
                            exited: &mut exited_this_bar, exited_list: &mut exited_list };
                        book.liquidate(&cx, &mut pos, &mut money, &local, t, si, j, raw, target::KIND_DATA_END, false)?;
                    }
                    continue;
                }
                let px = match bar {
                    Some(i) => cx.exec_price(si, j, i, px_raw, true, EOD_COST, GENERIC_SLIP, &pos)?,
                    None => cx.exec_price_at(si, j, None, None, px_raw, px_raw, true, EOD_COST, GENERIC_SLIP, &pos)?,
                };
                let bars = bars_asof(pos[k].as_ref().unwrap(), si, j, t);
                close(&cx, &mut pos, k, t, bar, px_raw, px, Quote(bar, bar, EOD_COST, GENERIC_SLIP), "data_ended", "close", bars, 1.0, &mut trades, &mut cash,
                    &mut realized, &mut cum_comm)?;
            }
        }
        // a known delisting with a settlement price: open positions close at that price on its row, bar or not
        let first_delisting = spec.delistings.partition_point(|c| c.0 < t);
        for &(_, j, price) in spec.delistings[first_delisting..].iter().take_while(|c| c.0 == t) {
            pending.retain(|o| o.symbol != j);
            let i = local.at(j, t);
            let bar = (i != usize::MAX).then_some(i);
            for si in 0..s_count {
                let k = si * n_sym + j;
                if pos[k].is_none() || (t > real_eod && !spec.strategies[si].tracker) {
                    continue;
                }
                if let Some(book) = target_book.as_mut().filter(|book| book.is_target[si]) {
                    let mut money = target::Money { cash: &mut cash, realized: &mut realized, cum_comm: &mut cum_comm,
                        exited: &mut exited_this_bar, exited_list: &mut exited_list };
                    // a cash payout settles directly, at a zero price too (R3.6)
                    book.liquidate(&cx, &mut pos, &mut money, &local, t, si, j, price, target::KIND_END, true)?;
                    continue;
                }
                // a cash payout: no slippage or price rounding
                let bars = bars_asof(pos[k].as_ref().unwrap(), si, j, t);
                close(&cx, &mut pos, k, t, bar, price, price, Quote(bar, bar, PAYOUT_COST, GENERIC_SLIP), "end_of_data", "close", bars, 1.0, &mut trades, &mut cash,
                    &mut realized, &mut cum_comm)?;
            }
        }
        // the final row flattens everyone; an earlier real_eod_row flattens the real strategies ([PY] E.4)
        if spec.liquidate_on_end && orders.is_none() && (t + 1 == n_rows || t == real_eod) {
            let final_row = t + 1 == n_rows;
            if final_row { pending.clear(); } else { pending.retain(|o| spec.strategies[o.strategy].tracker); }
            for k in pos.open_slots() {
                let (si, j) = (k / n_sym, k % n_sym);
                if !final_row && spec.strategies[si].tracker {
                    continue;
                }
                if let Some(book) = target_book.as_mut().filter(|book| book.is_target[si]) {
                    if let Some(raw) = book.settle_price(&cx, &local, t, j) {
                        let mut money = target::Money { cash: &mut cash, realized: &mut realized, cum_comm: &mut cum_comm,
                            exited: &mut exited_this_bar, exited_list: &mut exited_list };
                        book.liquidate(&cx, &mut pos, &mut money, &local, t, si, j, raw, target::KIND_EOD, false)?;
                    }
                    continue;
                }
                let i = local.at(j, t);
                let px_raw = mark[j];
                if !px_raw.is_finite() || (i != usize::MAX && symbols[j].malformed_at(i)) {
                    continue;
                }
                let bar = if i != usize::MAX { Some(i) } else { None };
                let px = match bar {
                    Some(i) => cx.exec_price(si, j, i, px_raw, true, EOD_COST, GENERIC_SLIP, &pos)?,
                    // a carried mark (no bar of the symbol on this row, Q5): formulas read the row without data
                    None => cx.exec_price_at(si, j, None, None, px_raw, px_raw, true, EOD_COST, GENERIC_SLIP, &pos)?,
                };
                let bars = bars_asof(pos[k].as_ref().unwrap(), si, j, t);
                close(&cx, &mut pos, k, t, bar, px_raw, px, Quote(bar, bar, EOD_COST, GENERIC_SLIP), "eod", "close", bars, 1.0, &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
            }
        }
        // [PY] driver.py _apply_step_inputs: the deferred entries first, so this row's broker exits can close them
        if let Some(entries) = spec.orders_step_inputs.as_ref().and_then(|inputs| inputs.deferred_entries.get(&t)) {
            for entry in entries {
                let (si, j) = (entry.owner, entry.symbol);
                let k = si * n_sym + j;
                let side = if entry.quantity > 0.0 { 1.0 } else { -1.0 };
                if let (Some(book), Some(feedback)) = (target_book.as_mut().filter(|book| book.is_target[si]),
                        spec.orders_step_inputs.as_ref().and_then(|inputs| inputs.fill_corrections.get(&t))) {
                    if let Some(old) = pos[k].as_ref().map(|p| p.tside).filter(|&old| old != side) {
                        // [PY] a stale-symbol reversal carries both real legs to this bar: the reported close of the
                        // old side is booked first (a target liquidation of what the model did not close)
                        for (_, _, _, kind, reported, price) in feedback.exits.iter()
                                .filter(|w| w.0 == si && w.1 == j && w.2 as f64 == old) {
                            let mut money = target::Money { cash: &mut cash, realized: &mut realized,
                                cum_comm: &mut cum_comm, exited: &mut exited_this_bar, exited_list: &mut exited_list };
                            book.feedback_exit(&cx, &mut pos, &mut money, &local, t, si, j, old, kind, *reported, *price)?;
                        }
                    }
                }
                adopt_deferred(&cx, entry, t, &local, &held_due, &prev_gross, &mut pos, &mut pending, &mark, &mut cash,
                    &mut realized, &mut maintenance_pending, target_book.as_mut())?;
            }
        }
        deferred_exits(&cx, t, &local, &mut pos, true, &mut deferred_booked, &mut deferred_rescaled, &bars_asof,
            (&mut exited_this_bar, &mut exited_list), &mut trades, &mut cash, &mut realized, &mut cum_comm)?;
        // Broker exit feedback is applied after all native exits, including symbol endings.
        if let Some(feedback) = spec.orders_step_inputs.as_ref().and_then(|inputs| inputs.fill_corrections.get(&t)) {
            for &(si, j, side, ref kind, reported, price) in &feedback.exits {
                let k = si * n_sym + j;
                let Some(held) = pos[k].as_ref() else { continue; };
                if let Some(book) = target_book.as_mut().filter(|book| book.is_target[si]) {
                    let mut money = target::Money { cash: &mut cash, realized: &mut realized, cum_comm: &mut cum_comm,
                        exited: &mut exited_this_bar, exited_list: &mut exited_list };
                    book.feedback_exit(&cx, &mut pos, &mut money, &local, t, si, j, side as f64, kind, reported, price)?;
                    continue;
                }
                // Closes are appended in row order, so this row's exits are the tail of `trades`.
                let modeled: f64 = trades.iter().rev().take_while(|trade| trade.exit_row == t)
                    .filter(|trade| trade.strategy == si && trade.symbol == j).map(|trade| trade.shares).sum();
                // [PY] a close settlement's exit is its own proven fill, not one of the reported orders; a deferred
                // exit counts in this row's units
                let modeled = modeled - settled_exits.get(&k).copied().unwrap_or(0.0);
                let excess = reported + deferred_rescaled.get(&k).copied().unwrap_or(0.0) - modeled;
                if excess <= 1e-12 { continue; }
                // With named missed_open rows, a broker exit beyond the model beside a waiting NextOpen exit is
                // refused: the live step reruns on Python (owner ruling, Choice 1).
                if queued_at_open(&spec.strategies[si], held)
                    && spec.orders_step_inputs.as_ref().is_some_and(|inputs| !inputs.missed_open.is_empty()) {
                    return Err(format!("missed_open_rows: exit fill beyond the model with a waiting exit: {:?} on {:?} \
                        at row {t}", spec.strategies[si].name, symbols[j].name));
                }
                let (route, slot, kind) = match kind.as_str() {
                    "market" => (OPEN_COST, CLOSE_COST, "market"),
                    "limit" => (LIMIT_COST, LIMIT_COST, "limit"),
                    "stop" => (STOP_COST, STOP_COST, "stop"),
                    _ => return Err(format!("fill_corrections: unsupported exit type {kind:?}")),
                };
                let description = || format!("fill correction: the {kind} exit of {:?} on {:?} at row {t}",
                    spec.strategies[si].name, symbols[j].name);
                let raw = price.ok_or_else(|| format!("{} filled beyond the model and needs its fill price", description()))?;
                let i = local.at(j, t);
                if i == usize::MAX || !cx.volume_ok(si, j, i) {
                    return Err(format!("{} cannot be applied without an executable bar", description()));
                }
                let formula_bar = if spec.strategies[si].entry_time == "next_close" { cx.bar_before(si, j, i) } else { Some(i) };
                let px = cx.exec_price_at(si, j, formula_bar, Some(i), raw, raw, true, route, slot, &pos)?;
                let bars = bars_asof(held, si, j, t);
                let fraction = (excess / held.shares).min(1.0);
                let booked = trades.len();
                close(&cx, &mut pos, k, t, Some(i), raw, px, Quote(formula_bar, Some(i), route, slot), kind, "feedback", bars, fraction, &mut trades,
                    &mut cash, &mut realized, &mut cum_comm)?;
                // [PY] a broker exit the model refuses (a price at or below zero) is not dropped: the replay fails
                if trades.len() == booked {
                    return Err(format!("fill correction: the exit of {:?} on {:?} could not be applied at bar {t}",
                        spec.strategies[si].name, symbols[j].name));
                }
            }
        }
        // [PY] driver.py _apply_step_inputs: the seed at its completed boundary, after the bar's fills and broker
        // exits and before its equity mark (the account value below follows it)
        if let Some(seed) = spec.orders_step_inputs.as_ref().and_then(|inputs| inputs.seed.as_ref()).filter(|seed| seed.row == t) {
            apply_seed(&cx, seed, t, &local, &mut pos, &mut pending, &mark, &mut cash, &mut realized, &mut cum_comm,
                &mut equity, &mut net, &mut maintenance_pending, target_book.as_mut(), &held_due, &prev_gross, &plan)?;
        }
        if let Some(book) = numeric_caps.take() {
            scratch.spare_book = Some(book);
            cx.qty_final_zero.borrow_mut().clear();
        }
        lap(4, &mut clock);
        // G4 ([PY] driver.py data_gap_table): one warning per gap inside a symbol's data a position is held over
        let first_gap = spec.data_gaps.partition_point(|g| g.0 < t);
        for &(_, j, last) in spec.data_gaps[first_gap..].iter().take_while(|g| g.0 == t) {
            if pos.active.iter().any(|&k| k % n_sym == j && !spec.strategies[k / n_sym].tracker
                    && pos[k].as_ref().unwrap().shares != 0.0) {
                cx.warnings.borrow_mut().push((0, j, t, last as f64, 10));
            }
        }
        if spec.held_close_check {
            // A quarantined observation carries the last executable close. Absent bars
            // also carry from the symbol's existing lifecycle or data gap start.
            if carrying {
                for j in 0..n_sym {
                    if valid_seen[j] { continue; } // only ever set
                    let i = local.at(j, t);
                    let b = symbols[j].execution();
                    if i != usize::MAX && [b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|v| v.is_finite() && *v > 0.0) {
                        valid_seen[j] = true;
                    }
                }
            }
            for &k in &pos.active {
                let (si, j) = (k / n_sym, k % n_sym);
                if spec.strategies[si].tracker || pos[k].as_ref().unwrap().shares == 0.0 { continue; }
                let i = local.at(j, t);
                let b = symbols[j].execution();
                let close = if i != usize::MAX { b.c(i) } else { f64::NAN };
                let missing = i == usize::MAX || symbols[j].base.missing_ohlc(i);
                let carried_malformed = i != usize::MAX && symbols[j].malformed_at(i) && mark[j].is_finite() && mark[j] > 0.0;
                // [PY] driver.py stale_mark_row: a declared feed miss is valued at the last finite close (`mark`)
                let stale = mark[j].is_finite() && spec.orders_step_inputs.as_ref()
                    .is_some_and(|inputs| inputs.stale.binary_search(&(t, j)).is_ok());
                if !(close.is_finite() && close > 0.0) && !carried_malformed && !stale
                    && !(t >= carry_from[j] && missing && valid_seen[j]) {
                    return Err(format!("{}: a held position without a valid close (row {t}, symbol index {j}) \
                        is not supported yet", spec.strategies[si].name));
                }
            }
        }
        let eq_row_start = equity.len();
        equity.resize(eq_row_start + s_count + 1, 0.0);
        let exp_row_start = exposure.len();
        exposure.resize(exp_row_start + s_count * 2, 0.0);
        // Per-strategy open PnL as [PY] _strategy_equity_at_prices: np.nansum over the symbol row (pairwise order).
        for list in &mut open_items_buf { list.clear(); }
        marks_buf.clear();
        for list in &mut strategy_marks_buf { list.clear(); }
        for &k in &pos.active {
            let p = pos[k].as_ref().unwrap();
            let (si, j) = (k / n_sym, k % n_sym);
            let side = p.side_of(&spec.strategies[si]);
            let m = mark[j];
            let value = side * p.shares * cx.worth(j, p, m) * cx.pv_term(j);
            marks_buf.push((k, if value.is_nan() || spec.strategies[si].tracker { 0.0 } else { value }));
            if !spec.shared_cash { strategy_marks_buf[si].push((j, if value.is_nan() { 0.0 } else { value })); }
            let term = side * p.shares * (m - cx.paid(j, p)) * cx.pv_term(j);
            open_items_buf[si].push((j, if term.is_nan() { 0.0 } else { term }));
            if !open_books.is_empty() {
                let base = (t * s_count + si) * 3;
                if !term.is_nan() { open_books[base] += term; }
                open_books[base + 1 + usize::from(side <= 0.0)] += p.shares * p.fill_price * cx.pv_in(j, p);
            }
            let slot = exp_row_start + si * 2 + usize::from(side <= 0.0);
            exposure[slot] += p.shares * m * cx.pv(j);
        }
        let position_marks = account_marks(&cx, &marks_buf);
        let mut eq = cash + position_marks;
        if let Some(broker_equity) = spec.orders_step_inputs.as_ref().and_then(|inputs| inputs.account_values.get(&t)) {
            if !eq.is_finite() {
                return Err(format!("account_value: the model's equity at bar {t} is not finite"));
            }
            let delta = broker_equity - eq;
            if delta != 0.0 {
                let owners: Vec<usize> = (0..s_count).filter(|&si| !spec.strategies[si].tracker).collect();
                let factor = cx.pv_factor.unwrap_or(1.0);
                let mut strategy_cash = cx.strategy_cash.borrow_mut();
                let weights: Vec<f64> = owners.iter().map(|&si| {
                    if spec.shared_cash {
                        let owner = if spec.owner_flows.is_empty() { 0.0 } else { cx.owner_carry.borrow()[si] };
                        spec.strategies[si].initial_capital + ((realized[si] + numpy_sum_sparse(n_sym, &open_items_buf[si]) * factor) + owner)
                    } else {
                        strategy_cash[si] + numpy_sum_sparse(n_sym, &strategy_marks_buf[si]) * factor
                    }
                }).collect();
                let total = numpy_sum(&weights);
                if !(total.is_finite() && total > 0.0) {
                    return Err("account_value: the strategies' equity cannot split the difference".into());
                }
                let mut rest = delta;
                let mut own_realized = cx.own_realized.borrow_mut();
                for (index, (&si, weight)) in owners.iter().zip(weights).enumerate() {
                    let part = if index + 1 == owners.len() { rest } else { delta * weight / total };
                    rest -= part;
                    realized[si] += part;
                    own_realized[si] = realized[si];
                    if !spec.shared_cash { strategy_cash[si] += part; }
                }
                cash += delta;
                cx.account_cash.set(cash);
                cx.account_event(-1, -1, "external_flow", delta, 0.0, 0.0, "free_cash");
                eq = cash + position_marks;
            }
        }
        if let Some(book) = &cx.pnl {
            // [PY] kernel closing book: income plus each open position's mark at the close, strategy then symbol
            let mut book = book.borrow_mut();
            let PnlBook { income, symbol_income, profit, symbol_profit, symbol_baseline, .. } = &mut *book;
            let p_base = t * s_count * 2;
            for (si, inc) in income.iter().enumerate() {
                profit[p_base + si * 2] = inc[0];
                profit[p_base + si * 2 + 1] = inc[1];
            }
            let day = spec.pnl_days[t];
            let s_base = day * n_sym;
            symbol_profit[s_base..s_base + n_sym].copy_from_slice(symbol_income);
            let mut keys = pos.active.clone();
            keys.sort_unstable();
            for k in keys {
                let (si, j) = (k / n_sym, k % n_sym);
                let p = pos[k].as_ref().unwrap();
                let st = &spec.strategies[si];
                // [PY] _effective_side: a target slot's own side
                let side = p.side_of(st);
                let pnl_val = ((mark[j] - cx.paid(j, p)) * p.shares) * side * cx.pv(j);
                profit[p_base + si * 2 + (side < 0.0) as usize] += pnl_val;
                if !st.tracker { symbol_profit[s_base + j] += pnl_val; }
            }
            if t + 1 == spec.pnl_start {
                symbol_baseline.copy_from_slice(&symbol_profit[s_base..s_base + n_sym]);
            }
        }
        if maintenance_on {
            let held_bad = pos.active.iter().any(|&k| !spec.strategies[k/n_sym].tracker && (!mark[k%n_sym].is_finite() || mark[k%n_sym]<=0.0));
            if !held_bad {
                let mixed = spec.point_values.windows(2).any(|pair| pair[0] != pair[1]);
                let mut candidates:Vec<(usize,usize,f64,f64)> = pos.active.iter().filter_map(|&k| {
                    let (si,j)=(k/n_sym,k%n_sym);
                    if spec.strategies[si].tracker || (mixed && spec.point(j)==1.0) { return None; }
                    let shares=pos[k].as_ref().unwrap().shares.abs();
                    Some((si,j,shares,shares*spec.futures_margin*spec.maintenance_margin_frac))
                }).collect();
                let contracts:Vec<f64>=candidates.iter().map(|x|x.2).collect();
                let requirement=numpy_sum(&contracts)*spec.futures_margin*spec.maintenance_margin_frac;
                let deficit=(requirement-eq).max(0.0);
                let active_mode=matches!(spec.maintenance_action_mode.as_str(),"propose_conservative"|"schedule_conservative");
                let mut actions=Vec::new();
                let mut reasons=Vec::new();
                if eq < 0.0 { reasons.push("negative_equity"); }
                if deficit > 0.0 { reasons.push("maintenance_deficit"); }
                let status=if deficit<=0.0 {"satisfied"} else if !active_mode {"breach_warn_only"} else {
                    candidates.sort_by(|a,b| b.3.total_cmp(&a.3).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
                    let mut relief=0.0;
                    for candidate in &candidates {
                        actions.push(*candidate); relief+=candidate.3;
                        if relief >= deficit-1e-12*requirement {break;}
                    }
                    if relief < deficit-1e-12*requirement { actions.clear(); reasons.push("no_restoring_action"); "unrestorable" }
                    else if actions.is_empty() {"unrestorable"} else {"actions_proposed"}
                };
                if spec.maintenance_action_mode=="schedule_conservative" {
                    if status=="satisfied" { maintenance_terminal_status=None; }
                    let queue=if status=="actions_proposed" { &actions } else if status=="unrestorable" { &candidates } else { &[][..] };
                    if !queue.is_empty() {
                        pending.retain(|o|spec.strategies[o.strategy].tracker);
                        for &(si,j,_,_) in queue {maintenance_pending[si*n_sym+j]=true;}
                    } else if status=="unrestorable" {maintenance_terminal_status=Some("unrestorable");}
                    cx.maintenance_blocked.set(maintenance_terminal_status.is_some()||maintenance_pending.iter().any(|&v|v));
                }
                maintenance.push((t,status,eq,requirement,deficit,if active_mode {"relief_per_cost_desc"}else{"none"},actions,reasons));
            }
        }
        if economics_history_on {
            let mut values=vec![0.0;s_count];
            for &k in &pos.active {let p=pos[k].as_ref().unwrap();values[k/n_sym]+=p.shares.abs()*p.margin_unit;}
            cx.margin_history.borrow_mut().push(values);
        }
        if spec.account_ledger_audit {
            let value = eq - cash;
            let delta = value - account_mark;
            if delta != 0.0 { cx.account_event(-1, -1, "mark", 0.0, 0.0, delta, "free_cash"); }
            account_mark = value;
        }
        if cx.cap_on && target_book.is_some() && !(eq > 0.0) {
            return Err("capital sizing with a nonpositive account equity in target mode is not supported yet".into());
        }
        equity[eq_row_start] = eq;
        // An entry is lost only when the strategy did not hold the symbol and had a slot free after the row's other entries.
        while let Some((row, si, j)) = barless.next_if(|signal| signal.0 <= t) {
            let own = &pos[si * n_sym..(si + 1) * n_sym];
            if row == t && own[j].is_none() && (own.iter().flatten().count() as i64) < spec.strategies[si].max_positions {
                dropped_entries.push((row, si, j));
            }
        }
        let net_row_start = net.len();
        net.resize(net_row_start + s_count, 0.0);
        // a restored seed carries its analytic carry even when no carry source runs in this event
        let carry = (carry_on || spec.orders_step_inputs.as_ref().is_some_and(|inputs| inputs.seed.is_some()))
            .then(|| cx.carry.borrow());
        let owner_on = !spec.owner_flows.is_empty();
        let owner_carry = cx.owner_carry.borrow();
        for si in 0..s_count {
            let funding = carry.as_ref().map_or(0.0, |values| values[si]);
            // equity = init + (realized + unrealized), the Python association; a tracker's carry and commissions
            // join its P&L before the start is added ([PY] _strategy_equity_at_prices pnl_total), as its sizing reads it
            let mut pnl = realized[si] + numpy_sum_sparse(n_sym, &open_items_buf[si]) * cx.pv_factor.unwrap_or(1.0);
            if owner_on && !spec.strategies[si].tracker { pnl += owner_carry[si]; }
            if spec.strategies[si].tracker { pnl += funding; pnl -= cum_comm[si]; }
            let eq_si = if !spec.strategies[si].tracker && !spec.shared_cash {
                cx.strategy_cash.borrow()[si] + numpy_sum_sparse(n_sym, &strategy_marks_buf[si]) * cx.pv_factor.unwrap_or(1.0)
            } else { spec.strategies[si].initial_capital + pnl };
            equity[eq_row_start + si + 1] = eq_si;
            // [PY] driver.py net curve on shared cash: (equity - commissions) + carry, in that order
            net[net_row_start + si] = if !spec.strategies[si].tracker && spec.shared_cash {
                (eq_si - cum_comm[si]) + funding
            } else { eq_si };
        }
        drop(owner_carry);
        if cx.statistics_on {
            let owner_cash_row: Vec<f64> = if owner_on {
                let mut row = vec![0.0; s_count];
                for &(_, si, _, flow) in spec.owner_flows.iter().filter(|flow| flow.0 == t) { row[si] += flow; }
                row
            } else { Vec::new() };
            let prev_net_row = if net_row_start >= s_count { Some(&net[net_row_start - s_count..net_row_start]) } else { None };
            // X1 (543): the statistics advance on the net curve (the shared account's carry included); Row 22: an
            // owner CashList amount is a deposit or withdrawal, not profit ([PY] driver.py rt_profits_)
            let mut owner_cash = 0.0;
            let mut profits: Vec<f64> = (0..s_count).map(|si| {
                let (current, previous) = (net[net_row_start + si], prev_net_row.map_or(spec.strategies[si].initial_capital, |row| row[si]));
                let profit = current - previous;
                match owner_cash_row.get(si).copied().filter(|_| !spec.strategies[si].tracker) {
                    Some(flow) => {
                        owner_cash += flow;
                        if flow != 0.0 { crate::stats::flow_free_profit(profit - flow, current, previous) } else { profit - flow }
                    }
                    None => profit,
                }
            }).collect();
            let account_profit = eq - prev_close_equity - owner_cash;
            profits.push(if owner_cash != 0.0 { crate::stats::flow_free_profit(account_profit, eq, prev_close_equity) } else { account_profit });
            match &native_statistics {
                Some(n) => {
                    let mut allocations: Vec<f64> = (0..s_count).map(|si| {
                        let st = &spec.strategies[si];
                        // X1 (543): the net curve's previous row for every strategy (D1: own_prev, the sizing basis, too)
                        let previous = prev_net_row.map_or(st.initial_capital, |row| row[si]);
                        let code = st.alloc_basis;
                        let value = if code == 1 || (code == 0 && n.dd_compounded[si] && st.combined_sizing && !st.tracker) {
                            prev_close_equity
                        } else if code == 2 || (code == 0 && n.dd_compounded[si]) { previous + st.native_offset }
                        else if code == 3 { st.initial_capital + st.native_offset }  // [PY] rt_start_
                        else { n.start[si] };
                        if code != 0 { value * st.alloc_scale } else { value }
                    }).collect();
                    allocations.push(if n.compounded[s_count] { prev_close_equity } else { spec.initial_capital });
                    cx.statistics.borrow_mut().advance(&profits, &allocations);
                }
                None => cx.statistics.borrow_mut().advance(&profits, &cx.allocation.borrow()),
            }
            if stats_lag_on { cx.statistics.borrow_mut().record(t); }
        }
        if let Some(book) = target_book.as_mut() { book.end_bar(); }
        prev_close_equity = eq;
        loss_latch.close(spec, eq);
        prev_gross.copy_from_slice(&equity[eq_row_start + 1..eq_row_start + 1 + s_count]);
        {
            let mut inv = cx.invested.borrow_mut();
            for si in 0..s_count {
                inv[si] = [exposure[exp_row_start + si * 2], exposure[exp_row_start + si * 2 + 1]];
            }
        }
        if account_interest_on { account_interest_curve.push(cx.interest.borrow()[s_count]); }
        lap(5, &mut clock);
        if spec.event_holdings {
            let base = t * n_sym;
            for &k in &pos.active {
                let st = &spec.strategies[k / n_sym];
                if !st.tracker { ev_close[base + k % n_sym] += pos[k].as_ref().unwrap().side_of(st) * pos[k].as_ref().unwrap().shares; }
            }
            // A dry run only where the next open can change the book: held positions, working orders, candidates or a
            // target owner deciding at the open.
            if t + 1 < n_rows && (!pos.active.is_empty() || !pending.is_empty() || row_start[t + 2] > row_start[t + 1]
                || !dry_rows[t + 1].is_empty() || open_targets) {
                dry_keep = Some(DryKeep { cx: cx.dry_save(), book: pos.keep(), cash, pending: pending.clone(),
                    last_dead: last_dead.clone(), realized: realized.clone(), cum_comm: cum_comm.clone(), mark: mark.clone(),
                    budgets: budgets.clone(), priority, held_list: held_list.clone(), exited_list: exited_list.clone(),
                    trades: trades.len(), dividends: dividend_events.len(), maintenance: maintenance.len(),
                    roll_totals: roll_totals.clone(), funding_totals: funding_totals.clone(),
                    maintenance_pending: maintenance_pending.clone(), maintenance_attempts: maintenance_attempts.clone(),
                    maintenance_status: maintenance_terminal_status, owner_flow_at,
                    loss_latch: (loss_latch.reference, loss_latch.latched), own_prev: own_prev.clone(),
                    entry_signals: entry_signals.clone(), target: target_book.as_ref().map(|book| book.dry_save()) });
                dry = true;
                dry_count += 1;
                dry_row.as_ref().unwrap().store(t + 1, std::sync::atomic::Ordering::Relaxed);
                local.dry.store(t + 1, std::sync::atomic::Ordering::Relaxed);
                cx.orders.as_ref().unwrap().0.set(t + 1);
            } else if t + 1 < n_rows {
                ev_open[base..base + n_sym].copy_from_slice(&ev_close[base..base + n_sym]);
            }
        }
        t += 1;
    }
    let event_holdings = spec.event_holdings.then(|| EventHoldings { close: ev_close, open: ev_open, n_sym, dry_rows: dry_count });
    if timing {
        let ns = |k: usize| ALLOC_NS[k].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
        eprintln!("rust timing: allocation setup {:.2} candidate checks {:.2} fills {:.2}", ns(0), ns(1), ns(2));
        eprintln!("rust timing: loop parts start+open exits {:.2} open marks {:.2} main alloc {:.2} intrabar+reentry {:.2} close side {:.2} marking {:.2}",
            tm[0], tm[1], tm[2], tm[3], tm[4], tm[5]);
    }
    if spec.maintenance_action_mode=="schedule_conservative" && maintenance_terminal_status.is_none() && maintenance_pending.iter().any(|&v|v) {
        maintenance_terminal_status=Some(if maintenance_pending.iter().enumerate().any(|(k,&queued)|queued&&pos[k].is_some()) {"end_of_data_pending"} else {"end_of_data_forced_flat"});
    }
    let open_positions = pos
        .iter()
        .enumerate()
        .filter_map(|(k, p)| p.as_ref().map(|p| (k / n_sym, k % n_sym, p.entry_row)))
        .collect();
    let open_rates = pos.iter().flatten().map(|p| p.rate).collect();
    // Row 4 ([PY] driver.py final-row positions capture): the values of the same open positions. The fraction is the
    // held shares' stored ordered fraction ([PY] _stored_ordered_fraction(held_=True), as position_item).
    let open_position_values = pos
        .iter()
        .enumerate()
        .filter_map(|(k, p)| p.as_ref().map(|p| {
            let (si, j) = (k / n_sym, k % n_sym);
            let st = &spec.strategies[si];
            let price = if st.order_price_explicit { p.anchor } else { p.fill_price };
            let fraction = if p.fraction_basis.is_finite() && p.fraction_basis > 0.0 && price.is_finite() && price > 0.0 {
                p.shares.abs() * price * cx.pv_in(j, p) / p.fraction_basis } else { f64::NAN };
            (p.shares, p.fill_price, p.side_of(st), fraction, p.allocation_basis, mark[j])
        }))
        .collect();
    // Row 4 AllocNow ([PY] driver.py positions capture: the account for an account-sized real strategy, else
    // _alloc_basis_values(net + alloc_own_offset, account, net) with net the strategy equity less its commissions
    // under shared cash), at the final close.
    let final_allocation = spec.strategies.iter().enumerate().map(|(si, st)| {
        let own = if spec.shared_cash && !st.tracker { prev_gross[si] - cum_comm[si] } else { prev_gross[si] };
        if st.combined_sizing && !st.tracker { prev_close_equity } else {
            match st.alloc_basis {
                1 => prev_close_equity * st.alloc_scale,
                2 => (own + st.native_offset) * st.alloc_scale,
                3 => (st.initial_capital + st.native_offset) * st.alloc_scale,
                _ => own + st.native_offset,
            }
        }
    }).collect();
    // Wave Q9 ([PY] driver.py end of run_simulation): a declared QtyRound/PriceRound step that is not finite where a
    // fill read it, once per strategy, field and symbol (the first such row in fill order: closed trades, then the
    // entries of positions still open). QtyRound reads the decision row, PriceRound the fill rows.
    let mut round_missing = Vec::new();
    for si in 0..s_count {
        for (label, name) in [(0u8, "qty_round"), (1u8, "price_round")] {
            if label == 0 && spec.qty_lot_size > 0.0 { continue; }
            let Some(id) = field(&spec.strategies[si], name) else { continue };
            let mut first: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
            let open = pos.iter().enumerate().filter_map(|(k, p)| p.as_ref().filter(|_| k / n_sym == si)
                .map(|p| (k % n_sym, p.entry_row, None, p.src)));
            let fills: Vec<(usize, usize, Option<usize>, usize)> = trades.iter().filter(|tr| tr.strategy == si)
                .map(|tr| (tr.symbol, tr.entry_row, Some(tr.exit_row), tr.src)).chain(open).collect();
            for (j, entry_row, exit_row, src) in fills {
                let rows = if label == 0 { vec![(entry_row, Some(src))] } else {
                    std::iter::once(entry_row).chain(exit_row).map(|r| (r, Some(local.at(j, r)).filter(|&b| b != usize::MAX))).collect()
                };
                for (row, bar) in rows {
                    let step = match bar { Some(b) => cx.eval(si, j, id, Some(b), &PosCtx::default(), &pos)?, None => f64::NAN };
                    if !step.is_finite() { first.entry(j).or_insert(row); }
                }
            }
            round_missing.extend(first.into_iter().map(|(j, row)| (si, label, j, row)));
        }
    }
    if std::env::var_os("PHOTON_RUST_TIMING").is_some() {
        eprintln!("rust timing: candidates merge + portfolio pass {:.2}s", started.elapsed().as_secs_f64());
    }
    if crate::prof::on() { crate::prof::add("stage: merge + portfolio pass (process cpu)", crate::prof::process_cpu() - process_started); }
    cx.compact_refused();
    let mut item_row = Vec::new();
    for &(si, node) in &spec.item_row {
        for j in 0..n_sym {
            let bar = local.at(j, n_rows - 1);
            item_row.push(match node.filter(|_| bar != usize::MAX) {
                Some(id) => cx.eval(si, j, id, Some(bar), &PosCtx::default(), &pos)?,
                None => f64::NAN,
            });
        }
    }
    let refused = cx.refused_kept.take();
    let pnl = cx.pnl.as_ref().map(|book| book.take());
    let target = target_book.as_ref().map(|book| book.records(&pos, spec));
    Ok(Outcome { target, item_row, trades, equity, net, exposure, final_cash: cash, entry_signals, open_positions,
        open_position_values, final_allocation, open_books, open_rates, dividend_events,
        warnings: cx.warnings.into_inner(), round_missing, sub_tick, funding: funding_totals,
        account_events: cx.account_events.into_inner(), interest: cx.interest.into_inner(), account_interest_curve,
        roll_costs:roll_totals, maintenance, maintenance_terminal_status,
        refused, nonfinite: cx.nonfinite.into_inner(), dropped_entries, pnl, orders: cx.orders.filter(|_| spec.orders_mode).map(|(_, export)| export.into_inner()), event_holdings })
}

/// A strategy's equity at the row's marks, as the bar's equity mark values it ([PY] _strategy_equity_at_prices).
fn seed_strategy_equity(cx: &Ctx, pos: &Book, mark: &[f64], realized: &[f64], cum_comm: &[f64], si: usize) -> f64 {
    let st = &cx.spec.strategies[si];
    let n_sym = cx.n_sym;
    let factor = cx.pv_factor.unwrap_or(1.0);
    let separate = !st.tracker && !cx.spec.shared_cash;
    let items: Vec<(usize, f64)> = pos.active.iter().filter(|&&k| k / n_sym == si).map(|&k| {
        let (p, j) = (pos[k].as_ref().unwrap(), k % n_sym);
        let side = p.side_of(st);
        let value = if separate { side * p.shares * mark[j] * cx.pv_term(j) }
            else { side * p.shares * (mark[j] - p.fill_price) * cx.pv_term(j) };
        (j, if value.is_nan() { 0.0 } else { value })
    }).collect();
    if separate { return cx.strategy_cash.borrow()[si] + numpy_sum_sparse(n_sym, &items) * factor; }
    let mut pnl = realized[si] + numpy_sum_sparse(n_sym, &items) * factor;
    if !cx.spec.owner_flows.is_empty() && !st.tracker { pnl += cx.owner_carry.borrow()[si]; }
    if st.tracker { pnl += cx.carry.borrow()[si]; pnl -= cum_comm[si]; }
    st.initial_capital + pnl
}

/// [PY] driver.py _seed_book_transfer: a seeded (+1) or removed (-1) position moves between cash and the book at the
/// row's close, keeping the account's and the strategy's equity.
fn seed_transfer(cx: &Ctx, pos: &Book, k: usize, t: usize, mark: &[f64], direction: f64, cash: &mut f64,
                 realized: &mut [f64]) -> Result<(), String> {
    let st = &cx.spec.strategies[k / cx.n_sym];
    let p = pos[k].as_ref().unwrap();
    book_transfer(cx, k, t, mark, direction * p.side_of(st) * p.shares, p.fill_price, cash, realized)
}

/// [PY] driver.py _seed_book_transfer of `signed` shares held at `fill_price` (+: into the book).
#[allow(clippy::too_many_arguments)]
fn book_transfer(cx: &Ctx, k: usize, t: usize, mark: &[f64], signed: f64, fill_price: f64, cash: &mut f64,
                 realized: &mut [f64]) -> Result<(), String> {
    let (si, j) = (k / cx.n_sym, k % cx.n_sym);
    let px = mark[j];
    if !(px.is_finite() && px > 0.0) {
        return Err(format!("seed: {:?} has no close at the seed bar to value its position (row {t})", cx.symbols[j].name));
    }
    let st = &cx.spec.strategies[si];
    let cash_delta = -signed * px * cx.pv(j);
    let realized_delta = -signed * (px - fill_price) * cx.pv(j);
    realized[si] += realized_delta;
    cx.own_realized.borrow_mut()[si] = realized[si];
    if st.tracker { return Ok(()); }
    *cash += cash_delta;
    cx.cash_delta(si, cash_delta, *cash);
    cx.account_event(si as i64, j as i64, "trade_principal", cash_delta, 0.0, 0.0, "free_cash");
    cx.account_event(si as i64, j as i64, "realized_pnl", 0.0, realized_delta, 0.0, "free_cash");
    Ok(())
}

/// [PY] driver.py _seed_lifecycle: the supplied lifecycle values (engine::SEED_VALUES order) of a seed position. The
/// close watermarks are never taken from the seed: [PY] rebuilds them from the price history.
/// `keys`: the periods of the levels a clock freezes, on the seed row. `rests`: the owner has that resting level.
fn seed_lifecycle(cx: &Ctx, p: &mut Pos, si: usize, j: usize, kind: Option<&str>, values: &[Option<f64>],
                  keys: Option<(i64, i64)>, rests: [bool; 2]) -> Result<(), String> {
    let v = |index: usize| values.get(index).copied().flatten();
    if let Some(x) = v(0) { p.entry_qty = x; }
    if let Some(x) = v(1) { p.exit_num = x; p.exit_num_open = x; }
    // a clock of its own counts from the entry row; an older core supplied another count of it
    if let (Some(x), None) = (v(2), &cx.own_bars[si]) { p.bars_held = x; p.bars_prev = x; }
    if let Some(x) = v(3) { p.raw_fill = x; }
    for (index, slot) in [(4, 0), (5, 1)] {
        if let Some(x) = v(index) { p.marks[slot] = x; p.marks_prev[slot] = x; }
    }
    if cx.spec.track_excursions {
        if let Some(x) = v(8) { p.excursions[0] = x; }
        if let Some(x) = v(9) { p.excursions[1] = x; }
        p.excursions_prev = p.excursions;
    }
    if let Some(x) = v(10) { p.entry_commission = x; }
    if let (Some(x), true) = (v(11), p.tside != 0.0) {
        p.seed_raw = x;
    } else if let Some(x) = v(11) {
        // the core keeps one raw entry price: FillPrice under rt_fillprice_pre_fee and the trade's raw entry
        if x != p.raw_fill {
            return Err(format!("Rust Orders seed import: raw_entry_open {x} differs from the position's fill_price {}", p.raw_fill));
        }
    }
    if let Some(x) = v(12) { p.allocation_basis = x; }
    // spec.py imports entry_qty_price_open only for a QtyPrice: OrderPrice owner
    if let Some(x) = v(20) { p.anchor = x; }
    if let Some(x) = v(13) {
        if x != p.fraction_basis {
            p.fraction_basis = x;
            // [PY] _stored_ordered_fraction: the order price of a QtyPrice: OrderPrice position, else its fill
            let price = v(20).unwrap_or(p.fill_price);
            p.fraction = if x > 0.0 { p.entry_qty * price * cx.pv(j) / x } else { f64::NAN };
        }
    }
    if let Some(x) = v(14) { p.funding = x; }
    if let Some(x) = v(15) { p.roll_costs = 0.0 - x; }  // [PY] the signed cash flow, the core keeps the cost
    if let Some(x) = v(16) { p.dividends = x; }
    if let Some(x) = v(17) { p.margin_unit = x; }
    if let Some(x) = v(18) { p.target_shares = x; }
    if let Some(x) = v(21) { p.entry_trade_value = x; }
    // a level's row says the seed knows it: its value is absent before the first level and after a failed one
    for family in 0..2 {
        if let Some(row) = v(24 + family) {
            p.prev_exit[family] = v(22 + family).unwrap_or(f64::NAN);
            p.prev_exit_row[family] = row as i64;
        }
    }
    // a frozen level rests to the end of its period; one without a price has filled its part, or there was none
    if let Some((stop, limit)) = keys {
        if let Some(qty) = v(27).filter(|_| rests[0]) { p.level_day.0 = stop; p.levels.0 = v(26); p.level_qty.0 = qty; }
        if let Some(qty) = v(29).filter(|_| rests[1]) { p.level_day.1 = limit; p.levels.1 = v(28); p.level_qty.1 = qty; }
    }
    if let Some(kind) = kind {
        p.entry_kind = match kind {
            "market" => "market", "limit" => "limit", "stop" => "stop",
            // [PY] a target slot never sets entry_kind_open (its seed carries "")
            "" if p.tside != 0.0 => "",
            other => return Err(format!("Rust Orders seed import: entry_kind_open {other:?}")),
        };
    }
    Ok(())
}

/// The elapsed-bar offset of a seed position on a plain clock (no session, Daily, Weekly or scheduled clock): the
/// symbol's bars since entry, as a position entered there counts them, less its imported counter.
fn seed_held_offset(cx: &Ctx, local: &Local, p: &mut Pos, si: usize, j: usize, t: usize) {
    if cx.own_bars[si].is_some() { return; }
    let b = cx.symbols[j].execution();
    let bars = (p.entry_row + 1..=t).filter(|&r| {
        let i = local.at(j, r);
        i != usize::MAX && b.c(i).is_finite()
    }).count() as f64;
    p.held_offset = 1.0 + bars - p.bars_held;
}

/// [PY] _category_value_for_current_bar: a seeded or adopted position's entry category on row `t` (0 without a
/// Category field), so a nonzero category occupies its MaxSameCategory slot.
fn seed_category(cx: &Ctx, si: usize, j: usize, t: usize, local: &Local, pos: &Book) -> Result<i64, String> {
    let st = &cx.spec.strategies[si];
    let Some(id) = cx.category_field[si] else { return Ok(0); };
    // [PY] _category_value_for_current_bar: the entry category matrix at this row, which holds the previous row's
    // value unless the strategy enters at this close (compiler.py shift_entry_context)
    if st.scheduled || st.daily || st.weekly || st.clock_id.is_some() {
        return Err("Rust Orders seed import: MaxSameCategory on a scheduled entry clock (the seed position's category row)".into());
    }
    // [PY] compiler.py shift_entry_context: an implicit same-bar open entry reads its own row
    let row = if st.entry_time == "this_close" || st.same_bar_open { Some(t) } else { t.checked_sub(1) };
    let i = row.map_or(usize::MAX, |row| local.at(j, row));
    let value = if i == usize::MAX { 0.0 } else { cx.eval(si, j, id, Some(i), &PosCtx::default(), pos)? };
    // [PY] the compiler checks integers only on eligible setups and rounds the matrix (np.rint); a missing or
    // infinite value is 0
    let value = if value.is_finite() { value.round_ties_even() } else { 0.0 };
    if value.abs() >= i64::MAX as f64 {
        return Err(format!("{}: Category must resolve to a finite integer", st.name));
    }
    Ok(value as i64)
}

/// A position held from `entry_row` at `price` without an entry fill (a seed or an adopted broker entry): the
/// lifecycle of a fresh entry, which the caller completes.
fn held_pos(local: &Local, j: usize, quantity: f64, entry_row: usize, price: f64, marks: [f64; 4]) -> Pos {
    let src = entry_row.saturating_sub(local.first[j]).min(local.len[j].saturating_sub(1));
    Pos { tside: 0.0, shares: quantity.abs(), pyramid_level: 0, entry_qty: quantity.abs(), exit_num: 0.0,
        category: 0, fill_price: price, rate: 1.0, raw_fill: price, anchor: price, entry_row,
        bars_held: 0.0, bars_prev: 0.0, entry_commission: 0.0, dividends: 0.0, roll_costs: 0.0, funding: 0.0,
        margin_unit: 0.0, entry_trade_value: 0.0, entry_kind: "market", allocation_basis: 0.0, fraction: f64::NAN,
        fraction_basis: f64::NAN, exit_queued: false, open_due: false, session_close_decision: None, queued_qty: 1.0, src, level_day: (-1, -1), levels: (None, None),
        level_qty: (1.0, 1.0), marks, marks_prev: marks, excursions: [0.0, 0.0], excursions_prev: [0.0, 0.0],
        prev_exit: [f64::NAN; 2], prev_exit_row: [-1; 2], exit_drain: 0.0, exit_num_open: 0.0, target_shares: 0.0,
        held_offset: 0.0, seed_raw: f64::NAN }
}

/// [PY] driver.py _apply_step_inputs, the deferred entries: a broker entry fill withheld while its symbol had no usable
/// bar is adopted at the booking row `t`'s close, after the row's fills and native exits and before its broker exit
/// feedback and seed. Its quantity and price come into row `t`'s units from each fill's own execution row; the
/// model-open form takes row `t`'s open. A fresh position is held from its entry row with the lifecycle a native entry
/// there would have (BarsHeld, watermarks and excursions rebuilt from the history); an addition to a held position
/// averages the price in and keeps the holding's entry row and lifecycle, and its frozen exit levels are set again.
/// Cash moves at the close as a seed's ([PY] _seed_book_transfer): no trade, no entry commission.
#[allow(clippy::too_many_arguments)]
fn adopt_deferred(cx: &Ctx, e: &crate::strat::DeferredEntry, t: usize, local: &Local,
                  held_due: &dyn Fn(usize, usize, usize) -> bool, prev_gross: &[f64], pos: &mut Book,
                  pending: &mut Vec<Order>, mark: &[f64], cash: &mut f64, realized: &mut [f64],
                  maintenance_pending: &mut [bool], target_book: Option<&mut target::TargetBook>) -> Result<(), String> {
    let spec = cx.spec;
    let (si, j) = (e.owner, e.symbol);
    let (st, k) = (&spec.strategies[si], si * cx.n_sym + j);
    let refuse = |what: &str| -> Result<(), String> { Err(format!("deferred entry: {what}")) };
    if e.in_gap {
        return refuse("between stored bars (its close watermarks and bars held do not survive the seed round trip)");
    }
    if st.intraday_daily_clock {
        return refuse("on a Daily clock over intraday bars (the seed round trip does not carry the close it held)");
    }
    // [PY] each part from its own execution row's units (a merged fill's entry row can follow a split its earlier
    // parts preceded); the cost of a real price is unchanged by a split
    let (quantity, price) = if e.parts.is_empty() {
        let ratio = cx.split_r(j, Some(e.entry_row));
        (e.quantity * ratio, e.price.map(|px| px / ratio))
    } else {
        let total: f64 = e.parts.iter().map(|&(row, q, _)| q * cx.split_r(j, Some(row))).sum();
        let cost: f64 = e.parts.iter().map(|&(_, q, px)| q * px.unwrap_or(f64::NAN)).sum();
        (total.copysign(e.quantity), e.price.map(|_| cost / total))
    };
    let price = match price {
        Some(px) => px,
        None => {
            let i = local.at(j, t);
            let open = if i == usize::MAX { f64::NAN } else { cx.symbols[j].execution().o(i) };
            if !(open.is_finite() && open > 0.0) { return Err("deferred entry requires a valid model open".into()); }
            open
        }
    };
    let (mut quantity, mut price, mut entry_row) = (quantity, price, e.entry_row);
    let mut held_kind: Option<&'static str> = None;
    let mut target_lots: Option<(f64, Vec<[f64; 6]>)> = None;
    if st.target.is_some() {
        // [PY] a deferred target entry: the shares leave the working order and join the slot's lots (oldest first);
        // an addition re-adopts the whole slot from its oldest lot at the lots' average execution price
        let book = target_book.ok_or("deferred entry: a target owner without the target book")?;
        let side = if quantity > 0.0 { 1.0 } else { -1.0 };
        if pos[k].as_ref().is_some_and(|p| p.tside != side) {
            return Err("deferred target entry opposes an existing holding; apply its close first".into());
        }
        book.trim_work(k, quantity);
        let mut lots = book.lots_of(k);
        lots.push([quantity.abs(), entry_row as f64, price, price, 0.0, 0.0]);
        lots.sort_by(|a, b| a[1].total_cmp(&b[1]));
        if let Some(p) = pos[k].as_ref() {
            // [PY] an addition keeps the holding's entry kind only for a fill that names its own kind
            held_kind = Some(if e.kind.is_some() { p.entry_kind } else { "market" });
            seed_transfer(cx, pos, k, t, mark, -1.0, cash, realized)?;
            pos.clear(k);
            book.seed_slot(k, 0.0, &[]);
        }
        let total = target::pysum(lots.iter().map(|l| l[0]));
        entry_row = lots[0][1] as usize;
        price = target::pysum(lots.iter().map(|l| l[0] * l[2])) / total;
        quantity = side * total;
        target_lots = Some((side, lots));
        book.seed_slot(k, side, &target_lots.as_ref().unwrap().1);
    }
    let q = quantity.abs();
    // the symbol's imported margin, which no fill moment changes (spec.py refuses an owner's FuturesMargin formula)
    let unit = if cx.margin_on { spec.symbol_margin.get(j).copied().unwrap_or(0.0) } else { 0.0 };
    if let Some(p) = pos.get_mut(k) {
        // With named missed_open rows, an addition to a waiting NextOpen exit is refused: the live step reruns on
        // Python (owner ruling, Choice 1).
        if queued_at_open(st, p)
            && spec.orders_step_inputs.as_ref().is_some_and(|inputs| !inputs.missed_open.is_empty()) {
            return refuse(&format!("missed_open_rows: addition to a waiting exit of {:?} on {:?} at row {t}",
                st.name, cx.symbols[j].name));
        }
        // An addition: the model open of a model-open fill averages in too (a deliberate difference, KNOWN_BUGS), and so
        // does the symbol's margin when it has changed since the entry ([PY] books the whole position at today's).
        let total = p.shares + q;
        if (p.margin_unit == 0.0) != (unit == 0.0) {
            return refuse(&format!("addition of {:?} on {:?}: its symbol's margin began or ended after the entry",
                st.name, cx.symbols[j].name));
        }
        if unit != p.margin_unit { p.margin_unit = (p.shares * p.margin_unit + q * unit) / total; }
        p.fill_price = (p.shares * p.fill_price + q * price) / total;
        p.raw_fill = (p.shares * p.raw_fill + q * price) / total;
        p.anchor = p.raw_fill;
        p.shares = total;
        p.entry_qty += q;
        // the levels frozen for the day read the old FillPrice and share count ([PY] reseeding clears them)
        p.level_day = (-1, -1);
        p.levels = (None, None);
        p.level_qty = (1.0, 1.0);
        // a market exit queued before the addition sized its frozen fraction for the old holding ([PY] reseeding
        // clears pend_exit_mkt); the strategy decides again on the combined position
        (p.exit_queued, p.open_due) = (false, false);
        p.queued_qty = 1.0;
        let signed = p.side_of(st) * q;
        pending.retain(|o| !(o.strategy == si && o.symbol == j));
        return book_transfer(cx, k, t, mark, signed, price, cash, realized);
    }
    let kind: &'static str = match (held_kind, e.kind.as_deref()) {
        (Some(kind), _) => kind,
        (None, None | Some("market")) => "market",
        (None, Some("limit")) => "limit",
        (None, Some("stop")) => "stop",
        (None, Some(other)) => return refuse(&format!("entry kind {other:?}")),
    };
    // [PY] a realized fill cannot use the range of its own bar, unless it is from before the booking bar and its
    // time was clamped to it (a fill between stored bars, which also drops its entry row's close, is refused above);
    // a target addition's older lots still define its lifecycle
    let skip_range = e.price.is_some() && !(e.before_bar && entry_row == t) && !(held_kind.is_some() && entry_row != t);
    let close_entry = matches!(st.entry_time.as_str(), "this_close" | "next_close");
    // [PY] _seed_marks: the marks from the history in row t's units; a close entry takes the range from the row after it
    let b = cx.symbols[j].execution();
    let side = target_lots.as_ref().map_or(st.side, |(side, _)| *side);
    let (mut high, mut low, mut close_high, mut close_low) = (price, price, f64::NAN, f64::NAN);
    let (mut mae, mut mfe) = (0.0f64, 0.0f64);
    for r in entry_row + (skip_range || close_entry || (st.market_close && kind == "market")) as usize..=t {
        let i = local.at(j, r);
        if i == usize::MAX { continue; }
        let ratio = cx.split_r(j, Some(r));
        let (h, l) = (b.h(i) / ratio, b.l(i) / ratio);
        if h.is_finite() { high = high.max(h); }
        if l.is_finite() { low = low.min(l); }
        if spec.track_excursions {
            let (worst, best) = if side > 0.0 { (l, h) } else { (h, l) };
            mae = mae.min((worst / price - 1.0) * side);
            mfe = mfe.max((best / price - 1.0) * side);
        }
    }
    for r in entry_row..=t {
        let i = local.at(j, r);
        if i == usize::MAX { continue; }
        let c = b.c(i) / cx.split_r(j, Some(r));
        if c.is_finite() {
            close_high = if close_high.is_finite() { close_high.max(c) } else { c };
            close_low = if close_low.is_finite() { close_low.min(c) } else { c };
        }
    }
    let mut p = held_pos(local, j, quantity, entry_row, price, [high, low, close_high, close_low]);
    if let Some((side, lots)) = &target_lots {
        p.tside = *side;
        p.seed_raw = price;  // [PY] _seed_position: raw_entry_open is the adoption price
        p.raw_fill = target::pysum(lots.iter().map(|l| l[0] * l[3])) / q;
        p.anchor = p.raw_fill;
    }
    p.margin_unit = unit;
    p.excursions = [mae, mfe];
    p.excursions_prev = p.excursions;
    p.entry_kind = kind;
    if cx.trade_values_on() { p.entry_trade_value = f64::NAN; }
    // [PY] 1 on the entry row (0 for a target slot that enters ThisClose), then each held row's _bars_held_due through t
    let start = (st.target.is_none() || st.entry_time != "this_close") as u8 as f64;
    p.bars_prev = (entry_row + 1..t).fold(start, |n, r| n + held_due(si, j, r) as u8 as f64);
    p.bars_held = p.bars_prev + (t > entry_row && held_due(si, j, t)) as u8 as f64;
    // [PY] entry_allocation_open: the owner's equity at the previous close
    p.allocation_basis = prev_gross[si].max(0.0);
    p.fraction_basis = p.allocation_basis;
    p.fraction = if p.fraction_basis > 0.0 { q * price * cx.pv(j) / p.fraction_basis } else { f64::NAN };
    if uses_categories(spec) {
        p.category = seed_category(cx, si, j, t, local, pos)?;
    }
    pending.retain(|o| !(o.strategy == si && o.symbol == j));
    pos.open(k, p);
    if !maintenance_pending.is_empty() { maintenance_pending[k] = false; }
    seed_transfer(cx, pos, k, t, mark, 1.0, cash, realized)
}

/// [PY] driver.py _apply_step_inputs, the seed: replace the seeded owners' book without trades (a position equal to
/// its seed position is kept and takes the supplied lifecycle; any other is removed or created), then restore each
/// history owner's equity curve, commissions, carry and equity, then the per-owner equity.
#[allow(clippy::too_many_arguments)]
fn apply_seed(cx: &Ctx, seed: &crate::strat::SeedInput, t: usize, local: &Local, pos: &mut Book, pending: &mut Vec<Order>,
              mark: &[f64], cash: &mut f64, realized: &mut [f64], cum_comm: &mut [f64], equity: &mut [f64],
              net: &mut [f64], maintenance_pending: &mut [bool], mut target_book: Option<&mut target::TargetBook>,
              held_due: &dyn Fn(usize, usize, usize) -> bool, prev_gross: &[f64], plan: &crate::clock::DayPlan) -> Result<(), String> {
    let spec = cx.spec;
    let n_sym = cx.n_sym;
    let refuse = |what: &str| -> Result<(), String> { Err(format!("Rust Orders seed import: {what}")) };
    // Program forms whose continuation the seed does not carry or the core does not rebuild ([PY] refuses some too).
    if cx.statistics_on { return refuse("a formula reads RealTest statistics (S.*), which are not restored"); }
    if cx.trade_log_on { return refuse("a formula reads closed trades (T.*, TradeStat), which are not restored"); }
    if cx.pnl.is_some() { return refuse("include_pnl_attribution"); }
    let count_categories = uses_categories(spec);
    let mut owners = seed.owners.clone();
    owners.sort_unstable();
    owners.dedup();
    let wanted: std::collections::HashMap<(usize, usize), &(usize, usize, f64, usize, f64, Option<String>, Vec<Option<f64>>)> =
        seed.positions.iter().map(|w| ((w.0, w.1), w)).collect();
    let seed_lots: std::collections::HashMap<(usize, usize), &Vec<[f64; 6]>> =
        seed.target_lots.iter().map(|(si, j, lots)| ((*si, *j), lots)).collect();
    for &si in &owners {
        let st = &spec.strategies[si];
        for j in 0..n_sym {
            let k = si * n_sym + j;
            let want = wanted.get(&(si, j)).copied();
            if let Some(p) = pos[k].as_ref() {
                if let Some(w) = want {
                    let lots_same = match (seed_lots.get(&(si, j)), target_book.as_deref()) {
                        (Some(lots), Some(book)) if st.target.is_some() => book.seed_lots_match(k, p.tside, lots),
                        _ => true,
                    };
                    if p.side_of(st) * p.shares == w.2 && p.entry_row == w.3 && p.fill_price == w.4 && lots_same {
                        // the model already holds exactly this position
                        let p = pos.get_mut(k).unwrap();
                        seed_lifecycle(cx, p, si, j, w.5.as_deref(), &w.6, frozen_level_keys(cx, si, j, plan, t),
                resting_exit_ids(&spec.strategies[si]).map(|id| id.is_some()))?;
                        seed_held_offset(cx, local, p, si, j, t);
                        continue;
                    }
                }
                seed_transfer(cx, pos, k, t, mark, -1.0, cash, realized)?;
                pos.clear(k);
                if st.target.is_some() { if let Some(book) = target_book.as_deref_mut() { book.seed_slot(k, 0.0, &[]); } }
                if !maintenance_pending.is_empty() { maintenance_pending[k] = false; }
            }
            let Some(&(_, _, quantity, entry_row, price, ref kind, ref values)) = want else { continue; };
            let supplied = |index: usize| values.get(index).copied().flatten().is_some();
            // [PY] _seed_position rebuilds what the seed leaves out (a position from an owner or broker book, as a
            // portfolio-changing deploy or a rollback seeds it); a supplied value replaces the rebuilt one. Two it
            // cannot rebuild with the Python meaning stay refused.
            if field(st, "futures_margin").is_some() && !supplied(17) {
                return refuse(&format!("seed position of {:?} on {:?} without lifecycle futures_margin_unit: the core \
                    does not rebuild it from history", st.name, cx.symbols[j].name));
            }
            // [PY] _apply_step_inputs: without its known level a trailing stop would start lower
            for (family, name) in ["PrevExitStop", "PrevExitLimit"].into_iter().enumerate() {
                if cx.owner_reads_prev_exit[si][family] && !supplied(24 + family) {
                    return refuse(&format!("the previous exit level ({name}) of {:?} on {:?} is not in the saved state; \
                        close that position before this book takes over", st.name, cx.symbols[j].name));
                }
            }
            if kind.is_none() && st.intraday_daily_clock {
                return refuse(&format!("seed position of {:?} on {:?} without lifecycle entry_kind_open on a Daily \
                    clock over intraday bars", st.name, cx.symbols[j].name));
            }
            // [PY] _seed_marks: the close watermarks from the entry row's close through this row's, in this row's
            // split units; a missing close changes nothing
            let b = cx.symbols[j].execution();
            let (mut close_high, mut close_low) = (f64::NAN, f64::NAN);
            let mut factor = 1.0;
            for r in (entry_row..=t).rev() {
                let i = local.at(j, r);
                if i == usize::MAX { continue; }
                let value = b.c(i) / factor;
                if value.is_finite() {
                    close_high = if close_high.is_finite() { close_high.max(value) } else { value };
                    close_low = if close_low.is_finite() { close_low.min(value) } else { value };
                }
                if let Some(id) = spec.split_node {
                    let ratio = cx.cols[j][&id].at(i);
                    if ratio.is_finite() && ratio != 0.0 && ratio != 1.0 { factor *= ratio; }
                }
            }
            // [PY] _seed_marks: the range marks and excursions from the entry row (a close entry from the row after it), BarsHeld from the entry row's count plus each held row's due count
            let close_entry = matches!(st.entry_time.as_str(), "this_close" | "next_close");
            let side = if quantity > 0.0 { 1.0 } else { -1.0 };
            let (mut high, mut low, mut mae, mut mfe) = (price, price, 0.0f64, 0.0f64);
            for r in entry_row + (close_entry || (st.market_close && kind.as_deref().unwrap_or("market") == "market")) as usize..=t {
                let i = local.at(j, r);
                if i == usize::MAX { continue; }
                let ratio = cx.split_r(j, Some(r));
                let (h, l) = (b.h(i) / ratio, b.l(i) / ratio);
                if h.is_finite() { high = high.max(h); }
                if l.is_finite() { low = low.min(l); }
                if spec.track_excursions {
                    let (worst, best) = if side > 0.0 { (l, h) } else { (h, l) };
                    mae = mae.min((worst / price - 1.0) * side);
                    mfe = mfe.max((best / price - 1.0) * side);
                }
            }
            let mut p = held_pos(local, j, quantity, entry_row, price, [high, low, close_high, close_low]);
            p.excursions = [mae, mfe];
            p.excursions_prev = p.excursions;
            if cx.trade_values_on() { p.entry_trade_value = f64::NAN; }
            let start = (st.target.is_none() || st.entry_time != "this_close") as u8 as f64;
            if !supplied(2) || cx.own_bars[si].is_some() {
                p.bars_prev = (entry_row + 1..t).fold(start, |n, r| n + held_due(si, j, r) as u8 as f64);
                p.bars_held = p.bars_prev + (t > entry_row && held_due(si, j, t)) as u8 as f64;
            }
            // [PY] entry_allocation_open: the owner's equity when the step inputs apply (its previous close); a
            // supplied value keeps the seed_lifecycle rule
            if !supplied(12) { p.allocation_basis = prev_gross[si].max(0.0); }
            if !supplied(13) {
                p.fraction_basis = prev_gross[si].max(0.0);
                p.fraction = if p.fraction_basis > 0.0 { quantity.abs() * price * cx.pv(j) / p.fraction_basis } else { f64::NAN };
            }
            if st.target.is_some() {
                // [PY] _seed_position: the slot's side and lots (the seed's, else one lot at its price and entry row);
                // shares and the two average prices come from the lots
                let side = if quantity > 0.0 { 1.0 } else { -1.0 };
                let lots = seed_lots.get(&(si, j)).map_or_else(|| vec![[quantity.abs(), entry_row as f64, price, price, 0.0, 0.0]],
                                                              |lots| (*lots).clone());
                let s0 = target::pysum(lots.iter().map(|l| l[0]));
                p.tside = side;
                p.seed_raw = price;  // [PY] _seed_position: raw_entry_open is the seed price
                p.shares = s0;
                p.entry_qty = s0;
                p.raw_fill = target::pysum(lots.iter().map(|l| l[0] * l[3])) / s0;
                p.fill_price = target::pysum(lots.iter().map(|l| l[0] * l[2])) / s0;
                match target_book.as_deref_mut() {
                    Some(book) => book.seed_slot(k, side, &lots),
                    None => return refuse("a target position without the target book"),
                }
            }
            // [PY] _seed_position: entry_kind_open "market" unless the seed names one (a target slot too)
            seed_lifecycle(cx, &mut p, si, j, Some(kind.as_deref().unwrap_or("market")), values,
                           frozen_level_keys(cx, si, j, plan, t), resting_exit_ids(&spec.strategies[si]).map(|id| id.is_some()))?;
            if !supplied(20) { p.anchor = p.raw_fill; }
            if count_categories {
                p.category = seed_category(cx, si, j, t, local, pos)?;
            }
            seed_held_offset(cx, local, &mut p, si, j, t);
            // [PY] _seed_position clears the slot's working entry
            pending.retain(|o| !(o.strategy == si && o.symbol == j));
            pos.open(k, p);
            if !maintenance_pending.is_empty() { maintenance_pending[k] = false; }
            seed_transfer(cx, pos, k, t, mark, 1.0, cash, realized)?;
        }
    }
    if let Some(book) = target_book.as_deref_mut() {
        book.seed_maps(cx, seed.prior_targets.as_deref(), seed.working_orders.as_deref());
    }
    let s_count = spec.strategies.len();
    for h in &seed.history {
        let (si, st) = (h.owner, &spec.strategies[h.owner]);
        for (index, &(row, value, net_value)) in h.curve.iter().enumerate() {
            let end = h.curve.get(index + 1).map_or(t + 1, |next| next.0);
            for r in row..end.min(t) {
                equity[r * (s_count + 1) + si + 1] = value;
                net[r * s_count + si] = net_value;
            }
        }
        let carry_delta = h.analytic_carry - cx.carry.borrow()[si];
        let net_cash_delta = carry_delta - (h.commission_paid - cum_comm[si]);
        cum_comm[si] = h.commission_paid;
        cx.own_commission.borrow_mut()[si] = cum_comm[si];
        cx.carry.borrow_mut()[si] = h.analytic_carry;
        let delta = h.equity - seed_strategy_equity(cx, pos, mark, realized, cum_comm, si);
        // [PY] shared real-owner attribution is gross; separate cash and trackers are net
        realized[si] += if !spec.shared_cash && !st.tracker { delta - net_cash_delta } else { delta };
        cx.own_realized.borrow_mut()[si] = realized[si];
        if !st.tracker {
            let cash_delta = if spec.shared_cash { delta + net_cash_delta } else { delta };
            *cash += cash_delta;
            cx.account_cash.set(*cash);
            // [PY] cum_exogenous_carry += carry_delta_ (a sole owner's OwnEquity)
            cx.account_postings.set(cx.account_postings.get() + carry_delta);
            if !spec.shared_cash { cx.strategy_cash.borrow_mut()[si] += delta; }
            if cash_delta != 0.0 { cx.account_event(-1, -1, "external_flow", cash_delta, 0.0, 0.0, "free_cash"); }
        }
    }
    if !seed.per_owner_equity.is_empty() {
        let mut total = 0.0;
        let deltas: Vec<(usize, f64)> = seed.per_owner_equity.iter()
            .map(|&(si, value)| (si, value - seed_strategy_equity(cx, pos, mark, realized, cum_comm, si))).collect();
        for (si, delta) in deltas {
            realized[si] += delta;
            cx.own_realized.borrow_mut()[si] = realized[si];
            if !spec.shared_cash { cx.strategy_cash.borrow_mut()[si] += delta; }
            total += delta;
        }
        *cash += total;
        cx.account_cash.set(*cash);
        if total != 0.0 { cx.account_event(-1, -1, "external_flow", total, 0.0, 0.0, "free_cash"); }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
/// How an exit's fill price was quoted (`exec_price_at`'s formula bar, price bar, cost route and route formula slot),
/// so `close` can price it again with the quantity it fills (sqrt_impact).
#[derive(Clone, Copy)]
struct Quote(Option<usize>, Option<usize>, usize, usize);

/// engine.session_risk daily_loss_limit ([PY] driver.py _session_loss): the session's reference equity and latch.
struct LossLatch { reference: f64, latched: bool }

impl LossLatch {
    /// A new session's reference is the prior close (the starting capital before any fee on the first row); then the
    /// row's entry gate, whose rows cancel the working entry orders ([PY] _expire_owner_period_orders).
    fn begin_row(&mut self, cx: &Ctx, t: usize, prev_close_equity: f64, pending: &mut Vec<Order>) {
        let spec = cx.spec;
        if !spec.loss_sessions.is_empty() && (t == spec.start_row || spec.loss_sessions[t] != spec.loss_sessions[t - 1]) {
            *self = LossLatch { reference: if t == spec.start_row { spec.initial_capital } else { prev_close_equity }, latched: false };
        }
        let gate = if spec.flatten_rows.get(t).is_some_and(|&row| row != 0) { Some("flatten_before_close") }
            else if self.latched { Some("daily_loss_limit") } else { None };
        cx.entry_gate.set(gate);
        if gate.is_some() { pending.retain(|o| spec.strategies[o.strategy].tracker); }
    }
    /// A close at or below the reference x (1 - limit) stops the entries for the rest of the session.
    fn close(&mut self, spec: &PortfolioSpec, equity: f64) {
        if !spec.loss_sessions.is_empty() && equity <= self.reference * (1.0 - spec.daily_loss_limit) { self.latched = true; }
    }
}

/// engine.session_risk flatten_bars_before_close ([PY] driver.py, before the open exits): on a window row every held
/// position (trackers exempt) sells whole at this open, a normal market exit (no ExitQty); one without an open waits
/// for the next window row.
#[allow(clippy::too_many_arguments)]
fn flatten_exits(cx: &Ctx, t: usize, local: &Local, bars_asof: &dyn Fn(&Pos, usize, usize, usize) -> f64, pos: &mut Book,
                 trades: &mut Vec<Trade>, cash: &mut f64, realized: &mut [f64], cum_comm: &mut [f64]) -> Result<(), String> {
    for k in pos.open_slots() {
        let (si, j) = (k / cx.n_sym, k % cx.n_sym);
        if cx.spec.strategies[si].tracker { continue; }
        let i = local.at(j, t);
        let open = if i != usize::MAX { cx.symbols[j].execution().o(i) } else { f64::NAN };
        if !(open.is_finite() && open > 0.0) { continue; }
        let cost_bar = cx.bar_before(si, j, i);
        let px = cx.exec_price_at(si, j, cost_bar, Some(i), open, open, true, OPEN_COST, OPEN_COST, pos)?;
        let bars = bars_asof(pos[k].as_ref().unwrap(), si, j, t);
        close(cx, pos, k, t, cost_bar, open, px, Quote(cost_bar, Some(i), OPEN_COST, OPEN_COST), "market", "open", bars, 1.0,
              trades, cash, realized, cum_comm)?;
    }
    Ok(())
}

/// engine.session_risk flatten_exit "session_close", after the close exits: at the close of a cutoff row (or of a
/// later window row, when the grid has no cutoff row) every held position (trackers exempt) without a queued exit
/// gets a session_close exit by that row's route: at the session close, or at the next bar's open after the MOC
/// deadline. A window row that ends after close - 3:00 (only without the cutoff row: spec.py refuses that route on
/// it) still sells at this session's close, never at the next session's open. A pending exit fills at its session's
/// last close, at the official close print when there is one (boundary "session_close").
#[allow(clippy::too_many_arguments)]
fn flatten_close_exits(cx: &Ctx, t: usize, local: &Local, session_close_rows: &std::collections::HashSet<(usize, usize)>,
                       prints: &HashMap<(usize, usize), f64>, bars_asof: &dyn Fn(&Pos, usize, usize, usize) -> f64,
                       pos: &mut Book, trades: &mut Vec<Trade>, cash: &mut f64, realized: &mut [f64],
                       cum_comm: &mut [f64]) -> Result<(), String> {
    let decision_row = cx.spec.flatten_rows.get(t).is_some_and(|&row| row != 0);
    for k in pos.open_slots() {
        let (si, j) = (k / cx.n_sym, k % cx.n_sym);
        let Some(p) = pos[k].as_ref() else { continue };
        if cx.spec.strategies[si].tracker || p.exit_queued || cx.settled_cells.borrow().get(k).copied().unwrap_or(false)
            || !(decision_row || p.session_close_decision.is_some()) { continue; }
        let last = session_close_rows.contains(&(t, j));
        let held = pos.get_mut(k).unwrap();
        let decision = held.session_close_decision.unwrap_or(t);
        if cx.spec.session_close_routes.get(decision) == Some(&1) {
            (held.session_close_decision, held.exit_queued, held.open_due, held.queued_qty) = (None, true, true, 1.0);
            continue;
        }
        if !last {
            held.session_close_decision = Some(decision);
            continue;
        }
        held.session_close_decision = None;
        let i = local.at(j, t);  // the session's last executable row of the symbol
        let raw = prints.get(&(t, j)).copied().unwrap_or_else(|| cx.symbols[j].execution().c(i));
        let px = cx.exec_price(si, j, i, raw, true, OPEN_COST, CLOSE_COST, pos)?;
        let bars = bars_asof(pos[k].as_ref().unwrap(), si, j, t);
        close(cx, pos, k, t, Some(i), raw, px, Quote(Some(i), Some(i), OPEN_COST, CLOSE_COST), "market", "session_close",
              bars, 1.0, trades, cash, realized, cum_comm)?;
    }
    Ok(())
}

/// Whether a session_close decision made at row `d` belongs to a session that ended before row `t`: a later regular
/// session has begun by `t` (an unfinished last session never ends here).
fn close_session_ended(spec: &PortfolioSpec, d: usize, t: usize) -> bool {
    let ranges = &spec.session_close_ranges;
    let next = ranges.partition_point(|&(first, _, _)| first <= d);
    ranges.get(next).is_some_and(|&(first, _, _)| first <= t)
}

/// A market exit waits for an open: a NextOpen rule's, or a session_close exit routed to an open (owner 608).
fn queued_at_open(st: &StrategySpec, p: &Pos) -> bool {
    p.exit_queued && matches!(st.exit_time.as_str(), "next_open" | "session_close")
}

/// Owner 608 ([PY] driver.py close exits, session_close): a session_close exit decided at row `t` (or carried from its
/// decision row) fills the way live sends it. Some(()): fill now at the session close; None: it waits, for this
/// session's close (a MOC before close - 11:30) or for an open (queued: after the MOC deadline the next bar's, after
/// close - 3:00 the next session's).
fn session_close_route(spec: &PortfolioSpec, p: &mut Pos, t: usize, session_last: bool) -> Option<()> {
    let decision = p.session_close_decision.unwrap_or(t);
    let route = spec.session_close_routes.get(decision).copied().unwrap_or(0);
    if route == 1 || (route == 2 && session_last) {
        p.session_close_decision = None;
        p.exit_queued = true;
        p.queued_qty = 1.0;
        return None;
    }
    if !session_last {
        p.session_close_decision.get_or_insert(t);
        return None;
    }
    p.session_close_decision = None;
    Some(())
}

/// W2-0b R1 ([PY] driver _part_leg_shares, kernel _part_leg_shares): the shares a part ExitStop / ExitLimit
/// (ExitQty below 1) of `held` sells: whole lots of the strategy's entry step (`qty_step`, a lot size overriding),
/// rounded down, as live rounds the target to the venue's lot. A whole leg is never rounded. `bar`: the bar the step is
/// read on, for an order resting inside a bar the one before it, as its level and its ExitQty.
fn part_leg_shares(cx: &Ctx, k: usize, bar: Option<usize>, held: f64, qty: f64, pos: &[Option<Pos>])
    -> Result<f64, String> {
    let qty = qty.clamp(0.0, 1.0);
    if qty <= 0.0 || qty >= 1.0 || held <= 0.0 { return Ok(held * qty); }
    let (si, j) = (k / cx.n_sym, k % cx.n_sym);
    let step = match bar {
        Some(bar) => cx.qty_step(si, j, bar, pos)?,
        None if cx.spec.qty_lot_size > 0.0 => cx.spec.qty_lot_size,
        None => cx.spec.strategies[si].qty_round_step,
    };
    // W2-0b M5 ([PY] step_rounding.part_lots): the product rounded to 1e-9 (ties to even), then floored to lots
    let value = held * qty;
    Ok(if step > 0.0 && value.is_finite() { floor_quantity((value * 1e9).round_ties_even() / 1e9, step)? } else { value })
}

#[allow(clippy::too_many_arguments)]
fn close(
    cx: &Ctx, pos: &mut Book, k: usize, t: usize, bar: Option<usize>, raw: f64, px: f64, quote: Quote,
    kind: &'static str, boundary: &'static str, bars: f64, qty: f64, trades: &mut Vec<Trade>, cash: &mut f64,
    realized: &mut [f64], cum_comm: &mut [f64],
) -> Result<(), String> {
    let p = pos[k].clone().ok_or("closing an empty slot")?;
    let proven = cx.proven.get();
    // `qty` is the fraction of the position to close; for a proven fill (cx.proven) it is the exact shares ([PY]
    // proven_shares_: min(proven, held), so the position keeps exactly held - proven)
    let (mut shares, mut qty) = if proven != 0 {
        let shares = qty.min(p.shares);
        (shares, if shares >= p.shares { 1.0 } else { shares / p.shares })
    } else if matches!(kind, "stop" | "limit") && qty < 1.0 {
        // W2-0b R1: a part ExitStop / ExitLimit sells whole lots of the entry step, rounded down
        let resting = cx.resting_exit(k / cx.n_sym, kind);
        let shares = part_leg_shares(cx, k, if resting { bar.and_then(|i| cx.bar_before(k / cx.n_sym, k % cx.n_sym, i)) } else { bar }, p.shares, qty, pos)?;
        (shares, if p.shares > 0.0 { shares / p.shares } else { 0.0 })
    } else { (p.shares * qty, qty) };
    if shares <= 0.0 { return Ok(()); }
    // [PY] a float-artifact remainder (step_rounding.drop_dust of the position) closes in full
    if drop_dust(p.shares - shares, p.shares) == 0.0 { shares = p.shares; qty = 1.0; }
    let (si, j) = (k / cx.n_sym, k % cx.n_sym);
    let forced = matches!(kind, "eod" | "end_of_data" | "data_ended");
    let i = cx.row.get().checked_sub(cx.first_row[j]);
    // a proven broker fill (feedback, or cx.proven: a settled or deferred exit) books whatever the event state
    // ([PY] _close_position: proven_shares_ skips the event block and the volume gate)
    if boundary != "feedback" && proven == 0
        && cx.event_exit_blocked(j, i.filter(|&i| i < cx.symbols[j].base.len()), forced)? {
        return Ok(());
    }
    if !forced && proven == 0 && cx.spec.strategies[si].volume_mode != 0 {
        if !i.filter(|&i| i < cx.symbols[j].base.len()).is_some_and(|i| cx.volume_ok(si, j, i)) {
            return Ok(());
        }
    }
    if cx.spec.volume_spill {
        cx.spill_out.borrow_mut().remove(&k);
        cx.spill_cancelled.borrow_mut().push(k);
    }
    let mut pending = p.exit_drain * p.shares;
    let capped = cx.spec.exit_volume_participation > 0.0 && !forced && proven == 0 && !cx.spec.strategies[si].tracker;
    if capped {
        let volume = i.map_or(0.0, |i| cx.fill_volume_at(j, i));
        let cap = (volume.max(0.0) * cx.spec.exit_volume_participation - cx.exit_consumed.borrow()[j]).max(0.0);
        if shares > cap {
            pending = pending.max(shares);
            if cap == 0.0 {
                pos.get_mut(k).unwrap().exit_drain = pending / p.shares;
                return Ok(());
            }
            shares = cap;
            qty = shares / p.shares;
            // [PY] a cut leaving a float artifact closes in full
            if drop_dust(p.shares - shares, p.shares) == 0.0 { shares = p.shares; qty = 1.0; }
        }
    }
    // [PY] _close_position prices the exit with the quantity it fills (sqrt_impact); a size-priced price at or below
    // zero settles a forced close at zero and refuses any other exit on this bar. A delisting's cash payout keeps its
    // price (PAYOUT_COST), as without size-priced costs; a proven fill at its actual price takes that price.
    let px = if proven == PROVEN_ACTUAL { raw } else if cx.spec.size_priced() && quote.2 != PAYOUT_COST {
        let Quote(formula_bar, price_bar, route, slot) = quote;
        let priced = cx.exec_price_sized(si, j, formula_bar, price_bar, raw, raw, true, route, slot, shares, pos)?;
        if forced || proven != 0 {
            if forced && raw > 0.0 && priced <= 0.0 { 0.0 } else { priced }
        } else if cx.nonpositive(si, j, t, raw, priced) {
            if capped { pos.get_mut(k).unwrap().exit_drain = pending / p.shares; }
            return Ok(());
        } else { priced }
    } else if !forced && proven == 0 && cx.nonpositive(si, j, t, raw, px) {
        // [PY] a route slippage formula: the exit is refused on this bar; a forced close books at its price
        if capped { pos.get_mut(k).unwrap().exit_drain = pending / p.shares; }
        return Ok(());
    } else { px };
    if capped { cx.exit_consumed.borrow_mut()[j] += shares; }
    if cx.sequential_caps && !cx.spec.strategies[si].tracker {
        // the filled exit shares (after the volume cap and price refusals) leave the sequential fill gate's
        // running book at the value they entered it with
        let mark = if p.entry_row == t { p.fill_price } else { cx.exposure_marks.borrow().get(j).copied().unwrap_or(f64::NAN) };
        let value = p.side_of(&cx.spec.strategies[si]) * shares * mark * cx.pv_seen(j);
        let mut out = cx.exited_exposure.get();
        if value > 0.0 { out[0] += value; } else if value < 0.0 { out[1] -= value; }
        cx.exited_exposure.set(out);
    }
    let remaining = p.shares - shares;
    let partial = remaining > 0.0 && qty < 1.0;
    let entry_commission = p.entry_commission * qty;
    let side = cx.spec.strategies[si].side;
    let ctx = PosCtx { bars_held: bars, fill_price: px, shares, fill_value: (shares * px * cx.pv(j)).abs(), is_exit: 1.0, side, ..PosCtx::default() };
    // Intrabar orders read commission inputs from completed history. A coarse strategy reads
    // the prior grid row so its period map can publish across missing symbol bars.
    // On the base clock, use the preceding completed symbol bar.
    let intrabar_order = boundary != "feedback" && cx.resting_exit(si, kind);
    let commission_bar = if intrabar_order
        && field(&cx.spec.strategies[si], "commission").is_some()
    {
        if cx.spec.strategies[si].coarse_clock {
            bar.and_then(|i| i.checked_sub(1))
        } else {
            let b = cx.symbols[j].execution();
            bar.and_then(|i| (0..i).rev().find(|&r| {
                [b.o(r), b.h(r), b.l(r), b.c(r)].iter().all(|v| v.is_finite() && *v > 0.0)
            }))
        }
    } else {
        bar
    };
    // [PY] kernel _close posts the exit's principal before its commission (a tracker books none)
    let back = cx.worth(j, &p, px);
    let principal = if cx.spec.strategies[si].tracker { 0.0 } else { side * shares * back * cx.pv(j) };
    let comm = with_fee_cash(cx, *cash + principal, || cx.commission(si, j, commission_bar, &ctx, pos))?;
    let gross = side * shares * (px - cx.paid(j, &p)) * cx.pv(j);
    let dividends = p.dividends * qty;
    let funding = p.funding * qty;
    let pnl = gross - entry_commission - comm + dividends - if cx.roll_nodes[si].is_some() {p.roll_costs*qty} else {0.0};
    let rate_in = if cx.future(j) { cx.rate(j) } else { p.rate };
    let size = (p.fill_price * shares * cx.spec.point(j) * rate_in).abs();
    if cx.statistics_on { cx.statistics.borrow_mut().close(si, pnl, size, p.allocation_basis, if cx.roll_nodes[si].is_some() {p.roll_costs*qty} else {0.0}); }
    let value_out = if matches!(kind,"eod"|"end_of_data"|"data_ended") {0.0} else {
        match cx.trade_value_ids[si][1] {
            // [PY] _trade_value_at_fill: Shares reads the position's shares before this exit (a partial one too); its
            // formula bar is the fill bar, the one before an open-phase fill (`bar` here). 8b C: FillPrice and the
            // shares are in that bar's units (Shares is PositionShares there, so it converts too)
            Some(id) => {
                let r = cx.split_r(j, bar.map(|b| cx.first_row[j] + b));
                cx.eval_position(si,j,id,bar,&PosCtx {bars_held:bars,fill_price:raw,is_exit:1.0,side,shares:p.shares.abs() / r,
                    position_shares:p.shares.abs(),exit_num:p.exit_num+1.0,..PosCtx::default()},pos)?
            }
            None => 0.0,
        }
    };
    cx.record_fill(k, 1, t);  // W18 BarsSinceExit
    if cx.trade_log_on {
        // C55: the record's fields as [PY] _trade_field reads them (TR_PNL, TR_NET_PCT, TR_BARS, ...)
        let mut log = cx.trade_log.borrow_mut();
        // QtyIn is the piece's own quantity in the entry's share units (RealTest's partial-exit trades; a split since
        // the entry converts it back: split_cum[entry] / split_cum[t], review finding 6)
        let units = if cx.split_cum.is_empty() { 1.0 } else { cx.split_at(j, p.entry_row) / cx.split_at(j, t) };
        // Row 44: DateIn/DateOut are the entry/exit row's date on the calendar EntryDate reads ([PY] rt_calendar_dates)
        let date = |row: usize| statistics_date(cx.spec, &cx.grid_ms, row);
        log.push((si, j, [pnl, if size > 0.0 { pnl / size } else { 0.0 }, bars, p.fill_price, px, shares * units, shares,
                          side, entry_commission, comm, date(p.entry_row), date(t)]));
        cx.last_trade.borrow_mut()[k] = Some(log.len() - 1);
    }
    trades.push(Trade {
        strategy: si, symbol: j, entry_row: p.entry_row, exit_row: t, entry_price: p.fill_price, exit_price: px,
        raw_entry_price: p.raw_fill, raw_exit_price: raw, shares, side, entry_kind: p.entry_kind,
        exit_kind: kind, exit_boundary: boundary, entry_commission, exit_commission: comm, pnl,
        net_pct: if size > 0.0 { pnl / size } else { 0.0 },
        values: [size, (px * shares * cx.pv(j)).abs()], rates: [rate_in, cx.rate(j)], bars, allocation_basis: p.allocation_basis,
        // [PY] driver.py trade fraction: an explicit QtyPrice or a sleeve sized on the account keeps the ordered
        // fraction; the rest (trackers, sleeves sized on their own equity) report the piece's notional fraction.
        fraction: if p.allocation_basis > 0.0 {
            let st = &cx.spec.strategies[si];
            if st.order_price_explicit || (st.combined_sizing && !st.tracker) { p.fraction }
            else { size / p.allocation_basis }
        } else { f64::NAN },
        qty_in: p.entry_qty, partial, dividends, point_value:cx.spec.point(j), roll_costs:p.roll_costs * qty, funding, value_in:p.entry_trade_value, value_out,
        mae: p.excursions[0], mfe: p.excursions[1], src: p.src,
        // [PY] driver.py:10851 a full close clears the reduced-entry flag before its record; a partial piece keeps it
        target_shares: if partial { p.target_shares } else { 0.0 },
    });
    if !cx.spec.strategies[si].tracker {
        // [PY] driver.py exit fill: the principal, then the commission (two posts, also to separate strategy cash)
        *cash += side * shares * back * cx.pv(j);
        cx.cash_delta(si, side * shares * back * cx.pv(j), *cash);
        *cash -= comm;
        cx.cash_delta(si, -comm, *cash);
        cx.paid_now(si, j, side * shares * (px - if cx.future(j) { p.fill_price } else { 0.0 }) * cx.pv(j) - comm);
        cx.account_event(si as i64, j as i64, "trade_principal", side * shares * back * cx.pv(j), 0.0, 0.0, "free_cash");
        if cx.spec.has_fees() { cx.account_event(si as i64, j as i64, "fee", -comm, -comm, 0.0, "free_cash"); }
        if gross != 0.0 { cx.account_event(si as i64, j as i64, "realized_pnl", 0.0, gross, 0.0, "free_cash"); }
    }
    cum_comm[si] += comm; cx.own_commission.borrow_mut()[si] = cum_comm[si];
    realized[si] += gross;
    cx.own_realized.borrow_mut()[si] = realized[si];
    if partial {
        let p = pos.get_mut(k).unwrap();
        p.exit_drain = drop_dust((pending - shares).max(0.0), p.shares) / remaining;
        p.shares = remaining;
        p.entry_commission -= entry_commission;
        p.dividends -= dividends;
        p.roll_costs *= 1.0 - qty;
        p.funding -= funding;
        p.exit_num += 1.0;
        // a queued market exit stays queued through another exit's partial fill ([PY] kernel _close clears
        // I_P_EXIT on a full close only; the queued exit's own fill clears it at its call site)
    } else { pos.clear(k); }
    if let Some(orders) = cx.orders_at(t) {
        let st = &cx.spec.strategies[si];
        if !forced && !st.tracker {
            let synthetic = boundary != "open" && !(kind == "market" && st.exit_time == "next_close");
            orders.borrow_mut().events.push(OrdersEvent {
                owner: si, symbol: j, action: "exit", side, shares, price: Some(raw), boundary, synthetic,
                stop: None, limit: None, attached: false, lifetime: None,
            });
        }
    }
    Ok(())
}

/// [PY] driver.py _close_phase_end: row `t`'s close decisions (close_decision_bar; real owners only: one exit row per
/// slot from the trades closed in the phase, an entry row per slot entered in it, a valid-empty exit row for a slot a
/// close-exit owner held into a usable close without an exit) and its settlement legs' outcomes.
#[allow(clippy::too_many_arguments)]
fn close_phase_end(cx: &Ctx, t: usize, pos: &Book, closed: &[Trade], start: &HashMap<usize, (f64, usize)>,
                   outcomes: &[Option<String>], local: &Local, export: &mut OrdersExport) {
    let spec = cx.spec;
    let n_sym = cx.n_sym;
    if spec.orders_step_inputs.as_ref().is_some_and(|inputs| inputs.close_decision_row == Some(t)) {
        let real = |si: usize| !spec.strategies[si].tracker && spec.strategies[si].target.is_none();
        let mut rows: Vec<CloseDecision> = Vec::new();
        // (slot, shares, shares x raw exit price, first record)
        let mut exits: Vec<(usize, f64, f64, &Trade)> = Vec::new();
        for trade in closed.iter().filter(|trade| trade.exit_row == t && real(trade.strategy)) {
            let k = trade.strategy * n_sym + trade.symbol;
            match exits.iter_mut().find(|item| item.0 == k) {
                Some(item) => { item.1 += trade.shares; item.2 += trade.shares * trade.raw_exit_price; }
                None => exits.push((k, trade.shares, trade.shares * trade.raw_exit_price, trade)),
            }
        }
        for &(k, quantity, value, first) in &exits {
            rows.push((t, k / n_sym, k % n_sym, "exit", first.side, quantity, value / quantity,
                       start.get(&k).map_or(0.0, |s| s.0), first.entry_row, first.entry_price));
        }
        for &k in pos.active.iter() {
            let p = pos[k].as_ref().unwrap();
            if p.entry_row == t && real(k / n_sym) && start.get(&k).is_none_or(|s| s.1 != t) {
                rows.push((t, k / n_sym, k % n_sym, "entry", spec.strategies[k / n_sym].side, p.shares, p.raw_fill, 0.0,
                           t, p.fill_price));
            }
        }
        for (&k, &(held, entry_row)) in start {
            let (si, j) = (k / n_sym, k % n_sym);
            let st = &spec.strategies[si];
            // [PY] close_exit_owners_: the declared rule, stop or limit time is at a close
            let close_exits = matches!(st.exit_time.as_str(), "this_close" | "next_close") || st.close_timed_levels;
            let i = local.at(j, t);
            let close = if i == usize::MAX { f64::NAN } else { cx.symbols[j].execution().c(i) };
            if real(si) && close_exits && !exits.iter().any(|item| item.0 == k) && close.is_finite() && close > 0.0 {
                // a valid-empty decision: held into the close with a bar there, no exit
                rows.push((t, si, j, "exit", st.side, 0.0, close, held, entry_row,
                           pos[k].as_ref().map_or(f64::NAN, |p| p.fill_price)));
            }
        }
        // (with the target owners' decisions their close batch exported, stage 1c)
        export.close_decisions.extend(rows);
        export.close_decisions.sort_by(|a, b| (a.1, a.2, a.3).cmp(&(b.1, b.2, b.3)));
    }
    export.settlements.extend(outcomes.iter().enumerate().map(|(n, reason)| (t, n, reason.clone())));
}

/// [PY] driver.py _apply_deferred_exits (W5 #2): at the start of row `t`, before its native exits, the broker exit
/// fills of an earlier bar whose symbol had no usable close are closed at their own fill price (split to this row's
/// units). One whose position is not held yet waits for the row's deferred entries (`after_entries`). Records the
/// rescaled difference by slot for the row's excess exit rule.
#[allow(clippy::too_many_arguments)]
fn deferred_exits(
    cx: &Ctx, t: usize, local: &Local, pos: &mut Book, after_entries: bool, booked: &mut [bool],
    rescaled: &mut HashMap<usize, f64>, bars_asof: &dyn Fn(&Pos, usize, usize, usize) -> f64,
    exited: (&mut [bool], &mut Vec<usize>), trades: &mut Vec<Trade>, cash: &mut f64, realized: &mut [f64],
    cum_comm: &mut [f64],
) -> Result<(), String> {
    let Some(inputs) = cx.spec.orders_step_inputs.as_ref() else { return Ok(()); };
    let Some(exits) = inputs.deferred_exits.get(&t) else { return Ok(()); };
    let entering = |si: usize, j: usize| inputs.deferred_entries.get(&t)
        .is_some_and(|entries| entries.iter().any(|e| e.owner == si && e.symbol == j));
    let (exited_this_bar, exited_list) = exited;
    for (n, e) in exits.iter().enumerate() {
        let (si, j) = (e.owner, e.symbol);
        let k = si * cx.n_sym + j;
        if booked[n] || (!after_entries && entering(si, j)) { continue; }
        let Some(p) = pos[k].as_ref().filter(|_| cx.spec.strategies[si].side == e.side) else { continue; };
        booked[n] = true;
        // feedback is in its execution row's units, the held shares in this row's
        let ratio = cx.split_r(j, usize::try_from(e.execution_row).ok());
        let (raw, shares) = (e.price / ratio, e.quantity * ratio);
        let (route, slot, kind) = match e.kind.as_str() {
            "limit" => (LIMIT_COST, LIMIT_COST, "limit"),
            "stop" => (STOP_COST, STOP_COST, "stop"),
            _ => (OPEN_COST, CLOSE_COST, "market"),
        };
        let i = Some(local.at(j, t)).filter(|&i| i != usize::MAX);
        let bars = bars_asof(p, si, j, t);
        cx.proven.set(PROVEN_ACTUAL);
        let done = close(cx, pos, k, t, i, raw, raw, Quote(i, i, route, slot), kind, "feedback", bars, shares, trades, cash,
                         realized, cum_comm);
        cx.proven.set(0);
        done?;
        if pos[k].is_none() { exited_this_bar[k] = true; exited_list.push(k); }
        *rescaled.entry(k).or_default() += e.quantity * (ratio - 1.0);
    }
    Ok(())
}

/// [PY] _update_trailing_watermarks_for_bar / kernel _update_watermarks: every open position's high and low since
/// entry take the bar's high and low, or (`close_only`) its close high and low take the bar's close; a NaN price
/// changes nothing and a NaN watermark is replaced (a max/min selection, no arithmetic).
fn update_marks(cx: &Ctx, pos: &mut Book, local: &Local, t: usize, close_only: bool) {
    for k in pos.open_slots() {
        let j = k % cx.n_sym;
        let i = local.at(j, t);
        if i == usize::MAX || (!close_only && pos[k].as_ref().unwrap().opened_at_close(t)) { continue; }
        let b = cx.symbols[j].execution();
        let (hi, lo, slots) = if close_only { (b.c(i), b.c(i), (2, 3)) } else { (b.h(i), b.l(i), (0, 1)) };
        let p = pos.get_mut(k).unwrap();
        if hi.is_finite() {
            let cur = p.marks[slots.0];
            p.marks[slots.0] = if cur.is_finite() { if hi > cur { hi } else { cur } } else { hi };
        }
        if lo.is_finite() {
            let cur = p.marks[slots.1];
            p.marks[slots.1] = if cur.is_finite() { if lo < cur { lo } else { cur } } else { lo };
        }
    }
}

fn balance_interest(cx: &Ctx, pos: &Book, cash: &mut f64, rates: &crate::strat::BalanceInterest, t: usize) -> Result<(), String> {
    let count = cx.spec.strategies.len();
    let scopes = if cx.spec.shared_cash { 1 } else { count };
    for scope in 0..scopes {
        if !cx.spec.shared_cash && cx.spec.strategies[scope].tracker { continue; }
        let mut proceeds = 0.0;
        for &k in &pos.active {
            let si = k / cx.n_sym;
            let st = &cx.spec.strategies[si];
            let p = pos[k].as_ref().unwrap();
            // [PY] kernel _balance_account: a live short by its own side (a target slot's, E7)
            if st.tracker || p.side_of(st) >= 0.0 || (!cx.spec.shared_cash && si != scope) { continue; }
            if !p.fill_price.is_finite() || p.fill_price <= 0.0 {
                return Err("active short requires a finite positive entry basis for balance interest".into());
            }
            if p.margin_unit != 0.0 { continue; }
            proceeds += p.fill_price * p.shares.abs() * cx.pv_in(k % cx.n_sym, p);
        }
        let native = cx.spec.native_futures_cash;
        let compounded = cx.spec.strategies.iter().enumerate().any(|(si,st)|!st.tracker && (cx.spec.shared_cash || si==scope) && st.native_compounded);
        let mut balance = if native && !compounded { if cx.spec.shared_cash {cx.spec.initial_capital} else {cx.spec.strategies[scope].initial_capital} }
            else if cx.spec.shared_cash { *cash } else { cx.strategy_cash.borrow()[scope] };
        for &k in &pos.active {
            let si = k / cx.n_sym;
            let st = &cx.spec.strategies[si];
            if st.tracker || (!cx.spec.shared_cash && si != scope) { continue; }
            let p = pos[k].as_ref().unwrap();
            if native {
                // [PY] _native_futures_free_cash: a target slot by its own side
                let side = p.side_of(st);
                let principal=side*p.shares*p.fill_price*cx.pv_in(k%cx.n_sym, p);
                // F1: a held short without collateral adds no cash to the native view, like a released position
                let released = p.margin_unit==0.0 && side<0.0;
                if compounded { if p.margin_unit!=0.0 || released {balance+=principal;} }
                else if p.margin_unit==0.0 && !released {balance-=principal;}
                if p.margin_unit!=0.0 {balance-=p.shares.abs()*p.margin_unit;}
            }
        }
        // [PY] kernel.py _balance_account: the native view already leaves out held short proceeds (no second
        // subtraction); the proceeds credit below still uses them.
        if !native { balance -= proceeds; }
        let amounts = [
            ("cash_interest_credit", balance.max(0.0), rates.cash_rates[t], 1.0),
            ("margin_interest_debit", (-balance).max(0.0), rates.margin_rates[t], -1.0),
            ("short_borrow_debit", proceeds, rates.short_borrow_rate, -1.0),
            ("short_proceeds_interest_credit", proceeds, rates.short_proceeds_rate, 1.0),
        ];
        let mut total: f64 = 0.0;
        let mut compensation = 0.0;
        for (component, amount, rate, direction) in amounts {
            if amount <= 0.0 || rate <= 0.0 { continue; }
            let delta = direction * amount * (rate * rates.years[t]);
            cx.interest_event(if cx.spec.shared_cash { -1 } else { scope as i64 }, -1, component, delta);
            let next = total + delta;
            compensation += if total.abs() >= delta.abs() { (total - next) + delta } else { (delta - next) + total };
            total = next;
        }
        if compensation != 0.0 && compensation.is_finite() { total += compensation; }
        if total != 0.0 {
            *cash += total;
            cx.account_postings.set(cx.account_postings.get() + total);
            cx.cash_delta(scope, total, *cash);
            cx.interest.borrow_mut()[if cx.spec.shared_cash { count } else { scope }] += total;
            if !cx.spec.shared_cash {
                cx.carry.borrow_mut()[scope] += total;
            }
        }
    }
    Ok(())
}

/// A candidate's entry value: precomputed when static, else read through the runtime columns at its decision row.
fn cand_value(cx: &Ctx, c: &Cand, f: usize, pos: &[Option<Pos>]) -> Result<Option<f64>, String> {
    let st = &cx.spec.strategies[c.strategy];
    match [st.ids.entry_limit, st.ids.entry_stop, st.ids.quantity_expr, st.ids.entry_score][f] {
        None => Ok(None),
        Some(id) if !cx.program.nodes[id].position && !cx.program.nodes[id].portfolio => Ok(Some(c.entry[f])),
        Some(id) => {
            let mut ctx = PosCtx::default();
            if f == 2 {
                ctx.shares = pos[c.strategy * cx.n_sym + c.symbol].as_ref().map_or(0.0, |p| p.shares.abs());
                ctx.side = st.side;
                cx.open_exposure(&mut ctx);
            }
            Ok(Some(cx.eval(c.strategy, c.symbol, id, Some(c.src), &ctx, pos)?))
        },
    }
}

/// An open position as an aggregate item. FillFraction is the stored ordered fraction of the held shares
/// ([PY] core/exprs.py _stored_fill_fraction).
fn position_item(cx: &Ctx, k: usize, p: &Pos) -> AggItem {
    let (si, j) = (k / cx.n_sym, k % cx.n_sym);
    let st = &cx.spec.strategies[si];
    let price = if st.order_price_explicit { p.anchor } else { p.fill_price };
    let shares = p.shares.abs();
    let fraction = if p.fraction_basis.is_finite() && p.fraction_basis > 0.0 && price.is_finite() && price > 0.0 {
        shares * price * cx.pv_in(j, p) / p.fraction_basis } else { 0.0 };
    AggItem { strategy: si, symbol: j, side: p.side_of(st), shares, fill_fraction: fraction, bars_held: p.bars_held,
              fill_price: p.fill_price, notional: f64::NAN }
}

/// An order as an aggregate item: FillFraction = |shares| x price / equity, Shares 1 when unknown
/// ([PY] core/exprs.py OrderSum items).
fn order_item(cx: &Ctx, si: usize, j: usize, shares: f64, price: f64, equity: f64) -> AggItem {
    let shares = if shares.is_finite() && shares.abs() > 0.0 { shares.abs() } else { 1.0 };
    let priced = price.is_finite() && price > 0.0;
    let notional = if priced { shares * price * cx.pv(j) } else { f64::NAN };
    let fraction = if priced && equity.is_finite() && equity.abs() > 0.0 { notional / equity } else { 0.0 };
    AggItem { strategy: si, symbol: j, side: cx.spec.strategies[si].side, shares, fill_fraction: fraction, bars_held: 0.0,
              fill_price: f64::NAN, notional }
}

/// 543 P1-b6 (row 27): a runtime SetupScore at a candidate's decision row ([PY] driver.py setup pass: the runtime
/// EntrySetup's arguments; spec.py lets it read only the settled equity statistics, also through Extern(@scope, ...),
/// so no book snapshot is needed); not finite: -inf, which drops the candidate ([PY] setup_scores_packed -inf).
fn runtime_setup_score_at(cx: &Ctx, si: usize, j: usize, src: usize, id: usize, pos: &[Option<Pos>]) -> Result<f64, String> {
    let v = cx.eval(si, j, id, Some(src), &PosCtx::default(), pos)?;
    Ok(if v.is_finite() { v } else { f64::NEG_INFINITY })
}

/// 543 P1-b6 (row 12): this bar's allocation turn order ([PY] driver.py C.2 dynamic StrategyScore, once per bar
/// before the allocation): each runtime StrategyScore of a strategy with a candidate is evaluated at its first
/// candidate symbol's decision row with the bar's opening book (spec.py: no market data, only the settled equity
/// statistics and NetExp and its parts, so which symbol does not matter); a strategy without a candidate keeps its
/// last score; a non-finite score counts as 0 (SSS-2). Then StrategyScore descending, ties in script order (spec.py
/// _strategy_order). RealTest evaluates it at each turn (realtest_guide.txt 20346-20349): NATIVE-PENDING (row 12
/// step 2); the reads spec.py admits do not move between the bar's turns on either core.
fn rank_strategies(cx: &Ctx, runtime: &[Option<usize>], cands: &[Cand], pos: &[Option<Pos>]) -> Result<(), String> {
    let mut updates = Vec::new();
    for (si, id) in runtime.iter().enumerate() {
        let Some(id) = *id else { continue };
        let Some(c) = cands.iter().filter(|c| c.strategy == si).min_by_key(|c| c.symbol) else { continue };
        let mut ctx = PosCtx::default();
        cx.open_exposure(&mut ctx);
        let v = cx.eval(si, c.symbol, id, Some(c.src), &ctx, pos)?;
        updates.push((si, if v.is_finite() { v } else { 0.0 }));
    }
    let mut scores = cx.strategy_scores.borrow_mut();
    for (si, v) in updates { scores[si] = v; }
    let key = |i: usize| (scores[i].is_nan(), if scores[i].is_nan() { 0.0 } else { -scores[i] });
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal));
    *cx.turn_order.borrow_mut() = order;
    Ok(())
}

/// EntryScore orders scheduled materialization, preserving this batch's creation priorities.
fn entry_score_order(cx: &Ctx, orders: &mut Vec<Order>, pos: &[Option<Pos>]) -> Result<(), String> {
    if !cx.spec.strategies.iter().any(|s| s.ids.entry_score.is_some()) { return Ok(()); }
    let mut scored = Vec::new();
    for order in orders.drain(..) {
        let st = &cx.spec.strategies[order.strategy];
        let score = match st.ids.entry_score {
            Some(id) if !cx.program.nodes[id].position && !cx.program.nodes[id].portfolio => order.entry_score,
            Some(id) => {
                // 543 P1-b6 (row 27): [PY] driver.py _ordered_scheduled_candidates passes the bar's opening book
                // (net_exp_open and its parts); spec.py lets a runtime EntryScore read only that and the settled
                // equity statistics
                let mut ctx = PosCtx::default();
                cx.open_exposure(&mut ctx);
                cx.eval(order.strategy, order.symbol, id, Some(order.src), &ctx, pos)?
            },
            None => 0.0,
        };
        if score.is_finite() { scored.push((score, order)); }
    }
    let mut priorities: Vec<usize> = scored.iter().map(|(_, o)| o.priority).collect();
    priorities.sort_unstable();
    // Under the RealTest selector EntryScore ranks each strategy's own orders; the strategies then take turns, one
    // fill each, in creation order (native).
    let mut first_priority = vec![usize::MAX; cx.spec.strategies.len()];
    for (_, order) in &scored { first_priority[order.strategy] = first_priority[order.strategy].min(order.priority); }
    // Stable sorts of indices (the orders are large): by score, then priority.
    let mut rank: Vec<usize> = (0..scored.len()).collect();
    rank.sort_by(|&a, &b| scored[b].0.partial_cmp(&scored[a].0).unwrap()
        .then(scored[a].1.priority.cmp(&scored[b].1.priority)));
    if cx.spec.realtest {
        // each order's turn within its strategy in score order, then the turns in strategy creation order
        let mut taken = vec![0usize; cx.spec.strategies.len()];
        let mut turn = vec![(0usize, 0usize); scored.len()];
        for &n in &rank {
            let s = scored[n].1.strategy;
            turn[n] = (taken[s], first_priority[s]);
            taken[s] += 1;
        }
        rank.sort_by_key(|&n| turn[n]);
    }
    // (a Python selector sorts every order by score)
    let mut slots: Vec<Option<Order>> = scored.into_iter().map(|(_, order)| Some(order)).collect();
    for (n, priority) in rank.into_iter().zip(priorities) {
        let mut order = slots[n].take().unwrap();
        order.priority = priority;
        orders.push(order);
    }
    Ok(())
}

fn own_order_fraction(orders: &[Option<f64>], candidate_symbol: usize, candidate_value: f64, equity: f64) -> f64 {
    if !equity.is_finite() || equity.abs() == 0.0 { return 0.0; }
    let mut total = 0.0;
    for (j, &value) in orders.iter().enumerate() {
        // The scheduled symbol occupies its cell; do not count its candidate twice.
        if let Some(value) = value.or_else(|| (j == candidate_symbol).then_some(candidate_value)) {
            total += value / equity;
        }
    }
    total
}

/// Admission uses one running reservation book. Fills happen only after every strategy has taken its turns.
#[allow(clippy::too_many_arguments)]
fn allocate_and_fill(
    cx: &Ctx, cands: &[Cand], accepted: &mut [bool], t: usize, eq_base: f64, local: &Local,
    pos: &mut Book, held_prev_close: &[bool], exited_this_bar: &[bool], guard: Option<&[bool]>,
    pending: &mut Vec<Order>, priority: &mut usize, plan: &crate::clock::DayPlan, transient: &mut Vec<Order>,
    cash: &mut f64, cum_comm: &mut [f64], open_marks: &[f64], eq_mtm: f64,
    deferred: &mut Vec<Order>, budgets: &mut [EntryBudget],
    prior_close_orders: Option<&HashMap<(usize, usize), &Order>>, trade_bases: &[f64],
    numeric_caps: &mut Option<NumericCapBook>, scratch: &mut Scratch, mut rest: Option<&mut Resting>,
    phantom_from: usize, release: Option<&[bool]>,
) -> Result<(), String> {
    let spec = cx.spec;
    let allocation_only = prior_close_orders.is_some();
    let orders = cx.orders_at(t);
    let (s_count, n_sym) = (spec.strategies.len(), cx.n_sym);
    if spec.volume_spill { spill_cancels(cx, pending); }
    // [PY] the sequential selector reports its allocation refusals per cell, row-major, after the pass
    let refused_mark = cx.refused.as_ref().filter(|_| !spec.realtest).map(|rows| rows.borrow().len());
    // Admission restricts a cash floor to the sole real strategy/group.
    let mut since = std::time::Instant::now();
    // The re-entry pass holds the main pass's score-dropped close orders after the queued ones (see Ctx)
    let dropped: Vec<Order> = if guard.is_some() { cx.score_dropped_close.borrow().clone() } else { Vec::new() };
    // the open positions' and working orders' slots; a candidate's slot is recorded where this pass writes it
    // (see Scratch)
    scratch.begin(pos.active.iter().copied()
        .chain(pending.iter().chain(transient.iter()).chain(deferred.iter()).chain(dropped.iter())
            .map(|o| o.strategy * n_sym + o.symbol)), n_sym);
    let Scratch {
        resting, own_order_value, group_sym, symbol_shares, symbol_taken,
        sym_opp_held, sym_opp_taken, touched_k, touched_j, spare_book, per, cursor, occupied,
        setup_used, max_setups, sequential_kept, py_slots, reservations,
        new_orders, close_orders, sequential_zero, ..
    } = scratch;
    // [PY] the same-close slot release (run): a released position is no occupant here (allocator.py _exit_release)
    let released = |pos: &[Option<Pos>], k: usize| release.is_some_and(|r| r[k])
        && pos[k].as_ref().is_some_and(|p| p.entry_row != t);
    let held = |pos: &[Option<Pos>], k: usize| pos[k].is_some() && !released(pos, k);
    // Rust rule (RealTest, not [PY]): a released position exits at this close before the bar's ThisClose entries
    // fill, so its proceeds at the close fill price are cash those entries may size against. The exit's commission
    // is not known here; the fill-time clip on the live cash takes it. Only cash that surely comes back counts: one
    // shared account without a MinFreeCash floor (whose check reads the cash before the exit), a real strategy's
    // full exit at this close (no ExitStop or ExitLimit that may fill first, perhaps partly); a tracker posts none;
    // no sqrt_impact (the exit's impact depends on its own fill size, so the projected price could overstate it).
    // The live close step (close_decision_bar or close_settlements) sends what the broker can pay now, as [PY]
    // (REVIEW 12:56 #1): no exit proceeds there.
    let mut release_cash = 0.0;
    let live_close = spec.orders_step_inputs.as_ref().is_some_and(|inputs| inputs.close_inputs);
    if release.is_some() && !live_close && cx.cash_clip && spec.shared_cash && cx.cash_floor.is_none() && !spec.size_priced() {
        for &k in pos.active.iter() {
            if !released(pos, k) { continue; }
            let (si, j) = (k / n_sym, k % n_sym);
            let st = &spec.strategies[si];
            if st.tracker || st.ids.exit_stop.is_some() || st.ids.exit_limit.is_some() { continue; }
            let (p, i) = (pos[k].as_ref().unwrap(), local.at(j, t));
            let raw = cx.symbols[j].execution().c(i);
            let px = cx.exec_price(si, j, i, raw, true, OPEN_COST, CLOSE_COST, pos).unwrap_or(raw);
            release_cash += p.side_of(&spec.strategies[si]) * p.shares * px * spec.money(j, t + 1);
        }
    }
    per.resize_with(s_count, Vec::new);
    for list in per.iter_mut() { list.clear(); }
    // [PY] driver.py _candidate_decision_context: the RealTest selector's MaxSetups formula reads the strategy's first
    // symbol in this pass's candidate mask (the raw signals the pass allocates, a NaN score, a SetupSkip-ed cell, a
    // cell admitted earlier this bar or without a bar included; the release pass: no held cell but a queued one)
    let mut first_cand: Vec<Option<usize>> = vec![None; s_count];
    for (n, c) in cands.iter().enumerate() {
        if let Some(guard) = guard {
            let allowed = if spec.strategies[c.strategy].tracker { guard[c.strategy * n_sym + c.symbol] }
                else { guard[c.strategy * n_sym..(c.strategy + 1) * n_sym].iter().any(|&v| v) };
            if !allowed { continue; }
            // Wave Q1 ([PY] _reentry_fillable_mask): the re-entry pass allocates only an execution at the
            // close or a price order that can rest (an exact 0 leg is absent). An opening fill came before
            // the exit that made the pass due, so it takes no slot or capacity.
            let st = &spec.strategies[c.strategy];
            // E8: a NextOpen price order cannot rest, so it is no re-entry candidate
            let legs = [cand_value(cx, c, 0, pos)?, cand_value(cx, c, 1, pos)?];
            let priced = legs.iter().any(|v| v.is_some_and(|v| v.is_finite() && v != 0.0));
            // 543 row 10 ([PY] market_close_): a price_on_market='close' market order (no price field, or finite legs
            // all exactly 0) executes at the close
            let close_market = st.market_close && !priced
                && (legs.iter().all(|v| v.is_none()) || legs.iter().flatten().any(|v| v.is_finite()));
            if !matches!(st.entry_time.as_str(), "this_close" | "next_close") && !close_market
                && (st.price_at_open || !priced) { continue; }
        }
        let queued = prior_close_orders.is_some_and(|orders| orders.contains_key(&(c.strategy, c.symbol)));
        if !(allocation_only && !queued && pos[c.strategy * n_sym + c.symbol].is_some())
            && first_cand[c.strategy].is_none_or(|m| c.symbol < cands[m].symbol) { first_cand[c.strategy] = Some(n); }
        if !accepted[n] && c.score.is_finite() { per[c.strategy].push(n); }
        // [PY] the re-entry pass allocates every signal again: a cell admitted earlier this bar and exited since is
        // refused there (same_bar_reentry; reports only, it is not admitted again), or with
        // block_same_bar_reentry=False admitted again
        else if accepted[n] && c.score.is_finite() && (cx.refused.is_some() || !spec.block_same_bar_reentry)
            && guard.is_some() && exited_this_bar[c.strategy * n_sym + c.symbol] { per[c.strategy].push(n); }
        // [PY] try_schedule: a non-finite SetupScore is a setup_skip under the sequential selector, a candidate
        // without a bar there extern first (the RealTest candidate list drops it silently)
        else if !accepted[n] && refused_mark.is_some() {
            if n >= phantom_from { cx.refuse(t, c.strategy, c.symbol, REJ_EXTERN, "extern", OWNER_STRATEGY); }
            else { cx.refuse(t, c.strategy, c.symbol, REJ_SETUP_SKIP, "setup_skip", OWNER_STRATEGY); }
        }
    }
    for list in per.iter_mut() {
        list.sort_by(|&a, &b| cands[b].score.partial_cmp(&cands[a].score).unwrap_or(std::cmp::Ordering::Equal)
            .then(cands[a].symbol.cmp(&cands[b].symbol)));
    }
    let group_members = &cx.groups_of;
    cursor.fill(0);
    let mut new_total: i64 = 0;
    occupied.fill(0);
    setup_used.fill(0);
    let count_categories = uses_categories(spec);
    let mut categories: Vec<HashMap<i64, i64>> = if count_categories { vec![HashMap::new(); s_count] } else { Vec::new() };
    let initialize = numeric_caps.is_none();
    let numeric = numeric_caps.get_or_insert_with(|| match spare_book.take() {
        Some(mut book) => { book.reset(); book }
        None => NumericCapBook::new(&spec.stats_groups, n_sym),
    });
    if initialize && cx.cash_floor.is_some() {
        // [PY] _recompute_stats_group_caps: each MinFreeCash group's free cash less its members' working orders
        // (the cash at the order price less the commission quote), row-major over (strategy, symbol)
        // separate strategy cash: the pool is the sum of the members' cash, a tracker's too (spec.py refuses
        // futures collateral there); explicit membership keeps a tracker and its working orders
        let free = cx.collateral_free_cash(pos, *cash, release);
        for (g, group) in spec.stats_groups.iter().enumerate() {
            if group.min_free_cash.is_none() { continue; }
            numeric.free_cash[g] = if spec.shared_cash { free } else {
                let strategy_cash = cx.strategy_cash.borrow();
                numpy_sum(&group.members.iter().map(|&m| strategy_cash[m]).collect::<Vec<_>>())
            };
        }
        let mut orders: Vec<&Order> = pending.iter().chain(transient.iter()).chain(deferred.iter()).collect();
        orders.sort_by_key(|o| o.strategy * n_sym + o.symbol);
        for o in orders {
            let reservation = cash_reservation(cx, o, pos)?;
            for &g in &group_members[o.strategy] {
                if spec.stats_groups[g].min_free_cash.is_some() { numeric.free_cash[g] -= reservation; }
            }
        }
    }
    let mut live_net = 0.0;
    // The running book (open positions plus this pass's admissions) and the working-order reservations
    // stay separate sums, as kernel.py:5575-5578 adds them (lv + rl) at each check.
    let [mut book_long, mut book_short] = cx.event_exposure.get();
    let pass_long = book_long;
    reservations.clear();
    // [PY] _recompute_stats_group_caps: the StatsGroup book per strategy, its open positions' sum then its working
    // orders' sum (each in NumPy's order over its symbols), added to every group in strategy order; the bounded
    // symbol book per (strategy, symbol), its position's value plus its order's, in strategy order
    let mut book_cells: Vec<(usize, u8, usize, f64, i64)> = Vec::new();
    // Unscoped OrderSum(Side * FillFraction) sees only this pass's own
    // admitted orders and candidate, never positions or older reservations.
    for &k in pos.active.iter() {
        if let Some(p) = &pos[k] {
            let (si,j) = (k / n_sym, k % n_sym);
            let value = p.shares * open_marks[j] * cx.pv(j);
            // A3: quantity x the decision-close mark, whatever QtyPrice says.
            let st = &spec.strategies[si];
            let exposure_value = if st.tracker { 0.0 } else { p.side_of(st) * value };
            // (the account's exposure keeps a released position: [PY] long_val_open / short_val_open)
            live_net += exposure_value;
            if released(pos, k) { continue; }
            occupied[si] += 1;
            if count_categories { *categories[si].entry(p.category).or_default() += 1; }
            if !st.tracker {
                symbol_shares[j] += p.side_of(st) * p.shares;
                // a target slot holds its own side (a side="long" target owner may be short)
                sym_opp_held[j][usize::from(p.side_of(st) < 0.0)] += 1;
            }
            for &g in &group_members[si] {
                if initialize { numeric.positions[g] += 1; }
                group_sym[g][j] += 1;
            }
            if initialize && value.is_finite() && !group_members[si].is_empty() { book_cells.push((si, 0, j, value, p.category)); }
        }
    }
    // Re-entry and the final close release retain opening exposure plus main fills,
    // as Python's long_val_open/short_val_open do through intrabar exits.
    if guard.is_some() || allocation_only { live_net = book_long - book_short; }
    let reserving = pending.len() + transient.len();
    for (n, o) in pending.iter().chain(transient.iter()).chain(deferred.iter()).chain(dropped.iter()).enumerate() {
        let (si,j) = (o.strategy,o.symbol);
        let st = &spec.strategies[si];
        // a queued ThisClose order on a released cell holds it ([PY] FTC-1: the deferred close occupants are held,
        // _rt_exit_release & ~_deferred_close_occupants)
        if pos[si * n_sym + j].is_none() || (n >= reserving && released(pos, si * n_sym + j)) {
            if !resting[si * n_sym + j] {
                resting[si * n_sym + j] = true;
                if !st.tracker { sym_opp_taken[j][usize::from(st.side < 0.0)] += 1; }
            }
            occupied[si] += 1;
            if count_categories { *categories[si].entry(o.category).or_default() += 1; }
            // [PY] kernel _allocate W.slots: resting orders hold MaxSetups slots, not the queued ThisClose orders
            if n < reserving { setup_used[si] += 1; }
            for &g in &group_members[si] {
                if initialize { numeric.positions[g] += 1; }
                // [PY] the sequential selector's group symbol counts start from the held positions only
                // (allocator._init_group_counts over state_active)
                if spec.realtest { group_sym[g][j] += 1; }
            }
        }
        // MaxSymbolExposure counts the positions and the working orders, not the queued ThisClose orders the re-entry
        // and release passes hold ([PY] kernel _allocate W.symq: I_ACTIVE and I_PEND rows only)
        if !st.tracker && n < reserving { symbol_shares[j] += st.side * o.shares; }
        // The working orders reserve their money-cap value; the re-entry and order-release passes (both Python
        // "reentry" allocations) also hold the queued ThisClose orders at their order price ([PY] D14
        // _queued_close_reservation_values, added after the working orders).
        if cx.exposure_caps_on && !st.tracker && (n < reserving || guard.is_some() || allocation_only) {
            let value = o.shares * o.anchor * cx.pv(j);
            if value.is_finite() { reservations.push((usize::from(n >= reserving) * s_count * n_sym + si * n_sym + j,
                                                      st.side > 0.0, value)); }
        }
        // A resting order counts at its order price (RealTest: constraint sizes use OrderPrice); the bounded
        // per-symbol cap always reserves working orders at their order prices.
        let value = o.shares * o.anchor * cx.pv(j);
        if initialize && value.is_finite() && !group_members[si].is_empty() { book_cells.push((si, 1, j, value, o.category)); }
    }
    if initialize {
        book_cells.sort_by_key(|&(si, kind, j, ..)| (si, kind, j));
        for cells in book_cells.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
            let si = cells[0].0;
            let sum = pairwise_sum(&cells.iter().map(|c| c.3).collect::<Vec<_>>());
            for &g in &group_members[si] { numeric.add_value(g, spec.strategies[si].side, sum); }
        }
        book_cells.sort_by_key(|&(si, kind, j, ..)| (si, j, kind));
        for cells in book_cells.chunk_by(|a, b| (a.0, a.2) == (b.0, b.2)) {
            let (si, j, category) = (cells[0].0, cells[0].2, cells[0].4);
            let value = cells.iter().fold(0.0, |sum, c| sum + c.3);
            for &g in &group_members[si] { numeric.add_symbol(g, j, category, value); }
        }
    }
    // Row-major over (strategy, symbol), as _reserved_orders visits the working orders, then the queued close orders.
    reservations.sort_by_key(|r| r.0);
    let mut reserved = [0.0; 2];
    for &(_, long, value) in reservations.iter() { reserved[!long as usize] += value; }
    // RealTest's live allocation: SetupSkip aggregates see the open positions and the orders this call accepted.
    let mut saved_view = None;
    if cx.agg_on {
        let positions = pos.active.iter().map(|&k| position_item(cx, k, pos[k].as_ref().unwrap())).collect();
        saved_view = cx.agg_view.replace(Some(Rc::new(AggView { positions, ..AggView::default() })));
    }
    if initialize {
        for (g, group) in spec.stats_groups.iter().enumerate() {
            // (strategy, field): each group's formula is its own field on its first member (row 30: a strategy may
            // be the first member of several groups with a formula), checked against that group's own count
            numeric.new_caps[g] = match group.max_new_positions_strategy.as_ref().map(|(si, name)| (*si, name.as_str())) {
                // MaxNewPos formula: once per bar, on the book at the previous bar's close. It reads no
                // candidate's data, only the book and fixed-symbol Extern values (Library items), so any symbol
                // with a bar at t-1 gives the same value.
                // [PY] evaluates it every bar whoever has setups (a shared budget), no cap before the first close.
                // A one-member group's formula reads the book its member's entry decisions read (entry_book_row, as
                // EntrySetup): the decision close of its first candidate on the member's clock. A Daily or Weekly
                // member reads its clock's latest completed close, also for an entry carried over the symbol's missing
                // bars, and a named or native clock its decision row. With no candidate the value admits nothing, and
                // a shared (several-member) budget reads the previous close. [PY] reads the row before the bar
                // (KNOWN_BUGS MaxNewPos-Book-2).
                // Never a close after t - 1 (a candidate decided on this bar's own row reads the previous close), and
                // one book per bar: candidates decided at different closes, or a named-clock decision carried over
                // missing bars, are refused by name.
                Some((si, name)) => if t == 0 { None } else {
                    let named = |e: String| format!("{}: MaxNewPos formula: {e}", spec.strategies[si].name);
                    let first = per[si].iter().find(|&&n| n < phantom_from).map(|&n| &cands[n]);
                    let mut row = t - 1;
                    if group.members.len() == 1 {
                        let mut rows = per[si].iter().filter(|&&n| n < phantom_from).map(|&n| {
                            let c = &cands[n];
                            cx.entry_book_row(si, c.symbol, cx.first_row[c.symbol] + c.src).map(|r| r.min(t - 1))
                                .map_err(|e| format!("{e} is not supported yet"))
                        });
                        if let Some(r) = rows.next() {
                            row = r.map_err(named)?;
                            for other in rows {
                                if other.map_err(named)? != row {
                                    return Err(named("entries decided at different closes in one bar are not supported yet".into()));
                                }
                            }
                        }
                    }
                    let j = first.map(|c| c.symbol).filter(|&j| local.at(j, row) != usize::MAX)
                        .or_else(|| (0..n_sym).find(|&j| local.at(j, row) != usize::MAX)).unwrap_or(0);
                    let id = field(&spec.strategies[si], name).ok_or("MaxNewPos formula node")?;
                    let bar = Some(local.at(j, row)).filter(|&b| b != usize::MAX);
                    let v = cx.with_snapshot(row, || cx.eval_close_cash(si, j, id, bar, pos)).map_err(named)?;
                    v.is_finite().then_some(v)
                },
                None => group.max_new_positions,
            };
            // Formula caps ([PY] driver.py stats_group_cap_rules): once per bar on the book at the previous close;
            // they read book-level values only (spec.py), so any symbol with a bar at t-1 gives the same value.
            for (k, cap) in GROUP_CAPS.iter().enumerate() {
                let Some(&si) = group.formula_caps.get(*cap) else { continue };
                numeric.formula_caps[g][k] = if t == 0 { None } else {
                    let j = (0..n_sym).find(|&j| local.at(j, t - 1) != usize::MAX).unwrap_or(0);
                    let id = field(&spec.strategies[si], &format!("group_{cap}")).ok_or("formula group cap node")?;
                    let bar = Some(local.at(j, t - 1)).filter(|&b| b != usize::MAX);
                    let v = cx.with_snapshot(t - 1, || cx.eval_close_cash(si, j, id, bar, pos))?;
                    v.is_finite().then_some(v)
                };
            }
        }
    }
    max_setups.fill(i64::MAX);
    for si in 0..s_count {
        // Row 17 (e) [PY] driver.py _candidate_decision_context: the formula reads the strategy's first candidate in
        // symbol order (the RealTest selector: in the pass's candidate mask, above)
        let first = if spec.realtest { first_cand[si] } else {
            cands.iter().enumerate().filter(|&(n, c)| n < phantom_from && c.strategy == si)
                .min_by_key(|&(_, c)| c.symbol).map(|(n, _)| n)
        };
        if let (Some(id), Some(n)) = ((&spec.strategies[si]).ids.max_setups, first) {
            let c = &cands[n];
            let ctx = PosCtx { portfolio_netexp: live_net / eq_mtm, ..PosCtx::default() };
            let value = cx.eval(si,c.symbol,id,Some(c.src),&ctx,pos)?;
            if value.is_finite() {
                let cap = (value + 0.5).floor().max(0.0) as i64;
                // [PY] allocator.try_schedule: under the sequential selector MaxSetups 0 is no limit
                max_setups[si] = if !spec.realtest && cap == 0 { i64::MAX } else { cap };
            }
        }
    }
    // Refused-entry labels only: [PY]'s own MaxSetups count, which also counts the report-only candidates that take a
    // slot there (kernel _allocate W.slots); empty without include_refused_entries.
    py_slots.clear();
    if cx.refused.is_some() { py_slots.extend_from_slice(setup_used); }
    alloc_lap(0, &mut since);
    new_orders.clear();
    close_orders.clear();
    sequential_zero.clear();
    sequential_kept.fill(0);
    // Row 41: the cells the sequential MaxPerTurn trim drops (refused-entry reports only)
    let mut trimmed: Vec<(usize, usize, f64)> = Vec::new();
    let taken = resting;
    // 543 P1-b6: this bar's turn order (spec.strategy_order unless a runtime StrategyScore ranks it, rank_strategies)
    let turn_order = cx.turn_order.borrow().clone();
    // Ordinary strategies complete all their turns before the ThisClose cohort begins.
    for close_cohort in [false,true] {
        loop {
            let mut progressed = false;
            for &si in &turn_order {
                if cursor[si] >= per[si].len() { continue; }
                let st = &spec.strategies[si];
                if !st.tracker && cx.maintenance_blocked.get() { continue; }
                if !st.tracker && cx.entry_gate.get().is_some() { continue; }
                if if spec.realtest { (st.entry_time == "this_close") != close_cohort } else { close_cohort } { continue; }
                // 543 row 6 CASH-8 ([PY] driver.py _stats_group_cap_base, allocator.py sg_eq): a percent StatsGroup
                // cap divides by the entering strategy's S.Alloc (realtest_guide.txt 16735, 17023): the decision
                // equity for a strategy sized from the account, else its own allocation (zero read as 1). The
                // reader's denominator of OrderSum's FillFraction in the live allocation is its S.Alloc too ([PY]
                // _ss_eq: a tracker reads its own beside combined equity too, while its group cap divides by the
                // account there, as _stats_group_cap_base ignores the tracker mask).
                let own_alloc = (!st.combined_sizing).then(|| cx.allocation.borrow()[si]);
                let group_eq = own_alloc.map_or(eq_mtm, |base| if base != 0.0 { base } else { 1.0 });
                let reader_eq = if st.combined_sizing && !st.tracker { eq_base } else { cx.allocation.borrow()[si] };
                // C23 (batch B): a MaxPerTurn of 0 or less admits no entry ([PY] allocator entries_this_turn >= mpt)
                let mpt = if !spec.realtest { i64::MAX } else { st.max_per_turn.max(0) };
                let mut this_turn = 0;
                let opp_side = usize::from(st.side > 0.0);
                // [PY] kernel _allocate without Turns: the candidate after the strategy's MaxPerTurn entries reports
                // max_per_turn once its SetupSkip passes (those it skips report setup_skip first).
                let probe_turn = cx.refused.is_some() && spec.realtest && !spec.turns;
                while cursor[si] < per[si].len() && (this_turn < mpt || probe_turn) {
                    let n = per[si][cursor[si]];
                    let c = &cands[n];
                    cursor[si] += 1;
                    progressed = true;
                    let j = c.symbol;
                    let k = si * n_sym + j;
                    let prior_order = prior_close_orders.and_then(|orders| orders.get(&(si, j)).copied());
                    // A previously queued order can also hold a same-close exit's cell.
                    if allocation_only && prior_order.is_none() && pos[k].is_some() { continue; }
                    if n >= phantom_from {
                        // A candidate on a row without the symbol's bar (refused-entry reports only): the checks
                        // [PY] makes before its invalid_price, none of which changes a count here.
                        if !spec.realtest { cx.refuse(t, si, j, REJ_EXTERN, "extern", OWNER_STRATEGY); continue; }
                        if let Some(id) = st.ids.setup_skip {
                            let ctx = PosCtx { portfolio_netexp: live_net / eq_mtm, ..PosCtx::default() };
                            let v = cx.eval(si, j, id, Some(c.src), &ctx, pos)?;
                            if !v.is_finite() || v != 0.0 { cx.refuse(t, si, j, REJ_SETUP_SKIP, "setup_skip", OWNER_STRATEGY); continue; }
                        }
                        if this_turn >= mpt { cx.refuse(t, si, j, REJ_CAPACITY, "max_per_turn", OWNER_STRATEGY); break; }
                        if held(pos, k) || taken[k] { continue; }
                        let (code, cap, owner) = if spec.block_same_bar_reentry && exited_this_bar[k] {
                            (REJ_SAME_BAR_REENTRY, "same_bar_reentry", OWNER_STRATEGY)
                        } else if spec.entry_require_flat_prev_close && held_prev_close[k] {
                            (REJ_HELD_PREV_CLOSE, "flat_prev_close", OWNER_STRATEGY)
                        } else if !st.tracker && !spec.allow_opposite_same_sym
                            && (sym_opp_held[j][opp_side] > 0 || sym_opp_taken[j][opp_side] > 0) {
                            (REJ_OPPOSITE_HELD, "opposite_held", OWNER_ACCOUNT)
                        } else if (st.ids.entry_limit.is_some() || st.ids.entry_stop.is_some())
                            && ![cand_value(cx, c, 0, pos)?, cand_value(cx, c, 1, pos)?].iter().flatten().any(|v| v.is_finite()) {
                            continue;  // a price order without a level is no order
                        } else {
                            let open_ok = false;
                            let full = if py_slots.is_empty() { setup_used[si] >= max_setups[si] } else { py_slots[si] >= max_setups[si] };
                            let label = slot_label(cx, si, j, c, pos, full, symbol_taken[j], occupied[si],
                                &group_members[si], group_sym, &categories, open_ok)?;
                            // [PY] MaxNewEntries precedes the price check: the slot stays used and the turn ends
                            if spec.realtest && !st.tracker && !matches!(label.1, "max_setups" | "max_same_symbol" | "max_positions" | "max_same_category")
                                && spec.max_new_entries.is_some_and(|cap| new_total >= cap) {
                                setup_used[si] += 1;
                                if !py_slots.is_empty() { py_slots[si] += 1; }
                                cx.refuse(t, si, j, REJ_CAPACITY, "max_new_entries", OWNER_ACCOUNT);
                                break;
                            }
                            // [PY] a candidate a count cap refuses after its MaxSetups check keeps the slot
                            if slot_kept(label.1) {
                                setup_used[si] += 1;
                                if !py_slots.is_empty() { py_slots[si] += 1; }
                            }
                            label
                        };
                        cx.refuse(t, si, j, code, cap, owner);
                        continue;
                    }
                    let i = local.at(j, t);
                    // An exact 0 leg is absent; an order whose finite legs are all 0 is a market order ([PY]
                    // driver.py _entry_order_price / _entry_zero_market, kernel _entry_rows; native c_limit0_*)
                    let legs = [cand_value(cx,c,0,pos)?, cand_value(cx,c,1,pos)?];
                    let mut finite = legs.iter().flatten().filter(|v| v.is_finite()).peekable();
                    let zero_market = finite.peek().is_some() && finite.all(|&v| v == 0.0);
                    let [limit_leg, stop_leg] = legs.map(|v| v.filter(|&x| x != 0.0 && !zero_market));
                    // 8b C ([PY] _entry_order_price, _scheduled_order_price_anchor): a leg or an order bar's close is
                    // in its own bar's units, the order rests in this bar's
                    let r_src = cx.split_r(j, Some(cx.first_row[j] + c.src));
                    // [PY] kernel _cand_order/_anchor, program _coarse_rows: the fine panel has no close for a
                    // Daily-only (coarse) symbol, so the RealTest allocator sizes a ThisClose/NextClose market order
                    // on it at the pre-close published mark PXC (this bar's Daily open, else the carried mark) and
                    // clips it to cash at that price; the Daily close is not known at the decision.
                    let coarse_close_px = (spec.realtest && matches!(st.entry_time.as_str(), "this_close" | "next_close")
                        && cx.sym_is_coarse[j])
                        .then(|| { let o = if i != usize::MAX { cx.symbols[j].execution().o(i) } else { f64::NAN };
                            if o.is_finite() { o } else { open_marks[j] } });
                    let (level,kind) = if let Some(v) = limit_leg { (v / r_src,"limit") }
                        else if let Some(v) = stop_leg { (v / r_src,"stop") }
                        else if st.setup_close_anchor && st.clock_id.is_none() {
                            let b = cx.symbols[j].execution();
                            let prev = if t > 0 { local.at(j, t - 1) } else { usize::MAX };
                            (if prev != usize::MAX && b.c(prev).is_finite() && b.c(prev) > 0.0 {
                                b.c(prev) / cx.split_r(j, Some(t - 1)) }
                            // [PY] AllowMissingBar carries the setup: the order was sent at its source row's close
                            else if st.allow_missing_bar && b.c(c.src).is_finite() && b.c(c.src) > 0.0 { b.c(c.src) / r_src }
                            else { b.o(i) }, "market")
                        }
                        else if let Some(px) = coarse_close_px { (px, "market") }
                        // [PY] kernel _anchor under the sequential selector: a scheduled order sizes at its decision
                        // row's close in this bar's units, the fill price when that close is missing (always for a
                        // Daily-only symbol: the fine panel has no close for it). The core's own Weekly clock too: a
                        // missing day moves a run off the legacy plan onto it, and earlier rows must not move.
                        else if !spec.realtest && (st.scheduled || st.weekly) && !st.same_bar_open && !cx.sym_is_coarse[j] {
                            let b = cx.symbols[j].execution();
                            let fill = if matches!(st.entry_time.as_str(), "this_close" | "next_close") { b.c(i) } else { b.o(i) };
                            (if b.c(c.src).is_finite() && b.c(c.src) > 0.0 { b.c(c.src) / r_src } else { fill }, "market")
                        }
                        else if !spec.realtest || st.same_bar_open || cx.session(si, j).is_some_and(|p| p.supplied.is_some()) { (if matches!(st.entry_time.as_str(), "this_close" | "next_close") {
                            cx.symbols[j].execution().c(i) } else { cx.symbols[j].execution().o(i) }, "market") }
                        else {
                            // A missing source close sizes at the fill price ([PY] resolve_scheduled_order_price_anchor).
                            let b = cx.symbols[j].execution();
                            (if b.c(c.src).is_finite() && b.c(c.src) > 0.0 { b.c(c.src) / r_src } else { b.o(i) }, "market")
                        };
                    let step = if i != usize::MAX { cx.step(si,j,Some(i),level,pos)? } else { 0.0 };
                    let anchor = if kind == "market" { level } else {
                        price_round(order_step(spec.order_price_steps, level, st.side, kind == "stop"), step)?
                    };
                    let stop_limit = if let (Some(_), Some(stop)) = (limit_leg, stop_leg) {
                        let raw = stop / r_src;
                        let tick = if i != usize::MAX { cx.step(si, j, Some(i), raw, pos)? } else { 0.0 };
                        Some(price_round(order_step(spec.order_price_steps, raw, st.side, true), tick)?)
                    } else { None };
                    // an order for this close is sized and paid at this row's rate; the limits keep the one before
                    let pay = spec.money(j, if st.entry_time == "this_close" { t + 1 } else { t });
                    // 66d [PY] _compute_entry_shares sizes zero, before reading Quantity, while new exposure is blocked
                    let q = if !st.tracker && cx.exposure_blocked.get() { 0.0 } else { cand_value(cx,c,2,pos)?.unwrap_or(st.quantity) };
                    // Tracker capital is an independent analytic basis; it never spends or constrains account cash
                    // (driver_runtime.py:60-77, driver.py:6840-6842).
                    let sizing_basis = cx.allocation.borrow()[si];
                    // [PY] _compute_entry_shares: a NaN or infinite Quantity sizes zero shares (A3c: refused as
                    // qty_nonfinite); only a runtime one warns
                    let nonfinite_quantity = !q.is_finite();
                    let invalid_quantity = cx.runtime_quantity[si] && nonfinite_quantity;
                    let finite_q = if nonfinite_quantity { 0.0 } else { q };
                    let mut shares = match st.qty_type.as_str() {
                        "percent" => (sizing_basis * finite_q).max(0.0) / (anchor * pay),
                        "shares" => finite_q,
                        "money" | "value" => finite_q / (anchor * pay),
                        "fraction" => (cx.sizing_cash(si, *cash) * finite_q).max(0.0) / (anchor * pay),
                        other => return Err(format!("QtyType {other} is not supported yet")),
                    };
                    // The size it would rest with is frozen after admission (below), unclipped here.
                    let mut rest_shares = shares;
                    // The sequential selector only counts at allocation; [PY] _fill_scheduled_py sizes the order at its
                    // fill, clipped to the account's cash then (after the bar's earlier fills, short proceeds included).
                    let mut rounding_budget = None;
                    if spec.realtest && !st.tracker && st.side > 0.0 && (cx.bp_lev.is_some() || cx.cash_clip) {
                        let clip_px = if let Some(px) = coarse_close_px { px }
                            else if matches!(st.entry_time.as_str(), "this_close" | "next_close") { cx.symbols[j].execution().c(i) }
                            else { cx.symbols[j].execution().o(i) };
                        // [PY] D15: the buying power is one budget, less the running long book and the long
                        // reservations (allocator sizing_fn(..., lv + reserved_long_val)).
                        let committed = if cx.bp_running { book_long + reserved[0] } else { pass_long };
                        let close_entry = matches!(st.entry_time.as_str(), "this_close");
                        let budget = cx.buying_power().map_or(
                            (*cash + if close_entry { release_cash } else { 0.0 }).max(0.0), |power|
                            cx.spot_clip((power - (committed + cx.bp_long_offset.get())).max(0.0), *cash));
                        // [PY] the sizing tail's clip (step_rounding.drop_dust): a float-artifact cut is no trade
                        let notional = clip_px * if cx.bp_lev.is_some() && !cx.spot_cash { cx.pv(j) } else { pay };
                        shares = drop_dust(shares.min(budget / notional), shares);
                        rounding_budget = Some((budget, notional));
                    }
                    if cx.quantity_constraints[si] {
                        shares = cx.size_quantity(si, j, c.src, shares, rounding_budget, pos)?;
                    }
                    if let Some(order) = prior_order { shares = order.shares; }
                    let anchor = prior_order.map_or(anchor, |order| order.anchor);
                    let mut value = shares * anchor * cx.pv(j);
                    let seen = if st.qty_type == "shares" { 1.0 } else { pay / cx.pv(j) };
                    // SetupSkip includes the candidate's own order in NetExp. A prior order already passed it.
                    if let Some(id) = st.ids.setup_skip.filter(|_| prior_order.is_none()) {
                        let candidate_value = if value.is_finite() && shares > 0.0 { st.side * value * seen } else { 0.0 };
                        let own_order_fraction = cx.reads_own_fraction[id].then(|| own_order_fraction(
                            &own_order_value[si * n_sym..(si + 1) * n_sym], j, candidate_value, reader_eq,
                        ));
                        let ctx = PosCtx { portfolio_netexp: live_net / eq_mtm + candidate_value / eq_mtm,
                            own_order_fraction, ..PosCtx::default() };
                        // The candidate's own order counts in OrderSum unless this call already scheduled its cell.
                        let candidate = (cx.agg_on && own_order_value[k].is_none()).then(|| cx.live_view(|view|
                            view.insert_order(order_item(cx, si, j, shares, anchor * seen, eq_base))));
                        let v = cx.eval(si,j,id,Some(c.src),&ctx,pos);
                        if let Some(at) = candidate { cx.live_view(|view| view.orders.remove(at)); }
                        let v = v?;
                        if !v.is_finite() || v != 0.0 { cx.refuse(t, si, j, REJ_SETUP_SKIP, "setup_skip", OWNER_STRATEGY); continue; }
                    }
                    if this_turn >= mpt { cx.refuse(t, si, j, REJ_CAPACITY, "max_per_turn", OWNER_STRATEGY); break; }
                    if held(pos, k) || taken[k] || (accepted[n] && !exited_this_bar[k]) { continue; }
                    // [PY] allocator.try_schedule (sequential selector): opposite held positions (not this pass's
                    // orders), then the category cap, the symbol taken this pass, MaxPositions
                    let sequential_label = |fallback: (i64, &'static str, i64)| -> Result<(i64, &'static str, i64), String> {
                        if spec.realtest || cx.refused.is_none() { return Ok(fallback); }
                        if !st.tracker && !spec.allow_opposite_same_sym && (0..s_count).any(|o| o != si && !spec.strategies[o].tracker
                            && pos[o*n_sym+j].as_ref().is_some_and(|p| p.side_of(&spec.strategies[o]) != st.side)) {
                            return Ok((REJ_OPPOSITE_HELD, "opposite_held", OWNER_ACCOUNT));
                        }
                        if let (Some(id), Some(cap)) = (cx.category_field[si], st.max_same_category) {
                            let v = cx.eval(si, j, id, Some(c.src), &PosCtx::default(), pos)?;
                            let v = if v.is_nan() { 0.0 } else { v.round_ties_even() };
                            if v != 0.0 && v.is_finite() && *categories[si].get(&(v as i64)).unwrap_or(&0) >= cap {
                                return Ok((REJ_MAX_SAME_CATEGORY, "max_same_category", OWNER_STRATEGY));
                            }
                        }
                        if !st.tracker && !spec.allow_multi_strategy_same_symbol && symbol_taken[j] {
                            return Ok((REJ_MAX_SAME_SYMBOL, "max_same_symbol", OWNER_ACCOUNT));
                        }
                        if occupied[si] >= st.max_positions { return Ok((REJ_CAPACITY, "max_positions", OWNER_STRATEGY)); }
                        Ok(fallback)
                    };
                    if spec.block_same_bar_reentry && prior_order.is_none() && exited_this_bar[k] {
                        // [PY] block_same_bar_reentry (default on); the sequential selector checks the
                        // opposite side first
                        let opposite = !spec.realtest && !st.tracker && !spec.allow_opposite_same_sym && (0..s_count).any(|o| o != si
                            && !spec.strategies[o].tracker
                            && pos[o*n_sym+j].as_ref().is_some_and(|p| p.side_of(&spec.strategies[o]) != st.side));
                        if opposite { cx.refuse(t, si, j, REJ_OPPOSITE_HELD, "opposite_held", OWNER_ACCOUNT); }
                        else { cx.refuse(t, si, j, REJ_SAME_BAR_REENTRY, "same_bar_reentry", OWNER_STRATEGY); }
                        continue;
                    }
                    if spec.entry_require_flat_prev_close && held_prev_close[k] {
                        cx.refuse(t, si, j, REJ_HELD_PREV_CLOSE, "flat_prev_close", OWNER_STRATEGY);
                        continue;
                    }
                    // [PY] the sequential selector's opposite check reads the positions held when the pass starts
                    // (allocator.try_schedule state_active), not this pass's orders; the RealTest one reads both
                    if !st.tracker && !spec.allow_opposite_same_sym
                        && (sym_opp_held[j][opp_side] > 0 || (spec.realtest && sym_opp_taken[j][opp_side] > 0)) {
                        let (code, cap, owner) = sequential_label((REJ_OPPOSITE_HELD, "opposite_held", OWNER_ACCOUNT))?;
                        cx.refuse(t, si, j, code, cap, owner);
                        continue;
                    }
                    // A price order without a finite level is no order (no slot); an invalid market price takes and
                    // frees a slot after the count checks ([PY] kernel _allocate invalid_price).
                    let invalid_price = !anchor.is_finite() || anchor <= 0.0;
                    if invalid_price && kind != "market" {
                        // [PY] a finite level at or below zero is an order: after the slot checks it reports
                        // invalid_price (no open) or zero_sizing, and a count cap that refuses it keeps its MaxSetups slot.
                        if anchor.is_finite() && (cx.refused.is_some() || st.ids.max_setups.is_some()) {
                            let open_ok = i != usize::MAX && cx.symbols[j].execution().o(i).is_finite() && cx.symbols[j].execution().o(i) > 0.0;
                            let full = if py_slots.is_empty() { setup_used[si] >= max_setups[si] } else { py_slots[si] >= max_setups[si] };
                            let (code, cap, owner) = slot_label(cx, si, j, c, pos, full, symbol_taken[j],
                                occupied[si], &group_members[si], group_sym, &categories, open_ok)?;
                            if slot_kept(cap) {
                                setup_used[si] += 1;
                                if !py_slots.is_empty() { py_slots[si] += 1; }
                            }
                            cx.refuse(t, si, j, code, cap, owner);
                        }
                        continue;
                    }
                    if setup_used[si] >= max_setups[si] { cx.refuse(t, si, j, REJ_CAPACITY, "max_setups", OWNER_STRATEGY); continue; }
                    setup_used[si] += 1;
                    // Labels only: where [PY]'s count is full the candidate reports max_setups whatever refuses it here.
                    let py_full = !py_slots.is_empty() && py_slots[si] >= max_setups[si];
                    if !py_slots.is_empty() && !py_full { py_slots[si] += 1; }
                    let late = |label: (i64, &'static str, i64)| if py_full { (REJ_CAPACITY, "max_setups", OWNER_STRATEGY) } else { label };
                    let cell_category = || -> Result<i64, String> {
                        let category = match cx.category_field[si] {
                            Some(id) => cx.eval(si, j, id, Some(c.src), &PosCtx::default(), pos)?,
                            None => 0.0,
                        };
                        let category = if category.is_nan() { 0.0 } else { category };
                        if !category.is_finite() || (category - category.round_ties_even()).abs() > 1e-9
                            || category.abs() >= i64::MAX as f64 {
                            return Err(format!("{}: Category must resolve to a finite integer", st.name));
                        }
                        Ok(category.round_ties_even() as i64)
                    };
                    let mut sequential_category = None;
                    if !spec.realtest {
                        // Row 17 (c) [PY] allocator.try_schedule after MaxSetups, in its order: each StatsGroup's
                        // symbol count, the strategy's then each group's category count (positions, working orders
                        // and this pass's cells of the members), the symbol taken this pass, MaxPositions. A refusal
                        // gives the MaxSetups slot back.
                        let category = cell_category()?;
                        sequential_category = Some(category);
                        let label = if let Some(&g) = group_members[si].iter().find(|&&g| {
                            let cap = spec.stats_groups[g].max_same_symbol;
                            cap > 0 && group_sym[g][j] >= cap
                        }) { Some((REJ_MAX_SAME_SYMBOL, "max_same_symbol", g as i64)) }
                        else if let Some(owner) = category_cap(spec, si, &group_members[si], &categories, category) {
                            Some((REJ_MAX_SAME_CATEGORY, "max_same_category", owner))
                        } else if !st.tracker && !spec.allow_multi_strategy_same_symbol && symbol_taken[j] {
                            Some((REJ_MAX_SAME_SYMBOL, "max_same_symbol", OWNER_ACCOUNT))
                        } else if occupied[si] >= st.max_positions {
                            Some((REJ_CAPACITY, "max_positions", OWNER_STRATEGY))
                        } else { None };
                        if let Some(label) = label {
                            let (code, cap, owner) = late(label);
                            cx.refuse(t, si, j, code, cap, owner);
                            setup_used[si] -= 1;
                            if !py_slots.is_empty() && !py_full { py_slots[si] -= 1; }
                            continue;
                        }
                    }
                    // [PY] allocator.try_schedule counts MaxSetups on scheduled cells only: a sequential refusal after
                    // the check gives the slot back (the RealTest allocator keeps it)
                    if !st.tracker && !spec.allow_multi_strategy_same_symbol && symbol_taken[j] {
                        let (code, cap, owner) = late(sequential_label((REJ_MAX_SAME_SYMBOL, "max_same_symbol", OWNER_ACCOUNT))?);
                        cx.refuse(t, si, j, code, cap, owner);
                        if !spec.realtest {
                            setup_used[si] -= 1;
                            if !py_slots.is_empty() && !py_full { py_slots[si] -= 1; }
                        }
                        continue;
                    }
                    if occupied[si] >= st.max_positions {
                        let (code, cap, owner) = late(sequential_label((REJ_CAPACITY, "max_positions", OWNER_STRATEGY))?);
                        cx.refuse(t, si, j, code, cap, owner);
                        if !spec.realtest {
                            setup_used[si] -= 1;
                            if !py_slots.is_empty() && !py_full { py_slots[si] -= 1; }
                        }
                        continue;
                    }
                    if let Some(&g) = group_members[si].iter().find(|&&g| {
                        let cap = spec.stats_groups[g].max_same_symbol;
                        cap > 0 && group_sym[g][j] >= cap
                    }) {
                        let (code, cap, owner) = late((REJ_MAX_SAME_SYMBOL, "max_same_symbol", g as i64));
                        cx.refuse(t, si, j, code, cap, owner);
                        continue;
                    }
                    // a refusal that frees the slot frees [PY]'s too
                    let free_py = |py_slots: &mut Vec<i64>| if !py_slots.is_empty() && !py_full { py_slots[si] -= 1; };
                    let category = match sequential_category { Some(category) => category, None => cell_category()? };
                    // Categories stay frozen on orders/positions until release (allocator.py:1829-1862).
                    if let Some(owner) = category_cap(spec, si, &group_members[si], &categories, category) {
                        let (code, cap, owner) = late((REJ_MAX_SAME_CATEGORY, "max_same_category", owner));
                        cx.refuse(t, si, j, code, cap, owner);
                        free_py(py_slots);
                        setup_used[si] -= 1;
                        continue;
                    }
                    // [PY] _allocate_py trims the sequential mask to MaxPerTurn after the allocator: a cell past it keeps
                    // the strategy's slot, the symbol and its category for this pass, but makes no order
                    if !spec.realtest && st.max_per_turn < 1_000_000 {
                        if sequential_kept[si] >= st.max_per_turn {
                            if cx.refused.is_some() { trimmed.push((si, j, c.score)); }
                            occupied[si] += 1;
                            if !st.tracker && !spec.allow_multi_strategy_same_symbol { symbol_taken[j] = true; touched_j.push(j); }
                            if count_categories { *categories[si].entry(category).or_default() += 1; }
                            // [PY] try_schedule counted the cell in its StatsGroups before the trim
                            if !group_members[si].is_empty() { touched_j.push(j); }
                            for &g in &group_members[si] { group_sym[g][j] += 1; }
                            continue;
                        }
                        sequential_kept[si] += 1;
                    }
                    // [PY] allocator.py B.4 MaxNewEntries: the pass's real admissions; the slot stays used and the
                    // strategy's turn ends
                    // (the sequential selector counts at the fill: commit_entry)
                    if spec.realtest && !st.tracker && spec.max_new_entries.is_some_and(|cap| new_total >= cap) {
                        let (code, cap, owner) = late((REJ_CAPACITY, "max_new_entries", OWNER_ACCOUNT));
                        cx.refuse(t, si, j, code, cap, owner);
                        break;
                    }
                    if invalid_price {
                        let (code, cap, owner) = late((REJ_SETUP_SKIP, "invalid_price", OWNER_STRATEGY));
                        cx.refuse(t, si, j, code, cap, owner);
                        free_py(py_slots);
                        setup_used[si] -= 1;
                        continue;
                    }
                    if invalid_quantity && prior_order.is_none() {
                        cx.warnings.borrow_mut().push((si, j, t, q, 1));
                        shares = 0.0;
                    }
                    // [PY] _fill_scheduled_py: under QtyPrice: FillPrice the sequential selector sizes the cell again
                    // at its fill price, so a size the order price rounds to zero still makes an order
                    // (a fraction of the cash too: an earlier fill of the bar may bring some)
                    let fill_sized = !spec.realtest && (st.qty_price_fill || st.qty_type == "fraction") && prior_order.is_none() && !nonfinite_quantity
                        && shares == 0.0;
                    if (!shares.is_finite() || shares <= 0.0) && !fill_sized {
                        if !spec.realtest {
                            // [PY] the sequential selector schedules the cell (it takes the strategy's slot, the symbol
                            // and its category for this pass) and sizes it at the fill, where it is dropped
                            // (qty_zero_after_sizing); it stays a candidate of a later pass.
                            occupied[si] += 1;
                            if !st.tracker { symbol_taken[j] = true; touched_j.push(j); }
                            if count_categories { *categories[si].entry(category).or_default() += 1; }
                            if !group_members[si].is_empty() { touched_j.push(j); }
                            for &g in &group_members[si] { group_sym[g][j] += 1; }
                            if cx.refused.is_some() || nonfinite_quantity {
                                // reported among the fills, in fill order (its creation priority); EntrySkip first
                                let reason = if entry_skip_holds(cx, si, j, anchor, pos, c.src)? { "entry_skip_at_fill" }
                                    else if nonfinite_quantity { "qty_nonfinite" } else { "qty_zero_after_sizing" };
                                if reason == "qty_nonfinite" { cx.nonfinite.borrow_mut().push((t, si, j)); }
                                if cx.refused.is_some() {
                                    let class = if matches!(st.entry_time.as_str(), "this_close" | "next_close")
                                        || (st.market_close && kind == "market") { 2 } else { 0 };
                                    sequential_zero.push((class, { *priority += 1; *priority }, si, j, reason));
                                }
                            }
                            continue;
                        }
                        let (code, cap, owner) = late((REJ_SETUP_SKIP,
                            if nonfinite_quantity { "qty_nonfinite" } else { "zero_sizing" }, OWNER_STRATEGY));
                        if cap == "qty_nonfinite" { cx.nonfinite.borrow_mut().push((t, si, j)); }
                        cx.refuse(t, si, j, code, cap, owner);
                        free_py(py_slots);
                        setup_used[si] -= 1;
                        continue;
                    }
                    let margin_unit = if let Some(order) = prior_order { order.margin_unit }
                        else { cx.margin(si,j,c.src,pos,true,0.0,spec.strategies[si].side)? };
                    if margin_unit.is_nan() {
                        // F5 ([PY] kernel.py _allocate): FuturesMargin n/a at the decision drops the setup (native, no
                        // Skip row).
                        let (code, cap, owner) = late((REJ_SETUP_SKIP, "futures_margin_unavailable", OWNER_STRATEGY));
                        cx.refuse(t, si, j, code, cap, owner);
                        free_py(py_slots);
                        setup_used[si] -= 1;
                        continue;
                    }
                    // [PY] kernel _allocate: the cap a rejected candidate reports. The account caps (the last one
                    // breached), then a StatsGroup count cap, else the first group's exposure cap; a futures order's
                    // collateral breaching a floor overrides them; else the tightest bounded cap, the account symbol cap.
                    let refuse_cap = |commission: f64, shares: f64, value: f64| {
                        if cx.refused.is_none() { return; }
                        let mut label: Option<(&'static str, i64)> = None;
                        if spec.realtest && !st.tracker {
                            let (lvc, svc) = if cx.exposure_caps_on { (book_long + reserved[0], book_short + reserved[1]) }
                                else { (0.0, 0.0) };
                            label = account_cap_label(spec, st.side, lvc, svc, value, eq_mtm, cx.decision_equity_zero.get())
                                .map(|cap| (cap, OWNER_ACCOUNT));
                        }
                        let caps_of = |g: usize, k: usize, fixed: Option<f64>| if cx.group_has_formula_cap[g][k] {
                            numeric.formula_caps[g][k] } else { fixed };
                        for &g in &group_members[si] {
                            let group = &spec.stats_groups[g];
                            if caps_of(g, 0, group.max_positions).is_some_and(|cap| (numeric.positions[g] + 1) as f64 > cap) {
                                label = Some(("max_positions", g as i64));
                                break;
                            }
                            if numeric.new_caps[g].is_some_and(|cap| (numeric.new_positions[g] + 1) as f64 > cap) {
                                label = Some(("max_new_positions", g as i64));
                                break;
                            }
                        }
                        if label.is_none() {
                            label = group_members[si].iter().find_map(|&g| numeric.exposure_label(
                                &spec.stats_groups[g], g, st.side, value, group_eq, |k, fixed| caps_of(g, k, fixed))
                                .map(|cap| (cap, g as i64)));
                        }
                        if margin_unit != 0.0 {
                            // [PY] margin_floor_blocked: the last floor group the collateral breaches, over any label
                            for &g in &group_members[si] {
                                if spec.stats_groups[g].min_free_cash.is_some_and(|floor|
                                    shares * margin_unit + commission > numeric.free_cash[g] - floor) {
                                    label = Some(("min_free_cash", g as i64));
                                }
                            }
                        }
                        if label.is_none() {
                            // [PY] _bounded_headroom: the tightest bounded cap, per group its cash floor then its
                            // symbol cap, the first smallest headroom winning
                            let mut tightest: Option<(f64, &'static str, usize)> = None;
                            for &g in &group_members[si] {
                                if let Some((h, field)) = bounded_headroom(&spec.stats_groups[g], numeric, g, j, category, st.side, group_eq, value, commission,
                                    (margin_unit != 0.0).then(|| shares * margin_unit)) {
                                    if tightest.is_none_or(|(x, _, _)| h < x) { tightest = Some((h, field, g)); }
                                }
                            }
                            if let Some((_, field, g)) = tightest.filter(|&(h, _, _)| value > h) { label = Some((field, g as i64)); }
                        }
                        if label.is_none() && spec.realtest && !st.tracker && spec.max_symbol_exposure.is_some_and(|cap|
                            ((symbol_shares[j]+st.side*shares)*anchor*cx.pv(j)).abs() > eq_mtm.max(0.0)*cap+1e-12) {
                            label = Some(("max_symbol_exposure", OWNER_ACCOUNT));
                        }
                        let (cap, owner) = label.unwrap_or(("capacity", OWNER_ACCOUNT));
                        let (code, cap, owner) = late((REJ_CAPACITY, cap, owner));
                        cx.refuse(t, si, j, code, cap, owner);
                    };
                    let mut reduce_cut = false;
                    // Settings ShrinkToFit (PhotonTest extension): cut the entry to the room left under its groups'
                    // exposure caps (positions, all working orders and this pass's admissions, as the check below
                    // counts them) instead of refusing it whole. Never above the intended size; below the minimum
                    // fraction of it, or when a count cap binds, the check below refuses it as before.
                    if let Some(min_fraction) = spec.shrink_to_fit.filter(|_| !st.tracker && value.is_finite() && value > 0.0) {
                        let room = shrink_room(spec, &numeric, &group_members[si], j, st.side, eq_mtm);
                        if value > room {
                            let mut fit = shares * (room.max(0.0) / value) * (1.0 - 1e-9);
                            if cx.quantity_constraints[si] { fit = cx.round_quantity(si, j, c.src, fit, pos)?; }
                            if fit > 0.0 && fit >= min_fraction * shares && fit < shares {
                                shares = fit;
                                rest_shares = rest_shares.min(fit);
                                value = shares * anchor * cx.pv(j);
                            }
                        }
                    }
                    let mut floor_commission = 0.0;
                    // [PY] the entry commission quote of the MinFreeCash groups holding the strategy
                    let floors = &cx.strat_floors[si];
                    if !floors.is_empty() {
                        let ctx = PosCtx { shares, fill_price:anchor, fill_value:value, side:st.side, ..PosCtx::default() };
                        floor_commission = if let Some(order) = prior_order { order.allocation_commission }
                            else { cx.commission(si,j,Some(c.src),&ctx,pos)? };
                    }
                    let (lvc, svc) = if cx.exposure_caps_on { (book_long + reserved[0], book_short + reserved[1]) }
                        else { (0.0, 0.0) };
                    // [PY] kernel.py _allocate / allocator.py allocate_entries_realtest: an unset MaxGrossExp is
                    // +inf, and inf times a negative decision equity blocks every real entry (the slot stays used);
                    // with no caps set the book does not matter, only the sign of the equity. Exactly zero equity
                    // (eq_mtm is then the 1.0 guard) leaves no gross room either, an unset cap included
                    // ([PY] kernel AI_EQ_ZERO, finish 1b item 3).
                    let account_blocked = spec.realtest && !st.tracker
                        && account_cap_label(spec, st.side, lvc, svc, value, eq_mtm, cx.decision_equity_zero.get()).is_some();
                    // StatsGroup count caps: never reduced
                    let count_blocked = group_members[si].iter().any(|&g| {
                        let group = &spec.stats_groups[g];
                        let cap = if cx.group_has_formula_cap[g][0] { numeric.formula_caps[g][0] } else { group.max_positions };
                        cap.is_some_and(|cap| (numeric.positions[g] + 1) as f64 > cap)
                            || numeric.new_caps[g].is_some_and(|cap| (numeric.new_positions[g] + 1) as f64 > cap)
                    });
                    // [PY] allocator.py group checks over the entering strategy's allocation; the one-sided net band:
                    // a short meets only MinNetExp, a long only MaxNetExp
                    let group_label = |value: f64| group_members[si].iter().find_map(|&g| {
                        let cap = |k: usize, fixed: Option<f64>| if cx.group_has_formula_cap[g][k] {
                            numeric.formula_caps[g][k] } else { fixed };
                        numeric.exposure_label(&spec.stats_groups[g], g, st.side, value, group_eq, cap).map(|cap| (cap, g as i64))
                    });
                    let group_blocked = group_label(value).is_some();
                    // [PY] the bounded caps (MinFreeCash, the group symbol cap): every group's headroom, the first
                    // smallest; a futures order's collateral and commission past a floor blocks it outright
                    let mut margin_floor = false;
                    let mut bounded: Option<(f64, &'static str, usize)> = None;
                    for &g in &group_members[si] {
                        let group = &spec.stats_groups[g];
                        if margin_unit != 0.0 && group.min_free_cash.is_some_and(|floor|
                            shares * margin_unit + floor_commission > numeric.free_cash[g] - floor) {
                            margin_floor = true;
                        }
                        if let Some((h, field)) = bounded_headroom(group, numeric, g, j, category, st.side,
                            group_eq, value, floor_commission, (margin_unit != 0.0).then(|| shares * margin_unit)) {
                            if bounded.is_none_or(|(x, _, _)| h < x) { bounded = Some((h, field, g)); }
                        }
                    }
                    let bounded_blocked = margin_floor || bounded.is_some_and(|(h, _, _)| value > h);
                    // [PY] the sequential selector checks the symbol cap at the fill (sequential_fill_label)
                    let symbol_blocked = spec.realtest && !st.tracker && spec.max_symbol_exposure.is_some_and(|cap|
                        ((symbol_shares[j]+st.side*shares)*anchor*cx.pv(j)).abs() > eq_mtm.max(0.0)*cap+1e-12);
                    if account_blocked || count_blocked || group_blocked || bounded_blocked || symbol_blocked {
                        // C.6 Reduce (E2c, row 25): [PY] allocate_entries_realtest's sequence: the continuous headroom
                        // (account and StatsGroup caps), the bounded headroom, the dollar floor, then the rechecks
                        let formula = st.fields.get("reduce").copied();
                        let reduce_on = prior_order.is_none() && (st.reduce_floor.is_some() || formula.is_some());
                        if reduce_on && count_blocked && margin_floor {
                            // [PY] the floor's label replaces the count cap's, so Python reduces past the count cap
                            return Err(format!("{}: Reduce of an entry past a StatsGroup count cap and a futures \
                                MinFreeCash floor is not supported yet", st.name));
                        }
                        if count_blocked || !reduce_on {
                            refuse_cap(floor_commission, shares, value); continue;
                        }
                        let contract = anchor * cx.pv(j);
                        let step = reduce_step(spec, st);
                        let mut reduced = reduce_shares(cx, si, j, anchor, shares, eq_mtm, lvc, svc, symbol_shares[j],
                                                        &group_members[si], &*numeric, group_eq)?;
                        if margin_floor {
                            let mut native = bounded.map_or(f64::INFINITY, |b| b.0) / contract;
                            if step > 0.0 && native.is_finite() { native = floor_quantity(native, step)?; }
                            if native > shares + 1e-12 {
                                return Err("MinFreeCash Reduce requires native quantity enlargement; unsupported".into());
                            }
                        }
                        if let Some((h, _, _)) = bounded {
                            reduced = reduced.min(h / contract);
                            if step > 0.0 { reduced = floor_quantity(reduced, step)?; }
                            if reduced < spec.qty_min { reduced = 0.0; }
                        }
                        // [PY] the dollar floor follows the Reduce step rounding, before a deferred QtyRound
                        if reduced > 0.0 && reduced < shares {
                            let floor = if let Some(id) = formula {
                                let mut ctx = PosCtx { side: st.side, ..PosCtx::default() };
                                cx.open_exposure(&mut ctx);
                                cx.eval(si, j, id, Some(c.src), &ctx, pos)?
                            } else {
                                st.reduce_floor.unwrap_or(0.0)
                            };
                            if !floor.is_finite() || (formula.is_some() && floor <= 0.0)
                                || reduced * anchor * cx.pv(j) < floor {
                                reduced = 0.0;
                            }
                        }
                        if reduced <= 0.0 { refuse_cap(floor_commission, shares, value); continue; }
                        reduce_cut |= reduced < shares;
                        shares = reduced;
                        value = shares * anchor * cx.pv(j);
                        // [PY] allocator.py after Reduce: the StatsGroup caps, the account's one-sided net band, the
                        // bounded caps at the commission quoted again (they replace the label), the account symbol cap
                        let [min_net, max_net, ..] = spec.account_caps;
                        let mut label = group_label(value).or_else(|| (!st.tracker).then(|| if st.side < 0.0 {
                                cap_breached_below(lvc - svc - value, min_net.unwrap_or(f64::NEG_INFINITY) * cap_equity(spec, eq_mtm))
                                    .then_some(("min_net_exposure", OWNER_ACCOUNT))
                            } else {
                                cap_breached_above(lvc - svc + value, max_net.unwrap_or(f64::INFINITY) * cap_equity(spec, eq_mtm))
                                    .then_some(("max_net_exposure", OWNER_ACCOUNT))
                            }).flatten());
                        if !floors.is_empty() {
                            let ctx = PosCtx { shares, fill_price:anchor, fill_value:value, side:st.side, ..PosCtx::default() };
                            floor_commission = cx.commission(si,j,Some(c.src),&ctx,pos)?;
                        }
                        let requirement = (margin_unit != 0.0).then(|| shares * margin_unit);
                        for &g in &group_members[si] {
                            let group = &spec.stats_groups[g];
                            if margin_unit != 0.0 && group.min_free_cash.is_some_and(|floor|
                                shares * margin_unit + floor_commission > numeric.free_cash[g] - floor) {
                                return Err("MinFreeCash Reduce still breaches futures collateral floor; unsupported".into());
                            }
                            let head = bounded_headroom(group, numeric, g, j, category, st.side, group_eq,
                                                        value, floor_commission, requirement);
                            if let Some((_, field)) = head.filter(|&(h, _)| value > h) {
                                label = Some((field, g as i64));
                                break;
                            }
                        }
                        let label = label.or_else(|| (!st.tracker && spec.max_symbol_exposure.is_some_and(|cap|
                                ((symbol_shares[j]+st.side*shares)*anchor*cx.pv(j)).abs() > eq_mtm.max(0.0)*cap+1e-12))
                                .then_some(("max_symbol_exposure", OWNER_ACCOUNT)));
                        if let Some(label) = label {
                            let (code, cap, owner) = late((REJ_CAPACITY, label.0, label.1));
                            cx.refuse(t, si, j, code, cap, owner);
                            continue;
                        }
                    }
                    touched_k.push(k);
                    touched_j.push(j);
                    if !taken[k] {
                        taken[k] = true;
                        if !st.tracker { sym_opp_taken[j][usize::from(st.side < 0.0)] += 1; }
                    }
                    if !st.tracker { symbol_taken[j] = true; new_total += 1; }
                    occupied[si] += 1;
                    if count_categories { *categories[si].entry(category).or_default() += 1; }
                    if !st.tracker {
                        symbol_shares[j] += st.side*shares;
                        live_net += st.side*value*seen;
                        if cx.exposure_caps_on {
                            if st.side > 0.0 { book_long += value; } else { book_short += value; }
                        }
                    }
                    own_order_value[k] = Some(st.side*value*seen);
                    if cx.agg_on {
                        cx.live_view(|view| view.insert_order(order_item(cx, si, j, shares, anchor * seen, eq_base)));
                    }
                    for &g in &group_members[si] {
                        numeric.positions[g] += 1; group_sym[g][j] += 1;
                        numeric.new_positions[g] += 1;
                        numeric.add_value(g, st.side, value); numeric.add_symbol(g, j, category, value);
                        // [PY] _bounded_new[gi] += pos_val (the reservation before any QtyFinal or QtyRound)
                        numeric.new_invested[g] += value;
                    }
                    this_turn += 1;
                    accepted[n] = true;
                    // Unscheduled orders keep the legacy bar-age lifetime (driver.py:8043-8050), except an intraday
                    // Day order (F2): it has none, and a later session's first bar cancels it (bar loop)
                    let expiry_row = if !st.scheduled && st.day_order && !spec.session_ids.is_empty() { usize::MAX }
                        else if !st.scheduled { t + spec.entry_order_days }
                        else { scheduled_expiry(cx, si, j, t, plan) };
                    let (extra_id, constant_extra) = cx.limit_extras[si];
                    // 8b C ([PY] _limit_extra_price): set at the decision bar, in its units
                    let extra = extra_id.map_or(constant_extra, |id| cx.cols[j][&id].at(c.src)) / r_src;
                    // [PY] kernel _bounded_reserve
                    for &(g, _) in floors {
                        numeric.free_cash[g] -= (if margin_unit != 0.0 { shares * margin_unit } else { st.side * value }) - floor_commission;
                    }
                    if prior_order.is_some() { continue; }
                    // [PY] driver.py after the allocator: with a QtyRound declaration the reduced order's shares are
                    // floored to its step (the pass's book kept the unrounded reservation); none left drops it
                    let shares = if st.reduce_round_after && reduce_cut {
                        // [PY] _strategy_qty_round_step: the step the order's sizing reads (a lot size overrides)
                        let step = cx.qty_step(si, j, c.src, pos)?;
                        let rounded = if step > 0.0 { floor_quantity(shares, step)? } else { shares };
                        if rounded <= 0.0 { continue; }
                        rounded
                    } else { shares };
                    let order = Order { margin_unit, allocation_commission: floor_commission, strategy:si, category, symbol:j, src:c.src, anchor, raw_anchor:level, sizing_basis, price_step:step,
                        kind, shares, reduce_cut, rest_shares, expiry_row,
                        priority: { *priority += 1; *priority }, created_row:t,
                        fill_allowed: guard.map_or(true, |g| g[k]), entry_score: c.entry[3],
                        limit_extra: if extra.is_finite() { extra.max(0.0) } else { 0.0 }, quantity: q, stop_limit, remainder: false,
                        min_order_px: if kind == "market" { f64::NAN } else { anchor },
                        batch: if allocation_only { 2 } else if guard.is_some() { 1 } else { 0 } };
                    // [PY] _defer_split: NextClose takes its turn with the ordinary strategies but fills at the close
                    if spec.realtest && matches!(st.entry_time.as_str(), "this_close" | "next_close") { close_orders.push(order); } else { new_orders.push(order); }
                }
            }
            if !progressed || !spec.turns { break; }
        }
    }
    alloc_lap(1, &mut since);
    if let (Some(mark), Some(rows)) = (refused_mark, &cx.refused) {
        // one reason per cell not held or working before the pass, in strategy then symbol order
        let mut rows = rows.borrow_mut();
        let mut pass: Vec<Refusal> = rows.drain(mark..).filter(|r| pos[r.1 * n_sym + r.2].is_none()
            && !(taken[r.1 * n_sym + r.2] && !new_orders.iter().chain(close_orders.iter()).any(|o| o.strategy == r.1 && o.symbol == r.2)))
            .collect();
        pass.sort_by_key(|r| (r.1, r.2));
        pass.dedup_by_key(|r| (r.1, r.2));
        rows.extend(pass);
        // [PY] _allocate_py then trims each strategy's scheduled cells to MaxPerTurn in index order, best SetupScore
        // first (a stable argsort of -score: ties by symbol, NaN last), reporting each dropped cell
        trimmed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| match (a.2.is_nan(), b.2.is_nan()) {
            (false, false) => b.2.partial_cmp(&a.2).unwrap(),
            (x, y) => x.cmp(&y),
        }).then(a.1.cmp(&b.1)));
        rows.extend(trimmed.iter().map(|&(si, j, _)| (t, si, j, REJ_CAPACITY, "max_per_turn", OWNER_STRATEGY)));
    }
    if cx.agg_on { *cx.agg_view.borrow_mut() = saved_view; }
    if guard.is_some() && !cx.settled_cells.borrow().is_empty() {
        // [PY] driver.py re-entry pass: a cell close_settlements names takes no native entry; its allocated schedule
        // is filtered before the reservation and the queue (the allocation already counted it)
        let named = cx.settled_cells.borrow();
        new_orders.retain(|o| !named[o.strategy * n_sym + o.symbol]);
        close_orders.retain(|o| !named[o.strategy * n_sym + o.symbol]);
    }
    let scored_before = close_orders.len();
    let selected_close = if guard.is_none() && !allocation_only && spec.strategies.iter().any(|s| s.ids.entry_score.is_some()) {
        close_orders.clone() } else { Vec::new() };
    entry_score_order(cx, close_orders, pos)?;
    // A close cell a non-finite EntryScore drops is no order, but it keeps the slot it won through the bar's re-entry
    // pass, as a queued close order does ([PY] kernel W.dc_union: _drop_union skips it, the occupancy counts it)
    if close_orders.len() < scored_before {
        let mut dropped = cx.score_dropped_close.borrow_mut();
        for o in &selected_close {
            if !close_orders.iter().any(|x| x.strategy == o.strategy && x.symbol == o.symbol) {
                dropped.push(o.clone());
            }
        }
    }
    let queued_before = deferred.len();
    deferred.extend(close_orders.drain(..));
    if allocation_only { return Ok(()); }
    if pending.is_empty() && new_orders.is_empty() && sequential_zero.is_empty() {
        if let Some(rest) = rest { opening_levels(cx, t, local, pos, plan, rest)?; }
        alloc_lap(2, &mut since);
        return Ok(());
    }
    // The size a new order rests with is frozen at its order price, in acceptance order ([PY] D15
    // _compute_frozen_pending_shares): under leverage against the pass's opening book less the reservations, the
    // orders frozen before it that do not resolve on this bar and the immediate longs accepted before it (allocated
    // shares x raw fill price, [PY] final review 8); else clipped to the account cash.
    let mut lev_res = reserved[0];
    if guard.is_some() && cx.bp_running {
        // the re-entry pass also holds the ThisClose orders it has just queued ([PY] kernel _fill_creation_time
        // _queued_close_reserved over the deferred batches, the re-entry batch included)
        for o in &deferred[queued_before..] {
            let st = &spec.strategies[o.strategy];
            let value = st.side * o.shares * o.anchor * cx.pv(o.symbol);
            if !st.tracker && value > 0.0 { lev_res += value; }
        }
    }
    for o in new_orders.iter_mut() {
        let (si, j) = (o.strategy, o.symbol);
        let st = &spec.strategies[si];
        let mut rest = o.rest_shares;
        let mut rounding_budget = None;
        if !st.tracker && st.side > 0.0 && (cx.bp_lev.is_some() || cx.cash_clip) {
            let committed = if cx.bp_running { pass_long + lev_res } else { pass_long };
            let budget = cx.buying_power().map_or(cash.max(0.0), |power|
                cx.spot_clip((power - (committed + cx.bp_long_offset.get())).max(0.0), *cash));
            let notional = o.anchor * cx.pv(j);
            rest = drop_dust(rest.min(budget / notional), rest);
            rounding_budget = Some((budget, notional));
        }
        if cx.quantity_constraints[si] { rest = cx.size_quantity(si, j, o.src, rest, rounding_budget, pos)?; }
        // E1c ([PY] _compute_frozen_pending_shares, NC-9): an order that can rest takes QtyFinal at its order price
        // now; one that resolves on this bar takes it at its fill (commit_entry)
        if st.ids.qty_final.is_some() && o.kind != "market" && o.fill_allowed {
            let i = local.at(j, t);
            let resolves = i != usize::MAX && entry_fill(cx, o, t, i, orders.is_some()).is_some_and(|(class, _, _)| guard.is_none() || class == 2);
            if !resolves { rest = qty_final(cx, si, j, o.src, t, rest, o.anchor, *cash, pos)?.max(0.0); }
        }
        if o.reduce_cut {
            // Order-price sizing may shrink a working order further, but cannot undo Reduce.
            rest = rest.min(o.shares);
        }
        o.rest_shares = rest;
        if cx.bp_running && !st.tracker && st.side > 0.0 {
            let i = local.at(j, t);
            match if guard.is_none() && i != usize::MAX { entry_fill(cx, o, t, i, orders.is_some()) } else { None } {
                Some((_, raw, _)) => if o.shares > 0.0 { lev_res += o.shares * raw * cx.pv(j); },
                None => if o.kind != "market" && !st.price_at_open && rest > 0.0 { lev_res += rest * o.anchor * cx.pv(j); },
            }
        }
    }
    let mut selected = if !spec.stats_groups.is_empty() || !spec.realtest { new_orders.clone() } else { Vec::new() };
    let new_before = new_orders.len();
    entry_score_order(cx, new_orders, pos)?;
    // [PY] _allocate_py (SEL-3): a cell with a non-finite EntryScore makes no order and is no fill, so the re-entry
    // pass allocates it again and it takes its slot there
    if !spec.realtest && new_orders.len() < new_before {
        for o in &selected {
            if !new_orders.iter().any(|x| x.strategy == o.strategy && x.symbol == o.symbol) {
                if let Some(n) = cands.iter().enumerate().position(|(n, c)|
                    accepted[n] && c.strategy == o.strategy && c.symbol == o.symbol && c.src == o.src) { accepted[n] = false; }
            }
        }
    }
    // Fill class, resting before scheduled, creation priority. EntrySkip sees the live fill-time book.
    let all: Vec<(bool,Order)> = pending.iter().cloned().map(|o|(true,o))
        .chain(new_orders.drain(..).map(|o|(false,o))).collect();
    // a working order's levels for this bar's fill check (a PriceRound formula rounds them again)
    let checks = all.iter().map(|(is_pending, o)| if *is_pending { resting_check(cx, o, t, local.at(o.symbol, t), pos) }
        else { Ok(None) }).collect::<Result<Vec<_>, String>>()?;
    let mut attempts = Vec::new();
    let mut dropped = vec![false;all.len()];
    for (slot,(is_pending,o)) in all.iter().enumerate() {
        // The re-entry pass guards new orders only. Working orders pass the guard but the close-only fill filter
        // below lets none of them fill in this pass: they keep resting ([PY] the pass fills creation-time entries
        // only; a touched working order sized to zero fills on a later bar once cash is freed).
        let i = local.at(o.symbol, t);
        // [PY] _scheduled_owner_period < 0: a working order waits through a break between two windows of its Session
        if *is_pending && cx.session(o.strategy, o.symbol).is_some_and(|plan| plan.owner[t] < 0) { continue; }
        if o.remainder {
            // E8 ([PY] the close phase takes a ThisClose strategy's remainders; SPILL-14: one leaving the universe,
            // a bar without a close, is cancelled)
            if matches!(spec.strategies[o.strategy].entry_time.as_str(), "this_close" | "next_close") { continue; }
            if i == usize::MAX || !cx.symbols[o.symbol].execution().c(i).is_finite() { dropped[slot] = true; continue; }
        }
        let blocked = guard.is_some_and(|g| !*is_pending && !g[o.strategy * n_sym + o.symbol]);
        if i == usize::MAX || blocked {
            // [PY] a new order the re-entry guard blocks (reentry_guard_blocked), else one with no bar here
            // (out_of_universe_at_fill), reports in fill order: with a close fill among the fills, an unresolved
            // price order after them; an unresolved market order is dropped silently.
            if cx.refused.is_some() && !*is_pending {
                let reason = if blocked { "reentry_guard_blocked" } else { "out_of_universe_at_fill" };
                match if i == usize::MAX { None } else { entry_fill(cx, o, t, i, orders.is_some()).filter(|(class, _, _)| *class == 2) } {
                    Some((class, _, _)) => attempts.push((class, 1, o.priority, slot, (f64::NAN, None), Some((reason, o.strategy, o.symbol)))),
                    None if o.kind != "market" => attempts.push((3, 1, o.priority, slot, (f64::NAN, None), Some((reason, o.strategy, o.symbol)))),
                    None => {}
                }
            }
            continue;
        }
        // EntrySkipEachBar: a resting entry re-checks EntrySkip on the previous base bar's close
        // before it may fill on this bar (driver.py pending loop); when it holds, the order is cancelled.
        // Python checks only symbols in the universe at t (a finite close there), once per bar: in the main pass,
        // never in the re-entry pass (reentry_guard is None there only); the release pass returns before this loop.
        if *is_pending && guard.is_none() && spec.strategies[o.strategy].entry_skip_each_bar && t > 0
            && cx.symbols[o.symbol].execution().c(i).is_finite() {
            let skipped = match cx.bar_before(o.strategy, o.symbol, i) { Some(prev) => entry_skipped_at(cx, o, pos, prev)?, None => true };
            if skipped { dropped[slot] = true; continue; }
        }
        // Re-entry follows the intrabar exits that freed capacity. Earlier open/H/L
        // executions cannot use it; unresolved new price orders may still rest.
        let fill = entry_fill(cx, checks[slot].as_ref().unwrap_or(o), t, i, orders.is_some())
            .filter(|(class, _, _)| guard.is_none() || *class == 2);
        match fill {
            Some((class,raw,physical_cap)) => attempts.push((class,if *is_pending {0} else {1},o.priority,slot,(raw,physical_cap),None)),
            None if !*is_pending => attempts.push((3,1,o.priority,slot,(f64::NAN,None),None)),
            None => {}
        }
    }
    // the sequential selector's cells sized to zero report among the fills
    attempts.extend(sequential_zero.drain(..).map(|(class, priority, si, j, reason)|
        (class, 1, priority, usize::MAX, (f64::NAN, None), Some((reason, si, j)))));
    attempts.sort_by_key(|a|(a.0, if spec.fills_by_creation { 0 } else { a.1 }, a.2));
    if let Some(rest) = rest.as_deref_mut() {
        // [PY] ib_copy_wanted: an entry of a strategy whose attached exit reads the account fills after the open phase
        rest.want_account = attempts.iter().any(|a| a.0 != 0 && a.0 != 3 && a.5.is_none()
            && spec.strategies[all[a.3].1.strategy].attached_levels_read_account);
    }
    let mut filled = vec![false;all.len()];
    for (class,_,_,slot,(raw,physical_cap),note) in attempts {
        if let Some((reason, si, j)) = note { cx.fill_refuse(t, si, j, reason); continue; }
        let (is_pending,o) = &all[slot];
        let (si,j) = (o.strategy,o.symbol);
        let i = local.at(j, t);
        // Wave S: the open phase ends before the first intrabar or close fill
        if class != 0 { if let Some(rest) = rest.as_deref_mut() { opening_levels(cx, t, local, pos, plan, rest)?; } }
        // A dropped new order does not consume its candidate: the re-entry pass allocates it again ([PY] neither an
        // entry_skip_at_fill nor a qty_zero_after_sizing order is consumed).
        let release = |accepted: &mut [bool]| if let Some(n) = cands.iter().enumerate()
            .position(|(n, c)| accepted[n] && c.strategy == si && c.symbol == j && c.src == o.src) { accepted[n] = false; };
        if !is_pending && entry_skipped(cx,o,pos)? {
            cx.fill_refuse(t, si, j, "entry_skip_at_fill");
            dropped[slot]=true; release(accepted); continue;
        }
        if class == 3 {
            // A day order or a NextOpen price order that could not fill leaves
            // no working reservation for the ThisClose release pass.
            if o.kind != "market" && (spec.strategies[si].price_at_open || spec.entry_order_days == 0) {
                let mut reason = "unresolved_order_no_working_order";
                if let Some(export) = orders {
                    if let Some(event) = orders_entry(cx, o, o.rest_shares, cx.orders_has_bar(local, t, j)) {
                        push_entry(cx, &mut export.borrow_mut().events, event, t, local, pos)?;
                    } else if o.rest_shares <= 0.0 {
                        reason = "qty_zero_after_sizing";
                    }
                }
                cx.order_dropped.set(true);
                cx.fill_refuse(t, si, j, reason);
            }
            else if o.kind != "market" && o.rest_shares <= 0.0 { cx.fill_refuse(t, si, j, "qty_zero_after_sizing"); }
            continue;
        }
        let cost_bar = if class == 2 || spec.strategies[si].same_bar_open { Some(i) } else { cx.bar_before(si, j, i) };
        let k = si * n_sym + j;
        let new_cell = pos[k].is_none();
        // 8b B: the totals before this fill, for an attached exit that reads the opening account with its own fill
        let pre = (class != 0 && new_cell && spec.strategies[si].attached_levels_read_account
                   && rest.as_ref().is_some_and(|r| r.account.is_some())).then(|| AccountTotals::take(cx));
        let resolved;
        let filling = if let Some(stop) = o.stop_limit {
            // [PY] _resolve_stop_limit: a broker fill the bar cannot place executed as the limit (W2-4 R3); else the
            // resting check order (this bar's PriceRound step) resolves the leg
            let check = checks[slot].as_ref().unwrap_or(o);
            let kind = if physical_cap.is_some() { "limit" }
                else { stop_limit_fill(cx, check, i, check.stop_limit.unwrap_or(stop)).ok_or("unresolved stop-limit fill")?.2 };
            resolved = Order { kind, anchor: if kind == "stop" { stop } else { o.anchor }, ..o.clone() };
            &resolved
        } else { o };
        filled[slot] = commit_entry(cx,filling,t,i,raw,cost_bar,class as u8,physical_cap,pos,cash,cum_comm,budgets,eq_base,trade_bases[si])?;
        // MinOrder: specs: a working order refused below the exchange minimum is cancelled at once (its slot and
        // reservation are free, and the ThisClose release pass runs for it: [PY] the pending fill)
        if *is_pending && cx.min_order_refused.take() {
            dropped[slot] = true;
            cx.order_dropped.set(true);
            cx.min_order_cancelled.borrow_mut().push(o.clone());
        }
        // MaxFillExp: a new order the cap refused is gone, so the slot it won is free for the bar's ThisClose entries
        // (the release pass runs for it, as for an order that neither fills nor rests); a working order keeps resting
        if cx.fill_cap_refused.take() && !*is_pending { cx.order_dropped.set(true); }
        if spec.volume_spill && !is_pending {
            if let Some(rest) = cx.spill_out.borrow_mut().get_mut(&k) { *priority += 1; rest.priority = *priority; }
        }
        // an exit attached to an entry that fills mid-bar is set right after that fill
        if let Some(rest) = rest.as_deref_mut() {
            if class != 0 && new_cell && pos[k].is_some() {
                match &pre {
                    Some(pre) => attached_levels(cx, t, local, pos, plan, rest, k, pre)?,
                    None => set_levels(cx, t, local, pos, plan, rest, Some(k))?,
                }
            }
        }
        // A resolved scheduled fill rejected at commit is gone; only unresolved
        // price orders become working orders. Existing working orders keep resting.
        if !filled[slot] && !is_pending {
            dropped[slot] = true;
            release(accepted);
        }
    }
    if let Some(rest) = rest { opening_levels(cx, t, local, pos, plan, rest)?; }
    let mut next=Vec::new();
    for (slot,(is_pending,o)) in all.into_iter().enumerate() {
        if filled[slot] || dropped[slot] { continue; }
        let st = &spec.strategies[o.strategy];
        // Only price orders become working orders on the legacy path (driver.py:8442-8446); the re-entry
        // pass keeps only new price orders. A price order on a native clock (an intraday one such as 4h too, P8-G)
        // rests to its expiry row from [PY]'s plan (build_scheduled_order_expiry_rows).
        let rests = if spec.entry_order_days == 0 { false }
            else if st.scheduled { st.daily || st.day_order || (st.clock_id.is_some() && o.kind != "market") }
            else { o.expiry_row > t + 1 && o.kind != "market" && !st.price_at_open };
        if is_pending { next.push(o); }
        // E8 ([PY] step 5): a NextOpen price order the open did not fill leaves no working order; its refusal is reported
        // above, and it holds no slot, money or beta after the open
        else if st.price_at_open && o.kind != "market" {}
        else if rests && o.fill_allowed && (guard.is_none() || o.kind != "market") && o.rest_shares > 0.0 {
            next.push(Order { shares: o.rest_shares, ..o });
        }
        // [PY] D4: a price order whose resting size is zero is dropped at creation (qty_zero_after_sizing), not
        // kept to the bar's end.
        else if guard.is_none() || (o.fill_allowed && o.kind != "market") {
            // [PY] _fill_creation_time under the sequential selector: a market plan without a fill and a price order
            // frozen at zero leave no order, so the cell is a candidate of the re-entry pass and takes a slot there
            if !spec.realtest && (o.kind == "market" || o.rest_shares <= 0.0) {
                if let Some(n) = cands.iter().enumerate().position(|(n, c)|
                    accepted[n] && c.strategy == o.strategy && c.symbol == o.symbol && c.src == o.src) { accepted[n] = false; }
                if o.kind != "market" { cx.order_dropped.set(true); }
            }
            else if o.kind == "market" || o.rest_shares > 0.0 { transient.push(o); } else { cx.order_dropped.set(true); }
        }
    }
    *pending=next;
    // Python finalizes the selected mask in strategy/symbol order, before
    // intrabar exits. Existing working orders are already in the numeric book.
    selected.sort_by_key(|order| (order.strategy, order.symbol));
    for order in selected {
        let k = order.strategy * n_sym + order.symbol;
        let filled = pos[k].is_some();
        let shares = pos[k].as_ref().map(|p| p.shares).or_else(|| pending.iter().chain(transient.iter())
            .find(|o| o.strategy == order.strategy && o.symbol == order.symbol).map(|o| o.shares));
        let zero = !filled && cx.qty_final_zero.borrow().contains(&k);
        numeric.finalize(cx, &order, shares, filled, open_marks[order.symbol], zero);
    }
    alloc_lap(2, &mut since);
    Ok(())
}

/// Whether [PY] keeps the MaxSetups slot of a candidate refused with this cap (the count refusals after the slot
/// is taken); a category, price, size or margin refusal frees it.
fn slot_kept(cap: &str) -> bool { matches!(cap, "max_same_symbol" | "max_positions") }

/// Whether the group limits the dollars in one Category (MaxCatExp, MaxCatInv).
fn caps_category_dollars(group: &crate::strat::StatsGroupSpec) -> bool {
    group.max_category_exposure.is_some() || group.max_category_invested.is_some()
}

/// Whether an entry's Category matters to a cap (MaxSameCat of a strategy or a group, MaxCatExp, MaxCatInv).
fn uses_categories(spec: &PortfolioSpec) -> bool {
    spec.strategies.iter().any(|s| s.max_same_category.is_some())
        || spec.stats_groups.iter().any(|g| g.max_same_category.is_some() || caps_category_dollars(g))
}

/// MaxSameCat of the strategy, then of each of its groups over its members: the owner that refuses one more entry of
/// `category` (0 is no category). `categories`: per strategy its positions, orders and this pass's entries.
fn category_cap(spec: &PortfolioSpec, si: usize, groups: &[usize], categories: &[HashMap<i64, i64>], category: i64) -> Option<i64> {
    let full = |members: &[usize], cap: Option<i64>| category != 0 && cap.is_some_and(|cap| members.iter()
        .map(|&m| categories.get(m).and_then(|by| by.get(&category)).copied().unwrap_or(0)).sum::<i64>() >= cap);
    if full(&[si], spec.strategies[si].max_same_category) { return Some(OWNER_STRATEGY); }
    groups.iter().find(|&&g| full(&spec.stats_groups[g].members, spec.stats_groups[g].max_same_category)).map(|&g| g as i64)
}

/// [PY] kernel _allocate's refusal for a candidate the core drops without counting it (a report-only candidate on a
/// missing bar, a price order at a non-positive level): the slot checks from MaxSetups on, else invalid_price (no
/// open there) or zero_sizing.
#[allow(clippy::too_many_arguments)]
fn slot_label(cx: &Ctx, si: usize, j: usize, c: &Cand, pos: &[Option<Pos>], setups_full: bool, symbol_taken: bool,
              occupied: i64, groups: &[usize], group_sym: &[Vec<i64>], categories: &[HashMap<i64, i64>],
              open_ok: bool) -> Result<(i64, &'static str, i64), String> {
    let spec = cx.spec;
    let st = &spec.strategies[si];
    if setups_full { return Ok((REJ_CAPACITY, "max_setups", OWNER_STRATEGY)); }
    if !st.tracker && !spec.allow_multi_strategy_same_symbol && symbol_taken {
        return Ok((REJ_MAX_SAME_SYMBOL, "max_same_symbol", OWNER_ACCOUNT));
    }
    if occupied >= st.max_positions { return Ok((REJ_CAPACITY, "max_positions", OWNER_STRATEGY)); }
    if let Some(&g) = groups.iter().find(|&&g| { let cap = spec.stats_groups[g].max_same_symbol; cap > 0 && group_sym[g][j] >= cap }) {
        return Ok((REJ_MAX_SAME_SYMBOL, "max_same_symbol", g as i64));
    }
    if let (Some(id), false) = (cx.category_field[si], categories.is_empty()) {
        let v = cx.eval(si, j, id, Some(c.src), &PosCtx::default(), pos)?;
        let v = if v.is_finite() { v.round_ties_even() as i64 } else { 0 };
        if let Some(owner) = category_cap(spec, si, groups, categories, v) {
            return Ok((REJ_MAX_SAME_CATEGORY, "max_same_category", owner));
        }
    }
    Ok((REJ_SETUP_SKIP, if open_ok { "zero_sizing" } else { "invalid_price" }, OWNER_STRATEGY))
}

/// The fill class (0 open, 1 intrabar touch, 2 close) and raw price of an entry order on local bar `i`, if it fills.
/// E8 ([PY] _resolve_stop_limit_order): the stop triggers the order, then it fills only within the limit. Triggered at
/// the open: the open when within the limit, else the limit if the bar reaches it later. Triggered inside the bar: the
/// stop when it is within the limit. An explicit NextOpen order needs the open to pass both legs.
fn stop_limit_fill(cx: &Ctx, o: &Order, i: usize, stop: f64) -> Option<(usize, f64, &'static str)> {
    let b = cx.symbols[o.symbol].execution();
    let st = &cx.spec.strategies[o.strategy];
    let side = st.side;
    let (op, h, l) = (b.o(i), b.h(i), b.l(i));
    let stop_ok = |market| reaches("stop", side, market, stop);
    let limit_ok = |market| reaches("limit", side, market, o.anchor);
    if st.price_at_open { return (stop_ok(op) && limit_ok(op)).then_some((0, op, "stop")); }
    // Row 35 (R5.4): a close-time stop-limit needs the close through both legs
    if matches!(st.entry_time.as_str(), "this_close" | "next_close") {
        let c = b.c(i);
        return (stop_ok(c) && limit_ok(c)).then_some((2, c, "stop"));
    }
    if !op.is_finite() { return None; }
    if stop_ok(op) {
        if limit_ok(op) { return Some((0, op, "stop")); }
        let market = if side > 0.0 { l } else { h };
        return reaches("limit", side, market, o.anchor - side * o.limit_extra).then_some((1, o.anchor, "limit"));
    }
    let market = if side > 0.0 { h } else { l };
    let within = if side > 0.0 { stop <= o.anchor } else { stop >= o.anchor };
    (within && market.is_finite() && stop_ok(market)).then_some((1, stop, "stop"))
}

/// A working order's levels on a later bar `t` (local bar `i`) under a PriceRound formula: [PY] driver.py
/// _resolve_stop_limit rounds the stored level again with this bar's step (_rt_price_round_step reads the current row),
/// so a step that changed while the order rests moves its trigger and touch price. The stored level itself stays the
/// order's (reservations, slip routes, the fill's order price). None where the step cannot change (a number, the
/// default tick) and on the creation bar.
fn resting_check(cx: &Ctx, o: &Order, t: usize, i: usize, pos: &[Option<Pos>]) -> Result<Option<Order>, String> {
    let st = &cx.spec.strategies[o.strategy];
    let Some(id) = st.ids.price_round else { return Ok(None) };
    if o.kind == "market" || o.created_row >= t || i == usize::MAX || st.default_tick
        || matches!(cx.program.nodes[id].op, Op::Const(_)) { return Ok(None); }
    let (si, j) = (o.strategy, o.symbol);
    let step = cx.step(si, j, Some(i), o.anchor, pos)?;
    let stop_limit = match o.stop_limit {
        Some(stop) => Some(price_round(stop, cx.step(si, j, Some(i), stop, pos)?)?),
        None => None,
    };
    Ok(Some(Order { anchor: price_round(o.anchor, step)?, stop_limit, ..o.clone() }))
}

fn entry_fill(cx: &Ctx, o: &Order, t: usize, i: usize, orders_bar: bool) -> Option<(usize, f64, Option<f64>)> {
    // The last row has a dummy OHLC for market simulation. It cannot touch a
    // resting price, including when probing the order's frozen size.
    if orders_bar && o.kind != "market" { return None; }
    let b = cx.symbols[o.symbol].execution();
    let side = cx.spec.strategies[o.strategy].side;
    let (op,l,h) = (b.o(i),b.l(i),b.h(i));
    let qualifies = |market| reaches(o.kind, side, market, o.anchor);
    let close_time = matches!(cx.spec.strategies[o.strategy].entry_time.as_str(), "this_close" | "next_close");
    let priced = matches!(o.kind, "stop" | "limit");
    let fill = match o.kind {
        // E8 ([PY] _resolve_stop_limit_order): a stop-limit resolves both legs itself (NextOpen, close-time, intrabar);
        // a miss still falls to the broker's fill feedback below (W2-4 R3)
        _ if o.stop_limit.is_some() => o.stop_limit.and_then(|stop| stop_limit_fill(cx, o, i, stop))
            .map(|(class, raw, _)| (class, raw)),
        // E8 ([PY] kernel _resolve, ET_NEXT_OPEN): only the open can fill it
        _ if priced && cx.spec.strategies[o.strategy].price_at_open => qualifies(op).then_some((0, op)),
        // Row 35 ([PY] resolve_stop_limit_entry, ThisClose/NextClose): only the close can fill a close-time price order
        _ if priced && close_time => { let c = b.c(i); qualifies(c).then_some((2, c)) },
        "stop" if side > 0.0 => if qualifies(h) {
            Some(if qualifies(op) {(0,op)} else {(1,o.anchor)}) } else { None },
        "stop" => if qualifies(l) {
            Some(if qualifies(op) {(0,op)} else {(1,o.anchor)}) } else { None },
        "limit" => if qualifies(op) { Some((0,op)) } else {
            let market = if side > 0.0 { l } else { h };
            reaches("limit", side, market, o.anchor - side * o.limit_extra).then_some((1, o.anchor))
        },
        // 543 row 10: price_on_market='close' fills a market entry without an EntryTime at the close
        _ if close_time || cx.spec.strategies[o.strategy].market_close => b.c(i).is_finite().then_some((2,b.c(i))),
        _ => op.is_finite().then_some((0,op)),
    };
    if let Some((class, raw)) = fill { return Some((class, raw, None)); }
    if !priced || !b.c(i).is_finite() { return None; }
    let feedback = cx.spec.orders_step_inputs.as_ref()?.fill_corrections.get(&t)?;
    // [PY] _resolve_stop_limit: a stop-limit order keeps its own feedback key (W2-4 R3)
    let key = if o.stop_limit.is_some() { "stop_limit" } else { o.kind };
    let index = feedback.physical_entries.binary_search_by(|&(owner, symbol, ref kind, _, _)| {
        (owner, symbol, kind.as_str()).cmp(&(o.strategy, o.symbol, key))
    }).ok()?;
    let (_, _, _, shares, price) = &feedback.physical_entries[index];
    // The broker proves a fill on the bar but not its order within the bar (a stop-limit's at its limit, o.anchor).
    Some((1, price.unwrap_or(o.anchor), Some(*shares)))
}

fn orders_entry(cx: &Ctx, o: &Order, shares: f64, has_bar: bool) -> Option<OrdersEvent> {
    let st = &cx.spec.strategies[o.strategy];
    if st.tracker || o.kind == "market" || !(shares.is_finite() && shares > 0.0) { return None; }
    let stop = o.stop_limit.or_else(|| (o.kind == "stop").then_some(o.anchor));
    let limit = (o.kind == "limit").then_some(o.anchor);
    Some(OrdersEvent {
        owner: o.strategy, symbol: o.symbol, action: if has_bar { "entry" } else { "no_bar" },
        side: st.side, shares, price: None, boundary: if st.price_at_open { "open" } else { "intraday" },
        synthetic: st.same_bar_open && !st.scheduled, stop, limit, attached: false,
        lifetime: (!st.price_at_open).then(|| (o.created_row,
            (o.expiry_row != usize::MAX).then(|| o.expiry_row.saturating_sub(cx.row.get() + 1)))),
    })
}

/// Push an unfilled entry's event and, with `orders_entry_children`, the stop and target that go with it ([PY]
/// driver.py _orders_bar_entry_children): each level as if the entry filled at its order price, read on the last
/// completed bar, for the entry's whole quantity. spec.py refused levels that read other position values.
fn push_entry(cx: &Ctx, events: &mut Vec<OrdersEvent>, entry: OrdersEvent, t: usize, local: &Local, pos: &mut Book)
    -> Result<(), String> {
    let (si, j, side, shares, synthetic) = (entry.owner, entry.symbol, entry.side, entry.shares, entry.synthetic);
    let anchor = entry.limit.or(entry.stop);
    let priced = cx.spec.orders_entry_children && entry.action == "entry";
    events.push(entry);
    let (true, Some(fill_price)) = (priced, anchor) else { return Ok(()) };
    let i = local.at(j, t);
    let prev = cx.bar_before(si, j, i);
    let ctx = PosCtx { fill_price, is_exit: 1.0, side, ..PosCtx::default() };
    for (family, id) in resting_exit_ids(&cx.spec.strategies[si]).into_iter().enumerate() {
        let level = cx.resting_level(si * cx.n_sym + j, family, id, prev, i, t, &ctx, pos)?;
        if level.is_none() { continue; }
        let (stop, limit) = if family == 0 { (level, None) } else { (None, level) };
        events.push(OrdersEvent { owner: si, symbol: j, action: "exit", side, shares, price: None,
            boundary: "intraday", synthetic, stop, limit, attached: true, lifetime: None });
    }
    Ok(())
}

/// Row 7 ([PY] driver.py _group_entry_limit_reason, a book rule): a StatsGroup MaxEntries rule reading the book, on
/// the live book at the period's first fill attempt (this period's exits and earlier fills in), for the group's first
/// member; S.Positions is the members' position count. The rule reads no market data (strategy_numbers
/// max_entries_reads_book), so the entering order's symbol and row serve as the context.
#[allow(clippy::too_many_arguments)]
fn max_entries_allowance(cx: &Ctx, g: usize, owner: usize, j: usize, bar: usize, count: usize, pos: &Book)
    -> Result<i64, String> {
    let id = field(&cx.spec.strategies[owner], "group_max_entries").ok_or("MaxEntries formula node")?;
    let positions = pos.active.iter().map(|&k| position_item(cx, k, pos[k].as_ref().unwrap())).collect();
    let saved = cx.agg_view.replace(Some(Rc::new(AggView { positions, ..AggView::default() })));
    cx.group_poscount.set(Some(count as f64));
    let value = cx.eval(owner, j, id, Some(bar), &PosCtx::default(), pos);
    cx.group_poscount.set(None);
    *cx.agg_view.borrow_mut() = saved;
    let value = value?;
    if !value.is_finite() || value < 0.0 || value != value.floor() || value >= 9.223_372_036_854_776e18 {
        return Err(format!("StatsGroup '{}' MaxEntries must be a finite nonnegative integer",
                           cx.spec.stats_groups[g].name));
    }
    Ok(value as i64)
}

fn entry_skipped(cx:&Ctx,o:&Order,pos:&Book)->Result<bool,String> {
    // Python's _entry_decision_formula_bar keeps the setup/source data
    // row while the commitment check observes the live position book.
    entry_skipped_at(cx, o, pos, o.src)
}

fn entry_skipped_at(cx:&Ctx,o:&Order,pos:&Book,bar:usize)->Result<bool,String> {
    entry_skip_holds(cx, o.strategy, o.symbol, o.anchor, pos, bar)
}

fn entry_skip_holds(cx:&Ctx,si:usize,j:usize,anchor:f64,pos:&Book,bar:usize)->Result<bool,String> {
    let st=&cx.spec.strategies[si];
    if let Some(id)=st.ids.entry_skip {
        let mut ctx=PosCtx {fill_price:anchor, side:st.side,..PosCtx::default()};
        cx.open_exposure(&mut ctx);
        // [PY] _entry_skip_blocks: PositionSum reads the live book at the check (this bar's earlier fills included),
        // in strategy then symbol order; spec.py refuses OrderSum here.
        let saved = (cx.agg_on && cx.reads_aggregate[id]).then(|| {
            let positions = pos.active.iter().map(|&k| position_item(cx, k, pos[k].as_ref().unwrap())).collect();
            cx.agg_view.replace(Some(Rc::new(AggView { positions, ..AggView::default() })))
        });
        let v=cx.eval(si,j,id,Some(bar),&ctx,pos);
        if let Some(saved) = saved { *cx.agg_view.borrow_mut() = saved; }
        let v=v?;
        return Ok(!v.is_finite() || v!=0.0);
    }
    Ok(false)
}

/// E1c ([PY] driver._apply_qty_final_with_context, kernel _qty_final_eq): QtyFinal replaces a positive size with its
/// value, read at the order's decision row `src` with Shares = that size; in QtyType units at `clamp_px`, floored to
/// the QtyRound step of that row; a long is then clamped to the account cash at `clamp_px` (none for a tracker or
/// with allow_negative_free_cash; spec.py refuses leverage and capital sizing) and floored again. A non-finite value
/// warns and sizes zero, as does a value at or below zero.
#[allow(clippy::too_many_arguments)]
fn qty_final(cx: &Ctx, si: usize, j: usize, src: usize, t: usize, shares: f64, clamp_px: f64, cash: f64,
             pos: &[Option<Pos>]) -> Result<f64, String> {
    let st = &cx.spec.strategies[si];
    let Some(id) = st.ids.qty_final else { return Ok(shares) };
    if shares <= 0.0 { return Ok(shares); }
    let ctx = PosCtx { shares: shares.abs(), side: st.side, ..PosCtx::default() };
    // Row 24: a RealTest close entry's QtyFinal reads the cash before the bar's entry fills ([PY] the close batch's
    // qty_final_cash_override_)
    let preclose = (matches!(st.entry_time.as_str(), "this_close" | "next_close") && cx.spec.realtest)
        .then(|| cx.preclose_cash.borrow().get(si).copied()).flatten();
    let value = match preclose {
        Some(base) => {
            let (saved, on) = (cx.close_cash.replace(base), cx.on_close_cash.replace(true));
            let value = cx.eval(si, j, id, Some(src), &ctx, pos);
            cx.close_cash.set(saved);
            cx.on_close_cash.set(on);
            value?
        }
        None => cx.eval(si, j, id, Some(src), &ctx, pos)?,
    };
    if !value.is_finite() {
        cx.warnings.borrow_mut().push((si, j, t, value, 14));
        return Ok(0.0);
    }
    if value <= 0.0 { return Ok(0.0); }
    let notional = clamp_px * cx.pv(j);
    let mut sized = match st.qty_type.as_str() {
        "shares" => value,
        _ if !(clamp_px.is_finite() && clamp_px > 0.0) => 0.0,
        "percent" => (cx.allocation.borrow()[si] * value).max(0.0) / notional,
        "money" | "value" => value / notional,
        "fraction" => (cx.sizing_cash(si, cash) * value).max(0.0) / notional,
        other => return Err(format!("QtyType {other} is not supported yet")),
    };
    let step = cx.qty_step(si, j, src, pos)?;
    if step > 0.0 { sized = floor_quantity(sized, step)?; }
    if st.side > 0.0 && clamp_px.is_finite() && clamp_px > 0.0 {
        // [PY] shared cash: the clamp never exceeds the live cash, min(cash base, live cash)
        let budget = if st.tracker || cx.spec.allow_negative_free_cash { f64::INFINITY }
            else if cx.spec.shared_cash { preclose.map_or(cash, |base| base.min(cash)) } else { cash };
        sized = drop_dust(sized.min(budget / notional), sized);
        if step > 0.0 { sized = floor_quantity(sized, step)?; }
    }
    Ok(sized)
}

/// E1c QtyPrice: FillPrice ([PY] _fill_one_entry, kernel _size_entry(ex, ex) / _size_tail): the order sized again at
/// its fill price `px` from its Quantity (the creation bar's value; a resting order's at the fill bar's formula row),
/// a long clipped to the account cash, rounded at that row. None: a non-finite Quantity (qty_nonfinite).
/// Row 24 (C5): a runtime Quantity (Cash, Equity; spec.py refuses other reads) is evaluated again at every fill, a
/// creation fill's at its setup row, with the live Cash ([PY] _compute_entry_shares at the fill).
fn fill_price_shares(cx: &Ctx, o: &Order, t: usize, i: usize, px: f64, cash: f64, pos: &[Option<Pos>])
    -> Result<Option<f64>, String> {
    let (si, j) = (o.strategy, o.symbol);
    let st = &cx.spec.strategies[si];
    let creation = o.created_row == t;
    let runtime = st.ids.quantity_expr.is_some_and(|id| cx.program.nodes[id].portfolio || cx.program.nodes[id].position);
    let row = if creation { o.src } else if st.same_bar_open { i } else { i.saturating_sub(1) };
    let quantity = if creation && !runtime { o.quantity } else {
        match st.ids.quantity_expr {
            Some(id) => cx.eval(si, j, id, Some(row), &PosCtx { side: st.side, ..PosCtx::default() }, pos)?,
            None => st.quantity,
        }
    };
    if !quantity.is_finite() { return Ok(None); }
    let notional = px * cx.pv(j);
    let sizing = if st.qty_price_fill { notional } else { o.order_px() * cx.pv(j) };
    let mut shares = match st.qty_type.as_str() {
        "shares" => quantity.max(0.0),
        _ if !(px.is_finite() && px > 0.0) => 0.0,
        "percent" => (cx.allocation.borrow()[si] * quantity).max(0.0) / notional,
        "money" | "value" => quantity.max(0.0) / notional,
        "fraction" => (cx.sizing_cash(si, cash) * quantity).max(0.0) / sizing,
        other => return Err(format!("QtyType {other} is not supported yet")),
    };
    let mut rounding_budget = None;
    if !st.tracker && st.side > 0.0 && cx.cash_clip && px.is_finite() && px > 0.0 {
        let budget = cash.max(0.0);
        shares = drop_dust(shares.min(budget / notional), shares);
        rounding_budget = Some((budget, notional));
    }
    if cx.quantity_constraints[si] { shares = cx.size_quantity(si, j, row, shares, rounding_budget, pos)?; }
    Ok(Some(shares))
}

/// E8: working remainders of the slots an exit closed since the last call leave the book.
/// A scheduled strategy's order placed on row `t` is cancelled at the start of the returned row ([PY]
/// _scheduled_expiry_row: its owner period's end; a Day order its session's end).
fn scheduled_expiry(cx: &Ctx, si: usize, j: usize, t: usize, plan: &crate::clock::DayPlan) -> usize {
    let st = &cx.spec.strategies[si];
    // [PY] a scheduled Day order: its strategy's session end, on a native clock too
    if st.day_order && !st.day_expiry.is_empty() { st.day_expiry[t].max(t as i64 + 1) as usize }
    else if let Some(p) = cx.session(si, j) { (p.expiry[t] as i64).max(t as i64 + 1) as usize }
    else if st.day_order { plan.last_row[plan.day_of_row[t]] + 1 }
    else if st.daily { plan.expiry_row(plan.day_of_row[t].saturating_sub(1)) } else { t + 1 }
}

/// `expiry_row` of a spill remainder that filled a slice this bar: a scheduled strategy's remainder is bound again to
/// the fill row's owner period in `spill_carry`.
const SPILL_REBIND: usize = usize::MAX - 1;

fn spill_cancels(cx: &Ctx, pending: &mut Vec<Order>) {
    let mut cancelled = cx.spill_cancelled.borrow_mut();
    if cancelled.is_empty() { return; }
    let n_sym = cx.n_sym;
    pending.retain(|o| !(o.remainder && cancelled.contains(&(o.strategy * n_sym + o.symbol))));
    cancelled.clear();
}

/// E8 ([PY] _carry_spill_remainders): this bar's new remainders become or stay working orders; under the cancel policy
/// one whose order has filled a slice is dropped. An unscheduled remainder never expires (exempt from the legacy
/// order age); a scheduled one keeps its owner-period expiry, bound again to this bar's period when it filled a
/// slice ([PY] _bind_scheduled_spill_expiry).
fn spill_carry(cx: &Ctx, pos: &[Option<Pos>], pending: &mut Vec<Order>, transient: &mut Vec<Order>, t: usize,
               plan: &crate::clock::DayPlan) {
    spill_cancels(cx, pending);
    let n_sym = cx.n_sym;
    let mut out: Vec<(usize, Order)> = cx.spill_out.borrow_mut().drain().collect();
    out.sort_by_key(|(k, _)| *k);
    for (k, mut order) in out {
        if order.expiry_row == SPILL_REBIND { order.expiry_row = scheduled_expiry(cx, k / n_sym, k % n_sym, t, plan); }
        let slot = |o: &Order| o.strategy * n_sym + o.symbol == k;
        // [PY] a re-entry pass that admitted the cell again wrote its working order over the slot: the remainder keeps
        // that order's priority and, being a remainder, does not die with the bar
        if let Some(again) = transient.iter().find(|o| slot(o)) { order.priority = again.priority; }
        transient.retain(|o| !slot(o));
        if cx.spec.spill_cancel && pos[k].is_some() {
            pending.retain(|o| !slot(o));
        } else if let Some(working) = pending.iter_mut().find(|o| slot(o)) {
            working.shares = order.shares;
            working.rest_shares = order.shares;
            working.remainder = true;
            working.expiry_row = order.expiry_row;
        } else {
            pending.push(order);
        }
    }
}

/// [PY] _check_and_commit_fill: a fill's signed value (side x shares x price) goes to the long book when positive and
/// to the short book when negative, whatever the strategy's side: a long filled at a price below zero adds no buying
/// power, a short filled there is long exposure.
fn add_signed_exposure(cx: &Ctx, value: f64) {
    let mut values = cx.event_exposure.get();
    if value > 0.0 { values[0] += value; } else if value < 0.0 { values[1] -= value; }
    cx.event_exposure.set(values);
}

/// While a commission formula runs, its Equity reads the fee cash (`Ctx::fee_equity`).
struct FeeScope<'a>(&'a Ctx<'a>, bool);
impl<'a> FeeScope<'a> {
    fn enter(cx: &'a Ctx<'a>) -> Self { let was = cx.fee_running.replace(true); FeeScope(cx, was) }
}
impl Drop for FeeScope<'_> {
    fn drop(&mut self) { self.0.fee_running.set(self.1); }
}

/// Runs `f` with the commission formulas' Equity set to `cash` ([PY] kernel _fill_commission: A_CASH plus the fill's
/// principal delta).
fn with_fee_cash<T>(cx: &Ctx, cash: f64, f: impl FnOnce() -> T) -> T {
    let saved = cx.fee_equity.replace(Some(cash));
    let out = f();
    cx.fee_equity.set(saved);
    out
}

/// StatsGroup MaxFillExp: the gross value of group `g`'s members' open positions, valued as the sequential fill gate
/// values its running book: a position held from an earlier bar at the decision-close mark, one filled on this bar at
/// its fill price. Trackers and missing marks count nothing; working orders never count.
fn group_fill_book(cx: &Ctx, g: usize, t: usize, pos: &Book) -> f64 {
    let members = &cx.spec.stats_groups[g].members;
    let marks = cx.exposure_marks.borrow();
    pos.active.iter().filter_map(|&k| {
        let (si, j) = (k / cx.n_sym, k % cx.n_sym);
        if cx.spec.strategies[si].tracker || members.binary_search(&si).is_err() { return None; }
        let p = pos[k].as_ref()?;
        let mark = if p.entry_row == t { p.fill_price } else { marks.get(j).copied().unwrap_or(f64::NAN) };
        let value = (p.shares * mark * cx.pv_seen(j)).abs();
        value.is_finite().then_some(value)
    }).sum()
}

#[allow(clippy::too_many_arguments)]
fn commit_entry(cx:&Ctx,o:&Order,t:usize,i:usize,raw:f64,cost_bar:Option<usize>,class:u8,physical_cap:Option<f64>,
    pos:&mut Book,cash:&mut f64,cum_comm:&mut [f64],budgets:&mut [EntryBudget],allocation_basis:f64,trade_basis:f64)->Result<bool,String> {
    cx.min_order_refused.set(false);
    cx.fill_cap_refused.set(false);
    let (si,j)=(o.strategy,o.symbol);
    let k=si*cx.n_sym+j;
    let st=&cx.spec.strategies[si];
    // [PY] settled_ (close_settlements): exactly the order's shares at the native price; no gate, size or cap
    let proven = cx.proven.get() != 0;
    // [PY] _fill_one_entry / _fill_pending_entry: an event-realism block before the price and the size (a settled
    // entry goes straight to _check_and_commit_fill, which has none)
    if !proven && cx.event_block(j, Some(i), st.side, true)?.is_some() { return Ok(false); }
    let close = class == 2;
    let _rates = cx.rates_of(if close { t + 1 } else { cx.rate_row.get() });
    let route = match o.kind { "limit" => LIMIT_COST, "stop" => STOP_COST, _ => OPEN_COST };
    let slot = route_slot(st.side, o.kind, class, raw, o.anchor);
    let round_bar = if st.daily || st.weekly { o.src } else if st.entry_time == "this_close" || st.same_bar_open { i } else { i.saturating_sub(1) };
    // [PY] a resting order's cash clip and its re-clip at an impacted price floor to its creation row's QtyRound
    // grid (driver.py _pending_order_creation_bar, _cash_clip_frozen / _reclip_frozen_at_impact row_=grid_row_); a
    // fill-priced order to this bar's
    // [PY] a spill remainder fills what is left of its order: not sized again at its fill price, no QtyFinal again
    // [PY] _fill_one_entry: the default selector takes a fraction of the cash left after the bar's earlier fills, at the
    // order price; an order that waits past its bar keeps its size
    let qty_price_fill = (st.qty_price_fill || (!cx.spec.realtest && st.qty_type == "fraction" && o.created_row == t)) && !o.remainder;
    let grid_bar = if o.created_row != t && !qty_price_fill { o.src } else { round_bar };
    // E1c: a market order, a price order filling on its creation bar and a fill-priced order take QtyFinal at the
    // fill; a resting price order's frozen size already holds it (allocate_and_fill, [PY] NC-9). A non-finite
    // fill-priced Quantity sizes zero, reported as qty_nonfinite.
    let qty_final_here = st.ids.qty_final.is_some() && !o.remainder
        && (o.created_row == t || o.kind == "market" || qty_price_fill);
    let nonfinite = Cell::new(false);
    // The frozen size clipped to the live account at a fill price.
    let size_at = |pos: &[Option<Pos>], cash: f64, px: f64| -> Result<f64, String> {
        // 66d [PY] _fill_pending_entry: a Python selector's fill and a fill-priced one size through
        // _compute_entry_shares, zero while new exposure is blocked (qty_zero_after_sizing); a frozen RealTest order
        // keeps its size and is refused (capital_sizing_equity_nonpositive)
        if !st.tracker && cx.exposure_blocked.get() && (!cx.spec.realtest || qty_price_fill) { return Ok(0.0); }
        // E1c QtyPrice: FillPrice: the order is sized again at its fill price, then clipped as a frozen order
        let base = if qty_price_fill {
            let sized = fill_price_shares(cx, o, t, i, px, cash, pos)?;
            nonfinite.set(sized.is_none());
            sized.unwrap_or(0.0)
        } else { o.shares };
        // Frozen RealTest orders are re-clipped against live account cash at their actual fill (driver.py:7011-7022).
        // Authored MinFreeCash was checked at selection; it does not change a margin
        // account into a cash account when the opening fill gaps above its anchor.
        let shares = if !st.tracker && st.side > 0.0 && px > 0.0 && cx.bp_lev.is_some() {
            let invested = cx.event_exposure.get()[0];
            let budget = cx.spot_clip((cx.buying_power().unwrap() - (invested + cx.bp_long_offset.get())).max(0.0), cash);
            // [PY] _leverage_clip_frozen drops a float-artifact cut (step_rounding.drop_dust); a cut is floored to the
            // order's QtyRound grid (grid_bar) and QtyMin, as the cash clip is
            let shares = drop_dust(base.min(budget / (px * cx.pv_clip(j))), base);
            if shares < base { cx.round_quantity(si, j, grid_bar, shares, pos)? } else { shares }
        } else if !st.tracker && cx.cash_clip && st.side > 0.0 && px > 0.0 {
            // [PY] _cash_clip_frozen: a cut without a quantity step drops a float artifact (step_rounding.drop_dust)
            let cut = base.min(cash.max(0.0) / (px * cx.pv(j)));
            if cut < base && cx.qty_step(si, j, grid_bar, pos)? <= 0.0 { drop_dust(cut, base) } else { cut }
        } else { base };
        let clip_bar = if !st.tracker && (cx.bp_lev.is_some() || cx.cash_clip) && st.side > 0.0 && px > 0.0 { grid_bar }
            else { round_bar };
        // A spill remainder and a RealTest frozen quantity already passed sizing, QtyFinal on a resting order included.
        let frozen_grid = cx.spec.realtest && (cx.spec.qty_lot_size > 0.0 || st.qty_round_mode != QuantityRound::Floor);
        let shares = if cx.quantity_constraints[si] && (shares < base
            || (!frozen_grid && !o.remainder && st.ids.qty_round.is_none())) {
            cx.round_quantity(si, j, clip_bar, shares, pos)?
        } else { shares };
        let shares = if qty_final_here { qty_final(cx, si, j, o.src, t, shares, px, cash, pos)? } else { shares };
        Ok(shares)
    };
    let nonpositive = Cell::new(false);
    // A route slip formula's FillPrice (owner-side decision 2026-11-26): the raw price the fill executes at. A stop fill reads
    // its raw fill (its level when touched, the open when the bar gaps through it); a limit or market entry its
    // order price (a resting limit its stored level). A market spill remainder has no order price of its own: it reads
    // this bar's order-bar close ([PY] _scheduled_order_price_anchor at the fill: NextOpen the prior close, ThisClose
    // this close), the raw fill without one.
    let slip_anchor = if o.kind == "stop" { raw }
        else if o.remainder && o.kind == "market" {
            let b = cx.symbols[j].execution();
            let close = if st.entry_time == "this_close" { b.c(i) } else { cx.bar_before(si, j, i).map_or(f64::NAN, |b_i| b.c(b_i)) };
            if close.is_finite() && close > 0.0 { close } else { raw }
        } else { o.anchor };
    // The fill price and the size. [PY] DRV1-00 (_fill_one_entry, _fill_pending_entry): with sqrt_impact the sized
    // entry is priced once more with the quantity it can fill (the volume cap's), then sized again at that price
    // (a frozen RealTest order keeps its size, clipped again). A size-priced price at or below zero refuses the fill.
    let size = |pos: &[Option<Pos>], cash: f64| -> Result<(f64, f64), String> {
        if physical_cap.is_some() { return Ok((raw, size_at(pos, cash, raw)?)); }
        let px=cx.exec_price_at(si,j,cost_bar,Some(i),raw,slip_anchor,false,route,slot,pos)?;
        // [PY] _refuse_nonpositive_fill before sizing: a route slippage formula took the estimate to zero or below
        if px <= 0.0 && cx.nonpositive(si, j, t, raw, px) { nonpositive.set(true); return Ok((px, 0.0)); }
        let shares = size_at(pos, cash, px)?;
        // [PY] _compute_entry_shares sizes zero under the maintenance gate: nothing to price again
        if !(cx.spec.size_priced() && shares > 0.0) || (!st.tracker && cx.maintenance_blocked.get())
            || (!st.tracker && cx.entry_gate.get().is_some()) {
            return Ok((px, shares));
        }
        let quoted = if cx.spec.max_volume_participation > 0.0 && !st.tracker {
            let volume = cx.fill_volume_at(j, i);
            let budget = if volume.is_finite() && volume > 0.0 { volume * cx.spec.max_volume_participation } else { 0.0 };
            shares.min(if cx.spec.volume_spill { (budget - cx.entry_consumed.borrow()[j]).max(0.0) } else { budget })
        } else { shares };
        let repriced = cx.exec_price_sized(si,j,cost_bar,Some(i),raw,slip_anchor,false,route,slot,quoted,pos)?;
        if cx.nonpositive(si, j, t, raw, repriced) { nonpositive.set(true); return Ok((repriced, 0.0)); }
        if (repriced - px).abs() <= 1e-12 { return Ok((px, shares)); }
        if !cx.spec.realtest { return Ok((repriced, size_at(pos, cash, repriced)?)); }
        // A frozen RealTest order keeps its size, clipped again (budget only, floored to its quantity grid) to the
        // cash or buying power at the size-priced price ([PY] _reclip_frozen_at_impact).
        let cap = if st.tracker || st.side <= 0.0 || repriced <= 0.0 { f64::INFINITY }
            else if cx.bp_lev.is_some() {
                let invested = cx.event_exposure.get()[0];
                cx.spot_clip((cx.buying_power().unwrap() - (invested + cx.bp_long_offset.get())).max(0.0), cash) / (repriced * cx.pv_clip(j))
            } else if cx.cash_clip { cash.max(0.0) / (repriced * cx.pv(j)) } else { f64::INFINITY };
        let shares = if shares > cap { cx.round_quantity(si, j, grid_bar, drop_dust(cap, shares), pos)? } else { shares };
        Ok((repriced, shares))
    };
    // [PY] sizes (QtyFinal and its warning included) before _commit_entry's gates: the size runs once
    let sized: Cell<Option<(f64, f64)>> = Cell::new(None);
    let size = |pos: &[Option<Pos>], cash: f64| -> Result<(f64, f64), String> {
        if let Some(v) = sized.get() { return Ok(v); }
        let v = size(pos, cash)?;
        sized.set(Some(v));
        // Row 24 (C4, [PY] _fill_one_entry): a frozen order of a QtyFinal strategy sized to zero keeps its
        // StatsGroup new-entry count, marked when the size is taken (before the maintenance, volume and MaxEntries
        // gates)
        if v.1 <= 0.0 && st.ids.qty_final.is_some() && !o.remainder && o.shares > 0.0 && !cx.groups_of[si].is_empty() {
            cx.qty_final_zero.borrow_mut().push(k);
        }
        Ok(v)
    };
    let zero_reason = || if nonpositive.get() { "nonpositive_fill_price" }
        else if nonfinite.get() { cx.nonfinite.borrow_mut().push((t, si, j)); "qty_nonfinite" } else { "qty_zero_after_sizing" };
    // [PY] _fill_scheduled / _fill_pending report, in their order: EntrySkip at a close fill, a size clipped to zero,
    // then _commit_entry's maintenance gate, volume and StatsGroup MaxEntries (below).
    // a fill-priced order sizes at the fill, its order-price size may be zero (allocate_and_fill `fill_sized`)
    let unsized_order = o.shares <= 0.0 && !qty_price_fill;
    let refuse = |pos: &Book, cash: f64, reason: &'static str| -> Result<(), String> {
        if !raw.is_finite() || unsized_order || pos[k].is_some() { return Ok(()); }
        if cx.refused.is_none() {
            // QtyFinal and a fill-priced size run (and warn or count a non-finite Quantity) before the gate
            if qty_final_here || qty_price_fill || cx.spec.size_priced() {
                size(pos, cash)?;
                if nonfinite.get() { zero_reason(); }
            }
            return Ok(());
        }
        let reason = if close && entry_skipped(cx, o, pos)? { "entry_skip_at_fill" }
            else if size(pos, cash)?.1 <= 0.0 { zero_reason() } else { reason };
        cx.fill_refuse(t, si, j, reason);
        Ok(())
    };
    if !st.tracker && !proven && cx.exposure_blocked.get() { refuse(pos, *cash, "capital_sizing_equity_nonpositive")?; return Ok(false); }
    // [PY] _session_entry_gate: not for a settled entry (settled_)
    if let Some(reason) = cx.entry_gate.get().filter(|_| !st.tracker && !proven) { refuse(pos, *cash, reason)?; return Ok(false); }
    if !st.tracker && !proven && cx.maintenance_blocked.get() { refuse(pos, *cash, "maintenance_exposure_gate")?; return Ok(false); }
    if !st.tracker && !proven && !cx.volume_ok(si, j, i) { refuse(pos, *cash, "zero_volume")?; return Ok(false); }
    // [PY] driver.py entry_allocation_basis: QtyPrice: OrderPrice on a real strategy sized from its own equity takes
    // its own S.Alloc (eq_base_strat; 543 row 6), the account's otherwise
    let allocation_basis = if st.tracker { trade_basis }
        else if st.order_price_explicit && !st.combined_sizing { cx.allocation.borrow()[si] } else { allocation_basis };
    let spill_add = cx.spec.volume_spill && o.remainder && pos[k].is_some();
    if !raw.is_finite() || unsized_order || (pos[k].is_some() && !spill_add) {return Ok(false);}
    if close && !proven && entry_skipped(cx,o,pos)? { cx.fill_refuse(t, si, j, "entry_skip_at_fill"); return Ok(false); }
    let (px, shares) = if proven {
        // [PY] _settle_close_entries: the native price, repriced with the settled size (size_priced_entries)
        let px = cx.exec_price_at(si,j,cost_bar,Some(i),raw,slip_anchor,false,route,slot,pos)?;
        let sized = if cx.spec.size_priced() {
            cx.exec_price_sized(si,j,cost_bar,Some(i),raw,slip_anchor,false,route,slot,o.shares,pos)?
        } else { px };
        (if (sized - px).abs() > 1e-12 { sized } else { px }, o.shares)
    } else { size(pos, *cash)? };
    if o.stop_limit.is_some() && raw > 0.0 && (!px.is_finite() || px <= 0.0) && !nonpositive.get() {
        return Err(format!("{}: stop-limit costs priced a fill at or below zero", st.name));
    }
    if shares <= 0.0 {
        let reason = zero_reason();
        if reason == "qty_nonfinite" { cx.refuse(t, si, j, REJ_SETUP_SKIP, reason, OWNER_STRATEGY); }
        else { cx.fill_refuse(t, si, j, reason); }
        return Ok(false);
    }
    // MinOrder: specs ([PY] _check_and_commit_fill): the sized order against the exchange minimum of its decision row,
    // before fill feedback and volume caps cut a slice of it; a spill remainder's order passed it whole. The fee clip
    // below checks the whole order again.
    let min_order = cx.spec.min_order_nodes.is_some() && !o.remainder && !proven;
    let below_minimum = |shares: f64| min_order
        && cx.below_exchange_minimum(j, o.src, shares, o.kind == "market", o.min_order_px, raw);
    // [PY] _check_and_commit_fill: fill feedback's cap comes first (an unsent order fills nothing), then the group
    // allowance, then MinOrder: specs on the order before the cap cuts it. A settled entry (settled_) takes none of
    // them; a ThisClose entry decided at this close (close_decision_bar) is not capped by the bar's feedback.
    let decided_here = close && st.entry_time == "this_close"
        && cx.spec.orders_step_inputs.as_ref().is_some_and(|inputs| inputs.close_decision_row == Some(t));
    let mut correction = None;
    if !st.tracker && !proven && !decided_here {
        if let Some(feedback) = cx.spec.orders_step_inputs.as_ref().and_then(|inputs| inputs.fill_corrections.get(&t)) {
            // A stop-limit's feedback caps the leg its fill resolved to (o.kind here; [PY] step_inputs keys both legs).
            let i = feedback.entries.binary_search_by(|&(owner, symbol, ref kind, _)| {
                (owner, symbol, kind.as_str()).cmp(&(si, j, o.kind))
            });
            let cap = drop_dust(physical_cap.unwrap_or_else(|| i.map_or(0.0, |i| feedback.entries[i].3)), shares);
            if cap <= 0.0 {
                cx.fill_refuse(t, si, j, "fill_correction");
                return Ok(false);
            }
            correction = Some(cap);
        }
    }
    // StatsGroup MaxEntries: the allowance freezes at the period's first attempt that reaches this gate ([PY]
    // _group_entry_limit_reason inside _check_and_commit_fill): an attempt sized to zero or refused by fill feedback
    // above leaves it open, so a book rule reads the book of the next attempt. [PY] _commit_entry P1-C1b: a spill
    // remainder filling into its position is an add, not a new entry: no StatsGroup MaxEntries gate (nor count, below)
    for (g,group) in cx.spec.stats_groups.iter().enumerate().filter(|_| !spill_add && !proven) {
        if !group.members.contains(&si) {continue;}
        if group.max_entries_available.is_some() || group.max_entries_formula.is_some() {
            let budget=&mut budgets[g];
            let allowance = match budget.allowance {
                Some(allowance) => allowance,
                None => {
                    let count=pos.active.iter().filter(|&&k| group.members.contains(&(k / cx.n_sym))).count();
                    let allowance = match (&group.max_entries_available, group.max_entries_formula) {
                        (Some(table), _) => table[count.min(table.len()-1)],
                        (None, Some(owner)) => max_entries_allowance(cx, g, owner, j, o.src, count, pos)?,
                        (None, None) => unreachable!(),
                    };
                    budget.allowance = Some(allowance);
                    allowance
                }
            };
            if budget.filled>=allowance {
                if cx.refused.is_some() { cx.refuse(t, si, j, REJ_CAPACITY, "max_entries", g as i64); }
                return Ok(false);
            }
        }
    }
    // StatsGroup MaxFillExp (a PhotonTest extension; after the StatsGroup MaxEntries gate, as before row 7 moved that
    // gate here; fill feedback never meets it, as live refuses MaxFillExp): each group's members' open positions plus
    // this fill stay within its cap of the decision equity (the group caps' equity), checked here at the fill on the order's size (before the
    // volume participation clip, the size a router sends): working orders never count, and the bar's earlier fills are
    // positions already. Every FillShrink group the fill breaches cuts it to its room first (never above its size,
    // floored to its quantity step), so the group order does not matter; the fill is then refused when a cutting group's
    // smallest kept fraction fails or any capped group is still breached.
    let shares = if cx.fill_caps && !st.tracker && !proven {
        // the fill's size at its price, also when a slippage takes the price below zero
        let (eq, unit) = (cx.open_book.get()[2], (px * cx.pv_seen(j)).abs());
        let capped: Vec<(usize, f64, f64)> = cx.groups_of[si].iter().filter_map(|&g| cx.spec.stats_groups[g]
            .max_fill_exposure.map(|cap| (g, cap * eq, group_fill_book(cx, g, t, pos)))).collect();
        let (mut fit, mut floor) = (shares, 0.0_f64);
        for &(g, limit, held) in &capped {
            if let Some(min) = cx.spec.stats_groups[g].fill_shrink.filter(|_| unit > 0.0) {
                if cap_breached_above(held + shares * unit, limit) {
                    fit = fit.min((limit - held).max(0.0) / unit);
                    floor = floor.max(min);
                }
            }
        }
        // floored to the quantity step within half the cap's own tie tolerance, so a room of exactly one share keeps it
        if fit < shares && cx.quantity_constraints[si] {
            fit = cx.round_quantity(si, j, grid_bar, fit * (1.0 + 5e-10), pos)?.min(shares);
        }
        let short = fit <= 0.0 || fit < floor * shares * (1.0 - 1e-9);
        let checked = if short { shares } else { fit };
        if let Some(&(g, _, _)) = capped.iter().find(|&&(_, limit, held)| cap_breached_above(held + checked * unit, limit)) {
            cx.refuse(t, si, j, REJ_CAPACITY, "max_fill_exposure", g as i64);
            cx.fill_cap_refused.set(true);
            return Ok(false);
        }
        fit
    } else { shares };
    let sized = shares;  // before the fill's feedback, volume and fee clips ([PY] _check_and_commit_fill)
    if below_minimum(shares) {
        cx.fill_refuse(t, si, j, "below_exchange_minimum");
        cx.min_order_refused.set(true);
        return Ok(false);
    }
    let shares = correction.map_or(shares, |cap| shares.min(cap));
    // The available quantity is quoted without mutating the budget. A later rejection
    // must leave both the symbol's volume budget and its original order intact.
    let requested = shares;
    let shares = if cx.spec.max_volume_participation > 0.0 && !st.tracker && !proven {
        let volume = cx.fill_volume_at(j, i);
        let budget = if volume.is_finite() && volume > 0.0 { volume * cx.spec.max_volume_participation } else { 0.0 };
        let remaining = if cx.spec.volume_spill { (budget - cx.entry_consumed.borrow()[j]).max(0.0) } else { budget };
        shares.min(remaining)
    } else { shares };
    let save_spill = || -> Result<(), String> {
        let remaining = requested - shares;
        if remaining > 0.0 {
            // spec.py refuses a market entry under spill beside caps that read the reservations; an exact 0 entry leg
            // makes one here ([PY] _entry_order_price, _entry_zero_market): its remainder would reserve money-cap room
            // at the order's anchor, [PY] _reserved_order_values at the position's fill price
            if o.kind == "market" && cx.spec.spill_reserving_caps
                && (st.ids.entry_limit.is_some() || st.ids.entry_stop.is_some()) {
                return Err(format!("{}: a volume spill remainder of a market entry (an exact 0 entry leg) beside money \
                    caps needs capped-size reservations at the position's fill price (not supported yet)", st.name));
            }
            let expiry_row = if !st.scheduled { usize::MAX } else if shares > 0.0 { SPILL_REBIND } else { o.expiry_row };
            cx.spill_out.borrow_mut().insert(k, Order { shares: remaining, rest_shares: remaining,
                remainder: true, expiry_row, ..o.clone() });
        } else {
            cx.spill_out.borrow_mut().remove(&k);
        }
        Ok(())
    };
    if shares <= 0.0 {
        if cx.spec.volume_spill { save_spill()?; }
        cx.fill_refuse(t, si, j, if cx.spec.volume_spill { "volume_exhausted" } else { "zero_volume" });
        return Ok(false);
    }
    // Entry data follows the completed decision row; Fill* describes this fill.
    let formula_bar = if st.clock_id.is_some() { o.src }
        else if st.allow_missing_bar && st.entry_time == "next_open" && !st.same_bar_open {
            // A resting order resolves the carried source at its actual fill,
            // which can be later than the order's original setup row.
            let b = cx.symbols[j].execution();
            (0..i).rev().find(|&row| [b.o(row), b.h(row), b.l(row), b.c(row)]
                .iter().all(|v| v.is_finite() && *v > 0.0)).unwrap_or(round_bar)
        } else { round_bar };
    let pv = cx.pv(j);
    let cash_now = *cash;
    let quote = |shares: f64| {
        let ctx = PosCtx { fill_price: px, shares, fill_value: (shares * px * pv).abs(),
            side: st.side, ..PosCtx::default() };
        // [PY] a RealTest (frozen) fill quotes its fee after booking its principal; a Python selector's fill gate
        // quotes it before (kernel _entry_fee_quote, _fill_gate); a tracker books no principal
        let principal = if cx.spec.realtest && !st.tracker { st.side * shares * px * pv } else { 0.0 };
        with_fee_cash(cx, cash_now - principal, || cx.commission(si, j, Some(formula_bar), &ctx, pos))
    };
    let comm = quote(shares)?;
    // [PY] the principal and the commission fit the cash, or under leverage or capital sizing the buying power left
    // (the leveraged clip's budget, which it spent without the commission)
    let fee_budget = if cx.cash_clip { Some(*cash) }
        else if cx.bp_lev.is_some() {
            Some(cx.spot_clip((cx.buying_power().unwrap() - (cx.event_exposure.get()[0] + cx.bp_long_offset.get())).max(0.0), *cash))
        } else { None };
    let (shares, comm) = if let Some(budget) = fee_budget.filter(|&budget| !st.tracker && !proven && st.side > 0.0
        && px.is_finite() && px > 0.0 && comm != 0.0 && budget - shares * px * cx.pv_clip(j) < comm) {
        // [PY] the fee clip floors to the order's grid: a resting order's creation row (grid_bar)
        let (filled, fee) = cash_clip_with_fee(shares, budget, px, cx.pv_clip(j),
            cx.qty_step(si, j, grid_bar, pos)?, cx.spec.qty_min, quote)?;
        if filled <= 0.0 {
            cx.fill_refuse(t, si, j, "qty_zero_after_sizing");
            return Ok(false);
        }
        // MinOrder: specs: the fee clip cut the whole order (not a fill-feedback or volume slice): the cut order
        // against the same decision snapshot ([PY] _check_and_commit_fill)
        if shares == sized && filled < shares && below_minimum(filled) {
            cx.fill_refuse(t, si, j, "below_exchange_minimum");
            cx.min_order_refused.set(true);
            return Ok(false);
        }
        (filled, fee)
    } else { (shares, comm) };
    if cx.sequential_caps && !st.tracker && !proven {
        // [PY] kernel _fill_gate: the caps read the order price under QtyPrice: OrderPrice, else the fill price
        let expo_px = if st.order_price_explicit { Some(o.order_px()).filter(|x| x.is_finite() && *x > 0.0).unwrap_or(raw) }
            else { px };
        let held: f64 = (0..cx.spec.strategies.len()).filter(|&s2| !cx.spec.strategies[s2].tracker)
            .filter_map(|s2| pos[s2 * cx.n_sym + j].as_ref().map(|p| p.side_of(&cx.spec.strategies[s2]) * p.shares)).sum();
        let ([lvc, svc], [long_out, short_out]) = (cx.event_exposure.get(), cx.exited_exposure.get());
        let (lvc, svc) = (lvc - long_out, svc - short_out);
        let value = st.side * shares * expo_px * cx.pv_seen(j);
        let symbol_value = (held + st.side * shares) * expo_px * cx.pv_seen(j);
        if let Some(label) = sequential_fill_label(cx.spec, lvc, svc, value, cx.open_book.get()[2], symbol_value) {
            cx.fill_refuse(t, si, j, label);
            return Ok(false);
        }
    }
    if !cx.spec.realtest && !st.tracker {
        // Row 17 (a, b) [PY] _check_and_commit_fill B.3/B.4 after the exposure and dollar caps: the account MinFreeCash
        // on the cash before the fill (the strategy's own when cash is separate) less the principal and the commission
        // quote, then the bar's MaxNewEntries count (a spill remainder add is no new entry)
        let floor = cx.spec.min_free_cash;
        let before = if cx.spec.shared_cash { *cash } else { cx.strategy_cash.borrow()[si] };
        // a settled entry (proven) books as given: [PY] enforce_constraints_=False skips both gates, still counts it
        if floor > 0.0 && !proven && before - ((shares * px).abs() * pv + comm) < floor {
            cx.fill_refuse(t, si, j, "min_free_cash");
            return Ok(false);
        }
        if !spill_add && !proven && cx.spec.max_new_entries.is_some_and(|cap| cx.new_entry_fills.get() >= cap) {
            cx.fill_refuse(t, si, j, "max_new_entries");
            return Ok(false);
        }
        if !spill_add { cx.new_entry_fills.set(cx.new_entry_fills.get() + 1); }
    }
    if cx.spec.volume_spill && !st.tracker {
        // [PY] a tracker neither takes the symbol's participation budget nor carries a remainder
        save_spill()?;
        cx.entry_consumed.borrow_mut()[j] += shares;
    }
    let mut metadata_basis = if st.order_price_explicit { allocation_basis } else { trade_basis };
    // [PY] driver.py cash_base_before_fill: the account cash, or the strategy's own cash when cash is separate
    if !metadata_basis.is_finite() || metadata_basis <= 0.0 {
        metadata_basis = (if cx.spec.shared_cash { *cash } else { cx.strategy_cash.borrow()[si] }).max(0.0);
    }
    // [PY] driver.py fraction_allocation: a strategy sized from its own equity takes the trade's basis at the fill
    // a tracker takes its own live equity, as entry_allocation_open (driver.py:8186-8213)
    // ([PY] fraction_allocation = entry_allocation_basis after its cash fallback, driver.py 8450-8463: an OrderPrice
    // order of every basis, combined too; only a combined real strategy's other orders keep a frozen basis)
    let fraction_basis = if st.order_price_explicit || st.tracker || !st.combined_sizing { metadata_basis }
        // E1c: a fill-priced order takes the fill bar's account basis ([PY] fraction_allocation: not frozen)
        // (a spill remainder of a fill-priced order too: [PY] frozen_order reads the strategy's QtyPrice)
        else if !st.tracker && st.qty_price_fill { allocation_basis } else { o.sizing_basis };
    let fraction_price = if st.order_price_explicit { o.order_px() } else { px };
    let fraction = if fraction_basis > 0.0 { shares * fraction_price * cx.pv(j) / fraction_basis } else { f64::NAN };
    if !st.tracker {
        // [PY] driver.py entry fill: cash and separate strategy cash post the principal, then the commission
        *cash-=st.side*shares*px*cx.pv(j);
        cx.cash_delta(si, -st.side*shares*px*cx.pv(j), *cash);
        *cash-=comm;
        cx.cash_delta(si, -comm, *cash);
        cx.paid_now(si, j, if cx.future(j) { -comm } else { -st.side*shares*px*cx.pv(j) - comm });
        // [PY] the equity the commission removed comes off the bar's buying power (the A3 offset)
        if cx.bp_lev.is_some() { cx.bp_long_offset.set(cx.bp_long_offset.get() + comm); }
        cx.account_event(si as i64, j as i64, "trade_principal", -st.side*shares*px*cx.pv(j), 0.0, 0.0, "free_cash");
        if cx.spec.has_fees() { cx.account_event(si as i64, j as i64, "fee", -comm, -comm, 0.0, "free_cash"); }
    }
    cum_comm[si]+=comm; cx.own_commission.borrow_mut()[si] = cum_comm[si];
    if spill_add {
        // [PY] a remainder filling into its position: blended basis and shares; the clock, watermarks and entry stay
        let p = pos.get_mut(k).unwrap();
        let (old, new) = (p.shares, p.shares + shares);
        if new > 0.0 {
            p.rate = cx.blend(j, p, shares, px);
            if p.fill_price.is_finite() { p.fill_price = (old * p.fill_price + shares * px) / new; }
            if p.raw_fill.is_finite() { p.raw_fill = (old * p.raw_fill + shares * raw) / new; }
        }
        p.shares = new;
        p.entry_qty += shares;
        p.entry_commission += comm;
        if p.fraction_basis > 0.0 { p.fraction = p.entry_qty * p.fill_price * cx.pv_in(j, p) / p.fraction_basis; }
        if cx.exposure_caps_on {
            add_signed_exposure(cx, st.side * shares * px * cx.pv_seen(j));
        }
        cx.record_fill(k, 0, t);  // W18 BarsSinceEntry: the remainder is this position's latest entry fill
        return Ok(true);
    }
    let entry_trade_value=match cx.trade_value_ids[si][0] {
        Some(id) => {
            let fill_price=if matches!(o.kind,"limit"|"stop") {o.anchor}
                else if st.entry_time=="next_open" && !st.same_bar_open && !cx.symbols[j].malformed_at(o.src)
                {cx.symbols[j].base.c(o.src)} else {raw};
            cx.eval(si,j,id,Some(o.src),&PosCtx {fill_price,side:st.side,..PosCtx::default()},pos)?
        }
        None => 0.0,
    };
    // [PY] _reset_trailing_watermarks: high and low start at the entry's FillPrice basis (the raw fill under the
    // default rt_fillprice_pre_fee, spec.py refuses the other setting), the closes at a close-time entry's raw fill;
    // the prior-close copy is the entry too (a resting stop set this bar reads the entry, Wave Q2)
    let anchor = if raw.is_finite() { raw } else { f64::NAN };
    let close_seed = if matches!(st.entry_time.as_str(), "this_close" | "next_close")
        || (st.market_close && o.kind == "market") { anchor } else { f64::NAN };
    let marks = [anchor, anchor, close_seed, close_seed];
    let order_anchor = if o.stop_limit.is_some() && o.created_row == t {
        // the raw anchor of a stop-limit is its limit leg: the global step rounds it as a limit (review finding 3)
        price_round(order_step(cx.spec.order_price_steps, o.raw_anchor, st.side, false), o.price_step)?
    } else { o.anchor };
    let mut target_shares = 0.0;
    if let Some((row, export)) = cx.orders.as_ref().filter(|_| cx.spec.orders_mode) {
        let row = &row.get();
        // [PY] driver.py:9582 entry_was_reduced: after a creation-row fill, the order's normal size (its Quantity at
        // the order price, no QtyFinal, clipped to the cash left after the fill, rounded) above the filled size.
        // A Quantity reading position or portfolio state keeps its order-time value here ([PY] sizes it on the new
        // book): only this trade label can differ.
        if t < *row && o.created_row == t && cx.spec.realtest && !proven {
            let pv = cx.pv(j);
            let q = if o.quantity.is_finite() { o.quantity } else { 0.0 };
            let raw_size = match st.qty_type.as_str() {
                "shares" => q,
                "percent" => (o.sizing_basis * q).max(0.0) / (o.anchor * pv),
                "money" | "value" => q / (o.anchor * pv),
                "fraction" => (cx.sizing_cash(si, *cash) * q).max(0.0) / (o.anchor * pv),
                _ => f64::NAN,
            };
            if raw_size.is_finite() {
                // The long budget: the cash left, or under leverage or capital sizing the buying power left after
                // this fill (sizing capital x leverage less the open book, this fill included, and the open-mark
                // offset; [PY] _leverage budget and _active_entry_budget, shared cash).
                let long = !st.tracker && st.side > 0.0 && px.is_finite() && px > 0.0;
                let budget = if !long { None } else if let Some(power) = cx.buying_power() {
                    let added = shares * px * pv;
                    Some((cx.spot_clip((power - (cx.event_exposure.get()[0] + added + cx.bp_long_offset.get())).max(0.0), *cash), px * pv))
                } else if !cx.spec.allow_negative_free_cash { Some((*cash, px * pv)) } else { None };
                let clipped = budget.map_or(raw_size, |(money, notional)| drop_dust(raw_size.min(money / notional), raw_size));
                // [PY] _strategy_qty_round_step(row_=None): a QtyRound formula's step at the fill row
                let step_bar = if st.ids.qty_round.is_some() { i } else { round_bar };
                let normal = cx.size_quantity(si, j, step_bar, clipped, budget, pos)?;
                if normal > sized + 0.01 { target_shares = normal; }
            }
        }
        if t + 1 == *row { export.borrow_mut().period_entries[si] += 1; }
    }
    cx.record_fill(k, 0, t);  // W18 BarsSinceEntry
    pos.open(k, Pos {tside:0.0,shares,pyramid_level:0,entry_qty:shares,exit_num:0.0,category:o.category,fill_price:px,rate:cx.rate(j),raw_fill:raw,anchor:order_anchor,entry_row:t,bars_held:1.0,
        bars_prev:1.0,entry_commission:comm,dividends:0.0,roll_costs:0.0,funding:0.0,margin_unit:o.margin_unit,entry_trade_value,entry_kind:o.kind,allocation_basis:metadata_basis,fraction,fraction_basis,
        exit_queued:false,open_due:false,session_close_decision:None,queued_qty:1.0,src:o.src,level_day:(-1,-1),levels:(None,None),level_qty:(1.0,1.0),marks,marks_prev:marks,
        excursions:[0.0,0.0],excursions_prev:[0.0,0.0],prev_exit:[f64::NAN;2],prev_exit_row:[-1;2],exit_drain:0.0,exit_num_open:0.0,
        target_shares,held_offset:0.0,seed_raw:f64::NAN});
    if cx.statistics_on { cx.statistics.borrow_mut().entry(si); }
    if cx.exposure_caps_on && !st.tracker {
        // [PY] the caps read the order price (at selection); the running exposure, the buying power the next fill
        // reads, takes the price this fill paid, QtyPrice: OrderPrice included
        add_signed_exposure(cx, st.side * shares * px * cx.pv_seen(j));
    }
    for (g,group) in cx.spec.stats_groups.iter().enumerate() {
        if group.members.contains(&si) {budgets[g].filled+=1;}
    }
    if let Some(orders) = cx.orders_at(t) {
        if !st.tracker {
            let boundary = if close { "close" } else { "open" };
            let synthetic = st.entry_time == "this_close" || (st.same_bar_open && !st.scheduled);
            orders.borrow_mut().events.push(OrdersEvent {
                owner: si, symbol: j, action: "entry", side: st.side, shares, price: Some(raw), boundary, synthetic,
                stop: None, limit: None, attached: false, lifetime: None,
            });
        }
    }
    Ok(true)
}

/// Wave S ([PY] driver.py ib_resting / _set_intrabar_levels, kernel W.ib_lv / _ib_levels): this bar's resting
/// intraday ExitStop/ExitLimit orders, each level and its ExitQty set when its order exists.
struct Resting {
    /// The held positions' levels are set (the end of the open phase).
    opened: bool,
    /// (slot, the position then, stop, limit, stop ExitQty, limit ExitQty)
    orders: Vec<(usize, Pos, Option<f64>, Option<f64>, f64, f64)>,
    /// 8b B: an entry of a strategy whose attached exit reads the account may fill after the open phase, so the
    /// opening account is kept ([PY] driver ib_copy_wanted / ib_open_account, kernel P.IB_OVR).
    want_account: bool,
    account: Option<OpenAccount>,
}

/// 8b B: the account an exit level can read, at the end of the open phase (the book) or before an attached exit's
/// own fill (the totals a fill moves: the cash, the strategies' own cash and the period entry counts).
struct OpenAccount {
    book: Book,
    totals: AccountTotals,
}

struct AccountTotals {
    cash: f64,
    strategy_cash: Vec<f64>,
    entries: Vec<f64>,
}

impl AccountTotals {
    fn take(cx: &Ctx) -> AccountTotals {
        AccountTotals { cash: cx.account_cash.get(), strategy_cash: cx.strategy_cash.borrow().clone(),
                        entries: cx.statistics.borrow().entries() }
    }
    fn put(&self, cx: &Ctx) {
        cx.account_cash.set(self.cash);
        cx.strategy_cash.borrow_mut().copy_from_slice(&self.strategy_cash);
        cx.statistics.borrow_mut().set_entries(&self.entries);
    }
    /// [PY] driver _set_attached_levels / kernel _ov_arr, per value: one this fill did not change is the opening
    /// one; one only this fill changed is the live one; one earlier fills of the bar changed too is the opening value
    /// plus this fill's change.
    fn view(&self, pre: &AccountTotals, open: &AccountTotals) -> AccountTotals {
        fn ov(live: f64, pre: f64, open: f64) -> f64 {
            let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
            if same(live, pre) { open } else if same(pre, open) { live } else { open + (live - pre) }
        }
        let each = |live: &[f64], pre: &[f64], open: &[f64]| -> Vec<f64> {
            live.iter().zip(pre).zip(open).map(|((&l, &p), &o)| ov(l, p, o)).collect()
        };
        AccountTotals { cash: ov(self.cash, pre.cash, open.cash),
                        strategy_cash: each(&self.strategy_cash, &pre.strategy_cash, &open.strategy_cash),
                        entries: each(&self.entries, &pre.entries, &open.entries) }
    }
}

/// [PY] _set_opening_levels / kernel _ib_open: once per bar, at the end of the open phase (before the main fill
/// pass's first intrabar or close fill, or at its end): every held position's levels, from the account then.
fn opening_levels(cx: &Ctx, t: usize, local: &Local, pos: &mut Book, plan: &crate::clock::DayPlan,
                  rest: &mut Resting) -> Result<(), String> {
    if rest.opened { return Ok(()); }
    rest.opened = true;
    if rest.want_account { rest.account = Some(OpenAccount { book: pos.clone(), totals: AccountTotals::take(cx) }); }
    if cx.levels_read_book {
        // [PY] kernel _ib_open: the positions after the open phase at the open marks over the account's equity there
        let marks = cx.bar_open_marks.borrow().clone();
        cx.level_book.set(book_at(cx, pos, &marks, cx.account_cash.get()));
    }
    set_levels(cx, t, local, pos, plan, rest, None)
}

/// C26 (W4.5) [PY] kernel _exposure_context / _ib_open: the real positions at `marks` (long, short magnitude) over
/// the account's equity there, `cash` plus the marks (non-finite: the cash; capital sizing: its effective capital;
/// zero read as 1).
fn book_at(cx: &Ctx, pos: &Book, marks: &[f64], cash: f64) -> [f64; 3] {
    let (mut sides, mut values) = ([Vec::new(), Vec::new()], Vec::new());
    let n_sym = cx.n_sym;
    let mut real_rows = 0;
    let mut row_of = vec![usize::MAX; cx.spec.strategies.len()];
    for (si, st) in cx.spec.strategies.iter().enumerate() { if !st.tracker { row_of[si] = real_rows; real_rows += 1; } }
    for &k in &pos.active {
        let st = &cx.spec.strategies[k / n_sym];
        if st.tracker { continue; }
        let p = pos[k].as_ref().unwrap();
        let j = k % n_sym;
        let side = p.side_of(st);
        let value = p.shares * marks[j] * cx.pv(j);
        if value.is_finite() && value != 0.0 { sides[(side < 0.0) as usize].push((row_of[k / n_sym] * n_sym + j, value)); }
        let signed = side * p.shares * cx.worth(j, p, marks[j]) * cx.pv_term(j);
        values.push((k, if signed.is_nan() { 0.0 } else { signed }));
    }
    let cells = real_rows * n_sym;
    let (long, short) = (numpy_sum_sparse(cells, &sides[0]), numpy_sum_sparse(cells, &sides[1]));
    let mut equity = cash + account_marks(cx, &values);
    if !equity.is_finite() { equity = cash; }
    if cx.cap_on { equity = effective_capital(cx.spec, equity); }
    if equity == 0.0 { equity = 1.0; }
    [long, short, equity]
}

/// 8b B ([PY] driver _set_attached_levels, kernel _acct_view/_acct_restore): an exit attached to an entry of slot `k`
/// that just filled after the open phase, of a strategy whose levels read the account, reads the opening account
/// with only this fill on it: the opening book with its own position, and the totals `pre` (taken before the fill)
/// moved by this fill alone. Its own slot keeps what the level evaluation wrote; everything else is live again.
#[allow(clippy::too_many_arguments)]
fn attached_levels(cx: &Ctx, t: usize, local: &Local, pos: &mut Book, plan: &crate::clock::DayPlan,
                   rest: &mut Resting, k: usize, pre: &AccountTotals) -> Result<(), String> {
    let Some(mut open) = rest.account.take() else { return set_levels(cx, t, local, pos, plan, rest, Some(k)) };
    let live = AccountTotals::take(cx);
    live.view(pre, &open.totals).put(cx);
    let opening = open.book[k].clone();
    open.book.open(k, pos[k].clone().expect("the attached exit's position"));
    let out = set_levels(cx, t, local, &mut open.book, plan, rest, Some(k));
    pos.slots[k] = open.book.slots[k].take();
    if let Ok(at) = open.book.active.binary_search(&k) { open.book.active.remove(at); }
    if let Some(p) = opening { open.book.open(k, p); }
    live.put(cx);
    rest.account = Some(open);
    out
}

/// The ExitStop and ExitLimit formulas that rest during the bars; None: the strategy has none, or one at a bar's edge.
fn resting_exit_ids(st: &StrategySpec) -> [Option<usize>; 2] {
    [st.ids.exit_stop.filter(|_| st.exit_stop_at == 0),
     st.ids.exit_limit.filter(|_| !st.exit_limit_this_close && st.exit_limit_at == 0)]
}

/// The periods a clock freezes a position's stop and limit for on row `t`; None: its levels are set on every bar, or
/// the row belongs to no period.
fn frozen_level_keys(cx: &Ctx, si: usize, j: usize, plan: &crate::clock::DayPlan, t: usize) -> Option<(i64, i64)> {
    let st = &cx.spec.strategies[si];
    if !(st.daily || st.clock_id.is_some()) { return None; }
    let day = cx.session(si, j).map_or(plan.day_of_row[t] as i64, |p| p.owner[t] as i64);
    let key = |is_day: bool| if is_day && !st.day_session.is_empty() { st.day_session[t] } else { day };
    (day >= 0).then(|| (key(st.exit_stop_day), key(st.exit_limit_day)))
}

/// [PY] _set_intrabar_levels / kernel _ib_levels: the resting levels and ExitQty of every held position (`only`:
/// of that slot, an exit attached to an entry that just filled mid-bar) from the live account as it stands now.
fn set_levels(cx: &Ctx, t: usize, local: &Local, pos: &mut Book, plan: &crate::clock::DayPlan, rest: &mut Resting,
              only: Option<usize>) -> Result<(), String> {
    let spec = cx.spec;
    let n_sym = cx.n_sym;
    let slots = match only { Some(k) => vec![k], None => pos.open_slots() };
    for k in slots {
        let Some(p) = pos[k].clone() else { continue };
        if p.opened_at_close(t) { continue; }
        // flatten_exit session_close: no resting level while the closing exit is pending (live refuses them)
        if spec.flatten_session_close && p.session_close_decision.is_some() { continue; }
        let (si, j) = (k / n_sym, k % n_sym);
        let st = &spec.strategies[si];
        let [stop_id, limit_id] = resting_exit_ids(st);
        if stop_id.is_none() && limit_id.is_none() {
            continue;
        }
        let i = local.at(j, t);
        if i == usize::MAX {
            continue;
        }
        let entry_bar = p.entry_row == t;
        let prev = cx.bar_before(si, j, i);
        let side = st.side;
        let (stop, limit, stop_qty, limit_qty) = if st.daily || st.clock_id.is_some() {
            // levels frozen per day: re-evaluated when the day changes or for a new position ([PY] D:11595); row 23:
            // each level by its own key, a Day level's the logical session ([PY] _scheduled_exit_owner_key)
            let Some(keys) = frozen_level_keys(cx, si, j, plan, t) else { continue };
            let (stale_stop, stale_limit) = (p.level_day.0 != keys.0, p.level_day.1 != keys.1);
            if !stale_stop && !stale_limit {
                (p.levels.0, p.levels.1, p.level_qty.0, p.level_qty.1)
            } else {
                let fbar = if let Some(plan) = cx.session(si, j) {
                    // [PY] _set_intrabar_levels: the scheduled next-open source row of this row first (also for an
                    // exit attached to an entry filled here: a carried fill reads the period it opens in, P8-H), else
                    // an attached exit's own source row
                    let last = plan.decision[..t].iter().rposition(|&due| due);
                    match last {
                        Some(r) if plan.next_execution[r] == t as i32 => Some(local.at(j, r)),
                        _ if entry_bar => Some(p.src),
                        _ => last.map(|r| local.at(j, r)),
                    }
                } else if entry_bar { prev.map(|q| q.min(p.src)).or(Some(p.src)) } else { prev };
                let bars = cx.bars_held(&p, si, j, t);
                let mut ctx = PosCtx { bars_held: bars, fill_price: p.fill_price, shares: p.shares,
                    fill_value: (p.shares * p.fill_price * cx.pv_in(j, &p)).abs(), is_exit: 1.0, side, ..PosCtx::default() };
                if cx.levels_read_book { cx.level_exposure(&mut ctx); }
                // [PY] _ib_levels: each level, then its ExitQty only for a level that rests; a level whose key did not
                // change keeps its frozen value and ExitQty. Both read the price paid (FillPrice).
                let (stop, stop_qty) = if stale_stop {
                    let stop = cx.resting_level(k, 0, stop_id, fbar, i, t, &ctx, pos)?;
                    (stop, if stop.is_some() { cx.exit_qty(k, "stop", fbar, &ctx, pos)? } else { 1.0 })
                } else { (p.levels.0, p.level_qty.0) };
                let (limit, limit_qty) = if stale_limit {
                    let limit = cx.resting_level(k, 1, limit_id, fbar, i, t, &ctx, pos)?;
                    (limit, if limit.is_some() { cx.exit_qty(k, "limit", fbar, &ctx, pos)? } else { 1.0 })
                } else { (p.levels.1, p.level_qty.1) };
                let (levels, quantities) = ((stop, limit), (stop_qty, limit_qty));
                if let Some(q) = pos.get_mut(k) {
                    q.level_day = keys;
                    q.levels = levels;
                    q.level_qty = quantities;
                }
                (levels.0, levels.1, quantities.0, quantities.1)
            }
        } else {
            let held = cx.bars_held(&p, si, j, t);
            let mut ctx = PosCtx { bars_held: held, fill_price: p.fill_price,
                shares: p.shares, fill_value: (p.shares * p.fill_price * cx.pv_in(j, &p)).abs(), is_exit: 1.0, side, ..PosCtx::default() };
                if cx.levels_read_book { cx.level_exposure(&mut ctx); }
            let stop = cx.resting_level(k, 0, stop_id, prev, i, t, &ctx, pos)?;
            let stop_qty = if stop.is_some() { cx.exit_qty(k, "stop", prev, &ctx, pos)? } else { 1.0 };
            let limit = cx.resting_level(k, 1, limit_id, prev, i, t, &ctx, pos)?;
            let limit_qty = if limit.is_some() { cx.exit_qty(k, "limit", prev, &ctx, pos)? } else { 1.0 };
            (stop, limit, stop_qty, limit_qty)
        };
        rest.orders.push((k, p, stop, limit, stop_qty, limit_qty));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn intrabar_exits(
    cx: &Ctx, t: usize, local: &Local, pos: &mut Book, exited_this_bar: &mut [bool], exited: &mut Vec<usize>,
    rest: Resting, coarse_symbols: &[usize], mark: &[f64],
    trades: &mut Vec<Trade>, cash: &mut f64, realized: &mut [f64], cum_comm: &mut [f64],
) -> Result<bool, String> {
    let spec = cx.spec;
    let n_sym = cx.n_sym;
    let mut any = false;
    // Every resting level and its ExitQty is set before any of them fills ([PY] _eval_intrabar_exits, kernel
    // W.ib_lv): one symbol's intrabar exit must not move another resting order through the account, the snapshot or
    // the counts. They fill in slot order (strategy, then symbol).
    let mut resting = rest.orders;
    resting.sort_by_key(|r| r.0);
    if let Some(orders) = cx.orders_at(t) {
        let mut export = orders.borrow_mut();
        for (k, p, stop, limit, stop_qty, limit_qty) in resting {
            let (si, j) = (k / n_sym, k % n_sym);
            let st = &spec.strategies[si];
            let Some(held) = pos[k].as_ref() else { continue; };
            if st.tracker || !cx.orders_has_bar(local, t, j) { continue; }
            for (stop, limit, qty) in [(stop, None, stop_qty), (None, limit, limit_qty)] {
                if stop.is_none() && limit.is_none() { continue; }
                export.events.push(OrdersEvent {
                    // the shares the leg sells (W2-0b M5: [PY] _part_leg_shares in the order rows)
                    owner: si, symbol: j, action: "exit", side: st.side,
                    shares: part_leg_shares(cx, k, cx.bar_before(si, j, local.at(j, t)), held.shares, qty, pos)?,
                    price: None, boundary: "intraday", synthetic: false, stop, limit, attached: p.entry_row == t,
                    lifetime: None,
                });
            }
        }
        return Ok(false);
    }
    for (k, p, stop, limit, stop_qty, limit_qty) in resting {
        if pos[k].is_none() { continue; }
        let (si, j) = (k / n_sym, k % n_sym);
        let st = &spec.strategies[si];
        let i = local.at(j, t);
        let b = cx.symbols[j].execution();
        let (mut o, h, l, mut c) = (b.o(i), b.h(i), b.l(i), b.c(i));
        // [PY] driver.py px_open/px_close: a Daily-only symbol's intrabar phase reads its last published mark (the
        // Daily open from its own event row, which can come before the range row), never today's unpublished close
        if coarse_symbols.contains(&j) { (o, c) = (mark[j], f64::NAN); }
        let entry_bar = p.entry_row == t;
        let side = st.side;
        // W2-0b R2: a leg sized to nothing (ExitQty 0, or a target whose ExitQty failed) does not rest, so it never
        // takes the bar from the other leg in the trigger arbitration below ([PY] _eval_intrabar_exits)
        let held_shares = pos[k].as_ref().map_or(0.0, |q| q.shares);
        let lot_bar = cx.bar_before(si, j, i);
        let mut stop_hit = part_leg_shares(cx, k, lot_bar, held_shares, stop_qty, pos)? > 0.0
            && l.is_finite() && h.is_finite()
            && stop.is_some_and(|s| reaches("stop", -side, if side > 0.0 { l } else { h }, s));
        let mut limit_hit = part_leg_shares(cx, k, lot_bar, held_shares, limit_qty, pos)? > 0.0
            && l.is_finite() && h.is_finite()
            && limit.is_some_and(|x| reaches("limit", -side, if side > 0.0 { h } else { l }, x));
        let priced_entry = entry_bar && (p.entry_kind == "limit" || p.entry_kind == "stop");
        if priced_entry && !spec.same_bar_entry_exit { (stop_hit, limit_hit) = (false, false); }
        // a limit or stop entry filled at the open holds the whole bar, as a market entry does
        let intrabar_entry = priced_entry && p.raw_fill != b.o(i);
        // where the bar's path starts for the position. [PY] R1b-2: an exit attached to a limit/stop entry that filled
        // mid-bar gaps to the entry's raw fill, not to the bar's open (the open came before the entry); held positions
        // and open entries gap to the open.
        let start = if intrabar_entry { p.raw_fill } else { o };
        if intrabar_entry {
            let after = |exit: &str, level: Option<f64>| reached_after_entry(p.entry_kind, exit, level.unwrap_or(f64::NAN),
                &spec.ambiguity_mode, side, start, o, c);
            stop_hit = stop_hit && after("stop", stop);
            limit_hit = limit_hit && after("limit", limit);
        }
        let hit = match (stop_hit, limit_hit) {
            (true, true) => ambiguity(side, start, o, c, stop.unwrap(), limit.unwrap(), &spec.ambiguity_mode,
                                      intrabar_entry.then_some(p.entry_kind)),
            (true, false) => Some((stop.unwrap(), "stop")),
            (false, true) => Some((limit.unwrap(), "limit")),
            _ => None,
        };
        let Some((mut raw, kind)) = hit else { continue };
        let trigger = raw;
        let qty = if kind == "stop" { stop_qty } else { limit_qty };
        if qty <= 0.0 { continue; }
        if reaches(kind, -side, start, raw) { raw = start; }
        // a gap fill at the open is an open-route fill: its cost formulas read the previous bar. After an entry inside the
        // bar the open is past: an exit at the same price is an intraday fill
        let at_open = !intrabar_entry && o.is_finite() && raw == o;
        let cost_bar = if at_open { cx.bar_before(si, j, i).or(Some(i)) } else { Some(i) };
        let route = if kind == "stop" { STOP_COST } else { LIMIT_COST };
        // A held stop gapping through its level at the open uses the generic Slippage under imported Compounded
        // metadata ([PY] D:11893-11897); an entry-bar exit keeps its slot.
        let slot = if spec.rt_compounded_metadata && kind == "stop" && !entry_bar && at_open && raw as f32 != trigger as f32 { GENERIC_SLIP }
            else { route_slot(-side, kind, if at_open { 0 } else { 1 }, raw, trigger) };
        let px = cx.exec_price_at(si, j, cost_bar, Some(i), raw, raw, true, route, slot, pos)?;
        let bars = cx.bars_held(&p, si, j, t);
        let shares_before = pos[k].as_ref().map_or(0.0, |q| q.shares);
        close(cx, pos, k, t, Some(i), raw, px, Quote(cost_bar, Some(i), route, slot), kind, if at_open { "open" } else { "intraday" },
              bars, qty, trades, cash, realized, cum_comm)?;
        if pos[k].is_none() {
            exited_this_bar[k] = true;
            exited.push(k);
            any = true;
        } else if (st.daily || st.clock_id.is_some()) && qty < 1.0
                && pos[k].as_ref().is_some_and(|q| q.shares != shares_before) {
            // A scheduled partial stop/limit that filled fills once per owner period, on every clock whose levels are
            // frozen per period in set_levels ([PY] driver.py _eval_intrabar_exits, RealTest); a touch the volume gate
            // blocked keeps its level
            let p = pos.get_mut(k).unwrap();
            if kind == "stop" { p.levels.0 = None; } else { p.levels.1 = None; }
        }
    }
    Ok(any)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantity_floor_keeps_decimal_grid_values_and_repeated_rounding() {
        for (value, step, expected) in [(0.3, 0.1, 0.3), (0.6, 0.2, 0.6),
            (3.7, 0.1, 3.7), (0.73, 0.25, 0.5), (2.5, 0.10000000149011612, 2.400000035762787)] {
            let rounded = floor_quantity(value, step).unwrap();
            assert_eq!(rounded, expected);
            assert_eq!(floor_quantity(rounded, step).unwrap(), rounded);
            assert!(rounded <= value);
        }
    }

    /// round_step before its binary fast path (2026-11-16): the decimal test on every input.
    fn round_step_reference(x: f64, step: f64) -> Result<f64, String> {
        if !(step.is_finite() && step > 0.0) || !x.is_finite() || x == 0.0 { return Ok(x); }
        let (mut numerator, x_exponent) = decimal_parts(x)?;
        let (step_coefficient, step_exponent) = decimal_parts(step)?;
        let mut denominator = step_coefficient;
        let exponent = x_exponent - step_exponent;
        let scale = 10u128.checked_pow(exponent.unsigned_abs()).ok_or("PriceRound decimal scale overflow")?;
        if exponent >= 0 { numerator = numerator.checked_mul(scale).ok_or("PriceRound decimal scale overflow")?; }
        else { denominator = denominator.checked_mul(scale).ok_or("PriceRound decimal scale overflow")?; }
        let twice = numerator.checked_mul(2).ok_or("PriceRound decimal ratio overflow")?;
        if twice % denominator != 0 || (twice / denominator) % 2 == 0 { return Ok((x / step).round_ties_even() * step); }
        let interval = (twice / denominator) / 2 + 1;
        let product = interval.checked_mul(step_coefficient).ok_or("PriceRound decimal product overflow")?;
        let rounded = format!("{product}e{step_exponent}").parse::<f64>().map_err(|_| "representation")?;
        Ok(rounded.copysign(x))
    }

    #[test]
    fn price_round_fast_path_matches_the_decimal_reference_bitwise() {
        let mut seed = 99u64;
        let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            (seed >> 11) as f64 / (1u64 << 53) as f64 };
        let steps = [0.01, 0.0001, 0.00001, 1e-6, 1e-8, 0.1, 0.5, 0.25, 1.0, 5.0, 0.001, 0.005, 0.0005, 1e-7,
                     0.10000000149011612, 3e-5];
        let mut checked = 0;
        for &step in &steps {
            for _ in 0..20_000 {
                let magnitude = 10f64.powf(next() * 14.0 - 7.0);
                let mut cases = vec![magnitude, -magnitude, (magnitude / step).round() * step];
                // exact decimal half intervals and their neighbours
                let k = (next() * 1e6).floor();
                let half: f64 = format!("{}", (k + 0.5) * step).parse().unwrap();
                cases.extend([half, -half, f64::from_bits(half.to_bits() + 1), f64::from_bits(half.to_bits() - 1)]);
                if let Ok(text) = format!("{:e}", step).parse::<f64>() { cases.push(text * (k + 0.5)); }
                for x in cases {
                    let (a, b) = (round_step(x, step), round_step_reference(x, step));
                    match (a, b) {
                        (Ok(a), Ok(b)) => assert_eq!(a.to_bits(), b.to_bits(), "x={x:e} step={step:e}"),
                        (Err(a), Err(b)) => assert_eq!(a, b),
                        (a, b) => panic!("x={x:e} step={step:e}: {a:?} vs {b:?}"),
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 1_000_000);
        for (x, step) in [(1e30, 1e-30), (1e15, 1e-3)] {
            assert_eq!(round_step(x, step), round_step_reference(x, step));
        }
    }

    #[test]
    fn price_round_far_from_its_step_needs_no_decimal_room() {
        // values of [PY] round_price_nearest_step (Decimal, 50 digits)
        for (x, step, expected) in [(1.2345678901234567e-25, 1.2345678901234567, 0.0), (5e-324, 0.01, 0.0),
            (1.2345678901234567e-9, 1e10, 0.0), (4.9999999999999e-30, 1e-8, 0.0), (1e30, 1e-8, 1e30),
            (3.3333333333333335e25, 1e-5, 3.3333333333333335e25), (1.2345678901234567e22, 1e-17, 1.2345678901234567e22)] {
            assert_eq!(round_step(x, step).unwrap(), expected, "x={x:e} step={step:e}");
            assert_eq!(round_step(-x, step).unwrap(), -expected);
        }
        assert!(round_step(1.7e308, 0.01).is_err());
    }

    #[test]
    fn price_round_matches_python_decimal_ties_and_binary_products() {
        for (price, step, expected) in [(0.15, 0.1, 0.2), (0.02005, 0.0001, 0.0201),
            (0.020050000000000002, 0.0001, 0.02), (0.3, 0.1, 0.30000000000000004),
            (60489.45, 0.1, 60489.5)] {
            assert_eq!(round_step(price, step).unwrap().to_bits(), f64::to_bits(expected));
            assert_eq!(round_step(-price, step).unwrap().to_bits(), f64::to_bits(-expected));
        }
        for step in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(round_step(0.15, step).unwrap(), 0.15);
        }
        assert!(round_step(f64::NAN, 0.1).unwrap().is_nan());
        assert_eq!(round_step(f64::INFINITY, 0.1).unwrap(), f64::INFINITY);
        assert!(round_step(1e30, 1e-30).unwrap_err().contains("scale overflow"));
    }

    #[test]
    fn quantity_round_far_from_its_step_needs_no_decimal_room() {
        // [zero, up, nearest] of [PY] step_rounding._round_exact (exact integers)
        for (value, step, expected) in [(1.2345678901234567e-9, 1.2345678901234567e13, [0.0, 1.2345678901234567e13, 0.0]),
            (5e-324, 0.01, [0.0, 0.01, 0.0]), (1.2345678901234567e25, 1.2345678901234567e-3, [1.2345678901234567e25; 3]),
            (1e30, 1e-8, [1e30; 3]), (9.87e22, 0.1234000027179718, [9.87e22; 3])] {
            for (mode, expected) in [QuantityRound::Floor, QuantityRound::Ceil, QuantityRound::Round].into_iter().zip(expected) {
                assert_eq!(quantize_quantity(value, step, mode).unwrap(), expected, "{value:e} {step:e}");
                assert_eq!(quantize_quantity(-value, step, mode).unwrap(), -expected);
            }
        }
    }

    #[test]
    fn account_mark_reduction_matches_numpy_golden_bits() {
        // NumPy 2.2.6 np.add.reduce: lanes, tails, recursive splits, and buffer chunks.
        let values: Vec<f64> = (0..31730u64).map(|i| {
            let word = i.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            f64::from_bits((word & ((1 << 52) - 1)) | ((1000 + i % 40) << 52)
                | (u64::from(i % 3 == 0) << 63))
        }).collect();
        for (n, bits) in [(0, 0u64), (1, 0xbe857b7ef767814f), (7, 0x3ec13dec995b4f68),
                          (8, 0x3ef55079a2a96577), (12, 0x3f42d8392bfafdfe),
                          (128, 0x411227fddfa9960c), (129, 0x411227fddfb95f1e),
                          (8192, 0x4169abb98621b121), (8193, 0x4169ac261a684e56),
                          (31730, 0x4188cd74cc358696)] {
            assert_eq!(numpy_sum(&values[..n]).to_bits(), bits, "{n} marks");
        }
    }

    #[test]
    fn own_order_fractions_sum_in_symbol_order_and_do_not_duplicate_a_cell() {
        assert_eq!(own_order_fraction(&[None, Some(1.0), Some(1e16)], 0, 1.0, 1.0), 10000000000000002.0);
        let separate = own_order_fraction(&[Some(1.0), None, Some(1.0)], 1, 1.0, 10.0);
        assert_eq!(separate, 0.1 + 0.1 + 0.1);
        assert_ne!(separate, 3.0 / 10.0);
        assert_eq!(own_order_fraction(&[Some(2.0), Some(4.0)], 1, 100.0, 10.0), 2.0 / 10.0 + 4.0 / 10.0);
        assert_eq!(own_order_fraction(&[None, None], 1, -2.0, 10.0), -0.2);
        for equity in [0.0, f64::NAN, f64::INFINITY] {
            assert_eq!(own_order_fraction(&[Some(2.0)], 0, 100.0, equity), 0.0);
        }
    }

    #[test]
    fn cap_ties_pass_within_the_cap_s_magnitude_times_1e9() {
        assert!(!cap_breached_above(0.3 * 2.0, 0.6));
        assert!(!cap_breached_above(100.0 * (1.0 + 0.5e-9), 100.0));
        assert!(cap_breached_above(100.0 * (1.0 + 2e-9), 100.0));
        assert!(!cap_breached_above(-100.0 * (1.0 - 0.5e-9), -100.0));
        assert!(cap_breached_above(-100.0 * (1.0 - 2e-9), -100.0));
        assert!(!cap_breached_below(-100.0 * (1.0 + 0.5e-9), -100.0));
        assert!(cap_breached_below(-100.0 * (1.0 + 2e-9), -100.0));
        assert!(!cap_breached_below(100.0 * (1.0 - 0.5e-9), 100.0));
        assert!(cap_breached_below(100.0 * (1.0 - 2e-9), 100.0));
        assert!(!cap_breached_above(1.0, f64::NAN) && !cap_breached_below(1.0, f64::NAN));
    }

    #[test]
    fn route_slots_follow_python_route_slippage_slot() {
        // intraday touches keep the order's slot; fills through the level at the open take the open slot
        assert_eq!(route_slot(1.0, "limit", 1, 99.0, 99.0), LIMIT_COST);
        assert_eq!(route_slot(-1.0, "stop", 1, 50.0, 50.0), STOP_COST);
        assert_eq!(route_slot(1.0, "limit", 0, 98.0, 99.0), OPEN_COST);
        assert_eq!(route_slot(-1.0, "stop", 2, 48.0, 50.0), CLOSE_COST);
        // exactly at the level at the open: buy stops and sell limits keep their slot
        assert_eq!(route_slot(1.0, "stop", 0, 50.0, 50.0), STOP_COST);
        assert_eq!(route_slot(-1.0, "limit", 0, 50.0, 50.0), LIMIT_COST);
        assert_eq!(route_slot(1.0, "limit", 0, 50.0, 50.0), OPEN_COST);
        // a cent price as the data stores it
        assert_eq!(route_slot(-1.0, "limit", 0, f64::from(9.79f32), 9.79), LIMIT_COST);
        assert_eq!(route_slot(1.0, "stop", 0, f64::from(9.79f32), 9.79), STOP_COST);
        assert_eq!(route_slot(1.0, "market", 2, 1.0, 1.0), CLOSE_COST);
        assert_eq!(route_slot(1.0, "market", 0, 1.0, 1.0), OPEN_COST);
    }

    #[test]
    fn a_level_is_reached_at_the_price_it_is_stored_as_and_not_one_step_before() {
        for cents in 1..20_000u32 {
            let level = f64::from(cents) / 100.0;
            let stored = level as f32;
            for (kind, side) in [("stop", 1.0), ("stop", -1.0), ("limit", 1.0), ("limit", -1.0)] {
                let above = (kind == "stop") == (side > 0.0);
                let before = f32::from_bits(if above { stored.to_bits() - 1 } else { stored.to_bits() + 1 });
                let beyond = f32::from_bits(if above { stored.to_bits() + 1 } else { stored.to_bits() - 1 });
                assert!(reaches(kind, side, f64::from(stored), level), "{kind} {side} {level}");
                assert!(reaches(kind, side, f64::from(beyond), level), "{kind} {side} {level}");
                assert!(!reaches(kind, side, f64::from(before), level), "{kind} {side} {level}");
            }
        }
        assert!(!reaches("stop", 1.0, f64::NAN, 1.0) && !reaches("stop", 1.0, 1.0, f64::NAN));
    }
}

#[cfg(test)]
mod sparse_sum_tests {
    use super::*;

    #[test]
    fn sparse_numpy_sum_equals_the_dense_sum_bit_for_bit() {
        let mut seed = 7u64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for &len in &[1usize, 7, 8, 127, 128, 129, 1000, 8192, 8193, 31730, 50000] {
            for &fill in &[1usize, 3, 50, 400] {
                let mut dense = vec![0.0f64; len];
                let mut items = Vec::new();
                for _ in 0..fill.min(len) {
                    let k = (next() as usize) % len;
                    dense[k] = ((next() % 2_000_000) as f64 - 1_000_000.0) * 1.37e3 / 7.0;
                }
                for (k, &v) in dense.iter().enumerate() {
                    if v != 0.0 { items.push((k, v)); }
                }
                assert_eq!(numpy_sum_sparse(len, &items).to_bits(), numpy_sum(&dense).to_bits(), "len {len} fill {fill}");
            }
        }
    }

    #[test]
    fn cand_vals_lossless_compression_preserves_exact_bits() {
        // Constant column (including all-NaN) collapses to 0 bytes.
        let c_nan = CandVals::from_vec(vec![f64::NAN; 5]);
        assert_eq!(c_nan.bytes(), 0);
        assert!(c_nan.at(3).is_nan());

        let c_const = CandVals::from_vec(vec![42.5; 4]);
        assert_eq!(c_const.bytes(), 0);
        assert_eq!(c_const.at(2), 42.5);

        // Exact float32 values (including -0.0, +0.0, NaN, inf) compress to 4 bytes/elem bit-exact.
        let f32_vals = vec![0.0, -0.0, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, (0.035157f32) as f64];
        let c_f32 = CandVals::from_vec(f32_vals.clone());
        assert_eq!(c_f32.bytes(), f32_vals.len() * 4);
        for (i, &want) in f32_vals.iter().enumerate() {
            let got = c_f32.at(i);
            assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()));
        }

        // Any value that would lose precision in f32 keeps full f64 bit-exact.
        let f64_vals = vec![1.0, 1.000_000_000_123_456, f64::NAN];
        let c_f64 = CandVals::from_vec(f64_vals.clone());
        assert_eq!(c_f64.bytes(), f64_vals.len() * 8);
        assert_eq!(c_f64.at(1).to_bits(), f64_vals[1].to_bits());
    }
}
