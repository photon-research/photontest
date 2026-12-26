//! Scalar evaluation of formulas that read the position or portfolio, at an event (spec 3.4). Static children are
//! read from the symbol's precomputed columns at the event's bar (`None` bar = the symbol has no bar there: NaN).

use crate::ir::{Clock, Op, PosVar, Program};

/// What a position formula can read at its event.
#[derive(Debug, Clone, Copy, Default)]
pub struct PosCtx {
    pub bars_held: f64,
    pub fill_price: f64,
    pub shares: f64,
    pub position_shares: f64,
    pub fill_value: f64,
    pub is_exit: f64,
    pub side: f64,
    /// Candidate-inclusive live net exposure at allocation.
    pub portfolio_netexp: f64,
    /// The bar's opening book over the decision-cap equity (entry formulas): long, short (negative), gross.
    pub portfolio_longexp: f64,
    pub portfolio_shortexp: f64,
    pub portfolio_grossexp: f64,
    /// The strategy's working entry orders.
    pub portfolio_pending: f64,
    /// The current strategy's active positions (or the caller's group view).
    pub portfolio_poscount: f64,
    /// Own orders accepted in this allocation pass plus the candidate, over sizing equity.
    /// Absent outside allocation SetupSkip: other event views are not implemented.
    pub own_order_fraction: Option<f64>,
    /// Sum of the extracted commission source over completed owner rows.
    pub commission_lifetime_sum: f64,
    pub statistics: [f64; crate::stats::COUNT],
    pub exit_num: f64,
    pub fill_qty: f64,
    pub entry_date: f64,
    pub bar_date: f64,
    pub portfolio_equity: f64,
    pub portfolio_cash: f64,
    pub symbol_longs: f64,
    pub symbol_shorts: f64,
    /// Aggregate items: the position's or order's fill fraction and its strategy's number.
    pub fill_fraction: f64,
    pub strat_num: f64,
    /// The statistics scope an Extern(@...) set: None = the evaluating strategy, Some(usize::MAX) = the account
    /// (Combined), Some(o) = strategy o. Statistics read periods back use it.
    pub stat_scope: Option<usize>,
    /// A StatsGroup of more than one strategy whose own equity statistics an Extern(@group, ...) reads.
    pub stat_group: Option<usize>,
    /// The position's since-entry watermarks (high, low, close high, close low) the formula sees; NaN without one.
    pub since_entry: SinceEntry,
    /// The trade's MAE and MFE (signed fractions of the execution fill); 0 without track_excursions.
    pub excursions: [f64; 2],
    /// E3b: PrevExitStop and PrevExitLimit in the formula bar's units (NaN before the first level).
    pub prev_exit: [f64; 2],
    /// E3b: the unrealized P&L and return at the formula bar's close.
    pub unrealized: [f64; 2],
    /// E3b: the strategy's own equity at the formula bar's close.
    pub own_equity: f64,
    /// W4.5: the account's equity at the formula bar's close (AccountEquity).
    pub account_equity: f64,
    /// The strategy's mark-to-market at the formula bar's close (S.M2M).
    pub strategy_m2m: f64,
    /// E3b: the strategy's long, short and total notionals at the last completed bar.
    pub invested: [f64; 3],
    /// W18 AtEntry: the position's entry decision bar (local base index); None without a position.
    pub entry_bar: Option<usize>,
    /// W18 BarsSinceEntry (0) / BarsSinceExit (1): the strategy's last entry fill and exit fill on the symbol (local
    /// base index); None before the first.
    pub last_fill: [[Option<usize>; 2]; 2],
}

/// The since-entry watermarks: high, low, close high, close low ([PY] state.high_since_entry, ...).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinceEntry(pub [f64; 4]);

impl Default for SinceEntry {
    fn default() -> Self { SinceEntry([f64::NAN; 4]) }
}

fn truth(x: f64) -> f64 {
    if x.is_nan() { f64::NAN } else if x != 0.0 { 1.0 } else { 0.0 }
}

/// What an event formula sees beyond its own position: other strategies' positions on the same symbol
/// (`Extern(@x, ...)`), the book's aggregates (`PositionSum`/`OrderSum`) and, inside an aggregate item,
/// the evaluating symbol (`This`).
pub trait Env {
    fn extern_at(&self, _name: &str) -> Result<Option<PosCtx>, String> { Ok(None) }
    fn aggregate(&self, _id: usize, _ctx: &PosCtx) -> Result<f64, String> {
        Err("PositionSum/OrderSum are not available in this formula".into())
    }
    fn this(&self, _id: usize) -> Result<f64, String> {
        Err("This() is available only inside a PositionSum/OrderSum item".into())
    }
    /// `x[bars]` over a book total: `x` on the book at the close `bars` bars before the formula bar.
    fn book_offset(&self, _x: usize, bars: usize, _ctx: &PosCtx) -> Result<f64, String> {
        Err(format!("Offset({bars}) over a position or portfolio value is not supported yet"))
    }
    /// `StdDev(S.NetPct, bars)`: the volatility of the scope's equity over the last completed rows.
    fn netpct_stddev(&self, bars: usize, _ctx: &PosCtx) -> Result<f64, String> {
        Err(format!("StdDev(S.NetPct, {bars}) is not available in this formula"))
    }
    /// C55: a closed trade's field (`item`: the TradeStat item's trade, else the slot's last closed trade).
    fn trade_field(&self, _field: u8, _item: bool) -> Result<f64, String> {
        Err("closed-trade values are not available in this formula".into())
    }
    /// C55: `TradeStat*(item[, count[, symbol]])` node `id` over the strategy's closed trades.
    fn tradestat(&self, _id: usize) -> Result<f64, String> {
        Err("TradeStat is not available in this formula".into())
    }
    /// The test grid row of the symbol's first base bar (a window helper's start-up reads the grid row).
    fn first_row(&self) -> Option<usize> { None }
    /// The symbol's own bars on the base clock, when it has a hole between its first and last bar.
    fn own_rows(&self) -> Option<&crate::own::OwnRows> { None }
}

/// C55: the closed-trade fields formulas read (`Op::TradeField` codes): Profit, NetPct, Bars (also BarsHeld),
/// PriceIn, PriceOut, QtyIn, QtyOut, Side, CommIn, CommOut, DateIn, DateOut ([PY] core/exprs.py `_trade_field`);
/// DateIn/DateOut are the entry/exit row's yyyymmdd date (row 44).
pub const TRADE_FIELDS: usize = 12;

/// [PY] `_trade_field`: an absent record or a NaN value reads the alias default (NaN for the prices and dates).
pub fn trade_field_value(record: Option<&[f64; TRADE_FIELDS]>, field: u8) -> f64 {
    let default = if matches!(field, 3 | 4 | 10 | 11) { f64::NAN } else { 0.0 };
    match record.map(|r| r[field as usize]) { Some(v) if !v.is_nan() => v, _ => default }
}

pub struct NoEnv;
impl Env for NoEnv {}

/// A static column the bar loop reads on the base clock: base-clock values, or a coarser clock's own values read
/// through each base row's visible index (negative: none, NaN), exactly as expanding them to base rows would.
/// Columns are stored in the narrowest exact representation: constant (0 B), borrowed (0 B), boolean 0/1/NaN (1 B),
/// exact float32 (4 B), or float64 (8 B).
#[derive(Debug, Clone)]
pub enum Kept<'a> {
    Const(f64, usize),
    Borrowed(&'a [f64]),
    Borrowed32(&'a [f32]),
    Bool(Box<[u8]>),
    Base(Box<[f64]>),
    Base32(Box<[f32]>),
    MappedConst(f64, &'a [i32]),
    MappedBool(Box<[u8]>, &'a [i32]),
    Mapped(Box<[f64]>, &'a [i32]),
    Mapped32(Box<[f32]>, &'a [i32]),
}

const BOOL_DECODE: [f64; 3] = [0.0, 1.0, f64::NAN];

enum ColumnKind {
    Const(f64),
    Bool,
    F32,
    F64,
}

fn classify(values: &[f64]) -> ColumnKind {
    let Some(&first) = values.first() else { return ColumnKind::Const(f64::NAN); };
    let first_nan = first.is_nan();
    let first_bits = first.to_bits();
    let zero_bits = 0.0f64.to_bits();
    let one_bits = 1.0f64.to_bits();
    let mut all_same = true;
    let mut all_bool = true;
    let mut all_f32 = true;
    for &v in values {
        let nan = v.is_nan();
        let bits = v.to_bits();
        if all_same && !(if first_nan { nan } else { bits == first_bits }) {
            all_same = false;
        }
        if all_bool && !(nan || bits == zero_bits || bits == one_bits) {
            all_bool = false;
        }
        if all_f32 && !(nan || (v as f32) as f64 == v) {
            all_f32 = false;
        }
        if !all_same && !all_bool && !all_f32 {
            return ColumnKind::F64;
        }
    }
    if all_same { ColumnKind::Const(if first_nan { f64::NAN } else { first }) }
    else if all_bool { ColumnKind::Bool }
    else if all_f32 { ColumnKind::F32 }
    else { ColumnKind::F64 }
}

#[inline]
fn encode_bool(values: &[f64]) -> Box<[u8]> {
    values.iter().map(|&v| if v.is_nan() { 2u8 } else if v != 0.0 { 1u8 } else { 0u8 }).collect::<Vec<_>>().into_boxed_slice()
}

impl<'a> Kept<'a> {
    pub fn borrowed(values: &'a [f64]) -> Kept<'a> {
        if let Some(&first) = values.first() {
            let first_nan = first.is_nan();
            let first_bits = first.to_bits();
            if values.iter().all(|&v| if first_nan { v.is_nan() } else { v.to_bits() == first_bits }) {
                return Kept::Const(if first_nan { f64::NAN } else { first }, values.len());
            }
        } else {
            return Kept::Const(f64::NAN, 0);
        }
        Kept::Borrowed(values)
    }
    pub fn borrowed32(values: &'a [f32]) -> Kept<'a> {
        if let Some(&first) = values.first() {
            let first_nan = first.is_nan();
            let first_bits = first.to_bits();
            if values.iter().all(|&v| if first_nan { v.is_nan() } else { v.to_bits() == first_bits }) {
                return Kept::Const(if first_nan { f64::NAN } else { first as f64 }, values.len());
            }
        } else {
            return Kept::Const(f64::NAN, 0);
        }
        Kept::Borrowed32(values)
    }
    pub fn base(values: Vec<f64>) -> Kept<'a> {
        match classify(&values) {
            ColumnKind::Const(v) => Kept::Const(v, values.len()),
            ColumnKind::Bool => Kept::Bool(encode_bool(&values)),
            ColumnKind::F32 => Kept::Base32(values.iter().map(|&v| v as f32).collect::<Vec<_>>().into_boxed_slice()),
            ColumnKind::F64 => Kept::Base(values.into_boxed_slice()),
        }
    }
    pub fn from_base_slice(values: &[f64]) -> Kept<'a> {
        match classify(values) {
            ColumnKind::Const(v) => Kept::Const(v, values.len()),
            ColumnKind::Bool => Kept::Bool(encode_bool(values)),
            ColumnKind::F32 => Kept::Base32(values.iter().map(|&v| v as f32).collect::<Vec<_>>().into_boxed_slice()),
            ColumnKind::F64 => Kept::Base(values.to_vec().into_boxed_slice()),
        }
    }
    pub fn mapped(values: Vec<f64>, map: &'a [i32]) -> Kept<'a> {
        match classify(&values) {
            ColumnKind::Const(v) => if v.is_nan() { Kept::Const(f64::NAN, map.len()) } else { Kept::MappedConst(v, map) },
            ColumnKind::Bool => Kept::MappedBool(encode_bool(&values), map),
            ColumnKind::F32 => Kept::Mapped32(values.iter().map(|&v| v as f32).collect::<Vec<_>>().into_boxed_slice(), map),
            ColumnKind::F64 => Kept::Mapped(values.into_boxed_slice(), map),
        }
    }
    pub fn from_mapped_slice(values: &[f64], map: &'a [i32]) -> Kept<'a> {
        match classify(values) {
            ColumnKind::Const(v) => if v.is_nan() { Kept::Const(f64::NAN, map.len()) } else { Kept::MappedConst(v, map) },
            ColumnKind::Bool => Kept::MappedBool(encode_bool(values), map),
            ColumnKind::F32 => Kept::Mapped32(values.iter().map(|&v| v as f32).collect::<Vec<_>>().into_boxed_slice(), map),
            ColumnKind::F64 => Kept::Mapped(values.to_vec().into_boxed_slice(), map),
        }
    }
    #[inline]
    pub fn at(&self, bar: usize) -> f64 {
        match self {
            Kept::Const(v, _) => *v,
            Kept::Borrowed(values) => values[bar],
            Kept::Borrowed32(values) => values[bar] as f64,
            Kept::Bool(values) => BOOL_DECODE[values[bar] as usize],
            Kept::Base(values) => values[bar],
            Kept::Base32(values) => values[bar] as f64,
            Kept::MappedConst(v, map) => if map[bar] >= 0 { *v } else { f64::NAN },
            Kept::MappedBool(values, map) => { let d = map[bar]; if d >= 0 { BOOL_DECODE[values[d as usize] as usize] } else { f64::NAN } }
            Kept::Mapped(values, map) => { let d = map[bar]; if d >= 0 { values[d as usize] } else { f64::NAN } }
            Kept::Mapped32(values, map) => { let d = map[bar]; if d >= 0 { values[d as usize] as f64 } else { f64::NAN } }
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Kept::Const(_, len) => *len,
            Kept::Borrowed(values) => values.len(),
            Kept::Borrowed32(values) => values.len(),
            Kept::Bool(values) => values.len(),
            Kept::Base(values) => values.len(),
            Kept::Base32(values) => values.len(),
            Kept::MappedConst(_, map) | Kept::MappedBool(_, map) | Kept::Mapped(_, map) | Kept::Mapped32(_, map) => map.len(),
        }
    }
    /// The bytes its values take.
    pub fn bytes(&self) -> usize {
        match self {
            Kept::Const(_, _) | Kept::Borrowed(_) | Kept::Borrowed32(_) | Kept::MappedConst(_, _) => 0,
            Kept::Bool(values) | Kept::MappedBool(values, _) => values.len(),
            Kept::Base(values) | Kept::Mapped(values, _) => 8 * values.len(),
            Kept::Base32(values) | Kept::Mapped32(values, _) => 4 * values.len(),
        }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn iter(&self) -> impl Iterator<Item = f64> + '_ { (0..self.len()).map(|bar| self.at(bar)) }
}

/// A symbol's kept static columns, found by node id via a shared compact slot map (O(1) lookup without
/// allocating `max_node_id + 1` empty `Option<Kept>` slots per symbol).
#[derive(Debug, Default)]
pub struct KeptColumns<'a> {
    slots: Vec<Option<Kept<'a>>>,
    map: Option<std::sync::Arc<[u16]>>,
}

impl<'a> KeptColumns<'a> {
    pub fn build_map(needed: &[usize]) -> Option<std::sync::Arc<[u16]>> {
        if needed.is_empty() || needed.len() >= u16::MAX as usize {
            return None;
        }
        let max_id = needed.iter().copied().max().unwrap_or(0);
        let mut map = vec![u16::MAX; max_id + 1];
        for (slot, &id) in needed.iter().enumerate() {
            map[id] = slot as u16;
        }
        Some(std::sync::Arc::from(map))
    }
    pub fn with_map(map: Option<std::sync::Arc<[u16]>>, needed_len: usize, fallback_nodes: usize) -> Self {
        let len = if map.is_some() { needed_len } else { fallback_nodes };
        KeptColumns { slots: (0..len).map(|_| None).collect(), map }
    }
    pub fn with_nodes(nodes: usize) -> Self {
        KeptColumns { slots: (0..nodes).map(|_| None).collect(), map: None }
    }
    pub fn insert(&mut self, id: usize, column: Kept<'a>) {
        let slot = match &self.map {
            Some(map) => {
                let s = map.get(id).copied().unwrap_or(u16::MAX);
                debug_assert!(s != u16::MAX, "node id {id} absent from compact KeptColumns map");
                s as usize
            }
            None => id,
        };
        if slot >= self.slots.len() { self.slots.resize_with(slot + 1, || None); }
        self.slots[slot] = Some(column);
    }
    #[inline]
    pub fn get(&self, id: &usize) -> Option<&Kept<'a>> {
        let slot = match &self.map {
            Some(map) => {
                let s = *map.get(*id)?;
                if s == u16::MAX { return None; }
                s as usize
            }
            None => *id,
        };
        self.slots.get(slot).and_then(Option::as_ref)
    }
    pub fn values(&self) -> impl Iterator<Item = &Kept<'a>> {
        self.slots.iter().flatten()
    }
}

impl<'a> std::ops::Index<&usize> for KeptColumns<'a> {
    type Output = Kept<'a>;
    fn index(&self, id: &usize) -> &Kept<'a> {
        self.get(id).expect("static column was not kept")
    }
}

impl<'a> FromIterator<(usize, Kept<'a>)> for KeptColumns<'a> {
    fn from_iter<I: IntoIterator<Item = (usize, Kept<'a>)>>(items: I) -> Self {
        let mut columns = KeptColumns::default();
        for (id, column) in items { columns.insert(id, column); }
        columns
    }
}

pub fn eval(
    program: &Program,
    cols: &KeptColumns<'_>,
    id: usize,
    bar: Option<usize>,
    ctx: &PosCtx,
) -> Result<f64, String> {
    eval_with(program, cols, id, bar, ctx, &NoEnv)
}

pub fn eval_with(
    program: &Program,
    cols: &KeptColumns<'_>,
    id: usize,
    bar: Option<usize>,
    ctx: &PosCtx,
    env: &dyn Env,
) -> Result<f64, String> {
    let node = &program.nodes[id];
    if let Op::Const(v) = node.op {
        return Ok(v);
    }
    if !node.position && !node.portfolio {
        let col = cols.get(&id).ok_or_else(|| format!("static node {id} was not prepared"))?;
        return Ok(bar.map_or(f64::NAN, |b| col.at(b)));
    }
    let a = |k: usize| eval_with(program, cols, node.args[k], bar, ctx, env);
    Ok(match &node.op {
        Op::Position(v) => match v {
            PosVar::BarsHeld => ctx.bars_held,
            PosVar::FillPrice => ctx.fill_price,
            PosVar::Shares => ctx.shares,
            PosVar::PositionShares => ctx.position_shares,
            PosVar::FillValue => ctx.fill_value,
            PosVar::IsExit => ctx.is_exit,
            PosVar::Side => ctx.side,
            PosVar::CommissionLifetimeSum => ctx.commission_lifetime_sum,
            PosVar::ExitNum => ctx.exit_num,
            PosVar::FillQty => ctx.fill_qty,
            PosVar::EntryDate => ctx.entry_date,
            PosVar::BarDate => ctx.bar_date,
            PosVar::FillFraction => ctx.fill_fraction,
            PosVar::StratNum => ctx.strat_num,
            PosVar::SinceEntry(k) => ctx.since_entry.0[*k],
            PosVar::Excursion(k) => ctx.excursions[*k],
            PosVar::PrevExit(k) => ctx.prev_exit[*k],
            PosVar::Unrealized(k) => ctx.unrealized[*k],
            PosVar::OwnEquity => ctx.own_equity,
            PosVar::AccountEquity => ctx.account_equity,
            PosVar::StrategyM2M => ctx.strategy_m2m,
            PosVar::Invested(k) => ctx.invested[*k],
            PosVar::SinceFill(k) => match (ctx.last_fill[*k].into_iter().flatten().find(|&f| bar.is_some_and(|b| f <= b)), bar) {
                // the symbol's own bars from the latest fill on or before the formula bar (0 on the fill bar); a fill
                // after the formula bar (later on the row being traded) is not seen: as of the formula bar
                (Some(fill), Some(b)) => match env.own_rows() {
                    Some(own) => own.bars_between(fill, b) as f64,
                    None => (b - fill) as f64,
                },
                _ => f64::NAN,
            },
        },
        Op::PortfolioNetExp => ctx.portfolio_netexp,
        Op::PortfolioPosCount => ctx.portfolio_poscount,
        Op::PortfolioLongExp => ctx.portfolio_longexp,
        Op::PortfolioShortExp => ctx.portfolio_shortexp,
        Op::PortfolioGrossExp => ctx.portfolio_grossexp,
        Op::PortfolioPendingCount => ctx.portfolio_pending,
        Op::PortfolioEquity => ctx.portfolio_equity,
        Op::PortfolioCash => ctx.portfolio_cash,
        Op::PortfolioSymbolSideCount(side) => if *side > 0.0 { ctx.symbol_longs } else { ctx.symbol_shorts },
        // a series (S.Equity / S.Alloc) has no value at the event: lowering reads it only periods back
        Op::PortfolioStat(stat) => ctx.statistics.get(*stat as usize).copied().unwrap_or(f64::NAN),
        Op::NetPctStdDev(bars) => env.netpct_stddev(*bars, ctx)?,
        Op::CalendarDays => crate::eval::calendar_days(a(0)?, a(1)?)?,
        Op::PortfolioOwnOrderFraction => ctx.own_order_fraction
            .ok_or("own order fraction is supported only in allocation SetupSkip")?,
        Op::DynamicOffset => {
            let source = &program.nodes[node.args[0]];
            if source.position || source.portfolio || node.clock != Clock::Base || source.clock != Clock::Base {
                return Err("runtime offsets require a static base-clock source".into());
            }
            let count = a(1)?;
            let target = match env.own_rows() {
                Some(own) => own.offset_bar(bar, count)?,
                None => crate::eval::offset_bar(bar, count)?,
            };
            eval_with(program, cols, node.args[0], target, ctx, env)?
        }
        Op::Offset(0) => a(0)?,
        Op::Offset(bars) => env.book_offset(node.args[0], *bars, ctx)?,
        Op::ExternAt(name) => match env.extern_at(name)? {
            Some(other) => eval_with(program, cols, node.args[0], bar, &other, env)?,
            None => 0.0,
        },
        Op::Aggregate { .. } => env.aggregate(id, ctx)?,
        Op::This => env.this(node.args[0])?,
        Op::TradeField { field, item } => env.trade_field(*field, *item)?,
        Op::TradeStat { .. } => env.tradestat(id)?,
        Op::AtEntry => {
            // W18: the static x on the bar the entry was decided (each position its own); never a later bar
            let source = &program.nodes[node.args[0]];
            if source.position || source.portfolio || source.clock != Clock::Base {
                return Err("AtEntry() requires a static base-clock value".into());
            }
            match ctx.entry_bar {
                Some(entry) if bar.is_none_or(|b| entry <= b) => eval_with(program, cols, node.args[0], Some(entry), ctx, env)?,
                _ => f64::NAN,
            }
        }
        Op::Add => a(0)? + a(1)?,
        Op::Sub => a(0)? - a(1)?,
        Op::Mul => a(0)? * a(1)?,
        Op::Pow => a(0)?.powf(a(1)?),
        Op::Mod => crate::eval::modulo(a(0)?, a(1)?),
        Op::Remainder => a(0)? % a(1)?,
        Op::FloorDiv => {
            let (x, y) = (a(0)?, a(1)?);
            // Scalar expr_eval uses math.floor; preserve its error for NaN/inf.
            if y == 0.0 { f64::NAN } else {
                let quotient = x / y;
                if !quotient.is_finite() {
                    return Err("runtime floor division requires a finite quotient".into());
                }
                quotient.floor()
            }
        }
        Op::Div => {
            let (x, y) = (a(0)?, a(1)?);
            if y == 0.0 { 0.0 } else { x / y }
        }
        Op::And => {
            let x = a(0)?;
            if x.is_nan() { f64::NAN } else if x == 0.0 { 0.0 } else { truth(a(1)?) }
        }
        Op::Or => {
            let x = a(0)?;
            if x.is_nan() { f64::NAN } else if x != 0.0 { 1.0 } else { truth(a(1)?) }
        }
        Op::Not => {
            let x = a(0)?;
            if x.is_nan() { f64::NAN } else { (x == 0.0) as i32 as f64 }
        }
        Op::Neg => -a(0)?,
        Op::Abs => a(0)?.abs(),
        Op::Round32 => a(0)? as f32 as f64,
        Op::Math(f) => f.scalar(a(0)?)?,
        Op::Clamp => crate::ir::clamp(a(0)?, a(1)?, a(2)?),
        Op::InSet | Op::Rescale => {
            let values: Vec<f64> = (0..node.args.len()).map(|k| a(k)).collect::<Result<_, _>>()?;
            if matches!(node.op, Op::InSet) { crate::ir::inset(&values) }
            else if values[2] == values[1] { return Err("Rescale requires distinct source bounds".into()); }
            else { crate::ir::rescale(&values) }
        }
        Op::IsNan => a(0)?.is_nan() as i32 as f64,
        Op::NoNan => { let x = a(0)?; if x.is_nan() { if node.args.len() > 1 { a(1)? } else { 0.0 } } else { x } }
        Op::Max | Op::Min => {
            let mut acc = f64::NAN;
            for k in 0..node.args.len() {
                acc = crate::eval::fold_skip(acc, a(k)?, matches!(node.op, Op::Max));
            }
            acc
        }
        Op::RtMax | Op::RtMin => {
            let mut acc = a(0)?;
            for k in 1..node.args.len() {
                acc = crate::eval::fold_propagate(acc, a(k)?, matches!(node.op, Op::RtMax));
            }
            acc
        }
        Op::If => {
            let c = a(0)?;
            if c.is_nan() { f64::NAN } else if c != 0.0 { a(1)? } else { a(2)? }
        }
        op @ (Op::Gt | Op::Lt | Op::Ge | Op::Le | Op::Eq | Op::Ne) => {
            let (x, y) = (a(0)?, a(1)?);
            crate::eval::compare(op, x, y)
        }
        Op::Func(name, options) if crate::window::event_sources(name).is_some() => {
            // R13/R15: eval_scalar's window over the kept source columns, its controls read at the event
            let sources = crate::window::event_sources(name).unwrap();
            let Some(bar) = bar else { return Err(format!("{name}() at a row where the symbol has no bar")) };
            let first_row = env.first_row().ok_or_else(|| format!("{name}() is not available in this formula"))?;
            let mut columns = Vec::with_capacity(sources);
            for &src in &node.args[..sources] {
                let source = &program.nodes[src];
                if source.position || source.portfolio || source.clock != Clock::Base {
                    return Err(format!("{name}() requires a static base-clock source"));
                }
                columns.push(cols.get(&src).ok_or_else(|| format!("static node {src} was not prepared"))?);
            }
            let params: Vec<f64> = (sources..node.args.len()).map(|k| a(k)).collect::<Result<_, _>>()?;
            if let Some(own) = env.own_rows() {
                // a gappy symbol's window runs over its own bars; a row without a bar has no value
                let place = own.place[bar];
                if place < 0 { return Ok(f64::NAN); }
                let readers: Vec<Box<dyn Fn(usize) -> f64 + '_>> = columns.iter()
                    .map(|c| Box::new(move |k: usize| c.at(own.rows[k] as usize)) as Box<dyn Fn(usize) -> f64>).collect();
                let refs: Vec<&dyn Fn(usize) -> f64> = readers.iter().map(|b| b.as_ref()).collect();
                return crate::window::at(name, &refs, &params, place as usize, first_row + bar, options.runtime_window, true);
            }
            let readers: Vec<Box<dyn Fn(usize) -> f64 + '_>> = columns.iter()
                .map(|c| Box::new(move |k: usize| c.at(k)) as Box<dyn Fn(usize) -> f64>).collect();
            let refs: Vec<&dyn Fn(usize) -> f64> = readers.iter().map(|b| b.as_ref()).collect();
            crate::window::at(name, &refs, &params, bar, first_row + bar, options.runtime_window, false)?
        }
        Op::Func(name, _) if name == "round" => a(0)?.round_ties_even(),
        Op::Func(name, _) if name == "rt_round" && (1..=3).contains(&node.args.len()) => {
            // RealTest Round(value[, step[, direction]]) (realtest_math.round_to_step, funcs.rs rt_round)
            let v = a(0)?;
            let step = if node.args.len() > 1 { a(1)? } else { 1.0 };
            let dir = if node.args.len() > 2 { a(2)? } else { 0.0 };
            if !v.is_finite() || !step.is_finite() || step < 0.0 { f64::NAN }
            else if step == 0.0 { v }
            else {
                let mag = v.abs() / step;
                let units = if dir > 0.0 { mag.ceil() } else if dir < 0.0 { mag.floor() } else { (mag + 0.5).floor() };
                (units * step).copysign(v)
            }
        }
        other => return Err(format!("{other:?} over a position or portfolio value is not supported yet")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_offsets_read_static_history_with_python_count_semantics() {
        let program = Program::from_json(r#"{"version":2,"nodes":[
            {"op":"field","args":[],"attr":"C"},
            {"op":"position:bars_held","args":[],"flags":["position"]},
            {"op":"offset","args":[0,1],"flags":["position"]}
        ]}"#).unwrap();
        let cols = KeptColumns::from_iter([(0, Kept::Base(vec![10.0, 20.0, f64::NAN, 40.0].into()))]);
        let mut ctx = PosCtx::default();
        for (count, expected) in [(0.0, 40.0), (1.0, f64::NAN), (2.9, 20.0), (4.0, f64::NAN), (f64::NAN, f64::NAN)] {
            ctx.bars_held = count;
            let actual = eval(&program, &cols, 2, Some(3), &ctx).unwrap();
            assert!(actual == expected || (actual.is_nan() && expected.is_nan()));
        }
        ctx.bars_held = -1.0;
        assert!(eval(&program, &cols, 2, Some(3), &ctx).unwrap_err().contains("lookahead"));
    }

    #[test]
    fn runtime_offsets_refuse_position_history() {
        let program = Program::from_json(r#"{"version":2,"nodes":[
            {"op":"position:fill_price","args":[],"flags":["position"]},
            {"op":"position:bars_held","args":[],"flags":["position"]},
            {"op":"offset","args":[0,1],"flags":["position"]}
        ]}"#).unwrap();
        assert!(eval(&program, &KeptColumns::default(), 2, Some(3), &PosCtx::default())
            .unwrap_err().contains("static base-clock source"));
    }

    #[test]
    fn portfolio_leaves_and_commission_sum_read_event_values() {
        let program = Program::from_json(r#"{"version":2,"nodes":[
            {"op":"portfolio:netexp","args":[],"flags":["portfolio"]},
            {"op":"portfolio:poscount","args":[],"flags":["portfolio"]},
            {"op":"position:__commission_lifetime_sum__","args":[],"flags":["position"]}
        ]}"#).unwrap();
        let ctx = PosCtx { portfolio_netexp: -0.3, portfolio_poscount: 4.0,
            commission_lifetime_sum: -1.25, ..PosCtx::default() };
        let cols = KeptColumns::default();
        assert_eq!(eval(&program, &cols, 0, None, &ctx).unwrap(), -0.3);
        assert_eq!(eval(&program, &cols, 1, None, &ctx).unwrap(), 4.0);
        assert_eq!(eval(&program, &cols, 2, None, &ctx).unwrap(), -1.25);
    }

    #[test]
    fn own_order_fraction_reads_allocation_view_and_refuses_other_events() {
        let program = Program::from_json(r#"{"version":2,"nodes":[
            {"op":"portfolio:own_order_fraction","args":[],"flags":["portfolio"]}
        ]}"#).unwrap();
        let cols = KeptColumns::default();
        let mut ctx = PosCtx::default();
        assert!(eval(&program, &cols, 0, None, &ctx).unwrap_err().contains("allocation SetupSkip"));
        ctx.own_order_fraction = Some(-0.25);
        assert_eq!(eval(&program, &cols, 0, None, &ctx).unwrap(), -0.25);
        ctx.own_order_fraction = Some(0.0);
        assert_eq!(eval(&program, &cols, 0, None, &ctx).unwrap(), 0.0);
    }

    #[test]
    fn unsupported_portfolio_reads_refuse_only_when_reached() {
        let program = Program::from_json(r#"{"version":2,"nodes":[
            {"op":"const","args":[],"attr":0},
            {"op":"fn:combined","args":[],"flags":["portfolio"]},
            {"op":"bin&","args":[0,1],"flags":["portfolio"]},
            {"op":"bin|","args":[0,1],"flags":["portfolio"]}
        ]}"#).unwrap();
        let cols = KeptColumns::default();
        let ctx = PosCtx::default();
        assert_eq!(eval(&program, &cols, 2, None, &ctx).unwrap(), 0.0);
        assert!(eval(&program, &cols, 3, None, &ctx).unwrap_err().contains("combined"));
    }
}
