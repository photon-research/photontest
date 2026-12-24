//! The program the Python glue lowers (spec section 2): one hash-consed formula graph plus strategies.
//! Read from JSON; an unknown version or operation is an error, and the run falls back to the Python engine.
use serde::Deserialize;
use serde_json::Value;

pub const VERSION: u32 = 2;

/// A map keyed by node id. Node ids are small distinct integers, so one multiply spreads them; the default SipHash
/// dominated the per-event formula reads of the bar loop.
pub type NodeMap<V> = std::collections::HashMap<usize, V, std::hash::BuildHasherDefault<NodeHasher>>;

#[derive(Default)]
pub struct NodeHasher(u64);

impl std::hash::Hasher for NodeHasher {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes { self.0 = (self.0.rotate_left(8) ^ b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15); }
    }
    fn write_usize(&mut self, n: usize) { self.0 = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15); }
}

#[derive(Debug, Deserialize)]
pub struct RawNode {
    pub op: String,
    pub args: Vec<usize>,
    #[serde(default)]
    pub attr: Value,
    #[serde(default)]
    pub clock: String,
    #[serde(default)]
    pub flags: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct RawProgram {
    pub version: u32,
    pub nodes: Vec<RawNode>,
}

/// A clock a node is computed on. Coarse clocks are prepared once over the union calendar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Clock {
    Base,
    Daily,
    Weekly,
    Named(usize),
}

impl Clock {
    pub fn parse(text: &str) -> Result<Clock, String> {
        if let Some(index) = text.strip_prefix("named:") {
            return index.parse().map(Clock::Named).map_err(|_| "invalid named clock index".into());
        }
        match text.trim().to_ascii_lowercase().as_str() {
            "" => Ok(Clock::Base),
            "1d" | "d" | "daily" | "day" => Ok(Clock::Daily),
            "1w" | "w" | "weekly" | "week" => Ok(Clock::Weekly),
            other => Err(format!("clock {other:?} is not supported yet")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Field {
    Open,
    High,
    Low,
    Close,
    Volume,
}

/// Row-wise math functions, with Python's domain rules: sqrt of a negative and log of a non-positive value are NaN
/// (expr_eval.py _safe_vec_sqrt / _safe_vec_log), logit outside [0, 1] is NaN with -inf/+inf at 0/1, the rt_
/// trigonometry reads and returns degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MathFn { Sqrt, Log, Exp, Sign, Sqr, Sin, Cos, Tan, Asin, Acos, Atan, RtSin, RtCos, RtTan, RtAsin, RtAcos, RtAtan, Logit, Cdf, Icdf }

impl MathFn {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "sqrt" => Self::Sqrt, "log" => Self::Log, "exp" => Self::Exp, "sign" => Self::Sign, "sqr" => Self::Sqr,
            // tanh is left out: numpy's static tanh is its own routine, not the C library's.
            "sin" => Self::Sin, "cos" => Self::Cos, "tan" => Self::Tan,
            "asin" | "arcsin" => Self::Asin, "acos" | "arccos" => Self::Acos, "atan" | "arctan" => Self::Atan,
            "rt_sin" => Self::RtSin, "rt_cos" => Self::RtCos, "rt_tan" => Self::RtTan,
            "rt_asin" => Self::RtAsin, "rt_acos" => Self::RtAcos, "rt_atan" => Self::RtAtan, "logit" => Self::Logit,
            "cdf" => Self::Cdf, "icdf" => Self::Icdf,
            _ => return None,
        })
    }

    pub fn apply(self, x: f64) -> f64 {
        match self {
            Self::Sqrt => if x >= 0.0 { x.sqrt() } else { f64::NAN },
            Self::Log => if x > 0.0 { x.ln() } else { f64::NAN },
            Self::Exp => x.exp(),
            Self::Sign => if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else if x == 0.0 { 0.0 } else { x },
            Self::Sqr => x * x,
            Self::Sin => x.sin(), Self::Cos => x.cos(), Self::Tan => x.tan(),
            Self::Asin => x.asin(), Self::Acos => x.acos(), Self::Atan => x.atan(),
            Self::RtSin => x.to_radians().sin(), Self::RtCos => x.to_radians().cos(), Self::RtTan => x.to_radians().tan(),
            Self::RtAsin => x.asin().to_degrees(), Self::RtAcos => x.acos().to_degrees(), Self::RtAtan => x.atan().to_degrees(),
            Self::Cdf => 0.5 * (1.0 + libm_erf(x / std::f64::consts::SQRT_2)),
            Self::Icdf => if x.is_nan() || x <= 0.0 || x >= 1.0 { f64::NAN } else { normal_inv_cdf(x) },
            Self::Logit => if !(0.0..=1.0).contains(&x) { f64::NAN } else if x == 0.0 { f64::NEG_INFINITY }
                else if x == 1.0 { f64::INFINITY } else { (x / (1.0 - x)).ln() },
        }
    }

    /// Python's runtime (scalar) trigonometry is math.sin & co., which raise on an infinite input.
    pub fn scalar(self, x: f64) -> Result<f64, String> {
        if x.is_infinite() && matches!(self, Self::Sin | Self::Cos | Self::Tan | Self::RtSin | Self::RtCos | Self::RtTan) {
            return Err("math domain error".into());
        }
        Ok(self.apply(x))
    }
}

extern "C" {
    #[link_name = "erf"]
    fn c_erf(x: f64) -> f64;
}

/// expr_eval._vec_cdf / NormalDist.cdf call the C library's erf (math.erf).
fn libm_erf(x: f64) -> f64 {
    // SAFETY: erf is a pure function of one double from the C math library.
    unsafe { c_erf(x) }
}

/// CPython's _statistics._normal_dist_inv_cdf (Wichura AS241) with mu 0 and sigma 1, for 0 < p < 1
/// (NormalDist.inv_cdf raises outside it: expr_eval's icdf gives NaN).
fn normal_inv_cdf(p: f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        let num = (((((((2.5090809287301226727e+3 * r + 3.3430575583588128105e+4) * r + 6.7265770927008700853e+4) * r
            + 4.5921953931549871457e+4) * r + 1.3731693765509461125e+4) * r + 1.9715909503065514427e+3) * r
            + 1.3314166789178437745e+2) * r + 3.3871328727963666080e+0) * q;
        let den = ((((((5.2264952788528545610e+3 * r + 2.8729085735721942674e+4) * r + 3.9307895800092710610e+4) * r
            + 2.1213794301586595867e+4) * r + 5.3941960214247511077e+3) * r + 6.8718700749205790830e+2) * r
            + 4.2313330701600911252e+1) * r + 1.0;
        return 0.0 + (num / den) * 1.0;
    }
    let mut r = if q <= 0.0 { p } else { 1.0 - p };
    r = (-r.ln()).sqrt();
    let (num, den) = if r <= 5.0 {
        r -= 1.6;
        ((((((((7.74545014278341407640e-4 * r + 2.27238449892691845833e-2) * r + 2.41780725177450611770e-1) * r
            + 1.27045825245236838258e+0) * r + 3.64784832476320460504e+0) * r + 5.76949722146069140550e+0) * r
            + 4.63033784615654529590e+0) * r + 1.42343711074968357734e+0),
         (((((((1.05075007164441684324e-9 * r + 5.47593808499534494600e-4) * r + 1.51986665636164571966e-2) * r
            + 1.48103976427480074590e-1) * r + 6.89767334985100004550e-1) * r + 1.67638483018380384940e+0) * r
            + 2.05319162663775882187e+0) * r + 1.0))
    } else {
        r -= 5.0;
        ((((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 1.24266094738807843860e-3) * r
            + 2.65321895265761230930e-2) * r + 2.96560571828504891230e-1) * r + 1.78482653991729133580e+0) * r
            + 5.46378491116411436990e+0) * r + 6.65790464350110377720e+0),
         (((((((2.04426310338993978564e-15 * r + 1.42151175831644588870e-7) * r + 1.84631831751005468180e-5) * r
            + 7.86869131145613259100e-4) * r + 1.48753612908506148525e-2) * r + 1.36929880922735805310e-1) * r
            + 5.99832206555887937690e-1) * r + 1.0))
    };
    let x = num / den;
    0.0 + (if q < 0.0 { -x } else { x }) * 1.0
}

/// realtest_math.rescale: (x - smin) / (smax - smin), clipped to [0, 1] when `bounded` is true, onto
/// [tmin, tmax]. Equal source bounds raise there (the caller refuses the column).
pub fn rescale(a: &[f64]) -> f64 {
    let fraction = (a[0] - a[1]) / (a[2] - a[1]);
    let bounded = a.get(5).is_some_and(|&b| b != 0.0);
    let fraction = if bounded && !fraction.is_nan() { fraction.max(0.0).min(1.0) } else { fraction };
    a[3] + fraction * (a[4] - a[3])
}

/// expr_eval `inset`: numpy equal against each candidate, or-reduced (a missing value is in no set).
pub fn inset(a: &[f64]) -> f64 {
    a[1..].iter().any(|&v| v == a[0]) as i32 as f64
}

/// compiler.py rewrites Clamp(x, lo, hi) to rt_min(rt_max(x, lo), hi): a missing operand gives missing (a
/// target formula then holds), never a bound.
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    crate::eval::fold_propagate(crate::eval::fold_propagate(x, lo, true), hi, false)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Const(f64),
    SymbolValue(Vec<f64>),
    String(String),
    SymbolLiteral(String),
    Symbol,
    NativeSymbol,
    Cross(String, bool),
    Extern(String),
    /// A producer value [PY] computes over every grid row (`fn:dense`): on a symbol listed after the grid's first
    /// row, x is evaluated over the symbol's grid view (`Symbol::grid_view`, NaN bars before its first bar) and read
    /// back on its own rows, so a lag or window there sees the values [PY]'s dense producer has before the listing.
    Dense,
    DataValue,
    SelfRef(usize),
    Unsupported(String),
    /// W18 AtEntry(x): the static x read at the position's entry decision bar (`PosCtx::entry_bar`).
    AtEntry,
    Field(Field),
    BarNum,
    SessionOhl(Field),
    /// The argument's value at the symbol's previous bar with positive finite O/H/L/C, NaN included and NaN when
    /// there is none (the Wave Q3 PriceRound step, compiler.py _compile_round_step).
    PriorObserved,
    Add,
    Sub,
    Mul,
    Pow,
    Div,
    FloorDiv,
    Mod,
    Remainder,
    And,
    Or,
    Not,
    Neg,
    Gt,
    Lt,
    Ge,
    Le,
    Eq,
    Ne,
    If,
    Max,
    Min,
    RtMax,
    RtMin,
    Abs,
    /// The argument rounded to float32: [PY]'s float32 arithmetic of two float32 values in a static price field
    /// (G8); float64 arithmetic of two float32 values rounded once equals the float32 operation.
    Round32,
    IsNan,
    /// `NoNaN(x, r = 0)`: r where x is NaN.
    NoNan,
    /// A row-wise math function (expr_eval.py _VEC_FUNCTIONS / _SCALAR_FUNCTIONS).
    Math(MathFn),
    /// `Clamp(x, lo, hi)`: see `clamp`.
    Clamp,
    /// `InSet(x, a, b, ...)`: 1 when x equals one of the candidates (expr_eval inset).
    InSet,
    /// `Rescale(x, smin, smax, tmin, tmax[, bounded])` (realtest_math.rescale).
    Rescale,
    CalendarDays,
    /// `x[n]` with a constant n (bars of the node's clock).
    Offset(usize),
    /// Event-time offset into a static base-clock source, with a runtime count.
    DynamicOffset,
    /// Reads a node computed on another clock: the last completed bar of that clock at this bar's end. `true`: a data
    /// column read onto a coarser clock (lowering's `|bar` mark), taken at the symbol's last real bar of the period.
    ClockRead(Clock, bool),
    /// A series function by name; implemented in `funcs.rs` (arguments are node ids, constants folded).
    Func(String, crate::funcs::FunctionOptions),
    /// A position value read at an event (BarsHeld, FillPrice, Shares, FillValue, IsExit, Side).
    Position(PosVar),
    PortfolioNetExp,
    /// The bar's opening book (NetExp's parts): long, short (negative) and gross exposure ratios.
    PortfolioLongExp,
    PortfolioShortExp,
    PortfolioGrossExp,
    /// The strategy's working entry orders (PendingCount).
    PortfolioPendingCount,
    PortfolioEquity,
    PortfolioCash,
    PortfolioSymbolSideCount(f64),
    PortfolioPosCount,
    PortfolioOwnOrderFraction,
    PortfolioStat(crate::stats::Stat),
    /// `StdDev(S.NetPct, n)`: the population standard deviation of the scope's last n completed S.NetPct values.
    NetPctStdDev(usize),
    /// `Extern(@Strategy, x)`: x in that strategy's position on this symbol (0 when it holds none).
    ExternAt(String),
    /// `PositionSum(item)` / `OrderSum(item)`: the item summed over the positions or orders the event sees, in
    /// strategy then symbol order; Combined (every real strategy) or the own strategy; optionally this symbol only.
    Aggregate { orders: bool, combined: bool, symbol: bool },
    /// `This(x)` inside an aggregate item: x in the evaluating symbol's context.
    This,
    /// C55 (W4.5): a closed trade's field (`TradeField` codes): inside a TradeStat item the item trade's, elsewhere
    /// the slot's last closed trade ([PY] core/exprs.py OP_VAR V_TRADE / OP_TRADE_VAR, `_trade_field`).
    TradeField { field: u8, item: bool },
    /// C55: `TradeStat{Sum,Avg,Min,Max,StdDev}(item[, count[, symbol]])` over the strategy's closed trades ([PY]
    /// `_tradestat`): kind 0..4 in that order; with `counted` the second argument limits it to the last trades, with
    /// `symbol` the third to the trades on that symbol (row 44).
    TradeStat { kind: u8, counted: bool, symbol: bool },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PosVar {
    BarsHeld,
    FillPrice,
    Shares,
    PositionShares,
    FillValue,
    IsExit,
    Side,
    CommissionLifetimeSum,
    ExitNum,
    FillQty,
    EntryDate,
    BarDate,
    /// Aggregate items only: the item's stored fill fraction and its strategy's number.
    FillFraction,
    StratNum,
    /// The since-entry watermarks (HighSinceEntry, LowSinceEntry, CloseHighSinceEntry, CloseLowSinceEntry):
    /// `PosCtx::since_entry` in this order.
    SinceEntry(usize),
    /// The trade's MAE (0) / MFE (1): `PosCtx::excursions`, 0 without `track_excursions`.
    Excursion(usize),
    /// E3b: PrevExitStop (0) / PrevExitLimit (1), the position's last calculated level in the formula bar's units.
    PrevExit(usize),
    /// E3b: the open trade's unrealized P&L (0) and return (1) at the formula bar's close.
    Unrealized(usize),
    /// E3b: the strategy's own equity at the formula bar's close ([PY] driver._own_equity_value).
    OwnEquity,
    /// W4.5: the account's cash plus its real positions at the formula bar's close ([PY] driver._account_equity_value).
    AccountEquity,
    /// S.M2M / StrategyM2M: the strategy's open positions marked to the formula bar's close against their fills
    /// ([PY] driver_runtime.compute_strategy_runtime_snapshot strategy_m2m).
    StrategyM2M,
    /// E3b: RTLongInv (0), RTShortInv (1), RTInvested (2): the strategy's notionals at the last completed bar.
    Invested(usize),
    /// W18 BarsSinceEntry (0) / BarsSinceExit (1): `PosCtx::last_fill`.
    SinceFill(usize),
}

fn pos_var(name: &str) -> Option<PosVar> {
    Some(match name {
        "bars_held" | "barsheld" => PosVar::BarsHeld,
        "fill_price" | "fillprice" => PosVar::FillPrice,
        "fill_shares" | "fillshares" | "shares" => PosVar::Shares,
        "position_shares" | "positionshares" => PosVar::PositionShares,
        "fill_value" | "fillvalue" => PosVar::FillValue,
        "is_exit" | "isexit" => PosVar::IsExit,
        "side" => PosVar::Side,
        "__commission_lifetime_sum__" => PosVar::CommissionLifetimeSum,
        "exit_num" | "exitnum" => PosVar::ExitNum,
        "fill_qty" | "fillqty" => PosVar::FillQty,
        "entrydate" => PosVar::EntryDate,
        "rtbardate" => PosVar::BarDate,
        "fillfraction" | "fill_fraction" => PosVar::FillFraction,
        "stratnum" => PosVar::StratNum,
        "high_since_entry" | "highsinceentry" | "highest_since_entry" | "highestsinceentry" | "trailing_high"
        | "trailinghigh" | "trail_high" | "trailhigh" => PosVar::SinceEntry(0),
        "low_since_entry" | "lowsinceentry" | "lowest_since_entry" | "lowestsinceentry" | "trailing_low"
        | "trailinglow" | "trail_low" | "traillow" => PosVar::SinceEntry(1),
        "close_high_since_entry" | "closehighsinceentry" => PosVar::SinceEntry(2),
        "close_low_since_entry" | "closelowsinceentry" => PosVar::SinceEntry(3),
        "mae" => PosVar::Excursion(0),
        "mfe" => PosVar::Excursion(1),
        "prevexitstop" => PosVar::PrevExit(0),
        "prevexitlimit" => PosVar::PrevExit(1),
        "unrealized_pnl" | "unrealizedpnl" => PosVar::Unrealized(0),
        "unrealized_pct" | "unrealizedpct" => PosVar::Unrealized(1),
        "barssinceentry" | "bars_since_entry" => PosVar::SinceFill(0),
        "barssinceexit" | "bars_since_exit" => PosVar::SinceFill(1),
        _ => return None,
    })
}

#[derive(Debug, Clone)]
pub struct Node {
    pub op: Op,
    pub args: Vec<usize>,
    pub clock: Clock,
    /// Depends on the position (BarsHeld, FillPrice, ...): evaluated per event, not column-wise.
    pub position: bool,
    /// Depends on portfolio state (S.*, PositionSum, Extern(@x), ...): evaluated per event.
    pub portfolio: bool,
}

#[derive(Debug)]
pub struct Program {
    pub nodes: Vec<Node>,
    /// Structural key of each node: its op, attr, clock and flags and its inputs' keys, as the program JSON gives
    /// them. Equal keys in two programs mean the same formula (node ids do not enter it).
    pub keys: Vec<u128>,
    /// Indicator and cross-symbol nodes whose column depends only on their key and the run's input data, so a
    /// later run on the same data may reuse it (`crate::cache`). A subgraph with a self-reference or a string code
    /// (which depends on the node's position in the program) is excluded.
    pub reusable: Vec<bool>,
    /// For each node, the self-reference nodes bound to it (ascending ids).
    pub self_refs: Vec<Vec<usize>>,
}

/// A 128-bit hash of byte strings (two independent 64-bit lanes). Not cryptographic.
pub fn hash128(parts: &[&[u8]]) -> u128 {
    let mut a: u64 = 0x243F_6A88_85A3_08D3;
    let mut b: u64 = 0x1319_8A2E_0370_7344;
    for part in parts {
        for chunk in [&(part.len() as u64).to_le_bytes()[..], part] {
            for &byte in chunk {
                a = (a ^ byte as u64).wrapping_mul(0x0000_0100_0000_01B3);
                b = (b ^ byte as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
            }
        }
    }
    ((a as u128) << 64) | b as u128
}

fn field(name: &str) -> Option<Field> {
    Some(match name {
        "O" => Field::Open,
        "H" => Field::High,
        "L" => Field::Low,
        "C" => Field::Close,
        "V" => Field::Volume,
        _ => return None,
    })
}

impl Program {
    pub fn from_json(text: &str) -> Result<Program, String> {
        let raw: RawProgram = serde_json::from_str(text).map_err(|e| format!("program JSON: {e}"))?;
        if raw.version != VERSION {
            return Err(format!("program version {} (this core reads {VERSION})", raw.version));
        }
        let mut nodes = Vec::with_capacity(raw.nodes.len());
        for (i, n) in raw.nodes.iter().enumerate() {
            let clock = Clock::parse(&n.clock)?;
            let op = match n.op.as_str() {
                "const" => Op::Const(n.attr.as_f64().ok_or("const without a number")?),
                "symbol_value" => Op::SymbolValue(serde_json::from_value(n.attr.clone()).map_err(|_| "invalid symbol values")?),
                "string" => Op::String(n.attr.as_str().ok_or("string without text")?.to_string()),
                "synth:symbol_literal" => Op::SymbolLiteral(n.attr.as_str().ok_or("symbol literal without text")?.to_string()),
                "synth:symbol" => Op::Symbol,
                "synth:native_symbol" => Op::NativeSymbol,
                "dvf" | "input" | "supplied_input" => Op::DataValue,
                "calendar" => Op::DataValue,
                "prior_observed" => Op::PriorObserved,
                "session_ohl" => Op::SessionOhl(field(n.attr.as_str().unwrap_or("")).ok_or("invalid session field")?),
                "selfref" => Op::SelfRef(n.attr.as_u64().ok_or("selfref without root binding")? as usize),
                "fn:dense" => Op::Dense,
                "fn:extern" => Op::Extern(n.attr.as_str().ok_or("extern without symbol")?.to_string()),
                op if op.starts_with("cross:") && matches!(&op[6..], "rank" | "pctrank" | "rtpctrank" | "sum" | "avg" | "sum32" | "avg32" | "count" | "std" | "median" | "highest" | "lowest") =>
                    Op::Cross(op[6..].to_string(), n.attr.as_str() == Some("realtest")),
                "field" => Op::Field(field(n.attr.as_str().unwrap_or("")).ok_or_else(|| format!("field {:?}", n.attr))?),
                "synth:bar_num" | "synth:barnum" => Op::BarNum,
                "synth:true" => Op::Const(1.0),
                "synth:false" => Op::Const(0.0),
                "synth:nan" => Op::Const(f64::NAN),
                op if op.starts_with("synth:") => Op::DataValue,
                "bin+" => Op::Add,
                "bin-" => Op::Sub,
                "bin*" => Op::Mul,
                "fn:pow" => Op::Pow,
                "bin/" => Op::Div,
                "bin//" => Op::FloorDiv,
                "bin%" => Op::Mod,
                "binMOD" => Op::Remainder,
                "bin&" => Op::And,
                "bin|" => Op::Or,
                "un~" => Op::Not,
                "un-" => Op::Neg,
                "cmp>" => Op::Gt,
                "cmp<" => Op::Lt,
                "cmp>=" => Op::Ge,
                "cmp<=" => Op::Le,
                "cmp==" => Op::Eq,
                "cmp!=" => Op::Ne,
                "fn:if" | "fn:iif" => Op::If,
                "fn:max" => Op::Max,
                "fn:min" => Op::Min,
                "fn:rt_max" => Op::RtMax,
                "fn:rt_min" => Op::RtMin,
                "fn:abs" => Op::Abs,
                "round32" => Op::Round32,
                "fn:isnan" => Op::IsNan,
                "fn:nonan" | "fn:nz" => Op::NoNan,
                "fn:clamp" => Op::Clamp,
                "fn:inset" => Op::InSet,
                "fn:rescale" => Op::Rescale,
                op if op.starts_with("fn:") && MathFn::parse(&op[3..]).is_some() => Op::Math(MathFn::parse(&op[3..]).unwrap()),
                "fn:rt_days" => Op::CalendarDays,
                "offset" => {
                    let n_id = *n.args.get(1).ok_or("offset without n")?;
                    match nodes.get(n_id).map(|x: &Node| &x.op) {
                        Some(Op::Const(v)) if *v >= 0.0 && v.fract() == 0.0 => Op::Offset(*v as usize),
                        _ => Op::DynamicOffset,
                    }
                }
                "clock_read" => {
                    let attr = n.attr.as_str().unwrap_or("");
                    let (clock, bar) = attr.strip_suffix("|bar").map_or((attr, false), |clock| (clock, true));
                    Op::ClockRead(Clock::parse(clock)?, bar)
                }
                "fn:extern@" => Op::ExternAt(n.attr.as_str().unwrap_or("").trim_start_matches('@').to_ascii_lowercase()),
                "portfolio:netexp" | "portfolio:s.netexp" => Op::PortfolioNetExp,
                "portfolio:longexp" | "portfolio:s.longexp" => Op::PortfolioLongExp,
                "portfolio:shortexp" | "portfolio:s.shortexp" => Op::PortfolioShortExp,
                "portfolio:grossexp" | "portfolio:s.grossexp" => Op::PortfolioGrossExp,
                "portfolio:pendingcount" | "portfolio:s.pending" => Op::PortfolioPendingCount,
                "portfolio:equity" | "portfolio:s.alloc" => Op::PortfolioEquity,
                "portfolio:ownequity" | "portfolio:own_equity" => Op::Position(PosVar::OwnEquity),
                "portfolio:accountequity" | "portfolio:account_equity" => Op::Position(PosVar::AccountEquity),
                "portfolio:s.m2m" | "portfolio:strategym2m" | "portfolio:strategy_m2m" | "portfolio:strat_m2m" =>
                    Op::Position(PosVar::StrategyM2M),
                "portfolio:rtlonginv" => Op::Position(PosVar::Invested(0)),
                "portfolio:rtshortinv" => Op::Position(PosVar::Invested(1)),
                "portfolio:rtinvested" => Op::Position(PosVar::Invested(2)),
                "portfolio:cash" => Op::PortfolioCash,
                "portfolio:symbol_side_count" => {
                    let side = n.attr.as_f64().ok_or("symbol side count without a side")?;
                    if side != -1.0 && side != 1.0 { return Err("symbol side count requires side -1 or 1".into()); }
                    Op::PortfolioSymbolSideCount(side)
                },
                "portfolio:poscount" | "portfolio:s.positions" => Op::PortfolioPosCount,
                "portfolio:own_order_fraction" => Op::PortfolioOwnOrderFraction,
                "agg:positionsum" | "agg:ordersum" => {
                    let flags: Vec<bool> = serde_json::from_value(n.attr.clone()).map_err(|_| "aggregate without scope flags")?;
                    let [combined, symbol] = flags[..] else { return Err("aggregate scope flags".into()) };
                    Op::Aggregate { orders: n.op == "agg:ordersum", combined, symbol }
                },
                "fn:this" => Op::This,
                "trade:item" | "trade:last" => {
                    let field = n.attr.as_u64().filter(|&f| f < crate::rt::TRADE_FIELDS as u64).ok_or("trade field code")?;
                    Op::TradeField { field: field as u8, item: n.op == "trade:item" }
                },
                "trade:stat" => {
                    let flags: Vec<u64> = serde_json::from_value(n.attr.clone()).map_err(|_| "TradeStat without its kind")?;
                    let (kind, counted, symbol) = match flags[..] {
                        [kind, counted] => (kind, counted, 0),
                        [kind, counted, symbol] => (kind, counted, symbol),
                        _ => return Err("TradeStat kind, count and symbol flags".into()),
                    };
                    if kind > 4 || (symbol != 0 && counted == 0) { return Err("TradeStat kind".into()); }
                    Op::TradeStat { kind: kind as u8, counted: counted != 0, symbol: symbol != 0 }
                },
                "fn:atentry" => Op::AtEntry,
                "portfolio:rtnetpctstddev" => {
                    let bars = n.attr.as_f64().ok_or("StdDev(S.NetPct, n) without n")?;
                    if !(2.0..=2000.0).contains(&bars) || bars.fract() != 0.0 { return Err("StdDev(S.NetPct, n) needs n from 2 to 2000".into()); }
                    Op::NetPctStdDev(bars as usize)
                },
                op if op.starts_with("portfolio:") && crate::stats::Stat::parse(&op[10..]).is_some() =>
                    Op::PortfolioStat(crate::stats::Stat::parse(&op[10..]).unwrap()),
                op if op.starts_with("fn:") && crate::funcs::known(&op[3..]) => {
                    let name = &op[3..];
                    let mut options = crate::funcs::FunctionOptions::from_attr(&n.attr)?;
                    // The glue decides the dtype (lower.py _NATIVE_FLOAT64_FAMILIES from indicators_v2.FLOAT64_FAMILIES):
                    // the "native_float64" flag on a clock or producer node, the fifth attribute on a same-clock
                    // Data item's producer.
                    options.float64 = n.flags.iter().any(|f| f == "native_float64")
                        || n.attr.as_array().is_some_and(|a| a.len() == 5 && a[4] == true);
                    Op::Func(name.to_string(), options)
                },
                op if op.starts_with("position:") && pos_var(&op[9..]).is_some() => Op::Position(pos_var(&op[9..]).unwrap()),
                other if n.flags.iter().any(|f| f == "position" || f == "portfolio") => Op::Unsupported(other.to_string()),
                other => return Err(format!("op {other:?} (node {i}) is not supported yet")),
            };
            let args = match op {
                Op::Offset(_) => vec![n.args[0]],
                _ => n.args.clone(),
            };
            let arity_ok = match op {
                Op::Max | Op::Min | Op::RtMax | Op::RtMin => !args.is_empty(),
                Op::NoNan => (1..=2).contains(&args.len()),
                Op::If => args.len() == 3,
                Op::Cross(_, _) => (1..=2).contains(&args.len()),
                Op::Extern(_) | Op::Dense => args.len() == 1,
                Op::Clamp => args.len() == 3,
                Op::InSet => args.len() >= 2,
                Op::Rescale => (5..=6).contains(&args.len()),
                Op::TradeField { .. } => args.is_empty(),
                Op::TradeStat { counted, symbol, .. } => args.len() == 1 + counted as usize + symbol as usize,
                Op::Math(_) => args.len() == 1,
                Op::Not | Op::Neg | Op::Abs | Op::Round32 | Op::IsNan | Op::Offset(_) | Op::ClockRead(..) | Op::ExternAt(_)
                | Op::Aggregate { .. } | Op::This | Op::AtEntry => args.len() == 1,
                Op::Add | Op::Sub | Op::Mul | Op::Pow | Op::Div | Op::FloorDiv | Op::Mod | Op::Remainder | Op::And | Op::Or | Op::Gt | Op::Lt | Op::Ge | Op::Le
                | Op::Eq | Op::Ne | Op::DynamicOffset | Op::CalendarDays => args.len() == 2,
                _ => true,
            };
            if !arity_ok {
                return Err(format!("node {i}: {} with {} arguments", n.op, args.len()));
            }
            if args.iter().any(|&a| a >= i) {
                return Err(format!("node {i} reads a later node"));
            }
            let has = |f: &str| n.flags.iter().any(|x| x == f);
            nodes.push(Node { op, args, clock, position: has("position"), portfolio: has("portfolio") });
        }
        for node in &nodes {
            if let Op::SelfRef(root) = node.op {
                if root >= nodes.len() || nodes[root].clock != node.clock {
                    return Err("selfref root is absent or on another clock".into());
                }
            }
        }
        let mut keys: Vec<u128> = Vec::with_capacity(nodes.len());
        let mut tainted = vec![false; nodes.len()];
        for (i, n) in raw.nodes.iter().enumerate() {
            let attr = n.attr.to_string();
            let flags = n.flags.join(",");
            let inputs: Vec<u8> = n.args.iter().flat_map(|&a| keys[a].to_le_bytes()).collect();
            keys.push(hash128(&[n.op.as_bytes(), attr.as_bytes(), n.clock.as_bytes(), flags.as_bytes(), &inputs]));
            tainted[i] = matches!(nodes[i].op, Op::SelfRef(_) | Op::String(_) | Op::NativeSymbol)
                || n.args.iter().any(|&a| tainted[a]);
        }
        let reusable = nodes.iter().enumerate().map(|(i, node)| !tainted[i] && !node.position && !node.portfolio
            && matches!(node.op, Op::Func(..) | Op::Cross(..) | Op::Extern(_))).collect();
        let mut self_refs = vec![Vec::new(); nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            if let Op::SelfRef(root) = node.op { self_refs[root].push(i); }
        }
        Ok(Program { nodes, keys, reusable, self_refs })
    }
}

#[cfg(test)]
mod reuse_key_tests {
    use super::*;

    fn program(nodes: &str) -> Program {
        Program::from_json(&format!(r#"{{"version":2,"nodes":[{nodes}]}}"#)).unwrap()
    }

    #[test]
    fn keys_follow_the_formula_not_the_node_id() {
        let ma20 = r#"{"op":"field","args":[],"attr":"C"},{"op":"const","args":[],"attr":20.0},{"op":"fn:ma","args":[0,1]}"#;
        let a = program(ma20);
        let b = program(&format!(r#"{{"op":"field","args":[],"attr":"H"}},{}"#,
            ma20.replace("[0,1]", "[1,2]")));
        assert_eq!(a.keys[2], b.keys[3]);
        assert!(a.reusable[2] && b.reusable[3]);
        let ma21 = program(&ma20.replace("20.0", "21.0"));
        assert_ne!(a.keys[2], ma21.keys[2]);
        let daily = program(&ma20.replace(r#""fn:ma","args":[0,1]"#, r#""fn:ma","args":[0,1],"clock":"1d""#));
        assert_ne!(a.keys[2], daily.keys[2]);
        assert!(!a.reusable[0] && !a.reusable[1], "only indicator and cross-symbol nodes are kept");
    }

    #[test]
    fn string_codes_and_self_references_are_never_reused() {
        let p = program(r#"{"op":"string","args":[],"attr":"X"},{"op":"const","args":[],"attr":3.0},{"op":"fn:ma","args":[0,1]}"#);
        assert!(!p.reusable[2]);
        let p = program(r#"{"op":"synth:native_symbol","args":[]},{"op":"const","args":[],"attr":3.0},{"op":"fn:ma","args":[0,1]}"#);
        assert!(!p.reusable[2]);
    }
}
