//! Target mode (position_mode="target") on the Rust core, slice 1: the port of `target_planning.plan_targets`
//! (`engine/core/target_plan.py`), `target_state.apply_target_fill` and `kernel._tgt_boundary`, `_tgt_batch`,
//! `_tgt_fill`, `_tgt_cap_reason`. Operation order is the Python order, bit for bit: CPython 3.12 `sum()` of floats
//! (Neumaier), Python `min`/`max` argument semantics, decimal-grid lot rounding.
//!
//! Slice 1 (spec.py refuses the rest by name): static account targets on the test clock, NextOpen and ThisClose.
//! C14 part 2 adds the entry volume participation and StatsGroups with target members (count caps at the adjustment,
//! value caps and the net band at the fill; RUST_CORE_SEMANTICS 10.y). Roll and net or invested account caps remain
//! outside. The engine's carry passes (funding, splits, dividends, interest) charge a
//! target slot on its own side (RUST_CORE_SEMANTICS 10.x).
//! C14 rest adds runtime target formulas that read the decision's book and NextClose, which plans like NextOpen from
//! the previous close's book and fills at this bar's close (RUST_CORE_SEMANTICS 10.z).
//! A target slot lives in the engine's position book with its own side (`Pos::tside`); this module owns its FIFO
//! lots, working remainders, prior targets and the audit records `program.target_records` turns into the payload.
use super::*;
use crate::strat::{StatsGroupSpec, TargetPortfolio};
use std::collections::VecDeque;

// engine/record_layout.py
const TD_BAR: usize = 0;
const TD_BND: usize = 1;
const TD_TRK: usize = 2;
const TD_STATUS: usize = 3;
const TD_ERR: usize = 4;
const TD_ES: usize = 5;
const TD_EJ: usize = 6;
const TD_CAP: usize = 7;
const TD_NADJ: usize = 8;
const TD_NORD: usize = 9;
const TD_NSUP: usize = 10;
const TD_S0: usize = 11;
const TD_SN: usize = 12;
const TD_A0: usize = 13;
const TD_R0: usize = 14;
const TD_H0: usize = 20;
const TD_HN: usize = 21;
pub const NTD: usize = 22;
const TA_DEC: usize = 0;
const TA_SI: usize = 1;
const TA_J: usize = 2;
const TA_PROJ: usize = 3;
const TA_TGT: usize = 4;
const TA_REQ: usize = 5;
const TA_APP: usize = 6;
const TA_CLOSE: usize = 7;
const TA_OPEN: usize = 8;
const TA_REASON: usize = 9;
const TA_EXEC: usize = 10;
const TA_EAPP: usize = 11;
const TA_ECLOSE: usize = 12;
const TA_EOPEN: usize = 13;
const TA_EREASON: usize = 14;
const TA_REF: usize = 15;
const TA_RAWPX: usize = 16;
const TA_RAWT: usize = 17;
const TA_ALLOC: usize = 18;
const TA_ACT: usize = 19;
const TA_WORK: usize = 20;
const TA_BROKER: usize = 21;
const TA_BAFTER: usize = 22;
const TA_XR: usize = 23;
pub const NTA: usize = 24;
const TFK_ATTR: f64 = 0.0;
const TFK_EXT: f64 = 1.0;
const TFK_LIQ: f64 = 2.0;
pub const NTF: usize = 17;
pub const NEP: usize = 12;
const R_PLANNED: i64 = 0;
const R_CONSTRAINED: i64 = 1;
const R_INELIGIBLE: i64 = 2;
const R_BELOW: i64 = 3;
const R_NO_SHORT: f64 = 99.0;
const TGE_NET_BOUNDS: i64 = 1;
const TGE_TARGET: i64 = 2;
const TGE_ALLOC: i64 = 4;
const TGE_SYMCAP: i64 = 5;
const TGE_CAP: i64 = 6;
const TGE_EQUITY: i64 = 10;
/// The execution reason of a NextOpen batch at nonpositive open equity (layout XR_NAMES).
const XR_EQUITY: i64 = 15;
/// A group's MinNetExp at the fill (layout XR_NAMES).
const XR_MIN_NET: i64 = 14;
/// [PY] types.py RT_GROUP_CAP_FIELDS: the adjustment's 1-based execution reason names its group cap.
const GROUP_CAP_NAMES: [&str; 11] = ["max_positions", "max_new_positions", "max_invested", "max_long_invested",
    "max_short_invested", "max_long_exposure", "max_short_exposure", "min_net_exposure", "max_net_exposure",
    "max_gross_exposure", "max_same_symbol"];
const CAP_SYM: usize = 0;
const CAP_LONG: usize = 1;
const CAP_SHORT: usize = 2;
const CAP_GROSS: usize = 3;
const CAP_MIN_NET: usize = 4;
const CAP_MAX_NET: usize = 5;
const M_LONG: usize = 0;
const M_SHORT: usize = 1;
const M_GROSS: usize = 2;
const M_NET: usize = 3;
/// Kernel exit kinds of a liquidation fill record (layout KIND_*).
pub const KIND_END: f64 = 5.0;
pub const KIND_EOD: f64 = 4.0;
pub const KIND_DATA_END: f64 = 10.0;
pub const KIND_MAINT: f64 = 9.0;
/// Warning kinds the glue turns into the loop's `target_plan` and `target_reference_price` records.
pub const WARN_PLAN: u8 = 20;
pub const WARN_PRICE: u8 = 21;
/// A live step's `target_plan` record of one owner whose own plan row failed while the others planned (recoverable:
/// the glue keeps it non-fatal under `strict_exceptions`).
pub const WARN_PLAN_OWNER: u8 = 22;
/// Target boundaries (layout TB_*): NextOpen and NextClose decide on the previous row from the previous close's book,
/// ThisClose on this row from the live book; NextOpen fills at this bar's open, the others at its close.
pub const NEXT_OPEN: u8 = 0;
pub const THIS_CLOSE: u8 = 1;
pub const NEXT_CLOSE: u8 = 2;

/// The book a decision reads (C14 runtime targets): the account equity and cash, the account's long and short values
/// at the decision's reference prices, each strategy's held count and each cell's signed shares in the formula row's
/// units, plus the open positions if a named-sleeve sum is needed.
/// `cash`: each strategy's runtime Cash ([PY] resolve_runtime_strategy_cash: the account's, or with separate strategy
/// cash the strategy's own bucket).
struct DecisionBook<'a> {
    equity: f64, cash: Vec<f64>, long: f64, short: f64, count: Vec<f64>, signed: Vec<f64>, positions: &'a [AggItem],
}

fn pymax(a: f64, b: f64) -> f64 { if b > a { b } else { a } }
fn pymin(a: f64, b: f64) -> f64 { if b < a { b } else { a } }

/// CPython 3.12 `sum()` of floats: Neumaier compensation, the correction added when finite.
pub(super) fn pysum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut c, mut first) = (0.0f64, 0.0f64, true);
    for x in values {
        if first { s = 0.0 + x; first = false; continue; }
        let t = s + x;
        c += if s.abs() >= x.abs() { (s - t) + x } else { (x - t) + s };
        s = t;
    }
    if c != 0.0 && c.is_finite() { s + c } else { s }
}

/// A fixed 512-bit unsigned integer: `_round_exact` multiplies three shortest decimals exactly.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Big([u64; 8]);

const ROUNDING_RANGE: &str = "a target quantity outside the exact rounding range is not supported yet";

impl Big {
    const ZERO: Big = Big([0; 8]);

    fn from(x: u128) -> Big {
        let mut limbs = [0u64; 8];
        limbs[0] = x as u64;
        limbs[1] = (x >> 64) as u64;
        Big(limbs)
    }

    fn is_zero(&self) -> bool { self.0.iter().all(|&x| x == 0) }

    fn bits(&self) -> i32 {
        for k in (0..8).rev() {
            if self.0[k] != 0 { return k as i32 * 64 + 64 - self.0[k].leading_zeros() as i32; }
        }
        0
    }

    fn mul(&self, other: &Big) -> Result<Big, String> {
        let mut out = [0u64; 16];
        for i in 0..8 {
            let mut carry = 0u128;
            for k in 0..8 {
                let v = out[i + k] as u128 + self.0[i] as u128 * other.0[k] as u128 + carry;
                out[i + k] = v as u64;
                carry = v >> 64;
            }
            out[i + 8] = carry as u64;
        }
        if out[8..].iter().any(|&x| x != 0) { return Err(ROUNDING_RANGE.into()); }
        let mut limbs = [0u64; 8];
        limbs.copy_from_slice(&out[..8]);
        Ok(Big(limbs))
    }

    fn cmp(&self, other: &Big) -> std::cmp::Ordering {
        for k in (0..8).rev() {
            if self.0[k] != other.0[k] { return self.0[k].cmp(&other.0[k]); }
        }
        std::cmp::Ordering::Equal
    }

    fn add(&self, other: &Big) -> Result<Big, String> {
        let (mut out, mut carry) = ([0u64; 8], 0u128);
        for k in 0..8 {
            let v = self.0[k] as u128 + other.0[k] as u128 + carry;
            out[k] = v as u64;
            carry = v >> 64;
        }
        if carry != 0 { return Err(ROUNDING_RANGE.into()); }
        Ok(Big(out))
    }

    /// self - other, for self >= other.
    fn sub(&self, other: &Big) -> Big {
        let (mut out, mut borrow) = ([0u64; 8], 0i128);
        for k in 0..8 {
            let v = self.0[k] as i128 - other.0[k] as i128 - borrow;
            borrow = (v < 0) as i128;
            out[k] = v as u64;
        }
        Big(out)
    }

    fn shl(&self, n: u32) -> Result<Big, String> {
        if self.is_zero() { return Ok(*self); }
        if self.bits() + n as i32 > 512 { return Err(ROUNDING_RANGE.into()); }
        let (words, shift) = ((n / 64) as usize, n % 64);
        let mut out = [0u64; 8];
        for k in (words..8).rev() {
            out[k] = self.0[k - words] << shift;
            if shift > 0 && k > words { out[k] |= self.0[k - words - 1] >> (64 - shift); }
        }
        Ok(Big(out))
    }

    /// (quotient, remainder) by binary long division.
    fn div_rem(&self, d: &Big) -> Result<(Big, Big), String> {
        let (mut q, mut r) = (Big::ZERO, Big::ZERO);
        for bit in (0..self.bits()).rev() {
            r = r.shl(1)?;
            if self.0[(bit / 64) as usize] >> (bit % 64) & 1 == 1 { r.0[0] |= 1; }
            if r.cmp(d) != std::cmp::Ordering::Less {
                r = r.sub(d);
                q.0[(bit / 64) as usize] |= 1 << (bit % 64);
            }
        }
        Ok((q, r))
    }
}

/// `Decimal(str(x)).as_integer_ratio()` of |x|, unreduced (the arithmetic below does not depend on the reduction).
fn decimal_ratio(x: f64) -> Result<(Big, Big), String> {
    let (digits, exponent) = decimal_parts(x.abs())?;
    let power = 10u128.checked_pow(exponent.unsigned_abs().min(38)).ok_or(ROUNDING_RANGE)?;
    if exponent.unsigned_abs() > 38 { return Err(ROUNDING_RANGE.into()); }
    Ok(if exponent >= 0 { (Big::from(digits).mul(&Big::from(power))?, Big::from(1)) } else { (Big::from(digits), Big::from(power)) })
}

/// Python's `int / int` of two nonnegative integers: the correctly rounded (half-even) quotient.
fn exact_quotient(n: &Big, d: &Big) -> Result<f64, String> {
    if n.is_zero() { return Ok(0.0); }
    let shift = 55 + d.bits() - n.bits();
    let (num, den) = if shift >= 0 { (n.shl(shift as u32)?, *d) } else { (*n, d.shl((-shift) as u32)?) };
    let (q, r) = num.div_rem(&den)?;
    let q = q.0[0] as u128 | (q.0[1] as u128) << 64;
    let extra = 128 - q.leading_zeros() as i32 - 53;
    let low = q & ((1u128 << extra) - 1);
    let half = 1u128 << (extra - 1);
    let mut m = q >> extra;
    if low > half || (low == half && (!r.is_zero() || m & 1 == 1)) { m += 1; }
    Ok((m as f64) * 2f64.powi(extra - shift))
}

/// photontest.step_rounding._round_exact.
fn round_exact(value: f64, step: f64, mode: u8, offset: f64, factor: f64) -> Result<f64, String> {
    let (mut vn, mut vd) = decimal_ratio(value)?;
    let mut negative = value < 0.0;
    if offset != 0.0 {
        let (on, od) = decimal_ratio(offset)?;
        let left = vn.mul(&od)?;
        let right = on.mul(&vd)?;
        vd = vd.mul(&od)?;
        // vn - on with their signs
        if negative == (offset < 0.0) {
            if left.cmp(&right) == std::cmp::Ordering::Less { vn = right.sub(&left); negative = !negative; }
            else { vn = left.sub(&right); }
        } else {
            vn = left.add(&right)?;
        }
    }
    if factor != 1.0 {
        let (fn_, fd) = decimal_ratio(factor)?;
        vn = vn.mul(&fn_)?;
        vd = vd.mul(&fd)?;
        if factor < 0.0 { negative = !negative; }
    }
    let signed = |x: f64| if negative && !vn.is_zero() { -x } else { x };
    if step == 0.0 { return Ok(signed(exact_quotient(&vn, &vd)?)); }
    let (sn, sd) = decimal_ratio(step)?;
    let top = vn.mul(&sd)?;
    let denominator = vd.mul(&sn)?;
    let (mut count, remainder) = top.div_rem(&denominator)?;
    let twice = remainder.shl(1)?;
    let odd = count.0[0] & 1 == 1;
    let order = twice.cmp(&denominator);
    if (mode == 1 && !remainder.is_zero())
        || (mode == 2 && (order == std::cmp::Ordering::Greater || (order == std::cmp::Ordering::Equal && odd))) {
        count = count.add(&Big::from(1))?;
    }
    let scaled = |c: &Big| -> Result<f64, String> { exact_quotient(&c.mul(&sn)?, &sd) };
    let mut rounded = scaled(&count)?;
    if mode != 2 {
        let cap = exact_quotient(&vn, &vd)?;
        let next = count.add(&Big::from(1))?;
        let following = scaled(&next)?;
        if following <= cap {
            rounded = following;
            count = next;
        }
        if mode == 1 && rounded < cap { rounded = scaled(&count.add(&Big::from(1))?)?; }
    }
    // [PY] sign = -1 if vn < 0 else 1: a zero difference keeps +
    Ok(if negative && !vn.is_zero() { -rounded } else { rounded })
}

/// photontest.step_rounding.round_to_step (modes: 0 toward zero, 1 away, 2 nearest).
fn round_to_step(value: f64, step: f64, mode: u8, offset: f64, factor: f64) -> Result<f64, String> {
    if !value.is_finite() { return Ok(value); }
    if step > 0.0 && mode != 2 && offset == 0.0 && factor == 1.0 && value >= 0.0 {
        let mut scale = 1.0f64;
        let mut coefficient = step.round_ties_even();
        while coefficient / scale != step && scale < 1e15 {
            scale *= 10.0;
            coefficient = (step * scale).round_ties_even();
        }
        let units = value / step;
        if coefficient > 0.0 && coefficient / scale == step && units.is_finite()
            && units + 2.0 <= 2f64.powi(53) / coefficient {
            let mut count = units.floor();
            let mut rounded = (count * coefficient) / scale;
            if rounded > value {
                count -= 1.0;
                rounded = (count * coefficient) / scale;
            }
            let following = ((count + 1.0) * coefficient) / scale;
            if following <= value {
                rounded = following;
                count += 1.0;
            }
            if mode == 1 && rounded < value { return Ok(((count + 1.0) * coefficient) / scale); }
            return Ok(rounded);
        }
    }
    round_exact(value, step, mode, offset, factor)
}

fn round_approved_delta(projected: f64, delta: f64, step: f64) -> Result<f64, String> {
    if projected * delta < 0.0 && delta.abs() >= projected.abs() {
        let opening = round_to_step(delta, step, 0, -projected, 1.0)?;
        return round_to_step(opening, 0.0, 0, projected, 1.0);
    }
    round_to_step(delta, step, 0, 0.0, 1.0)
}

fn round_delta(projected: f64, target: f64, lot: f64) -> Result<f64, String> {
    if target == 0.0 { return Ok(-projected); }
    if projected != 0.0 && projected * target < 0.0 {
        return round_to_step(round_to_step(target, lot, 0, 0.0, 1.0)?, 0.0, 0, projected, 1.0);
    }
    round_to_step(target, lot, 0, projected, 1.0)
}

fn leg_quantities(projected: f64, delta: f64) -> (f64, f64) {
    if projected != 0.0 && projected * delta < 0.0 {
        let close = pymin(projected.abs(), delta.abs());
        return (close, pymax(0.0, delta.abs() - close));
    }
    (0.0, delta.abs())
}

fn risk_increasing(projected: f64, delta: f64) -> f64 {
    let desired = projected + delta;
    if delta == 0.0 { return 0.0; }
    if projected == 0.0 { return delta.abs(); }
    if projected * desired < 0.0 { return pymax(0.0, delta.abs() - projected.abs()); }
    if projected * desired > 0.0 && desired.abs() > projected.abs() { return delta.abs(); }
    0.0
}

fn eligibility(projected: f64, delta: f64) -> f64 {
    let desired = projected + delta;
    if projected == 0.0 { return 0.0; }
    if desired == 0.0 { return delta; }
    if projected * desired > 0.0 && desired.abs() <= projected.abs() { return delta; }
    if projected * desired < 0.0 { return -projected; }
    0.0
}

fn symbol_cap(projected: f64, delta: f64, cap: f64) -> f64 {
    let desired = projected + delta;
    if desired == 0.0 || (projected != 0.0 && projected * desired > 0.0 && desired.abs() <= projected.abs()) {
        return delta;
    }
    if projected != 0.0 && projected * desired < 0.0 {
        return pymin(desired.abs(), cap).copysign(desired) - projected;
    }
    if projected.abs() >= cap { return 0.0; }
    pymin(desired.abs(), cap).copysign(desired) - projected
}

/// `scaled_target_increase`: keep the closing leg, scale and floor the increasing one.
fn scaled_increase(held: f64, requested: f64, factor: f64, lot: f64) -> Result<f64, String> {
    if factor == 1.0 { return Ok(requested); }
    let closing = if held * requested < 0.0 { pymin(held.abs(), requested.abs()) } else { 0.0 };
    let opening = round_to_step(requested.abs(), lot, 0, closing, factor)?;
    Ok(round_to_step(opening, 0.0, 0, -closing, 1.0)?.copysign(requested))
}

/// An insertion-ordered symbol map (the planner's dict of account positions).
#[derive(Clone)]
struct Map { q: Vec<f64>, on: Vec<bool>, ord: Vec<usize> }

impl Map {
    fn new(n: usize) -> Map { Map { q: vec![0.0; n], on: vec![false; n], ord: Vec::with_capacity(n) } }
    fn get(&self, j: usize) -> f64 { if self.on[j] { self.q[j] } else { 0.0 } }
    fn set(&mut self, j: usize, v: f64) {
        if !self.on[j] { self.on[j] = true; self.ord.push(j); }
        self.q[j] = v;
    }
}

/// `_account_metrics` of the positions, with positions[oj] = ov when given.
fn metrics(m: &Map, prices: &[f64], pv: &dyn Fn(usize) -> f64, capital: f64, over: Option<(usize, f64)>) -> [f64; 4] {
    let mut values = Vec::with_capacity(m.ord.len() + 1);
    let mut push = |j: usize, q: f64| {
        let px = prices[j];
        if q != 0.0 && px.is_finite() && px > 0.0 { values.push((q * px) * pv(j)); }
    };
    for &j in &m.ord {
        let q = match over { Some((oj, ov)) if oj == j => ov, _ => m.q[j] };
        push(j, q);
    }
    if let Some((oj, ov)) = over { if !m.on[oj] { push(oj, ov); } }
    [pysum(values.iter().map(|&v| pymax(v, 0.0))) / capital, pysum(values.iter().map(|&v| pymax(-v, 0.0))) / capital,
     pysum(values.iter().map(|v| v.abs())) / capital, pysum(values.iter().copied()) / capital]
}

enum Allowed { Yes, No, Err(i64, i64) }

fn delta_allowed(m: &Map, prices: &[f64], pv: &dyn Fn(usize) -> f64, capital: f64, caps: &[f64; 6], j: usize, delta: f64,
                 before: &[f64; 4]) -> Allowed {
    let after = metrics(m, prices, pv, capital, Some((j, m.get(j) + delta)));
    for k in 0..3 {
        let cap = caps[CAP_LONG + k];
        if cap.is_nan() { continue; }
        if !cap.is_finite() || cap < 0.0 { return Allowed::Err(TGE_CAP, k as i64); }
        if after[k] <= cap + 1e-12 || after[k] <= before[k] + 1e-12 { continue; }
        return Allowed::No;
    }
    let (max_net, min_net) = (caps[CAP_MAX_NET], caps[CAP_MIN_NET]);
    if !max_net.is_nan() && after[M_NET] > max_net + 1e-12 && after[M_NET] > before[M_NET] + 1e-12 { return Allowed::No; }
    if !min_net.is_nan() && after[M_NET] < min_net - 1e-12 && after[M_NET] < before[M_NET] - 1e-12 { return Allowed::No; }
    Allowed::Yes
}

/// `_apply_portfolio_caps`: (allowed delta, error).
fn portfolio_caps(m: &Map, prices: &[f64], pv: &dyn Fn(usize) -> f64, capital: f64, caps: &[f64; 6], j: usize, delta: f64)
    -> (f64, Option<(i64, i64)>) {
    let before = metrics(m, prices, pv, capital, None);
    match delta_allowed(m, prices, pv, capital, caps, j, delta, &before) {
        Allowed::Err(e, d) => return (0.0, Some((e, d))),
        Allowed::Yes => return (delta, None),
        Allowed::No => {}
    }
    let (mut low, mut high) = (0.0f64, 1.0f64);
    for _ in 0..60 {
        let middle = (low + high) / 2.0;
        match delta_allowed(m, prices, pv, capital, caps, j, delta * middle, &before) {
            Allowed::Err(e, d) => return (0.0, Some((e, d))),
            Allowed::Yes => low = middle,
            Allowed::No => high = middle,
        }
    }
    (delta * low, None)
}

#[derive(Clone, Copy)]
struct Candidate {
    proj: f64, tgt: f64, req: f64, rnd: f64, app: f64, fapp: f64, close: f64, open: f64,
    s: usize, j: usize, elig: bool, reason: i64,
}

/// One decision batch's inputs per strategy row (`reduce_only`: a live reduce-only decision row of the owner).
struct PlanRow { unit: u8, alloc: f64, sscore: f64, mpt: i64, nrank: usize, raw: Vec<f64>, elig: Vec<bool>, setup: Vec<f64>,
                 pos: Vec<f64>, work: Vec<f64>, won: Vec<bool>, reduce_only: bool }

/// `settled`: (row, symbol, target) of each decided cell already at its target (no candidate), whose target is still
/// the owner's newest decision.
struct Planned { cands: Vec<Candidate>, resid: [f64; 5], held: Vec<bool>, settled: Vec<(usize, usize, f64)>,
                 error: Option<(i64, i64, i64)> }

fn sort_before(cands: &[Candidate], rows: &[PlanRow], a: usize, b: usize) -> Option<bool> {
    let (ca, cb) = (&cands[a], &cands[b]);
    let ka = leg_quantities(ca.proj, ca.rnd).0 <= 0.0;
    let kb = leg_quantities(cb.proj, cb.rnd).0 <= 0.0;
    if ka != kb { return Some(!ka); }
    for step in 0..2 {
        let x = if step == 0 { rows[ca.s].sscore } else { rows[ca.s].setup[ca.j] };
        let y = if step == 0 { rows[cb.s].sscore } else { rows[cb.s].setup[cb.j] };
        if x.is_nan() != y.is_nan() { return Some(y.is_nan()); }
        if !x.is_nan() && -x != -y { return Some(-x < -y); }
    }
    None
}

/// `plan`: `target_planning.plan_targets` for the batch's strategies, in request order. `account` holds the
/// account book on entry. `pay` sizes a target, `pv` and `capital` value it for the limits.
#[allow(clippy::too_many_arguments)]
fn plan(rows: &[PlanRow], prices: &[f64], capital: f64, pay: &dyn Fn(usize) -> f64, pv: &dyn Fn(usize) -> f64, policy: &TargetPortfolio, caps: &[f64; 6],
        mut account: Map) -> Result<Planned, String> {
    let n_sym = prices.len();
    let lot = policy.lot;
    let fail = |e: i64, s: i64, j: i64| Planned { cands: Vec::new(), resid: [f64::NAN; 5], held: vec![false; n_sym],
                                                  settled: Vec::new(), error: Some((e, s, j)) };
    if !caps[CAP_MIN_NET].is_nan() && !caps[CAP_MAX_NET].is_nan() && caps[CAP_MIN_NET] > caps[CAP_MAX_NET] {
        return Ok(fail(TGE_NET_BOUNDS, -1, -1));
    }
    let mut held = vec![false; n_sym];
    let mut settled = Vec::new();
    let mut cands: Vec<Candidate> = Vec::new();
    for (s, row) in rows.iter().enumerate() {
        for &j in &policy.symbol_order {
            let rv = row.raw[j];
            if rv.is_nan() { continue; }
            if !rv.is_finite() { return Ok(fail(TGE_TARGET, s as i64, j as i64)); }
            let px = prices[j];
            if !(px.is_finite() && px > 0.0) { held[j] = true; continue; }
            let target = match row.unit {
                0 => rv,
                1 => rv / (px * pay(j)),
                _ => {
                    if !row.alloc.is_finite() || row.alloc <= 0.0 { return Ok(fail(TGE_ALLOC, s as i64, j as i64)); }
                    (rv * row.alloc) / (px * pay(j))
                }
            };
            let mut projected = row.pos[j] + if row.won[j] { row.work[j] } else { 0.0 };
            if projected.abs() <= 1e-12 { projected = 0.0; }
            let requested = target - projected;
            if requested.abs() <= 1e-12 {
                settled.push((s, j, target));
                continue;
            }
            if !(target.is_finite() && projected.is_finite() && requested.is_finite()) {
                return Err("a non-finite target plan is not supported".into());
            }
            cands.push(Candidate { proj: projected, tgt: target, req: requested, rnd: round_delta(projected, target, lot)?,
                app: 0.0, fapp: 0.0, close: 0.0, open: 0.0, s, j, elig: row.elig[j], reason: R_PLANNED });
        }
    }
    let n = cands.len();
    let mut perm: Vec<usize> = (0..n).collect();
    // the keys are unique: a stable sort on (closes first, scores with NaN last, strategy name, symbol)
    perm.sort_by(|&a, &b| {
        use std::cmp::Ordering::*;
        if a == b { return Equal; }
        match sort_before(&cands, rows, a, b) {
            Some(true) => Less,
            Some(false) => Greater,
            None => {
                let (ca, cb) = (&cands[a], &cands[b]);
                (rows[ca.s].nrank, policy.symbol_rank[ca.j]).cmp(&(rows[cb.s].nrank, policy.symbol_rank[cb.j]))
            }
        }
    });
    // the account book: the snapshot plus working orders, else attributed plus working
    if !account.ord.is_empty() {
        for row in rows {
            for j in 0..n_sym {
                if row.won[j] { let v = account.get(j) + row.work[j]; account.set(j, v); }
            }
        }
    } else {
        for row in rows {
            for j in 0..n_sym {
                let v = (account.get(j) + row.pos[j]) + if row.won[j] { row.work[j] } else { 0.0 };
                account.set(j, v);
            }
        }
    }
    let opening_book = account.clone();
    // preliminary: eligibility, MaxPerTurn, lot rounding
    let mut admitted = vec![0i64; rows.len()];
    for &c in &perm {
        let (s, projected) = (cands[c].s, cands[c].proj);
        let mut approved = cands[c].rnd;
        if !cands[c].elig { approved = eligibility(projected, approved); }
        let (close_q, open_q) = leg_quantities(projected, approved);
        if open_q > 0.0 && admitted[s] >= rows[s].mpt {
            approved = if close_q > 0.0 { -projected } else { 0.0 };
        }
        approved = round_approved_delta(projected, approved, lot)?;
        if approved.abs() <= 1e-12 { approved = 0.0; }
        cands[c].app = approved;
        if risk_increasing(projected, approved) > 0.0 { admitted[s] += 1; }
    }
    // symbols in first-appearance order, each with its candidates in plan order; a reduce-only owner's rejected (zero)
    // increase gives its symbol no place in that order (it would take shared room from a healthy owner's other symbol)
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut group_of = vec![usize::MAX; n_sym];
    let rejected = |c: usize| rows[cands[c].s].reduce_only && cands[c].app == 0.0;
    for pass in [false, true] {
        for &c in &perm {
            if rejected(c) != pass { continue; }
            let j = cands[c].j;
            if group_of[j] == usize::MAX { group_of[j] = groups.len(); groups.push((j, Vec::new())); }
            groups[group_of[j]].1.push(c);
        }
    }
    let mut forced = vec![false; n_sym];
    let symcap = caps[CAP_SYM];
    for (j, members) in &groups {
        let j = *j;
        let current = account.get(j);
        let net_delta = pysum(members.iter().map(|&c| cands[c].app));
        let has_cap = !symcap.is_nan();
        let mut cap_q = 0.0;
        let mut allowed = net_delta;
        if has_cap {
            if !symcap.is_finite() || symcap < 0.0 { return Ok(fail(TGE_SYMCAP, -1, -1)); }
            cap_q = (capital * symcap) / (prices[j] * pv(j));
            allowed = symbol_cap(current, net_delta, cap_q);
        }
        let (a, err) = portfolio_caps(&account, prices, pv, capital, caps, j, allowed);
        if let Some((e, d)) = err { return Ok(fail(e, -1, d)); }
        allowed = round_approved_delta(current, a, lot)?;
        if has_cap && current.abs() > cap_q && (current + allowed).abs() < current.abs() { forced[j] = true; }
        let excess = net_delta - allowed;
        if excess.abs() > 1e-12 {
            let direction = 1f64.copysign(excess);
            let mut remaining = excess.abs();
            for &c in members.iter().rev() {
                let delta = cands[c].app;
                if delta * direction <= 0.0 { continue; }
                let reduction = pymin(remaining, risk_increasing(cands[c].proj, delta));
                cands[c].app = delta - direction * reduction;
                remaining -= reduction;
                if remaining <= 1e-12 { break; }
            }
            if remaining > 1e-9 {
                // the risk-increasing legs cannot absorb the excess: the reduction legs stand (a forced breach)
                forced[j] = true;
                allowed = pysum(members.iter().map(|&c| cands[c].app));
            }
        }
        account.set(j, current + allowed);
    }
    // owned-exposure reduction, bound by bound (gross, long, short, max net, min net)
    const BOUNDS: [(usize, usize); 5] = [(M_GROSS, CAP_GROSS), (M_LONG, CAP_LONG), (M_SHORT, CAP_SHORT), (M_NET, CAP_MAX_NET),
                                         (M_NET, CAP_MIN_NET)];
    for (b, &(metric, cap)) in BOUNDS.iter().enumerate() {
        let bound = caps[cap];
        let lower = b == 4;
        if bound.is_nan() { continue; }
        for _ in 0..n + 1 {
            let value = metrics(&account, prices, pv, capital, None)[metric];
            let breach = if lower { value < bound - 1e-12 } else { value > bound + 1e-12 };
            if !breach { break; }
            let required = (value - bound).abs() * capital;
            let mut changed = false;
            for &c in perm.iter().rev() {
                let j = cands[c].j;
                let owner = cands[c].proj + cands[c].app;
                let acct = account.get(j);
                if (metric == M_LONG || (metric == M_NET && !lower)) && !(owner > 0.0 && acct > 0.0) { continue; }
                if (metric == M_SHORT || (metric == M_NET && lower)) && !(owner < 0.0 && acct < 0.0) { continue; }
                if metric == M_GROSS && (owner == 0.0 || owner * acct <= 0.0) { continue; }
                let need = round_to_step(pymax(0.0, required / (prices[j] * pv(j)) - 1e-12), lot, 1, 0.0, 1.0)?;
                if !need.is_finite() { return Err("a non-finite target plan is not supported".into()); }
                let remove = pymin(pymin(owner.abs(), acct.abs()), need);
                if remove <= 0.0 { continue; }
                let signed = -remove.copysign(owner);
                cands[c].app += signed;
                account.set(j, acct + signed);
                forced[j] = true;
                changed = true;
                break;
            }
            if !changed { break; }
        }
    }
    // finalize: lot rounding, deadband, reasons
    for &c in &perm {
        let j = cands[c].j;
        let (projected, target, requested) = (cands[c].proj, cands[c].tgt, cands[c].req);
        let mut approved = round_approved_delta(projected, cands[c].app, lot)?;
        let constrained = !(approved == requested
            || (approved.is_finite() && requested.is_finite() && (requested - approved).abs() <= 1e-12));
        let trade_value = (approved.abs() * prices[j]) * pv(j);
        let bypass = target == 0.0 || (projected != 0.0 && projected * target < 0.0) || forced[j];
        let in_band = !bypass && policy.drift_band > 0.0 && projected * target > 0.0
            && (target - projected).abs() <= policy.drift_band * target.abs();
        let below = in_band || (!bypass && ((policy.min_delta_weight > 0.0 && trade_value / capital < policy.min_delta_weight)
            || (policy.min_trade_value > 0.0 && trade_value < policy.min_trade_value)));
        if below { approved = 0.0; }
        let (close_q, open_q) = leg_quantities(projected, approved);
        cands[c].fapp = approved;
        cands[c].close = close_q;
        cands[c].open = open_q;
        cands[c].reason = if below { R_BELOW } else if !cands[c].elig && constrained { R_INELIGIBLE }
            else if constrained { R_CONSTRAINED } else { R_PLANNED };
    }
    // diagnostics: the bounds' residuals of the executable plan
    let mut after = opening_book;
    for &c in &perm {
        let j = cands[c].j;
        let v = after.get(j) + cands[c].fapp;
        after.set(j, v);
    }
    let cur = metrics(&after, prices, pv, capital, None);
    let mut resid = [f64::NAN; 5];
    for (b, &(metric, cap)) in BOUNDS.iter().enumerate() {
        let bound = caps[cap];
        if bound.is_nan() { continue; }
        let r = if b == 4 { pymax(0.0, bound - cur[metric]) } else { pymax(0.0, cur[metric] - bound) };
        if r > 1e-12 { resid[b] = r; }
    }
    let ordered: Vec<Candidate> = perm.iter().map(|&c| cands[c]).collect();
    Ok(Planned { cands: ordered, resid, held, settled, error: None })
}

/// `mu`: the lot's FuturesMargin per share, frozen when it opened (0 without collateral).
#[derive(Clone, Copy)]
struct Lot { side: f64, q: f64, fpx: f64, xpx: f64, bar: usize, comm: f64, div: f64, mu: f64, rate: f64 }

/// Target-mode state and records carried across bars.
pub struct TargetBook {
    n_sym: usize,
    /// Per strategy: a target strategy.
    pub is_target: Vec<bool>,
    seq: i64,
    lots: Vec<VecDeque<Lot>>,
    prior_seq: Vec<i64>,
    prior: Vec<f64>,
    work_seq: Vec<i64>,
    work: Vec<f64>,
    /// E2: the FuturesMargin per share frozen at the decision a working remainder's opening came from (NaN: none), so
    /// a remainder carried to a later bar without a new decision keeps its decision's unit (R4.6).
    work_mu: Vec<f64>,
    /// Valuation prices of this bar and the previous close's ([PY] W.vopen, W.vclose, St.PVC, St.MK, W.carried).
    vopen: Vec<f64>,
    vclose: Vec<f64>,
    pvc: Vec<f64>,
    mk: Vec<f64>,
    carried: Vec<bool>,
    /// E8: the shares the bar's target orders already took from each symbol's volume budget ([PY] W.tvol), reset at
    /// bar start; NextOpen and ThisClose orders of one bar share it.
    tvol: Vec<f64>,
    /// The book at the previous close: the account cash there (before this bar's balance interest, ex-date dividends
    /// and open trading) and each held slot's signed shares in this bar's split units.
    snap_cash: f64,
    /// E2: the account's native futures free cash at the previous close (the plain cash without collateral).
    snap_free: f64,
    snap_cash_strat: Vec<f64>,
    /// Each strategy's equity at the previous close (with trackers only): a tracker's NextOpen and NextClose sizing.
    snap_equity: Vec<f64>,
    snap: Vec<(usize, f64)>,
    reads_positions: bool,
    snap_positions: Vec<AggItem>,
    td: Vec<[f64; NTD]>,
    ts: Vec<i64>,
    ta: Vec<[f64; NTA]>,
    tf: Vec<[f64; NTF]>,
    te: Vec<[f64; NEP]>,
    /// With currencies: each TA row's planning rate, each TF row's fill rate, each TE row's entry and exit rate.
    ta_rate: Vec<f64>,
    tf_rate: Vec<f64>,
    te_rate: Vec<[f64; 2]>,
    /// (node, symbol) -> the formula on the whole grid, for a decision row outside the symbol's data range: [PY]
    /// evaluates targets on the dense matrix, where such a row is NaN input, not a missing value.
    outside: HashMap<(usize, usize), crate::rt::Kept<'static>>,
    /// 46.4: per StatsGroup, its formula caps (GROUP_CAPS order) on the previous close's book, for the fill checks of
    /// a group of target members ([PY] driver.py _eval_stats_group_cap_rules before the NextOpen fills).
    gcaps: Vec<[Option<f64>; 4]>,
    /// symbol -> the static inputs of a runtime target formula on the whole grid (the same rule as `outside`).
    outside_rt: HashMap<usize, crate::rt::KeptColumns<'static>>,
    /// Stage 1c: this row's target settlement legs' outcomes, (input ordinal, failure reason or None); the engine's
    /// close phase reports them with the order-mode legs' ([PY] driver.py _close_phase_end).
    pub settle_report: Vec<(usize, Option<String>)>,
}

/// Event holdings: a target book's state before a dry-run open (`TargetBook::dry_save`); the lots of held cells only.
pub(super) struct TargetKeep {
    seq: i64, lots: Vec<(usize, VecDeque<Lot>)>, prior_seq: Vec<i64>, prior: Vec<f64>, work_seq: Vec<i64>, work: Vec<f64>,
    work_mu: Vec<f64>, vopen: Vec<f64>, vclose: Vec<f64>, pvc: Vec<f64>, mk: Vec<f64>, carried: Vec<bool>, tvol: Vec<f64>,
    snap_cash: f64, snap_free: f64, snap_cash_strat: Vec<f64>, snap_equity: Vec<f64>, snap: Vec<(usize, f64)>,
    snap_positions: Vec<AggItem>, gcaps: Vec<[Option<f64>; 4]>, settle_report: Vec<(usize, Option<String>)>,
    records: [usize; 5],
}

/// The target run's records, as the planes `program.target_records` reads: the tables row-major and flat (rows of
/// NTD, NTA, NTF and NEP values), handed to Python as arrays.
#[derive(Default)]
pub struct TargetRecords {
    pub td: Vec<f64>,
    pub ts: Vec<i64>,
    pub ta: Vec<f64>,
    pub tf: Vec<f64>,
    pub te: Vec<f64>,
    /// The rates of the TA, TF and TE rows (`TargetBook`).
    pub rates: [Vec<f64>; 3],
    /// (strategy, symbol, insertion rank, value) of the prior targets; (strategy, symbol, side, shares) of open slots.
    pub prior: Vec<(usize, usize, i64, f64)>,
    pub open: Vec<(usize, usize, f64, f64)>,
    /// Each symbol's valuation close on the last row (the carried mark on a wholly missing or quarantined bar).
    pub marks: Vec<f64>,
}

/// The money and book a fill changes, passed down from the bar loop.
pub struct Money<'m> {
    pub cash: &'m mut f64,
    pub realized: &'m mut [f64],
    pub cum_comm: &'m mut [f64],
    pub exited: &'m mut [bool],
    pub exited_list: &'m mut Vec<usize>,
}

/// A fill's book changes; `legs` are the closed and opened quantities with their sides and `episodes` the range of
/// `te` rows it closed ([PY] TargetFillResult legs, closed_episodes).
struct FillResult { closed: f64, opened: f64, realized: f64, principal: f64, fee: f64, legs: [(f64, f64); 2],
                    episodes: std::ops::Range<usize> }

impl TargetBook {
    pub(super) fn new(spec: &PortfolioSpec, n_sym: usize, reads_aggregate: &[bool]) -> TargetBook {
        let cells = spec.strategies.len() * n_sym;
        let reads_positions = spec.strategies.iter().any(|st| st.target.is_some()
            && [NEXT_OPEN, THIS_CLOSE].iter().any(|&b| target_formula(st, b).is_some_and(|id| reads_aggregate[id])));
        TargetBook { n_sym, is_target: spec.strategies.iter().map(|st| st.target.is_some()).collect(), seq: 0,
            lots: vec![VecDeque::new(); cells], prior_seq: vec![-1; cells], prior: vec![0.0; cells],
            work_seq: vec![-1; cells], work: vec![0.0; cells], work_mu: vec![f64::NAN; cells], vopen: vec![f64::NAN; n_sym], vclose: vec![f64::NAN; n_sym],
            pvc: vec![f64::NAN; n_sym], mk: vec![f64::NAN; n_sym], carried: vec![false; n_sym], tvol: vec![0.0; n_sym], snap_cash: f64::NAN, snap_free: f64::NAN, snap_cash_strat: Vec::new(), snap: Vec::new(),
            snap_equity: vec![0.0; spec.strategies.len()], reads_positions, snap_positions: Vec::new(),
            td: Vec::new(), ts: Vec::new(), ta: Vec::new(), tf: Vec::new(), te: Vec::new(), ta_rate: Vec::new(), tf_rate: Vec::new(), te_rate: Vec::new(), outside: HashMap::new(),
            outside_rt: HashMap::new(), gcaps: vec![[None; 4]; spec.stats_groups.len()], settle_report: Vec::new() }
    }

    /// Evaluate the target formulas over the whole grid for symbols whose data covers only part of it.
    pub(super) fn prepare(&mut self, cx: &Ctx, local: &Local, n_rows: usize) -> Result<(), String> {
        // Each target strategy's formula roots beside the symbols it may trade: a decision row evaluates a target
        // formula only for the strategy's own symbols (the same scope test as `boundary`), so a symbol no target
        // strategy may hold needs no column of its own prepared.
        let targets: Vec<(&Option<Vec<String>>, Vec<usize>)> = cx.spec.strategies.iter()
            .filter(|st| st.target.is_some())
            .map(|st| (&st.symbols, ["quantity_expr", "target_next_open", "target_this_close", "setup_score"].iter()
                .filter_map(|name| field(st, name))
                .filter(|&id| !matches!(cx.program.nodes[id].op, Op::Const(_))).collect()))
            .collect();
        for j in 0..self.n_sym {
            let (first, len) = (local.first[j], local.len[j]);
            if len == n_rows { continue; }
            let mut roots: Vec<usize> = Vec::new();
            for (symbols, ids) in &targets {
                if symbols.as_ref().is_some_and(|list| !list.iter().any(|name| name == &cx.symbols[j].name)) { continue; }
                for &id in ids {
                    if !roots.contains(&id) { roots.push(id); }
                }
            }
            if roots.is_empty() { continue; }
            // The imported MaxExposure book can use its existing aligned Extern/calendar columns
            // when the only absent rows precede even the first NextOpen decision.
            let covered = !cx.spec.stats_groups.is_empty() && first <= cx.spec.start_row.saturating_sub(1)
                && first + len == n_rows;
            // A calendar leaf is one series over the whole grid (`ColData::Shared` of every grid row): a date has its
            // calendar value whether or not the symbol has a bar there, so the padded copy reads the series itself.
            let grid_leaf = |k: usize| cx.program.nodes[k].clock == crate::ir::Clock::Base
                && matches!(cx.symbols[j].columns.get(&k), Some(crate::data::ColData::Shared { data, .. }) if data.len() == n_rows);
            if covered && roots.iter().all(|&id| dense_safe(cx.program, id)) { continue; }
            for &id in &roots {
                if !dense_safe(cx.program, id) {
                    return Err(format!("target mode: a target formula with a clock or cross-sectional read on the \
                        partial data range of {} is not supported yet", cx.symbols[j].name));
                }
            }
            let mut sym = cx.symbols[j].clone();
            sym.reuse = None;
            sym.first_row = 0;
            let pad_buf = |col: &crate::data::FloatBuf<'_>| -> Vec<f64> {
                let mut out = vec![f64::NAN; n_rows];
                for i in 0..col.len() { out[first + i] = col.at(i); }
                out
            };
            let pad_col = |col: &crate::data::ColData<'_>| -> Vec<f64> {
                let mut out = vec![f64::NAN; n_rows];
                let vals = col.to_vec_f64();
                out[first..first + vals.len()].copy_from_slice(&vals);
                out
            };
            let base = &cx.symbols[j].base;
            sym.base = crate::data::Bars::from_vecs(cx.grid_ms.clone(), pad_buf(&base.o), pad_buf(&base.h), pad_buf(&base.l),
                                                    pad_buf(&base.c), pad_buf(&base.v));
            for (&k, col) in sym.columns.iter_mut() {
                if grid_leaf(k) {
                    if let crate::data::ColData::Shared { data, .. } = col {
                        *col = crate::data::ColData::Shared { data: data.clone(), offset: 0, len: n_rows };
                        continue;
                    }
                }
                if col.len() == len { *col = crate::data::ColData::Dense(pad_col(col)); }
            }
            // An Extern read is a value of the source symbol's own grid row, so the rows this symbol lacks still
            // have one: project the source's prepared column over the whole grid, by the rule `panel::prepare`
            // uses inside the range (NaN only where the source itself has no bar).
            for id in extern_reads(cx.program, &roots) {
                let Op::Extern(name) = &cx.program.nodes[id].op else { unreachable!() };
                let source = cx.symbols.iter().position(|s| s.name.eq_ignore_ascii_case(name))
                    .ok_or_else(|| format!("Extern symbol {name:?} is absent"))?;
                let column = cx.symbols[source].columns.get(&id).ok_or_else(|| format!("target mode: an Extern \
                    read the panel did not prepare, on the partial data range of {}, is not supported yet",
                    cx.symbols[j].name))?.to_vec_f64();
                let src_first = local.first[source];
                sym.columns.insert(id, crate::data::ColData::Dense((0..n_rows).map(|r| r.checked_sub(src_first)
                    .and_then(|i| column.get(i).copied()).unwrap_or(f64::NAN)).collect()));
            }
            let mut ev = SymbolEval::new(cx.program, &sym);
            for &id in &roots {
                if runtime(cx.program, id) {
                    for leaf in frontier(cx.program, &[id]) {
                        let column = ev.column(leaf)?;
                        self.outside_rt.entry(j).or_default().insert(leaf, crate::rt::Kept::from_base_slice(column));
                    }
                    continue;
                }
                let column = ev.column(id)?;
                self.outside.insert((id, j), crate::rt::Kept::from_base_slice(column));
            }
        }
        Ok(())
    }

    /// A target formula on the decision row: its column, or (outside the symbol's range) the dense value. A runtime
    /// formula (C14) reads the decision's book as the cell's strategy sees it.
    #[allow(clippy::too_many_arguments)]
    fn formula_at(&self, cx: &Ctx, id: usize, j: usize, local: &Local, row: usize, si: usize, book: Option<&DecisionBook<'_>>)
        -> Result<f64, String> {
        if let Op::Const(v) = cx.program.nodes[id].op { return Ok(v); }
        let i = local.at(j, row);
        if let Some(book) = book.filter(|_| runtime(cx.program, id)) {
            let k = si * self.n_sym + j;
            let denom = if book.equity.is_finite() && book.equity != 0.0 { book.equity } else { 1.0 };
            let side = sign(book.signed[k]);
            let mut ctx = PosCtx { position_shares: book.signed[k].abs(), side, portfolio_equity: book.equity,
                portfolio_cash: book.cash[si], portfolio_netexp: (book.long + book.short) / denom,
                portfolio_longexp: book.long / denom, portfolio_shortexp: book.short / denom,
                portfolio_grossexp: (book.long - book.short) / denom, portfolio_poscount: book.count[si],
                ..PosCtx::default() };
            if cx.statistics_on { ctx.statistics = target_statistics(cx, &[si], false, None); }
            let env = TargetEnv { cx, si, local, row, positions: book.positions };
            let name = &cx.spec.strategies[si].name;
            let fail = |e: String| format!("{name}: target formula node {id}, row {row}: {e}");
            if i != usize::MAX { return crate::rt::eval_with(cx.program, &cx.cols[j], id, Some(i), &ctx, &env).map_err(fail); }
            return match self.outside_rt.get(&j) {
                Some(columns) => crate::rt::eval_with(cx.program, columns, id, Some(row), &ctx, &env).map_err(fail),
                None => crate::rt::eval_with(cx.program, &crate::rt::KeptColumns::default(), id, None, &ctx, &env)
                    .map_err(fail),
            };
        }
        if i != usize::MAX { return Ok(cx.cols[j][&id].at(i)); }
        Ok(self.outside.get(&(id, j)).map_or(f64::NAN, |column| column.at(row)))
    }

    fn next_seq(&mut self) -> i64 { let k = self.seq; self.seq += 1; k }

    fn work_set(&mut self, k: usize, v: f64) {
        if self.work_seq[k] < 0 { self.work_seq[k] = self.next_seq(); }
        self.work[k] = v;
    }

    fn work_pop(&mut self, k: usize) { self.work_seq[k] = -1; self.work[k] = 0.0; self.work_mu[k] = f64::NAN; }

    /// [PY] kernel _valuation_rows: raw rows, except a wholly missing bar from the symbol's carry row on, valued at its
    /// last valid close.
    pub(super) fn begin_bar(&mut self, cx: &Ctx, local: &Local, t: usize) {
        self.tvol.fill(0.0);
        for j in 0..self.n_sym {
            let i = local.at(j, t);
            let symbol = &cx.symbols[j];
            let b = symbol.execution();
            let (o, h, l, c) = if i == usize::MAX { (f64::NAN, f64::NAN, f64::NAN, f64::NAN) } else { (b.o(i), b.h(i), b.l(i), b.c(i)) };
            self.vopen[j] = o;
            self.vclose[j] = c;
            self.carried[j] = false;
            let from = cx.spec.carry_from.get(j).copied().unwrap_or(usize::MAX);
            let malformed = i != usize::MAX && symbol.malformed_at(i);
            if cx.spec.mask_invalid_prices && malformed {
                self.vopen[j] = self.mk[j];
                self.vclose[j] = self.mk[j];
                continue;
            }
            if cx.spec.mask_invalid_prices && c.is_finite() && c > 0.0 { self.mk[j] = c; }
            if from == usize::MAX || from >= cx.grid_ms.len() { continue; }
            if [o, h, l, c].iter().all(|v| v.is_finite() && *v > 0.0) { self.mk[j] = c; continue; }
            if t < from { continue; }
            if o.is_nan() && h.is_nan() && l.is_nan() && c.is_nan() {
                let mk = self.mk[j];
                if mk.is_finite() && mk > 0.0 {
                    self.vopen[j] = mk;
                    self.vclose[j] = mk;
                }
                let v = self.vclose[j];
                self.carried[j] = v.is_finite() && v > 0.0;
            }
        }
    }

    /// Record each strategy's cash at the previous close, before this bar's balance interest (as the shared `cash`
    /// handed to `snapshot`): separate strategy cash only.
    pub(super) fn snapshot_strategy_cash(&mut self, cx: &Ctx) {
        if !cx.spec.shared_cash { self.snap_cash_strat.clone_from(&cx.strategy_cash.borrow()); }
    }

    /// Record the previous close's book (RUST_CORE_SEMANTICS 10.x): a NextOpen decision sizes from it.
    pub(super) fn snapshot(&mut self, cx: &Ctx, pos: &Book, cash: f64, realized: &[f64], cum_comm: &[f64]) {
        self.snap_cash = cash;
        self.snap_free = if cx.margin_on { cx.collateral_free_cash(pos, cash, None) } else { cash };
        if cx.spec.strategies.iter().any(|st| st.tracker && st.target.is_some()) {
            // every strategy's equity at the previous close's marks, before the open's credits and fills
            for si in 0..cx.spec.strategies.len() {
                self.snap_equity[si] = seed_strategy_equity(cx, pos, &self.pvc, realized, cum_comm, si);
            }
        }
        self.snap.clear();
        // (a tracker decides on its own live book)
        for &k in pos.active.iter().filter(|&&k| !cx.spec.strategies[k / self.n_sym].tracker) {
            let p = pos[k].as_ref().unwrap();
            self.snap.push((k, p.side_of(&cx.spec.strategies[k / self.n_sym]) * p.shares));
        }
    }

    /// Keep the previous close's item shares and prices in that row's units, before applying this bar's splits.
    pub(super) fn snapshot_positions(&mut self, cx: &Ctx, pos: &Book) {
        if !self.reads_positions { return; }
        self.snap_positions.clear();
        self.snap_positions.extend(pos.active.iter().map(|&k| position_item(cx, k, pos[k].as_ref().unwrap())));
    }

    pub(super) fn end_bar(&mut self) { self.pvc.copy_from_slice(&self.vclose); }

    /// Event holdings: the state a dry-run open can change, kept at the close before it (`dry_restore` puts it back).
    /// The prepared whole-grid columns never change; the records keep their lengths.
    pub(super) fn dry_save(&self) -> TargetKeep {
        // Every field named: a new one fails to compile until it is kept or listed as constant here.
        let TargetBook { n_sym: _, is_target: _, reads_positions: _, outside: _, outside_rt: _, seq, lots, prior_seq,
            prior, work_seq, work, work_mu, vopen, vclose, pvc, mk, carried, tvol, snap_cash, snap_free, snap_cash_strat,
            snap_equity, snap, snap_positions, td, ts, ta, tf, te, gcaps, settle_report, ta_rate: _, tf_rate: _, te_rate: _ } = self;
        TargetKeep {
            seq: *seq, lots: lots.iter().enumerate().filter(|(_, l)| !l.is_empty()).map(|(k, l)| (k, l.clone())).collect(),
            prior_seq: prior_seq.clone(), prior: prior.clone(), work_seq: work_seq.clone(), work: work.clone(),
            work_mu: work_mu.clone(), vopen: vopen.clone(), vclose: vclose.clone(), pvc: pvc.clone(), mk: mk.clone(),
            carried: carried.clone(), tvol: tvol.clone(), snap_cash: *snap_cash, snap_free: *snap_free,
            snap_cash_strat: snap_cash_strat.clone(), snap_equity: snap_equity.clone(), snap: snap.clone(),
            snap_positions: snap_positions.clone(), gcaps: gcaps.clone(), settle_report: settle_report.clone(),
            records: [td.len(), ts.len(), ta.len(), tf.len(), te.len()],
        }
    }

    pub(super) fn dry_restore(&mut self, keep: TargetKeep) {
        for lots in self.lots.iter_mut() { lots.clear(); }
        for (k, lots) in keep.lots { self.lots[k] = lots; }
        (self.seq, self.prior_seq, self.prior, self.work_seq, self.work, self.work_mu) =
            (keep.seq, keep.prior_seq, keep.prior, keep.work_seq, keep.work, keep.work_mu);
        (self.vopen, self.vclose, self.pvc, self.mk, self.carried, self.tvol) =
            (keep.vopen, keep.vclose, keep.pvc, keep.mk, keep.carried, keep.tvol);
        (self.snap_cash, self.snap_free, self.snap_cash_strat, self.snap_equity, self.snap, self.snap_positions) =
            (keep.snap_cash, keep.snap_free, keep.snap_cash_strat, keep.snap_equity, keep.snap, keep.snap_positions);
        (self.gcaps, self.settle_report) = (keep.gcaps, keep.settle_report);
        let [td, ts, ta, tf, te] = keep.records;
        self.td.truncate(td);
        self.ts.truncate(ts);
        self.ta.truncate(ta);
        self.tf.truncate(tf);
        self.te.truncate(te);
        self.ta_rate.truncate(ta);
        self.tf_rate.truncate(tf);
        self.te_rate.truncate(te);
    }

    /// A split at bar start: the valuation mark and previous valuation close are prices, divided as the engine's own
    /// carried mark is (a quarantined split bar is valued at the mark in the new units). [PY] kernel _split_adjust
    /// divides them only for a carrying symbol.
    pub(super) fn split_marks(&mut self, j: usize, ratio: f64) {
        if self.mk[j].is_finite() { self.mk[j] /= ratio; }
        if self.pvc[j].is_finite() { self.pvc[j] /= ratio; }
    }

    /// An ex-date dividend of a held target slot ([PY] kernel _dividend_charge, TargetState.accrue_dividend): each
    /// lot's signed quantity times the amount and the point value, carried to its closing episodes.
    pub(super) fn accrue_dividend(&mut self, k: usize, dividend: f64, pv: f64) {
        for lot in self.lots[k].iter_mut() { lot.div += ((lot.side * lot.q) * dividend) * pv; }
    }

    /// A split of a held target slot ([PY] TargetState.adjust_split): lot quantities times the ratio, prices divided.
    pub(super) fn split_lots(&mut self, k: usize, ratio: f64) {
        for lot in self.lots[k].iter_mut() {
            lot.q *= ratio;
            lot.fpx /= ratio;
            lot.xpx /= ratio;
        }
        // a working remainder and the saved prior target are share counts too ([PY] leaves them in the old units)
        if self.work_seq[k] >= 0 { self.work[k] *= ratio; }
        if self.prior_seq[k] >= 0 { self.prior[k] *= ratio; }
    }

    /// A liquidation's raw price: the valid close, else the carried mark, else none ([PY] the kernel's settlement).
    pub(super) fn settle_price(&self, cx: &Ctx, local: &Local, t: usize, j: usize) -> Option<f64> {
        let i = local.at(j, t);
        if i != usize::MAX {
            let b = cx.symbols[j].execution();
            if [b.o(i), b.h(i), b.l(i), b.c(i)].iter().all(|v| v.is_finite() && *v > 0.0) { return Some(b.c(i)); }
        }
        self.carried[j].then(|| self.vclose[j])
    }

    /// Whether the symbol's row holds a carried valuation mark.
    pub(super) fn is_carried(&self, j: usize) -> bool { self.carried[j] }

    pub(super) fn carried_price(&self, j: usize) -> f64 { self.vclose[j] }

    /// `_tgt_fill` / apply_target_fill. `mu`: the FuturesMargin per share an opened lot keeps (0 without collateral).
    #[allow(clippy::too_many_arguments)]
    fn fill(&mut self, cx: &Ctx, pos: &mut Book, money: &mut Money, t: usize, si: usize, j: usize, q: f64, fpx: f64,
            xpx: f64, comm: f64, settle: bool, mu: f64) -> Result<FillResult, String> {
        let lots_error = || "target lots that do not reconcile are not supported".to_string();
        // a delisting's cash settlement may pay nothing; every market fill needs a positive price
        let floor_ok = |px: f64| if settle { px >= 0.0 } else { px > 0.0 };
        if !(q.is_finite() && fpx.is_finite() && xpx.is_finite() && comm.is_finite()) || q == 0.0 || !floor_ok(fpx)
            || !floor_ok(xpx) {
            return Err("an invalid target fill is not supported".into());
        }
        let k = si * self.n_sym + j;
        let fs = if q > 0.0 { 1.0 } else { -1.0 };
        let fq = q.abs();
        let (cs, cq) = pos[k].as_ref().map_or((0.0, 0.0), |p| (p.tside, p.shares));
        let close_q = if cq > 0.0 && fs != cs { pymin(cq, fq) } else { 0.0 };
        let open_q = fq - close_q;
        let close_fee = (comm * close_q) / fq;
        let open_fee = comm - close_fee;
        let mut realized = 0.0;
        let te_from = self.te.len();
        if close_q < cq || close_q == 0.0 {
            let total = pysum(self.lots[k].iter().map(|l| l.q));
            if (total - cq).abs() > 1e-10 { return Err(lots_error()); }
        }
        if close_q > 0.0 {
            let full_close = close_q == cq;
            let mut remaining = close_q;
            let mut lot_scale = 0.0f64;
            while remaining > 1e-12 || (full_close && !self.lots[k].is_empty()) {
                let last = self.lots[k].len() == 1;
                let Some(lot) = self.lots[k].front().copied() else { return Err(lots_error()); };
                lot_scale = if lot.q > lot_scale { lot.q } else { lot_scale };
                let mut taken = pymin(lot.q, remaining);
                if full_close {
                    taken = lot.q;
                    if last {
                        if (lot.q - remaining).abs() > 1e-12 * lot_scale { return Err(lots_error()); }
                        taken = if remaining > 0.0 { remaining } else { 0.0 };
                    }
                }
                let entry_fee = if full_close { lot.comm } else { (lot.comm * taken) / lot.q };
                let exit_fee = (close_fee * taken) / close_q;
                let dividend = if full_close { lot.div } else { (lot.div * taken) / lot.q };
                let gross = ((lot.side * taken) * (xpx - cx.paid_at(j, lot.xpx, lot.rate))) * cx.pv(j);
                self.te.push([si as f64, j as f64, lot.side, taken, lot.xpx, xpx, lot.bar as f64, t as f64, gross, entry_fee,
                              exit_fee, dividend]);
                self.te_rate.push([lot.rate, cx.rate(j)]);
                realized += gross;
                remaining -= taken;
                if full_close || taken >= lot.q - 1e-12 {
                    self.lots[k].pop_front();
                } else {
                    let front = self.lots[k].front_mut().unwrap();
                    front.q = lot.q - taken;
                    front.comm = lot.comm - entry_fee;
                    front.div = lot.div - dividend;
                }
            }
        }
        let remaining_old = cq - close_q;
        if open_q > 0.0 {
            if !mu.is_finite() {
                return Err(format!("{}: FuturesMargin must evaluate to a finite dollar amount", cx.spec.strategies[si].name));
            }
            self.lots[k].push_back(Lot { side: fs, q: open_q, fpx, xpx, bar: t, comm: open_fee, div: 0.0, mu, rate: cx.rate(j) });
        }
        let new_q = remaining_old + open_q;
        if new_q <= 1e-12 {
            pos.clear(k);
            self.lots[k].clear();
        } else {
            let new_side = if remaining_old > 0.0 { cs } else { fs };
            if self.lots[k].iter().any(|l| l.side != new_side) { return Err(lots_error()); }
            let s0 = pysum(self.lots[k].iter().map(|l| l.q));
            let s1 = pysum(self.lots[k].iter().map(|l| l.q * l.fpx));
            let s2 = pysum(self.lots[k].iter().map(|l| l.q * l.xpx));
            if pos[k].is_none() { pos.open(k, target_slot(t)); }
            let p = pos.get_mut(k).unwrap();
            p.shares = s0;
            p.raw_fill = s1 / s0;
            p.anchor = s1 / s0;
            p.fill_price = s2 / s0;
            if !cx.spec.rates.is_empty() { p.rate = pysum(self.lots[k].iter().map(|l| l.q * l.xpx * l.rate)) / s2; }
            p.tside = new_side;
            if cx.margin_on {
                // E2: the slot's collateral is its lots' frozen units, FIFO; a slot mixing principal lots with
                // collateral lots has no settled native behavior (as an ordinary pyramid add, R4.6)
                let lots = &self.lots[k];
                if lots.iter().any(|l| l.mu == 0.0) && lots.iter().any(|l| l.mu != 0.0) {
                    return Err("FuturesMargin add mixes principal fallback and collateral or cancels signed collateral; \
                                native behavior is unsettled".into());
                }
                p.margin_unit = pysum(lots.iter().map(|l| l.q * l.mu)) / s0;
            }
        }
        let principal = ((-q) * xpx) * cx.pv(j);
        let fee = -comm;
        if !cx.spec.strategies[si].tracker {
            // (a tracker's fill moves only its own book: its realized P&L and commissions)
            *money.cash += principal;
            cx.cash_delta(si, principal, *money.cash);
            *money.cash += fee;
            cx.cash_delta(si, fee, *money.cash);
            cx.paid_now(si, j, principal + fee);
        }
        Ok(FillResult { closed: close_q, opened: open_q, realized, principal, fee, legs: [(cs, close_q), (fs, open_q)],
                        episodes: te_from..self.te.len() })
    }

    /// [PY] _target_quantity_filled: what this bar's target fills of the slot already closed (`exit`) or opened on
    /// `side`, summed oldest first.
    fn quantity_filled(&self, t: usize, si: usize, j: usize, side: f64, exit: bool) -> f64 {
        let mut parts: Vec<f64> = Vec::new();
        for row in self.tf.iter().rev() {
            if row[5] as usize != t { break; }
            if row[3] != si as f64 || row[4] != j as f64 { continue; }
            let direction = row[6] * side;
            if exit && direction < 0.0 { parts.push(row[12]); } else if !exit && direction > 0.0 { parts.push(row[13]); }
        }
        pysum(parts.into_iter().rev())
    }

    /// [PY] step_inputs target_caps on a covered bar: the shares the broker filled for the slot's order, less what
    /// this bar's earlier target fills took of it (zero without a report).
    fn fill_cap(&self, cx: &Ctx, t: usize, si: usize, j: usize, action: &str, side: f64, kind: &str) -> f64 {
        let reported = cx.spec.orders_step_inputs.as_ref().and_then(|inputs| inputs.fill_corrections.get(&t))
            .and_then(|feedback| feedback.target.iter().find(|w| w.0 == si && w.1 == j && w.2 == action
                && w.3 as f64 == side && w.4 == kind)).map_or(0.0, |w| w.5);
        pymax(0.0, reported - self.quantity_filled(t, si, j, side, action == "exit"))
    }

    /// [PY] driver.py seed: whether the slot's FIFO lots are exactly these (TargetLot equality).
    pub(super) fn seed_lots_match(&self, k: usize, side: f64, lots: &[[f64; 6]]) -> bool {
        self.lots[k].len() == lots.len() && self.lots[k].iter().zip(lots).all(|(l, w)| {
            l.side == side && l.q == w[0] && l.bar as f64 == w[1] && l.xpx == w[2] && l.fpx == w[3] && l.comm == w[4]
                && l.div == w[5]
        })
    }

    /// The slot's lots in seed form ([quantity, opened row, execution price, formula price, commission, dividends]).
    pub(super) fn lots_of(&self, k: usize) -> Vec<[f64; 6]> {
        self.lots[k].iter().map(|l| [l.q, l.bar as f64, l.xpx, l.fpx, l.comm, l.div]).collect()
    }

    /// [PY] driver.py deferred target entry: the adopted shares leave the slot's working order.
    pub(super) fn trim_work(&mut self, k: usize, quantity: f64) {
        if self.work_seq[k] < 0 { return; }
        let rest = self.work[k] - quantity;
        if rest.abs() > 1e-12 { self.work[k] = rest; } else { self.work_pop(k); }
    }

    /// [PY] driver.py seed: a cleared slot drops its lots; a seeded one takes the seed's (or the one lot
    /// _seed_position builds from the position's own quantity, price and entry row).
    pub(super) fn seed_slot(&mut self, k: usize, side: f64, lots: &[[f64; 6]]) {
        self.lots[k] = lots.iter().map(|w| Lot { side, q: w[0], bar: w[1] as usize, xpx: w[2], fpx: w[3], comm: w[4],
            div: w[5], mu: 0.0, rate: 1.0 }).collect();
    }

    /// [PY] driver.py seed: a seeded planner map replaces the real owners' entries unless they already equal it in
    /// order; tracker entries stay, ahead of the seeded ones.
    pub(super) fn seed_maps(&mut self, cx: &Ctx, prior: Option<&[(usize, usize, f64)]>, work: Option<&[(usize, usize, f64)]>) {
        let n = self.n_sym;
        let real = |k: usize| !cx.spec.strategies[k / n].tracker;
        for (which, seeded) in [(0, prior), (1, work)] {
            let Some(seeded) = seeded else { continue };
            let (seqs, values) = if which == 0 { (&self.prior_seq, &self.prior) } else { (&self.work_seq, &self.work) };
            let mut held: Vec<(i64, usize)> = (0..seqs.len()).filter(|&k| seqs[k] >= 0 && real(k)).map(|k| (seqs[k], k)).collect();
            held.sort_unstable();
            let same = held.len() == seeded.len() && held.iter().zip(seeded)
                .all(|(&(_, k), &(si, j, q))| k == si * n + j && values[k] == q);
            if same { continue; }
            for (_, k) in held {
                if which == 0 { self.prior_seq[k] = -1; self.prior[k] = 0.0; } else { self.work_pop(k); }
            }
            for &(si, j, q) in seeded {
                let k = si * n + j;
                let seq = self.next_seq();
                if which == 0 { self.prior_seq[k] = seq; self.prior[k] = q; } else { self.work_seq[k] = seq; self.work[k] = q; }
            }
        }
    }

    /// The Orders seed's target state at the completed boundary ([PY] driver.py: each held target slot's lots, trackers
    /// included; the prior targets and working orders of real owners), each sorted by (strategy, symbol).
    #[allow(clippy::type_complexity)]
    pub(super) fn orders_seed(&self, cx: &Ctx, pos: &Book)
        -> (Vec<(usize, usize, Vec<[f64; 6]>)>, Vec<(usize, usize, f64)>, Vec<(usize, usize, f64)>) {
        let cells = self.lots.len();
        let lots = (0..cells).filter(|&k| self.is_target[k / self.n_sym] && pos[k].is_some()).map(|k| {
            (k / self.n_sym, k % self.n_sym,
             self.lots[k].iter().map(|l| [l.q, l.bar as f64, l.xpx, l.fpx, l.comm, l.div]).collect())
        }).collect();
        let real = |k: usize| !cx.spec.strategies[k / self.n_sym].tracker;
        let prior = (0..cells).filter(|&k| self.prior_seq[k] >= 0 && real(k))
            .map(|k| (k / self.n_sym, k % self.n_sym, self.prior[k])).collect();
        let work = (0..cells).filter(|&k| self.work_seq[k] >= 0 && real(k))
            .map(|k| (k / self.n_sym, k % self.n_sym, self.work[k])).collect();
        (lots, prior, work)
    }

    /// [PY] driver.py orders_bar_active after apply_target_fill: on the synthetic Orders bar each FIFO leg of a real
    /// owner's fill is one market row: the close leg an exit of the old side, the open leg an entry of the new side.
    #[allow(clippy::too_many_arguments)]
    fn orders_legs(cx: &Ctx, t: usize, si: usize, j: usize, old_side: f64, new_side: f64, result: &FillResult, raw: f64,
                   boundary: &'static str, synthetic: bool) {
        let Some(orders) = cx.orders_at(t) else { return };
        if cx.spec.strategies[si].tracker { return; }
        let mut orders = orders.borrow_mut();
        for (action, side, shares) in [("exit", old_side, result.closed), ("entry", new_side, result.opened)] {
            if shares > 0.0 {
                orders.events.push(OrdersEvent { owner: si, symbol: j, action, side, shares, price: Some(raw), boundary,
                    synthetic, stop: None, limit: None, attached: false, lifetime: None });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_row(&mut self, cx: &Ctx, kind: f64, dec: f64, adj: f64, si: f64, j: usize, t: usize, q: f64, fpx: f64, xpx: f64, comm: f64,
                req: f64, rem: f64, result: Option<&FillResult>, ncomp: f64, xkind: f64) {
        let (closed, opened, real) = result.map_or((0.0, 0.0, 0.0), |r| (r.closed, r.opened, r.realized));
        self.tf.push([kind, dec, adj, si, j as f64, t as f64, q, fpx, xpx, comm, req, rem, closed, opened, real, ncomp, xkind]);
        self.tf_rate.push(cx.rate(j));
    }

    /// `_tgt_liquidate`: sell the whole slot at `raw` (an exit's price and commission). `settle`: a delisting's cash
    /// payout (R3.6), at `raw` itself (no slippage, PriceRound or fill step; zero allowed) with the strategy's
    /// commission on that payout, as an ordinary position's delisting close.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn liquidate(&mut self, cx: &Ctx, pos: &mut Book, money: &mut Money, local: &Local, t: usize, si: usize, j: usize,
                     raw: f64, kind: f64, settle: bool) -> Result<(), String> {
        let policy = cx.spec.target.as_ref().unwrap();
        let bps = if policy.close_slip_bps > 0.0 { policy.close_slip_bps } else { policy.slippage_bps };
        self.liquidate_part(cx, pos, money, local, t, si, j, raw, kind, None, bps, settle)
    }

    /// A maintenance liquidation of the whole slot at the open `raw` ([PY] _process_target_liquidation(...,
    /// "maintenance_liquidation"): a market order at the open, the open slippage when set, else the generic one).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn maintenance_liquidate(&mut self, cx: &Ctx, pos: &mut Book, money: &mut Money, local: &Local, t: usize,
                                        si: usize, j: usize, raw: f64) -> Result<(), String> {
        let policy = cx.spec.target.as_ref().unwrap();
        let bps = if policy.open_slip_bps > 0.0 { policy.open_slip_bps } else { policy.slippage_bps };
        self.liquidate_part(cx, pos, money, local, t, si, j, raw, KIND_MAINT, None, bps, false)
    }

    /// [PY] driver.py _apply_step_inputs: a broker exit of a target owner beyond this bar's modeled target exits is
    /// booked as a target liquidation of the extra shares at the broker's price (market, limit or stop: generic
    /// slippage), after the bar's native exits. A report for the other side (a reversal closed it) changes nothing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn feedback_exit(&mut self, cx: &Ctx, pos: &mut Book, money: &mut Money, local: &Local, t: usize, si: usize,
                         j: usize, side: f64, kind: &str, reported: f64, price: Option<f64>) -> Result<(), String> {
        let k = si * self.n_sym + j;
        if pos[k].as_ref().is_none_or(|p| p.tside != side) { return Ok(()); }
        let extra = reported - self.quantity_filled(t, si, j, side, true);
        if extra <= 1e-12 { return Ok(()); }
        let raw = price.ok_or("fill correction: a target exit filled beyond the model and needs its fill price")?;
        let policy = cx.spec.target.as_ref().unwrap();
        // [PY] _compute_fill_price: the fill type's bps when set, else the generic slippage
        let (code, typed) = match kind { "market" => (1.0, policy.open_slip_bps), "limit" => (2.0, policy.limit_slip_bps),
            "stop" => (3.0, policy.stop_slip_bps),
            _ => return Err(format!("fill_corrections: unsupported target exit type {kind:?}")) };
        let bps = if typed > 0.0 { typed } else { policy.slippage_bps };
        self.liquidate_part(cx, pos, money, local, t, si, j, raw, code, Some(extra), bps, false)
    }

    /// `_tgt_liquidate` of `part` shares (None: the whole slot) at `raw`, slipped by `bps`.
    #[allow(clippy::too_many_arguments)]
    fn liquidate_part(&mut self, cx: &Ctx, pos: &mut Book, money: &mut Money, local: &Local, t: usize, si: usize, j: usize,
                      raw: f64, kind: f64, part: Option<f64>, bps: f64, settle: bool) -> Result<(), String> {
        let k = si * self.n_sym + j;
        let Some(p) = pos[k].as_ref() else { return Ok(()) };
        let side = p.tside;
        let qty = part.map_or(p.shares, |q| pymin(p.shares, q));
        if side == 0.0 || qty <= 0.0 { return Ok(()); }
        let signed = (-side) * qty;
        let policy = cx.spec.target.as_ref().unwrap();
        // a maintenance sale is a market order at the open (OpenSlip); every other forced sale keeps the generic slippage
        let route = (kind == KIND_MAINT).then_some((OPEN_COST, raw));
        let ex = if settle { raw } else { exec_price(cx, si, j, local.at(j, t), raw, side, false, bps, qty, route, pos)? };
        let comm = commission(cx, si, j, local.at(j, t), qty, ex, true, pos)?;
        let fpx = if policy.fill_pre_fee { raw } else { ex };
        let result = self.fill(cx, pos, money, t, si, j, signed, fpx, ex, comm, settle, 0.0)?;
        Self::orders_legs(cx, t, si, j, side, side, &result, raw, "open", false);
        self.fill_row(cx, TFK_LIQ, -1.0, -1.0, si as f64, j, t, signed, fpx, ex, comm, signed, 0.0, Some(&result), 0.0, kind);
        account_fill(cx, money, si, j, &result, &self.te);
        if !money.exited[k] && !cx.spec.strategies[si].tracker { money.exited[k] = true; money.exited_list.push(k); }
        Ok(())
    }

    /// `_tgt_boundary`: the target strategies whose entry time is this boundary decide on the previous row (NextOpen,
    /// NextClose) or this row (ThisClose), as one account batch; a Daily or Weekly strategy only when that row is a
    /// decision row of its own clock ([PY] _process_target_boundary: its scheduled source rows / decision mask).
    pub(super) fn boundary(&mut self, cx: &Ctx, pos: &mut Book, money: &mut Money, local: &Local, t: usize, bnd: u8)
        -> Result<(), String> {
        if bnd != THIS_CLOSE && t == 0 { return Ok(()); }
        let row = if bnd == THIS_CLOSE { t } else { t - 1 };
        // an event owner (`target_events`) is due at both NextOpen and ThisClose; a Daily or Weekly owner only on its
        // own clock's decision rows
        let due: Vec<usize> = (0..cx.spec.strategies.len()).filter(|&si| cx.spec.strategies[si].target.as_ref()
            .is_some_and(|x| if x.events { bnd != NEXT_CLOSE }
                         else { (if x.this_close { THIS_CLOSE } else if x.next_close { NEXT_CLOSE } else { NEXT_OPEN }) == bnd })
            && cx.clock_decides(si, row))
            .collect();
        if !due.is_empty() {
            // Formula group caps ([PY] stats_group_cap_rules): once per bar on the book at the previous close, as the
            // ordinary allocation reads them (engine.rs); compiler.py admits only value caps over target members.
            for (g, group) in cx.spec.stats_groups.iter().enumerate() {
                if !group.members.iter().any(|&si| self.is_target[si]) { continue; }
                for (k, cap) in GROUP_CAPS.iter().enumerate() {
                    let Some(&si) = group.formula_caps.get(*cap) else { continue };
                    self.gcaps[g][k] = if t == 0 { None } else {
                        let j = (0..self.n_sym).find(|&j| local.at(j, t - 1) != usize::MAX).unwrap_or(0);
                        let id = field(&cx.spec.strategies[si], &format!("group_{cap}")).ok_or("formula group cap node")?;
                        let bar = Some(local.at(j, t - 1)).filter(|&b| b != usize::MAX);
                        let v = cx.with_snapshot(t - 1, || cx.eval_close_cash(si, j, id, bar, pos))?;
                        v.is_finite().then_some(v)
                    };
                }
            }
        }
        // [PY] kernel _tgt_boundary: the account's owners in one batch, then each tracker alone against its own book
        let (trackers, real): (Vec<usize>, Vec<usize>) = due.into_iter().partition(|&si| cx.spec.strategies[si].tracker);
        let inputs = cx.spec.orders_step_inputs.as_ref();
        let live_close = bnd == THIS_CLOSE && inputs.is_some_and(|inputs| inputs.close_decision_row == Some(t)
            || inputs.fill_corrections.contains_key(&t) || inputs.close_settlements.contains_key(&t));
        if live_close {
            // Stage 1c, a live close row (live plans from broker truth): every order of the row's earlier events has
            // ended at the broker, so the owners' working remainders are dropped first. The close event decides on
            // its forming row (`close_decision_row`); on any other live row the close was decided by that event and the
            // row books only its proven fills (`close_settlements`, one signed change per cell), so final prices
            // never trade or leave a working order there (a skipped close event traded nothing; live covers every
            // stepped row with fill feedback, so a row without it is no live close row and decides natively).
            for &si in &real {
                for j in 0..self.n_sym {
                    if self.work_seq[si * self.n_sym + j] >= 0 { self.work_pop(si * self.n_sym + j); }
                }
            }
            // (a second close event of one session decides beside the first one's settlement of the same row)
            self.settle(cx, pos, money, local, t, &real)?;
            if !real.is_empty() && inputs.is_some_and(|inputs| inputs.close_decision_row == Some(t)) {
                self.batch(cx, pos, money, local, t, bnd, &real, &[])?;
            }
        } else if !real.is_empty() {
            self.batch(cx, pos, money, local, t, bnd, &real, &[])?;
        }
        if trackers.is_empty() { return Ok(()); }
        // the trackers' sizing equities, fixed before any tracker trades (no tracker reads another's fills): the
        // previous close's for NextOpen and NextClose, this close's for ThisClose
        let equities: Vec<f64> = if bnd == THIS_CLOSE {
            (0..cx.spec.strategies.len())
                .map(|si| seed_strategy_equity(cx, pos, &self.vclose, money.realized, money.cum_comm, si)).collect()
        } else { self.snap_equity.clone() };
        for si in trackers { self.batch(cx, pos, money, local, t, bnd, &[si], &equities)?; }
        Ok(())
    }

    /// Stage 1c: a live close row's proven close fills ([PY] step_inputs.py close_settlements) of the target owners due
    /// at the close (`due`; the engine's close phase settles the order-mode owners' legs). Each (owner, symbol) cell
    /// books its legs as one signed change, the exits closing first, resolved against its actual holding. Per symbol
    /// the account's true net (every owner's settled legs, the order-mode owners' too) is priced once on the account's
    /// projected position (`price_net`); every target cell books at that price through the target accounting (FIFO
    /// lots, realized P&L, entry age); the target owners' part of the net carries its share of the net's commission,
    /// spread over their net-side cells (an internal match between owners of either kind costs nothing), and is the
    /// symbol's external fill. No sizing, cap or volume rule resizes proven fills; a change of zero changes
    /// nothing. Each target leg's outcome goes to `settle_report`; a failed leg leaves its whole cell unchanged.
    fn settle(&mut self, cx: &Ctx, pos: &mut Book, money: &mut Money, local: &Local, t: usize, due: &[usize])
        -> Result<(), String> {
        self.settle_report.clear();
        let Some(legs) = cx.spec.orders_step_inputs.as_ref().and_then(|inputs| inputs.close_settlements.get(&t)) else {
            return Ok(());
        };
        let n = self.n_sym;
        let mine: Vec<usize> = (0..legs.len()).filter(|&i| legs[i].failure.is_none() && legs[i].si >= 0
            && legs[i].j >= 0 && self.is_target[legs[i].si as usize]).collect();
        let mut reasons: HashMap<usize, Option<String>> = mine.iter().map(|&i| (i, None)).collect();
        let mut cells: Vec<(usize, usize)> = Vec::new();
        for &i in &mine {
            let (si, j) = (legs[i].si as usize, legs[i].j as usize);
            if !due.contains(&si) {
                reasons.insert(i, Some("owner_not_at_close".into()));
            } else if !cells.contains(&(si, j)) {
                cells.push((si, j));
            }
        }
        let close = |j: usize| {
            let i = local.at(j, t);
            let c = if i == usize::MAX { f64::NAN } else { cx.symbols[j].execution().c(i) };
            (c.is_finite() && c > 0.0).then_some(c)
        };
        // (symbol, [(owner, signed change)]), symbols in first-appearance order
        let mut changes: Vec<(usize, Vec<(usize, f64)>)> = Vec::new();
        for &(si, j) in &cells {
            let members: Vec<usize> = mine.iter().copied().filter(|&i| reasons[&i].is_none()
                && legs[i].si as usize == si && legs[i].j as usize == j).collect();
            let held = pos[si * n + j].as_ref().map_or(0.0, |p| p.tside * p.shares);
            let entry = |i: usize| legs[i].action == "entry";
            let exits = pysum(members.iter().filter(|&&i| !entry(i)).map(|&i| legs[i].settled));
            let mut why = None;
            for &i in &members {
                let leg = &legs[i];
                if leg.settled == 0.0 { continue; }
                if !entry(i) && sign(held) != leg.side {
                    why = Some("settled_above_held");
                } else if entry(i) && leg.account_refused {
                    why = Some("account_capability");
                } else if entry(i) && held != 0.0 && sign(held) != leg.side && exits < held.abs() - 1e-9 {
                    // a reversal opens only after its whole close (the allocator settles exits first)
                    why = Some("opens_before_close");
                }
            }
            if why.is_none() && exits > held.abs() + 1e-9 { why = Some("settled_above_held"); }
            let q = pysum(members.iter().map(|&i| legs[i].side * legs[i].settled * if entry(i) { 1.0 } else { -1.0 }));
            if why.is_none() && q.abs() > 1e-12 && close(j).is_none() { why = Some("no_close_price"); }
            if let Some(why) = why {
                for &i in &members { reasons.insert(i, Some(why.into())); }
            } else if q.abs() > 1e-12 {
                match changes.iter_mut().find(|(symbol, _)| *symbol == j) {
                    Some((_, cells)) => cells.push((si, q)),
                    None => changes.push((j, vec![(si, q)])),
                }
            }
        }
        if !changes.is_empty() {
            let policy = cx.spec.target.as_ref().unwrap();
            let mut owners: Vec<usize> = Vec::new();
            for (_, cells) in &changes {
                for &(si, _) in cells { if !owners.contains(&si) { owners.push(si); } }
            }
            let capital = self.account_equity(cx, pos, *money.cash, &self.vclose.clone());
            // the close decision these fills complete (it was made by the live close event)
            let d = self.new_decision(t, THIS_CLOSE as f64, &owners, capital);
            let real: Vec<usize> = (0..cx.spec.strategies.len()).filter(|&si| !cx.spec.strategies[si].tracker).collect();
            for (j, cells) in changes {
                let rp = close(j).unwrap();
                let target_net = pysum(cells.iter().map(|c| c.1));
                // the account's true net: the order-mode owners' settled legs of this symbol too (the engine's close
                // phase books those); a match between owners of either kind is internal
                let ordinary = pysum(legs.iter().filter(|leg| leg.failure.is_none() && leg.si >= 0 && leg.j == j as i64
                    && !self.is_target[leg.si as usize])
                    .map(|leg| leg.side * leg.settled * if leg.action == "entry" { 1.0 } else { -1.0 }));
                let net = target_net + ordinary;
                // the target owners' part of the broker's net order
                let external = if target_net * net > 0.0 { pymin(target_net.abs(), net.abs()).copysign(net) } else { 0.0 };
                // the account's projected position before the net ([PY] the batch's pq)
                let cur = pysum(real.iter().map(|&si| pos[si * n + j].as_ref()
                    .map_or(0.0, |p| p.side_of(&cx.spec.strategies[si]) * p.shares)));
                let ea: Vec<(usize, usize, Option<usize>)> = cells.iter().map(|&(si, _)| (si, j, None)).collect();
                let ef: Vec<[f64; 4]> = cells.iter().map(|&(_, q)| [q, q, q, 0.0]).collect();
                let members: Vec<usize> = (0..cells.len()).collect();
                let (price, net_comm) = if net.abs() > 1e-12 {
                    price_net(cx, local, t, &ea, &ef, &members, j, cur, net, rp, (CLOSE_COST, rp), policy, pos)?
                } else { (rp, 0.0) };
                let ecomm = if net.abs() > 1e-12 { net_comm * (external.abs() / net.abs()) } else { 0.0 };
                let basis = pysum(cells.iter().filter(|c| c.1 * net > 0.0).map(|c| c.1.abs()));
                for (si, q) in cells.iter().copied() {
                    let k = si * n + j;
                    let cq = pos[k].as_ref().map_or(0.0, |p| p.shares);
                    let comm = if basis > 0.0 && q * net > 0.0 { ecomm * (q.abs() / basis) } else { 0.0 };
                    let fpx = if policy.fill_pre_fee { rp } else { price };
                    let result = self.fill(cx, pos, money, t, si, j, q, fpx, price, comm, false, 0.0)?;
                    self.fill_row(cx, TFK_ATTR, d as f64, -1.0, si as f64, j, t, q, fpx, price, comm, q, 0.0, Some(&result), 0.0,
                                  0.0);
                    account_fill(cx, money, si, j, &result, &self.te);
                    if result.opened > 0.0 && (result.closed > 0.0 || cq == 0.0) {
                        if let Some(p) = pos.get_mut(k) {
                            p.entry_row = t;
                            p.bars_held = 0.0;
                            p.entry_qty = result.opened;
                        }
                    } else if result.opened > 0.0 {
                        if let Some(p) = pos.get_mut(k) { p.entry_qty += result.opened; }
                    }
                    if result.closed > 0.0 && !money.exited[k] {
                        money.exited[k] = true;
                        money.exited_list.push(k);
                    }
                }
                if external.abs() > 1e-12 {
                    self.fill_row(cx, TFK_EXT, d as f64, -1.0, -1.0, j, t, external, rp, price, ecomm, 0.0, 0.0, None,
                                  cells.len() as f64, 0.0);
                }
            }
        }
        let mut report: Vec<(usize, Option<String>)> = reasons.into_iter().collect();
        report.sort_by_key(|item| item.0);
        self.settle_report = report;
        Ok(())
    }

    /// E2: the account's native futures free cash after the batch's quoted fills (`ef` column 2 at `ex`), less the
    /// plain cash after them (0 without the native view): each filled slot leaves the view at its lots before the fill
    /// and rejoins it at its lots after (FIFO; an opened lot at its frozen unit `mu`).
    #[allow(clippy::too_many_arguments)]
    fn collateral_shift(&self, cx: &Ctx, pos: &Book, cash_after: f64, ea: &[(usize, usize, Option<usize>)],
                        ef: &[[f64; 4]], ex: &[f64], mu: &[f64]) -> f64 {
        if !(cx.spec.native_futures_cash && cx.margin_on) { return 0.0; }
        let compounded = cx.native_compounded();
        let mut free = cx.collateral_free_cash(pos, cash_after, None);
        for (e, &(si, j, _)) in ea.iter().enumerate() {
            let q = ef[e][2];
            if q == 0.0 || cx.spec.strategies[si].tracker { continue; }
            let k = si * self.n_sym + j;
            let pv = cx.pv(j);
            if let Some(p) = pos[k].as_ref() {
                free -= collateral_add(0.0, compounded, p.tside, p.shares, p.fill_price, pv, p.shares.abs() * p.margin_unit,
                                       false);
            }
            let (side, shares, price, margin) = lots_after(&self.lots[k], q, ex[j], mu[e]);
            if shares > 1e-12 { free = collateral_add(free, compounded, side, shares, price, pv, margin, false); }
        }
        free - cash_after
    }

    fn account_equity(&self, cx: &Ctx, pos: &Book, cash: f64, px: &[f64]) -> f64 {
        let marks: Vec<(usize, f64)> = pos.active.iter().filter(|&&k| !cx.spec.strategies[k / self.n_sym].tracker).map(|&k| {
            let p = pos[k].as_ref().unwrap();
            let st = &cx.spec.strategies[k / self.n_sym];
            let value = p.side_of(st) * p.shares * px[k % self.n_sym] * cx.pv_term(k % self.n_sym);
            (k, if value.is_nan() { 0.0 } else { value })
        }).collect();
        cash + account_marks(cx, &marks)
    }

    fn error_decision(&mut self, t: usize, bnd: f64, due: &[usize], capital: f64, err: i64, es: i64, ej: i64) -> usize {
        let d = self.new_decision(t, bnd, due, capital);
        for &si in due {
            for j in 0..self.n_sym {
                let k = si * self.n_sym + j;
                if self.work_seq[k] >= 0 { self.work_pop(k); }
            }
        }
        self.td[d][TD_STATUS] = 1.0;
        self.td[d][TD_ERR] = err as f64;
        self.td[d][TD_ES] = es as f64;
        self.td[d][TD_EJ] = ej as f64;
        d
    }

    fn new_decision(&mut self, t: usize, bnd: f64, due: &[usize], capital: f64) -> usize {
        let d = self.td.len();
        let s0 = self.ts.len();
        self.ts.extend(due.iter().map(|&si| si as i64));
        let mut row = [0.0; NTD];
        row[TD_BAR] = t as f64;
        row[TD_BND] = bnd;
        row[TD_TRK] = -1.0;
        row[TD_CAP] = capital;
        row[TD_S0] = s0 as f64;
        row[TD_SN] = due.len() as f64;
        row[TD_A0] = self.ta.len() as f64;
        for r in 0..5 { row[TD_R0 + r] = f64::NAN; }
        self.td.push(row);
        d
    }

    #[allow(clippy::too_many_arguments)]
    fn batch(&mut self, cx: &Ctx, pos: &mut Book, money: &mut Money, local: &Local, t: usize, boundary: u8, due: &[usize],
             equities: &[f64]) -> Result<(), String> {
        let n = self.n_sym;
        let spec = cx.spec;
        let policy = spec.target.as_ref().unwrap();
        let (pay, pv) = (|j: usize| cx.pv(j), |j: usize| cx.pv_seen(j));
        let bnd = boundary as f64;
        // decided on this close: this row's rates; decided before: the row before's, its fills at the close this row's
        let _rates = cx.rates_of(if boundary == THIS_CLOSE { t + 1 } else { t });
        // ThisClose decides on this bar's live book; NextOpen and NextClose on the previous close's (`snap`). NextOpen
        // fills at this bar's open, the others at its close.
        let this_close = boundary == THIS_CLOSE;
        let at_close = boundary != NEXT_OPEN;
        // [PY] kernel _tgt_batch trk: a tracker plans alone on its own equity and book, without the account's caps,
        // volume budget, cash factor or cash; its fills only move its own book
        let tracker = spec.strategies[due[0]].tracker;
        let close_at = |row: usize, j: usize| {
            let i = local.at(j, row);
            if i == usize::MAX { f64::NAN } else { cx.symbols[j].execution().c(i) }
        };
        let mut raw_px = vec![f64::NAN; n];
        let mut reference = vec![f64::NAN; n];
        for j in 0..n {
            let i = local.at(j, t);
            raw_px[j] = if at_close { close_at(t, j) } else if i == usize::MAX { f64::NAN } else { cx.symbols[j].execution().o(i) };
            if this_close {
                reference[j] = self.vclose[j];
            } else {
                let from = spec.carry_from.get(j).copied().unwrap_or(usize::MAX);
                let prev_i = local.at(j, t.saturating_sub(1));
                let prev_malformed = prev_i != usize::MAX && cx.symbols[j].malformed_at(prev_i);
                let carried = t > spec.start_row && (t - 1 >= from || prev_malformed);
                reference[j] = if carried { self.pvc[j] } else { close_at(t - 1, j) };
                // C14 sound rule (RUST_CORE_SEMANTICS 10.x; [PY] keeps the old units): a split at this bar puts the
                // decision row's close in the new share units, as the holdings (the valuation mark already is)
                let ratio = split_at(cx, local, t, j);
                if ratio != 1.0 && !carried { reference[j] /= ratio; }
            }
        }
        // [PY] a Weekly target's source rows are per symbol (order_timing.py missing-bar rows): a listed symbol without
        // this bar's fill price fills on its own later row (NextOpen) or at its last close of the week (ThisClose)
        // (a dry-run open's synthetic bar has no price where the decision row has none: no fill there, no error)
        if due.iter().any(|&si| spec.strategies[si].weekly) && t != local.dry.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(j) = (0..n).find(|&j| { let i = local.at(j, t); i != usize::MAX && i > 0 && !raw_px[j].is_finite() }) {
                return Err(format!("target mode: a Weekly target meets {}'s missing bar inside its listed range (Python fills \
                    it on its own row)", cx.symbols[j].name));
            }
        }
        let val: Vec<f64> = if at_close { self.vclose.clone() } else { self.vopen.clone() };
        // A NextOpen decision is made at the previous close (live sends its orders before the open): it sizes from that
        // close's book, cash and holdings at the reference prices, never from the open's exits or ex-date credits;
        // the fills still check the actual cash. [PY] reads the cash after both (RUST_CORE_SEMANTICS 13, KNOWN_BUGS).
        // A NextClose decision is made at the same previous close and sizes the same way; [PY] sizes it from this
        // bar's close book and prices (KNOWN_BUGS Target-Next-Close-1).
        let mut capital = if tracker {
            // its own equity at its decision's close (`boundary`; [PY] reads its live equity, KNOWN_BUGS
            // Target-Tracker-Prior-Close-1)
            equities[due[0]]
        } else if this_close { self.account_equity(cx, pos, *money.cash, &reference) } else {
            let marks: Vec<(usize, f64)> = self.snap.iter().map(|&(k, signed)| {
                let value = signed * reference[k % n] * cx.pv_term(k % n);
                (k, if value.is_nan() { 0.0 } else { value })
            }).collect();
            self.snap_cash + account_marks(cx, &marks)
        };
        if !(capital.is_finite() && capital > 0.0) {
            self.error_decision(t, bnd, due, capital, TGE_EQUITY, -1, -1);
            return Ok(());
        }
        if this_close {
            // A ThisClose decision drops a working remainder without a quote before planning, so it holds no cap
            // room. NextOpen and NextClose cannot know the execution quote, so they keep the remainder in the plan.
            for &si in due {
                for j in 0..n {
                    let k = si * n + j;
                    if self.work_seq[k] >= 0 && !(raw_px[j].is_finite() && raw_px[j] > 0.0) { self.work_pop(k); }
                }
            }
        }
        // rules and limits see the rates before this row, also at its close; the size keeps this close's capital
        let shift = *cx.close_shift.borrow().last().unwrap();
        let limit = if this_close && !tracker && !spec.rates.is_empty() {
            let _rates = cx.rates_seen();
            self.account_equity(cx, pos, *money.cash - shift, &reference)
        } else { capital };
        // C14 runtime targets: a formula reading the position or the account reads the decision's own book (the
        // previous close's for NextOpen and NextClose, the live close for ThisClose) at the reference prices, before
        // capital sizing; [PY] reads the account after the open's trading (KNOWN_BUGS Target-Prior-Close-1)
        let reads_book = due.iter().any(|&si| {
            target_formula(&spec.strategies[si], boundary).is_some_and(|id| runtime(cx.program, id))
        });
        let live_positions: Vec<_> = if this_close && self.reads_positions {
            pos.active.iter().map(|&k| position_item(cx, k, pos[k].as_ref().unwrap())).collect()
        } else { Vec::new() };
        let book = reads_book.then(|| {
            let _rates = cx.rates_seen();
            let mut signed_cells = vec![0.0; spec.strategies.len() * n];
            if this_close {
                for &k in &pos.active {
                    let p = pos[k].as_ref().unwrap();
                    signed_cells[k] = p.side_of(&spec.strategies[k / n]) * p.shares;
                }
            } else {
                for &(k, v) in &self.snap { signed_cells[k] = v; }
            }
            let (mut long, mut short) = (0.0, 0.0);
            let mut count = vec![0.0; spec.strategies.len()];
            for (k, &v) in signed_cells.iter().enumerate() {
                if v == 0.0 { continue; }
                count[k / n] += 1.0;
                if spec.strategies[k / n].tracker { continue; }
                let value = v * reference[k % n] * cx.pv(k % n);
                if value > 0.0 { long += value } else if value < 0.0 { short += value }
            }
            if !this_close {
                // the formula row's share units: the previous row's, before a split at this bar
                for (k, v) in signed_cells.iter_mut().enumerate() { if *v != 0.0 { *v /= split_at(cx, local, t, k % n); } }
            }
            // E2: a formula's Cash is the account's free cash, with futures collateral its native view
            let cash = if spec.shared_cash {
                vec![if !this_close { self.snap_free } else if cx.margin_on { cx.collateral_free_cash(pos, *money.cash, None) }
                     else { *money.cash - shift };
                     spec.strategies.len()]
            } else if this_close { (0..spec.strategies.len()).map(|si| cx.cash_value(si)).collect() } else if self.snap_cash_strat.is_empty() {
                vec![f64::NAN; spec.strategies.len()]
            } else { self.snap_cash_strat.clone() };
            let positions = if this_close { &live_positions } else { &self.snap_positions };
            DecisionBook { equity: limit, cash, long, short, count, signed: signed_cells, positions }
        });
        if cx.cap_on {
            // a tracker's share of the sizing capital ([PY] _eff_cap_strat)
            capital = if tracker { effective_capital_strategies(spec, equities)[due[0]] } else { effective_capital(spec, capital) };
        }
        let limit = if tracker { capital } else if cx.cap_on { effective_capital(spec, limit) } else { limit };
        // snapshots: the account's net per symbol and the planner's book, in first-appearance order
        let mut real = vec![0.0; n];
        let mut account = Map::new(n);
        let signed = |pos: &Book, si: usize, j: usize| pos[si * n + j].as_ref()
            .map_or(0.0, |p| p.side_of(&spec.strategies[si]) * p.shares);
        let real_strategies: Vec<usize> = spec.strategies.iter().enumerate()
            .filter_map(|(si, st)| (!st.tracker).then_some(si)).collect();
        // A NextOpen decision also approves against the previous close's book: the planner's caps never see the open's
        // exits (the fills still check the actual book). [PY] approves against the book after them (KNOWN_BUGS).
        let mut snap_q = Vec::new();
        if !this_close {
            snap_q = vec![0.0; spec.strategies.len() * n];
            for &(k, v) in &self.snap { snap_q[k] = v; }
        }
        for &si in &real_strategies {
            for j in 0..n {
                let v = signed(pos, si, j);
                if v != 0.0 { real[j] += v; }
                let planned = if this_close { v } else { snap_q[si * n + j] };
                if planned != 0.0 && !tracker {
                    let next = account.get(j) + planned;
                    account.set(j, next);
                }
            }
        }
        if tracker {
            // a tracker's planner book is its own live row
            for j in 0..n {
                let v = signed(pos, due[0], j);
                if v != 0.0 { account.set(j, v); }
            }
        }
        let row_of_decision = if this_close { t } else { t - 1 };
        let mut rows = Vec::with_capacity(due.len());
        let mut trimmed: Vec<(usize, f64)> = Vec::new();
        for &si in due {
            let st = &spec.strategies[si];
            let x = st.target.as_ref().unwrap();
            // a reduce-only decision row of this owner (live: its weights fold failed there): every symbol is
            // ineligible, so the plan may reduce or close but never open or add, before the shared allocation
            let reduce_only = x.reduce_only_rows.binary_search(&row_of_decision).is_ok();
            let alloc = if x.allocation > 0.0 && !tracker { capital * x.allocation } else { capital };
            let (mut raw, mut elig, mut setup) = (vec![f64::NAN; n], vec![false; n], vec![0.0; n]);
            let (mut held, mut work, mut won) = (vec![0.0; n], vec![0.0; n], vec![false; n]);
            let quantity = target_formula(st, boundary);
            let score = field(st, "setup_score");
            for j in 0..n {
                let k = si * n + j;
                held[j] = signed(pos, si, j);
                won[j] = self.work_seq[k] >= 0;
                work[j] = if won[j] { self.work[k] } else { 0.0 };
                if st.symbols.as_ref().is_some_and(|list| !list.iter().any(|name| name == &cx.symbols[j].name)) { continue; }
                raw[j] = match quantity {
                    Some(id) => self.formula_at(cx, id, j, local, row_of_decision, si, book.as_ref())?,
                    None => st.quantity,
                };
                if !this_close && x.unit == 0 {
                    // C14 sound rule: the previous row's share target in the split bar's units
                    raw[j] *= split_at(cx, local, t, j);
                }
                // eligibility on the decision row: a close there and, with a membership column, a member; outside it
                // the plan may reduce or close the symbol but not open or add (a reversal keeps its closing leg).
                // Sound rule: [PY] kernel tg_elig reads the column alone (UNIV[row, j]), so a member row without prices
                // can open there (KNOWN_BUGS Target-Universe-No-Close-1, Rust is right)
                elig[j] = !reduce_only && close_at(row_of_decision, j).is_finite()
                    && policy.universe_node.or(spec.universe_node).is_none_or(|id| {
                        let i = local.at(j, row_of_decision);
                        i != usize::MAX && cx.cols[j].get(&id).is_some_and(|col| col.at(i) > 0.0)
                    });
                if !elig[j] && won[j] && raw[j].is_finite() && reference[j].is_finite() && reference[j] > 0.0 {
                    // an ineligible symbol's new decision keeps only the closing part of its working remainder,
                    // measured from the actual holding: an order begun inside the universe never opens outside it
                    // (NaN is no decision: the remainder keeps working)
                    let kept = eligibility(held[j], work[j]);
                    if kept != work[j] {
                        trimmed.push((k, kept));
                        won[j] = kept != 0.0;
                        work[j] = kept;
                    }
                }
                // (a runtime SetupScore is refused by the field contract in both cores)
                setup[j] = match score {
                    Some(id) => self.formula_at(cx, id, j, local, row_of_decision, si, None)?,
                    None => 0.0,
                };
            }
            rows.push(PlanRow { unit: x.unit, alloc, sscore: x.strategy_score, mpt: x.max_per_turn, nrank: x.name_rank, raw, elig,
                                setup, pos: held, work, won, reduce_only });
        }
        for (k, kept) in trimmed {
            if kept == 0.0 { self.work_pop(k); } else { self.work[k] = kept; }
        }
        // the planner's constraints; a dollar cap of the absolute exposure mode is a fraction of the planning capital
        let mut caps = [f64::NAN; 6];
        for k in 0..6 {
            let v = if tracker { f64::NAN } else { policy.caps[k].unwrap_or(f64::NAN) };
            caps[k] = if k > 0 && !policy.weight_mode && !v.is_nan() { v / limit } else { v };
        }
        // A live step plans each failed owner apart: an owner whose own plan row fails (a non-finite target, a bad
        // allocation) gets its own error decision, warning and dropped working orders, and the others plan without
        // it. Backtests, Orders runs outside live and trackers fail the batch together.
        let per_owner = !tracker && spec.orders_step_inputs.is_some();
        let mut kept_due = due.to_vec();
        let planned = loop {
            let book = if per_owner { account.clone() } else { std::mem::replace(&mut account, Map::new(0)) };
            let planned = plan(&rows, &reference, limit, &pay, &pv, policy, &caps, book)?;
            match planned.error {
                Some((err, es, ej)) if per_owner && es >= 0 && (err == TGE_TARGET || err == TGE_ALLOC) => {
                    let si = kept_due.remove(es as usize);
                    rows.remove(es as usize);
                    let d = self.error_decision(t, bnd, &[si], capital, err, si as i64, ej);
                    cx.warnings.borrow_mut().push((si, usize::MAX, t, d as f64, WARN_PLAN_OWNER));
                    if kept_due.is_empty() { return Ok(()); }
                }
                _ => break planned,
            }
        };
        let due = &kept_due[..];
        if let Some((err, es, ej)) = planned.error {
            let es = if es >= 0 { due[es as usize] as i64 } else { -1 };
            let d = self.error_decision(t, bnd, due, capital, err, es, ej);
            // the loop's runtime/target_plan warning, one per owner of the batch
            for &si in due { cx.warnings.borrow_mut().push((si, usize::MAX, t, d as f64, WARN_PLAN)); }
            return Ok(());
        }
        let d = self.new_decision(t, bnd, due, capital);
        if tracker { self.td[d][TD_TRK] = due[0] as f64; }
        let a0 = self.ta.len();
        let (mut nord, mut nsup) = (0.0, 0.0);
        for c in &planned.cands {
            let mut row = [0.0; NTA];
            let si = due[c.s];
            row[TA_DEC] = d as f64;
            row[TA_SI] = si as f64;
            row[TA_J] = c.j as f64;
            row[TA_PROJ] = c.proj;
            row[TA_TGT] = c.tgt;
            row[TA_REQ] = c.req;
            row[TA_APP] = c.fapp;
            row[TA_CLOSE] = c.close;
            row[TA_OPEN] = c.open;
            row[TA_REASON] = c.reason as f64;
            row[TA_REF] = reference[c.j];
            row[TA_RAWPX] = raw_px[c.j];
            row[TA_RAWT] = rows[c.s].raw[c.j];
            row[TA_ALLOC] = rows[c.s].alloc;
            row[TA_ACT] = rows[c.s].pos[c.j];
            row[TA_WORK] = rows[c.s].work[c.j];
            row[TA_BROKER] = real[c.j];
            if c.fapp != 0.0 { nord += 1.0; }
            if c.reason != R_PLANNED { nsup += 1.0; }
            self.ta.push(row);
            self.ta_rate.push(cx.rate(c.j));
        }
        self.td[d][TD_NADJ] = planned.cands.len() as f64;
        self.td[d][TD_NORD] = nord;
        self.td[d][TD_NSUP] = nsup;
        for r in 0..5 { self.td[d][TD_R0 + r] = planned.resid[r]; }
        // symbols held without a reference price (by name), and the decision's one warning
        let h0 = self.ts.len();
        for &j in &policy.symbol_order { if planned.held[j] { self.ts.push(j as i64); } }
        let nh = self.ts.len() - h0;
        self.td[d][TD_H0] = h0 as f64;
        self.td[d][TD_HN] = nh as f64;
        if nh > 0 { cx.warnings.borrow_mut().push((usize::MAX, usize::MAX, t, d as f64, WARN_PRICE)); }
        // the execution filter: working orders and adjustments need a finite positive raw price
        for &si in due {
            for j in 0..n {
                let k = si * n + j;
                if self.work_seq[k] >= 0 && !(raw_px[j].is_finite() && raw_px[j] > 0.0) { self.work_pop(k); }
            }
        }
        // (strategy, symbol, TA row or none); [approved, requested, fill, discarded clip]
        let mut ea: Vec<(usize, usize, Option<usize>)> = Vec::new();
        let mut ef: Vec<[f64; 4]> = Vec::new();
        let mut planned_cell = vec![false; spec.strategies.len() * n];
        for (q, c) in planned.cands.iter().enumerate() {
            let r = a0 + q;
            let j = c.j;
            let si = due[c.s];
            if !(raw_px[j].is_finite() && raw_px[j] > 0.0) { continue; }
            ea.push((si, j, Some(r)));
            ef.push([self.ta[r][TA_APP], 0.0, 0.0, 0.0]);
            planned_cell[si * n + j] = true;
        }
        // the batch's other working orders become working adjustments, in dict order
        let mut waiting: Vec<(i64, usize, usize)> = Vec::new();
        for &si in due {
            for j in 0..n {
                let k = si * n + j;
                if self.work_seq[k] >= 0 && self.work[k] != 0.0 && !planned_cell[k] {
                    waiting.push((self.work_seq[k], si, j));
                }
            }
        }
        waiting.sort_unstable();
        for &(_, si, j) in &waiting {
            ea.push((si, j, None));
            ef.push([0.0; 4]);
        }
        let ne = ea.len();
        // E7 StatsGroups ([PY] kernel _recompute_caps, _tgt_sg_reason, _tgt_sg_reserve; spec.py admits only groups
        // of target strategies): each group's slots are its members' held cells plus the cells a working remainder
        // is still opening (it holds its slot; [PY] does not count it, KNOWN_BUGS Target-Group-Caps-3); a batch
        // counts its own new positions only
        let groups = &spec.stats_groups;
        let mut gpos = vec![0.0; groups.len()];
        let mut gnew = vec![0.0; groups.len()];
        // MaxSameSym: how many of a group's strategies hold the symbol or are still opening it
        let mut gsym = vec![0.0; groups.len() * n];
        let work_at = |book: &TargetBook, k: usize| if book.work_seq[k] >= 0 { book.work[k] } else { 0.0 };
        for (g, group) in groups.iter().enumerate() {
            for &si in &group.members {
                for j in 0..n {
                    let k = si * n + j;
                    if pos[k].is_some() || work_at(self, k) != 0.0 { gpos[g] += 1.0; gsym[g * n + j] += 1.0; }
                }
            }
        }
        // the effective adjustments: a StatsGroup count cap refuses an opening leg whole (a reversal keeps its
        // close); each records its prior target
        for e in 0..ne {
            let (si, j, Some(r)) = ea[e] else { continue };
            let mut app = self.ta[r][TA_APP];
            let proj = self.ta[r][TA_PROJ];
            let prop = proj + app;
            if policy.no_short && !tracker && !(prop >= 0.0 || proj == prop || (proj * prop > 0.0 && prop.abs() <= proj.abs())) {
                // an account model without shorting: the slot closes to flat, no short opens
                let rc = if proj > 0.0 { -proj } else { 0.0 };
                app = rc;
                self.ta[r][TA_ECLOSE] = rc.abs();
                self.ta[r][TA_EOPEN] = 0.0;
                self.ta[r][TA_EREASON] = R_NO_SHORT;
            } else {
                // the leg is measured from the cell's held quantity and its working remainder: what it requests
                let cur = signed(pos, si, j);
                let work = work_at(self, si * n + j);
                let (reason, owner, admitted, rc) = admit_leg(groups, &mut gpos, &mut gnew, &mut gsym, j, si, cur, work, app);
                if reason > 0 {
                    let code = if reason == 11 { REJ_MAX_SAME_SYMBOL } else { REJ_CAPACITY };
                    cx.refuse(t, si, j, code, GROUP_CAP_NAMES[reason as usize - 1], owner as i64);
                    self.ta[r][TA_ECLOSE] = rc.abs();
                    self.ta[r][TA_EOPEN] = 0.0;
                } else {
                    self.ta[r][TA_ECLOSE] = self.ta[r][TA_CLOSE];
                    self.ta[r][TA_EOPEN] = self.ta[r][TA_OPEN];
                }
                app = admitted;
                self.ta[r][TA_EREASON] = reason as f64;
            }
            self.ta[r][TA_EAPP] = app;
            self.ta[r][TA_EXEC] = 1.0;
            ef[e][0] = app;
            let k = si * n + j;
            if self.prior_seq[k] < 0 { self.prior_seq[k] = self.next_seq(); }
            self.prior[k] = self.ta[r][TA_TGT];
        }
        // A decided cell already at its target is a decision too, with or without an execution quote: its target
        // replaces an older prior target (a cell without one gets no record)
        for &(s, j, target) in &planned.settled {
            let k = due[s] * n + j;
            if self.prior_seq[k] >= 0 { self.prior[k] = target; }
        }
        // external economics per symbol, in first-appearance order: the nonzero requested quantities
        // Stage 1c: a live close event's decision on its forming row is decided at this close, so the row's fill
        // coverage (the earlier events' orders) cannot report it: not capped, and its fills are the close decisions.
        let deciding = this_close && !tracker
            && spec.orders_step_inputs.as_ref().is_some_and(|inputs| inputs.close_decision_row == Some(t));
        let covered = !deciding
            && spec.orders_step_inputs.as_ref().is_some_and(|inputs| inputs.fill_corrections.contains_key(&t));
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut order: Vec<usize> = Vec::new();
        let mut enet = vec![0.0; n];
        // E2: the FuturesMargin per share of the lots each adjustment may open, frozen at its decision row (R4.6, as an
        // ordinary entry's) and read with the side it opens
        let mut mu = vec![0.0; ne];
        for e in 0..ne {
            let (si, j, _) = ea[e];
            let k = si * n + j;
            let mut req = (if self.work_seq[k] >= 0 { self.work[k] } else { 0.0 }) + ef[e][0];
            let (closing, opening) = leg_quantities(signed(pos, si, j), req);
            // a new decision on the cell: an adjustment of nonzero size (one that rounds to zero changes nothing)
            let decided = ea[e].2.is_some() && ef[e][0] != 0.0;
            if decided { self.work_mu[k] = f64::NAN; }
            if cx.margin_on && opening > 0.0 && !decided && self.work_mu[k].is_finite() {
                // a remainder carried with no new decision: its decision's frozen unit
                mu[e] = self.work_mu[k];
            } else if cx.margin_on && opening > 0.0 {
                let i = local.at(j, if this_close { t } else { t - 1 });
                let held = pos[k].as_ref().map_or(0.0, |p| p.shares);
                mu[e] = if cx.margin_nodes[si].is_some() && i == usize::MAX { f64::NAN }
                    else { cx.margin(si, j, i, pos, true, held, sign(req))? };
                self.work_mu[k] = mu[e];
                if mu[e].is_nan() {
                    // an n/a FuturesMargin (F5, as an ordinary setup's): the opening part is dropped, the reduction
                    // still goes; recoverable, the next decision plans afresh
                    cx.refuse(t, si, j, REJ_SETUP_SKIP, "futures_margin_unavailable", OWNER_STRATEGY);
                    let allowed = closing.copysign(req);
                    let rest = allowed - ef[e][0];
                    if rest != 0.0 { self.work_set(k, rest); } else { self.work_pop(k); }
                    req = allowed;
                    mu[e] = 0.0;
                }
            }
            if spec.strategies[si].target.as_ref().is_some_and(|x| x.run_off) && !tracker {
                // [PY] driver.py: a run-off owner's combined order is cut to what reduces its actual holding, and the
                // forbidden opening part leaves its working order too
                let allowed = eligibility(signed(pos, si, j), req);
                if allowed != req {
                    let rest = allowed - ef[e][0];
                    if rest != 0.0 { self.work_set(k, rest); } else { self.work_pop(k); }
                    req = allowed;
                }
            }
            if req != 0.0 && covered && !tracker {
                // [PY] a covered bar: each leg fills at most what the broker filled of its order; the close first,
                // the open only after the whole close
                let held = signed(pos, si, j);
                let closing = if held * req < 0.0 { pymin(held.abs(), req.abs()) } else { 0.0 };
                let opening = req.abs() - closing;
                let held_side = if held > 0.0 { 1.0 } else { -1.0 };
                let req_side = if req > 0.0 { 1.0 } else { -1.0 };
                let closed = pymin(closing, self.fill_cap(cx, t, si, j, "exit", held_side, "market"));
                let opened = if closed == closing {
                    pymin(opening, self.fill_cap(cx, t, si, j, "entry", req_side, "market"))
                } else { 0.0 };
                req = (closed + opened).copysign(req);
            }
            ef[e][1] = req;
            ef[e][2] = 0.0;
            ef[e][3] = 0.0;
            if req == 0.0 { continue; }
            if members[j].is_empty() { order.push(j); }
            members[j].push(e);
            enet[j] += req;
        }
        if at_close { cx.rate_row.set(t + 1); }
        let eon: Vec<bool> = members.iter().map(|m| !m.is_empty()).collect();
        // the projected book: the account's sum over its strategies, in strategy order
        let mut pq = vec![0.0; n];
        for (j, slot) in pq.iter_mut().enumerate() {
            if tracker { *slot = signed(pos, due[0], j); continue; }
            let values: Vec<f64> = real_strategies.iter().map(|&si| signed(pos, si, j)).collect();
            // ([PY] one symbol: np.sum over the strategies; else a running sum)
            *slot = if n == 1 { pairwise_sum(&values) } else { values[1..].iter().fold(values[0], |acc, v| acc + v) };
        }
        let initial_pq = pq.clone();
        // E8: the bar's participation budget per symbol, from the previous completed bar's volume (`fill_volumes`, D8;
        // none on a bar that did not trade); None without an entry volume cap
        let mvp = spec.max_volume_participation;
        // A covered live row's legs are the broker's proven fills (each capped by what its order filled): they are
        // booked as filled. The volume budget, the account caps and the cash factor size orders when they are
        // proposed (on the decision rows), never a fill already made.
        let proven = covered && !tracker;
        let volume_budget = |j: usize| (mvp > 0.0 && !tracker && !proven).then(|| {
            let i = local.at(j, t);
            let volume = if i == usize::MAX { 0.0 } else { cx.fill_volume_at(j, i) };
            if volume.is_finite() && volume > 0.0 { volume * mvp } else { 0.0 }
        });
        // an opening fill's route slippage and the order price its formula reads: the decision's close
        let route = |j: usize| (if at_close { CLOSE_COST } else { OPEN_COST }, reference[j]);
        let mut ex = vec![0.0; n];
        let mut ecomm = vec![0.0; n];
        let mut ebasis = vec![0.0; n];
        let mut ereason = vec![0i64; n];
        for &j in &order {
            let req_net = enet[j];
            let rp = raw_px[j];
            ex[j] = rp;
            if !(rp.is_finite() && rp > 0.0) { enet[j] = 0.0; continue; }
            let cur = pq[j];
            let mut permitted = req_net;
            if let Some(budget) = volume_budget(j) {
                // E8 ([PY] kernel _tgt_batch): the account's net order, a reduction too, fills at most the bar's
                // participation budget less what this bar's target orders took; the rest stays a working remainder
                let avail = pymax(0.0, budget - self.tvol[j]);
                permitted = if permitted != 0.0 { pymin(permitted.abs(), avail).copysign(permitted) } else { 0.0 };
            }
            enet[j] = permitted;
            pq[j] += permitted;
            if req_net.abs() <= 1e-12 {
                for &e in &members[j] { ef[e][2] = ef[e][1]; }
            } else {
                allocate_net(&mut ef, &members[j], req_net, permitted, 1);
            }
            if !tracker { self.tvol[j] += permitted.abs(); }
            let net = permitted;
            if net.abs() <= 1e-12 { continue; }
            let (e_px, e_comm) = price_net(cx, local, t, &ea, &ef, &members[j], j, cur, net, rp, route(j), policy, pos)?;
            ex[j] = e_px;
            ecomm[j] = e_comm;
            ebasis[j] = pysum(members[j].iter().filter(|&&e| ef[e][2] * net > 0.0).map(|&e| ef[e][2].abs()));
        }
        let mut clip_reason = 0i64;
        // A NextOpen (NextClose) batch plans from the previous close's equity; when the trading since has left the
        // account at nonpositive equity at the execution prices, its fills only reduce and nothing new opens.
        let open_equity = if this_close { f64::INFINITY } else { self.account_equity(cx, pos, *money.cash, &val) };
        if !order.is_empty() && !tracker && !proven {
            // Only the opening portion joins the common cash factor. Quote factor zero first: only permitted reductions
            // may establish the inherited-cap baseline. Then test one and search the upper limits.
            let before: Vec<f64> = ef.iter().map(|row| row[2]).collect();
            let held_at = |e: usize| { let (si, j, _) = ea[e]; signed(pos, si, j) };
            let initial_net = enet.clone();
            let initial_reasons = ereason.clone();
            // the batch's strategies whose quantity the common factor scales, and the cell each adjustment fills
            let mut opening = vec![false; spec.strategies.len()];
            for e in 0..ne {
                if before[e] != scaled_increase(held_at(e), before[e], 0.0, policy.lot)? { opening[ea[e].0] = true; }
            }
            let mut cell_e: HashMap<usize, usize> = HashMap::new();
            for (e, &(si, j, _)) in ea.iter().enumerate() { cell_e.entry(si * n + j).or_insert(e); }
            let mut reduced_fills = vec![0.0; ne];
            let (mut low, mut high) = (0.0f64, 1.0f64);
            let mut upper_reason = 0i64;
            let mut reduced_net = vec![0.0; n];
            let mut reduced_equity = 0.0;
            for iteration in 0..58 {
                let factor = if iteration == 0 || iteration == 57 { 0.0 } else if iteration == 1 { 1.0 }
                    else if iteration == 56 || upper_reason == 0 { low } else { (low + high) * 0.5 };
                pq.copy_from_slice(&initial_pq);
                for e in 0..ne {
                    let scaled = scaled_increase(held_at(e), before[e], factor, policy.lot)?;
                    ef[e][2] = scaled;
                    ef[e][3] = before[e] - scaled;
                }
                for &j in &order {
                    let mut net = 0.0;
                    for &e in &members[j] { net += ef[e][2]; }
                    let req_net = net;
                    let renetted = req_net * initial_net[j] < 0.0 || req_net.abs() > initial_net[j].abs() + 1e-12;
                    let reason = if renetted { cap_reason(cx, policy, j, pq[j], req_net, &val, limit, &pq) } else { 0 };
                    ereason[j] = if reason > 0 { reason } else { initial_reasons[j] };
                    if reason > 0 { net = if pq[j] * (pq[j] + req_net) < 0.0 { -pq[j] } else { 0.0 }; }
                    if let Some(budget) = volume_budget(j) {
                        let avail = pymax(0.0, budget - (self.tvol[j] - initial_net[j].abs()));
                        net = if net != 0.0 { pymin(net.abs(), avail).copysign(net) } else { 0.0 };
                    }
                    if req_net.abs() > 1e-12 { allocate_net(&mut ef, &members[j], req_net, net, 2); }
                    pq[j] += net;
                    enet[j] = net;
                    ex[j] = raw_px[j];
                    ecomm[j] = 0.0;
                    if net.abs() <= 1e-12 { continue; }
                    let cur = initial_pq[j];
                    let (e_px, e_comm) = price_net(cx, local, t, &ea, &ef, &members[j], j, cur, net, raw_px[j], route(j), policy, pos)?;
                    ex[j] = e_px;
                    ecomm[j] = e_comm;
                }
                if iteration == 0 { for e in 0..ne { reduced_fills[e] = ef[e][2]; } }
                let shift = self.collateral_shift(cx, pos, fill_cash(cx, *money.cash, &enet, &ex, &ecomm), &ea, &ef, &ex, &mu);
                let gf = GroupFill { due, opening: &opening, cell_e: &cell_e, ef: &ef, reduced: &reduced_fills, pos,
                                     formula: &self.gcaps };
                if iteration == 0 {
                    reduced_net.copy_from_slice(&enet);
                    reduced_equity = fill_equity(cx, *money.cash, &initial_pq, &enet, &val, &ex, &ecomm);
                    if !(open_equity > 0.0) {
                        clip_reason = XR_EQUITY;
                        break;
                    }
                } else if iteration == 1 {
                    // the upper search allows an inherited group net-floor deficit to hold; the final candidate must
                    // meet the floor when it keeps an opening portion (reason 14), else it falls back to factor zero
                    upper_reason = fill_reason(cx, policy, &initial_pq, &enet, &val, &ex, &ecomm, &reduced_net, reduced_equity,
                                               *money.cash, shift, &gf, false);
                    clip_reason = fill_reason(cx, policy, &initial_pq, &enet, &val, &ex, &ecomm, &reduced_net, reduced_equity,
                                              *money.cash, shift, &gf, true);
                    if clip_reason == 0 { break; }
                    if upper_reason == 0 { low = 1.0; }
                } else if iteration == 56 {
                    let reason = fill_reason(cx, policy, &initial_pq, &enet, &val, &ex, &ecomm, &reduced_net, reduced_equity,
                                             *money.cash, shift, &gf, true);
                    if reason == XR_MIN_NET { clip_reason = reason; } else { break; }
                } else if iteration < 56 && upper_reason != 0 {
                    let reason = fill_reason(cx, policy, &initial_pq, &enet, &val, &ex, &ecomm, &reduced_net, reduced_equity,
                                             *money.cash, shift, &gf, false);
                    if reason == 0 { low = factor; } else { clip_reason = reason; high = factor; }
                }
            }
            for &j in &order {
                self.tvol[j] += enet[j].abs() - initial_net[j].abs();
                ebasis[j] = pysum(members[j].iter().filter(|&&e| ef[e][2] * enet[j] > 0.0).map(|&e| ef[e][2].abs()));
            }
        }
        // the adjustments' broker view after the net, and the account-cap reason
        for e in 0..ne {
            let (_, j, Some(r)) = ea[e] else { continue };
            self.ta[r][TA_BAFTER] = self.ta[r][TA_BROKER] + if eon[j] && !tracker { enet[j] } else { 0.0 };
            self.ta[r][TA_XR] = if eon[j] { ereason[j] as f64 } else { 0.0 };
            if ef[e][3] != 0.0 { self.ta[r][TA_XR] = clip_reason as f64; }
        }
        // commit: working remainders, attribution fills, bookkeeping
        let mut xq = vec![0.0; n];
        let mut xc = vec![0.0; n];
        let mut xon = vec![false; n];
        let mut xord: Vec<usize> = Vec::new();
        for e in 0..ne {
            let (si, j, adj) = ea[e];
            let k = si * n + j;
            let req = (if self.work_seq[k] >= 0 { self.work[k] } else { 0.0 }) + ef[e][0];
            let quantity = ef[e][2];
            let rem = req - quantity - ef[e][3];
            if rem.abs() > 1e-12 { self.work_set(k, rem); } else { self.work_pop(k); }
            if quantity == 0.0 { continue; }
            let cq = pos[k].as_ref().map_or(0.0, |p| p.shares);
            let (rp, price, basis) = (raw_px[j], ex[j], ebasis[j]);
            let comm = if basis > 0.0 && quantity * enet[j] > 0.0 { ecomm[j] * (quantity.abs() / basis) } else { 0.0 };
            if !tracker {
                if !xon[j] { xon[j] = true; xord.push(j); }
                xq[j] += quantity;
                xc[j] += comm;
            }
            let fpx = if policy.fill_pre_fee { rp } else { price };
            let old_side = pos[k].as_ref().map_or(0.0, |p| p.tside);
            let held = pos[k].as_ref().map(|p| (p.entry_row, p.fill_price));
            let result = self.fill(cx, pos, money, t, si, j, quantity, fpx, price, comm, false, mu[e])?;
            let new_side = if quantity > 0.0 { 1.0 } else { -1.0 };
            if deciding {
                if let Some((_, export)) = cx.orders.as_ref() {
                    let mut export = export.borrow_mut();
                    if let (true, Some((entry_row, entry_price))) = (result.closed > 0.0, held) {
                        export.close_decisions.push((t, si, j, "exit", old_side, result.closed, rp, cq, entry_row,
                                                     entry_price));
                    }
                    if result.opened > 0.0 {
                        export.close_decisions.push((t, si, j, "entry", new_side, result.opened, rp, 0.0, t, price));
                    }
                }
            }
            Self::orders_legs(cx, t, si, j, old_side, new_side, &result, rp,
                              if boundary == NEXT_OPEN { "open" } else { "close" }, this_close);
            let adj_row = adj.map_or(-1.0, |r| r as f64);
            self.fill_row(cx, TFK_ATTR, d as f64, adj_row, si as f64, j, t, quantity, fpx, price, comm, req, rem, Some(&result), 0.0, 0.0);
            account_fill(cx, money, si, j, &result, &self.te);
            if result.opened > 0.0 && (result.closed > 0.0 || cq == 0.0) {
                if let Some(p) = pos.get_mut(k) {
                    p.entry_row = t;
                    p.bars_held = if this_close { 0.0 } else { 1.0 };
                    p.entry_qty = result.opened;
                }
            } else if result.opened > 0.0 {
                if let Some(p) = pos.get_mut(k) { p.entry_qty += result.opened; }
            }
            // (a tracker's close is no account exit: it starts no re-entry pass)
            if result.closed > 0.0 && !money.exited[k] && !tracker {
                money.exited[k] = true;
                money.exited_list.push(k);
            }
        }
        for &j in &xord {
            if xq[j].abs() <= 1e-12 { continue; }
            let comps = members[j].len() as f64;
            self.fill_row(cx, TFK_EXT, d as f64, -1.0, -1.0, j, t, xq[j], raw_px[j], ex[j], xc[j], 0.0, 0.0, None, comps, 0.0);
        }
        Ok(())
    }

    /// The records for the result payload.
    pub(super) fn records(&self, pos: &[Option<Pos>], spec: &PortfolioSpec) -> TargetRecords {
        let mut prior: Vec<(usize, usize, i64, f64)> = (0..self.prior.len()).filter(|&k| self.prior_seq[k] >= 0)
            .map(|k| (k / self.n_sym, k % self.n_sym, self.prior_seq[k], self.prior[k])).collect();
        prior.sort_by_key(|x| x.2);
        let open = pos.iter().enumerate().filter_map(|(k, p)| p.as_ref().map(|p|
            (k / self.n_sym, k % self.n_sym, p.side_of(&spec.strategies[k / self.n_sym]), p.shares))).collect();
        TargetRecords { td: self.td.concat(), ts: self.ts.clone(), ta: self.ta.concat(), tf: self.tf.concat(),
            te: self.te.concat(),
            rates: [self.ta_rate.clone(), self.tf_rate.clone(), self.te_rate.concat()], prior, open, marks: self.vclose.clone() }
    }
}

/// Whether a static formula needs only its base-clock data and, when unpadded, its aligned columns.
/// A formula reading the position or the account (evaluated at the decision, C14).
/// The equity statistics a runtime target formula reads (spec.py _TARGET_STATISTIC_READS), as an entry formula reads
/// them ([PY] driver.py _target_raw_value -> _realtest_runtime_values): settled after the last completed row, since
/// a target decision runs before this row's statistics advance. The other slots are refused by spec.py.
fn target_statistics(cx: &Ctx, members: &[usize], combined: bool, group: Option<usize>) -> [f64; crate::stats::COUNT] {
    let row = cx.row.get();
    cx.statistics.borrow().values(members, combined, group, cx.period_numbers[row], f64::NAN, false, cx.intraday)
}

/// A runtime target's scoped statistics and position sums over the decision close.
struct TargetEnv<'c, 'a> {
    cx: &'c Ctx<'a>,
    si: usize,
    local: &'c Local,
    row: usize,
    positions: &'c [AggItem],
}

impl crate::rt::Env for TargetEnv<'_, '_> {
    fn extern_at(&self, name: &str) -> Result<Option<PosCtx>, String> {
        let cx = self.cx;
        let (statistics, stat_scope, stat_group) = if name == "combined" {
            let members: Vec<usize> = cx.spec.strategies.iter().enumerate()
                .filter_map(|(i, s)| (!s.tracker || cx.spec.strategies[self.si].tracker).then_some(i)).collect();
            (target_statistics(cx, &members, true, None), Some(usize::MAX), None)
        } else if let Some((g, group)) = (!cx.names.contains_key(name)).then(|| cx.spec.stats_groups.iter().enumerate()
                .find(|(_, g)| g.name.eq_ignore_ascii_case(name))).flatten() {
            let multi = group.members.len() > 1;
            (target_statistics(cx, &group.members, false, multi.then_some(g)), group.members.first().copied(),
             multi.then_some(g))
        } else {
            let &o = cx.names.get(name).ok_or_else(|| format!("Extern(@{name}): unknown strategy"))?;
            (target_statistics(cx, &[o], false, None), Some(o), None)
        };
        Ok(Some(PosCtx { statistics, stat_scope, stat_group, ..PosCtx::default() }))
    }
    fn aggregate(&self, id: usize, ctx: &PosCtx) -> Result<f64, String> {
        let node = &self.cx.program.nodes[id];
        let Some(scope) = ctx.stat_scope.filter(|&si| si < self.cx.spec.strategies.len()) else {
            return Err("target PositionSum requires Extern with a named strategy".into());
        };
        let mut total = 0.0;
        for pos in self.positions.iter().filter(|pos| pos.strategy == scope) {
            let i = self.local.at(pos.symbol, self.row);
            let mut item = pos.ctx();
            item.position_shares = item.shares;
            total += crate::rt::eval(self.cx.program, &self.cx.cols[pos.symbol], node.args[0],
                (i != usize::MAX).then_some(i), &item)?;
        }
        Ok(total)
    }
    fn book_offset(&self, x: usize, bars: usize, ctx: &PosCtx) -> Result<f64, String> {
        match self.cx.program.nodes[x].op {
            Op::PortfolioStat(stat) => self.cx.lagged_statistic(self.si, stat, bars, ctx),
            _ => Err(format!("Offset({bars}) over a book value is not supported in a target formula")),
        }
    }
    fn netpct_stddev(&self, bars: usize, ctx: &PosCtx) -> Result<f64, String> {
        self.cx.netpct_stddev(self.si, bars, ctx)
    }
}

/// The target formula a strategy decides with at this boundary: an event owner's formula of the event, else its
/// `quantity_expr` (None: the constant `quantity`).
fn target_formula(st: &crate::strat::StrategySpec, boundary: u8) -> Option<usize> {
    if st.target.as_ref().is_some_and(|x| x.events) {
        return field(st, if boundary == NEXT_OPEN { "target_next_open" } else { "target_this_close" });
    }
    st.ids.quantity_expr
}

fn runtime(program: &Program, id: usize) -> bool { program.nodes[id].position || program.nodes[id].portfolio }

/// Whether a target formula evaluates on a symbol's whole-grid copy as [PY]'s dense matrix does.
fn dense_safe(program: &Program, id: usize) -> bool {
    let mut stack = vec![id];
    let mut seen = std::collections::HashSet::new();
    while let Some(k) = stack.pop() {
        if !seen.insert(k) { continue; }
        let node = &program.nodes[k];
        if node.clock != crate::ir::Clock::Base { return false; }
        // BarNum is not here: it counts the symbol's own finite closes and is 0 on a row without one, so the padded
        // copy gives it the value [PY] does (run.py cumsum of the valid rows, 0 where invalid). A padded Extern read
        // is rebuilt over the whole grid (`prepare`). A data or provider column has no value outside the symbol's own
        // rows: the padded copy reads NaN there, which is no decision (a calendar leaf reads its whole-grid series).
        // An aggregate item reads the position symbol's rows, independent of the target symbol's data range.
        if matches!(node.op, Op::Aggregate { .. }) { continue; }
        if matches!(node.op, Op::Cross(..) | Op::ClockRead(..)
            | Op::SessionOhl(_) | Op::SelfRef(_) | Op::Unsupported(_)) { return false; }
        // An Extern read is a whole column of the source symbol, prepared by the panel barrier on the source's own
        // bars: nothing under it is evaluated on this symbol's padded copy, so its own subtree needs no check.
        if matches!(node.op, Op::Extern(_)) { continue; }
        stack.extend(node.args.iter().copied());
    }
    true
}

/// The Extern nodes the target formulas read (every node of a dense-safe formula is on the base clock).
fn extern_reads(program: &Program, roots: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = roots.to_vec();
    while let Some(k) = stack.pop() {
        if !seen.insert(k) { continue; }
        if matches!(program.nodes[k].op, Op::Extern(_)) { out.push(k); continue; }
        stack.extend(program.nodes[k].args.iter().copied());
    }
    out
}

/// The split ratio at row `t` of symbol `j`, 1 without one ([PY] setup maps NaN and 0 to no split). A dry-run open's
/// synthetic bar has none (the book stays in the decision row's units; nothing of the next row is read).
fn split_at(cx: &Ctx, local: &Local, t: usize, j: usize) -> f64 {
    let (Some(id), i) = (cx.spec.split_node, local.at(j, t)) else { return 1.0 };
    if i == usize::MAX || t == local.dry.load(std::sync::atomic::Ordering::Relaxed) { return 1.0; }
    let ratio = cx.cols[j][&id].at(i);
    if ratio.is_finite() && ratio != 0.0 { ratio } else { 1.0 }
}

/// A new target slot; the position fields of an order-mode entry do not apply.
fn target_slot(t: usize) -> Pos {
    Pos { shares: 0.0, pyramid_level: 0, entry_qty: 0.0, exit_num: 0.0, category: -1, fill_price: f64::NAN, rate: 1.0, raw_fill: f64::NAN,
        anchor: f64::NAN, entry_row: t, bars_held: 0.0, bars_prev: 0.0, entry_commission: 0.0, dividends: 0.0, roll_costs: 0.0,
        funding: 0.0, margin_unit: 0.0, entry_trade_value: 0.0, entry_kind: "", allocation_basis: 0.0, fraction: 0.0,
        fraction_basis: 0.0, exit_queued: false, open_due: false, session_close_decision: None, queued_qty: 0.0, src: 0, level_day: (-1, -1), levels: (None, None),
        level_qty: (0.0, 0.0), marks: [f64::NAN; 4], marks_prev: [f64::NAN; 4], excursions: [0.0; 2], excursions_prev: [0.0; 2],
        prev_exit: [f64::NAN; 2], prev_exit_row: [-1; 2], tside: 0.0, exit_drain: 0.0, exit_num_open: 0.0,
        target_shares: 0.0, held_offset: 0.0, seed_raw: f64::NAN }
}

/// `_tgt_accounting` ([PY] _record_target_fill_accounting): the strategy's realized P&L and commissions; for an
/// account member, the P&L recording (each closed episode's gross P&L on its side, the commission split over the
/// legs by quantity) and the ledger's principal, fee and realized P&L events.
fn account_fill(cx: &Ctx, money: &mut Money, si: usize, j: usize, result: &FillResult, te: &[[f64; NEP]]) {
    money.realized[si] += result.realized;
    money.cum_comm[si] -= result.fee;
    cx.own_realized.borrow_mut()[si] = money.realized[si];
    cx.own_commission.borrow_mut()[si] = money.cum_comm[si];
    if cx.spec.strategies[si].tracker { return; }
    if let Some(book) = &cx.pnl {
        let mut book = book.borrow_mut();
        for episode in &te[result.episodes.clone()] { cx.add_income(&mut book, si, j, episode[2], episode[8]); }
        let total = 0.0 + result.legs.iter().filter(|leg| leg.1 > 0.0).map(|leg| leg.1).sum::<f64>();
        for &(side, quantity) in result.legs.iter().filter(|leg| leg.1 > 0.0) {
            cx.add_income(&mut book, si, j, side, (result.fee * quantity) / total);
        }
    }
    let (si_, j_) = (si as i64, j as i64);
    cx.account_event_on(si_, j_, "trade_principal", result.principal, 0.0, 0.0, "free_cash", None);
    if result.fee != 0.0 { cx.account_event_on(si_, j_, "fee", result.fee, result.fee, 0.0, "free_cash", None); }
    if result.realized != 0.0 {
        cx.account_event_on(si_, j_, "realized_pnl", 0.0, result.realized, 0.0, "free_cash", None);
    }
}

/// Pass 1 fills each member up to the permitted net; pass 2 fills scaled quantities in place.
fn allocate_net(ef: &mut [[f64; 4]], members: &[usize], req_net: f64, permitted: f64, pass: usize) {
    let sign = if req_net > 0.0 { 1.0 } else { -1.0 };
    let source = if pass == 1 { 1 } else { 2 };
    let opposing = pysum(members.iter().filter(|&&e| ef[e][source] * sign < 0.0).map(|&e| ef[e][source].abs()));
    let mut budget = opposing + permitted.abs();
    for &e in members {
        let x = ef[e][source];
        if x * sign < 0.0 {
            if pass == 1 { ef[e][2] = x; }
        } else if pass == 1 || x * sign >= 0.0 {
            let filled = pymin(x.abs(), budget);
            ef[e][2] = filled.copysign(x);
            budget -= filled;
        }
    }
}

/// The net's one execution price and commission, priced as its first same-direction member.
#[allow(clippy::too_many_arguments)]
fn price_net(cx: &Ctx, local: &Local, t: usize, ea: &[(usize, usize, Option<usize>)], ef: &[[f64; 4]], members: &[usize], j: usize,
             cur: f64, net: f64, rp: f64, route: (usize, f64), policy: &TargetPortfolio, pos: &Book) -> Result<(f64, f64), String> {
    let mut pricing = ea[members[0]].0;
    for &e in members {
        if ef[e][1] * net > 0.0 { pricing = ea[e].0; break; }
    }
    let proj = cur + net;
    let is_entry = cur == 0.0 || cur * proj < 0.0 || (cur * proj > 0.0 && proj.abs() > cur.abs());
    let side = if is_entry { if net > 0.0 { 1.0 } else { -1.0 } } else if cur > 0.0 { 1.0 } else { -1.0 };
    let bar = local.at(j, t);
    let px = exec_price(cx, pricing, j, bar, rp, side, is_entry, if policy.open_slip_bps > 0.0 { policy.open_slip_bps } else { policy.slippage_bps }, net,
                        is_entry.then_some(route), pos)?;
    if cx.refuses_price(pricing, rp, px) {
        // [PY] _refuse_nonpositive_fill drops the net and warns: a cost of 100% or more, not copied
        return Err("target mode: a cost priced a target fill at or below zero (not supported yet)".into());
    }
    let comm = commission(cx, pricing, j, bar, net.abs(), px, !is_entry, pos)?;
    Ok((px, comm))
}

/// `_exec_price` for a target fill of `shares`: slippage, the slippage model (fixed bps or sqrt_impact on the fill's
/// size, [PY] _compute_fill_price shares_context_), the impact model, the fee in bps, then PriceRound and the fill-price
/// step. `route`: the fill's route slot and the FillPrice its slippage formula (OpenSlip, CloseSlip) reads.
#[allow(clippy::too_many_arguments)]
fn exec_price(cx: &Ctx, si: usize, j: usize, bar: usize, raw: f64, side: f64, is_entry: bool, bps: f64, shares: f64,
              route: Option<(usize, f64)>, pos: &[Option<Pos>]) -> Result<f64, String> {
    if !raw.is_finite() { return Ok(raw); }
    let st = &cx.spec.strategies[si];
    let row = (bar != usize::MAX).then_some(bar);
    let (fee, direction) = (cx.spec.fee_bps, if is_entry { side } else { -side });
    let k = if st.fee_fast { bps + fee } else { bps } / 1e4;
    let px = if let Some((id, anchor)) = route.and_then(|(slot, anchor)| Some((field(st, ROUTE_SLIP_FIELDS[slot])?, anchor))) {
        let ctx = PosCtx { fill_price: anchor, is_exit: !is_entry as i32 as f64, side, ..PosCtx::default() };
        let slip = cx.eval(si, j, id, row, &ctx, pos)?;
        raw + direction * if slip.is_finite() { slip } else { 0.0 }
    } else if let Some(id) = field(st, "slippage") {
        let ctx = PosCtx { fill_price: raw, ..PosCtx::default() };
        let slip = cx.eval(si, j, id, row, &ctx, pos)?;
        raw + (if is_entry { side } else { -side }) * slip
    } else if k == 0.0 { raw } else if side > 0.0 {
        if is_entry { raw * (1.0 + k) } else { raw * (1.0 - k) }
    } else if is_entry { raw * (1.0 - k) } else { raw * (1.0 + k) };
    let px = cx.spec.apply_fixed_slippage(px, direction);
    let px = cx.sqrt_impact(j, row, px, shares, direction);
    let px = cx.impact(j, row, px, shares, direction);
    let px = if st.fee_fast { px } else { px * (1.0 + direction * (fee / 1e4)) };
    let px = price_round(px, cx.step(si, j, row, px, pos)?)?;
    let step = cx.spec.fill_price_round_step;
    Ok(if step > 0.0 && !st.price_round_explicit && !st.default_tick { (px / step).round_ties_even() * step } else { px })
}

#[allow(clippy::too_many_arguments)]
fn commission(cx: &Ctx, si: usize, j: usize, bar: usize, shares: f64, px: f64, exiting: bool, pos: &[Option<Pos>])
    -> Result<f64, String> {
    let ctx = PosCtx { shares: shares.abs(), fill_price: px, is_exit: if exiting { 1.0 } else { 0.0 },
                       side: cx.spec.strategies[si].side, ..PosCtx::default() };
    cx.commission(si, j, (bar != usize::MAX).then_some(bar), &ctx, pos)
}

/// `_target_account_cap_reason` of a re-netted leg: 1 (exposure_cap: long, short, the one-sided net band, gross),
/// 2-4 (the invested dollars) or 0.
#[allow(clippy::too_many_arguments)]
fn cap_reason(cx: &Ctx, policy: &TargetPortfolio, j: usize, cur: f64, delta: f64, raw: &[f64], capital: f64, pq: &[f64]) -> i64 {
    let proj = cur + delta;
    if proj == 0.0 || (cur * proj > 0.0 && proj.abs() <= cur.abs()) { return 0; }
    let n = raw.len();
    let (mut longs, mut shorts) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..n {
        let v = (if k == j { proj } else { pq[k] }) * raw[k] * cx.pv_seen(k);
        longs[k] = if v >= 0.0 { v } else { 0.0 };
        shorts[k] = if -v >= 0.0 { -v } else { 0.0 };
    }
    let long_v = pairwise_sum(&longs);
    let short_abs = pairwise_sum(&shorts);
    let scale = if policy.weight_mode { if capital.is_finite() && capital != 0.0 { capital } else { 1.0 } } else { 1.0 };
    let cap = |x: Option<f64>| x.map_or(f64::INFINITY, |v| v * scale);
    let (cap_long, cap_short, cap_gross) = (cap(policy.caps[CAP_LONG]), cap(policy.caps[CAP_SHORT]), cap(policy.caps[CAP_GROSS]));
    let min_net = policy.caps[CAP_MIN_NET].map_or(f64::NEG_INFINITY, |v| v * scale);
    let max_net = cap(policy.caps[CAP_MAX_NET]);
    let short_v = -short_abs;
    // [PY] driver_accounting._exposure_caps_breached: the net band is one-sided by the leg's own net change
    let net_change = delta * (raw[j] * cx.pv_seen(j));
    if (cap_long.is_finite() && cap_breached_above(long_v, cap_long))
        || (cap_short.is_finite() && cap_breached_above(-short_v, cap_short))
        || (min_net.is_finite() && net_change < 0.0 && cap_breached_below(long_v + short_v, min_net))
        || (max_net.is_finite() && net_change > 0.0 && cap_breached_above(long_v + short_v, max_net))
        || (cap_gross.is_finite() && cap_breached_above(long_v - short_v, cap_gross)) {
        return 1;
    }
    // then the invested dollars ([PY] _target_account_cap_reason: max_invested, max_long_invested, max_short_invested)
    let invested = [long_v + short_abs, long_v, short_abs];
    for (k, (value, limit)) in invested.iter().zip(policy.invested).enumerate() {
        if limit.is_some_and(|cap| cap.is_finite() && cap_breached_above(*value, cap)) { return 2 + k as i64; }
    }
    0
}

/// `target_fill_equity`: equity at the carried boundary marks after the quoted fills and their costs.
fn fill_equity(cx: &Ctx, mut cash: f64, held: &[f64], net: &[f64], val: &[f64], ex: &[f64], comm: &[f64]) -> f64 {
    for j in 0..net.len() {
        let pv = cx.pv_seen(j);
        if net[j] != 0.0 { cash -= (net[j] * ex[j]) * pv + comm[j]; }
        let value = ((held[j] + net[j]) * val[j]) * pv;
        if value.is_finite() { cash += value; }
    }
    cash
}

/// `target_fill_cash`: the cash after the quoted fills and their costs.
fn fill_cash(cx: &Ctx, mut cash: f64, net: &[f64], ex: &[f64], comm: &[f64]) -> f64 {
    for j in 0..net.len() {
        if net[j] != 0.0 { cash -= (net[j] * ex[j]) * cx.pv(j) + comm[j]; }
    }
    cash
}

/// `target_fill_fits`.
/// `shift`: the native futures free cash after the fills less the plain cash after them (0 without collateral, E2).
#[allow(clippy::too_many_arguments)]
fn fill_fits(cx: &Ctx, policy: &TargetPortfolio, mut cash: f64, held: &[f64], net: &[f64], val: &[f64], ex: &[f64], comm: &[f64],
             shift: f64) -> bool {
    let (mut marks, mut long_value) = (0.0, 0.0);
    for j in 0..net.len() {
        let pv = if policy.leverage == 1.0 { cx.pv(j) } else { cx.pv_seen(j) };
        if net[j] != 0.0 { cash -= (net[j] * ex[j]) * pv + comm[j]; }
        let value = ((held[j] + net[j]) * val[j]) * pv;
        if value.is_finite() {
            marks += value;
            long_value += pymax(value, 0.0);
        }
    }
    let equity = cash + marks;
    let leverage = policy.leverage;
    let floor = policy.min_free_cash - pymax(equity, 0.0) * (leverage - 1.0);
    cash + shift >= floor && (leverage == 1.0 || long_value <= pymax(equity, 0.0) * leverage)
}

/// `_tgt_fill_reason` of the slice: value caps and cash at the quoted boundary.
#[allow(clippy::too_many_arguments)]
fn fill_reason(cx: &Ctx, policy: &TargetPortfolio, held: &[f64], net: &[f64], val: &[f64], ex: &[f64], comm: &[f64],
               reduced_net: &[f64], before_equity: f64, cash: f64, shift: f64, gf: &GroupFill, check_minimum: bool) -> i64 {
    let equity = fill_equity(cx, cash, held, net, val, ex, comm);
    let (mut al, mut ash, mut bl, mut bs) = (0.0, 0.0, 0.0, 0.0);
    let n = net.len();
    let mut marks = val.to_vec();
    for j in 0..n {
        if net[j] != 0.0 { marks[j] = ex[j]; }
        let old = ((held[j] + reduced_net[j]) * marks[j]) * cx.pv_seen(j);
        let new = ((held[j] + net[j]) * marks[j]) * cx.pv_seen(j);
        if old.is_finite() {
            bl += pymax(old, 0.0);
            bs += pymax(-old, 0.0);
        }
        if new.is_finite() {
            al += pymax(new, 0.0);
            ash += pymax(-new, 0.0);
        }
    }
    // [PY] driver.py value_caps_: the account's long, short, gross and max-net exposure, then its invested dollars
    let inf = |x: Option<f64>| x.unwrap_or(f64::INFINITY);
    let caps = [inf(policy.caps[CAP_LONG]), inf(policy.caps[CAP_SHORT]), inf(policy.caps[CAP_GROSS]),
                inf(policy.caps[CAP_MAX_NET]), inf(policy.invested[0]), inf(policy.invested[1]), inf(policy.invested[2])];
    let reason = value_cap_reason(al, ash, bl, bs, equity, before_equity, &caps, policy.weight_mode);
    if reason > 0 { return reason; }
    if let Some(symcap) = policy.caps[CAP_SYM].filter(|v| v.is_finite()) {
        for j in 0..n {
            let old = (((held[j] + reduced_net[j]) * marks[j]) * cx.pv_seen(j)).abs();
            let new = (((held[j] + net[j]) * marks[j]) * cx.pv_seen(j)).abs();
            let limit = pymax(equity, 0.0) * symcap;
            let prior_limit = pymax(before_equity, 0.0) * symcap;
            if new > limit + pymax(0.0, old - prior_limit) + 1e-8 { return 11; }
        }
    }
    let reason = group_fill_reason(cx, gf, val, &marks, equity, before_equity, check_minimum,
                                   fill_cash(cx, cash, net, ex, comm) + shift);
    if reason > 0 { return reason; }
    // the account's min-net floor while the batch opens anything ([PY] driver.py target_net_floor_breached)
    if gf.opening.iter().any(|&o| o) && net_floor_breached(al - ash, equity, bl - bs, before_equity,
            policy.caps[CAP_MIN_NET].unwrap_or(f64::NAN), policy.weight_mode, check_minimum) {
        return XR_MIN_NET;
    }
    if !fill_fits(cx, policy, cash, held, net, val, ex, comm, shift) { return 6; }
    0
}

/// A slot's lots after a signed fill of `q` at `xpx` (FIFO closes first; the rest opens one lot at margin unit `mu`):
/// its side, shares, average execution price and collateral.
fn lots_after(lots: &VecDeque<Lot>, q: f64, xpx: f64, mu: f64) -> (f64, f64, f64, f64) {
    let fs = sign(q);
    let held = lots.front().map_or(0.0, |l| l.side);
    let mut close = if held != 0.0 && held != fs { q.abs() } else { 0.0 };
    let (mut s0, mut s2, mut margin) = (0.0, 0.0, 0.0);
    for l in lots {
        let left = if close >= l.q - 1e-12 { 0.0 } else { l.q - close };
        close = pymax(0.0, close - l.q);
        s0 += left;
        s2 += left * l.xpx;
        margin += left * l.mu;
    }
    let open = if held == 0.0 || held == fs { q.abs() } else { close };
    if open > 0.0 {
        s0 += open;
        s2 += open * xpx;
        margin += open * mu;
    }
    (if open > 0.0 { fs } else { held }, s0, if s0 > 0.0 { s2 / s0 } else { 0.0 }, margin)
}

fn sign(x: f64) -> f64 { if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 } }

/// An exposure-increasing leg of a cell (held `cur`, working `work`) to `cur + work + app`: the slots and new positions
/// it takes, or None when it increases nothing. A cell already holding its slot (held, or a remainder still opening)
/// takes no new slot. It is a new position when it ends on a side neither the held position nor the requested state
/// before it (held plus working, an admitted remainder's side) is on: a working close cannot hide a reversal, and an
/// admitted remainder takes no second allowance.
fn opening_slots(cur: f64, work: f64, app: f64) -> Option<(f64, f64)> {
    let base = cur + work;
    let after = base + app;
    if app == 0.0 || after == 0.0 || (base * after > 0.0 && after.abs() <= base.abs()) { return None; }
    let occupied = cur != 0.0 || work != 0.0;
    let new = sign(after) != sign(cur) && sign(after) != sign(base);
    Some((if occupied { 0.0 } else { 1.0 }, if new { 1.0 } else { 0.0 }))
}

/// `_tgt_sg_reason` and `_tgt_sg_reserve` of an account batch (counts only): an exposure-increasing leg asks each of its
/// strategy's groups, in order, for its slot and its new position. Admitted, it takes them in every group; refused by
/// any group, it charges none and trades only the held position's close on a reversal (a refused add on its own side
/// keeps its admitted remainder). Returns the 1-based RT_GROUP_CAP index (0: admitted), the refusing group, the
/// approved delta and the kept close.
/// MaxSameSym (`gsym`, group x symbol) turns away only a strategy that takes a place in the symbol, never one that has it.
#[allow(clippy::too_many_arguments)]
fn admit_leg(groups: &[StatsGroupSpec], gpos: &mut [f64], gnew: &mut [f64], gsym: &mut [f64], j: usize, si: usize, cur: f64, work: f64,
             app: f64) -> (i64, usize, f64, f64) {
    let Some((dpos, dnew)) = opening_slots(cur, work, app) else { return (0, 0, app, 0.0) };
    let n = gsym.len() / groups.len().max(1);
    for (g, group) in groups.iter().enumerate() {
        if !group.members.contains(&si) { continue; }
        let reason = if group.max_positions.is_some_and(|cap| cap.is_finite() && gpos[g] + dpos > cap) { 1 }
            else if group.max_new_positions.is_some_and(|cap| cap.is_finite() && gnew[g] + dnew > cap) { 2 }
            else if dpos > 0.0 && group.max_same_symbol > 0 && gsym[g * n + j] >= group.max_same_symbol as f64 { 11 } else { 0 };
        if reason > 0 {
            if dpos == 0.0 && dnew == 0.0 { return (reason, g, 0.0, 0.0); }
            let rc = if cur * (cur + work + app) < 0.0 { -cur } else { 0.0 };
            return (reason, g, rc - work, rc);
        }
    }
    for (g, group) in groups.iter().enumerate() {
        if !group.members.contains(&si) { continue; }
        gpos[g] += dpos;
        gnew[g] += dnew;
        gsym[g * n + j] += dpos;
    }
    (0, 0, app, 0.0)
}

/// What the fill-stage group caps read: the batch, its opening strategies, each cell's adjustment, the quoted and the
/// reduction-only fills, and the book.
struct GroupFill<'a> {
    due: &'a [usize],
    opening: &'a [bool],
    cell_e: &'a HashMap<usize, usize>,
    ef: &'a [[f64; 4]],
    reduced: &'a [f64],
    pos: &'a Book,
    formula: &'a [[Option<f64>; 4]],
}

/// [PY] _sg_base (CASH-8): a percent group cap divides by the entering strategy's allocation: the account with
/// combined sizing, else the strategy's own sizing base (zero counts as 1).
fn group_base(cx: &Ctx, si: usize, equity: f64) -> f64 {
    let st = &cx.spec.strategies[si];
    if st.combined_sizing && !st.tracker { return equity; }
    let base = cx.allocation.borrow()[si];
    if base != 0.0 { base } else { 1.0 }
}

/// `target_value_cap_reason`: upper value limits (long, short, gross, net exposure, then total, long and short invested
/// dollars); an inherited breach may hold or improve, never grow. 0, or the layout XR index.
#[allow(clippy::too_many_arguments)]
fn value_cap_reason(long: f64, short: f64, before_long: f64, before_short: f64, equity: f64, before_equity: f64,
                    caps: &[f64; 7], weight: bool) -> i64 {
    let after = [long, short, long + short, long - short, long + short, long, short];
    let before = [before_long, before_short, before_long + before_short, before_long - before_short,
                  before_long + before_short, before_long, before_short];
    let reasons = [7, 8, 9, 10, 2, 3, 4];
    for k in 0..7 {
        let (mut limit, mut prior_limit) = (caps[k], caps[k]);
        if k < 4 && weight {
            limit *= pymax(equity, 0.0);
            prior_limit *= pymax(before_equity, 0.0);
        }
        if limit.is_finite() && after[k] > limit + pymax(0.0, before[k] - prior_limit) + 1e-8 { return reasons[k]; }
    }
    0
}

/// `target_net_floor_breached`: a floor bounds short adds above or requires long adds below; during the upper search
/// an inherited deficit may improve but not grow, the final candidate must meet it.
fn net_floor_breached(net: f64, equity: f64, before_net: f64, before_equity: f64, minimum: f64, weight: bool,
                      require: bool) -> bool {
    if !minimum.is_finite() { return false; }
    let limit = if weight { minimum * pymax(equity, 0.0) } else { minimum };
    let prior_limit = if weight { minimum * pymax(before_equity, 0.0) } else { minimum };
    let floor = if require { 0.0 } else { pymin(0.0, before_net - prior_limit) };
    net - limit < floor - 1e-8
}

/// The group part of `_tgt_fill_reason`: per opening strategy of the batch, each of its groups' long and short books
/// after the quoted fills against the reduction-only quote (held slots on their own side; a group of target strategies
/// has no resting entry orders), checked against the group's value caps over the strategy's base and its net floor.
#[allow(clippy::too_many_arguments)]
fn group_fill_reason(cx: &Ctx, gf: &GroupFill, val: &[f64], marks: &[f64], equity: f64, before_equity: f64,
                     check_minimum: bool, cash_after: f64) -> i64 {
    let n = val.len();
    let inf = |x: Option<f64>| x.unwrap_or(f64::INFINITY);
    for &si in gf.due {
        if !gf.opening[si] { continue; }
        let base = group_base(cx, si, equity);
        let old_base = group_base(cx, si, before_equity);
        for (g, group) in cx.spec.stats_groups.iter().enumerate().filter(|(_, group)| group.members.contains(&si)) {
            // a formula cap's value this bar, else the static cap
            let cap = |k: usize, fixed: Option<f64>| if group.formula_caps.contains_key(GROUP_CAPS[k]) { gf.formula[g][k] } else { fixed };
            let (mut gl, mut gs, mut bl, mut bs) = (0.0, 0.0, 0.0, 0.0);
            for &owner in &group.members {
                let st = &cx.spec.strategies[owner];
                for j in 0..n {
                    let k = owner * n + j;
                    let q = gf.pos[k].as_ref().map_or(0.0, |p| p.side_of(st) * p.shares);
                    let (delta, reduced) = gf.cell_e.get(&k).map_or((0.0, 0.0), |&e| (gf.ef[e][2], gf.reduced[e]));
                    let old = ((q + reduced) * marks[j]) * cx.pv_seen(j);
                    let new = ((q + delta) * marks[j]) * cx.pv_seen(j);
                    if old.is_finite() { bl += pymax(old, 0.0); bs += pymax(-old, 0.0); }
                    if new.is_finite() { gl += pymax(new, 0.0); gs += pymax(-new, 0.0); }
                }
            }
            let caps = [inf(group.max_long_exposure), inf(group.max_short_exposure), inf(cap(1, group.max_gross_exposure)),
                        inf(cap(2, group.max_net_exposure)), inf(group.max_invested), inf(group.max_long_invested),
                        inf(group.max_short_invested)];
            let reason = value_cap_reason(gl, gs, bl, bs, base, old_base, &caps, true);
            if reason > 0 { return if reason == 7 { 12 } else if reason == 8 { 13 } else { reason }; }
            if net_floor_breached(gl - gs, base, bl - bs, old_base, cap(3, group.min_net_exposure).unwrap_or(f64::NAN), true,
                                  check_minimum) {
                return XR_MIN_NET;
            }
            // 46.4 ([PY] _tgt_fill_reason): a group MaxSymbolExposure per symbol over the members' held values (an
            // inherited breach may hold or improve), then MinFreeCash on the cash after the quoted fills
            if let Some(symcap) = group.max_symbol_exposure.filter(|v| v.is_finite()) {
                let limit = pymax(base, 0.0) * symcap;
                let prior_limit = pymax(old_base, 0.0) * symcap;
                for j in 0..n {
                    let (mut old, mut new) = (0.0, 0.0);
                    for &owner in &group.members {
                        let k = owner * n + j;
                        let q = gf.pos[k].as_ref().map_or(0.0, |p| p.side_of(&cx.spec.strategies[owner]) * p.shares);
                        let (delta, reduced) = gf.cell_e.get(&k).map_or((0.0, 0.0), |&e| (gf.ef[e][2], gf.reduced[e]));
                        old += (((q + reduced) * marks[j]) * cx.pv_seen(j)).abs();
                        new += (((q + delta) * marks[j]) * cx.pv_seen(j)).abs();
                    }
                    if new > limit + pymax(0.0, old - prior_limit) + 1e-8 { return 11; }
                }
            }
            if group.min_free_cash.is_some_and(|floor| floor.is_finite() && cash_after < floor) { return 5; }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(name: &str, members: Vec<usize>, max_new: Option<f64>) -> StatsGroupSpec {
        serde_json::from_value(serde_json::json!({"name": name, "members": members, "max_same_symbol": 0,
            "max_positions": null, "max_new_positions": max_new, "max_gross_exposure": null,
            "max_symbol_exposure": null, "max_entries_available": null})).unwrap()
    }

    #[test]
    fn a_working_close_does_not_hide_a_reversal() {
        // held +9, working -9, retarget -10: a new short position
        assert_eq!(opening_slots(9.0, -9.0, -10.0), Some((0.0, 1.0)));
        // an admitted remainder (0 held, +10 working) grown to +15 takes no second slot or allowance
        assert_eq!(opening_slots(0.0, 10.0, 5.0), Some((0.0, 0.0)));
        // held +10, an admitted reversal remainder of -20, back to +20: an add on the held side, not new
        assert_eq!(opening_slots(10.0, -20.0, 30.0), Some((0.0, 0.0)));
        assert_eq!(opening_slots(0.0, 0.0, 10.0), Some((1.0, 1.0)));
        assert_eq!(opening_slots(10.0, 0.0, -20.0), Some((0.0, 1.0)));
        assert_eq!(opening_slots(10.0, -10.0, 0.0), None);
    }

    #[test]
    fn a_leg_refused_by_one_group_charges_no_group() {
        // groups {0, 1} and {1, 2}, one new position each; strategy 0 took the first group's allowance
        let groups = vec![group("g1", vec![0, 1], Some(1.0)), group("g2", vec![1, 2], Some(1.0))];
        let (mut gpos, mut gnew) = (vec![1.0, 0.0], vec![1.0, 0.0]);
        // strategy 1 reverses a held +10 to -10: refused by g1, keeps its close, charges neither group
        assert_eq!(admit_leg(&groups, &mut gpos, &mut gnew, &mut [0.0; 2], 0, 1, 10.0, 0.0, -20.0), (2, 0, -10.0, -10.0));
        assert_eq!((gpos.clone(), gnew.clone()), (vec![1.0, 0.0], vec![1.0, 0.0]));
        // strategy 2 still opens in g2
        assert_eq!(admit_leg(&groups, &mut gpos, &mut gnew, &mut [0.0; 2], 0, 2, 0.0, 0.0, 5.0), (0, 0, 5.0, 0.0));
        assert_eq!((gpos, gnew), (vec![1.0, 1.0], vec![1.0, 1.0]));
    }

    #[test]
    fn a_refused_add_keeps_its_admitted_remainder() {
        // a group already over its positions cap: an own-side add on an occupied cell is refused, its remainder kept
        let mut g = group("g", vec![0], None);
        g.max_positions = Some(1.0);
        let (mut gpos, mut gnew) = (vec![2.0], vec![0.0]);
        assert_eq!(admit_leg(&[g], &mut gpos, &mut gnew, &mut [0.0], 0, 0, 0.0, 10.0, 5.0), (1, 0, 0.0, 0.0));
    }
}
