//! Column-wise evaluation of the formula graph for one symbol (spec sections 3.4, 5).
//! Booleans are 1.0 / 0.0, missing is NaN; rules follow DSL_REFERENCE "Computed missing boolean values".

use crate::data::Symbol;
use crate::ir::{Clock, Field, Node, Op, Program};
use crate::own::OwnRows;

const MAX_POOL_BYTES: usize = 16 * 1024 * 1024;

/// Per-thread pool of `Vec<f64>` scratch buffers reused across intermediate formula nodes and symbols.
/// Keeps buffers warm in cache and avoids repeated >128KB `mmap`/`munmap` syscalls and minor page faults.
#[derive(Default)]
pub struct VecPool {
    bufs: Vec<Vec<f64>>,
    bytes: usize,
}

impl VecPool {
    pub fn take(&mut self, n: usize) -> Vec<f64> {
        if let Some(pos) = self.bufs.iter().enumerate()
            .filter(|(_, v)| v.capacity() >= n)
            .min_by_key(|(_, v)| v.capacity())
            .map(|(i, _)| i)
        {
            let mut v = self.bufs.swap_remove(pos);
            self.bytes = self.bytes.saturating_sub(v.capacity() * std::mem::size_of::<f64>());
            v.clear();
            return v;
        }
        if let Some(mut v) = self.bufs.pop() {
            self.bytes = self.bytes.saturating_sub(v.capacity() * std::mem::size_of::<f64>());
            v.clear();
            v.reserve(n);
            return v;
        }
        Vec::with_capacity(n)
    }

    pub fn put(&mut self, mut v: Vec<f64>) {
        let cap_bytes = v.capacity() * std::mem::size_of::<f64>();
        if v.capacity() >= 1024 && self.bufs.len() < 32 && self.bytes + cap_bytes <= MAX_POOL_BYTES {
            v.clear();
            self.bytes += cap_bytes;
            self.bufs.push(v);
        }
    }
}

/// Precompute static consumer counts for every node reachable from `pinned_roots` and `counted_roots` so
/// `SymbolEval` can recycle dead intermediate `Vec<f64>` buffers into its `VecPool` as soon as their last
/// consumer finishes. `pinned_roots` (and sequential / `SelfRef` subgraphs) get `u32::MAX`; each occurrence in
/// `counted_roots` adds `+1` so callers can evict strategy-scoped roots via `release_root(id)` right after use.
pub fn node_use_counts_with_extra(program: &Program, pinned_roots: &[usize], counted_roots: &[usize]) -> Vec<u32> {
    let n = program.nodes.len();
    let mut reachable = vec![false; n];
    let mut stack: Vec<usize> = pinned_roots.iter().chain(counted_roots).copied().filter(|&id| id < n).collect();
    while let Some(id) = stack.pop() {
        if reachable[id] { continue; }
        reachable[id] = true;
        for &a in &program.nodes[id].args {
            if a < n && !reachable[a] { stack.push(a); }
        }
        if let Op::SelfRef(root) = program.nodes[id].op {
            if root < n && !reachable[root] { stack.push(root); }
        }
    }
    let mut counts = vec![0u32; n];
    for id in 0..n {
        if !reachable[id] { continue; }
        for &a in &program.nodes[id].args {
            if a < n { counts[a] = counts[a].saturating_add(1); }
        }
    }
    for &id in counted_roots {
        if id < n { counts[id] = counts[id].saturating_add(1); }
    }
    // Pin direct roots.
    for &id in pinned_roots {
        if id < n { counts[id] = u32::MAX; }
    }
    // Pin every sequential (`self_refs`) subgraph so `at()` never sees an evicted dependency.
    let mut pin_stack: Vec<usize> = (0..n)
        .filter(|&id| reachable[id] && (!program.self_refs[id].is_empty() || matches!(program.nodes[id].op, Op::SelfRef(_))))
        .collect();
    let mut pinned_seq = vec![false; n];
    while let Some(id) = pin_stack.pop() {
        if pinned_seq[id] { continue; }
        pinned_seq[id] = true;
        counts[id] = u32::MAX;
        for &a in &program.nodes[id].args {
            if a < n && !pinned_seq[a] { pin_stack.push(a); }
        }
        for &r in &program.self_refs[id] {
            if r < n && !pinned_seq[r] { pin_stack.push(r); }
        }
        if let Op::SelfRef(root) = program.nodes[id].op {
            if root < n && !pinned_seq[root] { pin_stack.push(root); }
        }
    }
    counts
}

pub fn node_use_counts(program: &Program, pinned_roots: &[usize]) -> Vec<u32> {
    node_use_counts_with_extra(program, pinned_roots, &[])
}

pub struct SymbolEval<'a> {
    pub program: &'a Program,
    pub sym: &'a Symbol<'a>,
    memo: Vec<Option<Vec<f64>>>,
    pool: VecPool,
    remaining_uses: Vec<u32>,
    /// The symbol's own bars per clock, built when first read; None for a clock without a hole.
    own: Vec<(Clock, Option<std::sync::Arc<OwnRows>>)>,
    /// W18: the own-bar index of every clock with a row that is not a bar (`OwnRows::index`).
    own_all: Vec<(Clock, Option<std::sync::Arc<OwnRows>>)>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{build_symbol, Bars, DAY_MS};

    #[test]
    fn abs_and_isnan_preserve_missingness() {
        let program = Program::from_json(r#"{"version":2,"nodes":[
            {"op":"field","args":[],"attr":"C"},
            {"op":"fn:abs","args":[0]},
            {"op":"fn:isnan","args":[0]}]}"#).unwrap();
        let bars = Bars { t: vec![0, DAY_MS, 2 * DAY_MS].into(),
                          c: vec![-2., f64::NAN, 3.].into(), ..Bars::default() };
        // Other OHLCV columns are immaterial to the two scalar ops.
        let bars = Bars { o: bars.c.clone(), h: bars.c.clone(), l: bars.c.clone(), v: bars.c.clone(), ..bars };
        let symbol = build_symbol(bars, DAY_MS);
        let mut eval = SymbolEval::new(&program, &symbol);
        let abs = eval.column(1).unwrap();
        assert_eq!(abs[0], 2.);
        assert!(abs[1].is_nan());
        assert_eq!(abs[2], 3.);
        assert_eq!(eval.column(2).unwrap(), &[0., 1., 0.]);
    }

    #[test]
    fn round32_gives_the_float32_difference() {
        // C - L of two float32 values: float64 arithmetic rounded once is numpy's float32 subtraction.
        let program = Program::from_json(r#"{"version":2,"nodes":[
            {"op":"field","args":[],"attr":"C"},
            {"op":"field","args":[],"attr":"L"},
            {"op":"bin-","args":[0,1]},
            {"op":"round32","args":[2]}]}"#).unwrap();
        let (c, l) = (1.000_000_1f32, 3.0e-8f32);
        let bars = Bars { t: vec![0].into(), o: vec![c as f64].into(), h: vec![c as f64].into(), l: vec![l as f64].into(), c: vec![c as f64].into(),
                          v: vec![1.0_f64].into(), ..Bars::default() };
        let symbol = build_symbol(bars, DAY_MS);
        let mut eval = SymbolEval::new(&program, &symbol);
        let exact = eval.column(2).unwrap()[0];
        assert_ne!(exact, (c - l) as f64, "the float64 difference is not the float32 one");
        assert_eq!(eval.column(3).unwrap()[0], (c - l) as f64);
    }

    /// Every binary operator on one pair of values, as compute applied it row by row to broadcast columns.
    fn reference(op: &Op, x: f64, y: f64) -> f64 {
        match op {
            Op::Add => x + y,
            Op::Sub => x - y,
            Op::Mul => x * y,
            Op::Pow => x.powf(y),
            Op::Div => if y == 0.0 { 0.0 } else { x / y },
            Op::FloorDiv => floor_divide(x, y),
            Op::Mod => modulo(x, y),
            Op::Remainder => x % y,
            Op::And => if x.is_nan() { f64::NAN } else if x == 0.0 { 0.0 } else { truth(y) },
            Op::Or => if x.is_nan() { f64::NAN } else if x != 0.0 { 1.0 } else { truth(y) },
            cmp => compare(cmp, x, y),
        }
    }

    #[test]
    fn binary_operators_match_the_broadcast_reference_bitwise() {
        let values = [0.0, -0.0, 1.0, -1.0, 0.5, -2.5, 3.0, 1e-310, 1e308, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        // every pair of values once, as two columns of one symbol, plus one row so a vector loop has a remainder
        let (a, b): (Vec<f64>, Vec<f64>) = values.iter().flat_map(|&x| values.iter().map(move |&y| (x, y)))
            .chain([(-2.5, 3.0)]).unzip();
        let n = a.len();
        let bars = Bars { t: (0..n as i64).map(|i| i * DAY_MS).collect::<Vec<_>>().into(), o: a.clone().into(), h: a.clone().into(), l: b.clone().into(),
                          c: a.clone().into(), v: vec![1.0_f64; n].into(), ..Bars::default() };
        let symbol = build_symbol(bars, DAY_MS);
        let (c, l) = (symbol.base.c.to_vec_f64(), symbol.base.l.to_vec_f64());
        assert_eq!((c.len(), l.len()), (n, n));
        let (mut checked, mut nan_bits) = (0, 0);
        for name in ["bin+", "bin-", "bin*", "fn:pow", "bin/", "bin//", "bin%", "binMOD", "bin&", "bin|",
                     "cmp>", "cmp<", "cmp>=", "cmp<=", "cmp==", "cmp!="] {
            for &literal in &values {
                // JSON has no NaN or infinity: the literals are set on the parsed program
                let mut program = Program::from_json(&format!(r#"{{"version":2,"nodes":[
                    {{"op":"field","args":[],"attr":"C"}}, {{"op":"field","args":[],"attr":"L"}},
                    {{"op":"const","args":[],"attr":1.0}},
                    {{"op":"{name}","args":[0,1]}}, {{"op":"{name}","args":[0,2]}},
                    {{"op":"{name}","args":[2,1]}}, {{"op":"{name}","args":[2,2]}}]}}"#)).unwrap();
                program.nodes[2].op = Op::Const(literal);
                let mut eval = SymbolEval::new(&program, &symbol);
                let fixed = vec![literal; n];
                for (id, x, y) in [(3, &c, &l), (4, &c, &fixed), (5, &fixed, &l), (6, &fixed, &fixed)] {
                    let got = eval.column(id).unwrap();
                    assert_eq!(got.len(), n);
                    for i in 0..n {
                        let want = reference(&program.nodes[id].op, x[i], y[i]);
                        assert!(got[i].to_bits() == want.to_bits() || (got[i].is_nan() && want.is_nan()),
                                "{name} node {id} row {i}: {} {} gave {} not {want}", x[i], y[i], got[i]);
                        checked += 1;
                        nan_bits += (got[i].to_bits() != want.to_bits()) as usize;
                    }
                }
            }
        }
        assert_eq!(checked, 16 * values.len() * 4 * n);
        println!("values that differ only in NaN bits: {nan_bits} of {checked}");
        let column: &[f64] = &[];
        for (a, b) in [(Operand::Column(column), Operand::Column(column)), (Operand::Column(column), Operand::Literal(1.)),
                       (Operand::Literal(1.), Operand::Column(column)), (Operand::Literal(1.), Operand::Literal(2.))] {
            assert!(elementwise(a, b, 0, |x, y| x + y).is_empty());
        }
    }
}

fn truth(x: f64) -> f64 {
    if x.is_nan() { f64::NAN } else if x != 0.0 { 1.0 } else { 0.0 }
}

pub fn fold_skip(a: f64, b: f64, is_max: bool) -> f64 {
    if a.is_nan() { b } else if b.is_nan() { a } else if is_max { a.max(b) } else { a.min(b) }
}

pub fn fold_propagate(a: f64, b: f64, is_max: bool) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if is_max { a.max(b) } else { a.min(b) }
}

/// Scalar and prepared offsets truncate finite counts, and never look ahead (expr_eval.py:1145).
pub fn offset_bar(bar: Option<usize>, count: f64) -> Result<Option<usize>, String> {
    if !count.is_finite() { return Ok(None); }
    if count.trunc() < 0.0 { return Err("offset access does not support negative lookahead".into()); }
    Ok(bar.and_then(|b| b.checked_sub(count.trunc() as usize)))
}

pub fn modulo(x: f64, y: f64) -> f64 {
    if y == 0.0 { return f64::NAN; }
    let rem = x % y;
    if rem == 0.0 { 0.0f64.copysign(y) }
    else if (rem < 0.0) != (y < 0.0) { rem + y } else { rem }
}

/// Library floor division keeps missing quotients; division by zero is missing.
pub fn floor_divide(x: f64, y: f64) -> f64 {
    if y == 0.0 { f64::NAN } else { (x / y).floor() }
}

/// Gregorian calendar conversions; runtime dates are YYYYMMDD, as driver.py:3934.
pub fn calendar_date(ms: i64) -> f64 {
    let z = ms.div_euclid(crate::data::DAY_MS) + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    y += (month <= 2) as i64;
    (y * 10000 + month * 100 + day) as f64
}

pub fn calendar_days(start: f64, end: f64) -> Result<f64, String> {
    let ordinal = |date: f64| -> Result<i64, String> {
        if !date.is_finite() { return Err("Days requires available calendar date inputs".into()); }
        let date = date as i64;
        let (mut y, m, d) = (date / 10000, date / 100 % 100, date % 100);
        let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
        let lengths = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        if y < 1 || y > 9999 || !(1..=12).contains(&m) || d < 1 || d > lengths[(m - 1) as usize] {
            return Err("Days requires valid Gregorian calendar dates".into());
        }
        y -= (m <= 2) as i64;
        let era = y.div_euclid(400);
        let yoe = y - era * 400;
        let mp = m + if m > 2 { -3 } else { 9 };
        Ok(era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + (153 * mp + 2) / 5 + d - 1)
    };
    Ok((ordinal(end)? - ordinal(start)?) as f64)
}

pub fn compare(op: &Op, a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a.is_infinite() || b.is_infinite() {
        // native controls: an infinite side compares equal
        return matches!(op, Op::Eq | Op::Ge | Op::Le) as i32 as f64;
    }
    let r = match op {
        Op::Gt => a > b,
        Op::Lt => a < b,
        Op::Ge => a >= b,
        Op::Le => a <= b,
        Op::Eq => a == b,
        Op::Ne => a != b,
        _ => unreachable!(),
    };
    r as i32 as f64
}

#[derive(Clone, Copy)]
enum Operand<'a> { Column(&'a [f64]), Literal(f64) }

impl<'a> Operand<'a> {
    #[inline(always)]
    fn at(self, i: usize) -> f64 {
        match self { Operand::Column(s) => s[i], Operand::Literal(v) => v }
    }
}

/// `f` on each row written into `out`; a literal has `n` rows, as its broadcast did.
fn elementwise_into(out: &mut Vec<f64>, a: Operand, b: Operand, n: usize, f: impl Fn(f64, f64) -> f64) {
    out.clear();
    out.reserve(n);
    match (a, b) {
        (Operand::Column(a), Operand::Column(b)) => out.extend(a.iter().zip(b).map(|(&x, &y)| f(x, y))),
        (Operand::Column(a), Operand::Literal(y)) => out.extend(a.iter().take(n).map(|&x| f(x, y))),
        (Operand::Literal(x), Operand::Column(b)) => out.extend(b.iter().take(n).map(|&y| f(x, y))),
        (Operand::Literal(x), Operand::Literal(y)) => out.resize(n, f(x, y)),
    }
}

#[cfg(test)]
fn elementwise(a: Operand, b: Operand, n: usize, f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    elementwise_into(&mut out, a, b, n, f);
    out
}

/// Elementwise `IIF(c, a, b)` into `out`, reading literal operands directly without broadcasting them.
fn select3_into(out: &mut Vec<f64>, c: Operand, a: Operand, b: Operand, n: usize) {
    out.clear();
    out.reserve(n);
    match (c, a, b) {
        (Operand::Column(c), Operand::Column(a), Operand::Column(b)) =>
            out.extend((0..n).map(|i| { let ci = c[i]; if ci.is_nan() { f64::NAN } else if ci != 0.0 { a[i] } else { b[i] } })),
        (Operand::Column(c), Operand::Literal(a), Operand::Column(b)) =>
            out.extend((0..n).map(|i| { let ci = c[i]; if ci.is_nan() { f64::NAN } else if ci != 0.0 { a } else { b[i] } })),
        (Operand::Column(c), Operand::Column(a), Operand::Literal(b)) =>
            out.extend((0..n).map(|i| { let ci = c[i]; if ci.is_nan() { f64::NAN } else if ci != 0.0 { a[i] } else { b } })),
        (Operand::Column(c), Operand::Literal(a), Operand::Literal(b)) =>
            out.extend(c.iter().take(n).map(|&ci| if ci.is_nan() { f64::NAN } else if ci != 0.0 { a } else { b })),
        (Operand::Literal(c), a, b) => {
            if c.is_nan() { out.resize(n, f64::NAN); }
            else if c != 0.0 { match a { Operand::Column(s) => out.extend_from_slice(&s[..n]), Operand::Literal(v) => out.resize(n, v) } }
            else { match b { Operand::Column(s) => out.extend_from_slice(&s[..n]), Operand::Literal(v) => out.resize(n, v) } }
        }
    }
}

fn unary_into(out: &mut Vec<f64>, a: Operand, n: usize, f: impl Fn(f64) -> f64) {
    out.clear();
    out.reserve(n);
    match a {
        Operand::Column(s) => out.extend(s.iter().take(n).map(|&x| f(x))),
        Operand::Literal(v) => out.resize(n, f(v)),
    }
}

impl<'a> SymbolEval<'a> {
    pub fn new(program: &'a Program, sym: &'a Symbol<'a>) -> Self {
        SymbolEval {
            program,
            sym,
            memo: vec![None; program.nodes.len()],
            pool: VecPool::default(),
            remaining_uses: Vec::new(),
            own: Vec::new(),
            own_all: Vec::new(),
        }
    }

    pub fn with_pool(program: &'a Program, sym: &'a Symbol<'a>, pool: VecPool, use_counts: &[u32]) -> Self {
        SymbolEval {
            program,
            sym,
            memo: vec![None; program.nodes.len()],
            pool,
            remaining_uses: use_counts.to_vec(),
            own: Vec::new(),
            own_all: Vec::new(),
        }
    }

    /// Return all cached intermediate buffers to the pool so the next symbol on this thread reuses them.
    pub fn into_pool(mut self) -> VecPool {
        for slot in &mut self.memo {
            if let Some(buf) = slot.take() {
                self.pool.put(buf);
            }
        }
        self.pool
    }

    /// Decrement one counted external root reference (from `node_use_counts_with_extra`) and recycle its
    /// buffer into `VecPool` immediately if no more consumers remain.
    pub fn release_root(&mut self, id: usize) {
        if self.remaining_uses.is_empty() || id >= self.remaining_uses.len() { return; }
        let rem = self.remaining_uses[id];
        if rem != u32::MAX && rem > 0 {
            let next = rem - 1;
            self.remaining_uses[id] = next;
            if next == 0 {
                if let Some(buf) = self.memo[id].take() {
                    self.pool.put(buf);
                }
            }
        }
    }

    fn release_args(&mut self, id: usize) {
        if self.remaining_uses.is_empty() { return; }
        for &a in &self.program.nodes[id].args {
            let rem = self.remaining_uses[a];
            if rem != u32::MAX && rem > 0 {
                let next = rem - 1;
                self.remaining_uses[a] = next;
                if next == 0 {
                    if let Some(buf) = self.memo[a].take() {
                        self.pool.put(buf);
                    }
                }
            }
        }
    }

    /// The symbol's own-bar index on a clock, when it has a hole between its first and last bar there.
    fn own_rows(&mut self, clock: Clock) -> Option<std::sync::Arc<OwnRows>> {
        if let Some((_, own)) = self.own.iter().find(|(c, _)| *c == clock) { return own.clone(); }
        let own = OwnRows::of_buf(&self.sym.bars(clock).c).map(std::sync::Arc::new);
        self.own.push((clock, own.clone()));
        own
    }

    /// The own-bar index a function reads: W18 script memory (`own_bars`) counts own bars on every path.
    fn own_for(&mut self, clock: Clock, name: &str, options: crate::funcs::FunctionOptions) -> Option<std::sync::Arc<OwnRows>> {
        if !crate::own::reads_own_bars(name, options) { return None; }
        if !options.own_bars { return self.own_rows(clock); }
        if let Some((_, own)) = self.own_all.iter().find(|(c, _)| *c == clock) { return own.clone(); }
        let own = OwnRows::index_buf(&self.sym.bars(clock).c).map(std::sync::Arc::new);
        self.own_all.push((clock, own.clone()));
        own
    }

    fn len(&self, clock: Clock) -> usize {
        self.sym.bars(clock).len()
    }

    #[inline]
    fn field_buf(&self, clock: Clock, f: &Field) -> &'a crate::data::FloatBuf<'a> {
        let bars = self.sym.bars(clock);
        match f {
            Field::Open => &bars.o,
            Field::High => &bars.h,
            Field::Low => &bars.l,
            Field::Close => &bars.c,
            Field::Volume => &bars.v,
        }
    }

    /// The node's column on its own clock (borrowed directly from symbol data or memo).
    pub fn column(&mut self, id: usize) -> Result<&[f64], String> {
        if let Some(col) = self.sym.columns.get(&id) {
            if let Some(s) = col.as_f64_slice() { return Ok(s); }
            if self.memo[id].is_none() {
                let mut buf = self.pool.take(col.len());
                col.write_f64_into(&mut buf);
                self.memo[id] = Some(buf);
            }
            return Ok(self.memo[id].as_deref().unwrap());
        }
        let node = &self.program.nodes[id];
        if let Op::Field(f) = &node.op {
            let fb = self.field_buf(node.clock, f);
            if let Some(s) = fb.as_f64_slice() { return Ok(s); }
            if self.memo[id].is_none() {
                let mut buf = self.pool.take(fb.len());
                fb.write_f64_into(&mut buf);
                self.memo[id] = Some(buf);
            }
            return Ok(self.memo[id].as_deref().unwrap());
        }
        if self.memo[id].is_none() {
            if let Op::SelfRef(root) = self.program.nodes[id].op { self.column(root)?; }
        }
        if self.memo[id].is_none() {
            let prof = crate::prof::nodes_on();
            let t0 = if prof { crate::prof::thread_cpu() } else { 0.0 };
            if prof { crate::prof::enter(); }
            let program = self.program;
            let refs = &program.self_refs[id];
            let reuse = self.sym.reuse.filter(|_| self.program.reusable[id]);
            let cached = reuse.and_then(|data| crate::cache::get(data, self.program.keys[id], self.sym.index));
            let col = match cached {
                Some(cached) if !crate::cache::check() => cached.to_vec(),
                _ => {
                    let col = if refs.is_empty() {
                        let col = self.compute(id)?;
                        self.release_args(id);
                        col
                    } else {
                        self.sequential(id, refs)?
                    };
                    if let Some(data) = reuse {
                        match &cached {
                            Some(cached) => crate::cache::verify(self.program.keys[id], self.sym.index, cached, &col)?,
                            None => crate::cache::put(data, self.program.keys[id], self.sym.index, &col),
                        }
                    }
                    col
                }
            };
            // Every column has its clock's length: a mismatch is a core bug, refused here before an index runs past it
            let expected = self.len(self.program.nodes[id].clock);
            if col.len() != expected {
                return Err(format!("internal: node {id} ({:?}) has {} rows on {:?}, expected {expected}",
                                   self.program.nodes[id].op, col.len(), self.program.nodes[id].clock));
            }
            if prof {
                let node = &self.program.nodes[id];
                let name = match &node.op { Op::Func(n, _) => format!("fn:{n}"), op => format!("{op:?}").split(['(', ' ', '{']).next().unwrap().to_string() };
                crate::prof::leave(format!("{}{} {:?}", if refs.is_empty() { "" } else { "seq:" }, name, node.clock), crate::prof::thread_cpu() - t0);
            }
            self.memo[id] = Some(col);
        }
        Ok(self.memo[id].as_deref().unwrap())
    }

    /// Borrow an f64 column that lives on `self.sym` (bars or precomputed panel columns), if it does.
    pub fn symbol_slice(&self, id: usize) -> Option<&'a [f64]> {
        if let Some(col) = self.sym.columns.get(&id) { return col.as_f64_slice(); }
        let node = &self.program.nodes[id];
        if let Op::Field(f) = &node.op {
            return self.field_buf(node.clock, f).as_f64_slice();
        }
        None
    }

    /// Borrow an f32 column that lives on `self.sym` (f32 bars or flat32 extra columns), if it does.
    pub fn symbol_slice_f32(&self, id: usize) -> Option<&'a [f32]> {
        if let Some(col) = self.sym.columns.get(&id) { return col.as_f32_slice(); }
        let node = &self.program.nodes[id];
        if let Op::Field(f) = &node.op {
            return self.field_buf(node.clock, f).as_f32_slice();
        }
        None
    }

    /// Borrow a column already primed by `column(id)` (or living on `self.sym`).
    #[inline]
    pub fn primed(&self, id: usize) -> &[f64] {
        if let Some(s) = self.symbol_slice(id) { return s; }
        self.memo[id].as_deref().expect("primed column")
    }

    /// The value of a node that lowering shares across clocks (a number or a string literal: it has no clock of
    /// its own, so it is broadcast to the length of the clock that reads it).
    fn literal(&self, a: usize) -> Option<f64> {
        match &self.program.nodes[a].op {
            Op::Const(v) => Some(*v),
            Op::String(value) => Some(self.string_code(value)),
            _ => None,
        }
    }

    /// Argument k of node `id` as an owned column on the node's clock (literals are shared across clocks: broadcast).
    pub(crate) fn arg(&mut self, id: usize, k: usize) -> Result<Vec<f64>, String> {
        let a = self.program.nodes[id].args[k];
        if let Some(v) = self.literal(a) {
            return Ok(vec![v; self.len(self.program.nodes[id].clock)]);
        }
        Ok(self.column(a)?.to_vec())
    }


    /// Compute argument k of node `id` (literals need nothing), so `operand`/`view` can borrow it.
    fn prime(&mut self, id: usize, k: usize) -> Result<(), String> {
        let a = self.program.nodes[id].args[k];
        if self.literal(a).is_none() { self.column(a)?; }
        Ok(())
    }

    /// Argument k of node `id` after `prime`, a literal as its one value (not broadcast).
    fn operand(&self, id: usize, k: usize) -> Operand<'_> {
        let a = self.program.nodes[id].args[k];
        match self.literal(a) {
            Some(v) => Operand::Literal(v),
            None => {
                if let Some(s) = self.symbol_slice(a) { return Operand::Column(s); }
                Operand::Column(self.memo[a].as_deref().expect("primed column"))
            }
        }
    }

    /// Argument k of node `id` after `prime`: borrowed, or a broadcast literal (the same values `arg` returns).
    fn view(&self, id: usize, k: usize) -> std::borrow::Cow<'_, [f64]> {
        match self.operand(id, k) {
            Operand::Literal(v) => std::borrow::Cow::Owned(vec![v; self.len(self.program.nodes[id].clock)]),
            Operand::Column(a) => std::borrow::Cow::Borrowed(a),
        }
    }

    fn compute(&mut self, id: usize) -> Result<Vec<f64>, String> {
        let node: &Node = &self.program.nodes[id];
        let n = self.len(node.clock);
        let bars = self.sym.bars(node.clock);
        Ok(match &node.op {
            Op::Const(v) => vec![*v; n],
            Op::SymbolValue(values) => vec![*values.get(self.sym.index).ok_or("symbol value absent")?; n],
            Op::String(value) => vec![self.string_code(value); n],
            Op::SymbolLiteral(value) => {
                let code = self.sym.symbol_names.binary_search(&value.to_uppercase())
                    .map_err(|_| format!("RealTest unrecognized symbol literal {value:?}"))?;
                vec![(code + 1) as f64; n]
            },
            Op::Symbol => vec![self.sym.index as f64; n],
            Op::NativeSymbol => vec![self.string_code(&self.sym.name); n],
            Op::Cross(_, _) | Op::Extern(_) => return Err(format!("panel node {id} was not prepared")),
            // a symbol listed on the grid's first row (or the grid view itself) holds every row already
            Op::Dense => self.arg(id, 0)?,
            Op::DataValue => return Err(format!("DataValueFile node {id} was not supplied")),
            Op::SelfRef(_) => return Err(format!("selfref node {id} read outside its sequential root")),
            Op::Unsupported(name) => return Err(format!("op {name:?} is not supported yet")),
            Op::Field(f) => match f {
                Field::Open => bars.o.to_vec_f64(),
                Field::High => bars.h.to_vec_f64(),
                Field::Low => bars.l.to_vec_f64(),
                Field::Close => bars.c.to_vec_f64(),
                Field::Volume => bars.v.to_vec_f64(),
            },
            Op::SessionOhl(field) => {
                let sessions = self.arg(id, 0)?;
                let source = match field { Field::Open => &bars.o, Field::High => &bars.h, Field::Low => &bars.l,
                    _ => return Err("invalid session OHL field".into()) };
                let mut out = Vec::with_capacity(n);
                let mut current = f64::NAN;
                for i in 0..n {
                    if i == 0 || sessions[i] != sessions[i-1] { current = f64::NAN; }
                    let v = source.at(i);
                    current = match field {
                        Field::Open => if current.is_finite() { current } else { v },
                        Field::High => fold_skip(current, v, true),
                        Field::Low => fold_skip(current, v, false), _ => unreachable!(),
                    };
                    out.push(current);
                }
                out
            },
            Op::PriorObserved => {
                let x = self.arg(id, 0)?;
                // spec.py wraps only PriceRound in it: [PY] compiler.py _compile_round_step raises on a negative step
                // on any row, before its Wave Q3 shift
                if x.iter().take(n).any(|v| v.is_finite() && *v < 0.0) {
                    return Err("price_round must be non-negative".into());
                }
                let mut last: Option<usize> = None;
                (0..n).map(|i| {
                    let value = last.map_or(f64::NAN, |k| x[k]);
                    if [bars.o(i), bars.h(i), bars.l(i), bars.c(i)].iter().all(|v| v.is_finite() && *v > 0.0) {
                        last = Some(i);
                    }
                    value
                }).collect()
            },
            Op::BarNum => {
                let mut count = 0.;
                bars.c.iter().map(|v| if v.is_finite() { count += 1.; count } else { 0. }).collect()
            },
            Op::Add | Op::Sub | Op::Mul | Op::Pow | Op::Div | Op::FloorDiv | Op::Mod | Op::Remainder | Op::And | Op::Or | Op::Gt | Op::Lt | Op::Ge | Op::Le
            | Op::Eq | Op::Ne => {
                self.prime(id, 0)?;
                self.prime(id, 1)?;
                let mut out = self.pool.take(n);
                let (a, b) = (self.operand(id, 0), self.operand(id, 1));
                match &node.op {
                    Op::Add => elementwise_into(&mut out, a, b, n, |x, y| x + y),
                    Op::Sub => elementwise_into(&mut out, a, b, n, |x, y| x - y),
                    Op::Mul => elementwise_into(&mut out, a, b, n, |x, y| x * y),
                    Op::Pow => elementwise_into(&mut out, a, b, n, f64::powf),
                    Op::Div => elementwise_into(&mut out, a, b, n, |x, y| if y == 0.0 { 0.0 } else { x / y }),
                    Op::FloorDiv => elementwise_into(&mut out, a, b, n, floor_divide),
                    Op::Mod => elementwise_into(&mut out, a, b, n, modulo),
                    Op::Remainder => elementwise_into(&mut out, a, b, n, |x, y| x % y),
                    Op::And => elementwise_into(&mut out, a, b, n,
                        |x, y| if x.is_nan() { f64::NAN } else if x == 0.0 { 0.0 } else { truth(y) }),
                    Op::Or => elementwise_into(&mut out, a, b, n,
                        |x, y| if x.is_nan() { f64::NAN } else if x != 0.0 { 1.0 } else { truth(y) }),
                    cmp => elementwise_into(&mut out, a, b, n, |x, y| compare(cmp, x, y)),
                }
                out
            }
            Op::Max | Op::Min => {
                // every operand, skipping missing ones (DSL_REFERENCE: min()/max() skip a missing operand)
                let is_max = matches!(node.op, Op::Max);
                let arity = node.args.len();
                for k in 0..arity { self.prime(id, k)?; }
                let mut acc = self.pool.take(n);
                acc.resize(n, f64::NAN);
                for k in 0..arity {
                    match self.operand(id, k) {
                        Operand::Column(col) => { for i in 0..n { acc[i] = fold_skip(acc[i], col[i], is_max); } }
                        Operand::Literal(v) => { for i in 0..n { acc[i] = fold_skip(acc[i], v, is_max); } }
                    }
                }
                acc
            }
            Op::RtMax | Op::RtMin => {
                let is_max = matches!(node.op, Op::RtMax);
                let arity = node.args.len();
                for k in 0..arity { self.prime(id, k)?; }
                let mut acc = self.pool.take(n);
                match self.operand(id, 0) {
                    Operand::Column(col) => acc.extend_from_slice(col),
                    Operand::Literal(v) => acc.resize(n, v),
                }
                for k in 1..arity {
                    match self.operand(id, k) {
                        Operand::Column(col) => { for i in 0..n { acc[i] = fold_propagate(acc[i], col[i], is_max); } }
                        Operand::Literal(v) => { for i in 0..n { acc[i] = fold_propagate(acc[i], v, is_max); } }
                    }
                }
                acc
            }
            Op::Not => { self.prime(id, 0)?; let mut out = self.pool.take(n); unary_into(&mut out, self.operand(id, 0), n, |x| if x.is_nan() { f64::NAN } else { (x == 0.0) as i32 as f64 }); out }
            Op::Neg => { self.prime(id, 0)?; let mut out = self.pool.take(n); unary_into(&mut out, self.operand(id, 0), n, |x| -x); out }
            Op::Abs => { self.prime(id, 0)?; let mut out = self.pool.take(n); unary_into(&mut out, self.operand(id, 0), n, f64::abs); out }
            Op::Round32 => { self.prime(id, 0)?; let mut out = self.pool.take(n); unary_into(&mut out, self.operand(id, 0), n, |x| x as f32 as f64); out }
            Op::IsNan => { self.prime(id, 0)?; let mut out = self.pool.take(n); unary_into(&mut out, self.operand(id, 0), n, |x| x.is_nan() as i32 as f64); out }
            Op::Math(f) => { let f = *f; self.prime(id, 0)?; let mut out = self.pool.take(n); unary_into(&mut out, self.operand(id, 0), n, |x| f.apply(x)); out }
            Op::Clamp => {
                for k in 0..3 { self.prime(id, k)?; }
                let mut out = self.pool.take(n);
                let (x, lo, hi) = (self.operand(id, 0), self.operand(id, 1), self.operand(id, 2));
                out.extend((0..n).map(|i| crate::ir::clamp(x.at(i), lo.at(i), hi.at(i))));
                out
            }
            Op::InSet | Op::Rescale => {
                let arity = node.args.len();
                for k in 0..arity { self.prime(id, k)?; }
                let mut out = self.pool.take(n);
                let ops: Vec<Operand> = (0..arity).map(|k| self.operand(id, k)).collect();
                if matches!(node.op, Op::Rescale) && (0..n).any(|i| ops[2].at(i) == ops[1].at(i)) {
                    return Err("Rescale requires distinct source bounds".into());
                }
                let mut row = vec![0.0; arity];
                out.extend((0..n).map(|i| {
                    for (k, op) in ops.iter().enumerate() { row[k] = op.at(i); }
                    if matches!(node.op, Op::InSet) { crate::ir::inset(&row) } else { crate::ir::rescale(&row) }
                }));
                out
            }
            Op::NoNan => {
                self.prime(id, 0)?;
                let has_r = node.args.len() > 1;
                if has_r { self.prime(id, 1)?; }
                let mut out = self.pool.take(n);
                let x = self.operand(id, 0);
                let r = if has_r { self.operand(id, 1) } else { Operand::Literal(0.0) };
                elementwise_into(&mut out, x, r, n, |x, r| if x.is_nan() { r } else { x });
                out
            }
            Op::CalendarDays => {
                self.prime(id, 0)?;
                self.prime(id, 1)?;
                let (a, b) = (self.operand(id, 0), self.operand(id, 1));
                (0..n).map(|i| calendar_days(a.at(i), b.at(i))).collect::<Result<_, _>>()?
            }
            Op::If => {
                for k in 0..3 { self.prime(id, k)?; }
                let mut out = self.pool.take(n);
                select3_into(&mut out, self.operand(id, 0), self.operand(id, 1), self.operand(id, 2), n);
                out
            }
            Op::Offset(k) => {
                let k = *k;
                self.prime(id, 0)?;
                let own = if k > 0 { self.own_rows(node.clock) } else { None };
                let mut out = self.pool.take(n);
                let a = self.view(id, 0);
                match own {
                    Some(own) => out.extend((0..n).map(|i| own.lag(i, k).map_or(f64::NAN, |j| a[j]))),
                    None => {
                        let pad = k.min(n);
                        out.resize(pad, f64::NAN);
                        if pad < n { out.extend_from_slice(&a[..n - pad]); }
                    }
                }
                out
            }
            Op::DynamicOffset => {
                self.prime(id, 0)?;
                self.prime(id, 1)?;
                let own = self.own_rows(node.clock);
                let (source, counts) = (self.operand(id, 0), self.operand(id, 1));
                (0..n).map(|i| Ok(match &own {
                    Some(own) => own.offset_bar(Some(i), counts.at(i))?,
                    None => offset_bar(Some(i), counts.at(i))?,
                }.map_or(f64::NAN, |j| source.at(j)))).collect::<Result<Vec<_>, String>>()?
            }
            Op::ClockRead(from, column) => {
                let (from, column) = (*from, *column);
                let to = node.clock;
                // A literal has no column of its own: it takes the length of the clock it is read from.
                let literal_arg = self.literal(node.args[0]);
                if literal_arg.is_none() { self.prime(id, 0)?; }
                let mut out = self.pool.take(n);
                let lit_buf;
                let a: &[f64] = match literal_arg {
                    Some(v) => { lit_buf = vec![v; self.len(from)]; &lit_buf }
                    None => match self.operand(id, 0) {
                        Operand::Column(s) => s,
                        Operand::Literal(_) => unreachable!(),
                    },
                };
                if to == Clock::Base {
                    if let Some(read) = self.sym.clock_read_on_base(from, a) {
                        self.pool.put(out);
                        return Ok(read);
                    }
                }
                // `column`: a data column (lowering's mark), read where the symbol has a real bar (all of OHLCV)
                let base = &self.sym.base;
                let real = |i: usize| base.complete_ohlcv(i);
                match (from, to) {
                    (f, t) if f == t => { out.extend_from_slice(a); out }
                    // [PY] broadcast_completed_period_values: a row reads its published period's value only where
                    // the symbol has that period's bar (period_end_validity); a symbol with a hole took the branch
                    // above (weekly_grid and a native clock's `available` mask the same way)
                    (Clock::Daily, Clock::Base) => {
                        out.extend(self.sym.base_to_daily.iter()
                            .map(|&d| if d >= 0 && self.sym.daily.c(d as usize).is_finite() { a[d as usize] } else { f64::NAN }));
                        out
                    }
                    (Clock::Weekly, Clock::Base) => {
                        out.extend(self.sym.base_to_weekly.iter()
                            .map(|&w| if w >= 0 { a[w as usize] } else { f64::NAN }));
                        out
                    }
                    (Clock::Named(k), Clock::Base) => {
                        out.extend(self.sym.named[k].available.iter()
                            .map(|&p| if p >= 0 { a[p as usize] } else { f64::NAN }));
                        out
                    }
                    // [PY] expression_preparation (strategy-clock data columns): a data column's period value is
                    // the one at the symbol's last real bar of the period, the bar its period close comes from
                    // (data::build_symbol, strategy_clock aggregate); a period without the symbol's bar has none
                    (Clock::Base, Clock::Daily) if column => {
                        let daily = &self.sym.daily;
                        out.resize(daily.len(), f64::NAN);
                        // the daily bar each real bar was aggregated into, so the value and the close share a bar
                        for (i, &d) in self.sym.base_day.iter().enumerate() {
                            if d >= 0 { out[d as usize] = a[i]; }
                        }
                        for (i, value) in out.iter_mut().enumerate() {
                            if !daily.c(i).is_finite() { *value = f64::NAN; }
                        }
                        out
                    },
                    (Clock::Base, Clock::Named(k)) => {
                        let native = &self.sym.named[k];
                        out.resize(native.bars.len(), f64::NAN);
                        for (i, &value) in a.iter().enumerate() {
                            let p = native.plan.owner[native.first_row+i];
                            if p >= 0 && (!column || real(i)) { out[p as usize] = value; }
                        }
                        if column {
                            for (i, value) in out.iter_mut().enumerate() {
                                if !native.bars.c(i).is_finite() { *value = f64::NAN; }
                            }
                        }
                        out
                    },
                    _ => return Err(format!("reading {from:?} from {to:?} is not supported yet")),
                }
            }
            Op::Position(_) | Op::ExternAt(_) | Op::PortfolioNetExp | Op::PortfolioLongExp | Op::PortfolioShortExp
            | Op::PortfolioGrossExp | Op::PortfolioPendingCount | Op::PortfolioEquity | Op::PortfolioCash
            | Op::PortfolioSymbolSideCount(_) | Op::PortfolioPosCount
            | Op::PortfolioOwnOrderFraction | Op::PortfolioStat(_) | Op::NetPctStdDev(_) | Op::Aggregate { .. } | Op::This | Op::AtEntry
            | Op::TradeField { .. } | Op::TradeStat { .. } =>
                return Err("a position or portfolio value is read only at events".into()),
            Op::Func(name, options) => {
                let name = name.clone();
                let options = *options;
                let clock = node.clock;
                let arity = node.args.len();
                for k in 0..arity { self.prime(id, k)?; }
                let own = self.own_for(clock, &name, options);
                let consts: Vec<Option<f64>> = self.program.nodes[id].args
                    .iter()
                    .map(|&a| match self.program.nodes[a].op { Op::Const(v) => Some(v), _ => None })
                    .collect();
                // columns are borrowed, literals broadcast (as `arg` gives them)
                let views: Vec<std::borrow::Cow<'_, [f64]>> = (0..arity).map(|k| self.view(id, k)).collect();
                let slices: Vec<&[f64]> = views.iter().map(|v| v.as_ref()).collect();
                let first_row = match clock {
                    Clock::Base => self.sym.first_row,
                    Clock::Daily => self.sym.first_day,
                    Clock::Weekly => self.sym.first_week,
                    Clock::Named(_) => 0,
                };
                match own {
                    Some(own) => crate::own::call(&name, &slices, &consts, n, options, first_row, &own)?,
                    None => crate::funcs::call(&name, &slices, &consts, n, options, first_row)?,
                }
            }
        })
    }

    fn string_code(&self, value: &str) -> f64 {
        if let Ok(i) = self.sym.symbol_names.binary_search(&value.to_uppercase()) { return (i + 1) as f64; }
        self.program.nodes.iter().position(|node| matches!(&node.op, Op::String(s) if s == value))
            .map_or(0., |i| (self.sym.symbol_names.len() + i + 1) as f64)
    }

    fn sequential(&mut self, root: usize, refs: &[usize]) -> Result<Vec<f64>, String> {
        let n = self.len(self.program.nodes[root].clock);
        let mut dependent = vec![false; self.program.nodes.len()];
        for (id, node) in self.program.nodes.iter().enumerate() {
            dependent[id] = refs.contains(&id) || node.args.iter().any(|&a| dependent[a]);
        }
        for &id in refs { self.memo[id] = Some(vec![f64::NAN; n]); }
        let mut result = vec![f64::NAN; n];
        let own = self.own_rows(self.program.nodes[root].clock);
        for i in 0..n {
            if own.as_ref().is_some_and(|own| own.place[i] < 0) { continue; }  // a row without a bar has no value
            result[i] = self.at(root, i, &dependent)?;
            for &id in refs { self.memo[id].as_mut().unwrap()[i] = result[i]; }
        }
        // Intermediate sequential expressions must be recomputed against the completed root.
        Ok(result)
    }

    fn at(&mut self, id: usize, i: usize, dependent: &[bool]) -> Result<f64, String> {
        if let Some(v) = self.literal(id) { return Ok(v); }  // no column of its own on the root's clock
        if !dependent[id] || matches!(self.program.nodes[id].op, Op::SelfRef(_)) {
            return Ok(self.column(id)?[i]);
        }
        let node = self.program.nodes[id].clone();
        if let Op::Offset(k) = node.op {
            if k > 0 {
                if let Some(own) = self.own_rows(node.clock) {
                    return match own.lag(i, k) { Some(j) => self.at(node.args[0], j, dependent), None => Ok(f64::NAN) };
                }
            }
            return if i < k { Ok(f64::NAN) } else { self.at(node.args[0], i - k, dependent) };
        }
        let mut a = Vec::new();
        for &arg in &node.args { a.push(self.at(arg, i, dependent)?); }
        Ok(match &node.op {
            Op::Add => a[0] + a[1], Op::Sub => a[0] - a[1], Op::Mul => a[0] * a[1], Op::Pow => a[0].powf(a[1]),
            Op::Div => if a[1] == 0. { 0. } else { a[0] / a[1] },
            Op::FloorDiv => floor_divide(a[0], a[1]),
            Op::Mod => modulo(a[0], a[1]),
            Op::Remainder => a[0] % a[1],
            Op::And => if a[0].is_nan() { f64::NAN } else if a[0] == 0. { 0. } else { truth(a[1]) },
            Op::Or => if a[0].is_nan() { f64::NAN } else if a[0] != 0. { 1. } else { truth(a[1]) },
            Op::Not => if a[0].is_nan() { f64::NAN } else { (a[0] == 0.) as i32 as f64 },
            Op::Neg => -a[0], Op::Abs => a[0].abs(), Op::Round32 => a[0] as f32 as f64, Op::IsNan => a[0].is_nan() as i32 as f64,
            Op::Math(f) => f.apply(a[0]), Op::Clamp => crate::ir::clamp(a[0], a[1], a[2]),
            Op::InSet => crate::ir::inset(&a),
            Op::Rescale => if a[2] == a[1] { return Err("Rescale requires distinct source bounds".into()) } else { crate::ir::rescale(&a) },
            Op::NoNan => if a[0].is_nan() { a.get(1).copied().unwrap_or(0.0) } else { a[0] },
            Op::Gt | Op::Lt | Op::Ge | Op::Le | Op::Eq | Op::Ne => compare(&node.op, a[0], a[1]),
            Op::If => if a[0].is_nan() { f64::NAN } else if a[0] != 0. { a[1] } else { a[2] },
            Op::Min | Op::Max => a.into_iter().fold(f64::NAN, |x, y| fold_skip(x, y, matches!(node.op, Op::Max))),
            Op::RtMin | Op::RtMax => a.into_iter().reduce(|x, y| fold_propagate(x, y, matches!(node.op, Op::RtMax))).unwrap_or(f64::NAN),
            Op::Func(name, options) => {
                let mut cols = Vec::new();
                for &arg in &node.args {
                    cols.push((0..=i).map(|j| self.at(arg, j, dependent)).collect::<Result<Vec<_>, _>>()?);
                }
                let slices: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
                let consts: Vec<_> = node.args.iter().map(|&a| match self.program.nodes[a].op {
                    Op::Const(v) => Some(v), _ => None,
                }).collect();
                let first_row = if node.clock == Clock::Base { self.sym.first_row } else { 0 };
                match self.own_for(node.clock, name, *options) {
                    Some(own) => crate::own::call(name, &slices, &consts, i + 1, *options, first_row, &own)?[i],
                    None => crate::funcs::call(name, &slices, &consts, i + 1, *options, first_row)?[i],
                }
            }
            other => return Err(format!("{other:?} in sequential expression is not supported yet")),
        })
    }
}
