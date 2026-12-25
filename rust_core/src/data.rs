//! Bars in a long columnar layout (spec section 3): each symbol's bars are one contiguous slice, oldest first.
//! Base bars and flat extra columns borrow Python NumPy buffers zero-copy (`FloatBuf::Borrowed*` / `TimeBuf::Borrowed`);
//! daily/weekly/named bars hold compact owned or shared slices.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use crate::own::STALE_CLOSE_BITS;

pub const DAY_MS: i64 = 86_400_000;

/// A timestamp column: borrowed zero-copy from NumPy, shared across symbols via `Arc<[i64]>`, or owned.
#[derive(Debug, Clone)]
pub enum TimeBuf<'a> {
    Owned(Vec<i64>),
    Borrowed(&'a [i64]),
    Shared { data: Arc<[i64]>, offset: usize, len: usize },
}

impl<'a> Default for TimeBuf<'a> {
    fn default() -> Self { TimeBuf::Owned(Vec::new()) }
}

impl<'a> TimeBuf<'a> {
    #[inline]
    pub fn as_slice(&self) -> &[i64] {
        match self {
            TimeBuf::Owned(v) => v.as_slice(),
            TimeBuf::Borrowed(s) => s,
            TimeBuf::Shared { data, offset, len } => &data[*offset..*offset + *len],
        }
    }
    #[inline]
    pub fn len(&self) -> usize { self.as_slice().len() }
    #[inline]
    pub fn is_empty(&self) -> bool { self.len() == 0 }
}

impl<'a> std::ops::Deref for TimeBuf<'a> {
    type Target = [i64];
    #[inline]
    fn deref(&self) -> &[i64] { self.as_slice() }
}

impl<'a> From<Vec<i64>> for TimeBuf<'a> {
    fn from(v: Vec<i64>) -> Self { TimeBuf::Owned(v) }
}

impl<'a> From<&'a [i64]> for TimeBuf<'a> {
    fn from(s: &'a [i64]) -> Self { TimeBuf::Borrowed(s) }
}

/// A price/volume column: borrowed zero-copy (`&[f64]` or `&[f32]`) or owned (`Vec<f64>` / `Vec<f32>`).
#[derive(Debug, Clone)]
pub enum FloatBuf<'a> {
    Owned64(Vec<f64>),
    Owned32(Vec<f32>),
    Borrowed64(&'a [f64]),
    Borrowed32(&'a [f32]),
}

impl<'a> Default for FloatBuf<'a> {
    fn default() -> Self { FloatBuf::Owned64(Vec::new()) }
}

impl<'a> FloatBuf<'a> {
    #[inline(always)]
    pub fn at(&self, i: usize) -> f64 {
        match self {
            FloatBuf::Owned64(v) => v[i],
            FloatBuf::Owned32(v) => v[i] as f64,
            FloatBuf::Borrowed64(s) => s[i],
            FloatBuf::Borrowed32(s) => s[i] as f64,
        }
    }
    #[inline(always)]
    pub fn get(&self, i: usize) -> Option<f64> {
        (i < self.len()).then(|| self.at(i))
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            FloatBuf::Owned64(v) => v.len(),
            FloatBuf::Owned32(v) => v.len(),
            FloatBuf::Borrowed64(s) => s.len(),
            FloatBuf::Borrowed32(s) => s.len(),
        }
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    #[inline(always)]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match self {
            FloatBuf::Owned64(v) => Some(v.as_slice()),
            FloatBuf::Borrowed64(s) => Some(s),
            FloatBuf::Owned32(_) | FloatBuf::Borrowed32(_) => None,
        }
    }
    #[inline(always)]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            FloatBuf::Owned32(v) => Some(v.as_slice()),
            FloatBuf::Borrowed32(s) => Some(s),
            FloatBuf::Owned64(_) | FloatBuf::Borrowed64(_) => None,
        }
    }
    pub fn to_vec_f64(&self) -> Vec<f64> {
        match self {
            FloatBuf::Owned64(v) => v.clone(),
            FloatBuf::Borrowed64(s) => s.to_vec(),
            FloatBuf::Owned32(v) => v.iter().map(|&x| x as f64).collect(),
            FloatBuf::Borrowed32(s) => s.iter().map(|&x| x as f64).collect(),
        }
    }
    pub fn write_f64_into(&self, out: &mut Vec<f64>) {
        out.clear();
        match self {
            FloatBuf::Owned64(v) => out.extend_from_slice(v),
            FloatBuf::Borrowed64(s) => out.extend_from_slice(s),
            FloatBuf::Owned32(v) => out.extend(v.iter().map(|&x| x as f64)),
            FloatBuf::Borrowed32(s) => out.extend(s.iter().map(|&x| x as f64)),
        }
    }
    #[inline]
    pub fn iter(&self) -> FloatBufIter<'_> {
        FloatBufIter { buf: self, lo: 0, hi: self.len() }
    }
    #[inline]
    pub fn any(&self, mut pred: impl FnMut(f64) -> bool) -> bool {
        match self {
            FloatBuf::Owned64(v) => v.iter().any(|&x| pred(x)),
            FloatBuf::Borrowed64(s) => s.iter().any(|&x| pred(x)),
            FloatBuf::Owned32(v) => v.iter().any(|&x| pred(x as f64)),
            FloatBuf::Borrowed32(s) => s.iter().any(|&x| pred(x as f64)),
        }
    }
    #[inline]
    pub fn position(&self, mut pred: impl FnMut(f64) -> bool) -> Option<usize> {
        match self {
            FloatBuf::Owned64(v) => v.iter().position(|&x| pred(x)),
            FloatBuf::Borrowed64(s) => s.iter().position(|&x| pred(x)),
            FloatBuf::Owned32(v) => v.iter().position(|&x| pred(x as f64)),
            FloatBuf::Borrowed32(s) => s.iter().position(|&x| pred(x as f64)),
        }
    }
    #[inline]
    pub fn rposition_before(&self, limit: usize, mut pred: impl FnMut(f64) -> bool) -> Option<usize> {
        let end = limit.min(self.len());
        match self {
            FloatBuf::Owned64(v) => v[..end].iter().rposition(|&x| pred(x)),
            FloatBuf::Borrowed64(s) => s[..end].iter().rposition(|&x| pred(x)),
            FloatBuf::Owned32(v) => v[..end].iter().rposition(|&x| pred(x as f64)),
            FloatBuf::Borrowed32(s) => s[..end].iter().rposition(|&x| pred(x as f64)),
        }
    }
}

pub struct FloatBufIter<'b> {
    buf: &'b FloatBuf<'b>,
    lo: usize,
    hi: usize,
}

impl<'b> Iterator for FloatBufIter<'b> {
    type Item = f64;
    #[inline]
    fn next(&mut self) -> Option<f64> {
        if self.lo >= self.hi { return None; }
        let v = self.buf.at(self.lo);
        self.lo += 1;
        Some(v)
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.hi - self.lo;
        (n, Some(n))
    }
}

impl<'b> ExactSizeIterator for FloatBufIter<'b> {}

impl<'a> From<Vec<f64>> for FloatBuf<'a> {
    fn from(v: Vec<f64>) -> Self { FloatBuf::Owned64(v) }
}
impl<'a> From<Vec<f32>> for FloatBuf<'a> {
    fn from(v: Vec<f32>) -> Self { FloatBuf::Owned32(v) }
}
impl<'a> From<&'a [f64]> for FloatBuf<'a> {
    fn from(s: &'a [f64]) -> Self { FloatBuf::Borrowed64(s) }
}
impl<'a> From<&'a [f32]> for FloatBuf<'a> {
    fn from(s: &'a [f32]) -> Self { FloatBuf::Borrowed32(s) }
}

/// One symbol's bars of one clock, as columns of equal length.
#[derive(Debug, Clone, Default)]
pub struct Bars<'a> {
    /// Bar start times, ms since the epoch (UTC).
    pub t: TimeBuf<'a>,
    pub o: FloatBuf<'a>,
    pub h: FloatBuf<'a>,
    pub l: FloatBuf<'a>,
    pub c: FloatBuf<'a>,
    pub v: FloatBuf<'a>,
    /// Event holdings: while the run's dry-run row (a grid row) is set, this symbol's bar on that row reads
    /// as the synthetic Orders bar after the row before it: O = H = L = C = the previous close, V = the previous
    /// volume (NaN when the symbol has no previous bar). `(dry row, the symbol's first grid row)`.
    pub dry: Option<(Arc<AtomicUsize>, usize)>,
}

impl<'a> Bars<'a> {
    #[inline(always)]
    pub fn len(&self) -> usize { self.t.len() }
    #[inline(always)]
    pub fn is_empty(&self) -> bool { self.t.is_empty() }
    /// On the dry-run row: Some(the previous bar), or Some(usize::MAX) when there is none.
    #[inline(always)]
    fn synthetic(&self, i: usize) -> Option<usize> {
        match &self.dry {
            Some((row, first)) if i + first == row.load(Ordering::Relaxed) => Some(i.checked_sub(1).unwrap_or(usize::MAX)),
            _ => None,
        }
    }
    #[inline(always)]
    fn price(&self, buf: &FloatBuf<'a>, i: usize) -> f64 {
        match self.synthetic(i) {
            None => buf.at(i),
            Some(usize::MAX) => f64::NAN,
            Some(prev) => self.c.at(prev),
        }
    }
    #[inline(always)]
    pub fn o(&self, i: usize) -> f64 { self.price(&self.o, i) }
    #[inline(always)]
    pub fn h(&self, i: usize) -> f64 { self.price(&self.h, i) }
    #[inline(always)]
    pub fn l(&self, i: usize) -> f64 { self.price(&self.l, i) }
    #[inline(always)]
    pub fn c(&self, i: usize) -> f64 { self.price(&self.c, i) }
    #[inline(always)]
    pub fn v(&self, i: usize) -> f64 {
        match self.synthetic(i) {
            None => self.v.at(i),
            Some(usize::MAX) => f64::NAN,
            Some(prev) => self.v.at(prev),
        }
    }

    #[inline]
    pub fn missing_ohlc(&self, i: usize) -> bool {
        self.o(i).is_nan() && self.h(i).is_nan() && self.l(i).is_nan() && self.c(i).is_nan()
    }

    #[inline]
    pub fn valid_ohlc(&self, i: usize) -> bool {
        let (o, h, l, c) = (self.o(i), self.h(i), self.l(i), self.c(i));
        o.is_finite() && o > 0.0 && h.is_finite() && h > 0.0 && l.is_finite() && l > 0.0 && c.is_finite() && c > 0.0
            && l <= o && o <= h && l <= c && c <= h
    }

    #[inline]
    pub fn complete_ohlcv(&self, i: usize) -> bool {
        self.o(i).is_finite() && self.h(i).is_finite() && self.l(i).is_finite()
            && self.c(i).is_finite() && self.v(i).is_finite()
    }

    pub fn from_vecs(t: Vec<i64>, o: Vec<f64>, h: Vec<f64>, l: Vec<f64>, c: Vec<f64>, v: Vec<f64>) -> Self {
        Bars { t: t.into(), o: o.into(), h: h.into(), l: l.into(), c: c.into(), v: v.into(), dry: None }
    }
}

/// A prepared native-clock column attached to a symbol: owned, borrowed zero-copy from NumPy, or a shared 1D grid series
/// (calendar leaves, `Extern`, broadcast cross-sectional aggregates) sliced to the symbol's active window.
#[derive(Debug, Clone)]
pub enum ColData<'a> {
    Dense(Vec<f64>),
    Borrowed64(&'a [f64]),
    Borrowed32(&'a [f32]),
    Shared { data: Arc<[f64]>, offset: usize, len: usize },
}

impl<'a> ColData<'a> {
    #[inline]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match self {
            ColData::Dense(v) => Some(v.as_slice()),
            ColData::Borrowed64(s) => Some(s),
            ColData::Borrowed32(_) => None,
            ColData::Shared { data, offset, len } => Some(&data[*offset..*offset + *len]),
        }
    }
    #[inline]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            ColData::Borrowed32(s) => Some(s),
            _ => None,
        }
    }
    pub fn write_f64_into(&self, out: &mut Vec<f64>) {
        out.clear();
        match self {
            ColData::Dense(v) => out.extend_from_slice(v),
            ColData::Borrowed64(s) => out.extend_from_slice(s),
            ColData::Borrowed32(s) => out.extend(s.iter().map(|&x| x as f64)),
            ColData::Shared { data, offset, len } => out.extend_from_slice(&data[*offset..*offset + *len]),
        }
    }
    pub fn to_vec_f64(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.len());
        self.write_f64_into(&mut out);
        out
    }
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            ColData::Dense(v) => v.len(),
            ColData::Borrowed64(s) => s.len(),
            ColData::Borrowed32(s) => s.len(),
            ColData::Shared { len, .. } => *len,
        }
    }
    #[inline]
    pub fn is_empty(&self) -> bool { self.len() == 0 }
}

impl<'a> From<Vec<f64>> for ColData<'a> {
    fn from(v: Vec<f64>) -> Self { ColData::Dense(v) }
}

#[derive(Debug, Clone)]
pub struct Symbol<'a> {
    pub name: String,
    pub index: usize,
    pub symbol_names: Arc<[String]>,
    /// Native-clock columns prepared by the panel barriers or Python data readers.
    pub columns: crate::ir::NodeMap<ColData<'a>>,
    pub base: Bars<'a>,
    /// Execution view of the base bars, allocated only for symbols with malformed prices.
    execution: Option<Bars<'a>>,
    /// `daily` through `base_day` are empty unless lib.rs `needs_daily()` is true (`build_symbol_base_only`):
    /// code that starts reading any of them must be added to `needs_daily()`.
    pub daily: Bars<'a>,
    /// Global day-grid index of `daily` element 0 (`daily` is stored sparsely over the symbol's active day span).
    pub first_day: usize,
    /// For each base bar: the local index in `daily` of the last daily bar completed at that base bar's end, or -1.
    pub base_to_daily: Vec<i32>,
    /// For each base bar: the local index in `daily` it is aggregated into (`bar_day`), or -1 for a row without a real bar.
    pub base_day: Vec<i32>,
    pub weekly: Bars<'a>,
    /// Global week-grid index of `weekly` element 0 (`weekly` is stored sparsely over the symbol's active week span).
    pub first_week: usize,
    /// For each base bar: the local index in `weekly` of the last proven complete observed week, or -1.
    pub base_to_weekly: Vec<i32>,
    /// For each base bar: the local index in `weekly` visible there, whether or not the symbol has that week's bar.
    pub base_week_visible: Vec<i32>,
    pub named: Vec<NativeClock<'a>>,
    /// The run's data key when columns may be reused between runs (`crate::cache`); None for one-off evaluation.
    pub reuse: Option<u128>,
    /// The test grid row of the first base bar ([PY]'s dense matrices start at row 0).
    pub first_row: usize,
}

#[derive(Debug, Clone)]
pub struct NativeClock<'a> {
    pub plan: Arc<crate::clock::SessionPlan>,
    pub bars: Bars<'a>,
    pub available: Vec<i32>,
    pub first_row: usize,
}

impl<'a> Symbol<'a> {
    #[inline]
    pub fn execution(&self) -> &Bars<'a> {
        self.execution.as_ref().unwrap_or(&self.base)
    }

    /// Event holdings: this symbol's base and execution bars read the run's dry-run row as synthetic.
    pub fn set_dry(&mut self, row: &Arc<AtomicUsize>) {
        self.base.dry = Some((row.clone(), self.first_row));
        if let Some(bars) = self.execution.as_mut() { bars.dry = Some((row.clone(), self.first_row)); }
    }

    #[inline]
    pub fn malformed_at(&self, i: usize) -> bool {
        self.execution.as_ref().is_some_and(|prices| prices.c(i).is_nan() && !self.base.missing_ohlc(i))
    }

    pub fn mask_invalid_prices(&mut self) {
        let bars = &self.base;
        let mut o_mut: Option<Vec<f64>> = None;
        let mut h_mut: Option<Vec<f64>> = None;
        let mut l_mut: Option<Vec<f64>> = None;
        let mut c_mut: Option<Vec<f64>> = None;
        for i in 0..bars.len() {
            if !bars.valid_ohlc(i) && !bars.missing_ohlc(i) {
                let o = o_mut.get_or_insert_with(|| bars.o.to_vec_f64());
                let h = h_mut.get_or_insert_with(|| bars.h.to_vec_f64());
                let l = l_mut.get_or_insert_with(|| bars.l.to_vec_f64());
                let c = c_mut.get_or_insert_with(|| bars.c.to_vec_f64());
                o[i] = f64::NAN;
                h[i] = f64::NAN;
                l[i] = f64::NAN;
                c[i] = f64::NAN;
            }
        }
        if let (Some(o), Some(h), Some(l), Some(c)) = (o_mut, h_mut, l_mut, c_mut) {
            // Keep `t` and `v` zero-copy borrowed from `self.base` (never mutated by masking).
            self.execution = Some(Bars {
                t: self.base.t.clone(),
                o: FloatBuf::Owned64(o),
                h: FloatBuf::Owned64(h),
                l: FloatBuf::Owned64(l),
                c: FloatBuf::Owned64(c),
                v: self.base.v.clone(),
                dry: self.base.dry.clone(),
            });
        } else {
            self.execution = None;
        }
    }

    /// [PY]'s dense producer view of this symbol, whose first base bar is grid row `first`: the base bars over grid rows
    /// 0..first + len, NaN before the first bar. A column of a whole grid series (`ColData::Shared` over every grid
    /// row: calendar leaves, Extern and cross-section rows) reads the grid there; a column of the symbol's own rows is
    /// NaN there; a `drop` column is left out, so an evaluation on the view recomputes it. Base clock only: the other
    /// clocks' maps stay those of the symbol's own rows.
    pub fn grid_view(&self, grid: &[i64], first: usize, drop: impl Fn(usize) -> bool) -> Symbol<'a> {
        let len = self.base.len();
        let n = first + len;
        let pad = |at: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let mut out = vec![f64::NAN; n];
            for (i, value) in out[first..].iter_mut().enumerate() { *value = at(i); }
            out
        };
        let b = &self.base;
        let mut view = self.clone();
        view.reuse = None;
        view.first_row = 0;
        view.execution = None;
        view.base = Bars::from_vecs(grid[..n].to_vec(), pad(&|i| b.o(i)), pad(&|i| b.h(i)), pad(&|i| b.l(i)),
                                    pad(&|i| b.c(i)), pad(&|i| b.v(i)));
        view.columns = self.columns.iter().filter(|entry| !drop(*entry.0)).map(|(&k, col)| (k, match col {
            ColData::Shared { data, offset, len: rows } if data.len() == grid.len() && *offset == first && *rows == len =>
                ColData::Shared { data: data.clone(), offset: 0, len: n },
            col if col.len() == len => {
                let values = col.to_vec_f64();
                ColData::Dense(pad(&|i| values[i]))
            }
            col => col.clone(),
        })).collect();
        view
    }

    pub fn bars(&self, clock: crate::ir::Clock) -> &Bars<'a> {
        match clock {
            crate::ir::Clock::Base => &self.base,
            crate::ir::Clock::Daily => &self.daily,
            crate::ir::Clock::Weekly => &self.weekly,
            crate::ir::Clock::Named(k) => &self.named[k].bars,
        }
    }
    /// Project a strategy's own clock to the scheduler's rows.
    pub fn read_on_base(&self, clock: crate::ir::Clock, column: &[f64]) -> Option<Vec<f64>> {
        self.map_on_base(clock, column, crate::own::projection_map_buf)
    }

    /// Read another clock's last completed period wherever the symbol has a base bar.
    pub fn clock_read_on_base(&self, clock: crate::ir::Clock, column: &[f64]) -> Option<Vec<f64>> {
        self.map_on_base(clock, column, |visible, close| crate::own::read_map_buf(visible, close, &self.base.c))
    }

    /// A slower clock's values on the test's bars: each bar reads the last published period, where the symbol has that
    /// period's bar.
    pub fn published_on_base(&self, clock: crate::ir::Clock, column: &[f64]) -> Vec<f64> {
        use crate::ir::Clock;
        let read = |p: i32| if p >= 0 { column[p as usize] } else { f64::NAN };
        match clock {
            Clock::Base => column.to_vec(),
            Clock::Daily => self.base_to_daily.iter()
                .map(|&d| if d >= 0 && self.daily.c(d as usize).is_finite() { read(d) } else { f64::NAN }).collect(),
            Clock::Weekly => self.base_to_weekly.iter().map(|&w| read(w)).collect(),
            Clock::Named(k) => self.named[k].available.iter().map(|&p| read(p)).collect(),
        }
    }

    fn map_on_base(&self, clock: crate::ir::Clock, column: &[f64],
                   map_periods: impl FnOnce(&[i32], &FloatBuf<'_>) -> Option<Vec<i32>>) -> Option<Vec<f64>> {
        use crate::ir::Clock;
        let map = match clock {
            Clock::Base => return None,
            Clock::Daily => map_periods(&self.base_to_daily, &self.daily.c)?,
            Clock::Weekly => map_periods(&self.base_week_visible, &self.weekly.c)?,
            Clock::Named(k) => {
                let native = &self.named[k];
                let visible: Vec<i32> = (native.first_row..native.first_row + self.base.len())
                    .map(|r| if native.plan.owner[r] >= 0 { native.plan.available[r] as i32 } else { -1 }).collect();
                map_periods(&visible, &native.bars.c)?
            }
        };
        Some(map.iter().map(|&p| if p >= 0 { column[p as usize] } else { f64::NAN }).collect())
    }

    pub fn prepare_named(&mut self, plans: Vec<Arc<crate::clock::SessionPlan>>, first: usize) {
        for plan in plans {
            let n_p = plan.ends.len();
            let mut bars_o = vec![f64::NAN; n_p];
            let mut bars_h = vec![f64::NAN; n_p];
            let mut bars_l = vec![f64::NAN; n_p];
            let mut bars_c = vec![f64::NAN; n_p];
            let mut bars_v = vec![f64::NAN; n_p];

            let mut row_count = vec![0usize; n_p];
            let mut valid_count = vec![0usize; n_p];
            let mut o = vec![f64::NAN; n_p];
            let mut h = vec![f64::NEG_INFINITY; n_p];
            let mut l = vec![f64::INFINITY; n_p];
            let mut c = vec![f64::NAN; n_p];
            let mut v = vec![0.0; n_p];
            let mut stale = vec![false; n_p];
            for &owner in &plan.owner {
                if owner >= 0 && (owner as usize) < n_p { row_count[owner as usize] += 1; }
            }
            if plan.given_rows().is_none() {
                for i in 0..self.base.len() {
                    let owner = plan.owner[first + i];
                    if owner < 0 || owner as usize >= n_p { continue; }
                    let k = owner as usize;
                    let row = [self.base.o(i), self.base.h(i), self.base.l(i), self.base.c(i), self.base.v(i)];
                    if !row.iter().all(|value| value.is_finite()) {
                        stale[k] |= row[3].to_bits() == STALE_CLOSE_BITS;
                        continue;
                    }
                    if valid_count[k] == 0 {
                        o[k] = row[0];
                    }
                    h[k] = h[k].max(row[1]);
                    l[k] = l[k].min(row[2]);
                    c[k] = row[3];
                    v[k] += row[4];
                    valid_count[k] += 1;
                }
            }
            for k in 0..plan.ends.len() {
                if let Some(supplied) = plan.given_rows() {
                    let row = supplied[k].map(|v| v.unwrap_or(f64::NAN));
                    bars_o[k] = row[0]; bars_h[k] = row[1]; bars_l[k] = row[2]; bars_c[k] = row[3]; bars_v[k] = row[4];
                    continue;
                }
                if !plan.complete[k] || valid_count[k] == 0 || (!plan.daily && valid_count[k] != row_count[k]) {
                    if stale[k] { bars_c[k] = f64::from_bits(STALE_CLOSE_BITS); }
                    continue;
                }
                bars_o[k] = o[k];
                bars_h[k] = h[k];
                bars_l[k] = l[k];
                bars_c[k] = c[k];
                bars_v[k] = v[k];
            }
            let available = (0..self.base.len()).map(|i| {
                let p = plan.available[first+i];
                if plan.owner[first+i] >= 0 && p >= 0 && bars_c[p as usize].is_finite() { p as i32 } else { -1 }
            }).collect();
            let bars = Bars::from_vecs(plan.ends.clone(), bars_o, bars_h, bars_l, bars_c, bars_v);
            self.named.push(NativeClock { plan, bars, available, first_row: first });
        }
    }
}

/// Builds a base-only symbol when no strategy or formula reads Daily clocks (saves daily OHLCV + maps).
pub fn build_symbol_base_only<'a>(base: Bars<'a>) -> Symbol<'a> {
    Symbol {
        name: String::new(), index: 0, symbol_names: Default::default(), columns: Default::default(),
        reuse: None, first_row: 0, base, execution: None, daily: Bars::default(), first_day: 0,
        base_to_daily: Vec::new(), base_day: Vec::new(), weekly: Bars::default(), first_week: 0,
        base_to_weekly: Vec::new(), base_week_visible: Vec::new(), named: Vec::new(),
    }
}

/// Builds UTC daily bars from base bars that start at `t` and last `bar_ms`. Rows without a bar (NaN close, see
/// `spec.columnar`) neither start nor update a day. Scheduled daily producers
/// aggregate only rows with complete OHLCV, like aggregate_daily_cache.
pub fn build_symbol<'a>(base: Bars<'a>, bar_ms: i64) -> Symbol<'a> {
    let mut dt = Vec::new();
    let mut do_ = Vec::new();
    let mut dh = Vec::new();
    let mut dl = Vec::new();
    let mut dc = Vec::new();
    let mut dv = Vec::new();
    let mut base_day = vec![-1i32; base.len()];
    for i in 0..base.len() {
        let (bo, bh, bl, bc, bv) = (base.o(i), base.h(i), base.l(i), base.c(i), base.v(i));
        if !(bo.is_finite() && bh.is_finite() && bl.is_finite() && bc.is_finite() && bv.is_finite()) {
            let day = bar_day(base.t[i], bar_ms);
            if bc.to_bits() == STALE_CLOSE_BITS && dt.last() != Some(&day) {
                dt.push(day);
                do_.push(f64::NAN); dh.push(f64::NAN); dl.push(f64::NAN); dv.push(f64::NAN);
                dc.push(bc);
            }
            continue;
        }
        let day = bar_day(base.t[i], bar_ms);
        if dt.last() == Some(&day) && dc[dt.len() - 1].to_bits() == STALE_CLOSE_BITS {
            dt.pop(); do_.pop(); dh.pop(); dl.pop(); dc.pop(); dv.pop();
        }
        if dt.last() != Some(&day) {
            dt.push(day);
            do_.push(bo); dh.push(bh); dl.push(bl); dc.push(bc); dv.push(bv);
        } else {
            let k = dt.len() - 1;
            dh[k] = max_skip(dh[k], bh);
            dl[k] = min_skip(dl[k], bl);
            dc[k] = bc;
            dv[k] += bv;
        }
        base_day[i] = dt.len() as i32 - 1;
    }
    let mut base_to_daily = Vec::with_capacity(base.len());
    let mut d: i32 = -1;
    for i in 0..base.len() {
        let end = base.t[i] + bar_ms;
        while ((d + 1) as usize) < dt.len() && dt[(d + 1) as usize] + DAY_MS <= end {
            d += 1;
        }
        base_to_daily.push(d);
    }
    let daily = Bars::from_vecs(dt, do_, dh, dl, dc, dv);
    Symbol { name: String::new(), index: 0, symbol_names: Default::default(), columns: Default::default(), reuse: None, first_row: 0, base, execution: None, daily, first_day: 0, base_to_daily, base_day,
             weekly: Bars::default(), first_week: 0, base_to_weekly: Vec::new(), base_week_visible: Vec::new(), named: Vec::new() }
}

/// The UTC day (its midnight, in ms) an intraday bar starting at `t` belongs to: the day of its end instant, so a bar
/// ending at midnight closes the day before and a bar crossing midnight belongs to the day it ends in ([PY]
/// source_clock._first_observed_windows, `clock::DayPlan`). Daily and coarser bars keep their start day.
pub fn bar_day(t: i64, bar_ms: i64) -> i64 {
    let instant = if bar_ms < DAY_MS { t + bar_ms - 1 } else { t };
    instant.div_euclid(DAY_MS) * DAY_MS
}

fn max_skip(a: f64, b: f64) -> f64 {
    if a.is_nan() { b } else if b.is_nan() { a } else { a.max(b) }
}

fn min_skip(a: f64, b: f64) -> f64 {
    if a.is_nan() { b } else if b.is_nan() { a } else { a.min(b) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named_plan(daily: bool) -> crate::clock::SessionPlan {
        crate::clock::SessionPlan {
            owner: vec![99, 0, 1, 1, 2],
            available: vec![99, 0, 1, 1, 2],
            decision: vec![false; 5],
            next_execution: vec![-1; 5],
            expiry: vec![-1; 5],
            starts: vec![0; 3],
            ends: vec![10; 3],
            complete: vec![true, true, false],
            daily,
            supplied: None,
            producer: None,
        }
    }

    fn named_symbol() -> Symbol<'static> {
        let nan = f64::NAN;
        Symbol {
            execution: None,
            name: "A".into(), index: 0, symbol_names: Default::default(), columns: Default::default(), reuse: None, first_row: 0,
            base: Bars::from_vecs(
                vec![0, 1, 2, 3],
                vec![1.0, 3.0, 5.0, 7.0],
                vec![2.0, 4.0, nan, 8.0],
                vec![0.0, 2.0, 4.0, 6.0],
                vec![1.5, 3.5, 5.5, 7.5],
                vec![10.0, 20.0, 30.0, 40.0],
            ),
            daily: Bars::default(), first_day: 0, base_to_daily: vec![], base_day: vec![], weekly: Bars::default(),
            first_week: 0, base_to_weekly: vec![], base_week_visible: vec![], named: vec![],
        }
    }

    #[test]
    fn named_aggregation_keeps_owner_offset_completeness_and_daily_missing_row_rules() {
        let mut symbol = named_symbol();
        symbol.prepare_named(vec![Arc::new(named_plan(true)), Arc::new(named_plan(false))], 1);
        let daily = &symbol.named[0];
        assert_eq!(daily.bars.o(0), 1.0);
        assert_eq!(daily.bars.c(0), 1.5);
        assert_eq!(daily.bars.v(0), 10.0);
        assert_eq!(daily.available, vec![0, 1, 1, -1]);
        assert!(daily.bars.c(2).is_nan()); // incomplete output period

        let intraday = &symbol.named[1];
        assert!(intraday.bars.c(1).is_nan()); // one incomplete source OHLCV row invalidates the period
        assert!(intraday.bars.c(2).is_nan());
    }

    #[test]
    fn named_supplied_rows_are_preserved_independent_of_completeness() {
        let mut symbol = named_symbol();
        let mut plan = named_plan(false);
        plan.complete = vec![false; 3];
        plan.supplied = Some(vec![
            [Some(11.0), Some(12.0), Some(10.0), Some(11.5), Some(7.0)],
            [Some(21.0), None, Some(20.0), Some(21.5), Some(9.0)],
            [Some(31.0), Some(32.0), Some(30.0), Some(31.5), Some(13.0)],
        ]);
        symbol.prepare_named(vec![Arc::new(plan)], 1);
        let bars = &symbol.named[0].bars;
        assert_eq!(bars.c.to_vec_f64(), vec![11.5, 21.5, 31.5]);
        assert_eq!(bars.v.to_vec_f64(), vec![7.0, 9.0, 13.0]);
        assert!(bars.h(1).is_nan());
    }

    #[test]
    fn a_period_without_a_valid_bar_and_with_a_feed_miss_has_an_unknown_close() {
        let stale = f64::from_bits(STALE_CLOSE_BITS);
        let nan = f64::NAN;
        let mut symbol = named_symbol();
        // period 1 (base rows 1, 2): one good row and one feed miss
        let mut bo = symbol.base.o.to_vec_f64(); bo[2] = nan;
        let mut bh = symbol.base.h.to_vec_f64(); bh[2] = nan;
        let mut bl = symbol.base.l.to_vec_f64(); bl[2] = nan;
        let mut bv = symbol.base.v.to_vec_f64(); bv[2] = nan;
        let mut bc = symbol.base.c.to_vec_f64(); bc[2] = stale;
        symbol.base = Bars::from_vecs(symbol.base.t.to_vec(), bo, bh, bl, bc, bv);
        symbol.prepare_named(vec![Arc::new(named_plan(true)), Arc::new(named_plan(false))], 1);
        assert_eq!(symbol.named[0].bars.c(1), 3.5, "a calendar period aggregates its real rows");
        assert_eq!(symbol.named[1].bars.c(1).to_bits(), STALE_CLOSE_BITS, "an intraday period needs every row");
        assert!(symbol.named[1].bars.o(1).is_nan() && symbol.named[1].available[1] == -1);

        let h = 3_600_000;
        let t: Vec<i64> = (0..72).map(|k| k * h).collect();
        let mut c: Vec<f64> = (0..72).map(|k| k as f64).collect();
        let mut o = c.clone();
        for k in 24..48 { c[k] = stale; o[k] = nan; }
        let base = Bars::from_vecs(t, o.clone(), o.clone(), o.clone(), c, o);
        let s = build_symbol(base, h);
        assert_eq!(s.daily.len(), 3);
        assert_eq!(s.daily.c(1).to_bits(), STALE_CLOSE_BITS);
        assert!(s.daily.o(1).is_nan() && s.daily.v(1).is_nan());
        assert_eq!(s.daily.c(2), 71.0);
        assert_eq!(s.base_day[30], -1);
        assert_eq!(s.base_to_daily[47], 1);
    }

    #[test]
    fn daily_bars_and_completion() {
        let h = 3_600_000;
        let t: Vec<i64> = (0..48).map(|k| k * h).collect();
        let c: Vec<f64> = (0..48).map(|k| k as f64).collect();
        let base = Bars::from_vecs(t, c.clone(), c.clone(), c.clone(), c.clone(), vec![1.0; 48]);
        let s = build_symbol(base, h);
        assert_eq!(s.daily.len(), 2);
        assert_eq!(s.daily.c.to_vec_f64(), vec![23.0, 47.0]);
        assert_eq!(s.daily.v.to_vec_f64(), vec![24.0, 24.0]);
        assert_eq!(s.base_to_daily[22], -1); // 22:00 bar: day 0 not complete
        assert_eq!(s.base_to_daily[23], 0); // 23:00 bar ends at midnight: sees its own day
        assert_eq!(s.base_to_daily[24], 0);
        assert_eq!(s.base_to_daily[47], 1);
    }
}
