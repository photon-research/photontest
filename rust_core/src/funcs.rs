//! Series functions matching PhotonTest's prepared Library and indicator paths.
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FunctionOptions {
    pub available: bool,
    pub precomputed: bool,
    pub available_count: bool,
    pub realtest_seed: bool,
    /// Strategy-clock approved indicator families use the native f64 cache.
    pub float64: bool,
    /// A window helper whose count reads a value: Some(UseAvailableBars) selects the native rule (window.rs `at`).
    pub runtime_window: Option<bool>,
    /// W18 script memory: count the symbol's own bars on every path, also a padded row before its first bar.
    pub own_bars: bool,
}

impl Default for FunctionOptions {
    fn default() -> Self {
        Self { available: true, precomputed: false, available_count: false, realtest_seed: false, float64: false, runtime_window: None,
               own_bars: false }
    }
}

impl FunctionOptions {
    pub fn from_attr(attr: &serde_json::Value) -> Result<Self, String> {
        if attr.is_null() { return Ok(Self::default()); }
        if let Some(mode) = attr.as_str() {
            if mode == "own_bars" { return Ok(Self { own_bars: true, ..Self::default() }); }
            let available = match mode {
                "runtime_available" => true,
                "runtime_strict" => false,
                other => return Err(format!("series attributes: unknown window mode {other:?}")),
            };
            return Ok(Self { runtime_window: Some(available), ..Self::default() });
        }
        let flags: Vec<bool> = serde_json::from_value(attr.clone()).map_err(|e| format!("series attributes: {e}"))?;
        let [available, precomputed, available_count, realtest_seed] = flags[..4.min(flags.len())] else {
            return Err(format!("series attributes: expected 4 or 5 flags, got {}", flags.len()));
        };
        if flags.len() > 5 { return Err(format!("series attributes: expected 4 or 5 flags, got {}", flags.len())); }
        // The fifth flag (a same-clock Data item's float64 producer) is read by ir.rs into `float64`.
        Ok(Self { available, precomputed, available_count, realtest_seed, float64: false, runtime_window: None, own_bars: false })
    }
    fn precision(self, value: f64) -> f64 {
        if self.precomputed && !self.float64 { value as f32 as f64 } else { value }
    }
}

pub fn known(name: &str) -> bool {
    matches!(name, "sum" | "ma" | "ema" | "rt_sum" | "rt_ma" | "highest" | "lowest" | "roc"
             | "atr" | "adx" | "cci" | "rsi" | "percentrank" | "rt_percentrank" | "rt_round" | "round"
             | "bbtop" | "bbbot" | "rt_percentrankn" | "stddev")
        || prepared_family(name)
        || crate::window::known(name)
        || matches!(name, "rt_inline_ema" | "rt_inline_atr" | "rt_inline_rsi" | "rt_inline_rsif" | "rt_inline_adx"
                          | "rt_stored_ema" | "rt_stored_atr" | "rt_stored_rsi" | "rt_stored_rsif" | "rt_stored_adx")
}

// realtest_indicators.py: stored calls retain their recurrence; inline calls
// restart over the native finite-precision window on each physical price bar.
// `precision` is the EMA precision percent (RealTest 0.005); 0 means no window.
const DEFAULT_EMA_PRECISION_PCT: f64 = 0.005;

fn precision_weights(period: usize, alpha: f64, equivalent: f64, zero_seed: bool, precision: f64) -> Option<Vec<f64>> {
    if precision == 0. { return None; }
    let size = period.max(((precision / 100. * equivalent / 2.).ln() /
                          (-2. / (equivalent + 1.)).ln_1p()).round_ties_even() as usize);
    if zero_seed {
        // The zero-seeded (RSI) window keeps at least one change weight (realtest_indicators.py).
        let size = size.max(2);
        return Some((0..size - 1).map(|i| alpha * (1. - alpha).powf((size - 2 - i) as f64)).collect());
    }
    Some((0..size).map(|i| if i < period { (1. - alpha).powf((size - period) as f64) / period as f64 }
                         else { alpha * (1. - alpha).powf((size - 1 - i) as f64) }).collect())
}

fn seeded_smoothing(x: &[f64], period: usize, alpha: f64) -> Vec<f64> {
    let (mut total, mut previous) = (0., 0.);
    x.iter().enumerate().map(|(i, &value)| {
        if i < period { total += value; previous = total / (i + 1) as f64; }
        else { previous += alpha * (value - previous); }
        previous
    }).collect()
}

/// One output of NumPy's `np.convolve(x, w[::-1], "valid")`: NumPy's `DOUBLE_dot` hands each window to OpenBLAS
/// `ddot`. Its Haswell kernel (the one OpenBLAS 0.3.29 picks on AVX2 machines without AVX-512) keeps four 4-wide
/// fused multiply-add accumulators over blocks of 16 products, folds each accumulator's upper half onto its lower
/// half, adds the accumulators pairwise ((0 + 1) + (2 + 3)) and the two lanes, then adds the remaining products one
/// by one without fusing. Bit-equal to NumPy on that kernel; another BLAS kernel can differ in the last bit.
/// The result does not depend on the build: every fused step is an explicit `f64::mul_add` (a correctly rounded fma,
/// in hardware or in software), every other step a plain `+` or `*` in this fixed order. Rust never fuses or
/// reorders floating-point operations by itself, and the crate sets no `target-cpu` or fast-math flags.
fn blas_dot(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let blocks = n & !15;
    let mut dot = 0.0;
    if blocks > 0 {
        let mut acc = [[0.0f64; 4]; 4];
        for start in (0..blocks).step_by(16) {
            for (k, lanes) in acc.iter_mut().enumerate() {
                for (l, lane) in lanes.iter_mut().enumerate() {
                    let j = start + 4 * k + l;
                    *lane = x[j].mul_add(y[j], *lane);
                }
            }
        }
        let fold = acc.map(|a| [a[0] + a[2], a[1] + a[3]]);
        let low = (fold[0][0] + fold[1][0]) + (fold[2][0] + fold[3][0]);
        let high = (fold[0][1] + fold[1][1]) + (fold[2][1] + fold[3][1]);
        dot = low + high;
    }
    for j in blocks..n {
        dot += y[j] * x[j];
    }
    dot
}

fn convolve_into(out: &mut [f64], x: &[f64], weights: &[f64], first: usize) {
    for (i, value) in out.iter_mut().enumerate().skip(first) {
        *value = blas_dot(&x[i + 1 - weights.len()..=i], weights);
    }
}

fn finite_smoothing(x: &[f64], period: usize, alpha: f64, equivalent: f64, stored: bool, precision: f64) -> Vec<f64> {
    let mut out = seeded_smoothing(x, period, alpha);
    if !stored && equivalent > 1. {
        if let Some(weights) = precision_weights(period, alpha, equivalent, false, precision) {
            convolve_into(&mut out, x, &weights, weights.len() - 1);
        }
    }
    out
}

/// +DM / -DM of `row` against `row - 1` (RealTest's ADX directional movement).
fn directional(high: &[f64], low: &[f64], row: usize) -> (f64, f64) {
    let up = high[row] - high[row - 1];
    let down = low[row - 1] - low[row];
    (if up > down && up > 0. { up } else { 0. }, if down > up && down > 0. { down } else { 0. })
}

const ADX_LANES: usize = 16;

/// Inline ADX restarts its recurrence over the `size` rows ending at each row. Each window is an independent,
/// latency-bound chain of divisions, so ADX_LANES consecutive windows run side by side: every lane performs exactly
/// the operations of one window, in the same order (IEEE results do not depend on the vector width), so the values
/// are unchanged. 16 lanes = 4 AVX2 registers each for `plus`, `minus`, `adx` (12 YMM total, avoiding stack spills).
/// `positive`/`negative`/`pos_div_p`/`neg_div_p` carry ADX_LANES padding rows, read only by lanes past the end.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn adx_windows_body(
    positive: &[f64], negative: &[f64], pos_div_p: &[f64], neg_div_p: &[f64],
    period: usize, size: usize, first: usize, out: &mut [f64],
) {
    const L: usize = ADX_LANES;
    let n = out.len();
    let p = period as f64;
    let mut row0 = first;
    let phase1_end = period.min(size);
    let phase2_end = (2 * period).min(size);
    while row0 < n {
        let (mut plus, mut minus, mut adx) = ([0.; L], [0.; L], [0.; L]);
        // Phase 1: age in 1..period (plus/minus seeding only)
        for age in 1..phase1_end {
            let base = row0 + 1 + age - size;
            let pd: &[f64; L] = pos_div_p[base..base + L].try_into().unwrap();
            let nd: &[f64; L] = neg_div_p[base..base + L].try_into().unwrap();
            for k in 0..L { plus[k] += pd[k]; minus[k] += nd[k]; }
        }
        // age == period: finish plus/minus seeding + first dx enters adx
        if period < size {
            let base = row0 + 1 + period - size;
            let pd: &[f64; L] = pos_div_p[base..base + L].try_into().unwrap();
            let nd: &[f64; L] = neg_div_p[base..base + L].try_into().unwrap();
            for k in 0..L {
                plus[k] += pd[k];
                minus[k] += nd[k];
                let total = plus[k] + minus[k];
                let dx = if total != 0. { 100. * (plus[k] - minus[k]).abs() / total } else { 0. };
                adx[k] += dx / p;
            }
        }
        // Phase 2: age in (period + 1)..(2 * period) (Wilder plus/minus + adx seeding)
        for age in (period + 1)..phase2_end {
            let base = row0 + 1 + age - size;
            let pos: &[f64; L] = positive[base..base + L].try_into().unwrap();
            let neg: &[f64; L] = negative[base..base + L].try_into().unwrap();
            for k in 0..L {
                plus[k] += (pos[k] - plus[k]) / p;
                minus[k] += (neg[k] - minus[k]) / p;
                let total = plus[k] + minus[k];
                let dx = if total != 0. { 100. * (plus[k] - minus[k]).abs() / total } else { 0. };
                adx[k] += dx / p;
            }
        }
        // Phase 3: age in (2 * period)..size (Wilder plus/minus + Wilder adx)
        for age in phase2_end..size {
            let base = row0 + 1 + age - size;
            let pos: &[f64; L] = positive[base..base + L].try_into().unwrap();
            let neg: &[f64; L] = negative[base..base + L].try_into().unwrap();
            for k in 0..L {
                plus[k] += (pos[k] - plus[k]) / p;
                minus[k] += (neg[k] - minus[k]) / p;
                let total = plus[k] + minus[k];
                let dx = if total != 0. { 100. * (plus[k] - minus[k]).abs() / total } else { 0. };
                adx[k] += (dx - adx[k]) / p;
            }
        }
        let m = L.min(n - row0);
        out[row0..row0 + m].copy_from_slice(&adx[..m]);
        row0 += L;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn adx_windows_avx2(
    positive: &[f64], negative: &[f64], pos_div_p: &[f64], neg_div_p: &[f64],
    period: usize, size: usize, first: usize, out: &mut [f64],
) {
    adx_windows_body(positive, negative, pos_div_p, neg_div_p, period, size, first, out)
}

#[allow(clippy::too_many_arguments)]
fn adx_windows(
    positive: &[f64], negative: &[f64], pos_div_p: &[f64], neg_div_p: &[f64],
    period: usize, size: usize, first: usize, out: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports AVX2 (checked above).
        return unsafe { adx_windows_avx2(positive, negative, pos_div_p, neg_div_p, period, size, first, out) };
    }
    adx_windows_body(positive, negative, pos_div_p, neg_div_p, period, size, first, out)
}

fn native_adx(high: &[f64], low: &[f64], period: usize, stored: bool, size: usize) -> Vec<f64> {
    let (mut plus, mut minus, mut adx) = (0., 0., 0.);
    let n = high.len();
    let p = period as f64;
    let mut out = vec![f64::NAN; n];
    let (mut positive, mut negative) = (vec![0.; n + ADX_LANES], vec![0.; n + ADX_LANES]);
    let (mut pos_div_p, mut neg_div_p) = if !stored {
        (vec![0.; n + ADX_LANES], vec![0.; n + ADX_LANES])
    } else { (Vec::new(), Vec::new()) };
    for row in 1..n {
        let (pos, neg) = directional(high, low, row);
        positive[row] = pos;
        negative[row] = neg;
        if !stored {
            pos_div_p[row] = pos / p;
            neg_div_p[row] = neg / p;
        }
        if row <= period { plus += pos / p; minus += neg / p; }
        else { plus += (pos - plus) / p; minus += (neg - minus) / p; }
        if row >= period {
            let total = plus + minus;
            let dx = if total != 0. { 100. * (plus - minus).abs() / total } else { 0. };
            if row < 2 * period { adx += dx / p; }
            else { adx += (dx - adx) / p; }
        }
        if row >= 2 * period + 1 && (stored || row < size) {
            out[row] = adx;
        }
    }
    if !stored {
        adx_windows(&positive, &negative, &pos_div_p, &neg_div_p, period, size, size.max(2 * period + 1), &mut out);
    }
    out
}

fn native_window(name: &str, cols: &[&[f64]], consts: &[Option<f64>], n: usize) -> Result<Vec<f64>, String> {
    let (stored, kind) = if let Some(kind) = name.strip_prefix("rt_stored_") { (true, kind) }
                         else { (false, name.strip_prefix("rt_inline_").unwrap()) };
    let hl = matches!(kind, "atr" | "adx");
    let arity = if hl { 6 } else { 4 };
    if cols.len() != arity && cols.len() != arity + 1 {
        return Err(format!("{name} requires {arity} source/control arguments"));
    }
    let period = int_arg(consts, 1, name)?;
    let available = consts.get(arity - 1).copied().flatten()
        .ok_or_else(|| format!("{name}: available-bars flag must be a constant"))? != 0.;
    // Optional trailing EMA precision percent (rts_import adds it only when not the default).
    let precision = if cols.len() == arity { DEFAULT_EMA_PRECISION_PCT } else {
        consts[arity].ok_or_else(|| format!("{name}: EMA precision must be a constant"))?
    };
    let physical = &cols[arity - 2];
    let mut present: Vec<usize> = (0..n).filter(|&i| physical[i].is_finite()).collect();
    if kind == "ema" || (kind == "rsif" && stored) {
        let start = present.iter().position(|&i| cols[0][i].is_finite()).unwrap_or(present.len());
        present.drain(..start);
    }
    let x: Vec<f64> = present.iter().map(|&i| cols[0][i]).collect();
    let mut out = vec![f64::NAN; n];
    if x.is_empty() { return Ok(out); }
    let alpha = 1. / period as f64;
    let positive = |x: f64| if x.is_nan() { f64::NAN } else { x.max(0.) };
    let mut result = match kind {
        "ema" => {
            let mut values = if period == 1 { x.clone() }
                             else { finite_smoothing(&x, period, 2. / (period + 1) as f64, period as f64, stored, precision) };
            if !available { values.iter_mut().take(period - 1).for_each(|v| *v = f64::NAN); }
            values
        }
        "atr" => {
            let high: Vec<f64> = present.iter().map(|&i| cols[2][i]).collect();
            let low: Vec<f64> = present.iter().map(|&i| cols[3][i]).collect();
            let tr: Vec<f64> = (0..x.len()).map(|i| {
                let prev = x[if i == 0 { 0 } else { i - 1 }];
                let parts = [high[i] - low[i], (high[i] - prev).abs(), (low[i] - prev).abs()];
                if parts.iter().any(|v| v.is_nan()) { f64::NAN }
                else { parts.into_iter().fold(f64::NEG_INFINITY, f64::max) }
            }).collect();
            let mut values = finite_smoothing(&tr, period, alpha, 2. * period as f64, stored, precision);
            let weights = if stored { None } else { precision_weights(period, alpha, 2. * period as f64, false, precision) };
            if let Some(weights) = weights {
                for row in weights.len() - 1..x.len() {
                    let start = row + 1 - weights.len();
                    values[row] += weights[0] * (high[start] - low[start] - tr[start]);
                }
            }
            // ATR(n) needs n true ranges, and the first bar has no prior close (stored and inline alike)
            let skip = 1.max(period);
            if !available { values.iter_mut().take(skip).for_each(|v| *v = f64::NAN); }
            values
        }
        "rsi" | "rsif" => {
            let changes: Vec<f64> = (0..x.len()).map(|i| x[i] - x[if i == 0 { 0 } else { i - 1 }]).collect();
            let gains: Vec<f64> = changes.iter().map(|&v| positive(v)).collect();
            let losses: Vec<f64> = changes.iter().map(|&v| positive(-v)).collect();
            let mut gain = seeded_smoothing(&gains, 1, alpha);
            let mut loss = seeded_smoothing(&losses, 1, alpha);
            let weights = if stored { None } else { precision_weights(period, alpha, 2. * period as f64, true, precision) };
            if let Some(weights) = weights {
                // The first close of a reset window contributes no change.
                convolve_into(&mut gain, &gains, &weights, weights.len());
                convolve_into(&mut loss, &losses, &weights, weights.len());
            }
            // Zero loss: 100 with gains (Wilder; native RealTest's 0 is a bug); flat stays 0.
            let zero = if kind == "rsif" && stored { 100. } else { 0. };
            let mut values: Vec<f64> = gain.iter().zip(loss).map(|(&g, l)|
                if l == 0. { if g > 0. { 100. } else { zero } } else { 100. * g / (g + l) }).collect();
            let skip = if kind == "rsi" { period } else if stored { period - 1 } else { 0 };
            values.iter_mut().take(skip).for_each(|v| *v = f64::NAN);
            values
        }
        "adx" => {
            let high: Vec<f64> = present.iter().map(|&i| cols[2][i]).collect();
            let low: Vec<f64> = present.iter().map(|&i| cols[3][i]).collect();
            let size = precision_weights(period, alpha, 3. * period as f64, false, precision)
                .map_or(x.len() + 1, |w| w.len());
            native_adx(&high, &low, period, stored, size)
        }
        _ => unreachable!(),
    };
    for (i, value) in present.into_iter().zip(result.drain(..)) { out[i] = value; }
    Ok(out)
}

fn int_arg(consts: &[Option<f64>], k: usize, name: &str) -> Result<usize, String> {
    match consts.get(k).copied().flatten() {
        Some(v) if v.is_finite() && v >= 1.0 && v.fract() == 0.0 && v < usize::MAX as f64 => Ok(v as usize),
        _ => Err(format!("{name}: length argument {} must be a positive whole constant; formula lengths are unsupported", k + 1)),
    }
}

/// Prefix sums/counts: skip NaNs in partial windows; full windows require every value.
fn rolling(x: &[f64], w: usize, available: bool, mean: bool) -> Vec<f64> {
    if w == 1 { return x.to_vec(); }
    let n = x.len();
    let mut sums = vec![0.; n + 1];
    let mut counts = vec![0usize; n + 1];
    for i in 0..n {
        sums[i + 1] = sums[i] + if x[i].is_nan() { 0. } else { x[i] };
        counts[i + 1] = counts[i] + usize::from(!x[i].is_nan());
    }
    (0..n).map(|i| {
        let start = (i + 1).saturating_sub(w);
        let count = counts[i + 1] - counts[start];
        if count > 0 && (available || count == w) {
            (sums[i + 1] - sums[start]) / if mean { count as f64 } else { 1. }
        } else { f64::NAN }
    }).collect()
}

/// shared_indicators._roll_std_2d (a strict Library call's f64 post-process): population standard deviation from
/// running sums of the non-missing values in the window; a full window, or at least two values with available bars;
/// a one-bar window is missing.
fn population_std(x: &[f64], w: usize, available: bool) -> Vec<f64> {
    let n = x.len();
    let (mut sum, mut square, mut count) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0usize; n + 1]);
    for i in 0..n {
        let v = if x[i].is_nan() { 0.0 } else { x[i] };
        sum[i + 1] = sum[i] + v;
        square[i + 1] = square[i] + v * v;
        count[i + 1] = count[i] + usize::from(!x[i].is_nan());
    }
    (0..n).map(|i| {
        let a = (i + 1).saturating_sub(w);
        let cnt = count[i + 1] - count[a];
        if w <= 1 || !(cnt == w || (available && cnt >= 2)) { return f64::NAN; }
        let (s, s2) = if i + 1 > w { (sum[i + 1] - sum[a], square[i + 1] - square[a]) } else { (sum[i + 1], square[i + 1]) };
        let mean = s / cnt as f64;
        let var = s2 / cnt as f64 - mean * mean;
        (if var > 0.0 { var } else { 0.0 }).sqrt()
    }).collect()
}

/// indicators_v2.stddev_2d (the prepared indicator): bottleneck move_std (ddof 0, min_count 2 with available bars,
/// else the window), statement for statement. Its phases follow the dense grid row, which is `first_row + k` for
/// slice row k (the rows before hold NaN). A one-bar window is 0 on every row.
fn move_std(x: &[f64], w: usize, available: bool, first_row: usize) -> Vec<f64> {
    if w <= 1 { return vec![0.0; x.len()]; }
    let min_count = if available { 2 } else { w };
    let (mut amean, mut assqdm, mut count) = (0.0f64, 0.0f64, 0usize);
    // Set when the grid leaves the first window; a slice starting later found no values there.
    let mut count_inv = 1.0 / 0.0;
    let mut out = Vec::with_capacity(x.len());
    for (k, &ai) in x.iter().enumerate() {
        let index = first_row + k;
        if index < w {
            if !ai.is_nan() {
                count += 1;
                let delta = ai - amean;
                amean += delta / count as f64;
                assqdm += delta * (ai - amean);
            }
            if index + 1 < min_count { out.push(f64::NAN); continue; }
            out.push(if count >= min_count {
                if assqdm < 0.0 { assqdm = 0.0; }
                (assqdm / count as f64).sqrt()
            } else { f64::NAN });
            continue;
        }
        if index == w { count_inv = 1.0 / count as f64; }
        let aold = if k >= w { x[k - w] } else { f64::NAN };
        if !ai.is_nan() {
            if !aold.is_nan() {
                let delta = ai - aold;
                let aold = aold - amean;
                amean += delta * count_inv;
                let ai = ai - amean;
                assqdm += (ai + aold) * delta;
            } else {
                count += 1;
                count_inv = 1.0 / count as f64;
                let delta = ai - amean;
                amean += delta * count_inv;
                assqdm += delta * (ai - amean);
            }
        } else if !aold.is_nan() {
            count -= 1;
            count_inv = 1.0 / count as f64;
            if count > 0 {
                let delta = aold - amean;
                amean -= delta * count_inv;
                assqdm -= delta * (aold - amean);
            } else {
                amean = 0.0;
                assqdm = 0.0;
            }
        }
        out.push(if count >= min_count {
            if assqdm < 0.0 { assqdm = 0.0; }
            (assqdm * count_inv).sqrt()
        } else { f64::NAN });
    }
    out
}

/// Bottleneck 1.6 move_sum / move_mean (indicators_v2.sma_2d and roll_sum_2d), statement for statement: the window
/// sum is a running `asum += ai - aold`, NaN skipped; a value once `min_count` values are in the window. The mean
/// divides by the count in the first window (`asum / count`) and multiplies by `1.0 / count` after it. Its phases
/// follow the dense grid row, `first_row + k` for slice row k (the rows before hold NaN), as move_std's do.
fn bn_move(x: &[f64], w: usize, available: bool, first_row: usize, mean: bool) -> Vec<f64> {
    let min_count = if available { 1 } else { w };
    let (mut asum, mut count) = (0.0f64, 0usize);
    let mut out = Vec::with_capacity(x.len());
    for (k, &ai) in x.iter().enumerate() {
        let index = first_row + k;
        if index < w {
            if !ai.is_nan() { asum += ai; count += 1; }
            out.push(if count >= min_count { if mean { asum / count as f64 } else { asum } } else { f64::NAN });
            continue;
        }
        let aold = if k >= w { x[k - w] } else { f64::NAN };
        if !ai.is_nan() {
            if !aold.is_nan() { asum += ai - aold; } else { asum += ai; count += 1; }
        } else if !aold.is_nan() {
            asum -= aold;
            count -= 1;
        }
        out.push(if count >= min_count { if mean { asum * (1.0 / count as f64) } else { asum } } else { f64::NAN });
    }
    out
}

fn extrema(x: &[f64], w: usize, available: bool, highest: bool, finite_only: bool) -> Vec<f64> {
    if w == 1 { return x.to_vec(); }
    // Blocks of `w` rows: a running extreme forward from each block's start (`cur_prefix`) and backward from the
    // previous block's end (`prev_suffix`, length `w` so it stays in L1 cache); a window is one block's suffix plus
    // the next one's prefix. Picks the latest of equal extremes, bitwise identical to the monotonic queue.
    let n = x.len();
    if !available && w > n { return vec![f64::NAN; n]; } // the window never fills
    let valid = |v: f64| if finite_only { v.is_finite() } else { !v.is_nan() };
    let weakest = if highest { f64::NEG_INFINITY } else { f64::INFINITY };
    let val = |v: f64| if valid(v) { v } else { weakest };
    let at_least = |a: f64, b: f64| if highest { a >= b } else { a <= b };
    let beats = |a: f64, b: f64| if highest { a > b } else { a < b };
    let mut out = vec![f64::NAN; n];
    let mut prev_suffix = if n > w { vec![0.0; w] } else { Vec::new() };
    let mut count = 0usize;
    for start in (0..n).step_by(w) {
        let end = (start + w).min(n);
        let mut cur_prefix = weakest;
        for i in start..end {
            let xi = x[i];
            let ok = valid(xi);
            count += usize::from(ok);
            if i >= w { count -= usize::from(valid(x[i - w])); }
            let vi = if ok { xi } else { weakest };
            if i == start || at_least(vi, cur_prefix) { cur_prefix = vi; }
            if count > 0 && (available || count == w) {
                out[i] = if start == 0 || i + 1 == start + w {
                    cur_prefix
                } else {
                    let earlier = prev_suffix[i - start + 1];
                    if at_least(cur_prefix, earlier) { cur_prefix } else { earlier }
                };
            }
        }
        if end < n {
            let mut best = val(x[end - 1]);
            prev_suffix[w - 1] = best;
            for k in (0..w - 1).rev() {
                let vk = val(x[start + k]);
                if beats(vk, best) { best = vk; }
                prev_suffix[k] = best;
            }
        }
    }
    out
}

/// shared_indicators._ema_kernel (D16): the running mean of the first `w` values, then the recursion; a NaN bar
/// carries the previous value.
fn ema(x: &[f64], w: usize) -> Vec<f64> {
    if w == 1 { return x.to_vec(); }
    let alpha = 2.0 / (w as f64 + 1.0);
    let (mut count, mut total, mut prev) = (0usize, 0.0, f64::NAN);
    x.iter().map(|&v| {
        if !v.is_nan() {
            if count < w { total += v; count += 1; prev = total / count as f64; }
            else { prev = alpha * v + (1.0 - alpha) * prev; }
        }
        prev
    }).collect()
}

/// Wilder stream: indicator seeds count non-NaN values, then carry through gaps.
fn rma(x: &[f64], w: usize, available: bool) -> Vec<f64> {
    if w == 1 { return x.to_vec(); }
    let (mut sum, mut count, mut previous) = (0., 0usize, f64::NAN);
    x.iter().map(|&v| {
        if count >= w {
            if !v.is_nan() { previous = (previous * (w - 1) as f64 + v) / w as f64; }
            previous
        } else {
            if !v.is_nan() { sum += v; count += 1; }
            if count > 0 && (available || count >= w) { previous = sum / count as f64; }
            previous
        }
    }).collect()
}

/// Library RSI's shared smoother seeds over physical *rows* from the first value.
fn library_rma(x: &[f64], w: usize, available: bool) -> Vec<f64> {
    if w == 1 { return x.to_vec(); }
    let mut out = vec![f64::NAN; x.len()];
    let Some(first) = x.iter().position(|v| !v.is_nan()) else { return out; };
    let end = (first + w).min(x.len());
    if !available && first + w > x.len() { return out; }
    let (mut sum, mut count) = (0., 0usize);
    for i in first..end {
        if !x[i].is_nan() { sum += x[i]; count += 1; }
        if available || i + 1 == end { out[i] = sum / count as f64; }
    }
    let mut previous = out[end - 1];
    for i in end..x.len() {
        if !x[i].is_nan() { previous = (previous * (w - 1) as f64 + x[i]) / w as f64; }
        out[i] = previous;
    }
    out
}

fn rsi(x: &[f64], w: usize, options: FunctionOptions) -> Vec<f64> {
    let (mut gain, mut loss) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
    let mut previous = f64::NAN;
    for &v in x {
        if v.is_nan() { gain.push(f64::NAN); loss.push(f64::NAN); }
        else {
            let delta = if previous.is_nan() { 0. } else { v - previous };
            gain.push(if delta > 0. { delta } else { 0. });
            loss.push(if delta < 0. { -delta } else { 0. });
            previous = v;
        }
    }
    let smooth = |x: &[f64]| if options.precomputed { rma(x, w, false) } else { library_rma(x, w, options.available) };
    smooth(&gain).iter().zip(smooth(&loss)).map(|(&g, l)| {
        if g == 0. && l == 0. { 50. }
        else if l == 0. { 100. }
        else { 100. - 100. / (1. + g / l) }
    }).collect()
}

fn true_range(h: &[f64], l: &[f64], c: &[f64], fallback: bool) -> Vec<f64> {
    (0..c.len()).map(|i| {
        let prev = if i == 0 { f64::NAN } else { c[i - 1] };
        if fallback && !prev.is_finite() { h[i] - l[i] }
        else if h[i].is_nan() || l[i].is_nan() || prev.is_nan() { f64::NAN }
        else { (h[i] - l[i]).max((h[i] - prev).abs().max((l[i] - prev).abs())) }
    }).collect()
}

fn adx(h: &[f64], l: &[f64], c: &[f64], w: usize, options: FunctionOptions) -> Vec<f64> {
    adx_parts(h, l, c, w, options).0
}

/// indicators_v2._adx_rows_kernel: ADX and its DI+ / DI- outputs (pdi_n / mdi_n), each in the output dtype.
fn adx_parts(h: &[f64], l: &[f64], c: &[f64], w: usize, options: FunctionOptions) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut tr = true_range(h, l, c, options.realtest_seed);
    let (mut plus, mut minus) = (vec![f64::NAN; c.len()], vec![f64::NAN; c.len()]);
    for i in 0..c.len() {
        let ph = if i == 0 { f64::NAN } else { h[i - 1] };
        let pl = if i == 0 { f64::NAN } else { l[i - 1] };
        if h[i].is_finite() && l[i].is_finite() && (!options.realtest_seed || (ph.is_finite() && pl.is_finite())) {
            let up = h[i] - ph;
            let down = pl - l[i];
            plus[i] = if up > down && up > 0. { up } else { 0. };
            minus[i] = if down > up && down > 0. { down } else { 0. };
        }
    }
    for x in [&mut tr, &mut plus, &mut minus] {
        x.iter_mut().for_each(|v| *v = options.precision(*v));
        *x = rma(x, w, options.available);
        x.iter_mut().for_each(|v| *v = options.precision(*v));
    }
    let (mut pdi, mut mdi) = (vec![f64::NAN; c.len()], vec![f64::NAN; c.len()]);
    let dx: Vec<f64> = (0..c.len()).map(|i| {
        let dp = 100. * (plus[i] / tr[i]);
        let dm = 100. * (minus[i] / tr[i]);
        pdi[i] = options.precision(dp);
        mdi[i] = options.precision(dm);
        options.precision(100. * (dp - dm).abs() / (dp + dm))
    }).collect();
    (rma(&dx, w, options.available), pdi, mdi)
}

fn percentrank(x: &[f64], w: usize, native: bool, available: bool) -> Vec<f64> {
    // The window is the last `w` pushed values (native PercentRank pushes every bar, ordinary PercentRank skips NaN
    // bars), kept in a ring of `w` slots; a value's rank is a plain count of the window's values at or below it.
    // Only native PercentRank pushes a NaN, and any non-finite in its window -> NaN. A window longer than the input
    // never wraps, so the ring needs at most one slot per input row.
    let mut ring = vec![0.0f64; w.min(x.len())];
    let (mut head, mut count, mut nonfinite) = (0usize, 0usize, 0usize);
    x.iter().map(|&v| {
        if !native && v.is_nan() { return f64::NAN; }
        if !v.is_finite() { nonfinite += 1; }
        if count < w {
            ring[count] = v;
            count += 1;
        } else {
            let old = ring[head];
            ring[head] = v;
            head += 1;
            if head == w { head = 0; }
            if !old.is_finite() { nonfinite -= 1; }
        }
        if (native && nonfinite > 0) || (!available && count < w) { return f64::NAN; }
        let below: usize = ring[..count].iter().map(|&y| usize::from(y <= v)).sum();
        // rt_percentrank: 100 * (count - rank) / (count - 1) (realtest_indicators.py); PercentRank:
        // 100.0 / (window - 1) * (window - rank) (indicators_v2._percentrank_kernel)
        if count == 1 { if native { 1. } else { 100. } }
        else if native { 100. * (below - 1) as f64 / (count - 1) as f64 }
        else { 100. / (count - 1) as f64 * (below - 1) as f64 }
    }).collect()
}

/// indicators_v2.cci_2d: typical price ((H + L) + C) / 3 in the output dtype, its Bottleneck SMA (sma_2d), the mean
/// absolute deviation of each window's values from that SMA summed in row order (_mean_abs_dev_2d_numba, float64),
/// then (tp - sma) / (0.015 * mad), the difference in the output dtype. Window starts follow the dense grid row
/// (`first_row + k`), as the SMA's phases do.
fn cci(h: &[f64], l: &[f64], c: &[f64], w: usize, options: FunctionOptions, first_row: usize) -> Vec<f64> {
    let available = options.available;
    let tp: Vec<f64> = (0..c.len()).map(|i| options.precision((h[i] + l[i] + c[i]) / 3.)).collect();
    let means = if w > 1 { bn_move(&tp, w, available, first_row, true) } else { tp.clone() };
    (0..c.len()).map(|i| {
        let mean = options.precision(means[i]);
        let start = (first_row + i + 1) as isize - w as isize;
        if mean.is_nan() || (start < 0 && !available) { return f64::NAN; }
        let (mut total, mut count) = (0.0f64, 0usize);
        for &x in &tp[(i + 1).saturating_sub(w)..=i] {
            if !x.is_nan() { total += (x - mean).abs(); count += 1; }
        }
        if count == 0 { return f64::NAN; }
        let mad = total / count as f64;
        if mad == 0. { 0. } else { options.precision(tp[i] - mean) / (0.015 * mad) }
    }).collect()
}

// ---- Prepared indicator families (gap batch B). Each is the base-clock matrix Python builds for the indicator's
// name (compute_indicators -> IndicatorCacheV2, or its SharedIndicatorCache fallback), stored as float32.

/// Prepared families ported from IndicatorCacheV2 / SharedIndicatorCache, with their source/length arity.
pub fn prepared_family(name: &str) -> bool {
    matches!(name, "hvol" | "natr" | "slope" | "linreg" | "rsquared" | "stderr" | "correl" | "dctop" | "dcbot"
             | "dcmid" | "macd" | "macds" | "macdh" | "median" | "pdi" | "mdi" | "sincehigh" | "sincelow" | "ker")
}

fn f32_round(x: f64) -> f64 { x as f32 as f64 }

/// Absolute net change divided by the path over `w` completed changes. A flat or missing window is undefined.
fn kaufman_efficiency_ratio(close: &[f64], w: usize) -> Vec<f64> {
    let mut changes = vec![f64::NAN; close.len()];
    for (target, pair) in changes.iter_mut().skip(1).zip(close.windows(2)) {
        *target = (pair[1] - pair[0]).abs();
    }
    let path = bn_move(&changes, w, false, 0, false);
    let mut out = vec![f64::NAN; close.len()];
    for i in w..close.len() {
        if path[i] > 0.0 {
            out[i] = f32_round((close[i] - close[i - w]).abs() / path[i]);
        }
    }
    out
}

fn numpy_sum(values: &[f64]) -> f64 { crate::engine::numpy_sum(values) }

/// shared_indicators._on_own_bars: the kernel runs on the rows where every input is present and the result is
/// scattered back; the other rows stay missing.
fn on_own_bars(inputs: &[&[f64]], kernel: impl Fn(&[Vec<f64>]) -> Result<Vec<f64>, String>) -> Result<Vec<f64>, String> {
    let n = inputs[0].len();
    let rows: Vec<usize> = (0..n).filter(|&i| inputs.iter().all(|x| !x[i].is_nan())).collect();
    let mut out = vec![f64::NAN; n];
    if rows.is_empty() { return Ok(out); }
    let compact: Vec<Vec<f64>> = inputs.iter().map(|x| rows.iter().map(|&i| x[i]).collect()).collect();
    for (&i, v) in rows.iter().zip(kernel(&compact)?) { out[i] = v; }
    Ok(out)
}

/// The regression kernels of shared_indicators (_slope_2d, _linreg_2d, _rsquared_2d, _stderr_2d) on gap-free
/// input: numpy pairwise sums over each window of `w` values against x = 0..w-1.
fn regression(kind: &str, y: &[f64], w: usize) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![f64::NAN; n];
    if w < 2 || (kind == "stderr" && w < 3) { return out; }
    let x: Vec<f64> = (0..w).map(|k| k as f64).collect();
    let x_mean = numpy_sum(&x) / w as f64;
    let x_dev: Vec<f64> = x.iter().map(|&v| v - x_mean).collect();
    let x_var = numpy_sum(&x_dev.iter().map(|&d| d * d).collect::<Vec<_>>());
    if matches!(kind, "rsquared" | "stderr") && x_var <= 0.0 { return out; }
    let x_std = x_var.sqrt();
    let mut work = vec![0.0; w];
    for i in w.saturating_sub(1)..n {
        let window = &y[i + 1 - w..=i];
        if window.iter().any(|v| v.is_nan()) { continue; }
        let y_mean = numpy_sum(window) / w as f64;
        for k in 0..w { work[k] = x_dev[k] * (window[k] - y_mean); }
        let cov = numpy_sum(&work);
        out[i] = match kind {
            "slope" | "linreg" => {
                let slope = if x_var > 0.0 { cov / x_var } else { 0.0 };
                if kind == "slope" { slope } else { (y_mean - slope * x_mean) + slope * (w - 1) as f64 }
            }
            "rsquared" => {
                for k in 0..w { let d = window[k] - y_mean; work[k] = d * d; }
                let y_var = numpy_sum(&work);
                if y_var <= 0.0 { continue; }
                for k in 0..w { work[k] = x_dev[k] * (window[k] - y_mean); }
                let corr = numpy_sum(&work) / (x_std * y_var.sqrt());
                corr * corr
            }
            _ => {
                let slope = cov / x_var;
                let intercept = y_mean - slope * x_mean;
                for k in 0..w { let r = window[k] - (intercept + slope * x[k]); work[k] = r * r; }
                (numpy_sum(&work) / (w - 2) as f64).sqrt()
            }
        };
    }
    out
}

/// shared_indicators._correl_2d on gap-free input: Pearson correlation of each window; a flat window is missing.
fn correl(a: &[f64], b: &[f64], w: usize) -> Vec<f64> {
    let n = a.len();
    let mut out = vec![f64::NAN; n];
    if w < 2 { return out; }
    let (mut xy, mut xx, mut yy) = (vec![0.0; w], vec![0.0; w], vec![0.0; w]);
    for i in w.saturating_sub(1)..n {
        let (x, y) = (&a[i + 1 - w..=i], &b[i + 1 - w..=i]);
        let (x_mean, y_mean) = (numpy_sum(x) / w as f64, numpy_sum(y) / w as f64);
        for k in 0..w {
            let (dx, dy) = (x[k] - x_mean, y[k] - y_mean);
            xy[k] = dx * dy; xx[k] = dx * dx; yy[k] = dy * dy;
        }
        let (std_x, std_y) = (numpy_sum(&xx).sqrt(), numpy_sum(&yy).sqrt());
        if std_x > 0.0 && std_y > 0.0 { out[i] = numpy_sum(&xy) / (std_x * std_y); }
    }
    out
}

/// Bottleneck 1.6 move_std (ddof 0): Welford's running mean and squared deviations, NaN skipped, a value once
/// `min_count` values are in the window. Used by indicators_v2.stddev_2d (HVOL's volatility of log returns).
fn bottleneck_move_std(a: &[f64], window: usize, min_count: usize) -> Vec<f64> {
    let n = a.len();
    let mut y = vec![f64::NAN; n];
    let (mut amean, mut assqdm, mut count) = (0.0f64, 0.0f64, 0usize);
    for i in 0..window.min(n) {
        let ai = a[i];
        if !ai.is_nan() {
            count += 1;
            let delta = ai - amean;
            amean += delta / count as f64;
            assqdm += delta * (ai - amean);
        }
        if i + 1 >= min_count && count >= min_count {
            if assqdm < 0.0 { assqdm = 0.0; }
            y[i] = (assqdm / count as f64).sqrt();
        }
    }
    let mut count_inv = 1.0 / count as f64;
    for i in window..n {
        let (mut ai, mut aold) = (a[i], a[i - window]);
        if !ai.is_nan() {
            if !aold.is_nan() {
                let delta = ai - aold;
                aold -= amean;
                amean += delta * count_inv;
                ai -= amean;
                assqdm += (ai + aold) * delta;
            } else {
                count += 1;
                count_inv = 1.0 / count as f64;
                let delta = ai - amean;
                amean += delta * count_inv;
                assqdm += delta * (ai - amean);
            }
        } else if !aold.is_nan() {
            count -= 1;
            count_inv = 1.0 / count as f64;
            if count > 0 {
                let delta = aold - amean;
                amean -= delta * count_inv;
                assqdm -= delta * (aold - amean);
            } else { amean = 0.0; assqdm = 0.0; }
        }
        if count >= min_count {
            if assqdm < 0.0 { assqdm = 0.0; }
            y[i] = (assqdm * count_inv).sqrt();
        }
    }
    y
}

/// indicators_v2.hvol_2d: float32 log returns of consecutive rows, Bottleneck's rolling population std
/// (indicators_v2.stddev_2d), times sqrt(252) * 100, all stored and scaled in float32.
fn hvol(c: &[f64], w: usize, available: bool) -> Vec<f64> {
    let n = c.len();
    if w <= 1 { return vec![0.0; n]; }
    // A symbol with one bar has no return ([PY] hvol_2d on the dense column: no finite return, missing)
    if n <= 1 || (w > n && !available) { return vec![f64::NAN; n]; }
    let returns: Vec<f64> = (0..n).map(|i| if i == 0 { f64::NAN } else { f32_round((c[i] / c[i - 1]).ln()) }).collect();
    let window = w.min(n);
    let min_count = if available { 2 } else { window };
    let scale = (252.0f64.sqrt() * 100.0) as f32;
    bottleneck_move_std(&returns, window, min_count).into_iter()
        .map(|sd| ((sd as f32) * scale) as f64).collect()
}

/// indicators_v2.natr_2d: pandas-ta-classic NATR (100 / close * ATR, ATR = pandas-ta EMA of its true range: an
/// SMA seed of the first `w` values, then pandas' ewm(span=w, adjust=False)), float32, non-finite -> missing.
fn natr(h: &[f64], l: &[f64], c: &[f64], w: usize, first_row: usize) -> Vec<f64> {
    let n = c.len();
    let mut out = vec![f64::NAN; n];
    if n < w { return out; }  // verify_series: shorter than the length
    let mut range: Vec<f64> = (0..n).map(|i| h[i] - l[i]).collect();
    if range.iter().any(|&v| v == 0.0) { range.iter_mut().for_each(|v| *v += f64::EPSILON); }  // non_zero_range
    let mut tr: Vec<f64> = (0..n).map(|i| {
        let prev = if i == 0 { f64::NAN } else { c[i - 1] };
        [range[i].abs(), (h[i] - prev).abs(), (prev - l[i]).abs()].into_iter()
            .fold(f64::NAN, |m, v| if v.is_nan() { m } else if m.is_nan() || v > m { v } else { m })
    }).collect();
    // pandas-ta blanks only the dense grid's first row: a late lister's first bar keeps its high-low range
    if n > 0 && first_row == 0 { tr[0] = f64::NAN; }
    let Some(first) = tr.iter().position(|v| !v.is_nan()) else { return out; };
    if first + w > n { return out; }  // pandas-ta raises IndexError: no value
    let seed: Vec<f64> = tr[first..first + w].iter().copied().filter(|v| !v.is_nan()).collect();
    let seed = seed.iter().fold(0.0, |s, &v| s + v) / seed.len() as f64;
    tr[..first + w - 1].iter_mut().for_each(|v| *v = f64::NAN);
    tr[first + w - 1] = seed;
    // pandas ewm(span=w, adjust=False).mean(), ignore_na=False
    let com = (w as f64 - 1.0) / 2.0;
    let alpha = 1.0 / (1.0 + com);
    let (old_wt_factor, new_wt) = (1.0 - alpha, alpha);
    let mut weighted = tr[0];
    let mut old_wt = 1.0;
    let mut atr = vec![f64::NAN; n];
    atr[0] = weighted;
    for i in 1..n {
        let cur = tr[i];
        let observed = !cur.is_nan();
        if !weighted.is_nan() {
            old_wt *= old_wt_factor;
            if observed {
                if weighted != cur {
                    weighted = old_wt * weighted + new_wt * cur;
                    weighted /= old_wt + new_wt;
                }
                old_wt = 1.0;
            }
        } else if observed {
            weighted = cur;
        }
        atr[i] = weighted;
    }
    for i in 0..n {
        let v = f32_round((100.0 / c[i]) * atr[i]);
        out[i] = if v.is_finite() { v } else { f64::NAN };
    }
    out
}

/// indicators_v2.roll_median_2d: Bottleneck move_median over each symbol's own bars. RealTest's rule (guide: Median,
/// UseAvailableBars): missing until the symbol has `w` own bars; with available bars the median of the bars so far.
fn median(x: &[f64], w: usize, available: bool) -> Result<Vec<f64>, String> {
    if w <= 1 { return Ok(x.iter().map(|&v| f32_round(v)).collect()); }
    on_own_bars(&[x], |cols| {
        let x = &cols[0];
        let mut sorted: Vec<f64> = Vec::with_capacity(w.min(x.len()) + 1);
        Ok((0..x.len()).map(|i| {
            sorted.insert(sorted.partition_point(|y| *y < x[i]), x[i]);
            if i >= w { sorted.remove(sorted.partition_point(|y| *y < x[i - w])); }
            if !available && sorted.len() < w { return f64::NAN; }
            let m = sorted.len() / 2;
            f32_round(if sorted.len() % 2 == 1 { sorted[m] } else { (sorted[m - 1] + sorted[m]) / 2.0 })
        }).collect())
    })
}

/// shared_indicators._bars_since_high_2d / _bars_since_low_2d: rows since the last occurrence of the window's
/// extreme over the trailing `w` rows (union calendar), missing when the window has no value.
fn bars_since(x: &[f64], w: usize, high: bool) -> Vec<f64> {
    (0..x.len()).map(|i| {
        let window = &x[(i + 1).saturating_sub(w)..=i];
        let extreme = window.iter().copied().filter(|v| !v.is_nan())
            .fold(f64::NAN, |m, v| if m.is_nan() || (high && v > m) || (!high && v < m) { v } else { m });
        if extreme.is_nan() { return f64::NAN; }
        (window.len() - 1 - window.iter().rposition(|&v| v == extreme).unwrap()) as f64
    }).collect()
}

/// IndicatorCacheV2 MACD family: float32 EMAs (shared _ema_kernel) of C; the signal EMA reads the MACD only on
/// the symbol's own bars (_missing_like); differences in float32.
fn macd_family(name: &str, c: &[f64], lengths: &[usize]) -> Vec<f64> {
    let ema32 = |x: &[f64], w: usize| -> Vec<f64> { ema(x, w).into_iter().map(f32_round).collect() };
    let fast = ema32(c, lengths[0]);
    let slow = ema32(c, lengths[1]);
    let macd: Vec<f64> = fast.iter().zip(&slow).map(|(&a, &b)| f32_round(a - b)).collect();
    if name == "macd" { return macd; }
    let masked: Vec<f64> = c.iter().zip(&macd).map(|(&p, &m)| if p.is_nan() { f64::NAN } else { m }).collect();
    let signal = ema32(&masked, lengths[2]);
    if name == "macds" { return signal; }
    macd.iter().zip(&signal).map(|(&a, &b)| f32_round(a - b)).collect()
}

fn prepared(name: &str, cols: &[&[f64]], consts: &[Option<f64>], options: FunctionOptions, first_row: usize) -> Result<Vec<f64>, String> {
    let (sources, lengths) = match name {
        "natr" | "pdi" | "mdi" => (3, 1),
        "correl" => (2, 1),
        "macd" => (1, 2),
        "macds" | "macdh" => (1, 3),
        "dctop" | "dcbot" | "dcmid" => (2, 1),
        _ => (1, 1),
    };
    if cols.len() != sources + lengths { return Err(format!("{name}: {sources} sources and {lengths} lengths expected")); }
    let lengths: Vec<usize> = (sources..sources + lengths).map(|k| int_arg(consts, k, name)).collect::<Result<_, _>>()?;
    let w = lengths[0];
    let x = cols[0];
    let f32_all = |v: Vec<f64>| -> Vec<f64> { v.into_iter().map(f32_round).collect() };
    Ok(match name {
        "ker" => kaufman_efficiency_ratio(x, w),
        "hvol" => hvol(x, w, options.available),
        "natr" => natr(cols[0], cols[1], cols[2], w, first_row),
        "pdi" | "mdi" => {
            let (_, pdi, mdi) = adx_parts(cols[0], cols[1], cols[2], w, options);
            if name == "pdi" { pdi } else { mdi }
        }
        "slope" | "linreg" | "rsquared" | "stderr" => f32_all(on_own_bars(&[x], |c| Ok(regression(name, &c[0], w)))?),
        "correl" => f32_all(on_own_bars(&[cols[0], cols[1]], |c| Ok(correl(&c[0], &c[1], w)))?),
        "dctop" | "dcbot" | "dcmid" => {
            // pandas rolling max(H) / min(L) with min_periods = w, mid = 0.5 * (lower + upper)
            let upper = extrema(cols[0], w, false, true, false);
            let lower = extrema(cols[1], w, false, false, false);
            (0..x.len()).map(|i| f32_round(match name {
                "dctop" => upper[i], "dcbot" => lower[i], _ => 0.5 * (lower[i] + upper[i]),
            })).collect()
        }
        "macd" | "macds" | "macdh" => macd_family(name, x, &lengths),
        "median" => median(x, w, options.available)?,
        "sincehigh" | "sincelow" => bars_since(x, w, name == "sincehigh"),
        _ => return Err(format!("function {name} is not implemented")),
    })
}

/// `first_row` is the test grid row of the slice's first bar (it matters to StdDev, Sum, MA, CCI and NATR).
pub fn call(name: &str, cols: &[&[f64]], consts: &[Option<f64>], n: usize,
            options: FunctionOptions, first_row: usize) -> Result<Vec<f64>, String> {

    if crate::window::known(name) {
        return crate::window::column(name, cols, consts, n, first_row, options.available, options.runtime_window);
    }
    if prepared_family(name) {
        return prepared(name, cols, consts, options, first_row);
    }
    if name.starts_with("rt_inline_") || name.starts_with("rt_stored_") {
        return native_window(name, cols, consts, n);
    }
    if matches!(name, "bbtop" | "bbbot") {
        let w = int_arg(consts, 1, name)?;
        let k = consts.get(2).copied().flatten().ok_or("BBTop/BBBot require a constant multiplier")?;
        let x = cols[0];
        if options.float64 {
            // indicators_v2 "bb" in float64 (a clock or producer): sma_2d + k * stddev_2d (Bottleneck move_mean and
            // move_std, min_count 1 and 2 with available bars, else the window), in float64.
            if w <= 1 { return Ok(x.to_vec()); }
            let mid = bn_move(x, w, options.available, first_row, true);
            let sd = move_std(x, w, options.available, first_row);
            return Ok(mid.iter().zip(sd).map(|(&m, s)| if name == "bbtop" { m + k * s } else { m - k * s }).collect());
        }
        let mean = rolling(x, w, options.available, true);
        let (mut sum, mut square, mut count) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0usize; n + 1]);
        for i in 0..n {
            let v = if x[i].is_nan() { 0.0 } else { x[i] };
            sum[i + 1] = sum[i] + v;
            square[i + 1] = square[i] + v * v;
            count[i + 1] = count[i] + (!x[i].is_nan()) as usize;
        }
        // shared_indicators.py:2081-2110: population variance, then cache dtype before band arithmetic.
        return Ok((0..n).map(|i| {
            let a = (i + 1).saturating_sub(w);
            let cnt = count[i + 1] - count[a];
            if w <= 1 || n < w || !(cnt == w || (options.available && cnt >= 2)) { return f64::NAN; }
            let avg = (sum[i + 1] - sum[a]) / cnt as f64;
            let var = (square[i + 1] - square[a]) / cnt as f64 - avg * avg;
            let sd = var.max(0.0).sqrt() as f32;
            let mid = mean[i] as f32;
            if name == "bbtop" { (mid + sd * k as f32) as f64 } else { (mid - sd * k as f32) as f64 }
        }).collect());
    }
    if name == "rt_percentrankn" {
        let w = int_arg(consts, 2, name)?;
        let p = consts.get(1).copied().flatten().ok_or("PercentRankN requires a constant percentile")?;
        let mut out = vec![f64::NAN; n];
        if !p.is_finite() || !(0.0..=100.0).contains(&p) { return Ok(out); }
        let k = (p * (w - 1) as f64 / 100.0).floor() as usize;
        let mut history = VecDeque::new();
        // rt_funcs.py:10-37: skip missing physical bars, require a full finite operand window, no interpolation.
        for i in 0..n {
            if !crate::own::is_bar(cols[3][i]) { continue; }
            history.push_back(cols[0][i]);
            if history.len() > w { history.pop_front(); }
            if history.len() == w && history.iter().all(|v| v.is_finite()) {
                let mut sorted: Vec<f64> = history.iter().copied().collect();
                sorted.sort_by(f64::total_cmp);
                out[i] = sorted[k];
            }
        }
        return Ok(out);
    }
    if name == "round" { return Ok(cols[0].iter().map(|v| v.round_ties_even()).collect()); }
    if name == "rt_round" {
        if !(1..=3).contains(&cols.len()) { return Err("rt_round requires value[, step[, direction]]".into()); }
        return Ok((0..n).map(|i| {
            let v = cols[0][i];
            let step = cols.get(1).map_or(1., |c| c[i]);
            let dir = cols.get(2).map_or(0., |c| c[i]);
            if !v.is_finite() || !step.is_finite() || step < 0. { return f64::NAN; }
            if step == 0. { return v; }
            let mag = v.abs() / step;
            let units = if dir > 0. { mag.ceil() } else if dir < 0. { mag.floor() } else { (mag + 0.5).floor() };
            (units * step).copysign(v)
        }).collect());
    }
    let hlc = matches!(name, "atr" | "adx" | "cci");
    let length_at = if hlc { 3 } else { 1 };
    if cols.len() < length_at + 1 { return Err(format!("{name}: missing source or length arguments")); }
    // Python's vectorized Sum also accepts a formula whose prepared length
    // matrix is constant. The other families require literal controls.
    let computed_sum = name == "sum" && consts.get(length_at).copied().flatten().is_none();
    let w = if computed_sum {
        let lengths = &cols[length_at];
        let value = lengths.first().copied().unwrap_or(f64::NAN);
        if !lengths.iter().all(|&v| v == value) {
            return Err("sum: prepared length formula must be constant".into());
        }
        int_arg(&[Some(value)], 0, name)?
    } else { int_arg(consts, length_at, name)? };
    let x = cols[0];
    let physical = cols.get(length_at + 1).copied().unwrap_or(x);
    let compact = matches!(name, "rt_ma" | "rt_sum") || (name == "rt_percentrank" && options.available_count);
    // Compact functions run on the physical bars only; the rest run on the column itself.
    let present: Vec<usize> = if compact { (0..n).filter(|&i| crate::own::is_bar(physical[i])).collect() } else { Vec::new() };
    let values: std::borrow::Cow<[f64]> =
        if compact { present.iter().map(|&i| x[i]).collect() } else { std::borrow::Cow::Borrowed(x) };
    let available = options.available || options.available_count;
    let result = match name {
        // The prepared MA (IndicatorCacheV2 sma_2d on the base clock and on a producer clock) is Bottleneck's
        // move_mean; a post-processed MA (indicators_v2._sma_2d) and Sum use prefix sums.
        "ma" if options.precomputed && w > 1 => bn_move(x, w, available, first_row, true),
        // the prepared Sum (roll_sum_2d) is Bottleneck's move_sum too
        "sum" if (options.precomputed || computed_sum) && w > 1 => bn_move(x, w, available, first_row, false),
        "sum" | "ma" => rolling(x, w, available, name == "ma"),
        "ema" => ema(x, w),
        "rt_sum" | "rt_ma" => {
            // realtest_series_2d: rt_ma is indicators_v2.sma_2d (Bottleneck move_mean) over the physical bars,
            // rt_sum indicators_v2._roll_sum_2d (prefix sums)
            let mut result = if name == "rt_ma" && w > 1 { bn_move(&values, w, available, 0, true) }
                             else { rolling(&values, w, available, name == "rt_ma") };
            // RT MA never skips a missing expression on an otherwise physical bar.
            if name == "rt_ma" && available {
                let mut missing = 0usize;
                for i in 0..values.len() {
                    missing += usize::from(!values[i].is_finite());
                    if i >= w { missing -= usize::from(!values[i - w].is_finite()); }
                    if missing > 0 { result[i] = f64::NAN; }
                }
            }
            if name == "rt_sum" && !available {
                result.iter_mut().take(w - 1).for_each(|v| *v = 0.);
            }
            result
        }
        "highest" | "lowest" => extrema(x, w, available, name == "highest", !options.precomputed),
        "roc" => {
            // ROC's availability flag comes only from the run's explicit setting.
            let first = if options.available { x.iter().position(|v| v.is_finite()) } else { None };
            (0..n).map(|i| {
                let back = match first {
                    Some(f) if i > f && i < f + w => f,
                    _ if i >= w => i - w,
                    _ => return f64::NAN,
                };
                if options.precomputed {
                    if x[back] == 0. { f64::NAN } else { (x[i] - x[back]) / x[back] * 100. }
                } else { (x[i] / x[back] - 1.) * 100. }
            }).collect()
        }
        "rsi" => rsi(x, w, options),
        "atr" => {
            let mut out = rma(&true_range(&cols[0], &cols[1], &cols[2], true), w, false);
            if let Some(i) = out.iter().position(|v| v.is_finite()) { out[i] = f64::NAN; }
            out
        }
        "adx" => adx(&cols[0], &cols[1], &cols[2], w, options),
        "cci" => cci(&cols[0], &cols[1], &cols[2], w, options, first_row),
        "stddev" if options.precomputed => move_std(x, w, available, first_row),
        "stddev" => population_std(x, w, available),
        "percentrank" => percentrank(x, w, false, false),
        "rt_percentrank" => percentrank(&values, w, true, options.available_count),
        _ => return Err(format!("function {name} is not implemented")),
    };
    // Computed-count Sum uses indicators_v2.roll_sum_2d (f32), while
    // literal Library Sum uses shared_indicators._roll_sum_2d (f64).
    let finish = |value: f64| if computed_sum { value as f32 as f64 } else { options.precision(value) };
    if !compact {
        return Ok(result.into_iter().map(finish).collect());
    }
    let mut out = vec![f64::NAN; n];
    for (&i, value) in present.iter().zip(result) {
        out[i] = finish(value);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blas_dot_matches_numpy_convolve_bits() {
        // np.convolve(x, w[::-1], "valid") with x = 37.1 * sin(i), w = 1 / (i + 3) (NumPy 2, OpenBLAS 0.3.29 Haswell).
        for (n, bits) in [(9, 0x40272d5d16cdef40u64), (26, 0x402107faa2f16dcb), (40, 0x4023f79f0fdea8dc)] {
            let x: Vec<f64> = (0..n).map(|i| (i as f64).sin() * 37.1).collect();
            let w: Vec<f64> = (0..n).map(|i| 1. / (i as f64 + 3.)).collect();
            assert_eq!(blas_dot(&x, &w).to_bits(), bits, "n = {n}");
        }
    }

    /// The pre-2026-11-16 inline ADX: one window per row, recomputed from its start (the reference).
    fn adx_reference(high: &[f64], low: &[f64], period: usize, stored: bool, size: usize) -> Vec<f64> {
        let window = |start: usize, end: usize| {
            let (mut plus, mut minus, mut adx) = (0., 0., 0.);
            for row in start + 1..=end {
                let (positive, negative) = directional(high, low, row);
                let age = row - start;
                if age <= period { plus += positive / period as f64; minus += negative / period as f64; }
                else { plus += (positive - plus) / period as f64; minus += (negative - minus) / period as f64; }
                if age >= period {
                    let total = plus + minus;
                    let dx = if total != 0. { 100. * (plus - minus).abs() / total } else { 0. };
                    if age < 2 * period { adx += dx / period as f64; } else { adx += (dx - adx) / period as f64; }
                }
            }
            adx
        };
        let stream = native_adx(high, low, period, true, size);
        (0..high.len()).map(|row| if row >= 2 * period + 1 && !stored && row >= size { window(row + 1 - size, row) }
                                  else { stream[row] }).collect()
    }

    #[test]
    fn inline_adx_lanes_match_the_per_row_windows_bitwise() {
        let mut seed = 12345u64;
        let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            (seed >> 11) as f64 / (1u64 << 53) as f64 };
        for (n, period, size) in [(0, 14, 144), (5, 3, 4), (40, 3, 7), (300, 14, 144), (1001, 5, 37), (999, 7, 8),
                                  (150, 14, 144), (160, 14, 144), (2000, 2, 3)] {
            let mut close = 100.;
            let (mut high, mut low) = (Vec::new(), Vec::new());
            for _ in 0..n {
                close *= 1. + (next() - 0.5) * 0.04;
                let flat = next() < 0.1;
                high.push(if flat { close } else { close * (1. + next() * 0.01) });
                low.push(if flat { close } else { close * (1. - next() * 0.01) });
            }
            for stored in [false, true] {
                let got = native_adx(&high, &low, period, stored, size);
                let want = adx_reference(&high, &low, period, stored, size);
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) { assert_eq!(g.to_bits(), w.to_bits(), "n={n} p={period} size={size}"); }
            }
        }
    }

    fn check(name: &str, x: &[f64], expected: &[f64]) {
        let len = vec![3.; x.len()];
        let out = call(name, &[x, &len], &[None, Some(3.)], x.len(), FunctionOptions::default(), 0).unwrap();
        assert_columns(&out, expected);
    }

    fn assert_columns(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!((a.is_nan() && e.is_nan()) || (a - e).abs() < 1e-6,
                    "row {i}: got {a}, expected {e}");
        }
    }

    #[test]
    fn partial_sum() { check("sum", &[1., 2., 3., 4.], &[1., 3., 6., 9.]); }
    #[test]
    fn partial_ma() { check("ma", &[1., 2., 3., 4.], &[1., 1.5, 2., 3.]); }
    #[test]
    fn ema_seeds_and_carries() { check("ema", &[f64::NAN, 2., f64::NAN, 4.], &[f64::NAN, 2., 2., 3.]); }
    #[test]
    fn ema_seeds_with_the_running_mean() {
        // w = 3 (alpha 0.5): the mean of the first three values, then the recursion
        check("ema", &[1., f64::NAN, 3., 5., 9.], &[1., 1., 2., 3., 6.]);
    }
    #[test]
    fn physical_rt_ma() { check("rt_ma", &[1., 2., 3., 4.], &[1., 1.5, 2., 3.]); }
    #[test]
    fn physical_rt_sum() { check("rt_sum", &[1., 2., 3., 4.], &[1., 3., 6., 9.]); }
    #[test]
    fn highest() { check("highest", &[2., 1., 4., 3.], &[2., 2., 4., 4.]); }
    #[test]
    fn lowest() { check("lowest", &[2., 1., 4., 3.], &[2., 1., 1., 1.]); }
    #[test]
    fn roc() {
        // Available bars (the default options): fewer than n earlier bars read from the first bar.
        check("roc", &[2., 3., 4., 5.], &[f64::NAN, 50., 100., 150.]);
        let x = vec![2., 3., 4., 5.];
        let len = vec![3.; 4];
        let strict = FunctionOptions { available: false, ..FunctionOptions::default() };
        let out = call("roc", &[&x, &len], &[None, Some(3.)], 4, strict, 0).unwrap();
        assert_columns(&out, &[f64::NAN, f64::NAN, f64::NAN, 150.]);
    }
    #[test]
    fn rsi() { check("rsi", &[2., 3., 2.], &[50., 100., 50.]); }
    #[test]
    fn inline_rsi_zero_loss_is_100_and_flat_is_0() {
        let up: Vec<f64> = (1..=8).map(f64::from).collect();
        let flat = vec![1.; 8];
        for (x, last) in [(up, 100.), (flat, 0.)] {
            let p = vec![3.; 8];
            let a = vec![0.; 8];
            let cols: [&[f64]; 4] = [&x, &p, &x, &a];
            let out = call("rt_inline_rsi", &cols, &[None, Some(3.), None, Some(0.)], 8,
                           FunctionOptions::default(), 0).unwrap();
            assert_eq!(out[7], last);
        }
    }
    #[test]
    fn inline_ema_precision_argument() {
        let x: Vec<f64> = (0..200).map(|i| (i as f64 * 0.37).sin() * 10. + 50.).collect();
        let run = |name: &str, precision: Option<f64>| {
            let mut cols = vec![x.clone(), vec![5.; 200], x.clone(), vec![0.; 200]];
            let mut consts = vec![None, Some(5.), None, Some(0.)];
            if let Some(p) = precision { cols.push(vec![p; 200]); consts.push(Some(p)); }
            let slices: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
            call(name, &slices, &consts, 200, FunctionOptions::default(), 0).unwrap()
                .iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
        };
        assert_eq!(run("rt_inline_ema", None), run("rt_inline_ema", Some(0.005)));
        assert_eq!(run("rt_inline_ema", Some(0.)), run("rt_stored_ema", None));
        assert_ne!(run("rt_inline_ema", Some(1.)), run("rt_inline_ema", None));
        assert_eq!(precision_weights(14, 1. / 14., 28., false, 0.05).unwrap().len(), 69);
        assert_eq!(precision_weights(14, 1. / 14., 28., false, 0.005).unwrap().len(), 102);
    }
    #[test]
    fn coarse_rsi_precision_keeps_one_change_weight() {
        // EMAPrecision 100 with RSI(1): a one-change window, the same values as the full recursion.
        let x: Vec<f64> = (0..50).map(|i| (i as f64 * 0.7).sin() * 10. + 50.).collect();
        for name in ["rt_inline_rsi", "rt_inline_rsif"] {
            let run = |precision: f64| {
                let cols = vec![x.clone(), vec![1.; 50], x.clone(), vec![0.; 50], vec![precision; 50]];
                let slices: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
                call(name, &slices, &[None, Some(1.), None, Some(0.), Some(precision)], 50, FunctionOptions::default(), 0)
                    .unwrap().iter().map(|v| v.to_bits()).collect::<Vec<u64>>()
            };
            assert_eq!(run(100.), run(0.));
            assert_eq!(precision_weights(1, 1., 2., true, 100.).unwrap().len(), 1);
        }
    }
    #[test]
    fn percentrank() { check("percentrank", &[3., 1., 2., 2.], &[f64::NAN, f64::NAN, 50., 100.]); }
    #[test]
    fn round_half_away_and_directions() {
        let x = vec![2.5, -2.5, 2.5, -2.5, 9.];
        let step = vec![1., 1., 1., 1., 0.];
        let dir = vec![0., 0., 1., -1., 0.];
        let out = call("rt_round", &[&x, &step, &dir], &[None; 3], 5, FunctionOptions::default(), 0).unwrap();
        assert_columns(&out, &[3., -3., 3., -2., 9.]);
    }

    fn hlc(name: &str) -> Vec<f64> {
        call(name, &[&[3., 4., 5., 6.], &[1., 2., 3., 4.], &[2., 3., 4., 5.], &[2.; 4]],
             &[None, None, None, Some(2.)], 4, FunctionOptions::default(), 0).unwrap()
    }
    #[test]
    fn atr_suppresses_first_full_seed() { assert_columns(&hlc("atr"), &[f64::NAN, f64::NAN, 2., 2.]); }
    #[test]
    fn adx_available_warmup() { assert_columns(&hlc("adx"), &[f64::NAN, 100., 100., 100.]); }
    #[test]
    fn cci_mean_absolute_deviation() { assert_columns(&hlc("cci"), &[0., 200. / 3., 200. / 3., 200. / 3.]); }

    /// The VecDeque monotonic queue extrema used before (the reference for the block extrema).
    fn extrema_reference(x: &[f64], w: usize, available: bool, highest: bool, finite_only: bool) -> Vec<f64> {
        if w == 1 { return x.to_vec(); }
        let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        let mut count = 0usize;
        let valid = |v: f64| if finite_only { v.is_finite() } else { !v.is_nan() };
        x.iter().enumerate().map(|(i, &v)| {
            if i >= w {
                count -= usize::from(valid(x[i - w]));
                if queue.front().is_some_and(|&j| j <= i - w) { queue.pop_front(); }
            }
            if valid(v) {
                count += 1;
                while queue.back().is_some_and(|&j| if highest { x[j] <= v } else { x[j] >= v }) { queue.pop_back(); }
                queue.push_back(i);
            }
            if count > 0 && (available || count == w) { x[*queue.front().unwrap()] } else { f64::NAN }
        }).collect()
    }

    #[test]
    fn extrema_matches_the_deque_reference_bitwise() {
        let mut seed = 11u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
        for _ in 0..400 {
            let n = 1 + (rnd() % 5000) as usize;
            let trend = rnd() % 3;
            let x: Vec<f64> = (0..n).map(|i| match rnd() % 12 {
                0 => f64::NAN, 1 => f64::INFINITY, 2 => f64::NEG_INFINITY, 3 => -0.0, 4 => 0.0,
                k => (k % 5) as f64 + match trend { 0 => 0.0, 1 => i as f64, _ => -(i as f64) } }).collect();
            let w = 1 + (rnd() % if rnd() % 2 == 0 { 8 } else { 3000 }) as usize;
            for highest in [false, true] { for available in [false, true] { for finite_only in [false, true] {
                let got = super::extrema(&x, w, available, highest, finite_only);
                let want = extrema_reference(&x, w, available, highest, finite_only);
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "n {n} w {w}");
            }}}
        }
    }

    /// A window longer than the input needs no more memory than the input: PercentRank(C, 1e12) neither allocates
    /// the window nor differs from any other window longer than the input.
    #[test]
    fn percentrank_window_longer_than_input() {
        let x = [3., 1., f64::NAN, 2., 2.];
        for native in [false, true] { for available in [false, true] {
            assert_columns(&super::percentrank(&x, 1_000_000_000_000, native, available),
                           &super::percentrank(&x, x.len() + 1, native, available));
        }}
    }

    /// PercentRank against a direct count over each window.
    #[test]
    fn percentrank_matches_direct_count() {
        let mut seed = 7u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
        for _ in 0..200 {
            let n = 1 + (rnd() % 600) as usize;
            let x: Vec<f64> = (0..n).map(|_| match rnd() % 10 {
                0 => f64::NAN, 1 => f64::INFINITY, 2 => -0.0, 3 => f64::NEG_INFINITY, k => (k % 4) as f64 }).collect();
            let w = 1 + (rnd() % if rnd() % 2 == 0 { 12 } else { 300 }) as usize;
            for native in [false, true] { for available in [false, true] {
                let got = super::percentrank(&x, w, native, available);
                let mut window: Vec<f64> = Vec::new();
                for i in 0..n {
                    let v = x[i];
                    if !native && v.is_nan() { assert!(got[i].is_nan()); continue; }
                    window.push(v);
                    if window.len() > w { window.remove(0); }
                    let valid: Vec<f64> = window.iter().copied().filter(|y| !y.is_nan()).collect();
                    let expected = if v.is_nan() || (native && window.iter().any(|y| !y.is_finite()))
                        || valid.len() != window.len() || (!available && window.len() < w) { f64::NAN }
                    else if valid.len() == 1 { if native { 1. } else { 100. } }
                    else {
                        let (k, m) = ((valid.iter().filter(|y| **y <= v).count() - 1) as f64, (valid.len() - 1) as f64);
                        if native { 100. * k / m } else { 100. / m * k }
                    };
                    assert!(got[i].to_bits() == expected.to_bits() || (got[i].is_nan() && expected.is_nan()),
                            "row {i}: got {}, expected {expected}", got[i]);
                }
            }}
        }
    }

    /// A slice starting at grid row r runs bottleneck's phases as the dense column with r leading NaNs does
    /// (the f64 state differs otherwise: a/n in the first window, a*(1/n) after it).
    #[test]
    fn move_std_slice_matches_the_nan_padded_dense_column_bitwise() {
        let mut seed = 99u64;
        let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            (seed >> 11) as f64 / (1u64 << 53) as f64 };
        let mut differs_without_offset = false;
        for &(late, w) in &[(3usize, 5usize), (5, 5), (37, 5), (2, 20), (60, 20)] {
            let x: Vec<f64> = (0..300).scan(1000.0, |c, i| { *c += next() - 0.5;
                Some(if i % 41 == 7 { f64::NAN } else { *c as f32 as f64 }) }).collect();
            let mut padded = vec![f64::NAN; late];
            padded.extend(&x);
            for available in [false, true] {
                let dense = move_std(&padded, w, available, 0);
                let slice = move_std(&x, w, available, late);
                assert!(dense[late..].iter().zip(&slice).all(|(a, b)| a.to_bits() == b.to_bits()), "{late} {w}");
                differs_without_offset |= move_std(&x, w, available, 0).iter().zip(&slice)
                    .any(|(a, b)| a.to_bits() != b.to_bits());
            }
        }
        assert!(differs_without_offset);
    }
}
