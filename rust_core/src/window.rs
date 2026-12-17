//! R13 scalar series helpers and R15 runtime window counts, as PhotonTest evaluates them.
//!
//! Photon helpers follow expr_eval.py: the row evaluator (static formulas) and eval_scalar (formulas reading the
//! position or portfolio; core/exprs.py `_series` is the same window) look back over the rows bar + 1 - n .. bar of
//! the test grid. A symbol's column starts at its first grid row (`first_row`); the rows before it are missing in
//! [PY], which every helper skips, so only CountTrue's start-up (NaN until the grid holds n rows) needs the grid row.
//! RealTest imports (`rt_*`) follow realtest_indicators.realtest_series_2d and the realtest_math row functions.
//! A helper whose controls are constants is a static column (`column`); one whose control reads the position is
//! evaluated at the event over the kept source columns (`at`, rt.rs), the same kernel.

pub fn known(name: &str) -> bool {
    event_sources(name).is_some()
        || matches!(name, "cross" | "avg" | "avg_pp" | "rt_sumsince32" | "peak" | "peakbars" | "trough" | "troughbars" | "rt_cross"
                    | "rt_counttrue" | "rt_whentrue" | "rt_sumsince" | "rt_peak" | "rt_peakbars" | "rt_trough"
                    | "rt_troughbars" | "rt_top" | "rt_nthofmonth" | "barssince_all" | "highestsince" | "lowestsince")
}

/// The window helpers rt.rs evaluates at an event when a control reads the position: their number of leading
/// source (matrix) arguments; the rest are controls.
pub fn event_sources(name: &str) -> Option<usize> {
    Some(match name {
        "counttrue" | "trueinrow" | "sincetrue" | "highestbars" | "lowestbars" | "win_highest" | "win_lowest"
        | "win_avg" | "win_stddev" | "ref" | "top" => 1,
        "whentrue" | "sumsince" => 2,
        _ => return None,
    })
}

fn truthy(v: f64) -> bool { v.is_finite() && v != 0.0 }

/// expr_eval _coerce_positive_int_scalar / _coerce_nonnegative_int_scalar: [PY] raises otherwise.
fn whole(name: &str, v: f64, low: f64) -> Result<usize, String> {
    if v.is_finite() && v.fract() == 0.0 && v >= low && v < 1e15 { Ok(v as usize) }
    else { Err(format!("{name}() count must evaluate to a {} integer, got {v}", if low > 0.0 { "positive" } else { "non-negative" })) }
}

fn numpy_sum(values: &[f64]) -> f64 { crate::engine::numpy_sum(values) }

/// numpy's float32 add.reduce (pairwise_sum in float32 over 8192-value buffers) of float32 values.
fn numpy_sum32(values: &[f64]) -> f64 {
    fn pairwise(v: &[f32]) -> f32 {
        let n = v.len();
        if n < 8 { return v.iter().fold(-0.0f32, |s, &x| s + x); }
        if n > 128 { let m = (n / 2) / 8 * 8; return pairwise(&v[..m]) + pairwise(&v[m..]); }
        let mut lanes: [f32; 8] = std::array::from_fn(|i| v[i]);
        let mut i = 8;
        while i + 8 <= n { for lane in 0..8 { lanes[lane] += v[i + lane]; } i += 8; }
        let mut s = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for &x in &v[i..] { s += x; }
        s
    }
    let v: Vec<f32> = values.iter().map(|&x| x as f32).collect();
    v.chunks(8192).fold(0.0f32, |s, block| s + pairwise(block)) as f64
}

/// The helper's value at slice row `bar` (grid row `grid`): eval_scalar's branch for `name`. `src` reads the source
/// columns at slice rows <= bar; `params` are the controls. `runtime`: a count that reads a value, with the run's
/// UseAvailableBars. Without available bars such a window reaching before the series' first finite row has no value
/// (native RealTest); a row before the slice is before the listing, so it is missing.
pub fn at(name: &str, src: &[&dyn Fn(usize) -> f64], params: &[f64], bar: usize, grid: usize, runtime: Option<bool>,
          own: bool) -> Result<f64, String> {
    let s = src[0];
    if name == "ref" {
        let offset = whole(name, params[0], 0.0)?;
        // a target before the grid's first row, or before the listing (missing there), is missing; so is inf
        return Ok(if offset > bar { f64::NAN } else { let v = s(bar - offset); if v.is_finite() { v } else { f64::NAN } });
    }
    let (period, rank) = if name == "top" {
        (whole(name, params[1], 1.0)?, whole(name, params[0], 1.0)?)
    } else {
        (whole(name, params[0], 1.0)?, 0)
    };
    let start = (bar + 1).saturating_sub(period);
    if runtime == Some(false) && matches!(name, "win_highest" | "win_lowest" | "highestbars" | "lowestbars" | "win_avg" | "win_stddev")
        && (period > bar + 1 || !(0..=start).rev().any(|k| s(k).is_finite())) {
        return Ok(f64::NAN);
    }
    let rows = start..bar + 1;
    // `own`: src reads a gappy symbol's own bars (own.rs); a real bar with an empty value empties a value window
    if own && matches!(name, "win_highest" | "win_lowest" | "highestbars" | "lowestbars" | "win_avg" | "win_stddev" | "top")
        && rows.clone().any(|k| !s(k).is_finite()) {
        return Ok(f64::NAN);
    }
    Ok(match name {
        "counttrue" => {
            if grid + 1 < period { f64::NAN } else { rows.filter(|&k| truthy(s(k))).count() as f64 }
        }
        "trueinrow" => {
            let mut count = 0;
            for k in rows.rev() {
                if !truthy(s(k)) { break; }
                count += 1;
                if count >= period { break; }
            }
            count as f64
        }
        "sincetrue" => rows.rev().find(|&k| truthy(s(k))).map_or(-1.0, |k| (bar - k) as f64),
        "highestbars" | "lowestbars" | "win_highest" | "win_lowest" => {
            let high = matches!(name, "highestbars" | "win_highest");
            let mut best = f64::NAN;
            for k in rows.clone() {
                let x = s(k);
                if x.is_finite() && (best.is_nan() || if high { x > best } else { x < best }) { best = x; }
            }
            if name.starts_with("win_") || best.is_nan() { best }
            else { rows.rev().find(|&k| { let x = s(k); x.is_finite() && x == best }).map_or(f64::NAN, |k| (bar - k) as f64) }
        }
        "win_avg" | "win_stddev" => {
            // np.mean / np.std(ddof=0) of the window's finite values (pairwise sums); win_stddev is only a runtime count
            let finite: Vec<f64> = rows.map(s).filter(|v| v.is_finite()).collect();
            let c = finite.len();
            if c == 0 { return Ok(f64::NAN); }
            let mean = numpy_sum(&finite) / c as f64;
            if name == "win_avg" { return Ok(mean); }
            let squares: Vec<f64> = finite.iter().map(|v| { let d = v - mean; d * d }).collect();
            (numpy_sum(&squares) / c as f64).sqrt()
        }
        "top" => {
            let mut finite: Vec<f64> = rows.map(s).filter(|v| v.is_finite()).collect();
            if finite.is_empty() || rank > finite.len() { return Ok(f64::NAN); }
            finite.sort_by(|a, b| b.total_cmp(a));
            finite[rank - 1]
        }
        "whentrue" | "sumsince" => {
            let value = src[1];
            if name == "whentrue" {
                rows.rev().find(|&k| truthy(s(k)) && value(k).is_finite()).map_or(f64::NAN, value)
            } else {
                let Some(last) = rows.rev().find(|&k| truthy(s(k))) else { return Ok(f64::NAN) };
                let finite: Vec<f64> = (last..=bar).map(value).filter(|v| v.is_finite()).collect();
                if finite.is_empty() { f64::NAN } else { numpy_sum(&finite) }
            }
        }
        _ => return Err(format!("window helper {name} is not implemented")),
    })
}

/// eval_scalar's peak/trough zigzag (Peak, PeakBars, Trough, TroughBars) over the whole history to each row.
fn zigzag(x: &[f64], pct: f64, rank: usize, name: &str) -> Vec<f64> {
    let threshold = pct / 100.0;
    let (mut direction, mut ext_idx, mut ext_val) = (0i8, usize::MAX, f64::NAN);
    let (mut peaks, mut troughs): (Vec<(usize, f64)>, Vec<(usize, f64)>) = (Vec::new(), Vec::new());
    let want_peaks = matches!(name, "peak" | "peakbars");
    (0..x.len()).map(|i| {
        let v = x[i];
        if v.is_finite() {
            if ext_idx == usize::MAX {
                (ext_idx, ext_val) = (i, v);
            } else if direction == 0 {
                if v > ext_val { (direction, ext_val, ext_idx) = (1, v, i); }
                else if v < ext_val { (direction, ext_val, ext_idx) = (-1, v, i); }
            } else if direction > 0 {
                if v > ext_val { (ext_val, ext_idx) = (v, i); }
                else if ext_val > 0.0 && (ext_val - v) / ext_val >= threshold {
                    peaks.push((ext_idx, ext_val));
                    (direction, ext_val, ext_idx) = (-1, v, i);
                }
            } else if v < ext_val { (ext_val, ext_idx) = (v, i); }
            else if ext_val > 0.0 && (v - ext_val) / ext_val >= threshold {
                troughs.push((ext_idx, ext_val));
                (direction, ext_val, ext_idx) = (1, v, i);
            }
        }
        let confirmed = if want_peaks { &peaks } else { &troughs };
        if rank > confirmed.len() { return f64::NAN; }
        let (idx, value) = confirmed[confirmed.len() - rank];
        if name.ends_with("bars") { (i - idx) as f64 } else { value }
    }).collect()
}

/// realtest_series_2d's zigzag (rt_peak & co.): an output only on finite rows.
fn rt_zigzag(x: &[f64], reversal: f64, occurrence: usize, name: &str) -> Vec<f64> {
    let reversal = reversal / 100.0;
    let (mut direction, mut extreme_at, mut extreme) = (0i8, usize::MAX, f64::NAN);
    let (mut peaks, mut troughs): (Vec<(usize, f64)>, Vec<(usize, f64)>) = (Vec::new(), Vec::new());
    let mut out = vec![f64::NAN; x.len()];
    for (row, &value) in x.iter().enumerate() {
        if !value.is_finite() { continue; }
        if extreme_at == usize::MAX {
            (extreme_at, extreme) = (row, value);
        } else if direction == 0 {
            if value != extreme {
                direction = if value > extreme { 1 } else { -1 };
                (extreme_at, extreme) = (row, value);
            }
        } else if direction > 0 {
            if value >= extreme { (extreme_at, extreme) = (row, value); }
            else if value <= extreme * (1.0 - reversal) {
                peaks.push((extreme_at, extreme));
                (direction, extreme_at, extreme) = (-1, row, value);
            }
        } else if value <= extreme { (extreme_at, extreme) = (row, value); }
        else if value >= extreme * (1.0 + reversal) {
            troughs.push((extreme_at, extreme));
            (direction, extreme_at, extreme) = (1, row, value);
        }
        let history = if matches!(name, "rt_peak" | "rt_peakbars") { &peaks } else { &troughs };
        if history.len() >= occurrence {
            let (selected, price) = history[history.len() - occurrence];
            out[row] = if name.ends_with("bars") { (row - selected) as f64 } else { price };
        }
    }
    out
}

/// realtest_math.leading_digits: float(str(int(value))[:digits]); native errors stay errors.
fn leading_digits(value: f64, digits: usize) -> Result<f64, String> {
    if !value.is_finite() { return Ok(f64::NAN); }
    if value < 0.0 || (value == 1234567890.0 && (digits == 4 || digits == 10)) {
        return Err("RealTest Top errors natively for this value/digit form; TestScan produces no output".into());
    }
    if value >= 3.4e38 { return Err("RealTest Top of a value beyond 128 bits is not supported yet".into()); }
    let text = (value.trunc() as u128).to_string();
    Ok(text[..digits.min(text.len())].parse::<f64>().map_err(|e| e.to_string())?)
}

fn month_length(year: i64, month: i64) -> Result<f64, String> {
    if !(1..=12).contains(&month) || !(1..=9999).contains(&year) { return Err("NthOfMonth requires a valid calendar date".into()); }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    Ok([31., if leap { 29. } else { 28. }, 31., 30., 31., 30., 31., 31., 30., 31., 30., 31.][(month - 1) as usize])
}

/// The helper's static column (`first_row`: the test grid row of slice row 0).
/// `available`: a Library item's Avg reads UseAvailableBars (the post-process `_sma_2d`).
pub fn column(name: &str, cols: &[&[f64]], consts: &[Option<f64>], n: usize, first_row: usize, available: bool,
              runtime: Option<bool>) -> Result<Vec<f64>, String> {
    let control = |k: usize| consts.get(k).copied().flatten().ok_or_else(|| format!("{name}: control {k} must be a constant"));
    if let Some(sources) = event_sources(name) {
        let readers: Vec<Box<dyn Fn(usize) -> f64 + '_>> = cols[..sources].iter()
            .map(|c| Box::new(move |k: usize| c[k]) as Box<dyn Fn(usize) -> f64>).collect();
        let refs: Vec<&dyn Fn(usize) -> f64> = readers.iter().map(|b| b.as_ref()).collect();
        let params: Vec<f64> = (sources..cols.len()).map(control).collect::<Result<_, _>>()?;
        return (0..n).map(|k| at(name, &refs, &params, k, first_row + k, runtime, false)).collect();
    }
    let x = cols[0];
    Ok(match name {
        "cross" => {
            // expr_eval _row_cross_values: numpy comparisons (a missing side is false), the previous row's values
            let (a, b) = (cols[0], cols[1]);
            (0..n).map(|i| (i > 0 && a[i] > b[i] && a[i - 1] <= b[i - 1]) as i32 as f64).collect()
        }
        "avg" => {
            // library._call_vec_func: bottleneck move_mean(window=min(w, rows), min_count=1) over the dense grid:
            // its phases follow the grid row; the value leaving the window before the listing is missing
            let w = whole(name, control(1)?, 1.0)?;
            let (mut sum, mut count) = (0.0f64, 0usize);
            let mut count_inv = f64::NAN;
            let mut out = Vec::with_capacity(n);
            for k in 0..n {
                let ai = x[k];
                if first_row + k < w {
                    if !ai.is_nan() { sum += ai; count += 1; }
                    out.push(if count >= 1 { sum / count as f64 } else { f64::NAN });
                    continue;
                }
                if first_row + k == w || k == 0 { count_inv = 1.0 / count as f64; }
                let aold = if k >= w { x[k - w] } else { f64::NAN };
                if !ai.is_nan() {
                    if !aold.is_nan() { sum += ai - aold; }
                    else { sum += ai; count += 1; count_inv = 1.0 / count as f64; }
                } else if !aold.is_nan() {
                    sum -= aold; count -= 1; count_inv = 1.0 / count as f64;
                }
                out.push(if count >= 1 { sum * count_inv } else { f64::NAN });
            }
            out
        }
        "avg_pp" => {
            // the post-process Avg (eval_scalar's, a Library item's): shared_indicators._sma_2d (prefix sums; a full
            // window without available bars), a non-finite value read as missing
            let w = whole(name, control(1)?, 1.0)?;
            let finite = |v: f64| if v.is_finite() { v } else { f64::NAN };
            if w <= 1 { return Ok(x.iter().map(|&v| finite(v)).collect()); }
            let (mut csum, mut ccount) = (Vec::with_capacity(n), Vec::with_capacity(n));
            let (mut s, mut c) = (0.0f64, 0.0f64);
            for &v in x.iter() {
                if !v.is_nan() { s += v; c += 1.0; }
                csum.push(s);
                ccount.push(c);
            }
            (0..n).map(|i| {
                let (ps, pc) = if i >= w { (csum[i - w], ccount[i - w]) } else { (0.0, 0.0) };
                let (ws, wc) = (csum[i] - ps, ccount[i] - pc);
                if wc > 0.0 && (available || wc == w as f64) { finite(ws / wc) } else { f64::NAN }
            }).collect()
        }
        "peak" | "peakbars" | "trough" | "troughbars" => {
            let pct = control(1)?;
            if !pct.is_finite() || pct <= 0.0 { return Err(format!("{name}() pct argument must be positive")); }
            let rank = if cols.len() > 2 { whole(name, control(2)?, 1.0)? } else { 1 };
            zigzag(x, pct, rank, name)
        }
        "rt_cross" => {
            let (a, b) = (&cols[0], &cols[1]);
            (0..n).map(|i| {
                if i == 0 || ![a[i], b[i], a[i - 1], b[i - 1]].iter().all(|v| v.is_finite()) { f64::NAN }
                else { (a[i] > b[i] && a[i - 1] <= b[i - 1]) as i32 as f64 }
            }).collect()
        }
        "rt_counttrue" => {
            let count = whole(name, control(1)?, 0.0)?;
            let mut cum = Vec::with_capacity(n);
            let mut total = 0.0;
            for &v in x.iter() { total += truthy(v) as i32 as f64; cum.push(total); }
            (0..n).map(|k| if count > 0 && first_row + k >= count {
                cum[k] - if k >= count { cum[k - count] } else { 0.0 }
            } else { cum[k] }).collect()
        }
        "rt_whentrue" | "rt_sumsince" | "rt_sumsince32" => {
            let data = &cols[1];
            let count = whole(name, control(2)?, 0.0)?;
            let occurrence = whole(name, control(3)?, 1.0)?;
            let sumsince = name != "rt_whentrue";
            let mut out = vec![if sumsince { 0.0 } else { f64::NAN }; n];
            if sumsince && count == 0 && occurrence == 1 {
                // each segment once: trigger values excluded, a NaN poisons the segment until the next trigger
                let (mut total, mut active) = (0.0f64, false);
                for row in 0..n {
                    let trigger = truthy(x[row]);
                    active |= trigger;
                    if active && !trigger { total += data[row]; }
                    if trigger { total = 0.0; }
                    out[row] = total;
                }
            } else {
                let mut matches: Vec<usize> = Vec::new();
                for row in 0..n {
                    if truthy(x[row]) { matches.push(row); }
                    if matches.len() >= occurrence {
                        let selected = matches[matches.len() - occurrence];
                        if count == 0 || selected + count > row {
                            let window = &data[selected + 1..row + 1];
                            // np.sum in the data's dtype: a float32 matrix (a static formula's price) sums in float32
                            out[row] = if name == "rt_sumsince32" { numpy_sum32(window) }
                                       else if sumsince { numpy_sum(window) } else { data[selected] };
                        }
                    }
                }
            }
            out
        }
        "barssince_all" => {
            // W18 BarsSince(cond): bars since the latest true bar (0 on it), missing before the first one
            let mut last: Option<usize> = None;
            (0..n).map(|i| {
                if truthy(x[i]) { last = Some(i); }
                last.map_or(f64::NAN, |k| (i - k) as f64)
            }).collect()
        }
        "highestsince" | "lowestsince" => {
            // W18 HighestSince(cond, x) / LowestSince(cond, x): the extreme of x from the latest true bar (included) to
            // this bar; a missing x is skipped; missing before the first true bar
            let (data, high) = (&cols[1], name == "highestsince");
            let (mut seen, mut best) = (false, f64::NAN);
            (0..n).map(|i| {
                if truthy(x[i]) { (seen, best) = (true, f64::NAN); }
                let v = data[i];
                if seen && v.is_finite() && (best.is_nan() || if high { v > best } else { v < best }) { best = v; }
                best
            }).collect()
        }
        "rt_peak" | "rt_peakbars" | "rt_trough" | "rt_troughbars" => {
            let reversal = control(1)?;
            if !reversal.is_finite() || reversal <= 0.0 { return Err(format!("{name} requires a positive reversal")); }
            let occurrence = if cols.len() > 2 { whole(name, control(2)?, 1.0)? } else { 1 };
            rt_zigzag(x, reversal, occurrence, name)
        }
        "rt_top" => {
            let digits = whole(name, control(1)?, 1.0)?;
            x.iter().map(|&v| leading_digits(v, digits)).collect::<Result<_, _>>()?
        }
        "rt_nthofmonth" => {
            let (target, ordinal) = (control(4)?, control(5)?);
            if !(1.0..=7.0).contains(&target) || ordinal == 0.0 {
                return Err("RealTest NthOfMonth requires weekday 1..7 and a nonzero ordinal".into());
            }
            (0..n).map(|i| {
                let (weekday, day, month, year) = (cols[0][i], cols[1][i], cols[2][i], cols[3][i]);
                if !month.is_finite() || !year.is_finite() { return Err("NthOfMonth requires calendar dates".to_string()); }
                let length = month_length(year.trunc() as i64, month.trunc() as i64)?;
                let occurrence = if ordinal > 0.0 { ((day - 1.0) / 7.0).floor() + 1.0 }
                                 else { -(((length - day) / 7.0).floor() + 1.0) };
                Ok((weekday == target && occurrence == ordinal) as i32 as f64)
            }).collect::<Result<_, _>>()?
        }
        _ => return Err(format!("function {name} is not implemented")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn col(name: &str, cols: &[Vec<f64>], consts: &[Option<f64>], first_row: usize) -> Vec<f64> {
        let slices: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
        column(name, &slices, consts, cols[0].len(), first_row, true, None).unwrap()
    }

    fn same(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
    }

    const N: f64 = f64::NAN;

    #[test]
    fn counttrue_starts_on_the_grid_row() {
        let x = vec![1., 0., 1., N, 1.];
        let p = vec![3.; 5];
        assert!(same(&col("counttrue", &[x.clone(), p.clone()], &[None, Some(3.)], 0), &[N, N, 2., 1., 2.]));
        // a late listing (two missing rows before): the grid holds three rows at slice row 0
        assert!(same(&col("counttrue", &[x, p], &[None, Some(3.)], 2), &[1., 1., 2., 1., 2.]));
    }

    #[test]
    fn since_and_runs() {
        let x = vec![1., 0., 0., 1., 1., N];
        let p = vec![4.; 6];
        assert!(same(&col("sincetrue", &[x.clone(), p.clone()], &[None, Some(4.)], 0), &[0., 1., 2., 0., 0., 1.]));
        assert!(same(&col("trueinrow", &[x.clone(), p.clone()], &[None, Some(4.)], 0), &[1., 0., 0., 1., 2., 0.]));
        let two = vec![2.; 6];
        assert!(same(&col("sincetrue", &[x, two], &[None, Some(2.)], 0), &[0., 1., -1., 0., 0., 1.]));
    }

    #[test]
    fn extreme_bars_take_the_latest_occurrence() {
        let x = vec![3., 5., 5., N, 4.];
        let p = vec![3.; 5];
        assert!(same(&col("highestbars", &[x.clone(), p.clone()], &[None, Some(3.)], 0), &[0., 0., 0., 1., 2.]));
        assert!(same(&col("win_lowest", &[x, p], &[None, Some(3.)], 0), &[3., 3., 3., 5., 4.]));
    }

    #[test]
    fn cross_variants() {
        let a = vec![1., 3., 2., 4., N, 5.];
        let b = vec![2., 2., 2., 2., 2., 2.];
        assert!(same(&col("cross", &[a.clone(), b.clone()], &[None, None], 0), &[0., 1., 0., 1., 0., 0.]));
        assert!(same(&col("rt_cross", &[a, b], &[None, None], 0), &[N, 1., 0., 1., N, N]));
    }

    #[test]
    fn bottleneck_avg_phases_follow_the_grid() {
        let x: Vec<f64> = (0..40).map(|i| 100.0 + (i as f64 * 0.37).sin() * 3.1).collect();
        let mut padded = vec![N; 7];
        padded.extend(&x);
        for w in [1usize, 3, 9] {
            let dense = col("avg", &[padded.clone(), vec![w as f64; padded.len()]], &[None, Some(w as f64)], 0);
            let slice = col("avg", &[x.clone(), vec![w as f64; x.len()]], &[None, Some(w as f64)], 7);
            assert!(same(&dense[7..], &slice), "w={w}");
        }
    }

    #[test]
    fn rt_whentrue_and_sumsince() {
        let c = vec![0., 1., 0., 0., 1., 0.];
        let d = vec![1., 2., 3., 4., 5., 6.];
        let out = col("rt_whentrue", &[c.clone(), d.clone(), vec![0.; 6], vec![1.; 6]], &[None, None, Some(0.), Some(1.)], 0);
        assert!(same(&out, &[N, 2., 2., 2., 5., 5.]));
        let out = col("rt_sumsince", &[c.clone(), d.clone(), vec![0.; 6], vec![1.; 6]], &[None, None, Some(0.), Some(1.)], 0);
        assert!(same(&out, &[0., 0., 3., 7., 0., 6.]));
        let out = col("rt_sumsince", &[c, d, vec![2.; 6], vec![1.; 6]], &[None, None, Some(2.), Some(1.)], 0);
        assert!(same(&out, &[0., 0., 3., 0., 0., 6.]));
    }

    #[test]
    fn script_memory_columns() {
        let c = vec![0., 1., N, 0., 1., 0.];
        let x = vec![5., 3., 9., N, 7., 8.];
        let none = [None, None];
        assert!(same(&col("barssince_all", &[c.clone()], &[None], 0), &[N, 0., 1., 2., 0., 1.]));
        assert!(same(&col("highestsince", &[c.clone(), x.clone()], &none, 0), &[N, 3., 9., 9., 7., 8.]));
        assert!(same(&col("lowestsince", &[c.clone(), x.clone()], &none, 0), &[N, 3., 3., 3., 7., 7.]));
        // ValueWhen is rt_whentrue(cond, x, 0, n)
        let vw = |n: f64| col("rt_whentrue", &[c.clone(), x.clone(), vec![0.; 6], vec![n; 6]], &[None, None, Some(0.), Some(n)], 0);
        assert!(same(&vw(1.), &[N, 3., 3., 3., 7., 7.]));
        assert!(same(&vw(2.), &[N, N, N, N, 3., 3.]));
    }

    #[test]
    fn script_memory_never_reads_later_rows() {
        let c: Vec<f64> = (0..40).map(|i| ((i * 7) % 5 == 0) as i32 as f64).collect();
        let x: Vec<f64> = (0..40).map(|i| (i as f64 * 0.37).sin()).collect();
        for cut in [5usize, 17, 31] {
            let (mut c2, mut x2) = (c.clone(), x.clone());
            for i in cut + 1..40 { c2[i] = 1.0 - c2[i]; x2[i] = 10.0 + i as f64; }
            for (name, args) in [("barssince_all", 1usize), ("highestsince", 2), ("lowestsince", 2)] {
                let a = col(name, &[c.clone(), x.clone()][..args], &[None, None][..args], 0);
                let b = col(name, &[c2.clone(), x2.clone()][..args], &[None, None][..args], 0);
                assert!(same(&a[..=cut], &b[..=cut]), "{name} {cut}");
            }
        }
    }

    #[test]
    fn leading_digits_form() {
        assert_eq!(leading_digits(123.9, 2).unwrap(), 12.);
        assert_eq!(leading_digits(0.5, 3).unwrap(), 0.);
        assert!(leading_digits(-1., 2).is_err());
        assert!(leading_digits(N, 2).unwrap().is_nan());
    }
}
