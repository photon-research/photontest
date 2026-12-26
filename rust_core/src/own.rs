//! Own-bar lookbacks: a lag or window counts the bars a symbol really has on its clock (photontest/own_bars.py).
//! A row whose close is not finite is not a bar: it is skipped and produces no value. A real bar with an empty value
//! stays in the window and empties it. Only a symbol with a hole between its first and last bar has an index; every
//! other symbol keeps the plain row arithmetic of the callers.

use crate::funcs::FunctionOptions;

/// [PY] own_bars.STALE_CLOSE: a live feed miss (step_inputs stale_symbols) is a real bar with an unknown close.
pub const STALE_CLOSE_BITS: u64 = 0x7FFA_DEA0_0000_0000;

/// [PY] own_bars.bar_rows: a row is a bar of the symbol with a finite close or a live feed miss.
#[inline]
pub fn is_bar(close: f64) -> bool { close.is_finite() || close.to_bits() == STALE_CLOSE_BITS }

#[derive(Debug, Clone)]
pub struct OwnRows {
    /// The rows of the symbol's bars.
    pub rows: Vec<u32>,
    /// For each row its place among the bars, or -1 on a row without a bar.
    pub place: Vec<i32>,
}

impl OwnRows {
    /// The index of a close column with a hole between its first and last bar or a live feed miss, or None.
    pub fn of(close: &[f64]) -> Option<OwnRows> {
        let rows: Vec<u32> = (0..close.len()).filter(|&i| is_bar(close[i])).map(|i| i as u32).collect();
        let (&first, &last) = (rows.first()?, rows.last()?);
        // [PY] own_bars.own_rows: a feed miss takes the index too, so its empty value empties every window holding it
        if (last - first) as usize + 1 == rows.len() && !rows.iter().any(|&i| close[i as usize].to_bits() == STALE_CLOSE_BITS) {
            return None;
        }
        let mut place = vec![-1i32; close.len()];
        for (k, &row) in rows.iter().enumerate() { place[row as usize] = k as i32; }
        Some(OwnRows { rows, place })
    }

    /// W18 script memory: an index whenever a row of the column is not a bar (also a padded row before the first
    /// bar or after the last), so a later hole never changes what an earlier bar counted.
    pub fn index(close: &[f64]) -> Option<OwnRows> {
        if close.iter().all(|&c| is_bar(c)) { return None; }
        let rows: Vec<u32> = (0..close.len()).filter(|&i| is_bar(close[i])).map(|i| i as u32).collect();
        let mut place = vec![-1i32; close.len()];
        for (k, &row) in rows.iter().enumerate() { place[row as usize] = k as i32; }
        Some(OwnRows { rows, place })
    }

    /// The index of a `FloatBuf` close column with a hole between its first and last bar or a live feed miss, or None.
    pub fn of_buf(close: &crate::data::FloatBuf<'_>) -> Option<OwnRows> {
        let rows: Vec<u32> = (0..close.len()).filter(|&i| is_bar(close.at(i))).map(|i| i as u32).collect();
        let (&first, &last) = (rows.first()?, rows.last()?);
        if (last - first) as usize + 1 == rows.len() && !rows.iter().any(|&i| close.at(i as usize).to_bits() == STALE_CLOSE_BITS) {
            return None;
        }
        let mut place = vec![-1i32; close.len()];
        for (k, &row) in rows.iter().enumerate() { place[row as usize] = k as i32; }
        Some(OwnRows { rows, place })
    }

    /// W18 script memory over a `FloatBuf`.
    pub fn index_buf(close: &crate::data::FloatBuf<'_>) -> Option<OwnRows> {
        if (0..close.len()).all(|i| is_bar(close.at(i))) { return None; }
        let rows: Vec<u32> = (0..close.len()).filter(|&i| is_bar(close.at(i))).map(|i| i as u32).collect();
        let mut place = vec![-1i32; close.len()];
        for (k, &row) in rows.iter().enumerate() { place[row as usize] = k as i32; }
        Some(OwnRows { rows, place })
    }

    /// The symbol's bars in rows `(from, to]` (W18 BarsSinceEntry / BarsSinceExit).
    pub fn bars_between(&self, from: usize, to: usize) -> usize {
        self.rows.partition_point(|&r| (r as usize) <= to).saturating_sub(self.rows.partition_point(|&r| (r as usize) <= from))
    }

    /// The symbol's last bar before `row`, which need not be a bar itself ([PY] OwnRows.before). A live feed miss is one.
    #[inline]
    pub fn before(&self, row: usize) -> Option<usize> {
        let place = self.rows.partition_point(|&r| (r as usize) < row);
        place.checked_sub(1).map(|k| self.rows[k] as usize)
    }

    /// The row `count` own bars before `row`, or None.
    #[inline]
    pub fn lag(&self, row: usize, count: usize) -> Option<usize> {
        let place = *self.place.get(row)?;
        if place < 0 || count > place as usize { return None; }
        Some(self.rows[place as usize - count] as usize)
    }

    /// `offset_bar` in own bars: a count of 0 is the row itself, also on a row without a bar.
    pub fn offset_bar(&self, bar: Option<usize>, count: f64) -> Result<Option<usize>, String> {
        let plain = crate::eval::offset_bar(bar, count)?;
        if plain.is_none() || count.trunc() == 0.0 { return Ok(plain); }
        Ok(bar.and_then(|b| self.lag(b, count.trunc() as usize)))
    }
}

/// A strategy projects its own clock's values onto its scheduled rows, including
/// rows without a base bar that set the levels of resting exit orders.
pub fn projection_map(visible: &[i32], close: &[f64]) -> Option<Vec<i32>> {
    if !spans_base_rows(visible) { return None; }
    let &last_visible = visible.iter().rfind(|&&p| p >= 0)?;
    let close = &close[..=last_visible as usize];
    let first = close.iter().position(|c| c.is_finite())?;
    if close[first..].iter().all(|c| c.is_finite()) { return None; }
    let last_own = last_completed_periods(close);
    Some(visible.iter().map(|&p| {
        if p < 0 { -1 } else { last_own[p as usize] }
    }).collect())
}

fn spans_base_rows(visible: &[i32]) -> bool {
    visible.windows(2).any(|w| w[0] >= 0 && w[0] == w[1])
}

/// For base rows with a bar, resolve the visible period to the last own completed period (-1: none).
/// Keep this separate from `base_to_daily` and the other strategy decision maps.
pub fn read_map(visible: &[i32], close: &[f64], base_close: &[f64]) -> Option<Vec<i32>> {
    if !spans_base_rows(visible) { return None; }
    if !visible.iter().zip(base_close).any(|(&p, c)| p >= 0 && close[p as usize].is_finite() != c.is_finite()) {
        return None;
    }
    let last_own = last_completed_periods(close);
    Some(visible.iter().zip(base_close).map(|(&p, c)| {
        if p >= 0 && c.is_finite() { last_own[p as usize] } else { -1 }
    }).collect())
}

/// [PY] strategy_clock.own_period_values: a live feed miss (STALE_CLOSE) is an own period with an unknown value, so
/// the carry stops there (-1) instead of reading the period before it.
fn last_completed_periods(close: &[f64]) -> Vec<i32> {
    close.iter().enumerate().scan(-1i32, |last, (p, c)| {
        if c.is_finite() { *last = p as i32; } else if c.to_bits() == STALE_CLOSE_BITS { *last = -1; }
        Some(*last)
    }).collect()
}

pub fn projection_map_buf(visible: &[i32], close: &crate::data::FloatBuf<'_>) -> Option<Vec<i32>> {
    if !spans_base_rows(visible) { return None; }
    let &last_visible = visible.iter().rfind(|&&p| p >= 0)?;
    let end = (last_visible as usize) + 1;
    let first = (0..end).position(|i| close.at(i).is_finite())?;
    if (first..end).all(|i| close.at(i).is_finite()) { return None; }
    let last_own = last_completed_periods_buf(close, end);
    Some(visible.iter().map(|&p| {
        if p < 0 { -1 } else { last_own[p as usize] }
    }).collect())
}

pub fn read_map_buf(visible: &[i32], close: &crate::data::FloatBuf<'_>, base_close: &crate::data::FloatBuf<'_>) -> Option<Vec<i32>> {
    if !spans_base_rows(visible) { return None; }
    if !visible.iter().enumerate().any(|(i, &p)| p >= 0 && close.at(p as usize).is_finite() != base_close.at(i).is_finite()) {
        return None;
    }
    let last_own = last_completed_periods_buf(close, close.len());
    Some(visible.iter().enumerate().map(|(i, &p)| {
        if p >= 0 && base_close.at(i).is_finite() { last_own[p as usize] } else { -1 }
    }).collect())
}

fn last_completed_periods_buf(close: &crate::data::FloatBuf<'_>, len: usize) -> Vec<i32> {
    let mut last = -1i32;
    (0..len).map(|p| {
        let c = close.at(p);
        if c.is_finite() { last = p as i32; } else if c.to_bits() == STALE_CLOSE_BITS { last = -1; }
        last
    }).collect()
}

/// The functions whose window follows the symbol's own bars. The others either take the physical bars already
/// (rt_ma, rt_sum, the RealTest EMA family, regressions, Median) or are not lookbacks.
pub fn reads_own_bars(name: &str, options: FunctionOptions) -> bool {
    crate::window::event_sources(name).is_some()
        || matches!(name, "highest" | "lowest" | "stddev" | "roc" | "rt_percentrank" | "cross" | "rt_cross" | "rt_counttrue"
                    | "rt_whentrue" | "rt_sumsince" | "rt_sumsince32" | "rt_peak" | "rt_peakbars" | "rt_trough"
                    | "rt_troughbars" | "barssince_all" | "highestsince" | "lowestsince")
        || (name == "ma" && options.available_count)
}

/// `funcs::call` of an own-bar function over the first `n` rows of a gappy symbol.
pub fn call(name: &str, cols: &[&[f64]], consts: &[Option<f64>], n: usize, options: FunctionOptions, first_row: usize,
            own: &OwnRows) -> Result<Vec<f64>, String> {
    let rows = &own.rows[..own.rows.partition_point(|&r| (r as usize) < n)];
    if let Some(sources) = crate::window::event_sources(name) {
        let control = |k: usize| consts.get(k).copied().flatten().ok_or_else(|| format!("{name}: control {k} must be a constant"));
        let params: Vec<f64> = (sources..cols.len()).map(control).collect::<Result<_, _>>()?;
        let readers: Vec<Box<dyn Fn(usize) -> f64 + '_>> = cols[..sources].iter()
            .map(|c| Box::new(move |k: usize| c[rows[k] as usize]) as Box<dyn Fn(usize) -> f64>).collect();
        let refs: Vec<&dyn Fn(usize) -> f64> = readers.iter().map(|b| b.as_ref()).collect();
        let mut out = vec![f64::NAN; n];
        for (place, &row) in rows.iter().enumerate() {
            let row = row as usize;
            out[row] = crate::window::at(name, &refs, &params, place, first_row + row, options.runtime_window, true)?;
        }
        return Ok(out);
    }
    let compact: Vec<Vec<f64>> = cols.iter()
        .map(|c| if c.is_empty() { Vec::new() } else { rows.iter().map(|&i| c[i as usize]).collect() })
        .collect();
    let compact_slices: Vec<&[f64]> = compact.iter().map(|c| c.as_slice()).collect();
    let mut result = crate::funcs::call(name, &compact_slices, consts, rows.len(), options, 0)?;
    if name == "stddev" && !options.precomputed && consts.get(1).copied().flatten().is_some_and(|w| (own.rows.len() as f64) < w) {
        // indicators_v2._roll_std_2d has no value on a source shorter than the window; on_own_rows gives it the
        // symbol's own bars, all of them (row 9, R2.11)
        result.iter_mut().for_each(|v| *v = f64::NAN);
    }
    if matches!(name, "highest" | "lowest" | "stddev" | "ma") {
        // an empty value on a real bar empties every window holding it, also an available-bar window
        let w = consts.get(1).copied().flatten().map_or(1, |v| v as usize);
        let mut missing = 0usize;
        for i in 0..result.len() {
            missing += usize::from(compact[0][i].is_nan());
            if i >= w { missing -= usize::from(compact[0][i - w].is_nan()); }
            if missing > 0 { result[i] = f64::NAN; }
        }
    }
    // Cross compares with NumPy: a row without a bar is false, not missing
    let mut out = vec![if name == "cross" { 0.0 } else { f64::NAN }; n];
    for (&row, value) in rows.iter().zip(result) { out[row as usize] = value; }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: f64 = f64::NAN;

    #[test]
    fn only_a_hole_gets_an_index() {
        assert!(OwnRows::of(&[1., 2., 3.]).is_none());
        assert!(OwnRows::of(&[N, 2., 3.]).is_none());
        assert!(OwnRows::of(&[1., 2., N]).is_none());
        assert!(OwnRows::of(&[N, N]).is_none());
        let own = OwnRows::of(&[1., N, 3., 4.]).unwrap();
        assert_eq!(own.rows, vec![0, 2, 3]);
        assert_eq!(own.place, vec![0, -1, 1, 2]);
    }

    #[test]
    fn a_lag_counts_own_bars() {
        let own = OwnRows::of(&[1., N, N, 4., 5.]).unwrap();
        assert_eq!(own.lag(3, 1), Some(0));
        assert_eq!(own.lag(4, 2), Some(0));
        assert_eq!(own.lag(4, 3), None);
        assert_eq!(own.lag(2, 1), None);
        assert_eq!(own.offset_bar(Some(2), 0.).unwrap(), Some(2));
        assert_eq!(own.offset_bar(Some(4), 1.9).unwrap(), Some(3));
        assert_eq!(own.offset_bar(Some(4), N).unwrap(), None);
    }

    #[test]
    fn the_bar_before_a_row_is_the_last_own_one() {
        let own = OwnRows::of(&[N, 2., N, N, 5.]).map(|own| [0, 1, 2, 3, 4, 5].map(|row| own.before(row)));
        assert_eq!(own.unwrap(), [None, None, Some(1), Some(1), Some(1), Some(4)]);
        let stale = OwnRows::of(&[1., f64::from_bits(STALE_CLOSE_BITS), 3.]).unwrap();
        assert_eq!(stale.before(2), Some(1), "a bar that was not delivered is a bar with an unknown value");
    }

    #[test]
    fn a_coarse_read_needs_a_base_bar_and_reads_the_last_completed_own_period() {
        let close = [N, 2., N, N, 5., N];
        let base_close = [N, 2., 2., N, N, 5., 5., 6.];
        assert_eq!(read_map(&[-1, 0, 1, 1, 2, 3, 4, 5], &close, &base_close).unwrap(),
                   vec![-1, -1, 1, -1, -1, 1, 4, 4]);
        assert!(read_map(&[0, 1, 1], &[1., 2.], &[1., 2., 2.]).is_none());
        assert!(read_map(&[0, 1, 2, 3, 4], &close, &base_close[..5]).is_none(), "one row per period");
    }

    #[test]
    fn a_stale_period_stops_the_carry() {
        let stale = f64::from_bits(STALE_CLOSE_BITS);
        // period 1 is a live feed miss: rows publishing it, and later rows without a newer period, read nothing
        let close = [1., stale, N, 4.];
        let base_close = [1., 1., stale, 3., 3., 4.];
        assert_eq!(read_map(&[-1, 0, 0, 1, 2, 3], &close, &base_close).unwrap(), vec![-1, 0, -1, -1, -1, 3]);
        assert_eq!(projection_map(&[0, 0, 1, 1, 2, 3], &close).unwrap(), vec![0, 0, -1, -1, -1, 3]);
    }
}
