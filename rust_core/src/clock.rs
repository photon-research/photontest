//! UTC days over the shared time grid (spec 4.1-4.2; [PY] source_clock._first_observed_windows and
//! strategy_clock.build_strategy_clock_plan for crypto 24/7 data without named sessions).
//!
//! A day is the grid rows whose bar ends fall on that UTC date. It is complete when its rows touch each other and it
//! is known complete at its own last bar (D17/Q6, [PY] source_clock._first_observed_sessions_complete): it reaches
//! midnight or holds the declared bars per session. A later day is future data, not proof that a day missing its
//! tail ended. A complete day decides on its last row; its values are visible from that row until the next day's
//! decision row. (Runs where a day publishes on the next day's first bar, with a calendar, or whose [PY] session days
//! are not UTC days (a local timezone, a session boundary) run [PY]'s own Daily plan as a SessionPlan instead.)
use crate::data::DAY_MS;
use serde::Deserialize;

/// Last executable bar of each completed session, indexed by execution row and symbol.
pub fn session_close_rows(
    ranges: &[(usize, usize, bool)], symbols: usize,
    executable: impl Fn(usize, usize) -> bool,
) -> std::collections::HashSet<(usize, usize)> {
    let mut last = std::collections::HashSet::new();
    for &(first, stop, complete) in ranges {
        if !complete { continue; }
        for j in 0..symbols {
            if let Some(t) = (first..stop).rev().find(|&t| executable(t, j)) {
                last.insert((t, j));
            }
        }
    }
    last
}

/// Resolved source/window facts. No expression values or trading decisions are supplied by Python.
#[derive(Debug, Clone, Deserialize)]
pub struct SessionPlan {
    pub owner: Vec<i32>,
    pub available: Vec<i32>,
    pub decision: Vec<bool>,
    pub next_execution: Vec<i32>,
    pub expiry: Vec<i32>,
    pub starts: Vec<i64>,
    pub ends: Vec<i64>,
    pub complete: Vec<bool>,
    /// A Daily/Weekly/Monthly period: its bar is built from the bars a symbol has there; an intraday one needs all.
    pub daily: bool,
    pub supplied: Option<Vec<[Option<f64>; 5]>>,
    /// Row 5 (Import Parent without a Session): the supplied Daily source's OHLCV per period, the producer of every
    /// symbol on this clock ([PY] expression_preparation._supplied_daily_context). Unlike `supplied` (a Daily-only
    /// symbol's own execution source) executions stay on the symbol's fine bars.
    #[serde(default)]
    pub producer: Option<Vec<[Option<f64>; 5]>>,
}

impl SessionPlan {
    /// The period values a supplied source gives this clock (Daily-only execution or a Parent producer).
    pub fn given_rows(&self) -> Option<&Vec<[Option<f64>; 5]>> { self.supplied.as_ref().or(self.producer.as_ref()) }
    pub fn source(&self, row: usize) -> Option<usize> {
        self.decision.iter().enumerate().take(row).rev()
            .find_map(|(r, &due)| (due && self.next_execution[r] == row as i32).then_some(r))
    }
    pub fn held(&self, entry: usize, row: usize) -> f64 {
        if row <= entry { return 0.0; }
        self.decision[entry + 1..=row].iter().filter(|&&v| v).count() as f64
    }
}

#[derive(Debug, Clone)]
pub struct DayPlan {
    /// Day index of every grid row.
    pub day_of_row: Vec<usize>,
    /// First and last grid row of each day.
    pub first_row: Vec<usize>,
    pub last_row: Vec<usize>,
    pub complete: Vec<bool>,
    /// For each grid row: the latest complete day whose decision row is at or before it, or -1.
    pub visible_day: Vec<i64>,
    /// True on the decision (last) row of a complete day.
    pub is_decision: Vec<bool>,
}

impl DayPlan {
    /// `session_bars`: the declared source bars per session ([PY] _first_observed_session_bars), if known.
    pub fn build(grid_ms: &[i64], bar_ms: i64, session_bars: Option<usize>) -> DayPlan {
        let n = grid_ms.len();
        let mut day_of_row = Vec::with_capacity(n);
        let mut first_row = Vec::new();
        let mut last_row = Vec::new();
        let mut day_keys: Vec<i64> = Vec::new();
        for (r, &t) in grid_ms.iter().enumerate() {
            let key = (t + bar_ms - 1).div_euclid(DAY_MS);
            if day_keys.last() != Some(&key) {
                day_keys.push(key);
                first_row.push(r);
                last_row.push(r);
            }
            *last_row.last_mut().unwrap() = r;
            day_of_row.push(day_keys.len() - 1);
        }
        let days = day_keys.len();
        let complete: Vec<bool> = (0..days)
            .map(|k| {
                let (a, b) = (first_row[k], last_row[k]);
                let contiguous = (a..b).all(|r| grid_ms[r + 1] == grid_ms[r] + bar_ms);
                let reaches_end = grid_ms[b] + bar_ms == (day_keys[k] + 1) * DAY_MS;
                contiguous && (reaches_end || session_bars == Some(b - a + 1))
            })
            .collect();
        let mut is_decision = vec![false; n];
        for k in 0..days {
            if complete[k] {
                is_decision[last_row[k]] = true;
            }
        }
        let mut visible_day = vec![-1i64; n];
        let mut current = -1i64;
        for r in 0..n {
            if is_decision[r] {
                current = day_of_row[r] as i64;
            }
            visible_day[r] = current;
        }
        DayPlan { day_of_row, first_row, last_row, complete, visible_day, is_decision }
    }

    pub fn days(&self) -> usize {
        self.first_row.len()
    }

    /// The row a day-k order executes on: the first row of day k+1 (None for the last day).
    pub fn next_execution_row(&self, k: usize) -> Option<usize> {
        if k + 1 < self.days() { Some(self.first_row[k + 1]) } else { None }
    }

    /// The first row at or beyond the end of day k+1: an order from day k is cancelled at this row's start.
    pub fn expiry_row(&self, k: usize) -> usize {
        if k + 2 < self.days() { self.first_row[k + 2] } else { self.last_row.last().map_or(0, |r| r + 1) }
    }
}

/// Observed ISO weeks on a daily grid ([PY] strategy_clock.build_strategy_clock_plan).
/// A following week proves completion; the first week additionally requires a Monday start.
#[derive(Debug, Clone)]
pub struct WeekPlan {
    pub week_of_row: Vec<usize>,
    pub first_row: Vec<usize>,
    pub last_row: Vec<usize>,
    pub complete: Vec<bool>,
    pub visible_week: Vec<i64>,
    pub is_decision: Vec<bool>,
}

impl WeekPlan {
    pub fn build(grid_ms: &[i64]) -> WeekPlan {
        let mut week_of_row = Vec::with_capacity(grid_ms.len());
        let mut first_row = Vec::new();
        let mut last_row = Vec::new();
        let mut previous = None;
        for (row, &time) in grid_ms.iter().enumerate() {
            // The epoch is Thursday: shifting by three days groups Monday through Sunday,
            // including ISO weeks spanning a Gregorian year boundary.
            let week = (time.div_euclid(DAY_MS) + 3).div_euclid(7);
            if previous != Some(week) {
                first_row.push(row);
                last_row.push(row);
                previous = Some(week);
            }
            *last_row.last_mut().unwrap() = row;
            week_of_row.push(first_row.len() - 1);
        }
        let weeks = first_row.len();
        let leading_proven = grid_ms.first().is_some_and(|t| (t.div_euclid(DAY_MS) + 3).rem_euclid(7) == 0);
        let complete: Vec<bool> = (0..weeks).map(|k| k + 1 < weeks && (k > 0 || leading_proven)).collect();
        let mut is_decision = vec![false; grid_ms.len()];
        for k in 0..weeks {
            if complete[k] { is_decision[last_row[k]] = true; }
        }
        let mut visible_week = vec![-1; grid_ms.len()];
        let mut current = -1;
        for row in 0..grid_ms.len() {
            if is_decision[row] { current = week_of_row[row] as i64; }
            visible_week[row] = current;
        }
        WeekPlan { week_of_row, first_row, last_row, complete, visible_week, is_decision }
    }

    pub fn weeks(&self) -> usize { self.first_row.len() }

    pub fn next_execution_row(&self, k: usize) -> Option<usize> {
        if k + 1 < self.weeks() { Some(self.first_row[k + 1]) } else { None }
    }

    pub fn expiry_row(&self, k: usize) -> usize {
        if k + 2 < self.weeks() { self.first_row[k + 2] } else { self.last_row.last().map_or(0, |r| r + 1) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn days_decisions_visibility() {
        let h = 3_600_000;
        // day 0 starts at 13:00 (partial but complete), day 1 full, day 2 ends at 05:00 (incomplete last day)
        let grid: Vec<i64> = (13..24 + 24 + 6).map(|k| k as i64 * h).collect();
        let p = DayPlan::build(&grid, h, None);
        assert_eq!(p.days(), 3);
        assert_eq!(p.complete, vec![true, true, false]);
        assert!(p.is_decision[10]); // 23:00 of day 0
        assert_eq!(p.visible_day[9], -1);
        assert_eq!(p.visible_day[10], 0);
        assert_eq!(p.visible_day[11], 0);
        assert_eq!(p.visible_day[34], 1);
        assert_eq!(p.next_execution_row(0), Some(11));
        assert_eq!(p.expiry_row(0), 35);
        assert_eq!(p.expiry_row(1), grid.len());
    }

    #[test]
    fn a_missing_hour_makes_the_day_incomplete() {
        let h = 3_600_000;
        let grid: Vec<i64> = (0..48).filter(|&k| k != 30).map(|k| k as i64 * h).collect();
        let p = DayPlan::build(&grid, h, None);
        assert_eq!(p.complete, vec![true, false]);
    }

    #[test]
    fn a_day_is_complete_at_its_own_last_bar_only_from_a_declaration() {
        // D17/Q6: 09:00-15:00 bars (7 per day). Day 1 misses its 15:00 tail; day 2 is the final day.
        let h = 3_600_000;
        let grid: Vec<i64> = (0..3i64).flat_map(|d| (9..16).map(move |k| d * DAY_MS + k * h))
            .filter(|&t| t != DAY_MS + 15 * h).collect();
        // The next day is not proof: day 1 stays incomplete, the final full day completes at its last bar.
        let p = DayPlan::build(&grid, h, Some(7));
        assert_eq!(p.complete, vec![true, false, true]);
        assert!(p.is_decision[6] && !p.is_decision[12] && p.is_decision[19]);
        assert_eq!(p.visible_day[13], 0);
        assert_eq!(p.visible_day[19], 2);
        // Without a declaration only midnight completes a day.
        assert_eq!(DayPlan::build(&grid, h, None).complete, vec![false, false, false]);
        assert_eq!(DayPlan::build(&grid, h, Some(6)).complete, vec![false, true, false]);
    }

    #[test]
    fn weekly_boundaries_use_observed_rows_and_suppress_unproven_ends() {
        // 2024-01-01 is a Monday. Omit Friday and the weekend: Thursday still closes the week.
        let monday = 19_723 * DAY_MS;
        let grid: Vec<_> = [0, 1, 2, 3, 7, 8, 10, 11, 14].iter().map(|d| monday + d * DAY_MS).collect();
        let plan = WeekPlan::build(&grid);
        assert_eq!(plan.complete, vec![true, true, false]);
        assert_eq!(plan.is_decision, vec![false, false, false, true, false, false, false, true, false]);
        assert_eq!(plan.visible_week, vec![-1, -1, -1, 0, 0, 0, 0, 1, 1]);
        assert_eq!(plan.next_execution_row(0), Some(4));
        assert_eq!(plan.expiry_row(0), 8);
        let partial = WeekPlan::build(&grid[1..]);
        assert_eq!(partial.complete, vec![false, true, false]);
        assert_eq!(partial.visible_week, vec![-1, -1, -1, -1, -1, -1, 1, 1]);
        assert_eq!(WeekPlan::build(&[]).weeks(), 0);
    }
}
