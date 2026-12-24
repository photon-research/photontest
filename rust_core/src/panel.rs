//! Staged static evaluation on the union calendar. Only the retained columns are
//! projected back to each symbol's long slice; engine.rs keeps its per-symbol API.
use std::collections::HashSet;
use std::sync::Arc;
use rayon::prelude::*;
use crate::data::{bar_day, Bars, ColData, Symbol, TimeBuf, DAY_MS};
use crate::eval::SymbolEval;
use crate::ir::{Clock, Op, Program};
use crate::own::STALE_CLOSE_BITS;

fn completed_days(times: &[i64], daily: &Bars<'_>, bar_ms: i64) -> Vec<i32> {
    let first = daily.c.position(|c| c.is_finite()).unwrap_or(daily.len()) as i32;
    let mut out = Vec::with_capacity(times.len());
    let mut d: i32 = -1;
    for &t in times {
        let end = t + bar_ms;
        while ((d + 1) as usize) < daily.len() && daily.t[(d + 1) as usize] + DAY_MS <= end {
            d += 1;
        }
        out.push(if d >= first { d } else { -1 });
    }
    out
}

/// Sorted distinct base timestamps across all symbols, without flattening every row into one Vec.
pub fn build_grid(symbols: &[Symbol<'_>]) -> Vec<i64> {
    let Some(longest) = symbols.iter().enumerate().max_by_key(|(_, s)| s.base.len()).map(|(i, _)| i) else {
        return Vec::new();
    };
    let mut grid = symbols[longest].base.t.to_vec();
    grid.dedup();
    let mut scratch: Vec<i64> = Vec::new();
    for (idx, s) in symbols.iter().enumerate() {
        if idx == longest || s.base.t.is_empty() { continue; }
        let ts = &s.base.t;
        if !grid.is_empty() && ts[0] >= grid[0] && ts[ts.len() - 1] <= grid[grid.len() - 1] {
            if let Ok(pos) = grid.binary_search(&ts[0]) {
                if pos + ts.len() <= grid.len() && grid[pos..pos + ts.len()] == **ts {
                    continue;
                }
            }
        }
        scratch.clear();
        scratch.reserve(grid.len().max(ts.len()));
        let (mut i, mut j) = (0usize, 0usize);
        while i < grid.len() && j < ts.len() {
            let (a, b) = (grid[i], ts[j]);
            let v = if a < b { i += 1; a } else if b < a { j += 1; b } else { i += 1; j += 1; a };
            if scratch.last() != Some(&v) { scratch.push(v); }
        }
        for &a in &grid[i..] { if scratch.last() != Some(&a) { scratch.push(a); } }
        for &b in &ts[j..] { if scratch.last() != Some(&b) { scratch.push(b); } }
        std::mem::swap(&mut grid, &mut scratch);
    }
    grid
}

/// Returns `(grid, n_days)` where `grid` is the sorted distinct base timestamps of the whole panel
/// and `n_days` is the length of the union UTC day grid. Each symbol stores its `daily` bars sparsely
/// over its active day span `[first_day..=last_day]`.
pub fn daily_grid(symbols: &mut [Symbol<'_>], bar_ms: i64, observed_days: bool, session_bars: Option<usize>) -> (Vec<i64>, usize) {
    let grid = build_grid(symbols);
    // the day of each bar's end instant, as each symbol's daily bars (data::build_symbol) and DayPlan
    let mut days_vec: Vec<i64> = grid.iter().map(|&t| bar_day(t, bar_ms)).collect();
    days_vec.dedup();
    let n_days = days_vec.len();
    let days: Arc<[i64]> = Arc::from(days_vec);
    let plan = crate::clock::DayPlan::build(if observed_days { &grid } else { &[] }, bar_ms, session_bars);
    let visible_day_idx: Vec<i32> = if observed_days {
        (0..plan.days()).map(|v| {
            let day = bar_day(grid[plan.first_row[v]], bar_ms);
            days.binary_search(&day).unwrap() as i32
        }).collect()
    } else { Vec::new() };
    let incomplete_days: Vec<(usize, i64)> = if observed_days && bar_ms < DAY_MS {
        (0..plan.days()).filter(|&k| !plan.complete[k]).map(|k| {
            let day = bar_day(grid[plan.first_row[k]], bar_ms);
            (days.binary_search(&day).unwrap(), day)
        }).collect()
    } else { Vec::new() };
    symbols.par_iter_mut().for_each(|sym| {
        if sym.base.t.is_empty() {
            sym.first_day = 0;
            sym.daily = Bars::default();
            sym.base_day.clear();
            sym.base_to_daily.clear();
            return;
        }
        let first_day = days.binary_search(&bar_day(sym.base.t[0], bar_ms)).unwrap();
        let last_day = days.binary_search(&bar_day(*sym.base.t.last().unwrap(), bar_ms)).unwrap();
        let span = last_day - first_day + 1;
        sym.first_day = first_day;
        let mut do_ = vec![f64::NAN; span];
        let mut dh = vec![f64::NAN; span];
        let mut dl = vec![f64::NAN; span];
        let mut dc = vec![f64::NAN; span];
        let mut dv = vec![f64::NAN; span];
        let mut index = Vec::with_capacity(sym.daily.len());
        let mut d_cursor = first_day;
        for i in 0..sym.daily.len() {
            let target = sym.daily.t[i];
            while days[d_cursor] < target { d_cursor += 1; }
            let k = d_cursor - first_day;
            index.push(k as i32);
            do_[k] = sym.daily.o(i); dh[k] = sym.daily.h(i); dl[k] = sym.daily.l(i);
            dc[k] = sym.daily.c(i); dv[k] = sym.daily.v(i);
        }
        if !incomplete_days.is_empty() {
            let stale_days: Vec<i64> = if sym.base.c.any(|c| c.to_bits() == STALE_CLOSE_BITS) {
                (0..sym.base.len()).filter(|&i| sym.base.c(i).to_bits() == STALE_CLOSE_BITS)
                    .map(|i| bar_day(sym.base.t[i], bar_ms)).collect()
            } else { Vec::new() };
            for &(d, day) in &incomplete_days {
                if d < first_day || d > last_day { continue; }
                let ld = d - first_day;
                do_[ld] = f64::NAN; dh[ld] = f64::NAN; dl[ld] = f64::NAN; dc[ld] = f64::NAN; dv[ld] = f64::NAN;
                if stale_days.contains(&day) { dc[ld] = f64::from_bits(STALE_CLOSE_BITS); }
            }
        }
        sym.daily = Bars {
            t: TimeBuf::Shared { data: days.clone(), offset: first_day, len: span },
            o: do_.into(), h: dh.into(), l: dl.into(), c: dc.into(), v: dv.into(), dry: None,
        };
        for d in sym.base_day.iter_mut().filter(|d| **d >= 0) { *d = index[*d as usize]; }
        if observed_days {
            let first_local = sym.daily.c.position(|c| c.is_finite()).unwrap_or(sym.daily.len()) as i32;
            let first_global = first_day as i32 + first_local;
            let last_global = last_day as i32;
            let mut r = grid.binary_search(&sym.base.t[0]).unwrap();
            sym.base_to_daily = sym.base.t.iter().map(|&t| {
                while grid[r] < t { r += 1; }
                let visible = plan.visible_day[r];
                if visible < 0 { return -1; }
                let idx = visible_day_idx[visible as usize];
                if idx >= first_global && idx <= last_global { idx - first_day as i32 } else { -1 }
            }).collect();
        } else {
            sym.base_to_daily = completed_days(&sym.base.t, &sym.daily, bar_ms);
        }
    });
    (grid, n_days)
}

/// Prepare weekly producers on daily input. Aggregates directly from `sym.daily` if present, or directly
/// from `sym.base` when `daily_grid` was skipped (saves building dense daily bars on daily stock universes).
/// Stores each symbol's weekly bars sparsely over its active week span `[first_week..=last_week]`.
/// Returns the global week count `plan.weeks()`.
pub fn weekly_grid(symbols: &mut [Symbol<'_>], grid: &[i64], bar_ms: i64) -> Result<usize, String> {
    if bar_ms != DAY_MS { return Err("weekly producer requires daily base bars".into()); }
    let mut days: Vec<i64> = grid.iter().map(|&t| bar_day(t, bar_ms)).collect();
    days.dedup();
    let plan = crate::clock::WeekPlan::build(&days);
    let n_weeks = plan.weeks();
    let week_starts: Arc<[i64]> = Arc::from(plan.first_row.iter().map(|&r| days[r]).collect::<Vec<_>>());
    let mut day_to_week = vec![0usize; days.len()];
    for w in 0..n_weeks {
        for r in plan.first_row[w]..=plan.last_row[w] {
            day_to_week[r] = w;
        }
    }
    symbols.par_iter_mut().for_each(|sym| {
        if sym.base.t.is_empty() {
            sym.first_week = 0;
            sym.weekly = Bars::default();
            sym.base_week_visible.clear();
            sym.base_to_weekly.clear();
            return;
        }
        let first_d = days.binary_search(&bar_day(sym.base.t[0], bar_ms)).unwrap();
        let last_d = days.binary_search(&bar_day(*sym.base.t.last().unwrap(), bar_ms)).unwrap();
        let first_week = day_to_week[first_d];
        let last_week = day_to_week[last_d];
        let span = last_week - first_week + 1;
        sym.first_week = first_week;
        let mut wo = vec![f64::NAN; span];
        let mut wh = vec![f64::NAN; span];
        let mut wl = vec![f64::NAN; span];
        let mut wc = vec![f64::NAN; span];
        let mut wv = vec![f64::NAN; span];
        if !sym.daily.t.is_empty() {
            let daily = &sym.daily;
            let fd = sym.first_day;
            let ld = fd + daily.len();
            for week in first_week..=last_week {
                let lw = week - first_week;
                let row_lo = plan.first_row[week].max(fd);
                let row_hi = (plan.last_row[week] + 1).min(ld);
                for row in row_lo..row_hi {
                    let i = row - fd;
                    let (do_, dh, dl, dc, dv) = (daily.o(i), daily.h(i), daily.l(i), daily.c(i), daily.v(i));
                    if !(do_.is_finite() && dh.is_finite() && dl.is_finite() && dc.is_finite() && dv.is_finite()) {
                        if dc.to_bits() == STALE_CLOSE_BITS && wc[lw].is_nan() {
                            wc[lw] = dc;
                        }
                        continue;
                    }
                    if !wc[lw].is_finite() {
                        wo[lw] = do_; wh[lw] = dh; wl[lw] = dl; wv[lw] = 0.;
                    } else {
                        wh[lw] = wh[lw].max(dh);
                        wl[lw] = wl[lw].min(dl);
                    }
                    wc[lw] = dc;
                    wv[lw] += dv;
                }
            }
        } else {
            let base = &sym.base;
            let mut d_cursor = first_d;
            for i in 0..base.len() {
                let day = bar_day(base.t[i], bar_ms);
                while days[d_cursor] < day { d_cursor += 1; }
                let lw = day_to_week[d_cursor] - first_week;
                let (bo, bh, bl, bc, bv) = (base.o(i), base.h(i), base.l(i), base.c(i), base.v(i));
                if !(bo.is_finite() && bh.is_finite() && bl.is_finite() && bc.is_finite() && bv.is_finite()) {
                    if bc.to_bits() == STALE_CLOSE_BITS && wc[lw].is_nan() {
                        wc[lw] = bc;
                    }
                    continue;
                }
                if !wc[lw].is_finite() {
                    wo[lw] = bo; wh[lw] = bh; wl[lw] = bl; wv[lw] = 0.;
                } else {
                    wh[lw] = wh[lw].max(bh);
                    wl[lw] = wl[lw].min(bl);
                }
                wc[lw] = bc;
                wv[lw] += bv;
            }
        }
        let mut d_cursor = first_d;
        sym.base_week_visible = sym.base.t.iter().map(|&t| {
            let day = t.div_euclid(DAY_MS) * DAY_MS;
            while days[d_cursor] < day { d_cursor += 1; }
            let w = plan.visible_week[d_cursor];
            if w >= first_week as i64 && w <= last_week as i64 { (w - first_week as i64) as i32 } else { -1 }
        }).collect();
        sym.base_to_weekly = sym.base_week_visible.iter()
            .map(|&visible| if visible >= 0 && wc[visible as usize].is_finite() { visible } else { -1 }).collect();
        sym.weekly = Bars {
            t: TimeBuf::Shared { data: week_starts.clone(), offset: first_week, len: span },
            o: wo.into(), h: wh.into(), l: wl.into(), c: wc.into(), v: wv.into(), dry: None,
        };
    });
    Ok(n_weeks)
}

fn needed(program: &Program, roots: &[usize]) -> HashSet<usize> {
    fn visit(p: &Program, id: usize, out: &mut HashSet<usize>) {
        if !out.insert(id) { return; }
        for &a in &p.nodes[id].args { visit(p, a, out); }
        if let Op::SelfRef(root) = p.nodes[id].op { visit(p, root, out); }
    }
    let mut out = HashSet::new();
    for &id in roots { visit(program, id, &mut out); }
    out
}

/// `grid`: the sorted distinct base timestamps of `symbols` (from `daily_grid` or `build_grid`).
pub fn prepare(program: &Program, symbols: &mut [Symbol<'_>], roots: &[usize], grid: &[i64], n_days: usize, n_weeks: usize) -> Result<(), String> {
    if roots.iter().any(|&id| id >= program.nodes.len()) { return Err("requested node is absent".into()); }
    let needed = needed(program, roots);
    let first: Vec<usize> = symbols.iter()
        .map(|s| s.base.t.first().map_or(0, |t| grid.binary_search(t).unwrap())).collect();
    let first_day: Vec<usize> = symbols.iter().map(|s| s.first_day).collect();
    let first_week: Vec<usize> = symbols.iter().map(|s| s.first_week).collect();
    let rows_of = |clock: Clock| -> usize {
        match clock { Clock::Base => grid.len(), Clock::Daily => n_days, Clock::Weekly => n_weeks,
            Clock::Named(_) => grid.len() }
    };
    let offset_of = |clock: Clock, j: usize| -> usize {
        match clock { Clock::Base => first[j], Clock::Daily => first_day[j], Clock::Weekly => first_week[j],
            Clock::Named(_) => 0 }
    };
    let mut barriers: Vec<usize> = needed.iter().copied()
        .filter(|&id| { let n = &program.nodes[id]; !n.position && !n.portfolio && matches!(n.op, Op::Cross(..) | Op::Extern(_) | Op::Dense) })
        .collect();
    barriers.sort_unstable(); // ids are topological: a barrier's inputs come before it
    let has_dense = barriers.iter().any(|&id| matches!(program.nodes[id].op, Op::Dense));
    for id in barriers {
        let node = &program.nodes[id];
        let clock = node.clock;
        if matches!(node.op, Op::Dense) {
            // a late lister's value over its grid view, read back on its own rows (the others hold every row:
            // eval.rs reads x itself); a Dense column inside x is recomputed on the view
            let dense = |k: usize| matches!(program.nodes[k].op, Op::Dense);
            let columns: Vec<Option<Vec<f64>>> = symbols.par_iter().enumerate().map(|(j, sym)| {
                if first[j] == 0 || sym.base.is_empty() { return Ok(None); }
                let view = sym.grid_view(grid, first[j], dense);
                let column = SymbolEval::new(program, &view).arg(id, 0)?;
                Ok(Some(column[first[j]..].to_vec()))
            }).collect::<Result<_, String>>()?;
            for (sym, column) in symbols.iter_mut().zip(columns) {
                if let Some(column) = column { sym.columns.insert(id, ColData::Dense(column)); }
            }
            continue;
        }
        if let Clock::Named(k) = clock {
            prepare_named_barrier(program, symbols, id, k)?;
            continue;
        }
        // a cached Extern column is the symbol's slice: a grid view (`Op::Dense`) needs the whole-grid column
        let reuse = symbols.first().and_then(|s| s.reuse)
            .filter(|_| program.reusable[id] && !(has_dense && matches!(node.op, Op::Extern(_))));
        let cached: Option<Vec<_>> = reuse.and_then(|data| symbols.iter()
            .map(|s| crate::cache::get(data, program.keys[id], s.index)).collect());
        if let Some(columns) = cached.as_ref().filter(|_| !crate::cache::check()) {
            for (sym, column) in symbols.iter_mut().zip(columns) {
                let len = column.len();
                sym.columns.insert(id, ColData::Shared { data: column.clone(), offset: 0, len });
            }
            continue;
        }
        let local = |j: usize, r: usize, len: usize| -> Option<usize> {
            r.checked_sub(offset_of(clock, j)).filter(|&i| i < len)
        };
        match &node.op {
            Op::Cross(name, realtest) => {
                let has_filter = node.args.len() > 1;
                let use_counts = crate::eval::node_use_counts(program, &node.args);
                let inputs: Vec<(Vec<f64>, Option<Vec<f64>>)> = symbols.par_iter()
                    .map_init(crate::eval::VecPool::default, |pool, sym| {
                        let mut e = SymbolEval::with_pool(program, sym, std::mem::take(pool), &use_counts);
                        let res = (|| -> Result<_, String> {
                            let values = e.arg(id, 0)?;
                            let filter = if has_filter { Some(e.arg(id, 1)?) } else { None };
                            Ok((values, filter))
                        })();
                        *pool = e.into_pool();
                        res
                    }).collect::<Result<_, String>>()?;
                let n_rows = rows_of(clock);
                let syms: &[Symbol<'_>] = symbols;
                if matches!(name.as_str(), "rank" | "pctrank" | "rtpctrank") {
                    let tie_by_name = if name == "rank" { *realtest } else { name == "rtpctrank" };
                    let mut outputs: Vec<Vec<f64>> = inputs.iter().map(|(x, _)| vec![f64::NAN; x.len()]).collect();
                    let row_ranks = |valid: &mut Vec<(usize, usize)>, r: usize| -> Vec<(usize, usize, f64)> {
                        valid.clear();
                        for (j, (x, filter)) in inputs.iter().enumerate() {
                            if let Some(i) = local(j, r, x.len()) {
                                let ok = match filter {
                                    Some(f) => !f[i].is_nan() && f[i] != 0.0,
                                    None => syms[j].bars(clock).c(i).is_finite(),
                                };
                                if x[i].is_finite() && ok { valid.push((j, i)); }
                            }
                        }
                        if valid.is_empty() { return Vec::new(); }
                        valid.sort_by(|&(a, ia), &(b, ib)| inputs[b].0[ib].partial_cmp(&inputs[a].0[ia]).unwrap()
                            .then_with(|| if tie_by_name { syms[a].name.cmp(&syms[b].name) } else { a.cmp(&b) }));
                        let mut ranks = Vec::with_capacity(valid.len());
                        let mut k = 0;
                        while k < valid.len() {
                            let mut end = k + 1;
                            if !tie_by_name {
                                let v = inputs[valid[k].0].0[valid[k].1];
                                while end < valid.len() && inputs[valid[end].0].0[valid[end].1] == v { end += 1; }
                            }
                            for &(j, i) in &valid[k..end] { ranks.push((j, i, rank_value(name, valid.len(), k, end))); }
                            k = end;
                        }
                        ranks
                    };
                    for lo in (0..n_rows).step_by(256) {
                        let batch: Vec<Vec<(usize, usize, f64)>> = (lo..(lo + 256).min(n_rows)).into_par_iter()
                            .map_init(|| Vec::with_capacity(inputs.len()), |valid, r| row_ranks(valid, r)).collect();
                        for ranks in batch {
                            for (j, i, rank) in ranks { outputs[j][i] = rank; }
                        }
                    }
                    drop(inputs);
                    for (sym, out) in symbols.iter_mut().zip(outputs) { sym.columns.insert(id, ColData::Dense(out)); }
                } else {
                    let n_syms = inputs.len();
                    struct AggScratch {
                        valid: Vec<(usize, f64)>,
                        f64_row: Vec<f64>,
                        f64_sq: Vec<f64>,
                        f32_row: Vec<f32>,
                    }
                    let shared: Vec<f64> = (0..n_rows).into_par_iter()
                        .map_init(
                            || AggScratch {
                                valid: Vec::with_capacity(n_syms),
                                f64_row: Vec::new(),
                                f64_sq: Vec::new(),
                                f32_row: Vec::new(),
                            },
                            |sc, r| {
                                sc.valid.clear();
                                for (j, (x, filter)) in inputs.iter().enumerate() {
                                    if let Some(i) = local(j, r, x.len()) {
                                        let ok = match filter {
                                            Some(f) => !f[i].is_nan() && f[i] != 0.0,
                                            None => syms[j].bars(clock).c(i).is_finite(),
                                        };
                                        if x[i].is_finite() && ok { sc.valid.push((j, x[i])); }
                                    }
                                }
                                if sc.valid.is_empty() { return f64::NAN; }
                                if matches!(name.as_str(), "sum" | "avg" | "sum32" | "avg32") {
                                    sum_avg_buf(name, &sc.valid, n_syms, &mut sc.f64_row, &mut sc.f32_row)
                                } else {
                                    row_aggregate_buf(name, &sc.valid, n_syms, &mut sc.f64_row, &mut sc.f64_sq)
                                }
                            },
                        ).collect();
                    drop(inputs);
                    let shared: Arc<[f64]> = Arc::from(shared);
                    for (j, sym) in symbols.iter_mut().enumerate() {
                        let len = sym.bars(clock).len();
                        let offset = offset_of(clock, j);
                        sym.columns.insert(id, ColData::Shared { data: shared.clone(), offset, len });
                    }
                }
            }
            Op::Extern(name) => {
                let source = symbols.iter().position(|s| s.name.eq_ignore_ascii_case(name))
                    .ok_or_else(|| format!("Extern symbol {name:?} is absent"))?;
                let mut column = SymbolEval::new(program, &symbols[source]).arg(id, 0)?;
                let closes = &symbols[source].bars(clock).c;
                for (i, value) in column.iter_mut().enumerate() { if !closes.at(i).is_finite() { *value = f64::NAN; } }
                let n_rows = rows_of(clock);
                let src_off = offset_of(clock, source);
                let mut grid_col = vec![f64::NAN; n_rows];
                grid_col[src_off..src_off + column.len()].copy_from_slice(&column);
                let shared: Arc<[f64]> = Arc::from(grid_col);
                for (j, sym) in symbols.iter_mut().enumerate() {
                    let len = sym.bars(clock).len();
                    let offset = offset_of(clock, j);
                    sym.columns.insert(id, ColData::Shared { data: shared.clone(), offset, len });
                }
            }
            _ => unreachable!(),
        }
        if let Some(data) = reuse {
            for sym in symbols.iter() {
                let column = sym.columns[&id].as_f64_slice().expect("panel barrier column is f64");
                match &cached {
                    Some(columns) => crate::cache::verify(program.keys[id], sym.index, &columns[sym.index], column)?,
                    None => crate::cache::put(data, program.keys[id], sym.index, column),
                }
            }
        }
    }
    Ok(())
}

fn prepare_named_barrier(program: &Program, symbols: &mut [Symbol<'_>], id: usize, k: usize) -> Result<(), String> {
    let node = &program.nodes[id];
    if let Op::Extern(name) = &node.op {
        if !symbols.iter().any(|sym| sym.name.eq_ignore_ascii_case(name)) {
            return Err(format!("Extern symbol {name:?} is absent"));
        }
    }
    let inputs: Vec<Vec<f64>> = symbols.iter().map(|sym| SymbolEval::new(program, sym).arg(id, 0))
        .collect::<Result<_, _>>()?;
    let filters: Vec<Vec<f64>> = symbols.iter().map(|sym| {
        if node.args.len() > 1 { SymbolEval::new(program, sym).arg(id, 1) }
        else { Ok(sym.named[k].bars.c.iter().map(|v| v.is_finite() as u8 as f64).collect()) }
    }).collect::<Result<_, _>>()?;
    let mut outputs: Vec<Vec<f64>> = inputs.iter().map(|x| vec![f64::NAN; x.len()]).collect();
    for (j, sym) in symbols.iter().enumerate() {
        for p in 0..outputs[j].len() {
            let plan = &sym.named[k].plan;
            let Some(r) = (0..plan.owner.len()).find(|&r| plan.decision[r] && plan.available[r] == p as i32) else { continue; };
            let mut valid = Vec::new();
            for (other, source) in symbols.iter().enumerate() {
                let native = &source.named[k];
                let visible = if native.plan.owner[r] >= 0 { native.plan.available[r] } else { -1 };
                if visible < 0 || !native.bars.c.get(visible as usize).is_some_and(|c| c.is_finite()) { continue; }
                let q = visible as usize;
                let value = inputs[other][q];
                if value.is_finite() && filters[other][q].is_finite() && filters[other][q] != 0.0 {
                    valid.push((other, value));
                }
            }
            outputs[j][p] = match &node.op {
                Op::Cross(name, realtest) if matches!(name.as_str(), "rank" | "pctrank" | "rtpctrank") => {
                    let tie_by_name = if name == "rank" { *realtest } else { name == "rtpctrank" };
                    valid.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(||
                        if tie_by_name { symbols[a.0].name.cmp(&symbols[b.0].name) } else { a.0.cmp(&b.0) }));
                    if let Some(index) = valid.iter().position(|v| v.0 == j) {
                        let (k, end) = if tie_by_name { (index, index + 1) } else {
                            let value = valid[index].1;
                            (valid.iter().position(|v| v.1 == value).unwrap(),
                             valid.iter().rposition(|v| v.1 == value).unwrap() + 1)
                        };
                        rank_value(name, valid.len(), k, end)
                    } else { f64::NAN }
                }
                Op::Cross(name, _) if matches!(name.as_str(), "sum" | "avg" | "sum32" | "avg32") => {
                    if valid.is_empty() { f64::NAN } else { sum_avg(name, &valid, symbols.len()) }
                }
                Op::Cross(name, _) => if valid.is_empty() { f64::NAN } else { row_aggregate(name, &valid, symbols.len()) },
                Op::Extern(name) => valid.iter().find(|v| symbols[v.0].name.eq_ignore_ascii_case(name))
                    .map_or(f64::NAN, |v| v.1),
                _ => unreachable!(),
            };
        }
    }
    for (sym, out) in symbols.iter_mut().zip(outputs) { sym.columns.insert(id, ColData::Dense(out)); }
    Ok(())
}

/// One tie group at descending positions k..end of the row's n members ([PY] library rank_row and
/// compute_cross_sectional): #rank its average rank (a single place, by symbol name, in realtest mode); #rtpctrank
/// 100 * (n - rank) / (n - 1) on the RealTest rank, 100 for a single member; #pctrank the group's average ascending
/// rank / n * 100.
fn rank_value(name: &str, n: usize, k: usize, end: usize) -> f64 {
    let rank = (k + 1 + end) as f64 / 2.;
    match name {
        "rtpctrank" => if n == 1 { 100.0 } else { 100.0 * (n as f64 - rank) / (n as f64 - 1.0) },
        "pctrank" => ((2 * n + 1 - end - k) as f64 / 2. / n as f64) * 100.0,
        _ => rank,
    }
}

/// NumPy's pairwise add.reduce of one contiguous row (numpy/_core/src/umath/loops_utils.h.src pairwise_sum): fewer
/// than 8 values one by one from -0.0, up to 128 in 8 lanes then the remainder, longer rows split at a multiple of 8.
/// Generic over f32 / f64 so a float32 row adds in float32, as NumPy's FLOAT loop does.
fn pairwise<T: Copy + std::ops::Add<Output = T> + From<f32>>(values: &[T]) -> T {
    let n = values.len();
    if n < 8 { return values.iter().fold(T::from(-0.0), |sum, &value| sum + value); }
    if n > 128 {
        let middle = (n / 2) / 8 * 8;
        return pairwise(&values[..middle]) + pairwise(&values[middle..]);
    }
    let mut lanes: [T; 8] = std::array::from_fn(|i| values[i]);
    let mut i = 8;
    while i + 8 <= n {
        for lane in 0..8 { lanes[lane] = lanes[lane] + values[i + lane]; }
        i += 8;
    }
    let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for &value in &values[i..] { sum = sum + value; }
    sum
}

/// [PY] library._eval_cross_sectional_2d #sum / #avg: np.nansum / np.nanmean along the symbol axis of the C-order
/// (bars, symbols) matrix. Every symbol of the row takes part, a value that is missing or filtered out as 0.0, so
/// the row is summed pairwise over all `n_symbols` (probe 2026-11-20: 40 symbols differ from a sequential sum). A
/// float32 input ("sum32" / "avg32", lower.py) adds in float32, and its mean is numpy's float64 division of the
/// float32 total by the count, stored as float32 (_divide_by_count).
fn sum_avg_buf(name: &str, valid: &[(usize, f64)], n_symbols: usize, f64_row: &mut Vec<f64>, f32_row: &mut Vec<f32>) -> f64 {
    let count = valid.len() as f64;
    if matches!(name, "sum32" | "avg32") {
        f32_row.resize(n_symbols, 0.0);
        for &(j, v) in valid { f32_row[j] = v as f32; }
        let total = pairwise(f32_row);
        for &(j, _) in valid { f32_row[j] = 0.0; }
        return if name == "avg32" { (total as f64 / count) as f32 as f64 } else { total as f64 };
    }
    f64_row.resize(n_symbols, 0.0);
    for &(j, v) in valid { f64_row[j] = v; }
    let total = pairwise(f64_row);
    for &(j, _) in valid { f64_row[j] = 0.0; }
    if name == "avg" { total / count } else { total }
}

fn sum_avg(name: &str, valid: &[(usize, f64)], n_symbols: usize) -> f64 {
    let (mut r64, mut r32) = (Vec::new(), Vec::new());
    sum_avg_buf(name, valid, n_symbols, &mut r64, &mut r32)
}

fn row_aggregate_buf(name: &str, valid: &[(usize, f64)], n_symbols: usize, f64_row: &mut Vec<f64>, f64_sq: &mut Vec<f64>) -> f64 {
    let count = valid.len() as f64;
    match name {
        "count" => count,
        "highest" => valid.iter().map(|v| v.1).fold(f64::NEG_INFINITY, f64::max),
        "lowest" => valid.iter().map(|v| v.1).fold(f64::INFINITY, f64::min),
        "median" => {
            let mut values: Vec<f64> = valid.iter().map(|v| v.1).collect();
            values.sort_by(f64::total_cmp);
            let m = values.len() / 2;
            if values.len() % 2 == 1 { values[m] } else { (values[m - 1] + values[m]) / 2.0 }
        }
        "std" => {
            f64_row.resize(n_symbols, 0.0);
            for &(j, v) in valid { f64_row[j] = v; }
            let mean = pairwise(f64_row) / count;
            for &(j, _) in valid { f64_row[j] = 0.0; }
            f64_sq.resize(n_symbols, 0.0);
            for &(j, v) in valid { let d = v - mean; f64_sq[j] = d * d; }
            let var = pairwise(f64_sq) / count;
            for &(j, _) in valid { f64_sq[j] = 0.0; }
            var.sqrt()
        }
        _ => unreachable!("cross aggregate {name}"),
    }
}

fn row_aggregate(name: &str, valid: &[(usize, f64)], n_symbols: usize) -> f64 {
    let (mut r64, mut rsq) = (Vec::new(), Vec::new());
    row_aggregate_buf(name, valid, n_symbols, &mut r64, &mut rsq)
}
