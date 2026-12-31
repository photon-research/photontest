//! Optional Rust backtest core for PhotonTest. Python entry points only; the engine lives in submodules.
pub mod cache;
pub mod clock;
pub mod data;
pub mod engine;
pub mod eval;
pub mod funcs;
pub mod ir;
pub mod own;
pub mod panel;
pub mod prof;
pub mod rt;
pub mod strat;
pub mod stats;
pub mod window;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::types::PyDict;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(FromPyObject)]
enum FloatArray<'py> {
    F64(PyReadonlyArray1<'py, f64>),
    F32(PyReadonlyArray1<'py, f32>),
}

enum FloatSlice<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
}

impl<'a> FloatSlice<'a> {
    fn from_array(arr: &'a FloatArray<'_>) -> PyResult<Self> {
        match arr {
            FloatArray::F64(a) => Ok(FloatSlice::F64(a.as_slice()?)),
            FloatArray::F32(a) => Ok(FloatSlice::F32(a.as_slice()?)),
        }
    }
    #[inline]
    fn borrow_range(&self, a: usize, b: usize) -> data::FloatBuf<'a> {
        match self {
            FloatSlice::F64(s) => data::FloatBuf::Borrowed64(&s[a..b]),
            FloatSlice::F32(s) => data::FloatBuf::Borrowed32(&s[a..b]),
        }
    }
    fn digest_bytes(&self) -> &[u8] {
        match self {
            FloatSlice::F64(s) => bytes_of(s),
            FloatSlice::F32(s) => bytes_of(s),
        }
    }
}

#[derive(FromPyObject)]
enum ColumnInput<'py> {
    /// A single 1D grid series shared across all symbols on the node's clock: ("grid", array).
    Grid(String, PyReadonlyArray1<'py, f64>),
    Flat(PyReadonlyArray1<'py, f64>),
    Flat32(PyReadonlyArray1<'py, f32>),
    /// One row per symbol, on the node's own clock.
    Matrix(PyReadonlyArray2<'py, f64>),
    Symbols(Vec<Vec<f64>>),
}

enum PreparedCol<'a> {
    PerSymbol(Vec<Vec<f64>>),
    Flat64(&'a [f64]),
    Flat32(&'a [f32]),
    Grid(std::sync::Arc<[f64]>),
}

/// Numeric frame inputs already have the base panel's long layout: borrow them zero-copy without
/// copying into per-symbol `Vec<f64>`s; grid-uniform columns stay as one shared Arc<[f64]>.
fn prepared_columns<'a>(columns: &'a Option<HashMap<usize, ColumnInput<'_>>>, offsets: &[i64], program: &ir::Program)
    -> PyResult<Option<HashMap<usize, PreparedCol<'a>>>> {
    let Some(columns) = columns.as_ref() else { return Ok(None); };
    let total = offsets.last().copied().unwrap_or(0) as usize;
    columns.iter().map(|(&id, column)| {
        let prepared = match column {
            ColumnInput::Grid(tag, array) => {
                if tag != "grid" {
                    return Err(PyValueError::new_err(format!("extra column {id}: unknown tuple tag {tag:?}")));
                }
                let values = array.as_slice()?;
                PreparedCol::Grid(std::sync::Arc::from(values))
            }
            ColumnInput::Symbols(values) => PreparedCol::PerSymbol(values.clone()),
            ColumnInput::Matrix(array) => {
                let array = array.as_array();
                if array.nrows() != offsets.len().saturating_sub(1) {
                    return Err(PyValueError::new_err(format!("extra column {id}: one row per symbol is required")));
                }
                PreparedCol::PerSymbol(array.rows().into_iter().map(|row| row.to_vec()).collect())
            }
            ColumnInput::Flat(array) => {
                if program.nodes.get(id).is_none_or(|node| node.clock != ir::Clock::Base) {
                    return Err(PyValueError::new_err(format!("flat extra column {id}: requires a base-clock node")));
                }
                let values = array.as_slice()?;
                if values.len() != total {
                    return Err(PyValueError::new_err(format!("flat extra column {id}: length differs from the base panel")));
                }
                PreparedCol::Flat64(values)
            }
            ColumnInput::Flat32(array) => {
                if program.nodes.get(id).is_none_or(|node| node.clock != ir::Clock::Base) {
                    return Err(PyValueError::new_err(format!("flat extra column {id}: requires a base-clock node")));
                }
                let values = array.as_slice()?;
                if values.len() != total {
                    return Err(PyValueError::new_err(format!("flat extra column {id}: length differs from the base panel")));
                }
                PreparedCol::Flat32(values)
            }
        };
        Ok((id, prepared))
    }).collect::<PyResult<HashMap<_, _>>>().map(Some)
}

/// IR schema version this build accepts.
#[pyfunction]
fn ir_version() -> u32 {
    ir::VERSION
}

/// Evaluate `nodes` of `program_json` for every symbol of a long panel.
///
/// `offsets[k]..offsets[k+1]` are symbol k's rows (sorted by time). Returns, per node, one array in the same long
/// layout (the node's values on the base clock; daily nodes are read through their completed day).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (program_json, nodes, offsets, t, o, h, l, c, v, bar_ms, symbol_names=None, extra_columns=None))]
fn evaluate<'py>(
    py: Python<'py>,
    program_json: &str,
    nodes: Vec<usize>,
    offsets: PyReadonlyArray1<'py, i64>,
    t: PyReadonlyArray1<'py, i64>,
    o: FloatArray<'py>,
    h: FloatArray<'py>,
    l: FloatArray<'py>,
    c: FloatArray<'py>,
    v: FloatArray<'py>,
    bar_ms: i64,
    symbol_names: Option<Vec<String>>,
    extra_columns: Option<HashMap<usize, ColumnInput<'py>>>,
) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
    let program = ir::Program::from_json(program_json).map_err(PyValueError::new_err)?;
    let offsets = offsets.as_slice()?.to_vec();
    let extra_columns = prepared_columns(&extra_columns, &offsets, &program)?;
    let (t, o, h, l, c, v) = (
        t.as_slice()?, FloatSlice::from_array(&o)?, FloatSlice::from_array(&h)?,
        FloatSlice::from_array(&l)?, FloatSlice::from_array(&c)?, FloatSlice::from_array(&v)?,
    );
    let needs_daily = needs_daily(&program, None);
    let needs_weekly = needs_weekly(&program, None);
    let mut symbols = symbols_from_long(&offsets, t, &o, &h, &l, &c, &v, bar_ms, needs_daily);
    prepare_panel(&program, &mut symbols, &offsets, &nodes, bar_ms, symbol_names, extra_columns, false, None, needs_daily, needs_weekly)
        .map_err(PyValueError::new_err)?;
    let per_symbol: Result<Vec<Vec<Vec<f64>>>, String> = py.detach(|| {
        symbols
            .par_iter()
            .map(|sym| {
                let mut ev = eval::SymbolEval::new(&program, sym);
                nodes
                    .iter()
                    .map(|&id| {
                        let node = &program.nodes[id];
                        let col = ev.column(id)?;
                        if let Some(read) = sym.read_on_base(node.clock, col) { return Ok(read); }
                        Ok(match node.clock {
                            ir::Clock::Base => col.to_vec(),
                            ir::Clock::Daily => sym
                                .base_to_daily
                                .iter()
                                .map(|&d| if d >= 0 && sym.daily.c(d as usize).is_finite() { col[d as usize] } else { f64::NAN })
                                .collect(),
                            ir::Clock::Weekly => sym.base_to_weekly.iter()
                                .map(|&w| if w >= 0 { col[w as usize] } else { f64::NAN }).collect(),
                            ir::Clock::Named(k) => sym.named[k].available.iter()
                                .map(|&p| if p >= 0 { col[p as usize] } else { f64::NAN }).collect(),
                        })
                    })
                    .collect()
            })
            .collect()
    });
    let per_symbol = per_symbol.map_err(PyValueError::new_err)?;
    Ok((0..nodes.len())
        .map(|j| {
            let joined: Vec<f64> = per_symbol.iter().flat_map(|cols| cols[j].iter().copied()).collect();
            PyArray1::from_vec(py, joined)
        })
        .collect())
}

/// Whether anything reads a symbol's Daily bars (weekly bars aggregate directly from `base` when `daily` is absent).
fn needs_daily(program: &ir::Program, spec: Option<&strat::PortfolioSpec>) -> bool {
    let is_daily = |clock: ir::Clock| matches!(clock, ir::Clock::Daily);
    program.nodes.iter().any(|n| is_daily(n.clock) || matches!(n.op, ir::Op::ClockRead(from, _) if is_daily(from)))
        || spec.is_some_and(|spec| spec.strategies.iter().any(|s| (s.daily && s.clock_id.is_none())
            || (s.fields.contains_key("daily_setup") && s.daily_gate_clock.is_none())))
}

/// Whether anything reads a symbol's Weekly bars.
fn needs_weekly(program: &ir::Program, spec: Option<&strat::PortfolioSpec>) -> bool {
    let is_weekly = |clock: ir::Clock| matches!(clock, ir::Clock::Weekly);
    program.nodes.iter().any(|n| is_weekly(n.clock) || matches!(n.op, ir::Op::ClockRead(from, _) if is_weekly(from)))
        || spec.is_some_and(|spec| spec.strategies.iter().any(|s| s.weekly && s.clock_id.is_none()))
}

fn prepare_panel<'a>(
    program: &ir::Program, symbols: &mut [data::Symbol<'a>], offsets: &[i64], roots: &[usize], bar_ms: i64,
    names: Option<Vec<String>>, extra: Option<HashMap<usize, PreparedCol<'a>>>,
    observed_days: bool, session_bars: Option<usize>, needs_daily: bool, needs_weekly: bool,
) -> Result<(), String> {
    let names = names.unwrap_or_else(|| (0..symbols.len()).map(|i| format!("{i:020}")).collect());
    if names.len() != symbols.len() { return Err("symbol_names length differs from panel".into()); }
    let mut symbol_names: Vec<_> = names.iter().map(|s| s.to_uppercase()).collect();
    symbol_names.sort();
    symbol_names.dedup();
    let symbol_names: std::sync::Arc<[String]> = symbol_names.into();
    for (index, (sym, name)) in symbols.iter_mut().zip(names).enumerate() {
        sym.name = name; sym.index = index; sym.symbol_names = symbol_names.clone();
    }
    let (grid, n_days) = if needs_daily {
        panel::daily_grid(symbols, bar_ms, observed_days, session_bars)
    } else {
        (panel::build_grid(symbols), 0)
    };
    let n_weeks = if needs_weekly {
        panel::weekly_grid(symbols, &grid, bar_ms)?
    } else {
        0
    };
    // Ensure first_row is accurate for `evaluate` (where `rows_flat` is not passed) when Grid columns are used.
    let grid_first_rows: Vec<usize> = symbols.iter()
        .map(|s| s.base.t.first().map_or(0, |t| grid.binary_search(t).unwrap())).collect();
    for (id, prepared) in extra.unwrap_or_default() {
        let node = program.nodes.get(id).ok_or("extra column node is absent")?;
        let full_clock_len = match node.clock {
            ir::Clock::Base => grid.len(),
            ir::Clock::Daily => n_days,
            ir::Clock::Weekly => n_weeks,
            ir::Clock::Named(_) => 0,
        };
        match prepared {
            PreparedCol::Flat64(values) => {
                for (j, sym) in symbols.iter_mut().enumerate() {
                    let (a, b) = (offsets[j] as usize, offsets[j + 1] as usize);
                    sym.columns.insert(id, data::ColData::Borrowed64(&values[a..b]));
                }
            }
            PreparedCol::Flat32(values) => {
                for (j, sym) in symbols.iter_mut().enumerate() {
                    let (a, b) = (offsets[j] as usize, offsets[j + 1] as usize);
                    sym.columns.insert(id, data::ColData::Borrowed32(&values[a..b]));
                }
            }
            PreparedCol::Grid(shared) => {
                if matches!(node.clock, ir::Clock::Named(_)) {
                    return Err(format!("grid extra column {id}: named clocks are not supported"));
                }
                if shared.len() != full_clock_len {
                    return Err(format!("grid extra column {id}: {} rows, expected {full_clock_len}", shared.len()));
                }
                for (j, sym) in symbols.iter_mut().enumerate() {
                    let n = sym.bars(node.clock).len();
                    let offset = match node.clock {
                        ir::Clock::Base => grid_first_rows[j],
                        ir::Clock::Daily => sym.first_day,
                        ir::Clock::Weekly => sym.first_week,
                        ir::Clock::Named(_) => unreachable!(),
                    };
                    if offset + n > shared.len() {
                        return Err(format!("grid extra column {id}: slice {}..{} exceeds {}", offset, offset + n, shared.len()));
                    }
                    sym.columns.insert(id, data::ColData::Shared { data: shared.clone(), offset, len: n });
                }
            }
            PreparedCol::PerSymbol(columns) => {
                if columns.len() != symbols.len() { return Err(format!("extra column {id}: symbol count differs")); }
                for (sym, column) in symbols.iter_mut().zip(columns) {
                    let n = sym.bars(node.clock).len();
                    if column.len() == n {
                        sym.columns.insert(id, data::ColData::Dense(column));
                    } else if matches!(node.clock, ir::Clock::Daily | ir::Clock::Weekly) && column.len() == full_clock_len {
                        let offset = match node.clock {
                            ir::Clock::Daily => sym.first_day,
                            ir::Clock::Weekly => sym.first_week,
                            _ => unreachable!(),
                        };
                        sym.columns.insert(id, data::ColData::Dense(column[offset..offset + n].to_vec()));
                    } else {
                        return Err(format!("extra column {id}: {} rows, expected {n}", column.len()));
                    }
                }
            }
        }
    }
    panel::prepare(program, symbols, roots, &grid, n_days, n_weeks)
}

fn symbols_from_long<'a>(
    offsets: &[i64], t: &'a [i64], o: &FloatSlice<'a>, h: &FloatSlice<'a>, l: &FloatSlice<'a>,
    c: &FloatSlice<'a>, v: &FloatSlice<'a>, bar_ms: i64, needs_daily: bool,
) -> Vec<data::Symbol<'a>> {
    (0..offsets.len().saturating_sub(1))
        .into_par_iter()
        .map(|k| {
            let (a, b) = (offsets[k] as usize, offsets[k + 1] as usize);
            let bars = data::Bars {
                t: data::TimeBuf::Borrowed(&t[a..b]),
                o: o.borrow_range(a, b),
                h: h.borrow_range(a, b),
                l: l.borrow_range(a, b),
                c: c.borrow_range(a, b),
                v: v.borrow_range(a, b),
                dry: None,
            };
            if needs_daily { data::build_symbol(bars, bar_ms) } else { data::build_symbol_base_only(bars) }
        })
        .collect()
}

/// Run a backtest. `rows[k]` is the global grid row of long row k; `n_rows` the grid length.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (program_json, spec_json, offsets, rows, n_rows, t, o, h, l, c, v, bar_ms, symbol_names=None, extra_columns=None))]
fn run_backtest<'py>(
    py: Python<'py>,
    program_json: &str,
    spec_json: &str,
    offsets: PyReadonlyArray1<'py, i64>,
    rows: PyReadonlyArray1<'py, i64>,
    n_rows: usize,
    t: PyReadonlyArray1<'py, i64>,
    o: FloatArray<'py>,
    h: FloatArray<'py>,
    l: FloatArray<'py>,
    c: FloatArray<'py>,
    v: FloatArray<'py>,
    bar_ms: i64,
    symbol_names: Option<Vec<String>>,
    extra_columns: Option<HashMap<usize, ColumnInput<'py>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let program = ir::Program::from_json(program_json).map_err(PyValueError::new_err)?;
    let spec = strat::PortfolioSpec::from_json(spec_json).map_err(PyValueError::new_err)?;
    let offsets = offsets.as_slice()?.to_vec();
    let extra_columns = prepared_columns(&extra_columns, &offsets, &program)?;
    let rows_flat = rows.as_slice()?;
    let (t, o, h, l, c, v) = (
        t.as_slice()?, FloatSlice::from_array(&o)?, FloatSlice::from_array(&h)?,
        FloatSlice::from_array(&l)?, FloatSlice::from_array(&c)?, FloatSlice::from_array(&v)?,
    );
    let needs_daily = needs_daily(&program, Some(&spec));
    let needs_weekly = needs_weekly(&program, Some(&spec));
    let mut symbols = symbols_from_long(&offsets, t, &o, &h, &l, &c, &v, bar_ms, needs_daily);
    for (j, sym) in symbols.iter_mut().enumerate() {
        if offsets[j] < offsets[j + 1] { sym.first_row = rows_flat[offsets[j] as usize] as usize; }
        if spec.mask_invalid_prices { sym.mask_invalid_prices(); }
    }
    if !spec.named_clocks.is_empty() {
        for (j, sym) in symbols.iter_mut().enumerate() {
            let plans = spec.named_clocks.iter().map(|clock| clock.plan_for(j)).collect();
            let first = rows_flat[offsets[j] as usize] as usize;
            sym.prepare_named(plans, first);
        }
    }
    // Everything a formula can read from this call's inputs: the data key under which indicator and cross-symbol
    // columns may be reused by a later run in this process (cache.rs). Computed only when reuse is on.
    let data_key = || {
        // Hash named_clocks structurally without building a giant serde_json::Value DOM tree.
        let mut named_bytes: Vec<u8> = Vec::new();
        for clock in &spec.named_clocks {
            let unique = clock.unique_plans();
            named_bytes.extend_from_slice(&(unique.len() as u64).to_le_bytes());
            for plan in unique {
                named_bytes.push(plan.daily as u8);
                for slice in [&plan.owner, &plan.available, &plan.next_execution, &plan.expiry] {
                    named_bytes.extend_from_slice(&fast_digest(bytes_of(slice)).to_le_bytes());
                }
                for slice in [&plan.starts, &plan.ends] {
                    named_bytes.extend_from_slice(&fast_digest(bytes_of(slice)).to_le_bytes());
                }
                let dec: Vec<u8> = plan.decision.iter().map(|&b| b as u8).collect();
                let comp: Vec<u8> = plan.complete.iter().map(|&b| b as u8).collect();
                named_bytes.extend_from_slice(&fast_digest(&dec).to_le_bytes());
                named_bytes.extend_from_slice(&fast_digest(&comp).to_le_bytes());
                if let Some(sup) = plan.given_rows() {
                    named_bytes.push(1 + plan.producer.is_some() as u8);
                    let sup_bits: Vec<u64> = sup.iter().flat_map(|row| row.iter().map(|v| v.map_or(u64::MAX, f64::to_bits))).collect();
                    named_bytes.extend_from_slice(&fast_digest(bytes_of(&sup_bits)).to_le_bytes());
                } else {
                    named_bytes.push(0);
                }
            }
            if let Some(idxs) = clock.symbol_indices() {
                named_bytes.push(1);
                named_bytes.extend_from_slice(&fast_digest(bytes_of(idxs)).to_le_bytes());
            } else {
                named_bytes.push(0);
            }
        }
        let mut extras: Vec<(u128, u64)> = extra_columns.iter().flatten().map(|(&id, prepared)| {
            let d = match prepared {
                PreparedCol::PerSymbol(columns) => {
                    let digests: Vec<u8> = columns.iter().flat_map(|c| fast_digest(bytes_of(c)).to_le_bytes()).collect();
                    fast_digest(&digests)
                }
                PreparedCol::Flat64(values) => fast_digest(bytes_of(values)),
                PreparedCol::Flat32(values) => fast_digest(bytes_of(values)),
                PreparedCol::Grid(shared) => fast_digest(bytes_of(shared)),
            };
            (program.keys.get(id).copied().unwrap_or(u128::MAX), d)
        }).collect();
        extras.sort_unstable();
        let extras: Vec<u8> = extras.iter().flat_map(|(k, d)| k.to_le_bytes().into_iter().chain(d.to_le_bytes())).collect();
        let names = symbol_names.as_ref().map(|n| n.join("\u{1f}")).unwrap_or_default();
        let digests: Vec<u8> = [bytes_of(&offsets), bytes_of(rows_flat), bytes_of(t), o.digest_bytes(),
            h.digest_bytes(), l.digest_bytes(), c.digest_bytes(), v.digest_bytes(),
            &named_bytes, names.as_bytes(), &extras]
            .iter().flat_map(|part| fast_digest(part).to_le_bytes()).collect();
        let settings = [n_rows as u64, bar_ms as u64, spec.clock_managed as u64, symbol_names.is_some() as u64,
            spec.day_session_bars.map_or(u64::MAX, |n| n as u64)];
        ir::hash128(&[b"photon reuse v3", &digests, bytes_of(&settings)])
    };
    // An event-holdings run is a nested model run: it never takes or drops the reused columns of the run around it.
    let reuse = if spec.event_holdings { None } else { cache::begin(data_key) };
    for sym in symbols.iter_mut() { sym.reuse = reuse; }
    if spec.event_holdings {
        let row = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
        for sym in symbols.iter_mut() { sym.set_dry(&row); }
    }
    let roots: Vec<usize> = spec.strategies.iter().flat_map(|s| s.fields.values().copied()).collect();
    let timing = std::env::var_os("PHOTON_RUST_TIMING").is_some();
    let started = std::time::Instant::now();
    let panel_cpu = crate::prof::process_cpu();
    py.detach(|| {
        prepare_panel(&program, &mut symbols, &offsets, &roots, bar_ms, symbol_names, extra_columns, spec.clock_managed,
            spec.day_session_bars, needs_daily, needs_weekly)?;
        release_freed_memory();
        Ok::<(), String>(())
    })
        .map_err(PyValueError::new_err)?;
    if spec.mask_invalid_prices {
        let daily = program.nodes.iter().any(|n| n.clock == ir::Clock::Daily)
            || spec.strategies.iter().any(|s| s.daily && s.clock_id.is_none());
        let weekly = program.nodes.iter().any(|n| n.clock == ir::Clock::Weekly);
        for sym in &symbols {
            let generated = daily.then_some(&sym.daily).into_iter()
                .chain(weekly.then_some(&sym.weekly))
                .chain(sym.named.iter().filter(|clock| clock.plan.given_rows().is_none()).map(|clock| &clock.bars));
            for bars in generated {
                if (0..bars.len()).any(|i| !bars.missing_ohlc(i)
                    && (!bars.valid_ohlc(i) || !bars.v(i).is_finite() || bars.v(i) < 0.0)) {
                    return Err(PyValueError::new_err(format!("aggregated clock contains invalid OHLCV for {}", sym.name)));
                }
            }
        }
    }
    if crate::prof::on() { crate::prof::add("stage: data + panel (process cpu)", crate::prof::process_cpu() - panel_cpu); }
    if timing { eprintln!("rust timing: data + panel {:.2}s", started.elapsed().as_secs_f64()); }
    let first_rows: Vec<usize> = (0..symbols.len()).map(|k| {
        let (a, b) = (offsets[k] as usize, offsets[k + 1] as usize);
        if a == b { return Ok(0usize); }
        let first = rows_flat[a] as usize;
        if rows_flat[a..b].iter().enumerate().any(|(i, &r)| r as usize != first + i) {
            return Err(PyValueError::new_err("symbol rows must be contiguous grid rows"));
        }
        Ok(first)
    }).collect::<PyResult<_>>()?;
    let out = py
        .detach(|| engine::run(&program, &spec, &symbols, &first_rows, n_rows, bar_ms))
        .map_err(PyValueError::new_err)?;
    drop(symbols);
    release_freed_memory();
    crate::prof::dump();
    let d = PyDict::new(py);
    let trades = pyo3::types::PyList::empty(py);
    let trade_values_on = spec.strategies.iter().any(|st|
        st.fields.contains_key("entry_trade_value") || st.fields.contains_key("exit_trade_value"));
    let roll_values_on: Vec<bool> = spec.strategies.iter().map(|st| st.fields.contains_key("roll_cost")).collect();
    let listed: &[engine::Trade] = if spec.trade_columns { &[] } else { &out.trades };
    for tr in listed {
        let row = PyDict::new(py);
        row.set_item("strategy", tr.strategy)?;
        row.set_item("entry_date", tr.entry_row)?;
        row.set_item("exit_date", tr.exit_row)?;
        row.set_item("symbol_idx", tr.symbol)?;
        row.set_item("entry_price", tr.entry_price)?;
        row.set_item("exit_price", tr.exit_price)?;
        row.set_item("raw_entry_price", tr.raw_entry_price)?;
        row.set_item("raw_exit_price", tr.raw_exit_price)?;
        row.set_item("shares", tr.shares)?;
        row.set_item("side", tr.side as i64)?;
        row.set_item("qty_in", tr.qty_in)?;
        row.set_item("qty_out", tr.shares)?;
        row.set_item("entry_kind", tr.entry_kind)?;
        row.set_item("exit_kind", tr.exit_kind)?;
        row.set_item("exit_boundary", tr.exit_boundary)?;
        row.set_item("commission", tr.exit_commission)?;
        row.set_item("entry_commission", tr.entry_commission)?;
        row.set_item("exit_commission", tr.exit_commission)?;
        row.set_item("pnl", tr.pnl)?;
        row.set_item("net_pct", tr.net_pct)?;
        row.set_item("bars", tr.bars)?;
        row.set_item("allocation_basis", tr.allocation_basis)?;
        if tr.fraction.is_finite() {
            row.set_item("fraction", tr.fraction)?;
        }
        row.set_item("partial", tr.partial)?;
        if spec.dividend_node.is_some() { row.set_item("dividends", tr.dividends)?; }
        row.set_item("point_value", tr.point_value)?;
        if !spec.rates.is_empty() {
            for (key, value) in [("entry_value", tr.values[0]), ("exit_value", tr.values[1]), ("entry_rate", tr.rates[0]),
                                 ("exit_rate", tr.rates[1])] { row.set_item(key, value)?; }
        }
        if trade_values_on {
            row.set_item("value_in",tr.value_in)?;
            row.set_item("value_out",tr.value_out)?;
        }
        if roll_values_on[tr.strategy] {
            row.set_item("roll_costs", tr.roll_costs)?;
        }
        // spec.py turns it into Python's signed roll_cost and pnl_incl_roll (driver.py attribute_roll)
        if spec.attribute_roll_per_trade { row.set_item("roll_piece", tr.roll_costs)?; }
        if tr.target_shares > 0.0 { row.set_item("target_shares", tr.target_shares)?; }
        if spec.attribute_funding_per_trade { row.set_item("funding_accrual", tr.funding)?; }
        if spec.track_excursions {
            row.set_item("mae", tr.mae)?;
            row.set_item("mfe", tr.mfe)?;
        }
        trades.append(row)?;
    }
    if spec.trade_columns {
        d.set_item("trades", trade_columns(py, &out.trades)?)?;
    } else {
        d.set_item("trades", trades)?;
    }
    let s_count = spec.strategies.len();
    d.set_item("equity_curves", PyArray1::from_vec(py, out.equity).reshape([n_rows, s_count + 1])?)?;
    d.set_item("strategy_net_equity_curves", PyArray1::from_vec(py, out.net).reshape([n_rows, s_count])?)?;
    d.set_item("exposure_notional", PyArray1::from_vec(py, out.exposure).reshape([n_rows, s_count, 2])?)?;
    d.set_item("final_cash", out.final_cash)?;
    d.set_item("entry_signals", out.entry_signals)?;
    d.set_item("open_positions", out.open_positions)?;
    d.set_item("open_position_values", out.open_position_values)?;
    d.set_item("final_allocation", out.final_allocation)?;
    if !spec.rates.is_empty() {
        d.set_item("open_books", PyArray1::from_vec(py, out.open_books).reshape([n_rows, s_count, 3])?)?;
        d.set_item("open_rates", out.open_rates)?;
    }
    d.set_item("dividend_events", out.dividend_events)?;
    if let Some(orders) = out.orders {
        let export = PyDict::new(py);
        export.set_item("completed_cash", orders.completed_cash)?;
        export.set_item("positions", orders.positions)?;
        let events: Vec<_> = orders.events.into_iter().map(|event| (
            event.owner, event.symbol, event.action, event.side, event.shares, event.price,
            event.boundary, event.synthetic, event.stop, event.limit, event.attached, event.lifetime,
        )).collect();
        export.set_item("events", events)?;
        export.set_item("seed_positions", orders.seed)?;
        export.set_item("seed_fields", engine::SEED_VALUES.to_vec())?;
        export.set_item("commission_paid", orders.commission_paid)?;
        export.set_item("analytic_carry", orders.analytic_carry)?;
        export.set_item("period_entries", orders.period_entries)?;
        export.set_item("target_lots", orders.target_lots)?;
        export.set_item("prior_targets", orders.prior_targets)?;
        export.set_item("working_orders", orders.working_orders)?;
        export.set_item("close_decisions", orders.close_decisions)?;
        export.set_item("settlements", orders.settlements)?;
        d.set_item("orders_export", export)?;
    }
    if let Some(ev) = out.event_holdings {
        d.set_item("event_close", PyArray1::from_vec(py, ev.close).reshape([n_rows, ev.n_sym])?)?;
        d.set_item("event_open", PyArray1::from_vec(py, ev.open).reshape([n_rows, ev.n_sym])?)?;
        d.set_item("event_dry_rows", ev.dry_rows)?;
    }
    if !spec.item_row.is_empty() {
        d.set_item("item_row", PyArray1::from_vec(py, out.item_row).reshape([spec.item_row.len(), offsets.len() - 1])?)?;
    }
    d.set_item("runtime_warnings", out.warnings)?;
    d.set_item("round_missing", out.round_missing)?;
    d.set_item("sub_tick", out.sub_tick)?;
    d.set_item("funding_cash_flow", out.funding)?;
    d.set_item("account_events", out.account_events)?;
    d.set_item("interest_cash_flow", out.interest)?;
    d.set_item("account_interest_curve", out.account_interest_curve)?;
    d.set_item("roll_costs", out.roll_costs)?;
    d.set_item("maintenance_decisions", out.maintenance)?;
    d.set_item("maintenance_terminal_status", out.maintenance_terminal_status)?;
    d.set_item("refused_entries", out.refused.0)?;
    d.set_item("refused_entries_omitted", out.refused.1)?;
    d.set_item("nonfinite_quantity", out.nonfinite)?;
    d.set_item("dropped_entries", out.dropped_entries)?;
    if let Some(records) = out.target {
        let target = PyDict::new(py);
        for (key, table, width) in [("td", records.td, engine::target::NTD), ("ta", records.ta, engine::target::NTA),
                                    ("tf", records.tf, engine::target::NTF), ("te", records.te, engine::target::NEP)] {
            let rows = table.len() / width;
            target.set_item(key, PyArray1::from_vec(py, table).reshape([rows, width])?)?;
        }
        target.set_item("ts", PyArray1::from_vec(py, records.ts))?;
        target.set_item("prior", records.prior)?;
        target.set_item("open", records.open)?;
        target.set_item("marks", records.marks)?;
        if !spec.rates.is_empty() {
            for (key, rates) in ["ta_rate", "tf_rate", "te_rate"].into_iter().zip(records.rates) {
                target.set_item(key, PyArray1::from_vec(py, rates))?;
            }
        }
        d.set_item("target_records", target)?;
    }
    if let Some(book) = out.pnl {
        let income_flat: Vec<f64> = book.income.into_iter().flat_map(|x| x.into_iter()).collect();
        d.set_item("position_income", PyArray1::from_vec(py, income_flat).reshape([book.s_count, 2])?)?;
        d.set_item("position_profit", PyArray1::from_vec(py, book.profit).reshape([book.n_rows, book.s_count, 2])?)?;
        d.set_item("symbol_income", PyArray1::from_vec(py, book.symbol_income))?;
        d.set_item("symbol_profit", PyArray1::from_vec(py, book.symbol_profit).reshape([book.n_pnl_days, book.n_sym])?)?;
        d.set_item("symbol_baseline", PyArray1::from_vec(py, book.symbol_baseline))?;
    }
    release_freed_memory();
    Ok(d)
}

/// The trades as one array per field (`PortfolioSpec::trade_columns`); the kinds are positions in `kinds`.
fn trade_columns<'py>(py: Python<'py>, trades: &[engine::Trade]) -> PyResult<Bound<'py, PyDict>> {
    let columns = PyDict::new(py);
    let ints: [(&str, fn(&engine::Trade) -> i64); 5] = [
        ("strategy", |tr| tr.strategy as i64), ("symbol", |tr| tr.symbol as i64), ("side", |tr| tr.side as i64),
        ("entry_date", |tr| tr.entry_row as i64), ("exit_date", |tr| tr.exit_row as i64)];
    for (name, value) in ints {
        columns.set_item(name, PyArray1::from_iter(py, trades.iter().map(value)))?;
    }
    let floats: [(&str, fn(&engine::Trade) -> f64); 6] = [
        ("entry_price", |tr| tr.entry_price), ("raw_entry_price", |tr| tr.raw_entry_price),
        ("exit_price", |tr| tr.exit_price), ("shares", |tr| tr.shares),
        ("entry_commission", |tr| tr.entry_commission), ("exit_commission", |tr| tr.exit_commission)];
    for (name, value) in floats {
        columns.set_item(name, PyArray1::from_iter(py, trades.iter().map(value)))?;
    }
    let mut kinds: Vec<&'static str> = Vec::new();
    let texts: [(&str, fn(&engine::Trade) -> &'static str); 2] = [
        ("entry_kind", |tr| tr.entry_kind), ("exit_kind", |tr| tr.exit_kind)];
    for (name, value) in texts {
        let codes: Vec<i64> = trades.iter().map(|tr| {
            let kind = value(tr);
            kinds.iter().position(|&known| known == kind).unwrap_or_else(|| { kinds.push(kind); kinds.len() - 1 }) as i64
        }).collect();
        columns.set_item(name, PyArray1::from_vec(py, codes))?;
    }
    columns.set_item("kinds", kinds)?;
    Ok(columns)
}

/// Return the run's freed memory to the system: glibc keeps freed blocks in its per-thread arenas, so after a
/// multi-gigabyte run the process would otherwise hold that memory into the next run of a research batch.
pub(crate) fn release_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" { fn malloc_trim(pad: usize) -> i32; }
        // SAFETY: glibc's malloc_trim has no preconditions.
        unsafe { malloc_trim(0); }
    }
}

/// A 64-bit digest of one byte buffer (its length and every byte, in order), hashed in parallel 1 MB chunks. Not
/// cryptographic: it detects changed data.
fn fast_digest(data: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(K).rotate_left(29);
    let chunk_hash = |chunk: &[u8]| -> u64 {
        let mut lanes = [1u64, 2, 3, 4];
        let mut words = chunk.chunks_exact(32);
        for block in &mut words {
            for (k, lane) in lanes.iter_mut().enumerate() {
                *lane = mix(*lane, u64::from_le_bytes(block[8 * k..8 * k + 8].try_into().unwrap()));
            }
        }
        let mut h = lanes.iter().fold(chunk.len() as u64, |h, &l| mix(h, l));
        for &b in words.remainder() { h = mix(h, b as u64); }
        h
    };
    let parts: Vec<u64> = data.par_chunks(1 << 20).map(chunk_hash).collect();
    parts.into_iter().fold(mix(0, data.len() as u64), mix)
}

/// The bytes of a slice of plain numbers.
fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: T is a plain-old-data number type (f64, i64); any byte pattern is readable as u8.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values)) }
}

/// A 64-bit content fingerprint of byte buffers (length and every byte, in order). Not cryptographic: it detects
/// changed data, so a cached preparation of an earlier source is never reused for different values.
#[pyfunction]
fn fingerprint(py: Python<'_>, buffers: Vec<PyReadonlyArray1<'_, u8>>) -> PyResult<u64> {
    let slices: Vec<&[u8]> = buffers.iter().map(|b| b.as_slice()).collect::<Result<_, _>>()?;
    Ok(py.detach(|| {
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        slices.iter().fold(0u64, |h, data| (h ^ fast_digest(data)).wrapping_mul(K).rotate_left(29))
    }))
}

/// Drop the columns kept between runs (`cache`): returns (entries, bytes) that were held.
#[pyfunction]
fn clear_reuse() -> (usize, usize) {
    let (_, entries, bytes) = cache::stats();
    cache::clear();
    release_freed_memory();
    (entries, bytes)
}

/// (entries, bytes) of the columns kept between runs.
#[pyfunction]
fn reuse_stats() -> (usize, usize) {
    let (_, entries, bytes) = cache::stats();
    (entries, bytes)
}

#[pymodule]
fn photon_rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ir_version, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(run_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(clear_reuse, m)?)?;
    m.add_function(wrap_pyfunction!(reuse_stats, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // Digest of the sources this build came from (build.rs); `photontest doctor` compares it with the checkout.
    m.add("SOURCE_DIGEST", env!("PHOTON_RUST_SOURCE_DIGEST"))?;
    // T3: the glue sends rebalance_mode only to a core that runs it (an older build would ignore the spec).
    m.add("supports_rebalance", true)?;
    m.add("supports_currency", true)?;
    // Row 48 (R4.1): the rebalance equity marks a target holding by its own side, so rebalance runs beside targets.
    m.add("supports_rebalance_targets", true)?;
    // Row 41: the sequential selector reports the cells its MaxPerTurn trim drops.
    m.add("supports_max_per_turn_reports", true)?;
    m.add("supports_next_open_price", true)?;
    m.add("supports_stop_limit", true)?;
    // Row 35: an older core would fill a ThisClose/NextClose limit or stop entry at the close unconditionally.
    m.add("supports_close_price_entries", true)?;
    m.add("supports_volume_caps", true)?;
    // StatsGroup MaxFillExp / FillShrink (commit_entry): an older core would ignore the keys
    m.add("supports_fill_caps", true)?;
    m.add("supports_volume_spill", true)?;
    m.add("supports_sqrt_impact", true)?;
    // 543 rows 15 / 50b / 10: fee_bps in the fill price, impact_model, price_on_market='close'
    m.add("supports_fee_bps", true)?;
    m.add("supports_impact_model", true)?;
    m.add("supports_market_close", true)?;
    m.add("supports_volume_shapes", true)?;
    m.add("supports_orders_export", true)?;
    m.add("supports_resting_orders_export", true)?;
    // price_entry_children: the stop and target rows of unfilled entries; an older core ignores the flag.
    m.add("supports_orders_entry_children", true)?;
    m.add("supports_orders_seed_export", true)?;
    m.add("supports_orders_step_inputs", true)?;
    m.add("supports_orders_seed_import", true)?;
    // owner 563: target owners in Orders mode: FIFO legs on the synthetic bar, lots and planner maps in the seed
    m.add("supports_orders_targets", true)?;
    m.add("supports_orders_stale_symbols", true)?;
    // An older core ignores the deferred_entries field and would leave a broker entry unadopted.
    m.add("supports_orders_deferred_entries", true)?;
    // An older core would hold a deferred futures entry without its symbol's margin.
    m.add("supports_orders_deferred_margin", true)?;
    // An older core ignores the missed_open field and would fill exits whose orders were never sent.
    m.add("supports_orders_missed_open_rows", true)?;
    // W2-4: a live stop-limit entry's fill feedback (its physical fill on a bar that missed the trigger); an older
    // core would re-test the trigger and drop the broker's fill.
    m.add("supports_orders_stop_limit_fills", true)?;
    // 563: close_decision_bar, close_settlements and deferred_exit_ts fills in Orders mode ([PY] driver.py close phase)
    m.add("supports_orders_close_inputs", true)?;
    // A wholly stale strategy-clock period is a bar with an unknown close (data, panel) and stops carried reads (own).
    m.add("supports_orders_stale_clocks", true)?;
    // Stage 1c: target owners at a live close (close_decision_bar, close_settlements); an older core would ignore the
    // inputs and trade the close natively.
    m.add("supports_orders_close_targets", true)?;
    // A removed (live run-off) target owner only reduces (`target.run_off`); an older core ignores the field.
    m.add("supports_target_run_off", true)?;
    // An owner's reduce-only decision rows (`target.reduce_only_rows`); an older core ignores the field and may grow.
    m.add("supports_target_reduce_only", true)?;
    m.add("seed_values", engine::SEED_VALUES.to_vec())?;
    // An older core would accept the group row and omit its target fill-time cap.
    m.add("supports_target_strategy_gross_cap", true)?;
    m.add("supports_target_group_caps", true)?;
    // 46.4: an older core would ignore a group MaxSymbolExposure, MinFreeCash or value formula cap on a target leg.
    m.add("supports_target_group_value_caps", true)?;
    m.add("supports_target_account_caps", true)?;
    m.add("supports_target_volume_caps", true)?;
    // C14 rest: an older core would fill a NextClose target at the open and cannot evaluate a runtime target.
    m.add("supports_target_next_close", true)?;
    m.add("supports_target_runtime", true)?;
    m.add("supports_target_statistics", true)?;
    // Stage 1a: an older core would ignore `target.events` and plan the owner once per bar.
    m.add("supports_target_events", true)?;
    // target trackers in their own batches and the target universe membership column (stage 1b)
    m.add("supports_target_trackers_and_membership", true)?;
    // Stage 4a: an older core would charge a target slot's roll on its declared side and give it no futures collateral.
    m.add("supports_target_futures", true)?;
    m.add("supports_runtime_scores", true)?;  // 543 P1-b6: runtime StrategyScore, EntryScore and SetupScore
    m.add("supports_statistic_series", true)?;
    m.add("supports_exit_limit_this_close", true)?;
    m.add("supports_session_close_exits", true)?;
    m.add("supports_session_risk", true)?;
    m.add("supports_flatten_session_close", true)?;  // W1b: flatten_exit "session_close"
    m.add("supports_invalid_ohlc", true)?;
    // MinOrder: specs (spec.min_order_nodes): an older core would ignore the rule.
    m.add("supports_min_order", true)?;
    m.add("supports_delist_price", true)?;
    // Row 4: open_position_values, final_allocation and dividend_events (RTS positions and dividends capture).
    m.add("supports_rts_capture", true)?;
    // E3a: inline EMA/ATR/RSI windows sum like NumPy's np.convolve (funcs.rs blas_dot); the glue admits them in a
    // static price field only on such a build.
    m.add("supports_numpy_dot", true)?;
    m.add("supports_float32_inputs", true)?;
    m.add("supports_grid_columns", true)?;
    m.add("supports_shared_named_clocks", true)?;
    // Row 26: an older core ignores PortfolioSpec.min_free_cash on a pyramid add, pools the account cash for a
    // separate-cash StatsGroup MinFreeCash and drops a tracker member's working orders from the group's free cash.
    m.add("supports_min_free_cash_forms", true)?;
    // Row 72: an older core ignores a StatsGroup max_new_invested (MaxNewInv) row.
    m.add("supports_max_new_invested", true)?;
    // An older core reads S.M2M (StrategyM2M) in a Quantity formula as 0.
    m.add("supports_quantity_m2m", true)?;
    Ok(())
}
