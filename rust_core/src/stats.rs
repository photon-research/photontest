//! RealTest formula snapshots: closed pieces by period and completed equity statistics.
//! References: driver_runtime.py:26-57, driver.py:3946-4000, driver_accounting.py.

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(usize)]
pub enum Stat {
    Number, StartEquity, Exposure, Tweq, NetPct, DDPct, DDDlr, DDBars, MaxDDPct, MaxDDDlr, MaxDDBars,
    Entries, Exits, Wins, Losses, WinAmt, LossAmt, WinPct, LossPct, WinPctAlloc, LossPctAlloc,
    PrevWinAmt, PrevWinPct, PrevExits, PrevEntries, PrevNetPct, PrevTweq,
    FuturesMargin, PrevFuturesMargin, RollCosts, PrevRollCosts,
    /// Statistic series read only periods back (543 row 21; [PY] strategy_numbers.STATISTIC_SERIES).
    Equity, Alloc,
}
/// The statistics with a value at the event (`values`); the series after them are read only periods back.
pub const COUNT: usize = 31;
/// The settled values a row keeps: the eleven equity statistics ([PY] driver_runtime.py RT_*) and the allocation
/// the row's statistics divided by ([PY] RT_ALLOC, S.Alloc[k]).
const WIDTH: usize = 12;
impl Stat {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "rtnumber" => Self::Number, "rtstartequity" => Self::StartEquity, "rtexposure" => Self::Exposure,
            "rttweq" => Self::Tweq, "rtnetpct" => Self::NetPct, "rtddpct" => Self::DDPct,
            "rtdddlr" => Self::DDDlr, "rtddbars" => Self::DDBars, "rtmaxddpct" => Self::MaxDDPct,
            "rtmaxdddlr" => Self::MaxDDDlr, "rtmaxddbars" => Self::MaxDDBars,
            "rtentries" => Self::Entries, "rtexits" => Self::Exits, "rtwins" => Self::Wins,
            "rtlosses" => Self::Losses, "rtwinamt" => Self::WinAmt, "rtlossamt" => Self::LossAmt,
            "rtwinpct" => Self::WinPct, "rtlosspct" => Self::LossPct,
            "rtwinpctalloc" => Self::WinPctAlloc, "rtlosspctalloc" => Self::LossPctAlloc,
            "rtprevwinamt" => Self::PrevWinAmt, "rtprevwinpct" => Self::PrevWinPct,
            "rtprevexits" => Self::PrevExits, "rtpreventries" => Self::PrevEntries,
            "rtprevnetpct" => Self::PrevNetPct, "rtprevtweq" => Self::PrevTweq,
            "rtfuturesmargin" => Self::FuturesMargin, "rtfuturesmarginprev" | "rtprevfuturesmargin" => Self::PrevFuturesMargin,
            "rtrollcosts" => Self::RollCosts, "rtrollcostsprev" | "rtprevrollcosts" => Self::PrevRollCosts,
            "rtequity" => Self::Equity, "rtalloc" => Self::Alloc,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Period {
    // exits, wins, losses, win/loss amount, win/loss %, win/loss allocation %.
    pieces: [f64; 9],
    entries: f64,
    roll_costs: f64,
}

/// A statistic period's profit once a cash flow (an owner CashList amount) came out of it ([PY] driver_accounting.py
/// flow_free_profit): taking the flow back out of the curve can leave a rounding residual of a few ulps of the curve
/// (1000.01 deposited on 100000: -5.2e-12), which S.DDBars would count; that residual is zero.
pub fn flow_free_profit(profit: f64, current: f64, previous: f64) -> f64 {
    let scale = current.abs().max(previous.abs());
    if profit.abs() <= 8.0 * 2.220446049250313e-16 * scale { 0.0 } else { profit }
}

/// Imported RealTest compounding metadata ([PY] driver.py rt_compounded.size): per strategy then the account, the
/// compounding and drawdown-compounding flags and the statistics start (driver_accounting.py native_start).
#[derive(Clone)]
pub struct Native {
    pub compounded: Vec<bool>,
    pub dd_compounded: Vec<bool>,
    pub start: Vec<f64>,
}

/// Whose equity statistics a read means (driver.py _stat_at_row): the account, the sum of some strategies' own, or a
/// StatsGroup of more than one strategy (its non-tracker members' summed profit advanced like the account).
#[derive(Clone, Copy)]
pub enum Scope<'a> { Account, Members(&'a [usize]), Group(usize) }

#[derive(Clone)]
pub struct Statistics {
    /// The settled values after each row (statistics read periods back): the starting values and a ring of rows,
    /// strategies then the account then the groups.
    history: std::collections::VecDeque<(usize, Vec<[f64; WIDTH]>)>,
    history_rows: usize,
    start: Vec<[f64; WIDTH]>,
    /// Each StatsGroup's non-tracker members ([PY] driver.py rt_group_members).
    groups: Vec<Vec<usize>>,
    native: Option<Native>,
    initial: Vec<f64>,
    settled: Vec<[f64; WIDTH]>,
    current: Vec<Period>,
    previous: Vec<Period>,
    day_winamt: Vec<f64>,
    day_roll_costs: Vec<f64>,
}

impl Statistics {
    pub fn new(capitals: Vec<f64>, account: f64, native: Option<Native>, groups: Vec<Vec<usize>>,
               history_rows: usize) -> Self {
        let mut initial = capitals;
        initial.push(account);
        let mut settled: Vec<[f64; WIDTH]> = initial.iter().enumerate().map(|(i, v)| {
            let mut state = [0.0; WIDTH];
            state[11] = f64::NAN;  // no allocation before the first row
            // driver_runtime.py initial_realtest_statistics
            state[0] = match &native {
                Some(n) => if n.compounded[i] { n.start[i] / account } else { n.start[i] },
                None => v / account,
            };
            state[4] = state[0];
            state
        }).collect();
        let n = initial.len() - 1;
        // driver.py: every group starts from the account's starting values
        let account_start = settled[n];
        settled.extend(groups.iter().map(|_| account_start));
        let start: Vec<[f64; WIDTH]> = settled.clone();
        Self { history: Default::default(), history_rows, start, groups, native, initial, settled, current: vec![Period::default(); n], previous: vec![Period::default(); n], day_winamt: vec![0.0; n], day_roll_costs: vec![0.0;n] }
    }

    pub fn begin_row(&mut self, new_day: bool) {
        self.previous.copy_from_slice(&self.current);
        self.current.fill(Period::default());
        if new_day { self.day_winamt.fill(0.0); self.day_roll_costs.fill(0.0); }
    }

    pub fn entry(&mut self, si: usize) { self.current[si].entries += 1.0; }

    /// 8b B: each strategy's entries of the current period (the opening account's copy and view).
    pub fn entries(&self) -> Vec<f64> { self.current.iter().map(|p| p.entries).collect() }
    pub fn set_entries(&mut self, entries: &[f64]) {
        for (p, &e) in self.current.iter_mut().zip(entries) { p.entries = e; }
    }

    pub fn close(&mut self, si: usize, pnl: f64, notional: f64, allocation: f64, roll_costs: f64) {
        self.current[si].roll_costs += roll_costs;
        self.day_roll_costs[si] += roll_costs;
        let v = &mut self.current[si].pieces;
        v[0] += 1.0;
        if pnl == 0.0 { return; }
        let loss = (pnl < 0.0) as usize;
        v[1 + loss] += 1.0;
        v[3 + loss] += pnl.abs();
        if notional > 0.0 { v[5 + loss] += pnl.abs() / notional; }
        if allocation > 0.0 { v[7 + loss] += pnl.abs() / allocation; }
        if pnl > 0.0 { self.day_winamt[si] += pnl; }
    }

    pub fn native(&self) -> Option<&Native> { self.native.as_ref() }

    /// Keep the settled values of `row` (after its advance) for statistics read periods back.
    pub fn record(&mut self, row: usize) {
        self.history.push_back((row, self.settled.clone()));
        if self.history.len() > self.history_rows { self.history.pop_front(); }
    }

    fn slot(stat: Stat) -> Result<usize, String> {
        Ok(match stat {
            Stat::Tweq => 0, Stat::NetPct => 1, Stat::DDPct => 5, Stat::DDDlr => 6, Stat::DDBars => 7,
            Stat::MaxDDPct => 8, Stat::MaxDDDlr => 9, Stat::MaxDDBars => 10, Stat::Alloc => 11,
            other => return Err(format!("{other:?} cannot be read periods back")),
        })
    }

    fn scoped(&self, values: &[[f64; WIDTH]], scope: Scope, slot: usize) -> f64 {
        let n = self.initial.len() - 1;
        match scope {
            Scope::Account => values[n][slot],
            Scope::Group(g) => values[n + 1 + g][slot],
            Scope::Members(members) => members.iter().map(|&i| values[i][slot]).sum(),
        }
    }

    /// The settled values after `row`: the starting values just before the first row.
    fn settled_at(&self, row: usize, start_row: usize) -> Result<&Vec<[f64; WIDTH]>, String> {
        if row + 1 == start_row { return Ok(&self.start); }
        // rows are recorded one after another, so `row` sits at a fixed distance from the newest
        let found = self.history.back().and_then(|(last, _)| last.checked_sub(row))
            .and_then(|back| self.history.len().checked_sub(back + 1)).map(|k| &self.history[k])
            .filter(|(r, _)| *r == row)
            .or_else(|| self.history.iter().rev().find(|(r, _)| *r == row));
        found.map(|(_, values)| values)
            .ok_or_else(|| format!("statistics of row {row} are older than the {} rows kept", self.history_rows))
    }

    /// An equity statistic as settled after `row` (driver.py _eval_stat_offset): the starting values just before the
    /// first row, NaN earlier; members summed, or the account when `combined`.
    /// `row` may be -1 (just before a start at row 0): the starting values, as Python's row `start - 1`.
    /// S.Equity[k] ([PY] driver.py _eval_stat_offset rtequity): the scope's start (the account's for the account and a
    /// StatsGroup, as Results) plus its settled profit; S.Alloc[k]: the allocation that row's statistics divided by.
    pub fn lagged(&self, row: i64, start_row: usize, scope: Scope, stat: Stat) -> Result<f64, String> {
        if row + 1 < start_row as i64 { return Ok(f64::NAN); }
        let (slot, base) = if let Stat::Equity = stat {
            let base = match scope {
                Scope::Account | Scope::Group(_) => *self.initial.last().unwrap(),
                Scope::Members(members) => members.iter().map(|&i| self.initial[i]).sum(),
            };
            (2, Some(base))
        } else { (Self::slot(stat)?, None) };
        let value = if row + 1 == start_row as i64 { self.scoped(&self.start, scope, slot) }
            else { self.scoped(self.settled_at(row as usize, start_row)?, scope, slot) };
        Ok(base.map_or(value, |base| base + value))
    }

    /// S.NetPct of the rows `first..row` (oldest first) for StdDev(S.NetPct, n) ([PY] driver.py _eval_netpct_stddev).
    pub fn netpct_rows(&self, first: usize, row: usize, start_row: usize, scope: Scope) -> Result<Vec<f64>, String> {
        (first..row).map(|r| Ok(self.scoped(self.settled_at(r, start_row)?, scope, 1))).collect()
    }

    /// driver_accounting.py advance_realtest_statistics (native_start finite under imported metadata).
    /// `profits`/`allocations`: the strategies then the account. Each group advances on its members' summed profit
    /// (Python's float sum in member order) with the account's allocation and flags ([PY] driver.py rt_group_members).
    pub fn advance(&mut self, profits: &[f64], allocations: &[f64]) {
        let n = profits.len() - 1;
        let group_profits: Vec<f64> = self.groups.iter()
            .map(|members| members.iter().fold(0.0, |total, &m| total + profits[m])).collect();
        for (i, v) in self.settled.iter_mut().enumerate() {
            let (profit, allocation) = if i <= n { (profits[i], allocations[i]) } else { (group_profits[i - n - 1], allocations[n]) };
            let pct = if allocation != 0.0 { profit / allocation } else { 0.0 };
            v[1] = pct;
            v[11] = allocation;
            let k = i.min(n);
            let (compounded, dd_compounded, start) = match &self.native {
                Some(native) => (native.compounded[k], native.dd_compounded[k], Some(native.start[k])),
                None => (true, true, None),
            };
            if compounded { v[0] *= 1.0 + pct; } else { v[0] += profit; }
            v[2] += profit;
            v[3] = v[3].max(v[2]);
            v[4] = v[4].max(v[0]);
            v[6] = v[3] - v[2];
            v[5] = match start {
                Some(start) if !dd_compounded => if start != 0.0 { v[6] / start } else { 0.0 },
                _ => if v[4] != 0.0 { (v[4] - v[0]) / v[4] } else { 0.0 },
            };
            v[7] = if v[6] > 0.0 { v[7] + 1.0 } else { 0.0 };
            v[8] = v[8].max(v[5]); v[9] = v[9].max(v[6]); v[10] = v[10].max(v[7]);
        }
    }

    /// `group`: a StatsGroup of more than one strategy, whose equity statistics are its own ([PY] driver.py
    /// _realtest_runtime_values group_); its other statistics are its members' summed.
    pub fn values(&self, members: &[usize], combined: bool, group: Option<usize>, number: f64, exposure: f64, exit: bool, intraday: bool) -> [f64; COUNT] {
        let mut out = [0.0; COUNT];
        let account = self.initial.len() - 1;
        let slot = |k| if combined { self.settled[account][k] }
            else if let Some(g) = group { self.settled[account + 1 + g][k] }
            else { members.iter().map(|&i| self.settled[i][k]).sum() };
        for (stat, k) in [(Stat::Tweq, 0), (Stat::DDPct, 5), (Stat::DDDlr, 6), (Stat::DDBars, 7),
            (Stat::MaxDDPct, 8), (Stat::MaxDDDlr, 9), (Stat::MaxDDBars, 10),
            (Stat::PrevNetPct, 1), (Stat::PrevTweq, 0)] { out[stat as usize] = slot(k); }
        out[Stat::Number as usize] = number;
        out[Stat::StartEquity as usize] = if combined { *self.initial.last().unwrap() }
            else { members.iter().map(|&i| self.initial[i]).sum() };
        out[Stat::Exposure as usize] = exposure;
        // read only periods back (spec.py refuses a bare read)
        // Live NetPct is zero until the period settles. [1] reads the completed slot.
        let period = if exit { &self.current } else { &self.previous };
        out[Stat::Entries as usize] = members.iter().map(|&i| period[i].entries).sum();
        for (k, stat) in [Stat::Exits, Stat::Wins, Stat::Losses, Stat::WinAmt, Stat::LossAmt,
            Stat::WinPct, Stat::LossPct, Stat::WinPctAlloc, Stat::LossPctAlloc].into_iter().enumerate() {
            out[stat as usize] = members.iter().map(|&i| period[i].pieces[k]).sum();
        }
        for (stat, k) in [(Stat::PrevWinAmt, 3), (Stat::PrevWinPct, 5), (Stat::PrevExits, 0)] {
            out[stat as usize] = members.iter().map(|&i| self.previous[i].pieces[k]).sum();
        }
        out[Stat::PrevEntries as usize] = members.iter().map(|&i| self.previous[i].entries).sum();
        out[Stat::RollCosts as usize] = members.iter().map(|&i| period[i].roll_costs).sum();
        out[Stat::PrevRollCosts as usize] = members.iter().map(|&i| self.previous[i].roll_costs).sum();
        if intraday { out[Stat::RollCosts as usize] = members.iter().map(|&i|self.day_roll_costs[i]).sum(); }
        if intraday { out[Stat::WinAmt as usize] = members.iter().map(|&i| self.day_winamt[i]).sum(); }
        out
    }
}
