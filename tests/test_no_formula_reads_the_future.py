"""No formula reads a later bar: every documented function decides the same up to a bar when the table ends there and when other prices follow.

The cut shows what depends on the table's end; the other prices show a peek of a single bar, for they leave the last decision a next bar to
fill on.

The words come from the tables of docs/reference/DSL_REFERENCE.md, so a function documented later is checked without a change here; one
written with placeholders there (``Top(series, n, window)``) needs a call in CALLS. Each runs on small daily and half-hour tables, with
the bar size, the label and the calendar said or not, on both engines. A refusal by name is an answer; a call that no table runs on
either engine needs its reason in NOT_RUN.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.normalize import normalize_expression
from photontest.engine.source_clock import _CLOCK_CONTEXT_FUNCTIONS, _CLOCK_CONTEXT_VARIABLES

ENGINES = {"python": {"core": "python", "bar_core": "off"}, "rust": {"core": "rust_only"}}
SECTIONS = ("Built-in functions", "Imported RTS numeric functions", "Moving averages", "Oscillators & momentum", "Volume & money flow",
            "Helper-derived price indicators", "Volatility", "Extremes & lookback", "Trend & regression", "Counting & streaks",
            "Expanded moving averages and smoothing", "Expanded oscillators, trend, and momentum",
            "Expanded volatility, channel, and band families", "Expanded statistics, ranking, and scalar families", "Bar context variables",
            "Additional calendar and session helpers", "Per-bar exit context", "Portfolio variables (S.*)", "Extern()",
            "Cross-sectional aggregations (#)", "Intraday bar context variables", "Syntax")

#: A call for each word the tables show with placeholders, or with a window longer than these tables.
CALLS = {
    "if": "IF(C > MA(C, 5), H, L)", "min": "Min(O, C[1])", "max": "Max(H, H[1])", "clamp": "Clamp(RSI(14), 40, 60)", "nz": "NZ(C[30], L)",
    "abs": "Abs(C - MA(C, 5))", "round": "Round(C, 1)", "sqrt": "Sqrt(ATR(14))", "log": "Log(C / C[1])", "pow": "Pow(C / MA(C, 5), 2)",
    "sqr": "Sqr(C / C[1] - 1)", "isnan": "IsNaN(C[30])", "sin": "sin(C)", "cos": "cos(C)", "tan": "tan(C / C[1])", "asin": "asin(L / H)",
    "acos": "acos(L / H)", "atan": "atan(C)", "tanh": "tanh(C / 100)", "logit": "logit(L / H)", "cross": "Cross(C, MA(C, 5))",
    "nthofmonth": "NthOfMonth(3)", "rsif": "RSIF(C, 14)", "rrsi": "RRSI(14, 50)",
    "tsi": "TSI(10, 5)", "trix": "TRIX(5)", "ppo": "PPO(5, 10)", "uo": "UO(3, 6, 12)", "crsi": "CRSI(3, 2, 20)",
    "supertrend": "SuperTrend(10, 2)", "bbtopf": "BBTopF(C, 10, 2)", "bbbotf": "BBBotF(C, 10, 2)", "bbpctf": "BBPctF(C, 10, 2)",
    "bbwidthf": "BBWidthF(C, 10, 2)", "bbtrendf": "BBTrendF(C, 5, 10, 2)", "bbtrend": "BBTrend(5, 10, 2)",
    "percentrankn": "PercentRankN(50, C, 10)", "beta": "Beta(C, V, 10)", "rankn": "RankN(2, C, 10)", "rsquared": "RSquared(C, 10)",
    "spearman": "Spearman(C, V, 10)", "skewness": "Skewness(C, 10)", "kurtosis": "Kurtosis(C, 10)", "stderr": "StdErr(C, 10)",
    "sumsq": "SumSQ(C, 10)", "stddev": "StdDev(C, 10)", "sum": "Sum(C, 10)", "x": "C ** 2", "cdf": "CDF(C / C[1] - 1)", "icdf": "ICDF(L / H)", "minn": "MinN(2, C, C[1], C[2])",
    "sincehigh": "SinceHigh(H, 20)", "sincelow": "SinceLow(L, 20)", "percentrank": "PercentRank(C, 20)", "athc": "ATHC()",
    "counttrue": "CountTrue(C > C[1], 5)", "linreg": "LinReg(C, 10)", "slope": "Slope(C, 10)",
    "hvol": "HVOL(10)", "extern": "Extern(BBB, C)", "daily": "Daily(C)", "hourly": "Hourly(C)", "weekly": "Weekly(C)", "tf": "TF(D1, C)",
    "relvol": "RelVol(3)", "samebaravg": "SameBarAvg(C, 3)", "samebarsum": "SameBarSum(V, 3)", "samebarmin": "SameBarMin(L, 3)",
    "samebarmax": "SameBarMax(H, 3)", "samebarmed": "SameBarMed(C, 3)", "mostrecent": "MostRecent(C)", "barssince": "BarsSince(C > O, 6)",
    "#percentile": "#percentile(C, 50)", "#bysect": "#bysect(#rank(C))", "#byindu": "#byindu(#rank(C))",
}
#: The functions of an imported script, as a script writes them.
IMPORTED = {
    "sine": "Sine(C)", "cosine": "Cosine(C)", "tangent": "Tangent(C)", "exp": "Exp(C / 100)", "sign": "Sign(C - C[1])",
    "maxn": "MaxN(2, C, C[1], C[2])", "rescale": "Rescale(C, 90, 110, 0, 1)", "nonan": "NoNan(C[30], 1)", "select": "Select(C > O, H, L)",
    "switch": "Switch(DayOfWeek, 1, H, 2, L, C)", "inset": "InSet(DayOfWeek, 1, 3)", "item": 'Item("C")', "days": "Days(BarDate, 20240401)",
    "nthofmonth": "NthOfMonth(3, 2)", "dateday": "DateDay(BarDate)", "datemonth": "DateMonth(BarDate)", "find": 'Find("abc", "b") * C',
    "length": 'Length("abc") * C', "match": 'Match("abc", "a*") * C', "tonum": 'ToNum("5") * C', "left": 'ToNum(Left("12", 1)) * C',
    "right": 'ToNum(Right("12", 1)) * C', "mid": 'ToNum(Mid("123", 2, 1)) * C', "getfield": 'ToNum(GetField("1,2", ",", 2)) * C',
    "replace": 'ToNum(Replace("13", "3", "2")) * C', "tolower": 'Length(ToLower("AB")) * C', "toupper": 'Length(ToUpper("ab")) * C',
    "format": 'ToNum(Format("{#1}", 2)) * C', "peak": "Peak(C, 1)", "peakbars": "PeakBars(C, 1)", "trough": "Trough(C, 1)",
    "troughbars": "TroughBars(C, 1)", "product": "Product(C / C[1], 5)", "sequence": "Sequence(5, C > O, C < O)", "rank": "Rank(C, 10)",
    "percentrank": "PercentRank(C, 10)", "rankn": "RankN(2, C, 10)", "percentrankn": "PercentRankN(50, C, 10)", "yint": "YInt(C, 10)",
    "slope": "Slope(C, 10)", "linreg": "LinReg(C, 10)", "stderr": "StdErr(C, 10)", "skewness": "Skewness(C, 10)",
    "counttrue": "CountTrue(C > O, 5)", "cross": "Cross(C, MA(C, 5))", "sigspike": "SigSpike(10)", "hvol": "HVOL(10, 252)",
    "sumsince": "SumSince(C > O, V, 5)", "whentrue": "WhenTrue(C > O, H, 5)", "top": "Top(V, 2)",
}
#: The placeholders the tables use otherwise.
PLACEHOLDERS = {"expr": "C", "series": "C", "x": "C", "a": "C", "b": "V", "benchmark": "V", "n": "10", "period": "10", "mult": "2"}
#: Words that only an exit formula reads, or that need a position or an account: an exit rule that depends on them.
EXITS = {
    "top": "Top(C, 2, 10) > C", "whentrue": "WhenTrue(C, C, 10) > C[1]", "sumsince": "SumSince(C, V, 10) > 3 * V",
    "peak": "Peak(C, 1, 1) > C", "trough": "Trough(C, 1, 1) < C", "ref": "Ref(C, 5) < C", "untiltrue": "UntilTrue(up, 5) > 1",
    "tradestatavg": "TradeStatAvg(t_profit, 3) > 0", "fill_price": "C > fill_price * 1.002",
    "bars_held": "bars_held >= 3", "position_shares": "position_shares * C > 100000", "is_exit": "C > C[1] and is_exit == 0",
    "high_since_entry": "C < high_since_entry * 0.997", "low_since_entry": "C > low_since_entry * 1.003",
    "close_high_since_entry": "C < close_high_since_entry * 0.998", "close_low_since_entry": "C > close_low_since_entry * 1.002",
    "t_profit": "t_profit > 0", "t_bars_held": "bars_held > t_bars_held", "exit_num": "bars_held > 2 + exit_num",
    "fill_qty": "fill_qty * C > 100000", "unrealized_pnl": "unrealized_pnl > 0", "unrealized_pct": "unrealized_pct > 0.002",
    "mae": "mae < -0.002", "mfe": "mfe > 0.002", "strategyequity": "StrategyEquity > 1000000", "ownequity": "OwnEquity > 1000000",
    "accountequity": "AccountEquity > 1000000", "strategydrawdown": "StrategyDrawdown < -0.001 or StrategyDrawdown > 0.001",
    "s.equity": "S.Equity > 1000000", "s.cash": "S.Cash < 750000", "s.positions": "S.Positions >= 3", "s.pending": "S.Pending < 1",
    "s.netexp": "S.NetExp > 0.3", "s.longexp": "S.LongExp > 0.3", "s.shortexp": "S.ShortExp < 0.1 and C > O", "s.grossexp": "S.GrossExp > 0.3",
    "s.m2m": "S.M2M > 0", "s.mae": "S.MAE < -200", "s.mfe": "S.MFE > 200", "s.ddpct": "S.DDPct > 0.1 or S.DDPct < -0.1",
    "s.dddlr": "S.DDDlr > 500 or S.DDDlr < -500", "s.ddbars": "S.DDBars >= 2", "s.bpy": "S.BPY > 0 and C > O", "s.bpq": "S.BPQ > 0 and C > O",
    "s.bpm": "S.BPM > 0 and C > O", "s.bpw": "S.BPW > 0 and C > O", "s.entries": "S.Entries < 10", "s.exits": "S.Exits > 5",
    "s.wins": "S.Wins > S.Losses", "s.losses": "S.Losses >= S.Wins", "s.winpct": "S.WinPct > 50", "s.losspct": "S.LossPct > 50",
    "s.winpctalloc": "S.WinPctAlloc > 0.1", "s.losspctalloc": "S.LossPctAlloc < -0.1 or S.LossPctAlloc > 0.1",
}
#: Why no table here runs a word.
NOT_RUN = {
    "correlavg": "only a script's Data item computes it (tests/test_realtest_cross_universe_correlation.py)",
    "t.datein": "read by a script's statistics of closed trades, no formula of a strategy (tests/test_review_p1_17_native_rules.py)",
    "t.dateout": "as T.DateIn",
}
_OPEN = "in an exit rule for the next open it is the account as that open finds it, with the exits already filled there"
#: Words that know the prices of the open their exit fills at, one bar's open more than the decision has: why. Nothing after that open.
AT_THE_OPEN = {word: _OPEN for word in (
    "accountequity", "ownequity", "strategyequity", "strategydrawdown", "s.equity", "s.netexp", "s.longexp", "s.grossexp", "s.dddlr", "s.ddbars",
    "tradestatavg")}
#: Words documented as reading later bars.
FORWARD = {"untiltrue": "backtest only by its description, refused live"}


def documented():
    """word -> its call, from the first column of the reference's tables."""
    text = (Path(__file__).parents[1] / "docs/reference/DSL_REFERENCE.md").read_text(encoding="utf-8")
    section, words = "", {}
    for line in text.splitlines():
        section = line.strip("# ") if line.startswith("#") else section
        if section in SECTIONS and (row := re.match(r"\|\s*(`[^|]*)\|", line)):
            for call in re.findall(r"`([^`]+)`", row[1]):
                for part in re.split(r"/(?=[A-Za-z#]\w*(?:$|[/(]))", call):  # `YInt/Slope/LinReg(expr, n)`
                    word = re.match(r"#?[A-Za-z_][\w.]*", part.strip())
                    if word:
                        words.setdefault(word[0].lower(), part.strip())
    words = {word: re.sub(r"\b[a-z]+\b", lambda name: PLACEHOLDERS.get(name[0], name[0]), call) for word, call in words.items()}
    return words | {word: word for word in _CLOCK_CONTEXT_FUNCTIONS | _CLOCK_CONTEXT_VARIABLES if word not in words}


WORDS = documented()


def table(stamps, seed=5):
    rng, parts = np.random.default_rng(seed), []
    for symbol in ("AAA", "BBB", "CCC"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, .004, len(stamps))))
        open_ = np.r_[100., close[:-1]]
        parts.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * 1.001, "L": np.minimum(open_, close) * .999, "C": close,
                                   "V": rng.integers(500, 1500, len(stamps)).astype(float), "date": stamps, "symbol": symbol,
                                   "sect": float(symbol == "CCC"), "indu": float(symbol == "CCC"), "up": (close > open_).astype(float)}))
    return pd.concat(parts).set_index(["date", "symbol"]).sort_index()


DAYS = pd.bdate_range("2024-02-20", periods=70).drop("2024-03-29")


def half_hours(days):
    return pd.DatetimeIndex([day + pd.Timedelta(minutes=570 + 30 * bar) for day in DAYS[:days] for bar in range(13)])


HALF_HOURS = half_hours(9)
#: name -> (stamps, what the frame says, what the options say, the bars after which it is cut: within a week, a month and a day)
TABLES = {
    "days": (DAYS, {}, {}, (39, 57)),
    "days, said": (DAYS, {"timeframe": "1d"}, {"timeframe": "1d", "calendar": "NYSE"}, (39, 57)),
    "half hours": (HALF_HOURS, {}, {}, (69, 98)),
    "half hours, said": (HALF_HOURS, {"timeframe": "30m", "bar_label": "start"}, {"timeframe": "30m"}, (69, 98)),
    "half hours, said, calendar": (HALF_HOURS.tz_localize("America/New_York"), {"timeframe": "30m", "bar_label": "start"},
                                   {"timeframe": "30m", "calendar": "NYSE"}, (69, 98)),
    "half hours, called days": (HALF_HOURS, {}, {"timeframe": "1d"}, (69, 98)),
}


#: The same with enough half hours for a weekly clock.
LONGER = {name: (half_hours(17).tz_localize(stamps.tz), facts, options, (95, 149)) if "half" in name else (stamps, facts, options, cuts)
          for name, (stamps, facts, options, cuts) in TABLES.items()}


def trades(name, engine, rows=None, cut=False, capital=1e18, more=None, tables=TABLES, **fields):
    """{(row, what was decided)} of a run: on the table, on its first ``rows`` rows (``cut``), or with other prices after them."""
    stamps, facts, options, _cuts = tables[name]
    frame = table(stamps)
    if rows is not None:
        known = frame.index.get_level_values(0) <= stamps[rows - 1]
        frame = frame[known] if cut else pd.concat([frame[known], table(stamps, seed=71)[~known]])
    frame.attrs.update(facts)
    given = dict(name="S", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1000, max_positions=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pt.run_backtest(pt.AdvancedStrategy(**{**given, **fields}), frame, capital,
                                 options={**options, **ENGINES[engine], **(more or {}), "liquidate_on_end": False})
    closed = [(int(t["entry_date"]), int(t["exit_date"]), t["symbol"], float(t["shares"])) for t in result["trades"]]
    return {(entry, "in", symbol, shares) for entry, _, symbol, shares in closed} | {(exit_, "out", symbol, entry) for entry, exit_, symbol, _ in closed}


def told_apart(name, engine, whole, form, rows, knows_the_open=False):
    """The first decision up to bar ``rows - 1`` that is another one when other prices follow or the table ends there. A fill at the next
    open was decided on it, one of a resting stop is that bar's own. In the cut table a position still open is in no list, so what closed
    there is compared, with its entries."""
    wrong = {fill for fill in whole ^ trades(name, engine, rows, **form) if fill[0] <= rows - (knows_the_open or "exit_stop" in form)}
    cut = trades(name, engine, rows, cut=True, **form)
    ended = {fill for fill in whole if fill[1] == "out" and fill[0] < rows}
    entries = {(fill[3], fill[2]) for fill in ended}
    wrong |= ended ^ {fill for fill in cut if fill[1] == "out"}
    wrong |= {fill for fill in whole ^ cut if fill[1] == "in" and (fill[0], fill[2]) in entries}
    return min(wrong, key=str, default=None)


REFUSALS = ("ValueError", "ExpressionError", "RustFallbackRefused", "RustUnsupported", "NotImplementedError", "RtsRefusal", "CalendarError")


def forms_of(word):
    """call -> the strategies that depend on it: by its value, by a rule on the value, and by the price beside it."""
    found = {}
    if word in EXITS:
        found[EXITS[word]] = [dict(exit_rule=f"{EXITS[word]} or bars_held >= 4", capital=1e6)]
    if word in IMPORTED:
        found[IMPORTED[word]] = normalize_expression(IMPORTED[word], source="realtest")
    if word in CALLS or word not in found and word not in EXITS and word not in IMPORTED:
        found[CALLS.get(word, WORDS[word])] = CALLS.get(word, WORDS[word])
    return found


def answers(word, engine):
    """"table | call" -> "same", "refused: ..." or what differs."""
    found = {}
    for call, formula in forms_of(word).items():
        for name, (_stamps, _facts, _options, cuts) in TABLES.items():
            try:
                forms = formula
                if isinstance(formula, str):
                    value = dict(quantity_expr=f"1000000000 + ({formula})")
                    read = [fill[3] - 1e9 for fill in trades(name, engine, **value) if fill[1] == "in"]
                    forms = [value, dict(entry_setup=f"({formula}) > {float(np.median(read)) if read else 0.!r}"),
                             dict(quantity_expr=f"1000000000 + C + 0 * NZ({formula})")]  # the price beside it: 2026-12 SessionMin moved C
                problem, fired = None, 0
                for form in forms:
                    whole = trades(name, engine, **form)
                    fired += len(whole)
                    for rows in cuts:
                        if problem is None and (first := told_apart(name, engine, whole, form, rows, word in AT_THE_OPEN)) is not None:
                            problem = f"FUTURE: {form} after {rows} bars, first other decision {first}"
                found[f"{name} | {call}"] = problem or ("same" if fired else "no trade")
            except Exception as error:  # noqa: BLE001
                if type(error).__name__ not in REFUSALS and not isinstance(error, ValueError):
                    raise
                found[f"{name} | {call}"] = f"refused: {str(error)[:160]}"
    return found


@pytest.mark.parametrize("word", sorted(WORDS))
def test_a_formula_decides_the_same_without_the_later_bars(word):
    found = {f"{engine}: {place}": said for engine in ENGINES for place, said in answers(word, engine).items()}
    later = {place: said for place, said in found.items() if said.startswith("FUTURE")}
    assert bool(later) == (word in FORWARD), later or f"{word} is listed as reading later bars and does not"
    ran = {place.split(" | ", 1)[1] for place, said in found.items() if said == "same" or word in FORWARD}
    assert set(forms_of(word)) == ran or word in NOT_RUN, found


_MEAN = {"expression": "MA(C, 2)"}
#: Runs that decide or read on a bar size of their own: such a size is the only thing said about the bars in the undeclared tables.
CLOCKS = {
    "decides daily": dict(decision_timeframe="1d", entry_setup="C > C[1]", quantity_expr="1000000 + C"),
    "decides weekly": dict(decision_timeframe="1w", entry_setup="C > 0", quantity_expr="1000000 + C"),
    "weekly bars": dict(bar_size="weekly", entry_setup="C > 0", quantity_expr="1000000 + C"),
    "reads the hour": dict(quantity_expr="1000000 + Extern(~Hourly, C) + C"),
    "reads the day": dict(quantity_expr="1000000 + Extern(~Daily, C) + C"),
    "reads the week": dict(quantity_expr="1000000 + Extern(~Weekly, C) + C"),
    "a Data item of the day": dict(quantity_expr="1000000 + own + C", more={"data_definitions": {"own": {**_MEAN, "bar_size": "1d"}}}),
    "a Data item of the week": dict(quantity_expr="1000000 + own + C", more={"data_definitions": {"own": {**_MEAN, "bar_size": "1w"}}}),
    "the hour, deciding daily": dict(decision_timeframe="1d", quantity_expr="1000000 + Hour + C"),
    "the hour beside the week": dict(quantity_expr="1000000 + Hour + Extern(~Weekly, C) + C"),
    "the hour beside a Data item": dict(quantity_expr="1000000 + Hour + own + C", more={"data_definitions": {"own": {**_MEAN, "bar_size": "1d"}}}),
    "a rule on the day": dict(entry_setup="C > Extern(~Daily, C)"),
    "a stop on the day": dict(exit_rule="bars_held >= 4", exit_stop="Extern(~Daily, L) * 0.999"),
}


@pytest.mark.parametrize("clock", list(CLOCKS))
def test_a_run_with_a_clock_of_its_own_decides_the_same_without_the_later_bars(clock):
    found = {}
    for engine in ENGINES:
        for name, (*_, cuts) in LONGER.items():
            try:
                form = {**CLOCKS[clock], "tables": LONGER}
                whole = trades(name, engine, **form)
                wrong = [told_apart(name, engine, whole, form, rows) for rows in cuts]
                found[f"{engine}: {name}"] = f"FUTURE: first other decision {wrong}" if any(wrong) else "same" if whole else "no trade"
            except Exception as error:  # noqa: BLE001
                if type(error).__name__ not in REFUSALS and not isinstance(error, ValueError):
                    raise
                found[f"{engine}: {name}"] = f"refused: {str(error)[:200]}"
    assert not {place: said for place, said in found.items() if said.startswith("FUTURE")}
    assert "same" in found.values(), found


def test_every_exception_is_still_a_documented_word():
    assert set(NOT_RUN) | set(FORWARD) | set(AT_THE_OPEN) | set(EXITS) <= set(WORDS)
