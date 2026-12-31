"""What later versions corrected, written once: the version, one sentence, and a test that says whether a script or strategy is concerned.

An entry says that a correction concerns a script, not that its result changes: only a new test tells. The list starts with 0.11.0 and
holds what changes trades or their money. A line that stops a script today needs no entry: today's check names it (``of_script``)."""
from __future__ import annotations

from dataclasses import dataclass
import re
from types import SimpleNamespace
from typing import Any, Callable, Mapping

from photontest.rts_check import SourceIndex

_UNITS = {"m": 1, "h": 60, "d": 1440, "w": 10080, "mo": 43200}
_CLOCK = {"hour", "minute", "bardatetime", "sessionmin", "sessionbar", "relvol", "samebaravg", "samebarsum", "samebarmin", "samebarmax", "samebarmed"}
_BAR_DATES = {"bartime", "bardate", "dayofweek", "day", "month", "year", "week", "endofday", "endofweek", "endofmonth"}
_SINCE_ENTRY = {"high_since_entry", "low_since_entry", "mae", "mfe"}
#: The blocks that size a weight book by what it earned.
_BY_ITS_RETURN = {"voltarget", "drawdownbrake", "volratio"}
#: What a slip formula knows of its own fill; every other word is a price or made of prices.
_OF_THE_FILL = {"fillprice", "fill_price", "shares", "position_shares", "if", "max", "min", "abs", "round", "pointvalue", "point_value", "ticksize", "tick_size"}

#: What counted the days before a stock was listed, or those of a halt.
_OWN_BARS = {"kama", "chaikinosc", "mfi", "supertrend", "stochrsi", "obv", "sar", "aema", "kctop", "kcbot", "natr", "hma", "cmo", "willr", "uo", "ppo", "cmf", "eom",
             "chaikinvol", "zlema", "pvt", "tsi", "vo"}
_DEVIATIONS = {"stddev", "variance", "bbtop", "bbbot", "bbpct", "bbwidth", "bbtopf", "bbbotf", "bbpctf", "bbwidthf", "bbtrend"}
#: What fell by 100,000 times or more in its Yahoo file.
_FALLEN = {"UVXY", "SOXS", "TECS", "FAZ", "JDST", "TOPS", "SHIP", "LUNC", "SQQQ", "BOIL", "TZA"}


@dataclass(frozen=True)
class Correction:
    """``changelog`` is how its line in CHANGELOG.md begins; ``concerns`` gets each strategy and the run."""
    version: str
    changelog: str
    said: str
    concerns: Callable[[Mapping[str, Any], "_Run"], Any]


@dataclass
class _Run:
    """What the tests read: a strategy configuration (the importer's for a script), and for a script its lines (``index``)."""
    config: Mapping[str, Any]
    index: SourceIndex | None = None
    intraday: bool = False
    symbols: int | None = None

    def __post_init__(self):
        self.options = self.config.get("engine_options") or {}
        self.python = self.index is None
        shared = [self.config.get("library"), *({name: item.get("expression")} for name, item in (self.config.get("data_definitions") or {}).items())]
        self.shared = [text for part in shared for text in (part or {}).values()]
        self.source = self.item("import", "barsize")

    def item(self, section: str, key: str) -> str | None:
        """The value of an item of a section without a name, as the script writes it."""
        return next((self.index.value_text(e) for e in self.index.entries if (e.section, e.key) == (section, key)), None) if self.index else None

    def nodes(self, key: str | None = None) -> set[str]:
        """The names in the Node sections of a weight book, only of their items ``key``."""
        return _names(self.index.value_text(e) for e in self.index.entries if e.section == "node" and e.key and key in (None, e.key)) if self.index else set()

    def written(self, strategy) -> dict[str, str]:
        """The items of a strategy's block with those of its templates, by lowercase name."""
        blocks: dict[tuple, dict[str, str]] = {}
        for entry in self.index.entries if self.index else ():
            if entry.key and entry.section in {"strategy", "template"}:
                blocks.setdefault((entry.section, entry.name), {}).setdefault(entry.key, self.index.value_text(entry))
        own = blocks.get(("strategy", strategy["name"].casefold()), {})
        for used in reversed(own.get("using", "").split(",")):
            own = {**blocks.get(("template", used.strip().casefold()), {}), **own}
        return own

    def has(self, words: set[str], strategy, *fields: str) -> bool:
        """Whether a formula of the strategy (only of these ``fields``, with the Library items they name), or an item it can use, names one of the words."""
        texts = [strategy.get(field) for field in fields] if fields else [*strategy.values(), *self.shared]
        if fields:
            texts += [text for name, text in (self.config.get("library") or {}).items() if name.casefold() in _names(texts)]
        return bool(words & _names(texts))

    def names(self, symbols: set[str]) -> bool:
        """Whether a line of the script names one of the symbols."""
        return bool(self.index) and any(symbols & set(re.findall(r"[A-Z]+", self.index.value_text(e))) for e in self.index.entries if e.key)

    def slower(self, strategy) -> bool:
        """Whether the strategy decides on longer bars than the data have."""
        data = self.source or self.options.get("timeframe")
        return bool(data and strategy.get("decision_timeframe") and _minutes(strategy["decision_timeframe"]) > _minutes(data))


def _names(texts) -> set[str]:
    """The names in formulas, lowercase, without what stands in quotes."""
    return {name.casefold() for text in texts if isinstance(text, str) for name in re.findall(r"[A-Za-z_]\w*", re.sub(r"\"[^\"]*\"|'[^']*'", " ", text))}


def _minutes(size) -> int:
    from photontest.engine.strategy_clock import normalize_decision_timeframe

    number, unit = re.fullmatch(r"(\d+)(mo|[mhdw])", normalize_decision_timeframe(str(size).split(",")[0].strip())).groups()
    return int(number) * _UNITS[unit]


def _at_the_close(strategy, run) -> bool:
    return "close" in str(strategy.get("entry_time") or run.options.get("price_on_market") or "")


def _one_a_day(strategy, run) -> bool:
    """A weight strategy over several symbols that writes no ``MaxPerTurn: 0``."""
    written = run.written(strategy)
    return "dynamicsizing" in written and written.get("maxperturn", "1").strip() != "0" and len(strategy.get("symbols") or range(run.symbols or 2)) > 1


def _has_point_value(options) -> bool:
    """Whether a symbol of the run, as far as its settings say, is worth another sum than one dollar a point."""
    values = [options.get("point_value"), *(facts.get("point_value") for facts in (options.get("instrument_metadata_by_symbol") or {}).values())]
    return any(value not in (None, 1) for value in values)


def _group_limit_lost(strategy, run) -> bool:
    """A Python strategy in a group with a limit its selector did not read, or with a limit whose name does not exist."""
    from photontest.engine.group_limits import unkept_group_limits

    return run.python and bool(unkept_group_limits([SimpleNamespace(**strategy)], run.options))


CORRECTIONS = [
    Correction("0.11.0", "Python strategies on intraday bars: a rule with the time of day", "A rule with the time of day could read the day's last prices.",
               lambda s, run: run.python and run.intraday and run.options.get("timeframe") in {None, "", "1d"} and run.has(_CLOCK, s)),
    Correction("0.11.0", "Python strategies that buy at the close: a stop or a target",
               "After a purchase at the close, a stop or a target could sell on the same day at an earlier price.",
               lambda s, run: run.python and run.options.get("selector_mode") != "realtest" and _at_the_close(s, run) and (
                   s.get("exit_stop") or s.get("exit_limit") or run.has(_SINCE_ENTRY, s))),
    Correction("0.11.0", "Python strategies: `$SPY` or `\"SPY\"` beside `Symbol`", "A symbol's name beside Symbol could mean another symbol, or none.",
               lambda s, run: run.python and any(re.search(r"\bsymbol\b", text, re.I) and re.search(r"[$\"']", text) for text in s.values() if isinstance(text, str))),
    Correction("0.11.0", "`BarTime`, `BarDate`, `DayOfWeek` and the other words", "BarTime, BarDate and the like now name the moment a bar ends, not its start.",
               lambda s, run: run.intraday and (run.item("import", "bartimes") or run.options.get("bar_label") or "").strip().casefold() == "start"
               and run.has(_BAR_DATES, s)),
    Correction("0.11.0", "A strategy without its own `BarSize` decides on the test's bars", "It decided on every bar of the data, not on the test's longer bars.",
               lambda s, run: run.source and run.options.get("timeframe") and _minutes(run.source) < _minutes(run.options["timeframe"])
               and s.get("decision_timeframe") in {None, run.options["timeframe"]}),
    Correction("0.11.0", "`BarsHeld` counts the strategy's own bars", "BarsHeld counts the strategy's own bars now, so it can leave a bar earlier or later.",
               lambda s, run: run.slower(s) and run.has({"barsheld", "bars_held"}, s)),
    Correction("0.11.0", "Weights books: a symbol listed late trades after its own leaf's warm-up", "In a weight book a symbol listed late waited for the longest warm-up of the whole book.",
               lambda s, run: run.nodes()),
    Correction("0.11.0", "Weights trees: **`t.hedge` results change", "A hedge forgot a symbol for a while after a missing bar.",
               lambda s, run: "hedge" in run.nodes()),
    Correction("0.11.1", "`DynamicSizing: True` over several symbols traded only one symbol a day", "Only one symbol a day changed its size, the others waited.",
               lambda s, run: not s.get("target_events") and _one_a_day(s, run)),
    Correction("0.11.1", "A script that sells a part", "A part of a position is rounded to the nearest lot; the last share used to stay.",
               lambda s, run: not run.python and (s.get("exit_qty") or s.get("exit_limit_qty") or s.get("exit_stop_qty"))),
    Correction("0.11.1", "On the bar of a limit or stop entry", "On the bar of a limit or stop entry, a stop or target now counts only when the price reached it after the entry.",
               lambda s, run: (s.get("entry_limit") or s.get("entry_stop")) and (s.get("exit_limit") or s.get("exit_stop"))),
    Correction("0.11.1", "`StopSlip` and `LimitSlip` formulas that read market data", "A slip formula read a price that was not known yet.",
               lambda s, run: _names([s.get("stop_slip"), s.get("limit_slip")]) - _OF_THE_FILL - {name.casefold() for name in run.config.get("parameters") or {}}),
    Correction("0.11.2", "A limit of a StatsGroup was left out without a word", "A limit of a StatsGroup was not kept, so the group could hold more than it allows.",
               _group_limit_lost),
    Correction("0.11.2", "`t.drawdown_ladder` (`DrawdownLadder` in a script)", "The drawdown ladder added the night and the day up, so a step could come a day early or late.",
               lambda s, run: "drawdownladder" in run.nodes()),
    Correction("0.11.2", "A `day` part with `t.vol_target`", "A day part sized by its own return measured its day from the open, not from the close before.",
               lambda s, run: "day" in run.nodes("slot") and run.nodes() & {*_BY_ITS_RETURN, "inversevol"}),
    Correction("0.11.2", "A gain or a loss over a missing bar now counts", "A block that sizes the book by its own return missed a gain or loss over a day without a bar.",
               lambda s, run: run.nodes() & {*_BY_ITS_RETURN, "drawdownladder"}),
    Correction("0.13.0", "`UnrealizedPnL` in a rule left out the point value", "UnrealizedPnL in a rule left out a future's point value, so it was too small.",
               lambda s, run: run.has({"unrealized_pnl", "unrealizedpnl"}, s) and _has_point_value(run.options)),
    Correction("0.13.1", "On the day of the buy a stop or target counts from the price paid", "On the day of the buy a stop or target with FillPrice counted from the close before, or from the order's price, not from the price paid.",
               lambda s, run: run.has({"fillprice", "fill_price"}, s, "exit_stop", "exit_limit") and not _at_the_close(s, run) and not run.slower(s)),
    Correction("0.13.1", "`StdDev`, the Bollinger words and `Variance` were wrong in the newest years", "Bands and deviations of prices were wrong in the newest years of funds that fell a million times, such as UVXY or SOXS.",
               lambda s, run: run.has(_DEVIATIONS, s) and (_FALLEN & {str(name).upper() for name in s.get("symbols") or ()} or run.names(_FALLEN))),
    Correction("0.13.1", "One day without volume emptied `MA(ROC(V, 1), 20)` for good", "One day without volume emptied an average of ROC(V, 1) for the rest of the test.",
               lambda s, run: any(re.search(r"\broc\(\s*v(olume)?\s*,", text, re.I) for text in [*s.values(), *run.shared] if isinstance(text, str))),
    Correction("0.13.1", "A weekly or monthly strategy that trades at the close left a freed place empty", "A weekly or monthly strategy at the close filled a freed place one period late.",
               lambda s, run: str(s.get("bar_size") or s.get("decision_timeframe")).lower() in {"weekly", "monthly", "1w", "1mo"} and _at_the_close(s, run)
               and s.get("exit_time") == "this_close" and ((s.get("max_positions") or 2**31) < 2**31 - 1 or run.options.get("stats_groups"))),
    Correction("0.13.1", "`open_slip_bps` cost nothing in a target strategy", "The option open_slip_bps cost nothing in a strategy with target positions.",
               lambda s, run: s.get("position_mode") == "target" and float(run.options.get("open_slip_bps") or 0) > 0),
    Correction("0.14.0", "A stock whose data begin after the first day of the test", "Some indicators, such as KAMA, MFI or SuperTrend, were wrong for a stock that came later or was halted.",
               lambda s, run: run.has(_OWN_BARS, s)),
    Correction("0.14.0", "A group's `MaxSameSym` did nothing", "MaxSameSym of a group did nothing for strategies with target positions.",
               lambda s, run: s.get("position_mode") == "target" and any(
                   {"max_same_symbol", "maxsamesym"} & {str(key).casefold() for key in group} for group in (run.options.get("stats_groups") or {}).values())),
]
#: In the list are look aheads, a wrong symbol, a limit or stop that was not kept, and what concerns somebody's scripts.
#: Corrections without an entry, and why. "stops": today's check refuses such a script and names the line. "rare": none of 4,900 script
#: files is concerned; every entry is code somebody must keep right. "tiny": 2 of 21,932 trades of one book and none of another, and a
#: note on every script with a stop is read by nobody. "data": only the table of prices shows it (a column's type, a day outside the members, a missing bar), never the script. "its code":
#: only the block's own Python code shows whether it reads that. "no result":
#: nothing was saved that could be wrong. "a search": the verdict of a search moves, no run. "a page": the run and its numbers were right. "one entry": the entry of the line before it names this case too.
LEFT_OUT = {
    "Scripts: `Symbol = SPY` without the dollar sign": "stops", "The first line of a section without its colon was left out": "stops",
    "An item written twice in one block": "stops", "`Combined(Shares = 0)` in `EntrySetup` was always true": "stops",
    "`DynamicSizing: True` ignored `MaxPositions`": "stops", "A second `Combined:` or a second StatsGroup": "stops",
    "A section without its colon": "stops", "An empty `Quantity:` hid the size": "stops",
    "Walk-forward of an imported script": "walk-forward", "A long average was tested as a shorter one": "walk-forward",
    "PhotonDesk, Robustness, fixed walk-forward": "walk-forward", "Agents, `run_rolling_oos_test`": "walk-forward",
    "A training window counts its first day too": "walk-forward",
    "A stop or limit exactly at a bar's high or low": "tiny", "Numbers stay numbers.": "data",
    "After a day without a bar an exit looked at the empty day.": "data",
    "Two PhotonTest programs that started together on a new version": "rare",
    "A block of your own that reads `returns`": "its code",
    "The look-ahead check no longer raises a false alarm": "no result", "If such a book trades live or on paper": "no result",
    "Rule strategies on data with changing members now run": "data", "`#Rank`, `#Avg` and the like count members only": "data",
    "The same inside `Daily(...)`, `Weekly(...)`": "data", "A blank in the column counts as \"no member\"": "data",
    "A misspelled limit in `stats_groups`": "one entry", "Live with `core: python` is not cured yet:": "no result",
    "A monthly stock strategy beside coins missed the months that begin on a weekend": "data",
    "A stop, target, entry or exit rule on a target strategy was thrown away without a word.": "stops",
    "A target strategy without `quantity_expr` put 95 percent into every symbol": "stops",
    "MAE and MFE in a rule work by themselves": "rare", "A scan with a named average used it before it had its bars": "no result",
    "Formulas (behaviour change): `clamp(x, lo, hi)`": "rare", "RTS weights books (`DynamicSizing` with `TargetNextOpen`": "rare",
    "`QtyType: Percent` without `Quantity` bought far too much": "rare", "Two `Using:` lines in a StatsGroup": "rare",
    "A young stock has `KAMA`, `TSI`, `PPO` and `VO`": "one entry",
    "Settings that never trade no longer count": "a search", "The page that `generate_html_report` makes": "a page",
}


def _version(made_with: str | None) -> tuple[int, ...]:
    """The numbers of a version. None, or an older app's "source-tree": older than every entry."""
    return tuple(int(number) for number in re.findall(r"\d+", made_with or ""))


def of_run(made_with: str | None, config: Mapping[str, Any], *, index: SourceIndex | None = None, intraday: bool = False,
           symbols: int | None = None) -> list[dict[str, str]]:
    """The corrections since ``made_with`` (None: older than every entry) that concern a strategy configuration, as {version, said}."""
    made, run = _version(made_with), _Run(config, index, intraday, symbols)
    return [{"version": item.version, "said": item.said} for item in CORRECTIONS if made < _version(item.version)
            and any(item.concerns(strategy, run) for strategy in config.get("strategies") or ())]


def of_script(made_with: str | None, path, *, source_text: str | None = None, data=None, file_bindings=None, intraday: bool = False,
              symbols: int | None = None) -> list[dict[str, str]]:
    """``of_run`` for the text of a script that ran once. When today's check refuses it, that is the one answer."""
    from photontest import __version__
    from photontest.rts_check import _check_rts

    if _version(made_with) >= _version(__version__):
        return []
    parsed: dict[str, Any] = {}
    stops = next((item for item in _check_rts(path, source_text=source_text, mode="test", file_bindings=file_bindings, data=data, parsed=parsed)
                  if item.severity == "error" and not item.code.startswith("data.")), None)
    if stops and re.search("No such file|file not found|not installed", stops.message):
        return []  # this computer changed, not PhotonTest
    if stops:
        return [{"version": __version__, "said": f"The script stops today, line {stops.line}: {re.sub(r'^[^ ]+: ', '', stops.message)}"}]
    return of_run(made_with, parsed["config"], index=parsed["index"], intraday=intraday, symbols=symbols) if "config" in parsed else []
