"""PhotonTest additions to RealTest's script language: one registry (B27).

A name is RealTest's unless it is a row here. The RealTest catalogues stay where they are
(``REALTEST_STRATEGY_ELEMENTS``, ``RTS_SETTINGS_POLICY``, the StatsGroup keys and the function
catalogue); drift tests keep them and this registry in agreement. Each row says how the addition
reaches RealTest:

- ``shorthand``: lowered to plain RealTest text when the script is imported;
- ``engine``: no RealTest form, it needs the PhotonTest engine;
- ``tool``: a CLI or app feature, never written in a script.

``photontest -check`` lists the additions a script uses (``additions_used``), found from the authored
text before any lowering, and ``-check --realtest`` turns each into an error. That flag detects known
additions only; it does not certify that native RealTest runs the script.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable, Iterable

from photontest.rts_check import _SETTINGS_SECTIONS, RtsDiagnostic, SourceIndex, SourceLocation

KINDS = ("setting", "import_field", "strategy_field", "statsgroup_field", "top_section", "function", "syntax", "behaviour", "tool")
LOWERINGS = ("shorthand", "engine", "tool")


@dataclass(frozen=True)
class _Probe:
    script: Any  # the authored RTSScript
    index: SourceIndex
    default_data: dict[str, Any] | None


Span = tuple[int, int]  # effective source lines (first, last) of an authored item


@dataclass(frozen=True)
class RtsAddition:
    name: str
    kind: str
    lowering: str
    summary: str
    doc_anchor: str  # relative to docs/
    detect: Callable[[_Probe], list[Span]] | None = None


_SHORT_FORMS = "RTS_LANGUAGE.md#short-forms-photontest"
_ENSEMBLES = "RTS_LANGUAGE.md#ensembles-photontest"
_TRADING_SECTIONS = ("strategy", "template", "benchmark", "data", "library", "statsgroup", "combined")
_STRATEGY_SECTIONS = ("strategy", "template", "benchmark")
_FORMULA_CAPS = ("maxpositions", "maxexposure", "maxnetexp", "minnetexp")
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)")
_BOOK_CALL = re.compile(r"\b(?:Combined\s*\(\s*)?(?:PositionSum|OrderSum)\s*\(", re.I)
_EQUITY_VOLATILITY = re.compile(r"\bStdDev\s*\(\s*S\.NetPct\b", re.I)


def _items(probe: _Probe, sections: Iterable[str], key: str | None = None):
    sections = tuple(sections)
    for entry in probe.index.entries:
        if entry.key is not None and entry.section in sections and (key is None or entry.key == key):
            yield entry, probe.index.value_text(entry)


def _key(sections: Iterable[str], key: str, value: Callable[[str], bool] = lambda text: True):
    def detect(probe: _Probe) -> list[Span]:
        return [(entry.start, entry.end) for entry, text in _items(probe, sections, key) if value(text)]
    return detect


_GROUP_SECTIONS = ("statsgroup", "combined")


def _either(sections: Iterable[str], *keys: str):
    detectors = [_key(sections, key) for key in keys]
    return lambda probe: sorted(span for detect in detectors for span in detect(probe))


def _default_data(probe: _Probe) -> list[Span]:
    if probe.default_data is None:
        return []
    settings = probe.index.find(_SETTINGS_SECTIONS)
    return [(settings.start, settings.end) if settings is not None else (0, 0)]


def _formula_caps(probe: _Probe) -> list[Span]:
    """A StatsGroup cap that is a formula; a number, Parameters name or numeric Library item is RealTest."""
    script = probe.script
    parameters = {str(name).casefold() for name in script.parameters}
    constants = {str(name).casefold() for name, text in script.library.items() if _NUMBER.fullmatch(str(text).strip())}
    out = []
    for entry, text in _items(probe, ("statsgroup", "combined")):
        value = text.strip()
        if (entry.key in _FORMULA_CAPS and value and not _NUMBER.fullmatch(value)
                and value.casefold() not in parameters | constants):
            out.append((entry.start, entry.end))
    return out


def _call_end(text: str, open_paren: int) -> int:
    depth = 0
    for position in range(open_paren, len(text)):
        depth += {"(": 1, ")": -1}.get(text[position], 0)
        if depth == 0:
            return position + 1
    return len(text)


def _book_totals_back(probe: _Probe) -> list[Span]:
    """``Combined(PositionSum(...))[k]``, ``OrderSum(...)[k]`` or an item built from them read ``[k]``."""
    book_items = [entry.key for entry, text in _items(probe, ("data", "library")) if _BOOK_CALL.search(text)]
    item_read = re.compile(rf"(?<![\w.])(?:{'|'.join(map(re.escape, book_items))})\s*\[", re.I) if book_items else None
    out = []
    for entry, text in _items(probe, _TRADING_SECTIONS):
        # Each match starts at the outermost call (Combined( when present); a [ after its end reads bars back.
        lagged = any(text[_call_end(text, text.index("(", match.start())):].lstrip().startswith("[")
                     for match in _BOOK_CALL.finditer(text))
        if lagged or (item_read is not None and item_read.search(text)):
            out.append((entry.start, entry.end))
    return out


_IS_STOP_LIMIT_FILL = re.compile(r"(?<![\w.])IsStopLimitFill\b", re.I)


def _is_stop_limit_fill(probe: _Probe) -> list[Span]:
    return [(entry.start, entry.end) for entry, text in _items(probe, _TRADING_SECTIONS)
            if _IS_STOP_LIMIT_FILL.search(text)]


_STORE_VALUE = re.compile(r"(?<![\w.])StoreValue\s*\(", re.I)


def _store_value(probe: _Probe) -> list[Span]:
    return [(entry.start, entry.end) for entry, text in _items(probe, _TRADING_SECTIONS)
            if _STORE_VALUE.search(text)]


def _equity_volatility(probe: _Probe) -> list[Span]:
    return [(entry.start, entry.end) for entry, text in _items(probe, _TRADING_SECTIONS)
            if _EQUITY_VOLATILITY.search(text)]


def _section(name: str):
    def detect(probe: _Probe) -> list[Span]:
        return [(entry.start, entry.end) for entry in probe.index.entries
                if entry.section == name and entry.key is None]
    return detect


def _ensemble_call(probe: _Probe) -> list[Span]:
    from photontest.rts_import import ensemble_calls

    return [(entry.start, entry.end) for entry, text in _items(probe, _TRADING_SECTIONS) if ensemble_calls(text)]


def _setting(name: str):
    return _key(_SETTINGS_SECTIONS, name.casefold())


def _column(probe: _Probe) -> list[Span]:
    names = {str(name).casefold() for name in probe.script.columns}
    return [(entry.start, entry.end) for entry, _ in _items(probe, ("data",)) if entry.key in names]


def _learn(probe: _Probe) -> list[Span]:
    names = {str(name).casefold() for name in probe.script.learns}
    return [(entry.start, entry.end) for entry, _ in _items(probe, ("data",)) if entry.key in names]


RTS_ADDITIONS: tuple[RtsAddition, ...] = (
    RtsAddition(
        "Default data", "behaviour", "engine",
        "A script with no `Import` and no `DataFile` runs on your default data: `--data`, else the "
        "`PHOTONTEST_DEFAULT_DATA` environment variable, else the `default_data` setting.",
        "RTS_LANGUAGE.md#4-where-the-bars-come-from", _default_data),
    RtsAddition(
        "LongHistory", "import_field", "engine",
        "`LongHistory: True` in an Import with `DataSource: Yahoo` puts simulated daily bars before the first real one of the funds that "
        "PhotonTest has a source for: 2x, 3x and inverse funds from the fund they multiply, others from their index or an older mutual fund. "
        "The report shades the simulated days and shows the results on real prices beside the full ones. Counts in tests only: order sheets "
        "and live trading use real prices alone.",
        "RTS_LANGUAGE.md#simulated-history-photontest", _key(("import",), "longhistory", lambda text: text.strip().casefold() == "true")),
    RtsAddition(
        "Funding", "setting", "engine",
        "Perpetual-futures funding. `Funding: FundingFee` charges the funding rate column of the data on the "
        "value of each open position at each funding time. `Funding: <formula>` sets the amount per share, "
        "for example `FundingFee * 2` to test higher funding. `Funding: StoreValue(funding, rate_x_mark)` charges "
        "a catalog event dataset (rate times settlement mark) on the bar each settlement ends in, and stops when "
        "a settlement is unknown. Available rates are charged by default unless a "
        "Commission formula already uses a funding item. `Funding: 0` turns automatic funding off.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _setting("Funding")),
    RtsAddition(
        "EMAPrecision", "setting", "engine",
        "The EMA precision, in percent, that sets how many bars an inline `EMA`, `ATR`, `RSI` or `ADX` "
        "reads: w = round(ln(p/100 × L/2) / ln(1 − 2/(L+1))), with L = n for EMA, 2n for ATR and RSI, 3n "
        "for ADX. The default p is 0.005. `EMAPrecision: 0` reads the whole "
        "history. Engine option `rt_ema_precision_pct`.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _setting("EMAPrecision")),
    RtsAddition(
        "Calendar", "setting", "engine",
        "The exchange calendar, for example `Calendar: NYSE`. Period ends such as `EndOfWeek` then see "
        "holidays: with Good Friday off, Thursday ends the week. Engine option `calendar`; giving the option "
        "a different value is an error. Without the line, period ends follow Monday to Friday.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _setting("Calendar")),
    RtsAddition(
        "AccountType: Cash", "behaviour", "engine",
        "`AccountType: Cash`: the account never borrows to buy. A buy that costs more than the account's cash, its "
        "commission included, is cut to the shares the cash pays for at the fill price (rounded down by `QtyRound`, also "
        "with `Reduce: False`), and dropped when that is nothing. A sale's proceeds pay for buys from the same open on. "
        "It does not limit short sales. Without the line, or with `AccountType: Margin`, buys may borrow without limit.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest",
        _key(_SETTINGS_SECTIONS, "accounttype", lambda text: text.strip().casefold() == "cash")),
    RtsAddition(
        "Dividends", "setting", "engine",
        "`Dividends: True` pays the data's dividend column (cash per share) on each ex-date: a long "
        "receives shares times the dividend and a short pays it. Engine option `corporate_action_policy`.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _setting("Dividends")),
    RtsAddition(
        "IdleCash", "setting", "engine",
        "`IdleCash: TBill` pays interest on the cash no position uses, at the yield of the 13-week US Treasury bill "
        "(free from Yahoo, `^IRX`) of the day before. `TBill - 0.5` pays half a percent a year less, and `4` pays a fixed 4 "
        "percent a year. The interest is in the account's curve and has its own line in the report. Strategies need no "
        "`Compounded: True`. Tests only: live, the broker pays its own interest. Rust core only.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _setting("IdleCash")),
    RtsAddition(
        "CurrencyCost", "setting", "engine",
        "`CurrencyCost: 3` beside `Currency`: each purchase and sale in another currency than the account's costs 3 basis points "
        "of its amount, added to the commission. Without the line changing money is free. Rust core only.",
        "RTS_LANGUAGE.md#an-account-in-another-currency", _setting("CurrencyCost")),
    RtsAddition(
        "ShrinkToFit", "setting", "engine",
        "`ShrinkToFit: 25`: an entry that would break a `Combined` exposure cap (`MaxSymExp`, `MaxExposure`, "
        "`MaxNetExp`, `MinNetExp`) is cut to the room left under it instead of dropped. The room counts the "
        "positions and every working order. The order never gets bigger than its `Quantity`, and it is still "
        "dropped when the room is below the given percent of it. Without the line an order that does not fit "
        "is dropped whole. "
        "Rust core only; paper and live run it too.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _setting("ShrinkToFit")),
    RtsAddition(
        "TaxRates", "setting", "engine",
        "`TaxRates: 37, 20` also shows the results after tax: 37 percent on gains held up to one year, 20 percent on "
        "longer ones. `TaxRates: 25` is one rate for all. No trade and no other number changes.",
        "RTS_LANGUAGE.md#after-tax-photontest", _setting("TaxRates")),
    RtsAddition(
        "Budget", "statsgroup_field", "shorthand",
        "`Budget: 40` on a StatsGroup scales each member's sizing rule to 40 percent: its `Quantity` becomes "
        "`(q) * (40 / 100)` at import, and so do the "
        "targets of a weights strategy. It reserves no capital; caps and statistics stay book-relative.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _key(("statsgroup",), "budget")),
    RtsAddition(
        "MaxFillExp", "statsgroup_field", "engine",
        "`MaxFillExp: 12.5` on a StatsGroup (or `Combined`) caps the members' open positions plus each new fill at "
        "12.5 percent of equity, checked when an entry fills, not when its order is placed: resting orders never "
        "count, and fills in one bar see each other. A fill that does not fit is refused (`max_fill_exposure`). "
        "Held positions count at the decision close, this bar's fills at their fill price. "
        "Rust core only; live and paper trading refuse it.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _either(_GROUP_SECTIONS, "maxfillexp", "maxfillexposure")),
    RtsAddition(
        "FillShrink", "statsgroup_field", "engine",
        "`FillShrink: 50` beside `MaxFillExp`: a fill that does not fit is cut to the room left instead of refused, "
        "never above its order, and still refused when less than 50 percent of it fits. Rust core only.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _either(_GROUP_SECTIONS, "fillshrink")),
    RtsAddition(
        "Using: @Group", "statsgroup_field", "shorthand",
        "`Using: @Dips, Trend` in a StatsGroup lists the members of StatsGroup `Dips` plus `Trend`. The "
        "names are filled in at import; only members are copied, not caps or Budget.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest",
        _key(("statsgroup", "combined"), "using", lambda text: "@" in text)),
    RtsAddition(
        "Default template", "top_section", "shorthand",
        "`Default: Base` on its own line: every Strategy and Benchmark without `Using:` uses Template `Base`. "
        "Lowered at import to `Using: Base`.",
        _SHORT_FORMS, _section("default")),
    RtsAddition(
        "Offsets", "top_section", "engine",
        "Offset portfolios: the book runs once per `mNN` line on bars that close NN minutes before the "
        "round hour or day (built from the Import's 5- or 10-minute bars), each with its own Parameters values and "
        "`Weight`, and the offsets are combined on the real clock (`Rebalance: Continuous` or `None`) beside a "
        "`Compare` run. `photontest -test SCRIPT --offset m20` runs one offset alone.",
        "RTS_LANGUAGE.md#offsets-photontest", _section("offsets")),
    RtsAddition(
        "Node", "top_section", "engine",
        "`Node: Core` builds a weights tree from installed blocks: `Parts:` (other Nodes and "
        "`Leaf(\"module:function\", ...)` columns, each with an optional weight), `Slot:` (a daily slot, or clock times on minute bars), `Combine:`, `Overlays:` and, "
        "on the root Node, `EventOverlays:`. A strategy trades it with `Weights: Core`. The same records as Python `photontest.tree`; leaves follow the "
        "trust rule of `Column()`. A Node may hold a whole script, `Script(\"file.rts\", ...)`, as its only part (a "
        "weights script nests as its Nodes). "
        "Backtests; live configs load it with `photontest.tree.from_rts`.",
        "RTS_LANGUAGE.md#nodes-photontest", _section("node")),
    RtsAddition(
        "Weights", "strategy_field", "engine",
        "`Weights: Core` makes the strategy trade the weights of the Node `Core`, whatever its slot. It stands for "
        "`DynamicSizing: True`, `QtyType: Weight` and the target fields (`TargetNextOpen: Core` and "
        "`TargetThisClose: Core` for a daily slot, a target at the next bar's open for clock times); for a daily slot those "
        "lines still work without it, and giving both is refused.",
        "RTS_LANGUAGE.md#nodes-photontest", _key(_STRATEGY_SECTIONS, "weights")),
    RtsAddition(
        "Hold", "strategy_field", "shorthand",
        "`Hold: While X` is `EntrySetup: X` plus `ExitRule: not (X)`: hold while X is true. `Hold: Overnight` "
        "is `ExitRule: 1` plus `ExitTime: NextOpen`. Lowered on the block's own items, before its template.",
        _SHORT_FORMS, _key(_STRATEGY_SECTIONS, "hold")),
    RtsAddition(
        "Symbols", "strategy_field", "shorthand",
        "`Symbols: QQQ 2, SPY 1` trades only those symbols: the EntrySetup becomes "
        "`InSet(Symbol, $QQQ, $SPY) and (E)`, and weights split the Quantity: "
        "`(q) * IF(Symbol = $QQQ, 2 / 3, 1 / 3)`. Weights are optional.",
        _SHORT_FORMS, _key(_STRATEGY_SECTIONS, "symbols")),
    RtsAddition(
        "Ensemble", "strategy_field", "shorthand",
        "`Ensemble: N, Cut` makes one strategy per combination of the listed Parameters' values "
        "(`index_dip__N2_Cut10`, ...), each with its `Quantity` divided by the number of copies; a StatsGroup named "
        "after the block holds the copies. Data items that read an axis get one copy per value.",
        _ENSEMBLES, _key(("strategy",), "ensemble")),
    RtsAddition(
        "Ensemble()", "function", "shorthand",
        "`Ensemble(10, 15, 20)` inside a strategy item or a Data item it reads: one copy per value, as with "
        "`Ensemble:`, without a Parameters line. The same call text is one axis.",
        _ENSEMBLES, _ensemble_call),
    RtsAddition(
        "Filter", "strategy_field", "shorthand",
        "`Filter: F`, usually in a template, is ANDed into each strategy's EntrySetup: `(F) and (E)`. A strategy's "
        "own Filter replaces the template's.",
        _SHORT_FORMS, _key(_STRATEGY_SECTIONS, "filter")),
    RtsAddition(
        "Formula caps", "statsgroup_field", "engine",
        "A StatsGroup's `MaxPositions`, `MaxExposure`, `MaxNetExp` or `MinNetExp` may be a formula, "
        "evaluated once per bar on the book at the decision close.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _formula_caps),
    RtsAddition(
        "Tracker: True", "strategy_field", "engine",
        "Runs the strategy as a standalone tracker. The `Visible` and `Hidden` tracker forms are "
        "accepted too.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest",
        _key(_STRATEGY_SECTIONS, "tracker", lambda text: text.strip().casefold() == "true")),
    RtsAddition(
        "EntrySkipEachBar", "strategy_field", "engine",
        "`EntrySkipEachBar: True`: a daily strategy's resting entry checks `EntrySkip` on every intraday bar "
        "it waits, on the previous bar's close and the intraday clock, and is cancelled when it holds. "
        "Without it, `EntrySkip` is checked once, on the decision bar.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _key(_STRATEGY_SECTIONS, "entryskipeachbar")),
    RtsAddition(
        "Book totals bars back", "syntax", "engine",
        "`Combined(PositionSum(...))[k]` (also `OrderSum` and an item built from them) is the book total at "
        "the close `k` bars back. Any other bars-back read of the book is refused.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _book_totals_back),
    RtsAddition(
        "StdDev(S.NetPct, n)", "function", "engine",
        "The volatility of equity: the population standard deviation of the scope's `S.NetPct` over the last "
        "`n` completed bars.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _equity_volatility),
    RtsAddition(
        "IsStopLimitFill", "function", "engine",
        "`IsStopLimitFill` in a Commission or Slippage formula is 1 for a stop or limit fill and 0 for a market "
        "fill, so one cost item can price both exit kinds.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest", _is_stop_limit_fill),
    RtsAddition(
        "StoreValue", "function", "engine",
        "`StoreValue(premium_1h, close)` reads a field of a catalog dataset (the PhotonData client's `datasets()`) "
        "on each bar: the latest record published by the bar's close (an event dataset: the sum of the events during "
        "the bar), known only at that close, like `C`. A coarser clock reads each completed period (an interval "
        "value at its last bar, an event sum); a forming period is refused; live and paper trading refuse it.",
        "RTS_LANGUAGE.md#datasets-photontest", _store_value),
    RtsAddition(
        "Column()", "function", "engine",
        "`MomZ: Column(\"lab.features:momentum_z\", lookback = 60)`, as a whole Data item, makes a column from a "
        "trusted Python function marked `@pt.column` (offered by an installed package, or its module listed in "
        "`PHOTONTEST_TRUSTED_COLUMN_MODULES`). It runs before the bar loop on the test bar size, and formulas read "
        "`MomZ` like any other column. `-check` never imports the function. Look-ahead checks are opt-in in backtests "
        "and always on in live and paper trading.",
        "RTS_LANGUAGE.md#columns-photontest", _column),
    RtsAddition(
        "Learn()", "function", "engine",
        "`Pred: Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], model = ridge)`, as a whole Data item, fits a "
        "model walk-forward before the bar loop: each refit trains only on labels complete at its cutoff and forecasts "
        "the bars up to the next refit. Formulas read `Pred` like any other column. Targets: `FwdRet(n)`, "
        "`FwdRet(n, Close)`, `FwdVol(n)`, `#PercentRank FwdRet(n)`, yes/no comparisons of `FwdRet` and "
        "`Barrier(up, down, bars)`, with `side = short` for a short sale and `up` and `down` as numbers or formulas "
        "read on the signal bar (`Barrier(2 * ATR(14) / C, ATR(14) / C, 10)`); these forward names are allowed only "
        "as a Learn target. Models: `trees` (the "
        "default, LightGBM from the `photontest[ml]` extra), `ridge`, `logistic`, scikit-learn models (`lasso`, "
        "`elastic_net`, `random_forest`, `extra_trees`, `sk(...)`), `xgboost` and `catboost`. `rows`, `weights`, "
        "`recency` and `monotone` are optional knobs, and `budget = normal` or `thorough` searches models and settings "
        "in each training window. `-check` never fits. Backtests only.",
        "RTS_LANGUAGE.md#learn-photontest", _learn),
    RtsAddition(
        "Prices", "setting", "engine",
        "`Prices: mark_1h` takes each bar's `O H L C` from a catalog price dataset (the PhotonData client's "
        "`datasets()`) whose bars have the same size as the test's; `V` and the other columns stay from the trade "
        "bars. A bar without an exact record becomes a missing bar (no fill, held at the last mark), and the run "
        "reports how many. Live and paper trading refuse it.",
        "RTS_LANGUAGE.md#datasets-photontest", _setting("Prices")),
    RtsAddition(
        "MinOrder", "setting", "engine",
        "`MinOrder: specs` refuses an entry or add whose rounded quantity is below the exchange minimum of the "
        "catalog `specs` dataset at its decision bar (`market_min_qty` for a market order when present, else "
        "`min_qty`), or whose notional at the order's limit, stop or decision close is below `min_notional`; the "
        "refusal reason is `below_exchange_minimum`. Exits are never blocked, `QtyRound` is unchanged, and live and "
        "paper trading refuse it.",
        "RTS_LANGUAGE.md#datasets-photontest", _setting("MinOrder")),
    RtsAddition(
        "Equity statistics on intraday bars", "behaviour", "engine",
        "`S.TWEQ`, `S.NetPct`, `S.DDPct` and the other equity statistics settle at every closed intraday bar. "
        "Not detected by `-check`.",
        "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest"),
    *(RtsAddition(name, "tool", "tool", summary, "PHOTONTEST_AND_REALTEST.md#2-only-in-photontest") for name, summary in (
        ("-check", "`photontest -check` checks a script without running it, every problem at `file:line:col`."),
        ("rt-audit", "`photontest rt-audit` lists every construct by compatibility class."),
        ("--bind", "`--bind SOURCE=LOCAL` points a file named in the script at a local file."),
        ("Sweeps", "Sweeps over the numbers of a script (PhotonDesk and MCP)."),
        ("Alone", "Alone runs: each strategy or StatsGroup on its own, with the trades it missed in the book."),
        ("expand", "`photontest expand SCRIPT` prints the script with its PhotonTest shorthand written out as plain "
                   "RTS (Test mode); it imports and trades the same."),
        ("Script history", "Every save of a script is kept in a private git repository per scripts folder."),
        ("P&L breakdown", "P&L by side, strategy and StatsGroup, and the refused entries with their limit."),
        ("PhotonDesk and agents", "The desktop app and the MCP server for agents."),
        ("Python API", "The same engine from Python, with a declarative strategy DSL."),
        ("Engine options", "Engine options of PhotonTest's own."),
        ("Live trading", "The live daemon steps the same engine against a broker account on a schedule."),
    )),
)


def addition_spans(script: Any, index: SourceIndex, *,
                   default_data: dict[str, Any] | None = None) -> list[tuple[RtsAddition, list[Span]]]:
    """The additions an authored script uses, in registry order, each with its effective source lines."""
    probe = _Probe(script, index, default_data)
    return [(row, spans) for row in RTS_ADDITIONS if row.detect is not None and (spans := row.detect(probe))]


def additions_used(script: Any, index: SourceIndex, *,
                   default_data: dict[str, Any] | None = None) -> list[tuple[RtsAddition, list[SourceLocation]]]:
    """The additions an authored script uses, in registry order, each with its authored locations."""
    return [(row, [index.span(start, end) for start, end in spans])
            for row, spans in addition_spans(script, index, default_data=default_data)]


def summary_line(used: list[tuple[RtsAddition, list[SourceLocation]]]) -> str:
    return "PhotonTest additions (not RealTest): " + ", ".join(row.name for row, _ in used)


def additions_json(used: list[tuple[RtsAddition, list[SourceLocation]]]) -> list[dict[str, Any]]:
    return [{"name": row.name, "kind": row.kind, "lowering": row.lowering,
             "where": [f"{where.file}:{where.line}:{where.col}" for where in locations]}
            for row, locations in used]


def ensemble_lines(ensembles: Iterable[Any]) -> list[str]:
    """One ``-check`` line per expanded Ensemble block (B26)."""
    lines = []
    for ensemble in ensembles:
        axes = " x ".join(",".join(values) if label.startswith("Ensemble(") else f"{label} {','.join(values)}"
                          for label, values in ensemble.axes)
        count = len(ensemble.copies)
        data: dict[str, int] = {}
        for _, item, _ in ensemble.data:
            data[item] = data.get(item, 0) + 1
        extra = "".join(f"; Data {item} -> {n} copies" for item, n in data.items())
        lines.append(f"{ensemble.block} -> {count} copies: {axes} (Quantity / {count}{extra})")
    return lines


def ensembles_json(ensembles: Iterable[Any]) -> list[dict[str, Any]]:
    return [{"block": ensemble.block, "copies": [name for name, _ in ensemble.copies],
             "axes": [{"label": label, "values": list(values)} for label, values in ensemble.axes],
             "data": [{"copy": name, "item": item} for name, item, _ in ensemble.data]}
            for ensemble in ensembles]


def realtest_diagnostics(used: list[tuple[RtsAddition, list[SourceLocation]]]) -> list[RtsDiagnostic]:
    """``-check --realtest``: one error per addition used, at its first location; shorthand points at ``expand``."""
    out = []
    for row, locations in used:
        hint = "; run photontest expand for a RealTest script" if row.lowering == "shorthand" else ""
        out.append(locations[0].diagnostic("error", "realtest.addition",
                                           f"{row.name} is a PhotonTest addition; RealTest will refuse it{hint}"))
    return out


def render_section11() -> str:
    """The generated table of ``docs/RTS_LANGUAGE.md`` section 11 (between its generated markers)."""
    lowering = {"shorthand": "Shorthand: imported as plain RealTest text", "engine": "None: needs the PhotonTest engine"}
    lines = ["| Addition | Kind | RealTest form | What it does |", "|---|---|---|---|"]
    for row in RTS_ADDITIONS:
        if row.kind == "tool":
            continue
        lines.append(f"| {row.name} | {row.kind.replace('_', ' ')} | {lowering[row.lowering]} | "
                     f"{row.summary} See [more]({row.doc_anchor}). |")
    lines.append("")
    lines.append("Tools that are not part of a script: "
                 + ", ".join(f"`{row.name}`" for row in RTS_ADDITIONS if row.kind == "tool")
                 + ". See [PHOTONTEST_AND_REALTEST.md](PHOTONTEST_AND_REALTEST.md#2-only-in-photontest).")
    return "\n".join(lines) + "\n"
