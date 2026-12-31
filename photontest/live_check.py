"""Can live run this script as its test ran it? ``photontest -check SCRIPT --live`` and PhotonLive read a ``.rts`` script with this one
file: what live does not run is refused by name, with its file and line and what to write instead. It needs no account, no keys and no
server, and nothing here places an order.

The measure is a daily book behind PhotonOMS, which sends orders at the open and at the close, limits, stops and shorts. PhotonLive looks
at a book of any kind once more (``photontest_live.engine_cycle.engine_path_activation_errors``): a script that passes here passes there."""
from __future__ import annotations

import ast
from collections.abc import Collection, Iterator, Mapping
import importlib.util
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
from typing import Any

_IMPORT = frozenset("adjustment barsize datasource enddate excludelist includelist longhistory noweekends removelatest saveas startdate".split())
_SETTINGS = frozenset("""accountsize accounttype allowsamename barsize calendar cashintpct dateinput datafile daysperyear enddate endoftestexits
    idlecash marginintpct riskfreeratesym shortloanintpct shortprcdsintpct shrinktofit startdate taxrates useavailablebars""".split())
_STRATEGY = frozenset("""allocation allownovolume ambiguity barsize category commission compounded dynamicsizing entrylimit entrysetup entryskip entrystop entrytime
    entrytradevalue exitlimit exitlimitqty exitlimittime exitqty exitrule exitstop exitstopqty exitstoptime exittime exittradevalue
    filter hold maxcatexp maxcatinv maxentries maxexposure maxgrossexp maxinvested maxlongexp maxlonginv maxnetexp maxnetinv maxnewexp
    maxnewinv maxnewpos maxperturn maxpositions maxsamecat maxsamesym maxsetups maxshortexp maxshortinv maxsymexp minfreecash minnetexp
    minnetinv priceround qtyfinal qtyprice qtyround qtytype quantity reduce setupscore setupskip side slippage strategyscore symbols
    targetnextopen targetthisclose using""".split())
_REFUSED_SECTIONS = frozenset("datavaluefile eventlist eventlists node offsets pyramiding sessions stratdata tradelist".split())
_FORMULA_SECTIONS = frozenset("combined data library parameters statsgroup strategy template".split())
_REFUSED_WORDS = re.compile(r"\b(?:Column|Learn|Event|StoreValue)\b(?=\s*\()|\bDividend\b|\?[A-Za-z0-9][\w-]*|"
                            r"#\s*(?:DataValueFile|ByListNum|BySect|ByIndu)\b", re.I)
_PLAIN = re.compile(r"(?![A-Z]{4}X$)[A-Z]{1,5}|[A-Z]{1,4}[-.][AB]")  # not BTC-USD, ^GSPC or 7203.T; five letters that end in X are a mutual fund
# What the importer makes of a script without the parts above; any other name changes the test in a way live does not know.
_KNOWN = frozenset("""schema_version name description data_source engine_options initial_capital library parameters
    realtest_source strategies groups include_lists scan start_date end_date analysis_start analysis_end account_type
    allocator_mode allow_opposite_same_sym ambiguity_mode bar_label calendar engine exit_time fee_model
    fill_price_round_step liquidate_on_end qty_round_step realtest_cost_semantics rt_default_tick rt_execution_warmup
    rt_group_caps rt_library_nan_if_condition rt_library_use_available_bars rt_selection_mode rt_source_lifecycle
    selector_mode shared_cash stats_groups timeframe trading_days_per_year use_available_bars
    use_combined_equity idle_cash shrink_to_fit margin_interest_rate_annual cash_interest_rate_annual short_borrow_interest_rate_annual
    short_proceeds_interest_rate_annual account_interest_model allow_negative_free_cash _risk_free_rate_symbol""".split())

_NOTES = ("entry_trade_value", "exit_trade_value")  # they change no order, and live leaves them out
_CORRECT = "Correct the script. photontest -check names the same line."
_REMOVE = "Take it out and test the script again, or keep this script for tests."
_RETEST = "Change the script and test it again."
_WHEN = "Live scripts {} at the open or at the close ({}: NextOpen or ThisClose)."
_VALUES = {  # option or strategy field: (item, what live runs, the problem, what to do)
    "timeframe": ("BarSize", (None, "1d"), "Live scripts run on daily bars only.", _RETEST),
    "decision_timeframe": ("BarSize", (None, "1d"), "Live strategies decide on daily, weekly or monthly bars.", _RETEST),
    "calendar": ("Calendar", (None, "NYSE", "XNYS"), "Live scripts follow the New York exchange (Calendar: NYSE).", _RETEST),
    "qty_round": ("QtyRound", range(1, 10_000), "Live sends whole shares.", "Set QtyRound: 1 and test it again."),
    "entry_time": ("EntryTime", (None, "next_open", "intraday", "this_close"), _WHEN.format("buy", "EntryTime"),
                   "Write EntryTime: ThisClose and EntrySetup: (your rule)[1]. It buys on the same days, sized at that close. Test it again."),
    "exit_time": ("ExitTime", (None, "next_open", "this_close"), _WHEN.format("sell", "ExitTime"),
                  "The same trade is ExitTime: ThisClose with the prices and Data items in ExitRule a day older, such as C[1]. BarsHeld and "
                  "FillPrice stay. Test it again."),
    "exit_stop_time": ("ExitStopTime", (None, "intraday"), "Live has a stop that works all day, and none that waits for the close or the next open.",
                       "Write the level into ExitRule, such as ExitRule: (your rule) or C < FillPrice * 0.95, and test it again."),
    "exit_limit_time": ("ExitLimitTime", (None, "intraday"), "Live has a target that works all day, and none that waits for the close or the next open.",
                        "Write the level into ExitRule, such as ExitRule: (your rule) or C > FillPrice * 1.05, and test it again.")}

PRICE_FILE = "Live scripts read Yahoo's daily prices for the symbols they name. A price file of your own gets no new days by itself."
_YOURS = "(your symbols)"
_FILE_LINES = re.compile(r"^[ \t]*(?:DataSource|DataFile|DataPath|CSV\w+)[ \t]*:.*(?:\n|\Z)", re.I | re.M)
_LIST = re.compile(r"^[ \t]*IncludeList[ \t]*:", re.I | re.M)
CAN_READ = "Live can read this script. The start still tests it on today's prices and looks at the account."


class ScriptRefused(ValueError):
    """Everything that keeps a script from trading live: ``rows`` of (where, problem, what to do)."""

    def __init__(self, rows: list[tuple[str, str, str]]) -> None:
        self.rows = list(dict.fromkeys(rows))
        super().__init__("; ".join(f"{where}: {problem} {fix}" for where, problem, fix in self.rows))


class ScriptBook(list):
    """The script's strategies, with what their test ran on: ``options``, the composed ``text``, ``symbols``, the names each may
    trade (``trades``), ``account_size``, the first day of prices its test read (``history_start``), the lines of its settings
    (``places``), and ``notes``: what live does otherwise than the test, one line each."""

    def __init__(self, strategies: Any, **parts: Any) -> None:
        super().__init__(strategies)
        vars(self).update(parts)

    @property
    def closes(self) -> bool:
        """Whether some of its orders go at the close."""
        return any(item.target_events or "this_close" in (item.entry_time, item.exit_time or self.options.get("exit_time")) for item in self)

    @property
    def borrows(self) -> bool:
        """Whether its account may borrow. How much it does is in its test."""
        return self.options.get("account_type") != "cash"


def _chart_names(options: Mapping[str, Any]) -> set[str]:
    """What the evening before a trade knows by name: prices, Data items and Parameters."""
    return {name.lower() for name in ("O", "H", "L", "C", "V", *(options.get("library") or {}), *(options.get("parameters") or {}))}


def _names(node: ast.AST) -> set[str]:
    """What a formula reads, without the functions it calls."""
    called = {id(item.func) for item in ast.walk(node) if isinstance(item, ast.Call)}
    return {item.id.lower() for item in ast.walk(node) if isinstance(item, ast.Name) and id(item) not in called}


def _name_parts(strategy: Any, library: dict[str, Any], known: set[str]) -> None:
    """A stop or target is worked out when its entry fills, from that price and from named values of the evening before. So each
    part of the formula that needs the chart, such as ATR(14) or L[1], becomes a Data item, as if the script had named it."""
    from photontest.exit_template import _ENTRY_MARKS, _FUNCTIONS, _LIFECYCLE_INPUTS, FILL_PRICE_NAMES

    class Parts(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            charted = isinstance(node, ast.Subscript) or isinstance(node, ast.Call) and getattr(node.func, "id", "") not in _FUNCTIONS
            if not charted or not _names(node) <= known:
                return self.generic_visit(node)
            text = ast.unparse(node).replace("'", '"')
            name = next((name for name, item in library.items() if item == text), f"ExitPart{len(library)}")
            library[name] = text
            return ast.Name(id=name, ctx=ast.Load())

    for field in ("exit_stop", "exit_limit"):
        if text := str(getattr(strategy, field, None) or "").strip():
            try:
                level = Parts().visit(ast.parse(text, mode="eval"))
                # Without a value of the position the Rust core refuses some indicators here, such as MA, over the last digit of a number.
                own = _names(level) & (_LIFECYCLE_INPUTS | _ENTRY_MARKS | FILL_PRICE_NAMES)
                setattr(strategy, field, ast.unparse(level) + ("" if own else " + 0 * fill_price"))
            except SyntaxError:
                pass  # ``_order_rows`` names it


def _order_rows(strategy: Any, options: Mapping[str, Any], book_closes: bool) -> Iterator[tuple[str, str, str]]:
    """(item, problem, what to do): the orders of a strategy that PhotonLive does not send, or that only a test fills."""
    from photontest.exit_template import exit_template_required_inputs, one_shot_exit_error
    from photontest.vars_substitute import apply_strategy_vars

    (strategy,) = apply_strategy_vars([strategy])

    def text(name: str) -> str:
        return str(getattr(strategy, name, None) or "").strip()

    long, at_close, library = strategy.side != "short", strategy.entry_time == "this_close", options.get("library") or {}
    known = _chart_names(options)
    slow = bool(strategy.bar_size) or strategy.decision_timeframe not in (None, "1d")
    for field, item, sign in ("entry_limit", "EntryLimit", "<=" if long else ">="), ("entry_stop", "EntryStop", ">=" if long else "<="):
        if text(field) and at_close:
            yield item, f"Live sends no order with a price of its own at the close ({item} with EntryTime: ThisClose).", \
                f"Take {item} out and ask in the rule: EntrySetup: (your rule) and C {sign} {{}}. Test it again."
        elif text(field) and strategy.entry_time == "next_open":
            yield item, f"With EntryTime: NextOpen a test fills {item} at the open only, and live would keep the order all day.", \
                "Take EntryTime out: then the order works all day in the test too. Test it again."
    if text("entry_limit") and text("entry_stop") and (slow or strategy.qty_price == "order_price"):
        yield "EntryStop", "Live sends EntryStop with EntryLimit for one day at a time, sized from the last close.", \
            f"Use one of the two{', or BarSize: Daily' if slow else ', or take QtyPrice out'}. Test it again."
    for field, item, sign in ("exit_stop", "ExitStop", "<" if long else ">"), ("exit_limit", "ExitLimit", ">" if long else "<"):
        if book_closes and "prevexit" in text(field).lower():
            yield item, "Live cannot use PrevExitStop or PrevExitLimit in a script that buys at the close.", _REMOVE
        if not text(field) or getattr(strategy, f"{field}_time", None) not in (None, "intraday"):
            continue
        only = SimpleNamespace(**{field: text(field)})
        cure = f"Ask at each close: ExitRule: (your rule) or C {sign} {{}}. Test it again."
        if part := f"{item}Qty" if text(f"{field}_qty") else "ExitQty" if text("exit_qty") else "":
            yield part, f"With {item} live closes the whole position, not a part of it.", \
                f"Write two strategies with half the Quantity each, one with {item} and one without, and take {part} out. Test it again."
        if at_close:  # set from the next morning on, from that day's values
            continue
        if one_shot_exit_error(only, library) or {
                name.lower() for name in exit_template_required_inputs(only, library)} - known:
            yield item, f"Live sets {item} when the entry fills, so its formula cannot use BarsHeld, PrevExitStop or the closes since then.", cure
        elif slow and exit_template_required_inputs(only, library):
            yield item, f"On weekly or monthly bars live reads other values for {item} than the test.", \
                "Write it from FillPrice alone, such as FillPrice * 0.9, or use daily bars. Test it again."


def _refused_by_the_core(strategies: Any, options: Mapping[str, Any], symbols: Collection[str]) -> str:
    """Why the Rust core refuses the next orders of the script, asked as live asks it, with a few made-up days; "" when it gives them, or is not
    installed here."""
    import numpy as np
    import pandas as pd

    from photontest.engine.orders_mode import emit_next_bar_orders
    from photontest.engine.rust.dispatch import RustFallbackRefused, WrongCore

    days = pd.bdate_range("2024-04-01", periods=30)  # sessions of New York, every one
    price = 100 + np.sin(np.arange(len(days) * len(symbols)))
    frame = pd.DataFrame({"O": price, "H": price + 1, "L": price - 1, "C": price, "V": 1e6},
                         index=pd.MultiIndex.from_product([days, sorted(symbols)], names=["date", "symbol"]))
    try:
        emit_next_bar_orders(list(strategies), frame, 100_000.0, {**options, "core": "rust_only"})
    except WrongCore:
        return ""
    except (RustFallbackRefused, ValueError) as exc:
        return "" if importlib.util.find_spec("photon_rust_core") is None else str(exc).partition("cannot run this backtest: ")[2] or str(exc)
    return ""


def script_symbols(
    strategies: Any, options: Mapping[str, Any], panel: Collection[str]
) -> frozenset[str]:
    """Symbols the imported program names directly (L0 note 4.2).

    The static-symbol ``Extern($SYM, ...)`` sources the engine itself resolves
    (strategies and library, after variable substitution) and the beta-policy
    benchmark. A stale one makes the whole input incomplete.
    """
    from photontest.dsl_field_contract import target_event_formulas
    from photontest.engine.expression_preparation import _rewrite_extern_sources, get_preparable_expression_fields
    from photontest.vars_substitute import apply_strategy_vars

    strategies = apply_strategy_vars(list(strategies))
    # the event formulas of `target_events` too (scanned as extra library entries; only the requests are read)
    events = {f"__event_{index}_{field}": formula for index, strategy in enumerate(strategies)
              for field, formula in target_event_formulas(strategy)}
    library = {**dict(options.get("library") or {}), **events}
    try:
        _, _, requests = _rewrite_extern_sources(
            strategies,
            library,
            [str(symbol) for symbol in panel],
            "",
            allow_unlisted=True,  # this is how a named symbol the panel lacks gets into the snapshot
        )
        named = {str(request.symbol) for request in requests.values()}
    except ValueError:  # what no symbol's value can be prepared from, such as C[TradingDayOfMonth], the Rust core works out by itself
        named = _named_in_formulas([*library.values(), *(getattr(strategy, field, None) for strategy in strategies
                                                         for field in get_preparable_expression_fields())])
    beta = options.get("beta_policy")
    if isinstance(beta, Mapping) and beta.get("benchmark"):
        named.add(str(beta["benchmark"]))
    return frozenset(named)


def _named_in_formulas(formulas: list[Any]) -> set[str]:
    """The symbols that ``Extern($SPY, ...)`` names."""
    from photontest.expr_ast import FuncCall, String, Variable, walk
    from photontest.expr_parser import parse_expression

    named = set()
    for text in formulas:
        for node in walk(parse_expression(text)) if isinstance(text, str) and "extern" in text.lower() else ():
            if isinstance(node, FuncCall) and node.name.lower() == "extern" and node.args:
                first = node.args[0]
                named |= {str(first.value)} if isinstance(first, String) else (
                    {first.name} if isinstance(first, Variable) and not first.name.startswith("@") else set())
    return named


def with_yahoo(text: str, symbols: Collection[str]) -> str:
    """The script on Yahoo's prices of ``symbols`` (its own IncludeList stays) in place of the lines on its price file."""
    text = _FILE_LINES.sub("", text)
    lines = "    DataSource: Yahoo\n" + ("" if _LIST.search(text) else f"    IncludeList: {', '.join(symbols)}\n")
    if head := re.search(r"^[ \t]*Import[ \t]*:.*\n", text, re.I | re.M):
        return text[:head.end()] + lines + text[head.end():]
    settings = re.search(r"^[ \t]*Settings[ \t]*:", text, re.I | re.M)
    at = settings.start() if settings else 0
    return f"{text[:at]}Import:\n{lines}{text[at:]}"


def price_file_cure(path: Path, text: str, fix: str) -> dict[str, str]:
    """What only the computer with the price file can add to its refusal: the symbols in the words of ``fix`` and, when live needs nothing
    else, ``fix_text``: the user's file (``text``) on Yahoo's prices. It is another script: it is tested before it trades."""
    from photontest.rts_import import _source_dates_symbols
    from photontest.rts_variants import outgoing

    whole = outgoing(path, text)[0]["text"]
    file = re.search(r"^[ \t]*(?:DataFile|CSVFile)[ \t]*:[ \t]*\"?([^\"\n]+?)\"?[ \t]*(?://.*)?$", whole, re.I | re.M)
    try:
        names = [] if not file or _LIST.search(whole) else sorted(set(_source_dates_symbols(path.parent / file[1], "")[1]))
    except (OSError, ValueError, KeyError):
        names = []
    names = names if all(map(_PLAIN.fullmatch, names)) else []
    said = {"fix": fix.replace(_YOURS, ", ".join(names))} if names else {}
    try:
        fixed = with_yahoo(text, names)
        return said if can_go_live(**outgoing(path, fixed)[0])["problems"] else {**said, "fix_text": fixed}
    except (OSError, ValueError):
        return said


def read_script(path: Path, text: str | None = None) -> ScriptBook:
    """``text``: read instead of the file's."""
    from photontest.data import yahoo_symbols
    from photontest.engine.rust.lower import SYNTHESIZED
    from photontest.realtest_execution import _parse_rts_located, _photon_options, _strategy_from_dict, prepare
    from photontest.rts_check import RtsRefusal
    from photontest.rts_import import _normalize_rts_date, _read_rts_text, rts_setting_policy

    def problems(found: Any) -> list[tuple[str, str, str]]:
        return [(f"{Path(item.file).name}:{item.line}", item.message, _CORRECT) for item in found if item.severity == "error"]

    try:
        text = _read_rts_text(path)[0] if text is None else text
        script, index = _parse_rts_located(path, mode="test", file_bindings=None, source_text=text)
        config, _, said = prepare(path, script, index, read_bars=False, refuse=False, notes_only=_NOTES)
    except RtsRefusal as exc:
        raise ScriptRefused(problems(exc.diagnostics)) from exc
    except (ValueError, OSError) as exc:
        raise ScriptRefused([(path.name, str(exc), _CORRECT)]) from exc
    places = {}

    def place(entry: Any) -> str:
        file, line = index.origin(entry.start) if entry else (path, None)
        return Path(file).name + (f":{line}" if line else "")

    def named(entry: Any) -> tuple[str, ...]:
        """The symbols an item names: those of ``Symbols:``, or each ``$SPY`` in a formula."""
        text = index.value_text(entry)
        return tuple(part.split()[0].lstrip("$") for part in text.split(",") if part.strip()) if entry.key == "symbols" \
            else tuple(re.findall(r"\$([A-Za-z][\w.-]*)", text))

    symbols = tuple(yahoo_symbols(config.get("data_source")))
    shares = "|".join(name for name in symbols if "-" in name and _PLAIN.fullmatch(name))
    renamed = re.sub(rf"(?<![\w.-])(?:{shares})(?![\w.-])", lambda share: share[0].replace("-", "."), text) if shares else text
    if renamed != text:  # BRK-B is Yahoo's writing: live says BRK.B, as brokers do
        book = read_script(path, renamed)
        book.text = script.effective_source
        return book
    # What is wrong with other data than Yahoo's is no matter: the row on Yahoo says what to do.
    rows = problems(item for item in said if symbols or not item.code.startswith("data."))
    for entry in index.entries:
        section, written, refused = entry.section, index.lines[entry.start].partition(":")[0].strip(), None
        settings = section in ("settings", "testsettings")
        places.setdefault(entry.key if entry.key and settings or entry.key == "includelist" else section, place(entry))
        if section in _REFUSED_SECTIONS:
            refused = None if entry.key else written
        elif settings:  # the importer names what no test takes
            refused = written if entry.key and entry.key not in _SETTINGS and rts_setting_policy(entry.key)[0] == "applied" \
                else None
        elif section in ("strategy", "template") and entry.key and entry.key not in _STRATEGY or section == "data" and \
                entry.key in ("barsize", "datavaluefile"):
            refused = written
        elif section in _FORMULA_SECTIONS and (word := _REFUSED_WORDS.search(index.value_text(entry))):
            refused = word[0]
        elif section == "import" and symbols and entry.key and entry.key not in _IMPORT:
            refused = f"{written}: {index.value_text(entry)}"
        elif entry.key in ("includelist", "excludelist") and re.search(r"\.(txt|csv)\b", index.value_text(entry), re.I):
            rows.append((place(entry), f"{written} reads a file.", "Write the symbols in the script and test it again."))
        if refused:
            rows.append((place(entry), f"Live scripts cannot use {refused}{')' * refused.count('(')} yet.", _REMOVE))
        if symbols and section in _FORMULA_SECTIONS and (outside := sorted(set(named(entry)) - set(symbols))):
            rows.append((place(entry), f"{', '.join(outside)} is not in the IncludeList.", _RETEST))

    options = _photon_options(config, {}, None)
    traded = [strategy for strategy in config["strategies"] if not strategy.get("is_tracker")]  # a Benchmark never trades
    options.setdefault("calendar", "NYSE")  # a test without one takes the period ends from its bars, which are New York's days
    notes = []
    for strategy in traded:
        if 0 <= (step := strategy.get("qty_round", 1)) < 1:
            notes.append(f"{strategy['name']}: QtyRound {step:g} lets a test buy parts of a share. Live buys whole shares.")
            strategy["qty_round"], options["qty_round_step"] = 1.0, max(1.0, options.get("qty_round_step") or 1.0)
        if strategy.get("qty_final") and strategy.get("qty_type") != "shares":
            notes.append(f"{strategy['name']}: with QtyFinal a test sizes from the open and live from the close before it, so live can buy a "
                         "few shares more or fewer.")
    if noted := [strategy["name"] for strategy in traded if [strategy.pop(field) for field in _NOTES if field in strategy]]:
        notes.append(f"{', '.join(noted)}: EntryTradeValue and ExitTradeValue are notes in the test's trade list. They change no order, "
                     "and live leaves them out.")
    for strategy in traded:  # sold at the next close by today's rule = sold at this close by yesterday's; a test reads BarsHeld on the day of the sale
        if strategy.get("exit_time") == "next_close" and not {"bar_size", "decision_timeframe", "position_mode"} & {*strategy}:
            rule = str(strategy.get("exit_rule") or 0)
            try:
                read = _names(ast.parse(rule, mode="eval"))
            except SyntaxError:  # such as another strategy's shares, @Dip
                continue
            if read == {"bars_held"} or read <= _chart_names(options) | SYNTHESIZED:
                late = "" if strategy.get("entry_time") != "this_close" else " and bars_held >= 1"
                strategy.update(exit_time="this_close", exit_rule=rule if read == {"bars_held"} else f"({rule})[1]{late}")
    for owner, values in [("_portfolio.settings", options), *((strategy["name"], strategy) for strategy in traded)]:
        rows += [(place(index._entry_for_path(f"{owner}.{written}")), ("" if owner[0] == "_" else f"{owner}: ") + problem, fix)
                 for field, (written, runs, problem, fix) in _VALUES.items()
                 if field in values and values[field] not in runs]
    if not symbols and not any(row[1].endswith("reads a file.") for row in rows):
        rows.append((places.get("datafile") or places.get("import") or path.name, PRICE_FILE,
                     f"Write DataSource: Yahoo and IncludeList: {_YOURS} under Import:, take DataFile out, and test it again."))
    rows += [(places["includelist"], f"{name} is not a plain US stock or ETF symbol in capital letters, such as SPY or BRK.B.", _RETEST)
             for name in symbols if not _PLAIN.fullmatch(name) or "-" in name]

    places |= {strategy["name"]: place(index._entry_for_path(strategy["name"])) for strategy in traded}
    scopes = {strategy["name"]: index._entry_for_path(f"{strategy['name']}.Symbols") for strategy in traded}
    trades = {name: named(own) if own and own.key == "symbols" else symbols for name, own in scopes.items()}
    built = [_strategy_from_dict(strategy, parameters=config.get("parameters") or {}) for strategy in traded]
    library = dict(options.get("library") or {})
    at_close = any(item.entry_time == "this_close" for item in built)
    for strategy in built:
        _name_parts(strategy, library, _chart_names(options))
        options.update({"library": library} if library else {})
        for item, problem, fix in _order_rows(strategy, options, at_close):
            entry = index._entry_for_path(f"{strategy.name}.{item}")
            rows.append((place(entry), f"{strategy.name}: {problem}", fix.format(" ".join(index.value_text(entry).split()) if entry else "")))
    lists = {name for name, found in (options.get("realtest_data_bindings") or {}).items() if found} <= {"lists", "ordered_include_lists"}
    unknown = sorted({*config, *options} - _KNOWN - ({"realtest_data_bindings"} if lists else set()))  # InList and ListNum: numbers of a symbol
    if unknown and not rows:
        rows.append((path.name, f"Live scripts cannot use a part of this script yet ({', '.join(unknown)}).", _REMOVE))
    if rows:
        raise ScriptRefused(rows)
    for name in ("analysis_start", "analysis_end", "start_date", "end_date"):  # the test's window
        options.pop(name, None)
    imports = config["realtest_source"]["import_settings"]  # without a StartDate a test reads everything there is
    history_start = _normalize_rts_date(imports["start_date"] or "", date_input=imports["date_input"] or "MDY") or "1900-01-01"
    if len(built) > 1 and re.search(r"\bS\.Equity\b", script.effective_source, re.I):
        notes.append("S.Equity: at the start live gives each strategy the share of the money that it has in the whole test today, not an equal one.")
    tests_only = {  # they change no order, or what the broker does by itself
        "LongHistory": re.search(r"^\s*LongHistory\s*:\s*True\b", script.effective_source, re.I | re.M),
        "IdleCash": options.pop("idle_cash", None) is not None, "RiskFreeRateSym": options.pop("_risk_free_rate_symbol", None),
        "TaxRates": "taxrates" in places,
        "EndOfTestExits": options.pop("liquidate_on_end", False) and "endoftestexits" in places}
    if said := [name for name, there in tests_only.items() if there]:
        notes.append(f"{', '.join(said)} count{'s' if len(said) == 1 else ''} in tests only.")
    if any(item.slippage or item.commission or item.commission_fixed for item in built) or any(key.endswith("interest_rate_annual") for key in options):
        notes.append("Slippage, commission and interest are the test's own. Live pays what the broker takes.")
    options["liquidate_on_end"] = False
    if reason := _refused_by_the_core(built, options, symbols):
        named = re.match(r"(\w+): (\w+)", reason)  # "Dip: entry_setup reads ..."
        name, field = named.groups() if named else ("", "")
        problem, fix = f"Live runs on the fast Rust engine, which cannot run a part of this script yet: {reason}", _REMOVE
        if part := re.search(r"fn:(?:rt_)?(\w+) in a static price field \((\w+)\)", reason):
            field, word = part[2], part[1].upper() if len(part[1]) < 3 else part[1].title()
            name = next(item.name for item in built if getattr(item, field, None))
            problem = f"{name}: Live cannot use {word} in {field.title().replace('_', '')} yet."
            fix = "The same average of the last 5 closes is BBBot(5, 0). Write it so and test it again." if word == "MA" else _REMOVE
        elif "Extern position reads" in reason:
            problem = f"{name}: {field.title().replace('_', '')} cannot read the shares of another strategy in live. EntrySetup can."
        entry = index._entry_for_path(f"{name}.{field.title().replace('_', '')}")
        raise ScriptRefused([(place(entry) if entry else places.get(name, path.name), problem, fix)])
    return ScriptBook(built, options=options, notes=notes, text=script.effective_source, symbols=symbols,
                      trades=trades, places=places, history_start=history_start,
                      account_size=float(config.get("initial_capital") or 100_000.0))


def check_text(name: str, text: str) -> None:
    """Refuse what is no single script. The text holds everything it needs: an Include that is left is refused, not read."""
    from photontest.rts_import import parse_rts_text

    fix = "Send it from PhotonDesk or with photontest-live: they put its Includes in place."
    if not re.fullmatch(r"[^/\\\0]{1,60}\.rts", name, re.I) or len(text) > 1_000_000:
        raise ScriptRefused([(name[:64], "PhotonLive takes one .rts script of up to a million characters.", fix)])
    try:
        parse_rts_text(text)
    except ValueError as exc:
        raise ScriptRefused([(name, str(exc), fix)]) from exc


def can_go_live(script: str, text: str) -> dict[str, Any]:
    """Everything that keeps the script from trading live, or what it would trade. ``text`` has its Includes in place
    (``rts_variants.outgoing``)."""
    rows, said = [], None
    with tempfile.TemporaryDirectory() as place:
        try:
            check_text(script, text)
            path = Path(place, script)
            path.write_bytes(text.encode())
            book = read_script(path)
            said = {"trades": book.trades, "notes": book.notes}
        except ScriptRefused as exc:
            rows = exc.rows
    return {"problems": [dict(zip(("where", "problem", "fix"), row)) for row in rows], "script": said}


def problem_lines(answer: Any) -> str:
    """The list of what keeps a script or its deployment from starting, in an answer."""
    problems = (answer.get("problems") if isinstance(answer, dict) else None) or ()
    return "\n".join(["Fix these before it can start:"] * bool(problems) + [
        f"{number}. {row['problem']}\n   Where: {row['where']}\n   Fix: {row['fix']}"
        for number, row in enumerate(problems, 1)])


def script_lines(script: Mapping[str, Any]) -> list[str]:
    """What a script would trade, in an answer."""
    return [*(f"{name} may buy: {', '.join(symbols)}" for name, symbols in script.get("trades", {}).items()),
            *script.get("notes", ())]
