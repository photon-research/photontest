"""Can live read this script? ``photontest -check SCRIPT --live`` and PhotonLive read a ``.rts`` script with this one file: what live
does not run is refused by name, with its file and line and what to write instead. It needs no account, no keys and no server, and
nothing here places an order."""
from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path
import re
import tempfile
import time
from typing import Any

_IMPORT = frozenset("adjustment barsize datasource enddate excludelist includelist longhistory startdate".split())
_SETTINGS = frozenset("""accountsize accounttype barsize calendar dateinput datafile daysperyear enddate endoftestexits
    idlecash startdate taxrates useavailablebars""".split())
_STRATEGY = frozenset("""allocation barsize commission compounded entrysetup entrytime entrytradevalue exitrule exittime
    exittradevalue filter hold maxperturn maxpositions priceround qtyfinal qtyround qtytype quantity setupscore side slippage
    strategyscore symbols using""".split())
_REFUSED_SECTIONS = frozenset("datavaluefile eventlist eventlists node offsets pyramiding sessions stratdata tradelist".split())
_FORMULA_SECTIONS = frozenset("combined data library parameters statsgroup strategy template".split())
_REFUSED_WORDS = re.compile(r"\bExtern\s*\(\s*@\w+|\b(?:Column|Learn|InList|Event|StoreValue)\b(?=\s*\()|\b(?:ListNum|Dividend)\b|[?~][A-Za-z0-9][\w-]*|"
                            r"#\s*(?:DataValueFile|ByListNum|BySect|ByIndu)\b", re.I)  # ~Weekly: another bar size
# What the importer makes of a script without the parts above; any other name changes the test in a way live does not know.
_KNOWN = frozenset("""schema_version name description data_source engine_options initial_capital library parameters
    realtest_source strategies groups include_lists scan start_date end_date analysis_start analysis_end account_type
    allocator_mode allow_opposite_same_sym ambiguity_mode bar_label calendar engine exit_time fee_model
    fill_price_round_step liquidate_on_end qty_round_step realtest_cost_semantics rt_default_tick rt_execution_warmup
    rt_group_caps rt_library_nan_if_condition rt_library_use_available_bars rt_selection_mode rt_source_lifecycle
    selector_mode shared_cash stats_groups timeframe trading_days_per_year use_available_bars
    use_combined_equity idle_cash""".split())

_NOTES = ("entry_trade_value", "exit_trade_value")  # they change no order, and live leaves them out
_CORRECT = "Correct the script. photontest -check names the same line."
_REMOVE = "Take it out and test the script again, or keep this script for tests."
_RETEST = "Change the script, test it again, then deploy."
_TODAY = {  # what a long runs today in place of a refused item, joined to the rule it has; {} is what the script has there
    "exitstop": "Live can sell at the next open after a close below your level: ExitRule: (your rule) or C < {}.",
    "exitlimit": "Live can sell at the next open after a close above your level: ExitRule: (your rule) or C > {}.",
    "entrylimit": "Live can buy at the next open after a fall, such as EntrySetup: (your rule) and C < C[1] * 0.97.",
    "entrystop": "Live can buy at the next open after a rise, such as EntrySetup: (your rule) and C > Highest(H, 20)[1]."}
_VALUES = {  # option or strategy field: (item, what live runs, the problem, what to do)
    "account_type": ("AccountType", ("cash",), "This script may borrow.",
                     "Add AccountType: Cash to Settings, test it again, then deploy."),
    "timeframe": ("BarSize", (None, "1d"), "Live scripts run on daily bars only.", _RETEST),
    "decision_timeframe": ("BarSize", (None, "1d"), "Live strategies decide on daily, weekly or monthly bars.", _RETEST),
    "calendar": ("Calendar", (None, "NYSE", "XNYS"), "Live scripts follow the New York exchange (Calendar: NYSE).", _RETEST),
    "qty_round": ("QtyRound", range(1, 10_000), "Live sends whole shares.", "Set QtyRound: 1, test it again, then deploy."),
    "side": ("Side", (None, "long"), "Live scripts can only buy (Side: Long).", _RETEST),
    "entry_time": ("EntryTime", (None, "next_open"), "Live scripts buy at the next open only (EntryTime: NextOpen).", _RETEST),
    "exit_time": ("ExitTime", (None, "next_open"), "Live scripts sell at the next open only (ExitTime: NextOpen).", _RETEST),
    "allocation_basis": ("Allocation", (None, "start", "combined"),
                         "Live scripts size from the account or a dollar Allocation, not from a strategy's own equity.", _RETEST)}


CAN_READ = "Live can read this script. The start still tests it on today's prices and looks at the account."


class ScriptRefused(ValueError):
    """Everything that keeps a script from trading live: ``rows`` of (where, problem, what to do)."""

    def __init__(self, rows: list[tuple[str, str, str]]) -> None:
        self.rows = list(dict.fromkeys(rows))
        super().__init__("; ".join(f"{where}: {problem} {fix}" for where, problem, fix in self.rows))


class ScriptBook(list):
    """The script's strategies, with what their test ran on: ``options``, the composed ``text``, ``symbols``, the names each may
    buy (``trades``), ``account_size``, the first day of prices its test read (``history_start``), whether the test
    ``closes_at_end``, whether it has ``idle_cash``, and the lines of its settings (``places``). Without an AccountType the
    options say cash and ``unsaid`` is its refusal; ``rounded``: the strategies with QtyRound 0, now 1; ``noted``: those whose EntryTradeValue or
    ExitTradeValue is left out (the core refuses a rule that reads one)."""

    def __init__(self, strategies: Any, **parts: Any) -> None:
        super().__init__(strategies)
        vars(self).update(parts)

    def _test(self, frame: Any, **changed: Any) -> dict[str, Any]:
        from photontest import run_backtest

        run = run_backtest(list(self), frame, initial_capital=self.account_size,
                           options={**self.options, "core": "rust_only", **changed})
        return run if isinstance(run, dict) else next(item for item in run if item["strategy_name"] == "PORTFOLIO")

    def _orders(self, test: Any) -> Counter:
        from photontest.result_helpers import trades_frame

        orders = Counter()
        for row in trades_frame(test).itertuples():
            name = getattr(row, "strategy", self[0].name)  # one strategy alone is not named
            orders[str(row.entry_date)[:10], name, row.symbol, "buys"] += row.shares
            if row.exit_kind != "eod":
                orders[str(row.exit_date)[:10], name, row.symbol, "sells"] += row.shares
        return orders

    def decided(self, frame: Any, test: Any = None) -> list[str]:
        """What live decides where the script is silent, one line each. ``frame``: the bars a start reads now; ``test``: its test
        on them, closed at the end. A script whose orders are others when it may borrow is refused."""
        notes = [f"{name}: QtyRound 0 lets a test buy parts of a share. Live buys whole shares, and so does its model."
                 for name in self.rounded]
        if re.search(r"^\s*LongHistory\s*:\s*True\b", self.text, re.I | re.M):
            notes.append("LongHistory counts in tests only: live decides on real prices alone.")
        if self.noted:
            notes.append(f"{', '.join(self.noted)}: EntryTradeValue and ExitTradeValue are notes in the test's trade list. They change "
                         "no order, and live leaves them out.")
        if self.idle_cash:
            notes.append("IdleCash counts in tests only: live, the broker pays its own interest, and nothing is added for it.")
        if re.search(r"^\s*TaxRates\s*:", self.text, re.I | re.M):
            notes.append("TaxRates counts in tests only: it changes no order.")
        test = test or (self._test(frame, liquidate_on_end=True) if self.unsaid else None)
        orders = self._orders(test) if test else ()
        buys, sells = ({(day, symbol) for day, _, symbol, act in orders if act == side} for side in ("buys", "sells"))
        if both := sorted(buys & sells):
            notes.append(f"On {len({day for day, _ in both})} mornings its test sells and buys the same stock at one open (first: {' '.join(both[0])}). "
                         "On your own Alpaca account only the sale goes and the buy is lost. Let ExitRule be false for a stock you keep.")
        if test and max(test["long_exposure_frac"]) > 0.95:
            notes.append("It puts more than 95 % into stocks. When a stock opens higher than it closed, the account can owe a little "
                         "until the next sale (98 % in stocks and 5 % up: 2.9 %).")
        if not self.unsaid:
            return notes
        live, began = self._orders(test), time.perf_counter()
        written = self._orders(self._test(frame, liquidate_on_end=True, account_type="margin", allow_negative_free_cash=True))
        if other := sorted(key for key in {*live, *written} if live[key] != written[key]):
            (day, name, symbol, act), (where, _, fix) = other[0], self.unsaid
            raise ScriptRefused([(where, f"This script borrows: on {day} {name} {act} {written[other[0]]:,.0f} {symbol} in its test "
                                  f"and {live[other[0]]:,.0f} without borrowing.", fix)])
        return [*notes, "Your script never borrowed in its test, so live never borrows. Checking this ran the test a second time "
                f"({time.perf_counter() - began:.1f} s)."]


def script_symbols(
    strategies: Any, options: Mapping[str, Any], panel: Collection[str]
) -> frozenset[str]:
    """Symbols the imported program names directly (L0 note 4.2).

    The static-symbol ``Extern($SYM, ...)`` sources the engine itself resolves
    (strategies and library, after variable substitution) and the beta-policy
    benchmark. A stale one makes the whole input incomplete.
    """
    from photontest.dsl_field_contract import target_event_formulas
    from photontest.engine.expression_preparation import _rewrite_extern_sources
    from photontest.vars_substitute import apply_strategy_vars

    strategies = apply_strategy_vars(list(strategies))
    # the event formulas of `target_events` too (scanned as extra library entries; only the requests are read)
    events = {f"__event_{index}_{field}": formula for index, strategy in enumerate(strategies)
              for field, formula in target_event_formulas(strategy)}
    _, _, requests = _rewrite_extern_sources(
        strategies,
        {**dict(options.get("library") or {}), **events},
        [str(symbol) for symbol in panel],
        "",
        allow_unlisted=True,  # this is how a named symbol the panel lacks gets into the snapshot
    )
    named = {str(request.symbol) for request in requests.values()}
    beta = options.get("beta_policy")
    if isinstance(beta, Mapping) and beta.get("benchmark"):
        named.add(str(beta["benchmark"]))
    return frozenset(named)


def read_script(path: Path) -> ScriptBook:
    from photontest.data import yahoo_symbols
    from photontest.engine.orders_mode import _session_dependent
    from photontest.realtest_execution import _parse_rts_located, _photon_options, _strategy_from_dict, prepare
    from photontest.rts_check import RtsRefusal
    from photontest.rts_import import _normalize_rts_date, _read_rts_text, rts_setting_policy

    def problems(found: Any) -> list[tuple[str, str, str]]:
        return [(f"{Path(item.file).name}:{item.line}", item.message, _CORRECT) for item in found if item.severity == "error"]

    try:
        script, index = _parse_rts_located(path, mode="test", file_bindings=None, source_text=_read_rts_text(path)[0])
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
    # What is wrong with other data than Yahoo's is no matter: the row on Yahoo says what to do.
    rows = problems(item for item in said if symbols or not item.code.startswith("data."))
    longs = {strategy["name"].casefold(): strategy.get("side") in (None, "long") for strategy in config["strategies"]}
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
        elif section == "import" and entry.key and entry.key not in _IMPORT:
            refused = f"{written}: {index.value_text(entry)}"
        elif entry.key in ("includelist", "excludelist") and re.search(r"\.(txt|csv)\b", index.value_text(entry), re.I):
            rows.append((place(entry), f"{written} reads a file.", "Write the symbols in the script, test it again, then deploy."))
        if refused:
            today = _REMOVE if entry.key not in _TODAY else "Live can only buy (Side: Long)." if not longs.get(entry.name, all(
                longs.values())) else _TODAY[entry.key].format(" ".join(index.value_text(entry).split())) + " Test it again."
            rows.append((place(entry), f"Live scripts cannot use {refused}{')' * refused.count('(')} yet.", today))
        if symbols and section in _FORMULA_SECTIONS and (outside := sorted(set(named(entry)) - set(symbols))):
            rows.append((place(entry), f"{', '.join(outside)} is not in the IncludeList.", _RETEST))

    options = _photon_options(config, {}, None)
    traded = [strategy for strategy in config["strategies"] if not strategy.get("is_tracker")]  # a Benchmark never trades
    unsaid = "account_type" not in options and "accounttype" not in places  # CashNextDay is written, and no option
    rounded = [strategy for strategy in traded if strategy.get("qty_round") == 0]
    if unsaid:  # as AccountType: Cash; ``decided`` refuses the script when borrowing changed its test
        options["account_type"] = "cash"
        options.pop("allow_negative_free_cash", None)
    noted = [strategy["name"] for strategy in traded
             if [strategy.pop(field) for field in _NOTES if field in strategy]]
    if rounded:
        options["qty_round_step"] = options.get("qty_round_step") or 1.0
        for strategy in rounded:
            strategy["qty_round"] = 1.0
    for owner, values in [("_portfolio.settings", options), *((strategy["name"], strategy) for strategy in traded)]:
        rows += [(place(index._entry_for_path(f"{owner}.{written}")), ("" if owner[0] == "_" else f"{owner}: ") + problem, fix)
                 for field, (written, runs, problem, fix) in _VALUES.items()
                 if (field in values or field == "account_type" and values is options) and values.get(field) not in runs]
    rows += [(place(index._entry_for_path(f"{strategy['name']}.QtyFinal")), f"{strategy['name']}: with QtyFinal, a test sizes "
              "from the open and live from the last close.", "Use QtyType: Shares or take QtyFinal out. " + _RETEST)
             for strategy in traded if strategy.get("qty_final") and strategy.get("qty_type") != "shares"]
    if not symbols:
        rows.append((places.get("import") or places.get("datafile") or path.name,
                     "Live scripts read Yahoo's daily prices for a fixed list of symbols.",
                     "Use DataSource: Yahoo with an IncludeList, test it again, then deploy."))
    # As order sheets: not BTC-USD, ^GSPC or 7203.T; five letters that end in X are a mutual fund.
    rows += [(places["includelist"], f"{name} is not a plain US stock or ETF symbol in capital letters (class shares such as "
              "BRK-B come later).", _RETEST) for name in symbols if not re.fullmatch(r"(?![A-Z]{4}X$)[A-Z]{1,5}", name)]

    places |= {strategy["name"]: place(index._entry_for_path(strategy["name"])) for strategy in traded}
    scopes = {strategy["name"]: index._entry_for_path(f"{strategy['name']}.Symbols") for strategy in traded}
    trades = {name: named(own) if own and own.key == "symbols" else symbols for name, own in scopes.items()}
    built = [_strategy_from_dict(strategy, parameters=config.get("parameters") or {}) for strategy in traded]
    try:
        script_symbols(built, options, symbols) if symbols and not rows else None
    except ValueError as exc:  # an Extern the backtest prepares and live does not; it names the strategy (or Data) and item
        owner, field, reason = re.match(r"strategy='(.*?)' field='(.*?)' .*?': (.*)", str(exc), re.S).groups()
        entry = index._entry_for_path(f"{'_portfolio.library' if owner == '<library>' else owner}.{field}")
        rows.append((place(entry), f"Live scripts cannot use this Extern yet: {reason}.", _REMOVE))
    if not options.get("calendar"):  # a start cannot tell whether a holiday ends the period
        rows += [(places[strategy.name], f"{strategy.name}: {asks}, and only a calendar says when a period ends. "
                  + _VALUES["calendar"][2], "Add Calendar: NYSE to Settings, test it again, then deploy.")
                 for strategy in built if (asks := _session_dependent(strategy, "1d", options.get("library")))]
    unknown = sorted({*config, *options} - _KNOWN)
    if unknown and not rows:
        rows.append((path.name, f"Live scripts cannot use a part of this script yet ({', '.join(unknown)}).", _REMOVE))
    if rows and unsaid:  # alone it may pass: ``decided`` tests whether the script borrowed
        rows.append((place(index._entry_for_path("_portfolio.settings.AccountType")), "The script has no AccountType, and live never "
                     "borrows.", _VALUES["account_type"][3]))
    if rows:
        raise ScriptRefused(rows)
    for name in ("analysis_start", "analysis_end", "start_date", "end_date"):  # the test's window
        options.pop(name, None)
    imports = config["realtest_source"]["import_settings"]  # without a StartDate a test reads everything there is
    history_start = _normalize_rts_date(imports["start_date"] or "", date_input=imports["date_input"] or "MDY") or "1900-01-01"
    idle_cash = options.pop("idle_cash", None) is not None  # the broker pays its own interest
    closes_at_end = bool(options.pop("liquidate_on_end", False))  # EndOfTestExits closes a test, not an account
    return ScriptBook(built,
                      options={**options, "liquidate_on_end": False}, closes_at_end=closes_at_end, idle_cash=idle_cash,
                      text=script.effective_source, symbols=symbols, trades=trades, places=places, history_start=history_start,
                      unsaid=(place(index._entry_for_path("_portfolio.settings.AccountType")), *_VALUES["account_type"][2:])
                      if unsaid else (), rounded=tuple(strategy["name"] for strategy in rounded), noted=tuple(noted),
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
    (``rts_variants.outgoing``). Where a start tests the script for borrowing, so does this, on Yahoo's prices."""
    from photontest.data import load_saved_yahoo

    rows, said = [], None
    with tempfile.TemporaryDirectory() as folder:
        try:
            check_text(script, text)
            path = Path(folder, script)
            path.write_bytes(text.encode())
            book = read_script(path)
            frame = load_saved_yahoo(list(book.symbols)).loc[book.history_start:] if book.unsaid else None
            said = {"trades": book.trades, "notes": book.decided(frame)}
        except ScriptRefused as exc:
            rows = exc.rows
        except (ImportError, ValueError) as exc:  # no prices
            rows = [(script, str(exc), "Try again later, or add AccountType: Cash to Settings: then no prices are needed here.")]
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
