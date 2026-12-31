"""Import RealTest .rts files into PhotonTest portfolio dictionaries.

Module invariants:
- Converter never executes arbitrary code; numeric expression parsing is AST-based.
- Unsupported/ambiguous constructs are surfaced as ConfigNotes (not silent drops).
- Output is a raw dict compatible with PortfolioConfig.from_dict().

Gotchas:
- Quantity semantics differ: RealTest Percent values are percentage points
    (e.g., ``QtyType: Percent`` + ``Quantity: 0.5`` means 0.5%), so the importer
    always divides declared Percent quantities by 100 without magnitude guessing.
- `Extern(@group, ...)` and non-canonical SetupSkip allocator patterns are detected
    and reported here. Exact canonical opposite-side gates and directional exposure-cap
    clauses may already be lowered safely by the Photon compiler, so import notes must
    stay aligned with the current compiler contract.
"""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
from dataclasses import asdict, dataclass, replace, field, fields
from functools import lru_cache
from typing import get_args
from datetime import date, datetime
from difflib import get_close_matches
from pathlib import Path
import ast
import hashlib
import json
import csv
import math
import operator
import re
import warnings
from typing import Any, Callable, Iterable, Mapping, Sequence

from photontest.config_schema import PORTFOLIO_SCHEMA_VERSION, ConfigNote, parse_numeric
from photontest.realtest_math import round_to_step
from photontest.normalize import normalize_expression
from photontest.realtest_normalize import _preserve_quoted_literals, normalize_realtest_syntax
from photontest.order_timing import (
    normalize_entry_time,
    normalize_exit_order_time,
    normalize_exit_rule_time,
    normalize_order_tif,
)
from photontest.realtest_strategy_elements import strategy_element_disposition
from photontest.realtest_source_models import (
    parse_named_session,
    RealTestDataValueFileSpec,
    RealTestEventListSpec,
    RealTestExecutionSettings,
    RealTestImportSettings,
    RealTestOptimizationSpec,
    RealTestOrderGenerationSettings,
    RealTestOutputFormulaSpec,
    RealTestPyramidingSpec,
    RealTestSourceModel,
    RealTestTradeListSettings,
    RealTestWorkflowSpec,
    SupportClass,
)

ConversionNote = ConfigNote
# isinstance against the Expr Union goes through typing and is slow in hot walks.
from photontest.expr_ast import Expr as _Expr
_EXPR_TYPES = get_args(_Expr)


@dataclass(frozen=True)
class RTSStatsGroup:
    name: str
    members: list[str]
    max_same_symbol: int | None = None
    max_same_category: int | None = None
    max_entries: str | None = None
    caps: dict[str, float] = field(default_factory=dict)
    max_same_symbol_raw: str | None = None
    max_same_category_raw: str | None = None
    cap_expressions: dict[str, str] = field(default_factory=dict)
    #: ``Budget:`` as authored (B1, a PhotonTest extension): a percent of the book that scales each member's
    #: sizing rule; applied by ``_apply_group_budgets``.
    budget_raw: str | None = None
    #: Authored keys this importer does not honour, preserved verbatim so the converter
    #: can report them. The parser deliberately does not decide policy; it only records
    #: what the script said.
    unsupported: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RTSStrategy:
    name: str
    fields: dict[str, str]
    is_benchmark: bool = False
    #: The copy of an ``Ensemble`` block this strategy is (B26), else None.
    ensemble: Any = None
    #: The factor of its StatsGroup ``Budget``, for the Nodes it reads (``rts_nodes.node_specs``); None without one.
    budget: float | None = None


@dataclass(frozen=True)
class RTSNamedTemplate:
    name: str
    fields: dict[str, str]


@dataclass(frozen=True)
class RTSOffset:
    """One ``mNN`` line of an ``Offsets:`` section: ``offset`` is ``-NN`` minutes."""

    offset: int
    params: dict[str, int | float] = field(default_factory=dict)
    weight: float | None = None

    @property
    def name(self) -> str:
        return offset_name(self.offset)


@dataclass(frozen=True)
class RTSOffsets:
    """A PhotonTest ``Offsets:`` section: the book run once per offset and combined."""

    members: tuple[RTSOffset, ...]
    rebalance: str = "continuous"
    #: The Compare run's offset (the script as written), or None for no Compare run.
    compare: int | None = 0


def offset_name(offset: int) -> str:
    """``-20`` -> ``m20``."""
    return f"m{-int(offset):02d}"


@dataclass(frozen=True)
class RTSScript:
    data: dict[str, str]
    data_items: list[tuple[str, str]]
    library: dict[str, str]
    parameters: dict[str, str]
    template: dict[str, str]
    strategies: list[RTSStrategy]
    stats_groups: list[RTSStatsGroup]
    source_model: RealTestSourceModel
    source_notes: list[ConfigNote]
    templates: list[RTSNamedTemplate] = field(default_factory=list)
    effective_source: str = ""
    source_origins: list[tuple[str, int]] = field(default_factory=list)
    source_sha256: str = ""
    run_mode: str = "test"
    script_name: str = ""
    authored_import_paths: dict[str, Any] = field(default_factory=dict)
    #: Expanded ``Ensemble`` blocks (B26, ``RTSEnsemble``), for -check and reports; empty without Ensemble.
    ensembles: tuple = ()
    #: The ``Offsets:`` section (PhotonTest, ``rts_offsets``), else None.
    offsets: RTSOffsets | None = None
    #: ``Name: Column(...)`` Data items (``photontest.columns``) as authored, by name. They stay in ``data_items``
    #: (for clock scope and expand) and are left out of ``data``. Empty without Column.
    columns: dict[str, str] = field(default_factory=dict)
    #: ``Name: Learn(...)`` Data items (``photontest.learn``) as authored, by name; kept like ``columns``.
    learns: dict[str, str] = field(default_factory=dict)
    #: ``Node:`` sections (PhotonTest, ``photontest.rts_nodes``): Node name -> its fields, in script order.
    nodes: dict[str, dict[str, str]] = field(default_factory=dict)
    #: The Node columns the strategies' TargetNextOpen / TargetThisClose read: alias -> (Node, "open" or "close").
    node_reads: dict[str, tuple[str, str]] = field(default_factory=dict)
    #: The file each Node section is written in (a Script part's path is relative to it).
    node_files: dict[str, str] = field(default_factory=dict)


_RX_TOP_SECTION = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*(.*?)\s*$")
_RX_KEYVAL = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*:\s*(.*?)\s*$")
_RX_WORD = re.compile(r"(?<![\w.$?@])[A-Za-z_][A-Za-z0-9_.]*(?![\w.])")
_BARE_VOLRANK = re.compile(r"\bVolRank\b(?!\s*\()", re.I)

_KNOWN_TOP_SECTIONS = {
    "benchmark",
    "charts",
    "combined",
    "data",
    "datavaluefile",
    "default",
    "eventlist",
    "eventlists",
    "graphs",
    "import",
    "library",
    "node",
    "notes",
    "optimize",
    "offsets",
    "optimizesettings",
    "orders",
    "ordersettings",
    "parameters",
    "pyramiding",
    "results",
    "scan",
    "scansettings",
    "sessions",
    "settings",
    "statsgroup",
    "stratdata",
    "strategy",
    "template",
    "testdata",
    "testsettings",
    "testscan",
    "tradelist",
    "trades",
    "walkforward",
}

#: Sections whose header line has a name or a path after the colon.
_NAMED_SECTIONS = frozenset({"strategy", "template", "statsgroup", "datavaluefile",
                             "eventlist", "eventlists", "benchmark", "tradelist", "sessions"})

# Normalization can retain a bare selector or emit a quoted static symbol.
# The unquoted `@group` form keeps its separate diagnostic below.
_EXTERN_SYM = re.compile(r'''Extern\s*\(\s*(?:\$?\w+|"[^"\r\n]+"|'[^'\r\n]+')\s*,''', re.I)
_EXTERN_GRP = re.compile(r"Extern\s*\(\s*@(\w+)", re.I)
_COMBINED_PS = re.compile(r"combined\s*\(\s*(?:\(\s*)*positionsum", re.I)
_ORDER_SUM = re.compile(r"ordersum\s*\(", re.I)
_NETEXP_LONG_CAP = re.compile(r"\bnetexp\b\s*>\s*maxlongnetexposure\b", re.I)
_NETEXP_SHORT_CAP = re.compile(r"\bnetexp\b\s*<\s*-\s*maxshortnetexposure\b", re.I)
_DISABLED = re.compile(r"^\s*(0|False)\s*(and|&)\s*", re.I)
_BARDATE = re.compile(r"\bBarDate\b", re.I)
_PERIOD_SELECTED = re.compile(r"\bPeriodSelected\b", re.I)
_RANK_EXTRA = re.compile(r"#rank\s+Extra\b", re.I)
_ORDER_TIF_ATTRIBUTE = re.compile(r"\{\s*TIF\s*:\s*([^{}]+?)\s*\}", re.I)
_MEANINGFUL_BRACE = re.compile(
    r'''\s*(?:TIF\s*:[^{}]+|(?=[^{}]*["#^$%|~?*!/])(?:"[^"\r\n]*"|//|[#^$%|~?*!\d.+\-\s])+)\s*''',
    re.I,
)
# Inside a Node section a brace that opens a mapping with quoted keys is a block value (``{"SPY": 0.5}``; for a
# nested mapping, up to its first closing brace), not a RealTest comment.
_NODE_MAPPING_BRACE = re.compile(r'''\s*"[^"\r\n]*"\s*:[^}]*''')


# Native built-in variable/function names, including currently unsupported forms.
_RTS_RESERVED_ITEM_NAMES = frozenset("""
?cii ?currency ?domicile ?econsect ?enddate ?equitytype ?exchange ?indgroup ?industry ?listingtype ?localtime ?name
?reportingcurrency ?runmode ?scriptname ?sector ?startdate ?strategy ?strattype ?symbol ?type abs adx aema
aesd arccos arcsin arctan assert atr avg bardate barnum barsheld barstart bbbot
bbbotf bbpct bbpctf bbtop bbtopf bbtrend bbtrendf bbwidth bbwidthf bound c cci
cdf close contracts correl correlavg correlmax correlmaxsym correlmed correlmin corrminsym cosine counttrue
cross crsi datatype date datebars dateday datemonth dateyear day dayofweek dayofyear days
debugeval dema dividend dlldatacalc ema endofmonth endofquarter endofweek endofyear entrydate entryrank esd
event exitnum exitrank exp extern f.xxx f.xxx.date false fillfraction fillprice fillpriceavg fillpricemax
fillpricemin fillqty fillvalue filternum find formatdate funbar funstat fxratio getfield h havg
hhv high highest hma hvol icdf if inf infodelist infoexpiry infofloat infogics
infoid infomargin infoshares infotrbc inlist inset inxxx isexit isnan isorder issetup istracker
item kama kbtop kurtosis l left length linreg listnum llv log logit
low lowest ma macd macdh macds match max maxn mdi median mid
min minn missingbars month nan nextopen nonan nthofmonth o obv open orderprice
orderrank ordersum pctchg pdi peak peakbars percentrank percentrankn pointvalue positionsum prevexitlimit prevexitstop
product r random range rank rankn reason replace rescale right roc round
rrsi rsi rsif s.alloc s.bpx s.cashinout s.comms s.compounded s.date s.ddbars s.dddlr s.ddpct
s.dividends s.entries s.entryorders s.equity s.exits s.exposure s.first s.freecash s.futuresmargin s.interest s.invested s.longexp
s.longinv s.lossamt s.lossbars s.losses s.losspct s.losspctalloc s.m2m s.maxalloc s.maxddbars s.maxdddlr s.maxddpct s.maxequity
s.mfe s.minalloc s.minequity s.netdlr s.netfx s.netpct s.number s.positions s.riskfreerate s.rollcosts s.setups s.shortexp
s.shortinv s.slips s.startequity s.stops s.targets s.tradebars s.tradedlr s.tradepct s.tradepctalloc s.tweq s.usage s.winamt
s.winbars s.winpct s.winpctalloc s.wins sar sarf select sequence setuprank setupsum shares sign
sigspike sincehigh sincelow sincetrue sine skewness slope spearman split sqr stddev stderr
stoc stratnum stratref sum sumsince sumsq supertrend switch symref t.bars t.commin t.commout
t.datein t.dateout t.div t.fraction t.fxin t.fxout t.highest t.lowest t.netfx t.netpct t.points t.pricein
t.priceout t.profit t.ptval t.qtyin t.qtyout t.reason t.rollcosts t.side t.slipin t.slipout t.splitin t.splitout
t.strat t.timein t.timeout t.valuein t.valueout tangent tanh targetprice this ticksize tlvaluein tlvalueout
todate tolower tonum top toupper tr tradestatavg tradestatmax tradestatmin tradestatstddev tradestatsum trough
troughbars true trueinrow truerange untiltrue v volume vwma wavg week whentrue wma
xavg year
""".split())

def _quoted_condition_truth(expression: str) -> str | None:
    expression = expression.strip()
    if re.fullmatch(r""""[^"\\]*(?:\\.[^"\\]*)*"|'[^'\\]*(?:\\.[^'\\]*)*'""", expression):
        return "1" if expression[1:-1] else "0"
    return None


def _strip_comments(text: str, *, notes_sections: bool = False, open_at=None) -> str:
    """Blank native comments, retaining strings, attributes and line positions."""
    out: list[str] = []
    quote: str | None = None
    comment: str | None = None
    notes = False
    parameters_section = False
    node_section = False
    i = 0
    while i < len(text):
        if (i == 0 or text[i - 1] == "\n") and comment is None and quote is None:
            end = text.find("\n", i)
            line = text[i:len(text) if end < 0 else end]
            if _is_section_header(line):
                node_section = _RX_TOP_SECTION.match(line).group(1).casefold() == "node"
        if notes_sections and (i == 0 or text[i - 1] == "\n") and comment is None and quote is None:
            end = text.find("\n", i)
            end = len(text) if end < 0 else end
            line = text[i:end]
            header = _RX_TOP_SECTION.match(line)
            if (notes and header and _leading_whitespace_width(line) == 0 and header.group(1).casefold()
                    in {"include", "testinclude", "scaninclude", "ordersinclude", "namespace"}):
                # A column-zero Include or Namespace ends Notes (RealTest's own simple_day_trade_basket_* examples).
                notes = False
            elif header and _is_section_header(line):
                notes = header.group(1).casefold() == "notes"
                parameters_section = header.group(1).casefold() == "parameters"
                if notes:
                    out.extend(line[:header.start(2)])
                    out.extend("\r" if char == "\r" else " " for char in line[header.start(2):])
                    i = end
                    continue
            elif notes and line:
                out.extend("\r" if char == "\r" else " " for char in line)
                i = end
                continue
        char = text[i]
        pair = text[i:i + 2]
        if comment is not None:
            if comment == "block" and pair == "*/":
                out.extend("  ")
                comment = None
                i += 2
                continue
            out.append(char if char in "\r\n" else " ")
            if comment == "line" and char in "\r\n":
                comment = None
            elif comment == "brace" and char == "}":
                comment = None
        elif quote is not None:
            out.append(char)
            if char == "\\" and i + 1 < len(text):
                i += 1
                out.append(text[i])
            elif char == quote or char in "\r\n":
                quote = None
        elif char in {'"', "'"}:
            quote = char
            out.append(char)
        elif pair in {"/*", "//"}:
            comment = "block" if pair == "/*" else "line"
            opened = i
            out.extend("  ")
            i += 2
            continue
        elif char == "{":
            end = text.find("}", i + 1)
            if end >= 0 and (_MEANINGFUL_BRACE.fullmatch(text[i + 1:end]) or
                             node_section and _NODE_MAPPING_BRACE.fullmatch(text[i + 1:end]) or
                             parameters_section and text[i + 1:end].strip().casefold() == 'x'):
                out.extend(text[i:end + 1])
                i = end + 1
                continue
            comment = "brace"
            opened = i
            out.append(" ")
        else:
            out.append(char)
        i += 1
    if open_at is not None:
        open_at.extend([opened] if comment in {"block", "brace"} else [])
    return "".join(out)


def _open_comment_line(text):
    found: list[int] = []
    _strip_comments(text, notes_sections=True, open_at=found)
    return text.count("\n", 0, found[0]) + 1 if found else None


def _norm_ws(s: str) -> str:
    """Tabs are spaces and runs collapse, outside string literals (``rts_check._value_chars`` follows this rule)."""
    return _preserve_quoted_literals(str(s), lambda text: " ".join(text.replace("\t", " ").strip().split()))


def _extract_order_tif_attribute(
    raw: str,
    *,
    field_name: str,
) -> tuple[str, str | None, str | None]:
    """Remove a RealTest ``{TIF: ...}`` attribute before expression parsing."""
    matches = list(_ORDER_TIF_ATTRIBUTE.finditer(str(raw)))
    if not matches:
        return str(raw), None, None
    values: list[str] = []
    for match in matches:
        try:
            value = normalize_order_tif(match.group(1), field_name=f"{field_name}.TIF")
        except (TypeError, ValueError) as exc:
            return _ORDER_TIF_ATTRIBUTE.sub("", str(raw)).strip(), None, str(exc)
        if value is not None:
            values.append(value)
    distinct = set(values)
    if len(distinct) > 1:
        return (
            _ORDER_TIF_ATTRIBUTE.sub("", str(raw)).strip(),
            None,
            f"{field_name} contains conflicting TIF attributes: {sorted(distinct)}",
        )
    return (
        _ORDER_TIF_ATTRIBUTE.sub("", str(raw)).strip(),
        next(iter(distinct), None),
        None,
    )


def _leading_whitespace_width(line: str) -> int:
    """Return a parser-relative indent that treats tabs as indentation.

    RealTest does not assign semantic meaning to a particular tab width. Counting leading
    whitespace characters is therefore safer than expanding tabs into display columns: it
    preserves tab-only blocks and mixed prefixes without rewriting the source.
    """
    return len(line) - len(line.lstrip())


def _ci_get(d: dict[str, str], *keys: str) -> str | None:
    lowered = {str(k).lower(): v for k, v in d.items()}
    for key in keys:
        value = lowered.get(key.lower())
        if value is not None and str(value).strip() != "":
            return value
    return None


def _update_settings(fields: dict[str, str], items: list[tuple[str, str]]) -> None:
    """Restated setting names are case-insensitive; the last statement wins."""
    for key, value in items:
        for previous in list(fields):
            if previous.casefold() == key.casefold():
                del fields[previous]
        fields[key] = value


def _parse_bool_or_none(raw: str | None) -> bool | None:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in {"true", "yes", "1", "y"}:
        return True
    if text in {"false", "no", "0", "n"}:
        return False
    return None


def _parse_literal_bool_or_none(raw: str | None) -> bool | None:
    """Parse a RealTest boolean element without accepting numeric/truthy aliases."""
    if raw is None:
        return None
    text = str(raw).strip().casefold()
    if text == "true":
        return True
    if text == "false":
        return False
    return None


def _split_csv_values(raw: str | None, *, preserve_empty: bool = False) -> list[str]:
    if raw is None:
        return []
    return [part.strip() for part in str(raw).split(",") if preserve_empty or part.strip()]


def _validate_csv_import_metadata(
    import_block: dict[str, str],
    notes: list[ConfigNote],
) -> None:
    """Validate the local CSV import recipe without executing a provider.

    Fixture-bound runs load the manifest data file themselves.  BarSize and
    BarTimes still shape timestamp interpretation, while the other declarations
    are retained and checked rather than accepted as silently ignored provider
    instructions.
    """
    data_source = _ci_get(import_block, "DataSource")
    normalized_source = str(data_source or "CSV").strip()
    yahoo = normalized_source.casefold() == "yahoo"
    if not yahoo and normalized_source.casefold() != "csv":
        notes.append(_source_note(
            "error",
            "_portfolio.import.DataSource",
            f"DataSource: {normalized_source} is not available. Use DataSource: Yahoo with an IncludeList (free daily "
            "prices), or DataSource: CSV with your own file",
            normalized_source,
        ))
    adjustment = _ci_get(import_block, "Adjustment")
    if adjustment is not None and not (yahoo and adjustment.strip().casefold() == "totalreturn"):
        notes.append(_source_note(
            "error", "_portfolio.import.Adjustment",
            "Yahoo prices here always include dividends (Adjustment: TotalReturn); change or remove this line" if yahoo
            else "Adjustment needs DataSource: Yahoo; a CSV file is read with the prices it holds", adjustment))

    csv_fields = _ci_get(import_block, "CSVFields")
    csv_file = _ci_get(import_block, "CSVFile")
    if csv_file is not None and csv_file.strip().startswith(('"', "'")):
        notes.append(_source_note("error", "_portfolio.import.CSVFile",
            "CSVFile quotes are part of the name and do not identify the unquoted local file", csv_file))
    if csv_fields is not None and csv_fields.strip().casefold() != "auto":
        fields = _split_csv_values(csv_fields, preserve_empty=True)
        folded = [field.casefold() for field in fields if field]
        if not fields or len(folded) != len(set(folded)):
            notes.append(_source_note(
                "error",
                "_portfolio.import.CSVFields",
                "CSVFields must contain a non-empty, duplicate-free comma-separated column list",
                str(csv_fields),
            ))
        else:
            required = _CSV_IMPORT_REQUIRED_FIELDS - ({"symbol"} if _ci_get(import_block, "DataPath") else set())
            missing = sorted(required - set(folded))
            if missing:
                notes.append(_source_note(
                    "error",
                    "_portfolio.import.CSVFields",
                    "CSVFields is missing required OHLCV columns: " + ", ".join(missing),
                    str(csv_fields),
                ))

    bar_times = _ci_get(import_block, "BarTimes")
    if bar_times is not None:
        normalized_bar_times = str(bar_times).strip().casefold()
        if normalized_bar_times not in {"start", "end"}:
            notes.append(_source_note(
                "error",
                "_portfolio.import.BarTimes",
                "BarTimes must be Start or End for the fixture-bound CSV loader",
                str(bar_times),
            ))

    bar_size = _ci_get(import_block, "BarSize")
    if bar_size is not None:
        try:
            _normalize_data_bar_size(bar_size)
        except (TypeError, ValueError) as exc:
            notes.append(_source_note(
                "error",
                "_portfolio.import.BarSize",
                f"Unsupported RealTest source BarSize: {exc}",
                str(bar_size),
            ))

    date_format = _ci_get(import_block, "CSVDateFmt")
    if date_format is not None and date_format.strip().casefold() not in {"mdy", "dmy"}:
        notes.append(_source_note(
            "error", "_portfolio.import.CSVDateFmt",
            "CSVDateFmt is settled only for MDY and DMY local CSV inputs",
            date_format,
        ))
    for name, allowed in (("CSVDelim", {"comma", "semicolon", "tab"}),
                          ("CSVNumFmt", {"point", "comma"})):
        value = _ci_get(import_block, name)
        if value is not None and value.strip().casefold() not in allowed:
            notes.append(_source_note("error", f"_portfolio.import.{name}",
                f"{name} must be one of " + ", ".join(sorted(allowed)), value))
    long_history = _ci_get(import_block, "LongHistory")
    if long_history is not None and (not yahoo or _parse_literal_bool_or_none(long_history) is None):
        notes.append(_source_note("error", "_portfolio.import.LongHistory", "LongHistory must be True or False" if yahoo else
                                  "LongHistory needs DataSource: Yahoo", long_history))
    for name in ("NoWeekends", "RemoveLatest"):
        value = _ci_get(import_block, name)
        if (value is not None and _parse_literal_bool_or_none(value) is None
                and not (yahoo and name == "RemoveLatest" and value.strip().casefold() == "partial")):
            notes.append(_source_note("error", f"_portfolio.import.{name}",
                f"{name} must be True or False", value))


def _parse_tagged_static_include_list(
    raw: str,
) -> tuple[str | None, list[str] | None, str | None]:
    """Extract one native ``IncludeList: symbols {\"tag\"}`` membership row.

    Untagged rows select imported data and do not define named-session
    membership. Tagged provider/watch-list references are rejected because this
    transport can carry only explicit symbols.
    """
    match = _INCLUDE_LIST_TAG.search(str(raw).strip())
    if match is None:
        return None, None, None
    tag = match.group(1).strip()
    source = str(raw).strip()[: match.start()].strip()
    if not tag:
        return None, None, "IncludeList tag must be non-empty"
    if not source:
        return tag, None, "tagged IncludeList must name one or more symbols"
    if source.strip('"').casefold().endswith((".txt", ".csv")):
        return tag, None, None  # Resolved after explicit file bindings.
    if source.startswith(("&", ".")) or "/" in source or "\\" in source:
        return tag, None, "tagged IncludeList provider/file references require an explicit symbol mapping"
    symbols = _split_csv_values(source)
    if not symbols or any(not _STATIC_INCLUDE_SYMBOL.fullmatch(symbol) for symbol in symbols):
        return tag, None, "tagged IncludeList must contain comma-separated static symbols"
    return tag, symbols, None


def _parse_assignment_list(raw: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in _split_csv_values(raw):
        if "=" in part:
            key, value = part.split("=", 1)
        elif ":" in part:
            key, value = part.split(":", 1)
        else:
            continue
        key = key.strip()
        value = value.strip()
        if key and value:
            out[key] = value
    return out


def _parse_int_or_none(raw: str | None) -> int | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def _classify_tradelist_input_kind(tl_fields: dict[str, str]) -> str:
    keys = {str(key).strip().lower() for key in tl_fields}
    if {"datein", "dateout"} <= keys or {"entrydate", "exitdate"} <= keys:
        return "round_trip"
    if {"date", "action"} <= keys or {"filldate", "action"} <= keys:
        return "transaction"
    return "unknown"


def _build_tradelist_settings(block: dict[str, str]) -> RealTestTradeListSettings:
    explicit_tl_fields = _parse_assignment_list(_ci_get(block, "TLFields"))
    if explicit_tl_fields:
        tl_fields = explicit_tl_fields
    else:
        tl_fields = {
            str(key): str(value)
            for key, value in block.items()
            if not str(key).strip().lower().startswith("tl")
        }
    return RealTestTradeListSettings(
        raw_fields=dict(block),
        tl_fields=tl_fields,
        tl_adjusted=_parse_bool_or_none(_ci_get(block, "TLAdjusted")),
        tl_time_shift=_parse_int_or_none(_ci_get(block, "TLTimeShift")),
        tl_strat_name=_ci_get(block, "TLStratName"),
        tl_end_date=_ci_get(block, "TLEndDate"),
        input_kind=_classify_tradelist_input_kind(tl_fields),
    )


#: RealTest StatsGroup spellings accepted by the normalized R-c contract. Unknown keys
#: remain loud errors below; a risk control must never be silently dropped.
_SUPPORTED_STATSGROUP_SETTINGS = {
    "using",
    "budget",
    "maxsamesym",
    "maxsamecat",
    "maxpositions",
    "maxnewpos",
    "maxnewpositions",
    "maxinvested",
    "maxlonginv",
    "maxlonginvested",
    "maxshortinv",
    "maxshortinvested",
    "maxlongexp",
    "maxlongexposure",
    "maxshortexp",
    "maxshortexposure",
    "minnetexp",
    "minnetexposure",
    "maxnetexp",
    "maxnetexposure",
    "maxexposure",
    "maxgrossexp",
    "maxgrossexposure",
    # PhotonTest extension (Rust core): the group exposure cap checked at each entry fill
    "maxfillexp",
    "maxfillexposure",
    "fillshrink",
}
_STATSGROUP_CAP_ALIASES = {
    "maxpositions": "max_positions",
    "maxnewpos": "max_new_positions",
    "maxnewpositions": "max_new_positions",
    "maxinvested": "max_invested",
    "maxlonginv": "max_long_invested",
    "maxlonginvested": "max_long_invested",
    "maxshortinv": "max_short_invested",
    "maxshortinvested": "max_short_invested",
    "maxlongexp": "max_long_exposure",
    "maxlongexposure": "max_long_exposure",
    "maxshortexp": "max_short_exposure",
    "maxshortexposure": "max_short_exposure",
    "minnetexp": "min_net_exposure",
    "minnetexposure": "min_net_exposure",
    "maxnetexp": "max_net_exposure",
    "maxnetexposure": "max_net_exposure",
    "maxexposure": "max_gross_exposure",
    "maxgrossexp": "max_gross_exposure",
    "maxgrossexposure": "max_gross_exposure",
    "maxfillexp": "max_fill_exposure",
    "maxfillexposure": "max_fill_exposure",
    "fillshrink": "fill_shrink",
}
_STATSGROUP_CAP_LABELS = {
    "max_positions": "MaxPositions",
    "max_new_positions": "MaxNewPos",
    "max_invested": "MaxInvested",
    "max_long_invested": "MaxLongInv",
    "max_short_invested": "MaxShortInv",
    "max_long_exposure": "MaxLongExp",
    "max_short_exposure": "MaxShortExp",
    "min_net_exposure": "MinNetExp",
    "max_net_exposure": "MaxNetExp",
    "max_gross_exposure": "MaxExposure",
    "max_fill_exposure": "MaxFillExp",
    "fill_shrink": "FillShrink",
}
# StatsGroup percents the engine takes as fractions: the exposure caps and FillShrink's kept part.
_PERCENT_GROUP_KEYS = frozenset({"fill_shrink"})

_BOUNDED_CAP_ELEMENTS = (
    ("MaxNetInv", "max_net_invested"), ("MinNetInv", "min_net_invested"),
    ("MaxNewExp", "max_new_exposure"), ("MaxNewInv", "max_new_invested"),
    ("MinFreeCash", "min_free_cash"), ("MaxSymExp", "max_symbol_exposure"),
    ("MaxCatExp", "max_category_exposure"), ("MaxCatInv", "max_category_invested"),
)
_SIGNED_CAPS = {"min_net_exposure", "max_net_exposure", "min_net_invested", "max_net_invested", "min_free_cash"}
for _label, _normalized in _BOUNDED_CAP_ELEMENTS:
    _SUPPORTED_STATSGROUP_SETTINGS.add(_label.casefold())
    _STATSGROUP_CAP_ALIASES[_label.casefold()] = _normalized
    _STATSGROUP_CAP_LABELS[_normalized] = _label



REALTEST_UNLIMITED_POSITIONS = 2_147_483_647

_SUPPORTED_IMPORT_SETTINGS = {
    "adjustment",
    "datafile",
    "datasource",
    "csvfields",
    "csvfile",
    "csvdatefmt",
    "bartimes",
    "saveas",
    "alwaysimport",
    "barsize",
    "classification",
    "syminfo",
    "syminfofile",
    "eventlistfile",
    "startdate",
    "enddate",
    "dateinput",
    "datedisplay",
    "datesym",
    "numbars",
    "useavailablebars",
    "includelist",
    "excludelist",
    "datapath",
    "csvdelim",
    "csvnumfmt",
    "noweekends",
    "removelatest",
    "importmode",
    "longhistory",
}

_CSV_IMPORT_REQUIRED_FIELDS = {"date", "symbol", "close"}

_INCLUDE_LIST_TAG = re.compile(r'\{\s*"([^"\n]+)"\s*\}\s*$')
_STATIC_INCLUDE_SYMBOL = re.compile(r"^[A-Za-z0-9_.^/-]+$")


def _source_note(level: str, path: str, message: str, original: str) -> ConfigNote:
    return ConfigNote(level=level, path=path, message=message, original=original, source="rts_import")


def _is_section_header(line: str, *, section: str | None = None) -> bool:
    m = _RX_TOP_SECTION.match(line)
    if not m or m.group(1).casefold() not in _KNOWN_TOP_SECTIONS:
        return False
    key = m.group(1).casefold()
    if key == "offsets" and re.sub(r"\s*//.*$", "", m.group(2)).strip():
        return False  # the Offsets header has no value; "Offsets: 2" is an item, such as a Parameters name
    if key == "node":  # PhotonTest: only a column-zero "Node: <name>" is a header (with Node fields after it, the
        # source composition's _node_fields_follow); any other Node line is an item
        from photontest.rts_nodes import _NAME

        name = re.sub(r"\s*//.*$", "", re.sub(r"\{[^}]*\}", " ", m.group(2))).strip()  # a {comment} is no part of it
        return _leading_whitespace_width(line) == 0 and bool(_NAME.fullmatch(name))
    if _leading_whitespace_width(line) == 0:
        return True
    if section == "benchmark" and key == "strategy":
        return False  # A benchmark's authored strategy reference.
    # DataValueFile is also an existing scoped Data control. Its indented
    # declaration is an item; a column-zero declaration starts the typed section.
    if section == "data" and key == "datavaluefile":
        return False
    # Unnamed sections have no header value. This also preserves controls
    # named OptimizeSettings and strategy elements named Pyramiding.
    if m.group(2).strip() and key not in _NAMED_SECTIONS:
        return False
    return True


def _node_fields_follow(lines: list[str], start_idx: int) -> bool:
    """Whether the indented lines from ``start_idx`` (up to the next column-zero line) hold a Node field: a column-zero
    ``Node: <name>`` starts a Node section only then; otherwise it is an item named Node."""
    from photontest.rts_nodes import FIELDS

    for line in lines[start_idx:]:
        if not line.strip():
            continue
        if _leading_whitespace_width(line) == 0:
            return False
        item = _RX_KEYVAL.match(line)
        if item and item.group(1).strip().casefold() in FIELDS:
            return True
    return False


def _read_block_items(lines: list[str], start_idx: int, *, section: str | None = None) -> tuple[list[tuple[str, str]], int]:
    out: list[tuple[str, str]] = []
    i = start_idx
    cur_key: str | None = None
    cur_indent: int | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal cur_key, buf
        if cur_key is None:
            buf = []
            return
        out.append((cur_key, _norm_ws(" ".join(buf))))
        cur_key = None
        buf = []

    while i < len(lines):
        raw = lines[i]
        if not raw.strip():
            i += 1
            continue
        indent = _leading_whitespace_width(raw)
        if _is_section_header(raw, section=section):
            break

        m = _RX_KEYVAL.match(raw)
        # RealTest permits any indentation style. A key/value line starts a new item even
        # when its prefix mixes tabs and spaces or differs from neighboring keys. Indentation
        # remains useful only for finding the block boundary and continuation text.
        if m:
            _flush()
            cur_key = m.group(1).strip()
            cur_indent = indent
            val = m.group(2).strip()
            buf = [val] if val else []
            i += 1
            continue

        if cur_key is not None and cur_indent is not None and indent > cur_indent:
            buf.append(raw.strip())
            i += 1
            continue
        if cur_key is not None:
            buf.append(raw.strip())
            i += 1
            continue
        i += 1
    _flush()
    return out, i


def _read_block_kv(lines: list[str], start_idx: int, *, section: str | None = None) -> tuple[dict[str, str], int]:
    items, i = _read_block_items(lines, start_idx, section=section)
    return dict(items), i


def _parse_source_model(lines: list[str], *, mode: str = "test",
                        authored_import_lines: dict[int, str] | None = None
                        ) -> tuple[RealTestSourceModel, list[ConfigNote], bool, dict[str, Any]]:
    import_block: dict[str, str] = {}
    import_sources: list[dict[str, str | list[str]]] = []
    authored_import_block: dict[str, str] = {}
    authored_import_sources: list[dict[str, str | list[str]]] = []
    authored_lines = ([authored_import_lines.get(index, line) for index, line in enumerate(lines)]
                      if authored_import_lines else lines)
    import_list_items: list[tuple[str, str]] = []
    authored_import_list_items: list[tuple[str, str]] = []
    include_lists: dict[str, list[str]] = {}
    sessions: dict[str, str] = {}
    data_value_files: list[RealTestDataValueFileSpec] = []
    event_lists: list[RealTestEventListSpec] = []
    output_formulas: list[RealTestOutputFormulaSpec] = []
    order_block: dict[str, str] = {}
    settings_block: dict[str, str] = {}
    mode_fields: dict[str, dict[str, str]] = {}
    test_data: dict[str, str] = {}
    strat_data: dict[str, str] = {}
    optimize_parameters: dict[str, str] = {}
    optimize_settings: dict[str, str] = {}
    scan_fields: dict[str, str] = {}
    trade_list_fields: dict[str, str] = {}
    trade_list_settings = RealTestTradeListSettings()
    benchmark_strategies: list[str] = []
    pyramiding_block: dict[str, str] = {}
    support_classes: dict[str, SupportClass] = {}
    notes: list[ConfigNote] = []

    # Settings can appear before or after Sessions in an .rts file, so resolve
    # this one duplicate-name policy before walking the source sections.
    # The Orders mode section is OrderSettings, not OrdersSettings.
    active_settings = "ordersettings" if mode.casefold() == "orders" else mode.casefold() + "settings"
    settings_probe: dict[str, str] = {}
    general_settings_probe: dict[str, str] = {}
    for index, line in enumerate(lines):
        match = _RX_TOP_SECTION.match(line)
        if (not match or not _is_section_header(line)
            or match.group(1).strip().lower() not in {"settings", active_settings}):
            continue
        items, _ = _read_block_items(lines, index + 1)
        _update_settings(settings_probe, items)
        if match.group(1).strip().lower() == "settings":
            _update_settings(general_settings_probe, items)
    raw_allow_same_name = _ci_get(settings_probe, "AllowSameName")
    raw_general_allow_same_name = _ci_get(general_settings_probe, "AllowSameName")
    parsed_allow_same_name = _parse_bool_or_none(raw_allow_same_name)
    if raw_allow_same_name is not None and parsed_allow_same_name is None:
        notes.append(_source_note(
            "error", "_portfolio.settings.AllowSameName",
            "AllowSameName must be true or false", raw_allow_same_name,
        ))
    general_allow_same_name = _parse_bool_or_none(raw_general_allow_same_name)
    if (raw_general_allow_same_name is not None and general_allow_same_name is None
        and raw_general_allow_same_name != raw_allow_same_name):
        notes.append(_source_note(
            "error", "_portfolio.settings.AllowSameName",
            "AllowSameName must be true or false", raw_general_allow_same_name,
        ))
    # Native -parse uses general Settings; -test also applies active settings.
    # Both checks must permit replacement for an executable import.
    allow_same_name = bool(general_allow_same_name) and bool(parsed_allow_same_name)

    i = 0
    while i < len(lines):
        ln = lines[i]
        if not _is_section_header(ln):
            i += 1
            continue
        m = _RX_TOP_SECTION.match(ln)
        if not m:
            i += 1
            continue

        key = m.group(1).strip()
        key_l = key.lower()
        rest = m.group(2).strip()
        if key_l == "benchmark":
            rest = rest.replace(" ", "")

        if key_l in {"data", "library", "parameters"}:
            # The executable walker owns these definitions. Skip their items,
            # including scoped DataValueFile controls, in the metadata walker.
            _, i = _read_block_items(lines, i + 1, section=key_l)
            continue

        if key_l == "import":
            items, j = _read_block_items(lines, i + 1)
            authored_items = (_read_block_items(authored_lines, i + 1)[0]
                              if authored_import_lines else items)
            _update_settings(import_block, items)
            if authored_import_lines:
                _update_settings(authored_import_block, authored_items)
                authored_import_list_items.extend((key, value) for key, value in authored_items
                                                  if key.casefold() in {"includelist", "excludelist", "datapath"})
            import_list_items.extend((key, value) for key, value in items
                                     if key.casefold() in {"includelist", "excludelist", "datapath"})
            # Grouped path metadata cannot encode folders on both sides of
            # the final scalar CSVFile without losing native source priority.
            path_groups = [[]]
            for item_key, _ in items:
                if item_key.casefold() == "datasource":
                    path_groups.append([])
                path_groups[-1].append(item_key.casefold())
            for keys in path_groups:
                files = [i for i, key in enumerate(keys) if key == "csvfile"]
                folders = [i for i, key in enumerate(keys) if key == "datapath"]
                if files and folders and min(folders) < files[-1] < max(folders):
                    notes.append(_source_note("error", "_portfolio.import.DataPath",
                        "Interleaved DataPath/CSVFile declarations are unsupported; keep each source group contiguous",
                        "DataPath/CSVFile"))
            # Keep each authored DataSource recipe in order.  The scalar
            # ``import_block`` projection above intentionally remains the
            # existing last-write-wins view for older callers.
            source_views = ((items, import_sources), (authored_items, authored_import_sources)) if authored_import_lines else ((items, import_sources),)
            for source_items, sources in source_views:
                current_source: dict[str, str | list[str]] = {}
                for raw_key, raw_value in source_items:
                    if raw_key.casefold() == "datasource" and current_source:
                        sources.append(current_source)
                        current_source = {}
                    if raw_key.casefold() in {"syminfo", "syminfofile"}:
                        current_source.setdefault("SymInfoFile", []).append(raw_value)
                    elif raw_key.casefold() in {"includelist", "excludelist", "datapath", "eventlistfile"}:
                        existing_key = next((key for key in current_source
                                             if key.casefold() == raw_key.casefold()), raw_key)
                        current_source.setdefault(existing_key, []).append(raw_value)
                    else:
                        _update_settings(current_source, [(raw_key, raw_value)])
                if current_source:
                    sources.append(current_source)
            support_classes["Import"] = "partial"
            for raw_key, raw_value in items:
                raw_key_l = raw_key.lower()
                if raw_key_l == "dateinput":
                    notes.append(_source_note(
                        "error", f"_portfolio.import.{raw_key}",
                        "DateInput is not an Import item: unrecognized import definition item; CSVDateFmt controls CSV dates",
                        raw_value,
                    ))
                    continue
                if raw_key_l == "importmode":
                    # Full means a complete import of the declared source, which is what the
                    # direct CSV route does; other modes have no local mapping.
                    if raw_value.strip().casefold() == "full":
                        notes.append(_source_note(
                            "info", f"_portfolio.import.{raw_key}",
                            "RealTest ImportMode: Full applied: Photon reads the declared CSV in full",
                            raw_value,
                        ))
                    else:
                        notes.append(_source_note(
                            "error", f"_portfolio.import.{raw_key}",
                            "Only RealTest ImportMode: Full is supported with an explicit source-data mapping",
                            raw_value,
                        ))
                    continue
                if raw_key_l == "alwaysimport":
                    notes.append(_source_note(
                        "info", f"_portfolio.import.{raw_key}",
                        "RealTest Import control 'AlwaysImport' ignored: Photon reads the declared source on every run",
                        raw_value,
                    ))
                    continue
                if raw_key_l == "logfile":
                    notes.append(_source_note("info", f"_portfolio.import.{raw_key}",
                                              "PhotonTest writes no import log. The line changes nothing and is left out.", raw_value))
                    continue
                if raw_key_l in {"datafile", "numbars", "datesym", "useavailablebars",
                                 "classification"}:
                    notes.append(_source_note(
                        "error", f"_portfolio.import.{raw_key}",
                        f"RealTest Import control '{raw_key}' has no settled local source mapping; refusing execution",
                        raw_value,
                    ))
                    continue
                if raw_key_l in {"includelist", "excludelist"}:
                    tag, symbols, error = _parse_tagged_static_include_list(raw_value)
                    if error:
                        notes.append(
                            _source_note(
                                "error",
                                "_portfolio.import.IncludeList",
                                error,
                                raw_value,
                            )
                        )
                    elif raw_key_l == "includelist" and tag is not None and symbols is not None:
                        tag = next((name for name in include_lists if name.casefold() == tag.casefold()), tag)
                        existing = include_lists.setdefault(tag, [])
                        seen = {symbol.casefold() for symbol in existing}
                        for symbol in symbols:
                            if symbol.casefold() not in seen:
                                existing.append(symbol)
                                seen.add(symbol.casefold())
                        support_classes["IncludeList"] = "partial"
                    continue
                if raw_key_l == "excludeif":
                    notes.append(_source_note("error", "_portfolio.import.ExcludeIf",
                        "ExcludeIf is refused: evaluated on the last bar, it would select earlier history using future prices (look-ahead)", raw_value))
                    continue
                if raw_key_l not in _SUPPORTED_IMPORT_SETTINGS:
                    notes.append(
                        _source_note(
                            "error",
                            f"_portfolio.import.{raw_key}",
                            f"Unsupported RealTest import setting '{raw_key}' requires an explicit source-data mapping before execution",
                            raw_value,
                        )
                    )
            i = j
            continue

        if key_l == "datavaluefile":
            block, j = _read_block_kv(lines, i + 1)
            path = rest or _ci_get(block, "Path", "File")
            date_column = _ci_get(block, "DateColumn", "Date")
            field_column = _ci_get(block, "FieldColumn", "Field")
            value_column = _ci_get(block, "ValueColumn", "Value")
            if path and date_column and field_column and value_column:
                data_value_files.append(
                    RealTestDataValueFileSpec(
                        path=path,
                        date_column=date_column,
                        symbol_column=_ci_get(block, "SymbolColumn", "Symbol"),
                        field_column=field_column,
                        value_column=value_column,
                        asof_column=_ci_get(block, "AsOfColumn", "AsOf"),
                        currency_column=_ci_get(block, "CurrencyColumn", "Currency"),
                    )
                )
                support_classes["DataValueFile"] = "partial"
            i = j
            continue

        if key_l in {"eventlist", "eventlists"}:
            block, j = _read_block_kv(lines, i + 1)
            path = rest or _ci_get(block, "Path", "File")
            date_column = _ci_get(block, "DateColumn", "Date")
            if path and date_column:
                event_lists.append(
                    RealTestEventListSpec(
                        path=path,
                        date_column=date_column,
                        symbol_column=_ci_get(block, "SymbolColumn", "Symbol"),
                        event_column=_ci_get(block, "EventColumn", "Event"),
                    )
                )
                support_classes["EventList"] = "preserved-metadata"
            i = j
            continue

        if key_l in {"results", "trades", "graphs", "testscan"}:
            section = {"results": "Results", "trades": "Trades", "graphs": "Graphs", "testscan": "TestScan"}[key_l]
            block, j = _read_block_kv(lines, i + 1)
            for name, formula in block.items():
                if str(name).strip() and str(formula).strip():
                    # Native syntax refusals also apply to preserved output formulas; a leading
                    # {format} or {"title"} (e.g. {%2|^}) styles the column and is not formula text.
                    _refuse_rts_boolean_symbols(re.sub(r'^\s*(?:\{[^{}]*\}\s*)+', '', str(formula)))
                    output_formulas.append(
                        RealTestOutputFormulaSpec(section=section, name=name, formula=formula)
                    )
            if block:
                # NOT "translated": the formulas are captured onto the source model
                # (`output_formulas`) and never evaluated — nothing renders a custom
                # Results/Trades/Graphs column. "translated" implied a working feature and
                # would let someone import a script, see no error, and silently lose their
                # custom output. `preserved-metadata` is what `Settings` already uses for
                # exactly this "kept faithfully, not acted on" case.
                support_classes[section] = "preserved-metadata"
            if key_l == "trades" and block:
                notes.append(_source_note(
                    "warning", "_portfolio.trades",
                    "Trades custom columns ignored: the trade list keeps its standard columns; trades are unchanged",
                    str(block),
                ))
            if key_l in {"results", "graphs"} and any(str(f).lstrip().startswith("{") for f in block.values()):
                notes.append(_source_note(
                    "warning", f"_portfolio.{key_l}",
                    f"{section} column formats and titles ({{...}}) ignored: values are computed, styling is not",
                    str(block),
                ))
            if key_l == "testscan":
                notes.append(_source_note(
                    "info", "_portfolio.test_scan",
                    "TestScan ignored: output formulas are preserved but not executed in a direct Photon test",
                    str(block),
                ))
            i = j
            continue

        if key_l == "orders":
            block, j = _read_block_kv(lines, i + 1)
            order_block.update(block)
            support_classes["Orders"] = "unsupported"
            i = j
            continue

        if key_l in {"settings", "testsettings", "scansettings", "optimizesettings", "ordersettings"}:
            items, j = _read_block_items(lines, i + 1)
            key = {"settings": "Settings", "testsettings": "TestSettings",
                   "scansettings": "ScanSettings", "optimizesettings": "OptimizeSettings",
                   "ordersettings": "OrderSettings"}[key_l]
            block: dict[str, str] = {}
            _update_settings(block, items)
            # Native .22 applies active declarations in source order, including
            # general Settings after TestSettings (contrary to the guide).
            if mode == "scan" and key_l == "settings":
                previous = mode_fields.get("ScanSettings", {})
                if any(_ci_get(previous, name) not in {None, value} for name, value in items):
                    notes.append(_source_note(
                        "error", "_portfolio.settings.ScanSettings",
                        "Conflicting Settings after ScanSettings are unsettled; place general Settings first",
                        str(block),
                    ))
            if key_l in {"settings", active_settings}:
                _update_settings(settings_block, items)
            if key_l != "settings":
                _update_settings(mode_fields.setdefault(key, {}), items)
                if key_l != active_settings or not block:
                    notes.append(_source_note(
                        "info", f"_portfolio.settings.{key}",
                        f"{key} ignored: {'empty section' if key_l == active_settings else 'inactive in a direct Photon ' + mode}; source fields are preserved",
                        str(block),
                    ))
            if key_l == "optimizesettings":
                optimize_settings.update(block)
            support_classes[key] = "preserved-metadata"
            i = j
            continue

        if key_l == "stratdata":
            items, j = _read_block_items(lines, i + 1)
            for name, value in items:
                if name.casefold() in {key.casefold() for key in strat_data}:
                    raise ValueError(f"StratData duplicate item {name!r}")
                strat_data[name] = value
            support_classes["StratData"] = "partial"
            i = j
            continue

        if key_l == "testdata":
            block, j = _read_block_kv(lines, i + 1)
            test_data.update(block)
            support_classes["TestData"] = "preserved-metadata"
            i = j
            continue

        if key_l == "optimize":
            block, j = _read_block_kv(lines, i + 1)
            optimize_parameters.update(block)
            support_classes["Optimize"] = "partial"
            i = j
            continue

        if key_l == "scan":
            block, j = _read_block_kv(lines, i + 1)
            scan_fields.update(block)
            support_classes["Scan"] = "unsupported"
            i = j
            continue

        if key_l == "sessions":
            items, j = _read_block_items(lines, i + 1)
            support_classes["Sessions"] = "partial"
            if not items and rest:
                items = [("default", rest)]
            for raw_name, raw_declaration in items:
                name = str(raw_name).strip()
                declaration = str(raw_declaration).strip()
                if not name or not declaration:
                    notes.append(_source_note(
                        "error", "_portfolio.sessions",
                        "Named session names and declarations must be non-empty",
                        f"{raw_name}: {raw_declaration}",
                    ))
                    continue
                try:
                    parse_named_session(declaration)
                except ValueError as exc:
                    notes.append(_source_note(
                        "error", f"_portfolio.sessions.{name}",
                        f"Invalid named session declaration: {exc}", declaration,
                    ))
                    continue
                existing_name = next(
                    (candidate for candidate in sessions if candidate.casefold() == name.casefold()),
                    None,
                )
                if existing_name is not None:
                    if allow_same_name:
                        # RealTest identifiers are case-insensitive.  Preserve
                        # the first spelling in the transport mapping while
                        # allowing AllowSameName to replace its declaration.
                        sessions[existing_name] = declaration
                        continue
                    notes.append(_source_note(
                        "error", f"_portfolio.sessions.{name}",
                        "Duplicate named session rows require Settings.AllowSameName: True",
                        declaration,
                    ))
                    continue
                sessions[name] = declaration
            i = j
            continue

        if key_l == "tradelist":
            block, j = _read_block_kv(lines, i + 1)
            trade_list_fields.update(block)
            trade_list_settings = _build_tradelist_settings(block)
            support_classes["TradeList"] = "unsupported"
            i = j
            continue

        if key_l == "benchmark":
            block, j = _read_block_kv(lines, i + 1, section=key_l)
            benchmark_strategies.extend(_split_csv_values(rest))
            if not rest:
                benchmark_strategies.extend(_split_csv_values(_ci_get(block, "Strategy", "Strategies")))
            support_classes["Benchmark"] = "partial"
            i = j
            continue

        if key_l == "pyramiding":
            block, j = _read_block_kv(lines, i + 1)
            pyramiding_block.update(block)
            support_classes["Pyramiding"] = "recipe-required"
            i = j
            continue

        _, i = _read_block_items(lines, i + 1, section=key_l)

    if mode == "scan":
        # The guide settles Scan overrides only with general Settings first.
        _update_settings(settings_block, list(mode_fields.get("ScanSettings", {}).items()))
    always_import_raw = _ci_get(import_block, "AlwaysImport")
    source_views = [(import_block, import_list_items, import_sources)]
    if authored_import_lines:
        source_views.append((authored_import_block, authored_import_list_items, authored_import_sources))
    for fields, list_items, sources in source_views:
        if not sources and fields:
            source = dict(fields)
            for key, value in list_items:
                existing_key = next((name for name in source if name.casefold() == key.casefold()), key)
                if not isinstance(source.get(existing_key), list):
                    source[existing_key] = []
                source[existing_key].append(value)
            sources.append(source)
    use_available_bars_raw = _ci_get(import_block, "UseAvailableBars")
    always_import = _parse_bool_or_none(always_import_raw)
    use_available_bars = _parse_bool_or_none(use_available_bars_raw)
    _validate_csv_import_metadata(import_block, notes)
    if always_import_raw is not None and always_import is None:
        notes.append(
            _source_note(
                "error",
                "_portfolio.import.AlwaysImport",
                "Ambiguous RealTest import setting 'AlwaysImport'; expected true/false",
                always_import_raw,
            )
        )
    if use_available_bars_raw is not None and use_available_bars is None:
        notes.append(
            _source_note(
                "error",
                "_portfolio.import.UseAvailableBars",
                "Ambiguous RealTest import setting 'UseAvailableBars'; expected true/false",
                use_available_bars_raw,
            )
        )

    import_settings = RealTestImportSettings(
        data_file=_ci_get(import_block, "DataFile"),
        data_source=_ci_get(import_block, "DataSource"),
        csv_fields=_ci_get(import_block, "CSVFields"),
        csv_file=_ci_get(import_block, "CSVFile"),
        bar_times=_ci_get(import_block, "BarTimes"),
        save_as=_ci_get(import_block, "SaveAs"),
        always_import=bool(always_import),
        bar_size=_ci_get(import_block, "BarSize"),
        classification=_ci_get(import_block, "Classification"),
        sym_info_file=_ci_get(import_block, "SymInfo", "SymInfoFile"),
        start_date=_ci_get(import_block, "StartDate"),
        end_date=_ci_get(import_block, "EndDate"),
        date_input=_ci_get(import_block, "DateInput"),
        date_display=_ci_get(import_block, "DateDisplay"),
        date_sym=_ci_get(import_block, "DateSym"),
        num_bars=_ci_get(import_block, "NumBars"),
        use_available_bars=use_available_bars,
    )
    order_settings = RealTestOrderGenerationSettings(
        orders_mode=_ci_get(order_block, "OrdersMode"),
        order_clerk_folder=_ci_get(order_block, "OrderClerkFolder"),
        orders_file=_ci_get(order_block, "OrdersFile"),
        orders_template=_ci_get(order_block, "OrdersTemplate"),
        orders_net_liq=_ci_get(order_block, "OrdersNetLiq"),
        orders_live_data=_parse_bool_or_none(_ci_get(order_block, "OrdersLiveData")),
        orders_comment=_ci_get(order_block, "OrdersComment"),
        holiday_list=_ci_get(order_block, "HolidayList"),
        exchange_map=_ci_get(order_block, "ExchangeMap"),
    )
    execution_settings = RealTestExecutionSettings(
        raw_fields=settings_block,
        mode_fields=mode_fields,
        account_size=_ci_get(settings_block, "AccountSize"),
        bar_size=_ci_get(settings_block, "BarSize"),
        start_date=_ci_get(settings_block, "StartDate"),
        end_date=_ci_get(settings_block, "EndDate"),
        data_file=_ci_get(settings_block, "DataFile"),
        save_test_list_as=_ci_get(settings_block, "SaveTestListAs"),
        save_trades_as=_ci_get(settings_block, "SaveTradesAs"),
        save_stats_as=_ci_get(settings_block, "SaveStatsAs"),
    )
    # Only transformed path fields differ; untouched or explicitly bound fields
    # must retain the metadata produced by their existing binding seam.
    authored_import_paths = {}
    if authored_import_lines:
        fields = {"data_file": ("DataFile",), "csv_file": ("CSVFile",),
                  "save_as": ("SaveAs",), "sym_info_file": ("SymInfo", "SymInfoFile")}
        authored_import_paths["import_settings"] = {
            name: value for name, keys in fields.items()
            if (value := _ci_get(authored_import_block, *keys)) != getattr(import_settings, name)}
        authored_import_paths["import_sources"] = {
            index: {key: value for key, value in authored.items()
                    if value != _ci_get(import_sources[index], key)}
            for index, authored in enumerate(authored_import_sources)}
    return (
        RealTestSourceModel(
            import_settings=import_settings,
            import_sources=import_sources,
            import_list_items=import_list_items,
            sessions=sessions,
            test_data=test_data,
            strat_data=strat_data,
            include_lists=include_lists,
            data_value_files=data_value_files,
            event_lists=event_lists,
            output_formulas=output_formulas,
            order_settings=order_settings,
            execution_settings=execution_settings,
            optimization=RealTestOptimizationSpec(
                parameters=optimize_parameters,
                optimize_settings=optimize_settings,
            ),
            workflows=RealTestWorkflowSpec(
                scan_fields=scan_fields,
                trade_list_fields=trade_list_fields,
                trade_list=trade_list_settings,
                benchmark_strategies=benchmark_strategies,
            ),
            pyramiding=RealTestPyramidingSpec(
                raw_fields=pyramiding_block,
                support_class="partial" if pyramiding_block else "recipe-required",
            ),
            support_classes=support_classes,
        ),
        notes,
        allow_same_name,
        authored_import_paths,
    )



_USER_ITEM_SECTIONS = frozenset({"charts", "data", "graphs", "library", "parameters", "results",
                                  "scan", "stratdata", "testdata", "testscan", "trades"})
_DATA_CONTROLS = frozenset({"barsize", "bartimes", "session", "datavaluefile"})
# Strategy/Template keys imported as expressions (rts_walk_forward switches these and Quantity).
# PhotonTest extension: the two event targets of a DynamicSizing strategy (target_events, Rust core, backtests).
_TARGET_EVENT_ITEMS = (("next_open", "TargetNextOpen"), ("this_close", "TargetThisClose"))
# The compiled field of each event (dsl_field_contract.TARGET_EVENT_FIELDS) -> its script item, for note paths.
_TARGET_EVENT_NAMES = {"target_next_open": "TargetNextOpen", "target_this_close": "TargetThisClose"}

_EXPR_FIELD_MAP = {
    "EntrySetup": "entry_setup",
    "ExitRule": "exit_rule",
    "DailySetup": "daily_setup",
    "EntryLimit": "entry_limit",
    "EntryStop": "entry_stop",
    "ExitLimit": "exit_limit",
    "ExitStop": "exit_stop",
    "LimitExtra": "limit_extra",
    "SetupScore": "setup_score",
    "SetupSkip": "setup_skip",
    "EntrySkip": "entry_skip",
    "EntryTradeValue": "entry_trade_value",
    "ExitTradeValue": "exit_trade_value",
    "Slippage": "slippage",
    "OpenSlip": "open_slip",
    "CloseSlip": "close_slip",
    "LimitSlip": "limit_slip",
    "StopSlip": "stop_slip",
    "EntryScore": "entry_score",
    "QtyFinal": "qty_final",
    "FuturesMargin": "futures_margin",
    "RollCost": "roll_cost",
    "Category": "category",
}
_PATH_FIELDS = frozenset({"csvfile", "datafile", "datavaluefile", "eventlist", "eventlists", "eventlistfile", "includelist", "excludelist", "saveas", "sym_info_file", "syminfo", "syminfofile",
                          "path", "file", "datapath", "savetradesas", "savestatsas", "savescanas",
                          "savetestlistas", "ordersfile", "orderstemplate", "logfile", "savelogas", "savehistoryas"})


def _expand_rts_path(raw: str, source_path: Path | None, timestamp: datetime,
                     context: dict[str, str] | None = None, *, strict: bool = True) -> str:
    values = {"date": timestamp.strftime("%Y%m%d"), "time": timestamp.strftime("%H%M%S")}
    if source_path is not None:
        values.update(scriptpath=str(source_path.parent), scriptname=source_path.stem)
    values.update({str(key).casefold(): str(value) for key, value in (context or {}).items()})
    def expand(match):
        key = match.group(1).casefold()
        if key not in values and not strict:
            return match.group(0)
        if key not in values:
            raise ValueError(f"Unresolved RealTest path placeholder {match.group(0)}")
        return values[key]
    return re.sub(r"\?([A-Za-z]+)\?", expand, raw).replace("\\", "/")


def _rts_path_item(section: str | None, key: str, header: bool) -> bool:
    """True when the item ``key`` (casefolded) in ``section`` holds a file path, which is relative to its file."""
    return ((header and key in {"datavaluefile", "eventlist", "eventlists"})
            or (section == "data" and key == "datavaluefile")
            or (section in {"datavaluefile", "eventlist", "eventlists"} and key in {"path", "file"})
            or (section in {"import", "settings", "testsettings", "scansettings", "optimizesettings", "ordersettings",
                            "orders"} and key in _PATH_FIELDS))


def _compose_rts_source(text: str, *, source_path: Path | None, mode: str,
                        path_context: dict[str, str] | None = None,
                        file_bindings: dict[str, str | Path] | None = None):
    mode = mode.casefold()
    if mode not in {"apply", "test", "optimize", "import", "scan", "orders"}:
        raise ValueError(f"Unknown RealTest source mode: {mode}")
    timestamp = datetime.now()
    definitions = {mode}
    visited = {source_path} if source_path else set()
    records: list[tuple[str, str, str, int]] = []
    authored_import_lines: dict[int, str] = {}
    composed = False

    def scan(source, identity, inherited_namespace, root=False):
        nonlocal composed
        namespace = inherited_namespace
        section = None
        stack = []
        active = True
        section_started = root
        cleaned = _strip_comments(source, notes_sections=True)
        lines = cleaned.splitlines()
        if (start := _open_comment_line(source)) is not None:
            raise ValueError(f"The comment that starts on line {start} of {identity or 'the script'} is never closed, so nothing below it would count")
        first = next((line for line in lines if line.strip()), "")
        if not root and first and not (_is_section_header(first) or
                re.match(r"^\s*(?:#|Namespace\s*:|Include\s*:)", first, re.I)):
            raise ValueError(f"Include {identity} must contain whole sections, not section fragments")
        for line_number, line in enumerate(lines, 1):
            directive = re.fullmatch(r"\s*#(define|undef|ifdef|ifndef|else|endif)(?:\s+([A-Za-z_]\w*))?\s*", line, re.I)
            if directive:
                composed = True
                command, name = directive.groups()
                command = command.casefold()
                name = name.casefold() if name else name
                if (command in {"define", "undef", "ifdef", "ifndef"}) != bool(name):
                    raise ValueError(f"Malformed conditional comment at {identity}:{line_number}")
                if command in {"ifdef", "ifndef"}:
                    present = name in definitions or name == mode or (name == "standalone" and root)
                    condition = present if command == "ifdef" else not present
                    stack.append([active, condition, False])
                    active = active and condition
                elif command == "else":
                    if not stack or stack[-1][2]:
                        raise ValueError(f"Unmatched/duplicate conditional else at {identity}:{line_number}")
                    stack[-1][2] = True
                    active = stack[-1][0] and not stack[-1][1]
                elif command == "endif":
                    if not stack:
                        raise ValueError(f"Unmatched conditional endif at {identity}:{line_number}")
                    active = stack.pop()[0]
                elif active:
                    if command == "define":
                        definitions.add(name)
                    else:
                        definitions.discard(name)
                records.append(("", namespace, str(identity or ""), line_number))
                continue
            if not active:
                records.append(("", namespace, str(identity or ""), line_number))
                continue
            match = _RX_TOP_SECTION.match(line)
            key = match.group(1).casefold() if match else ""
            if key == "namespace":
                composed = True
                namespace = match.group(2).strip()
                if namespace.casefold() == "none":
                    namespace = ""
                if namespace and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", namespace):
                    raise ValueError(f"Invalid RealTest Namespace: {namespace}")
                records.append(("", namespace, str(identity or ""), line_number))
                continue
            if key in {"include", "testinclude", "scaninclude", "ordersinclude"}:
                composed = True
                records.append(("", namespace, str(identity or ""), line_number))
                if key != "include" and key != mode + "include" and not (key == 'testinclude' and mode == 'optimize'):
                    continue
                if identity is None:
                    raise ValueError("RealTest Include requires an explicit source path")
                raw_path = _expand_rts_path(match.group(2), identity, timestamp, path_context)
                included = Path(raw_path)
                if not included.is_absolute():
                    included = identity.parent / included
                included = included.resolve()
                if not included.is_file():
                    raise FileNotFoundError(f"Include file not found at {identity}:{line_number}: {included}")
                section_started = True
                if included not in visited:
                    visited.add(included)
                    included_section = scan(_read_rts_text(included, "utf-8-sig")[0], included, namespace)
                    if included_section is not None:
                        section = included_section
                continue
            if line.strip() and not section_started:
                if not _is_section_header(line):
                    raise ValueError(f"Include {identity} must contain whole sections, not section fragments")
                section_started = True
            header = _is_section_header(line, section=section)
            if header and key == 'optimize' and section == 'parameters' and not match.group(2).strip():
                # Native treats this as another parameter, not a section;
                # normalize before qualifying its name and later declarations.
                line = '    ' + match.group(1) + ': 0'
                composed = True
                header = False
            if header and key == "node" and not _node_fields_follow(lines, line_number):
                # A column-zero item named Node (RealTest allows any indentation): it stays an item of the section
                # above, normalized to the indented form every later reader takes as an item.
                line = "    " + line
                header = False
            if header:
                section = key
            item = _RX_KEYVAL.match(line)
            path_value = item.group(2).strip() if item else ""
            list_path = section == "import" and key in {"includelist", "excludelist"}
            list_tag = _INCLUDE_LIST_TAG.search(path_value) if list_path else None
            if list_tag:
                path_value = path_value[:list_tag.start()].strip()
            bound_path = path_value.strip('"') in (file_bindings or {})
            path_control = item and _rts_path_item(section, key, header)
            if list_path and not path_value.strip('"').casefold().endswith((".txt", ".csv")):
                path_control = False
            if path_control and path_value and not bound_path and (
                    "?" in path_value or identity != source_path):
                if root and section == "import":
                    authored_import_lines[len(records)] = line
                value = _expand_rts_path(path_value, identity, timestamp, path_context,
                    strict=item.group(1).casefold() in {"csvfile", "datafile", "datavaluefile", "syminfo", "syminfofile", "eventlistfile", "includelist", "excludelist", "path", "file"})
                if identity is not None and identity != source_path and not Path(value).is_absolute():
                    value = str(identity.parent / value)
                if list_tag:
                    value += " " + list_tag.group(0)
                line = line[:item.start(2)] + value
                composed = True
            records.append((line, namespace, str(identity or ""), line_number))
        if stack:
            raise ValueError(f"Unclosed conditional comment in {identity}")
        return section

    scan(text, source_path, "", root=True)
    declarations: dict[tuple[str, str], dict[str, str]] = {}
    qualified: dict[int, str] = {}
    section = None
    for index, (line, namespace, identity, _) in enumerate(records):
        if _is_section_header(line, section=section):
            section = _RX_TOP_SECTION.match(line).group(1).casefold()
            continue
        item = _RX_KEYVAL.match(line)
        if section in _USER_ITEM_SECTIONS and item and not (section == "data" and item.group(1).casefold() in _DATA_CONTROLS):
            name = item.group(1)
            canonical = f"{namespace}.{name}" if namespace else name
            qualified[index] = canonical
            declarations.setdefault((identity, namespace), {})[name.casefold()] = canonical
    output = []
    origins = []
    section = None
    for index, (line, namespace, identity, line_number) in enumerate(records):
        if _is_section_header(line, section=section):
            section = _RX_TOP_SECTION.match(line).group(1).casefold()
        local_names = declarations.get((identity, namespace), {})
        item = _RX_KEYVAL.match(line)
        if index in qualified:
            line = line[:item.start(1)] + qualified[index] + line[item.end(1):]
            item = _RX_KEYVAL.match(line)
        # Only formula values/continuations are rewritten; settings paths and quoted symbols stay literal.
        if namespace and section not in {"import", "settings", "testsettings", "scansettings", "optimizesettings", "ordersettings", "notes"}:
            start = item.start(2) if item else 0
            value = line[start:]
            value = _preserve_quoted_literals(value, lambda part: _RX_WORD.sub(
                lambda match: local_names.get(match.group(0).casefold(), match.group(0)), part))
            def qualify_selector(match):
                name = match.group(2)
                canonical = local_names.get(name.casefold(), name)
                if canonical == name and not name.casefold().startswith(namespace.casefold() + "."):
                    if match.group(0).lstrip().casefold().startswith("inlist"):
                        canonical = namespace + "." + name
                    elif "{#}" in name:
                        pattern = re.escape(name.casefold()).replace(r"\{\#\}", r"-?\d+")
                        if any(re.fullmatch(pattern, declared) for declared in local_names):
                            canonical = namespace + "." + name
                return match.group(1) + canonical + match.group(3)
            value = re.sub(r'(\b(?:Item|InList)\s*\(\s*["\'])([^"\']+)(["\'])',
                           qualify_selector, value, flags=re.I)
            line = line[:start] + value
        if namespace and section == "import" and item and item.group(1).casefold() == "includelist":
            line = re.sub(r'(\{\s*["\'])([^"\']+)(["\']\s*\})',
                          lambda match: match.group(1) + namespace + "." + match.group(2) + match.group(3), line)
        def bind_source_context(part):
            nonlocal composed
            def bind(match):
                nonlocal composed
                composed = True
                if match.group(1).casefold() == "scriptname":
                    if source_path is None:
                        raise ValueError("RealTest ?ScriptName requires an explicit source identity")
                    return json.dumps(source_path.stem)
                return json.dumps(mode)
            return re.sub(r"(?<![\w.])\?(RunMode|ScriptName)\b(?!\?)", bind, part, flags=re.I)
        line = _preserve_quoted_literals(line, bind_source_context)
        output.append(line)
        origins.append((identity, line_number))
    effective = "\n".join(output) + ("\n" if text.endswith(("\n", "\r")) else "")
    canonical = effective.replace("\r\n", "\n").replace("\r", "\n")
    digest_source = mode + "\n" + canonical if composed else text.replace("\r\n", "\n").replace("\r", "\n")
    return effective, origins, hashlib.sha256(digest_source.encode("utf-8")).hexdigest(), authored_import_lines


def _validate_user_item_names(lines: list[str], *, mode: str = "test") -> list[ConfigNote]:
    notes = []
    sections_by_name = {}
    section = None
    for line in lines:
        if _is_section_header(line, section=section):
            section = _RX_TOP_SECTION.match(line).group(1).casefold()
            continue
        if section not in {None, "library", "import", "notes", "settings", "testsettings", "scansettings", "optimizesettings", "ordersettings"}:
            argument_names = []
            def find_arguments(part):
                argument_names.extend(re.findall(r"(?<![\w.])Arg[1-9](?![\w.])", part, re.I))
                return part
            _preserve_quoted_literals(line, find_arguments)
            if argument_names:
                notes.append(_source_note("error", f"_portfolio.{section}",
                    "RealTest Arg1..Arg9 are only valid in Library definitions", line))
        if section not in _USER_ITEM_SECTIONS:
            continue
        # The approved regular scanner owns its column labels and same-name
        # Data projections; these are not additional native item definitions.
        if mode == "scan" and section == "scan":
            continue
        # A colon inside quoted text (a Column's "module:function" on a continuation line) starts no item. Only
        # quoted text with a colon is blanked, so other lines match as before.
        item = re.match(r"^\s*([^:\s]+)\s*:", _QUOTED_TEXT.sub(
            lambda match: "_" * len(match.group(0)) if ":" in match.group(0) else match.group(0), line))
        if not item or (section == "data" and item.group(1).casefold() in _DATA_CONTROLS):
            continue
        name = line[item.start(1):item.end(1)]
        previous_section = sections_by_name.setdefault(name.casefold(), section)
        if (previous_section != section
            and not {previous_section, section} <= {"data", "library", "parameters"}
            and not {previous_section, section} <= {"graphs", "results"}
            # RealTest resolves a TestScan and a Graphs/Results item of one name per section
            # (futures_econ/name_reuse); reporting resolves its aliases per section.
            and not {previous_section, section} <= {"testscan", "graphs", "results"}
            # RealTest accepts a TestScan column named like a Data item (tt_rules/a_nested).
            and not ("testscan" in {previous_section, section}
                     and {previous_section, section} - {"testscan"} <= {"data", "library", "parameters"})):
            notes.append(_source_note("error", f"_portfolio.{section}.{name}",
                "User-defined names cannot be reused in a different section type", name))
        if name.casefold() in _RTS_RESERVED_ITEM_NAMES:
            notes.append(_source_note("error", f"_portfolio.{section}.{name}",
                f"{name} is the name of a built-in variable or function; choose another name, such as My{name}", name))
        elif not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", name) or len(name) > 80:
            notes.append(_source_note("error", f"_portfolio.{section}.{name}",
                "RealTest user item name must use letters, digits, dots and underscores, begin with a letter/underscore and be at most 80 characters", name))
    return notes


#: Blocks made of strategy elements: ``Using`` lines join, two names of one limit are one item, a blank size is no size.
_STRATEGY_BLOCKS = frozenset({"strategy", "benchmark", "template", "statsgroup", "combined"})
#: Sections with a rule of their own for a name written twice. As RealTest: Settings and Parameters keep the last line,
#: Import opens a new source or adds to a list, Data and Library ask ``AllowSameName``. The others refuse it themselves.
_REPEATS_RULED_ELSEWHERE = frozenset({"settings", "testsettings", "scansettings", "optimizesettings", "ordersettings",
                                      "parameters", "import", "data", "library", "stratdata", "sessions", "node"})
#: Items whose blank line hid the value of a template and then counted as left out.
_BLANK_IS_LOST = frozenset({"quantity", "qtytype", "side", "maxpositions", "maxsetups", "allownovolume"})
_BARE_HEADER = re.compile(r"([A-Za-z_]\w*)[\w. \t-]*")


def _uncounted_line_notes(lines: list[str], line_name: Callable[[int], str], *, allow_same_name: bool) -> list[ConfigNote]:
    """The one rule for every block: a line that does not count stops the import and is named.

    - Text under a header, before the first ``Name:``, is part of no item (RealTest: all text up to the next name with a
      colon belongs to the name above it, here the header), so ``Side Short`` would be lost. So is text beside a header
      that takes no name, and a header without its colon loses its whole block.
    - Of a name written twice in one block only one counts (RealTest: "duplicate strategy element"), and of two groups
      with one name. ``Using`` is a list, so its lines join; names of the script's own may be defined again with
      ``AllowSameName``.
    """
    notes: list[ConfigNote] = []

    def lost(index: int, text: str, why: str) -> None:
        notes.append(_source_note("error", f"_portfolio.source.{index + 1}", f"{text!r} on {line_name(index)} {why}", text))

    def repeat(seen: dict[str, tuple[int, str]], key: str, index: int, name: str, where: str) -> None:
        first, first_name = seen.setdefault(key, (index, name))
        if first != index:
            lost(index, name, f"repeats {first_name!r} on {line_name(first)} in the same {where}: only one can count. "
                 "Keep one of them")

    section, header, items, last, depth = None, "", {}, -1, 0
    groups: dict[str, tuple[int, str]] = {}
    blank: dict[int, str] = {}
    for index, line in enumerate(lines):
        text = line.strip()
        if not text:
            continue
        item = _RX_KEYVAL.match(line)
        if _is_section_header(line, section=section):
            if (section is not None and _leading_whitespace_width(line) > depth
                    and item.group(1).casefold() in {"notes", "tradelist", "eventlist", "eventlists", "orders", "pyramiding"}):
                lost(index, text, f"starts a new section inside {header!r}, so the lines below it would not count. "
                     "Write a note on one line, or after //")
            depth = _leading_whitespace_width(line)
            section, value, header, items = item.group(1).casefold(), item.group(2), text.rstrip(":"), {}
            if section in {"statsgroup", "combined"}:
                repeat(groups, value.casefold() or section, index, header, "script")
            if value and section not in _NAMED_SECTIONS | {"default", "node", "notes"}:
                lost(index, value, f"stands beside {item.group(1)}:, which takes no name, so it would not count. "
                     "Write it on a line of its own below")
        elif item:
            name, key, last = item.group(1), item.group(1).casefold(), index
            if section in _STRATEGY_BLOCKS:
                if key in _BLANK_IS_LOST and not item.group(2):
                    blank[index] = name
                key = _STATSGROUP_CAP_ALIASES.get(key.replace("_", ""), key)  # MaxGrossExp is MaxExposure
            if (section is None or section in _REPEATS_RULED_ELSEWHERE or allow_same_name and section in _USER_ITEM_SECTIONS
                    or key == "using" and section in _STRATEGY_BLOCKS):
                items.setdefault(key, (index, name))
            else:
                repeat(items, key, index, name, header)
        elif (bare := _BARE_HEADER.fullmatch(text)) and bare.group(1).casefold() in (
                _KNOWN_TOP_SECTIONS if line[0] == text[0] else {"strategy", "template"}):
            lost(index, text, f"has no colon, so its section would not count. Write {bare.group(1)}:{text[bare.end(1):]}")
            section, items = None, {}
        elif section is not None and not items and re.match(r"[A-Za-z_]", text):
            lost(index, text, f"has no colon after a name and no item above it, so it would not count. Write "
                 f"{text.split()[0]}: and its value, or // before a comment")
        else:
            blank.pop(last, None)  # the value stands on the next line
    for index, name in blank.items():
        lost(index, name, "has no value, and would hide the value of a template. Give it a value or remove the line")
    return notes


def parse_rts_text(text: str, *, mode: str = "test", source_path: str | Path | None = None,
                   path_context: dict[str, str] | None = None,
                   _file_bindings: dict[str, str | Path] | None = None) -> RTSScript:
    # Keep the original text. The line classifier understands tabs directly; expanding them
    # would alter mixed prefixes and source locations.
    has_bom = text.startswith("\ufeff")
    if has_bom:
        text = text[1:]
    mode = mode.casefold()
    identity = Path(source_path).resolve() if source_path is not None else None
    effective_source, source_origins, source_sha256, authored_import_lines = _compose_rts_source(
        text, source_path=identity, mode=mode, path_context=path_context, file_bindings=_file_bindings)
    lines = effective_source.splitlines()
    source_model, source_notes, allow_same_name, authored_import_paths = _parse_source_model(
        lines, mode=mode, authored_import_lines=authored_import_lines)
    source_notes.extend(_validate_user_item_names(lines, mode=mode))
    for line in _strip_comments(effective_source).splitlines():
        if _is_section_header(line):
            break
        stray = _RX_KEYVAL.match(line)
        if stray:  # No walker reads a block before the first section. Native handling at file start is not measured.
            message = f"Unknown section {stray.group(1)!r} before the first section is ignored; check its spelling"
            source_notes.append(_source_note("warning", "_portfolio.source", message, line.strip()))
            warnings.warn(f"{identity or 'RTS script'}: {message}", stacklevel=2)
            break
    section, written = None, [line for line in _strip_comments(effective_source).splitlines() if line.strip()]
    for line, following in zip(written, [*written[1:], " "]):  # "Stratgy: Dip" with items under it, read as an item of its own
        header = _RX_KEYVAL.match(line)
        if _is_section_header(line, section=section):
            section = header.group(1).casefold()
            if section == "walkforward":
                source_notes.append(_source_note(
                    "error", "_portfolio.source", "WalkForward section replay is deferred: native continuous parameter/position state is not "
                    "supported by independent Python WFO windows; from Python, photontest.research.rts_walk_forward.walk_forward_script "
                    "runs a walk-forward in one continuous run that carries positions", line.strip()))
        elif (section not in {None, "notes"} and header and not line[0].isspace() and following[0].isspace()
              and _RX_KEYVAL.match(following) and not _is_section_header(following, section=section)):
            near = get_close_matches(header.group(1).casefold(), _KNOWN_TOP_SECTIONS, n=1)
            source_notes.append(_source_note("error", "_portfolio.source", f"Unknown section {header.group(1)!r}." + (
                f" Did you mean {near[0].capitalize()}?" if near else ""), line.strip()))
    if has_bom:
        # An encoding mark, not script text (Include files already read as utf-8-sig). Native handling is not
        # measured: the service strips or rejects the bytes before RealTest sees them.
        source_notes.append(_source_note(
            "warning", "_portfolio.source",
            "File-start UTF-8 BOM ignored as an encoding mark",
            "\ufeff",
        ))

    data: dict[str, str] = {}
    data_items: list[tuple[str, str]] = []
    library: dict[str, str] = {}
    parameters: dict[str, str] = {}
    template: dict[str, str] = {}
    templates: list[RTSNamedTemplate] = []
    strategies: list[RTSStrategy] = []
    stats_groups: list[RTSStatsGroup] = []
    named_sections = {"data": data, "library": library, "parameters": parameters}
    # File of each Parameters and Strategy name, so a book of Include files reports a clash between files.
    parameter_files: dict[str, str] = {}
    strategy_files: dict[str, str] = {}
    default_template: str | None = None
    offset_items: list[tuple[str, str]] | None = None
    other_items: list[tuple[str, str, str]] = []  # Settings and report sections, for the Ensemble reader checks
    nodes: dict[str, dict[str, str]] = {}
    node_files: dict[str, str] = {}

    def origin_file(index: int) -> str:
        return source_origins[index][0] if index < len(source_origins) else ""

    def file_label(file: str) -> str:
        try:
            return Path(file).relative_to(identity.parent).as_posix()
        except (AttributeError, ValueError):
            return file

    def line_name(index: int) -> str:
        """``line 14``, with its file when an Include brought it."""
        file, line = source_origins[index]
        return f"line {line}" + (f" of {file_label(file)}" if file and file != str(identity) else "")

    source_notes.extend(_uncounted_line_notes(lines, line_name, allow_same_name=allow_same_name))

    def add_named(section: str, name: str, value: str) -> str | None:
        for other_section, fields in named_sections.items():
            existing = next((key for key in fields if key.casefold() == name.casefold()), None)
            if existing is None:
                continue
            if other_section != section or (section != "parameters" and not allow_same_name):
                source_notes.append(_source_note(
                    "error", f"_portfolio.{section}.{name}",
                    ("User-defined names cannot be reused in a different section type"
                     if other_section != section else
                     "Duplicate user-defined names require Settings.AllowSameName: True and permission from TestSettings"),
                    value,
                ))
                return None
            fields[existing] = value
            return existing
        named_sections[section][name] = value
        return name

    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if not _is_section_header(ln):
            i += 1
            continue
        m = _RX_TOP_SECTION.match(ln)
        if not m:
            i += 1
            continue
        key = m.group(1).strip()
        rest = m.group(2).strip()
        if key.lower() in {"strategy", "benchmark", "template"}:
            rest = rest.replace(" ", "")

        if key.lower() in named_sections:
            section = key.lower()
            block_items, j = _read_block_items(lines, i + 1, section=section)
            # _read_block_items starts one item at each key/value line.
            item_files = [origin_file(k) for k in range(i + 1, j) if _RX_KEYVAL.match(lines[k])]
            for item_index, (name, value) in enumerate(block_items):
                if section == "data" and name.casefold() in {"barsize", "bartimes", "session", "datavaluefile"}:
                    data[name] = value
                    data_items.append((name, value))
                    continue
                canonical_name = add_named(section, name, value)
                if section == "parameters" and canonical_name is not None:
                    file = item_files[item_index] if item_index < len(item_files) else ""
                    previous = parameter_files.get(name.casefold())
                    if previous is not None and previous != file:
                        source_notes.append(_source_note(
                            "warning", f"_portfolio.parameters.{name}",
                            f"Parameter '{name}' is defined in {file_label(previous)} and defined again in "
                            f"{file_label(file)}; the later value ({value}) replaces the earlier one. "
                            "Give each file its own Namespace, or rename one",
                            value,
                        ))
                    parameter_files[name.casefold()] = file
                if section == "data" and canonical_name is not None:
                    # Keep the replacement at its authored position so its
                    # BarSize/Session scope comes from the replacing declaration.
                    data_items = [(key, expr) for key, expr in data_items
                                  if key.casefold() != canonical_name.casefold()]
                    data_items.append((canonical_name, value))
            i = j
            continue
        if key.lower() == "default":
            items, j = _read_block_items(lines, i + 1, section="default")
            if items:
                source_notes.append(_source_note(
                    "error", f"_portfolio.default.{rest}",
                    "Default takes no items; write the template name on the line: Default: <template>",
                    ", ".join(key for key, _ in items)))
            if default_template is not None:
                source_notes.append(_source_note(
                    "error", f"_portfolio.default.{rest}",
                    f"A script can have only one Default line; Default: {default_template} came first", rest))
            else:
                default_template = rest
            i = j
            continue
        if key.lower() == "offsets":
            items, j = _read_block_items(lines, i + 1, section="offsets")
            if offset_items is not None:
                source_notes.append(_source_note(
                    "error", "_portfolio.offsets", "A script can have only one Offsets section", rest))
            else:
                offset_items = items
            i = j
            continue
        if key.lower() == "node":
            from photontest.rts_nodes import read_node_section

            items, j = _read_block_items(lines, i + 1, section="node")
            read_node_section(m.group(2).strip(), items, origin_file(i), nodes, node_files, source_notes)
            i = j
            continue
        if key.lower() == "template":
            items, j = _read_block_items(lines, i + 1, section="template")
            block = _strategy_field_items(items)
            block = _lower_hold(block, path=f"_portfolio.templates.{rest}", notes=source_notes)
            templates.append(RTSNamedTemplate(name=rest, fields=block))
            # Retain the historical single-template view for read-only callers.
            # Import lowering uses ``templates`` and never merges definitions here.
            if not template:
                if rest:
                    template["_name"] = rest
                template.update(block)
            i = j
            continue
        if key.lower() in {"strategy", "benchmark"}:
            items, j = _read_block_items(lines, i + 1, section=key.lower())
            block = _strategy_field_items(items)
            block = _lower_hold(block, path=rest, notes=source_notes)
            if key.lower() == "benchmark" and not rest:
                source_notes.append(_source_note(
                    "error", "_portfolio.benchmark",
                    "Benchmark requires a named strategy definition (Benchmark: name); Strategy references are not executable",
                    str(block),
                ))
            else:
                if not re.fullmatch(r"[A-Za-z_][\w.]*", rest):
                    message = (
                        "Invalid strategy name: names must begin with a letter or underscore and "
                        "contain only letters, digits, periods and underscores"
                    )
                    source_notes.append(_source_note("error", f"{rest}.name", message, rest))
                file = origin_file(i)
                previous = strategy_files.setdefault(rest.casefold(), file)
                if previous != file:
                    source_notes.append(_source_note(
                        "error", f"{rest}.name",
                        f"Strategy '{rest}' is defined in {file_label(previous)} and again in {file_label(file)}. "
                        "Strategy names are not namespaced, so each must be unique across files",
                        rest,
                    ))
                strategies.append(RTSStrategy(name=rest, fields=block, is_benchmark=key.lower() == "benchmark"))
            i = j
            continue
        if key.lower() in {"statsgroup", "combined"}:
            if key.lower() == "combined":
                rest = "Combined"
            items, j = _read_block_items(lines, i + 1)
            block = _strategy_field_items(items)
            # Case-insensitive via _ci_get, matching the rest of this importer. Reading
            # only the exact spellings "Using"/"using" while classifying supported keys
            # case-insensitively let `USING:` fall through both branches: treated as
            # supported, never parsed, never reported.
            using = _ci_get(block, "Using") or ""
            members = [s.strip() for s in using.split(",") if s.strip()]
            maxss_raw = _ci_get(block, "MaxSameSym") or ""
            maxsc_raw = _ci_get(block, "MaxSameCat") or ""
            max_same_symbol = None
            max_same_symbol_raw: str | None = None
            if maxss_raw.strip():
                try:
                    parsed = float(maxss_raw.strip())
                    if not math.isfinite(parsed) or parsed < 0 or parsed != int(parsed):
                        raise ValueError
                    max_same_symbol = int(parsed)
                except (TypeError, ValueError, OverflowError):
                    max_same_symbol_raw = maxss_raw.strip()
            max_same_category = None
            max_same_category_raw: str | None = None
            if maxsc_raw.strip():
                try:
                    parsed_max_same_category = float(maxsc_raw.strip())
                    max_same_category = int(parsed_max_same_category)
                    if (
                        not math.isfinite(parsed_max_same_category)
                        or max_same_category < 0
                        or float(max_same_category) != parsed_max_same_category
                    ):
                        raise ValueError
                except (TypeError, ValueError, OverflowError):
                    max_same_category_raw = maxsc_raw.strip()
                    max_same_category = None
            caps: dict[str, float] = {}
            cap_expressions: dict[str, str] = {}
            for raw_key, raw_value in block.items():
                compact_key = str(raw_key).strip().lower().replace("_", "")
                cap_name = _STATSGROUP_CAP_ALIASES.get(compact_key)
                if cap_name is None:
                    continue
                try:
                    cap_value = float(str(raw_value).strip())
                except (TypeError, ValueError, OverflowError):
                    cap_expressions[cap_name] = str(raw_value).strip()
                    continue
                if cap_name == "max_positions" and math.isfinite(cap_value) and cap_value >= 0:
                    cap_value = float(math.floor(cap_value + 0.5))
                if cap_name == "max_new_positions" and (
                    not math.isfinite(cap_value) or cap_value != int(cap_value)
                ):
                    cap_expressions[cap_name] = str(raw_value).strip()
                    continue
                if not math.isfinite(cap_value) or (
                    cap_name not in _SIGNED_CAPS and cap_value < 0.0
                ):
                    cap_expressions[cap_name] = str(raw_value).strip()
                    continue
                if cap_name.endswith("_exposure") or cap_name in _PERCENT_GROUP_KEYS:
                    cap_value /= 100.0
                caps[cap_name] = cap_value
            unsupported = {
                k: v for k, v in block.items()
                if k.lower().replace("_", "") not in _SUPPORTED_STATSGROUP_SETTINGS | {"maxentries"}
                and not (
                    rest.casefold() == "combined"
                    and k.lower().replace("_", "") == "maxsymexp"
                )
            }
            stats_groups.append(
                RTSStatsGroup(
                    name=rest,
                    members=members,
                    max_same_symbol=max_same_symbol,
                    max_same_category=max_same_category,
                    max_entries=_ci_get(block, "MaxEntries"),
                    caps=caps,
                    max_same_symbol_raw=max_same_symbol_raw,
                    max_same_category_raw=max_same_category_raw,
                    cap_expressions=cap_expressions,
                    budget_raw=(str(_ci_get(block, "Budget")).strip() if _ci_get(block, "Budget") is not None
                                else None),
                    unsupported=unsupported,
                )
            )
            i = j
            continue
        items, i = _read_block_items(lines, i + 1, section=key.lower())
        if key.lower() in _ENSEMBLE_READER_SECTIONS:
            other_items.extend((key.lower(), name, value) for name, value in items
                               if name.casefold() not in {item.casefold() for item in _PATH_FIELDS})

    node_reads: dict[str, tuple[str, str]] = {}
    if nodes:
        from photontest.rts_nodes import rewrite_node_reads

        blocks = [strategy.fields for strategy in strategies] + [item.fields for item in templates] + [template]
        node_reads = rewrite_node_reads(nodes, blocks, (*data, *library, *parameters), source_notes)
    columns, learns, data = _script_columns(data, library, parameters, templates, strategies, stats_groups,
                                            other_items, source_model.strat_data, source_notes)
    strategies = _apply_default_template(strategies, templates, default_template, source_notes)
    strategies, data, data_items, stats_groups, ensembles = _expand_ensembles(
        strategies, templates, data, data_items, library, parameters, stats_groups, other_items, source_notes)
    stats_groups = _expand_group_refs(stats_groups, source_notes)
    offsets = (None if offset_items is None
               else _parse_offsets(offset_items, parameters, ensembles, source_notes))
    return RTSScript(
        data=data,
        data_items=data_items,
        library=library,
        parameters=parameters,
        template=template,
        strategies=strategies,
        stats_groups=stats_groups,
        source_model=source_model,
        source_notes=source_notes,
        templates=templates,
        effective_source=effective_source,
        source_origins=source_origins,
        source_sha256=source_sha256,
        run_mode=mode.casefold(),
        script_name=identity.stem if identity else "",
        authored_import_paths=authored_import_paths,
        ensembles=ensembles,
        offsets=offsets,
        columns=columns,
        learns=learns,
        nodes=nodes,
        node_reads=node_reads,
        node_files=node_files,
    )


_RX_OFFSET_NAME = re.compile(r"m(\d{1,4})", re.I)
_RX_INTEGER = re.compile(r"[+-]?\d+")


def parse_offset_minutes(text: str) -> int | None:
    """``m20`` -> ``-20`` (an offset of 20 minutes before the round close); None when it is not that form."""
    match = _RX_OFFSET_NAME.fullmatch(str(text).strip())
    return None if match is None else -int(match.group(1))


def _parse_offsets(items: list[tuple[str, str]], parameters: Mapping[str, str], ensembles,
                   notes: list[ConfigNote]) -> RTSOffsets:
    """The ``Offsets:`` items: ``Rebalance``, ``Compare`` and ordered ``mNN: Param = number, ..., Weight = w``."""
    from photontest.offset_bars import validate_bar_offset, weights_sum_to_one

    names = {str(name).casefold(): str(name) for name in parameters}
    axes = {str(label).casefold() for ensemble in ensembles for label, _ in ensemble.axes}
    rebalance, compare = "continuous", 0
    members: list[RTSOffset] = []

    def error(key: str, message: str, original: str) -> None:
        notes.append(_source_note("error", "_portfolio.offsets" + (f".{key}" if key else ""), message, original))

    def offset_of(key: str, text: str) -> int | None:
        offset = parse_offset_minutes(text)
        if offset is None:
            error(key, f"{text!r} is not an offset: write mNN, the minutes before the round close (m20)", text)
            return None
        try:
            return validate_bar_offset(offset)
        except ValueError:
            error(key, f"{text}: an offset is m00 or a multiple of 5 minutes up to m1435", text)
            return None

    for key, value in items:
        folded = key.casefold()
        if folded == "rebalance":
            if value.strip().casefold() not in {"continuous", "none"}:
                error(key, "Offsets Rebalance is Continuous or None", value)
            else:
                rebalance = value.strip().casefold()
            continue
        if folded == "compare":
            compare = None if value.strip().casefold() == "none" else offset_of(key, value)
            continue
        offset = offset_of(key, key)
        if offset is None:
            continue
        if any(member.offset == offset for member in members):
            error(key, f"Offset {key} is listed twice", value)
            continue
        params: dict[str, int | float] = {}
        weight = None
        for part in (piece.strip() for piece in value.split(",")):
            if not part:
                continue
            name, equals, text = (piece.strip() for piece in part.partition("="))
            if not equals or not name:
                error(key, f"An offset item is Parameter = number pairs: {part!r}", value)
                continue
            try:
                number = int(text) if _RX_INTEGER.fullmatch(text) else float(text)
            except ValueError:
                number = None
            if number is None or not math.isfinite(number):
                error(key, f"Offset {key}: {name} needs a number, not {text!r}", value)
                continue
            if name.casefold() == "weight":
                if number <= 0:
                    error(key, f"Offset {key}: Weight must be positive", value)
                else:
                    weight = float(number)
            elif name.casefold() not in names:
                error(key, f"Offset {key}: {name!r} is not a Parameters name; an offset changes Parameters only",
                      value)
            elif name.casefold() in axes:
                error(key, f"Offset {key}: {name!r} is an Ensemble axis; an offset cannot change it", value)
            elif names[name.casefold()] in params:
                error(key, f"Offset {key}: {name} is given twice", value)
            else:
                params[names[name.casefold()]] = number
        members.append(RTSOffset(offset=offset, params=params, weight=weight))
    if not members:
        error("", "An Offsets section needs at least one offset line (mNN: ...)", "")
    given = [member.weight is not None for member in members]
    if any(given) and not all(given):
        error("", "Give a Weight to every offset or to none (equal weights)", "")
    elif members and all(given) and not weights_sum_to_one([member.weight for member in members]):
        error("", f"Offset weights add up to {sum(member.weight for member in members):.12g}, not 1", "")
    return RTSOffsets(members=tuple(members), rebalance=rebalance, compare=compare)


def _read_rts_text(path: Path, encoding: str = "utf-8") -> tuple[str, bool]:
    """RealTest scripts are UTF-8 or Windows ANSI (cp1252); True when read as cp1252."""
    data = path.read_bytes()
    try:
        return data.decode(encoding), False
    except UnicodeDecodeError:
        return data.decode("cp1252"), True


def parse_rts_file(path: str | Path, *, mode: str = "test",
                   path_context: dict[str, str] | None = None,
                   _file_bindings: dict[str, str | Path] | None = None) -> RTSScript:
    p = Path(path)
    text, ansi = _read_rts_text(p)
    script = parse_rts_text(text, mode=mode, source_path=p, path_context=path_context,
                            _file_bindings=_file_bindings)
    if ansi:
        script.source_notes.append(_source_note(
            "info", "_portfolio.source", "Script is not UTF-8; read as Windows-1252 (cp1252)", str(p)))
    return script


class _TemplateResolutionError(ValueError):
    pass


def _strategy_field_items(items: list[tuple[str, str]]) -> dict[str, str]:
    """The fields of a Strategy, Benchmark, Template or StatsGroup block: ``Using`` lines join in their order. A field
    written twice is refused (``_uncounted_line_notes``); its first line stays for the other checks."""
    fields: dict[str, str] = {}
    names: dict[str, str] = {}
    for key, value in items:
        name = names.setdefault(key.casefold(), key)
        if name not in fields:
            fields[name] = value
        elif name.casefold() == "using":
            fields[name] = ", ".join(part for part in (fields[name], value) if part)
    return fields


def _normalized_field_block(
    fields: dict[str, str],
    *,
    path: str,
    notes: list[ConfigNote],
) -> dict[str, str]:
    """Return one case-insensitive field mapping with the authored last value."""
    normalized: dict[str, str] = {}
    keys_by_fold: dict[str, str] = {}
    for raw_key, value in fields.items():
        key = str(raw_key).strip()
        folded = key.casefold()
        prior = keys_by_fold.get(folded)
        if prior is not None and prior != key:
            notes.append(
                _source_note(
                    "error",
                    f"{path}.{key}",
                    f"Case-insensitive field collision between {prior!r} and {key!r}; "
                    f"using the later authored value for deterministic diagnostics",
                    f"{prior}, {key}",
                )
            )
            normalized.pop(prior, None)
        keys_by_fold[folded] = key
        normalized[key] = value
    return normalized


def _overlay_fields(base: dict[str, str], child: dict[str, str]) -> dict[str, str]:
    """Overlay fields case-insensitively so a child leaves one effective key."""
    out = dict(base)
    keys_by_fold = {key.casefold(): key for key in out}
    for key, value in child.items():
        folded = key.casefold()
        prior = keys_by_fold.get(folded)
        if prior is not None:
            out.pop(prior, None)
        out[key] = value
        keys_by_fold[folded] = key
    return out


def _without_using(fields: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    using = _ci_get(fields, "Using")
    local = {
        key: value for key, value in fields.items() if key.casefold() != "using"
    }
    targets = [part.strip() for part in str(using or "").split(",") if part.strip()]
    return local, targets


def _resolve_effective_strategies(
    script: RTSScript,
    notes: list[ConfigNote],
    *,
    lower: bool = True,
) -> list[RTSStrategy]:
    """Resolve every named template chain once for all importer consumers.

    Then (``lower``) the B27 shorthand on the merged items (``Symbols``, ``Filter``) and the Ensemble Quantity
    split (B26). ``lower=False`` returns the plain template overlay (the Ensemble expansion reads it).
    """
    registry: dict[str, RTSNamedTemplate] = {}
    for template in script.templates:
        name = template.name.strip()
        folded = name.casefold()
        if not name:
            notes.append(
                _source_note(
                    "error",
                    "_portfolio.templates",
                    "Template names must be non-empty",
                    "Template:",
                )
            )
            continue
        if folded in registry:
            prior = registry[folded].name
            notes.append(
                _source_note(
                    "error",
                    f"_portfolio.templates.{name}",
                    f"Duplicate case-insensitive template name {name!r}; "
                    f"first declared as {prior!r}",
                    name,
                )
            )
            continue
        registry[folded] = RTSNamedTemplate(
            name=name,
            fields=_normalized_field_block(
                template.fields,
                path=f"_portfolio.templates.{name}",
                notes=notes,
            ),
        )

    cache: dict[str, dict[str, str]] = {}

    def resolve(name: str, stack: list[str]) -> dict[str, str]:
        folded = name.casefold()
        template = registry.get(folded)
        if template is None:
            raise _TemplateResolutionError(f"Using references unknown template {name!r}")
        if folded in stack:
            start = stack.index(folded)
            cycle = [registry[item].name for item in stack[start:]] + [template.name]
            raise _TemplateResolutionError(
                "Circular template inheritance: " + " -> ".join(cycle)
            )
        if folded in cache:
            return dict(cache[folded])
        local, targets = _without_using(template.fields)
        effective: dict[str, str] = {}
        for target in reversed(targets):
            effective = _overlay_fields(
                effective,
                resolve(target, [*stack, folded]),
            )
        effective = _overlay_fields(effective, local)
        cache[folded] = effective
        return dict(effective)

    # Validate every named definition, including one not selected by a strategy.
    for folded, template in registry.items():
        try:
            resolve(template.name, [])
        except _TemplateResolutionError as exc:
            notes.append(
                _source_note(
                    "error",
                    f"_portfolio.templates.{template.name}.Using",
                    str(exc),
                    str(_ci_get(template.fields, "Using") or ""),
                )
            )

    resolved: list[RTSStrategy] = []
    refused_blocks: set[str] = set()
    for strategy in script.strategies:
        local_fields = _normalized_field_block(
            strategy.fields,
            path=strategy.name,
            notes=notes,
        )
        local, targets = _without_using(local_fields)
        effective: dict[str, str] = {}
        try:
            for target in reversed(targets):
                effective = _overlay_fields(effective, resolve(target, []))
        except _TemplateResolutionError as exc:
            notes.append(
                _source_note(
                    "error",
                    f"{strategy.name}.Using",
                    str(exc),
                    str(_ci_get(local_fields, "Using") or ""),
                )
            )
            effective = {}
        merged = RTSStrategy(name=strategy.name, fields=_overlay_fields(effective, local),
                             is_benchmark=strategy.is_benchmark, ensemble=strategy.ensemble)
        if lower:
            if _ci_get(merged.fields, "Weights") is not None:
                from photontest.rts_nodes import lower_weights

                merged = lower_weights(merged, script.nodes, notes)
            merged = _split_ensemble_quantity(_lower_effective_shorthand(merged, notes), notes, refused_blocks)
        resolved.append(merged)
    return resolved


def _apply_default_template(strategies: list[RTSStrategy], templates: list[RTSNamedTemplate], default: str | None,
                            notes: list[ConfigNote]) -> list[RTSStrategy]:
    """``Default: Base`` (B27, a PhotonTest shorthand): every Strategy and Benchmark without ``Using`` uses ``Base``.

    Runs at parse end, so every consumer sees an ordinary ``Using: Base``. Without a Default line the input list is
    returned unchanged.
    """
    if default is None:
        return strategies
    template = next((item.name for item in templates if item.name.casefold() == default.casefold()), None)
    if template is None:
        notes.append(_source_note("error", f"_portfolio.default.{default}",
                                  f"Default: there is no Template named {default!r}", default))
        return strategies
    return [strategy if _ci_get(strategy.fields, "Using") is not None
            else replace(strategy, fields={"Using": template, **strategy.fields}) for strategy in strategies]


def _lower_hold(fields: dict[str, str], *, path: str, notes: list[ConfigNote]) -> dict[str, str]:
    """``Hold:`` (B27, a PhotonTest shorthand) on one block's own fields, before any template overlay.

    ``Hold: While X`` becomes ``EntrySetup: X`` and ``ExitRule: not (X)``; ``Hold: Overnight`` becomes
    ``ExitRule: 1`` and ``ExitTime: NextOpen``. The new fields take Hold's place, so a strategy's Hold overrides a
    template's exit the usual way. A block that also sets a field Hold writes is refused. Without Hold the input
    mapping is returned unchanged.
    """
    key = next((name for name in fields if name.casefold() == "hold"), None)
    if key is None:
        return fields
    value = str(fields[key]).strip()
    match = re.fullmatch(r"while\s+(.+)", value, re.I | re.S)
    if match is not None:
        condition = match.group(1).strip()
        written = {"EntrySetup": condition, "ExitRule": f"not ({condition})"}
        form = "Hold: While"
    elif value.casefold() == "overnight":
        written = {"ExitRule": "1", "ExitTime": "NextOpen"}
        form = "Hold: Overnight"
    else:
        notes.append(_source_note("error", f"{path}.{key}",
                                  f"Hold must be 'While <condition>' or 'Overnight', not {value!r}", value))
        return {name: text for name, text in fields.items() if name != key}
    present = {name.casefold() for name in fields}
    clashes = [name for name in written if name.casefold() in present]
    for name in clashes:
        notes.append(_source_note("error", f"{path}.{key}",
                                  f"{form} also writes {name}; remove {name} or Hold from this block", value))
    out: dict[str, str] = {}
    for name, text in fields.items():
        if name == key:
            out.update({field: text for field, text in written.items() if field not in clashes})
        else:
            out[name] = text
    return out


_SYMBOL_WEIGHT = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)")


def _single_factor_sizing_problems(fields: dict[str, str], what: str, *, bases: bool = True) -> list[str]:
    """Why one factor on ``Quantity`` would not scale a strategy's size (Budget, Ensemble, Symbols weights)."""
    problems = []
    if bases:
        for key in ("StartPercent", "Allocation"):
            if _ci_get(fields, key) is not None:
                problems.append(f"sets {key}; {what} and {key} would be two sizing bases")
    if _ci_get(fields, "QtyFinal") is not None:
        problems.append(f"sets QtyFinal, which {what} would not scale")
    for key in ("ExitQty", "ExitLimitQty", "ExitStopQty"):
        if _ci_get(fields, key) is not None:
            problems.append(f"sets {key}, an absolute share count that {what} would not scale")
    if _ci_get(fields, "Quantity") is None:
        problems.append("has no explicit Quantity to scale")
    return problems


def _lower_effective_shorthand(strategy: RTSStrategy, notes: list[ConfigNote]) -> RTSStrategy:
    """``Symbols:`` and ``Filter:`` (B27, PhotonTest shorthand) on a strategy's template-merged fields.

    Order: Symbols, then Filter. ``Symbols: QQQ 2, SPY 1`` puts ``InSet(Symbol, $QQQ, $SPY) and (E)`` in the
    EntrySetup (``Symbol = $SPY and (E)`` for one symbol) and, with weights, makes Quantity
    ``(q) * IF(Symbol = $QQQ, 2 / 3, 1 / 3)``. ``Filter: F`` makes the EntrySetup ``(F) and (E)``. Each key is
    removed from the fields. Without either key the strategy is returned unchanged.
    """
    fields = strategy.fields
    symbols_key = next((name for name in fields if name.casefold() == "symbols"), None)
    filter_key = next((name for name in fields if name.casefold() == "filter"), None)
    if symbols_key is None and filter_key is None:
        return strategy
    fields = {name: text for name, text in fields.items() if name not in (symbols_key, filter_key)}
    entry_key = next((name for name in fields if name.casefold() == "entrysetup"), None)

    def refuse(key: str, message: str) -> None:
        notes.append(_source_note("error", f"{strategy.name}.{key}", f"Strategy '{strategy.name}' {key}: {message}",
                                  str(strategy.fields[key])))

    if symbols_key is not None:
        raw = str(strategy.fields[symbols_key]).strip()
        items = [part.split() for part in raw.split(",")]
        symbols: list[str] = []
        weights: list[str] = []
        problems = []
        for item in items:
            if not item or len(item) > 2:
                problems.append(f"each item is a symbol and an optional weight, not {' '.join(item)!r}")
                continue
            symbol = item[0].lstrip("$")
            first = next((known for known in symbols if known.casefold() == symbol.casefold()), None)
            if first is not None:
                problems.append(f"lists {first} twice")
                continue
            symbols.append(symbol)
            if len(item) == 2:
                weights.append(item[1])
                if not _SYMBOL_WEIGHT.fullmatch(item[1]) or Decimal(item[1]) <= 0:
                    problems.append(f"the weight for {symbol} must be a number above 0, not {item[1]!r}")
        if weights and len(weights) != len(symbols):
            problems.append("give every symbol a weight or none")
        # a target (DynamicSizing) strategy has no EntrySetup: its Symbols become the strategy's symbol scope
        target = _parse_bool_or_none(_ci_get(fields, "DynamicSizing")) is True
        if entry_key is None and not target:
            problems.append("Symbols needs an EntrySetup to add the symbols to")
        if weights and not problems:
            problems.extend(_single_factor_sizing_problems(fields, "Symbols weights", bases=False))
        for problem in problems:
            refuse(symbols_key, problem)
        if not problems:
            literals = [f"${symbol}" for symbol in symbols]
            gate = (f"Symbol = {literals[0]}" if len(literals) == 1
                    else f"InSet(Symbol, {', '.join(literals)})")
            if target:
                fields[symbols_key] = ", ".join(symbols)
            else:
                fields[entry_key] = f"{gate} and ({str(fields[entry_key]).strip()})"
            if weights:
                total = sum(map(Decimal, weights))
                parts = [weight if total == 1 else f"{weight} / {format(total.normalize(), 'f')}"
                         for weight in weights]
                weight = parts[-1]
                for literal, part in zip(reversed(literals[:-1]), reversed(parts[:-1])):
                    weight = f"IF(Symbol = {literal}, {part}, {weight})"
                quantity_key = next(name for name in fields if name.casefold() == "quantity")
                fields[quantity_key] = f"({str(fields[quantity_key]).strip()}) * {weight}"
    if filter_key is not None:
        if entry_key is None:
            refuse(filter_key, "Filter needs an EntrySetup to filter")
        else:
            fields[entry_key] = f"({str(strategy.fields[filter_key]).strip()}) and ({str(fields[entry_key]).strip()})"
    return replace(strategy, fields=fields)


# -- Ensemble (B26) ---------------------------------------------------------------------------------------------

_ENSEMBLE_CALL = re.compile(r"(?<![\w.$?@#])Ensemble\s*\(", re.I)
_ENSEMBLE_TOKEN = re.compile(r"(?<![\w.$?@#])[A-Za-z_][A-Za-z0-9_.]*(?![\w.])")
_ENSEMBLE_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)")
_QUOTED_TEXT = re.compile(r"\"[^\"]*\"|'[^']*'")
_ENSEMBLE_READER_SECTIONS = {"settings", "testsettings", "scansettings", "optimizesettings", "ordersettings",
                             "results", "charts", "graphs", "testscan", "scan"}
ENSEMBLE_COPY_LIMIT = 50


@dataclass(frozen=True)
class RTSEnsembleCopy:
    """One copy of an ``Ensemble`` block (B26): its block, the value of each axis and the number of copies."""
    block: str
    axes: tuple[tuple[str, str], ...]
    count: int


@dataclass(frozen=True)
class RTSEnsemble:
    """An expanded ``Ensemble`` block: its axes, its copies and the Data copies they read (for -check and reports)."""
    block: str
    axes: tuple[tuple[str, tuple[str, ...]], ...]
    copies: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    data: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...]  # (Data copy, Data item, axis values)


def _other_item_path(section: str, key: str) -> str:
    return f"_portfolio.settings.{section}.{key}" if "settings" in section else f"_portfolio.{section}.{key}"


def _masked(text: str) -> str:
    return _QUOTED_TEXT.sub(lambda match: " " * len(match.group(0)), text)


def ensemble_calls(text: str) -> list[tuple[int, int, str, list[str]]]:
    """``(start, end, key, arguments)`` of each inline ``Ensemble(...)`` call outside quoted text.

    The key is the call with whitespace removed and the keyword case-folded: identical text is one axis.
    """
    masked = _masked(str(text))
    out = []
    for match in _ENSEMBLE_CALL.finditer(masked):
        opening = masked.index("(", match.start())
        depth, end = 0, len(masked)
        for position in range(opening, len(masked)):
            depth += {"(": 1, ")": -1}.get(masked[position], 0)
            if depth == 0:
                end = position + 1
                break
        arguments = [part.strip() for part in str(text)[opening + 1:end - 1].split(",")]
        key = "ensemble(" + ",".join(re.sub(r"\s+", "", part) for part in arguments) + ")"
        out.append((match.start(), end, key, arguments))
    return out


def _ensemble_events(text: str) -> list[tuple[int, int, str, Any]]:
    """Inline calls and plain name tokens (never a callable, never inside quotes or a call), in text order."""
    text = str(text)
    calls = ensemble_calls(text)
    masked = _masked(text)
    events: list[tuple[int, int, str, Any]] = [(start, end, "call", key) for start, end, key, _ in calls]
    for match in _ENSEMBLE_TOKEN.finditer(masked):
        if any(start <= match.start() < end for start, end, _, _ in calls):
            continue
        if masked[match.end():].lstrip().startswith("("):
            continue
        events.append((match.start(), match.end(), "name", match.group(0).casefold()))
    return sorted(events)


def _ensemble_rewrite(text: str, calls: Mapping[str, str], names: Mapping[str, str]) -> str:
    """``text`` with inline calls and name tokens replaced (keys: call key or case-folded name)."""
    text = str(text)
    edits = [(start, end, calls[payload] if kind == "call" else names[payload])
             for start, end, kind, payload in _ensemble_events(text)
             if (calls if kind == "call" else names).get(payload) is not None]
    for start, end, value in reversed(edits):
        text = text[:start] + value + text[end:]
    return text


def _ensemble_value_text(value: str) -> str:
    return f"({value})" if value.startswith("-") else value


def _ensemble_name_part(label: str | None, value: str) -> str:
    part = value.lstrip("+").replace("-", "m")
    return f"{label}{part}" if label is not None else part


def _expand_ensembles(strategies: list[RTSStrategy], templates: list[RTSNamedTemplate], data: dict[str, str],
                      data_items: list[tuple[str, str]], library: dict[str, str], parameters: dict[str, str],
                      stats_groups: list[RTSStatsGroup], other_items: list[tuple[str, str, str]],
                      notes: list[ConfigNote]):
    """``Ensemble`` (B26, a PhotonTest shorthand): one strategy block becomes one strategy per combination.

    Axes are Parameters named on an ``Ensemble: N, Cut`` line, or inline ``Ensemble(a, b, ...)`` calls (identical
    call text is one axis). Copies are named ``block__N2_Cut10`` (named) or ``block__2_10`` (inline); each copy has
    the values written in, and its Quantity is divided by the number of copies after its templates are merged
    (``_resolve_effective_strategies``). A Data item that depends on an axis is replaced by one copy per value
    (``Pick__5``) at its own position, and every strategy that reads it fans out over that axis. Each StatsGroup
    naming the block lists the copies instead, and a StatsGroup named after the block holds them. An axis with one
    value is no axis: a block whose axes all have one value stays the plain strategy. Runs at parse end, before
    ``Using: @Group`` expansion. Without Ensemble the inputs are returned unchanged.
    """
    unchanged = (strategies, data, data_items, stats_groups, ())
    if any(name.casefold() == "ensemble" for name in (*library, *data)):
        return unchanged  # the script defines its own Ensemble item
    named_keys = {strategy.name: key for strategy in strategies for key in strategy.fields
                  if key.casefold() == "ensemble"}
    trading = [strategy for strategy in strategies if not strategy.is_benchmark]
    if not named_keys and not any(ensemble_calls(value) for strategy in strategies for value in strategy.fields.values()) \
            and not any(ensemble_calls(value) for _, value in data_items) \
            and not any(ensemble_calls(value) for template in templates for value in template.fields.values()) \
            and not any(ensemble_calls(value) for value in (*library.values(), *parameters.values())) \
            and not any(ensemble_calls(value) for _, _, value in other_items):
        return unchanged
    failed = []

    def refuse(path: str, message: str, original: str) -> None:
        notes.append(_source_note("error", path, message, str(original)))
        failed.append(path)

    # Where Ensemble may not be written.
    places = [(f"_portfolio.templates.{template.name}.{key}", "a Template", key, value)
              for template in templates for key, value in template.fields.items()]
    places += [(f"{strategy.name}.{key}", "a Benchmark", key, value)
               for strategy in strategies if strategy.is_benchmark for key, value in strategy.fields.items()]
    places += [(f"_portfolio.library.{name}", "a Library item", None, value) for name, value in library.items()]
    places += [(f"_portfolio.parameters.{name}", "a Parameters value", None, value) for name, value in parameters.items()]
    for group in stats_groups:
        values = {"Using": ", ".join(group.members), **group.cap_expressions, "MaxEntries": group.max_entries or "",
                  "Budget": group.budget_raw or "", **group.unsupported}
        places += [(f"_portfolio.statsgroup.{group.name}.{key}", "a StatsGroup", None, value)
                   for key, value in values.items()]
    places += [(_other_item_path(section, key), "Settings" if "settings" in section else f"the {section} section",
                None, value) for section, key, value in other_items]
    for path, where, key, value in places:
        if (key is not None and key.casefold() == "ensemble") or ensemble_calls(value):
            refuse(path, f"Ensemble is not allowed in {where}; it belongs in a Strategy (or a Data item it reads)",
                   value)
    if failed:
        return unchanged

    params_ci = {name.casefold(): name for name in parameters}
    data_ci = {name.casefold(): name for name in data if name.casefold() not in _DATA_CONTROLS}
    axes: dict[Any, tuple[str | None, str, tuple[str, ...]]] = {}  # key -> (name label, display label, values)
    block_named: dict[str, list[Any]] = {}

    def distinct(values: list[str]) -> bool:
        seen = set()
        for value in values:
            marker = Decimal(value) if _ENSEMBLE_NUMBER.fullmatch(value) else value.casefold()
            if marker in seen:
                return False
            seen.add(marker)
        return True

    for strategy in trading:
        key = named_keys.get(strategy.name)
        if key is None:
            continue
        listed = [part.strip() for part in str(strategy.fields[key]).split(",") if part.strip()]
        path = f"{strategy.name}.{key}"
        if not listed:
            refuse(path, "Ensemble: name one or more Parameters, for example Ensemble: N, Cut", strategy.fields[key])
        keys = []
        for name in listed:
            param = params_ci.get(name.casefold())
            if param is None:
                refuse(path, f"Ensemble: {name!r} is not a Parameters name", strategy.fields[key])
                continue
            raw = str(parameters[param])
            if re.search(r"\{x\}", raw, re.I):
                refuse(path, f"Ensemble axis {param} is also an -optimize axis ({{x}} in its Parameters line); "
                             f"remove {{x}} or take {param} out of Ensemble", raw)
                continue
            if re.search(r"\bdef\b", raw, re.I):
                refuse(path, f"Ensemble axis {param}: 'def' picks one value, an Ensemble uses them all; remove def", raw)
                continue
            try:
                values = [str(value) for value in _parse_rt_parameter_values(raw)[0]]
            except ValueError as exc:
                refuse(path, f"Ensemble axis {param}: {exc}", raw)
                continue
            if not distinct(values):
                refuse(path, f"Ensemble axis {param} lists a value twice: {raw}", raw)
                continue
            axis = ("named", param.casefold())
            if axis in keys:
                refuse(path, f"Ensemble lists {param} twice", strategy.fields[key])
                continue
            axes[axis] = (param, param, tuple(values))
            keys.append(axis)
        block_named[strategy.name] = keys

    def inline_axes(path: str, value: str) -> None:
        for _, _, key, arguments in ensemble_calls(value):
            if key in axes:
                continue
            if not all(arguments):
                refuse(path, "Ensemble() needs values, for example Ensemble(10, 15, 20)", value)
                continue
            bad = [argument for argument in arguments
                   if not _ENSEMBLE_NUMBER.fullmatch(argument) and argument.casefold() not in params_ci]
            if bad:
                refuse(path, f"Ensemble() values must be numbers or Parameters names, not {bad[0]!r}", value)
                continue
            if not distinct(arguments):
                refuse(path, f"Ensemble() lists a value twice: {value}", value)
                continue
            axes[key] = (None, "Ensemble(" + ", ".join(arguments) + ")", tuple(arguments))

    for strategy in trading:
        for key, value in strategy.fields.items():
            if key.casefold() not in {"ensemble", "using"}:
                inline_axes(f"{strategy.name}.{key}", value)
    for name, value in data_items:
        if name.casefold() not in _DATA_CONTROLS:
            inline_axes(f"_portfolio.data.{name}", value)
    if failed:
        return unchanged
    multi = {key for key, (_, _, values) in axes.items() if len(values) > 1}
    single_calls = {key: _ensemble_value_text(values[0]) for key, (label, _, values) in axes.items()
                    if label is None and len(values) == 1}
    named_multi = {key[1]: key for key in multi if isinstance(key, tuple)}

    # Axes of each Data item: its own calls and named axes, and those of the Data items it reads, in text order.
    data_axes: dict[str, list[Any]] = {}

    def axes_of(name: str, stack: tuple[str, ...] = ()) -> list[Any]:
        folded = name.casefold()
        if folded in data_axes:
            return data_axes[folded]
        out: list[Any] = []
        if folded not in stack:
            for _, _, kind, payload in _ensemble_events(data[data_ci[folded]]):
                if kind == "call" and payload in multi:
                    found = [payload]
                elif kind == "name" and payload in named_multi:
                    found = [named_multi[payload]]
                elif kind == "name" and payload in data_ci:
                    found = axes_of(payload, stack + (folded,))
                else:
                    found = []
                out.extend(axis for axis in found if axis not in out)
        data_axes[folded] = out
        return out

    for name in data_ci:
        axes_of(name)
    fanned = {name for name, found in data_axes.items() if found}

    # Readers: strategies by their template-merged fields; anything else may not read an axis.
    effective = {strategy.name: strategy.fields for strategy in _resolve_effective_strategies(
        _EnsembleScript(templates, strategies), [], lower=False)}
    readers = [(f"_portfolio.library.{name}", "Library item", value) for name, value in library.items()]
    readers += [(f"_portfolio.parameters.{name}", "Parameters value", value) for name, value in parameters.items()]
    readers += [(f"{strategy.name}.{key}", "Benchmark", value) for strategy in strategies if strategy.is_benchmark
                for key, value in effective[strategy.name].items()]
    for group in stats_groups:
        values = {**group.cap_expressions, "MaxEntries": group.max_entries or "", **group.unsupported}
        readers += [(f"_portfolio.statsgroup.{group.name}.{key}", "StatsGroup", value) for key, value in values.items()]
    readers += [(_other_item_path(section, key), "Settings" if "settings" in section else f"{section} section", value)
                for section, key, value in other_items]
    for path, what, value in readers:
        for _, _, kind, payload in _ensemble_events(value):
            if kind == "name" and payload in named_multi:
                refuse(path, f"Parameter {axes[named_multi[payload]][0]} is an Ensemble axis; a {what} may not read it",
                       value)
            elif kind == "name" and payload in fanned:
                refuse(path, f"Data {data_ci[payload]} depends on an Ensemble axis; a {what} may not read it", value)
    if failed:
        return unchanged

    def inherited_of(strategy: RTSStrategy) -> dict[str, str]:
        local = {key.casefold() for key in strategy.fields}
        return {key: value for key, value in effective[strategy.name].items()
                if key.casefold() not in local and key.casefold() != "using"}

    # Each strategy's axes: named ones in Ensemble: order, then one left-to-right walk over its own items and then
    # its inherited ones, where a Data item read contributes its axes at the place it is read.
    plans: dict[str, list[Any]] = {}
    for strategy in trading:
        listed = block_named.get(strategy.name, [])
        own = [axis for axis in listed if axis in multi]
        walk = [(key, value) for key, value in strategy.fields.items() if key.casefold() not in {"ensemble", "using"}]
        for key, value in [*walk, *inherited_of(strategy).items()]:
            for _, _, kind, payload in _ensemble_events(value):
                if kind == "call" and payload in multi and payload not in own:
                    own.append(payload)
                elif kind == "name" and payload in named_multi and named_multi[payload] not in listed:
                    refuse(f"{strategy.name}.{key}", f"Parameter {axes[named_multi[payload]][0]} is an Ensemble axis "
                           f"of another block; list it on this strategy's Ensemble: line to use it here", value)
                elif kind == "name" and payload in fanned:
                    for axis in data_axes[payload]:
                        if isinstance(axis, tuple) and axis not in listed:
                            refuse(f"{strategy.name}.{key}", f"Data {data_ci[payload]} depends on Ensemble axis "
                                   f"{axes[axis][0]}; list it on this strategy's Ensemble: line to read it", value)
                        elif axis not in own:
                            own.append(axis)
        if own or strategy.name in named_keys or any(
                ensemble_calls(value) for value in strategy.fields.values()):
            plans[strategy.name] = own
    if failed:
        return unchanged

    taken = {name.casefold() for name in (*[s.name for s in strategies], *data_ci.values(), *library, *parameters,
                                           *[group.name for group in stats_groups],
                                           *[template.name for template in templates])}

    def combos(keys: list[Any]) -> list[tuple[tuple[Any, str], ...]]:
        from itertools import product
        return [tuple(zip(keys, values)) for values in product(*(axes[key][2] for key in keys))]

    def part(key: Any, value: str) -> str:
        return _ensemble_name_part(axes[key][0], value)

    def data_copy(name: str, combo: Mapping[Any, str]) -> str:
        keys = data_axes[name.casefold()]
        return f"{data_ci[name.casefold()]}__" + "_".join(part(key, combo[key]) for key in keys)

    def rewrite(text: str, combo: Mapping[Any, str]) -> str:
        calls = {**single_calls, **{key: _ensemble_value_text(value) for key, value in combo.items()
                                    if not isinstance(key, tuple)}}
        names = {key[1]: _ensemble_value_text(value) for key, value in combo.items() if isinstance(key, tuple)}
        names.update({name: data_copy(name, combo) for name in fanned
                      if set(data_axes[name]) <= set(combo)})
        return _ensemble_rewrite(text, calls, names)

    # Data copies, each at its item's authored position.
    new_items: list[tuple[str, str]] = []
    data_copies: dict[str, list[tuple[str, tuple[tuple[str, str], ...]]]] = {}
    for name, value in data_items:
        folded = name.casefold()
        if folded in _DATA_CONTROLS or folded not in fanned:
            new_items.append((name, _ensemble_rewrite(value, single_calls, {}) if folded not in _DATA_CONTROLS
                              else value))
            continue
        for combo in combos(data_axes[folded]):
            copy = data_copy(name, dict(combo))
            if copy.casefold() in taken:
                refuse(f"_portfolio.data.{name}", f"Data copy name {copy} is already used in this script", value)
            taken.add(copy.casefold())
            data_copies.setdefault(folded, []).append(
                (copy, tuple((axes[key][1], text) for key, text in combo)))
            new_items.append((copy, rewrite(value, dict(combo))))
    texts = dict(new_items)
    new_data = {}
    for name, value in data.items():
        folded = name.casefold()
        if folded in fanned:
            new_data.update((copy, texts[copy]) for copy, _ in data_copies[folded])
        elif folded in _DATA_CONTROLS:
            new_data[name] = value
        else:
            new_data[name] = _ensemble_rewrite(value, single_calls, {})

    out: list[RTSStrategy] = []
    summaries: list[RTSEnsemble] = []
    copies_of: dict[str, list[str]] = {}
    for strategy in strategies:
        plan = plans.get(strategy.name)
        if plan is None:
            out.append(strategy)
            continue
        local = {key: value for key, value in strategy.fields.items() if key.casefold() != "ensemble"}
        if not plan:  # every axis has one value: the plain strategy
            out.append(replace(strategy, fields={key: _ensemble_rewrite(value, single_calls, {})
                                                 if key.casefold() != "using" else value
                                                 for key, value in local.items()}))
            copies_of[strategy.name.casefold()] = [strategy.name]
            continue
        made = combos(plan)
        if len(made) > ENSEMBLE_COPY_LIMIT:
            refuse(f"{strategy.name}.{named_keys.get(strategy.name, 'name')}",
                   f"{strategy.name} makes {len(made)} copies; the limit is {ENSEMBLE_COPY_LIMIT}", strategy.name)
            continue
        names = []
        copies = []
        read_data = []
        inherited = inherited_of(strategy)
        for combo in made:
            values = dict(combo)
            name = f"{strategy.name}__" + "_".join(part(key, value) for key, value in combo)
            if name.casefold() in taken:
                refuse(f"{strategy.name}.name", f"Ensemble copy name {name} is already used in this script", name)
            taken.add(name.casefold())
            fields = {key: value if key.casefold() == "using" else rewrite(value, values) for key, value in local.items()}
            fields.update((key, rewrite(value, values)) for key, value in inherited.items()
                          if rewrite(value, values) != value)
            axis_values = tuple((axes[key][1], value) for key, value in combo)
            out.append(RTSStrategy(name=name, fields=fields, is_benchmark=False,
                                   ensemble=RTSEnsembleCopy(strategy.name, axis_values, len(made))))
            names.append(name)
            copies.append((name, axis_values))
        for key in [*local.values(), *inherited.values()]:
            for _, _, kind, payload in _ensemble_events(key):
                if kind == "name" and payload in fanned and payload not in read_data:
                    read_data.append(payload)
        copies_of[strategy.name.casefold()] = names
        summaries.append(RTSEnsemble(
            block=strategy.name, axes=tuple((axes[key][1], axes[key][2]) for key in plan), copies=tuple(copies),
            data=tuple((copy, data_ci[item], values) for item in read_data for copy, values in data_copies[item])))

    groups = []
    for group in stats_groups:
        if group.name.casefold() in copies_of and len(copies_of[group.name.casefold()]) > 1:
            refuse(f"_portfolio.statsgroup.{group.name}", f"StatsGroup '{group.name}' has the name of an Ensemble "
                   "block; the block's copies form a StatsGroup of that name, so rename this one", group.name)
        members = []
        for member in group.members:
            base = member[1:].strip() if member.startswith("@") else member
            members.extend(copies_of.get(base.casefold(), [member]))
        groups.append(group if members == group.members else replace(group, members=members))
    groups += [RTSStatsGroup(name=summary.block, members=[name for name, _ in summary.copies]) for summary in summaries]
    if failed:
        return unchanged
    return out, new_data, new_items, groups, tuple(summaries)


@dataclass(frozen=True)
class _EnsembleScript:
    templates: list[RTSNamedTemplate]
    strategies: list[RTSStrategy]


def _split_ensemble_quantity(strategy: RTSStrategy, notes: list[ConfigNote], refused: set[str]) -> RTSStrategy:
    """An Ensemble copy's merged Quantity ``q`` becomes ``(q) / n`` (B26); sizes one factor cannot split are refused."""
    copy = strategy.ensemble
    if copy is None or copy.count <= 1:
        return strategy
    problems = _single_factor_sizing_problems(strategy.fields, "Ensemble")
    if problems:
        if copy.block.casefold() not in refused:
            refused.add(copy.block.casefold())
            notes.extend(_source_note("error", f"{strategy.name}.Ensemble", f"Ensemble block '{copy.block}' {problem}",
                                      str(_ci_get(strategy.fields, "Quantity") or "")) for problem in problems)
        return strategy
    key = next(key for key in strategy.fields if key.casefold() == "quantity")
    return replace(strategy, fields={**strategy.fields, key: f"({str(strategy.fields[key]).strip()}) / {copy.count}"})


def _expand_group_refs(groups: list[RTSStatsGroup], notes: list[ConfigNote]) -> list[RTSStatsGroup]:
    """StatsGroup ``Using: @Group`` (B3, a PhotonTest extension): each reference becomes that group's members.

    Runs at parse end, so Budget, caps, ``alone()`` and conversion see plain strategy names. Only membership is
    copied: the referenced group's caps and Budget stay with it. References may nest; a group with a reference
    lists each strategy once (first place kept). Unknown groups, ``@Combined``, cycles and groups without
    members are import errors. Groups without references are returned unchanged.
    """
    if not any(member.startswith("@") for group in groups for member in group.members):
        return groups
    by_fold = {group.name.casefold(): group for group in groups}
    expanded: dict[str, list[str]] = {}

    def members_of(group: RTSStatsGroup, stack: tuple[str, ...]) -> list[str]:
        key = group.name.casefold()
        if key in expanded:
            return expanded[key]
        if not any(member.startswith("@") for member in group.members):
            return group.members

        def refuse(message: str) -> None:
            notes.append(_source_note("error", f"statsgroup.{group.name}.Using",
                                      f"StatsGroup '{group.name}' Using {message}", ", ".join(group.members)))

        out: list[str] = []
        for member in group.members:
            if not member.startswith("@"):
                out.append(member)
                continue
            ref = member[1:].strip()
            target = by_fold.get(ref.casefold())
            if ref.casefold() == "combined":
                refuse(f"{member}: @Combined is not allowed; Combined is the whole book")
            elif target is None:
                refuse(f"{member}: no StatsGroup named {ref!r}")
            elif target.name.casefold() in stack:
                path = " -> ".join([by_fold[name].name for name in stack[stack.index(target.name.casefold()):]]
                                   + [target.name])
                refuse(f"{member}: group references form a cycle ({path})")
            elif not target.members:
                refuse(f"{member}: StatsGroup '{target.name}' has no Using members")
            else:
                out.extend(members_of(target, stack + (target.name.casefold(),)))
        seen: set[str] = set()
        expanded[key] = [name for name in out if not (name.casefold() in seen or seen.add(name.casefold()))]
        return expanded[key]

    return [replace(group, members=members_of(group, (group.name.casefold(),))) for group in groups]


def _apply_group_budgets(
    strategies: list[RTSStrategy],
    groups: list[RTSStatsGroup],
    static_numeric_context: dict[str, Any],
    notes: list[ConfigNote],
    node_reads: Mapping[str, Any],
) -> list[RTSStrategy]:
    """StatsGroup ``Budget: B`` (B1, a PhotonTest extension): scale each member's sizing rule to B percent.

    Each member's template-merged ``Quantity`` text ``q`` becomes ``(q) * (B / 100)`` under its authored key, so
    the result equals the hand-scaled script. The rule keeps its QtyType, compounding basis, rounding and caps;
    nothing reserves a shared capital pool. Both event targets of a weights strategy scale the same way; those that
    read a Node (``node_reads``) through the book's ``weight``, as in Python (``rts_nodes.node_specs``). ``B`` is a
    number or the name of a static value (a Parameters name), kept as authored so a sweep over the parameter still
    works. Members whose size Budget cannot scale with one factor are refused. Without a Budget the input list is
    returned unchanged.
    """
    budgeted = [group for group in groups if group.budget_raw is not None]
    if not budgeted:
        return strategies
    index_by_name = {strategy.name.casefold(): index for index, strategy in enumerate(strategies)}
    context_by_fold = {str(key).casefold(): (str(key), value) for key, value in static_numeric_context.items()}
    out = list(strategies)
    owners: dict[str, str] = {}
    total = 0.0
    for group in budgeted:
        raw = group.budget_raw.strip()

        def refuse(message: str) -> None:
            notes.append(_cn("error", "_portfolio", f"statsgroup.{group.name}.Budget",
                             f"StatsGroup '{group.name}' Budget: {message}", f"Budget: {group.budget_raw}"))

        if group.name.casefold() == "combined":
            refuse("Budget is not allowed on Combined; the whole book is 100 percent")
            continue
        try:
            value, text = float(raw), raw
        except ValueError:
            name, value = context_by_fold.get(raw.casefold(), (None, None)) if re.fullmatch(r"[A-Za-z_]\w*", raw) \
                else (None, None)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                refuse("must be a number or a Parameters name, not a formula")
                continue
            value, text = float(value), name
        if not math.isfinite(value) or value <= 0:
            refuse("must be greater than 0")
            continue
        if not group.members:
            refuse("the group has no Using members to scale")
            continue
        total += value
        notes.append(_cn("info", "_portfolio", f"statsgroup.{group.name}.Budget",
                         f"StatsGroup '{group.name}' Budget is a PhotonTest extension, not RealTest: each member's "
                         f"Quantity (a weights strategy's targets) is multiplied by {text} / 100; caps and "
                         "statistics are unchanged",
                         f"Budget: {group.budget_raw}"))
        for member in group.members:
            index = index_by_name.get(member.casefold())
            if index is None:
                refuse(f"member {member!r} is not a Strategy in this script; Budget scales Strategy members only")
                continue
            source = strategies[index]
            if source.name.casefold() in owners:
                refuse(f"member '{source.name}' is already in budgeted StatsGroup '{owners[source.name.casefold()]}'; "
                       "a strategy can have one Budget")
                continue
            owners[source.name.casefold()] = group.name
            fields = source.fields
            targets = [key for key in fields if key.casefold() in {"targetnextopen", "targetthisclose"}]
            problems = ["is a Benchmark, which trades its own account"] if source.is_benchmark else []
            problems.extend(_single_factor_sizing_problems({**fields, "Quantity": "0"} if targets else fields, "Budget"))
            if problems:
                for problem in problems:
                    refuse(f"member '{source.name}' {problem}")
                continue
            scaled = {key: f"({str(fields[key]).strip()}) * ({text} / 100)"
                      for key in targets or [key for key in fields if key.casefold() == "quantity"]
                      if str(fields[key]).strip() and fields[key] not in node_reads}
            out[index] = replace(source, fields={**fields, **scaled}, budget=value / 100)
    if total > 100:
        notes.append(_cn("warning", "_portfolio", "statsgroup.Budget",
                         f"StatsGroup Budgets add up to {total:g} percent of the book, above 100: the book is leveraged",
                         ", ".join(f"{group.name}: {group.budget_raw}" for group in budgeted)))
    return out


# -- Column (photontest.columns) and Learn (photontest.learn) ------------------------------------------------

_COLUMN_ITEM = re.compile(r"^\s*Column\s*\(", re.I)
_COLUMN_CALL = re.compile(r"(?<![\w.$?@#])Column\s*\(", re.I)
_LEARN_ITEM = re.compile(r"^\s*Learn\s*\(", re.I)
_LEARN_CALL = re.compile(r"(?<![\w.$?@#])Learn\s*\(", re.I)
_FORWARD_CALL = re.compile(r"(?<![\w.$?@#])(Fwd(?:Ret|Vol)|Barrier|Trade(?:Won|Ret))\s*\(", re.I)
_FORWARD_NAMES = {"fwdret": "FwdRet", "fwdvol": "FwdVol", "barrier": "Barrier", "tradewon": "TradeWon",
                  "traderet": "TradeRet"}


def _script_columns(data: dict[str, str], library: Mapping[str, str], parameters: Mapping[str, str],
                    templates: list[RTSNamedTemplate], strategies: list[RTSStrategy],
                    stats_groups: list[RTSStatsGroup], other_items: list[tuple[str, str, str]],
                    strat_data: Mapping[str, str], notes: list[ConfigNote]
                    ) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """The ``Name: Column(...)`` and ``Name: Learn(...)`` Data items by name, and ``data`` without them.

    ``Column(`` and ``Learn(`` anywhere else are refused, and so are ``FwdRet(``, ``FwdVol(`` and ``Barrier(``
    anywhere but a Learn item (whose parser allows them only as the target; a Parameters value is no formula, and its
    own error says so). A script that defines its own item named ``Column``, ``Learn``, ``FwdRet``, ``FwdVol`` or
    ``Barrier`` (a Library function, say) keeps today's meaning of that name; a Learn target cannot use such a name.
    """
    own = {name.casefold() for name in (*library, *data, *parameters)}
    columns = {} if "column" in own else {name: value for name, value in data.items() if _COLUMN_ITEM.match(value)}
    learns = {} if "learn" in own else {name: value for name, value in data.items() if _LEARN_ITEM.match(value)}
    # A Learn item is scanned for Column( and for a Learn( after its own head; its features are fenced by its parser.
    heads = {f"_portfolio.data.{name}": _LEARN_ITEM.match(value).end() for name, value in learns.items()}
    places = [(f"_portfolio.data.{name}", value) for name, value in data.items() if name not in columns]
    places += [(f"_portfolio.library.{name}", value) for name, value in library.items()]
    places += [(f"_portfolio.templates.{template.name}.{key}", value)
               for template in templates for key, value in template.fields.items()]
    places += [(f"{strategy.name}.{key}", value) for strategy in strategies for key, value in strategy.fields.items()]
    places += [(f"_portfolio.statsgroup.{group.name}.{key}", value) for group in stats_groups
               for key, value in {**group.cap_expressions, "MaxEntries": group.max_entries or ""}.items()]
    places += [(_other_item_path(section, key), value) for section, key, value in other_items]
    places += [(f"_portfolio.stratdata.{name}", value) for name, value in strat_data.items()]
    for path, value in places:
        text = _masked(str(value))
        if "column" not in own and _COLUMN_CALL.search(text):
            notes.append(_source_note("error", path, "Column(...) must be a whole Data item, for example "
                                      'MomZ: Column("module:function"); read that name here instead', str(value)))
        if "learn" not in own and _LEARN_CALL.search(text, heads.get(path, 0)):
            notes.append(_source_note("error", path, "Learn(...) must be a whole Data item, for example "
                                      "Pred: Learn(target = FwdRet(5), features = [IBS]); read that name here "
                                      "instead", str(value)))
        words = [match.group(1).casefold() for match in _FORWARD_CALL.finditer(text)]
        if path in heads:
            # The script's own FwdRet or FwdVol item keeps its meaning, so it cannot be a Learn target.
            word = next((word for word in words if word in own), None)
            if word is not None:
                notes.append(_source_note("error", path, f"Learn '{path.rpartition('.')[2]}': this script defines its "
                                          f"own {_FORWARD_NAMES[word]} item, so {_FORWARD_NAMES[word]} cannot be a "
                                          "Learn target here; rename that item", str(value)))
            continue
        word = next((word for word in words if word not in own), None)
        if word is not None:
            notes.append(_source_note("error", path, f"{_FORWARD_NAMES[word]}(...) reads future bars; it is "
                                      "allowed only as the target of a Learn(...) Data item, for example "
                                      "Pred: Learn(target = FwdRet(5), features = [IBS])", str(value)))
    return columns, learns, {name: value for name, value in data.items() if name not in columns and name not in learns}


def _column_clock_notes(name: str, text: str, notes: list[ConfigNote], kind: str = "Column") -> None:
    """A Column or Learn whose name starts with a clock word (``DailyMom``) is refused: the word moves an item's
    clock."""
    lowered = str(name).strip().lower()
    prefix = next((prefix for prefix, _ in _DATA_NAME_CLOCK_PREFIXES if lowered.startswith(prefix)), None)
    if prefix is not None:
        notes.append(_cn("error", "_portfolio", f"data.{name}",
                         f"{kind} '{name}' runs on the test bar size only, and a name that starts with "
                         f"'{prefix.capitalize()}' moves an item to another clock; rename it", text))


def _column_specs(script: RTSScript, static_numeric_context: Mapping[str, Any],
                  notes: list[ConfigNote]) -> list[dict[str, Any]]:
    """The script's Column items as feature-provider specs (``photontest.columns``), in Data order. Never imports
    the target."""
    if not script.columns:
        return []
    from photontest.columns import column_alias_problems, parse_column_item

    axes ={label.casefold(): label for ensemble in script.ensembles for label, _ in ensemble.axes
            if not label.startswith("Ensemble(")}
    specs = []
    for name in [name for name, _ in script.data_items if name in script.columns]:
        text = script.columns[name]
        namespace = name.rpartition(".")[0]
        if namespace:
            # An Include's Namespace qualifies a keyword that names one of its items (lookback -> NS.lookback).
            keyword = re.compile(rf"(?<![\w.]){re.escape(namespace)}\.([A-Za-z_]\w*)(?=\s*=(?!=))", re.I)
            text = _preserve_quoted_literals(text, lambda part: keyword.sub(r"\1", part))
        spec, problems = parse_column_item(name, text, static_numeric_context)
        problems = [*problems, *column_alias_problems(name)]
        values = re.sub(r"(?<![\w.])[A-Za-z_][\w.]*\s*=(?!=)", " ", _masked(text))  # keyword names are no reads
        axis = next((axes[token.casefold()] for token in referenced_identifiers(values) if token.casefold() in axes),
                    None)
        if axis is not None:
            problems.append(f"Column '{name}' reads Ensemble axis {axis}; a Column takes one value, so give it a "
                            "number or a Parameters name that is not an Ensemble axis")
        notes.extend(_cn("error", "_portfolio", f"data.{name}", problem, text) for problem in problems)
        if spec is not None and not problems:
            specs.append(spec)
    return specs


# Retrain words on daily bars, in bars between refits (the -check estimate; the run counts the real dates).
_LEARN_DAILY_GAP = {"daily": 1, "weekly": 5, "monthly": 21, "quarterly": 63, "yearly": 252}
# What a strategy or a clocked Data item reads too early, per script-level kind.
_LATE_VALUES = {"Column": "columns", "Learn": "Learn forecasts"}


def _learn_specs(script: RTSScript, static_numeric_context: Mapping[str, Any], library: Mapping[str, Any],
                 data_definitions: Mapping[str, Any], column_specs: Sequence[Mapping[str, Any]],
                 notes: list[ConfigNote]) -> list[dict[str, Any]]:
    """The script's Learn items as specs (``photontest.learn.spec``), in Data order. Never fits, never imports a
    learner.

    Each item is read from the lowered Data item (StoreValue, ?StartDate, InList, Event and Library calls already
    lowered); ``features`` are normalized like Data item formulas and ``feature_texts`` and ``target_text`` keep the
    text as written. Problems are error notes at ``data.<alias>``. A feature may not read an Ensemble axis or a Data
    item that Ensemble splits into copies; everything else the run refuses before it fits (``learn.prepass.check_run``
    on the imported Library, Data definitions and specs: a Learn read by a Learn or a clocked Data item, a forward
    helper, a position or trade value, Extern or another clock in a feature's formulas, a taken name) is refused here
    with the run's message, at the item it names. ``-check`` warns when ``model = trees`` has no LightGBM and when
    the target needs more bars than lie between refits.
    """
    if not script.learns:
        return []
    from photontest.columns import column_alias_problems
    from photontest.expr_parser import ExpressionSyntaxError
    from photontest.learn.prepass import check_run
    from photontest.learn.spec import _collapsed as _collapsed_text
    from photontest.learn.spec import parse_learn_item, split_learn_call, split_learn_list

    axes = {label.casefold(): label for ensemble in script.ensembles for label, _ in ensemble.axes
            if not label.startswith("Ensemble(")}
    fanned = {item.casefold(): item for ensemble in script.ensembles for _, item, _ in ensemble.data}
    try:
        base = _normalize_data_bar_size(script.source_model.execution_settings.bar_size)
    except ValueError:
        base = "1d"  # the Settings BarSize error is reported with the settings
    lowered = dict(script.data_items)
    specs = []
    for name in [name for name, _ in script.data_items if name in script.learns]:
        text, where = lowered[name], f"Learn '{name}'"
        spec, problems = parse_learn_item(name, text, static_numeric_context, name.rpartition(".")[0])
        problems = [*problems, *(f"Learn {problem}" for problem in column_alias_problems(name))]
        pairs, _ = split_learn_call(text)
        values = " ".join(value for _, value, _ in pairs)
        axis = next((axes[token.casefold()] for token in referenced_identifiers(_masked(values))
                     if token.casefold() in axes), None)
        if axis is not None:
            problems.append(f"{where} reads Ensemble axis {axis}; a Learn takes one value, so give it a number or a "
                            "Parameters name that is not an Ensemble axis")
        if spec is None or problems:
            notes.extend(_cn("error", "_portfolio", f"data.{name}", problem, text) for problem in problems)
            continue
        authored = {keyword.rpartition(".")[2]: value for keyword, value, _ in split_learn_call(script.learns[name])[0]}
        written, _ = split_learn_list(authored.get("features", ""))
        spec["target_text"] = authored.get("target", spec["target_text"])
        if len(written) == len(spec["features"]):
            spec["feature_texts"] = [item for item, _ in written]
        if spec.get("rows") and authored.get("rows"):
            spec["rows_text"] = _collapsed_text(authored["rows"])
        formulas = [(feature, f"{where} feature {index} ({shown})") for index, (feature, shown) in
                    enumerate(zip(spec["features"], spec["feature_texts"]), 1)]
        if spec.get("rows"):
            formulas.append((spec["rows"], f"{where} rows ({spec['rows_text']})"))
        levels = list(spec.get("levels") or {})   # Barrier level formulas, normalized like rows
        formulas.extend((spec["levels"][level], f"{where} level {level} ({spec['levels'][level]})") for level in levels)
        features = []
        for feature, at in formulas:
            try:
                engine = _fold_static_if(normalize_imported_rts_expression(feature, resolve_functions=True),
                                         static_numeric_context)
            except (ValueError, ExpressionSyntaxError) as exc:
                problems.append(f"{at}: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")
                continue
            features.append(engine)
            tokens = referenced_identifiers(_masked(engine))
            copied = next((fanned[token.casefold()] for token in tokens if token.casefold() in fanned), None)
            if copied is not None:
                problems.append(f"{at} reads Data item '{copied}', which Ensemble splits into one copy per value; "
                                "a Learn feature may not read it")
        if problems:
            notes.extend(_cn("error", "_portfolio", f"data.{name}", problem, text) for problem in problems)
            continue
        if levels:
            spec["levels"] = dict(zip(levels, features[-len(levels):]))
            features = features[:-len(levels)]
        if spec.get("rows"):
            spec["rows"] = features.pop()
        spec["features"] = features
        specs.append(spec)
        notes.extend(_cn("warning", "_portfolio", f"data.{name}", problem, text)
                     for problem in _learn_check_warnings(spec, base))
    if specs:
        # The run's own Learn refusals (engine/run.py) on the imported formulas. Only its check of a Learn name
        # against the data columns needs the bars, so that one is left to the run.
        try:
            check_run(specs, {"library": library, "data_definitions": data_definitions, "timeframe": base,
                              "feature_providers": list(column_specs)})
        except ExpressionSyntaxError:
            pass  # a Library or Data formula that does not parse, which the importer already reports
        except ValueError as exc:
            # The message starts with the item it is about (a Learn, or a Data item that reads one); an item the
            # importer already refused keeps its own message.
            name = re.search(r"'([^']+)'", str(exc)).group(1)
            if not any(note.level == "error" and note.path == f"_portfolio.data.{name}" for note in notes):
                notes.append(_cn("error", "_portfolio", f"data.{name}", str(exc), lowered.get(name, "")))
    return specs


def _learn_primaries(script: RTSScript, specs: Sequence[Mapping[str, Any]], static_numeric_context: Mapping[str, Any],
                     data_names: Sequence[str], notes: list[ConfigNote], strategies: Sequence[Mapping[str, Any]],
                     options: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """{template name: strategy dict} for each Template a trade target (``TradeWon``, ``TradeRet``) names when no
    Strategy has that name: the Template converted as a lone ``Strategy: <name>`` with ``Using: <name>`` would be,
    which only the Learn first pass runs (``learn.prepass.primary_trades``). ``strategies`` are the converted
    strategies of the run; ``options`` hold the Library, Data definitions, Learn specs, ``timeframe`` and
    ``entry_order_days`` the run's checks read. Each primary gets the run's refusals
    (``learn.prepass.primary_problems``) as error notes at the Learn item, and so does a name that is no Strategy or
    Template, or an Ensemble block."""
    from photontest.learn.prepass import primary_problems
    from photontest.learn.targets import parse_target
    from photontest.realtest_execution import _strategy_from_dict

    converted_by = {str(strategy.get("name", "")).casefold(): strategy for strategy in strategies}
    named = {strategy.name.casefold() for strategy in script.strategies}
    templates = {template.name.strip().casefold(): template.name.strip() for template in script.templates}
    blocks = {ensemble.block.casefold(): ensemble.block for ensemble in script.ensembles}
    out: dict[str, dict[str, Any]] = {}
    for spec in specs:
        primary = parse_target(str(spec["target"])).primary
        if primary is None:
            continue
        where, text = f"data.{spec['alias']}", str(spec.get("target_text") or spec["target"])
        key = primary.casefold()
        if key in blocks and key not in named:
            notes.append(_cn("error", "_portfolio", where,
                             f"Learn '{spec['alias']}': {spec['target']} names Ensemble block '{blocks[key]}', which "
                             "runs one copy per value; a primary is one Strategy or Template", text))
            continue
        if key in named:
            payload = converted_by.get(key)
        elif key in templates:
            name = templates[key]
            if name not in out:
                alone = replace(script, strategies=[RTSStrategy(name=name, fields={"Using": name})])
                merged = _resolve_effective_strategies(alone, [])
                converted = _convert_strategy(merged[0], static_numeric_context, notes,
                                              combined_shares_is_current=True, library=script.library,
                                              data_names=data_names)
                converted["realtest_compounded"], converted["realtest_drawdown_compounded"] = (
                    _realtest_compounding_flags(replace(alone, strategies=merged, template={}))[name])
                out[name] = converted
            payload = out[name]
        else:
            notes.append(_cn("error", "_portfolio", where,
                             f"Learn '{spec['alias']}': {spec['target']} names '{primary}', which is not a Strategy "
                             "or Template of the script", text))
            continue
        if payload is None:
            continue
        try:
            problems = primary_problems(primary, _strategy_from_dict(payload, parameters=static_numeric_context),
                                        options)
        except (TypeError, ValueError):
            continue   # a strategy the importer already reports
        notes.extend(_cn("error", "_portfolio", where, f"Learn '{spec['alias']}': {problem}", text)
                     for problem in problems)
    return out


def _learn_check_warnings(spec: Mapping[str, Any], base: str) -> list[str]:
    """``-check`` warnings for one Learn spec: LightGBM missing for ``model = trees`` (the run refuses it then; a
    ``budget`` without a model leaves a missing learner out instead), and a target that completes more bars after its
    signal than lie between refits."""
    from photontest.learn.learners import check_learner
    from photontest.learn.targets import parse_target

    target = parse_target(spec["target"])
    out = []
    model = spec.get("model") or (None if spec.get("budget") else "trees")
    try:
        if model is not None:
            check_learner(model, target.binary)
    except ValueError as exc:
        out.append(f"Learn '{spec['alias']}': {exc}")
    retrain = spec.get("retrain") or ("monthly" if base == "1d" else None)
    gap = retrain if isinstance(retrain, int) else _LEARN_DAILY_GAP.get(retrain) if base == "1d" else None
    if gap is not None and target.k > gap:
        shown = retrain.capitalize() if isinstance(retrain, str) else retrain
        out.append(f"Learn '{spec['alias']}': the target {spec['target']} completes {target.k} bars after its signal "
                   f"bar, more than the {gap} bars between refits (retrain = {shown}), so a refit has no complete "
                   "label from the dates since the refit before it")
    return out


def _column_reads(roots: Iterable[str], library: Mapping[str, Any]) -> dict[str, str]:
    """Each name that reads one of ``roots`` (Column or Learn names), directly or through ``library`` items:
    casefolded name -> the root it reads."""
    reads = {name.casefold(): name for name in roots}
    pending = {name.casefold(): str(value) for name, value in library.items() if isinstance(value, str)}
    changed = True
    while changed:
        changed = False
        for name, text in list(pending.items()):
            column = _first_column_read(text, reads)
            if column is not None:
                reads[name] = column
                del pending[name]
                changed = True
    return reads


def _first_column_read(text: Any, reads: Mapping[str, str]) -> str | None:
    return next((reads[token.casefold()] for token in _RX_WORD.findall(_masked(str(text)))
                 if token.casefold() in reads), None)


@dataclass(frozen=True)
class RTSLowered:
    """The plain RealTest script a run imports (B26/B27): what ``import_rts`` converts and ``photontest expand``
    prints.

    ``strategies`` are template-merged with every shorthand lowered (Default, Hold, Symbols, Filter, the Ensemble
    split) and Budget applied; ``data_items`` are the ordered Data items (each winning declaration at its clock
    position, Ensemble Data copies included); ``stats_groups`` have their final members (Ensemble copies,
    ``@Group`` references and the groups that hold an ensemble's copies).
    """
    strategies: list[RTSStrategy]
    data_items: list[tuple[str, str]]
    stats_groups: list[RTSStatsGroup]


def _lowered_rts(script: RTSScript, effective_strategies: list[RTSStrategy], static_numeric_context: dict[str, Any],
                 notes: list[ConfigNote], *, mode: str) -> RTSLowered:
    """The last lowering step, shared by ``import_rts`` and ``lower_rts_script``: Budget on the merged strategies."""
    groups = script.stats_groups if mode in {"test", "optimize"} else []
    return RTSLowered(_apply_group_budgets(effective_strategies, groups, static_numeric_context, notes,
                                           script.node_reads),
                      list(script.data_items), list(script.stats_groups))


def _rts_data_and_library(script: RTSScript, notes: list[ConfigNote], *,
                          source_path: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Data definitions (with their clocks) and the Library a run reads, from the script's ordered Data items."""
    data_definitions, data_value_file_items, has_clock_directive = _convert_data_definitions(
        script.data_items,
        initial_bar_size=script.source_model.execution_settings.bar_size,
        notes=notes,
        source_path=source_path,
        columns={**dict.fromkeys(script.columns, "Column"), **dict.fromkeys(script.learns, "Learn")},
    )
    if has_clock_directive:
        # All Data producers, including external values, share clock preparation.
        return data_definitions, _convert_library(data_value_file_items, script.library, notes)
    return data_definitions, _convert_library(script.data, script.library, notes)


def lower_rts_script(script: RTSScript, *, source_path: str | Path) -> tuple[RTSLowered, list[ConfigNote]]:
    """Lower an authored (parsed, Test mode) script with the steps ``import_rts`` takes, without converting it.

    The parse already lowered ``Default``, ``Hold``, ``Ensemble`` and ``Using: @Group``; this merges templates,
    lowers ``Symbols``, ``Filter`` and the Ensemble split (``_resolve_effective_strategies``), resolves the static
    values Budget may name (``_rts_data_and_library``, ``_resolve_static_numeric_context``) and applies Budget
    (``_lowered_rts``). ``photontest expand`` prints the result, so expand and run cannot drift.
    """
    notes = list(script.source_notes)
    strategies = _resolve_effective_strategies(script, notes)
    data_definitions, library = _rts_data_and_library(script, notes, source_path=Path(source_path).resolve())
    static_numeric_context = _resolve_static_numeric_context(
        _convert_parameters(script.parameters), library, data_definitions, notes)
    return _lowered_rts(script, strategies, static_numeric_context, notes, mode="test"), notes


def referenced_identifiers(expr: str) -> set[str]:
    if not expr:
        return set()
    return set(_RX_WORD.findall(expr))


def _outside_calls(text: str, call: re.Pattern, change: Callable[[str], str]) -> str:
    """``change`` applied to ``text`` outside every ``call(...)``, whose brackets are counted."""
    out: list[str] = []
    pos = 0
    while (match := call.search(text, pos)) is not None:
        depth, end = 1, match.end()
        while depth and end < len(text):
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        out += [change(text[pos:match.start()]), text[match.start():end]]
        pos = end
    return "".join([*out, change(text[pos:])])


def strip_shares0_gates(entry_setup: str) -> str:
    """A strategy's own ``Shares = 0`` is always true at its entry; in ``Extern(...)`` and ``Combined(...)`` Shares are
    those of other strategies, so nothing is replaced there."""
    return _norm_ws(_outside_calls(str(entry_setup or ""), _SCOPED_CALL, lambda text: re.sub(
        r"\bShares\s*(==|=)\s*0\b", "true", text, flags=re.IGNORECASE)))


def _refuse_rts_boolean_symbols(text: str) -> None:
    """Refuse authored native parse errors without examining quoted literals."""
    def check(value):
        symbol = re.search(r"[&|]+", value)
        if symbol is not None:
            raise ValueError(
                f"Boolean operator {symbol.group(0)!r} is refused: "
                "the script language has no symbolic and/or; use the words 'and' or 'or'"
            )
        return value
    _preserve_quoted_literals(text, check)


def _rts_item_end(text: str, start: int) -> int:
    """End of the RealTest item that a unary `not` applies to: signs, nested `not`, then a
    parenthesized group, number or name with optional call arguments and `[offset]`s."""
    def closing(index: int, opening: str, closing_char: str) -> int:
        depth = 0
        for position in range(index, len(text)):
            depth += (text[position] == opening) - (text[position] == closing_char)
            if depth == 0:
                return position + 1
        return len(text)
    index = start
    while True:
        index += len(text[index:]) - len(text[index:].lstrip())
        prefix = re.match(r"[-+]|not\b", text[index:], re.I)
        if prefix is None:
            break
        index += prefix.end()
    if text[index:index + 1] == "(":
        index = closing(index, "(", ")")
    else:
        name = re.match(r"[#$?@]?[\w.]+", text[index:])
        index += name.end() if name else 0
        rest = text[index:].lstrip()
        if name and rest[:1] == "(":
            index = closing(len(text) - len(rest), "(", ")")
    while text[index:].lstrip()[:1] == "[":
        index = closing(len(text) - len(text[index:].lstrip()), "[", "]")
    return index


# nan_nested_3: native `not ((NaN) or 1)` is 0 (lowered to that literal before parsing).
_RTS_NOT_GROUPED_NAN_OR_ONE = re.compile(r"\bnot\s*\(\s*\(\s*NaN\s*\)\s+or\s+1\s*\)", re.I)


def _refuse_rts_not_precedence(text: str) -> None:
    """RealTest's `not` binds tighter than arithmetic and comparisons (native control
    realtest_controls/wave_v/not_precedence: `not C > 3` is `(not C) > 3`); Photon's binds loosest."""
    def check(value):
        value = _RTS_NOT_GROUPED_NAN_OR_ONE.sub("0", value)
        for match in re.finditer(r"\bnot\b", value, re.I):
            rest = value[_rts_item_end(value, match.end()):].lstrip()
            if re.match(r"[-+*/^<>=!%]|mod\b", rest, re.I):
                raise ValueError(
                    "RealTest `not` applies to the next item only (`not C > 3` means `(not C) > 3`); "
                    "add parentheses: `not (C > 3)` or `(not C) > 3`"
                )
        return value
    _preserve_quoted_literals(text, check)


def normalize_imported_rts_expression(
    expr: str, *, resolve_functions: bool = False,
) -> str:
    """Apply native source rules after shared syntax normalization.

    Keep authored NaN provenance ahead of catalogue and availability lowering:
    those rewrites can introduce NaN guards or discard source parentheses.
    """
    return _normalize_imported_rts_text(str(expr or ""), resolve_functions)


@lru_cache(maxsize=16384)
def _normalize_imported_rts_text(text: str, resolve_functions: bool) -> str:
    # A pure text rewrite; one import normalizes the same formulas many times.
    if re.search(r"\b__rts_(?:startdate|enddate)\b", text, re.I):
        from photontest.expr_ast import Compare, FuncCall, String, Variable, walk
        from photontest.expr_parser import parse_expression
        tree = parse_expression(normalize_realtest_syntax(text))
        date_names = {"__rts_startdate", "__rts_enddate"}
        def has_date(node):
            return any(isinstance(item, Variable) and item.name.casefold() in date_names for item in walk(node))
        string_positions = {name: (0,) for name in ("length", "left", "right", "mid", "tonum", "todate", "tolower", "toupper", "format")}
        string_positions.update({"find": (0, 1), "match": (0, 1), "getfield": (0, 1), "replace": (0, 1, 2)})
        for item in walk(tree):
            formatted = isinstance(item, FuncCall) and any(
                index < len(item.args) and has_date(item.args[index])
                for index in string_positions.get(item.name.casefold(), ()))
            formatted |= isinstance(item, Compare) and (
                isinstance(item.left, String) and has_date(item.right) or
                isinstance(item.right, String) and has_date(item.left))
            if formatted:
                raise ValueError("RTS ?StartDate/?EndDate formatted-string context requires native DateDisplay settings; only numeric date contexts supported")
    def check_strategy_reference(part):
        if re.search(r"\bExtern\s*\(\s*@[\w.]+[ \t]+[\w.]+", part, re.I):
            raise ValueError("Spaced strategy references in Extern are refused; use the compact strategy name")
        return part
    _preserve_quoted_literals(text, check_strategy_reference)
    _refuse_rts_boolean_symbols(text)
    _refuse_rts_not_precedence(text)
    text = normalize_realtest_syntax(normalize_expression(text))
    text = _preserve_quoted_literals(text, _normalize_rts_nan_literals)
    text = normalize_expression(text, source="realtest", resolve_functions=resolve_functions)
    if re.search(r"\bsma\s*\(", text, re.I):  # SMA(C, 20) is MA(C, 20); beside BarsHeld and the like it is a function of its own
        from photontest.dsl_field_contract import is_runtime_identifier
        if not any(map(is_runtime_identifier, re.findall(r"[\w.]+", text))):
            text = re.sub(r"\bsma\s*\(", "MA(", text, flags=re.I)
    # RealTest's ExitNum numbers the exit being decided, from 1; the engine's exit_num counts the exits already taken.
    return _preserve_quoted_literals(
        text, lambda value: re.sub(r"\bExitNum\b", "(exit_num + 1)", re.sub(r"\bMA\s*\(", "rt_ma(", value, flags=re.I),
                                   flags=re.I)
    )


def _normalize_rts_nan_literals(text: str) -> str:
    """Lower bounded native NaN forms; refuse unavailable provenance paths."""
    unquoted = re.sub(r'"(?:\\.|[^"\\])*"', '', text)
    if not re.search(r"\bnan\b|\b0\s*/\s*0\b|\b(?:if|not|ma|or)\b|/", unquoted, re.I):
        return text
    from photontest.expr_ast import (BinOp, Compare, CrossAgg, FuncCall, Number,
                                    Offset, UnaryOp, Variable, ast_to_string)
    from photontest.expr_parser import parse_expression

    def is_literal_nan(node):
        return isinstance(node, Variable) and node.name.lower() == "nan"

    def is_nan_boolean_one(node, op):
        return (isinstance(node, BinOp) and node.op == op
                and is_literal_nan(node.left) and isinstance(node.right, Number)
                and node.right.value == 1)

    # Native distinguishes `(NaN) and 1` from `NaN and 1`. Capture that
    # source spelling before the AST discards grouping parentheses.
    def preserve_grouping(value):
        # nan_nested_3: the grouped literal under NOT differs from both the
        # ungrouped nested OR and a standalone grouped OR. Keep this bounded.
        value = _RTS_NOT_GROUPED_NAN_OR_ONE.sub("0", value)
        return re.sub(r"\(\s*NaN\s*\)\s+and\b", "true and", value, flags=re.I)


    text = _preserve_quoted_literals(text, preserve_grouping)

    def unsupported_condition(node, nested=False):
        # Availability predicates and comparisons produce Boolean values even
        # when their numeric inputs are missing. Do not inspect inside them.
        if isinstance(node, Compare) or isinstance(node, FuncCall) and node.name.lower() in ("isnan", "cross"):
            return False
        if is_literal_nan(node):
            return nested
        if isinstance(node, FuncCall) and node.name in {"ma", "rt_ma"}:
            return True
        if isinstance(node, BinOp):
            if (node.op == "/" and isinstance(node.right, BinOp)
                    and node.right.op == "-" and node.right.left == node.right.right):
                return True
            child_nested = node.op not in {"&", "|"}
            return (unsupported_condition(node.left, child_nested)
                    or unsupported_condition(node.right, child_nested))
        if isinstance(node, UnaryOp):
            return unsupported_condition(node.operand, True)
        if isinstance(node, Offset):
            return unsupported_condition(node.expr, True)
        if isinstance(node, (FuncCall, CrossAgg)):
            return any(unsupported_condition(arg, True) for arg in node.args)
        return False

    def check_condition(node):
        if unsupported_condition(node):
            raise ValueError(
                "RealTest computed/warmup NaN Boolean condition is unsupported: "
                "native nan_follow_* preserves missing-value provenance that the "
                "existing evaluators do not retain"
            )

    def rewrite(node):
        if isinstance(node, BinOp):
            if node.op == "/" and isinstance(node.left, Number) and isinstance(node.right, Number) and node.left.value == node.right.value == 0:
                # nan_follow_arithmetic_* and alias_arithmetic_*: native 0/0=0.
                return Number(0.0)
            left, right = rewrite(node.left), rewrite(node.right)
            if node.op in {"&", "|"}:
                check_condition(left)
                check_condition(right)
            if node.op in {"&", "|"} and is_literal_nan(node.left):
                # Its result is missing, but is no longer a source literal.
                # Re-emitting `nan` would change an enclosing IF/not on a
                # subsequent source normalization.
                return BinOp("+", Variable("nan"), Number(0.0))
            if node.op in {"&", "|"} and is_literal_nan(node.right):
                if node.op == "|" and isinstance(left, Number) and left.value not in {0., 1.}:
                    raise ValueError(
                        "Numeric OR with a missing right side is not supported: "
                        "only Boolean 0/1 operands are"
                    )
                right = Number(1.0)
            if node.op == "|" and isinstance(left, Number) and isinstance(right, Number):
                import math
                if math.isfinite(left.value) and math.isfinite(right.value):
                    # nan_nested_5: finite literal OR returns the operand value.
                    # Fold after child and RHS-NaN lowering so one pass suffices.
                    return left if left.value != 0 else right
            return BinOp(node.op, left, right)
        if isinstance(node, Compare):
            return Compare(node.op, rewrite(node.left), rewrite(node.right))
        if isinstance(node, UnaryOp):
            if node.op == "~" and is_nan_boolean_one(node.operand, "|"):
                # nan_nested_2: unavailable, rather than Boolean negation.
                return BinOp("+", Variable("nan"), Number(0.0))
            operand = rewrite(node.operand)
            if node.op == "~":
                check_condition(operand)
            if node.op == "~" and is_literal_nan(node.operand):
                return Number(0.0)
            return UnaryOp(node.op, operand)
        if isinstance(node, Offset):
            return Offset(rewrite(node.expr), rewrite(node.n))
        if isinstance(node, FuncCall):
            if node.name == "if" and len(node.args) == 3 and is_nan_boolean_one(node.args[0], "&"):
                # nan_nested_0: IF preserves this unavailable condition.
                return BinOp("+", Variable("nan"), Number(0.0))
            args = tuple(rewrite(arg) for arg in node.args)
            if node.name == "if" and len(node.args) == 3:
                check_condition(args[0])
            if node.name == "if" and len(node.args) == 3 and is_literal_nan(node.args[0]):
                args = (Number(1.0), args[1], args[2])
            return FuncCall(node.name, args)
        if isinstance(node, CrossAgg):
            return CrossAgg(node.func, tuple(rewrite(arg) for arg in node.args))
        return node

    original = parse_expression(text)
    rewritten = rewrite(original)
    if rewritten == original:
        return text
    # Keep source output valid for repeated RealTest normalization too: the
    # canonical serializer uses Photon symbolic Boolean operators.
    return _preserve_quoted_literals(
        ast_to_string(rewritten),
        lambda s: s.replace(" & ", " and ").replace(" | ", " or "),
    )


def normalize_pt_expr(expr: str) -> str:
    return normalize_imported_rts_expression(expr, resolve_functions=True)


def _coerce_int_or_float(text: str) -> int | float | None:
    t = str(text).strip()
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", t):
        return None
    return int(t) if re.fullmatch(r'[+-]?\d+', t) else float(t)


def _parse_rt_parameter_values(raw: str, *, expand: bool = True) -> tuple[list[int | float], int | float]:
    """Ordered numeric optimization choices; ordinary imports need only the default."""
    from decimal import Decimal
    text = re.sub(r"\s*\{x\}\s*", " ", str(raw), flags=re.I).strip()
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    clauses = {}
    for name, value in re.findall(rf"\b(def|round)\s+({number})", text, re.I):
        if name.casefold() in clauses:
            raise ValueError(f"Parameters declaration has repeated {name}: {raw}")
        clauses[name.casefold()] = Decimal(value)
    text = re.sub(rf"\s*\b(?:def|round)\s+{number}", "", text, flags=re.I).strip()
    loop = re.fullmatch(rf"from\s+({number})\s+to\s+({number})(?:\s+(step|mult)\s+({number}))?", text, re.I)
    if loop:
        start, end = Decimal(loop[1]), Decimal(loop[2])
        kind, increment = (loop[3] or 'step').casefold(), Decimal(loop[4] or '1')
        advance = lambda value: value + increment if kind == 'step' else value * increment
        if start > end or advance(start) <= start:
            raise ValueError(f"Parameters loop must progress upward: {raw}")
        values = []
        current = start
        while current <= end and (expand or not values):
            if len(values) >= 5000:
                raise ValueError(f"Parameters list exceeds the RTS 5000-trial bound: {raw}")
            values.append(float(current))
            current = advance(current)
    elif re.fullmatch(rf"{number}(?:\s*,\s*{number})*", text):
        values = [float(Decimal(v.strip())) for v in text.split(',')]
    else:
        forward = _FORWARD_CALL.search(text)
        hint = (f"; {_FORWARD_NAMES[forward.group(1).casefold()]}(...) reads future bars and is allowed only as the "
                "target of a Learn(...) Data item") if forward else ""
        raise ValueError(f"Parameters requires a numeric list or step/mult loop: {raw}{hint}")
    if 'round' in clauses:
        step = float(clauses['round'])
        if step < 0:
            raise ValueError(f"Parameters round requires a nonnegative step: {raw}")
        values = [float(round_to_step(value, step)) for value in values]
    default = float(clauses['def']) if 'def' in clauses else values[0]
    if default not in values:
        if loop:
            values.insert(next((i for i, value in enumerate(values) if value > default), len(values)), default)
        else:
            values.insert(0, default)
    compact = lambda value: int(value) if value.is_integer() else value
    return [compact(v) for v in values], compact(default)


def _convert_parameters(parameters: dict[str, str]) -> dict[str, int | float | str]:
    out: dict[str, int | float | str] = {}
    for k, v in parameters.items():
        num = parse_numeric(v)
        if isinstance(num, (int, float)) and not isinstance(num, bool):
            out[k] = num
            continue
        # A RealTest value list, loop or def clause runs at its default; the same parser as
        # Optimize, so a declaration native refuses is refused here too.
        try:
            out[k] = _parse_rt_parameter_values(v, expand=False)[1]
        except ValueError as exc:
            raise ValueError(f"Parameters.{k}: {exc}") from exc
    return out


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
# RealTest Round(value, step {1}, direction {0}); step 0 leaves the value unchanged
# (native a_round_25/45/m25/series0).
_SAFE_FUNCS = {"round": round_to_step, "rt_round": round_to_step, "min": min, "max": max, "abs": abs}
_COMPARE_OPS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
}
_STATIC_CONSTANTS = {"true": 1.0, "false": 0.0}


def _parse_static_expression(expr: str) -> ast.Expression:
    """Parse RealTest static arithmetic as a Python expression tree.

    RealTest names and functions are case-insensitive, ``=`` compares and ``<>``
    means not-equal; ``if``/``iif``/``iff`` all select a branch.
    """
    text = re.sub(r"<>", "!=", str(expr))
    text = re.sub(r"(?<![<>=!])=(?!=)", "==", text)
    text = re.sub(r"\b(and|or|not)\b", lambda m: m.group(1).lower(), text, flags=re.I)
    text = re.sub(r"\b(?:if|iff)\s*\(", "iif(", text, flags=re.I)
    return ast.parse(text, mode="eval")


def _static_call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id.casefold()
        if name in _SAFE_FUNCS or (name == "iif" and len(node.args) == 3):
            return name
    return None


_STATIC_RUNTIME_IDENTIFIERS = {
    "barnum",
    "barsheld",
    "c",
    "fillprice",
    "h",
    "isexit",
    "l",
    "longexp",
    "netexp",
    "o",
    "orderprice",
    "shares",
    "shortexp",
    "v",
}


def _library_formula(text: str, library: Mapping[str, Any] | None) -> str:
    """A bare Library item name stands for its formula: native allocation_library_fixed (Capital: S.Equity) reports
    exactly as Allocation: S.Equity (alloc_equity_fixed)."""
    items = {str(key).casefold(): str(value) for key, value in (library or {}).items()}
    text = text.strip()
    for _ in range(len(items)):
        if text.casefold() not in items:
            break
        text = items[text.casefold()].strip()
    return text


def _bounded_allocation(raw: str, params: dict[str, Any]) -> tuple[str, float, bool] | None:
    """Constant dollars or the existing basis/constant forms, ignoring parentheses."""
    dollars = _safe_eval_numeric(raw, params)
    if dollars is not None:
        return ("start", float(dollars), True) if math.isfinite(dollars) and dollars > 0 else None
    try:
        node = ast.parse(raw.strip(), mode="eval").body
    except SyntaxError:
        return None

    def basis(item):
        if isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name) and item.value.id.casefold() == "s":
            return {"equity": "own", "startequity": "start"}.get(item.attr.casefold())
        if (isinstance(item, ast.Call) and isinstance(item.func, ast.Name)
                and item.func.id.casefold() == "combined" and not item.keywords
                and len(item.args) == 1 and basis(item.args[0]) == "own"):
            return "combined"
        return None

    base = basis(node)
    factor = 1.0
    if base is None and isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        base = basis(node.left)
        scalar = node.right
        if base is None and isinstance(node.op, ast.Mult):
            base = basis(node.right)
            scalar = node.left
        factor = _safe_eval_numeric(ast.unparse(scalar), params) if base else None
        if factor is not None and isinstance(node.op, ast.Div):
            factor = 1.0 / factor if factor != 0 else None
    if base is None or factor is None or not math.isfinite(factor) or factor <= 0:
        return None
    return base, float(factor), False
_COMBINED_EQUITY_REF = re.compile(r"\bcombined\s*\(\s*s\.equity\s*\)", re.IGNORECASE)
# S.Equity[k] with k a positive whole-number literal is the history series (543); any other offset ([0], a parameter
# count, an expression) keeps the OwnEquity mapping it had before
_OWN_EQUITY_REF = re.compile(r"\bs\.equity\b(?!\s*\[\s*0*[1-9]\d*\s*\])", re.IGNORECASE)
_EXTERN_CALL = re.compile(r"\bextern\s*\(", re.IGNORECASE)
_SCOPED_CALL = re.compile(r"\b(?:extern|combined)\s*\(", re.IGNORECASE)
# step 7 (f7a): the Photon names of RealTest's S.Equity and Combined(S.Equity) in a formula
_EQUITY_REF_NAMES = ("OwnEquity", "AccountEquity")


def _map_equity_refs(text: str) -> str:
    """RealTest ``Combined(S.Equity)`` in a formula is the account (``AccountEquity``) and
    ``S.Equity`` outside ``Allocation`` the strategy's own equity (``OwnEquity``), both live at
    the formula bar (jobs e94d4e63, c78fd4d3, 5fe2ac74, c2a4b571). ``Extern(...)`` arguments
    keep ``S.Equity`` (the scope's members)."""
    return _outside_calls(text, _EXTERN_CALL, lambda part: _OWN_EQUITY_REF.sub(
        "OwnEquity", _COMBINED_EQUITY_REF.sub("AccountEquity", part)))


def _safe_eval_numeric(expr: str, params: dict[str, Any]) -> float | None:
    try:
        node = _parse_static_expression(expr)
    except Exception:
        return None
    folded = {str(key).casefold(): value for key, value in params.items()}

    def _truth(n: ast.AST) -> bool:
        # Word Booleans are resolved only as conditions: their numeric value is
        # operand-dependent natively (``5 or 7`` is 5, ``5 and 7`` is 1).
        if isinstance(n, ast.BoolOp):
            values = [_truth(value) for value in n.values]
            return all(values) if isinstance(n.op, ast.And) else any(values)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return not _truth(n.operand)
        value = _eval(n)
        if math.isnan(value):
            raise ValueError("unresolved condition")
        return value != 0

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)  # True/False are RealTest's 1 and 0
        if isinstance(n, ast.Name):
            v = params.get(n.id, folded.get(n.id.casefold()))
            if isinstance(v, (int, float)):
                return float(v)
            if v is None and n.id.casefold() in _STATIC_CONSTANTS:
                return _STATIC_CONSTANTS[n.id.casefold()]
            raise ValueError(f"unknown/non-numeric param {n.id}")
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN_OPS:
            return float(_BIN_OPS[type(n.op)](_eval(n.left), _eval(n.right)))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(n.op)](_eval(n.operand)))
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _COMPARE_OPS:
            return float(_COMPARE_OPS[type(n.ops[0])](_eval(n.left), _eval(n.comparators[0])))
        name = _static_call_name(n)
        if name == "iif":
            # Only the selected branch must be static.
            return _eval(n.args[1] if _truth(n.args[0]) else n.args[2])
        if name is not None:
            return float(_SAFE_FUNCS[name](*[_eval(a) for a in n.args]))
        raise ValueError(f"unsupported node: {type(n).__name__}")

    try:
        return float(_eval(node))
    except Exception:
        return None


def _safe_numeric_dependencies(expr: str) -> set[str] | None:
    """Return names in an AST-safe numeric expression, or None for runtime syntax."""
    try:
        node = _parse_static_expression(expr)
    except Exception:
        return None

    names: set[str] = set()

    def visit(current: ast.AST) -> bool:
        if isinstance(current, ast.Expression):
            return visit(current.body)
        if isinstance(current, ast.Constant):
            return isinstance(current.value, (int, float))
        if isinstance(current, ast.Name):
            if current.id.casefold() not in _STATIC_CONSTANTS:
                names.add(current.id)
            return True
        if isinstance(current, ast.BinOp) and type(current.op) in _BIN_OPS:
            return visit(current.left) and visit(current.right)
        if isinstance(current, ast.UnaryOp) and (
            type(current.op) in _UNARY_OPS or isinstance(current.op, ast.Not)
        ):
            return visit(current.operand)
        if isinstance(current, ast.Compare):
            return (len(current.ops) == 1 and type(current.ops[0]) in _COMPARE_OPS
                    and visit(current.left) and visit(current.comparators[0]))
        if isinstance(current, ast.BoolOp):
            return all(visit(value) for value in current.values)
        if _static_call_name(current) is not None:
            return all(visit(arg) for arg in current.args)
        return False

    return names if visit(node) else None


def _fold_static_if(text: str, context: dict[str, Any]) -> str:
    """Select the branch of a whole-formula if/IIF whose condition is static (native a_iif_*)."""
    while True:
        match = re.match(r"\s*(?:iif|iff|if)\s*\(", text, flags=re.I)
        if match is None:
            return text
        args, depth, start = [], 0, match.end()
        for index in range(match.end() - 1, len(text)):
            char = text[index]
            depth += {"(": 1, ")": -1}.get(char, 0)
            if depth == 1 and char == ",":
                args.append(text[start:index])
                start = index + 1
            elif depth == 0:
                args.append(text[start:index])
                break
        if depth != 0 or len(args) != 3 or text[index + 1:].strip():
            return text
        condition = _safe_eval_numeric(args[0], context)
        if condition is None or math.isnan(condition):
            return text
        text = (args[1] if condition != 0 else args[2]).strip()


def _find_dependency_cycle(
    dependencies: dict[str, set[str]],
) -> list[str] | None:
    visiting: list[str] = []
    visited: set[str] = set()

    def visit(name: str) -> list[str] | None:
        if name in visiting:
            start = visiting.index(name)
            return [*visiting[start:], name]
        if name in visited:
            return None
        visiting.append(name)
        for dependency in dependencies.get(name, set()):
            if dependency not in dependencies:
                continue
            cycle = visit(dependency)
            if cycle is not None:
                return cycle
        visiting.pop()
        visited.add(name)
        return None

    for name in dependencies:
        cycle = visit(name)
        if cycle is not None:
            return cycle
    return None


def _resolve_static_numeric_context(
    params: dict[str, int | float | str],
    library: dict[str, str],
    data_definitions: dict[str, dict[str, str]] | None = None,
    notes: list[ConfigNote] | None = None,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        str(key): value
        for key, value in params.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and str(key).casefold() not in _STATIC_RUNTIME_IDENTIFIERS
    }
    pending = {str(key): str(value) for key, value in library.items()}
    data_names: set[str] = set()
    for key, definition in (data_definitions or {}).items():
        expression = definition.get("expression")
        if expression is None:
            continue
        name = str(key)
        pending[name] = str(expression)
        data_names.add(name)
    for _ in range(len(pending)):
        progressed = False
        for key, expr in list(pending.items()):
            dependencies = _safe_numeric_dependencies(expr)
            if key.casefold() in _STATIC_RUNTIME_IDENTIFIERS or (
                dependencies is not None
                and any(
                    dependency.casefold() in _STATIC_RUNTIME_IDENTIFIERS
                    for dependency in dependencies
                )
            ):
                continue
            value = _safe_eval_numeric(expr, context)
            if value is None:
                continue
            context[key] = value
            pending.pop(key, None)
            progressed = True
        if not progressed:
            break
    if notes is not None and data_names:
        unresolved = {key: value for key, value in pending.items()}
        dependencies = {
            key: parsed
            for key, expr in unresolved.items()
            if (parsed := _safe_numeric_dependencies(expr)) is not None
        }
        cycle = _find_dependency_cycle(dependencies)
        if cycle is not None and any(name in data_names for name in cycle):
            notes.append(
                _cn(
                    "error",
                    "_portfolio",
                    "data",
                    "Detected static Data dependency cycle: " + " -> ".join(cycle),
                    "; ".join(f"{name}={unresolved[name]}" for name in cycle[:-1]),
                )
            )
    return context


def _finer_import(script: RTSScript, test_clock: str | None) -> bool:
    """The Import's bars are smaller than the test's. An ``Offsets`` script folds them into the test's bars itself."""
    size = script.source_model.import_settings.bar_size
    if test_clock is None or script.offsets is not None or size is None or not str(size).strip():
        return False
    try:
        return _bar_minutes(_normalize_rts_execution_timeframe(size)) < _bar_minutes(test_clock)
    except ValueError:
        return False  # reported with the Import


def _read_import_size(script: RTSScript, rts_path: Path, test_clock: str | None, notes: list[ConfigNote],
                      holdout_start: str | None) -> tuple[RTSScript, str | None]:
    """An Import of bars inside the day without BarSize, as if the script wrote the size its times have; and that size."""
    from photontest.realtest_execution import CsvImportRefusal, import_bar_size

    model = script.source_model
    if len(model.import_sources) != 1 or str(_ci_get(model.import_sources[0], "BarSize") or "").strip():
        return script, None
    source = _resolve_csv_import_paths(model, rts_path, []).import_sources[0]
    path = _ci_get(source, "CSVFile") or next(iter(_ci_get(source, "DataPath") or []), None)
    if str(_ci_get(source, "DataSource") or "CSV").casefold() != "csv" or not path or Path(path).suffix.casefold() == ".parquet":
        return script, None
    recipe = {**{key.casefold(): value for key, value in source.items()},
              "dateinput": _ci_get(model.execution_settings.raw_fields, "DateInput") or "MDY"}
    try:
        size = import_bar_size(Path(path), recipe, test_clock, holdout_start=holdout_start)
    except CsvImportRefusal as exc:
        notes.append(_source_note("error", "_portfolio.import.BarSize", str(exc), str(path)))
        return script, None
    if size is None or (test_clock is not None and _bar_minutes(size) > _bar_minutes(test_clock)):
        return script, None
    if size != test_clock:
        model = replace(model, import_sources=[{**model.import_sources[0], "BarSize": size}],
                        import_settings=replace(model.import_settings, bar_size=size))
    return replace(script, source_model=model), size


def _bar_minutes(timeframe: str) -> int:
    from photontest.engine.strategy_clock import _INTRADAY_TIMEFRAME_MINUTES

    return _INTRADAY_TIMEFRAME_MINUTES.get(timeframe, 1440)


def _normalize_data_bar_size(raw: Any | None) -> str:
    """Normalize one authored Data clock to the canonical timeframe code."""
    from photontest.engine.strategy_clock import normalize_decision_timeframe

    return normalize_decision_timeframe("Daily" if raw is None else raw) or "1d"


def _normalize_rts_execution_timeframe(raw: Any | None) -> str:
    """Normalize a RealTest test-loop clock to the Photon option code.

    Settings BarSize is the test clock, so only the daily/intraday forms have a
    direct option mapping here.  Weekly and monthly Settings clocks still need
    their calendar-aware execution path and remain an explicit import error.
    """
    timeframe = _normalize_data_bar_size(raw)
    if timeframe in {"1w", "1mo"}:
        raise ValueError(
            "Settings BarSize must be daily or an intraday timeframe for the "
            "Photon execution option"
        )
    return timeframe


_DATA_NAME_CLOCK_PREFIXES: tuple[tuple[str, str | None], ...] = (
    ("quarterly", None),
    ("monthly", "1mo"),
    ("weekly", "1w"),
    ("yearly", None),
    ("hourly", "1h"),
    ("daily", "1d"),
)


def _data_item_clock(
    name: str,
    current_bar_size: str,
    notes: list[ConfigNote],
) -> str | None:
    """Apply RealTest's exact word-form Data name-prefix rule.

    A recognized full word-form prefix overrides the currently scoped Data
    BarSize.  Abbreviations such as ``Hr`` or ``Min`` are intentionally not
    inferred.  Quarterly and yearly prefixes are surfaced as unsupported
    rather than being folded into a different clock.
    """
    lowered = str(name).strip().lower()
    for prefix, bar_size in _DATA_NAME_CLOCK_PREFIXES:
        if not lowered.startswith(prefix):
            continue
        if bar_size is None:
            notes.append(
                _cn(
                    "error",
                    "_portfolio",
                    f"data.{name}",
                    f"Data name prefix '{prefix}' requires a calendar clock that is not imported yet",
                    name,
                )
            )
            return None
        return bar_size
    return current_bar_size


def _convert_data_definitions(
    data_items: list[tuple[str, str]],
    *,
    initial_bar_size: Any | None,
    notes: list[ConfigNote],
    source_path: Path | None = None,
    columns: Mapping[str, str] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, str], bool]:
    """Convert a clocked Data block while retaining DataValueFile controls.

    RealTest's Data block is ordered: each BarSize directive scopes the items
    that follow it.  The compatibility data mapping contains only the existing
    DataValueFile control/marker entries; executable Data expressions travel in
    ``data_definitions`` so they are not duplicated in Library.

    ``columns`` (name -> ``"Column"`` or ``"Learn"``, the script-level items of
    ``RTSScript.columns`` and ``RTSScript.learns``) are not Data definitions: they never
    make a Data block clocked and they run on the test bar size only, so one below a
    BarSize or Session line that changes the clock, or named with a clock word, is refused.
    """
    kinds = {str(name).casefold(): kind for name, kind in (columns or {}).items()}
    columns = set(kinds)
    for key, value in data_items:
        if str(key).casefold() in columns:
            _column_clock_notes(str(key), str(value), notes, kinds[str(key).casefold()])
    has_clock_directive = any(
        str(key).strip().lower() in {"barsize", "bartimes", "session", "datavaluefile"} for key, _value in data_items
    ) or any(
        any(str(key).strip().lower().startswith(prefix) for prefix, _ in _DATA_NAME_CLOCK_PREFIXES)
        for key, _value in data_items if str(key).casefold() not in columns
    )
    if not has_clock_directive:
        return {}, {}, False

    try:
        current_bar_size = _normalize_data_bar_size(initial_bar_size)
    except ValueError:
        # The existing source-model validation reports an invalid Settings
        # BarSize.  Keep conversion deterministic for the independent Data
        # transport and use the documented Daily default here.
        current_bar_size = "1d"
    base_bar_size = current_bar_size
    current_session: str | None = None

    definitions: dict[str, dict[str, str]] = {}
    data_value_file_items: dict[str, str] = {}
    current_value_file: str | None = None
    for raw_key, raw_value in data_items:
        key = str(raw_key)
        value = str(raw_value)
        key_lower = key.strip().lower()
        if key_lower == "barsize":
            try:
                current_bar_size = _normalize_data_bar_size(value)
            except ValueError as exc:
                notes.append(
                    _cn(
                        "error",
                        "_portfolio",
                        "data.BarSize",
                        str(exc),
                        value,
                    )
                )
            continue
        if key_lower == "session":
            current_session = value.strip() or None
            continue
        if key_lower == "bartimes":
            valid = value.strip().casefold() in {"start", "end"}
            notes.append(_cn("info" if valid else "error", "_portfolio", "data.BarTimes",
                "Data BarTimes ignored: native Start/End controls have the same exact-Time DataValueFile matching"
                if valid else "Data BarTimes must be Start or End; other values are unsettled", value))
            continue
        if key_lower == "datavaluefile":
            raw_path = value.strip().strip('"').replace("\\", "/")
            value_path = Path(raw_path).expanduser()
            if not value_path.is_absolute() and source_path is not None:
                value_path = source_path.parent / value_path
            current_value_file = str(value_path.resolve())
            continue
        if key.casefold() in columns:
            if current_bar_size != base_bar_size or current_session is not None:
                notes.append(_cn("error", "_portfolio", f"data.{key}",
                                 f"{kinds[key.casefold()]} '{key}' runs on the test bar size only; move it above the "
                                 "BarSize and Session lines that change the clock", value))
            continue
        item_bar_size = _data_item_clock(key, current_bar_size, notes)
        if item_bar_size is None:
            continue
        is_value_file = "#datavaluefile" in value.lower()
        expression = value if is_value_file else normalize_imported_rts_expression(value, resolve_functions=True)
        definitions[key] = {
            "expression": expression,
            "bar_size": item_bar_size,
        }
        if current_session is not None:
            definitions[key]["session"] = current_session
        if is_value_file:
            if item_bar_size in {"1w", "1mo"}:
                notes.append(_cn("error", "_portfolio", f"data.{key}",
                                 "#DataValueFile can only be used for Daily or intraday BarSize items", value))
            if current_value_file is None:
                notes.append(_cn("error", "_portfolio", f"data.{key}",
                                 "DataValueFile item requires a preceding file declaration", value))
            else:
                definitions[key]["value_file"] = current_value_file
        else:
            notes.extend(_detect_pattern_notes(expression, strategy="_portfolio", field=f"data.{key}"))
    return definitions, data_value_file_items, True


def _cn(
    level: str,
    strategy: str,
    field: str,
    message: str,
    original: str,
) -> ConfigNote:
    path = f"{strategy}.{field}" if field else strategy
    return ConfigNote(level=level, path=path, message=message, original=original, source="rts_import")


def _normalize_rts_date(raw: str, *, date_input: str | None = None) -> str | None:
    value = str(raw).strip()
    if re.fullmatch(r"\d{8}", value):
        value = f"{value[:4]}-{value[4:6]}-{value[6:]}"
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?", value):
            return datetime.fromisoformat(value).isoformat(sep=" ")
        return date.fromisoformat(value).isoformat()
    except ValueError:
        pass
    if date_input is None or date_input.casefold() not in {"mdy", "dmy"}:
        return None
    numeric = re.fullmatch(r"(\d{1,4})([-/.])(\d{1,2})\2(\d{1,4})", value)
    month_name = re.fullmatch(r"(\d{1,2})-([A-Za-z]{3})-(\d{2}|\d{4})", value)
    if numeric:
        first, _, second, last = numeric.groups()
        if len(first) == 4 and len(last) <= 2:
            year, month, day = int(first), int(second), int(last)
        elif len(first) <= 2 and len(last) in {2, 4}:
            year = int(last)
            month, day = (int(first), int(second)) if date_input.casefold() == "mdy" else (int(second), int(first))
            if len(last) == 2:
                year += 2000 if year < 50 else 1900
        else:
            return None
    elif month_name:
        day_text, month_text, year_text = month_name.groups()
        months = {name: number for number, name in enumerate(
            ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
        month = months.get(month_text.casefold())
        if month is None:
            return None
        year, day = int(year_text), int(day_text)
        if len(year_text) == 2:
            year += 2000 if year < 50 else 1900
    else:
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _map_csv_parent_child_sources(source_model, rts_path, cfg, notes, *, read_bars=True) -> bool:
    """Resolve the supported local Daily-parent/fine-child recipe, once at import."""
    sources = [source for source in source_model.import_sources if _ci_get(source, "DataSource") is not None]
    if len(sources) < 2:
        return False
    try:
        if len(sources) != 2:
            raise ValueError("expected one Daily CSV parent and one intraday CSV child")
        parent, child = ({str(k).lower(): v if isinstance(v, list) else str(v).strip()
                          for k, v in source.items()} for source in sources)
        allowed = {"datasource", "parent", "csvfile", "csvfields", "barsize", "bartimes",
                   "startdate", "enddate", "saveas", "csvdatefmt", "csvdelim", "csvnumfmt",
                   "includelist", "excludelist", "noweekends", "removelatest", "importmode"}
        for source in (parent, child):
            unknown = set(source) - allowed
            if unknown:
                raise ValueError("unsupported CSV source fields: " + ", ".join(sorted(unknown)))
        tag = re.fullmatch(r'CSV\s*\{\s*"([^"{}]+)"\s*\}', parent.get("datasource", ""), re.I)
        if tag is None or "parent" in parent:
            raise ValueError('the Daily parent needs DataSource: CSV {"name"}')
        if child.get("datasource", "").casefold() != "csv" or child.get("parent", "").strip('"').casefold() != tag.group(1).casefold():
            raise ValueError("child Parent must name the single Daily CSV source")
        parent_tf = _normalize_rts_execution_timeframe(parent.get("barsize", "Daily"))
        child_tf = _normalize_rts_execution_timeframe(child.get("barsize", ""))
        if parent_tf != "1d" or not child_tf.endswith(("m", "h")):
            raise ValueError("CSV parent must be Daily and child must be intraday")
        from photontest.realtest_execution import load_ohlcv_csv
        resolved = []
        for source in (parent, child):
            text = source.get("csvfile", "").strip('"').replace("\\", "/")
            path = Path(text).expanduser()
            path = path.resolve() if path.is_absolute() else (rts_path.parent / path).resolve()
            if not path.is_file():
                raise ValueError(f"CSV source file is missing: {path}")
            source = {**source, "dateinput": _ci_get(source_model.execution_settings.raw_fields, "DateInput") or "MDY"}
            if not read_bars:
                # -check: the same recipe acceptance, without the bar-derived bounds and symbols.
                label = source.get("bartimes", "End").casefold()
                if label not in {"start", "end"}:
                    raise ValueError("CSV BarTimes must be Start or End")
                resolved.append((path, None, label, None, source))
                continue
            frame = load_ohlcv_csv(path, recipe=source, projection=True)
            dates = frame.index.get_level_values("date")
            if dates.empty or dates.isna().any():
                raise ValueError(f"CSV source has no valid date coverage: {path}")
            bounds = []
            for field, special, observed in (("startdate", "earliest", dates.min()), ("enddate", "latest", dates.max())):
                raw = source.get(field, special)
                value = observed.date().isoformat() if raw.casefold() == special else _normalize_rts_date(raw, date_input=source["dateinput"])
                if value is None:
                    raise ValueError(f"CSV {field} requires an explicit date or {special}")
                bounds.append(value)
            if bounds[0] > bounds[1]:
                raise ValueError(f"CSV source StartDate is after EndDate: {path}")
            label = source.get("bartimes", "End").casefold()
            if label not in {"start", "end"}:
                raise ValueError("CSV BarTimes must be Start or End")
            resolved.append((path, bounds, label, set(frame.index.get_level_values("symbol")), source))
    except (ValueError, OSError) as exc:
        notes.append(_source_note("error", "_portfolio.import", str(exc), "CSV parent/child"))
        return False
    parent_path, parent_bounds, parent_label, symbols, parent_recipe = resolved[0]
    child_path, child_bounds, child_label, _, _ = resolved[1]
    _check_csv_datafile_consistency(source_model, child_path, notes)
    cfg["data_source"] = str(child_path)
    if read_bars:
        cfg.setdefault("start_date", child_bounds[0])
        cfg.setdefault("end_date", child_bounds[1])
    opts = cfg.setdefault("engine_options", {})
    opts.setdefault("timeframe", child_tf)
    opts["flexdata_timeframe"] = child_tf
    opts["bar_label"] = child_label
    if read_bars:
        opts["symbols_include"] = sorted(symbols)
        opts["tf_data"] = {"1d": {
            "data_source": str(parent_path), "start_date": parent_bounds[0],
            "end_date": parent_bounds[1], "options": {"bar_label": parent_label,
                "realtest_source": {"import_sources": [parent_recipe]}},
        }}
    notes[:] = [note for note in notes if note.path != "_portfolio.import.Parent"]
    notes.append(_source_note(
        "info", "_portfolio.import.CSVFile",
        f"Using child CSV {child_path} and Daily parent CSV {parent_path}; native RTD output is superseded; parent membership selects symbols",
        str(source_model.execution_settings.data_file or source_model.import_settings.save_as or ""),
    ))
    return True


# Direct-test policy: guide §17.17.2 plus the detail-page/authored names in
# COMPAT_PLAN_DRAFT item 1. No prefix rules: an unknown Save* is still an error.
# The existing mappings below validate values and report their own errors.
_RTS_UNMAPPED_EXECUTION_SETTINGS = ("StatsIncludeCash",)

RTS_SETTINGS_POLICY: dict[str, tuple[str, str]] = {
    **dict.fromkeys((
        "AccountSize", "BarSize", "StartDate", "EndDate", "DataFile", "AllowSameName",
        "DateSym", "NumBars", "EndOfTestExits", "UseAvailableBars", "DaysPerYear", "DateInput",
        "CashIntPct", "MarginIntPct", "ShortLoanIntPct", "ShortPrcdsIntPct", "AccountType",
    ), ("applied", "mapped to Photon configuration or source-name parsing")),
    **dict.fromkeys((
        "AlwaysImport", "DateDisplay", "KeepTrades", "OrderClerkFolder", "OrdersComment",
        "OrdersFile", "OrdersMode", "OrdersTemplate", "ReportContent", "ReportsFolder",
        "ResultsFile", "SaveChartsTo", "SaveLogAs", "SaveTradesType", "ScanNoDefCols", "ScanNoHeader",
        "ScanNoWindow", "TestName", "TestOutput", "TestScanAllDates",
    ), ("ignored", "output/workflow only; Photon does not run RealTest refreshes or follow-up actions")),
    **dict.fromkeys((
        "SavePositionsAs", "SaveStatsAs", "SaveTestListAs", "SaveTradesAs",
    ), ("ignored", "by the import and check only; a Test run (photontest -test, run_rts_script) writes this export")),
    "SaveScanAs": ("ignored", "by the import and check only; a Scan run (photontest -scan) writes this export"),
    **dict.fromkeys((
        "ExchangeMap", "HolidayList", "OptimizeSettings", "OrdersFreeCash", "OrdersLiveData",
        "OrdersMktAsLmtPct", "OrdersNetLiq", "OrdersUseQtyIn", "SkipTestIf", "SymChangeList",
    ), ("ignored", "inactive in a direct OHLC test; native Orders/Optimize/trade-playback workflows are not executed")),
    **dict.fromkeys((
        "OptimizeMode", "OptIterations", "OptScoreCol", "OptSortResults", "OptKeepBest",
        "OptKeepNoTrades", "OptKeepByDate", "OptKeepBySymbol", "OptByStrategy", "OptBySymbol",
        "OptMultiSaveAs", "OptTimeUnit", "OptTestLength", "OptTestInterval", "OptAnchor",
        "OptWalkForward", "OptClearResults", "OptNoDialog", "OptSummaryLog", "OptMutatePct",
    ), ("ignored", "Optimize workflow metadata; executed only by run_rts(mode='optimize')")),
    **dict.fromkeys(_RTS_UNMAPPED_EXECUTION_SETTINGS,
                   ("error", "result-affecting setting has no settled end-to-end import mapping")),
    **dict.fromkeys((
        # MarkToMarket: native receipt tests/fixtures/realtest_ws_lang/runtime45/investment_raw_false/native/parse.
        "Ambiguity", "QtyRound", "Compounded", "PriceRound", "MarkToMarket",
    ), ("error", "this is a strategy element, not a Settings item: unrecognized setting name; place it in a Strategy or Template")),
    **dict.fromkeys((
        "StatsRollover", "LogDetail", "LogFile", "SaveHistoryAs", "SaveStatsInclude",
        "ResultsByYear", "OptNoStats",
    ), ("error", "not supported yet; no execution mapping is claimed")),
    "RandomSeed": ("error", "random numbers in scripts are not supported yet"),
    "RiskFreeRate": ("error", "unrecognized setting name; use the distinct RiskFreeRateSym series setting"),
    "RiskFreeRateSym": ("applied", "imported data-only rate series with causal prior-close balance interest"),
    "Funding": ("applied", "PhotonTest extension, not RealTest: perpetual funding a long pays per share at each bar"),
    "Prices": ("applied", "PhotonTest extension, not RealTest: the bars' O H L C come from a catalog price dataset (for example mark_1h); V and the other columns stay"),
    "MinOrder": ("applied", "PhotonTest extension, not RealTest: MinOrder: specs refuses an entry below the exchange minimum (specs min_qty, market_min_qty, min_notional); exits are never blocked"),
    "EMAPrecision": ("applied", "PhotonTest extension, not RealTest: the EMA precision percent (RealTest's fixed 0.005) that sets the inline EMA/ATR/RSI/ADX window; 0 means full history"),
    "Calendar": ("applied", "PhotonTest extension, not RealTest: the exchange calendar (engine option calendar) for holidays, early closes and period ends"),
    "Dividends": ("applied", "PhotonTest extension, not RealTest: True pays the data's dividend column as cash on each ex-date (engine option corporate_action_policy)"),
    "IdleCash": ("applied", "PhotonTest extension, not RealTest: the interest that cash no position uses earns in a test: TBill, TBill - 0.5 or a percent a year"),
    **dict.fromkeys(("Currency", "CommCurrency"), ("applied", "the account's money, and the money a commission counts in")),
    "CurrencyCost": ("applied", "PhotonTest extension, not RealTest: the cost of changing money, in basis points of each amount"),
    "ShrinkToFit": ("applied", "PhotonTest extension, not RealTest: cut an entry to the room left under the Combined exposure caps instead of refusing it; the value is the smallest kept percent"),
    "TaxRates": ("applied", "PhotonTest extension, not RealTest: the report also shows the results after tax; no trade and no other number changes"),

}


def rts_setting_policy(name: str, *, active: bool = True) -> tuple[str, str]:
    outcome, reason = next((policy for key, policy in RTS_SETTINGS_POLICY.items()
                           if key.casefold() == name.casefold()),
                          ("error", "unknown RealTest setting"))
    if not active and (outcome != "error" or name.casefold() in {
        key.casefold() for key in (*_RTS_UNMAPPED_EXECUTION_SETTINGS, "RandomSeed", "RiskFreeRate")
    }):
        return "ignored", "inactive in a direct Photon test; source value is preserved"
    return outcome, reason


_FUNDING_RUNTIME_NAMES = {"shares", "side", "barsheld", "fillprice", "entryprice", "isexit", "positionsum"}


def rts_funding_expression(raw: str):
    """The parsed ``Settings Funding`` formula (an amount a long pays per share each bar)."""
    from photontest.expr_parser import parse_expression

    return parse_expression(normalize_imported_rts_expression(raw))


def _rts_commission_includes_funding(script: RTSScript, strategies: Sequence[RTSStrategy]) -> bool:
    """Whether an effective Commission reaches a funding column, Data or Library item."""
    pending = [raw for strategy in strategies if (raw := _ci_get(strategy.fields, "Commission"))]
    if not pending:
        return False
    definitions = {name.casefold(): expr for name, expr in {**script.data, **script.library}.items()}
    funding_items = {"funding_rate", "funding"}
    funding_file = False
    for name, expr in script.data_items:
        if name.casefold() == "datavaluefile":
            filename = Path(expr.strip().strip('"').replace("\\", "/")).name
            funding_file = "funding" in filename.casefold()
        elif "#datavaluefile" in expr.casefold() and funding_file:
            funding_items.add(name.casefold())

    seen = set()
    while pending:
        for word in referenced_identifiers(_masked(pending.pop())):
            name = word.casefold()
            if name in funding_items:
                return True
            if name in seen or name not in definitions:
                continue
            seen.add(name)
            if "funding" in name:
                return True
            pending.append(definitions[name])
    return False


def rts_funding_problem(raw: str, definitions: Mapping[str, str] | None = None,
                        dataset_columns: Sequence[str] = ()) -> str | None:
    """Why a ``Settings Funding`` formula is refused, or None: a bar formula without position state.

    ``definitions`` are the script's authored Data/Library items; the formula and every
    item it reaches are read for position and portfolio variables, and for the bound signal
    ``StoreValue`` columns ``dataset_columns``: Funding reads a dataset only through a direct
    ``StoreValue`` call, summed at the cash cutoff (``lower_funding_store_values``).
    """
    from photontest.expr_ast import Variable, walk
    from photontest.expr_parser import ExpressionSyntaxError

    try:
        raw = lower_funding_store_values(raw)[0]  # direct StoreValue calls: the cash columns
        tree = rts_funding_expression(raw)
    except (ValueError, ExpressionSyntaxError) as exc:
        return f"Settings Funding formula does not parse: {str(exc).splitlines()[0]}"
    by_name = {str(name).casefold(): str(value) for name, value in (definitions or {}).items()}
    texts, pending, seen = [], [raw], set()
    while pending:
        text = pending.pop()
        texts.append(text)
        for word in re.findall(r"[A-Za-z_][\w.]*", text):
            if word.casefold() in by_name and word.casefold() not in seen:
                seen.add(word.casefold())
                pending.append(by_name[word.casefold()])
    names = {node.name.casefold() for node in walk(tree) if isinstance(node, Variable)}
    names |= {word.casefold() for text in texts for word in re.findall(r"[A-Za-z_]\w*", text)}
    # Normalization renames S.xxx statistics (S.Equity -> equity), so read those in the authored text.
    authored = {name.casefold() for text in texts for name in re.findall(r"(?<![\w.])[ST]\.\w+", text, re.I)}
    runtime = sorted(authored | {name for name in names if name in _FUNDING_RUNTIME_NAMES})
    if runtime:
        return f"Settings Funding may not read position or portfolio variables: {', '.join(runtime)}"
    if names & {str(column).casefold() for column in dataset_columns}:
        return ("Settings Funding: StoreValue through a Data or Library item reads the signal cutoff (a settlement "
                "at the bar's end is first read by the next bar), so Funding would charge it one bar late; call "
                "StoreValue directly in the Funding formula, for example Funding: StoreValue(funding, rate_x_mark)")
    return None


def _apply_currency(settings: Mapping[str, Any], cfg: dict[str, Any], notes: list[ConfigNote]) -> None:
    """Settings Currency, CommCurrency and CurrencyCost: the account's money (Rust core only)."""
    given = {name: str(raw).strip() for name in ("Currency", "CommCurrency", "CurrencyCost") if (raw := _ci_get(settings, name)) is not None}
    rules = {"Currency": (r"[A-Za-z]{3}", "is a currency's three letters, such as EUR"),
             "CommCurrency": (r"(?i:instrument|account)", "must be Instrument or Account"),
             "CurrencyCost": (r"\d{1,3}(\.\d+)?|\.\d+", "is a number of basis points from 0, such as 3")}
    for name, text in given.items():
        if not re.fullmatch(rules[name][0], text) or "Currency" not in given:
            message = "needs a Currency line" if "Currency" not in given else rules[name][1]
            notes.append(_source_note("error", f"_portfolio.settings.{name}", f"Settings {name} {message}", text))
            return
    if given:
        options = cfg.setdefault("engine_options", {})
        options["currency"] = given["Currency"].upper()
        options.update({key: value for key, value in (("comm_currency", given.get("CommCurrency", "").lower()),
                                                      ("currency_cost_bps", float(given.get("CurrencyCost", 0)))) if value})
        notes.append(_source_note(
            "info", "_portfolio.settings.Currency",
            f"The account counts in {options['currency']}: prices stay in each symbol's own currency, and sizes, cash, costs and "
            "profit are converted at the daily rates of the European Central Bank, or of a pair in the script's data", given["Currency"]))


def _map_rts_execution_settings(
    source_model: RealTestSourceModel,
    rts_path: Path,
    cfg: dict[str, Any],
    notes: list[ConfigNote],
    *,
    csv_sources_mapped: bool = False,
    mode: str = "test",
) -> None:
    """Map exact execution settings and reject the rest instead of silently dropping them."""
    settings = source_model.execution_settings
    imports = source_model.import_settings
    for section, fields in settings.mode_fields.items():
        if section.casefold() == mode.casefold() + "settings":
            continue
        for key, value in fields.items():
            outcome, reason = rts_setting_policy(key, active=False)
            notes.append(_source_note(
                "error" if outcome == "error" else "info", f"_portfolio.settings.{section}.{key}",
                f"RealTest {section} setting '{key}' {'refused' if outcome == 'error' else 'ignored'}: {reason}",
                value,
            ))
    for key, value in settings.raw_fields.items():
        outcome, reason = rts_setting_policy(key)
        if outcome != "applied":
            notes.append(_source_note(
                "error" if outcome == "error" else "info", f"_portfolio.settings.{key}",
                f"RealTest setting '{key}' {'refused' if outcome == 'error' else 'ignored'}: {reason}",
                value,
            ))

    for name, option in (("EndOfTestExits", "liquidate_on_end"),
                         ("UseAvailableBars", "use_available_bars")):
        raw = _ci_get(settings.raw_fields, name)
        if raw is None:
            continue
        value = _parse_bool_or_none(raw)
        if value is None:
            notes.append(_source_note(
                "error", f"_portfolio.settings.{name}",
                f"RealTest {name} must be literal True or False", str(raw),
            ))
        else:
            cfg.setdefault("engine_options", {})[option] = value

    raw = _ci_get(settings.raw_fields, "EMAPrecision")
    if raw is not None:
        try:
            value = float(str(raw).strip())
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value >= 0:
            cfg.setdefault("engine_options", {})["rt_ema_precision_pct"] = value
            notes.append(_source_note(
                "info", "_portfolio.settings.EMAPrecision",
                "Settings EMAPrecision is a PhotonTest extension, not RealTest (fixed at 0.005): applied as the "
                "inline EMA/ATR/RSI/ADX precision percent; 0 reads the whole history",
                str(raw),
            ))
        else:
            notes.append(_source_note(
                "error", "_portfolio.settings.EMAPrecision",
                "Settings EMAPrecision must be a literal percent >= 0 (0 = full history)",
                str(raw),
            ))

    raw = _ci_get(settings.raw_fields, "Calendar")
    if raw is not None:
        name = str(raw).strip()
        try:
            import pandas_market_calendars as mcal

            mcal.get_calendar(name)
        except (RuntimeError, KeyError):
            notes.append(_source_note(
                "error", "_portfolio.settings.Calendar",
                f"Settings Calendar {name!r} is not a known exchange calendar (for example NYSE, XNYS, XLON)",
                str(raw),
            ))
        else:
            cfg.setdefault("engine_options", {})["calendar"] = name
            notes.append(_source_note(
                "info", "_portfolio.settings.Calendar",
                "Settings Calendar is a PhotonTest extension, not RealTest: applied as the engine calendar "
                "(holidays, early closes and period ends such as EndOfWeek)",
                str(raw),
            ))

    raw = _ci_get(settings.raw_fields, "Dividends")
    if raw is not None:
        value = _parse_bool_or_none(str(raw))
        if value is None:
            notes.append(_source_note(
                "error", "_portfolio.settings.Dividends", "Settings Dividends must be literal True or False",
                str(raw),
            ))
        elif value:
            cfg.setdefault("engine_options", {})["corporate_action_policy"] = "separate_actions"
            notes.append(_source_note(
                "info", "_portfolio.settings.Dividends",
                "Settings Dividends is a PhotonTest extension, not RealTest: on each ex-date a long receives "
                "Shares x dividend (the data's dividend column, cash per share) and a short pays it",
                str(raw),
            ))

    raw = _ci_get(settings.raw_fields, "IdleCash")
    if raw is not None:
        from photontest.engine.driver_accounting import idle_cash_terms

        others = [name for name in ("CashIntPct", "RiskFreeRateSym") if _ci_get(settings.raw_fields, name) is not None]
        try:
            idle_cash_terms(raw, _ci_get(settings.raw_fields, "Currency"))
            if others:
                raise ValueError(f"IdleCash and {others[0]} both set the interest on cash; keep one of them")
        except ValueError as exc:
            notes.append(_source_note("error", "_portfolio.settings.IdleCash", str(exc), str(raw)))
        else:
            cfg.setdefault("engine_options", {})["idle_cash"] = str(raw).strip()
            notes.append(_source_note(
                "info", "_portfolio.settings.IdleCash",
                "Settings IdleCash is a PhotonTest extension, not RealTest (Rust core only): the account earns this rate on "
                "cash no position uses. It counts in tests only; live, the broker pays its own interest",
                str(raw),
            ))

    _apply_currency(settings.raw_fields, cfg, notes)
    raw = _ci_get(settings.raw_fields, "ShrinkToFit")
    if raw is not None:
        try:
            value = float(str(raw).strip())
        except ValueError:
            value = math.nan
        if math.isfinite(value) and 0 <= value <= 100:
            cfg.setdefault("engine_options", {})["shrink_to_fit"] = value / 100.0
            notes.append(_source_note(
                "info", "_portfolio.settings.ShrinkToFit",
                "Settings ShrinkToFit is a PhotonTest extension, not RealTest (Rust core only): an entry that would "
                "breach a Combined exposure cap (MaxSymExp, MaxExposure, MaxNetExp, MinNetExp) is cut to the room "
                "left, never above its Quantity, and dropped when that is below this percent of it",
                str(raw),
            ))
        else:
            notes.append(_source_note(
                "error", "_portfolio.settings.ShrinkToFit",
                "Settings ShrinkToFit must be a literal percent from 0 to 100 (the smallest kept part of the order)",
                str(raw),
            ))

    raw = _ci_get(settings.raw_fields, "TaxRates")
    if raw is not None:
        from photontest.metrics.after_tax import tax_rates

        try:
            tax_rates(raw)  # the report reads it (realtest_execution.run_rts); nothing in the test does
        except ValueError as exc:
            notes.append(_source_note("error", "_portfolio.settings.TaxRates", f"Settings {exc}", str(raw)))

    # Omitted UseAvailableBars means False (RealTest's default) for every window:
    # base strategy/stop/Data fields and Library items alike.
    opts = cfg.setdefault("engine_options", {})
    opts.setdefault("use_available_bars", bool(imports.use_available_bars))
    opts["rt_library_use_available_bars"] = opts["use_available_bars"]
    # RealTest evaluates every bar and lets unavailable values propagate; strict
    # windows never delay the test start.
    opts["rt_execution_warmup"] = False

    if settings.bar_size is not None and str(settings.bar_size).strip():
        try:
            cfg.setdefault("engine_options", {})["timeframe"] = (
                _normalize_rts_execution_timeframe(settings.bar_size)
            )
        except ValueError as exc:
            notes.append(_source_note(
                "error", "_portfolio.settings.BarSize", str(exc),
                str(settings.bar_size),
            ))

    raw_days = _ci_get(settings.raw_fields, "DaysPerYear")
    if raw_days is not None:
        days = _coerce_int_or_float(str(raw_days))
        if days == 0:
            notes.append(_source_note(
                "error", "_portfolio.settings.DaysPerYear",
                "RealTest DaysPerYear 0 gives S.BPY=0 while interest still accrues (g_days_zero_daily/g_days_zero_hourly); Photon requires positive clock annualization, so zero is not mapped",
                str(raw_days),
            ))
        elif days not in (252, 365):
            notes.append(_source_note(
                "error", "_portfolio.settings.DaysPerYear",
                "RealTest DaysPerYear imports only as literal 252 or 365; other forms have no settled mapping",
                str(raw_days),
            ))
        elif cfg.get("engine_options", {}).get("timeframe", "1d") != "1d":
            notes.append(_source_note(
                "error", "_portfolio.settings.DaysPerYear",
                "DaysPerYear is mapped only for Daily tests; on intraday tests PhotonTest annualizes its strategy clock",
                str(raw_days),
            ))
        else:
            cfg.setdefault("engine_options", {})["trading_days_per_year"] = int(days)

    raw_account = _ci_get(settings.raw_fields, "AccountType")
    if raw_account is not None:
        account = str(raw_account).strip().casefold()
        if account not in ("cash", "margin"):
            notes.append(_source_note(
                "error", "_portfolio.settings.AccountType",
                "AccountType imports only as Margin or Cash; the CashSameDay/CashNextDay cash-account models are not "
                "supported yet",
                str(raw_account),
            ))
        else:
            cfg.setdefault("engine_options", {})["account_type"] = account
            if account == "cash":
                notes.append(_source_note(
                    "info", "_portfolio.settings.AccountType",
                    "AccountType Cash is a PhotonTest extension, not RealTest: no borrowing. A buy that costs more than "
                    "the account's cash is cut to what the cash pays for, and dropped when that is nothing",
                    str(raw_account),
                ))

    rate_symbol = _ci_get(settings.raw_fields, "RiskFreeRateSym")
    if rate_symbol is not None:
        rate_symbol = str(rate_symbol).strip()
        if not rate_symbol or rate_symbol.startswith("$"):
            notes.append(_source_note("error", "_portfolio.settings.RiskFreeRateSym",
                "RiskFreeRateSym requires an imported symbol without a $ prefix", rate_symbol))
        else:
            cfg.setdefault("engine_options", {}).update(
                _risk_free_rate_symbol=rate_symbol, account_interest_model="balances_v1")
    rate_options = (("CashIntPct", "cash_interest_rate_annual"),
                    ("MarginIntPct", "margin_interest_rate_annual"),
                    ("ShortLoanIntPct", "short_borrow_interest_rate_annual"),
                    ("ShortPrcdsIntPct", "short_proceeds_interest_rate_annual"))
    for name, option in rate_options:
        raw = _ci_get(settings.raw_fields, name)
        if raw is None:
            continue
        value = _coerce_int_or_float(str(raw))
        # The isolated native spread case has no reference series and accrues
        # zero. Do not generalize that observation to other spreads or a series.
        zero_cash_spread = (name == "CashIntPct" and value == -1
                            and _ci_get(settings.raw_fields, "RiskFreeRateSym") is None)
        signed_spread = rate_symbol and name in {"CashIntPct", "MarginIntPct"}
        if (value is None or not math.isfinite(value) or (value < 0 and not signed_spread)) and not zero_cash_spread:
            notes.append(_source_note(
                "error", f"_portfolio.settings.{name}",
                f"RealTest {name} requires a finite literal percent; negative cash/margin spreads require RiskFreeRateSym",
                str(raw),
            ))
        elif name == "ShortPrcdsIntPct" and rate_symbol and value != 0:
            notes.append(_source_note("error", f"_portfolio.settings.{name}",
                "RiskFreeRateSym with nonzero ShortPrcdsIntPct is not supported", str(raw)))
        elif name == "MarginIntPct" and value != 0 and str(raw_account or "").strip().lower() != "margin":
            notes.append(_source_note(
                "error", f"_portfolio.settings.{name}",
                "RealTest nonzero MarginIntPct requires explicit AccountType Margin",
                str(raw),
            ))
        else:
            cfg.setdefault("engine_options", {}).update({
                "account_interest_model": "balances_v1", option: 0.0 if zero_cash_spread else float(value) / 100.0,
            })
            if zero_cash_spread:
                notes.append(_source_note(
                    "info", f"_portfolio.settings.{name}",
                    "RealTest CashIntPct -1 without RiskFreeRateSym accrues zero (g_cash_negative_without_rfr); mapped to the existing zero cash-interest rate",
                    str(raw),
                ))

    date_input = _ci_get(settings.raw_fields, "DateInput")
    if date_input is not None:
        if date_input.strip().casefold() not in {"mdy", "dmy"}:
            notes.append(_source_note("error", "_portfolio.settings.DateInput",
                "Settings DateInput must be MDY or DMY", date_input))

    account_size = settings.account_size
    if account_size is not None and str(account_size).strip():
        value = _coerce_int_or_float(str(account_size))
        if value is None or value <= 0:
            notes.append(_source_note(
                "error", "_portfolio.settings.AccountSize",
                "RealTest AccountSize must be a positive numeric value before it can map to initial_capital",
                str(account_size),
            ))
        else:
            cfg["initial_capital"] = float(value)

    date_fields = (
        ("StartDate", "start_date", settings.start_date, None if csv_sources_mapped else imports.start_date),
        ("EndDate", "end_date", settings.end_date, None if csv_sources_mapped else imports.end_date),
    )
    for field_name, config_key, settings_value, import_value in date_fields:
        selected = settings_value if settings_value is not None and str(settings_value).strip() else import_value
        selected_path = (
            f"_portfolio.settings.{field_name}"
            if settings_value is not None and str(settings_value).strip()
            else f"_portfolio.import.{field_name}"
        )
        if settings_value is not None and import_value is not None:
            settings_date = _normalize_rts_date(str(settings_value), date_input=date_input or "MDY")
            import_date = _normalize_rts_date(str(import_value), date_input=date_input or "MDY")
            if settings_date is not None and import_date is not None and settings_date != import_date:
                notes.append(_source_note(
                    "error", f"_portfolio.{field_name}",
                    "Conflicting RealTest Settings and Import date values cannot be mapped unambiguously",
                    f"Settings={settings_value}; Import={import_value}",
                ))
        if selected is None or not str(selected).strip():
            continue
        if selected_path.startswith("_portfolio.settings.") and (
                (field_name == "EndDate" and str(selected).strip().casefold() == "latest") or
                (field_name == "StartDate" and str(selected).strip().casefold() == "earliest")):
            # The local source resolver below turns Latest into its final
            # available date so the ordinary portfolio end-date path applies.
            continue
        normalized = _normalize_rts_date(str(selected), date_input=date_input or "MDY")
        if normalized is None:
            notes.append(_source_note(
                "error", selected_path,
                f"RealTest {field_name} is not a valid ISO, MDY/DMY, or dd-mmm-year date",
                str(selected),
            ))
        else:
            cfg[config_key] = normalized

    # Import: DataFile is refused with the other Import controls above.
    data_files = (("_portfolio.settings.DataFile", settings.data_file),)
    for note_path, raw in (() if csv_sources_mapped else data_files):
        if raw is None or not str(raw).strip():
            continue
        candidate = Path(str(raw).strip().strip('"')).expanduser()
        if not candidate.is_absolute():
            candidate = (rts_path.parent / candidate).resolve()
        if candidate.is_file() and candidate.suffix.lower() in {".csv", ".parquet"}:
            mapped = str(candidate)
            existing = cfg.get("data_source")
            if existing is not None and str(existing) != mapped:
                notes.append(_source_note(
                    "error", note_path,
                    "Multiple RealTest DataFile values map to different Photon data sources",
                    str(raw),
                ))
            else:
                cfg["data_source"] = mapped
            continue
        notes.append(_source_note(
            "error", note_path,
            "RealTest DataFile cannot be mapped to an existing Photon CSV or Parquet source",
            str(raw),
        ))

    start_value = cfg.get("start_date")
    end_value = cfg.get("end_date")
    if start_value is not None and end_value is not None and str(start_value) > str(end_value):
        notes.append(_source_note(
            "error", "_portfolio",
            "RealTest StartDate is after EndDate",
            f"{start_value} > {end_value}",
        ))

    for key, value in settings.raw_fields.items():
        path = f"_portfolio.settings.{key}"
        if rts_setting_policy(key)[0] == "applied" and not any(
            note.level == "error" and note.path.casefold() == path.casefold() for note in notes
        ):
            notes.append(_source_note("info", path, f"RealTest setting '{key}' applied", value))


def _test_data_notes(script: RTSScript, strategies: list[RTSStrategy]) -> list[ConfigNote]:
    """Find trading dependencies without executing end-of-period TestData.

    Follow authored names through Data, Library and other TestData definitions.
    Even a disabled strategy is refused: enabling a gate must not silently change
    the meaning of an already-imported configuration.
    """
    model = script.source_model
    if "TestData" not in model.support_classes:
        return []
    test_names = {name.casefold() for name in model.test_data}
    definitions = {name.casefold(): expr for name, expr in
                   {**script.parameters, **script.data, **script.library, **model.test_data}.items()}
    library_names = {name.casefold() for name in script.library}

    def dependency(expr: str, visited: set[str]) -> list[str] | None:
        # Strings/symbol literals are not references to formula definitions.
        expr = re.sub(r'''"[^"\\]*(?:\\.[^"\\]*)*"|'[^'\\]*(?:\\.[^'\\]*)*'|\$[\w.]+|@[\w.]+''', "", _strip_comments(expr))
        for match in re.finditer(r"(?<![\w.])[A-Za-z_]\w*\b(?!\s*\.)", expr):
            token = match.group()
            key = token.casefold()
            if expr[match.end():].lstrip().startswith("(") and key not in library_names:
                continue
            if key in visited:
                continue
            if key in test_names:
                return [token]
            if key in definitions:
                chain = dependency(definitions[key], visited | {key})
                if chain:
                    return [token, *chain]
        return None

    notes = []
    trading_fields = [(strategy.name, strategy.fields) for strategy in strategies]
    for group in script.stats_groups:
        trading_fields.append((group.name, {
            **group.cap_expressions,
            **group.unsupported,
            "MaxEntries": group.max_entries or "",
            "MaxSameSym": group.max_same_symbol_raw or "",
            "MaxSameCat": group.max_same_category_raw or "",
        }))
    for name, fields in trading_fields:
        for field_name, expr in fields.items():
            disposition = strategy_element_disposition(field_name)
            if disposition is not None and disposition.disposition == "metadata":
                continue
            chain = dependency(expr, set())
            if chain:
                notes.append(_source_note(
                    "error", f"{name}.{field_name}",
                    "TestData trading dependency is unsupported: "
                    + " -> ".join([f"{name}.{field_name}", *chain])
                    + "; runtime TestData is not executed",
                    expr,
                ))
    if not notes:
        notes.append(_source_note(
            "info", "_portfolio.test_data", "TestData ignored: empty or unreferenced by trading fields; formulas are preserved",
            str(model.test_data),
        ))
    return notes


def _native_parse_refusals(expression: str) -> list[str]:
    """Find settled native-invalid identifiers, excluding comments and literals."""
    expression = re.sub(
        r'''"[^"\\]*(?:\\.[^"\\]*)*"|'[^'\\]*(?:\\.[^'\\]*)*'|\$[\w.]+|@[\w.]+''',
        " ", _strip_comments(expression),
    )
    identifiers = re.findall(
        r"(?<![\w.])(?:DaysHeld|S\.NumPos)(?![\w.])", expression, re.I,
    )
    numbers = re.findall(
        r"(?<![\w.])(?:\d[\d_]*(?:\.[\d_]*)?|\.[\d_]+)(?:[eE][+-]?[\d_]+)?(?![\w.])",
        expression,
    )
    return list(dict.fromkeys(identifiers + [number for number in numbers if "_" in number]))


def _native_parse_refusal_notes(script: RTSScript, *, mode: str = "test") -> list[ConfigNote]:
    """Refuse native parse failures before any source formula is normalized."""
    roots: list[tuple[str, str]] = []
    for section, fields in (
        ("data", script.data), ("library", script.library),
        ("parameters", script.parameters), ("test_data", script.source_model.test_data),
        ("Scan", script.source_model.workflows.scan_fields),
    ):
        roots.extend((f"_portfolio.{section}.{key}", value)
                     for key, value in fields.items()
                     if (section != "data" or key.casefold() not in {"barsize", "session", "datavaluefile"})
                     and not (mode == "scan" and section == "Scan" and key.casefold() == "sort"))
    for strategy in script.strategies:
        roots.extend((f"{strategy.name}.{key}", value)
                     for key, value in strategy.fields.items()
                     if key.casefold() not in {"using", "notes"})
    for group in script.stats_groups:
        fields = {**group.cap_expressions, **group.unsupported}
        fields.update({key: value for key, value in (
            ("MaxEntries", group.max_entries),
            ("MaxSameSym", group.max_same_symbol_raw),
            ("MaxSameCat", group.max_same_category_raw),
        ) if value is not None})
        roots.extend((f"{group.name}.{key}", value) for key, value in fields.items())
    roots.extend((f"_portfolio.{item.section}.{item.name}", item.formula)
                 for item in script.source_model.output_formulas)
    return [
        _source_note(
            "error", path,
            (f"parse error: numeric underscores are not allowed in {identifier!r}; "
             "refusing imported RTS execution" if "_" in identifier else
             f"parse error: {identifier} is an unrecognized syntax element; "
             "refusing imported RTS execution"), expression,
        )
        for path, expression in roots
        for identifier in _native_parse_refusals(expression)
    ]


def _native_statistic_refusal_notes(script: RTSScript) -> list[ConfigNote]:
    """Keep native scan failures and unmapped noncompounded TWEQ source-specific."""
    from photontest.expr_ast import Expr, FuncCall, Variable
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    from photontest.realtest_normalize import _preserve_quoted_literals, normalize_realtest_syntax

    definitions = {key.casefold(): str(value) for key, value in
                   {**_convert_parameters(script.parameters), **script.data, **script.library}.items()}
    strategies = {strategy.name.casefold(): strategy for strategy in script.strategies}
    combined_members = tuple(name for name, strategy in strategies.items() if not strategy.is_benchmark)
    groups = {group.name.casefold(): group.members for group in script.stats_groups}
    parsed = {}

    def reads(expression, scope, seen=frozenset()):
        if expression not in parsed:
            formula = re.sub(r'^\s*\{[^{}]*\}\s*', '', expression)
            text = normalize_realtest_syntax(_preserve_quoted_literals(
                _strip_comments(formula), lambda value: value.replace('<>', '!=')))
            parsed[expression] = parse_expression(text)
        def visit(node, current):
            if isinstance(node, FuncCall) and node.name.casefold() in {'extern', 'combined'}:
                if node.name.casefold() == 'combined' and len(node.args) == 1:
                    yield from visit(node.args[0], combined_members)
                    return
                if len(node.args) == 2 and isinstance(node.args[0], Variable) and node.args[0].name.startswith('@'):
                    ref = node.args[0].name.lstrip('@').casefold()
                    members = combined_members if ref == 'combined' else tuple(
                        member.casefold() for member in groups.get(ref, [ref]))
                    yield from visit(node.args[1], members)
                    return
            if isinstance(node, (Variable, FuncCall)):
                name = node.name.casefold()
                if name in definitions and name not in seen:
                    yield from reads(definitions[name], current, seen | {name})
                elif isinstance(node, Variable) and name.startswith('s.'):
                    yield name, current
            if isinstance(node, _EXPR_TYPES):
                for item in fields(node):
                    child = getattr(node, item.name)
                    for value in child if isinstance(child, tuple) else (child,):
                        if isinstance(value, _EXPR_TYPES):
                            yield from visit(value, current)
        yield from visit(parsed[expression], scope)

    roots = [(f'_portfolio.TestScan.{item.name}', item.formula, (), True)
             for item in script.source_model.output_formulas if item.section == 'TestScan']
    roots.extend((f'{strategy.name}.{key}', value, (strategy.name.casefold(),), False)
                 for strategy in script.strategies for key, value in strategy.fields.items()
                 if key.casefold() not in {'using', 'notes', 'allocation'})
    notes = []
    for path, expression, scope, scan in roots:
        # Avoid parsing unrelated transport metadata or unsupported formula forms.
        if not re.search(r'\bS\.(?:Equity|FreeCash|Alloc|StartEquity|TWEQ)\b', expression, re.I) and not definitions:
            continue
        try:
            found = set(reads(expression, scope))
        except (ValueError, SyntaxError, ExpressionSyntaxError):
            continue  # Ordinary import validation owns malformed expressions.
        for stat, members in sorted(found):
            label = next(name for name in ('Equity', 'FreeCash', 'Alloc', 'StartEquity', 'TWEQ')
                         if name.casefold() == stat[2:]) if stat in {
                             's.equity', 's.freecash', 's.alloc', 's.startequity', 's.tweq'} else stat[2:]
            compounded = bool(members) and all(member in strategies and
                _parse_bool_or_none(_ci_get(strategies[member].fields, 'Compounded')) is True
                for member in members)
            if scan and (stat in {'s.equity', 's.freecash', 's.alloc', 's.startequity'} or
                         stat == 's.tweq' and not compounded):
                # Native scan runs fail on these reads; backtests do not evaluate
                # TestScan, so a warning keeps ordinary imports usable.
                notes.append(_source_note('warning', path,
                    f'TestScan {label} reads a statistic a scan does not have; '
                    'PhotonTest does not run TestScan, so the backtest is unaffected', expression))
            elif not scan and stat == 's.freecash':
                notes.append(_source_note('error', path,
                    'S.FreeCash in a trading formula is refused: its timing, interest ownership, '
                    'historical state and futures collateral are not supported yet', expression))
    return notes


def _detect_pattern_notes(expr: str, *, strategy: str, field: str) -> list[ConfigNote]:
    if not expr:
        return []
    notes: list[ConfigNote] = []
    if _EXTERN_SYM.search(expr):
        notes.append(
            _cn(
                "info",
                strategy,
                field,
                "Extern($SYMBOL, ...) detected; maps to the public library symbol-broadcast evaluation contract",
                expr,
            )
        )
    if _EXTERN_GRP.search(expr):
        notes.append(
            _cn(
                "info",
                strategy,
                field,
                "Extern(@group, ...) detected; requires cross-strategy gating wiring for full parity",
                expr,
            )
        )
    if _COMBINED_PS.search(expr):
        if _ORDER_SUM.search(expr):
            notes.append(
                _cn(
                    "warning",
                    strategy,
                    field,
                    "Combined(PositionSum + OrderSum(...)) allocator constraint detected; Photon lowers the exact supported OrderSum subcase with working orders counted from creation",
                    expr,
                )
            )
        else:
            notes.append(
                _cn(
                    "info",
                    strategy,
                    field,
                    "Combined(PositionSum(...)) allocator constraint detected; the exact canonical opposite-side gate is lowered directly by the Photon compiler",
                    expr,
                )
            )
    if _NETEXP_LONG_CAP.search(expr) or _NETEXP_SHORT_CAP.search(expr):
        notes.append(
            _cn(
                "info",
                strategy,
                field,
                "Directional NetExp exposure-cap SetupSkip detected; the Photon compiler lowers the exact maxlong/maxshort clause when the resolved cap matrix is symbol-invariant, otherwise it stays runtime-evaluated",
                expr,
            )
        )
    if _RANK_EXTRA.search(expr):
        notes.append(
            _cn(
                "warning",
                strategy,
                field,
                "#rank Extra detected; ensure external 'Extra' column exists in dataset",
                expr,
            )
        )
    return notes


def _authored_date_context_note(script: RTSScript) -> ConfigNote | None:
    """Block unproved date context while allowing proven intraday ``BarDate`` use."""
    authored_fields: list[tuple[str, object, bool]] = []
    authored_fields.extend(
        (f"_portfolio.data.{key}", value, True) for key, value in script.data.items()
    )
    authored_fields.extend(
        (f"_portfolio.library.{key}", value, True)
        for key, value in script.library.items()
    )
    authored_fields.extend(
        (f"_portfolio.parameters.{key}", value, False)
        for key, value in script.parameters.items()
    )
    for strategy in script.strategies:
        authored_fields.extend(
            (f"{strategy.name}.{key}", value, True)
            for key, value in strategy.fields.items()
        )
    source_fields = script.source_model.to_dict()
    source_fields.pop("test_data", None)  # Preserved metadata, never executed.
    source_fields["output_formulas"] = [
        item for item in source_fields.get("output_formulas", [])
        if item.get("section", "").casefold() != "testscan"
    ]
    authored_fields.append(("_portfolio.realtest_source", source_fields, False))

    settings_bar_size = script.source_model.execution_settings.bar_size
    try:
        settings_timeframe = _normalize_data_bar_size(settings_bar_size)
    except (TypeError, ValueError):
        settings_timeframe = None
    # Daily and intraday BarDate is the bar's own date, a plain causal value
    # (native c_bardate_* cases); weekly/monthly period dates are unsettled.
    bar_date_clock = settings_timeframe not in {None, "1w", "1mo"}
    daily_clock = settings_timeframe == "1d"

    def strings(path: str, value: object):
        if isinstance(value, dict):
            for key, child in value.items():
                yield from strings(f"{path}.{key}", child)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                yield from strings(f"{path}[{index}]", child)
        elif isinstance(value, str):
            yield path, value

    # RealTest has no PeriodSelected element: the name is the script's own item
    # (native c_periodselected_*), executable like any other Data/Library formula.
    own_period_selected = any(str(key).casefold() == "periodselected"
                              for key in (*script.data, *script.library))
    blocked_matches: list[str] = []
    blocked_period_selected = False
    for root, authored, bar_date_allowed in authored_fields:
        for path, value in strings(root, authored):
            if _PERIOD_SELECTED.search(value) and not (own_period_selected and bar_date_allowed):
                blocked_period_selected = True
                blocked_matches.append(f"{path}: {value}")
            # The Daily Days(EntryDate, BarDate) holding recipe stays refused: its
            # same-bar EntryDate timing is unsettled (cD findings).
            if _BARDATE.search(value) and not (
                bar_date_allowed and bar_date_clock
                and not (daily_clock and re.search(r"\bEntryDate\b", value, re.I))
            ):
                blocked_matches.append(f"{path}: {value}")
    matches = list(dict.fromkeys(blocked_matches))
    if not matches:
        return None
    if blocked_period_selected:
        message = (
            "Authored PeriodSelected cannot be imported because Photon cannot prove the "
            "RealTest date-selection context. Replace it with explicit Photon date/session "
            "options or a documented migration recipe; native Photon date expressions "
            "remain supported."
        )
    else:
        message = (
            "Authored BarDate cannot be imported here: Daily and intraday BarDate formulas "
            "are supported, but weekly/monthly period dates, the Daily Days(EntryDate, BarDate) "
            "holding recipe and non-executed sections are unsettled. Native Photon date "
            "expressions remain supported; replace it with explicit Photon date/session "
            "options or a documented migration recipe."
        )
    return _cn(
        "error",
        "_portfolio",
        "date_context",
        message,
        "\n".join(matches),
    )


def _convert_library(
    data_vars: dict[str, str],
    library_vars: dict[str, str],
    notes: list[ConfigNote],
) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in data_vars.items():
        expr = normalize_imported_rts_expression(v, resolve_functions=True)
        out[k] = expr
        notes.extend(_detect_pattern_notes(expr, strategy="_portfolio", field=f"data.{k}"))
    for k, v in library_vars.items():
        expr = normalize_imported_rts_expression(v, resolve_functions=True)
        out[k] = expr
        notes.extend(_detect_pattern_notes(expr, strategy="_portfolio", field=f"library.{k}"))
    return out


def _bare_volrank_notes(script: RTSScript) -> list[ConfigNote]:
    """Warn when RealTest's cross-sectional VolRank name would resolve as a bare name."""
    if any(
        str(name).lower() == "volrank"
        for namespace in (script.data, script.library)
        for name in namespace
    ):
        return []

    notes: list[ConfigNote] = []
    fields_by_strategy = [
        (strategy.name, strategy.fields) for strategy in script.strategies
    ]
    for strategy, fields in fields_by_strategy:
        for field, raw in fields.items():
            expr = str(raw or "")
            if _BARE_VOLRANK.search(expr):
                notes.append(
                    _cn(
                        "warning",
                        strategy,
                        field,
                        "Bare VolRank is ambiguous: Photon VolRank(n) is a rolling indicator. "
                        "For RealTest's cross-sectional rank, add `Library: VolRank: #rank MA(V*C, n)` "
                        "and reference VolRank as the library value.",
                        expr,
                    )
                )
    return notes


def convert_imported_rts_commission(raw: str | None) -> dict[str, Any]:
    """Map an authored per-fill currency commission through the import path."""
    if raw is None or not str(raw).strip():
        return {}
    commission_num = _coerce_int_or_float(str(raw))
    if commission_num is not None and commission_num >= 0:
        return {"commission_fixed": float(commission_num)}
    return {"commission": normalize_imported_rts_expression(
        str(raw), resolve_functions=True
    )}


def _convert_strategy(
    rts: RTSStrategy,
    params: dict[str, int | float | str],
    notes: list[ConfigNote],
    *,
    combined_shares_is_current: bool = False,
    library: Mapping[str, str] | None = None,
    data_names: Sequence[str] = (),
) -> dict[str, Any]:
    merged = dict(rts.fields or {})

    # Check the merged template+strategy mapping because templates commonly carry
    # sizing and costs. Every authored field must have one explicit disposition.
    for raw_key, raw_value in merged.items():
        key = str(raw_key).strip()
        if not key or key.startswith("_"):
            continue
        if key.lower() == "session":
            # Session has a dedicated transport field below rather than an
            # expression disposition.
            continue
        if key.lower() == "symbols" and _parse_bool_or_none(_ci_get(merged, "DynamicSizing")) is True:
            # a target strategy's Symbols: (kept by _lower_effective_shorthand) is its symbol scope, set below
            continue
        disposition = strategy_element_disposition(key)
        if disposition is None:
            notes.append(
                _cn(
                    "error",
                    rts.name,
                    key,
                    f"Unknown or unclassified RealTest strategy element '{key}'; "
                    "execution is blocked until it has an explicit disposition",
                    str(raw_value).strip(),
                )
            )
        elif disposition.disposition == "unsupported":
            notes.append(
                _cn(
                    "error",
                    rts.name,
                    key,
                    f"RealTest strategy element '{disposition.name}' is NOT applied by this "
                    f"importer because it {disposition.reason}",
                    str(raw_value).strip(),
                )
            )
        elif disposition.disposition == "metadata":
            notes.append(
                _cn(
                    "info",
                    rts.name,
                    key,
                    f"'{disposition.name}' is {disposition.reason}",
                    str(raw_value).strip(),
                )
            )

    # step 7 (f7a): S.Equity / Combined(S.Equity) in a formula (Allocation keeps its basis forms)
    merged = {
        key: (_map_equity_refs(value) if isinstance(value, str)
              and str(key).strip().casefold() != "allocation" else value)
        for key, value in merged.items()
    }

    out: dict[str, Any] = {"name": rts.name, "strategy_type": "dsl", "indicators": []}

    session_raw = _ci_get(merged, "Session")
    if session_raw is not None:
        session_name = str(session_raw).strip()
        if not session_name:
            notes.append(_cn(
                "error", rts.name, "Session",
                "Strategy Session must be a non-empty named-session reference",
                str(session_raw),
            ))
        else:
            out["session"] = session_name

    side_raw = _ci_get(merged, "Side") or "long"
    side = str(side_raw).strip().lower()
    if side not in {"long", "short"}:
        notes.append(_cn(
            "error",
            rts.name,
            "Side",
            "Unsupported RealTest Side; expected exactly long or short",
            str(side_raw),
        ))
        side = "long"
    out["side"] = side

    tracker_raw = _ci_get(merged, "Tracker")
    if tracker_raw is not None:
        tracker_value = str(tracker_raw).strip().lower()
        if tracker_value == "true":
            out["is_tracker"] = True
            notes.append(_cn(
                "warning", rts.name, "Tracker",
                "Tracker: True is a Photon extension for a standalone tracker; "
                "Tracker: Visible or Hidden creates an additional tracker",
                str(tracker_raw),
            ))
        elif tracker_value in {"hidden", "visible"}:
            pass  # Native convenience syntax is expanded once by import_rts.
        elif tracker_value in {"false", "none"}:
            out["is_tracker"] = False
        else:
            notes.append(
                _cn(
                    "error",
                    rts.name,
                    "Tracker",
                    "Tracker must be a static Tracker value: True, False, None, Hidden, or Visible; expressions are not supported",
                    str(tracker_raw),
                )
            )

    each_bar_raw = _ci_get(merged, "EntrySkipEachBar")
    if each_bar_raw is not None:
        each_bar_value = str(each_bar_raw).strip().lower()
        if each_bar_value in {"true", "1"}:
            out["entry_skip_each_bar"] = True
            notes.append(_cn(
                "warning", rts.name, "EntrySkipEachBar",
                "EntrySkipEachBar is a Photon extension: EntrySkip runs on the test clock at every bar a resting "
                "entry waits, on the previous bar's close; without it EntrySkip is checked once",
                str(each_bar_raw),
            ))
        elif each_bar_value not in {"false", "0"}:
            notes.append(_cn(
                "error", rts.name, "EntrySkipEachBar",
                "EntrySkipEachBar must be True or False; expressions are not supported", str(each_bar_raw),
            ))

    qty_type_raw = str(_ci_get(merged, "QtyType") or "Shares").strip()
    qty_type_map = {
        "shares": "shares",
        "value": "money",
        "percent": "percent",
        # PhotonTest extension for DynamicSizing strategies: a fraction of equity (0.25 = 25 %), never divided by 100
        "weight": "weight",
    }
    qty_type = qty_type_map.get(qty_type_raw.lower())
    if qty_type == "weight" and _parse_bool_or_none(_ci_get(merged, "DynamicSizing")) is not True:
        notes.append(_cn("error", rts.name, "QtyType",
                         "QtyType: Weight is a PhotonTest extension for DynamicSizing: True strategies", qty_type_raw))
        qty_type = "shares"
    elif qty_type is None:
        notes.append(
            _cn(
                "error",
                rts.name,
                "QtyType",
                "Unsupported RealTest QtyType; expected Shares, Value, or Percent",
                qty_type_raw,
            )
        )
        qty_type = "shares"
    out["qty_type"] = qty_type

    expr_field_map = _EXPR_FIELD_MAP
    order_tifs: dict[str, str] = {}
    tif_sources = {
        "EntryLimit": "entry_order_tif",
        "EntryStop": "entry_order_tif",
        "ExitLimit": "exit_limit_tif",
        "ExitStop": "exit_stop_tif",
    }
    for src, dst in expr_field_map.items():
        raw = _ci_get(merged, src)
        if (src == "ExitRule" and (raw is None or str(raw).strip() == "")
                and _parse_bool_or_none(_ci_get(merged, "DynamicSizing")) is not True):
            # Native d_strategy_no_exitrule / d_bench_no_exitrule: without an
            # ExitRule the position is held until another exit or end of test.
            raw = "0"
            notes.append(_cn("info", rts.name, src, "Omitted ExitRule imported as 0: "
                             "RealTest holds the position until another exit or the end of the test", ""))
        if raw is None or str(raw).strip() == "":
            continue
        expression_text, tif, tif_error = _extract_order_tif_attribute(
            str(raw), field_name=src
        )
        if tif_error is not None:
            notes.append(_cn("error", rts.name, src, tif_error, str(raw)))
        if tif is not None:
            tif_target = tif_sources.get(src)
            if tif_target is None:
                notes.append(
                    _cn(
                        "error",
                        rts.name,
                        src,
                        "TIF attributes are supported only on EntryLimit, EntryStop, ExitLimit, or ExitStop",
                        str(raw),
                    )
                )
            else:
                # A Day attribute on either half of a stop-limit entry makes
                # the complete entry order session-resting.
                prior = order_tifs.get(tif_target)
                if prior == "day" or tif == "day":
                    order_tifs[tif_target] = "day"
                else:
                    order_tifs[tif_target] = "bar"
        expr = normalize_imported_rts_expression(
            expression_text, resolve_functions=True
        )
        if src in {"EntrySetup", "ExitRule"}:
            quoted_truth = _quoted_condition_truth(expression_text)
            if quoted_truth is not None:
                expr = quoted_truth
        if src == "EntrySetup":
            expr = strip_shares0_gates(expr)
        if src == "ExitTradeValue":  # the engine reads this field after the fill, when exit_num counts it
            expr = expr.replace("(exit_num + 1)", "ExitNum")
        out[dst] = expr
        notes.extend(_detect_pattern_notes(expr, strategy=rts.name, field=dst))
    for tif_field, value in order_tifs.items():
        if value == "day":
            out[tif_field] = value

    ignore_dividends_raw = _ci_get(merged, "IgnoreDividends")
    if ignore_dividends_raw is not None:
        value = _parse_bool_or_none(str(ignore_dividends_raw))
        if value is None:
            notes.append(_cn("error", rts.name, "IgnoreDividends",
                             "IgnoreDividends requires a literal Boolean", str(ignore_dividends_raw)))
        else:
            out["ignore_dividends"] = value

    max_same_cat_raw = _ci_get(merged, "MaxSameCat")
    if max_same_cat_raw is not None and str(max_same_cat_raw).strip():
        max_same_cat_value = _static_nonnegative_scalar(
            str(max_same_cat_raw), params
        )
        if (
            max_same_cat_value is None
            or float(int(max_same_cat_value)) != float(max_same_cat_value)
        ):
            notes.append(_cn(
                "error",
                rts.name,
                "MaxSameCat",
                "MaxSameCat must resolve to a static non-negative integer",
                str(max_same_cat_raw),
            ))
        else:
            out["max_same_cat"] = int(max_same_cat_value)
            if "category" not in out:
                notes.append(_cn(
                    "error", rts.name, "MaxSameCat",
                    "MaxSameCat requires a Category expression", str(max_same_cat_raw)
                ))

    # R-a: RealTest Commission is a per-entry/per-exit formula in currency units. Preserve
    # the existing scalar fast path for a bare nonnegative number; formulas, including a
    # negative numeric credit, use the compiled expression path. Credits are intentional and
    # are not rejected.
    out.update(convert_imported_rts_commission(_ci_get(merged, "Commission")))

    timing_field_map = {
        "EntryTime": ("entry_time", normalize_entry_time),
        "ExitTime": ("exit_time", lambda v, *, default=None: normalize_exit_rule_time(v, default=default, rts=True)),
        "ExitLimitTime": ("exit_limit_time", lambda v, *, default=None: normalize_exit_order_time(v, default=default, field_name="exit_limit_time")),
        "ExitStopTime": ("exit_stop_time", lambda v, *, default=None: normalize_exit_order_time(v, default=default, field_name="exit_stop_time")),
    }
    for src, (dst, normalize_fn) in timing_field_map.items():
        raw = _ci_get(merged, src)
        if raw is None or str(raw).strip() == "":
            continue
        if src == "ExitTime" and str(raw).strip().casefold() == "intraday":
            # A market ExitRule exit has no intraday price: native exits it at the next open
            # (control wave_v/exit_time_intraday).
            out[dst] = "next_open"
            notes.append(_cn("info", rts.name, "ExitTime",
                             "ExitTime: Intraday exits an ExitRule at the next open, as RealTest", str(raw)))
            continue
        out[dst] = normalize_fn(str(raw), default=None)

    strategy_bar_size = _ci_get(merged, "BarSize")
    if strategy_bar_size is not None and str(strategy_bar_size).strip():
        from photontest.engine.strategy_clock import normalize_strategy_bar_size
        try:
            strategy_timeframe = _normalize_data_bar_size(strategy_bar_size)
            if strategy_timeframe in {"1d"} or strategy_timeframe in {
                "1m", "2m", "5m", "10m", "15m", "20m", "30m", "1h", "4h", "8h",
            }:
                # An authored RealTest Strategy BarSize is an explicit decision
                # clock.  Preserve daily as 1d rather than letting it inherit
                # an intraday Settings clock.
                out["decision_timeframe"] = strategy_timeframe
            else:
                # Keep the existing completed-period path for weekly/monthly.
                out["bar_size"] = normalize_strategy_bar_size(strategy_bar_size)
                notes.append(_cn(
                    "info",
                    rts.name,
                    "bar_size",
                    "Non-daily BarSize uses Photon-native completed-period timing",
                    str(strategy_bar_size),
                ))
        except ValueError as exc:
            notes.append(_cn(
                "error", rts.name, "bar_size", str(exc), str(strategy_bar_size)
            ))

    max_positions_value = _ci_get(merged, "MaxPositions")
    max_positions_raw = str(max_positions_value or "").strip()
    max_positions_num: int | None = None
    if max_positions_value is None:
        max_positions_num = REALTEST_UNLIMITED_POSITIONS
    else:
        maybe = _safe_eval_numeric(max_positions_raw, params)
        if maybe is not None and math.isfinite(maybe):
            # Native a_maxpos_25/32/37/round: a fractional limit rounds half up.
            max_positions_num = int(math.floor(maybe + 0.5))
    if max_positions_num is None or max_positions_num < 0:
        notes.append(
            _cn(
                "error",
                rts.name,
                "max_positions",
                f"Could not safely resolve MaxPositions='{max_positions_raw}'; the diagnostic "
                "preview uses the unlimited sentinel but executable loading must refuse this import",
                max_positions_raw,
            )
        )
        max_positions_num = REALTEST_UNLIMITED_POSITIONS
    out["max_positions"] = max_positions_num
    max_per_turn_raw = str(_ci_get(merged, "MaxPerTurn") or "").strip()
    if max_per_turn_raw:
        max_per_turn_value = _safe_eval_numeric(max_per_turn_raw, params)
        if max_per_turn_value is None or not math.isfinite(max_per_turn_value) or max_per_turn_value < 0:
            notes.append(_cn("error", rts.name, "MaxPerTurn", "Could not safely resolve MaxPerTurn; the Turns policy was not imported for this strategy", max_per_turn_raw))
        else:
            # Native zero means unlimited for this turn; fractional counts use
            # the same half-up coercion as MaxPositions (native turn_* controls).
            count = int(math.floor(max_per_turn_value + 0.5))
            out["max_per_turn"] = count if count > 0 else REALTEST_UNLIMITED_POSITIONS
    else:
        out["max_per_turn"] = 1
    strategy_score_raw = _ci_get(merged, "StrategyScore")
    if strategy_score_raw is not None and str(strategy_score_raw).strip():
        strategy_score_value = _safe_eval_numeric(strategy_score_raw, params)
        if strategy_score_value is None:
            out["strategy_score"] = normalize_imported_rts_expression(str(strategy_score_raw), resolve_functions=True)
        else:
            out["strategy_score"] = float(strategy_score_value)
    reduce_raw = _ci_get(merged, "Reduce")
    if reduce_raw is not None and str(reduce_raw).strip():
        from photontest.engine.input_columns import known_word

        # Word Booleans stay Booleans; True and numeric 1 both mean a $1 floor.
        reduce_value = _parse_bool_or_none(reduce_raw) if str(reduce_raw).strip() not in {"0", "1"} else None
        if reduce_value is not None:
            out["reduce"] = bool(reduce_value)
        else:
            reduce_text = str(reduce_raw)
            reduce_number = _safe_eval_numeric(reduce_text, params)
            if reduce_number is not None and math.isfinite(reduce_number) and reduce_number >= 0.0:
                out["reduce"] = float(reduce_number)
            else:
                # A failed constant evaluation (e.g. 1 / 0) is not a runtime formula.
                names = _safe_numeric_dependencies(reduce_text)
                static_names = {name.casefold() for name in params}
                own = static_names | {name.casefold() for name in (*(library or {}), *data_names)}
                refs = {name.casefold() for name in names} if names is not None else set()
                runtime = names is None or bool(refs - static_names) and all(name in own or known_word(name) for name in refs)
                runtime = runtime and reduce_text.strip().casefold() not in {"inf", "-inf", "+inf", "nan"}
                if reduce_number is None and runtime:
                    out["reduce"] = normalize_imported_rts_expression(reduce_text, resolve_functions=True)
                else:
                    notes.append(_cn("error", rts.name, "Reduce",
                                     "Reduce requires a Boolean, a finite non-negative dollar value, or a valid formula",
                                     reduce_text))

    max_setups_raw = str(_ci_get(merged, "MaxSetups") or "").strip()
    if max_setups_raw:
        maybe_num = _safe_eval_numeric(max_setups_raw, params)
        if maybe_num is not None:
            out["max_setups"] = int(math.floor(maybe_num + 0.5))
        else:
            out["max_setups"] = normalize_imported_rts_expression(max_setups_raw, resolve_functions=True)

    qty_raw = str(_ci_get(merged, "Quantity") or "").strip()
    if qty_raw:
        static_qty = _safe_eval_numeric(qty_raw, params)
        if static_qty is None:
            quantity_expr = normalize_imported_rts_expression(qty_raw, resolve_functions=True)
            if qty_type == "percent":
                quantity_expr = f"({quantity_expr}) / 100"
            out["quantity_expr"] = quantity_expr
            notes.extend(_detect_pattern_notes(out["quantity_expr"], strategy=rts.name, field="quantity_expr"))
        else:
            if qty_type == "percent":
                static_qty = static_qty / 100.0
            out["quantity"] = float(static_qty)
    if qty_type == "percent" and "qty_final" in out:
        # SB-8: QtyFinal is in QtyType units, so a Percent QtyFinal is in percentage points too
        out["qty_final"] = f"({out['qty_final']}) / 100"
    if "quantity" not in out and "quantity_expr" not in out:
        # RealTest's omitted Quantity invests 100% of the current allocation, whatever the QtyType. Photon exposes
        # that sizing basis to the executable quantity expression as ``equity``.
        if qty_type == "percent":
            out["quantity"] = 1.0
        else:
            out["quantity_expr"] = "equity" if qty_type == "money" else "equity / C"

    # Photon stores partial-exit quantities as a fraction of the currently open
    # position. RealTest authors absolute share quantities, so translate at the
    # import boundary instead of exposing two ambiguous runtime conventions.
    for src, dst in (
        ("ExitQty", "exit_qty"),
        ("ExitLimitQty", "exit_limit_qty"),
        ("ExitStopQty", "exit_stop_qty"),
    ):
        raw = _ci_get(merged, src)
        if raw is None or not str(raw).strip():
            continue
        absolute_qty = normalize_imported_rts_expression(
            str(raw), resolve_functions=True
        )
        # Native partial_scoped_extern/combined confirm the self/sole-strategy
        # scopes. Wider books require an aggregate position quantity, which
        # the existing exit context does not supply.
        def lower_current_scope(text):
            text = re.sub(
                rf"\bExtern\s*\(\s*@{re.escape(rts.name)}\s*,\s*Shares\s*\)",
                "position_shares", text, flags=re.I,
            )
            if combined_shares_is_current:
                text = re.sub(r"\bCombined\s*\(\s*Shares\s*\)",
                              "position_shares", text, flags=re.I)
            return text
        absolute_qty = _preserve_quoted_literals(absolute_qty, lower_current_scope)
        from photontest.expr_ast import FuncCall, Variable, walk
        from photontest.expr_parser import parse_expression
        if any(
            isinstance(node, FuncCall) and node.name in {"extern", "combined"}
            and any(isinstance(ref, Variable) and ref.name.lower() == "shares"
                    for ref in walk(node))
            for node in walk(parse_expression(absolute_qty))
        ):
            notes.append(_cn(
                "error", rts.name, src,
                "Scoped Shares outside the current/sole strategy requires aggregate "
                "position quantities unavailable in the exit context; only self and "
                "single-strategy scopes are supported", str(raw),
            ))
        # In an exit quantity Shares is the open position, rather than the
        # entry-fill context used by the generic Shares runtime alias.
        absolute_qty = _preserve_quoted_literals(
            absolute_qty, lambda text: re.sub(r"(?<![\w.])Shares\b", "position_shares", text, flags=re.I)
        )
        round_raw = str(_ci_get(merged, "QtyRound") or "1").strip()
        round_step = _safe_eval_numeric(round_raw, params)
        if round_step is None:
            notes.append(_cn(
                "error", rts.name, src,
                "Partial exit quantities with dynamic QtyRound are not imported: "
                "the rounding step to use when it changes is not supported "
                "and cannot be mapped to the existing static rounding", str(raw),
            ))
        elif round_step > 0 and not (
            (constant_qty := _safe_eval_numeric(str(raw), params)) is not None
            and math.isfinite(constant_qty)
            and constant_qty / round_step == math.floor(constant_qty / round_step)
        ):
            # RealTest rounds exit shares to the nearest lot, halves up (also a half that is short by float dust:
            # 50 * 0.29 sells 15), before converting to Photon's fraction. A full exit drains its residual.
            absolute_qty = (
                f"if(({absolute_qty}) >= position_shares, position_shares, "
                f"((({absolute_qty}) * {float(1 / round_step)!r} + 0.500000001) // 1) * {float(round_step)!r})"
            )
        out[dst] = f"min(1, max(0, ({absolute_qty}) / position_shares))"
        notes.extend(_detect_pattern_notes(out[dst], strategy=rts.name, field=dst))

    dynamic_sizing_raw = _ci_get(merged, "DynamicSizing")
    if dynamic_sizing_raw is not None and str(dynamic_sizing_raw).strip():
        enabled = _parse_bool_or_none(dynamic_sizing_raw)
        if enabled is None:
            notes.append(
                _cn(
                    "error",
                    rts.name,
                    "DynamicSizing",
                    "Ambiguous DynamicSizing value; expected True or False",
                    str(dynamic_sizing_raw),
                )
            )
        elif enabled:
            out["position_mode"] = "target"
            events = {event: _ci_get(merged, field) for event, field in _TARGET_EVENT_ITEMS}
            events = {event: str(text).strip() for event, text in events.items()
                      if text is not None and str(text).strip()}
            # Symbols: (lowered in _lower_effective_shorthand) is the target strategy's symbol scope
            scope = _ci_get(merged, "Symbols")
            if scope is not None and str(scope).strip():
                out["symbols"] = [part.strip() for part in str(scope).split(",") if part.strip()]
            for field, as_is, instead in (  # as_is: whether the value says what the mode does anyway
                ("Side", lambda raw: raw.casefold() == "long", "a target above 0 is long, below 0 short"),
                ("MaxPositions", lambda raw: False, "give the symbols that are not wanted the target 0"),
                ("MaxSetups", lambda raw: False, "give the symbols that are not wanted the target 0"),
                ("AllowNoVolume", _parse_literal_bool_or_none,
                 "it trades on a bar without volume too, and only a strategy with EntrySetup waits"),
                ("Allocation", lambda raw: _bounded_allocation(_library_formula(raw, library), params) == ("combined", 1.0, False),
                 "a target is sized on the account; put a factor in Quantity"),
                ("Compounded", _parse_literal_bool_or_none,
                 "a target is sized on the account; for a fixed size write QtyType: Value and an amount"),
                ("QtyRound", lambda raw: _safe_eval_numeric(raw, params) in (0, 1), "it trades whole shares"),
            ):
                raw_field = str(_ci_get(merged, field) or "").strip()
                if raw_field and not as_is(raw_field):
                    notes.append(_cn("error", rts.name, field, f"{field}: {raw_field} is not used with DynamicSizing: "
                                     f"{instead}. Remove this line", raw_field))
            for key in ("side", "max_positions", "max_setups"):
                out.pop(key, None)
            # RealTest takes turns until every due symbol has traded, so MaxPerTurn limits no day here: left out, 1 and 0
            # give the same trades (tests/fixtures/realtest_dynamic_sizing_turns.json).
            if out.pop("max_per_turn", None) != REALTEST_UNLIMITED_POSITIONS and max_per_turn_raw:
                notes.append(_cn("info", rts.name, "MaxPerTurn", "MaxPerTurn does not limit how many symbols a "
                                 "DynamicSizing strategy trades in a day, as in RealTest", max_per_turn_raw))
            if events:
                # TargetNextOpen / TargetThisClose (PhotonTest extension): target_events replace Quantity and timing
                for field in ("TargetNextOpen", "TargetThisClose"):
                    if _ci_get(merged, field) is None or not str(_ci_get(merged, field)).strip():
                        notes.append(_cn("error", rts.name, field, "TargetNextOpen and TargetThisClose come together "
                                         "(both or neither)", ""))
                for field in ("Quantity", "EntryTime", "ExitTime"):
                    raw_field = _ci_get(merged, field)
                    if raw_field is not None and str(raw_field).strip():
                        notes.append(_cn("error", rts.name, field, f"{field} is not used with TargetNextOpen and "
                                         "TargetThisClose; remove it", str(raw_field)))
                for key in ("quantity", "quantity_expr", "entry_time", "exit_time"):
                    out.pop(key, None)
                out["target_events"] = {event: normalize_imported_rts_expression(text, resolve_functions=True)
                                        for event, text in events.items()}
                if out.get("qty_type") == "percent":  # like Quantity: QtyType Percent 25 is a 0.25 weight
                    out["target_events"] = {event: f"({text}) / 100" for event, text in out["target_events"].items()}
            elif not qty_raw:
                out.pop("quantity", None)
                out.pop("quantity_expr", None)
                notes.append(
                    _cn(
                        "error",
                        rts.name,
                        "Quantity",
                        "DynamicSizing requires an explicit Quantity until the RealTest omitted default is oracle-verified",
                        "",
                    )
                )
            elif "quantity" in out:
                out["quantity_expr"] = repr(float(out.pop("quantity")))
            entry_boundary = str(out.get("entry_time") or "next_open")
            exit_boundary = str(out.get("exit_time") or "next_open")
            if not events:
                out["entry_time"] = entry_boundary
                out["exit_time"] = exit_boundary
            if entry_boundary != exit_boundary and not events:
                notes.append(
                    _cn(
                        "error",
                        rts.name,
                        "ExitTime",
                        "DynamicSizing EntryTime and ExitTime must match",
                        exit_boundary,
                    )
                )
            for field_name in (
                "entry_setup", "entry_limit", "entry_stop", "entry_score",
                "exit_rule", "exit_qty", "exit_limit", "exit_limit_qty",
                "exit_stop", "exit_stop_qty", "max_same_cat", "qty_final",
            ):
                if field_name in out:
                    notes.append(
                        _cn(
                            "error",
                            rts.name,
                            field_name,
                            f"{field_name} is incompatible with DynamicSizing target mode",
                            str(out[field_name]),
                        )
                    )
                    out.pop(field_name, None)

    if out.get("position_mode") != "target":
        for _event, field in _TARGET_EVENT_ITEMS:
            raw_field = _ci_get(merged, field)
            if raw_field is not None and str(raw_field).strip():
                notes.append(_cn("error", rts.name, field, f"{field} needs DynamicSizing: True", str(raw_field)))

    compounded_raw = _ci_get(merged, "Compounded")
    if compounded_raw is not None and str(compounded_raw).strip():
        compounded = _parse_bool_or_none(compounded_raw)
        if compounded is not None:
            out["realtest_compounded"] = compounded
        allocation_authored = bool(str(_ci_get(merged, "Allocation") or "").strip())
        if compounded is False and not allocation_authored:
            # Compounded: False sizes from S.StartEquity, RealTest's default allocation for
            # it (job 0040f3e2): the start basis (with an authored Allocation: not settled);
            # S.Equity stays the own equity (OwnEquity, job 5fe2ac74)
            out["allocation_basis"] = "start"
        elif compounded is None:
            notes.append(
                _cn(
                    "error",
                    rts.name,
                    "Compounded",
                    "Photon's imported allocation currently supports Compounded: True only",
                    str(compounded_raw),
                )
            )
    for authored, target in (("QtyRound", "qty_round"), ("PriceRound", "price_round")):
        raw = _ci_get(merged, authored)
        if raw is not None:
            value = _safe_eval_numeric(str(raw), params)
            if value is not None and (not math.isfinite(value) or value < 0):
                notes.append(_cn("error", rts.name, authored,
                                 f"{authored} must be finite and nonnegative", str(raw)))
            else:
                out[target] = (float(value) if value is not None else
                               normalize_imported_rts_expression(str(raw), resolve_functions=True))
    qty_price_raw = _ci_get(merged, "QtyPrice")
    if qty_price_raw is not None:
        qty_price_value = str(qty_price_raw).strip().casefold()
        if qty_price_value in ("orderprice", "fillprice"):
            # FillPrice sizes the order at its fill price (native b_pct30_gapup_fillprice
            # aec5c718: 272 shares at a 110 open; qp_fill_limit e9edfbf1: 301 at a 99.5 limit)
            out["qty_price"] = "order_price" if qty_price_value == "orderprice" else "fill_price"
        else:
            notes.append(_cn(
                "error", rts.name, "QtyPrice",
                "QtyPrice must be OrderPrice or FillPrice",
                str(qty_price_raw),
            ))
    for authored, target in (
        ("AllowMissingBar", "allow_missing_bar"),
        ("AllowNoVolume", "allow_no_volume"),
    ):
        raw = _ci_get(merged, authored)
        if raw is None:
            continue
        parsed = _parse_literal_bool_or_none(raw)
        if parsed is None:
            notes.append(_cn(
                "error",
                rts.name,
                authored,
                f"{authored} must be the literal True or False",
                str(raw),
            ))
        else:
            out[target] = parsed
    marking_raw = _ci_get(merged, "MarkToMarket")
    if marking_raw is not None and _parse_bool_or_none(marking_raw) is None:
        notes.append(_cn("error", rts.name, "MarkToMarket", "MarkToMarket must be the literal True or False",
                         str(marking_raw)))

    start_percent_raw = _ci_get(merged, "StartPercent")
    if start_percent_raw is not None and str(start_percent_raw).strip():
        start_percent = _safe_eval_numeric(
            str(start_percent_raw), params
        )
        if start_percent is None or not 0.0 <= start_percent <= 100.0:
            notes.append(
                _cn(
                    "error",
                    rts.name,
                    "StartPercent",
                    "StartPercent must resolve to a static number between 0 and 100",
                    str(start_percent_raw),
                )
            )
        else:
            out["allocation"] = float(start_percent) / 100.0

    allocation_raw = _ci_get(merged, "Allocation")
    if allocation_raw is not None and str(allocation_raw).strip():
        # Step 6: Combined(S.Equity), S.Equity or S.StartEquity times a constant become the
        # strategy's allocation basis (RealTest jobs 58f025ed, 7ee2a9f5, e85502d4); the
        # documented default (Combined(S.Equity) without StartPercent, S.Equity with it) keeps
        # the default basis (jobs 5f0ec059, 4261b693). Other formulas stay import errors.
        sleeve = start_percent_raw is not None and bool(str(start_percent_raw).strip())
        resolved = _bounded_allocation(_library_formula(str(allocation_raw), library), params)
        if resolved is None:
            notes.append(_cn(
                "error", rts.name, "Allocation",
                "Allocation imports only as positive constant dollars or Combined(S.Equity), "
                "S.Equity or S.StartEquity, optionally times or divided by a positive number",
                str(allocation_raw).strip(),
            ))
        else:
            basis, factor, dollars = resolved
            if dollars:
                out["allocation_basis"] = "start"
                # The scale is bound below after Settings and all owner capitals resolve.
            else:
                if factor == 1.0 and basis == ("own" if sleeve else "combined"):
                    basis = None
                if basis is not None:
                    out["allocation_basis"] = basis
                    if factor != 1.0:
                        out["allocation_scale"] = float(factor)

    setup = str(out.get("entry_setup") or "")
    if _DISABLED.search(setup):
        notes.append(
            _cn(
                "info",
                rts.name,
                "entry_setup",
                "Strategy appears disabled (prefixed with 0/False and ...)",
                setup,
            )
        )

    if out.get("bar_size") in {"weekly", "monthly"}:
        blocked_clock_fields = [
            field
            for field in ("entry_limit", "entry_stop", "exit_limit", "exit_stop")
            if out.get(field) not in {None, ""}
        ]
        if blocked_clock_fields:
            notes.append(
                _cn(
                    "error",
                    rts.name,
                    "bar_size",
                    "Non-daily BarSize is Photon-native market-order support only; "
                    "stop/limit orders on this clock are not supported",
                    ", ".join(blocked_clock_fields),
                )
            )
        for timing_field in ("entry_time", "exit_time"):
            timing_value = out.get(timing_field)
            if timing_value not in {None, "", "this_close", "next_open"}:
                notes.append(
                    _cn(
                        "error",
                        rts.name,
                        timing_field,
                        "Non-daily BarSize supports this_close or next_open market timing only",
                        str(timing_value),
                    )
                )

    return out


def _resolve_group_numeric_value(
    raw_value: str,
    static_numeric_context: dict[str, Any],
    *,
    integer: bool = False,
    allow_negative: bool = False,
) -> float | int | None:
    value = _safe_eval_numeric(raw_value, static_numeric_context)
    if value is None or not math.isfinite(value):
        return None
    if not allow_negative and value < 0:
        return None
    if integer:
        if value != int(value):
            return None
        return int(value)
    return value


def _convert_stats_groups(
    groups: list[RTSStatsGroup],
    notes: list[ConfigNote],
    static_numeric_context: dict[str, Any] | None = None,
    formula_names: frozenset[str] = frozenset(),
) -> list[RTSStatsGroup]:
    static_numeric_context = static_numeric_context or {}
    resolved_groups: list[RTSStatsGroup] = []
    for original in groups:
        grp = original
        resolved_caps = dict(grp.caps)
        unsupported = dict(grp.unsupported or {})
        for raw_key, expression, is_integer in (
            ("MaxSameSym", grp.max_same_symbol_raw, True),
            ("MaxSameCat", grp.max_same_category_raw, True),
        ):
            if expression is None:
                continue
            value = _resolve_group_numeric_value(
                expression, static_numeric_context, integer=is_integer
            )
            if value is None:
                unsupported[raw_key] = expression
            elif raw_key == "MaxSameSym":
                grp = replace(grp, max_same_symbol=int(value))
            else:
                grp = replace(grp, max_same_category=int(value))
        integer_caps = {"max_positions", "max_new_positions"}
        for cap_name, expression in grp.cap_expressions.items():
            raw_key = _STATSGROUP_CAP_LABELS.get(cap_name, cap_name)
            value = _resolve_group_numeric_value(
                expression,
                static_numeric_context,
                integer=cap_name in integer_caps and cap_name != "max_positions",
                allow_negative=cap_name in _SIGNED_CAPS,
            )
            if value is None and cap_name in _FORMULA_GROUP_CAPS | {"max_new_positions"} and _resolve_group_numeric_value(
                    expression, static_numeric_context, integer=False, allow_negative=True) is None \
                    and _formula_cap_names_known(expression, formula_names):
                # A PhotonTest extension: the engine evaluates the cap once per bar (FORMULA_GROUP_CAPS); a static
                # value out of range stays an unsupported key below.
                resolved_caps[cap_name] = _formula_cap_text(cap_name, expression)
                continue
            if value is None:
                unsupported[raw_key] = expression
                continue
            if cap_name == "max_positions":
                value = math.floor(value + 0.5)
            if cap_name.endswith("_exposure") or cap_name in _PERCENT_GROUP_KEYS:
                value = float(value) / 100.0
            resolved_caps[cap_name] = float(value)
        shrink = resolved_caps.get("fill_shrink")
        if shrink is not None and (shrink > 1.0 or resolved_caps.get("max_fill_exposure") is None):
            notes.append(_cn("error", "_portfolio", f"statsgroup.{grp.name}.FillShrink",
                             "FillShrink is the smallest kept percent (0 to 100) of a fill cut to the room left "
                             "under MaxFillExp, and needs MaxFillExp in the same StatsGroup", f"FillShrink: {100 * shrink:g}"))
            del resolved_caps["fill_shrink"]
        grp = replace(grp, caps=resolved_caps, unsupported=unsupported)
        # A cap the user authored and the engine never applies is a fail-open on a risk
        # control, so report every unhonoured key rather than dropping it silently.
        for raw_key, raw_value in (grp.unsupported or {}).items():
            notes.append(
                _cn(
                    "error",
                    "_portfolio",
                    f"statsgroup.{grp.name}.{raw_key}",
                    (
                        f"StatsGroup '{grp.name}' key {raw_key!r} is NOT imported, so the "
                        "constraint it declares is not applied. Group exposure caps are "
                        "supported only through the normalized StatsGroup contract when the key "
                        "is listed as supported."
                    ),
                    f"{raw_key}: {raw_value}",
                )
            )
        if grp.caps:
            notes.append(
                _cn(
                    "info",
                    "_portfolio",
                    f"statsgroup.{grp.name}",
                    f"StatsGroup '{grp.name}' imports normalized caps {sorted(grp.caps)}",
                    str(grp.caps),
                )
            )
        if grp.max_same_symbol is not None:
            notes.append(
                _cn(
                    "info",
                    "_portfolio",
                    f"statsgroup.{grp.name}",
                    f"StatsGroup '{grp.name}' has MaxSameSym={grp.max_same_symbol}; the canonical RealTest executor maps this into options['stats_groups'] automatically",
                    str(grp.members),
                )
            )
        resolved_groups.append(grp)
    return resolved_groups


def _resolve_stats_group_members(
    groups: list[RTSStatsGroup],
    strategy_names: list[str],
    notes: list[ConfigNote],
) -> list[RTSStatsGroup]:
    """Canonicalize group membership without treating ``Using`` as inheritance."""
    names_by_fold = {name.casefold(): name for name in strategy_names}
    resolved: list[RTSStatsGroup] = []
    for group in groups:
        if group.name.casefold() == "combined" and not group.members:
            resolved.append(replace(group, members=["ALL"]))
            continue
        if not group.members and (group.caps or group.cap_expressions or group.unsupported or group.max_same_symbol is not None
                                  or group.max_same_category is not None or group.max_same_symbol_raw or group.max_same_category_raw):
            notes.append(_cn("error", "_portfolio", f"statsgroup.{group.name}.Using",
                             f"StatsGroup {group.name!r} has limits but no Using, so they would count for no strategy. "
                             "Name its strategies in Using, or write Combined: for the whole book", group.name))
        members: list[str] = []
        unknown: list[str] = []
        for member in group.members:
            canonical = names_by_fold.get(member.casefold())
            if canonical is None:
                members.append(member)
                unknown.append(member)
            else:
                members.append(canonical)
        if unknown:
            notes.append(
                _cn(
                    "error",
                    "_portfolio",
                    f"statsgroup.{group.name}.Using",
                    f"StatsGroup {group.name!r} references unknown strategy members: "
                    + ", ".join(unknown),
                    ", ".join(group.members),
                )
            )
        resolved.append(replace(group, members=members))
    return resolved


_FORMULA_GROUP_CAPS = frozenset({"max_positions", "max_gross_exposure", "max_net_exposure", "min_net_exposure"})


def _formula_cap_names_known(raw: str, names: frozenset[str]) -> bool:
    """A cap formula only when every name in it is a parameter, Data/Library item, statistic, scope or market field:
    a misspelled parameter stays an import error instead of becoming a formula."""
    from photontest.expr_ast import Variable, walk
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    try:
        ast = parse_expression(normalize_imported_rts_expression(str(raw), resolve_functions=True))
    except (ValueError, ExpressionSyntaxError):
        return False
    builtin = {"true", "false", "nan", "inf", "barnum", "o", "h", "l", "c", "v", "open", "high", "low", "close",
               "volume", "poscount", "pendingcount", "netexp", "equity", "cash"}  # the engine judges runtime reads
    return all(node.name.casefold() in names or node.name.casefold() in builtin
               or node.name.casefold().startswith(("rt", "@", "$", "s."))
               for node in walk(ast) if isinstance(node, Variable))


def _formula_cap_text(cap_name: str, raw: str) -> str:
    """A formula cap in engine syntax: RealTest's exposure percent becomes the engine's fraction. A MaxPositions
    formula is compared as is (positions after the entry may not exceed it), so write Round(...) to round it."""
    text = normalize_imported_rts_expression(str(raw), resolve_functions=True)
    return f"({text}) / 100" if cap_name.endswith("_exposure") else text


_STRATEGY_CAP_ELEMENTS: tuple[tuple[str, str], ...] = (
    ("MaxNewPos", "max_new_positions"),
    ("MaxInvested", "max_invested"),
    ("MaxLongInv", "max_long_invested"),
    ("MaxShortInv", "max_short_invested"),
    ("MaxLongExp", "max_long_exposure"),
    ("MaxShortExp", "max_short_exposure"),
    ("MinNetExp", "min_net_exposure"),
    ("MaxNetExp", "max_net_exposure"),
    ("MaxExposure", "max_gross_exposure"),
    ("MaxGrossExp", "max_gross_exposure"),
) + _BOUNDED_CAP_ELEMENTS


def _convert_strategy_cap_groups(
    strategies: list[RTSStrategy],
    static_numeric_context: dict[str, Any],
    notes: list[ConfigNote],
    formula_names: frozenset[str] = frozenset(),
) -> dict[str, dict[str, Any]]:
    """Translate per-strategy caps onto the existing one-member group book."""
    groups: dict[str, dict[str, Any]] = {}
    for index, strategy in enumerate(strategies):
        merged = strategy.fields
        caps: dict[str, Any] = {"strategies": [strategy.name]}
        max_entries_raw = _ci_get(merged, "MaxEntries")
        if max_entries_raw is not None and str(max_entries_raw).strip():
            caps["max_entries"] = normalize_imported_rts_expression(
                str(max_entries_raw), resolve_functions=True
            )
        for source_name, cap_name in _STRATEGY_CAP_ELEMENTS:
            raw = _ci_get(merged, source_name)
            if raw is None or not str(raw).strip():
                continue
            value = _safe_eval_numeric(str(raw), static_numeric_context)
            if value is None and cap_name in _FORMULA_GROUP_CAPS and _formula_cap_names_known(str(raw), formula_names):
                caps[cap_name] = _formula_cap_text(cap_name, str(raw))
                continue
            if value is None and cap_name == "max_new_positions":
                # A formula (e.g. Max(0, SlotLimit - S.Positions)): the engine evaluates it once per bar on the
                # book at the decision bar's close.
                caps[cap_name] = normalize_imported_rts_expression(str(raw), resolve_functions=True)
                continue
            if value is None or not math.isfinite(value) or (
                cap_name not in _SIGNED_CAPS and value < 0.0
            ):
                notes.append(
                    _cn(
                        "error",
                        strategy.name,
                        source_name,
                        f"{source_name} must resolve to a static finite number"
                        + ("" if cap_name in _SIGNED_CAPS else " that is non-negative"),
                        str(raw),
                    )
                )
                continue
            normalized_value = float(value)
            if cap_name.endswith("_exposure"):
                normalized_value /= 100.0
            caps[cap_name] = normalized_value

        max_same_raw = _ci_get(merged, "MaxSameSym")
        if max_same_raw is not None and str(max_same_raw).strip():
            value = _safe_eval_numeric(str(max_same_raw), static_numeric_context)
            if value is None or value < 0.0 or not float(value).is_integer():
                notes.append(
                    _cn(
                        "error",
                        strategy.name,
                        "MaxSameSym",
                        "MaxSameSym must resolve to a static non-negative integer",
                        str(max_same_raw),
                    )
                )
            elif value > 1.0:
                notes.append(
                    _cn(
                        "error",
                        strategy.name,
                        "MaxSameSym",
                        "Strategy MaxSameSym > 1 represents independent positions in "
                        "RealTest and is recipe-required; Photon aggregate pyramiding is "
                        "not an equivalent lowering",
                        str(max_same_raw),
                    )
                )
            else:
                caps["max_same_symbol"] = int(value)

        if len(caps) > 1:
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", strategy.name).strip("_")
            groups[f"__strategy_caps_{index}_{safe_name or 'strategy'}"] = caps
    return groups


_AMBIGUITY_MODES = {"default", "stop", "target", "neither"}
_PRICE_TICK_DEFAULT = object()


def _uniform_values(values: list[Any]) -> Any | None:
    if not values:
        return None
    first = values[0]
    if all(value == first for value in values[1:]):
        return first
    return None


def _static_nonnegative_scalar(raw: str, context: dict[str, Any]) -> float | None:
    value = _safe_eval_numeric(str(raw).strip(), context)
    if value is None or value < 0:
        return None
    return float(value)


def _convert_realtest_engine_options(
    strategies: list[RTSStrategy],
    static_numeric_context: dict[str, Any],
    notes: list[ConfigNote],
) -> dict[str, Any]:
    if not strategies:
        return {}

    ambiguity_values: list[str] = []
    qty_values: list[float] = []
    price_values: list[float | object] = []
    price_invalid: list[tuple[str, str]] = []
    qty_invalid: list[tuple[str, str]] = []
    ambiguity_invalid: list[tuple[str, str]] = []

    for strategy in strategies:
        merged = strategy.fields

        ambiguity_raw = _ci_get(merged, "Ambiguity")
        ambiguity = str(ambiguity_raw or "Default").strip().lower()
        if ambiguity not in _AMBIGUITY_MODES:
            ambiguity_invalid.append((strategy.name, str(ambiguity_raw)))
        else:
            ambiguity_values.append(ambiguity)

        qty_raw = _ci_get(merged, "QtyRound")
        if qty_raw is None:
            qty_values.append(1.0)
        else:
            qty_value = _static_nonnegative_scalar(qty_raw, static_numeric_context)
            if qty_value is None:
                qty_invalid.append((strategy.name, str(qty_raw)))
            else:
                qty_values.append(qty_value)

        price_raw = _ci_get(merged, "PriceRound")
        if price_raw is None:
            price_values.append(_PRICE_TICK_DEFAULT)
        else:
            price_value = _static_nonnegative_scalar(price_raw, static_numeric_context)
            if price_value is None:
                price_invalid.append((strategy.name, str(price_raw)))
            else:
                price_values.append(price_value)

    out: dict[str, Any] = {}

    if ambiguity_invalid:
        notes.append(
            _cn(
                "error",
                "_portfolio",
                "engine_options.ambiguity_mode",
                "Unsupported RealTest Ambiguity value; leaving Photon ambiguity_mode at its default",
                "; ".join(f"{name}={value}" for name, value in ambiguity_invalid),
            )
        )
    else:
        uniform_ambiguity = _uniform_values(ambiguity_values)
        if uniform_ambiguity is None:
            notes.append(
                _cn(
                    "error",
                    "_portfolio",
                    "engine_options.ambiguity_mode",
                    "Mixed RealTest Ambiguity values cannot be represented by one Photon runtime option",
                    ", ".join(ambiguity_values),
                )
            )
        else:
            out["ambiguity_mode"] = uniform_ambiguity

    # Uniform static settings retain the established portfolio option. Mixed
    # and data-dependent settings are carried on their owning strategies.
    uniform_qty = _uniform_values(qty_values) if not qty_invalid else None
    if uniform_qty is not None:
        out["qty_round_step"] = float(uniform_qty)
    elif any(_ci_get(strategy.fields, "QtyRound") is None for strategy in strategies):
        # A strategy that omits QtyRound keeps RealTest's whole-share default when others
        # declare their own step (RealTest job 3194a4b8: QtyFinal 7.8 -> 7 shares)
        out["qty_round_step"] = 1.0
    uniform_price = _uniform_values(price_values) if not price_invalid else None
    if uniform_price is not None and uniform_price is not _PRICE_TICK_DEFAULT:
        out["fill_price_round_step"] = float(uniform_price)

    return out


def _bind_rts_files(script: RTSScript, bindings: dict[str, str | Path]) -> RTSScript:
    """Bind explicit input paths without altering source text or its provenance."""
    resolved = {}
    for source, target in bindings.items():
        destination = Path(target).expanduser().resolve()
        if not destination.exists():
            raise ValueError(f"RTS file binding target does not exist: {destination}")
        resolved[str(source).strip().strip('"')] = str(destination)
    used: set[str] = set()

    def bind(value, *, directory=False, tagged=False):
        text = str(value or "").strip()
        tag = _INCLUDE_LIST_TAG.search(text) if tagged else None
        key = (text[:tag.start()].strip() if tag else text).strip('"')
        if key in resolved:
            used.add(key)
            destination = Path(resolved[key])
            if not (destination.is_dir() if directory else destination.is_file()):
                expected = "directory" if directory else "file"
                raise ValueError(f"RTS {expected} binding target has the wrong type: {destination}")
            return resolved[key] + (" " + tag.group(0) if tag else "")
        return value

    def block(fields):
        result = {}
        for key, value in fields.items():
            folded = key.casefold()
            if folded in {"includelist", "excludelist", "datapath"}:
                result[key] = [bind(item, directory=folded == "datapath", tagged=folded != "datapath")
                               for item in (value if isinstance(value, list) else [value])]
            elif folded in {"csvfile", "datafile", "datavaluefile", "syminfo", "syminfofile", "eventlistfile"}:
                result[key] = [bind(item) for item in value] if isinstance(value, list) else bind(value)
            elif folded in {"feeslist", "cashlist"}:
                resource = re.fullmatch(r"\{\{resource:([^}]+)\}\}", str(value).strip().strip('"'))
                result[key] = bind(resource[1] if resource else value)
            else:
                result[key] = value
        return result

    model = script.source_model
    imports = replace(model.import_settings, csv_file=bind(model.import_settings.csv_file),
                      data_file=bind(model.import_settings.data_file),
                      sym_info_file=bind(model.import_settings.sym_info_file))
    settings = replace(model.execution_settings, data_file=bind(model.execution_settings.data_file))
    model = replace(model, import_settings=imports, execution_settings=settings,
                    import_sources=[block(source) for source in model.import_sources],
                    import_list_items=[(key, bind(value, directory=key.casefold() == "datapath",
                                                 tagged=key.casefold() != "datapath"))
                                       for key, value in model.import_list_items],
                    data_value_files=[replace(spec, path=bind(spec.path)) for spec in model.data_value_files])
    data = block(script.data)
    items = [(key, bind(value) if key.casefold() == "datavaluefile" else value)
             for key, value in script.data_items]
    strategies = [replace(strategy, fields=block(strategy.fields)) for strategy in script.strategies]
    template = block(script.template)
    templates = [replace(template, fields=block(template.fields)) for template in script.templates]
    if set(resolved) - used:
        raise ValueError("Unknown RTS file binding(s): " + ", ".join(sorted(set(resolved) - used)))
    # Bindings may name the expanded path as well as the authored token. Never
    # restore an authored path over an input this seam actually bound.
    def rebound(value):
        if isinstance(value, list):
            return any(rebound(item) for item in value)
        text = str(value or "").strip()
        tag = _INCLUDE_LIST_TAG.search(text)
        return (text[:tag.start()].strip() if tag else text).strip('"') in resolved
    authored_paths = dict(script.authored_import_paths)
    if authored_paths:
        authored_paths["import_settings"] = {
            name: value for name, value in authored_paths.get("import_settings", {}).items()
            if name not in {"csv_file", "data_file", "sym_info_file"}
            or not rebound(getattr(script.source_model.import_settings, name))}
        authored_paths["import_sources"] = {
            index: {key: value for key, value in fields.items()
                    if key.casefold() not in {"csvfile", "datafile", "datavaluefile", "syminfo", "syminfofile",
                                              "eventlistfile", "includelist", "excludelist", "datapath"}
                    or not rebound(_ci_get(script.source_model.import_sources[index], key))}
            for index, fields in authored_paths.get("import_sources", {}).items()}
    return replace(script, source_model=model, data=data, data_items=items,
                   strategies=strategies, template=template, templates=templates,
                   authored_import_paths=authored_paths)


def _resolve_csv_import_paths(source_model, rts_path, notes):
    """Keep the bound recipe usable after saving a config in another directory."""
    if not source_model.import_sources:
        return source_model
    from photontest.realtest_execution import _resolve_import_recipe_path, read_ordered_csv_symbol_lists

    sources = []
    named_lists = dict(source_model.include_lists)
    ordered_lists = []
    for authored in source_model.import_sources:
        source = dict(authored)
        if not re.fullmatch(r'(?:CSV|Yahoo)(?:\s*\{\s*"[^"{}]+"\s*\})?',
                            str(_ci_get(source, "DataSource") or "CSV"), re.I):
            sources.append(source)
            continue
        for key, value in source.items():
            folded = key.casefold()
            if folded in {"csvfile", "datapath", "syminfo", "syminfofile", "eventlistfile"}:
                values = value if isinstance(value, list) else [value]
                paths = [str(_resolve_import_recipe_path(item, rts_path)) for item in values]
                source[key] = paths if isinstance(value, list) or folded == "datapath" else paths[0]
            elif folded in {"includelist", "excludelist"}:
                declarations = []
                for item in value if isinstance(value, list) else [value]:
                    tag = _INCLUDE_LIST_TAG.search(item.strip())
                    text = item[:tag.start()].strip() if tag else item.strip()
                    if text.strip('"').casefold().endswith((".txt", ".csv")):
                        text = str(_resolve_import_recipe_path(text.strip('"'), rts_path))
                    declarations.append(text + (" " + tag.group(0) if tag else ""))
                source[key] = declarations
        recipe = {key.casefold(): value for key, value in source.items()}
        try:
            _, _, memberships = read_ordered_csv_symbol_lists(recipe, source_path=rts_path)
            ordered_lists.extend(memberships)
            for membership in memberships:
                name, symbols = membership.name, membership.symbols
                if name is None:
                    continue
                name = next((key for key in named_lists if key.casefold() == name.casefold()), name)
                previous = named_lists.setdefault(name, [])
                seen = {symbol.casefold() for symbol in previous}
                for symbol in symbols:
                    if symbol.casefold() not in seen:
                        previous.append(symbol)
                        seen.add(symbol.casefold())
        except (ValueError, OSError) as exc:
            notes.append(_source_note("error", "_portfolio.import.IncludeList", str(exc), str(rts_path)))
        sources.append(source)
    return replace(source_model, import_sources=sources, include_lists=named_lists,
                   ordered_include_lists=ordered_lists)


def _check_csv_datafile_consistency(source_model, path, notes) -> None:
    imports = source_model.import_settings
    target = source_model.execution_settings.data_file
    if imports.save_as and target:
        normalize_path = lambda value: str(value).strip().strip('"').replace("\\", "/").casefold()
        if normalize_path(target) not in {normalize_path(imports.save_as), normalize_path(path)}:
            notes.append(_source_note(
                "error", "_portfolio.settings.DataFile",
                "Settings DataFile differs from Import SaveAs; bind the intended test input explicitly",
                str(target),
            ))


def _select_import_output(source_model, notes, *, authored_data_file=None):
    """Keep the Import recipe whose SaveAs the test reads when a script declares several.

    Each DataSource recipe that ends in its own SaveAs writes its own RTD (an intraday
    child with Parent belongs to its parent's recipe). Native RealTest tests the Settings
    DataFile; without one it tests the panel's file, which Photon cannot infer.
    Several recipes therefore require an explicit test input. Merging is not mapped:
    native merges same-symbol groups of one import (b_disjoint_dates) and produces no
    result when their rows conflict (b_conflict_trades).
    """
    sources = [s for s in source_model.import_sources if _ci_get(s, "DataSource") is not None]
    outputs: list[list[dict[str, str]]] = []
    for source in sources:
        if outputs and (_ci_get(outputs[-1][-1], "SaveAs") is None or _ci_get(source, "Parent") is not None):
            outputs[-1].append(source)
        else:
            outputs.append([source])
    if len(outputs) < 2:
        return source_model
    name = lambda value: str(value or "").strip().strip('"').replace("\\", "/").rsplit("/", 1)[-1].casefold()
    target = authored_data_file or source_model.execution_settings.data_file
    if target:
        chosen = [output for output in outputs if name(_ci_get(output[-1], "SaveAs")) == name(target)]
        if len(chosen) != 1:
            notes.append(_source_note("error", "_portfolio.settings.DataFile",
                "Settings DataFile names no single Import SaveAs among several Import recipes; "
                "bind the intended test input explicitly", str(target)))
            return source_model
        chosen = chosen[0]
    else:
        notes.append(_source_note("error", "_portfolio.settings.DataFile",
            "Several Import recipes require an explicit test input. Specify Settings DataFile "
            "matching the intended Import SaveAs; bind that DataFile to a local input if needed", None))
        return source_model
    merged: dict[str, str] = {}
    for source in chosen:
        merged.update({str(key).casefold(): value for key, value in source.items()})
    imports = replace(source_model.import_settings, **{
        attr: (merged.get(key)[-1] if isinstance(merged.get(key), list) else merged.get(key)) for attr, key in (
            ("data_source", "datasource"), ("csv_fields", "csvfields"), ("csv_file", "csvfile"),
            ("bar_times", "bartimes"), ("save_as", "saveas"), ("bar_size", "barsize"),
            ("sym_info_file", "syminfofile"), ("start_date", "startdate"), ("end_date", "enddate"))})
    notes.append(_source_note("info", "_portfolio.import",
        f"{len(outputs)} Import recipes declared; the test reads {_ci_get(chosen[-1], 'SaveAs')} "
        "(Settings DataFile)",
        str(_ci_get(chosen[0], "CSVFile"))))
    return replace(source_model, import_sources=chosen, import_settings=imports)


def _map_delisting_evidence(frame, path, cfg, notes, note_path) -> None:
    """Retain explicit per-symbol ending facts, without driving extra exits."""
    columns = {str(column).strip().casefold(): column for column in frame.columns}
    delist_column = columns.get("delistdate", columns.get("delist_date"))
    if delist_column is None:
        return
    for _, row in frame.iterrows():
        raw = str(row[delist_column]).strip()
        # Empty/zero and open-ended date placeholders are not a known delisting.
        if raw.casefold() in {"", "0", "0.0", "null", "none", "nan", "99991231", "9999-12-31"}:
            continue
        symbol = str(row[columns["symbol"]]).strip() if "symbol" in columns else ""
        delist_date = _normalize_rts_date(raw)
        if not symbol or delist_date is None:
            notes.append(_source_note("error", note_path,
                "Invalid delisting evidence: a nonblank Symbol and valid DelistDate "
                "(YYYYMMDD or ISO date) are required", f"{path}: {symbol!r}, {raw!r}"))
            continue
        metadata = cfg.setdefault("engine_options", {}).setdefault("instrument_metadata_by_symbol", {})
        facts = metadata.setdefault(symbol, {})
        if facts.get("delist_date") not in {None, delist_date}:
            notes.append(_source_note("error", note_path,
                f"Conflicting delisting evidence for {symbol}: "
                f"{facts['delist_date']} and {delist_date}", str(path)))
            continue
        facts.update(delist_date=delist_date, delisting_source=str(path))
        if "currency" in columns and str(row[columns["currency"]]).strip():
            facts.setdefault("price_currency", str(row[columns["currency"]]).strip())
        if "pointvalue" in columns and _coerce_int_or_float(str(row[columns["pointvalue"]]).strip()) == 1:
            facts.setdefault("point_value", 1.0)


def _map_value_file_delistings(data_definitions, cfg, notes) -> None:
    """Read ending columns only from explicitly imported DataValueFile inputs."""
    import pandas as pd
    paths = dict.fromkeys(definition["value_file"] for definition in data_definitions.values()
                         if "value_file" in definition)
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            continue  # The existing DataValueFile preparation reports a missing input.
        parquet = path.suffix.casefold() in {".parquet", ".pq"}
        if parquet:
            try:
                import pyarrow.parquet as pq
            except ImportError:
                continue  # The DataValueFile reader names the install it needs.
            columns = pq.read_schema(path).names
        else:
            columns = pd.read_csv(path, nrows=0).columns
        selected = [column for column in columns if str(column).strip().casefold() in
                    {"symbol", "delistdate", "delist_date", "currency", "pointvalue"}]
        if not any(str(column).strip().casefold() in {"delistdate", "delist_date"} for column in selected):
            continue
        if parquet:
            frame = pq.read_table(path, columns=selected).to_pandas().map(_parquet_cell_text)
        else:
            frame = pd.read_csv(path, usecols=selected, dtype=str, keep_default_na=False)
        _map_delisting_evidence(frame, path, cfg, notes, "_portfolio.data.DataValueFile")


def _parquet_cell_text(value: Any) -> str:
    """A typed parquet cell as the text a CSV cell would hold (``20240103``, ``2024-01-03``; missing is empty)."""
    import pandas as pd

    if value is None or (not isinstance(value, (str, bytes)) and pd.isna(value)):
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _check_sym_info_files(source_model, rts_path, cfg, notes) -> bool:
    """Admit settled instrument metadata through the shared field-wise merge."""
    import pandas as pd
    from photontest.data_sources.symbol_info import read_sym_info_files, normalize_sym_info_economics
    from photontest.realtest_execution import _resolve_import_recipe_path

    paths = []
    for source in source_model.import_sources:
        for key, values in source.items():
            if key.casefold() in {"syminfo", "syminfofile"}:
                paths.extend(_resolve_import_recipe_path(value, rts_path)
                             for value in (values if isinstance(values, list) else [values]))
    if not paths:
        return False
    for path in paths:
        if not path.is_file():
            notes.append(_source_note("error", "_portfolio.import.SymInfoFile",
                "Referenced SymInfoFile is missing; bind it explicitly so Photon can check supplied economics",
                str(path)))
            return False
    try:
        metadata = read_sym_info_files(paths)
        economics = normalize_sym_info_economics(metadata)
        requested = any(facts["type"].casefold().startswith("fut")
                        or facts["point_value"] != 1 or facts["tick_size"] != 0
                        or facts["price_mult"] != 1 or facts["margin"] != 0
                        for facts in economics.values())
        if requested:
            target = cfg.setdefault("engine_options", {}).setdefault("instrument_metadata_by_symbol", {})
            for symbol, facts in economics.items():
                target.setdefault(symbol, {}).update(facts)
        frame = pd.DataFrame([{"Symbol": symbol, **fields} for symbol, fields in metadata.items()]).fillna("")
        _map_delisting_evidence(frame, paths[-1], cfg, notes, "_portfolio.import.SymInfoFile")
        notes.append(_source_note("info", "_portfolio.import.SymInfoFile",
            "SymInfoFile merged by field: supplied economics retain each symbol PointValue; "
            "imported futures Margin is entry collateral; DelistDate retains ending evidence",
            str(paths)))
        return requested
    except (ValueError, OSError) as exc:
        notes.append(_source_note("error", "_portfolio.import.SymInfoFile", str(exc), str(paths)))
        return False


_STORE_VALUE = re.compile(r"(?<![\w.$?@])StoreValue\s*\(\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*\)", re.I)
_STORE_VALUE_CALL = re.compile(r"(?<![\w.$?@])StoreValue\s*\(", re.I)


def _lower_store_values(script: RTSScript) -> tuple[RTSScript, Any]:
    """``StoreValue(name, field)`` (a PhotonTest addition) becomes the data column ``sv__name__field`` in every
    formula, before any other lowering; the reads and the ``Prices: <name>`` setting, checked against the dataset
    catalog, are the script's ``DatasetBinding`` (``data_sources.datasets``). ``Settings MinOrder: specs`` adds the
    specs fields its rule reads as ordinary reads (``MIN_ORDER_FIELDS``)."""
    from photontest.data_sources.datasets import (MIN_ORDER_DATASET, MIN_ORDER_FIELDS, DatasetBinding, column_name,
                                                  resolve_binding)

    requests = []

    def lower(value):
        def substitute(part):
            def column(match):
                requests.append((match[1], match[2]))
                return column_name(match[1], match[2])
            part = _STORE_VALUE.sub(column, part)
            if _STORE_VALUE_CALL.search(part):
                raise ValueError("StoreValue takes a dataset name and a field name, for example "
                                 "StoreValue(premium_1h, close)")
            return part
        return _preserve_quoted_literals(str(value), substitute) if isinstance(value, str) else value

    def mapping(values):
        return {name: lower(value) for name, value in values.items()}
    source_model = replace(script.source_model,
        test_data=mapping(script.source_model.test_data),
        workflows=replace(script.source_model.workflows,
                          scan_fields=mapping(script.source_model.workflows.scan_fields)),
        output_formulas=[replace(item, formula=lower(item.formula)) for item in script.source_model.output_formulas])
    funding = _ci_get(script.source_model.execution_settings.raw_fields, "Funding")
    # Direct calls in Funding: are summed at the cash cutoff into their own columns (lower_funding_store_values).
    cash = lower_funding_store_values(funding)[1] if funding is not None else []
    lowered = replace(
        script, data=mapping(script.data), data_items=[(name, lower(value)) for name, value in script.data_items],
        library=mapping(script.library), template=mapping(script.template),
        strategies=[replace(item, fields=mapping(item.fields)) for item in script.strategies],
        templates=[replace(item, fields=mapping(item.fields)) for item in script.templates],
        stats_groups=[replace(group, max_entries=lower(group.max_entries),
                              cap_expressions=mapping(group.cap_expressions)) for group in script.stats_groups],
        source_model=source_model)
    prices = _ci_get(script.source_model.execution_settings.raw_fields, "Prices")
    if prices is not None:
        prices = str(prices).strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", prices):
            raise ValueError(f"Settings Prices: names one catalog dataset, for example Prices: mark_1h; got {prices!r}")
    if rts_min_order(script) is not None:
        requests.extend((MIN_ORDER_DATASET, field) for field in MIN_ORDER_FIELDS)
    if not requests and not cash and prices is None:
        return script, DatasetBinding()
    return (lowered if requests else script), resolve_binding(requests, prices=prices, cash=cash)


def rts_min_order(script: RTSScript) -> str | None:
    """``Settings MinOrder: specs`` (a PhotonTest addition): ``"specs"``, or None without the line; any other value
    stops the import with the valid form."""
    from photontest.data_sources.datasets import MIN_ORDER_DATASET, MIN_ORDER_FORM

    raw = _ci_get(script.source_model.execution_settings.raw_fields, "MinOrder")
    if raw is None:
        return None
    if str(raw).strip().casefold() != MIN_ORDER_DATASET:
        raise ValueError(f"Settings MinOrder: the only form is {MIN_ORDER_FORM}, which refuses an entry below the "
                         f"exchange minimum of the specs dataset; got {raw!r}")
    return MIN_ORDER_DATASET


def lower_funding_store_values(raw: Any) -> tuple[str, list[tuple[str, str]]]:
    """``Settings Funding`` with each direct ``StoreValue(name, field)`` replaced by its cash column
    (``data_sources.datasets.cash_column_name``: the events settled during the bar, ``(bar_start, bar_end]``), and
    the (name, field) reads. A read through a Data or Library item is the signal column, refused in Funding."""
    from photontest.data_sources.datasets import cash_column_name

    requests = []

    def substitute(part):
        def column(match):
            requests.append((match[1], match[2]))
            return cash_column_name(match[1], match[2])
        part = _STORE_VALUE.sub(column, part)
        if _STORE_VALUE_CALL.search(part):
            raise ValueError("StoreValue takes a dataset name and a field name, for example "
                             "StoreValue(funding, rate_x_mark)")
        return part
    return _preserve_quoted_literals(str(raw), substitute), requests


def _lower_stock_data_bindings(script):
    """Reduce only static file-backed numeric uses before general language lowering."""
    import ast
    from photontest.data_sources.events import event_column

    bindings = {"events": [], "metadata": []}
    event_keys = set()
    metadata_keys = {}
    list_keys = {}
    fields = {name.casefold(): name for name in ("Sector", "Industry", "Name", "Exchange", "Currency", "Type")}
    quoted = r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' '''.strip()
    predicate = re.compile(r'''\?(Sector|Industry|Name|Exchange|Currency|Type)\s*(==|!=|<>|=)\s*("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|''' + quoted, re.I)
    event = re.compile(r"\bEvent\s*\(\s*(-?\d+)\s*(?:,\s*([01])\s*)?\)", re.I)
    list_selector = re.compile(r"\bInList\s*\(\s*(" + quoted + r"|[+-]?\d+)\s*\)|" + quoted, re.I)
    has_sym_info = any(key.casefold() in {"syminfo", "syminfofile"}
                       for source in script.source_model.import_sources for key in source)

    def register_event(code, latest):
        if code == 0:
            raise ValueError("Event Type must be a nonzero literal integer")
        key = (code, latest)
        column = event_column(code, latest)
        if key not in event_keys:
            bindings["events"].append({"type": code, "latest": latest, "column": column})
            event_keys.add(key)
        return column

    def lower(text, *, lists=True):
        if lists:
            def membership(match):
                literal = match.group(1)
                if literal is None:
                    return match[0]
                reference = ast.literal_eval(literal)
                key = reference.casefold() if isinstance(reference, str) else reference
                if key not in list_keys:
                    column = f"_rt_inlist_{len(list_keys)}"
                    list_keys[key] = column
                    bindings.setdefault("lists", []).append({"column": column, "reference": reference})
                return list_keys[key]
            text = list_selector.sub(membership, str(text))
            def list_number(value):
                if re.search(r"\bInList\s*\(", value, re.I):
                    raise ValueError("InList requires one literal list name or integer number")
                if re.search(r"(?<![\w.$])ListNum\b|#\s*ByListNum\b", value, re.I):
                    spec = {"column": "list_num"}
                    if spec not in bindings.setdefault("lists", []):
                        bindings["lists"].append(spec)
                    value = re.sub(r"(?<![\w.$])ListNum\b", "list_num", value, flags=re.I)
                return value
            text = _preserve_quoted_literals(text, list_number)
        def mask(match):
            field, op, literal = match.groups()
            if field is None:
                return match[0]
            field = fields[field.casefold()]
            op = "!=" if op in {"<>", "!="} else "=="
            value = ast.literal_eval(literal)
            key = (field, op, value)
            if key not in metadata_keys:
                column = f"_rt_meta_{len(metadata_keys)}"
                metadata_keys[key] = column
                bindings["metadata"].append({"column": column, "field": field, "op": op, "value": value})
            return metadata_keys[key]
        # Unlike the numeric AST, source text retains '?' and string provenance.
        text = predicate.sub(mask, str(text))
        def numeric(value):
            value = event.sub(lambda match: register_event(int(match[1]), bool(int(match[2] or 0))), value)
            if re.search(r"\bEvent\s*\(", value, re.I):
                raise ValueError("Event accepts only a literal integer Type and literal latest 0 or 1")
            if re.search(r"\bDividend\b", value, re.I):
                register_event(-1, False)
                value = re.sub(r"\bDividend\b", "dividend", value, flags=re.I)
            for directive, field in (("BySect", "Sector"), ("ByIndu", "Industry")):
                if has_sym_info and re.search(rf"#\s*{directive}\b", value, re.I):
                    spec = {"column": field.lower(), "field": field, "kind": "group"}
                    if spec not in bindings["metadata"]:
                        bindings["metadata"].append(spec)
            for name, field in (("InfoShares", "Shares"), ("InfoFloat", "Float"),
                                ("InfoGICS", "GICS"), ("InfoDelist", "DelistDate")):
                if has_sym_info and re.search(rf"\b{name}\b", value, re.I):
                    spec = {"column": name, "field": field, "kind": "number"}
                    if spec not in bindings["metadata"]:
                        bindings["metadata"].append(spec)
            for name, field in (("PointValue", "point_value"), ("TickSize", "tick_size"), ("InfoMargin", "margin")):
                if has_sym_info and re.search(rf"\b{name}\b", value, re.I):
                    column = "_rt_" + name.casefold()
                    spec = {"column": column, "field": field, "kind": "instrument"}
                    if spec not in bindings["metadata"]:
                        bindings["metadata"].append(spec)
                    value = re.sub(rf"\b{name}\b", column, value, flags=re.I)
            if re.search(r"\?(?:Sector|Industry|Name|Exchange|Currency|Type)\b", value, re.I):
                raise ValueError("Bare metadata strings require output integration; only literal metadata equality/inequality and sector/industry grouping are supported")
            unsupported = re.search(r"\?(?!Symbol\b)([A-Za-z_]\w*)", value, re.I)
            if unsupported:
                raise ValueError(f"Unsupported metadata field ?{unsupported[1]} requires an evidenced numeric/string mapping")
            if re.search(r"\bF\.[A-Za-z_]", value, re.I):
                raise ValueError("RTS Fundamentals/F.xxx and F.xxx.Date require a verified field/date provider crosswalk; automatic mapping is deferred")
            return value
        return _preserve_quoted_literals(text, numeric)

    def lower_field(key, value):
        if str(key).casefold() in {"datavaluefile", "using", "side", "qtytype", "entrytime", "exittime",
                                   "exitlimittime", "exitstoptime", "barsize", "session", "notes"}:
            return value
        return lower(value)

    script = replace(script,
        data={key: lower_field(key, value) for key, value in script.data.items()},
        data_items=[(key, lower_field(key, value)) for key, value in script.data_items],
        library={key: lower(value) for key, value in script.library.items()},
        template={key: lower_field(key, value) for key, value in script.template.items()},
        templates=[replace(template, fields={key: lower_field(key, value) for key, value in template.fields.items()})
                   for template in script.templates],
        strategies=[replace(strategy, fields={key: lower_field(key, value) for key, value in strategy.fields.items()})
                    for strategy in script.strategies])
    workflows = script.source_model.workflows
    script = replace(script, source_model=replace(script.source_model,
        workflows=replace(workflows, scan_fields={key: lower(value, lists=script.run_mode == "scan")
                                                 for key, value in workflows.scan_fields.items()})))
    return script, bindings


def _map_yahoo_source(source_model, cfg, notes) -> bool:
    """Map ``DataSource: Yahoo`` with its IncludeList to the Yahoo provider; nothing is downloaded here."""
    from photontest.data import yahoo_folder
    from photontest.realtest_execution import _is_yahoo, read_csv_symbol_lists

    sources = source_model.import_sources
    if len(sources) != 1 or not _is_yahoo({key.casefold(): value for key, value in sources[0].items()}):
        return False
    try:
        includes, excludes, _ = read_csv_symbol_lists(sources[0])
    except (ValueError, OSError):
        return True  # _resolve_csv_import_paths reported the list
    symbols = [symbol for key, symbol in (includes or {}).items() if key not in excludes]
    if not symbols:
        notes.append(_source_note("error", "_portfolio.import.DataSource",
                                  "DataSource: Yahoo needs an IncludeList, for example IncludeList: SPY, QQQ", "Yahoo"))
        return True
    _check_csv_datafile_consistency(source_model, "", notes)
    cfg["data_source"] = "yfinance:" + ",".join(symbols)
    cfg.setdefault("engine_options", {})["bar_label"] = "end"
    notes.append(_source_note(
        "info", "_portfolio.import.DataSource",
        f"Using Yahoo Finance daily prices, adjusted for splits and dividends, saved in {yahoo_folder()}", "Yahoo"))
    return True


def _map_single_csv_source(source_model, rts_path, cfg, notes) -> bool:
    """Map one local CSV input; RTD SaveAs is an output name, not a second input."""
    sources = source_model.import_sources
    if len(sources) != 1 or str(_ci_get(sources[0], "DataSource") or "CSV").casefold() != "csv":
        return False
    imports = source_model.import_settings
    source = sources[0]
    csv_file = _ci_get(source, "CSVFile")
    folders = _ci_get(source, "DataPath") or []
    if not csv_file and not folders:
        return False
    raw = str(csv_file or folders[0]).strip().strip('"').replace("\\", "/")
    if raw.lower().startswith("?scriptpath?/"):
        raw = raw[len("?scriptpath?/"):]
    path = Path(raw).expanduser()
    path = path.resolve() if path.is_absolute() else (rts_path.parent / path).resolve()
    directory = not csv_file
    if not (path.is_dir() if directory else path.is_file()):
        notes.append(_source_note("error", "_portfolio.import.DataPath" if directory else "_portfolio.import.CSVFile",
                                 "Referenced Import CSV source is missing; bind that source explicitly", str(path)))
        return False
    if not directory and path.suffix.lower() not in {".csv", ".parquet"}:
        notes.append(_source_note("error", "_portfolio.import.CSVFile",
                                 "Local input must be CSV or Parquet", str(path)))
        return False
    target = source_model.execution_settings.data_file
    _check_csv_datafile_consistency(source_model, path, notes)
    cfg["data_source"] = str(path)
    opts = cfg.setdefault("engine_options", {})
    if imports.bar_size:
        try:
            source_timeframe = _normalize_rts_execution_timeframe(imports.bar_size)
            opts["timeframe"] = source_timeframe
            # The test clock and input clock may differ. Flat local files do
            # not carry attrs, so retain the authored import cadence through
            # the existing source-clock option consumed by normal loaders.
            opts["flexdata_timeframe"] = source_timeframe
        except ValueError:
            # Source validation already reports unsupported BarSize.
            pass
    opts["bar_label"] = str(imports.bar_times or "End").casefold()
    notes.append(_source_note(
        "info", "_portfolio.import.CSVFile",
        f"Using local source {path}; native RTD output is superseded by the declared Import CSV",
        str(target or imports.save_as or imports.csv_file),
    ))
    return True


# A research batch maps the same source file's test window on every run: keep its parsed dates and symbols per
# file identity (resolved path, modification time, size, declared date format, holdout). Small LRU; callers only
# read them.
_SOURCE_DATES: dict[tuple, tuple] = {}
_SOURCE_DATES_LIMIT = 4


def _source_dates_symbols(path: Path, date_format: str, holdout_start: str | None = None):
    """The dates and symbols of a CSV or Parquet source. A CSV reads its numeric dates in the bar loader's one order
    (``realtest_execution._csv_day_first``: ``date_format`` as declared, else the file's own dates; with a sealed
    holdout, its visible rows alone). Before, each row was read on its own, month first when it fit, so 09/06/2023
    in a day-first file became 6 September and a sealed row could move the visible test end (Claude final review)."""
    import pandas as pd

    status = path.stat()
    key = (str(path.resolve()), status.st_mtime_ns, status.st_size, date_format, holdout_start)
    if key in _SOURCE_DATES:
        return _SOURCE_DATES[key]
    if path.suffix.lower() == ".csv":
        from photontest.realtest_execution import _csv_day_first, _normalize_csv_time

        names = {str(c).casefold(): c for c in pd.read_csv(path, nrows=0).columns}
        frame = pd.read_csv(path, usecols=[names[key] for key in ("date", "symbol", "time") if key in names])
        dates = frame[names["date"]].astype(str)
        day_first = _csv_day_first(dates, date_format, holdout_start)
        if "time" in names:
            dates = dates + " " + frame[names["time"]].map(_normalize_csv_time)
        dates = pd.DatetimeIndex(pd.to_datetime(dates, format="mixed", errors="raise", dayfirst=day_first))
        symbols = (frame[names["symbol"]].astype(str) if "symbol" in names
                   else pd.Series(path.stem, index=frame.index))
    else:
        frame = pd.read_parquet(path, columns=[])
        if isinstance(frame.index, pd.MultiIndex) and {"date", "symbol"} <= set(frame.index.names):
            dates = pd.DatetimeIndex(pd.to_datetime(frame.index.get_level_values('date'), errors="raise"))
            symbols = pd.Series(frame.index.get_level_values('symbol').astype(str))
        else:
            frame = pd.read_parquet(path, columns=["date", "symbol"])
            dates = pd.DatetimeIndex(pd.to_datetime(frame['date'], errors="raise"))
            symbols = frame['symbol'].astype(str)
    _SOURCE_DATES[key] = (dates, symbols)
    while len(_SOURCE_DATES) > _SOURCE_DATES_LIMIT:
        del _SOURCE_DATES[next(iter(_SOURCE_DATES))]
    return dates, symbols


def _map_local_test_window(source_model, cfg, notes, *, read_bars=True, provider_default=False,
                           holdout_start=None) -> None:
    """Keep source warmup separate from the native-confirmed literal test window. ``holdout_start`` (a sealed
    holdout) leaves out the source bars from that date on, as on the file cut there."""
    fields = source_model.execution_settings.raw_fields
    date_input = _ci_get(fields, "DateInput") or "MDY"
    controls = {name: _ci_get(fields, name) for name in ("DateSym", "NumBars")}
    start = _normalize_rts_date(str(_ci_get(fields, "StartDate") or ""), date_input=date_input)
    raw_end = _ci_get(fields, "EndDate")
    latest_end = str(raw_end or "").strip().casefold() == "latest"
    earliest_start = str(_ci_get(fields, "StartDate") or "").strip().casefold() == "earliest"
    end = None if latest_end else _normalize_rts_date(str(raw_end or ""), date_input=date_input)
    for name, value in controls.items():
        if value is not None and ((start is None and not (
                earliest_start and name == "NumBars" and controls["DateSym"] is None))
                or (end is None and not latest_end)):
            notes.append(_source_note(
                "error", f"_portfolio.settings.{name}",
                f"{name} requires literal StartDate and EndDate; service rewrites left other date-selection shapes unsettled",
                value,
            ))
    from photontest.data import yahoo_symbols

    yahoo = bool(yahoo_symbols(cfg.get("data_source")))
    path = Path(str(cfg.get("data_source") or ""))
    local_recipe = None
    if yahoo:
        local_recipe = next(iter(source_model.import_sources), None)
        sizes = {"import": _ci_get(local_recipe or {}, "BarSize"), "settings": source_model.execution_settings.bar_size}
        for section, size in sizes.items():
            if _normalize_data_bar_size(size or "Daily") != "1d":  # before any price is read, so before any download
                notes.append(_source_note("error", f"_portfolio.{section}.BarSize", "Yahoo Finance gives daily prices only: use "
                                          "BarSize: Daily, or a file with intraday prices", str(size)))
                return
    elif path.is_dir() or path.suffix.lower() == ".csv":
        local_recipe = next((source for source in source_model.import_sources
                             if any(Path(str(value).strip('"')).resolve() == path.resolve()
                                    for key, raw in source.items() if key.casefold() in {"csvfile", "datapath"}
                                    for value in (raw if isinstance(raw, list) else [raw]))), None)
    if not local_recipe if yahoo else (not path.is_file() and not (path.is_dir() and local_recipe)) or (
            path.is_file() and path.suffix.lower() not in {".csv", ".parquet"}):
        if provider_default and start is not None:
            # Like local sources, load preceding history but trade only in the Settings window.
            opts = cfg.setdefault("engine_options", {})
            opts["analysis_start"] = start
            if end is not None:
                opts["analysis_end"] = end
            cfg.pop("start_date", None)  # Use the loader's unrestricted history start.
            notes.append(_source_note("info", "_portfolio.settings.StartDate",
                f"Retaining default provider history for warmup; test window starts at {start}", start))
        if latest_end and provider_default:
            # A selected provider default (not an authored source): without an end date the
            # run reads to the provider's last bar, which is EndDate: Latest.
            notes.append(_source_note("info", "_portfolio.settings.EndDate",
                "EndDate: Latest is the last bar the default data provider loads", str(raw_end)))
        elif latest_end and (cfg.get("data_source") or source_model.import_sources
                             or source_model.execution_settings.data_file):
            # With no data at all (no source, no Import, no DataFile), the caller's "names no data"
            # refusal is the one that applies.
            notes.append(_source_note(
                "error", "_portfolio.settings.EndDate",
                "EndDate: Latest requires a mapped local CSV or Parquet source to resolve the last available date",
                str(raw_end),
            ))
        for name, value in controls.items():
            if value is not None:
                notes.append(_source_note("error", f"_portfolio.settings.{name}",
                    f"{name} requires an explicit local source", value))
        return
    if local_recipe is None and (start is None or end is None) and controls["DateSym"] is None and not latest_end:
        return
    opts = cfg.setdefault("engine_options", {})
    daily = (str(source_model.execution_settings.bar_size or "Daily").casefold() in {"daily", "1d"} and
             opts.get("timeframe", "1d") == "1d" and
             opts.get("flexdata_timeframe", opts.get("timeframe", "1d")) == "1d")
    for name, value in controls.items():
        if value is not None and (not daily or len(source_model.import_sources) > 1):
            notes.append(_source_note("error", f"_portfolio.settings.{name}",
                f"{name} is settled only for a single Daily CSV with literal dates; other clocks/recipes remain unmapped", value))
    if not read_bars:
        return
    import pandas as pd
    try:
        if local_recipe is not None and (yahoo or path.is_dir() or path.suffix.lower() == ".csv"):
            from photontest.realtest_execution import load_ohlcv_csv
            recipe = {key.casefold(): value for key, value in local_recipe.items()}
            recipe["dateinput"] = _ci_get(fields, "DateInput") or "MDY"
            need_symbols = controls["DateSym"] is not None
            frame = load_ohlcv_csv(path, recipe=recipe, projection=True, _window_dates_only=not need_symbols,
                                   source_bar_size=recipe.get("barsize") or opts.get("flexdata_timeframe") or opts.get("timeframe"),
                                   holdout_start=holdout_start)
            dates = pd.DatetimeIndex(frame.index.get_level_values("date"))
            symbols = pd.Series(frame.index.get_level_values("symbol")) if need_symbols else None
        else:
            date_format = next((_ci_get(source, "CSVDateFmt")
                                for source in reversed(source_model.import_sources)
                                if _ci_get(source, "DataSource") is not None), None)
            dates, symbols = _source_dates_symbols(path, str(date_format or "").strip().upper(), holdout_start)
        if dates.empty or dates.isna().any():
            raise ValueError("no valid source dates")
    except (KeyError, ValueError, OSError, ImportError) as exc:
        if yahoo:
            notes.append(_source_note("error", "_portfolio.import.IncludeList", str(exc), str(path)))
            return
        from photontest.realtest_execution import CsvImportRefusal
        notes.append(_source_note("error", "_portfolio.import.CSVFile", str(exc), str(path)) if isinstance(exc, CsvImportRefusal)
                     else _source_note("error", "_portfolio.settings.StartDate",
                                       f"Cannot retain local test-window history: {exc}", str(path)))
        return
    if holdout_start is not None:
        # Sealed bars must not move anything before them: EndDate: Latest, NumBars and the ?StartDate and ?EndDate
        # they bind come from the last bar before the holdout (Codex M1 fix check 1). With no bar left, the run's
        # holdout cut refuses it.
        seen = dates.tz_localize(None) < pd.Timestamp(holdout_start)
        if seen.any():
            dates, symbols = dates[seen], None if symbols is None else symbols[seen]
    local_dates = dates.tz_localize(None)
    if earliest_start or (start is None and _ci_get(fields, "StartDate") is None and local_recipe is not None):
        start = local_dates.min().date().isoformat()
        cfg["start_date"] = start
    if latest_end or (end is None and raw_end is None and local_recipe is not None):
        latest_date = local_dates.max()
        import_end = _normalize_rts_date(str(source_model.import_settings.end_date or ""), date_input=date_input)
        if import_end is not None:
            import_bound = pd.Timestamp(import_end)
            if len(import_end) == 10:
                import_bound += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
            latest_date = min(latest_date, import_bound)
        end = latest_date.date().isoformat()
        cfg["end_date"] = end
    if start is None or end is None:
        symbol = controls["DateSym"]
        if symbol is not None and symbol.casefold() not in set(symbols.str.casefold()):
            notes.append(_source_note("error", "_portfolio.settings.DateSym",
                                     f"DateSym: unrecognized symbol {symbol!r}", symbol))
        return
    opts = cfg.setdefault("engine_options", {})
    # Import bounds admit the source history, independently of Settings test
    # dates. Apply them before selecting a NumBars calendar or warmup start.
    authored_start = _normalize_rts_date(str(source_model.import_settings.start_date or ""), date_input=date_input)
    authored_end = _normalize_rts_date(str(source_model.import_settings.end_date or ""), date_input=date_input)
    admitted = local_dates.notna()
    if authored_start is not None:
        admitted &= local_dates >= pd.Timestamp(authored_start)
    if authored_end is not None:
        end_dates = local_dates.normalize() if len(authored_end) == 10 else local_dates
        admitted &= end_dates <= pd.Timestamp(authored_end)
        # A date-only Import end admits the whole day. Do not replace an
        # earlier same-day Settings timestamp with that wider boundary.
        day_end = pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        import_end = pd.Timestamp(authored_end) + (day_end if len(authored_end) == 10 else pd.Timedelta(0))
        test_end = pd.Timestamp(cfg["end_date"]) + (day_end if len(cfg["end_date"]) == 10 else pd.Timedelta(0))
        if import_end < test_end:
            cfg["end_date"] = authored_end
    dates = dates[admitted]
    if symbols is not None:
        symbols = symbols.loc[admitted]
    if dates.empty:
        notes.append(_source_note("error", "_portfolio.import.StartDate",
                                 "Import date range admits no local source history", str(path)))
        return
    symbol = controls["DateSym"]
    if symbol is not None and symbol.casefold() not in set(symbols.str.casefold()):
        notes.append(_source_note("error", "_portfolio.settings.DateSym",
                                 f"DateSym: unrecognized symbol {symbol!r}", symbol))
    number = controls["NumBars"]
    if number is not None and daily and len(source_model.import_sources) <= 1:
        count = _parse_int_or_none(number)
        calendar = dates.normalize().tz_localize(None).unique().sort_values()
        calendar = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))]
        if count is None or count <= 0 or count > len(calendar):
            notes.append(_source_note("error", "_portfolio.settings.NumBars",
                "NumBars requires a positive integer within the available literal Daily window; other values are unsettled", number))
        else:
            start = calendar[-count].date().isoformat()
    opts["analysis_start"] = start
    opts["analysis_end"] = end
    history_start = dates.min().isoformat(sep=" ")
    cfg["start_date"] = history_start if " " in start or " " in (authored_start or "") else history_start[:10]
    notes.append(_source_note("info", "_portfolio.settings.StartDate",
        f"Retaining local source history from {cfg['start_date']} for warmup; test window is {start} through {end}", start))


def _validate_storage_expressions(script: RTSScript, params: dict[str, Any]) -> None:
    """Validate native storage directives on every effective executable source root."""
    from photontest.expr_ast import CrossAgg, FuncCall, Offset, Variable, walk
    from photontest.expr_parser import parse_expression
    from photontest.engine.indicator_registry import INDICATOR_REGISTRY

    definitions = {key.casefold(): value for key, value in
                   {**script.data, **script.library}.items()
                   if key.casefold() not in {"barsize", "session", "datavaluefile"}
                   and "#datavaluefile" not in value.casefold()}
    roots = list(definitions.items())
    for strategy in script.strategies:
        for field_name, expression in strategy.fields.items():
            disposition = strategy_element_disposition(field_name)
            if disposition is not None and disposition.disposition == "metadata":
                continue
            # Order attributes are transport metadata, not part of the formula.
            expression, _, _ = _extract_order_tif_attribute(expression, field_name=field_name)
            roots.append((f"{strategy.name}.{field_name}", expression))
    for group in script.stats_groups:
        fields = {**group.cap_expressions, **group.unsupported}
        fields.update({key: value for key, value in (
            ("MaxEntries", group.max_entries),
            ("MaxSameSym", group.max_same_symbol_raw),
            ("MaxSameCat", group.max_same_category_raw),
        ) if value is not None})
        roots.extend((f"{group.name}.{key}", value) for key, value in fields.items())
    storage = re.compile(r"#\s*(?:onepersym|oneperdate|slowcalc)\b", re.I)
    if not any(storage.search(expression) for _, expression in roots):
        return

    parsed = {}

    def parse(expression):
        if expression not in parsed:
            parsed[expression] = parse_expression(normalize_imported_rts_expression(
                expression, resolve_functions=True))
        return parsed[expression]

    constants = {key.casefold() for key, value in params.items()
                 if isinstance(value, (int, float))} | {"nan", "true", "false", "inf", "symbol", "stocknum"}

    def has_bar_reference(node, seen):
        for item in walk(node):
            if (isinstance(item, Offset) or
                    isinstance(item, FuncCall) and item.name.casefold() in INDICATOR_REGISTRY):
                return True
            if isinstance(item, (Variable, FuncCall)):
                name = item.name.casefold()
                if name in definitions:
                    if name not in seen and has_bar_reference(parse(definitions[name]), seen | {name}):
                        return True
                elif isinstance(item, Variable) and name not in constants:
                    return True
        return False

    for name, expression in roots:
        if not storage.search(expression):
            continue
        # Normalization also refuses the unsettled #OnePerDate/#SlowCalc forms.
        for node in walk(parse(expression)):
            if (isinstance(node, CrossAgg) and node.func.casefold() == "onepersym"
                    and any(has_bar_reference(arg, {name.casefold()}) for arg in node.args)):
                raise ValueError(f"RealTest #OnePerSym in {name}: cannot be used if the formula has bar references")


def rts_expression_sources(cfg: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Every executable formula of an imported config: (owner, field, text).

    Every strategy field with an expression contract, StatsGroup (and per-strategy cap)
    MaxEntries, Library items, Data item formulas, Learn features and the Scan section; owner and field form
    the note path that locates the item in the script.
    """
    from photontest.dsl_field_contract import FIELD_CONTRACTS, target_event_formulas

    out = []
    for strategy in cfg.get("strategies", []):
        for field_name in sorted(FIELD_CONTRACTS):
            out.append((strategy["name"], field_name, strategy.get(field_name)))
        out.extend((strategy["name"], _TARGET_EVENT_NAMES[field_name], text)
                   for field_name, text in target_event_formulas(strategy))
    for name, group in (cfg.get("engine_options", {}).get("stats_groups") or {}).items():
        members = group.get("strategies") or []
        owner = (members[0] if str(name).startswith("__strategy_caps_") and len(members) == 1
                 else f"_portfolio.statsgroup.{name}")
        out.append((owner, "MaxEntries", group.get("max_entries")))
    out.extend(("_portfolio.library", name, value) for name, value in (cfg.get("library") or {}).items())
    out.extend(("_portfolio.data", name, item.get("expression"))
               for name, item in (cfg.get("data_definitions") or {}).items()
               if "value_file" not in item)  # a DataValueFile item's text is directives, not a formula
    # Learn features (never the target, which only the Learn target parser reads), located at the Learn item.
    out.extend(("_portfolio.data", spec.get("alias"), feature)
               for spec in (cfg.get("engine_options") or {}).get("learn") or ()
               for feature in spec.get("features") or ())
    scan = cfg.get("scan") or {}
    out.extend(("_portfolio.scan", str(name), text)
               for name, text in (*(scan.get("columns") or ()), ("Filter", scan.get("filter"))))
    # A quoted-string item ('label') is a value, not a formula (_string_data_notes reports its use).
    quoted = re.compile(r"""\s*(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')\s*""")
    return [(owner, field_name, value) for owner, field_name, value in out
            if isinstance(value, str) and value.strip() and _coerce_int_or_float(value.strip()) is None
            and not quoted.fullmatch(value)]


_CLOCK_WRAPPERS = frozenset({"daily", "weekly", "monthly", "hourly", "tf"})


def _prices_notes(cfg: dict[str, Any], name: str, *, parent: bool = False) -> list[ConfigNote]:
    """``Prices: <name>``: the dataset's cadence must equal the size of the bars the test trades on, and those bars
    must be the test clock (no aggregation); the run checks the loaded bars again (``datasets.bind_frame``). A
    supplied timeframe source (a CSV Parent recipe, ``tf_data``) would trade on its own unswapped prices: refused."""
    from photontest.data_sources.datasets import (PRICES_TIMEFRAME_SOURCES, _catalog, _prices_row, default_provider,
                                                  prices_cadence_problem)

    options = cfg.get("engine_options") or {}
    if parent or options.get("tf_data"):
        return [_cn("error", "_portfolio", "settings.Prices", PRICES_TIMEFRAME_SOURCES, name)]
    test = str(options.get("timeframe") or "1d")
    source = str(options.get("flexdata_timeframe") or test)
    try:
        source, test = _normalize_rts_execution_timeframe(source), _normalize_rts_execution_timeframe(test)
    except ValueError:
        return []  # the BarSize notes report it
    if source != test:
        problem = (f"Prices: the data's bars are {source} and the test clock is {test}; Prices: swaps the prices of "
                   "the bars the test trades on, so both must be the same (no aggregation)")
    else:
        problem = prices_cadence_problem(_prices_row(_catalog(default_provider()), name), source)
    if problem:
        return [_cn("error", "_portfolio", "settings.Prices", problem, name)]
    return [_cn("info", "_portfolio", "settings.Prices",
                f"Settings Prices is a PhotonTest extension, not RealTest: each bar's O H L C come from dataset "
                f"{name}; V and the other columns stay, and a bar without an exact record is a missing bar "
                "(counted in the run's data report)", name)]


def _store_value_clock_notes(cfg: dict[str, Any], *, parent: bool = False) -> list[ConfigNote]:
    """``StoreValue`` binds on the data's own bars, which must be the test clock (the engine does not build a coarser
    test clock from them). A coarser clock reads each completed period (``datasets.period_values``): a strategy,
    Session or ``DailySetup`` clock, a Data item on another clock, ``Extern(~clock, ...)`` and
    ``Daily/Weekly/Hourly/TF(..., lag >= 1)``. A wrapper read of the forming period (lag 0, or a lag that is not a
    whole number of at least 1) is refused by name: a forming period has no read cutoff yet. So is any wrapper read
    beside a supplied timeframe source (a CSV Parent recipe, ``tf_data``): the wrapper would read the supplied bars,
    which have no StoreValue columns."""
    from photontest.data_sources.datasets import test_clock_problem
    from photontest.expr_ast import FuncCall, Number, Variable, ast_to_string, walk
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    from photontest.tf_resolve import _TF_CODE_MAP

    options = cfg.get("engine_options") or {}
    test = str(options.get("timeframe") or "1d")
    definitions = {str(name).casefold(): text for name, text in (cfg.get("library") or {}).items()}
    definitions.update({str(name).casefold(): item.get("expression")
                        for name, item in (cfg.get("data_definitions") or {}).items()})
    # A Scan column is an alias for the later columns and the Filter.
    definitions.update({str(name).casefold(): text for name, text in (cfg.get("scan") or {}).get("columns") or ()})
    bound = {str(column).casefold() for column in options.get("dataset_columns") or ()}

    def on_test_clock(selector):
        try:
            return _normalize_rts_execution_timeframe(selector) == _normalize_rts_execution_timeframe(test)
        except ValueError:
            return False

    def tree(text):
        try:
            return parse_expression(text) if isinstance(text, str) and text.strip() else None
        except (ExpressionSyntaxError, ValueError, TypeError):
            return None  # the formula's own converter reports invalid syntax

    def reads(node, seen=frozenset()):
        for item in walk(node) if node is not None else ():
            if isinstance(item, Variable):
                name = item.name.casefold()
                if name in bound:
                    return True
                if name in definitions and name not in seen and reads(tree(definitions[name]), seen | {name}):
                    return True
        return False

    notes = []
    supplied = parent or bool(options.get("tf_data"))
    source = options.get("flexdata_timeframe")
    if source and str(source) != test:
        notes.append(_cn("error", "_portfolio", "settings.BarSize", test_clock_problem(source, test), test))
    for owner, field_name, text in rts_expression_sources(cfg):
        for node in walk(tree(text)) if tree(text) is not None else ():
            if not isinstance(node, FuncCall) or node.name.casefold() not in _CLOCK_WRAPPERS:
                continue
            name = node.name.casefold()
            if name == "tf":
                code = node.args[0] if node.args else None
                clock = _TF_CODE_MAP.get(code.name.casefold()) if isinstance(code, Variable) else None
                inner, lag = node.args[1:2], node.args[2] if len(node.args) > 2 else None
            else:
                clock, inner, lag = name, node.args[:1], node.args[1] if len(node.args) > 1 else None
            completed = lag is None or (isinstance(lag, Number) and float(lag.value).is_integer() and lag.value >= 1)
            if (completed and not supplied) or (clock is not None and on_test_clock(clock)) or not any(
                    reads(arg) for arg in inner):
                continue
            if completed:
                notes.append(_cn("error", owner, field_name, f"{ast_to_string(node)} reads StoreValue beside a "
                                 "supplied timeframe source (a CSV Parent recipe or tf_data): the wrapper reads the "
                                 "supplied bars, which have no StoreValue columns; read it with a strategy BarSize "
                                 "or Extern(~clock, ...) instead", text))
                break
            notes.append(_cn("error", owner, field_name,
                             f"{ast_to_string(node)} reads StoreValue on the forming {clock or name} period (lag "
                             f"{ast_to_string(lag)}); a forming period has no read cutoff yet, so StoreValue reads "
                             "only completed periods there: use a lag of 1 or more", text))
            break
    return notes


_PERIOD_ENDS = re.compile(r"\b(EndOf(?:Week|Month|Quarter|Year)|TradingDaysLeftInMonth)\b", re.I)


_TRAILING_STOP = re.compile(r"\b(?:(Highest|HHV)\(\s*([HC])|(?:Lowest|LLV)\(\s*([LC]))\s*,\s*bars_held\s*\)(?!\s*\[)", re.I)


def _trailing_stop_from_the_price_paid(cfg: dict[str, Any]) -> None:
    """RealTest's trailing stop, ExitStop: Highest(H, BarsHeld) * 0.97, starts at the price paid (owner, 2026-12-29): BarsHeld is 0 on
    the day of the buy, and a window of 0 bars stops the run. For an entry at the close and a stop sent at the next open the window starts with
    the day of the buy; BarsHeld stays 0 there on a day without a bar of the stock."""
    def since_entry(match):
        word = "high_since_entry" if match[1] else "low_since_entry"
        return f"nonan(close_{word}, fill_price)" if (match[2] or match[3]).upper() == "C" else word  # no close yet on day one

    for strategy in cfg.get("strategies") or []:
        if isinstance(strategy.get("exit_stop"), str):
            later = strategy.get("entry_time") in ("this_close", "next_close") or strategy.get("exit_stop_time") == "next_open"
            strategy["exit_stop"] = _TRAILING_STOP.sub(
                (lambda match: match[0].replace("bars_held", "rt_max(bars_held, 1)")) if later else since_entry, strategy["exit_stop"])


def _period_end_notes(cfg: dict[str, Any]) -> list[ConfigNote]:
    """One warning when a daily script reads period ends without an exchange calendar (``bar_context``)."""
    options = cfg.get("engine_options") or {}
    if (options.get("calendar") or options.get("flexdata_market") == "crypto"
            or str(options.get("flexdata_timeframe") or options.get("timeframe") or "1d") != "1d"):
        return []
    for owner, field_name, value in rts_expression_sources(cfg):
        if match := _PERIOD_ENDS.search(value):
            return [_cn("warning", owner, field_name,
                        f"{match[1]} counts Monday to Friday, so a period that ends on a market holiday is missed. "
                        "Add Calendar: NYSE to Settings", value)]
    return []


def _engine_static_notes(cfg: dict[str, Any]) -> list[ConfigNote]:
    """Script errors engine preparation would raise only after loading data.

    Every formula must parse (the engine parses each one), and ``Extern(@name, ...)``
    must name a strategy, a StatsGroup or Combined (the rule of ``prepare_expressions``).
    The import does not judge words: a Python user may supply the value of any function. Who
    runs or checks a script asks ``rts_check.script_notes`` and the data's columns.
    """
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    from photontest.rts_check import unknown_strategy_references

    notes = []
    for owner, field_name, value in rts_expression_sources(cfg):
        try:
            parse_expression(value)
        except ExpressionSyntaxError as exc:
            notes.append(_cn("error", owner, field_name, f"Formula does not parse: {str(exc).splitlines()[0]}", value))
    groups = cfg.get("engine_options", {}).get("stats_groups") or {}
    scope = [strategy["name"] for strategy in cfg.get("strategies", [])] + list(groups)
    for name, field_name, reference in unknown_strategy_references(cfg.get("strategies", []), scope):
        notes.append(_cn("error", name, field_name, f"unknown strategy reference {reference!r}", reference))
    return notes


def _string_data_notes(cfg: dict[str, Any]) -> list[ConfigNote]:
    """A quoted-string Data/Library item (``sym: "$BTCUSDT"``). Native accepts it, but its value
    is not the symbol (``"$AAA"`` reads 4 and ``Symbol = sym`` with ``"$BBB"`` never matches;
    cases t_string_*). An unused item has no effect and is dropped; a used one is refused."""
    library = cfg.get("library") or {}
    strings = [name for name, value in library.items()
               if isinstance(value, str) and re.fullmatch(r'\s*"[^"]*"\s*', value)]
    out: list[ConfigNote] = []
    for name in strings:
        pattern = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
        formulas = [value for key, value in library.items() if key != name]
        formulas += [definition.get("expression") for definition in (cfg.get("data_definitions") or {}).values()]
        formulas += [value for strategy in cfg.get("strategies") or [] for value in strategy.values()]
        if any(isinstance(text, str) and pattern.search(text) for text in formulas):
            out.append(_cn("error", "_portfolio", f"library.{name}",
                "A string Data item is used: its value is not the symbol, so Symbol = such an item "
                "never matches; write Symbol = $SYM instead",
                library[name]))
        else:
            library.pop(name)
            out.append(_cn("info", "_portfolio", f"library.{name}",
                "Unused RealTest string Data item dropped (no effect natively)", ""))
    return out


def _setup_skip_candidate_notes(cfg: dict[str, Any]) -> list[ConfigNote]:
    """SetupSkip reading the candidate's own Side or FillFraction outside PositionSum/OrderSum
    (e.g. ``NetExpLive: Side * FillFraction``). Natively that is the candidate's own order
    fraction (n_own_15: no skip at 0.15 with 10% orders), not OrderSum(Side * FillFraction),
    which sums today's orders (n_os_15: the second order is skipped). Photon's SetupSkip has
    no candidate-own value, so the form is refused."""
    from photontest.expr_ast import FuncCall, Variable, walk
    from photontest.expr_parser import parse_expression

    library = {str(key).casefold(): value for key, value in (cfg.get("library") or {}).items()}
    out: list[ConfigNote] = []
    for strategy in cfg.get("strategies") or []:
        pending, seen, bare = [strategy.get("setup_skip")], set(), set()
        while pending:
            text = pending.pop()
            if not isinstance(text, str):
                continue
            try:
                tree = parse_expression(text)
            except Exception:
                continue
            inside = {id(node) for call in walk(tree)
                      if isinstance(call, FuncCall) and call.name.casefold() in {"positionsum", "ordersum", "setupsum"}
                      for arg in call.args for node in walk(arg)}
            for node in walk(tree):
                if not isinstance(node, Variable) or id(node) in inside:
                    continue
                key = node.name.casefold()
                if key in {"side", "fillfraction", "fill_fraction"}:
                    bare.add(node.name)
                elif key in library and key not in seen:
                    seen.add(key)
                    pending.append(library[key])
        if bare:
            out.append(_cn("error", strategy["name"], "SetupSkip",
                f"SetupSkip reads the candidate's own {', '.join(sorted(bare))} outside "
                "PositionSum/OrderSum (e.g. NetExpLive: Side * FillFraction): natively that is the "
                "candidate's own order fraction, not OrderSum(Side * FillFraction); Photon has no "
                "such SetupSkip value", strategy.get("setup_skip")))
    return out


def _runtime_form_notes(cfg: dict[str, Any], static_context: dict[str, Any]) -> list[ConfigNote]:
    """Report at import the forms the run would reject, with the native reason.

    - EntrySetup must pass the compiler's runtime-identifier contract (the same
      calls the compiler makes), e.g. a ``NetExp`` alias of
      ``Combined(PositionSum(...) + OrderSum(...))``.
    - RealTest series functions need literal (or static) counts, or ``min(BarNum, n)``
      where that form is settled (available-bar windows for Highest, Lowest, MA and
      PercentRank; ROC equals its plain count). Other bar-varying counts are refused.
    """
    from photontest.engine.compiler import (
        _assert_field_runtime_contract, _is_runtime_flat_scope_extern, _is_runtime_scope_extern,
        _rewrite_ergonomic_helpers, _rewrite_portfolio_intrinsics, _strip_extern_calls,
        lower_indicator_calls)
    from photontest.engine.indicator_registry import (
        INDICATOR_REGISTRY, _available_count_function, postprocess_signature)
    from photontest.engine.library import substitute_scalars
    from photontest.expr_ast import FuncCall, ast_to_string, walk
    from photontest.expr_parser import parse_expression
    from photontest.realtest_indicators import REALTEST_SERIES_FUNCTIONS

    out: list[ConfigNote] = []
    for strategy in cfg.get("strategies") or []:
        entry = strategy.get("entry_setup")
        if strategy.get("position_mode") == "target" or not isinstance(entry, str):
            continue
        try:
            source = _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(entry)))
            _assert_field_runtime_contract(_rewrite_portfolio_intrinsics(
                _strip_extern_calls(source),
                preserve_aggregate_funcs=any(_is_runtime_scope_extern(node) or _is_runtime_flat_scope_extern(node)
                                             for node in walk(source))), "entry_setup")
        except ValueError as exc:
            if "does not support runtime identifiers" in str(exc):
                out.append(_cn("error", strategy["name"], "EntrySetup",
                    f"{exc}: EntrySetup is decided before position, order and trade state, so it "
                    "cannot read them (for example a NetExp alias of Combined(PositionSum(...) + "
                    "OrderSum(...)))" + (
                        ". That no strategy holds the symbol is a condition of its own: Extern(@Name, Shares = 0), "
                        "with the name of a Strategy or a StatsGroup" if "fill_shares" in str(exc) else ""), entry))
        except Exception:
            continue  # other expression errors keep their own report

    static = {str(key).casefold(): float(value) for key, value in static_context.items()
              if isinstance(value, (int, float)) and not isinstance(value, bool)}
    roots = [("_portfolio", f"library.{key}", value) for key, value in (cfg.get("library") or {}).items()]
    roots += [("_portfolio", f"data.{key}", definition.get("expression"))
              for key, definition in (cfg.get("data_definitions") or {}).items()]
    roots += [(strategy["name"], key, value) for strategy in cfg.get("strategies") or []
              for key, value in strategy.items() if key != "name"]
    for owner, field_name, value in roots:
        if not isinstance(value, str) or not any(word in value.casefold() for word in ("rt_", "bar_num")):
            continue
        try:
            nodes = list(walk(substitute_scalars(parse_expression(value), static)))
        except Exception:
            continue
        for node in nodes:
            low = node.name.casefold() if isinstance(node, FuncCall) else ""
            if low not in REALTEST_SERIES_FUNCTIONS and low not in INDICATOR_REGISTRY:
                continue
            try:
                _available_count_function(low, node.args)
                signature = postprocess_signature(low, node.args) if low in REALTEST_SERIES_FUNCTIONS else None
            except ValueError as exc:
                out.append(_cn("error", owner, field_name, str(exc), value))
                break
            if signature is not None and any(param is None for param in signature[1]):
                out.append(_cn("error", owner, field_name,
                    f"RealTest {node.name[3:]} needs a literal or static count, or min(BarNum, n) "
                    f"for PercentRank and MA: {ast_to_string(node)} varies by bar in another way "
                    "(a count that changes per bar is not supported here)",
                    value))
                break
    for owner, field_name, value in roots:  # a stock never sold has no BarsSinceExit, and a missing value lets no entry through
        text = str(value).casefold().replace("_", "")
        if field_name in {"entry_setup", "setup_skip", "entry_skip"} and "barssinceexit" in text and not re.search(r"\b(nonan|nz|isnan)\s*\(", text):
            out.append(_cn("warning", owner, field_name, "BarsSinceExit has no value before a stock's first exit, and a formula without a value "
                           "buys nothing: write NoNan(BarsSinceExit, 99)", value))
    return out



def _lower_rts_import_constants(script: RTSScript) -> tuple[RTSScript, set[str]]:
    referenced_dates = set()
    def lower(value):
        def substitute(part):
            def bind(match):
                name = match.group(1).casefold()
                if name in {"startdate", "enddate"}:
                    referenced_dates.add(name)
                    return "__rts_" + name
                if name == "scriptname" and not script.script_name:
                    raise ValueError("RealTest ?ScriptName requires an explicit source identity")
                return json.dumps(script.run_mode if name == "runmode" else script.script_name)
            return re.sub(r"(?<![\w.])\?(StartDate|EndDate|RunMode|ScriptName)\b", bind, part, flags=re.I)
        return _preserve_quoted_literals(str(value), substitute)
    def mapping(values):
        return {name: lower(value) for name, value in values.items()}
    source_model = replace(script.source_model,
        test_data=mapping(script.source_model.test_data),
        workflows=replace(script.source_model.workflows,
                          scan_fields=mapping(script.source_model.workflows.scan_fields)),
        output_formulas=[replace(item, formula=lower(item.formula)) for item in script.source_model.output_formulas])
    return replace(script, data=mapping(script.data), data_items=[(name, lower(value)) for name, value in script.data_items],
                   library=mapping(script.library), parameters=mapping(script.parameters), template=mapping(script.template),
                   strategies=[replace(item, fields=mapping(item.fields)) for item in script.strategies],
                   templates=[replace(item, fields=mapping(item.fields)) for item in script.templates],
                   source_model=source_model), referenced_dates


def _expand_rts_library_calls(script: RTSScript) -> RTSScript:
    from photontest.engine.library import expand_library_functions
    from photontest.expr_ast import FuncCall, Variable, ast_to_string, walk
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    definitions = {}
    callable_names = set()
    for name, formula in script.library.items():
        try:
            body = parse_expression(normalize_realtest_syntax(formula))
        except (ValueError, ExpressionSyntaxError):
            continue  # Ordinary conversion owns invalid formula diagnostics.
        definitions[name] = body
        if any(isinstance(item, Variable) and re.fullmatch(r"arg[1-9]", item.name, re.I) for item in walk(body)):
            callable_names.add(name.casefold())
    if not definitions:
        return script
    dependencies = {name.casefold(): {
        item.name.casefold() for item in walk(body)
        if isinstance(item, FuncCall) or isinstance(item, Variable) and item.name.casefold() in callable_names
    } for name, body in definitions.items()}
    cycle = _find_dependency_cycle(dependencies)
    if cycle is not None:
        raise ValueError("Cyclic Library call: " + " -> ".join(cycle))
    def expand(formula):
        text = str(formula)
        has_call = False
        def detect(part):
            nonlocal has_call
            has_call |= any(name.casefold() in callable_names for name in _RX_WORD.findall(part))
            has_call |= any(match.group(1).casefold() in definitions_ci
                            for match in re.finditer(r"\b([A-Za-z_][\w.]*)\s*\(", part))
            return part
        definitions_ci = {name.casefold() for name in definitions}
        _preserve_quoted_literals(text, detect)
        if not has_call:
            return text
        _refuse_rts_boolean_symbols(text)
        expanded = expand_library_functions(parse_expression(normalize_realtest_syntax(text)), definitions)
        return _preserve_quoted_literals(ast_to_string(expanded),
                lambda part: part.replace("&", " and ").replace("|", " or "))
    def mapping(values):
        return {name: expand(value) for name, value in values.items()}
    def expand_learn(text):
        # A Learn call is no formula: expand each feature, the row condition and the up and down levels of a
        # Barrier target, never the whole call. The rest of a target calls no Library function (its parser allows
        # only FwdRet, FwdVol, Barrier, numbers and Parameters there), so it keeps its text.
        from photontest.learn.spec import _scan, _stripped, split_learn_call, split_learn_list
        pairs, problems = split_learn_call(text)
        features = next(((value, span) for keyword, value, span in pairs
                         if keyword.rpartition(".")[2] == "features"), None)
        items, problems = split_learn_list(features[0]) if features and not problems else ([], ["no features"])
        if problems:
            return text  # the Learn parser reports them
        edits = [(features[1], "[" + ", ".join(expand(item) for item, _ in items) + "]")]
        edits += [(span, expand(value)) for keyword, value, span in pairs if keyword.rpartition(".")[2] == "rows"]
        for keyword, value, (start, _) in pairs:
            head = re.match(r"\s*Barrier\s*\(", value, re.I) if keyword.rpartition(".")[2] == "target" else None
            for part in (_scan(value, head.end(), ")")[0] if head else [])[:2]:   # up and down; [] if malformed
                a, b = _stripped(value, part)
                if expand(value[a:b]) != value[a:b]:
                    edits.append(((start + a, start + b), expand(value[a:b])))
        for (start, end), value in sorted(edits, reverse=True):
            text = text[:start] + value + text[end:]
        return text
    library = {name: expand(value) for name, value in script.library.items() if name.casefold() not in callable_names}
    return replace(script, data=mapping(script.data), data_items=[
        (name, expand_learn(value) if name in script.learns else expand(value)) for name, value in script.data_items],
                   library=library, template=mapping(script.template),
                   strategies=[replace(item, fields=mapping(item.fields)) for item in script.strategies],
                   templates=[replace(item, fields=mapping(item.fields)) for item in script.templates],
                   source_model=replace(script.source_model,
                       workflows=replace(script.source_model.workflows,
                           scan_fields=mapping(script.source_model.workflows.scan_fields)
                           if script.run_mode == "scan" else script.source_model.workflows.scan_fields)))


_RUNTIME_STATISTIC_READ = re.compile(r"\bS\.[A-Za-z]\w*|\b(?:Combined|Extern)\s*\(|\bOwnEquity\b", re.I)


def _mark_to_market_false_notes(strategies, intraday: bool) -> list[ConfigNote]:
    """MarkToMarket: False (closed-trade equity) is a reporting basis here: the run trades on marked equity,
    so it is accepted only where no trade can read the strategy equity (no compounding, Allocation,
    StartPercent, Percent sizing or statistic reads anywhere in the script) and on daily bars."""
    off = [s for s in strategies if _parse_bool_or_none(_ci_get(s.fields, "MarkToMarket")) is False]
    if not off:
        return []
    notes = []
    reason = ("MarkToMarket: False is a closed-trade reporting basis here; it is refused where trades can read the "
              "strategy equity: ")
    if intraday:
        notes.append(_cn("error", off[0].name, "MarkToMarket", reason + "intraday bars are not settled", "False"))
    for strategy in off:
        for name in ("Allocation", "StartPercent"):
            if _ci_get(strategy.fields, name) is not None:
                notes.append(_cn("error", strategy.name, "MarkToMarket", reason + f"{name} on its strategy", "False"))
        if str(_ci_get(strategy.fields, "QtyType") or "").strip().casefold() == "percent":
            notes.append(_cn("error", strategy.name, "MarkToMarket", reason + "QtyType Percent sizes from S.Alloc", "False"))
    for strategy in strategies:
        if _parse_bool_or_none(_ci_get(strategy.fields, "Compounded")) is True:
            notes.append(_cn("error", strategy.name, "MarkToMarket",
                             reason + "a compounded strategy sizes from Combined(S.Equity)", "False"))
        for field, raw in (strategy.fields or {}).items():
            if str(field).casefold() in {"notes", "ordernote"} or not isinstance(raw, str):
                continue
            if _RUNTIME_STATISTIC_READ.search(raw):
                notes.append(_cn("error", strategy.name, field, reason + "this formula reads strategy statistics", raw))
    return notes


def _realtest_compounding_flags(script: RTSScript) -> dict[str, tuple[bool, bool]]:
    """Detect native reporting flags before S.Equity and S.Alloc aliases collapse."""
    from photontest.expr_ast import Expr, FuncCall, Variable
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    from photontest.realtest_normalize import normalize_realtest_syntax

    definitions = {name.casefold(): str(value) for name, value in
                   {**script.parameters, **script.data, **script.library}.items()}

    normalized: dict[str, str] = {}

    def references(expression, seen=frozenset()):
        try:
            text = str(expression)
            if text not in normalized:
                normalized[text] = normalize_realtest_syntax(text)
            ast = parse_expression(normalized[text])
        except (ValueError, ExpressionSyntaxError):
            return set()  # Ordinary conversion reports malformed formulas.
        def visit(node):
            if isinstance(node, FuncCall) and node.name.casefold() == 'item':
                return set()  # Native quantity_item detects no dependency through Item.
            if isinstance(node, Variable):
                name = node.name.casefold()
                if name in definitions and name not in seen:
                    return references(definitions[name], seen | {name})
                return {name}
            result = set()
            if isinstance(node, _EXPR_TYPES):
                for field in fields(node):
                    child = getattr(node, field.name)
                    for value in child if isinstance(child, tuple) else (child,):
                        if isinstance(value, _EXPR_TYPES):
                            result.update(visit(value))
            return result
        return visit(ast)

    flags = {}
    for strategy in script.strategies:
        declared = _parse_bool_or_none(_ci_get(strategy.fields, 'Compounded'))
        raw_allocation = _ci_get(strategy.fields, 'Allocation')
        allocation = references(raw_allocation or 'Combined(S.Equity)')
        quantity = references(_ci_get(strategy.fields, 'Quantity') or 'S.Alloc')
        if str(_ci_get(strategy.fields, 'QtyType') or 'Shares').casefold() == 'percent':
            quantity.add('s.alloc')
        flag = declared if declared is not None else ('s.equity' in quantity or
                                's.equity' in allocation and 's.alloc' in quantity)
        flags[strategy.name] = (flag, bool(flag or raw_allocation and 's.equity' in allocation))
    return flags


def _read_owner_fee_list(raw: str, rts_path: Path, bindings: dict[str, str | Path] | None,
                         label: str = "FeesList") -> list:
    """Resolve and bind dated FeesList/CashList amounts once; serialized configs retain values, not a path."""
    from photontest.realtest_execution import _resolve_import_recipe_path
    text = str(raw).strip().strip('"')
    match = re.fullmatch(r"\{\{resource:([^}]+)\}\}", text)
    if match:
        text = match.group(1)
    bound = (bindings or {}).get(text)
    fee_path = Path(bound) if bound is not None else _resolve_import_recipe_path(text, rts_path)
    rows = []
    with fee_path.open(newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) < 2:
                raise ValueError(f"{label} {fee_path.name}:{line} requires date and amount")
            if line == 1 and row[0].strip().casefold() in {"date", "dates"}:
                continue
            text_date = row[0].strip()
            day = None
            for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%Y%m%d"):
                try:
                    day = datetime.strptime(text_date, fmt).date().isoformat()
                    break
                except ValueError:
                    pass
            if day is None:
                raise ValueError(f"{label} {fee_path.name}:{line} has unsupported date {text_date!r}")
            amount = float(row[1].strip())
            if not math.isfinite(amount):
                raise ValueError(f"{label} {fee_path.name}:{line} requires a finite amount")
            rows.append([day, amount])
    return rows




def rts_authors_data_source(source_model) -> bool:
    """True when the script names its own data (an Import recipe or a Settings DataFile)."""
    return bool(source_model.import_sources or source_model.execution_settings.data_file)


def _apply_default_data(spec, source_model, cfg, notes) -> None:
    """Use the configured default dataset when the script authors no data source at all."""
    if spec is None or rts_authors_data_source(source_model):
        return
    opts = cfg.setdefault("engine_options", {})
    if spec["kind"] == "flexdata":
        symbols = spec.get("symbols") or []
        cfg["data_source"] = "flexdata:" + ",".join(symbols) if symbols else "flexdata"
        for key, option in (("universe", "flexdata_universe"), ("market", "flexdata_market")):
            if spec.get(key):
                opts[option] = spec[key]
    elif spec["kind"] == "yahoo":
        cfg["data_source"] = "yfinance:" + ",".join(spec["symbols"])
    else:
        path = Path(str(spec["path"])).expanduser().resolve()
        if not path.exists():
            notes.append(_source_note("error", "_portfolio.data_source",
                                      f"Default dataset from {spec['origin']} is missing", str(path)))
            return
        cfg["data_source"] = str(path)
    if spec.get("timeframe"):
        try:
            timeframe = _normalize_rts_execution_timeframe(spec["timeframe"])
        except ValueError as exc:
            notes.append(_source_note("error", "_portfolio.data_source", f"Default dataset timeframe: {exc}",
                                      str(spec["timeframe"])))
            return
        # The data's own bars are the source clock, and the test clock unless Settings BarSize says otherwise.
        opts["flexdata_timeframe"] = timeframe
        opts.setdefault("timeframe", timeframe)
    if spec.get("bar_label"):
        opts["bar_label"] = str(spec["bar_label"]).casefold()
    notes.append(_source_note("info", "_portfolio.data_source",
                              f"The script has no Import: using the default dataset {cfg['data_source']} "
                              f"(from {spec['origin']})", str(cfg["data_source"])))


def _rts_data_step(script, p, cfg, notes, *, data_definitions, stock_bindings, authored_source_model,
                   mode, read_bars, default_data=None, holdout_start=None):
    """The importer's data step: resolve the script's sources, files and test window.

    The rest of ``import_rts`` is the static step, which reads no data. With
    ``read_bars=False`` (``photontest -check``) this step checks that sources exist
    and reads metadata only (list, SymInfo and header files), never bars; its notes
    are then marked ``source="rts_data"``. Uses ``default_data`` only when the script
    authors no source.
    """
    from photontest.data import yahoo_symbols

    known = {id(note) for note in notes}
    import_sources_before_selection = script.source_model.import_sources
    script = replace(script, source_model=_select_import_output(
        script.source_model, notes,
        authored_data_file=authored_source_model.execution_settings.data_file,
    ))
    selected_import_indices = [import_sources_before_selection.index(source)
                               for source in script.source_model.import_sources]
    script = replace(script, source_model=_resolve_csv_import_paths(script.source_model, p, notes))
    if _check_sym_info_files(script.source_model, p, cfg, notes):
        stock_bindings["economics"] = True
        for strategy in cfg.get("strategies", []):
            if strategy.get("price_round") is None:
                strategy["price_round"] = "_rt_ticksize"
                spec = {"column": "_rt_ticksize", "field": "tick_size", "kind": "instrument"}
                if spec not in stock_bindings["metadata"]:
                    stock_bindings["metadata"].append(spec)
    if any(strategy.get("price_round") is None for strategy in cfg.get("strategies", [])):
        # No PriceRound and no tick metadata: RealTest's default TickSize, 0.01 at or above 1 and
        # 0.0001 below (native D1 control). Missing tick metadata stays distinct from an authored
        # PriceRound, which is kept as written; supplied instrument ticks above keep their own.
        cfg.setdefault("engine_options", {})["rt_default_tick"] = True
    if read_bars:
        _map_value_file_delistings(data_definitions, cfg, notes)
    csv_sources_mapped = _map_csv_parent_child_sources(script.source_model, p, cfg, notes, read_bars=read_bars)
    if not csv_sources_mapped:
        csv_sources_mapped = (_map_yahoo_source(script.source_model, cfg, notes)
                              or _map_single_csv_source(script.source_model, p, cfg, notes))
    before_settings = {id(note) for note in notes}
    _map_rts_execution_settings(script.source_model, p, cfg, notes, csv_sources_mapped=csv_sources_mapped, mode=mode)
    # Settings policy notes are about the script (DataFile stays a data path).
    known.update(id(note) for note in notes if id(note) not in before_settings)
    _apply_default_data(default_data, script.source_model, cfg, notes)
    instrument_metadata = cfg.get("engine_options", {}).get("instrument_metadata_by_symbol", {})
    if any(facts.get("price_mult", 1) != 1 for facts in instrument_metadata.values()):
        sources = [cfg.get("data_source"), *(item.get("data_source") for item in
                   cfg.get("engine_options", {}).get("tf_data", {}).values())]
        if any(source and Path(source).suffix.casefold() == ".parquet" for source in sources):
            notes.append(_source_note("error", "_portfolio.import.SymInfoFile",
                "Non-unit PriceMult requires CSV admission; the Parquet loader does not apply it", ""))
    _map_local_test_window(script.source_model, cfg, notes, read_bars=read_bars, provider_default=(
        default_data is not None and default_data["kind"] in {"flexdata", "yahoo"}
        and not rts_authors_data_source(script.source_model)), holdout_start=holdout_start)
    if yahoo_symbols(cfg.get("data_source")) and _parse_bool_or_none(
            _ci_get(script.source_model.execution_settings.raw_fields, "Dividends")):
        notes.append(_source_note(
            "error", "_portfolio.settings.Dividends",
            "Yahoo prices already include dividends, so Dividends: True would pay them twice; remove this line", "True"))
    if stock_bindings.get("lists"):
        stock_bindings["ordered_include_lists"] = [
            asdict(item) for item in script.source_model.ordered_include_lists]
    if any(key.casefold() == "eventlistfile" for source in script.source_model.import_sources for key in source):
        if _parse_bool_or_none(_ci_get(script.source_model.execution_settings.raw_fields, "Dividends")) is False:
            notes.append(_source_note(
                "error", "_portfolio.settings.Dividends",
                "Settings Dividends: False cannot turn off the dividends of an Import EventListFile", "False"))
        # An authored dividend event is cash input even when no formula reads it.
        from photontest.data_sources.events import event_column
        dividend = {"type": -1, "latest": False, "column": event_column(-1, False)}
        if dividend not in stock_bindings["events"]:
            stock_bindings["events"].append(dividend)
        cfg.setdefault("engine_options", {})["corporate_action_policy"] = "raw_with_separate_actions"
    if not read_bars:
        notes[:] = [note if id(note) in known else replace(note, source="rts_data") for note in notes]
    return script, import_sources_before_selection, selected_import_indices


def _rts_minmax_ast(node):
    """RTS missing operands propagate; undefined prior levels can seed a pair."""
    from photontest.expr_ast import FuncCall, Number, Variable

    updates = {}
    for item in fields(node):
        value = getattr(node, item.name)
        if isinstance(value, _EXPR_TYPES):
            updates[item.name] = _rts_minmax_ast(value)
        elif isinstance(value, tuple):
            updates[item.name] = tuple(_rts_minmax_ast(child) if isinstance(child, _EXPR_TYPES)
                                       else child for child in value)
    node = replace(node, **updates)
    if not isinstance(node, FuncCall) or node.name.casefold() not in {'min', 'max'}:
        return node
    args = node.args
    if len(args) == 2:
        previous = [isinstance(arg, Variable) and arg.name.casefold() in {
            'prevexitstop', 'prevexitlimit'} for arg in args]
        if sum(previous) == 1:
            index = previous.index(True)
            sign = -1 if args[index].name.casefold() == 'prevexitstop' else 1
            sentinel = Number(sign * math.nextafter(1e14, math.inf))
            seeded = FuncCall('nz', (args[index], sentinel))
            args = tuple(seeded if i == index else arg for i, arg in enumerate(args))
    return FuncCall('rt_' + node.name.casefold(), args)


def _rts_formula_context(cfg, script, static):
    """Lower RTS-only missing-value rules and stored/inline indicator contexts."""
    from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS, rewrite_target_events
    from photontest.expr_ast import BinOp, Compare, CrossAgg, FuncCall, Number, Offset, UnaryOp, Variable, ast_to_string
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    from photontest.realtest_indicators import DEFAULT_EMA_PRECISION_PCT

    available = Number(float(cfg['engine_options'].get('rt_library_use_available_bars', False)))
    precision = float(cfg['engine_options'].get('rt_ema_precision_pct', DEFAULT_EMA_PRECISION_PCT))
    # The default precision keeps the formula text (and its cache identity) unchanged.
    extra = () if precision == DEFAULT_EMA_PRECISION_PCT else (Number(precision),)
    static = {str(key).casefold(): value for key, value in static.items()}
    generated = {}

    def expression(text, stored=False, materialize=False, indicators=True, exit_fraction=False):
        if not isinstance(text, str) or not re.search(r'\b(?:min|max|rtema|atr|rsi|rsif|adx)\s*\(', text, re.I):
            return text

        def rewrite(node):
            if isinstance(node, FuncCall):
                args = tuple(rewrite(arg) for arg in node.args)
                name = node.name.casefold()
                if indicators and name in {'rtema', 'atr', 'rsi', 'adx'}:
                    kind = 'ema' if name == 'rtema' else name
                    if len(args) == 1:
                        value, count = Variable('C'), args[0]
                    elif len(args) == 2 and kind in {'ema', 'rsi'}:
                        value, count = args
                        if kind == 'rsi':
                            kind = 'rsif'
                    else:
                        return FuncCall(node.name, args)
                    if isinstance(count, Variable) and count.name.casefold() in static:
                        count = Number(float(static[count.name.casefold()]))
                    sources = (Variable('H'), Variable('L')) if kind in {'atr', 'adx'} else ()
                    call = FuncCall(f"rt_{'stored' if stored else 'inline'}_{kind}",
                                    (value, count, *sources, Variable('C'), available, *extra))
                    if materialize:
                        formula = ast_to_string(call)
                        alias = '__rts_window_' + hashlib.sha256(formula.encode()).hexdigest()[:16]
                        generated[alias] = formula
                        return Variable(alias)
                    return call
                return FuncCall(node.name, args)
            if isinstance(node, (BinOp, Compare)):
                return type(node)(node.op, rewrite(node.left), rewrite(node.right))
            if isinstance(node, UnaryOp):
                return UnaryOp(node.op, rewrite(node.operand))
            if isinstance(node, Offset):
                return Offset(rewrite(node.expr), rewrite(node.n))
            if isinstance(node, CrossAgg):
                return CrossAgg(node.func, tuple(rewrite(arg) for arg in node.args))
            return node

        try:
            tree = parse_expression(text)
        except ExpressionSyntaxError:
            return text  # The static check reports the parse error with its line.
        tree = rewrite(tree)
        if exit_fraction:
            # The outer min(1,max(0,...)) is Photon's generated fraction
            # clamp. Only its authored quantity payload uses RTS Min/Max.
            clamp = tree.args[1]
            payload = _rts_minmax_ast(clamp.args[1])
            tree = FuncCall(tree.name, (tree.args[0], FuncCall(clamp.name, (clamp.args[0], payload))))
        else:
            tree = _rts_minmax_ast(tree)
        return ast_to_string(tree)

    data_names = {name.casefold() for name in script.data}
    if 'library' in cfg:
        cfg['library'] = {name: expression(text, name.casefold() in data_names)
                          for name, text in cfg['library'].items()}
    for definition in cfg.get('data_definitions', {}).values():
        definition['expression'] = expression(definition['expression'], stored=True)
    for strategy in cfg.get('strategies', []):
        events = rewrite_target_events(strategy, expression)  # both event targets convert like Quantity
        if events is not None:
            strategy['target_events'] = events
        for field in (*STRATEGY_EXPRESSION_FIELDS, 'daily_setup'):
            if field in strategy:
                # Runtime cost formulas flatten directly. Their price indicators
                # must already be matrices, as the former ATR/RSI names were.
                strategy[field] = expression(strategy[field], exit_fraction=field in {
                    'exit_qty', 'exit_limit_qty', 'exit_stop_qty',
                }, materialize=field in {
                    'commission', 'slippage', 'open_slip', 'close_slip', 'limit_slip',
                    'stop_slip', 'qty_round', 'price_round',
                })
    if 'scan' in cfg:
        cfg['scan']['columns'] = [(name, expression(text)) for name, text in cfg['scan']['columns']]
        cfg['scan']['filter'] = expression(cfg['scan']['filter'])
    for group in [*cfg.get('groups', []), *cfg['engine_options'].get('stats_groups', {}).values()]:
        if 'max_entries' in group:
            group['max_entries'] = expression(group['max_entries'], indicators=False)
    if 'strat_data' in cfg['engine_options']:
        cfg['engine_options']['strat_data'] = {
            name: expression(text, indicators=False)
            for name, text in cfg['engine_options']['strat_data'].items()}
    for spec in cfg['engine_options'].get('learn') or ():
        # Learn features read like Data items (stored RSI/EMA/ATR/ADX, RTS Min/Max).
        spec['features'] = [expression(text, stored=True) for text in spec['features']]
    if generated:
        cfg.setdefault('library', {}).update(generated)


def import_rts(path: str | Path, *, file_bindings: dict[str, str | Path] | None = None,
               mode: str = "test", _script: RTSScript | None = None,
               parameter_overrides: Mapping[str, int | float] | None = None,
               read_bars: bool = True,
               read_times: bool | None = None,
               default_data: Mapping[str, Any] | None = None,
               _account_size: float | None = None,
               holdout_start: str | None = None) -> tuple[dict[str, Any], list[ConfigNote]]:
    """Convert .rts file into a raw portfolio dict + conversion notes.

    ``read_bars=False`` is the data-free check: the same static step, and a data
    step that never reads bars (see ``_rts_data_step``). ``read_times`` (as ``read_bars`` when None) reads the times of
    an Import file whose BarSize is not written, to learn its bar size. ``default_data`` (from
    ``rts_check.resolve_default_data``) is used only when the script authors no
    data source. ``_account_size`` (an offset child's ``AccountSize * Weight``,
    ``photontest.rts_offsets``) replaces the script's ``AccountSize`` before any
    lowering that reads it, such as a dollar ``Allocation``. ``holdout_start`` is the start of a sealed holdout:
    the test window and the dates it binds (``EndDate: Latest``, ``NumBars``, ``?StartDate``, ``?EndDate``) come
    from the local source bars before it, as an import of the file cut there.
    """
    mode = mode.casefold()
    script = _script if _script is not None else parse_rts_file(path, mode=mode, _file_bindings=file_bindings)
    if parameter_overrides:
        names = {key.casefold(): key for key in script.parameters}
        parameters = dict(script.parameters)
        axes = {label.casefold() for ensemble in script.ensembles for label, _ in ensemble.axes}
        for key, value in parameter_overrides.items():
            if key.casefold() not in names:
                raise ValueError(f"Unknown RTS parameter {key!r}")
            if key.casefold() in axes:
                raise ValueError(f"RTS parameter {key!r} is an Ensemble axis, spread over copies when the script is "
                                 "read; change its Parameters line instead (rts_variants.variant_source(params=...))")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"RTS parameter {key!r} override must be finite and numeric")
            parameters[names[key.casefold()]] = str(value)
        script = replace(script, parameters=parameters)
    authored_script = script
    authored_source_model = script.source_model
    script, dataset_binding = _lower_store_values(script)
    script, referenced_context_dates = _lower_rts_import_constants(script)
    script = _expand_rts_library_calls(script)
    if file_bindings:
        script = _bind_rts_files(script, file_bindings)
    script, stock_bindings = _lower_stock_data_bindings(script)
    notes: list[ConfigNote] = []
    notes.extend(script.source_notes)
    effective_strategies = _resolve_effective_strategies(script, notes) if mode in {"test", "optimize"} else []
    authored_strategies = _resolve_effective_strategies(authored_script, []) if mode in {"test", "optimize"} else []
    if mode in {"test", "optimize"}:
        notes.extend(_test_data_notes(authored_script, authored_strategies))
    effective_script = replace(script, strategies=effective_strategies, template={})
    compounding_flags = _realtest_compounding_flags(effective_script)
    notes.extend(_native_parse_refusal_notes(effective_script, mode=mode))
    notes.extend(_native_statistic_refusal_notes(effective_script))
    notes.extend(_bare_volrank_notes(effective_script))
    for namespace, definitions in (("data", script.data), ("library", script.library)):
        for name, value in definitions.items():
            if str(value).strip().strip("() ").casefold() == "nan":
                notes.append(_cn(
                    "error", "_portfolio", f"{namespace}.{name}",
                    "NaN aliases are unavailable values; the library evaluator "
                    "does not keep that meaning", str(value),
                ))
    # A bare MA alias used as a condition has native unavailable startup rows,
    # unlike a comparison on that alias. The strategy evaluators cannot retain
    # that distinction; do not silently coerce the missing rows to true/false.
    from photontest.expr_ast import BinOp, Compare, FuncCall, Number, Offset, Variable, UnaryOp, walk
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    alias_asts = {}
    for definitions in (script.data, script.library):
        for name, value in definitions.items():
            try:
                alias_asts[name.casefold()] = parse_expression(
                    normalize_imported_rts_expression(value))
            except (ValueError, TypeError, ExpressionSyntaxError):
                continue  # the definition's own converter reports invalid syntax
    warmup_aliases = set()
    def bare_warmup_alias(node):
        if isinstance(node, Compare):
            return False
        if isinstance(node, Variable):
            return node.name.casefold() in warmup_aliases
        if isinstance(node, BinOp):
            if (node.op == "/" and isinstance(node.right, BinOp)
                    and node.right.op == "-" and node.right.left == node.right.right):
                return True
            return bare_warmup_alias(node.left) or bare_warmup_alias(node.right)
        if isinstance(node, UnaryOp):
            return bare_warmup_alias(node.operand)
        if isinstance(node, FuncCall):
            if node.name == "isnan":
                return False
            if node.name in {"ma", "rt_ma"}:
                return True
            if node.name == "if" and len(node.args) == 3:
                condition = node.args[0]
                if isinstance(condition, Number) and math.isfinite(condition.value):
                    return bare_warmup_alias(node.args[1 if condition.value else 2])
                if isinstance(condition, Variable) and condition.name in {"true", "false"}:
                    return bare_warmup_alias(node.args[1 if condition.name == "true" else 2])
            return any(bare_warmup_alias(arg) for arg in node.args)
        if isinstance(node, Offset):
            return bare_warmup_alias(node.expr)
        return False

    for _ in range(len(alias_asts)):
        before = len(warmup_aliases)
        warmup_aliases.update(name for name, node in alias_asts.items()
                             if bare_warmup_alias(node))
        if len(warmup_aliases) == before:
            break

    if warmup_aliases:
        roots = [("_portfolio", f"{namespace}.{name}", value)
                 for namespace, definitions in (("data", script.data), ("library", script.library))
                 for name, value in definitions.items()]
        for strategy in effective_strategies:
            for field_name, value in strategy.fields.items():
                disposition = strategy_element_disposition(field_name)
                if disposition is None or disposition.disposition != "mapped":
                    continue
                roots.append((strategy.name, field_name, value))
        for owner, field_name, value in roots:
            try:
                nodes = walk(parse_expression(normalize_imported_rts_expression(value)))
                blocked = any(
                    isinstance(node, FuncCall) and node.name == "if" and node.args and bare_warmup_alias(node.args[0])
                    or isinstance(node, UnaryOp) and node.op == "~" and bare_warmup_alias(node.operand)
                    or isinstance(node, BinOp) and node.op in {"&", "|"} and bare_warmup_alias(node)
                    for node in nodes
                )
            except (ValueError, TypeError, ExpressionSyntaxError):
                continue  # the field's own converter reports invalid syntax
            if blocked:
                notes.append(_cn("error", owner, field_name,
                    "RealTest bare warmup alias or runtime alias Boolean condition is unsupported: "
                    "it would propagate unavailable rows; "
                    "use an explicit comparison to define the condition", str(value)))
    date_context_note = _authored_date_context_note(effective_script)
    if date_context_note is not None:
        notes.append(date_context_note)

    params = _convert_parameters(script.parameters)
    _validate_storage_expressions(effective_script, params)
    data_definitions, library = _rts_data_and_library(script, notes, source_path=Path(path).resolve())

    for strategy in effective_strategies:
        merged = strategy.fields
        dynamic_sizing_value = _parse_bool_or_none(
            _ci_get(merged, "DynamicSizing")
        )
        if _ci_get(merged, "EntrySetup") is None and dynamic_sizing_value is not True:
            raise ValueError(
                f"Strategy '{strategy.name}' has no EntrySetup after applying its template; "
                "refusing to create executable default logic"
            )

    static_numeric_context = _resolve_static_numeric_context(
        params,
        library,
        data_definitions,
        notes,
    )
    library = {key: _fold_static_if(value, static_numeric_context) if isinstance(value, str) else value
               for key, value in library.items()}
    for definition in (data_definitions or {}).values():
        if isinstance(definition.get("expression"), str):
            definition["expression"] = _fold_static_if(definition["expression"], static_numeric_context)
    effective_strategies = _lowered_rts(script, effective_strategies, static_numeric_context, notes,
                                        mode=mode).strategies
    column_specs = _column_specs(script, static_numeric_context, notes)
    if script.nodes:
        from photontest.rts_nodes import node_specs

        column_specs = [*column_specs, *node_specs(script, static_numeric_context, effective_strategies, notes)]
    late_reads = {kind: _column_reads(roots, library)
                  for kind, roots in (("Column", script.columns), ("Learn", script.learns)) if roots}
    for kind, reads in late_reads.items():
        for name, definition in (data_definitions or {}).items():
            # Clocked Data items are prepared before the columns and Learn forecasts are computed (engine/run.py).
            column = _first_column_read(definition.get("expression"), reads)
            if column is not None:
                notes.append(_cn("error", "_portfolio", f"data.{name}",
                                 f"Data item '{name}' reads {kind} '{column}', but this script's Data section uses "
                                 "clocks (BarSize, Session, DataValueFile or a name such as WeeklyClose), and such "
                                 f"Data items are prepared before {_LATE_VALUES[kind]} exist; read '{column}' in the "
                                 "strategy instead", str(definition.get("expression"))))
    # After the notes above: a Data item they refuse keeps that message, not the Learn check's.
    learn_specs = _learn_specs(script, static_numeric_context, library, data_definitions or {}, column_specs, notes)
    if mode == "scan":
        notes.extend(_cn("error", "_portfolio", f"data.{name}",
                         f"{kind} '{name}' is not available in -scan: scans do not "
                         f"{'compute columns' if kind == 'Column' else 'fit Learn models'}; run the script with -test",
                         text) for kind, items in (("Column", script.columns), ("Learn", script.learns))
                     for name, text in items.items())
        notes.extend(_source_note("error", f"_portfolio.node.{name}", f"Node '{name}' is not available in -scan: scans "
                                  "do not compute columns; run the script with -test", name) for name in script.nodes)
    benchmark_names = {source.name.casefold() for source in effective_strategies if source.is_benchmark}
    if benchmark_names:
        # e2_extern_{equity,positions}_{inner_lag,outer_lag}: [1] drops the
        # startup fill, then reads exactly the current statistic, not a prior
        # close. Existing scoped offsets cannot execute that native convention.
        from photontest.expr_ast import FuncCall, Offset, Variable, walk
        from photontest.expr_parser import parse_expression
        from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS
        from photontest.engine.expression_preparation import _expand_library_aliases, _library_expression_asts

        benchmark_definitions = {**library, **{
            name: definition.get("expression") for name, definition in (data_definitions or {}).items()
        }}
        benchmark_alias_asts = _library_expression_asts(benchmark_definitions)

        def benchmark_scope(node):
            return (isinstance(node, FuncCall) and node.name.casefold() == "extern"
                    and len(node.args) == 2 and isinstance(node.args[0], Variable)
                    and node.args[0].name.lstrip("@").casefold() in benchmark_names
                    and not any(isinstance(item, Variable) and item.name.casefold() in
                                {name.casefold() for name in script.source_model.strat_data}
                                for item in walk(node.args[1])))

        def check_benchmark_history(strategy, key, value):
            if not isinstance(value, str):
                return
            # Use the preparation path's case-insensitive alias expansion for
            # validation only: offsets can be outside an aliased Extern, or
            # hidden inside its inner expression. Runtime formulas stay intact.
            expr = _expand_library_aliases(parse_expression(value), benchmark_alias_asts, keep_cycles=True)
            for node in walk(expr):
                inner_lag = benchmark_scope(node) and any(isinstance(item, Offset) for item in walk(node.args[1]))
                outer_lag = isinstance(node, Offset) and any(benchmark_scope(item) for item in walk(node.expr))
                if inner_lag or outer_lag:
                    notes.append(_cn("error", strategy, key,
                                     "Benchmark Extern offsets are not imported: e2_extern_*_[inner/outer]_lag read current statistics after startup; the existing scoped runtime does not implement that history convention",
                                     value))
                    break

        for name, expr in library.items():
            check_benchmark_history("_portfolio.library", name, expr)
        for name, definition in (data_definitions or {}).items():
            check_benchmark_history("_portfolio.data", name, definition.get("expression"))
        combined_reference = re.compile(
            r"\bCombined\s*\(|\bExtern\s*\(\s*@?Combined\s*,|\bAccountEquity\b", re.I)
        def reads_combined(value, seen=frozenset()):
            if not isinstance(value, str):
                return False
            if combined_reference.search(value):
                return True
            return any(name.casefold() not in seen
                       and re.search(rf"\b{re.escape(name)}\b", value, re.I)
                       and reads_combined(expr, seen | {name.casefold()})
                       for name, expr in benchmark_definitions.items())
    strategies = []
    strategy_names = {s.name.casefold() for s in effective_strategies}
    account_strategies = [strategy for strategy in effective_strategies if not strategy.is_benchmark]
    start_percent_authored = [
        _ci_get(strategy.fields, "StartPercent") is not None for strategy in account_strategies
    ]
    for source in effective_strategies:
        if source.is_benchmark and sum(s.name.casefold() == source.name.casefold() for s in effective_strategies) > 1:
            notes.append(_cn("error", source.name, "Benchmark",
                             "Benchmark name must be distinct from other strategy and Benchmark names", source.name))
    cap_sources = list(effective_strategies)
    settings_bar_size = script.source_model.execution_settings.bar_size
    try:
        intraday_data = _normalize_rts_execution_timeframe(settings_bar_size) != "1d"
        test_clock = (_normalize_rts_execution_timeframe(settings_bar_size)
                      if settings_bar_size is not None and str(settings_bar_size).strip() else None)
    except ValueError:
        intraday_data = False  # the Settings BarSize error is reported with the settings
        test_clock = None
    read_size = None
    if read_bars if read_times is None else read_times:
        script, read_size = _read_import_size(script, Path(path).resolve(), test_clock, notes, holdout_start)
    finer_data, on_test_bars = _finer_import(script, test_clock), False
    try:
        intraday_test = _normalize_rts_execution_timeframe(test_clock or script.source_model.import_settings.bar_size) != "1d"
    except ValueError:
        intraday_test = False  # reported with the Import
    for source in effective_strategies:
        converted = _convert_strategy(
            source, static_numeric_context, notes,
            combined_shares_is_current=len(effective_strategies) == 1, library=script.library,
            data_names=(*script.data, *data_definitions, *script.columns, *script.learns, *script.node_reads),
        )
        if finer_data and converted.get("decision_timeframe") is None and converted.get("bar_size") is None:
            # BarSize is the test clock: on finer data a strategy without its own decides on the test's bars.
            converted["decision_timeframe"] = test_clock
            on_test_bars = True
        if intraday_test and converted.get("bar_size"):
            # A Weekly or Monthly strategy on bars inside the day decides on its own clock, as a Daily one does there.
            converted["decision_timeframe"] = _normalize_data_bar_size(converted["bar_size"])
        if test_clock is not None and converted.get("decision_timeframe"):
            from photontest.engine.strategy_clock import validate_timeframe_hierarchy
            try:  # the run's own rule (source_clock.py): the strategy clock is derived from the test bars
                validate_timeframe_hierarchy(test_clock, test_clock, converted["decision_timeframe"])
            except ValueError:
                notes.append(_cn("error", source.name, "bar_size",
                                 f"Strategy BarSize {_ci_get(source.fields, 'BarSize') or converted['decision_timeframe']} is smaller than the Settings "
                                 f"BarSize {settings_bar_size} (the test bar size): RealTest refuses it (\"strategy bar "
                                 "size cannot be smaller than test bar size\") and the run cannot build a finer "
                                 "strategy clock from the test bars",
                                 str(converted["decision_timeframe"])))
        if late_reads and (converted.get("bar_size") is not None
                           or converted.get("decision_timeframe") not in (None, test_clock or "1d")):
            # A strategy on its own clock is prepared before the columns and Learn forecasts (engine/run.py).
            read = next(((key, kind, column) for key, value in source.fields.items()
                         for kind, reads in late_reads.items()
                         if (column := _first_column_read(value, reads)) is not None), None)
            if read is not None:
                notes.append(_cn("error", source.name, read[0],
                                 f"Strategy '{source.name}' runs on its own {_ci_get(source.fields, 'BarSize')} clock "
                                 f"and reads {read[1]} '{read[2]}'; {_LATE_VALUES[read[1]]} run on the test bar size "
                                 "only, so only a strategy on the test bar size may read it",
                                 str(source.fields[read[0]])))
        converted['realtest_compounded'], converted['realtest_drawdown_compounded'] = compounding_flags[source.name]
        fee_raw = _ci_get(source.fields, "FeesList")
        if fee_raw is not None:
            try:
                converted["owner_fees_in_out"] = _read_owner_fee_list(str(fee_raw), Path(path).resolve(), file_bindings)
            except (OSError, ValueError) as exc:
                notes.append(_cn("error", source.name, "FeesList", str(exc), str(fee_raw)))
        cash_raw = _ci_get(source.fields, "CashList")
        if cash_raw is not None:
            # Dated deposits (+) and withdrawals (-) of this strategy's equity, booked on the dated
            # session like FeesList, but not P&L (native wave_v/cashlist).
            try:
                converted["owner_cash_in_out"] = _read_owner_fee_list(str(cash_raw), Path(path).resolve(),
                                                                      file_bindings, "CashList")
            except (OSError, ValueError) as exc:
                notes.append(_cn("error", source.name, "CashList", str(exc), str(cash_raw)))
        cash_formula = _ci_get(source.fields, "CashInOut")
        if cash_formula is not None and str(cash_formula).strip():
            # A formula of date terms, booked on the next session's start (native wave_v/cashinout); the run
            # binds it to the calendar (realtest_execution._rts_bind_cash_in_out).
            from photontest.realtest_execution import rts_cash_in_out_values
            import pandas as pd
            try:
                rts_cash_in_out_values(str(cash_formula), pd.DatetimeIndex(["2025-01-06", "2025-01-07"]))
            except Exception as exc:  # noqa: BLE001 - any refusal of the formula is an import error
                notes.append(_cn("error", source.name, "CashInOut", str(exc), str(cash_formula)))
            if intraday_data:
                notes.append(_cn("error", source.name, "CashInOut",
                                 "CashInOut on intraday bars is not supported",
                                 str(cash_formula)))
        if source.is_benchmark:
            if cash_formula is not None and str(cash_formula).strip():
                notes.append(_cn("error", source.name, "CashInOut",
                                 "CashInOut does not support Benchmark ownership", str(cash_formula)))
            if cash_raw is not None:
                notes.append(_cn("error", source.name, "CashList",
                                 "CashList does not support Benchmark ownership", str(cash_raw)))
            if fee_raw is not None:
                notes.append(_cn("error", source.name, "FeesList",
                                 "FeesList does not support independent Benchmark fee ownership", str(fee_raw)))
            # e_bench_alone/beside and e_isolation_* prove this accounting path:
            # independent analytics, no account cash or Combined capacity mutations.
            # Benchmark remains its own named definition, not a generated Tracker twin.
            converted["is_tracker"] = True
            if intraday_data:
                notes.append(_cn("error", source.name, "Benchmark",
                                 "Intraday Benchmark execution is not imported: it would size from the entry-bar close, which is not known when the order fills (look-ahead; see docs/PHOTONTEST_AND_REALTEST.md)",
                                 str(script.source_model.execution_settings.bar_size)))
            for key, value in converted.items():
                if reads_combined(value):
                    notes.append(_cn("error", source.name, key,
                                     "Combined reads from a Benchmark are not imported: e2_combined_bench excludes Benchmark positions; the existing isolated caller includes analytic rows and cannot execute selected-state Combined in Quantity",
                                     value))
            if _ci_get(source.fields, "Tracker") is not None:
                notes.append(_cn("error", source.name, "Tracker",
                                 "Tracker on a Benchmark is not supported; the Benchmark already has isolated analytics",
                                 str(_ci_get(source.fields, "Tracker"))))
            benchmark_allocation = _ci_get(source.fields, "Allocation")
            benchmark_start = _ci_get(source.fields, "StartPercent")
            if benchmark_allocation is not None:
                notes.append(_cn("error", source.name, "Allocation",
                                 "Explicit Benchmark Allocation is not imported", str(benchmark_allocation)))
            if benchmark_start is not None and not (
                start_percent_authored and all(start_percent_authored) and converted.get("allocation", 0.0) > 0.0
            ):
                notes.append(_cn("error", source.name, "StartPercent",
                                 "Benchmark StartPercent requires a positive percentage beside account strategies with StartPercent",
                                 str(benchmark_start)))
            converted.setdefault("allocation", 1.0)  # default to the full AccountSize
            if _ci_get(source.fields, "MinFreeCash") is not None:
                notes.append(_cn("error", source.name, "MinFreeCash",
                                 "Benchmark MinFreeCash is not supported by the isolated accounting path",
                                 str(_ci_get(source.fields, "MinFreeCash"))))
            for cap_name, _ in _STRATEGY_CAP_ELEMENTS:
                if cap_name != "MaxInvested" and _ci_get(source.fields, cap_name) is not None:
                    notes.append(_cn("error", source.name, cap_name,
                                     f"Benchmark {cap_name} is not imported: e2_benchmark_cap_bench settles only static MaxInvested through the existing one-member cap group",
                                     str(_ci_get(source.fields, cap_name))))
        if benchmark_names:
            for key, value in converted.items():
                if key in STRATEGY_EXPRESSION_FIELDS:
                    check_benchmark_history(source.name, key, value)
        strategies.append(converted)
        if intraday_data:
            # f7a: on intraday bars RealTest reads S.Equity and Combined(S.Equity) from later
            # bars than the order's (jobs 9d0974bc, 78e35fff, ec5c98f0, 70171a1a), a look-ahead
            # Photon does not copy
            for field, value in converted.items():
                if isinstance(value, str) and any(
                    re.search(rf"\b{name}\b", value) for name in _EQUITY_REF_NAMES
                ):
                    notes.append(_cn(
                        "error", source.name, field,
                        "S.Equity and Combined(S.Equity) in a formula on intraday bars are not "
                        "imported: they would read later bars than the order's "
                        "(look-ahead); Photon's OwnEquity and AccountEquity read the formula bar",
                        value,
                    ))
        tracker_value = str(
            _ci_get(source.fields, "Tracker") or ""
        ).strip().lower()
        if source.is_benchmark:
            continue
        if tracker_value not in {"visible", "hidden"}:
            continue
        tracker_name = ("_" if tracker_value == "hidden" else "") + source.name + "_track"
        if tracker_name.casefold() in strategy_names:
            notes.append(_cn(
                "error", source.name, "Tracker",
                f"Generated tracker name collision: {tracker_name}", tracker_name,
            ))
            continue
        strategy_names.add(tracker_name.casefold())
        tracker = deepcopy(converted)
        tracker.update(name=tracker_name, is_tracker=True)
        strategies.append(tracker)
        cap_sources.append(replace(source, name=tracker_name))
    if not strategies and mode in {"test", "optimize"}:
        raise ValueError("This script has a Scan section and no Strategy: run it with -scan" if script.source_model.workflows.scan_fields else
                         next((note.message for note in notes if note.message.startswith("Unknown section")),
                              "No Strategy blocks found in RTS file"))

    stats_groups = _resolve_stats_group_members(
        script.stats_groups if mode in {"test", "optimize"} else [],
        [strategy["name"] for strategy in strategies],
        notes,
    )
    formula_names = frozenset(str(name).casefold() for name in {**script.parameters, **script.data, **script.library,
                                                                 **script.columns, **script.learns,
                                                                 **script.node_reads})
    stats_groups = _convert_stats_groups(stats_groups, notes, static_numeric_context, formula_names)
    if read_size is not None:
        from photontest.timeframe import how_often, size_words
        who = "the strategy decides" if len(effective_strategies) == 1 else "strategies without a BarSize decide"
        notes.append(_source_note("info", "_portfolio.import.BarSize", f"Read as {size_words(read_size)} bars" + (
            f"; {who} {how_often(test_clock)}." if on_test_bars else "."), read_size))
    strategy_cap_groups = _convert_strategy_cap_groups(
        cap_sources,
        static_numeric_context,
        notes,
        formula_names,
    )
    authored_group_names = {group.name.casefold() for group in stats_groups}
    for group_name in list(strategy_cap_groups):
        if group_name.casefold() in authored_group_names:
            notes.append(_cn(
                "error", "_portfolio", f"statsgroup.{group_name}",
                f"Generated strategy cap group name collision: {group_name}", group_name,
            ))
            del strategy_cap_groups[group_name]

    p = Path(path)
    cfg: dict[str, Any] = {
        "schema_version": PORTFOLIO_SCHEMA_VERSION,
        "name": p.stem or "ImportedRTS",
        "description": f"Imported from {p.name}",
        "strategies": strategies,
    }
    script, import_sources_before_selection, selected_import_indices = _rts_data_step(
        script, p, cfg, notes, data_definitions=data_definitions, stock_bindings=stock_bindings,
        authored_source_model=authored_source_model, mode=mode, read_bars=read_bars,
        default_data=default_data, holdout_start=holdout_start)
    if _account_size is not None:
        cfg["initial_capital"] = float(_account_size)
    if not dataset_binding.empty:
        cfg["datasets"] = dataset_binding.to_dict()
    if dataset_binding.requests or dataset_binding.cash:
        # Exactly these columns are known only at the close (engine.compiler.reads_unopened_bar); live and paper
        # admission refuses any of them, the Funding: cash columns included.
        cfg.setdefault("engine_options", {})["dataset_columns"] = list(dataset_binding.columns)
    if dataset_binding.prices:
        # Provenance for live and paper admission (photontest_live.engine_cycle.research_data_activation_errors).
        cfg.setdefault("engine_options", {})["dataset_prices"] = dataset_binding.prices
    if rts_min_order(script) is not None:
        # Both cores refuse an entry below the bound specs minimum (data_sources.datasets.check_min_order).
        cfg.setdefault("engine_options", {})["min_order"] = rts_min_order(script)
    if (stock_bindings["events"] or stock_bindings["metadata"] or stock_bindings.get("lists")
            or stock_bindings.get("economics")):
        cfg.setdefault("engine_options", {})["realtest_data_bindings"] = stock_bindings
    for name in sorted(referenced_context_dates):
        parameter = "__rts_" + name
        bound = cfg.get("engine_options", {}).get(
            "analysis_start" if name == "startdate" else "analysis_end",
            cfg.get("start_date" if name == "startdate" else "end_date"))
        if bound is not None:
            params[parameter] = int(str(bound)[:10].replace("-", ""))
    literal_allocations = []
    allocation_sources = {source.name: source for source in cap_sources}
    for strategy in strategies:
        source = allocation_sources[strategy["name"]]
        raw_allocation = _ci_get(source.fields, "Allocation")
        dollars = _safe_eval_numeric(str(raw_allocation), static_numeric_context) if raw_allocation is not None else None
        if dollars is not None and math.isfinite(dollars) and dollars > 0:
            literal_allocations.append((source, strategy, dollars))
    if literal_allocations:
        # Start sizing uses AccountSize without StartPercent declarations;
        # otherwise it uses the resolved owner sleeve, as in the driver.
        from types import SimpleNamespace
        from photontest.engine.driver_runtime import compute_strategy_initial_capitals
        owner_starts = dict(zip(
            (strategy["name"] for strategy in strategies),
            compute_strategy_initial_capitals(
                [SimpleNamespace(**strategy) for strategy in strategies],
                float(cfg.get("initial_capital", 100_000.0)),
            ),
        ))
        if all(not strategy.get("allocation") for strategy in strategies if not strategy.get("is_tracker")):
            owner_starts = dict.fromkeys(owner_starts, float(cfg.get("initial_capital", 100_000.0)))
        for source, strategy, dollars in literal_allocations:
            owner_start = owner_starts[strategy["name"]]
            if owner_start <= 0:
                notes.append(_cn("error", source.name, "Allocation",
                                 "Literal dollar Allocation requires positive owner start capital", str(dollars)))
            else:
                strategy["allocation_scale"] = dollars / owner_start
    imported_group_rows = [
        {
            "id": g.name,
            "strategies": list(g.members),
            **(
                {"max_same_symbol": g.max_same_symbol}
                if g.max_same_symbol is not None
                else {}
            ),
            **(
                {"max_same_category": g.max_same_category}
                if g.max_same_category is not None
                else {}
            ),
            **({"max_entries": normalize_imported_rts_expression(g.max_entries, resolve_functions=True)}
               if g.max_entries is not None else {}),
            **dict(g.caps),
        }
        for g in stats_groups
    ]
    imported_group_rows.extend(
        {"id": group_name, **dict(group_config)}
        for group_name, group_config in strategy_cap_groups.items()
    )
    if imported_group_rows:
        cfg["groups"] = imported_group_rows
        imported_stats_groups: dict[str, dict[str, Any]] = {
            g.name: {
                "strategies": list(g.members),
                **({"max_same_symbol": g.max_same_symbol} if g.max_same_symbol is not None else {}),
                **({"max_same_category": g.max_same_category} if g.max_same_category is not None else {}),
                **({"max_entries": normalize_imported_rts_expression(g.max_entries, resolve_functions=True)}
                   if g.max_entries is not None else {}),
                **dict(g.caps),
            }
            for g in stats_groups
        }
        imported_stats_groups.update(strategy_cap_groups)
        cfg["engine_options"] = {
            **cfg.get("engine_options", {}),
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "stats_groups": imported_stats_groups,
        }
        if any(g.caps for g in stats_groups) or any(
            any(key != "strategies" for key in group)
            for group in strategy_cap_groups.values()
        ):
            cfg["engine_options"]["rt_group_caps"] = True
    if any(
        "commission" in strategy or "commission_fixed" in strategy
        for strategy in strategies
    ):
        # Imported Commission is a real cost control; make the global fee model
        # explicit so the per-strategy value cannot be accepted and then ignored.
        cfg.setdefault("engine_options", {})["fee_model"] = "commission"
    notes.extend(_mark_to_market_false_notes(effective_strategies, intraday_data))
    if any(start_percent_authored):
        if not all(start_percent_authored):
            notes.append(
                _cn(
                    "error",
                    "_portfolio",
                    "StartPercent",
                    "When StartPercent is used, every imported strategy must declare it explicitly",
                    str(start_percent_authored),
                )
            )
        allocation_sum = sum(
            float(strategy.get("allocation", 0.0)) for strategy in strategies
            if not bool(strategy.get("is_tracker", False))
        )
        if allocation_sum > 1.0 + 1e-9:
            notes.append(
                _cn(
                    "error",
                    "_portfolio",
                    "StartPercent",
                    f"Imported StartPercent values sum to {allocation_sum * 100:g}%, above 100%",
                    str(allocation_sum),
                )
            )
        cfg.setdefault("engine_options", {}).update(
            {
                "shared_cash": False,
                "use_combined_equity": False,
            }
        )
    elif any(_parse_bool_or_none(_ci_get(strategy.fields, "Compounded")) is True
             for strategy in account_strategies):
        # Without StartPercent, native compounded allocation uses the shared
        # marked account. It also permits authored strategy weights to stack
        # beyond the current cash balance unless a cash floor is authored.
        # Existing explicit sleeves and cash-floor configurations retain their
        # established Photon behavior.
        cfg.setdefault("engine_options", {}).update(
            {"shared_cash": True, "use_combined_equity": True}
        )
    interest_options = cfg.get("engine_options", {})
    realtest_interest = interest_options.get("account_interest_model") == "balances_v1" and (
        interest_options.get("_risk_free_rate_symbol") or any(interest_options.get(key, 0.0) > 0.0 for key in (
            "cash_interest_rate_annual", "margin_interest_rate_annual",
            "short_borrow_interest_rate_annual", "short_proceeds_interest_rate_annual",
        )))
    if realtest_interest or interest_options.get("idle_cash") is not None:
        native_futures_cash = any(
            str(facts.get("type", "")).casefold().startswith("fut")
            for facts in interest_options.get("instrument_metadata_by_symbol", {}).values()
        ) or any(strategy.get("futures_margin") is not None for strategy in strategies)
        # A sole futures strategy's StartPercent sleeve earns interest on its own free cash only; the
        # unallocated rest earns none (native futures_econ/sole_startpct). Several sleeves stay unsettled.
        sole_futures_sleeve = native_futures_cash and len(account_strategies) == 1
        if (any(start_percent_authored) or not interest_options.get("shared_cash", True)) and not sole_futures_sleeve:
            notes.append(_source_note(
                "error", "_portfolio.settings.interest",
                "Nonzero RealTest interest requires shared cash without StartPercent; non-shared interest ownership is not settled"
                if realtest_interest else "IdleCash does not go with StartPercent, which splits the account's cash between the strategies",
                "",
            ))
        # The next two refusals are RealTest's rates only: what its noncompounded account or its average short price counts
        # is not known. IdleCash is ours: it pays on the account's cash less the entry value of the shorts still open.
        if realtest_interest and not native_futures_cash and any(
            _parse_bool_or_none(_ci_get(strategy.fields, "Compounded")) is not True
            for strategy in account_strategies
        ):
            notes.append(_source_note(
                "error", "_portfolio.settings.interest",
                "Nonzero RealTest interest requires Compounded True on every account strategy; noncompounded interest bases are not mapped",
                "",
            ))
        converted_by_name = {strategy["name"]: strategy for strategy in strategies}
        for source in account_strategies:
            strategy = converted_by_name[source.name]
            target_quantity = _safe_eval_numeric(
                str(strategy.get("quantity_expr", strategy.get("quantity", 0.0))),
                static_numeric_context,
            )
            # Weights of a Node are taken alike whatever its slot: a daily one has no Quantity to judge here
            signed_target = strategy.get("position_mode") == "target" and _ci_get(source.fields, "Weights") is None and (
                target_quantity is None or not math.isfinite(target_quantity)
                or target_quantity < 0.0
            )
            partial_short = strategy.get("side") == "short" and any(
                (raw := _ci_get(source.fields, key)) is not None
                and str(raw).strip().casefold() != "shares"
                for key in ("ExitQty", "ExitLimitQty", "ExitStopQty")
            )
            if realtest_interest and (signed_target or partial_short):
                notes.append(_source_note(
                    "error", "_portfolio.settings.interest",
                    "Nonzero RealTest interest with partial or aggregate short positions has unproven average-entry-price semantics",
                    source.name,
                ))
    # Selection turns are RealTest's normal algorithm, not an opt-in setting.
    # Every imported script therefore uses the integrated allocator loop so
    # MaxPerTurn retains its actual per-turn meaning.
    cfg.setdefault("engine_options", {})
    cfg["engine_options"].setdefault("liquidate_on_end", True)
    cfg["engine_options"].update({
        "allocator_mode": "realtest",
        "selector_mode": "realtest",
        "rt_selection_mode": "turns",
        # Native strategies may hold opposite logical positions in one symbol.
        # Authored group/scoped restrictions still apply independently.
        "allow_opposite_same_sym": True,
        # Native values held positions at the last observed close when a
        # symbol has no bar; this does not create an executable quote.
        "rt_source_lifecycle": True,
        "realtest_cost_semantics": True,
    })
    engine_options = _convert_realtest_engine_options(
        effective_strategies,
        static_numeric_context,
        notes,
    )
    if engine_options:
        cfg.setdefault("engine_options", {}).update(engine_options)
    if column_specs:
        # Only a script with a Column gets the key, so other scripts keep their resolved options and identity.
        cfg["engine_options"]["feature_providers"] = column_specs
    if learn_specs:
        # Likewise only a script with a Learn item (photontest.learn) gets this key.
        cfg["engine_options"]["learn"] = learn_specs
        primaries = _learn_primaries(
            script, learn_specs, static_numeric_context,
            (*script.data, *(data_definitions or {}), *script.columns, *script.learns, *script.node_reads), notes,
            cfg["strategies"],
            {"library": library, "data_definitions": data_definitions or {}, "learn": learn_specs,
             "timeframe": test_clock or "1d", "entry_order_days": cfg["engine_options"].get("entry_order_days")})
        if primaries:
            cfg["engine_options"]["learn_primaries"] = primaries
    raw_account = _ci_get(script.source_model.execution_settings.raw_fields, "AccountType")
    if raw_account is None or str(raw_account).strip().casefold() == "margin":
        # Margin accounts have no implicit floor; authored floors use owner/group reservations.
        cfg["engine_options"]["allow_negative_free_cash"] = True
    if library:
        cfg["library"] = library
    if data_definitions:
        cfg["data_definitions"] = data_definitions
    if script.source_model.sessions:
        cfg["sessions"] = dict(script.source_model.sessions)
    if script.source_model.include_lists:
        cfg["include_lists"] = {
            name: list(symbols)
            for name, symbols in script.source_model.include_lists.items()
        }
    if params:
        cfg["parameters"] = params
    if script.source_model.strat_data:
        from photontest.engine.stratdata import StratData, legacy_equity
        formulas = {name: normalize_imported_rts_expression(legacy_equity(value), resolve_functions=True)
                    for name, value in script.source_model.strat_data.items()}
        StratData(formulas, params)  # Refuse unsupported definitions even when unused.
        cfg["engine_options"]["strat_data"] = formulas
    if mode == "scan":
        fields = script.source_model.workflows.scan_fields
        if not fields:
            raise ValueError("RTS scan mode requires a Scan section; TestScan execution is unsupported")
        columns = []
        for name, expression in fields.items():
            if name.casefold() == "sort":
                continue
            if name.casefold().startswith("filter") and name.casefold() != "filter":
                raise ValueError(f"RTS Scan multi-row filter {name!r} is unsupported")
            normalized = _fold_static_if(
                normalize_imported_rts_expression(expression, resolve_functions=True),
                static_numeric_context,
            )
            if name.casefold() != "filter":
                columns.append((name, normalized))
        raw_filter = _ci_get(fields, "Filter")
        cfg["scan"] = {
            "columns": columns,
            "filter": _fold_static_if(normalize_imported_rts_expression(raw_filter, resolve_functions=True), static_numeric_context) if raw_filter else None,
            "sort": _ci_get(fields, "Sort"),
        }
    raw_funding = _ci_get(script.source_model.execution_settings.raw_fields, "Funding")
    if raw_funding is not None:
        problem = rts_funding_problem(str(raw_funding), {**script.data, **script.library},
                                      dataset_binding.signal_columns)
        if problem:
            notes.append(_source_note("error", "_portfolio.settings.Funding", problem, str(raw_funding)))
        else:
            # Trades carry their funding (funding_accrual, pnl_incl_funding).
            accrue = _coerce_int_or_float(str(raw_funding)) != 0
            cfg["engine_options"].update(accrue_funding=accrue, attribute_funding_per_trade=accrue)
            notes.append(_source_note(
                "info", "_portfolio.settings.Funding",
                "Settings Funding is a PhotonTest extension, not RealTest: each bar a long pays "
                "Shares x Funding (a short receives it); FundingFee is the data's funding rate x C",
                str(raw_funding)))
    elif _rts_commission_includes_funding(authored_script, authored_strategies):
        # Not an engine option: an existing script keeps its resolved options and version identity.
        cfg["commission_charges_funding"] = True
    notes.extend(_engine_static_notes(cfg))
    notes.extend(_string_data_notes(cfg))
    notes.extend(_setup_skip_candidate_notes(cfg))
    notes.extend(_period_end_notes(cfg))
    _trailing_stop_from_the_price_paid(cfg)
    notes.extend(_runtime_form_notes(cfg, static_numeric_context))
    _rts_formula_context(cfg, script, static_numeric_context)
    # Preserve the authored strategy elements as migration provenance. This is
    # deliberately non-executable; the disposition registry controls what may
    # reach the executable strategy dictionary above.
    authored_source_model = replace(authored_source_model,
        import_settings=script.source_model.import_settings,
        import_sources=script.source_model.import_sources,
        import_list_items=script.source_model.import_list_items,
        include_lists=script.source_model.include_lists,
        ordered_include_lists=script.source_model.ordered_include_lists)
    realtest_source = (
        authored_source_model.to_dict() if authored_source_model.has_content() else {}
    )
    settings_paths = dict(authored_script.authored_import_paths.get("import_settings", {}))
    source_paths = script.authored_import_paths.get("import_sources", {})
    if selected_import_indices != list(range(len(import_sources_before_selection))):
        selected_paths = authored_script.authored_import_paths.get("import_sources", {}).get(
            selected_import_indices[-1], {}) if selected_import_indices else {}
        for name, keys in {"data_file": ("DataFile",), "csv_file": ("CSVFile",),
                           "save_as": ("SaveAs",), "sym_info_file": ("SymInfo", "SymInfoFile")}.items():
            settings_paths.pop(name, None)
            value = _ci_get(selected_paths, *keys)
            if value is not None:
                settings_paths[name] = value[-1] if isinstance(value, list) else value
    for name, value in settings_paths.items():
        realtest_source["import_settings"][name] = value
    # Bound files keep the path as authored in provenance; data_source is the local file.
    authored_by_bound = {str(Path(local).expanduser().resolve()): authored
                         for authored, local in (file_bindings or {}).items()}
    for name in ("data_file", "csv_file", "sym_info_file"):
        value = realtest_source.get("import_settings", {}).get(name)
        if isinstance(value, str) and value in authored_by_bound:
            realtest_source["import_settings"][name] = authored_by_bound[value]
    # Explicit bindings stay effective in recipes; unbound CSV paths keep their authored form.
    runtime_paths = {
        "includelist", "excludelist", "datapath", "syminfo", "syminfofile", "eventlistfile"
    }
    for index, authored_index in enumerate(selected_import_indices):
        source = realtest_source["import_sources"][index]
        csv_files = _ci_get(source, "CSVFile")
        csv_files = csv_files if isinstance(csv_files, list) else [csv_files]
        effective_paths = runtime_paths | {"csvfile"} if any(
            path in authored_by_bound for path in csv_files) else runtime_paths
        source.update({
            key: value for key, value in source_paths.get(authored_index, {}).items()
            if key.casefold() not in effective_paths})
    realtest_source["strategies"] = [
        {"name": strategy.name, "fields": dict(strategy.fields or {})}
        for strategy in authored_script.strategies
    ]
    cfg["realtest_source"] = realtest_source
    parent = any(_ci_get(source, "Parent") is not None for source in script.source_model.import_sources)
    if dataset_binding.requests:
        # on the finished config: strategies, Library and Data
        notes.extend(_store_value_clock_notes(cfg, parent=parent))
    if dataset_binding.prices:
        notes.extend(_prices_notes(cfg, dataset_binding.prices, parent=parent))
    if (cfg.get("engine_options") or {}).get("min_order"):
        from photontest.data_sources.datasets import MIN_ORDER_FORM
        target = [str(item.get("name")) for item in cfg["strategies"] if item.get("position_mode") == "target"]
        notes.append(_cn("error", "_portfolio", "settings.MinOrder",
                         f"{MIN_ORDER_FORM} does not apply to DynamicSizing (target) strategies in this release: "
                         + ", ".join(target), "specs") if target else _cn(
            "info", "_portfolio", "settings.MinOrder",
            f"{MIN_ORDER_FORM} is a PhotonTest extension, not RealTest: an entry or add whose rounded quantity is "
            "below the specs minimum quantity, or whose notional is below its minimum notional, at its decision bar "
            "is refused (below_exchange_minimum); exits are never blocked and QtyRound is unchanged", "specs"))
    bar_times = script.source_model.import_settings.bar_times
    if not dataset_binding.empty and bar_times is not None and str(bar_times).strip().casefold() in {"end", "close"}:
        # The run's options always carry bar_label "end" (RealTest's default BarTimes, the only one a Date-only CSV
        # takes), so only the import sees that the script declared it: Daily stamps at the bar's end are ambiguous.
        options = cfg.get("engine_options") or {}
        try:
            daily = _normalize_rts_execution_timeframe(options.get("flexdata_timeframe") or options.get("timeframe")
                                                       or "1d") == "1d"
        except ValueError:
            daily = False  # the BarSize notes report it
        if daily:
            from photontest.data_sources.datasets import DAILY_LABEL_AMBIGUOUS
            notes.append(_cn("error", "_portfolio", "import.BarTimes", DAILY_LABEL_AMBIGUOUS, str(bar_times)))
    if dataset_binding.cash and (parent or (cfg.get("engine_options") or {}).get("tf_data")):
        from photontest.data_sources.datasets import FUNDING_TIMEFRAME_SOURCES
        notes.append(_cn("error", "_portfolio", "settings.Funding", FUNDING_TIMEFRAME_SOURCES,
                         _ci_get(script.source_model.execution_settings.raw_fields, "Funding")))
    if script.nodes:
        from photontest.rts_nodes import slot_notes

        notes.extend(slot_notes(cfg))
    return cfg, notes
