"""RTS diagnostics with source locations.

One refusal type (:class:`RtsRefusal`) carries a flat list of
:class:`RtsDiagnostic` rows (file, line, col, end_line, end_col, severity,
code, message). The run path raises it; ``photontest -check`` prints the same
rows. Locations come from the parsed script: ``effective_source`` lines and
their ``source_origins`` (file, line), so items from an ``Include`` point at
the included file. Importer notes carry a dotted path
(``Strategy.EntrySetup``, ``_portfolio.settings.EndDate``), which is resolved
to the authored item; a note that names no item falls back to its section
header, then to line 1.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Sequence
import warnings

from photontest.realtest_normalize import QUOTED_LITERAL

_SETTINGS_SECTIONS = ("settings", "testsettings", "scansettings", "optimizesettings", "ordersettings")


@dataclass(frozen=True)
class RtsDiagnostic:
    file: str
    line: int
    col: int
    end_line: int
    end_col: int
    severity: str  # error | warning | info
    code: str  # script.* (the script itself) or data.* (its data)
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format(self) -> str:
        return f"{self.file}:{self.line}:{self.col}: {self.severity}: {self.message}"


class RtsRefusal(ValueError):
    """A refused RTS script; ``diagnostics`` locates every reason."""

    def __init__(self, diagnostics: Sequence[RtsDiagnostic], message: str | None = None):
        self.diagnostics = tuple(diagnostics)
        first = self.diagnostics[0]
        self.file, self.line, self.col = first.file, first.line, first.col
        super().__init__(message or "; ".join(d.message for d in self.diagnostics))


@dataclass(frozen=True)
class _Entry:
    section: str  # casefolded section keyword
    name: str  # header value (strategy/template/statsgroup name), casefolded
    key: str | None  # item key, casefolded; None for the header line
    start: int  # effective line index
    end: int  # last effective line index of the item (continuations)


@dataclass(frozen=True)
class SourceLocation:
    file: str
    line: int
    col: int
    end_line: int
    end_col: int


class SourceIndex:
    """Maps sections and items of a parsed script to authored file positions."""

    def __init__(self, script: Any, *, root_text: str | None = None):
        from photontest.rts_import import _RX_KEYVAL, _RX_TOP_SECTION, _is_section_header

        self.lines = script.effective_source.splitlines()
        self.origins = list(script.source_origins)
        # Ensemble copies (B26): copy name -> (authored block or Data item, the copy's axis values).
        self.copies: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {}
        for ensemble in getattr(script, "ensembles", ()):
            self.copies.update((name.casefold(), (ensemble.block, values)) for name, values in ensemble.copies)
            self.copies.update((name.casefold(), (item, values)) for name, item, values in ensemble.data)
        self.root_text = root_text
        self._file_lines: dict[str, list[str]] = {}
        self.entries: list[_Entry] = []
        section = None
        name = ""
        item: list[Any] | None = None
        for index, line in enumerate(self.lines):
            if not line.strip():
                continue
            if _is_section_header(line, section=section):
                match = _RX_TOP_SECTION.match(line)
                section = match.group(1).casefold()
                name = match.group(2).strip()
                if section in {"strategy", "benchmark", "template"}:
                    name = name.replace(" ", "")
                item = None
                self.entries.append(_Entry(section, name.casefold(), None, index, index))
                continue
            match = _RX_KEYVAL.match(line)
            if match and section is not None:
                self.entries.append(_Entry(section, name.casefold(), match.group(1).casefold(), index, index))
                continue
            if self.entries and self.entries[-1].key is not None:
                last = self.entries[-1]
                self.entries[-1] = _Entry(last.section, last.name, last.key, last.start, index)

    # -- positions -------------------------------------------------------

    def _authored_lines(self, file: str) -> list[str]:
        if file not in self._file_lines:
            lines: list[str] = []
            root = self.origins[0][0] if self.origins else ""
            if file == root and self.root_text is not None:
                lines = self.root_text.splitlines()
            elif file:
                try:
                    from photontest.rts_import import _read_rts_text

                    lines = _read_rts_text(Path(file), "utf-8-sig")[0].splitlines()
                except OSError:
                    lines = []
            self._file_lines[file] = lines
        return self._file_lines[file]

    def origin(self, index: int) -> tuple[str, int]:
        if 0 <= index < len(self.origins):
            file, line = self.origins[index]
            return str(file or ""), int(line)
        return (str(self.origins[0][0]) if self.origins else ""), index + 1

    def authored_line(self, index: int) -> str:
        file, line = self.origin(index)
        lines = self._authored_lines(file)
        if 0 < line <= len(lines):
            return lines[line - 1]
        return self.lines[index] if 0 <= index < len(self.lines) else ""

    def span(self, start: int, end: int) -> SourceLocation:
        file, line = self.origin(start)
        text = self.authored_line(start)
        col = len(text) - len(text.lstrip()) + 1
        end_file, end_line = self.origin(end)
        if end_file != file:
            end, end_line = start, line
        end_text = self.authored_line(end)
        return SourceLocation(file, line, col, end_line, len(end_text.rstrip()) + 1)

    def default(self) -> SourceLocation:
        settings = self.find(_SETTINGS_SECTIONS)
        if settings is not None:
            return self.span(settings.start, settings.end)
        file = self.origin(0)[0]
        return SourceLocation(file, 1, 1, 1, 1)

    def value_text(self, entry: _Entry) -> str:
        """The item's value exactly as the parser reads it (continuations joined)."""
        return "".join(char for char, _ in self._value_chars(entry))

    def value_location(self, entry: _Entry, start: int, end: int) -> SourceLocation:
        """Authored position of ``value_text(entry)[start:end]`` (e.g. a parser token span)."""
        chars = self._value_chars(entry)[start:max(start + 1, end)]
        # Characters the composer inserted (a Namespace prefix) have no authored
        # position; the span is the authored characters it contains.
        positions = [found for _, position in chars
                     if (found := self._authored_position(*position)) is not None]
        if not positions:
            positions = [self._authored_position(*chars[0][1], exact=False)]
        (file, line, col), (_, end_line, end_col) = positions[0], positions[-1]
        return SourceLocation(file, line, col, end_line, end_col + 1)

    def _value_chars(self, entry: _Entry) -> list[tuple[str, tuple[int, int]]]:
        from photontest.rts_import import _RX_KEYVAL

        if entry.key is None:
            return []
        raw: list[tuple[str, tuple[int, int]]] = []
        for index in range(entry.start, entry.end + 1):
            line = self.lines[index]
            if not line.strip():
                continue
            begin = _RX_KEYVAL.match(line).start(2) if index == entry.start else 0
            text = line[begin:]
            lead = len(text) - len(text.lstrip())
            body = text.strip()
            if not body:
                continue
            if raw:
                raw.append((" ", raw[-1][1]))
            raw.extend((char, (index, begin + lead + offset)) for offset, char in enumerate(body))
        # Same whitespace rule as the parser's _norm_ws: outside string literals tabs are spaces and runs collapse.
        literal = {offset for match in QUOTED_LITERAL.finditer("".join(char for char, _ in raw))
                   for offset in range(*match.span())}
        out: list[tuple[str, tuple[int, int]]] = []
        after_space = True
        for offset, (char, position) in enumerate(raw):
            if offset in literal:
                out.append((char, position))
                after_space = False
                continue
            char = " " if char == "\t" else char
            if char == " " and after_space:
                continue
            after_space = char == " "
            out.append((char, position))
        if after_space and out:
            out.pop()
        return out

    def _authored_position(self, index: int, effective_col: int, *,
                           exact: bool = True) -> tuple[str, int, int] | None:
        """1-based authored (file, line, col) of an effective-source character.

        Effective lines keep authored positions except where the composer rewrote
        text (Namespace qualification, path expansion); an alignment of the two
        lines maps those back to the authored characters.
        """
        file, line = self.origin(index)
        effective = self.lines[index]
        authored = self.authored_line(index)
        if effective == authored or effective_col >= len(effective):
            return file, line, effective_col + 1
        from difflib import SequenceMatcher

        for block in SequenceMatcher(None, effective, authored, autojunk=False).get_matching_blocks():
            if block.a <= effective_col < block.a + block.size:
                return file, line, block.b + (effective_col - block.a) + 1
        return None if exact else (file, line, effective_col + 1)

    # -- lookups ---------------------------------------------------------

    def find(self, sections: Iterable[str], name: str | None = None, key: str | None = None) -> _Entry | None:
        sections = tuple(sections)
        name = name.casefold() if name is not None else None
        key = key.casefold() if key is not None else None
        for entry in self.entries:
            if entry.section not in sections or (name is not None and entry.name != name):
                continue
            if key is None and entry.key is None:
                return entry
            if key is not None and entry.key is not None and _compact(entry.key) == _compact(key):
                return entry
        return None

    def locate_path(self, path: str) -> SourceLocation | None:
        entry = self._entry_for_path(str(path or ""))
        return self.span(entry.start, entry.end) if entry is not None else None

    def _entry_for_path(self, path: str) -> _Entry | None:
        parts = path.split(".")
        if parts[0] == "_portfolio":
            section = parts[1].casefold() if len(parts) > 1 else ""
            rest = parts[2:]
            key = ".".join(rest)
            if section in {"data", "library", "parameters"} and key:
                # Data items are imported as Library items (_portfolio.library.<name>).
                sections = ("library", "data") if section == "library" else (section,)
                key = self.copies.get(key.casefold(), (key,))[0]
                return self.find(sections, key=key) or self.find((section,))
            if section == "settings":
                if len(rest) >= 2 and rest[0].casefold() in _SETTINGS_SECTIONS:
                    return (self.find((rest[0].casefold(),), key=".".join(rest[1:]))
                            or self.find((rest[0].casefold(),)))
                if key:
                    found = self.find(_SETTINGS_SECTIONS, key=key)
                    if found is not None:
                        return found
                return self.find(_SETTINGS_SECTIONS)
            if section == "import":
                return (self.find(("import",), key=rest[0]) if rest else None) or self.find(("import",))
            if section == "template" and key:
                return self.find(("template",), key=key) or self.find(("template",))
            if section == "offsets" and key:
                return self.find(("offsets",), key=key.casefold()) or self.find(("offsets",))
            if section == "default" and key:
                return self.find(("default",), name=key) or self.find(("default",))
            if section == "templates" and rest:
                return ((self.find(("template",), name=rest[0], key=".".join(rest[1:])) if len(rest) > 1 else None)
                        or self.find(("template",), name=rest[0]))
            if section == "statsgroup" and rest:
                return (self.find(("statsgroup", "combined"), name=rest[0], key=".".join(rest[1:]))
                        if len(rest) > 1 else None) or self.find(("statsgroup", "combined"), name=rest[0])
            if section in {"strategies", "strategy", "benchmark"} and rest:
                return self._strategy_entry(".".join(rest))
            if section:
                found = self.find((section,))
                if found is not None:
                    return found
            return None
        return self._strategy_entry(path)

    def _strategy_entry(self, path: str) -> _Entry | None:
        names = sorted({entry.name for entry in self.entries
                        if entry.section in {"strategy", "benchmark"} and entry.key is None},
                       key=len, reverse=True)
        folded = path.casefold()
        for name in names:
            if folded != name and not folded.startswith(name + "."):
                continue
            field = path[len(name) + 1:]
            sections = ("strategy", "benchmark")
            if field and field.casefold() != "name":
                found = self._field_or_shorthand(sections, name, field)
                if found is None:
                    found = self._template_field(name, field)
                if found is not None:
                    return found
            return self.find(sections, name=name)
        copy = self._copy_of(path)
        if copy is not None:
            return self._strategy_entry(copy[1] + path[len(copy[0]):])
        return None

    def _copy_of(self, path: str) -> tuple[str, str] | None:
        """``(copy name, block)`` when ``path`` names an Ensemble copy or one of its items."""
        folded = path.casefold()
        for name in sorted(self.copies, key=len, reverse=True):
            if folded == name or folded.startswith(name + "."):
                return path[:len(name)], self.copies[name][0]
        return None

    def copy_suffix(self, path: str) -> str:
        """`` (copy index_dip__2_10: N=2, Cut=10)`` for a path inside an Ensemble copy, else ``""``."""
        if not self.copies:
            return ""
        parts = path.split(".", 2)
        name = parts[2] if len(parts) == 3 and parts[0] == "_portfolio" and parts[1] in {"data", "library"} else None
        if name is not None and name.casefold() in self.copies:
            copy = name
        else:
            found = self._copy_of(path)
            if found is None:
                return ""
            copy = found[0]
        values = self.copies[copy.casefold()][1]
        return f" (copy {copy}: " + ", ".join(f"{label}={value}" for label, value in values) + ")"

    def _field_or_shorthand(self, sections: tuple[str, ...], name: str | None, field: str) -> _Entry | None:
        """The authored item, else the shorthand item that was lowered into that field (``Hold`` writes ExitRule)."""
        found = self.find(sections, name=name, key=field)
        for shorthand in _LOWERED_FROM.get(_compact(field), ()):
            if found is not None:
                break
            found = self.find(sections, name=name, key=shorthand)
        return found

    def _templates_of(self, strategy: str) -> list[str]:
        using = self.find(("strategy", "benchmark"), name=strategy, key="using")
        if using is not None:
            text = " ".join(self.lines[using.start:using.end + 1]).split(":", 1)[-1]
            return [item.strip().casefold() for item in text.split(",") if item.strip()]
        default = self.find(("default",))
        return [default.name] if default is not None else []

    def _template_field(self, strategy: str, field: str) -> _Entry | None:
        for template in self._templates_of(strategy):
            found = self._field_or_shorthand(("template",), template, field)
            if found is not None:
                return found
        return self._field_or_shorthand(("template",), None, field)

    def shorthand_sources(self, path: str) -> list[_Entry]:
        """Shorthand items that may have written the strategy field at ``path``: the strategy's, then its templates'."""
        folded = path.casefold()
        for name in sorted({entry.name for entry in self.entries
                            if entry.section in {"strategy", "benchmark"} and entry.key is None}, key=len, reverse=True):
            if folded.startswith(name + "."):
                keys = _LOWERED_FROM.get(_compact(path[len(name) + 1:]), ())
                templates = self._templates_of(name)
                own = [entry for entry in self.entries if entry.key in keys
                       and entry.section in {"strategy", "benchmark"} and entry.name == name]
                return own + [entry for template in templates for entry in self.entries
                              if entry.key in keys and entry.section == "template" and entry.name == template]
        return []

    def locate_text(self, text: str) -> SourceLocation | None:
        text = str(text or "").strip()
        if len(text) < 3:
            return None
        for index, line in enumerate(self.lines):
            if text in line:
                return self.span(index, index)
        return None


# Strategy fields that B27 shorthand writes when it is lowered, and the authored items that wrote them.
_LOWERED_FROM = {"entrysetup": ("hold", "symbols", "filter"), "exitrule": ("hold",), "exittime": ("hold",),
                 "quantity": ("symbols",)}


def _compact(name: str) -> str:
    text = name.casefold().replace("_", "")
    return text[:-4] if text.endswith("expr") else text


@lru_cache(maxsize=1)
def _known_names() -> frozenset[str]:
    """Every name the engine or RealTest knows, casefolded, generously.

    Names the engine reads are spelled as string literals in its source (the same
    scan that keeps input columns); RealTest's own vocabulary and the indicator and
    function catalogues are added. A name outside all of them cannot run.
    """
    from photontest.app_services.services.expression_validator import AGGREGATE_FUNCTIONS, VALID_FUNCTIONS
    from photontest.engine.indicator_registry import INDICATOR_REGISTRY
    from photontest.engine.input_columns import engine_spelled_names
    from photontest.expr_parser import _FUNC_SYNONYMS
    from photontest.rts_import import _RTS_RESERVED_ITEM_NAMES

    names = set(engine_spelled_names()) | set(_RTS_RESERVED_ITEM_NAMES)
    for catalogue in (VALID_FUNCTIONS, AGGREGATE_FUNCTIONS, INDICATOR_REGISTRY, _FUNC_SYNONYMS):
        names.update(str(name).casefold() for name in catalogue)
    names.update(str(name).casefold() for name in _FUNC_SYNONYMS.values())
    return frozenset(names)


def _known_name(name: str) -> bool:
    from photontest.dsl_field_contract import is_runtime_identifier
    from photontest.engine.indicator_registry import indicator_name_to_request

    folded = str(name).casefold().lstrip("?@$")
    return (folded in _known_names() or folded.startswith(("_", "rt_", "stat_", "s.", "t.", "ta."))
            or is_runtime_identifier(folded) or indicator_name_to_request(folded) is not None)


def unknown_function_names(tree: Any) -> list[str]:
    """Function calls in a parsed formula that no engine path or RealTest catalogue knows."""
    from photontest.expr_ast import FuncCall, walk

    return sorted({node.name for node in walk(tree) if isinstance(node, FuncCall) and not _known_name(node.name)})


def unknown_variable_names(tree: Any, defined: set[str]) -> list[str]:
    """Variables that are no definition, parameter, data column (``defined``) or known name."""
    from photontest.expr_ast import FuncCall, Variable, walk

    externs = {id(node.args[0]) for node in walk(tree)
               if isinstance(node, FuncCall) and node.name.casefold() == "extern" and node.args}
    return sorted({node.name for node in walk(tree) if isinstance(node, Variable) and id(node) not in externs
                   and node.name.casefold() not in defined and not _known_name(node.name)})


def unknown_strategy_references(strategies: Iterable[Any], scope_names: Iterable[str]) -> list[tuple[str, str, str]]:
    """``Extern(@name, ...)`` references in strategy fields that name no strategy, StatsGroup or Combined.

    The same rule as engine preparation (``prepare_expressions``), as a static pass on
    imported strategies (dicts or strategy objects): ``(strategy, field, reference)``.
    """
    from photontest.dsl_field_contract import get_preparable_expression_fields, target_event_formulas
    from photontest.expr_ast import FuncCall, Variable, walk
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    scope = {str(name).strip().lower() for name in scope_names if str(name).strip()} | {"combined"}
    out = []
    for strategy in strategies:
        get = strategy.get if isinstance(strategy, dict) else lambda key: getattr(strategy, key, None)
        name = str(get("name") or "<unnamed>")
        fields = [(field, get(field)) for field in get_preparable_expression_fields()]
        for field, source in fields + target_event_formulas(strategy):
            if not isinstance(source, str) or "extern" not in source.lower():
                continue
            try:
                nodes = list(walk(parse_expression(source)))
            except ExpressionSyntaxError:
                continue  # reported as a parse error
            for node in nodes:
                if (isinstance(node, FuncCall) and node.name.lower() == "extern" and len(node.args) == 2
                        and isinstance(node.args[0], Variable) and node.args[0].name.startswith("@")
                        and node.args[0].name[1:].strip().lower() not in scope):
                    out.append((name, field, node.args[0].name))
    return out


_DATA_PATHS = re.compile(r"^_portfolio\.(?:import\.|settings\.datafile$|data_source$)", re.I)
# Found only by reading bars in the run's data step (never by -check).
_BAR_READ_MESSAGES = re.compile(r"^(?:Cannot retain local test-window history|DateSym: unrecognized symbol|"
                                r"NumBars requires a positive integer within the available)")


def note_code(note: Any) -> str:
    """script.* for problems in the script, data.* for problems with its data."""
    data = (getattr(note, "source", "") == "rts_data" or _DATA_PATHS.match(str(note.path))
            or _BAR_READ_MESSAGES.match(str(note.message)))
    return f"{'data' if data else 'script'}.{note.level}"


def _note_severity(note: Any) -> str:
    # Ignored items and PhotonTest-only extensions are worth a look, not refusals.
    if note.level == "info" and re.search(r"\bignored\b|PhotonTest extension", note.message, re.I):
        return "warning"
    return note.level


def no_source_diagnostic(index: SourceIndex) -> RtsDiagnostic:
    location = index.default()
    return RtsDiagnostic(location.file, location.line, location.col, location.end_line, location.end_col,
                         "error", "data.no_source",
                         "The script names no data and no default data is set: add an Import section "
                         "(CSVFile or DataPath) or a Settings DataFile, or set default data (--data, "
                         "PHOTONTEST_DEFAULT_DATA or the default_data setting)")


_UNKNOWN_NAME = re.compile(r"^Unknown (?:function|variable) '([^']+)'")
_PARSE_COLUMN = re.compile(r"^Formula does not parse: .* at line 1, column (\d+)")


def token_location(index: SourceIndex, path: str, token: str) -> SourceLocation:
    """The first whole-word use of ``token`` in the item at ``path`` (else the item, else the default)."""
    entry = index._entry_for_path(path)
    if entry is None or entry.key is None:
        return index.locate_path(path) or index.default()
    pattern = re.compile(rf"(?<![\w.]){re.escape(token)}(?![\w])", re.I)
    match = pattern.search(index.value_text(entry))
    if match is None:
        # A field written by shorthand (Filter, Hold, Symbols) holds text from that authored item.
        for source in index.shorthand_sources(path):
            found = pattern.search(index.value_text(source))
            if found is not None:
                return index.value_location(source, *found.span())
    return index.value_location(entry, *match.span()) if match else index.span(entry.start, entry.end)


def _note_location(index: SourceIndex, note: Any) -> SourceLocation:
    message = str(note.message)
    name = _UNKNOWN_NAME.match(message)
    if name:
        return token_location(index, note.path, name.group(1))
    column = _PARSE_COLUMN.match(message)
    entry = index._entry_for_path(note.path) if column else None
    if entry is not None and entry.key is not None:
        text = index.value_text(entry)
        offset = int(column.group(1)) - 1
        if text == str(note.original) and text:
            offset = min(offset, len(text) - 1)
            return index.value_location(entry, offset, offset + 1)
    return index.locate_path(note.path) or index.locate_text(getattr(note, "original", "")) or index.default()


def diagnostics_from_notes(index: SourceIndex, notes: Iterable[Any], *,
                           levels: Iterable[str] = ("error", "warning", "info")) -> list[RtsDiagnostic]:
    levels = set(levels)
    out = []
    for note in notes:
        if note.level not in levels:
            continue
        location = _note_location(index, note)
        out.append(RtsDiagnostic(location.file, location.line, location.col, location.end_line,
                                 location.end_col, _note_severity(note), note_code(note),
                                 f"{note.path}: {note.message}{index.copy_suffix(str(note.path))}"))
    return out


def refusal_from_notes(index: SourceIndex, notes: Sequence[Any]) -> RtsRefusal | None:
    """The run path's refusal: same message text as before, now with locations."""
    errors = [note for note in notes if note.level == "error"]
    if not errors:
        return None
    return RtsRefusal(diagnostics_from_notes(index, errors, levels=("error",)),
                      "; ".join(f"{note.path}: {note.message}" for note in errors))


_FILE_LINE = re.compile(r"(?P<file>[^\s:'\"]+\.rts):(?P<line>\d+)", re.I)
_QUOTED = re.compile(r"""['"]([A-Za-z_][\w.]*)['"]""")


def locate_message(index: SourceIndex | None, message: str, *, file: str = "") -> SourceLocation:
    """Best location for an exception message: an explicit FILE:LINE, a quoted item or strategy name."""
    match = _FILE_LINE.search(message)
    if match:
        line = int(match.group("line"))
        target = match.group("file")
        if index is not None:
            for position, (origin_file, origin_line) in enumerate(index.origins):
                if origin_line == line and str(origin_file).endswith(Path(target).name):
                    return index.span(position, position)
        return SourceLocation(target, line, 1, line, 1)
    if index is None:
        return SourceLocation(file, 1, 1, 1, 1)
    for name in _QUOTED.findall(message):
        found = index._strategy_entry(name)
        if found is None:
            found = next((entry for entry in index.entries if entry.key is not None
                          and entry.key == name.casefold()), None)
        if found is not None:
            return index.span(found.start, found.end)
    # A parse error quotes its formula under the message, with the column; other refusals
    # quote the offending text ('&&'). Either names the item whose value holds it.
    lines = message.splitlines()
    caret = re.search(r"at line 1, column (\d+)", lines[0]) if len(lines) >= 2 else None
    for needle, column in ([(lines[1].strip(), int(caret.group(1)) - 1 - (len(lines[1]) - len(lines[1].lstrip())))]
                           if caret else []) + [(text, None) for text in re.findall(r"'([^'\s]+)'", message)]:
        # An item whose whole value is the quoted text wins over one that merely contains it.
        entries = [entry for entry in index.entries if entry.key is not None]
        for entry in sorted(entries, key=lambda entry: index.value_text(entry) != needle):
            if not needle:
                continue
            value = index.value_text(entry)
            at = value.find(needle)
            if at < 0:
                continue
            start = at + max(column, 0) if column is not None else at
            end = start + 1 if column is not None else at + len(needle)
            return index.value_location(entry, min(start, len(value) - 1), min(end, len(value)))
    return index.default()


def refusal_at(index: SourceIndex, note_path: str, message: str, code: str) -> RtsRefusal:
    """A refusal located at a script item (by its note path), else at the default location."""
    location = index.locate_path(note_path) or index.default()
    return RtsRefusal([RtsDiagnostic(location.file, location.line, location.col, location.end_line,
                                     location.end_col, "error", code, message)], message)


def refusal_from_exception(index: SourceIndex | None, exc: BaseException, *, file: str = "",
                           code: str = "script.error") -> RtsRefusal:
    message = str(exc)
    location = locate_message(index, message, file=file)
    return RtsRefusal([RtsDiagnostic(location.file or file, location.line, location.col, location.end_line,
                                     location.end_col, "error", code, message)], message)


_DEFAULT_DATA_KEYS = {"kind", "path", "symbols", "universe", "market", "timeframe", "bar_label", "funding_column"}


def resolve_default_data(explicit: str | dict | None = None) -> dict[str, Any] | None:
    """Data for a script without an authored source (no Import, no Settings DataFile).

    Precedence: ``explicit`` (CLI ``--data``, MCP ``data``) > env
    ``PHOTONTEST_DEFAULT_DATA`` > the ``default_data`` user setting. A value is a
    CSV/Parquet path (or a CSV folder), or a mapping ``{kind: csv|parquet|flexdata,
    path, symbols, universe, market, timeframe, bar_label, funding_column}``; a
    string starting with ``{`` is read as that mapping in JSON.
    """
    from photontest.app_services.domain.settings import load_default_data_setting

    for raw, origin in ((explicit, "--data"), (os.environ.get("PHOTONTEST_DEFAULT_DATA"), "PHOTONTEST_DEFAULT_DATA"),
                        (None, "default_data setting")):
        if origin == "default_data setting":
            raw = load_default_data_setting()
        if not raw:
            continue
        if isinstance(raw, str) and raw.strip().startswith("{"):
            raw = json.loads(raw)
        if isinstance(raw, str):
            path = Path(raw).expanduser()
            kind = "parquet" if path.suffix.casefold() in {".parquet", ".pq"} else "csv"
            spec = {"kind": kind, "path": str(path)}
        elif isinstance(raw, dict):
            spec = dict(raw)
        else:
            raise ValueError(f"default data from {origin} must be a path or a mapping")
        unknown = set(spec) - _DEFAULT_DATA_KEYS
        if unknown or spec.get("kind") not in {"csv", "parquet", "flexdata"}:
            raise ValueError(f"default data from {origin} needs kind csv, parquet or flexdata and only the keys "
                             f"{sorted(_DEFAULT_DATA_KEYS)}; got {spec}")
        if spec["kind"] != "flexdata" and not spec.get("path"):
            raise ValueError(f"default data from {origin} needs a path")
        spec["origin"] = origin
        return spec
    return None


def script_default_data(authored: Any, explicit: str | dict | None = None) -> dict[str, Any] | None:
    """The default dataset for this script: resolved (and validated) only when it names no data itself."""
    from photontest.rts_import import rts_authors_data_source

    return None if rts_authors_data_source(authored.source_model) else resolve_default_data(explicit)


def data_schema_diagnostics(index: SourceIndex, config: dict[str, Any], default_data: dict[str, Any] | None = None
                            ) -> tuple[list[RtsDiagnostic], list[str] | None]:
    """Check the configured data by its schema only: CSV header or Parquet metadata, never bars.

    Returns the diagnostics and the column names read (None when not known).
    """
    source = str(config["data_source"])
    if source.startswith("flexdata"):
        return [], None  # a provider, not a file; its own loader checks the store

    def refusal(code: str, message: str, item: str = "") -> tuple[list[RtsDiagnostic], None]:
        return list(refusal_at(index, item, message, code).diagnostics), None

    path = Path(source)
    try:
        if path.is_dir():
            files = sorted(item for item in path.iterdir() if item.suffix.casefold() == ".csv")
            if not files:
                raise ValueError(f"data folder has no CSV files: {path}")
            path = files[0]
        if path.suffix.casefold() in {".parquet", ".pq"}:
            import pyarrow.parquet as pq

            columns = list(pq.read_schema(path).names)
        else:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                header = stream.readline().strip()
            if not header:
                raise ValueError(f"data file is empty: {path}")
            unquoted = QUOTED_LITERAL.sub("", header)
            delimiter = next((char for char in ",;\t" if char in unquoted), ",")
            columns = [item.strip() for item in next(csv.reader([header], delimiter=delimiter))]
            fields = _authored_csv_fields(config)
            if fields:
                columns = fields
    except (OSError, ValueError) as exc:
        return refusal("data.schema", f"Cannot read data schema: {exc}")
    funding = _settings_value(config, "Funding")
    if funding is not None and re.search(r"\bFundingFee\b", str(funding), re.I):
        wanted = {"funding_rate", "funding", str((default_data or {}).get("funding_column") or "").casefold()}
        if not wanted & {str(column).casefold() for column in columns}:
            return refusal("data.funding", "Settings Funding: FundingFee needs a funding_rate or funding column "
                           f"in the data; {path.name} has {', '.join(map(str, columns))}",
                           "_portfolio.settings.Funding")
    dividends = _settings_value(config, "Dividends")
    event_lists = any(str(key).casefold() == "eventlistfile"
                      for source in config.get("realtest_source", {}).get("import_sources", []) or [] for key in source)
    if (str(dividends).strip().casefold() == "true" and not event_lists
            and not {"dividend", "dividends", "Dividends", "DIV"} & {str(column) for column in columns}):
        return refusal("data.dividend", "Settings Dividends: True needs a dividend column (cash per share on the "
                       f"ex-date) in the data; {path.name} has {', '.join(map(str, columns))}",
                       "_portfolio.settings.Dividends")
    return [], [str(column) for column in columns]


def _dataset_columns(config: dict[str, Any]) -> tuple[str, ...]:
    """The ``StoreValue`` columns the run binds after loading (``config['datasets']``)."""
    from photontest.data_sources.datasets import DatasetBinding

    return DatasetBinding.from_dict(config.get("datasets")).columns


def unknown_variable_diagnostics(index: SourceIndex, config: dict[str, Any],
                                 columns: Sequence[str]) -> list[RtsDiagnostic]:
    """Variables that are no data column, script item, parameter or name the engine knows."""
    from photontest.columns import script_column_aliases
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    from photontest.learn.spec import learn_aliases
    from photontest.realtest_execution import _CSV_COLUMN_NAMES
    from photontest.rts_import import rts_expression_sources

    options = config.get("engine_options") or {}
    defined = {str(name).casefold() for name in (
        *columns, *(_CSV_COLUMN_NAMES.get(str(column).casefold(), column) for column in columns),
        *(config.get("library") or {}), *(config.get("data_definitions") or {}), *(config.get("parameters") or {}),
        *(strategy["name"] for strategy in config.get("strategies", [])), *(options.get("stats_groups") or {}),
        *(options.get("strat_data") or {}), *(config.get("include_lists") or {}),
        *_dataset_columns(config), *script_column_aliases(options.get("feature_providers")),
        *learn_aliases(options))}
    out = []
    for owner, field_name, text in rts_expression_sources(config):
        try:
            tree = parse_expression(text)
        except ExpressionSyntaxError:
            continue  # reported by the importer
        path = f"{owner}.{field_name}"
        for name in unknown_variable_names(tree, defined):
            location = token_location(index, path, name)
            out.append(RtsDiagnostic(location.file, location.line, location.col, location.end_line,
                                     location.end_col, "error", "script.unknown_name",
                                     f"{path}: Unknown variable '{name}'{index.copy_suffix(path)}"))
    return out


def indicator_source_diagnostics(index: SourceIndex, config: dict[str, Any]) -> list[RtsDiagnostic]:
    """Indicator calls on a series the run cannot prepare, such as ``Median(C * V, 125)``.

    The run's own decision (``indicator_source_problem``) on each formula after the run's
    substitution of Parameters and numeric Library items, so a count given by a parameter
    is judged by its value.
    """
    from photontest.engine.library import build_scalar_env, indicator_source_problem, substitute_scalars
    from photontest.expr_ast import FuncCall, walk
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression
    from photontest.rts_import import rts_expression_sources

    trees = []
    for owner, field_name, text in rts_expression_sources(config):
        try:
            trees.append((f"{owner}.{field_name}", parse_expression(text)))
        except ExpressionSyntaxError:
            continue  # reported by the importer
    library = config.get("library") or {}
    parameters = config.get("parameters") if isinstance(config.get("parameters"), dict) else None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the run reports a shadowing parameter itself
            scalars = build_scalar_env(library, parameters, referenced_asts=dict(enumerate(
                tree for _, tree in trees)))
    except ValueError:
        scalars = {}  # conflicting values: the run refuses them with its own message
    out = []
    for path, tree in trees:
        for node in walk(substitute_scalars(tree, scalars)):
            problem = indicator_source_problem(node.name, node.args) if isinstance(node, FuncCall) else None
            if problem is None:
                continue
            location = token_location(index, path, node.name)
            out.append(RtsDiagnostic(location.file, location.line, location.col, location.end_line,
                                     location.end_col, "error", "expr.indicator_source",
                                     f"{path}: {problem}{index.copy_suffix(path)}"))
    return out


def _settings_value(config: dict[str, Any], name: str) -> Any:
    fields = config.get("realtest_source", {}).get("execution_settings", {}).get("raw_fields", {})
    return next((value for key, value in fields.items() if str(key).casefold() == name.casefold()), None)


def _authored_csv_fields(config: dict[str, Any]) -> list[str]:
    for source in config.get("realtest_source", {}).get("import_sources", []) or []:
        fields = next((value for key, value in source.items() if str(key).casefold() == "csvfields"), None)
        if fields and str(fields).strip().casefold() != "auto":
            return [item.strip() for item in str(fields).split(",")]
    return []


def check_rts(path: str | Path, *, source_text: str | None = None, mode: str = "test",
              file_bindings: dict[str, str | Path] | None = None,
              data: str | dict | None = None) -> list[RtsDiagnostic]:
    """``photontest -check``: the run path's compiler without bars.

    Runs the same parse, static import step and operation checks as ``run_rts``;
    the data step only checks that sources exist and reads their schema.
    """
    return _check_rts(path, source_text=source_text, mode=mode, file_bindings=file_bindings, data=data, parsed={})


def check_rts_with_additions(path: str | Path, *, source_text: str | None = None, mode: str = "test",
                             file_bindings: dict[str, str | Path] | None = None, data: str | dict | None = None,
                             realtest: bool = False) -> tuple[list[RtsDiagnostic], list[Any], tuple]:
    """``check_rts`` plus the PhotonTest additions the authored script uses (``rts_additions``) and its expanded
    Ensemble blocks (``RTSScript.ensembles``).

    With ``realtest`` each addition used is also an error diagnostic (``-check --realtest``).
    """
    parsed: dict[str, Any] = {}
    diagnostics = _check_rts(path, source_text=source_text, mode=mode, file_bindings=file_bindings, data=data,
                             parsed=parsed)
    if "index" not in parsed:
        return diagnostics, [], ()
    from photontest.rts_additions import additions_used, realtest_diagnostics

    used = additions_used(parsed["authored"], parsed["index"], default_data=parsed.get("default_data"))
    if realtest:
        diagnostics = [*diagnostics, *realtest_diagnostics(used)]
    return diagnostics, used, parsed["authored"].ensembles


def _check_rts(path: str | Path, *, source_text: str | None, mode: str,
               file_bindings: dict[str, str | Path] | None, data: str | dict | None,
               parsed: dict[str, Any]) -> list[RtsDiagnostic]:
    from photontest.realtest_execution import (
        _parse_rts_located, _rts_input_bindings, _rts_operation_checks, _run_rts_optimize, _run_rts_orders,
    )
    from photontest.expr_parser import ExpressionSyntaxError
    from photontest.rts_import import import_rts

    source = Path(path).resolve()
    try:
        authored, index = _parse_rts_located(source, mode=mode, file_bindings=file_bindings,
                                             source_text=source_text)
    except RtsRefusal as refusal:
        return list(refusal.diagnostics)
    parsed.update(authored=authored, index=index)
    input_bindings = _rts_input_bindings(authored, file_bindings)
    try:
        default_data = script_default_data(authored, data)
        parsed["default_data"] = default_data
    except ValueError as exc:
        location = index.default()
        return [RtsDiagnostic(location.file, location.line, location.col, location.end_line, location.end_col,
                              "error", "data.default", str(exc))]
    try:
        # Orders imports its script as a Test, as run_rts does.
        config, notes = import_rts(source, file_bindings=input_bindings, mode="test" if mode == "orders" else mode,
                                   _script=authored, read_bars=False, default_data=default_data)
    except (ValueError, ExpressionSyntaxError) as exc:
        return list(refusal_from_exception(index, exc, file=str(source)).diagnostics)
    if mode == "orders":
        from photontest.realtest_execution import _RTS_ORDERS_STRATEGY_ELEMENTS

        notes = [note for note in notes
                 if str(note.path).rsplit(".", 1)[-1].casefold() not in _RTS_ORDERS_STRATEGY_ELEMENTS]
    diagnostics = diagnostics_from_notes(index, notes)
    diagnostics.extend(indicator_source_diagnostics(index, config))
    if any(item.severity == "error" for item in diagnostics):
        return diagnostics
    if not config.get("data_source"):
        return [*diagnostics, no_source_diagnostic(index)]
    schema, columns = data_schema_diagnostics(index, config, default_data)
    diagnostics.extend(schema)
    if columns is not None and not schema:
        diagnostics.extend(unknown_variable_diagnostics(index, config, columns))
    try:
        # The same operation checks each workflow makes before it loads data.
        if mode in {"test", "scan"}:
            _rts_operation_checks(source, authored, config, mode=mode, file_bindings=file_bindings,
                                  output_dir=None)
        elif mode == "optimize":
            _run_rts_optimize(source, authored, config, input_bindings, file_bindings or {}, None,
                              default_data=default_data, check_only=True)
        else:
            _run_rts_orders(source, authored, dict(file_bindings or {}), None, index=index,
                            default_data=default_data, check_only=True)
    except RtsRefusal as refusal:
        diagnostics.extend(refusal.diagnostics)
    except (ValueError, ExpressionSyntaxError) as exc:
        diagnostics.extend(refusal_from_exception(index, exc, file=str(source)).diagnostics)
    return diagnostics
