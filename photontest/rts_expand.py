"""``photontest expand``: a script's PhotonTest shorthand written out as plain RealTest text (B27).

The text is the model a run imports (``rts_import.lower_rts_script``, the same steps ``import_rts`` takes), so the
expanded script imports to the same configuration and trades like the short one. Expand never lowers anything
itself; it only places the model in the script's effective source (Include files inlined, comments blanked):

- Strategy and Benchmark blocks are printed from the lowered strategies, flattened (template fields merged, an
  Ensemble block as its copies), with fields in the order the importer holds them. Template blocks and the
  ``Default:`` line are dropped.
- The Data sections become one Data section of the ordered Data items (each winning declaration at its clock
  position, Ensemble Data copies included) at the place of the first.
- StatsGroups list their final members; ``Budget:`` lines go (Budget is in each member's Quantity); the
  StatsGroups that hold an ensemble's copies follow the last StatsGroup.
- Everything else is the effective source, unchanged. A script without shorthand comes out as its effective
  source.
- A PhotonTest engine addition (``Calendar``, formula caps, ...) keeps its line, preceded by
  ``// not RealTest: <name> (PhotonTest engine feature)``.

Layout: LF line ends, 4-space items, no blank line inside a block and one between blocks.

Test mode only: a script that reads its run mode (``?RunMode``, a mode ``#ifdef``, ``TestInclude``,
``ScanInclude`` or ``OrdersInclude``) is refused. Paths: a path relative to the script stays relative when the
output is in the script's folder (or printed) and becomes absolute when ``output_path`` is in another folder. A
bound path (``--bind``) stays the token it was written as; run the expanded script with the same ``--bind``.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

from photontest.rts_check import RtsDiagnostic, RtsRefusal, SourceIndex, check_rts

ENGINE_COMMENT = "// not RealTest: {name} (PhotonTest engine feature)"
_MODE_READ = re.compile(r"(?<![\w.])\?RunMode\b|^[ \t]*#[ \t]*ifn?def[ \t]+(?:apply|test|optimize|import|scan|orders)\b"
                        r"|^[ \t]*(?:Test|Scan|Orders)Include[ \t]*:", re.I | re.M)
_OWNER_PATHS = {"feeslist", "cashlist"}  # strategy items that name a file
_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")


def expand_rts(path: str | Path, *, file_bindings: Mapping[str, str | Path] | None = None,
               source_text: str | None = None, output_path: str | Path | None = None,
               data: str | dict | None = None) -> str:
    """The plain RealTest text of the script at ``path`` (Test mode); ``RtsRefusal`` when it cannot be expanded.

    ``output_path`` is where the text will be written (it is not written here); ``data`` is ``-check --data``.
    """
    from photontest.realtest_execution import _parse_rts_located
    from photontest.rts_import import lower_rts_script

    path = Path(path).resolve()
    errors = [item for item in check_rts(path, source_text=source_text, file_bindings=file_bindings, data=data)
              if item.severity == "error"]
    if errors:
        raise RtsRefusal(errors)
    parsed, index = _parse_rts_located(path, mode="test", file_bindings=file_bindings, source_text=source_text)
    _refuse_mode_reads(path, parsed, source_text)
    lowered, _ = lower_rts_script(parsed, source_path=path)

    from photontest.rts_additions import addition_spans

    shorthand = any(row.lowering == "shorthand" for row, _ in addition_spans(parsed, index))
    blocks = _lowered_blocks(index, parsed, lowered) if shorthand else _source_blocks(index)
    lines = _join(blocks)
    if output_path is not None and Path(output_path).expanduser().resolve().parent != path.parent:
        lines = _absolute_paths(lines, path.parent, {str(key).strip().strip('"') for key in (file_bindings or {})})
    return "\n".join(_engine_comments(lines, path)) + "\n"


def _refuse_mode_reads(path: Path, parsed, source_text: str | None) -> None:
    from photontest.realtest_normalize import _preserve_quoted_literals
    from photontest.rts_import import _read_rts_text, _strip_comments

    files = dict.fromkeys([str(path), *(file for file, _ in parsed.source_origins if file)])
    for file in files:
        text = source_text if file == str(path) and source_text is not None else _read_rts_text(Path(file), "utf-8-sig")[0]
        for line, stripped in enumerate(_strip_comments(text, notes_sections=True).splitlines(), start=1):
            reads: list[str] = []  # Per line, as the composer binds ?RunMode: quoted text is no mode read.
            _preserve_quoted_literals(stripped, lambda part: reads.extend(
                match.group(0) for match in _MODE_READ.finditer(part)) or part)
            if reads:
                raise RtsRefusal([RtsDiagnostic(
                    file, line, 1, line, len(text.splitlines()[line - 1]) + 1, "error", "script.expand_mode",
                    f"{reads[0].strip()} reads the run mode; photontest expand writes Test mode scripts only")])


def _headers(index: SourceIndex) -> list[tuple[object, int]]:
    """Each section header entry with the end (exclusive effective line) of its block."""
    headers = [entry for entry in index.entries if entry.key is None]
    return [(header, headers[i + 1].start if i + 1 < len(headers) else len(index.lines))
            for i, header in enumerate(headers)]


def _source_blocks(index: SourceIndex) -> list[list[str]]:
    headers = _headers(index)
    first = headers[0][0].start if headers else len(index.lines)
    return [index.lines[:first]] + [index.lines[header.start:end] for header, end in headers]


def _lowered_blocks(index: SourceIndex, parsed, lowered) -> list[list[str]]:
    from photontest.rts_nodes import _WEIGHTS_FOR

    stands_for = {field.casefold() for field in _WEIGHTS_FOR}
    by_block: dict[str, list] = {}
    for strategy in lowered.strategies:
        block = strategy.ensemble.block if strategy.ensemble is not None else strategy.name
        by_block.setdefault(block.casefold(), []).append(strategy)
    groups = {group.name.casefold(): group for group in lowered.stats_groups}
    holders = {ensemble.block.casefold() for ensemble in parsed.ensembles}
    headers = _headers(index)
    last_group = max((i for i, (header, _) in enumerate(headers) if header.section in {"statsgroup", "combined"}),
                     default=len(headers) - 1)
    first = headers[0][0].start if headers else len(index.lines)
    blocks = [index.lines[:first]]
    data_done = False
    for i, (header, end) in enumerate(headers):
        if header.section in {"strategy", "benchmark"}:
            for strategy in by_block.get(header.name, []):
                fields = strategy.fields
                if parsed.nodes and strategy.budget is not None and set(fields.values()) & set(parsed.node_reads):
                    file, line = parsed.source_origins[header.start]
                    raise RtsRefusal([RtsDiagnostic(
                        str(file), line, 1, line, 1, "error", "script.expand_budget",
                        f"strategy '{strategy.name}' has a Budget and reads a Node (Weights): plain RealTest text has no "
                        "way to write that; expand the script without the Budget")])
                if any(key.casefold() == "weights" for key in fields):  # it stands for the target fields, so not both
                    fields = {key: value for key, value in fields.items() if key.casefold() not in stands_for}
                blocks.append([f"{'Benchmark' if strategy.is_benchmark else 'Strategy'}: {strategy.name}",
                               *(f"    {key}: {value}".rstrip() for key, value in fields.items())])
        elif header.section == "data":
            if not data_done:
                blocks.append(["Data:", *(f"    {key}: {value}".rstrip() for key, value in lowered.data_items)])
                data_done = True
        elif header.section in {"statsgroup", "combined"}:
            group = groups[header.name or "combined"]
            items = [entry for entry in index.entries if entry.key is not None and header.start < entry.start < end]
            using = [entry for entry in items if entry.key == "using"]
            authored = [part.strip() for entry in using[-1:] for part in index.value_text(entry).split(",")
                        if part.strip()]
            drop = {line for entry in items if entry.key == "budget"
                    or (entry.key == "using" and authored != group.members)
                    for line in range(entry.start, entry.end + 1)}
            block = []
            for line in range(header.start, end):
                if using and line == using[0].start and authored != group.members:
                    block.append("    Using: " + ", ".join(group.members))
                if line not in drop:
                    block.append(index.lines[line])
            blocks.append(block)
        elif header.section not in {"template", "default"}:
            blocks.append(index.lines[header.start:end])
        if i == last_group:
            blocks.extend([f"StatsGroup: {group.name}", "    Using: " + ", ".join(group.members)]
                          for group in lowered.stats_groups if group.name.casefold() in holders)
    return blocks


def _join(blocks: list[list[str]]) -> list[str]:
    """Blocks without blank lines, one blank line between them."""
    out: list[str] = []
    for block in blocks:
        block = [line.rstrip() for line in block if line.strip()]
        if block:
            out.extend(([""] if out else []) + block)
    return out


def _absolute_paths(lines: list[str], folder: Path, bound: set[str]) -> list[str]:
    """Paths relative to the script's folder made absolute, for an output written to another folder."""
    from photontest.rts_import import (
        _INCLUDE_LIST_TAG, _RX_KEYVAL, _RX_TOP_SECTION, _is_section_header, _rts_path_item,
    )

    section = None
    out = []
    for line in lines:
        header = _is_section_header(line, section=section)
        match = _RX_TOP_SECTION.match(line)
        key = match.group(1).casefold() if match else ""
        if header:
            section = key
        item = _RX_KEYVAL.match(line)
        if item and (_rts_path_item(section, key, header)
                     or section in {"strategy", "benchmark"} and key in _OWNER_PATHS):
            value = item.group(2).strip()
            listed = section == "import" and key in {"includelist", "excludelist"}
            tag = _INCLUDE_LIST_TAG.search(value) if listed else None
            text = (value[:tag.start()] if tag else value).strip()
            bare = text.strip('"')
            if (bare and bare not in bound and "?" not in bare and not bare.startswith("{{")
                    and not Path(bare).is_absolute() and not _DRIVE.match(bare)
                    and not (listed and not bare.casefold().endswith((".txt", ".csv")))):
                moved = str(folder / bare)
                line = line[:item.start(2)] + (f'"{moved}"' if text.startswith('"') else moved) \
                    + (" " + tag.group(0) if tag else "")
        out.append(line)
    return out


def _engine_comments(lines: list[str], path: Path) -> list[str]:
    """``// not RealTest: <name>`` above each line that uses a PhotonTest engine addition."""
    from photontest.rts_additions import addition_spans
    from photontest.rts_import import parse_rts_text

    script = parse_rts_text("\n".join(lines) + "\n", source_path=path)
    marks: dict[int, list[str]] = {}
    for row, spans in addition_spans(script, SourceIndex(script)):
        if row.lowering == "engine" and row.kind != "behaviour":
            for start, _ in spans:
                marks.setdefault(start, []).append(row.name)
    out = []
    for number, line in enumerate(lines):
        indent = line[:len(line) - len(line.lstrip())]
        out.extend(indent + ENGINE_COMMENT.format(name=name) for name in marks.get(number, []))
        out.append(line)
    return out
