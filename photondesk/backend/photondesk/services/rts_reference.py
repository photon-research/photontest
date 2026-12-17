"""The RTS words the Desk editor completes and explains, read from the language guide.

One source: ``docs/RTS_LANGUAGE.md`` (sections, settings, strategy items, functions,
bar fields). Signatures not written in the guide come from the DSL reference's
imported-function table, then from PhotonTest's indicator catalog.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

_DSL_REFERENCE = Path(__file__).resolve().parents[4] / "docs" / "reference" / "DSL_REFERENCE.md"
_EMPTY = {"sections": [], "items": {"settings": [], "import": [], "strategy": [], "group": []},
          "functions": [], "fields": []}


def _guide_path() -> Path | None:
    """The guide MCP serves too: source tree, else the copy installed beside photontest_mcp."""
    try:
        from photontest_mcp.script_tools import language_guide_path
    except Exception:  # photontest is optional for the Desk backend
        return None
    return language_guide_path()
_TICKS = re.compile(r"`([^`]+)`")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_CALL = re.compile(r"^([#A-Za-z_][\w.]*)\s*\((.*)\)$")


def _plain(cell: str) -> str:
    text = _LINK.sub(r"\1", cell).replace("\\|", "|").replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


def _block(text: str, heading: str) -> str:
    """The body under a heading (``## 5.`` or ``### Functions``) up to the next one of its level."""
    level = heading.split(" ", 1)[0]
    lines = text.splitlines()
    out: list[str] = []
    inside = False
    for line in lines:
        if line.startswith(heading):
            inside = True
            continue
        if inside and line.startswith("#") and len(line) - len(line.lstrip("#")) <= len(level):
            break
        if inside:
            out.append(line)
    return "\n".join(out)


def _rows(block: str) -> list[list[str]]:
    rows = []
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("|") or set(line) <= {"|", "-", " ", ":"}:
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip("|"))]
        rows.append(cells)
    return rows[1:]  # drop the header row


def _names(cell: str) -> list[str]:
    return [t.strip() for t in _TICKS.findall(cell) if "..." not in t and "…" not in t]


def _add(target: dict[str, dict], name: str, doc: str, signature: str | None = None) -> None:
    key = name.casefold()
    if key not in target:
        target[key] = {"name": name, "doc": doc, **({"signature": signature} if signature else {})}
    elif signature and "signature" not in target[key]:
        target[key]["signature"] = signature


def _signature_sources() -> dict[str, str]:
    """name (casefold) -> signature from the DSL reference and the indicator catalog."""
    found: dict[str, str] = {}
    if _DSL_REFERENCE.exists():
        block = _block(_DSL_REFERENCE.read_text(encoding="utf-8"), "### Imported RTS numeric functions")
        for row in _rows(block):
            for token in _names(row[0]):
                for part in token.split("/"):
                    match = _CALL.match(part.strip())
                    if match:
                        found.setdefault(match.group(1).casefold(), part.strip())
    try:
        from photontest.app_services.domain.indicator_catalog import INDICATOR_CATALOG
    except Exception:  # photontest is optional for the Desk backend
        INDICATOR_CATALOG = ()
    for entry in INDICATOR_CATALOG:
        found.setdefault(entry.name.casefold(), entry.syntax)
    return found


def _catalog_docs() -> dict[str, str]:
    try:
        from photontest.app_services.domain.indicator_catalog import INDICATOR_CATALOG
    except Exception:
        return {}
    return {entry.name.casefold(): entry.description for entry in INDICATOR_CATALOG}


@lru_cache(maxsize=1)
def rts_reference() -> dict:
    guide_path = _guide_path()
    if guide_path is None or not guide_path.is_file():
        return {**_EMPTY, "items": dict(_EMPTY["items"])}
    guide = guide_path.read_text(encoding="utf-8")
    signatures = _signature_sources()
    catalog_docs = _catalog_docs()

    sections: dict[str, dict] = {}
    for row in _rows(_block(guide, "## 3.")):
        for name in _names(row[0]):
            _add(sections, name, f"{_plain(row[1])} PhotonTest: {_plain(row[2])}")

    settings: dict[str, dict] = {}
    for row in _rows(_block(guide, "## 5.")):
        outcome, note = _plain(row[0]), _plain(row[2]) if len(row) > 2 else ""
        for name in _names(row[1]):
            if re.fullmatch(r"[A-Za-z]\w*", name):
                _add(settings, name, f"{outcome}. {note}".strip())

    # Import keys: the importer's own list, cased and explained by the guide.
    import_block = _block(guide, "## 4.")
    prose = re.sub(r"```.*?```", "", guide, flags=re.S)
    cased = {t.split(":")[0].casefold(): t.split(":")[0] for t in _TICKS.findall(prose)}
    bullets = [_plain(b) for b in import_block.splitlines() if b.startswith("- ")]
    try:
        from photontest.rts_import import _SUPPORTED_IMPORT_SETTINGS
    except Exception:
        _SUPPORTED_IMPORT_SETTINGS = set()
    imports: dict[str, dict] = {}
    for key in sorted(_SUPPORTED_IMPORT_SETTINGS):
        name = cased.get(key, key[:1].upper() + key[1:])
        doc = next((b[2:] for b in bullets if re.search(rf"\b{re.escape(name)}\b", b)), "Import item.")
        _add(imports, name, doc)

    strategy: dict[str, dict] = {}
    notes = [_plain(b)[2:] for b in _block(guide, "## 8.").splitlines() if b.startswith("- `")]
    limits: list[str] = []
    for row in _rows(_block(guide, "## 8.")):
        purpose = _plain(row[0])
        for name in _names(re.sub(r"\([^)]*\)", "", row[1])):  # not the values in brackets
            name = name.split(" ")[0]
            if not re.fullmatch(r"[A-Za-z]\w*", name):
                continue
            extra = next((n for n in notes if n.startswith(name + " ") or n.startswith(name + ":")), "")
            _add(strategy, name, f"{purpose}. {extra}".strip())
            if purpose == "Limits":
                limits.append(name)
    group: dict[str, dict] = {}
    _add(group, "Using", "The strategies this group limits, separated by commas.")
    for name in limits:
        _add(group, name, strategy[name.casefold()]["doc"])

    functions: dict[str, dict] = {}
    for row in _rows(_block(guide, "### Functions")):
        group_name = _plain(row[0])
        for token in _names(row[1]):
            match = _CALL.match(token)
            name = match.group(1) if match else token
            sig = signatures.get(name.casefold())
            if match and re.search(r"[A-Za-z]", match.group(2)):
                sig = token  # the guide writes the arguments out: Avg(x, n)
            doc = catalog_docs.get(name.casefold()) or group_name
            _add(functions, name, doc, sig or f"{name}(…)")
    for row in _rows(_block(guide, "### Across symbols")):
        for token in _names(row[0]):
            name = token.split(" ")[0]
            _add(functions, name, _plain(row[1]), token)
    extern_forms = [(_names(row[0]), _plain(row[1])) for row in _rows(_block(guide, "### Extern"))]
    if extern_forms:
        _add(functions, "Extern", " ".join(f"{t[0]}: {doc}" for t, doc in extern_forms if t),
             " | ".join(t[0] for t, _ in extern_forms if t))

    fields: dict[str, dict] = {}
    for row in _rows(_block(guide, "### Bar fields")):
        for name in _names(row[0]):
            _add(fields, name, _plain(row[1]))
    for row in _rows(_block(guide, "### Position values")):
        for name in _names(row[0]):
            _add(fields, name, f"{_plain(row[1])}: {_plain(row[2])}")

    return {
        "sections": list(sections.values()),
        "items": {
            "settings": list(settings.values()),
            "import": list(imports.values()),
            "strategy": list(strategy.values()),
            "group": list(group.values()),
        },
        "functions": list(functions.values()),
        "fields": list(fields.values()),
    }
