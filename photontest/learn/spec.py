# SPDX-License-Identifier: MIT
"""Learn spec: the ``Learn(...)`` Data-item parser, the Python API object, defaults and the pinned line.

Import-light: no numpy or lightgbm at import time. The target parser (``targets.parse_target``) and the learner
check (``learners.check_learner``) are imported only when a spec is built.

A spec is a JSON dict: {alias, target, target_text, features, feature_texts, model, retrain, window, pool, seed},
plus rows, rows_text, recency, monotone, budget, levels and weights when they are set. ``target`` is the canonical
target text (numbers filled in) and ``target_text`` the text as written. ``features`` are the formulas the engine evaluates and
``feature_texts`` the formulas as written (the RTS importer rewrites ``features`` into engine text; the Python API
keeps both equal); ``rows`` and ``rows_text`` are the same for the row condition. ``model`` is a short name or an
sk spec ``{"sk": "module:Class", "params": {...}}`` (``sk("module:Class", name = value, ...)`` in a script; values
are numbers, quoted text, true, false or None). ``recency`` is a half-life in bars and ``monotone`` one -1, 0 or +1 per
feature. ``budget`` is normal or thorough (``fast``, the default, is never kept, so a spec that says it is the spec
without it). ``levels`` holds a Barrier target's formula levels, ``{"up": text, "down": text}`` (only the formula
ones), as engine text (the target keeps them as written). ``weights`` is ``unique`` (each training cell's weight
also counts how much its label overlaps others of its symbol, ``fit._uniqueness``); ``dates``, the default, is never
kept. A setting the user did not write stays None, and
``resolve_settings`` fills it from the bar size.

Parsing rules. ``Learn(`` must be a whole Data item. Its arguments are ``keyword = value`` pairs split at top-level
commas (brackets and quotes are tracked), so inside a value the normal formula rules apply: ``=`` means equals and
``C[1]`` is an offset. Keywords ignore case and may appear once. ``features`` is a ``[...]`` list split the same way.
"""
from __future__ import annotations

import math
import numbers
import re
from typing import Any, Mapping

LEARN_KEYWORDS = ("target", "features", "rows", "model", "retrain", "window", "pool", "seed", "recency", "monotone",
                  "budget", "weights")
MODELS = ("trees", "ridge", "logistic", "lasso", "elastic_net", "random_forest", "extra_trees", "xgboost", "catboost")
POOLS = ("all", "symbol")
WEIGHTS = ("dates", "unique")
PERIOD_WORDS = ("daily", "weekly", "monthly", "quarterly", "yearly")

_SPEC_KEYS = ("alias", "target", "target_text", "features", "feature_texts", "model", "retrain", "window", "pool",
              "seed", "rows", "rows_text", "recency", "monotone", "budget", "levels", "weights")
_CLOSERS = {"(": ")", "[": "]"}
_KEYWORD = re.compile(r"\s*([A-Za-z_][\w.]*)\s*=(?!=)")
_NAME = re.compile(r"[A-Za-z_][\w.]*")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'")
_LEARN_START = re.compile(r"\s*Learn\s*\(", re.I)
_LEARN_CALL = re.compile(r"(?<![\w.$?@#])Learn\s*\(", re.I)
_ENSEMBLE_CALL = re.compile(r"(?<![\w.$?@#])Ensemble\s*\(", re.I)
_FORWARD_CALL = re.compile(r"(?<![\w.$?@#])(Fwd(?:Ret|Vol)|Barrier|Trade(?:Won|Ret))\s*\(", re.I)
_SK_START = re.compile(r"\s*sk\s*\(", re.I)
_SK_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_WHOLE_ITEM = "Learn(...) must be a whole Data item; do any arithmetic in another Data item that reads it"


# --- splitting ------------------------------------------------------------------------------------------------------


def _masked(text: str) -> str:
    return _QUOTED.sub(lambda match: " " * len(match.group(0)), text)


def _collapsed(text: str) -> str:
    """Whitespace runs outside quotes become one space, so a multi-line formula prints on one line."""
    pieces = re.split(r"(\"[^\"]*\"|'[^']*')", text)
    return "".join(piece if index % 2 else re.sub(r"\s+", " ", piece) for index, piece in enumerate(pieces)).strip()


def _scan(text: str, start: int, closer: str) -> tuple[list[tuple[int, int]], int, str | None]:
    """Spans of the depth-0 comma parts of ``text`` from ``start`` up to the unmatched ``closer``, and its index."""
    stack: list[str] = []
    quote = None
    piece = start
    parts: list[tuple[int, int]] = []
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in _CLOSERS:
            stack.append(_CLOSERS[char])
        elif char in ")]":
            if stack and stack[-1] == char:
                stack.pop()
            elif not stack and char == closer:
                parts.append((piece, index))
                return parts, index, None
            else:
                return [], -1, f"'{char}' at position {index + 1} does not match an open bracket"
        elif char == "," and not stack:
            parts.append((piece, index))
            piece = index + 1
    if quote is not None:
        return [], -1, f"a {quote} quote is never closed"
    return [], -1, f"a '{closer}' is missing"


def _stripped(text: str, span: tuple[int, int]) -> tuple[int, int]:
    start, end = span
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _items(text: str, parts: list[tuple[int, int]], empty: str) -> tuple[list[tuple[int, int]], str | None]:
    """Stripped part spans; one trailing empty part (a trailing comma) is ignored, other empty parts are errors."""
    spans = [_stripped(text, part) for part in parts]
    if len(spans) > 1 and spans[-1][0] == spans[-1][1]:
        spans.pop()
    if len(spans) == 1 and spans[0][0] == spans[0][1]:
        return [], None
    if any(start == end for start, end in spans):
        return [], f"{empty} (two commas in a row)"
    return spans, None


def split_learn_call(text: str) -> tuple[list[tuple[str, str, tuple[int, int]]], list[str]]:
    """Top-level ``keyword = value`` pairs of a ``Learn(...)`` call text, and problems.

    Each pair is (keyword case-folded as written, value text, (start, end) of the value in ``text``), so
    ``text[start:end] == value``. A Namespace prefix on a keyword is kept; ``parse_learn_item`` strips it.
    """
    source = str(text)
    head = _LEARN_START.match(source)
    if head is None:
        if _LEARN_CALL.search(_masked(source)):
            return [], [_WHOLE_ITEM]
        return [], ["expected Learn(target = ..., features = [...])"]
    parts, close, problem = _scan(source, head.end(), ")")
    if problem:
        return [], [f"Learn(...) is not valid: {problem}"]
    if source[close + 1:].strip():
        return [], [_WHOLE_ITEM]
    spans, problem = _items(source, parts, "an empty argument")
    if problem:
        return [], [problem]
    pairs: list[tuple[str, str, tuple[int, int]]] = []
    problems: list[str] = []
    for start, end in spans:
        argument = source[start:end]
        match = _KEYWORD.match(argument)
        if match is None:
            problems.append(f"argument {_collapsed(argument)} has no name; write every argument as name = value, "
                            "for example target = FwdRet(5)")
            continue
        keyword = match.group(1).casefold()
        if keyword in (pair[0] for pair in pairs):
            problems.append(f"keyword '{match.group(1)}' is given more than once")
            continue
        value_start, value_end = _stripped(source, (start + match.end(), end))
        pairs.append((keyword, source[value_start:value_end], (value_start, value_end)))
    return (pairs, []) if not problems else ([], problems)


def split_learn_list(text: str, name: str = "features") -> tuple[list[tuple[str, tuple[int, int]]], list[str]]:
    """The items of a ``[a, b, ...]`` list value (each with its (start, end) in ``text``), and problems.

    One trailing empty item (a trailing comma) is ignored. ``name`` is the keyword, for the messages.
    """
    source = str(text)
    start, end = _stripped(source, (0, len(source)))
    example = "features = [IBS, RSI(C, 2)]" if name == "features" else f"{name} = [1, 0, -1]"
    if start == end or source[start] != "[":
        return [], [f"{name} must be a list in brackets, for example {example}"]
    parts, close, problem = _scan(source, start + 1, "]")
    if problem:
        return [], [f"the {name} list is not valid: {problem}"]
    if close != end - 1:
        return [], [f"{name} must be one list in brackets, with nothing after the closing ]"]
    spans, problem = _items(source, parts, "an empty feature" if name == "features" else f"an empty {name} entry")
    if problem:
        return [], [problem]
    return [(source[a:b], (a, b)) for a, b in spans], []


# --- values ---------------------------------------------------------------------------------------------------------


def _whole(value: Any) -> int | None:
    """A whole number (an int, or a float with no fraction); None for anything else, booleans included."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    number = float(value)
    return int(number) if math.isfinite(number) and number == int(number) else None


def _unquoted(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1].strip()
    return text


def _number(text: str, context: Mapping[str, Any]) -> tuple[Any, str | None]:
    """A number literal or a Parameters name (case-insensitive) from the static context, keyed by casefolded name."""
    if _NUMBER.fullmatch(text):
        value = float(text)
        return (int(value) if value == int(value) else value), None
    if _NAME.fullmatch(text):
        if text.casefold() in context:
            return context[text.casefold()], None
        return None, f"{text} is not a Parameters name"
    return None, "must be a number or a Parameters name (no formulas)"


def parse_sk(text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """``sk("module:Class", name = value, ...)`` as an sk spec ``{"sk": "module:Class", "params": {...}}``, or
    problems. Values are numbers (with a point or an exponent: a float, else an int), quoted text, true, false or None.
    Never imports; the trust check is ``learners.sk_problem``."""
    source = str(text)
    head = _SK_START.match(source)
    if head is None:
        return None, ['expected sk("module:Class", name = value, ...)']
    parts, close, problem = _scan(source, head.end(), ")")
    if problem:
        return None, [f"sk(...) is not valid: {problem}"]
    if source[close + 1:].strip():
        return None, ["sk(...) must be the whole model value"]
    spans, problem = _items(source, parts, "an empty argument")
    if problem:
        return None, [f"sk(...): {problem}"]
    if not spans or not _QUOTED.fullmatch(source[spans[0][0]:spans[0][1]]):
        return None, ['sk(...) needs a quoted "module:Class" first, for example sk("sklearn.linear_model:Lasso")']
    target = source[spans[0][0] + 1:spans[0][1] - 1].strip()
    params: dict[str, Any] = {}
    problems: list[str] = []
    for start, end in spans[1:]:
        argument = source[start:end]
        match = _KEYWORD.match(argument)
        if match is None:
            problems.append(f"sk(...) argument {_collapsed(argument)} has no name; write name = value")
            continue
        key, raw = match.group(1), argument[match.end():].strip()
        if key in params:
            problems.append(f"sk(...) parameter '{key}' is given more than once")
        elif _QUOTED.fullmatch(raw):
            params[key] = raw[1:-1]
        elif _SK_NUMBER.fullmatch(raw):
            params[key] = float(raw) if re.search(r"[.eE]", raw) else int(raw)
        elif raw.casefold() in ("true", "false"):
            params[key] = raw.casefold() == "true"
        elif raw.casefold() == "none":
            params[key] = None
        else:
            problems.append(f"sk(...) parameter {key} = {_collapsed(raw)}: must be a number, quoted text, true, false "
                            "or None")
    if problems:
        return None, problems
    return {"sk": target, "params": params}, []


def sk_text(spec: Mapping[str, Any]) -> str:
    """The ``sk("module:Class", name = value, ...)`` text of an sk spec; ``parse_sk`` reads it back."""
    def value(item: Any) -> str:
        if isinstance(item, bool):
            return "true" if item else "false"
        if item is None:
            return "None"
        if isinstance(item, str):
            return f"'{item}'" if '"' in item else f'"{item}"'
        return repr(item)

    params = "".join(f", {key} = {value(item)}" for key, item in spec["params"].items())
    return f'sk("{spec["sk"]}"{params})'


def _model_text(model: Any) -> str:
    return sk_text(model) if isinstance(model, Mapping) else str(model)


# --- the spec -------------------------------------------------------------------------------------------------------


def _formulas(where: str, name: str, values: Any, problems: list[str]) -> list[str]:
    """A non-empty list of formula texts with whitespace collapsed; problems are appended."""
    if isinstance(values, str) or not isinstance(values, (list, tuple)):
        problems.append(f"{where}: {name} must be a list of formula texts")
        return []
    if not values:
        problems.append(f"{where}: {name} needs at least one formula")
    bad = [item for item in values if not isinstance(item, str) or not item.strip()]
    if bad:
        problems.append(f"{where}: each of {name} must be non-empty formula text, not {bad[0]!r}")
        return []
    return [_collapsed(item) for item in values]


def _forward_problem(where: str, what: str, text: str) -> str | None:
    match = _FORWARD_CALL.search(_masked(text))
    if match is None:
        return None
    return (f"{where}: {what} ({text}) reads {match.group(1)}(...), which looks at future bars; FwdRet, FwdVol, "
            "Barrier, TradeWon and TradeRet are allowed only as the target")


def _model(where: str, model: Any, problems: list[str]) -> Any:
    """The model as a short name (casefolded) or an sk spec; problems are appended."""
    if isinstance(model, str) and _SK_START.match(model):
        spec, errors = parse_sk(model)
        problems.extend(f"{where}: model = {_collapsed(model)}: {error}" for error in errors)
        return spec
    if isinstance(model, Mapping):   # learners.sk_problem checks it when the target is known
        params = model.get("params", {})
        return {**model, "params": dict(params) if isinstance(params, Mapping) else params}
    model = model.strip().casefold() if isinstance(model, str) else model
    if model is not None and model not in MODELS:
        problems.append(f"{where}: model must be {', '.join(MODELS)} or sk(\"module:Class\", ...), not {model}")
    return model


def _build(alias: Any, target: Any, features: Any, model: Any, retrain: Any, window: Any, pool: Any, seed: Any,
           context: Mapping[str, Any] | None = None, target_text: Any = None,
           feature_texts: Any = None, *, rows: Any = None, rows_text: Any = None, recency: Any = None,
           monotone: Any = None, budget: Any = None, levels: Any = None,
           weights: Any = None) -> tuple[dict[str, Any] | None, list[str]]:
    """One spec from Python values, or problems naming the alias. Shared by the parser, ``Learn`` and
    ``learn_specs``."""
    where = f"Learn '{alias}'"
    problems: list[str] = []
    if not isinstance(alias, str) or not alias.strip():
        problems.append(f"{where}: the alias must be a non-empty name")
    texts = _formulas(where, "features", features, problems)
    authored = texts if feature_texts is None else _formulas(where, "feature_texts", feature_texts, problems)
    if authored and texts and len(authored) != len(texts):
        problems.append(f"{where}: feature_texts must have one text per feature")
    for index, feature in enumerate(texts, 1):
        problem = _forward_problem(where, f"feature {index}", feature)
        if problem:
            problems.append(problem)
    condition = shown_rows = None
    if rows is not None:
        if not isinstance(rows, str) or not rows.strip():
            problems.append(f"{where}: rows must be formula text, for example rows = C > MA(C, 200)")
        else:
            condition = _collapsed(rows)
            shown_rows = _collapsed(rows_text) if isinstance(rows_text, str) and rows_text.strip() else condition
            problem = _forward_problem(where, "rows", condition)
            if problem:
                problems.append(problem)
    model = _model(where, model, problems)
    pool = pool.strip().casefold() if isinstance(pool, str) else pool
    if pool is not None and pool not in POOLS:
        problems.append(f"{where}: pool must be all or symbol, not {pool}")
    weights = weights.strip().casefold() if isinstance(weights, str) else weights
    if weights is not None and weights not in WEIGHTS:
        problems.append(f"{where}: weights must be dates or unique, not {weights!r}")
    counts: dict[str, Any] = {}
    for name, value, least, kind in (
            ("retrain", retrain, 1, "Daily, Weekly, Monthly, Quarterly, Yearly or a positive whole number of bars"),
            ("window", window, 1, "a positive whole number of bars"),
            ("seed", seed, 0, "a whole number 0 or more")):
        if name == "retrain" and isinstance(value, str) and value.strip().casefold() in PERIOD_WORDS:
            counts[name] = value.strip().casefold()
            continue
        counts[name] = None if value is None else _whole(value)
        if value is not None and (counts[name] is None or counts[name] < least):
            problems.append(f"{where}: {name} must be {kind}, not {value}")
    if recency is not None and (isinstance(recency, bool) or not isinstance(recency, numbers.Real)
                                or not math.isfinite(float(recency)) or recency <= 0):
        problems.append(f"{where}: recency must be a half-life in bars, a number above 0, not {recency}")
    signs = None
    if monotone is not None:
        if isinstance(monotone, str) or not isinstance(monotone, (list, tuple)) or any(
                _whole(sign) not in (-1, 0, 1) for sign in monotone):
            problems.append(f"{where}: monotone must be a list of -1, 0 or +1, one per feature, for example "
                            f"monotone = [1, 0, -1], not {monotone}")
        else:
            signs = [_whole(sign) for sign in monotone]
            if texts and len(signs) != len(texts):
                problems.append(f"{where}: monotone has {len(signs)} entries for {len(texts)} features; give one "
                                "-1, 0 or +1 per feature")
    budget = budget.strip().casefold() if isinstance(budget, str) else budget
    if budget is not None:
        from photontest.learn.learners import check_budget

        try:
            check_budget(budget, model, signs)
        except ValueError as exc:
            problems.append(f"{where}: {exc}")
    canonical = formulas = None
    written = _collapsed(target) if isinstance(target, str) else ""
    if not written:
        problems.append(f"{where}: target must be formula text, for example target = FwdRet(5)")
    else:
        from photontest.learn.targets import parse_target

        try:
            parsed = parse_target(written, context)   # it matches Parameters names in any case
        except ValueError as exc:
            problems.append(f"{where}: target {written}: {exc}")
        else:
            canonical = parsed.canonical
            formulas = _levels(where, parsed, levels, problems)
            if model is None or isinstance(model, Mapping) or model in MODELS:   # installed: a run check
                from photontest.learn.learners import check_kind

                try:
                    check_kind(model or "trees", parsed.binary, signs)
                except ValueError as exc:
                    problems.append(f"{where}: {exc}")
    if problems:
        return None, problems
    shown = _collapsed(target_text) if isinstance(target_text, str) and target_text.strip() else written
    spec = {"alias": alias, "target": canonical, "target_text": shown, "features": texts,
            "feature_texts": authored, "model": model, "retrain": counts["retrain"], "window": counts["window"],
            "pool": pool, "seed": counts["seed"]}
    # The phase 4 settings appear only when set, so a spec without them is what earlier versions made.
    if condition is not None:
        spec.update(rows=condition, rows_text=shown_rows)
    if recency is not None:
        spec["recency"] = _whole(recency) if _whole(recency) is not None else float(recency)
    if signs is not None:
        spec["monotone"] = signs
    if budget is not None and budget != "fast":
        spec["budget"] = budget
    if formulas:
        spec["levels"] = formulas
    if weights == "unique":
        spec["weights"] = weights
    return spec, []


def _levels(where: str, target: Any, levels: Any, problems: list[str]) -> dict[str, str] | None:
    """{"up": text, "down": text} for a Barrier's formula levels (only those), or None; problems are appended.

    ``levels`` (a rebuilt spec's) replaces the target's own texts: the RTS importer stores them as engine text.
    """
    written = {name: text for name, text in zip(("up", "down"), target.levels or ()) if text}
    if levels is not None:
        if not isinstance(levels, Mapping) or set(levels) != set(written) or not all(
                isinstance(text, str) and text.strip() for text in levels.values()):
            problems.append(f"{where}: levels must give formula text for exactly the target's formula levels "
                            f"({', '.join(written) or 'none'}), not {levels!r}")
            return None
        written = {name: _collapsed(levels[name]) for name in written}
    for name, text in written.items():
        problem = _forward_problem(where, f"level {name}", text)
        if problem:
            problems.append(problem)
    return written or None


def parse_learn_item(alias: str, text: str, static_context: Mapping[str, Any] | None = None,
                     namespace: str = "") -> tuple[dict[str, Any] | None, list[str]]:
    """Parse the value of a ``Name: Learn(...)`` Data item into a spec, or problems naming the alias. Never fits.

    ``retrain``, ``window`` and ``seed`` take a number or a Parameters name from ``static_context`` (matched
    case-insensitively), and ``retrain`` also a period word. ``namespace`` is the item's Include Namespace: it is
    stripped from keyword names only, never from a value. The alias name rules are not checked here
    (``photontest.columns.column_alias_problems``), and neither are Ensemble axes, which need the script.
    """
    alias = str(alias)
    where = f"Learn '{alias}'"
    pairs, problems = split_learn_call(text)
    if problems:
        return None, [f"{where}: {problem}" for problem in problems]
    prefix = f"{namespace.casefold()}." if namespace else ""
    values: dict[str, str] = {}
    given: set[str] = set()
    errors: list[str] = []
    for keyword, value, _ in pairs:
        if prefix and keyword.startswith(prefix):
            keyword = keyword[len(prefix):]
        if keyword not in LEARN_KEYWORDS:
            errors.append(f"{where}: unknown keyword '{keyword}'; Learn takes {', '.join(LEARN_KEYWORDS)}")
        elif keyword in given:
            errors.append(f"{where}: keyword '{keyword}' is given more than once")
        elif not value:
            errors.append(f"{where}: {keyword} has no value")
        else:
            values[keyword] = value
        given.add(keyword)
    for keyword in ("target", "features"):
        if keyword not in given:
            errors.append(f"{where}: Learn needs {keyword} = ..., for example "
                          "Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)])")
    if any(_ENSEMBLE_CALL.search(_masked(value)) for value in values.values()):
        errors.append(f"{where}: Ensemble(...) cannot be used inside Learn(...); give one value or a Parameters "
                      "name")
    context = {str(key).casefold(): value for key, value in (static_context or {}).items()}
    settings: dict[str, Any] = {}
    for keyword in ("model", "pool", "budget", "weights"):
        if keyword in values:
            settings[keyword] = _unquoted(values[keyword])
    if "rows" in values:
        settings["rows"] = values["rows"]
    for keyword in ("retrain", "window", "seed", "recency"):
        if keyword not in values:
            continue
        raw = _unquoted(values[keyword]) if keyword == "retrain" else values[keyword]
        if keyword == "retrain" and raw.casefold() in PERIOD_WORDS:
            settings[keyword] = raw
            continue
        number, problem = _number(raw, context)
        if problem:
            words = "; retrain also takes Daily, Weekly, Monthly, Quarterly or Yearly" if keyword == "retrain" else ""
            errors.append(f"{where}: {keyword} = {values[keyword]}: {problem}{words}")
        else:
            settings[keyword] = number
    features: list[str] = []
    if "features" in values:
        items, problems = split_learn_list(values["features"])
        errors.extend(f"{where}: {problem}" for problem in problems)
        features = [item for item, _ in items]
        if not problems and not features:
            errors.append(f"{where}: features needs at least one formula")
    if "monotone" in values:
        items, problems = split_learn_list(values["monotone"], "monotone")
        errors.extend(f"{where}: {problem}" for problem in problems)
        signs = []
        for item, _ in items:
            number, problem = _number(item, context)
            if problem:
                errors.append(f"{where}: monotone entry {item}: {problem}")
            signs.append(number)
        settings["monotone"] = signs
    if errors:
        return None, errors
    return _build(alias, values["target"], features, settings.get("model"), settings.get("retrain"),
                  settings.get("window"), settings.get("pool"), settings.get("seed"), context,
                  rows=settings.get("rows"), recency=settings.get("recency"), monotone=settings.get("monotone"),
                  budget=settings.get("budget"), weights=settings.get("weights"))


def Learn(target: str, features: Any, *, alias: str, model: Any = None, retrain: Any = None,
          window: int | None = None, pool: str | None = None, seed: int | None = None, rows: str | None = None,
          recency: float | None = None, monotone: Any = None, budget: str | None = None,
          weights: str | None = None) -> dict[str, Any]:
    """Python API: a Learn spec to put in ``options["learn"]`` (a list).

    ``target``, ``features`` and ``rows`` are formula texts (``features`` one text or a list); the formulas use the
    Python API's formula syntax. ``alias`` is the name strategies and formulas read. ``model`` is a short name,
    ``'sk("module:Class", name = value)'`` text or ``{"sk": "module:Class", "params": {...}}``. Settings left as None
    take the documented defaults when the run resolves them. ``budget`` (fast, normal or thorough) searches learners
    and settings inside each training window. ``weights`` (dates or unique) sets how training cells are weighted.
    Raises ValueError naming the alias. Never fits and never imports a
    learner library.
    """
    features = [features] if isinstance(features, str) else features
    spec, problems = _build(alias, target, features, model, retrain, window, pool, seed, rows=rows, recency=recency,
                            monotone=monotone, budget=budget, weights=weights)
    if not problems:
        from photontest.columns import column_alias_problems

        problems = [f"Learn '{alias}': {problem}" for problem in column_alias_problems(alias)]
    if problems:
        raise ValueError("; ".join(problems))
    return spec


# --- options --------------------------------------------------------------------------------------------------------


def _option_items(options: Mapping[str, Any] | None) -> list[Any]:
    value = (options or {}).get("learn")
    if value is None or (isinstance(value, (list, tuple, str)) and not value):
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def learn_specs(options: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The validated Learn specs of a run's options (empty when there are none).

    Raises ValueError naming each bad item. Checks the target and that ridge or logistic suits it; whether LightGBM
    is installed for ``model = trees`` is left to the run (``learners.check_learner``), so check-only paths can warn.
    """
    specs: list[dict[str, Any]] = []
    problems: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(_option_items(options), 1):
        if not isinstance(item, Mapping):
            problems.append(f"options learn item {index} must be a pt.Learn(...) spec, not {type(item).__name__}")
            continue
        alias = item.get("alias")
        unknown = sorted(str(key) for key in item if key not in _SPEC_KEYS)
        if unknown:
            problems.append(f"Learn '{alias}': unknown spec keys {', '.join(unknown)}; a spec has "
                            f"{', '.join(_SPEC_KEYS)}")
            continue
        spec, errors = _build(alias, item.get("target"), item.get("features"), item.get("model"),
                              item.get("retrain"), item.get("window"), item.get("pool"), item.get("seed"),
                              target_text=item.get("target_text"), feature_texts=item.get("feature_texts"),
                              rows=item.get("rows"), rows_text=item.get("rows_text"), recency=item.get("recency"),
                              monotone=item.get("monotone"), budget=item.get("budget"), levels=item.get("levels"),
                              weights=item.get("weights"))
        problems.extend(errors)
        if spec is not None:
            if alias.casefold() in seen:
                problems.append(f"Learn '{alias}': two Learn items have this name")
            seen.add(alias.casefold())
            specs.append(spec)
    if problems:
        raise ValueError("; ".join(problems))
    return specs


def learn_aliases(options: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Aliases of the Learn items in a run's options, in order. Never imports learner code and never raises.

    Every item gives one entry ("" when it has no readable alias), so the result is empty only when there is no
    Learn item at all.
    """
    return tuple(str(item.get("alias") or "") if isinstance(item, Mapping) else ""
                 for item in _option_items(options))


# --- defaults and the pinned line -----------------------------------------------------------------------------------


def resolve_settings(spec: Mapping[str, Any], *, intraday: bool, trading_days_per_year: float,
                     bars_per_session: float) -> dict[str, Any]:
    """Every setting resolved, defaults filled (model trees, retrain Monthly daily / Weekly intraday, window in bars,
    pool all, seed 1, min_history_bars = min(window, 3 years daily / 6 months intraday)). With a ``budget`` and no
    model, ``model`` stays None: the search tries the budget's ladder.

    A year of bars is ``trading_days_per_year`` on daily bars and ``trading_days_per_year * bars_per_session``
    intraday. The default window is 10 years daily and 2 years intraday.
    """
    year = float(trading_days_per_year) * (float(bars_per_session) if intraday else 1.0)
    if not math.isfinite(year) or year <= 0:
        raise ValueError(f"Learn: a year of bars must be positive, not {year!r} (trading_days_per_year "
                         f"{trading_days_per_year!r}, bars_per_session {bars_per_session!r})")
    window = spec.get("window")
    window = max(1, round((2 if intraday else 10) * year)) if window is None else int(window)
    first = max(1, round((0.5 if intraday else 3) * year))
    features = list(spec.get("features") or [])
    resolved = {key: spec.get(key) for key in _SPEC_KEYS}
    resolved.update({
        "target_text": spec.get("target_text") or spec.get("target"),
        "features": features,
        "feature_texts": list(spec.get("feature_texts") or features),
        "rows_text": spec.get("rows_text") or spec.get("rows"),
        "model": spec.get("model") or (None if spec.get("budget") else "trees"),
        "retrain": spec.get("retrain") or ("weekly" if intraday else "monthly"),
        "window": window,
        "pool": spec.get("pool") or "all",
        "seed": 1 if spec.get("seed") is None else int(spec["seed"]),
        "min_history_bars": min(window, first),
    })
    return resolved


def pinned_line(resolved: Mapping[str, Any]) -> str:
    """``Learn(target = ..., features = [...], rows = ..., model = ..., budget = ..., retrain = ..., window = N,
    pool = ..., seed = N, weights = unique, recency = N, monotone = [...])``.

    The target is the canonical text and the features and rows are the texts as written, so the line parses back
    (``parse_learn_item``) to the same settings. A setting that is None is left out, so ``rows``, ``budget``,
    ``weights``, ``recency`` and ``monotone`` show only when set (and ``model`` with a budget only when it was given).
    """
    features = resolved.get("feature_texts") or resolved.get("features") or []
    parts = [f"target = {resolved.get('target')}", f"features = [{', '.join(features)}]"]
    rows = resolved.get("rows_text") or resolved.get("rows")
    if rows:
        parts.append(f"rows = {rows}")
    for key in ("model", "budget", "retrain", "window", "pool", "seed", "weights", "recency", "monotone"):
        value = resolved.get(key)
        if key == "model" and value is not None:
            value = _model_text(value)
        elif key == "monotone" and value is not None:
            value = f"[{', '.join(str(int(sign)) for sign in value)}]"
        if value is not None:
            parts.append(f"{key} = {value.capitalize() if key == 'retrain' and isinstance(value, str) else value}")
    return f"Learn({', '.join(parts)})"
