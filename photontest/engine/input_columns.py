"""Input columns a run can read, so unread columns never become date x symbol matrices.

A column is kept when its name (case-insensitive) is an identifier anywhere in the run's
strategies, options or frame attributes, or is spelled as a string literal anywhere in the
engine's own source (fixed names the engine, RealTest helpers and live code read, such as
``is_in_universe``, dividend aliases, ``Extra`` or ``VolRank_full``). Both scans over-include on
purpose: a kept column costs memory, a dropped one could switch a feature off. Runs whose code
can read arbitrary columns (Python strategy hooks, feature providers) keep every column.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_QUOTED_IDENTIFIER = re.compile(r"""["']([A-Za-z_][A-Za-z_0-9]*)["']""")
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_PACKAGES = ("photontest", "photontest_live")


@lru_cache(maxsize=1)
def engine_spelled_names() -> frozenset[str]:
    """Every quoted identifier in the engine and live sources, casefolded (about 0.05 s once)."""
    names: set[str] = set()
    for package in _SOURCE_PACKAGES:
        root = _PACKAGE_ROOT / package
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            names.update(name.casefold() for name in _QUOTED_IDENTIFIER.findall(path.read_text(encoding="utf-8")))
    return frozenset(names)


@lru_cache(maxsize=1)
def formula_words() -> frozenset[str]:
    """The words of formulas, RealTest's included: a known word outside them is only spelled somewhere, as a column that some data have."""
    from photontest.app_services.services.expression_validator import AGGREGATE_FUNCTIONS, CALENDAR_IDENTIFIERS, VALID_FUNCTIONS
    from photontest.engine.indicator_registry import INDICATOR_REGISTRY
    from photontest.expr_parser import _FUNC_SYNONYMS
    from photontest.rts_import import _RTS_RESERVED_ITEM_NAMES

    return _RTS_RESERVED_ITEM_NAMES | {str(name).casefold() for words in (
        CALENDAR_IDENTIFIERS, VALID_FUNCTIONS, AGGREGATE_FUNCTIONS, INDICATOR_REGISTRY, _FUNC_SYNONYMS, _FUNC_SYNONYMS.values()) for name in words}


def known_word(name: str, words: frozenset[str] | None = None) -> bool:
    """Whether an engine may read this word in a formula. It reads a word that the source spells, one of RealTest's words, or one
    built from a pattern, so "no" is certain. "Yes" is not: the word may work in other places only, and then the run says so.
    With ``words`` only these count in place of what the source spells."""
    from photontest.dsl_field_contract import is_runtime_identifier
    from photontest.engine.indicator_registry import indicator_name_to_request

    folded = name.casefold().lstrip("?@$")
    return (folded in (formula_words() if words is None else words) or words is None and folded in engine_spelled_names()
            or folded.startswith(("_", "rt_", "stat_", "s.", "t.", "ta."))
            or is_runtime_identifier(folded) or indicator_name_to_request(folded) is not None)


def _text_tokens(value: Any, out: set[str], seen: set[int]) -> None:
    if isinstance(value, str):
        out.update(token.casefold() for token in _IDENTIFIER.findall(value))
    elif isinstance(value, Mapping):
        if id(value) in seen:
            return
        seen.add(id(value))
        for key, item in value.items():
            _text_tokens(key, out, seen)
            _text_tokens(item, out, seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        if id(value) in seen:
            return
        seen.add(id(value))
        for item in value:
            _text_tokens(item, out, seen)
    elif hasattr(value, "__dataclass_fields__") and not isinstance(value, type):
        if id(value) in seen:
            return
        seen.add(id(value))
        for name in value.__dataclass_fields__:
            _text_tokens(getattr(value, name, None), out, seen)


def required_input_columns(
    strategies: Iterable[Any], options: Mapping[str, Any] | None, frame: Any,
) -> list[str] | None:
    """The frame's non-OHLCV columns the run can read, or None to keep every column."""
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.feature_providers import normalize_feature_provider_specs

    strategies = list(strategies)
    options = dict(options or {})
    # Python hooks (on_bar, compile_targets, ...) live on subclasses and read any matrix.
    if not strategies or any(type(strategy) is not AdvancedStrategy for strategy in strategies):
        return None
    if normalize_feature_provider_specs(options):
        return None
    tokens: set[str] = set()
    seen: set[int] = set()
    for strategy in strategies:
        _text_tokens(strategy, tokens, seen)
    _text_tokens(options, tokens, seen)
    _text_tokens(dict(getattr(frame, "attrs", {}) or {}), tokens, seen)
    if options.get("min_order"):
        # MinOrder: specs reads its specs columns in the engine, named in no formula.
        from photontest.data_sources.datasets import MIN_ORDER_COLUMNS
        tokens.update(MIN_ORDER_COLUMNS)
    spelled = engine_spelled_names()
    core = {"O", "H", "L", "C", "V"}
    return [
        str(column) for column in frame.columns
        if column not in core and (str(column).casefold() in tokens or str(column).casefold() in spelled)
    ]
