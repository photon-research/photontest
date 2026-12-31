"""Freeze the small arithmetic template used by fill-driven exits."""

from __future__ import annotations

import ast
import math
from functools import lru_cache
from numbers import Real
from typing import Optional


# rt_min/rt_max: the engine's spellings of min/max (frozen inputs are always finite).
_FUNCTIONS = frozenset({"min", "max", "abs", "rt_min", "rt_max"})
FILL_PRICE_NAMES = frozenset({"fill_price", "fillprice"})
_CLOSE_MARKS = frozenset(
    {"close_high_since_entry", "closehighsinceentry", "close_low_since_entry", "closelowsinceentry"}
)
_LIFECYCLE_INPUTS = frozenset({"bars_held", "barssinceentry", "days_in_trade", "time_in_trade"}) | _CLOSE_MARKS
# The since-entry high and low and their aliases (driver_runtime.py, rust_core ir.rs): both cores
# start them at the entry's FillPrice (driver _reset_trailing_watermarks; engine.rs open), so at
# the fill they are the fill price. Later bars move them, and the engine re-prices the resting stop.
_ENTRY_MARKS = frozenset(
    {
        "high_since_entry", "highsinceentry", "highest_since_entry", "highestsinceentry",
        "trailing_high", "trailinghigh", "trail_high", "trailhigh",
        "low_since_entry", "lowsinceentry", "lowest_since_entry", "lowestsinceentry",
        "trailing_low", "trailinglow", "trail_low", "traillow",
    }
)
_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Call,
)


class ExitTemplateInputError(ValueError):
    def __init__(self, strategy_name: str, missing: list[str]):
        self.strategy_name = strategy_name
        self.missing = list(missing)
        super().__init__(
            f"exit template for {strategy_name!r} is missing frozen inputs: "
            + ", ".join(self.missing)
        )


class _DecisionBarRead(ast.NodeTransformer):
    """``X[bars_held]`` -> ``X``: on the entry bar the engine prices the exit at the decision
    bar with no bars held yet, so the read is the decision bar's ``X``. Any other subscript
    stays and is refused."""

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        index = node.slice
        if (isinstance(node.value, ast.Name) and isinstance(index, ast.Name)
                and index.id.lower() == "bars_held"
                and node.value.id.lower() not in _ENTRY_MARKS):  # a running value: the engine has no series of it
            return ast.copy_location(ast.Name(id=node.value.id, ctx=ast.Load()), node)
        return self.generic_visit(node)


class _EntryMarkRead(ast.NodeTransformer):
    """A since-entry high or low -> ``fill_price``: its value at the fill (``_ENTRY_MARKS``)."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id.lower() in _ENTRY_MARKS:
            return ast.copy_location(ast.Name(id="fill_price", ctx=ast.Load()), node)
        return node


def fill_time_expression(expression: str) -> str:
    """The exit expression as it is frozen at the fill (``X[bars_held]`` read as ``X``, a
    since-entry high or low read as the fill price)."""
    text = str(expression).strip()
    if "[" not in text and not _names(text, _ENTRY_MARKS):
        return text
    tree = _EntryMarkRead().visit(_DecisionBarRead().visit(ast.parse(text, mode="eval")))
    return ast.unparse(ast.fix_missing_locations(tree))


def _reads_fill_price(expression: str) -> bool:
    """Does ``expression`` name the fill price, which exists only once the entry has filled?"""
    try:
        tree = ast.parse(fill_time_expression(str(expression)), mode="eval")
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, ast.Name) and node.id.lower() in FILL_PRICE_NAMES
               for node in ast.walk(tree))


def _reads_lifecycle(expression: str) -> bool:
    """Does ``expression`` name a lifecycle input no template can carry (``X[bars_held]`` is not one)?"""
    try:
        return _names(fill_time_expression(str(expression)), _LIFECYCLE_INPUTS)
    except (SyntaxError, ValueError):
        return False


def _names(expression: str, wanted) -> bool:
    """Does ``expression`` name one of ``wanted``?"""
    try:
        tree = ast.parse(str(expression), mode="eval")
    except SyntaxError:
        return False
    return any(isinstance(node, ast.Name) and node.id.lower() in wanted for node in ast.walk(tree))


def reads_since_entry_marks(expression) -> bool:
    """Does ``expression`` read a since-entry high or low (close ones included), a level that trails?"""
    return _names(str(expression or ""), _ENTRY_MARKS | _CLOSE_MARKS)


def fill_time_library(library=None) -> dict[str, str]:
    """The run's Library items that price from the fill: lower-cased name -> text.

    An item names the fill price itself, or reaches it through another such item. Either way it has
    no decision-bar value to freeze, by construction, so its text goes into the exit expression
    (:func:`expand_fill_time_library`) and only the names that text brings in are frozen. So does an
    item that names another lifecycle input, which is then refused by name. Any other item is a
    decision-bar value, read as before.
    """
    texts = tuple(sorted((str(name).lower(), str(text).strip())
                         for name, text in dict(library or {}).items() if str(text or "").strip()))
    return dict(_fill_time_library(texts))


@lru_cache(maxsize=32)
def _fill_time_library(texts: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    """The classification itself, kept for the run's Library: every exit of every entry reads it."""
    items = {name: text for name, text in texts if _reads_fill_price(text) or _reads_lifecycle(text)}
    while True:
        through = {name: text for name, text in texts
                   if name not in items and _names(text, items.keys())}
        if not through:              # a fixpoint, reached in at most one round per item
            return tuple(sorted(items.items()))
        items.update(through)


class _LibraryPrice(ast.NodeTransformer):
    def __init__(self, items: dict[str, str]):
        self.items = items
        self.changed = False

    def visit_Name(self, node: ast.Name) -> ast.AST:
        text = self.items.get(node.id.lower())
        if text is None:
            return node
        self.changed = True
        return ast.copy_location(ast.parse(str(text), mode="eval").body, node)


def expand_fill_time_library(expression: str, library=None) -> str:
    """``expression`` with every fill-time Library name replaced by that item's own text."""
    text = str(expression).strip()
    items = fill_time_library(library)
    if not text or not items:
        return text
    for _ in range(len(items) + 1):  # one round per item resolves any chain; more means a cycle
        substitute = _LibraryPrice(items)
        tree = substitute.visit(ast.parse(text, mode="eval"))
        if not substitute.changed:
            return text
        text = ast.unparse(ast.fix_missing_locations(tree))
    raise ValueError(f"a fill-time Library price names itself: {expression!r}")


def exit_expression_identifiers(expression: str, library=None) -> frozenset[str]:
    # The item's text goes in before the ``X[bars_held]`` read: a fill-time item under a subscript
    # then stays a subscript and is refused, as the engine's own exit level refuses it
    # (engine/driver.py:12717 -> expr_eval.py:1332 get_offset: "Unknown variable 'fill_price'").
    tree = ast.parse(fill_time_expression(expand_fill_time_library(expression, library)), mode="eval")
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, _NODES):
            raise ValueError(f"unsupported exit price expression: {expression!r}")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS
        ):
            raise ValueError(f"unsupported exit price function: {expression!r}")
        if isinstance(node, ast.Name) and node.id not in _FUNCTIONS:
            names.add(node.id)
    names = {name for name in names if name.lower() not in FILL_PRICE_NAMES}
    return frozenset(names)


def _field(strategy: object, name: str) -> object:
    if isinstance(strategy, dict):
        return strategy.get(name)
    return getattr(strategy, name, None)


def target_quantity_field(strategy: object) -> str | None:
    """W2-0b: the field that sizes the exit limit to a part of the position (``exit_limit_qty``, else
    ``exit_qty``), None for a whole target (no field, or a constant of 1 or more, as the engine caps it)."""
    if not str(_field(strategy, "exit_limit") or "").strip():
        return None
    name = "exit_limit_qty" if str(_field(strategy, "exit_limit_qty") or "").strip() else "exit_qty"
    text = str(_field(strategy, name) or "").strip()
    if not text:
        return None
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return name
    whole = not isinstance(value, bool) and isinstance(value, (int, float)) and value >= 1.0
    return None if whole else name


def _template_fields(strategy: object) -> tuple[str, ...]:
    """The fields a fill-time template freezes: both exit prices and a scale-out target's quantity."""
    quantity = target_quantity_field(strategy)
    return ("exit_stop", "exit_limit") + ((quantity,) if quantity else ())


def one_shot_exit_error(strategy: object, library=None) -> str | None:
    """Return why an exit-price formula cannot be frozen once at parent fill."""
    for field_name in _template_fields(strategy):
        expression = str(_field(strategy, field_name) or "").strip()
        if not expression:
            continue
        try:
            identifiers = exit_expression_identifiers(expression, library)
        except (SyntaxError, ValueError) as exc:
            return f"{field_name} is not a supported one-shot price: {exc}"
        lifecycle = sorted(
            name for name in identifiers if name.lower() in _LIFECYCLE_INPUTS
        )
        if lifecycle:
            return (
                f"{field_name} depends on unsupported lifecycle input: "
                + ", ".join(lifecycle)
            )
    return None


def exit_template_required_inputs(strategy: object, library=None) -> frozenset[str]:
    required: set[str] = set()
    for attr in _template_fields(strategy):
        expression = str(_field(strategy, attr) or "").strip()
        if expression:
            required |= exit_expression_identifiers(expression, library)
    return frozenset(required)


def _freeze_json_scalars(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            return None
        return (
            int(value)
            if isinstance(value, int) and not isinstance(value, bool)
            else number
        )
    if isinstance(value, dict):
        frozen = {
            str(key): item
            for key, raw in sorted(value.items(), key=lambda pair: str(pair[0]))
            if not str(key).startswith("__")
            and (item := _freeze_json_scalars(raw)) is not None
        }
        return frozen or None
    if isinstance(value, (list, tuple)):
        frozen = [
            item for raw in value if (item := _freeze_json_scalars(raw)) is not None
        ]
        return frozen or None
    return None


def build_exit_template(
    strategy: object,
    *,
    side: str,
    decision_inputs: Optional[dict] = None,
    library=None,
) -> Optional[dict]:
    """The frozen fill-time template of an entry. A scale-out target (W2-0b) also freezes its quantity formula
    (``exit_target_qty``, a fraction of the position). Levels and quantity read the actual fill, as in the engines."""
    exit_stop = str(_field(strategy, "exit_stop") or "").strip()
    exit_target = str(_field(strategy, "exit_limit") or "").strip()
    if not exit_stop and not exit_target:
        return None
    one_shot_error = one_shot_exit_error(strategy, library)
    if one_shot_error is not None:
        raise ValueError(one_shot_error)
    exit_stop = fill_time_expression(expand_fill_time_library(exit_stop, library)) if exit_stop else ""
    exit_target = fill_time_expression(expand_fill_time_library(exit_target, library)) if exit_target else ""
    frozen_inputs = _freeze_json_scalars(dict(decision_inputs or {})) or {}
    missing = sorted(
        name
        for name in exit_template_required_inputs(strategy, library)
        if not isinstance(frozen_inputs.get(name), (int, float))
        or isinstance(frozen_inputs.get(name), bool)
    )
    if missing:
        raise ExitTemplateInputError(str(_field(strategy, "name") or ""), missing)
    template = {
        "version": 1,
        "strategy_name": str(_field(strategy, "name") or "").strip(),
        "entry_side": str(side or "").strip().lower(),
        "exit_stop": exit_stop or None,
        "exit_target": exit_target or None,
        "frozen_inputs": frozen_inputs,
    }
    quantity = target_quantity_field(strategy)
    if quantity:
        template["exit_target_qty"] = fill_time_expression(
            expand_fill_time_library(str(_field(strategy, quantity)), library))
    return template
