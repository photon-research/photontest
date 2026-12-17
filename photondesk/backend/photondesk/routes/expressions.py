# backend/photondesk/routes/expressions.py
"""Expression reference and validation endpoints."""
from fastapi import APIRouter
from pydantic import BaseModel

try:
    from photontest.app_services.services.expression_validator import ExpressionValidator
except ImportError:
    ExpressionValidator = None  # type: ignore[assignment,misc]

try:
    from photontest.app_services.services.expression_validator import get_expression_completions
except ImportError:
    get_expression_completions = None  # type: ignore[assignment]

try:
    from photontest.app_services.domain.indicator_catalog import INDICATOR_CATALOG
except ImportError:
    INDICATOR_CATALOG = None  # type: ignore[assignment]

router = APIRouter(prefix="/api/expressions", tags=["expressions"])

VARIABLES = [
    {"name": "O", "description": "Open price", "category": "price"},
    {"name": "H", "description": "High price", "category": "price"},
    {"name": "L", "description": "Low price", "category": "price"},
    {"name": "C", "description": "Close price", "category": "price"},
    {"name": "V", "description": "Volume", "category": "price"},
    {"name": "bars_held", "description": "Bars since entry", "category": "position"},
    {"name": "fill_price", "description": "Entry fill price", "category": "position"},
    {"name": "is_exit", "description": "True during exit evaluation", "category": "position"},
    {"name": "BarNum", "description": "Current bar number", "category": "bar_context"},
    {"name": "EndOfDay", "description": "True on last bar of day", "category": "bar_context"},
]

FUNCTIONS = [
    {"name": "MA", "args": "(period) or (series, period)", "description": "Moving Average"},
    {"name": "EMA", "args": "(period) or (series, period)", "description": "Exponential MA"},
    {"name": "SMA", "args": "(period) or (series, period)", "description": "Simple MA"},
    {"name": "RSI", "args": "(period)", "description": "Relative Strength Index"},
    {"name": "ATR", "args": "(period)", "description": "Average True Range"},
    {"name": "ROC", "args": "(period)", "description": "Rate of Change"},
    {"name": "ADX", "args": "(period)", "description": "Average Directional Index"},
    {"name": "MACD", "args": "(fast, slow)", "description": "MACD line"},
    {"name": "Highest", "args": "(series, period)", "description": "Highest value"},
    {"name": "Lowest", "args": "(series, period)", "description": "Lowest value"},
    {"name": "BBTOP", "args": "(period, mult)", "description": "Bollinger top band"},
    {"name": "BBBOT", "args": "(period, mult)", "description": "Bollinger bottom band"},
    {"name": "VWMA", "args": "(period)", "description": "Volume-Weighted MA"},
    {"name": "Cross", "args": "(a, b)", "description": "Crossover detection"},
    {"name": "CountTrue", "args": "(cond, n)", "description": "Count true in last n bars"},
    {"name": "IF", "args": "(cond, true_val, false_val)", "description": "Conditional (vectorized)"},
]

INDICATORS = [
    {"pattern": "ma_N", "example": "ma_20", "description": "Moving Average (period N)"},
    {"pattern": "ema_N", "example": "ema_12", "description": "Exponential MA"},
    {"pattern": "rsi_N", "example": "rsi_14", "description": "RSI"},
    {"pattern": "atr_N", "example": "atr_14", "description": "ATR"},
    {"pattern": "roc_N", "example": "roc_5", "description": "Rate of Change"},
    {"pattern": "adx_N", "example": "adx_14", "description": "ADX"},
    {"pattern": "macd_F_S", "example": "macd_12_26", "description": "MACD line"},
    {"pattern": "bbtop_N_K", "example": "bbtop_20_2", "description": "Bollinger top band"},
    {"pattern": "bbbot_N_K", "example": "bbbot_20_2", "description": "Bollinger bottom band"},
    {"pattern": "highest_X_N", "example": "highest_H_20", "description": "Highest of series X, N bars"},
    {"pattern": "lowest_X_N", "example": "lowest_L_20", "description": "Lowest of series X, N bars"},
    {"pattern": "ma_volume_N", "example": "ma_volume_20", "description": "Volume MA"},
    {"pattern": "obv_N", "example": "obv_10", "description": "On-Balance Volume"},
]

OPERATORS = [">", "<", ">=", "<=", "==", "!=", "&", "|", "+", "-", "*", "/", "%", "**"]


@router.get("/reference")
def expression_reference():
    """Return full expression reference for the frontend.

    ``catalog`` is the richer per-indicator reference (syntax, parameters, worked
    example, return type) shared with any other surface that documents the DSL. It is
    additive: ``functions`` and ``indicators`` keep their existing meanings, since
    ``indicators`` lists precomputed column-name *patterns* (``ma_20``) rather than
    callable documentation, and the frontend consumes both.
    """
    catalog = []
    if INDICATOR_CATALOG is not None:
        catalog = [
            {
                "name": entry.name,
                "category": entry.category,
                "description": entry.description,
                "syntax": entry.syntax,
                "parameters": list(entry.parameters),
                "example": entry.example,
                "returns": entry.returns,
            }
            for entry in INDICATOR_CATALOG
        ]

    return {
        "variables": VARIABLES,
        "functions": FUNCTIONS,
        "indicators": INDICATORS,
        "operators": OPERATORS,
        "catalog": catalog,
    }


class ValidateRequest(BaseModel):
    expression: str


@router.post("/validate")
def validate_expression(body: ValidateRequest):
    """Validate a PhotonTest expression."""
    expr = body.expression.strip()
    if not expr:
        return {"valid": True, "errors": [], "warnings": []}

    errors = []
    warnings = []

    # Basic syntax checks - balanced parentheses
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth < 0:
            errors.append({"message": "Unmatched closing parenthesis", "severity": "error"})
            break
    if depth > 0:
        errors.append({"message": "Unmatched opening parenthesis", "severity": "error"})

    # Try photontest validator if available
    if ExpressionValidator is not None:
        validator = ExpressionValidator()
        result = validator.validate(expr)
        if not result.valid:
            errors = []
            for e in result.errors:
                entry = {"message": e.message, "severity": e.severity.value}
                if getattr(e, "start", None) is not None:
                    entry["start"] = e.start
                if getattr(e, "end", None) is not None:
                    entry["end"] = e.end
                if getattr(e, "suggestion", None):
                    entry["suggestion"] = e.suggestion
                errors.append(entry)
        warnings = []
        for w in result.warnings:
            entry = {"message": w.message, "severity": w.severity.value}
            if getattr(w, "suggestion", None):
                entry["suggestion"] = w.suggestion
            warnings.append(entry)

    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}


@router.get("/completions")
def expression_completions(prefix: str = "", context: str = ""):
    """Return expression completions for the given prefix."""
    if get_expression_completions is not None:
        try:
            raw = get_expression_completions(prefix, context=context)
            return [
                {
                    "label": c.get("label", ""),
                    "detail": c.get("detail", ""),
                    "insert_text": c.get("insertText", c.get("label", "")),
                    "kind": c.get("kind", "variable"),
                }
                for c in raw
            ]
        except Exception:
            pass

    # Fallback: static completions from reference data
    results = []
    lp = prefix.lower()
    for v in VARIABLES:
        if not prefix or v["name"].lower().startswith(lp):
            results.append({"label": v["name"], "detail": v["description"], "insert_text": v["name"], "kind": "variable"})
    for f in FUNCTIONS:
        if not prefix or f["name"].lower().startswith(lp):
            results.append({"label": f["name"], "detail": f["args"], "insert_text": f["name"], "kind": "function"})
    for ind in INDICATORS:
        if not prefix or ind["example"].lower().startswith(lp):
            results.append({"label": ind["example"], "detail": ind["description"], "insert_text": ind["example"], "kind": "variable"})
    return results
