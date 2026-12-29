"""Cost ladder: rerun one strategy set at zero, normal and multiplied costs.

Each multiplier scales every engine cost option (fee and commission rates, fixed commission,
slippage bps and slippage/impact coefficients) and every cost set on a strategy itself
(``slippage`` and the route slips, the ``commission`` formula and the commission scalars, which
override the engine options); 0 zeroes them all and 1 is the plain run. Strategies are copied,
never changed. A Python strategy with its own slippage hook is refused: the hook is code that
cannot be scaled across the worker boundary.
``run_cost_ladder`` takes Python and protocol strategies only; ``stress_script_costs`` does the same to an imported
``.rts`` script (``photontest robust``). Carry items are not trading costs and are not scaled: futures roll costs
(options and the strategy ``roll_cost``), FeesList owner fees, and the short borrow, long
financing and margin interest rates. ``event_realism`` runs are refused: their spread,
participation and borrow costs come from data matrices and gate options, so a 0x rung could not
zero them.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

import pandas as pd

COST_OPTION_KEYS = (
    "fee_bps",
    "slippage_bps",
    "open_slip_bps",
    "close_slip_bps",
    "stop_slip_bps",
    "limit_slip_bps",
    "entry_fee_rate",
    "exit_fee_rate",
    "commission_rate",
    "commission_fixed",
    "slippage_model_bps",
    "slippage_model_coef",
    "impact_model_coef",
    "currency_cost_bps",
)

# Strategy fields that override the engine cost options (engine/compiler.py, engine/driver.py).
STRATEGY_COST_EXPRESSIONS = ("slippage", "open_slip", "close_slip", "limit_slip", "stop_slip",
                             "commission")
STRATEGY_COST_SCALARS = ("commission_fixed", "commission_rate", "entry_commission_rate",
                         "exit_commission_rate")

LADDER_COLUMNS = {
    "NetProfit": "NetProfit",
    "CAGR": "ROR",
    "Sharpe": "Sharpe",
    "MaxDD": "MaxDD",
    "Turnover": "Turnover",
    "TotalCosts": "TotalCosts",
    "CostDragPctYr": "CostDragPctYr",
}


def scale_costs(options: dict[str, Any] | None, multiplier: float) -> dict[str, Any]:
    """Return a copy of ``options`` with every cost option multiplied by ``multiplier``."""
    multiplier = float(multiplier)
    if not math.isfinite(multiplier) or multiplier < 0.0:
        raise ValueError(f"cost multiplier must be finite and >= 0, got {multiplier!r}")
    scaled = dict(options or {})
    for key in COST_OPTION_KEYS:
        if scaled.get(key) is not None:
            scaled[key] = float(scaled[key]) * multiplier
    return scaled


def _times(expression: str, multiplier: float) -> str:
    return "0" if multiplier == 0.0 else f"({expression}) * {multiplier!r}"


def script_has_costs(config: Mapping[str, Any], options: Mapping[str, Any] | None = None) -> bool:
    """Whether an imported script, or the options it runs with, sets any execution cost other than a plain 0."""
    set_ = [strategy.get(field) for strategy in config["strategies"] if not strategy.get("is_tracker") for field in STRATEGY_COST_EXPRESSIONS + STRATEGY_COST_SCALARS]
    set_ += [{**(config.get("engine_options") or {}), **(options or {})}.get(key) for key in COST_OPTION_KEYS]
    return any(value is not None and str(value).strip() not in {"", "0", "0.0"} for value in set_)


def stress_script_costs(config: Mapping[str, Any], options: Mapping[str, Any] | None, *, times: float = 1.0,
                        slip_bp: float | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """An imported ``.rts`` config and its run options with every execution cost multiplied, or, for a script without
    costs, with ``slip_bp`` basis points of the fill price as slippage on every fill."""
    config = {**config, "strategies": copy.deepcopy(config["strategies"]),
              "engine_options": scale_costs(config.get("engine_options"), times)}
    for strategy in config["strategies"]:
        if slip_bp is not None:
            for field in STRATEGY_COST_EXPRESSIONS[:-1]:
                strategy.pop(field, None)
            strategy["slippage"] = f"{float(slip_bp)!r} / 10000 * fill_price"
            continue
        for field in STRATEGY_COST_EXPRESSIONS:
            if strategy.get(field) is not None and str(strategy[field]).strip():
                strategy[field] = _times(str(strategy[field]), float(times))
        for field in STRATEGY_COST_SCALARS:
            if strategy.get(field) is not None:
                strategy[field] = float(strategy[field]) * times
    return config, scale_costs(options, times)


def _scale_strategy_costs(item: Any, multiplier: float) -> None:
    """Scale the costs set on one (already copied) strategy in place."""
    from photontest.dsl_strategy_adapter import DSLStrategyAdapter
    from photontest.python_strategy import PythonStrategy

    if isinstance(item, PythonStrategy):
        if (callable(getattr(item, "on_slippage", None))
                or type(item).evaluate_slippage is not PythonStrategy.evaluate_slippage):
            raise ValueError(
                f"run_cost_ladder cannot scale the slippage hook of Python strategy "
                f"{item.name!r}; move its slippage into engine options or drop the hook"
            )
        return
    strategy = item._strat if isinstance(item, DSLStrategyAdapter) else item
    for field in STRATEGY_COST_EXPRESSIONS:
        expression = getattr(strategy, field, None)
        if expression is None or (isinstance(expression, str) and not expression.strip()):
            continue
        if not isinstance(expression, str):
            raise ValueError(f"run_cost_ladder can only scale a string {field} expression on "
                             f"strategy {getattr(strategy, 'name', '?')!r}, got {type(expression).__name__}")
        setattr(strategy, field, _times(expression, multiplier))
    for field in STRATEGY_COST_SCALARS:
        value = getattr(strategy, field, None)
        if value is not None and not isinstance(value, bool):
            setattr(strategy, field, float(value) * multiplier)


def _run(strategies: Any, data: Any, initial_capital: float, options: dict,
         multiplier: float) -> dict:
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.research.optimizer import _select_portfolio_result

    # Fresh copies per rung, so engine state on a strategy object cannot leak between runs and
    # the caller's strategies are never scaled. 1x runs them unchanged.
    items = copy.deepcopy(list(strategies) if isinstance(strategies, (list, tuple)) else [strategies])
    if float(multiplier) != 1.0:
        for item in items:
            _scale_strategy_costs(item, float(multiplier))
    if all(isinstance(item, AdvancedStrategy) for item in items):
        from photontest.engine_advanced_fast import run_backtest_advanced_fast as run
    else:
        from photontest.engine.python_portfolio import run_backtest_protocol as run
    return _select_portfolio_result(run(items, data, initial_capital, options))


def run_cost_ladder(
    strategies: Any,
    data: Any,
    initial_capital: float = 100000.0,
    options: dict[str, Any] | None = None,
    multipliers: Sequence[float] = (0, 1, 2),
) -> pd.DataFrame:
    """One row per cost multiplier with NetProfit, CAGR, Sharpe, MaxDD, Turnover, TotalCosts
    and CostDragPctYr, indexed by the multiplier."""
    from photontest.metrics.calculator import MetricsCalculator

    if str((options or {}).get("event_realism", False)).strip().lower() in {"1", "true", "yes", "on"}:
        raise ValueError(
            "run_cost_ladder does not support event_realism=True: its spread, participation and "
            "borrow costs are not scaled by the ladder, so the 0x rung would still pay them"
        )
    rows = {}
    for multiplier in multipliers:
        scaled = scale_costs(options, multiplier)
        metrics = MetricsCalculator(_run(strategies, data, initial_capital, scaled, multiplier)).calculate_all()
        rows[float(multiplier)] = {column: metrics.get(key) for column, key in LADDER_COLUMNS.items()}
    table = pd.DataFrame.from_dict(rows, orient="index", columns=list(LADDER_COLUMNS))
    table.index.name = "multiplier"
    return table


__all__ = ["COST_OPTION_KEYS", "run_cost_ladder", "scale_costs", "script_has_costs", "stress_script_costs"]
