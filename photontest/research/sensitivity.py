"""Parameter-sensitivity surfaces + plateau/fragility scoring (§4.d).

Pure post-processing over an already-computed ``OptimizeResult``: it turns the optimizer's grid of
``ok`` trials into a 1-D line or 2-D heatmap surface (objective over the param axes) and a
plateau-stability score. A broad flat plateau around the chosen config = robust; a lone spike =
fragile/overfit.

DETERMINISM GUARD (§4.d): this module performs NO engine calls and NO randomness — it only reads
``result.trials`` that were produced upstream, so the same ``OptimizeResult`` always yields the same
surface and score. Recon-neutral: the engine is never touched here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

# Fragility threshold per §4.d schema: a config whose plateau score falls below this is flagged.
FRAGILE_THRESHOLD = 0.5
# Default plateau tolerance band: a neighbour counts as "on the plateau" when its objective is within
# this fraction of the best cell's magnitude (with a small absolute floor for best≈0).
DEFAULT_TOLERANCE = 0.1
_ABS_TOLERANCE_FLOOR = 1e-9


@dataclass
class SensitivityResult:
    params: list                 # param names spanning the surface axes (in axis order)
    axes: dict                   # param name -> sorted list of unique values along that axis
    grid: list                   # 1-D: list[float|NaN]; 2-D: list[list[float|NaN]] (rows=axis0)
    best_cell: dict              # {"config": {param: value, ...}, "objective": float}
    plateau_score: float         # 0..1 stability of the best cell's neighbourhood (NaN if undefined)
    fragile: bool                # plateau_score < FRAGILE_THRESHOLD


def _ok_points(result: Any, objective_key: str) -> list:
    """``(config, objective)`` for every finite ``ok`` trial, reading the scalar from ``objective_key``.

    ``objective_key`` selects which Trial attribute (default ``"objective"``) carries the scalar so a
    caller can score over an alternate stored field without re-running the engine."""
    points: list = []
    for t in getattr(result, "trials", []) or []:
        if getattr(t, "status", None) != "ok":
            continue
        val = getattr(t, objective_key, None)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            continue
        points.append((dict(getattr(t, "config", {}) or {}), fval))
    return points


def _sorted_axis(points: list, param: str) -> list:
    """Sorted unique values a param takes across the trial configs (numeric sort when possible)."""
    vals = {cfg[param] for cfg, _ in points if param in cfg}
    try:
        return sorted(vals)
    except TypeError:
        return sorted(vals, key=str)


def _argbest(points: list, direction: str) -> tuple:
    """(config, objective) of the best point under ``direction`` ("max" | "min")."""
    pick = min if str(direction).lower() == "min" else max
    return pick(points, key=lambda p: p[1])


def _marginalize(points: list, params: list, direction: str) -> dict:
    """Collapse trials onto the requested ``params`` axes, keeping the best objective per cell.

    For >2-param spaces this is the "best-objective slice over the other axes": each cell on the
    requested axes takes the best objective among all trials that share those axis values."""
    pick = max if str(direction).lower() != "min" else min
    cell: dict = {}
    for cfg, obj in points:
        key = tuple(cfg.get(p) for p in params)
        if key in cell:
            cell[key] = pick(cell[key], obj)
        else:
            cell[key] = obj
    return cell


def sensitivity_surface(
    result: Any,
    *,
    objective_key: str = "objective",
    params: Sequence[str],
    direction: Optional[str] = None,
) -> SensitivityResult:
    """Objective-over-grid surface from an ``OptimizeResult``'s ``ok`` trials (no engine calls).

    ``params`` (1 or 2 names) span the surface axes. For 1 param the ``grid`` is a line over the
    sorted axis; for 2 params it is a ``len(axis0) x len(axis1)`` matrix (rows = axis0). Cells with no
    trial are ``NaN``. For >2 params the surface marginalizes the remaining keys via a best-objective
    slice. ``best_cell`` is the argmax/argmin config + value; the plateau/fragility score is computed
    around it."""
    params = list(params)
    if not params:
        raise ValueError("sensitivity_surface requires at least one param name")
    direction = str(direction or getattr(result, "direction", "max")).lower()

    points = _ok_points(result, objective_key)
    axes = {p: _sorted_axis(points, p) for p in params}

    if not points:
        empty_grid: list = [] if len(params) == 1 else [[]]
        return SensitivityResult(
            params=params, axes=axes, grid=empty_grid,
            best_cell={"config": {}, "objective": None},
            plateau_score=float("nan"), fragile=False,
        )

    cell = _marginalize(points, params, direction)

    if len(params) == 1:
        (p0,) = params
        grid = [cell.get((v,), float("nan")) for v in axes[p0]]
    else:
        p0, p1 = params[0], params[1]
        grid = [[cell.get((v0, v1), float("nan")) for v1 in axes[p1]] for v0 in axes[p0]]

    best_cfg, best_obj = _argbest(points, direction)
    best_cell = {"config": {p: best_cfg.get(p) for p in params}, "objective": best_obj}

    result_obj = SensitivityResult(
        params=params, axes=axes, grid=grid, best_cell=best_cell,
        plateau_score=float("nan"), fragile=False,
    )
    score = plateau_score(result_obj, best_config=best_cell["config"])
    result_obj.plateau_score = score
    result_obj.fragile = bool(math.isfinite(score) and score < FRAGILE_THRESHOLD)
    return result_obj


def _axis_index(axis: list, value: Any) -> Optional[int]:
    """Index of ``value`` on a sorted axis (exact match), else None."""
    for i, v in enumerate(axis):
        if v == value:
            return i
    return None


def _neighbor_cells(surface: SensitivityResult, center: tuple, neighborhood: int) -> list:
    """Grid values in the +/- ``neighborhood`` box around ``center`` (excluding the center itself)."""
    params = surface.params
    grid = surface.grid
    out: list = []
    if len(params) == 1:
        (ci,) = center
        n0 = len(surface.axes[params[0]])
        for i in range(max(0, ci - neighborhood), min(n0, ci + neighborhood + 1)):
            if i == ci:
                continue
            out.append(grid[i])
    else:
        ci, cj = center
        n0 = len(surface.axes[params[0]])
        n1 = len(surface.axes[params[1]])
        for i in range(max(0, ci - neighborhood), min(n0, ci + neighborhood + 1)):
            for j in range(max(0, cj - neighborhood), min(n1, cj + neighborhood + 1)):
                if i == ci and j == cj:
                    continue
                out.append(grid[i][j])
    return out


def plateau_score(
    surface: SensitivityResult,
    *,
    best_config: dict,
    neighborhood: int = 1,
    tolerance: float = DEFAULT_TOLERANCE,
) -> float:
    """Fraction of valid neighbours within a tolerance band of the best cell's value (0..1).

    High (→1) = a broad plateau (robust); low (→0) = an isolated spike (fragile). A neighbour counts
    when ``|v - v_best| <= tolerance * max(|v_best|, floor)``; ``NaN`` neighbours (unsampled cells)
    are excluded from the denominator. Returns ``NaN`` when the best cell or its value is undefined,
    or there are no valid neighbours to judge against."""
    params = surface.params
    center_idx = tuple(_axis_index(surface.axes[p], best_config.get(p)) for p in params)
    if any(ix is None for ix in center_idx):
        return float("nan")

    if len(params) == 1:
        (ci,) = center_idx
        best_val = surface.grid[ci]
    else:
        ci, cj = center_idx
        best_val = surface.grid[ci][cj]
    if best_val is None or not math.isfinite(best_val):
        return float("nan")

    band = tolerance * max(abs(best_val), _ABS_TOLERANCE_FLOOR)
    neighbors = [v for v in _neighbor_cells(surface, center_idx, neighborhood)
                 if v is not None and math.isfinite(v)]
    if not neighbors:
        return float("nan")
    within = sum(1 for v in neighbors if abs(v - best_val) <= band)
    return within / len(neighbors)
