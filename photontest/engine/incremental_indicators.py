"""Strategy-clock indicator families extended from a step session's stored rows.

With ``incremental_preparation`` a live step does not rebuild these families over the whole
history. ATR and ADX resume their Wilder smoothing from the state saved ``CHECKPOINT_BACK`` rows
before the last row; Highest/Lowest of a base field rerun their window on the last rows only. The
rerun rows before the first changed input row must equal the stored ones bit for bit, otherwise the
family is built over the whole history (on column blocks, as ``compute_indicators`` is). Kernels,
input casts and universe masking are those of ``engine.indicators.compute_indicators``, so either
way the result is the same. A family is kept for the next step only when it pays for its memory
(``window_cache.worth_keeping``).
"""
from __future__ import annotations

import time
from functools import partial
from typing import Any, Mapping

import numpy as np

from photontest.indicators_v2 import (
    ADX_SMOOTHINGS,
    adx_rows,
    atr_rows,
    blank_first_finite,
    highest_2d,
    lowest_2d,
    rma_states,
)
from photontest.own_bars import on_own_rows, own_rows

FAMILIES = frozenset({"atr", "adx", "highest_base", "lowest_base"})
# Saved state is the state after row (rows - CHECKPOINT_BACK - 1): a strategy clock's open period
# revises its last rows, and resuming needs every input up to the saved row unchanged.
CHECKPOINT_BACK = 8
OVERLAP_ROWS = 2
_BASE_FIELDS = ("O", "H", "L", "C", "V")


def _groups(requests: Mapping[str, Any]) -> list[tuple[str, Any, list[str]]]:
    """(family, parameter, output names) per requested computation, in a stable order."""
    groups = [("atr", period, [f"atr_{period}"]) for period in sorted(requests.get("atr") or ())]
    groups += [("adx", period, [f"adx_{period}", f"pdi_{period}", f"mdi_{period}"])
               for period in sorted(requests.get("adx") or ())]
    for family in ("highest_base", "lowest_base"):
        for col, periods in sorted((requests.get(family) or {}).items()):
            if col in _BASE_FIELDS:
                groups += [(family, (col, period), [f"{family[:-5]}_{col}_{period}"])
                           for period in sorted(periods)]
    return groups


def _state_keys(family: str, names: list[str]) -> list[str]:
    if family == "atr":
        keys = [f"{names[0]}/state", f"{names[0]}/seen"]
    elif family == "adx":
        keys = [f"{names[0]}/state/{part}" for part in ADX_SMOOTHINGS]
    else:
        return []
    return keys + [f"{names[0]}/checkpoint"]


def build(cache: Any, requests: Mapping[str, Any], dtype, options: Mapping[str, Any],
          persistent: Any, scope: Any) -> dict[str, np.ndarray]:
    """``compute_indicators(cache, requests, dtype=dtype, **options)`` for
    ``requests`` (families in ``FAMILIES`` only), extended from ``persistent``, the session's
    ``SessionExpressionCache``."""
    from photontest.engine.indicators import _get_is_in_universe
    from photontest.engine.window_cache import worth_keeping
    from photontest.tf_resolve import _extend_rows, _own_bar_start, _same_values

    universe = _get_is_in_universe(cache)
    cast = np.float64 if np.dtype(dtype) == np.float64 else np.float32  # as IndicatorCacheV2.from_cache
    groups = _groups(requests)
    fields = {"H", "L", "C"} if requests.get("atr") or requests.get("adx") else set()
    fields |= {parameter[0] for family, parameter, _ in groups if family.endswith("_base")}
    if any(family.endswith("_base") for family, _parameter, _names in groups):
        fields.add("C")  # a gappy symbol's windows run over the bars its closes mark
    base = {name: np.asarray(getattr(cache, name), dtype=cast) for name in sorted(fields)}
    settings = dict(dtype=dtype, uab=bool(options.get("use_available_bars", True)),
                    adx_uab=bool(options.get("adx_use_available_bars") or False),
                    adx_seed=bool(options.get("adx_realtest_seed", False)))
    members = {"is_in_universe": universe} if universe is not None else {}
    context = (np.dtype(dtype).str, settings["uab"], settings["adx_uab"], settings["adx_seed"],
               tuple(str(symbol) for symbol in cache.symbols))
    dates = np.asarray(cache.all_dates)
    D = len(dates)
    checkpoint = D - CHECKPOINT_BACK - 1
    memo: dict[int, np.ndarray] = {}
    results: dict[str, np.ndarray] = {}
    full = []

    def finish(evaluation, names, state_keys, values, states, cost, inputs):
        if not worth_keeping(cost, sum(value.nbytes for value in values)):
            evaluation.commit({}, set())  # built in full again next step
            results.update(zip(names, values))
            return
        committed = evaluation.commit(dict(zip(names, values), **states), {id(value) for value in inputs.values()},
                                      {names[0]: cost})
        results.update((name, committed[name]) for name in names)  # the stored array: one copy per step

    for family, parameter, names in groups:
        # One stored entry per indicator, shared by every strategy that requests it on this clock.
        inputs = dict({name: base[name] for name in (("H", "L", "C") if family in ("atr", "adx")
                                                      else (parameter[0], "C"))}, **members)
        metadata = ("incremental indicator", family, repr(parameter), *context)
        evaluation = persistent.begin((scope, metadata), metadata, dates, inputs, row_hash_memo=memo)
        start = evaluation.first_changed
        state_keys = _state_keys(family, names)
        previous = [evaluation.prefix(name)[0] for name in names]
        saved = {key: evaluation.prefix(key)[0] for key in state_keys}
        if not all(value is not None for value in (*previous, *saved.values())):
            full.append((family, parameter, names, evaluation, state_keys, inputs))
            continue
        if start == D == previous[0].shape[0]:
            for name, value in zip(names, previous):  # no input changed: the stored rows are the result
                evaluation.reused(name, value)
            finish(evaluation, names, state_keys, previous, saved, evaluation.cost(names[0]), inputs)
            continue
        if family in ("atr", "adx"):
            first = int(saved[state_keys[-1]][0]) + 1  # resume after the saved row
            check = first
            usable = 0 < first <= min(start, D - 1)
        else:
            first = max(0, start - parameter[1] + 1 - OVERLAP_ROWS)
            if own_rows(base["C"][:start]) is not None:  # a window reaches across a symbol's holes
                first = min(first, _own_bar_start(base["C"][:start], parameter[1] - 1 + OVERLAP_ROWS))
            check = max(first, start - OVERLAP_ROWS)
            usable = first > 0 and D >= parameter[1]
        if usable:
            values, states = _compute(family, parameter, base, universe, settings, first, saved, state_keys,
                                      checkpoint, slice(None))
            if all(_same_values(value[check - first:start - first], old[check:start])
                   for value, old in zip(values, previous)):
                extended = []
                for name, value, old in zip(names, values, previous):
                    out = _extend_rows(old, start, D)
                    out[start:] = value[start - first:]
                    evaluation.extended(name, out)
                    extended.append(out)
                finish(evaluation, names, state_keys, extended, states, evaluation.cost(names[0]), inputs)
                continue
            evaluation.fallback(names[0], "overlap rows differ from the stored rows")
        full.append((family, parameter, names, evaluation, state_keys, inputs))

    for (family, parameter, names, evaluation, state_keys, inputs), (values, states, cost) in zip(
            full, _full_builds(full, base, universe, settings, checkpoint, D)):
        finish(evaluation, names, state_keys, values, states, cost, inputs)
    if universe is not None:
        results["is_in_universe"] = universe
    return results


def _full_builds(full, base, universe, settings, checkpoint, D):
    """(values, states, seconds) per group built over the whole history, on column blocks; seconds
    add up the blocks' time (the work a step saves by keeping the group)."""
    from photontest.engine.setup_scheduler import SetupTask, current_scheduler, matrix_bytes

    if not full:
        return []
    N = next(iter(base.values())).shape[1]
    scheduler = current_scheduler()
    blocks = scheduler.column_blocks(N)

    def block(columns):
        built = []
        for family, parameter, _, _, state_keys, _ in full:
            started = time.perf_counter()
            values, states = _compute(family, parameter, base, universe, settings, 0, {}, state_keys,
                                      checkpoint, columns)
            built.append((values, states, time.perf_counter() - started))
        return built

    parts = scheduler.run([SetupTask(partial(block, columns),
                                     nbytes=matrix_bytes((D, columns.stop - columns.start), np.float64, 12))
                           for columns in blocks])
    out = []
    for index in range(len(full)):
        pieces = [part[index] for part in parts]
        values = [np.concatenate([piece[0][k] for piece in pieces], axis=1) if len(pieces) > 1
                  else pieces[0][0][k] for k in range(len(pieces[0][0]))]
        states = {key: (pieces[0][1][key] if key.endswith("/checkpoint") or len(pieces) == 1
                        else np.concatenate([piece[1][key] for piece in pieces], axis=0))
                  for key in pieces[0][1]}
        out.append((values, states, sum(piece[2] for piece in pieces)))
    return out


def _compute(family, parameter, base, universe, settings, first, saved, state_keys, checkpoint, columns):
    """Masked outputs for rows ``first`` on of ``columns`` (resuming from ``saved`` for ATR/ADX when
    ``first`` > 0) and the states to save."""
    dtype = settings["dtype"]
    if family in ("atr", "adx"):
        values, states = _recursive(family, parameter, {name: base[name][:, columns] for name in "HLC"}, dtype,
                                    settings["adx_uab"], settings["adx_seed"], first - 1,
                                    {key: saved[key][columns] for key in state_keys[:-1]} if first else {},
                                    state_keys, checkpoint)
    else:
        col, period = parameter
        kernel = highest_2d if family == "highest_base" else lowest_2d
        own = own_rows(base["C"][first:, columns])
        values, states = [on_own_rows(lambda bars: kernel(bars, period, settings["uab"], dtype),
                                      base[col][first:, columns], own, period)], {}
    if universe is not None:
        values = [np.where(universe[first:, columns], value, np.nan).astype(dtype, copy=False) for value in values]
    return values, states


def _recursive(family, period, base, dtype, adx_uab, adx_seed, resume, saved, state_keys, checkpoint):
    """ATR (RealTest: each column's first value blank) or ADX/PDI/MDI for rows ``resume + 1`` on,
    continuing from the saved state after row ``resume`` (-1: the first row, fresh state), and the
    states after row ``checkpoint`` to save (the current ones when ``checkpoint`` is not a new row)."""
    H, L, C = base["H"], base["L"], base["C"]
    N = C.shape[1]
    first = resume + 1
    if checkpoint < first:  # too few new rows: keep resuming from the same saved row
        checkpoint = resume
    capture = checkpoint - first
    previous = {name: (base[name][resume] if resume >= 0 else np.full(N, np.nan)) for name in "HLC"}
    rows = slice(first, None)
    if family == "atr":
        state = saved[state_keys[0]].copy() if resume >= 0 else rma_states(N)
        seen = saved[state_keys[1]].astype(bool) if resume >= 0 else np.zeros(N, dtype=bool)
        captured = state.copy() if capture < 0 else rma_states(N)
        values = atr_rows(H[rows], L[rows], C[rows], period, dtype, previous["C"], state, capture,
                          captured).astype(dtype, copy=True)
        seen_at_checkpoint = seen.copy()
        blank_first_finite(values[:capture + 1].copy(), seen_at_checkpoint)
        blank_first_finite(values, seen)
        states = [captured, seen_at_checkpoint.astype(np.float64)]
        outputs = [values]
    else:
        state = {part: saved[key].copy() if resume >= 0 else rma_states(N)
                 for part, key in zip(ADX_SMOOTHINGS, state_keys)}
        captured = {part: state[part].copy() if capture < 0 else rma_states(N) for part in ADX_SMOOTHINGS}
        outputs = list(adx_rows(H[rows], L[rows], C[rows], period, adx_uab, adx_seed, dtype, previous,
                                state, capture, captured))
        states = [captured[part] for part in ADX_SMOOTHINGS]
    return outputs, dict(zip(state_keys, [*states, np.array([checkpoint], dtype=np.int64)]))
