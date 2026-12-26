"""Photon multi-timeframe (MTF) wrapper (Task 5).

Photon reuses the proven `photontest.tf_resolve` pipeline to:
- extract `Daily/Hourly/Weekly/TF(...)` calls from strategy + library expressions
- resolve/aggregate higher-timeframe OHLCV data
- evaluate inner expressions on the higher timeframe
- broadcast aligned (D_base,N) matrices back to the base timeframe
- inject synthetic matrices and rewrite expressions to reference them
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import is_dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from photontest.bar_context import engine_session_ids
from photontest.dsl_field_contract import rewrite_target_events, target_event_formulas
from photontest.expr_ast import Variable, ast_to_string, walk
from photontest.expr_parser import parse_expression
from photontest.timeframe import make_timeframe_config
from photontest.selectors.contracts import SELECTOR_EXPRESSION_KEYS
from photontest.tf_resolve import (
    _EXPR_FIELDS,
    _TF_MINUTES,
    broadcast_to_base,
    build_period_map,
    closing_day_calendar,
    evaluate_tf_expressions,
    evaluate_tf_lag0,
    extract_all_tf_calls,
    resolve_tf_data,
    rewrite_expr_ast,
)

_TF_CALL_RE = re.compile(r"\b(daily|hourly|weekly|tf)\s*\(", flags=re.IGNORECASE)


def _cache_dates(cache: Any) -> Any:
    return getattr(cache, "dates", None) or getattr(cache, "all_dates", None)


def _cache_symbols(cache: Any) -> list[str]:
    sym = getattr(cache, "symbols", None)
    if isinstance(sym, (list, tuple)) and sym:
        return [str(s) for s in sym]
    n = int(getattr(cache, "C").shape[1])
    return [f"s{i}" for i in range(n)]


def _cache_to_multiindex_df(cache: Any, dates: Any, symbols: list[str]) -> pd.DataFrame:
    dt = pd.to_datetime(np.asarray(dates))
    sym = np.asarray(symbols, dtype=object)
    mi = pd.MultiIndex.from_product([dt, sym], names=["date", "symbol"])
    O = np.asarray(cache.O).ravel(order="C")
    H = np.asarray(cache.H).ravel(order="C")
    L = np.asarray(cache.L).ravel(order="C")
    C = np.asarray(cache.C).ravel(order="C")
    V = np.asarray(cache.V).ravel(order="C")
    frame = pd.DataFrame({"O": O, "H": H, "L": L, "C": C, "V": V}, index=mi)
    # Bound StoreValue columns: aggregate_to_timeframe reads them by the period rule of data_sources.datasets.
    metadata = getattr(cache, "build_metadata", None) or {}
    extras = getattr(cache, "extra_matrices", None) or {}
    bound = [name for name in metadata.get("dataset_columns") or () if name in extras]
    for name in bound:
        frame[name] = np.asarray(extras[name], dtype=np.float64).ravel(order="C")
    if "is_in_universe" in extras:  # a period's membership is its last real bar's
        frame["is_in_universe"] = np.asarray(extras["is_in_universe"], dtype=np.float64).ravel(order="C")
    if bound:
        frame.attrs.update(dataset_columns=bound, datasets=metadata.get("datasets"))
    return frame


def _selector_contract_for_rewrite(strategy: Any) -> dict[str, Any] | None:
    contract = getattr(strategy, "_selector_contract", None)
    if contract is None:
        return None
    if hasattr(contract, "to_dict") and callable(contract.to_dict):
        contract = contract.to_dict()
    if isinstance(contract, dict):
        return dict(contract)
    return None


def tf_holders(strategies: list[Any], library: dict[str, str] | None) -> list[Any]:
    """The strategies, plus one stand-in (its ``entry_setup``) per other expression that names a timeframe wrapper:
    each library value, event-timed target formula and selector expression."""
    proxies: list[Any] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and _TF_CALL_RE.search(value):
            proxies.append(SimpleNamespace(**{**{f: "" for f in _EXPR_FIELDS}, "entry_setup": value}))

    for value in (library or {}).values():
        add(value)
    for strategy in strategies:
        for _, value in target_event_formulas(strategy):  # event-timed target formulas, as the fields below
            add(value)
        contract = _selector_contract_for_rewrite(strategy)
        for key in SELECTOR_EXPRESSION_KEYS if contract else ():
            add(contract.get(key))
    return list(strategies) + proxies


def resolve_mtf(
    strategies: Any,
    library: dict[str, str],
    cache: Any,
    *,
    base_tf: str,
    market: str = "equity",
    bars_per_session: int | None = None,
    tf_data: dict | None = None,
    session_boundary_time: str | None = None,
    calendar: str | None = None,
    bar_label: str | None = None,
    timezone: str | None = None,
    use_available_bars: bool = False,
    base_indicator_options: dict | None = None,
) -> tuple[list[Any], dict[str, str], dict[str, np.ndarray], dict[str, str]]:
    """Return (rewritten_strategies, rewritten_library, injected_matrices, var_map).

    ``base_indicator_options`` (compute_indicators keyword arguments) are the run's indicator
    options: the higher-timeframe indicators are built with them, as on the base path.

    Daily and intraday periods roll up the engine's sessions: on a declared
    ``calendar`` an overnight session is one day under its trading date. A
    declared ``timezone`` places the session boundary of timezone-aware bars.
    """
    tf_config = make_timeframe_config(
        timeframe=base_tf,
        market=market,
        bars_per_session=bars_per_session,
    )
    base_minutes = _TF_MINUTES.get(tf_config.timeframe, 1440)
    strategies_list = list(strategies) if isinstance(strategies, (list, tuple)) else [strategies]
    info = extract_all_tf_calls(tf_holders(strategies_list, library), base_tf=tf_config.timeframe,
                                base_tf_minutes=base_minutes)
    if not info.eval_groups:
        return strategies_list, dict(library or {}), {}, {}

    from photontest.engine.expression_preparation import (
        _expand_library_aliases, _library_expression_asts,
    )
    library_asts = _library_expression_asts(library or {})

    all_dates = _cache_dates(cache)
    if all_dates is None or len(all_dates) == 0:
        return strategies_list, dict(library or {}), {}, {}
    session_ids = engine_session_ids(all_dates, session_boundary_time, calendar=calendar,
                                     timeframe=tf_config.timeframe, bar_label=bar_label)
    # Weekly periods keep the index's dates; daily and intraday periods use sessions
    # whose boundary is in the declared timezone.
    local_session_ids = session_ids
    if timezone and pd.DatetimeIndex(all_dates).tz is not None:
        local_session_ids = engine_session_ids(pd.DatetimeIndex(all_dates).tz_convert(timezone),
                                               session_boundary_time, calendar=calendar,
                                               timeframe=tf_config.timeframe, bar_label=bar_label)
    tf_data_cfg = tf_data or {}
    injected: dict[str, np.ndarray] = {}
    var_map: dict[str, str] = {}
    base_start = pd.Timestamp(all_dates[0])
    base_end = pd.Timestamp(all_dates[-1])
    symbols = _cache_symbols(cache)

    base_df = getattr(cache, "source_df", None) or getattr(cache, "df", None)
    if not isinstance(base_df, pd.DataFrame):
        base_df = _cache_to_multiindex_df(cache, all_dates, symbols)

    bound = {str(name).lower() for name in (getattr(cache, "build_metadata", None) or {}).get("dataset_columns") or ()}
    for tf, groups in info.eval_groups.items():
        htf_minutes = _TF_MINUTES.get(tf, 1440)
        if bound and tf_data_cfg.get(tf) is not None and any(
                isinstance(node, Variable) and node.name.lower() in bound
                for group in groups.values() for node in walk(_expand_library_aliases(group.inner_expr, library_asts))):
            # The supplied bars replace the aggregated base bars and have no StoreValue columns.
            raise ValueError(f"StoreValue: a {tf} timeframe wrapper reads StoreValue beside a supplied {tf} "
                             "timeframe source (tf_data or a CSV Parent recipe), whose bars have no StoreValue "
                             "columns; read it with a strategy clock or Extern(~clock, ...) instead")
        tf_session_ids = local_session_ids if htf_minutes < 10080 else session_ids
        htf_df, htf_d2r = resolve_tf_data(
            tf,
            symbols,
            base_start,
            base_end,
            tf_data_cfg,
            base_df,
            tf_session_ids,
            base_minutes,
        )
        exprs = {
            ek: _expand_library_aliases(grp.inner_expr, library_asts)
            for ek, grp in groups.items()
        }
        if htf_minutes < 10080:
            # A forming daily or intraday period has no calendar forecast: its
            # EndOf*/BarsLeft/DateBars would read the next period's date.
            # (Weekly lag 0 dates the forming week by the current bar.)
            from photontest.engine.expression_preparation import _reject_observed_forecasts
            for ek, grp in groups.items():
                if 0 in grp.lags:
                    _reject_observed_forecasts(
                        exprs[ek], f"lag-0 {tf} expression {ek!r} (use lag 1, or the flag on the base clock)",
                        getattr(cache, "extra_matrices", None) or ()
                    )
        period_idx, period_starts = build_period_map(
            np.asarray(all_dates),
            tf,
            htf_minutes,
            tf_session_ids,
            base_minutes,
            htf_date_to_row=htf_d2r,
        )
        calendar = None
        if htf_minutes >= 10080:
            # Weekly periods are dated by their closing day; a completed week's
            # end-of-period flags must not depend on the next, unfinished week.
            htf_dates = htf_df.index.get_level_values("date").unique().sort_values()
            _, first_rows = np.unique(period_idx, return_index=True)
            if len(first_rows) == len(htf_dates):
                calendar = closing_day_calendar(htf_dates, np.asarray(all_dates)[first_rows])
        htf_vals = evaluate_tf_expressions(
            htf_df, exprs, symbols, dtype="float32", bar_context=calendar,
            strict=True, use_available_bars=use_available_bars,
            base_indicator_options=base_indicator_options,
        )
        lag0_exprs = {ek: exprs[ek] for ek, grp in groups.items() if 0 in grp.lags}
        lag0_vals = (
            evaluate_tf_lag0(
                cache.O,
                cache.H,
                cache.L,
                cache.C,
                cache.V,
                htf_df,
                period_idx,
                period_starts,
                lag0_exprs,
                symbols,
                dtype="float32",
                # Weekly periods are dated by their closing day; the forming
                # week must not reveal it.
                current_bar_dates=np.asarray(all_dates) if htf_minutes >= 10080 else None,
                bar_context=calendar,
                use_available_bars=use_available_bars,
                base_indicator_options=base_indicator_options,
            )
            if lag0_exprs
            else {}
        )
        lagged_idx = period_idx
        if htf_d2r is not None:
            # A day (or week) missing inside a supplied source has no forming row,
            # but the completed rows before it still count back from its place.
            # Days after the source's last row stay NaN (a stale source shows).
            row_dates = np.fromiter(htf_d2r, dtype=np.int64, count=len(htf_d2r))
            place = np.searchsorted(row_dates, tf_session_ids)
            lagged_idx = np.where(period_idx >= 0, period_idx, np.where(place < len(row_dates), place, -1))
        for ek, grp in groups.items():
            for lag in grp.lags:
                bkey = f"{ek}:{lag}"
                short_hash = hashlib.md5(bkey.encode()).hexdigest()[:8]
                var_name = f"__tf_{tf}_{short_hash}"
                injected[var_name] = lag0_vals[ek] if lag == 0 else broadcast_to_base(htf_vals[ek], lagged_idx, lag)
                var_map[bkey] = var_name

    rewritten_strats: list[Any] = []
    for s in strategies_list:
        updates: dict[str, Any] = {}
        for fld in _EXPR_FIELDS:
            txt = getattr(s, fld, None)
            if not txt or not isinstance(txt, str) or not _TF_CALL_RE.search(txt):
                continue
            ast = parse_expression(txt)
            ast2 = rewrite_expr_ast(ast, var_map)
            updates[fld] = ast_to_string(ast2)
        events = rewrite_target_events(s, lambda text: ast_to_string(rewrite_expr_ast(parse_expression(text), var_map))
                                       if _TF_CALL_RE.search(text) else text)
        if events is not None and events != s.target_events:
            updates["target_events"] = events
        rewritten_contract = _selector_contract_for_rewrite(s)
        if rewritten_contract is not None:
            contract_updates = False
            for key in SELECTOR_EXPRESSION_KEYS:
                txt = rewritten_contract.get(key)
                if not txt or not isinstance(txt, str) or not _TF_CALL_RE.search(txt):
                    continue
                ast = parse_expression(txt)
                ast2 = rewrite_expr_ast(ast, var_map)
                rewritten_contract[key] = ast_to_string(ast2)
                contract_updates = True
            if contract_updates:
                updates["_selector_contract"] = rewritten_contract
        if updates:
            if is_dataclass(s):
                rewritten_strats.append(replace(s, **updates))
            else:
                import copy
                s_copy = copy.copy(s)
                for _k, _v in updates.items():
                    setattr(s_copy, _k, _v)
                rewritten_strats.append(s_copy)
        else:
            rewritten_strats.append(s)

    rewritten_lib: dict[str, str] = {}
    for k, v in (library or {}).items():
        if not isinstance(v, str) or not _TF_CALL_RE.search(v):
            rewritten_lib[str(k)] = v
        else:
            ast = parse_expression(v)
            rewritten_lib[str(k)] = ast_to_string(rewrite_expr_ast(ast, var_map))
    return rewritten_strats, rewritten_lib, injected, var_map


__all__ = ["resolve_mtf"]
