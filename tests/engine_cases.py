"""Seeded subset-A portfolios for the spike's parity harness (plan section 12).

``subset_a_case(seed)`` draws one small portfolio inside subset A: daily or
hourly bars (hourly with daily and hourly strategy clocks), long and short
strategies with market next-open entries or next-bar limit/stop orders from
compiled rows, Percent or Shares sizing with optional QtyPrice OrderPrice,
Turns selection with MaxPositions and MaxPerTurn, an optional StatsGroup cap
and account exposure cap, static and BarsHeld exit rules, static and runtime
(FlatExpr) ExitStop / ExitLimit levels, fixed commission and bps slippage, an optional PriceRound
step, the runtime SetupSkip form with a math function, missing bars, NaN
fields and float32 prices. The draw is a pure function of the seed.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

import numpy as np
import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.types import RT_GROUP_CAP_FIELDS

_LONG_SETUPS = ("C < C[1] and C[1] < C[2]", "C > MA(C, 10)", "C <= Lowest(C, 5)",
                "C > C[1]", "ROC(C, 3) < 0")
_SHORT_SETUPS = ("C > C[1] and C[1] > C[2]", "C < MA(C, 12)", "C >= Highest(C, 6)",
                 "C < C[1]")
_SCORES = ("ROC(C, 5)", "-ROC(C, 3)", "C / MA(C, 10)", "1")
_RULES = ("C > C[1]", "C < C[1]", "BarsHeld >= 4", "C > MA(C, 5) or BarsHeld >= 6",
          "BarsHeld >= 2", "False", "C < MA(C, 8)")
# Runtime (FlatExpr) exit levels; the last stop divides by zero at BarsHeld 3.
_RUNTIME_STOPS = {
    "long": ("FillPrice * 0.97", "FillPrice * (0.96 + 0.002 * BarsHeld)",
             "FillPrice * (1 - 0.03 * (1 + NetExp))", "FillPrice * 0.97 * 3 / (BarsHeld - 3)"),
    "short": ("FillPrice * 1.03", "FillPrice * (1.04 - 0.002 * BarsHeld)",
              "FillPrice * (1 + 0.03 * (1 + GrossExp))", "FillPrice * 1.03 * 3 / (BarsHeld - 3)"),
}
_RUNTIME_LIMITS = {
    "long": ("FillPrice * 1.05", "FillPrice * (1.08 - 0.004 * BarsHeld)"),
    "short": ("FillPrice * 0.95", "FillPrice * (0.92 + 0.004 * BarsHeld)"),
}


def _frame(rng: np.random.Generator, index: pd.DatetimeIndex, n: int, *, gaps: bool,
           nan_fields: bool) -> pd.DataFrame:
    symbols = [f"S{k:02d}" for k in range(n)]
    frames = []
    bars = len(index)
    for k, symbol in enumerate(symbols):
        vol = float(rng.uniform(0.008, 0.02))
        steps = rng.normal(0.0003 * (1 if k % 2 == 0 else -1), vol, bars)
        close = (15.0 + 7.0 * k) * np.exp(np.cumsum(steps))
        open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, vol / 4.0, bars))
        spread = np.abs(rng.normal(0.0, vol / 2.0, bars))
        high = np.maximum(open_, close) * (1.0 + spread)
        low = np.minimum(open_, close) * (1.0 - spread)
        frame = pd.DataFrame(
            {"O": open_, "H": high, "L": low, "C": close,
             "V": rng.integers(20_000, 200_000, bars).astype(float)},
            index=pd.MultiIndex.from_product([index, [symbol]], names=["date", "symbol"]),
        )
        if nan_fields and k % 3 == 1:
            rows = rng.random(bars) < 0.03
            rows[: bars // 5] = False
            field = ("O", "H", "L")[k % 3]
            frame.loc[frame.index[rows], field] = np.nan
        if gaps and k == 1:
            frame = frame.iloc[bars // 5:]  # late start
        if gaps and k == 2:
            frame = frame.iloc[: (3 * bars) // 4]  # early end, liquidated at its end
        frames.append(frame)
    return pd.concat(frames).sort_index()


def subset_a_case(seed: int) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    rng = np.random.default_rng(1000 + seed)
    hourly = bool(rng.random() < 0.35)
    n = int(rng.integers(5, 12))
    if hourly:
        days = pd.bdate_range("2024-01-02", periods=int(rng.integers(35, 60)))
        hours = pd.to_timedelta(np.arange(10, 17), unit="h")
        index = pd.DatetimeIndex([day + hour for day in days for hour in hours])
    else:
        index = pd.bdate_range("2022-01-03", periods=int(rng.integers(180, 320)))
    gaps = bool(rng.random() < 0.5)
    nan_fields = bool(rng.random() < 0.4)
    frame = _frame(rng, index, n, gaps=gaps, nan_fields=nan_fields)
    frame["okflag"] = 1.0  # an always-true data column, as a script's parameter switch
    if rng.random() < 0.3:
        frame = frame.astype({col: np.float32 for col in ("O", "H", "L", "C")})
    if hourly:
        frame.attrs.update(timeframe="1h", bar_label="end")
    # Per-cell PriceRound steps change over time inside a symbol (starts 15 + 7k straddle 40);
    # the C[15] form is NaN on early rows and gaps ("declared, no rounding").
    price_round = [None, 0.01, 0.05, "0.01 + 0.04 * (C > 40)",
                   "0.01 + 0.04 * (C > 40) + 0 * C[15]"][int(rng.integers(0, 5))]
    strategies = []
    for index_ in range(int(rng.integers(2, 5))):
        short = bool(rng.random() < 0.35)
        kind = ["market", "market", "limit", "stop"][int(rng.integers(0, 4))]
        spec: dict[str, Any] = dict(
            name=f"s{index_}", side="short" if short else "long",
            entry_setup=str(rng.choice(_SHORT_SETUPS if short else _LONG_SETUPS)),
            setup_score=str(rng.choice(_SCORES)),
            exit_rule=str(rng.choice(_RULES)),
            max_positions=int(rng.integers(1, 5)),
            max_per_turn=int(rng.integers(1, 3)),
        )
        if rng.random() < 0.6:
            spec.update(qty_type="percent", quantity=float(rng.choice([0.05, 0.1, 0.15, 0.25])))
        else:
            spec.update(qty_type="shares", quantity=float(rng.choice([10, 25, 100])))
        if rng.random() < 0.3:
            spec["qty_price"] = "order_price"
        if kind == "market":
            spec["entry_time"] = "next_open"
        elif kind == "limit":
            spec["entry_limit"] = "C * 1.004" if short else "C * 0.996"
        else:
            spec["entry_stop"] = "Lowest(L, 3)" if short else "Highest(H, 3)"
        side_key = "short" if short else "long"
        stop_draw, limit_draw = rng.random(), rng.random()
        if stop_draw < 0.3:
            spec["exit_stop"] = "Highest(H, 8) * 1.01" if short else "Lowest(L, 8) * 0.99"
        elif stop_draw < 0.55:
            spec["exit_stop"] = str(rng.choice(_RUNTIME_STOPS[side_key]))
        if limit_draw < 0.25:
            spec["exit_limit"] = "Lowest(L, 12)" if short else "Highest(H, 12)"
        elif limit_draw < 0.45:
            spec["exit_limit"] = str(rng.choice(_RUNTIME_LIMITS[side_key]))
        if price_round is not None:
            spec["price_round"] = price_round
        qty_round = [None, None, 1, "1 + 9 * (C > 40)", "1 + 9 * (C > 40) + 0 * C[15]"][int(rng.integers(0, 5))]
        if qty_round is not None:
            spec["qty_round"] = qty_round
        if rng.random() < 0.3:
            cap = float(rng.choice([0.2, 0.4, 0.8]))
            math_fn = ["", "sqrt", "abs"][int(rng.integers(0, 3))]
            netexp = f"{math_fn}(NetExp)" if math_fn else "NetExp"
            opposite = "side > 0" if short else "side < 0"
            spec["setup_skip"] = f"(Combined(PositionSum({opposite}, symbol)) > 0) | ({netexp} > {cap})"
        if hourly:
            spec["decision_timeframe"] = "1d" if rng.random() < 0.5 else "1h"
        if index_ > 0 and rng.random() < 0.3:
            # A flat-position check whose alternative is always true compiles to a
            # static entry gate that the loop materializes bar by bar.
            spec["entry_setup"] = f"({spec['entry_setup']}) and (Extern(@s0, Shares == 0) or okflag)"
        strategies.append(AdvancedStrategy(**spec))
    options: dict[str, Any] = {
        "allocator_mode": "realtest", "selector_mode": "realtest",
        "rt_selection_mode": "turns",
        "liquidate_on_end": True, "qty_round_step": 0,
        "fee_model": "commission", "commission_fixed": float(rng.choice([0.0, 1.0, 2.5])),
        "slippage_bps": float(rng.choice([0.0, 2.0, 7.0])),
        "allow_opposite_same_sym": bool(rng.random() < 0.5),
        "entry_order_days": int(rng.choice([1, 1, 2])),
    }
    if gaps:
        options["liquidate_on_symbol_end"] = True
    if nan_fields:
        options["data_validation_mode"] = "off" if seed % 4 == 1 else "warn"  # off: no held-close check
    if hourly:
        options.update(timeframe="1h", bar_label="end", time_index_guard="off")
    if rng.random() < 0.5:
        members = [spec_.name for spec_ in strategies if spec_.side == "long"] or [strategies[0].name]
        options["rt_group_caps"] = True
        options["stats_groups"] = [{
            "name": "grp", "strategies": members,
            "max_positions": int(rng.integers(2, 6)),
            **({"max_new_positions": int(rng.integers(1, 3))} if rng.random() < 0.5 else {}),
        }]
    cap_kind = int(rng.integers(0, 4))
    if cap_kind == 1:
        options["max_net_exposure"] = float(rng.choice([30_000, 60_000]))
    elif cap_kind == 2:
        options["max_long_net_exposure"] = float(rng.choice([40_000, 80_000]))
    elif cap_kind == 3:
        options["max_gross_exposure"] = float(rng.choice([60_000, 120_000]))
    if rng.random() < 0.2:
        options["fee_model"] = "price_impact"
        options.pop("commission_fixed", None)
    if rng.random() < 0.3:
        options["analysis_start"] = str(index[len(index) // 5])
    if rng.random() < 0.25:
        options["library"] = {"max_positions_multiplier": "0.5 + (C > MA(C, 10))"}
    if rng.random() < 0.15:
        options["qty_lot_size"] = 5.0
    elif rng.random() < 0.15:
        options["qty_round_mode"] = "ceil"
    strategies, frame, options = _cost_volume_draws(seed, strategies, frame, options)
    strategies, frame, options = _expression_draws(seed, strategies, frame, options)
    strategies, frame, options = _limit_draws(seed, strategies, frame, options)
    rng5 = np.random.default_rng(11000 + seed)
    # AllowMissingBar carries an entry to the symbol's next available bar: per-symbol
    # entry (and, on a decision clock, execution) rows wherever bars are missing.
    strategies = [dataclasses.replace(st, allow_missing_bar=True) if rng5.random() < 0.3 else st
                  for st in strategies]
    strategies, frame, options = _lifecycle_draws(seed, strategies, frame, options)
    strategies, frame, options = _this_close_draws(seed, strategies, frame, options)
    return (*_exit_time_draws(seed, strategies, frame, options), 100_000.0)


_SLIPPAGES = (
    "0.01", "fill_price * 0.0004 * (1 + is_exit)", "(high_since_entry - low_since_entry) * 0.02",
    "0.02 + NetExp * 0.01 + PosCount * 0.001", "Equity * 1e-7 + Cash * 1e-8", "C[1] * 0.0002",
    "0.03 / (BarsHeld - 2)", "position_shares * 0.00001",
)
_COMMISSIONS = (
    "1.0 + 0.005 * Shares", "FillValue * 0.0002", "IsExit * 2.5 + 0.5", "-0.25 + 0.0001 * FillValue",
    "side * 0.3 + 1", "position_shares * 0.001", "0.2 * BarsHeld + Equity * 0", "1.0 / (BarsHeld - 3)",
    "0.00001 * Sum(C, BarsHeld) * Shares", "Sum(1 / (C - C), BarsHeld) + 1", "C * 0.00002 * Shares",
)


def _cost_volume_draws(seed: int, strategies: list[Any], frame: pd.DataFrame,
                       options: dict[str, Any]) -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """Cost formulas, slippage models, zero-volume bars and the symbol cap, from a
    second generator so the draws above stay as they were."""
    rng = np.random.default_rng(7000 + seed)
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if rng.random() < 0.5:
            changes["slippage"] = str(rng.choice(_SLIPPAGES))
        if rng.random() < 0.5:
            changes["commission"] = str(rng.choice(_COMMISSIONS))
        changes["allow_no_volume"] = [None, None, True, False][int(rng.integers(0, 4))]
        out.append(dataclasses.replace(strategy, **changes))
    model = int(rng.integers(0, 4))
    if model == 1:
        options.update(slippage_model="fixed", slippage_model_bps=3.0)
    elif model == 2:
        options.update(slippage_model="sqrt_impact", slippage_model_coef=0.2)
    if rng.random() < 0.5:
        frame = frame.copy()
        dates = frame.index.get_level_values(0)
        first = np.sort(dates.unique())[len(dates.unique()) // 5]
        symbols = sorted(set(frame.index.get_level_values(1)))
        for symbol in symbols[::2]:
            rows = np.flatnonzero((frame.index.get_level_values(1) == symbol) & (dates >= first))
            picked = rows[rng.random(rows.size) < 0.05]
            frame.iloc[picked, frame.columns.get_loc("V")] = 0.0
            flat = picked[: picked.size // 2]
            for column in ("O", "H", "L"):
                frame.iloc[flat, frame.columns.get_loc(column)] = frame.iloc[flat, frame.columns.get_loc("C")].to_numpy()
        options["rt_skip_zero_volume_fills"] = bool(rng.random() < 0.5)
    if rng.random() < 0.5:
        options["max_symbol_exposure"] = float(rng.choice([0.05, 0.08, 0.12, 0.2]))
        options["allow_multi_strategy_same_symbol"] = bool(rng.random() < 0.5)
    return out, frame, options


_ENTRY_SKIPS = ("Extern(@s0, Shares) > 0", "V < 40000", "okflag / ezero - 1",
                "(Extern(@s0, Shares) > 0) | (V < 30000)", "Extern(@s0, Shares) / ezero > 0")
_AST_STOPS = {
    "long": ("L[BarsHeld] * 0.985", "L[BarsHeld] - 0.5 * rng5[BarsHeld]"),
    "short": ("H[BarsHeld] * 1.015", "H[BarsHeld] + 0.5 * rng5[BarsHeld]",
              "2 * (H[BarsHeld] + 5 * rng5[BarsHeld])"),
}
_AST_LIMITS = {"long": ("H[BarsHeld] * 1.03",), "short": ("L[BarsHeld] * 0.97",)}


def _expression_draws(seed: int, strategies: list[Any], frame: pd.DataFrame,
                      options: dict[str, Any]) -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """AST-family SetupSkip (library NetExp, clock values, OrderSum), EntrySkip and
    BarsHeld-offset exit levels, from a third generator."""
    rng = np.random.default_rng(5000 + seed)
    frame = frame.copy()
    dates = frame.index.get_level_values(0)
    first = np.sort(dates.unique())[len(dates.unique()) // 5]
    frame["ezero"] = np.where((dates >= first) & (rng.random(len(frame)) < 0.05), 0.0, 1.0)
    spread = (frame["H"] - frame["L"]).astype(np.float64)
    frame["rng5"] = spread.groupby(level=1).transform(lambda x: x.rolling(5).mean())
    out = []
    library_skip = rng.random() < 0.35
    if library_skip:
        cap = float(rng.choice([0.3, 0.6, 0.9]))
        options["library"] = {
            **dict(options.get("library") or {}),
            "allowopp": "IIF(okflag, 1, 0)",
            "maxlongnet": f"okflag * {cap}",
            "NetExpOriginal": "Combined(OrderSum(Side * FillFraction) + PositionSum(Side * FillFraction))",
            "NetExpLive": "OrderSum(Side * FillFraction)",
            "NetExpX": "IIF(uselive == 1, NetExpLive, NetExpOriginal)",
        }
        options["parameters"] = {"uselive": int(rng.integers(0, 2))}
    last = len(strategies) - 1
    for index, strategy in enumerate(strategies):
        changes: dict[str, Any] = {}
        short = strategy.side == "short"
        if library_skip and rng.random() < 0.7:
            opp, test = ("side > 0", "NetExpX < -maxlongnet") if short else ("side < 0", "NetExpX > maxlongnet")
            changes["setup_skip"] = (f"(allowopp == 0 and Combined(PositionSum({opp}, symbol) + "
                                     f"OrderSum({opp}, symbol))) or {test}")
        if index > 0 and rng.random() < 0.35:
            changes["entry_skip"] = str(rng.choice(_ENTRY_SKIPS))
        elif index == 0 and last > 0 and rng.random() < 0.25:
            changes["entry_skip"] = f"Extern(@s{last}, Shares) > 0"
        side_key = "short" if short else "long"
        if rng.random() < 0.3:
            changes["exit_stop"] = str(rng.choice(_AST_STOPS[side_key]))
        if rng.random() < 0.2:
            changes["exit_limit"] = str(rng.choice(_AST_LIMITS[side_key]))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options


_MAX_SETUPS = (1, 2, "3 - S.Positions", "4 / S.Positions")
_ENTRY_SCORES = ("-C * esflag", "(C - O) * esflag", "1")


def _limit_draws(seed: int, strategies: list[Any], frame: pd.DataFrame,
                 options: dict[str, Any]) -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """MaxSetups (static and runtime), StatsGroup MaxEntries and EntryScore drops, from a
    fourth generator."""
    rng = np.random.default_rng(9000 + seed)
    frame = frame.copy()
    frame["esflag"] = np.where(rng.random(len(frame)) < 0.25, np.nan, 1.0)
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if rng.random() < 0.25:
            changes["max_setups"] = _MAX_SETUPS[int(rng.integers(0, len(_MAX_SETUPS)))]
        if rng.random() < 0.3:
            changes["entry_score"] = str(rng.choice(_ENTRY_SCORES))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    if rng.random() < 0.3:
        # MaxEntries members share one clock; a second, overlapping group checks the order.
        clock = getattr(out[0], "decision_timeframe", None)
        members = [st.name for st in out if getattr(st, "decision_timeframe", None) == clock]
        members = members[: int(rng.integers(1, len(members) + 1))]
        groups = list(options.get("stats_groups") or [])
        groups.append({"name": "me", "strategies": members,
                       "max_entries": f"Max(0, {int(rng.choice([2, 3, 5]))} - S.Positions)"})
        if rng.random() < 0.5:
            groups.append({"name": "me2", "strategies": [members[-1]],
                           "max_entries": "Max(0, 2 - S.Positions)"})
        options["stats_groups"] = groups
    return out, frame, options


def hetero_session_case(seed: int) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """30-minute bars under a named Session whose window differs per symbol: daily
    decisions give per-symbol decision, execution, owner, next-open and expiry maps."""
    rng = np.random.default_rng(13000 + seed)
    n = int(rng.integers(3, 7))
    days = pd.bdate_range("2025-01-06", periods=int(rng.integers(15, 31)))
    slots = [pd.Timedelta(hours=h, minutes=m)
             for h, m in ((8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0))]
    index = pd.DatetimeIndex([day + slot for day in days for slot in slots]).tz_localize("UTC")
    gaps, nan_fields = bool(rng.random() < 0.3), bool(rng.random() < 0.3)
    frame = _frame(rng, index, n, gaps=gaps, nan_fields=nan_fields)
    frame.attrs.update(timeframe="30m", bar_label="end")
    frame["okflag"] = 1.0
    frame["ezero"] = 1.0
    spread = (frame["H"] - frame["L"]).astype(np.float64)
    frame["rng5"] = spread.groupby(level=1).transform(lambda x: x.rolling(5).mean())
    windows = "08:00 - 11:00, S00 08:00 - 09:30"
    if rng.random() < 0.5:
        windows += ", S02 09:00 - 11:00"
    strategies = []
    for index_ in range(int(rng.integers(1, 4))):
        short = bool(rng.random() < 0.35)
        side_key = "short" if short else "long"
        kind = ["market", "market", "limit", "stop"][int(rng.integers(0, 4))]
        spec: dict[str, Any] = dict(
            name=f"s{index_}", side=side_key, session="mixed", decision_timeframe="1d",
            entry_setup=str(rng.choice(_SHORT_SETUPS if short else _LONG_SETUPS)),
            setup_score=str(rng.choice(_SCORES)), exit_rule=str(rng.choice(_RULES)),
            max_positions=int(rng.integers(1, 4)), max_per_turn=int(rng.integers(1, 3)),
            qty_type="percent", quantity=float(rng.choice([0.1, 0.2, 0.3])),
        )
        if kind == "market":
            spec["entry_time"] = "this_close" if index_ > 0 and rng.random() < 0.4 else "next_open"
        elif kind == "limit":
            spec["entry_limit"] = "C * 1.004" if short else "C * 0.996"
        else:
            spec["entry_stop"] = "Lowest(L, 3)" if short else "Highest(H, 3)"
        draw = rng.random()
        if draw < 0.25:
            spec["exit_stop"] = "Highest(H, 8) * 1.01" if short else "Lowest(L, 8) * 0.99"
        elif draw < 0.5:
            spec["exit_stop"] = str(rng.choice(_RUNTIME_STOPS[side_key]))
        elif draw < 0.65:
            spec["exit_stop"] = str(rng.choice(_AST_STOPS[side_key]))
        if rng.random() < 0.3:
            spec["exit_limit"] = str(rng.choice(_RUNTIME_LIMITS[side_key]))
        if index_ > 0 and rng.random() < 0.3:
            spec["entry_skip"] = str(rng.choice(_ENTRY_SKIPS))
        if rng.random() < 0.3:
            spec["allow_missing_bar"] = True
        if index_ > 0:
            spec["exit_time"] = str(rng.choice(["next_open", "this_close", "next_close"]))
        strategies.append(AdvancedStrategy(**spec))
    options: dict[str, Any] = {
        "allocator_mode": "realtest", "selector_mode": "realtest",
        "rt_selection_mode": "turns",
        "liquidate_on_end": True, "qty_round_step": 0, "timeframe": "30m", "bar_label": "end",
        "sessions": {"mixed": windows}, "time_index_guard": "off",
        "fee_model": "commission", "commission_fixed": float(rng.choice([0.0, 1.0])),
        "slippage_bps": float(rng.choice([0.0, 2.0])),
        "entry_order_days": int(rng.choice([1, 2])),
    }
    if gaps:
        options["liquidate_on_symbol_end"] = True
    if nan_fields:
        options["data_validation_mode"] = "warn"
    if np.random.default_rng(31000 + seed).random() < 0.4:
        # ThisClose turns NextOpen on a few draws
        if np.random.default_rng(47000 + seed).random() >= 0.85:
            strategies = [dataclasses.replace(st, entry_time="next_open") if st.entry_time == "this_close"
                          else st for st in strategies]
    return strategies, frame, options, 100_000.0


def _lifecycle_draws(seed: int, strategies: list[Any], frame: pd.DataFrame,
                     options: dict[str, Any]) -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """RT source lifecycle (carried marks on wholly missing bars, daily settlements) and an
    account model, from a sixth generator."""
    rng = np.random.default_rng(15000 + seed)
    if rng.random() < 0.5:
        options["rt_source_lifecycle"] = True
        symbols = frame.index.get_level_values(1).unique()
        if len(symbols) > 3:
            # interior holes: whole rows missing for one symbol (valued at its last close)
            rows = frame.xs(symbols[3], level=1, drop_level=False).index
            rows = rows[len(rows) // 5:]
            drop = rows[rng.choice(len(rows), size=int(rng.integers(1, 5)), replace=False)]
            frame = frame.drop(index=drop)
        if options.get("liquidate_on_symbol_end") and rng.random() < 0.5:
            options.pop("liquidate_on_symbol_end")  # settlement is now the default, without the old opt-in
    draw = rng.random()
    if draw < 0.3:
        symbols = [str(sym) for sym in frame.index.get_level_values(1).unique()]
        options.update(account_model="usdt_crypto_linear_perp", asset_class="crypto_linear_perp",
                       instrument_metadata_by_symbol={
                           sym: {"settlement_currency": "USDT", "point_value": 1.0} for sym in symbols})
    elif draw < 0.4 and all(st.side == "long" for st in strategies):
        symbols = [str(sym) for sym in frame.index.get_level_values(1).unique()]
        options.update(account_model="usdt_crypto_spot", asset_class="crypto_spot",
                       instrument_metadata_by_symbol={
                           sym: {"settlement_currency": "USDT"} for sym in symbols})
    return strategies, frame, options


def _this_close_draws(seed: int, strategies: list[Any], frame: pd.DataFrame,
                      options: dict[str, Any]) -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """ThisClose entries (deferred to the bar's close on the RealTest path), from a seventh
    generator; the first strategy keeps its entry time so both kinds share each bar."""
    rng = np.random.default_rng(17000 + seed)
    out = [strategies[0]]
    for strategy in strategies[1:]:
        short = strategy.side == "short"
        if strategy.entry_limit is None and strategy.entry_stop is None:
            if rng.random() < 0.4:
                strategy = dataclasses.replace(strategy, entry_time="this_close")
        elif rng.random() < 0.25 and getattr(strategy, "decision_timeframe", None) is None:
            # levels a same-bar close can reach (scheduled clocks take market ThisClose only)
            level = ({"entry_limit": "C[1]"} if strategy.entry_limit is not None
                     else {"entry_stop": "C[1] * 0.995" if short else "C[1] * 1.005"})
            strategy = dataclasses.replace(strategy, entry_time="this_close", **level)
        out.append(strategy)
    if rng.random() < 0.3:
        options["open_slip_bps"] = 3.0
    if rng.random() < 0.3:
        options["close_slip_bps"] = 4.0
    return out, frame, options


def mode_case(seed: int) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The subset-A case under the research profiles' run modes: default (single-pass)
    RealTest selection, unclocked strategies with longer-lived working orders, entry time
    None and the account caps."""
    strategies, frame, options, capital = subset_a_case(seed)
    rng = np.random.default_rng(19000 + seed)
    keep_clocks = bool(np.random.default_rng(29000 + seed).random() < 0.5)
    keep_this_close = bool(np.random.default_rng(47000 + seed).random() < 0.85)
    variant = bool(rng.random() < 0.7)  # unclocked, longer-lived orders, MaxEntries groups only
    options["rt_selection_mode"] = "default" if rng.random() < 0.7 else "turns"
    rng.integers(3)  # Preserve subsequent seeded draws after removing the speed choice.
    loose = bool(rng.random() < 0.5)
    if loose:  # without allocator_mode the entry time stays None and multi-symbol flips
        options.pop("allocator_mode", None)
        options["allow_multi_strategy_same_symbol"] = bool(rng.random() < 0.5)
        # was use_prev_bar_for_entries=False: with EntryTime unset the generated close-reading setups are
        # refused as same-bar look-ahead (Wave Q4); the draw stays so later draws keep their values
        rng.random()
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if variant:
            # clocks stay on half the draws (a case is all clocked or none), ThisClose on most
            if not keep_clocks:
                changes["decision_timeframe"] = None
            if strategy.entry_time == "this_close" and not keep_this_close:
                changes["entry_time"] = "next_open"
        if strategy.qty_type == "percent" and rng.random() < 0.5:
            changes.update(quantity=float(rng.choice([0.3, 0.45, 0.6])),
                           max_positions=int(rng.integers(3, 6)))
        mpt = rng.random()
        if mpt < 0.6:
            changes["max_per_turn"] = 1_000_000
        elif mpt < 0.95:
            changes["max_per_turn"] = int(rng.integers(1, 3))
        else:
            changes["max_per_turn"] = 0
        is_market = strategy.entry_limit is None and strategy.entry_stop is None
        if loose and is_market and rng.random() < 0.7:
            changes["entry_time"] = None
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    if variant:
        options.pop("rt_group_caps", None)
        groups = [g for g in options.get("stats_groups") or [] if "max_entries" in g]
        if groups:
            options["stats_groups"] = groups
        else:
            options.pop("stats_groups", None)
        options["entry_order_days"] = int(rng.choice([1, 2, 3, 0]))
    if rng.random() < 0.4:
        options["min_free_cash"] = float(rng.choice([5_000.0, 20_000.0]))
    if rng.random() < 0.3:
        options["max_invested"] = float(rng.choice([60_000.0, 120_000.0]))
    if rng.random() < 0.25:
        options["max_new_entries"] = int(rng.integers(1, 4))
    if rng.random() < 0.25:
        options["max_new_entries_per_strategy"] = int(rng.integers(1, 3))
    if rng.random() < 0.2:
        options["qty_min"] = 5.0
    return out, frame, options, capital


def _kept_by_python(groups: Any) -> list[dict[str, Any]]:
    """``stats_groups`` without the limits that only the RealTest selector reads: the Python selectors leave them out, and a test says so
    and stops (``group_limits``)."""
    return [{key: value for key, value in group.items() if key not in RT_GROUP_CAP_FIELDS} for group in groups or ()]


def selector_case(seed: int) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The run-mode case under the Python selectors (sequential, turns, global): the
    managed default path, with contention for symbols, Extern dependencies, score ties,
    static and live SetupSkip, MaxSetups 0 (unlimited there) and MaxSameSymbol groups."""
    strategies, frame, options, capital = mode_case(seed)
    rng = np.random.default_rng(21000 + seed)
    options["selector_mode"] = str(rng.choice(["sequential", "sequential", "turns", "global"]))
    draw = rng.random()
    if draw < 0.35:
        options["allocator_mode"] = "fast"
    elif draw < 0.7:
        options.pop("allocator_mode", None)
    for key in ("rt_selection_mode",):
        options.pop(key, None)
    # StatsGroup caps (rt_group_caps) carry over: the Python selectors fill against the same book
    groups = [g for g in _kept_by_python(options.get("stats_groups"))
              if "max_entries" in g or options.get("rt_group_caps")]
    if rng.random() < 0.4:
        groups.append({"name": "mss", "strategies": [st.name for st in strategies],
                       "max_same_symbol": 1})
    if groups:
        options["stats_groups"] = groups
    else:
        options.pop("stats_groups", None)
    options["allow_multi_strategy_same_symbol"] = bool(rng.random() < 0.5)
    if rng.random() < 0.3:
        options["block_same_bar_reentry"] = False
    if rng.random() < 0.2:
        options["entry_require_flat_prev_close"] = True
    variant = bool(np.random.default_rng(19000 + seed).random() < 0.7)  # mode_case's variant
    out = []
    last = len(strategies) - 1
    for index, strategy in enumerate(strategies):
        changes: dict[str, Any] = {}
        if index > 0 and rng.random() < 0.3:
            target = "s0" if rng.random() < 0.75 else f"s{last}"
            if target != strategy.name:
                changes["entry_setup"] = f"({strategy.entry_setup}) and Extern({target})"
        score_draw = rng.random()
        if score_draw < 0.15:
            changes["setup_score"] = "1"
        elif score_draw < 0.25:
            changes["setup_score"] = "1e6"
        elif score_draw < 0.35:
            changes["setup_score"] = "ROC(C, 3) * esflag"
        skip = strategy.setup_skip
        live_skip = ("(PendingCount + PosCount >= 3) | (Combined(PositionSum(side < 0, symbol)) > 0)"
                     " | (NetExp > 0.5)")
        if skip is not None and "OrderSum" in skip:  # no scheduled orders on these selectors
            skip = live_skip
        skip_draw = rng.random()
        if skip_draw < 0.2:
            skip = "V < 30000"
        elif skip_draw < 0.35:
            skip = live_skip
        if skip != strategy.setup_skip:
            changes["setup_skip"] = skip
        if rng.random() < 0.15:
            changes["max_setups"] = 0 if rng.random() < 0.5 else "2 - S.Positions"
        if variant and strategy.entry_time is None and strategy.entry_limit is None \
                and strategy.entry_stop is None and rng.random() < 0.3:
            changes["entry_time"] = "this_close"
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


_CLOSE_RULES = ("C < high_since_entry * 0.97", "NetExp > 0.3 or BarsHeld >= 3", "BarsHeld >= 1")


def _exit_time_draws(seed: int, strategies: list[Any], frame: pd.DataFrame,
                     options: dict[str, Any]) -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """ExitTime ThisClose/NextClose rules and close or next-open ExitStop/ExitLimit
    times, from an eighth generator; the first strategy keeps next-open/intraday exits
    so both phases share each bar. Scheduled-clock strategies draw theirs from a separate
    stream (the loop reads their non-intraday levels on physical rows)."""
    rng = np.random.default_rng(23000 + seed)
    clock_rng = np.random.default_rng([23000, seed])
    out = [strategies[0]]
    for strategy in strategies[1:]:
        changes: dict[str, Any] = {}
        draw = rng.random()
        if draw < 0.35:
            changes["exit_time"] = "this_close"
        elif draw < 0.55:
            changes["exit_time"] = "next_close"
        if rng.random() < 0.2:
            changes["exit_rule"] = str(rng.choice(_CLOSE_RULES))
        clocked = getattr(strategy, "decision_timeframe", None) is not None
        for family in ("stop", "limit"):
            if getattr(strategy, f"exit_{family}") is not None:
                changes[f"exit_{family}_time"] = str((clock_rng if clocked else rng).choice(
                    ["intraday", "intraday", "this_close", "next_close", "next_open"]))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    if rng.random() < 0.1:
        options["exit_time"] = "this_close"
    if rng.random() < 0.25:
        options["allow_exit_rule_on_entry_bar"] = False
    if rng.random() < 0.3:
        options["stop_slip_bps"] = 5.0
    if rng.random() < 0.3:
        options["limit_slip_bps"] = 1.5
    return out, frame, options


def tracker_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Tracker strategies over a subset-A, run-mode or Python-selector case, from a
    ninth generator: trackers take no cash or exposure, skip the account caps, keep a
    net curve and their own equity base, and re-enter only their own exited cells."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(25000 + seed)
    s = len(strategies)
    count = 2 if (s >= 4 and rng.random() < 0.4) else 1
    tracked = sorted(int(k) for k in rng.choice(s, size=min(count, s - 1), replace=False))
    real = [k for k in range(s) if k not in tracked]
    out = list(strategies)
    frame = frame.copy()
    for k in tracked:
        changes: dict[str, Any] = {"is_tracker": True}
        twin = strategies[real[int(rng.integers(0, len(real)))]]
        if rng.random() < 0.35:  # same-side twin: competes for the same symbols
            changes.update(entry_setup=twin.entry_setup, setup_score=twin.setup_score, side=twin.side)
        elif rng.random() < 0.2 and twin.entry_limit is None and twin.entry_stop is None:
            opposite = "short" if twin.side == "long" else "long"
            changes.update(entry_setup=twin.entry_setup, setup_score=twin.setup_score, side=opposite,
                           exit_stop=None, exit_limit=None, setup_skip=None)
            options["allow_opposite_same_sym"] = False
        if rng.random() < 0.6:
            changes.update(qty_type="percent", quantity=float(rng.choice([0.6, 0.8, 1.0])),
                           max_positions=int(rng.integers(3, 7)))
        if rng.random() < 0.4:
            changes["allocation"] = float(rng.choice([0.2, 0.5]))
        if rng.random() < 0.3:
            changes["qty_price"] = "order_price"
        if rng.random() < 0.4:
            changes["entry_skip"] = str(rng.choice(["Equity < 40000", "PosCount >= 2 | (Equity > 60000)"]))
        out[k] = dataclasses.replace(out[k], **changes)
    if rng.random() < 0.7:
        if family == "subset_a":
            options[str(rng.choice(["max_long_net_exposure", "max_net_exposure"]))] = float(
                rng.choice([20_000.0, 40_000.0]))
            options["max_symbol_exposure"] = 0.05
        else:
            options.update(min_free_cash=20_000.0, max_new_entries=int(rng.integers(1, 3)))
    if rng.random() < 0.5:
        options["rt_skip_zero_volume_fills"] = True
        zero = rng.random(len(frame)) < 0.05
        frame.loc[zero, "V"] = 0.0
    if rng.random() < 0.5:
        options["block_same_bar_reentry"] = bool(rng.random() < 0.3)
        for k in tracked + real[:1]:
            short = out[k].side == "short"
            if out[k].exit_stop is None:
                out[k] = dataclasses.replace(out[k], exit_stop="FillPrice * 1.01" if short else "FillPrice * 0.99")
    if rng.random() < 0.7:
        options["fee_model"] = "commission"
        options["commission_fixed"] = float(rng.choice([1.0, 2.5]))
        if rng.random() < 0.4:
            out[tracked[0]] = dataclasses.replace(out[tracked[0]], commission="0.5 + 0.25 * PosCount")
    if rng.random() < 0.3 and family != "subset_a":
        groups = list(options.get("stats_groups") or [])
        groups.append({"name": "trk", "strategies": "ALL", "max_same_symbol": 1})
        options["stats_groups"] = groups
    return out, frame, options, capital


_AMBIGUITY_MODES = ("default", "stop", "target", "neither")


def event_realism_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Event realism over a subset-A, run-mode or Python-selector case, from a tenth
    generator: halts, LULD, short locates, SSR and borrow block fills, spread,
    borrow and participation costs move prices, and zero volume stops both paths."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(27000 + seed)
    frame = frame.copy()
    rows = len(frame)
    dates = frame.index.get_level_values(0)
    symbols = frame.index.get_level_values(1)
    unique_dates = np.sort(dates.unique())
    late = dates >= unique_dates[len(unique_dates) // 5]
    frame["SpreadBps"] = np.where(rng.random(rows) < 0.2, 0.0, rng.uniform(0.0, 80.0, rows))
    halt = np.zeros(rows)
    for symbol in sorted(set(symbols)):
        own = np.flatnonzero((symbols == symbol) & late)
        for start in np.flatnonzero(rng.random(own.size) < 0.02):
            halt[own[start:start + int(rng.integers(1, 4))]] = 1.0
    if rng.random() < 0.3:  # a halt on the last date blocks the end-of-data liquidation
        halt[(dates == unique_dates[-1]) & (symbols == min(set(symbols)))] = 1.0
    frame["HaltState"] = halt
    frame["LuldState"] = np.where(late & (rng.random(rows) < 0.02), 1.0, 0.0)
    frame["CanShort"] = np.where(rng.random(rows) < 0.2, 0.0, 1.0)
    frame["SsrActive"] = np.where(rng.random(rows) < 0.15, 1.0, 0.0)
    frame["BorrowFee"] = rng.uniform(-5.0, 60.0, rows)  # negatives exercise the clamp at zero
    participation = float(rng.choice([0.0, 25.0, 3000.0, 1e-8]))
    options.update(event_realism=True,
                   event_realism_spread_slippage_factor=float(rng.choice([0.0, 0.5, 1.0])),
                   event_realism_participation_bps=participation,
                   event_realism_ambiguity_mode=str(rng.choice(_AMBIGUITY_MODES)),
                   ambiguity_mode=str(rng.choice(_AMBIGUITY_MODES)))
    if participation > 0.0 and rng.random() < 0.85:  # the rest keep zero volume and raise
        volume = frame["V"].to_numpy(dtype=np.float64)
        frame["V"] = np.where(volume > 0.0, volume, 50_000.0)
    return strategies, frame, options, capital


_CAP_KEYS = ("max_long_net_exposure", "max_short_net_exposure", "min_net_exposure",
             "max_net_exposure", "max_gross_exposure")


def allocation_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Allocation bases, weight exposure caps and value sizing over a subset-A, run-mode
    or Python-selector case, from an eleventh generator: cash or strategy-equity sizing
    bases, caps given as fractions of the bar's equity, and Money or Fraction quantities."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(33000 + seed)
    base = str(rng.choice(["portfolio_equity", "cash", "strategy_equity", "no_combined"]))
    if base == "no_combined":
        options["use_combined_equity"] = False
    elif base != "portfolio_equity":
        options["alloc_base_mode"] = base
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if base in ("strategy_equity", "no_combined"):  # OrderPrice then needs combined equity
            changes["qty_price"] = None
        if strategy.qty_type == "percent" and rng.random() < 0.6:
            changes.update(quantity=float(rng.choice([0.3, 0.45, 0.6])), max_positions=int(rng.integers(3, 6)))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    if rng.random() < 0.6:
        for key in _CAP_KEYS:
            options.pop(key, None)
        options["exposure_mode"] = "weight"
        options["max_long_net_exposure"] = float(rng.choice([0.3, 0.6, 1.2]))
        if rng.random() < 0.5:
            options["max_net_exposure"] = float(rng.choice([0.4, 0.8]))
        if rng.random() < 0.4:
            options["max_gross_exposure"] = float(rng.choice([0.8, 1.5]))
        if any(st.side == "short" for st in out):
            if rng.random() < 0.5:
                options["max_short_net_exposure"] = float(rng.choice([0.2, 0.5]))
            if rng.random() < 0.3:
                options["min_net_exposure"] = -0.3
    # Money and Fraction sizing from a seventeenth generator (dollars, or a share of cash);
    # the compiler admits them only without a decision clock
    qt_rng = np.random.default_rng(45000 + seed)
    for k, strategy in enumerate(out):
        if qt_rng.random() < 0.35 and getattr(strategy, "decision_timeframe", None) is None:
            if qt_rng.random() < 0.5:
                out[k] = dataclasses.replace(strategy, qty_type="money",
                                             quantity=float(qt_rng.choice([2_000.0, 5_000.0, 8_000.0])))
            else:
                out[k] = dataclasses.replace(strategy, qty_type="fraction",
                                             quantity=float(qt_rng.choice([0.05, 0.15, 0.3])))
    return out, frame, options, capital


def capital_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Capital sizing over a subset-A, run-mode, Python-selector or tracker case, from a
    twelfth generator: a capital factor or a fixed sizing capital scales the sizing
    bases, the entry budget and the exposure ratios; a crash can push the account
    equity to zero or below, which blocks new exposure until it recovers."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(35000 + seed)
    crash = bool(rng.random() < 0.3)
    if crash:
        options["capital_factor"] = 4.0
    elif rng.random() < 0.6:
        options["capital_factor"] = float(rng.choice([0.5, 2.0, 4.0]))
    else:
        options["fixed_sizing_capital"] = float(rng.choice([20_000.0, 250_000.0]))
    if rng.random() < 0.2:  # leverage stays off (max below 1) but scales the budget
        options.update(enable_leverage=True, max_leverage=0.5)
    out = []
    for strategy in strategies:
        if strategy.qty_type == "percent" and (crash or rng.random() < 0.6):
            quantity = 0.5 if crash else float(rng.choice([0.25, 0.4, 0.6]))
            strategy = dataclasses.replace(strategy, quantity=quantity, max_positions=int(rng.integers(3, 6)))
        out.append(strategy)
    if crash:  # every price falls to 30% from the middle bar and recovers at three quarters
        for key in (*_CAP_KEYS, "max_invested", "max_long_invested"):
            options.pop(key, None)  # dollar caps would keep the positions small
        frame = frame.copy()
        dates = frame.index.get_level_values(0)
        unique_dates = np.sort(dates.unique())
        hit = (dates >= unique_dates[len(unique_dates) // 2]) & (dates < unique_dates[3 * len(unique_dates) // 4])
        for column in ("O", "H", "L", "C"):
            frame.loc[hit, column] = frame.loc[hit, column] * 0.3
    return out, frame, options, capital


def prev_close_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The previous close equity as the allocation bases and/or as SetupSkip's Equity and
    exposure denominator, from a fiftieth generator (capital sizing caps both)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"),
             "capital": lambda s: capital_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(105000 + seed)
    draw = rng.random()
    if draw < 0.7:
        options["setupskip_uses_prev_close_equity"] = True
        # an Equity threshold near the capital, so the previous close and the open disagree
        strategies = [dataclasses.replace(st, setup_skip=f"Equity < {capital * float(rng.choice([0.99, 1.0, 1.01]))}")
                      if getattr(st, "setup_skip", None) is None and rng.random() < 0.6 else st
                      for st in strategies]
    if draw > 0.4:
        options["alloc_uses_prev_close_equity"] = True
    return strategies, frame, options, capital


def excursion_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """track_excursions (per-trade MAE/MFE from the bar's range) over the corpus families:
    partial exits keep the running values, pyramid adds and spill remainders keep them too,
    and coarse bindings read the Daily range."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"),
             "partial": lambda s: partial_exit_case(s, "subset_a"),
             "pyramid": lambda s: pyramid_case(s, "subset_a"),
             "spill": lambda s: spill_case(s, "mode"),
             "coarse": lambda s: coarse_case(s, "range")}[family]
    strategies, frame, options, capital = build(seed)
    options["track_excursions"] = True
    return strategies, frame, options, capital


_NEXT_CLOSE_FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "capital", "quantity",
                        "latency", "spill", "pyramid", "category", "event", "hetero", "partial",
                        "setup_skip", "coarse")


def next_close_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """NextClose entries over the corpus families, from a fifty-first generator (salted with
    the family): the setup bar's signal fills at the entry bar's close (market, or a stop/limit
    judged at the close only, never a working order), sized at the open context with the
    setup bar's close as the order price; on a coarser decision clock the market entry fills
    at the close of the next owner period and sizes from the decision row's recorded equity
    and cash. Most strategies convert, the first on half the draws, so NextClose shares bars
    with NextOpen, Intraday and ThisClose entries; fill latency is dropped (NC-7: refused)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"),
             "cash": lambda s: shared_cash_case(s, "mode"),
             "capital": lambda s: capital_case(s, "mode"),
             "quantity": lambda s: quantity_case(s, "mode"),
             "latency": lambda s: fill_latency_case(s, "subset_a"),
             "spill": lambda s: spill_case(s, "mode"),
             "pyramid": lambda s: pyramid_case(s, "subset_a"),
             "category": lambda s: category_case(s, "subset_a"),
             "event": lambda s: event_realism_case(s, "mode"),
             "hetero": hetero_session_case,
             "partial": lambda s: partial_exit_case(s, "mode"),
             "setup_skip": lambda s: setup_skip_case(s, "subset_a"),
             "coarse": lambda s: coarse_case(s, "mixed")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([103000, seed, _NEXT_CLOSE_FAMILIES.index(family)])
    hourly = options.get("timeframe") not in (None, "1d", "daily")
    out = []
    any_clocked = False
    for index, strategy in enumerate(strategies):
        last_chance = index == len(strategies) - 1 and not any(st.entry_time == "next_close" for st in out)
        if rng.random() >= (0.5 if index == 0 else 0.75) and not last_chance:
            out.append(strategy)
            continue
        # any decision clock on intraday bars may run scheduled (a coarser peer schedules them all)
        clocked = hourly and getattr(strategy, "decision_timeframe", None) is not None
        price = strategy.entry_limit is not None or strategy.entry_stop is not None
        changes: dict[str, Any] = {"entry_time": "next_close"}
        if clocked:
            # a scheduled clock takes market Shares/Percent NextClose entries only (compiler)
            if str(strategy.qty_type or "shares") not in ("shares", "percent"):
                out.append(strategy)
                continue
            changes.update(entry_limit=None, entry_stop=None, limit_extra=None)
            any_clocked = True
        elif price and rng.random() < 0.4:
            # a level the entry bar's close can reach, from the setup bar
            short = strategy.side == "short"
            if strategy.entry_limit is not None:
                changes["entry_limit"] = "C * 1.002" if short else "C * 0.998"
            else:
                changes["entry_stop"] = "C * 0.998" if short else "C * 1.002"
        out.append(dataclasses.replace(strategy, **changes))
    if any_clocked:
        # a scheduled NextClose order whose decision row precedes the first simulated bar
        # raises in the loop; the unit tests pin that path
        options.pop("analysis_start", None)
    # NC-7 (owner 2026-10-02): fill latency with NextClose entries is a compile error, so the
    # latency family keeps its latency-drawn strategies and runs without the latency
    options.pop("fill_latency_bars", None)
    rng.random()  # was entry_quantity_expr_timing="fill_bar", a refused look-ahead option (Wave Q4)
    if rng.random() < 0.3:
        options["open_slip_bps"] = 3.0  # market NextClose fills take the open slippage
    return out, frame, options, capital


_MIXED_CLOCK_FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "capital", "quantity",
                         "spill", "pyramid", "category", "event", "partial", "setup_skip", "caps",
                         "dividend", "exit_cap")


def _mixed_clock_builders() -> dict[str, Any]:
    return {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
            "tracker": lambda s: tracker_case(s, "mode"),
            "cash": lambda s: shared_cash_case(s, "mode"),
            "capital": lambda s: capital_case(s, "mode"),
            "quantity": lambda s: quantity_case(s, "mode"),
            "spill": lambda s: spill_case(s, "mode"),
            "pyramid": lambda s: pyramid_case(s, "mode"),
            "category": lambda s: category_case(s, "mode"),
            "event": lambda s: event_realism_case(s, "mode"),
            "partial": lambda s: partial_exit_case(s, "mode"),
            "setup_skip": lambda s: setup_skip_case(s, "mode"),
            "caps": lambda s: group_caps_case(s, "subset_a"),
            "dividend": lambda s: dividend_case(s, "mode"),
            "exit_cap": lambda s: exit_cap_case(s, "mode")}


def _hourly_draw(seed: int, family: str) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The family's first hourly draw at seed, seed + 997, seed + 1994, ... (a coarser
    decision clock needs intraday bars; subset-A draws are hourly about a third of the time)."""
    build = _mixed_clock_builders()[family]
    for k in range(64):
        strategies, frame, options, capital = build(seed + 997 * k)
        if options.get("timeframe") == "1h":
            return strategies, frame, options, capital
    raise AssertionError("no hourly draw")


def mixed_clock_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Mixed clocks over the corpus families, from a fifty-second generator (salted with the
    family): every real strategy runs unclocked on the hourly grid while one or two trackers
    run on a coarser decision clock (1d, sometimes 4h), so each pass holds scheduled price
    orders with owner-period expiry beside ordinary working orders. The tracker is a
    converted strategy or a twin of a real one; an unclocked tracker sometimes stays beside
    it."""
    strategies, frame, options, capital = _hourly_draw(seed, family)
    rng = np.random.default_rng([109000, seed, _MIXED_CLOCK_FAMILIES.index(family)])
    out = [dataclasses.replace(st, decision_timeframe=None)
           if getattr(st, "decision_timeframe", None) is not None else st for st in strategies]
    real = [k for k, st in enumerate(out) if not getattr(st, "is_tracker", False)]
    trackers = [k for k, st in enumerate(out) if getattr(st, "is_tracker", False)]
    picks: list[int] = []
    if trackers and rng.random() < 0.6:
        picks.append(trackers[int(rng.integers(0, len(trackers)))])  # an existing tracker
    elif len(real) > 1 and rng.random() < 0.5:
        k = real[int(rng.integers(1, len(real)))]  # a converted strategy (s0 stays real)
        out[k] = dataclasses.replace(out[k], is_tracker=True)
        picks.append(k)
    else:
        twin = out[real[int(rng.integers(0, len(real)))]]  # a twin competing for its symbols
        out.append(dataclasses.replace(twin, name=f"trk{len(out)}", is_tracker=True))
        picks.append(len(out) - 1)
    if rng.random() < 0.25:
        twin = out[real[int(rng.integers(0, len(real)))]]
        out.append(dataclasses.replace(twin, name=f"trk{len(out)}", is_tracker=True,
                                       side="short" if twin.side == "long" else "long",
                                       setup_skip=None))
        picks.append(len(out) - 1)
    for k in picks:
        st = out[k]
        short = st.side == "short"
        changes: dict[str, Any] = {
            "decision_timeframe": "1d" if rng.random() < 0.75 else "4h",
            # a scheduled clock keeps intraday exit levels and a market NextClose only
            "exit_stop_time": None, "exit_limit_time": None,
        }
        if st.entry_time == "next_close":
            changes["entry_time"] = "next_open"
        if st.setup_skip is not None and "OrderNetExp" in str(st.setup_skip):
            changes["setup_skip"] = None  # a clocked SetupSkip cannot name it in the loop
        if st.entry_limit is None and st.entry_stop is None and rng.random() < 0.5:
            # a scheduled price order: stored prices, owner-period expiry
            changes["entry_time"] = None
            if rng.random() < 0.5:
                changes["entry_limit"] = "C * 1.004" if short else "C * 0.996"
            else:
                changes["entry_stop"] = "Lowest(L, 3)" if short else "Highest(H, 3)"
        out[k] = dataclasses.replace(st, **changes)
    options.pop("fill_latency_bars", None)  # the compiler refuses latency on a clock
    return out, frame, options, capital


_SCORE_FAMILIES = ("selector", "tracker", "cash", "capital", "category", "setup_skip", "entry_setup",
                   "latency", "quantity", "rt_mode", "rt_tracker", "hetero")
_SCORE_FORMULAS = (
    # no indicator calls: a StrategyScore's indicators are not precomputed (compile KeyError)
    "C", "C / C[1] - 1", "(O - C[2]) * 100", "C / O", "StrategyEquity / 1000",
    "-StrategyDrawdown * 100", "PosCount - PendingCount", "NetExp * 10 + C / C[1]",
    "if(C > O, 2, 1)", "1 / (PosCount - 1)", "Equity / Cash", "StrategyEquity - Equity + PendingCount",
)


def strategy_score_py_case(seed: int, family: str = "selector") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """StrategyScores beyond the static RealTest ones, from a fifty-third generator (salted
    with the family): static scores under the Python selectors (sequential, turns, global),
    which permute every strategy row of their allocator by the scores (Extern ids remapped),
    and score formulas under every selector, evaluated once per bar before the allocation
    at the open context (StrategyEquity / StrategyDrawdown from the previous close, the
    setup row of the first candidate symbol on a clock, else of symbol 0); a non-finite
    value warns and counts as 0. Ties keep the configuration order."""
    build = {"selector": selector_case,
             "tracker": lambda s: tracker_case(s, "selector"),
             "cash": lambda s: shared_cash_case(s, "selector"),
             "capital": lambda s: capital_case(s, "selector"),
             "category": lambda s: category_case(s, "selector"),
             "setup_skip": lambda s: setup_skip_case(s, "selector"),
             "entry_setup": lambda s: entry_setup_case(s, "selector"),
             "latency": lambda s: fill_latency_case(s, "selector"),
             "quantity": lambda s: quantity_case(s, "selector"),
             "rt_mode": mode_case,
             "rt_tracker": lambda s: tracker_case(s, "mode"),
             "hetero": hetero_session_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([111000, seed, _SCORE_FAMILIES.index(family)])
    realtest = options.get("selector_mode", "realtest") == "realtest"
    dyn_share = 0.8 if realtest else 0.35  # static RealTest scores are covered by strategy_score_case
    out = []
    for strategy in strategies:
        if rng.random() < dyn_share:
            score: Any = str(rng.choice(_SCORE_FORMULAS))
        else:
            score = float(rng.choice([0.0, 1.0, 2.0, 5.0, -1.0]))
        out.append(dataclasses.replace(strategy, strategy_score=score))
    if all(isinstance(st.strategy_score, float) and st.strategy_score == 0.0 for st in out):
        out[-1] = dataclasses.replace(out[-1], strategy_score="C" if realtest else 3.0)
    if realtest and not any(isinstance(st.strategy_score, str) for st in out):
        out[0] = dataclasses.replace(out[0], strategy_score=str(rng.choice(_SCORE_FORMULAS)))
    if rng.random() < 0.7:
        # contention for symbols, so the order decides who gets one (per-strategy capacity
        # alone never makes the strategy order matter)
        options["allow_multi_strategy_same_symbol"] = False
    return out, frame, options, capital


_SNAPSHOT_FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "capital", "pyramid", "latency",
                      "partial", "spill", "exit_cap", "hetero", "margin", "funding", "split", "dividend",
                      "point_value")
_SNAPSHOT_RULES = (
    "StrategyM2M < -0.002 * StrategyEquity", "StrategyM2M > 0.003 * StrategyEquity",
    "StrategyDrawdown > 0.004", "StrategyMAE < -0.004 * StrategyEquity",
    "StrategyMFE > 0.006 * StrategyEquity", "StrategyDrawdownDlr > 0.003 * StrategyEquity",
    "StrategyDrawdownBars >= 3", "(StrategyM2M < 0) and BarsHeld >= 2",
    "StrategyEquity < Equity * 0.2 or BarsHeld >= 5",
)
_SNAPSHOT_STOPS = {
    "long": ("FillPrice * (0.97 + 0.02 * (StrategyM2M > 0))",
             "FillPrice * (0.96 + 0.01 * (StrategyDrawdown < 0.002))"),
    "short": ("FillPrice * (1.03 - 0.02 * (StrategyM2M > 0))",
              "FillPrice * (1.04 - 0.01 * (StrategyDrawdown < 0.002))"),
}
_SNAPSHOT_LIMITS = {
    "long": ("FillPrice * (1.06 - 0.03 * (StrategyMFE > 0.004 * StrategyEquity))",),
    "short": ("FillPrice * (0.94 + 0.03 * (StrategyMFE > 0.004 * StrategyEquity))",),
}
_SNAPSHOT_NAMES = re.compile(r"Strategy(M2M|MAE|MFE|Equity|DrawdownDlr|DrawdownBars|Drawdown)\b")


def strategy_snapshot_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Strategy runtime snapshots (StrategyM2M, StrategyMAE/MFE, StrategyEquity, StrategyDrawdown,
    StrategyDrawdownDlr/Bars) in FlatExpr exit rules and runtime ExitStop / ExitLimit levels, from
    a fifty-fourth generator (salted with the family): the strategy's live positions marked at
    the formula bar's close (MAE/MFE at its low/high, times the point value), its realized PnL, or its
    cash bucket with separate accounts, against the previous close's peak. Exit rules run at the
    open (next_open), this_close or next_close, so the snapshot is read at every exit phase,
    after same-bar entries, re-entries, latency fills, pyramid adds, partial and capped exits."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"),
             "cash": lambda s: shared_cash_case(s, "mode"),
             "capital": lambda s: capital_case(s, "subset_a"),
             "pyramid": lambda s: pyramid_case(s, "subset_a"),
             "latency": lambda s: fill_latency_case(s, "subset_a"),
             "partial": lambda s: partial_exit_case(s, "mode"),
             "spill": lambda s: spill_case(s, "mode"),
             "exit_cap": lambda s: exit_cap_case(s, "mode"),
             "hetero": hetero_session_case,
             "margin": lambda s: margin_case(s, "subset_a"),  # under cash_flow_inputs()
             "funding": lambda s: funding_case(s, "tracker"),
             "split": lambda s: split_case(s, "mode"),  # under corporate_action_inputs()
             "dividend": lambda s: dividend_case(s, "mode"),
             "point_value": mode_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([113000, seed, _SNAPSHOT_FAMILIES.index(family)])
    if family == "point_value":
        _set_point_value(options, float(rng.choice([0.5, 2.0, 50.0])))
    out = []
    for index, strategy in enumerate(strategies):
        last_chance = index == len(strategies) - 1 and not any(_SNAPSHOT_NAMES.search(_texts(st)) for st in out)
        if rng.random() >= 0.7 and not last_chance:
            out.append(strategy)
            continue
        side = "short" if strategy.side == "short" else "long"
        changes: dict[str, Any] = {}
        draw = rng.random()
        if draw < 0.6 or last_chance:
            changes["exit_rule"] = str(rng.choice(_SNAPSHOT_RULES))
            if rng.random() < 0.5:
                changes["exit_time"] = str(rng.choice(["next_open", "this_close", "next_close"]))
        if draw >= 0.3:
            changes["exit_stop"] = str(rng.choice(_SNAPSHOT_STOPS[side]))
        if rng.random() < 0.35:
            changes["exit_limit"] = str(rng.choice(_SNAPSHOT_LIMITS[side]))
        out.append(dataclasses.replace(strategy, **changes))
    if rng.random() < 0.3:
        options["allow_exit_rule_on_entry_bar"] = False
    return out, frame, options, capital


def _texts(strategy: Any) -> str:
    return " ".join(str(getattr(strategy, k, "") or "") for k in ("exit_rule", "exit_stop", "exit_limit"))


_SHARE_QTY = ("0.1 * Equity / C", "Cash * 0.05 / C", "if(PosCount + PendingCount >= 2, 5, 20) + 0 * Cash",
              "10 / (PosCount - 1) + 0 * Equity", "30 / (1 + PositionSum(FillFraction))",
              "20 - 5 * PositionSum(FillFraction, symbol)")
_PERCENT_QTY = ("0.1 + 0.05 * (NetExp < 0.5) + 0 * Equity", "0.3 / (1 + PosCount) + 0 * Cash",
                "0.2 / (1 + PositionSum(FillFraction))")


_QTY_FINAL = ("Cash * 0.02 / C", "if(PosCount >= 2, 5, 15) + 0 * Equity", "(Equity * 0.03 / C) // 1",
              "8 / (PendingCount - 1)", "C * 0 + 40")


def quantity_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Runtime quantity formulas and QtyFinal over a subset-A, run-mode, Python-selector
    or tracker case, from a thirteenth generator: formulas of the sizing bases, the
    position and pending counts (the allocator's live counts versus a fill pass's
    snapshot), the exposures and PositionSum, some non-finite (a warning and no entry)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(37000 + seed)
    out = []
    for strategy in strategies:
        if rng.random() < 0.6:
            forms = _PERCENT_QTY if strategy.qty_type == "percent" else _SHARE_QTY
            strategy = dataclasses.replace(strategy, quantity_expr=str(rng.choice(forms)))
        out.append(strategy)
    rng.random()  # was entry_quantity_expr_timing="fill_bar", a refused look-ahead option (Wave Q4)
    # QtyFinal from a fourteenth generator: it replaces the sized shares, floors them to
    # the rounding step, and clamps longs to the cash; StatsGroup caps stay on the loop
    qf_rng = np.random.default_rng(39000 + seed)
    if qf_rng.random() < 0.6:
        for k, strategy in enumerate(out):
            if qf_rng.random() < 0.5:
                out[k] = dataclasses.replace(strategy, qty_final=str(qf_rng.choice(_QTY_FINAL)))
        options.pop("rt_group_caps", None)
        groups = [g for g in options.get("stats_groups") or [] if "max_entries" in g]
        if groups:
            options["stats_groups"] = groups
        else:
            options.pop("stats_groups", None)
        if qf_rng.random() < 0.3:
            options["qty_round_step"] = float(qf_rng.choice([1.0, 5.0]))
        if qf_rng.random() < 0.3:
            capital = 20_000.0  # the long clamp binds
    return out, frame, options, capital


def ledger_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The account ledger audit over a subset-A, run-mode, Python-selector, tracker or
    capital-sizing case: every trade principal, fee, realized PnL and mark event."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"), "capital": lambda s: capital_case(s, "selector")}[family]
    strategies, frame, options, capital = build(seed)
    options["account_ledger_audit"] = True
    return strategies, frame, options, capital


_CASH_ENTRY_SKIPS = ("Cash < 15000", "Cash < 0.2 * Equity", "(Cash < 8000) | (PosCount >= 3)")
_CASH_SETUP_SKIPS = {"long": "(Combined(PositionSum(side < 0, symbol)) > 0) | (Cash < 12000)",
                     "short": "(Combined(PositionSum(side > 0, symbol)) > 0) | (Cash < 12000)"}
_CASH_RULES = ("Cash < 5000 or BarsHeld >= 5", "BarsHeld >= 3 and Cash > 30000")
_CASH_STOPS = {"long": "FillPrice * (0.96 + 0.0 * Cash)", "short": "FillPrice * (1.04 + 0.0 * Cash)"}


def shared_cash_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Separate strategy accounts (shared_cash=False) over a subset-A, run-mode,
    Python-selector, tracker, capital-sizing or runtime-quantity case, from a fifteenth
    generator: allocations split the capital into buckets, and EntrySkip, SetupSkip,
    MaxSetups, exit rules and exit stops read the strategy's own Cash."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"), "capital": lambda s: capital_case(s, "mode"),
             "quantity": lambda s: quantity_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(41000 + seed)
    options["shared_cash"] = False
    real = [k for k, st in enumerate(strategies) if not getattr(st, "is_tracker", False)]
    out = list(strategies)
    if rng.random() < 0.45:  # allocations summing to 60% or 100%, sometimes one at zero
        weights = rng.dirichlet(np.ones(len(real))) * float(rng.choice([0.6, 1.0]))
        if len(real) > 1 and rng.random() < 0.25:
            weights[int(rng.integers(0, len(real)))] = 0.0
        for k, weight in zip(real, weights):
            out[k] = dataclasses.replace(out[k], allocation=float(np.floor(weight * 1000) / 1000))
    for k, st in enumerate(out):
        changes: dict[str, Any] = {}
        side = "short" if st.side == "short" else "long"
        if rng.random() < 0.25 and getattr(st, "entry_skip", None) is None:
            changes["entry_skip"] = str(rng.choice(_CASH_ENTRY_SKIPS))
        if rng.random() < 0.2:
            changes["setup_skip"] = _CASH_SETUP_SKIPS[side]
        if rng.random() < 0.15 and getattr(st, "max_setups", None) is None:
            changes["max_setups"] = "1 + (Cash > 20000) + (Cash > 40000)"
        if rng.random() < 0.2:
            changes["exit_rule"] = str(rng.choice(_CASH_RULES))
        if rng.random() < 0.15 and st.exit_stop is None:
            changes["exit_stop"] = _CASH_STOPS[side]
        if changes:
            out[k] = dataclasses.replace(st, **changes)
    if rng.random() < 0.3:
        options["min_free_cash"] = float(rng.choice([2_000.0, 8_000.0]))
    if rng.random() < 0.3:
        base = str(rng.choice(["strategy_equity", "no_combined", "cash"]))
        if base == "no_combined":
            options["use_combined_equity"] = False
        else:
            options["alloc_base_mode"] = base
        if base in ("strategy_equity", "no_combined"):
            out = [dataclasses.replace(st, qty_price=None) for st in out]
    if rng.random() < 0.25:
        capital = float(rng.choice([20_000.0, 40_000.0]))
    return out, frame, options, capital


_RT_ENTRY_FORMS = (
    "({setup}) and Extern(@{other}, Shares == 0)",
    "({setup}) and (Extern(@{other}, Shares == 0) or C > O)",
    "({setup}) and Extern(@combined, PositionSum(1)) < {cap}",
    "({setup}) and Extern(@{other}, PositionSum(1, symbol)) == 0",
    "({setup}) and PositionSum(side > 0, symbol) == 0 and Extern(@{other}, Shares == 0)",
    "gflag and ({setup}) and Extern(@{other}, Shares == 0)",
    "({setup}) and Extern(@combined, PositionSum(FillFraction)) < 0.8",
    "({setup}) and Extern(@{other}, Shares == 0) * (okflag / ezero)",
    "esflag and Extern(@combined, PositionSum(1)) < {cap}",
)


_RT_SCOPE_ENTRY_FORMS = (
    "({setup}) and Extern(@{other}, PosCount) < 2",
    "({setup}) and Extern(@combined, NetExp) < 0.5",
    "({setup}) and Extern(@{other}, Cash) > 0",
    "({setup}) and Extern(@{other}, S.Positions + S.Pending) <= 2",
)
_RT_SCORE_FORMS = (
    "ROC(C, 5) - 0.01 * Extern(@combined, PositionSum(1))",
    "C / MA(C, 10) - Extern(@{other}, NetExp)",
    "-ROC(C, 3) + 0.001 * Extern(@{other}, PendingCount)",
    "ROC(C, 5) * Extern(@combined, Equity) / ezero",
    "ROC(C, 5) + Extern(@{other}, StrategyEntries) - Extern(@{other}, StrategyExits)",
    "ROC(C, 3) + 0 * Extern(@{other}, StrategyM2M) + Extern(@{other}, LongExp - ShortExp)",
)
_SCOPE_ENTRY_SKIPS = (
    "Extern(@{other}, PositionSum(1)) > 0",
    "Extern(@{other}, S.Positions) + Extern(@{second}, S.Positions) > 1",
    "Extern(@combined, GrossExp) > 0.6",
    "Extern(@{other}, Shares + 0) > 0",
    "Extern(@{other}, StrategyWinPct + StrategyM2M / 1000) < 0",
)


def entry_setup_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Runtime entry setups and setup scores over a subset-A, run-mode, Python-selector or
    tracker case, from a sixteenth generator: flat Extern position gates, combined and
    named-scope PositionSum, a static gate with NaN cells in front of a runtime clause,
    non-finite top-level values (no signal), and scoped member values in setups, scores
    and EntrySkip."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(43000 + seed)
    frame = frame.copy()
    draw = rng.random(len(frame))
    frame["gflag"] = np.where(draw < 0.08, np.nan, (draw < 0.55).astype(np.float64))
    names = [st.name for st in strategies]
    out = []
    for strategy in strategies:
        if rng.random() < 0.6:
            form = str(rng.choice(_RT_ENTRY_FORMS))
            strategy = dataclasses.replace(strategy, entry_setup=form.format(
                setup=strategy.entry_setup, other=str(rng.choice(names)), cap=int(rng.choice([2, 3, 5]))))
        out.append(strategy)
    # scoped values (member counts, exposures, equity, cash, marks, period stats) in entry
    # setups, setup scores and EntrySkip, drawn after the forms above
    for k, strategy in enumerate(out):
        changes: dict[str, Any] = {}
        other = str(rng.choice(names))
        if rng.random() < 0.3:
            changes["entry_setup"] = str(rng.choice(_RT_SCOPE_ENTRY_FORMS)).format(
                setup=strategy.entry_setup, other=other)
        if rng.random() < 0.4:
            changes["setup_score"] = str(rng.choice(_RT_SCORE_FORMS)).format(other=other)
        if rng.random() < 0.3 and getattr(strategy, "entry_skip", None) is None:
            changes["entry_skip"] = str(rng.choice(_SCOPE_ENTRY_SKIPS)).format(
                other=other, second=str(rng.choice(names)))
        if changes:
            out[k] = dataclasses.replace(strategy, **changes)
    return out, frame, options, capital


_LIMIT_EXTRAS = ("0.002 * C", "0.1 * rng5", "0.05 * okflag", "-0.01 * C", "(C - C) / ezero", "0.004 * H")


def limit_extra_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Limit extra over a subset-A, run-mode or Python-selector case, from an eighteenth
    generator: an intraday limit entry fills only when the bar trades through the limit
    by the extra (negative and non-finite extras count as zero)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(51000 + seed)
    out = []
    for strategy in strategies:
        if strategy.entry_limit is not None and rng.random() < 0.8:
            changes: dict[str, Any] = {"limit_extra": str(rng.choice(_LIMIT_EXTRAS))}
            if rng.random() < 0.5 and getattr(strategy, "decision_timeframe", None) is None:
                changes["entry_time"] = "intraday"
            strategy = dataclasses.replace(strategy, **changes)
        out.append(strategy)
    return out, frame, options, capital


_AST_RULES = ("C < C[BarsHeld]", "C > H[BarsHeld] * 1.01 or BarsHeld >= {k}",
              "(C - C[BarsHeld]) / C[BarsHeld] < -0.02", "L < L[BarsHeld] and BarsHeld >= 2",
              "C < rng5[BarsHeld] * 20 + C[BarsHeld] * 0 - 1e9 or BarsHeld >= 5")


def exit_rule_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Exit rules of the AST family (offsets by BarsHeld) over a subset-A, run-mode or
    Python-selector case, from a nineteenth generator."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(57000 + seed)
    out = []
    for strategy in strategies:
        if rng.random() < 0.6:
            strategy = dataclasses.replace(strategy, exit_rule=str(rng.choice(_AST_RULES)).format(
                k=int(rng.integers(3, 8))))
        out.append(strategy)
    return out, frame, options, capital


_SCOPED_SETUP_SKIPS = (
    "Extern(@{other}, PositionSum(1)) >= 2",
    "Extern(@{other}, PositionSum(1, symbol)) > 0",
    "Extern(@combined, Equity) < 99000",
    "Extern(@{other}, NetExp) > 0.25",
    "Extern(@{other}, S.Positions + S.Pending) >= 2",
    "(Combined(PositionSum(side < 0, symbol)) > 0) | (Extern(@{other}, LongExp - ShortExp) > 0.3)",
    "Extern(@combined, Cash) < 60000",
    "Extern(@{other}, StrategyM2M) < -50",
)
_RT_SCOPED_SETUP_SKIPS = (  # OrderSum reads the scheduled orders only in the RealTest allocation
    "Extern(@{other}, OrderSum(1)) >= 1",
    "Extern(@combined, PositionSum(1) + OrderSum(1)) >= 3",
    "Extern(@{other}, OrderSum(side * fillfraction)) > 0.05",
)


_FLAT_SETUP_SKIPS = (
    "NetExp > {cap}", "GrossExp > {cap} or PosCount + PendingCount >= 3", "(NetExp > {cap}) or (V < 30000)",
    "Equity < 97000 or Cash < 15000", "abs(OrderNetExp) > 0.05", "S.Entries >= 2 or S.WinPct > 0.6",
    "S.BPY != 252 and NetExp > {cap}", "(NetExp > {cap}) * okflag / ezero", "(NetExp > {cap}) / rbz",
)


def setup_skip_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """SetupSkip forms over a subset-A, run-mode or Python-selector case, from a twentieth
    generator: scoped Extern values and aggregates, OrderNetExp in the AST family (the
    loop reads 0.0), the full-RealTest-compatibility and library switches, and FlatExpr
    SetupSkips (symbol-invariant and symbol-dependent, with non-finite values)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(49000 + seed)
    names = [st.name for st in strategies]
    realtest = options.get("selector_mode", "realtest") == "realtest"
    forms = list(_SCOPED_SETUP_SKIPS) + (list(_RT_SCOPED_SETUP_SKIPS) if realtest else [])
    out = []
    for strategy in strategies:
        draw = rng.random()
        if draw < 0.6:
            strategy = dataclasses.replace(strategy, setup_skip=str(rng.choice(forms)).format(
                other=str(rng.choice(names))))
        elif draw < 0.75 and getattr(strategy, "decision_timeframe", None) is None:
            # (a clocked strategy's SetupSkip cannot name OrderNetExp in the loop)
            opposite = "side < 0" if strategy.side == "long" else "side > 0"
            strategy = dataclasses.replace(strategy, setup_skip=(
                f"(Combined(PositionSum({opposite}, symbol)) > 0) | (abs(OrderNetExp) > 0.000001)"))
        out.append(strategy)
    switch = rng.random()
    if switch < 0.2:
        options["full_rt_compatibility"] = True
    elif switch < 0.35:
        options["use_library_data_block"] = True
    # FlatExpr SetupSkips (runtime context, previous-period stats, bars per period,
    # OrderNetExp, non-finite values with and without a symbol), drawn after the above
    frame = frame.copy()
    dates = frame.index.get_level_values(0)
    unique_dates = dates.unique()
    frame["rbz"] = pd.Series(np.where(rng.random(len(unique_dates)) < 0.06, 0.0, 1.0),
                             index=unique_dates).reindex(dates).to_numpy()  # the same on every symbol
    for k, strategy in enumerate(out):
        if rng.random() < 0.45:
            form = str(rng.choice(_FLAT_SETUP_SKIPS))
            if "OrderNetExp" in form and getattr(strategy, "decision_timeframe", None) is not None:
                form = _FLAT_SETUP_SKIPS[0]  # (a clocked strategy's SetupSkip cannot name it in the loop)
            out[k] = dataclasses.replace(strategy, setup_skip=form.format(cap=float(rng.choice([0.3, 0.6, 0.9]))))
    return out, frame, options, capital


# constant fractions, BarsHeld / ExitNum / FillQty dependent, context reads, clamped (<0, >1)
# and non-finite forms (a zero divisor at BarsHeld 3, a NaN column)
_EXIT_QTYS = (
    "0.5", "0.25", "1", "0", "0.3 + 0.1 * BarsHeld", "if(ExitNum >= 1, 1, 0.5)",
    "if((FillQty >= 8) & (ExitNum == 0), 0.5, 1)", "1.5 - 0.5 * ExitNum", "-0.2 + 0.4 * ExitNum",
    "0.4 + 0.2 * (NetExp > 0.3)", "0.3 + 0.4 * (PosCount > 1) + 0.1 * PendingCount",
    "0.2 + 0.5 * (Cash > 50000) + 0 * Equity", "if(C > high_since_entry * 0.99, 0.5, 1)",
    "if(t_profit > 0, 0.5, 0.75)", "position_shares / (position_shares + 10)",
    "if(close_low_since_entry < FillPrice * IsExit, 0.5, 1)", "0.1 * t_bars_held + 0 * CorePnL + 0.3",
    "0.5 / (BarsHeld - 3)", "0.5 * okflag / ezero",
)
_NON_FINITE_QTYS = ("0.5 / (BarsHeld - 3)", "0.5 * okflag / ezero", "0.5 / (ExitNum - 1)",
                    "0.5 / (BarsHeld - BarsHeld) + 0 * C")


def partial_exit_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Partial exits over the corpus families, from a twenty-first generator: ExitQty,
    ExitStopQty and ExitLimitQty formulas (constant, history and context dependent,
    clamped to [0, 1], and non-finite: a warning and a full exit)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"), "session": hetero_session_case,
             "ledger": lambda s: ledger_case(s, "tracker"), "cash": lambda s: shared_cash_case(s, "capital"),
             "capital": lambda s: capital_case(s, "selector")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(53000 + seed)
    if "ezero" not in frame.columns:
        frame = frame.copy()
        frame["ezero"] = 1.0
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if rng.random() < 0.7:
            changes["exit_qty"] = str(rng.choice(_EXIT_QTYS))
        for kind in ("stop", "limit"):
            if getattr(strategy, f"exit_{kind}") is not None and rng.random() < 0.5:
                # a third of the order fractions are not finite on some bars (a full exit,
                # and a warning at every refresh and fill)
                pool = _NON_FINITE_QTYS if rng.random() < 0.35 else _EXIT_QTYS
                changes[f"exit_{kind}_qty"] = str(rng.choice(pool))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


# Every form sums comparisons and constants, so it is finite on every row (a comparison with NaN is
# False) and needs no indicator of its own (the loop only precomputes indicators used elsewhere);
# "2 * (...)" draws the exempt category 0 and the last form negative categories (-2, -1).
_CATEGORIES = ("1 + (sector > 1) + (sector > 2)", "1 + (C > C[5])", "2 * (C > C[3])", "3",
               "1 * (sector > 1) - 2")


def category_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Category caps and exposure groups over the corpus families, from a twenty-second
    generator: strategy Category/MaxSameCat (static and time-varying integer categories,
    0 exempt, explicit 0 caps), StatsGroup MaxSameCategory over named or wildcard members,
    or the legacy portfolio max_same_cat with symbol_categories; and dollar exposure
    groups that bind."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(55000 + seed)
    frame = frame.copy()
    symbols = sorted(set(frame.index.get_level_values("symbol")))
    frame["sector"] = [float(1 + symbols.index(sym) % 3) for sym in frame.index.get_level_values("symbol")]
    draw = rng.random()
    kind = "strategy" if draw < 0.55 else ("legacy" if draw < 0.8 else "groups_only")
    out = list(strategies)
    if kind == "strategy":
        for k, strategy in enumerate(out):
            if rng.random() < 0.8:
                changes: dict[str, Any] = {"category": str(rng.choice(_CATEGORIES))}
                if rng.random() < 0.8:
                    changes.update(max_same_cat=int(rng.choice([0, 1, 1, 2])),
                                   max_positions=max(int(strategy.max_positions), 3))
                out[k] = dataclasses.replace(strategy, **changes)
        if rng.random() < 0.5 and any(st.category is not None for st in out):
            members = ["ALL"] if rng.random() < 0.4 else [st.name for st in out[: max(2, len(out) - 1)]]
            options["stats_groups"] = [*(options.get("stats_groups") or []),
                                       {"name": "cat", "members": members,
                                        "max_same_category": int(rng.integers(1, 4))}]
    elif kind == "legacy":
        options["max_same_cat"] = int(rng.choice([1, 2]))
        options["symbol_categories"] = rng.integers(0, 3, len(symbols)).astype(np.int32)
    if kind == "groups_only" or rng.random() < 0.5:
        groups = []
        for _ in range(int(rng.integers(1, 3))):
            members = sorted(int(k) for k in rng.choice(len(out), size=int(rng.integers(1, len(out) + 1)),
                                                        replace=False))
            group: dict[str, Any] = {"strategies": members,
                                     "max_long": float(rng.choice([15_000.0, 30_000.0, 60_000.0]))}
            if any(out[k].side == "short" for k in members):
                group["max_short"] = float(rng.choice([10_000.0, 25_000.0]))
            if rng.random() < 0.4:
                group["max_net"] = float(rng.choice([10_000.0, 20_000.0]))
            if rng.random() < 0.3:
                group["max_gross"] = float(rng.choice([30_000.0, 50_000.0]))
            groups.append(group)
        options["exposure_groups"] = groups
    return out, frame, options, capital


_GUARDS = {"long": ("NetExp > maxlongnetexposure",
                    "(Combined(PositionSum(side < 0, symbol)) > 0) | (NetExp > maxlongnetexposure)",
                    "(V < 30000) | (NetExp > maxlongnetexposure)",
                    "(V > 30000) & (NetExp > maxlongnetexposure)"),
           "short": ("NetExp < -maxshortnetexposure",
                     "(Combined(PositionSum(side > 0, symbol)) > 0) | (NetExp < -maxshortnetexposure)",
                     "(V < 30000) | (NetExp < -maxshortnetexposure)",
                     "(V > 30000) & (NetExp < -maxshortnetexposure)")}


def guard_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Stripped SetupSkip NetExp guards, from a twenty-third generator: per-bar
    maxlong/maxshortnetexposure caps (with NaN and negative cells, which fall back to the
    scalar option with a warning) under full RealTest compatibility, the library data
    block, weight exposure caps, or none of them (the clause then stays in the runtime
    SetupSkip). The clocked families read the caps at each candidate's source row: ``clock``
    (hourly bars, some strategies on a daily decision clock, one row per strategy) and
    ``hetero`` (per-symbol sessions, a row per symbol); both also draw a varying
    ordinary helper to verify that it leaves authored MaxPositions unchanged."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "clock": _guard_clock_draw, "hetero": hetero_session_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(59000 + seed)
    frame = frame.copy()
    dates = frame.index.get_level_values(0)
    unique_dates = dates.unique()

    def per_date(values: np.ndarray) -> np.ndarray:  # the same on every symbol (row-broadcast)
        return pd.Series(values, index=unique_dates).reindex(dates).to_numpy()

    caps = rng.choice([0.15, 0.3, 0.6, 2.0], len(unique_dates))
    caps = np.where(rng.random(len(unique_dates)) < 0.04, np.nan, caps)
    caps = np.where(rng.random(len(unique_dates)) < 0.03, -0.5, caps)
    frame["maxlongnetexposure"] = per_date(caps)
    frame["maxshortnetexposure"] = per_date(np.abs(np.nan_to_num(caps, nan=0.4)))
    # the compiler strips a guard only against a row-broadcast cap matrix, so a missing bar
    # becomes an explicit row with no prices (the same NaN cells) that carries the caps
    full = pd.MultiIndex.from_product([unique_dates, sorted(set(frame.index.get_level_values(1)))],
                                      names=frame.index.names)
    frame = frame.reindex(full)
    by_date = frame.index.get_level_values(0)
    for name, values in (("maxlongnetexposure", caps),
                         ("maxshortnetexposure", np.abs(np.nan_to_num(caps, nan=0.4)))):
        frame[name] = pd.Series(values, index=unique_dates).reindex(by_date).to_numpy()
    switch = str(rng.choice(["full_rt", "library", "weight", "off"]))
    if switch == "full_rt":
        options["full_rt_compatibility"] = True
    elif switch == "library":
        options["use_library_data_block"] = True
    elif switch == "weight":
        options["exposure_mode"] = "weight"
    if rng.random() < 0.4:
        options["max_long_net_exposure"] = float(rng.choice([0.5, 1.0]))
        options["max_short_net_exposure"] = float(rng.choice([0.5, 1.0]))
    out = []
    for strategy in strategies:
        if rng.random() < 0.8:
            strategy = dataclasses.replace(strategy, setup_skip=str(rng.choice(_GUARDS[strategy.side])))
        out.append(strategy)
    if family in ("clock", "hetero") and np.random.default_rng([59500, seed]).random() < 0.5:
        # An ordinary varying helper must not change the authored position caps.
        multiplier = np.random.default_rng([59600, seed]).choice([0.5, 1.0, 2.0, 3.0], len(unique_dates))
        options.setdefault("library", {})
        frame["mpmult"] = pd.Series(multiplier, index=unique_dates).reindex(by_date).to_numpy()
        options["library"] = {**options["library"], "max_positions_multiplier": "mpmult"}
    return out, frame, options, capital


def _guard_clock_draw(seed: int) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """An hourly subset-A draw on the RealTest selector with some strategies on a daily
    decision clock (their guard caps are read at the clock's source row)."""
    strategies, frame, options, capital = _hourly_draw(seed, "subset_a")
    rng = np.random.default_rng([59700, seed])
    options.update(allocator_mode="realtest", selector_mode="realtest")
    options.pop("fill_latency_bars", None)  # the compiler refuses latency on a clock
    out = []
    for k, st in enumerate(strategies):
        if k == 0 or rng.random() < 0.5:
            changes: dict[str, Any] = {"decision_timeframe": "1d", "exit_stop_time": None,
                                       "exit_limit_time": None}
            if st.entry_time == "next_close":
                changes["entry_time"] = "next_open"
            st = dataclasses.replace(st, **changes)
        out.append(st)
    return out, frame, options, capital


def fill_round_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """fill_price_round_step over the corpus families, from a twenty-fourth generator: fill
    prices snapped to the nearest tick after costs (ties to even), except for strategies
    with their own PriceRound, under both fee models and with event-realism costs."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "event": event_realism_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(65000 + seed)
    options["fill_price_round_step"] = float(rng.choice([0.01, 0.05, 0.25, 0.5, 1.0]))
    price_impact = rng.random() < 0.3
    if price_impact:
        options["fee_model"] = "price_impact"
        options["fee_bps"] = float(rng.choice([1.0, 3.0]))
        # commission costs are not charged under price_impact, and declaring them is refused (L2)
        for key in ("commission_fixed", "commission_rate", "entry_fee_rate", "exit_fee_rate"):
            options.pop(key, None)
    # most strategies drop their own PriceRound, which would exempt them
    out = [dataclasses.replace(st, price_round=None) if rng.random() < 0.75 else st for st in strategies]
    if price_impact:
        out = [dataclasses.replace(st, commission=None, commission_fixed=None, commission_rate=None,
                                   entry_commission_rate=None, exit_commission_rate=None) for st in out]
    return out, frame, options, capital


def coverage_case(seed: int) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Keep the entry-candidate boundary cases present in every seeded parity draw."""
    strategies, frame, options, capital = subset_a_case(seed)
    if len(strategies) < 3:
        strategies.append(dataclasses.replace(strategies[0], name="coverage2"))
    options.update(allocator_mode="realtest", selector_mode="realtest",
                   allow_multi_strategy_same_symbol=True)
    if options.get("slippage_model") == "sqrt_impact":  # QtyPrice: FillPrice refuses size-priced costs
        options.pop("slippage_model")
        options.pop("slippage_model_coef", None)
    out = []
    for k, strategy in enumerate(strategies):
        short = strategy.side == "short"
        stop, limit = (("C * 0.999", "C * 1.005") if not short else ("C * 1.001", "C * 0.995"))
        quantity_type = ("money", "percent", "shares")[k % 3]
        changes: dict[str, Any] = {
            "entry_setup": "True",
            "entry_time": None,
            "decision_timeframe": None,
            "qty_price": "fill_price",
            "qty_type": quantity_type,
            "quantity": {"money": 500.0, "percent": 0.1, "shares": 10.0}[quantity_type],
            "quantity_expr": None,
            "max_positions": 1,
            "max_per_turn": 1,
            "max_setups": 1,
            "exit_rule": "BarsHeld >= 3",
            "exit_stop": None,
            "exit_limit": None,
            "setup_skip": None,
        }
        if k == 0:
            changes.update(entry_stop=stop, entry_limit=limit)
        elif k == 1:
            # A zero leg is absent; the other leg still makes this a working order.
            changes.update(entry_stop="0", entry_limit=limit)
        else:
            changes.update(entry_stop=stop, entry_limit="0")
        out.append(dataclasses.replace(strategy, **changes))
    return out, frame, options, capital


def leverage_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Leverage (buying-power sizing) over the corpus families, from a twenty-fifth
    generator: enable_leverage with multiples above one (below one it only scales a
    capital-sizing budget), large percent quantities so the buying power binds, with
    negative free cash allowed or separate accounts (where the loop turns it off)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "capital": lambda s: capital_case(s, "subset_a"), "tracker": tracker_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(67000 + seed)
    options["enable_leverage"] = True
    options["max_leverage"] = float(rng.choice([1.2, 1.5, 2.0, 3.0, 0.8]))
    options.pop("account_model", None)  # a spot account model rejects leverage at setup
    if rng.random() < 0.6:  # StatsGroup position caps would keep the book below the cash
        options.pop("stats_groups", None)
    if rng.random() < 0.25:
        options["allow_negative_free_cash"] = True
    if family != "capital" and rng.random() < 0.15:
        options["shared_cash"] = False
    out = []
    for strategy in strategies:
        if rng.random() < 0.7:
            strategy = dataclasses.replace(strategy, qty_type="percent",
                                           quantity=float(rng.choice([0.5, 1.0, 1.0])),
                                           max_positions=max(int(strategy.max_positions), 8))
        out.append(strategy)
    return out, frame, options, capital


def fill_latency_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Fill latency over the corpus families, from a twenty-sixth generator: market
    entries wait N bars in the latent queue and fill at the open at the end of bar t+N;
    stop/limit orders rest dormant for N bars with their expiry extended by N. Scheduled
    clocks are dropped (the compiler refuses latency there); some draws keep latent orders
    open at the end."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "event": event_realism_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(63000 + seed)
    strategies = [dataclasses.replace(st, decision_timeframe=None)
                  if getattr(st, "decision_timeframe", None) is not None else st for st in strategies]
    options["fill_latency_bars"] = int(rng.choice([1, 1, 2, 3]))
    if rng.random() < 0.4:
        options["entry_order_days"] = int(rng.choice([1, 2, 3]))
    if rng.random() < 0.25:
        options["liquidate_on_end"] = False  # latent and dormant orders survive the last bar
    return strategies, frame, options, capital


def volume_cap_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The entry volume participation cap (truncate, no spill) over the corpus families,
    from a twenty-seventh generator: every non-tracker entry fill is cut to a share of the
    bar's volume (zero-volume bars and trackers are exempt)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "capital": lambda s: capital_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(71000 + seed)
    options["max_volume_participation"] = float(rng.choice([0.0002, 0.001, 0.005]))
    if rng.random() < 0.2:
        options["volume_overflow"] = "truncate"
    return strategies, frame, options, capital


def _max_entries_members(strategies: list[Any], options: dict[str, Any]) -> set[str]:
    """StatsGroup MaxEntries members cannot pyramid (the loop raises)."""
    names: set[str] = set()
    for group in options.get("stats_groups") or []:
        if "max_entries" not in group:
            continue
        members = group.get("strategies", group.get("members"))
        if isinstance(members, str):
            members = [members]
        for member in members or []:
            if str(member).upper() in ("ALL", "*"):
                names.update(st.name for st in strategies)
            else:
                names.add(str(member))
    return names


def pyramid_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Pyramiding over the corpus families, from a twenty-eighth generator: most strategies
    add to a held position when their setup fires again (1-3 adds per position lifetime,
    sometimes allow_pyramid with max_pyramid 0, which is inert), an optional close-based
    pyramid trailing stop, and cash, exposure and dollar caps tight enough that adds are
    clipped or refused (allow_negative_free_cash refuses rather than clips)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"), "capital": lambda s: capital_case(s, "subset_a"),
             "partial": lambda s: partial_exit_case(s, "mode"), "cash": lambda s: shared_cash_case(s, "mode"),
             "cash_capital": lambda s: shared_cash_case(s, "capital"),
             "ledger": lambda s: ledger_case(s, "tracker"),
             "setup": lambda s: entry_setup_case(s, "subset_a"),
             "event": lambda s: event_realism_case(s, "subset_a"),
             "leverage": lambda s: leverage_case(s, "mode"),
             "volume": lambda s: volume_cap_case(s, "mode")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(61000 + seed)
    # StatsGroup MaxEntries members cannot pyramid (the loop raises): drop those groups
    # (allocation_case covers them) so every family keeps its pyramiding draws.
    if _max_entries_members(strategies, options):
        groups = [g for g in options.get("stats_groups") or [] if "max_entries" not in g]
        if groups:
            options["stats_groups"] = groups
        else:
            options.pop("stats_groups", None)
    out = []
    for strategy in strategies:
        draw = rng.random()
        if draw >= 0.85:
            out.append(strategy)
            continue
        if draw < 0.1:  # allow_pyramid without adds: inert in the loop
            out.append(dataclasses.replace(strategy, allow_pyramid=True, max_pyramid=0))
            continue
        out.append(dataclasses.replace(strategy, allow_pyramid=True,
                                       max_pyramid=int(rng.choice([1, 1, 2, 3]))))
    if rng.random() < 0.45:
        options["pyramid_trailing_stop_pct"] = float(rng.choice([2.0, 4.0, 8.0]))
    cash = rng.random()
    if cash < 0.2:
        options["allow_negative_free_cash"] = True
    elif cash < 0.45:
        options["min_free_cash"] = float(rng.choice([10_000.0, 30_000.0]))
    if rng.random() < 0.3:
        options["max_long_invested"] = float(rng.choice([25_000.0, 50_000.0]))
    if rng.random() < 0.35:  # dollar exposure groups over some strategies (the running B.1 book)
        members = sorted(int(k) for k in rng.choice(len(out), size=int(rng.integers(1, len(out) + 1)),
                                                    replace=False))
        group: dict[str, Any] = {"strategies": members,
                                 "max_long": float(rng.choice([15_000.0, 30_000.0]))}
        if any(out[k].side == "short" for k in members):
            group["max_short"] = float(rng.choice([10_000.0, 20_000.0]))
        options["exposure_groups"] = [group]
    if rng.random() < 0.2:
        options["max_invested"] = 40_000.0
    if rng.random() < 0.2:
        options["max_short_invested"] = 15_000.0
    return out, frame, options, capital


def roll_cost_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Futures roll cost over the corpus families, from a twenty-ninth generator: a
    futures_roll_cost column with sparse signed per-contract gaps (some NaN), charged at bar
    start to every held position; roll_cost_bps scales (or its RT alias, or an invalid value
    that falls back to 1x), optional per-trade attribution, the absolute-notional basis, a
    point value and the ledger audit. Runs need roll_cost_inputs() active: run_backtest
    cannot carry the string roll_cost_source into the matrices."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "cash": shared_cash_case,
             "ledger": lambda s: ledger_case(s, "tracker"),
             "partial": lambda s: partial_exit_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(69000 + seed)
    # run-level draws first, so they do not depend on the frame's length
    density = float(rng.choice([0.02, 0.05, 0.15]))
    size_frac = float(rng.choice([0.002, 0.01, 0.03]))
    options["roll_cost_policy"] = "apply"
    u = rng.random()
    if u < 0.2:
        options["roll_cost_bps"] = float(rng.choice([5000.0, 20000.0, 1.0, 0.0]))  # 0: off (ROLL-3)
    elif u < 0.3:
        options["RollCostBps"] = 15000.0
    elif u < 0.35:
        options["roll_cost_bps"] = -3.0  # invalid: the identity scale
    options["attribute_roll_per_trade"] = bool(rng.random() < 0.6)
    if rng.random() < 0.25:
        options["point_value"] = float(rng.choice([2.0, 0.5]))
    if rng.random() < 0.3:
        options["account_ledger_audit"] = True
    if rng.random() < 0.2:
        options["liquidate_on_end"] = False  # accruals stay open at the end
    # the absolute basis ignores the scale, so it is drawn only without one
    absolute = "roll_cost_bps" not in options and "RollCostBps" not in options and rng.random() < 0.4
    # event ids stay off: a string matrix breaks the loop's runtime symbol views
    options["_corpus_roll"] = {"basis": "absolute_notional_v1" if absolute else None}
    frame = frame.copy()
    rows = len(frame)
    size = np.abs(frame["C"].to_numpy(dtype=np.float64)) * size_frac
    sign = np.where(rng.random(rows) < 0.7, 1.0, -1.0)  # legacy gaps (front - back) take either sign
    roll = np.where(rng.random(rows) < density, np.round(size * sign, 2), 0.0)
    roll[rng.random(rows) < 0.01] = np.nan  # a NaN cell is no roll
    frame["futures_roll_cost"] = roll
    return strategies, frame, options, capital






def group_caps_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """StatsGroup caps, from a thirtieth generator: the group count and value caps
    (positions, new positions, invested dollars, exposure ratios) with working orders in the
    cap book."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "tracker": tracker_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(81000 + seed)
    options["rt_group_caps"] = True
    members = [st.name for st in strategies]
    if len(members) > 2 and rng.random() < 0.5:
        members = members[: len(members) - 1]
    group: dict[str, Any] = {"name": "capgrp", "strategies": members,
                             "max_positions": int(rng.integers(2, 6))}
    for key, values in (("max_new_positions", [1, 2]), ("max_long_invested", [30_000.0, 60_000.0]),
                        ("max_invested", [50_000.0, 90_000.0]), ("max_long_exposure", [0.4, 0.8]),
                        ("max_gross_exposure", [0.6, 1.2]), ("min_net_exposure", [-0.5, -0.2])):
        if rng.random() < 0.35:
            group[key] = values[int(rng.integers(0, 2))]
    groups = [g for g in options.get("stats_groups") or [] if "max_entries" in g]
    options["stats_groups"] = [*groups, group]
    return strategies, frame, options, capital


def funding_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Perpetual funding over the corpus families, from a thirty-first generator: a
    funding_rate column of signed per-bar rates (mostly positive: longs pay, shorts receive),
    charged at the close on the close notional of every position held through the bar; some
    symbols never fund, some runs fund on about every third row, some cells are NaN; optional
    per-trade attribution, a point value, the ledger audit, open accruals at the end."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "cash": shared_cash_case,
             "ledger": lambda s: ledger_case(s, "tracker"),
             "partial": lambda s: partial_exit_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(77000 + seed)
    # run-level draws first, so they do not depend on the frame's length
    scale = float(rng.choice([1e-4, 5e-4, 2e-3]))
    density = float(rng.choice([1.0, 1.0, 0.35]))  # 0.35: funding on about every third row
    no_funding = float(rng.choice([0.0, 0.0, 0.3]))  # share of symbols that never fund
    options["accrue_funding"] = True
    options["attribute_funding_per_trade"] = bool(rng.random() < 0.6)
    if rng.random() < 0.25:
        pv = float(rng.choice([2.0, 0.5]))
        options["point_value"] = pv
        meta = options.get("instrument_metadata_by_symbol")
        if meta:  # the perp account model declares per-symbol point values; they must agree
            options["instrument_metadata_by_symbol"] = {
                sym: ({**m, "point_value": pv} if "point_value" in m else m) for sym, m in meta.items()}
    if rng.random() < 0.3:
        options["account_ledger_audit"] = True
    if rng.random() < 0.2:
        options["liquidate_on_end"] = False  # accruals stay open at the end
    frame = frame.copy()
    rows = len(frame)
    symbols = frame.index.get_level_values("symbol")
    names = sorted(set(symbols))
    quiet = rng.choice(names, size=int(len(names) * no_funding), replace=False)
    rate = np.round(rng.normal(0.4, 1.0, rows) * scale, 7)
    rate[rng.random(rows) >= density] = 0.0
    rate[np.isin(symbols, quiet)] = 0.0
    rate[rng.random(rows) < 0.02] = np.nan  # a NaN cell funds nothing
    frame["funding_rate"] = rate
    return strategies, frame, options, capital


def interest_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Financing and balance interest over the corpus families, from a thirty-second
    generator: per-position financing (long notional and short borrow rates), the balances_v1
    account model (cash credit, margin debit on borrowed cash, short borrow, short-proceeds
    credit; "both" draws run balances_v1 only, since FUND-1 refuses the pair); native or RealTest names (percent per year),
    calendar gaps and hourly bars; financing alone may set financing_periods_per_year; the ledger audit."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "cash": shared_cash_case,
             "ledger": lambda s: ledger_case(s, "tracker"),
             "capital": lambda s: capital_case(s, "mode"),
             "partial": lambda s: partial_exit_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(79000 + seed)
    mech = str(rng.choice(["financing", "balance", "both"], p=[0.4, 0.45, 0.15]))
    rt_names = bool(rng.random() < 0.3)

    def rate() -> float:
        return float(rng.choice([0.0, 0.03, 0.08, 0.25], p=[0.15, 0.3, 0.3, 0.25]))

    if mech in ("financing", "both"):
        if mech == "financing":
            options.update(accrue_financing_interest=True, long_financing_rate_annual=rate(),
                           short_borrow_rate_annual=rate())
        else:  # FUND-1 refuses both models together: "both" keeps the draws, runs balances_v1 only
            rate(), rate()
    if mech in ("balance", "both"):
        options["account_interest_model"] = "balances_v1"
        if rt_names:
            options.update(AccountType="margin", CashIntPct=100.0 * rate(), MarginIntPct=100.0 * rate(),
                           ShortLoanIntPct=100.0 * rate(), ShortPrcdsIntPct=100.0 * rate())
        else:
            options.update(cash_interest_rate_annual=rate(), margin_interest_rate_annual=rate(),
                           short_borrow_interest_rate_annual=rate(),
                           short_proceeds_interest_rate_annual=rate())
    u = rng.random()
    if mech == "financing" and u < 0.3:
        options["financing_periods_per_year"] = float(rng.choice([504.0, 52.0, 365.0]))
    elif mech == "financing" and u < 0.4:
        options["financing_periods_per_year"] = -1.0  # invalid: the bars per year
    # Calendar gaps and repeated intraday dates exercise the balance clock independently
    # of strategy clocks, without any future bar's data entering an accrual.
    dates = frame.index.get_level_values("date").unique().sort_values()
    if seed % 2:
        calendar = pd.Timestamp("2024-09-05 10:00") + pd.to_timedelta(
            [(i // 7) * 24 + (i // 7 // 2) * 48 + i % 7 for i in range(len(dates))], unit="h")
        options["timeframe"] = "1h"
    else:
        calendar = pd.Timestamp("2024-09-05") + pd.to_timedelta(
            [i + (i // 2) * 2 for i in range(len(dates))], unit="D")
    date_map = dict(zip(dates, calendar))
    frame = frame.copy()
    frame.index = pd.MultiIndex.from_arrays(
        [[date_map[date] for date in frame.index.get_level_values("date")],
         frame.index.get_level_values("symbol")], names=frame.index.names)
    if rng.random() < 0.5:
        options["account_ledger_audit"] = True
    if rng.random() < 0.2:
        options["liquidate_on_end"] = False
    return strategies, frame, options, capital


def source_account_settings_case(seed: int, family: str = "daily") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Proven account-setting paths: available-bar MA, terminal exits, daily
    annualization, zero balance rates and unrestricted Margin borrowing."""
    if family not in {"daily", "hourly", "warmup", "margin", "zero_balance"}:
        raise ValueError(f"unknown account-settings family {family}")
    rng = np.random.default_rng(160000 + seed)
    days = pd.bdate_range("2024-09-05", periods=18)
    index = (pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in days for hour in (10, 11, 12)])
             if family == "hourly" else days)
    frame = _frame(rng, index, 3, gaps=False, nan_fields=False)
    if family == "hourly":
        frame.attrs.update(timeframe="1h", bar_label="end")
    strategy = AdvancedStrategy(
        name="account", side="long", entry_setup="C > MA(C,5)", exit_rule="BarsHeld >= 3",
        qty_type="shares", quantity=500.0 if family == "margin" else 1.0,
        max_positions=2, reduce=False,
    )
    options = {"selector_mode": "realtest", "allocator_mode": "realtest",
               "rt_selection_mode": "turns", "rt_source_lifecycle": True,
               "use_available_bars": family != "warmup",
               "liquidate_on_end": bool(seed % 2), "fee_bps": 0., "slippage_bps": 0.}
    if family != "hourly":
        options["trading_days_per_year"] = 365 if seed % 2 else 252
    if family == "margin":
        options.update(account_type="margin", allow_negative_free_cash=True)
    if family == "zero_balance":
        options.update(account_interest_model="balances_v1", cash_interest_rate_annual=0.,
                       margin_interest_rate_annual=0., short_borrow_interest_rate_annual=0.,
                       short_proceeds_interest_rate_annual=0.)
    return [strategy], frame, options, 10000.


_POLICIES = ("separate_actions", "separate_cash_actions", "raw_with_separate_actions")
_DIV_COLUMNS = ("dividend", "dividend", "dividends", "Dividends", "DIV")


def _action_policy(rng: np.random.Generator, options: dict[str, Any]) -> None:
    key = "dividend_policy" if rng.random() < 0.2 else "corporate_action_policy"  # the loop's alias
    options[key] = str(rng.choice(_POLICIES))
    options["_corpus_actions"] = True  # corporate_action_inputs(): missing rows carry no action


def _rows_of(frame: pd.DataFrame, symbol: str) -> np.ndarray:
    return np.flatnonzero(frame.index.get_level_values(1) == symbol)


def _blank_row(frame: pd.DataFrame, row: int) -> None:
    """A wholly missing bar that keeps its frame row (so its action cell is not NaN); the
    volume stays (event realism requires a positive volume on every row)."""
    for col in ("O", "H", "L", "C"):
        frame.iloc[row, frame.columns.get_loc(col)] = np.nan


def dividend_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Separate cash dividends over the corpus families, from a thirty-third generator: one to
    four ex-dates per symbol with a per-share amount of 0.3-2% of the close (sometimes a 10%
    special), paid at bar start to every held position (long receives, short pays, a
    tracker's goes to its carry); the policy through either option key, the column under any
    of its four names, a split-adjusted price basis, a point value, the ledger audit, open
    positions at the end, and (with the RT lifecycle) an ex-date on a wholly missing bar.
    Runs need corporate_action_inputs() active: the frame route leaves missing rows NaN."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "cash": shared_cash_case,
             "ledger": lambda s: ledger_case(s, "tracker"),
             "partial": lambda s: partial_exit_case(s, "subset_a"),
             "event": lambda s: event_realism_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(73000 + seed)
    # run-level draws first, so they do not depend on the frame's length
    column = str(rng.choice(_DIV_COLUMNS))
    _action_policy(rng, options)
    if rng.random() < 0.25:
        options["adjustment_policy"] = str(rng.choice(["raw", "split_adjusted"]))
    point_value = float(rng.choice([2.0, 0.5])) if rng.random() < 0.25 else None
    if point_value is not None and "instrument_metadata_by_symbol" not in options:
        options["point_value"] = point_value  # an account model's metadata pins it to 1.0
    if rng.random() < 0.3:
        options["account_ledger_audit"] = True
    if rng.random() < 0.2:
        options["liquidate_on_end"] = False
    blank = bool(options.get("rt_source_lifecycle")) and rng.random() < 0.5
    frame = frame.copy()
    close = frame["C"].to_numpy(dtype=np.float64)
    div = np.zeros(len(frame))
    for symbol in frame.index.get_level_values(1).unique():
        rows = _rows_of(frame, str(symbol))
        rows = rows[len(rows) // 10:]
        for row in rng.choice(rows, size=min(len(rows), int(rng.integers(1, 5))), replace=False):
            size = 0.1 if rng.random() < 0.1 else float(rng.choice([0.003, 0.008, 0.02]))
            div[row] = round(abs(close[row]) * size, 4) if np.isfinite(close[row]) else 0.25
    if blank:  # an ex-date on a wholly missing bar: charged all the same
        _blank_row(frame, int(rng.choice(np.flatnonzero(div != 0.0))))
    frame[column] = div
    return strategies, frame, options, capital


def split_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Stock splits over the corpus families, from a thirty-fourth generator: one or two
    splits per symbol (2:1, 3:1, 3:2, 4:1, reverse 1:2, 1:4, 1:10) on raw prices, which drop
    by the ratio from the split bar on (volume rises by it); the loop scales held shares, fill
    prices, watermarks, pyramid best prices and pending orders at bar start. The policy
    through either option key, a raw price basis, the ledger audit, open positions at the
    end, a 0.0 cell (no split), and (with the RT lifecycle) a split on a wholly missing bar,
    which divides the carried mark. Runs need corporate_action_inputs() active."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "ledger": lambda s: ledger_case(s, "tracker"),
             "partial": lambda s: partial_exit_case(s, "subset_a"),
             "pyramid": lambda s: pyramid_case(s, "subset_a"),
             "latency": lambda s: fill_latency_case(s, "subset_a"),
             "hetero": hetero_session_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(75000 + seed)
    _action_policy(rng, options)
    if rng.random() < 0.25:
        options["adjustment_policy"] = str(rng.choice(["raw", "unadjusted"]))
    if rng.random() < 0.3:
        options["account_ledger_audit"] = True
    if rng.random() < 0.2:
        options["liquidate_on_end"] = False
    zero_cell = rng.random() < 0.3
    blank = bool(options.get("rt_source_lifecycle")) and rng.random() < 0.6
    frame = frame.copy()
    symbols = [str(s) for s in frame.index.get_level_values(1).unique()]
    split = np.ones(len(frame))
    prices = {col: frame[col].to_numpy(copy=True) for col in ("O", "H", "L", "C")}
    volume = frame["V"].to_numpy(dtype=np.float64, copy=True)
    events = [(symbol, k) for symbol in symbols for k in range(int(rng.integers(1, 3)))]
    for k, (symbol, _) in enumerate(events):
        rows = _rows_of(frame, symbol)
        row = int(rng.choice(rows[len(rows) // 10: len(rows) - 1]))
        ratio = float(rng.choice([2.0, 2.0, 3.0, 1.5, 4.0, 0.5, 0.25, 0.1]))
        after = rows[rows >= row]
        for col, arr in prices.items():
            arr[after] = (arr[after] / ratio).astype(arr.dtype)  # float32 frames stay float32
        volume[after] = volume[after] * ratio
        split[row] *= ratio
        if blank and k == 0:
            blank_row = row
    for col, arr in prices.items():
        frame[col] = arr
    frame["V"] = volume
    if blank:
        _blank_row(frame, blank_row)
    if zero_cell:  # 0.0 means no split to the loop
        free = np.flatnonzero(split == 1.0)
        split[int(rng.choice(free))] = 0.0
    frame["split_ratio"] = split
    return strategies, frame, options, capital




def strategy_score_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Static StrategyScores over the RealTest families, from a thirty-fifth generator: the
    allocator takes the strategies' turns highest score first (ties keep their order)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "tracker": tracker_case,
             "capital": lambda s: capital_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(89000 + seed)
    scores = rng.choice([0.0, 1.0, 2.0, 5.0, -1.0], len(strategies))
    if not np.any(scores != 0.0):
        scores[-1] = 3.0
    out = [dataclasses.replace(st, strategy_score=float(v)) for st, v in zip(strategies, scores)]
    return out, frame, options, capital


def same_bar_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Exits on the bar of a limit or stop entry (exits.reached_after_entry), from a thirty-sixth generator, also
    under the other ambiguity modes."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(91000 + seed)
    if rng.random() < 0.3:
        options["ambiguity_mode"] = str(rng.choice(["stop", "target"]))
    return strategies, frame, options, capital


def rt_round_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The RealTest PriceRound matrix (rt_price_round_field) over the corpus families, from a
    thirty-seventh generator: per-cell ticks for strategies without their own PriceRound,
    with missing cells (NaN and zero) that do not select a fallback tick."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(93000 + seed)
    frame = frame.copy()
    # binary-fraction ticks stay exact in a float32 frame (a float32 0.01 has 16 digits, and the
    # core leaves a run whose tie test cannot be exact to the loop)
    ticks = rng.choice([0.125, 0.25, 0.5, np.nan, 0.0], len(frame), p=[0.35, 0.25, 0.2, 0.1, 0.1])
    frame["tick"] = ticks
    options["rt_price_round_field"] = "tick"
    out = [dataclasses.replace(st, price_round=None) if rng.random() < 0.8 else st for st in strategies]
    return out, frame, options, capital


def rebalance_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Scheduled rebalance over the corpus families, from a thirty-eighth generator: calendar
    (weekly, monthly, quarterly) or threshold trims of over-weight positions back to an
    equal share of each strategy's target weight (equal weights, or drawn per strategy)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "capital": lambda s: capital_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(95000 + seed)
    mode = str(rng.choice(["calendar", "threshold"]))
    options["rebalance_mode"] = mode
    if mode == "calendar":
        options["rebalance_frequency"] = str(rng.choice(["weekly", "monthly", "quarterly"]))
    else:
        options["rebalance_threshold_pct"] = float(rng.choice([1.0, 3.0, 8.0]))
    if rng.random() < 0.6:
        options["rebalance_target_weights"] = {
            st.name: float(rng.choice([0.05, 0.15, 0.3])) for st in strategies if rng.random() < 0.8}
    return strategies, frame, options, capital


def _thin_volume(rng: np.random.Generator, frame: pd.DataFrame, share: float) -> pd.DataFrame:
    """Zero volume on a few cells: the participation caps are inert there (run_backtest rejects
    non-finite volume, and event realism rejects zero volume, so the event family skips this)."""
    frame = frame.copy()
    rows = rng.random(len(frame)) < share
    values = frame["V"].to_numpy(dtype=np.float64, copy=True)
    values[rows] = 0.0
    frame["V"] = values
    return frame


def spill_case(seed: int, family: str = "mode") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Volume spill over the corpus families, from a thirty-ninth generator: entry fills take
    the bar's remaining participation budget (shared by every fill on the symbol), open or
    extend the position and carry the unfilled remainder as an expiry-exempt working order
    (sometimes cancelled once the first slice filled); thin and missing volume, the zero-volume
    gate and short order lifetimes. creation_time runs spill only on scheduled clocks (the rest
    warn and truncate)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"), "partial": lambda s: partial_exit_case(s, "mode"),
             "cash": lambda s: shared_cash_case(s, "mode"), "event": lambda s: event_realism_case(s, "mode"),
             "latency": lambda s: fill_latency_case(s, "mode"),
             "pyramid": lambda s: pyramid_case(s, "mode"),
             "split": lambda s: split_case(s, "mode")}[family]  # split: run under corporate_action_inputs()
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(85000 + seed)
    options["max_volume_participation"] = float(rng.choice([0.0005, 0.001, 0.002, 0.005]))
    options["volume_overflow"] = "spill"
    if rng.random() < 0.3:
        options["volume_overflow_remainder_policy"] = "cancel"
    if rng.random() < 0.35 and family != "event":
        frame = _thin_volume(rng, frame, float(rng.choice([0.01, 0.05])))
    if rng.random() < 0.2:
        options["rt_skip_zero_volume_fills"] = True
    if rng.random() < 0.3:
        options["entry_order_days"] = 1  # remainders are exempt from the order lifetime
    if rng.random() < 0.2:
        options["liquidate_on_end"] = False  # remainders survive the last bar
    clocked = any(getattr(st, "decision_timeframe", None) is not None for st in strategies)
    if not clocked and rng.random() < 0.75:
        # most unclocked draws take mode_case's adjustments: no EntryScore, MaxEntries
        # groups only
        options.pop("rt_group_caps", None)
        groups = [g for g in options.get("stats_groups") or [] if "max_entries" in g]
        if groups:
            options["stats_groups"] = groups
        else:
            options.pop("stats_groups", None)
    return strategies, frame, options, capital


def exit_cap_case(seed: int, family: str = "mode") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The exit volume participation cap over the corpus families, from a fortieth
    generator: every exit except the end-of-data ones closes at most a share of the bar's
    volume (shared by the symbol's exits that bar); the rest is drained at later closes.
    Thin and missing volume (exempt), ExitQty partial exits, pyramid trailing stops, and
    sometimes volume spill on the entry side."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"), "partial": lambda s: partial_exit_case(s, "mode"),
             "event": lambda s: event_realism_case(s, "mode"),
             "pyramid": lambda s: pyramid_case(s, "mode"),
             "spill": lambda s: spill_case(s, "mode"),
             "split": lambda s: split_case(s, "mode")}[family]  # split: run under corporate_action_inputs()
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(87000 + seed)
    options["exit_volume_participation"] = float(rng.choice([0.0005, 0.001, 0.003, 0.01]))
    if rng.random() < 0.35 and family != "event":
        frame = _thin_volume(rng, frame, float(rng.choice([0.01, 0.05])))
    if rng.random() < 0.2:
        options["rt_skip_zero_volume_fills"] = True
    if rng.random() < 0.3:
        options["liquidate_on_end"] = False  # drains still open at the end
    return strategies, frame, options, capital


def _flow_spec(rng: np.random.Generator, capital: float, *, withdrawals_only: bool = False) -> dict[str, Any]:
    """Run-level draws for cash_flow_inputs(); the arrays are drawn there, once the bar count is known."""
    kind = "flows" if withdrawals_only else str(rng.choice(["flows", "fees", "both"], p=[0.35, 0.2, 0.45]))
    return {
        "seed": int(rng.integers(0, 2**31)),
        "flows": kind in ("flows", "both"), "fees": kind in ("fees", "both"),
        "flow_key": str(rng.choice(["cash_in_out", "CashInOut"])),
        "fee_key": str(rng.choice(["fees_in_out", "FeesInOut"])),
        "density": float(rng.choice([0.02, 0.05, 0.2])),
        "scale": float(capital) * float(rng.choice([0.002, 0.01, 0.05, 0.3] if withdrawals_only
                                                   else [0.002, 0.01, 0.05])),
        "deposit_share": 0.0 if withdrawals_only else 0.75,
        "fee_scale": float(capital) * float(rng.choice([1e-4, 1e-3])),
        "rebates": bool(rng.random() < 0.1),  # a negative fee credits cash
        "offset": bool(rng.random() < 0.15),  # some bars: fee == flow, cash unchanged but two events
        "bad_shape": (not withdrawals_only) and bool(rng.random() < 0.05),  # warned at setup and ignored
    }




def _set_point_value(options: dict[str, Any], pv: float) -> None:
    options["point_value"] = pv
    meta = options.get("instrument_metadata_by_symbol")
    if meta:  # an account model's per-symbol metadata must agree
        options["instrument_metadata_by_symbol"] = {
            sym: ({**m, "point_value": pv} if "point_value" in m else m) for sym, m in meta.items()}


_MARGIN_FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "ledger", "capital", "partial",
                    "pyramid", "latency", "spill", "exit_cap")


def margin_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Futures maintenance margin over the corpus families, from a forty-eighth generator
    (salted with the family): a per-contract margin sized off the symbols' median close (from
    rarely to nearly always binding), the maintenance fraction (or an invalid one: 0.5), and
    the three action modes: warn once, record per-bar decisions with proposed reductions, or
    schedule next-open maintenance liquidations that block new account exposure while
    queued, with a bounded attempt count (exit volume caps and missing opens exhaust it).
    Trackers are excluded from the requirement; some runs also withdraw cash
    (cash_flow_inputs() must be active)."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "cash": shared_cash_case,
             "ledger": lambda s: ledger_case(s, "tracker"),
             "capital": lambda s: capital_case(s, "mode"),
             "partial": lambda s: partial_exit_case(s, "subset_a"),
             "pyramid": lambda s: pyramid_case(s, "subset_a"),
             "latency": lambda s: fill_latency_case(s, "subset_a"),
             "spill": lambda s: spill_case(s, "mode"),
             "exit_cap": lambda s: exit_cap_case(s, "mode")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([97000, seed, _MARGIN_FAMILIES.index(family)])
    # run-level draws first, so they do not depend on the frame's length
    mode = str(rng.choice(["warn_only", "propose_conservative", "schedule_conservative"], p=[0.25, 0.25, 0.5]))
    mult = float(rng.choice([1.0, 3.0, 6.0, 12.0]))
    key = "FuturesMargin" if rng.random() < 0.2 else "futures_margin"
    if mode != "warn_only" or rng.random() < 0.5:
        options["maintenance_action_mode"] = mode if rng.random() < 0.8 else f" {mode.title()} "
    u = rng.random()
    if u < 0.5:
        options["maintenance_margin_frac"] = float(rng.choice([0.25, 0.5, 0.75, 1.0]))
    elif u < 0.6:
        options["maintenance_margin_frac"] = 0.0  # invalid: 0.5
    if mode == "schedule_conservative" and rng.random() < 0.5:
        options["maintenance_max_attempts"] = int(rng.choice([1, 2, 4]))
    if rng.random() < 0.25:
        _set_point_value(options, float(rng.choice([2.0, 0.5])))
    if rng.random() < 0.3:
        options["account_ledger_audit"] = True
    if rng.random() < 0.25:
        options["liquidate_on_end"] = False  # queued liquidations at the end
    if rng.random() < 0.2:
        options["_corpus_cash_flows"] = _flow_spec(rng, capital, withdrawals_only=True)
    close = np.abs(frame["C"].to_numpy(dtype=np.float64))
    options[key] = round(float(np.nanmedian(close)) * mult, 2)
    return strategies, frame, options, capital


def cash_flow_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """External cash flows over the corpus families, from a forty-first generator: sparse
    deposits and withdrawals (cash_in_out) and fees (fees_in_out, sometimes rebates) at bar
    start, under their native or RealTest names; offsetting flow and fee bars, separate strategy
    accounts (split evenly over the non-tracker strategies), the ledger audit, capital sizing,
    and a mis-shaped series (warned at setup and ignored). cash_flow_inputs() must be active."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": tracker_case, "cash": shared_cash_case,
             "cash_tracker": lambda s: shared_cash_case(s, "tracker"),
             "ledger": lambda s: ledger_case(s, "tracker"),
             "capital": lambda s: capital_case(s, "mode"),
             "partial": lambda s: partial_exit_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng(99000 + seed)
    options["_corpus_cash_flows"] = _flow_spec(rng, capital)
    if rng.random() < 0.3:
        options["account_ledger_audit"] = True
    if rng.random() < 0.2:
        options["liquidate_on_end"] = False
    return strategies, frame, options, capital


_COARSE_FAMILIES = ("open", "close", "range", "mixed", "gaps", "windows")
_COARSE_SLOTS = ((8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0))  # end labels, session 08:00-11:00
_DAILY_LONG = ("C > C[1]", "C < C[1]", "C > MA(C, 3)", "C <= Lowest(C, 3)", "True")
_DAILY_SHORT = ("C < C[1]", "C > C[1]", "C < MA(C, 3)", "C >= Highest(C, 3)")
_DAILY_RULES = ("C > C[1]", "C < C[1]", "BarsHeld >= 2", "BarsHeld >= 1", "False")
_FINE_SETUPS = ("C > C[1]", "C < C[1] and C[1] < C[2]", "True")


def _daily(rng: np.random.Generator, days: pd.DatetimeIndex, k: int, session: str) -> pd.DataFrame:
    frames = []
    for i in range(k):
        vol = float(rng.uniform(0.01, 0.025))
        close = (40.0 + 13.0 * i) * np.exp(np.cumsum(rng.normal(0.0, vol, len(days))))
        open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, vol / 2.0, len(days)))
        spread = np.abs(rng.normal(0.0, vol, len(days)))
        frames.append(pd.DataFrame(
            {"O": open_, "H": np.maximum(open_, close) * (1.0 + spread),
             "L": np.minimum(open_, close) * (1.0 - spread), "C": close,
             "V": rng.integers(50_000, 500_000, len(days)).astype(float)},
            index=pd.MultiIndex.from_product([days, [f"D{i:02d}"]], names=["date", "symbol"])))
    daily = pd.concat(frames).sort_index()
    daily.attrs.update(timeframe="1d", bar_label="end", session=session)
    return daily


def coarse_case(seed: int, family: str = "open") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Coarse execution bindings, from a forty-second generator: Daily-only symbols traded by Daily
    strategies on a 30-minute fine panel (families open, close, range, mixed, gaps, windows),
    with the RealTest selector, the ledger audits, PriceRound ticks, the RT source lifecycle and
    volume gates on the Daily volume (some Daily bars with none)."""
    if family not in _COARSE_FAMILIES:
        raise ValueError(f"unknown coarse family {family!r}")
    rng = np.random.default_rng(101000 + seed)
    days = pd.bdate_range("2025-01-06", periods=int(rng.integers(8, 16)))
    index = pd.DatetimeIndex([day + pd.Timedelta(hours=h, minutes=m) for day in days for h, m in _COARSE_SLOTS]
                             ).tz_localize("UTC")
    n_fine = int(rng.integers(1, 3))
    fine = _frame(rng, index, n_fine, gaps=False, nan_fields=False)
    fine.index = fine.index.set_levels([f"F{k:02d}" for k in range(n_fine)], level="symbol")
    if family == "gaps":
        # drop the first and/or last slot of some sessions for every fine symbol
        labels = fine.index.get_level_values("date")
        drop = np.zeros(len(fine), np.bool_)
        for day in days:
            draw = rng.random()
            first = labels == (day + pd.Timedelta(hours=8, minutes=30)).tz_localize("UTC")
            last = labels == (day + pd.Timedelta(hours=11)).tz_localize("UTC")
            if draw < 0.3:
                drop |= first
            elif draw < 0.6:
                drop |= last
            elif draw < 0.75:
                drop |= first | last
        fine = fine[~drop]
    session = "core"
    windows = "08:00 - 11:00"
    if family == "windows":
        windows += ", D00 08:00 - 09:30"
    fine.attrs.update(timeframe="30m", bar_label="end")
    k = int(rng.integers(1, 4))
    daily = _daily(rng, days, k, session)
    coarse_symbols = [f"D{i:02d}" for i in range(k)]
    early_end = family == "windows" and k >= 2
    if early_end:  # D01's Daily history ends two sessions early: symbol-end liquidation
        daily = daily.drop(index=[(day, "D01") for day in days[-2:]])
        daily.attrs.update(timeframe="1d", bar_label="end", session=session)

    strategies: list[Any] = []
    for index_ in range(int(rng.integers(1, 3))):
        short = bool(rng.random() < 0.3)
        side = "short" if short else "long"
        spec: dict[str, Any] = dict(
            name=f"c{index_}", side=side, session=session, decision_timeframe="1d",
            symbols=list(rng.choice(coarse_symbols, size=int(rng.integers(1, k + 1)), replace=False)),
            entry_setup=str(rng.choice(_DAILY_SHORT if short else _DAILY_LONG)),
            exit_rule=str(rng.choice(_DAILY_RULES)),
            max_positions=int(rng.integers(1, 3)),
            qty_type=str(rng.choice(["percent", "shares"])),
        )
        spec["quantity"] = float(rng.choice([0.1, 0.25])) if spec["qty_type"] == "percent" else float(rng.integers(5, 50))
        if family in ("close",) or (family in ("gaps", "windows", "mixed") and rng.random() < 0.4):
            spec["entry_time"] = "this_close"
            spec["exit_time"] = str(rng.choice(["this_close", "next_open"]))
        else:
            spec["entry_time"] = "next_open"
            spec["exit_time"] = "next_open"
        if family == "range" or (family in ("gaps", "mixed") and rng.random() < 0.3):
            if rng.random() < 0.7:
                spec["exit_stop"] = "FillPrice * 1.01" if short else "FillPrice * 0.99"
                spec["exit_stop_time"] = "intraday"
            if rng.random() < 0.7:
                spec["exit_limit"] = "FillPrice * 0.98" if short else "FillPrice * 1.02"
                spec["exit_limit_time"] = "intraday"
        if rng.random() < 0.3:  # an explicit tick: rounded levels and the equivalence proofs
            spec["price_round"] = 0.01
        strategies.append(AdvancedStrategy(**spec))
    shadow = family == "gaps" and rng.random() < 0.5
    if shadow:
        # Daily trackers beside a real fine strategy: the Daily close event of a session
        # missing its last fine slot trails the real strategies' last row
        strategies = [dataclasses.replace(st, is_tracker=True) for st in strategies]
    if family == "mixed" or shadow:
        strategies.append(AdvancedStrategy(
            name="fine", side="long", session=session, decision_timeframe="30m",
            symbols=[f"F{k:02d}" for k in range(n_fine)],
            entry_setup=str(rng.choice(_FINE_SETUPS)), entry_time="this_close",
            exit_rule="BarsHeld >= 3", exit_time="this_close",
            qty_type="percent", quantity=0.1, max_positions=1))
    elif len(strategies) > 1 and rng.random() < 0.35:
        strategies[0] = dataclasses.replace(strategies[0], is_tracker=True)
    options: dict[str, Any] = {
        "timeframe": "30m", "bar_label": "end", "time_index_guard": "off",
        "sessions": {session: windows}, "tf_data": {"1d": daily},
        "liquidate_on_end": bool(rng.random() < 0.7),
        "fee_model": "commission", "commission_fixed": float(rng.choice([0.0, 1.0])),
        "slippage_bps": float(rng.choice([0.0, 2.0])),
    }
    if rng.random() < 0.5:
        options.update(allocator_mode="realtest", selector_mode="realtest", rt_selection_mode="turns",
                       qty_round_step=0)
    if rng.random() < 0.3:
        options.update(accounting_audit=True, account_ledger_audit=True)
    if early_end:
        options["liquidate_on_symbol_end"] = True
    if rng.random() < 0.35:  # RT source lifecycle: carried marks, and interior holes on F00
        options["rt_source_lifecycle"] = True
        if family in ("gaps", "mixed"):
            rows = fine.xs("F00", level=1, drop_level=False).index
            rows = rows[len(rows) // 4:]
            fine = fine.drop(index=rows[rng.choice(len(rows), size=2, replace=False)])
            fine.attrs.update(timeframe="30m", bar_label="end")
    gate_rng = np.random.default_rng([101500, seed])  # volume gates on the Daily volume
    draw = gate_rng.random()
    if draw < 0.5:
        if draw < 0.3:
            options["rt_skip_zero_volume_fills"] = True
        else:
            strategies = [dataclasses.replace(st, allow_no_volume=False) for st in strategies]
        zero = gate_rng.integers(0, len(daily), size=int(gate_rng.integers(0, 3)))
        daily.iloc[zero, daily.columns.get_loc("V")] = 0.0
    return strategies, fine, options, 100_000.0


_REDUCE_FAMILIES = ("subset_a", "mode", "tracker", "allocation", "capital", "caps", "groups", "pyramid",
                    "category", "leverage")


def reduce_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """RealTest Reduce, from a fifty-fifth generator (salted with the family): a candidate the
    allocator blocks on a continuous cap (the account's exposure and dollar caps, exposure
    groups, StatsGroup value caps; not a count cap) is shrunk to the smallest dollar headroom
    over its contract notional, floored to the Reduce step (zero once a QtyRound strategy
    moves rounding after the allocation) and dropped below QtyMin, then re-checked against
    the StatsGroup value caps; the fill records the reduced flag and the normal size. The
    caps are tightened so they bind on most bars. Enabled Reduce requires RealTest selection."""
    build = {"subset_a": subset_a_case, "mode": mode_case,
             "tracker": lambda s: tracker_case(s, "mode"),
             "allocation": lambda s: allocation_case(s, "mode"),
             "capital": lambda s: capital_case(s, "subset_a"),
             "caps": lambda s: group_caps_case(s, "subset_a"),
             "groups": lambda s: category_case(s, "subset_a"),
             "pyramid": lambda s: pyramid_case(s, "subset_a"),
             "category": lambda s: category_case(s, "mode"),
             "leverage": lambda s: leverage_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([115000, seed, _REDUCE_FAMILIES.index(family)])
    return _reduce_draws(rng, strategies, frame, options, capital)


def _reduce_draws(rng: np.random.Generator, strategies: list[Any], frame: pd.DataFrame,
                  options: dict[str, Any], capital: float) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    flags = [bool(rng.random() < 0.75) for _ in strategies]
    if not any(flags):
        flags[int(rng.integers(0, len(flags)))] = True
    options["reduce"] = True if rng.random() < 0.3 else flags
    weight = options.get("exposure_mode") == "weight"
    for key, dollars, ratios in (("max_long_net_exposure", (25_000.0, 45_000.0), (0.25, 0.45)),
                                 ("max_short_net_exposure", (15_000.0, 30_000.0), (0.15, 0.3)),
                                 ("max_net_exposure", (20_000.0, 40_000.0), (0.2, 0.4)),
                                 ("max_gross_exposure", (40_000.0, 70_000.0), (0.4, 0.7))):
        if rng.random() < 0.35:
            options[key] = float(rng.choice(ratios if weight else dollars))
    for key, values in (("max_long_invested", (20_000.0, 35_000.0)), ("max_invested", (30_000.0, 55_000.0)),
                        ("max_short_invested", (10_000.0, 20_000.0))):
        if rng.random() < 0.3:
            options[key] = float(rng.choice(values))
    if rng.random() < 0.25 and any(st.side == "short" for st in strategies):
        options["min_net_exposure"] = -0.2 if weight else -15_000.0
    if rng.random() < 0.3:  # an allocator Reduce step (QtyRound strategies zero it)
        options["qty_round_step"] = float(rng.choice([1.0, 10.0, 0.5]))
    if rng.random() < 0.3:
        options["qty_min"] = float(rng.choice([5.0, 40.0]))
    if rng.random() < 0.25:  # StatsGroup value caps over the RealTest cap book
        options["rt_group_caps"] = True
        group: dict[str, Any] = {"name": "redgrp", "strategies": [st.name for st in strategies]}
        for key, values in (("max_long_invested", [15_000.0, 30_000.0]), ("max_invested", [25_000.0, 45_000.0]),
                            ("max_long_exposure", [0.2, 0.35]), ("max_gross_exposure", [0.3, 0.5]),
                            ("max_short_exposure", [0.1, 0.2]), ("min_net_exposure", [-0.3, -0.1]),
                            ("max_positions", [3, 6])):
            if rng.random() < 0.4:
                group[key] = values[int(rng.integers(0, 2))]
        options["stats_groups"] = [*(g for g in options.get("stats_groups") or [] if g.get("name") != "redgrp"),
                                   group]
    return strategies, frame, options, capital


_EXIT_SLOT_FAMILIES = ("subset_a", "mode", "selector", "tracker", "capital", "cash", "partial", "hetero",
                       "pyramid", "category", "spill", "latency")
_EARLY_STOPS = {"long": ("Lowest(L, 4) * 0.995", "FillPrice * (0.975 - 0.02 * (Equity > {eq}))",
                         "FillPrice * (0.97 - 0.02 * (NetExp > 0.3))"),
                "short": ("Highest(H, 4) * 1.005", "FillPrice * (1.025 + 0.02 * (Equity > {eq}))",
                          "FillPrice * (1.03 + 0.02 * (NetExp < -0.3))")}


def exit_slots_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Exits before the allocation and exited slots, from a fifty-sixth generator (salted with
    the family). exit_before_alloc runs the intraday ExitStop/ExitLimit pass before the
    allocation (runtime levels at the previous close equity and the open exposures), then
    redoes the open exposures; statsgroup_exited_this_bar_mode "blocked"
    holds a strategy's exited slots in the main allocation (and also
    counts them in the re-entry phase's capacity and MaxSameSymbol book), and
    rt_stage_cap_to_free_slots gives the early-exit slots back. Tight MaxPositions and an
    Equity-dependent stop make the order observable."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"),
             "capital": lambda s: capital_case(s, "subset_a"),
             "cash": lambda s: shared_cash_case(s, "mode"),
             "partial": lambda s: partial_exit_case(s, "subset_a"),
             "hetero": hetero_session_case,
             "pyramid": lambda s: pyramid_case(s, "subset_a"),
             "category": lambda s: category_case(s, "subset_a"),
             "spill": lambda s: spill_case(s, "mode"),
             "latency": lambda s: fill_latency_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([116000, seed, _EXIT_SLOT_FAMILIES.index(family)])
    return _exit_slot_draws(rng, strategies, frame, options, capital)


def _exit_slot_draws(rng: np.random.Generator, strategies: list[Any], frame: pd.DataFrame,
                     options: dict[str, Any], capital: float) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    early = bool(rng.random() < 0.75)
    mode = str(rng.choice(["free", "blocked"], p=[0.3, 0.7]))
    if not early and mode == "free":
        mode = "blocked"
    if early:
        # was exit_before_alloc / rt_stage_cap_to_free_slots, refused look-ahead options (Wave Q4); the draw stays
        rng.random()
    if mode != "free":
        options["statsgroup_exited_this_bar_mode"] = mode
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if (strategy.exit_stop is None or rng.random() < 0.3) and getattr(strategy, "exit_stop_time", None) in (
                None, "intraday"):
            form = str(rng.choice(_EARLY_STOPS[strategy.side]))
            changes["exit_stop"] = form.format(eq=capital * float(rng.choice([0.99, 1.0, 1.01])))
        if rng.random() < 0.5:
            changes["max_positions"] = int(rng.integers(1, 3))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


_WOP_FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "latency", "spill", "hetero", "capital",
                 "entry_setup")


def working_priority_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """working_order_priority, from a fifty-seventh generator (salted with the family):
    "creation" re-evaluates resting orders by creation priority and fills by (fill class,
    creation priority) with no pending-first term; "score" re-evaluates and fills by the bar's
    setup score, descending, and drops orders and plans whose score is not finite. Scores
    with NaN cells and ties, longer-lived orders and a cash squeeze make the order
    observable."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"),
             "cash": lambda s: shared_cash_case(s, "mode"),
             "latency": lambda s: fill_latency_case(s, "subset_a"),
             "spill": lambda s: spill_case(s, "mode"),
             "hetero": hetero_session_case,
             "capital": lambda s: capital_case(s, "mode"),
             "entry_setup": lambda s: entry_setup_case(s, "mode")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([117000, seed, _WOP_FAMILIES.index(family)])
    strategies, frame, options, capital = _wop_draws(rng, strategies, frame, options, capital)
    return strategies, frame, options, capital


def _wop_draws(rng: np.random.Generator, strategies: list[Any], frame: pd.DataFrame,
               options: dict[str, Any], capital: float) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    options["working_order_priority"] = str(rng.choice(["creation", "score"]))
    frame = frame.copy()
    frame["wopnan"] = np.where(rng.random(len(frame)) < 0.15, np.nan, 1.0)
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        draw = rng.random()
        if draw < 0.3:
            changes["setup_score"] = f"({strategy.setup_score}) * wopnan"
        elif draw < 0.45:
            changes["setup_score"] = "1"
        if (strategy.entry_limit is None and strategy.entry_stop is None and rng.random() < 0.5
                and getattr(strategy, "decision_timeframe", None) is None):
            changes["entry_limit"] = "C * 1.004" if strategy.side == "short" else "C * 0.996"
            changes["entry_time"] = None
        if strategy.qty_type == "percent" and rng.random() < 0.5:
            changes["quantity"] = float(rng.choice([0.3, 0.45]))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    if rng.random() < 0.6:
        options["entry_order_days"] = int(rng.choice([2, 3, 5]))
    return out, frame, options, capital


_GUARD_IMPL_FAMILIES = ("single", "subset_a", "mode", "selector", "setup_skip", "cash")
_TYPED_GUARDS = ("Combined(PositionSum(side > 0, symbol) + OrderSum(side > 0, symbol)) > 0",
                 "Combined(PositionSum(side < 0, symbol)) > 0", "(NetExp > 0.4) | (Combined(OrderSum(1)) > 2)",
                 "Combined(PositionSum(1)) + Combined(OrderSum(1)) >= 3", "PositionSum(side, symbol) > 0",
                 "OrderSum(side > 0, symbol) + PositionSum(side > 0, symbol) >= 1")


def runtime_guard_case(seed: int, family: str = "single") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Runtime SetupSkip guards, from a fifty-eighth generator (salted with the family)."""
    if family == "single":
        strategies, frame, options, capital = mode_case(seed)
        rng = np.random.default_rng([119000, seed, 0])
        short = bool(rng.random() < 0.35)
        spec: dict[str, Any] = dict(
            name="s0", side="short" if short else "long",
            entry_setup=str(rng.choice(_SHORT_SETUPS if short else _LONG_SETUPS)),
            setup_score=str(rng.choice(_SCORES)), exit_rule=str(rng.choice(_RULES)),
            max_positions=int(rng.integers(1, 4)), qty_type="percent", quantity=float(rng.choice([0.1, 0.3])))
        if rng.random() < 0.4:
            spec["entry_limit"] = "C * 1.004" if short else "C * 0.996"
        else:
            spec["entry_time"] = "next_open"
        if rng.random() < 0.5:
            spec["exit_stop"] = "FillPrice * 1.03" if short else "FillPrice * 0.97"
        strategies = [AdvancedStrategy(**spec)]
        options = {k: v for k, v in options.items() if k not in ("stats_groups", "rt_group_caps", "library")}
        if short:  # a spot account model rejects shorts
            options.pop("account_model", None)
            options.pop("asset_class", None)
    else:
        build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
                 "setup_skip": lambda s: setup_skip_case(s, "mode"),
                 "cash": lambda s: shared_cash_case(s, "mode")}[family]
        strategies, frame, options, capital = build(seed)
        rng = np.random.default_rng([119000, seed, _GUARD_IMPL_FAMILIES.index(family)])
    rng.integers(2)  # Preserve subsequent seeded draws after removing the guard choice.
    realtest = options.get("selector_mode", "realtest") == "realtest"
    out = []
    for strategy in strategies:
        if len(strategies) == 1 or rng.random() < 0.5:
            form = str(rng.choice(_TYPED_GUARDS if realtest else _TYPED_GUARDS[1:2] + _TYPED_GUARDS[4:5]))
            strategy = dataclasses.replace(strategy, setup_skip=form)
        out.append(strategy)
    return out, frame, options, capital


_ALLOC_ORDER_FAMILIES = ("subset_a", "mode", "tracker", "capital", "caps", "hetero")


def alloc_order_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Reduce, exits before the allocation / exited slots and working order priority together,
    from a fifty-ninth generator (salted with the family): each layer is drawn on most cases
    (at least one), in the order Reduce, exit slots, priority, each from its own stream."""
    build = {"subset_a": subset_a_case, "mode": mode_case,
             "tracker": lambda s: tracker_case(s, "mode"),
             "capital": lambda s: capital_case(s, "subset_a"),
             "caps": lambda s: group_caps_case(s, "subset_a"),
             "hetero": hetero_session_case}[family]
    strategies, frame, options, capital = build(seed)
    index = _ALLOC_ORDER_FAMILIES.index(family)
    rng = np.random.default_rng([120000, seed, index])
    layers = [bool(rng.random() < 0.6) for _ in range(3)]
    if not any(layers):
        layers[int(rng.integers(0, 3))] = True
    for k, (on, draws) in enumerate(zip(layers, (_reduce_draws, _exit_slot_draws, _wop_draws))):
        if on:
            strategies, frame, options, capital = draws(np.random.default_rng([120000, seed, index, k + 1]),
                                                        strategies, frame, options, capital)
    return strategies, frame, options, capital


_BETA_FAMILIES = ("subset_a", "mode", "tracker", "allocation", "capital", "cash", "next_close", "pyramid",
                  "spill", "latency", "category", "coarse")


def beta_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Benchmark-beta exposure limits (beta_policy) over the RealTest corpus families, from a
    generator keyed on (123000, seed, family): a benchmark with a valid close wherever any
    symbol has one, a short rolling window with min_periods from 2 to the window, one to three
    net/gross bounds tight enough to bind (a positive minimum starts the book outside), overrides
    (negative and zero too), and sometimes a few blanked closes on non-benchmark symbols so held
    positions lose their beta (the unknown-notional rules). Every allocator impl runs the Python
    allocator under a beta policy; the selector is explicit RealTest."""
    build = {"subset_a": subset_a_case, "mode": mode_case,
             "tracker": lambda s: tracker_case(s, "mode"),
             "allocation": lambda s: allocation_case(s, "mode"),
             "capital": lambda s: capital_case(s, "subset_a"),
             "cash": lambda s: shared_cash_case(s, "mode"),
             "next_close": lambda s: next_close_case(s, "mode"),
             "pyramid": lambda s: pyramid_case(s, "subset_a"),
             "spill": lambda s: spill_case(s, "mode"),
             "latency": lambda s: fill_latency_case(s, "subset_a"),
             "category": lambda s: category_case(s, "subset_a"),
             "coarse": lambda s: coarse_case(s, "mixed")}[family]
    strategies, frame, options, capital = build(seed)
    # BETA-5 (owner 2026-10-02): beta_policy refuses pyramiding, spill and fill latency, so
    # those families keep their drawn strategies and data and drop the refused feature
    if family == "pyramid":
        strategies = [dataclasses.replace(st, allow_pyramid=False, max_pyramid=0) for st in strategies]
    elif family == "spill":
        options["volume_overflow"] = "truncate"
    elif family == "latency":
        options.pop("fill_latency_bars", None)
    rng = np.random.default_rng([123000, seed, _BETA_FAMILIES.index(family)])
    options["selector_mode"] = "realtest"  # beta_policy requires it explicitly
    rng.random()  # (a draw kept so the stream stays aligned with the prototype's cases)
    lookback = int(rng.choice([3, 5, 10, 20]))
    policy: dict[str, Any] = {
        "lookback": lookback,
        "min_periods": int(rng.choice([2, max(2, lookback // 2), lookback])),
    }
    if rng.random() < 0.7:
        policy["max_net_beta_exposure"] = float(rng.choice([0.05, 0.2, 0.5, 1.0]))
    if rng.random() < 0.35:
        low = float(rng.choice([-0.3, -0.05, 0.05]))
        if low <= policy.get("max_net_beta_exposure", np.inf):
            policy["min_net_beta_exposure"] = low
    if rng.random() < 0.5 or len(policy) == 2:
        policy["max_gross_beta_exposure"] = float(rng.choice([0.1, 0.4, 1.0]))
    close = frame["C"].unstack(level=1).astype(np.float64)
    valid = np.isfinite(close.to_numpy()) & (close.to_numpy() > 0.0)
    anywhere = valid.any(axis=1)
    symbols = [str(s) for s in close.columns]
    full = [s for k, s in enumerate(symbols) if not np.any(anywhere & ~valid[:, k])]
    blank_draw = rng.random()
    override_draws = rng.random(len(symbols))
    override_values = rng.choice([-1.0, 0.0, 0.5, 2.0], size=len(symbols))
    if not full:  # no symbol can serve as the benchmark: the case runs without a policy
        return strategies, frame, options, capital
    benchmark = full[int(rng.integers(0, len(full)))]
    policy["benchmark"] = benchmark
    overrides = {s: float(v) for s, d, v in zip(symbols, override_draws, override_values)
                 if s != benchmark and d < 0.2}
    if overrides:
        policy["overrides"] = overrides
    options["beta_policy"] = policy
    if blank_draw < 0.4 and family != "coarse":
        # a few closes of other symbols go missing (the benchmark keeps its own): their returns,
        # rolling betas and valuation closes are NaN on those rows
        frame = frame.copy()
        others = [s for s in symbols if s != benchmark]
        rows_all = np.flatnonzero(frame.index.get_level_values(1).isin(others))
        rows = rng.choice(rows_all[len(rows_all) // 5:], size=min(4, len(rows_all)), replace=False)
        frame.iloc[rows, frame.columns.get_loc("C")] = np.nan
        options["data_validation_mode"] = "warn"  # "off" leaves the close audit to fail on them
    return strategies, frame, options, capital


_FORMULA_FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "capital", "pyramid", "latency",
                     "partial", "spill", "exit_cap", "hetero", "margin", "funding", "split", "dividend",
                     "excursion")


def _formula_build(family: str):
    return {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
            "tracker": lambda s: tracker_case(s, "mode"),
            "cash": lambda s: shared_cash_case(s, "mode"),
            "capital": lambda s: capital_case(s, "subset_a"),
            "pyramid": lambda s: pyramid_case(s, "subset_a"),
            "latency": lambda s: fill_latency_case(s, "subset_a"),
            "partial": lambda s: partial_exit_case(s, "mode"),
            "spill": lambda s: spill_case(s, "mode"),
            "exit_cap": lambda s: exit_cap_case(s, "mode"),
            "hetero": hetero_session_case,
            "margin": lambda s: margin_case(s, "subset_a"),  # under cash_flow_inputs()
            "funding": lambda s: funding_case(s, "tracker"),
            "split": lambda s: split_case(s, "mode"),  # under corporate_action_inputs()
            "dividend": lambda s: dividend_case(s, "mode"),
            "excursion": lambda s: excursion_case(s, "mode")}[family]


# ---- group A: exit-context scalars in FlatExpr exit rules, levels and ExitQty ----------------
_SCALAR_RULES = (
    "unrealized_pct > 0.03 or unrealized_pct < -0.02",
    "unrealized_pnl < -0.002 * Equity or BarsHeld >= 6",
    "strategy_exits >= 2 and BarsHeld >= 1",
    "strategy_losses >= 1 and unrealized_pct < 0",
    "strategy_loss_pct > 0.01 or BarsHeld >= 5",
    "strategy_win_pct_alloc > 0.001 or strategy_loss_pct_alloc > 0.001 or BarsHeld >= 7",
    "strategy_entries > 3 and unrealized_pct > 0.005",
    "strategy_wins + strategy_win_pct * 10 > 2 or BarsHeld >= 4",
    "strategy_bars_per_year > 300 and unrealized_pnl > 0",
    "MAE < -0.01 * FillPrice * position_shares or MFE > 0.02 * FillPrice * position_shares",
)
_SCALAR_STOPS = {
    "long": ("FillPrice * (0.96 + 0.02 * (unrealized_pct > 0.02))",
             "FillPrice * (0.97 - 0.01 * (strategy_losses > 1))"),
    "short": ("FillPrice * (1.04 - 0.02 * (unrealized_pct > 0.02))",
              "FillPrice * (1.03 + 0.01 * (strategy_losses > 1))"),
}
_SCALAR_LIMITS = {"long": ("FillPrice * (1.05 + 0.02 * (strategy_exits > 2))",),
                  "short": ("FillPrice * (0.95 - 0.02 * (strategy_exits > 2))",)}
_SCALAR_QTYS = ("if(unrealized_pct > 0.01, 0.5, 1)", "if(strategy_losses > 1, 0.4, 1)")


def exit_scalar_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Exit-context runtime scalars (unrealized PnL / return at the formula bar, trade MAE / MFE,
    current-period strategy statistics and bars per period) in FlatExpr exit rules, runtime
    ExitStop / ExitLimit levels and ExitQty, from a fifty-fifth generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([127000, seed, _FORMULA_FAMILIES.index(family)])
    out = []
    for index, strategy in enumerate(strategies):
        if rng.random() >= 0.7 and not (index == len(strategies) - 1 and len(out) == index):
            out.append(strategy)
            continue
        side = "short" if strategy.side == "short" else "long"
        changes: dict[str, Any] = {}
        draw = rng.random()
        if draw < 0.65:
            changes["exit_rule"] = str(rng.choice(_SCALAR_RULES))
            if rng.random() < 0.5:
                changes["exit_time"] = str(rng.choice(["next_open", "this_close", "next_close"]))
        if draw >= 0.35:
            changes["exit_stop"] = str(rng.choice(_SCALAR_STOPS[side]))
        if rng.random() < 0.3:
            changes["exit_limit"] = str(rng.choice(_SCALAR_LIMITS[side]))
        if rng.random() < 0.25:
            changes["exit_qty"] = str(rng.choice(_SCALAR_QTYS))
        out.append(dataclasses.replace(strategy, **changes))
    return out, frame, options, capital


# ---- group B: dynamic-window series functions (AST family) --------------------------------
_SERIES_RULES = (
    "C < Highest(C, BarsHeld + 1) * 0.98",
    "SinceHigh(H, BarsHeld + 1) >= 2",
    "C < SMA(C, BarsHeld + 1)",
    "StdDev(C, BarsHeld + 2) > 0.02 * C",
    "Ref(C, BarsHeld) > C * 1.01 or BarsHeld >= 6",
    "SinceTrue(upday, BarsHeld + 1) >= 2",
    "CountTrue(upday, BarsHeld + 1) >= 3",
    "TrueInRow(dnday, BarsHeld + 1) >= 2",
    "SinceLow(L, BarsHeld + 1) == 0 and BarsHeld >= 2",
    "Avg(C, BarsHeld + 1) > C * 1.01",
    "LowestBars(L, BarsHeld + 3) >= 1 and BarsHeld >= 2",
    "C < HHV(H, min(BarsHeld + 1, 4)) * 0.97",
    "C > LLV(L, BarsHeld + 1) * 1.04 or BarsHeld >= 5",
    "CountTrue(upflag, BarsHeld + 2) >= 2",
    "SinceHigh(rC, BarsHeld + 3) >= 2",  # rC: a coarse close, ties within the window
    "LowestBars(rC, BarsHeld + 4) >= 1 and BarsHeld >= 2",
    "Highest(H, BarsHeld) > C * 1.05",  # BarsHeld 0: the loop raises, the kernel stops
)
_SERIES_STOPS = {"long": ("Highest(H, BarsHeld + 1) * 0.95", "SMA(L, BarsHeld + 2) * 0.97"),
                 "short": ("Lowest(L, BarsHeld + 1) * 1.05", "SMA(H, BarsHeld + 2) * 1.03")}
# (EntrySkip: the compiler raises NotImplementedError for a dynamic window instead of falling back)


def series_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Window functions whose period reads runtime values (Highest(H, BarsHeld + 1), SMA, StdDev,
    Ref, SinceHigh/Low, SinceTrue, CountTrue, TrueInRow, HighestBars/LowestBars) in AST-family
    exit rules and exit stops, over float, float32 and boolean panels, from a
    fifty-sixth generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([125000, seed, _FORMULA_FAMILIES.index(family)])
    frame = frame.copy()
    frame["upday"] = (frame["C"] > frame["O"]).astype(bool)
    frame["dnday"] = (frame["C"] < frame["O"]).astype(float)
    frame["upflag"] = np.where(rng.random(len(frame)) < 0.1, np.nan, frame["dnday"])
    frame["rC"] = (frame["C"].astype(float) / 2.0).round() * 2.0
    out = []
    for index, strategy in enumerate(strategies):
        if rng.random() >= 0.7 and not (index == len(strategies) - 1 and len(out) == index):
            out.append(strategy)
            continue
        side = "short" if strategy.side == "short" else "long"
        changes: dict[str, Any] = {}
        draw = rng.random()
        rules = _SERIES_RULES if rng.random() < 0.2 else _SERIES_RULES[:-1]
        if draw < 0.7:
            changes["exit_rule"] = str(rng.choice(rules))
            if rng.random() < 0.5:
                changes["exit_time"] = str(rng.choice(["next_open", "this_close", "next_close"]))
        if draw >= 0.4:
            changes["exit_stop"] = str(rng.choice(_SERIES_STOPS[side]))
        out.append(dataclasses.replace(strategy, **changes))
    return out, frame, options, capital


# ---- group D: aggregate items reading data columns at the item's symbol --------------------
_ITEM_SKIPS = ("PositionSum(position_shares * (C - fill_price)) > 40",
               "PositionSum(C > fill_price) >= 2", "PositionSum((C < MA10) * position_shares) > 30",
               "PositionSum(okflag * side) >= 2 | (NetExp > 0.8)")
_RT_ITEM_SKIPS = ("OrderSum(C > 30) >= 1", "PositionSum(position_shares * C) + OrderSum(C) > 2e4")
_ITEM_QTYS = ("1 + PositionSum(position_shares * (C > fill_price))", "10 + PositionSum((C < fill_price) * 5)")


def item_matrix_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """PositionSum / OrderSum items that read data columns at the position's (order's) symbol
    (PositionSum(position_shares * (C - fill_price))) in AST-family SetupSkip and Quantity,
    from a fifty-seventh generator."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "mode"), "cash": lambda s: shared_cash_case(s, "mode")}
    strategies, frame, options, capital = build[family](seed)
    rng = np.random.default_rng([129000, seed, _FORMULA_FAMILIES.index(family)])
    frame = frame.copy()
    frame["MA10"] = frame.groupby(level=1)["C"].transform(lambda c: c.rolling(10, min_periods=5).mean())
    realtest = options.get("selector_mode", "realtest") == "realtest"
    skips = _ITEM_SKIPS + (_RT_ITEM_SKIPS if realtest else ())
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if rng.random() < 0.6:
            changes["setup_skip"] = str(rng.choice(skips))
        if strategy.qty_type == "shares" and rng.random() < 0.4:
            changes["quantity_expr"] = str(rng.choice(_ITEM_QTYS))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


# ---- group C: the closed-trade context (T.* names, TradeStat*) -------------------------------
_TRADE_SKIPS = ("TradeStatSum(T.Profit, 3) < -50", "TradeStatAvg(T.NetPct, 5) < -0.01",
                "TradeStatMax(T.Profit) > 400", "T.Profit < 0 and T.DateOut >= 0",
                "TradeStatSum(T.Profit > 0, PosCount - 1) >= 3", "TradeStatStdDev(t_net_pct * 100, 4) > 3",
                "TradeStatMin(T.QtyOut * (T.PriceOut - T.PriceIn) * T.Side, 2) < -80")
_TRADE_RULES = ("T.PriceOut > C * 1.02 and BarsHeld >= 1", "TradeStatMin(T.Profit, 2) < -100 or BarsHeld >= 6",
                "T.Profit < 0 and BarsHeld >= 2", "TradeStatStdDev(T.NetPct, 4) > 0.03 or BarsHeld >= 5",
                "T.Bars > BarsHeld + 2", "C > T.PriceIn * 1.05 or T.Fraction > 0.2 or BarsHeld >= 7",
                "TradeStatSum(entry_price, BarsHeld - 2) > 1e9 or T.CommOut + T.CommIn > 20",
                "BarsHeld >= 1 + T.BarsHeld")
_TRADE_STOPS = {"long": ("FillPrice * (0.96 - 0.01 * (T.Profit < 0))",),
                "short": ("FillPrice * (1.04 + 0.01 * (T.Profit < 0))",)}


def trade_context_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The closed-trade context: the slot's last trade (T.Profit, T.PriceOut, T.DateOut, ...) and
    TradeStat Sum/Avg/Min/Max/StdDev over the strategy's trades (with counts that truncate to
    <= 0: every trade) in AST-family SetupSkip, exit rules and exit stops (clocked strategies
    too, FF-3), from a fifty-eighth generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([131000, seed, _FORMULA_FAMILIES.index(family)])
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        clocked = getattr(strategy, "decision_timeframe", None) is not None
        if rng.random() < 0.5:
            changes["setup_skip"] = str(rng.choice(_TRADE_SKIPS))
        draw = rng.random()
        if draw < 0.5:
            changes["exit_rule"] = str(rng.choice(_TRADE_RULES))
        elif draw < 0.7 and not clocked:  # (the clock slice takes no ExitStop)
            side = "short" if strategy.side == "short" else "long"
            changes["exit_stop"] = str(rng.choice(_TRADE_STOPS[side]))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


# ---- groups E and A2: MaxSetups of the AST family; previous-period statistics in sizing -------
_MS_AST = ("If(C > MA10, 1, 3)", "1 + (V > 100000)", "max(1, 4 - PosCount) * okflag",
           "If(C == C, 2, 1) + 0 * NetExp", "2 + (C < MA10) * nan")
_MS_FLAT = ("3 - strategy_entries", "2 + strategy_wins - strategy_losses")
# (If(T.Profit < 0, 1, 2) is left out: on a clocked strategy the loop raises at setup, see trade_context_case)
_STAT_QTY = ("10 + 5 * strategy_entries", "if(strategy_losses > 0, 5, 20)",
             "20 + 0 * strategy_bars_per_year + strategy_win_pct")
_STAT_QTY_FINAL = ("10 + 5 * StrategyEntries", "max(1, 30 - 3 * strategy_exits)")


def sizing_formula_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """MaxSetups formulas of the AST family (they read bar data) and
    previous-period strategy statistics / bars per period in Quantity, QtyFinal and FlatExpr
    MaxSetups, from a fifty-ninth generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([131000, seed, 100 + _FORMULA_FAMILIES.index(family)])
    frame = frame.copy()
    frame["MA10"] = frame.groupby(level=1)["C"].transform(lambda c: c.rolling(10, min_periods=5).mean())
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        draw = rng.random()
        if draw < 0.45:
            changes["max_setups"] = str(rng.choice(_MS_AST))
        elif draw < 0.6:
            changes["max_setups"] = str(rng.choice(_MS_FLAT))
        if strategy.qty_type == "shares" and rng.random() < 0.4:
            changes["quantity_expr"] = str(rng.choice(_STAT_QTY))
        if rng.random() < 0.3:
            changes["qty_final"] = str(rng.choice(_STAT_QTY_FINAL))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    if any(getattr(st, "qty_final", None) for st in out):
        # QtyFinal with StatsGroup caps stays on the loop (as in quantity_case)
        options.pop("rt_group_caps", None)
        groups = [g for g in options.get("stats_groups") or [] if "max_entries" in g]
        if groups:
            options["stats_groups"] = groups
        else:
            options.pop("stats_groups", None)
    return out, frame, options, capital


# ---- FF-6: the strategy snapshot, the entry side and Shares in Quantity and QtyFinal ---------
_SNAP_QTY = ("((S.Equity - S.M2M) / S.Equity) * 20", "if(StrategyM2M > 0, 30, 10)",
             "15 + 10 * (StrategyDrawdown < 0.01) + 0 * StrategyMAE",
             "max(1, 20 - 0.001 * StrategyDrawdownDlr - StrategyDrawdownBars)",
             "12 + 3 * side + Shares", "25 * StrategyEquity / Equity")
_SNAP_QTY_FINAL = ("max(1, 40 * (1 - StrategyDrawdown))", "10 + 5 * side",
                   "if(StrategyMFE > 0, 18, 9) + 0 * Shares")


def sizing_snapshot_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The strategy runtime snapshot (S.M2M / StrategyM2M, StrategyEquity, StrategyDrawdown*,
    MAE/MFE), the entry side and Shares in Quantity and QtyFinal (FF-6), from a sixty-first
    generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([131000, seed, 300 + _FORMULA_FAMILIES.index(family)])
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if strategy.qty_type == "shares" and rng.random() < 0.6:
            changes["quantity_expr"] = str(rng.choice(_SNAP_QTY))
        if rng.random() < 0.35:
            changes["qty_final"] = str(rng.choice(_SNAP_QTY_FINAL))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    if any(getattr(st, "qty_final", None) for st in out):
        # QtyFinal with StatsGroup caps stays on the loop (as in quantity_case)
        options.pop("rt_group_caps", None)
        groups = [g for g in options.get("stats_groups") or [] if "max_entries" in g]
        if groups:
            options["stats_groups"] = groups
        else:
            options.pop("stats_groups", None)
    return out, frame, options, capital


# ---- group B2: offsets whose count is any expression -----------------------------------------
_B2_RULES = ("C < C[BarsHeld * 0.5] * 0.99", "C > H[BarsHeld + min(Lookback, 3)] or BarsHeld >= 6",
             "C < C[min(Lookback, 2)] and BarsHeld >= 2")
_B2_RAISE = "C < C[BarsHeld - 1]"  # BarsHeld 0: int(-1) raises in the loop, the kernel stops


def offset_count_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Offsets whose count is an expression (a per-symbol Lookback column, BarsHeld arithmetic with
    truncation) in AST-family exit rules and runtime entry setups, from a sixtieth generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([131000, seed, 200 + _FORMULA_FAMILIES.index(family)])
    frame = frame.copy()
    symbols = frame.index.get_level_values(1)
    frame["Lookback"] = pd.Series(symbols).map(
        {s: float(k % 3 + 1) for k, s in enumerate(sorted(set(symbols)))}).to_numpy()
    frame["Always"] = True
    out = []
    for index, strategy in enumerate(strategies):
        changes: dict[str, Any] = {}
        if rng.random() < 0.5:
            changes["exit_rule"] = _B2_RAISE if rng.random() < 0.1 else str(rng.choice(_B2_RULES))
        if index > 0 and rng.random() < 0.4:
            # a symbol-dependent offset kept in the scalar fallback by an Extern gate
            # (a NaN count, e.g. Lookback on a symbol's missing rows, reads NaN; min() skips NaN)
            count = "Lookback" if rng.random() < 0.1 else "min(Lookback, 3)"
            changes["entry_setup"] = (f"({strategy.entry_setup}) and C[{count}] > 0 and "
                                      f"(Extern(@{strategies[0].name}, Shares == 0) or Always)")
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


# ---- group B in the entry contexts: SetupSkip, Quantity and MaxSetups fallbacks ---------------
_SERIES_ENTRY_SKIPS = ("Highest(H, PosCount + 2) > C * 1.04", "SMA(C, PendingCount + PosCount + 3) > C * 1.01",
                       "SinceLow(L, PosCount + 3) == 0", "StdDev(C, PosCount + 3) > 0.03 * C")
_SERIES_QTYS = ("5 + 10 * (C > SMA(C, PosCount + 3))", "20 - CountTrue(upday, PosCount + 4)")
_SERIES_MAX_SETUPS = ("1 + (SMA(C, PosCount + 2) > C)", "1 + TrueInRow(upday, PosCount + 3)")


def series_entry_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Dynamic-window functions in AST-family SetupSkip, Quantity, MaxSetups and EntrySkip (their
    period reads PosCount / PendingCount), from a sixty-first generator. (A dynamic QtyFinal runs on
    the loop: the core refuses its AST fallback.)"""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([125000, seed, 100 + _FORMULA_FAMILIES.index(family)])
    frame = frame.copy()
    frame["upday"] = (frame["C"] > frame["O"]).astype(bool)
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if rng.random() < 0.5:
            changes["setup_skip"] = str(rng.choice(_SERIES_ENTRY_SKIPS))
        if strategy.qty_type == "shares" and rng.random() < 0.4:
            changes["quantity_expr"] = str(rng.choice(_SERIES_QTYS))
        if rng.random() < 0.3:
            changes["max_setups"] = str(rng.choice(_SERIES_MAX_SETUPS))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    # EntrySkip (FF-2), from its own stream so the draws above keep their values
    erng = np.random.default_rng([125500, seed, _FORMULA_FAMILIES.index(family)])
    for k, strategy in enumerate(out):
        if getattr(strategy, "entry_skip", None) is None and erng.random() < 0.35:
            out[k] = dataclasses.replace(strategy, entry_skip=str(erng.choice(_SERIES_ENTRY_SKIPS)))
    return out, frame, options, capital


# Target mode: signed targets from price offsets (the frame route does not precompute
# indicators for quantity_expr).
_TARGETS = {
    "shares": ("If(C > C[5], 40, -30)", "If(C > C[1], 25, 0)",
               "If(C > C[10], 60, If(C < C[3], -20, 10))", "Round((C / C[10] - 1) * 400)"),
    "weight": ("If(C > C[5], 0.12, -0.08)", "If(C > C[2], 0.2, 0.05)", "If(C > C[15], 0.1, 0)"),
    "value": ("If(C > C[5], 15000, -8000)", "If(C > C[3], 20000, 0)"),
}
_RUNTIME_TARGETS = ("If(BarsHeld >= 6, 0, If(Shares == 0, 25, Shares * Side))",
                    "If(Shares == 0, If(C > C[5], 30, -30), Shares * Side)",
                    "Round(Equity * 0.03 / C) - Round(Cash * 0.01 / C)")  # the AST family
_TARGET_FAMILIES = ("subset_a", "mode", "selector", "tracker", "capital", "cash", "ledger", "dividend",
                    "split", "funding", "interest", "roll")


def target_case(seed: int, family: str = "subset_a", runtime: bool = False
                ) -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Target mode (position_mode="target") over the corpus families, from an eighty-third
    generator (salted with the family): one to all strategies become target strategies
    (signed share, weight or value targets from compiled rows, a declared side the target's
    own side overrides, NextOpen, ThisClose or NextClose, setup and strategy scores and MaxPerTurn that
    order the planner's candidates), mixed with the family's ordinary strategies; lot sizes,
    the deadband and drift-band policy, the symbol cap, weight-mode exposure caps, invested and free-cash
    caps tight enough that targets are clipped, suppressed or left working. ``runtime`` mixes
    in FlatExpr targets reading the position and AST-family targets. The dividend and split families need
    corporate_action_inputs(), the roll family roll_cost_inputs()."""
    build = {"subset_a": subset_a_case, "mode": mode_case, "selector": selector_case,
             "tracker": lambda s: tracker_case(s, "subset_a"),
             "capital": lambda s: capital_case(s, "subset_a"),
             "cash": lambda s: shared_cash_case(s, "subset_a"),
             "ledger": lambda s: ledger_case(s, "tracker"),
             "dividend": lambda s: dividend_case(s, "subset_a"),
             "split": lambda s: split_case(s, "subset_a"),
             "funding": lambda s: funding_case(s, "subset_a"),
             "interest": lambda s: interest_case(s, "subset_a"),
             "roll": lambda s: roll_cost_case(s, "subset_a")}[family]
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([83000, seed, _TARGET_FAMILIES.index(family)])
    # an account model without shorting refuses a declared short side; a signed target
    # closes to flat there instead of opening a short
    long_only = bool(options.get("account_model"))
    k = len(strategies)
    chosen = {int(x) for x in rng.choice(k, size=int(rng.integers(1, k + 1)), replace=False)}
    out = []
    for index, st in enumerate(strategies):
        if index not in chosen:
            out.append(st)
            continue
        unit = str(rng.choice(["shares", "shares", "weight", "value"]))
        expr = str(rng.choice(_TARGETS[unit]))
        if runtime and rng.random() < 0.5:
            unit, expr = "shares", str(rng.choice(_RUNTIME_TARGETS))
        timing = str(rng.choice(["next_open", "next_open", "this_close", "next_close"]))
        spec: dict[str, Any] = dict(
            name=st.name, side="long" if long_only else str(rng.choice(["long", "long", "short"])),
            position_mode="target", entry_setup="", exit_rule="", quantity_expr=expr, qty_type=unit,
            entry_time=timing, exit_time=timing, setup_score=str(rng.choice(["C / C[5]", "C[3] / C", "1"])),
            is_tracker=bool(getattr(st, "is_tracker", False)),
        )
        if rng.random() < 0.3 and family != "selector":  # a Python selector refuses StrategyScore
            spec["strategy_score"] = float(rng.choice([1.0, 2.0, 3.0]))
        if rng.random() < 0.3:
            spec["max_per_turn"] = int(rng.integers(1, 3))
        out.append(AdvancedStrategy(**spec))
    # target strategies stay in a StatsGroup (and its caps) only sometimes, never in one with
    # MaxEntries (the loop refuses target members there)
    names = {st.name for st in out if getattr(st, "position_mode", "orders") == "target"}
    keep = rng.random() < 0.3
    groups = []
    for g in options.get("stats_groups") or []:
        members = g.get("strategies", [])
        if isinstance(members, str):
            members = [st.name for st in out] if members.upper() in ("ALL", "*") else [members]
        members = [m for m in members if (keep and "max_entries" not in g) or m not in names]
        if members:
            groups.append({**g, "strategies": members})
    if groups:
        options["stats_groups"] = groups
    else:
        options.pop("stats_groups", None)
        options.pop("rt_group_caps", None)
    lot = rng.random()
    if lot < 0.2:
        options["qty_lot_size"] = 5.0
    elif lot < 0.3:
        options["qty_lot_size"] = 0.5
    policy: dict[str, float] = {}
    if rng.random() < 0.35:
        policy["min_delta_weight"] = float(rng.choice([0.005, 0.02]))
    if rng.random() < 0.25:
        policy["min_trade_value"] = float(rng.choice([300.0, 1500.0]))
    # the drift band from its own generator, so the draws above keep each seed's case
    band_rng = np.random.default_rng([83001, seed, _TARGET_FAMILIES.index(family)])
    if band_rng.random() < 0.3:
        policy["drift_band"] = float(band_rng.choice([0.05, 0.2]))
    if policy:
        options["target_policy"] = policy
    if rng.random() < 0.3:
        options["max_symbol_exposure"] = float(rng.choice([0.08, 0.15]))
    if rng.random() < 0.35:  # weight mode: the planner and the account check read the same fractions
        for key in ("max_net_exposure", "max_long_net_exposure", "max_gross_exposure"):
            options.pop(key, None)
        options["exposure_mode"] = "weight"
        options[str(rng.choice(["max_gross_exposure", "max_long_net_exposure", "max_net_exposure"]))] = \
            float(rng.choice([0.3, 0.6, 0.9]))
    cash = rng.random()
    if cash < 0.2:
        options["min_free_cash"] = float(rng.choice([20_000.0, 50_000.0]))
    elif cash < 0.3:
        options["allow_negative_free_cash"] = True
    if rng.random() < 0.2:
        options["max_invested"] = float(rng.choice([40_000.0, 80_000.0]))
    if rng.random() < 0.15:
        options["max_volume_participation"] = float(rng.choice([0.0005, 0.002]))
    return out, frame, options, capital


# ---- OrderSum over the working orders (RES-5, SEL-2) -----------------------------------------
_ORDERSUM_FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "capital", "latency", "spill",
                      "partial", "hetero")
_OS_SETUPS = (  # (a bare OrderSum in an entry setup or score is a compile error: inside Extern only)
    "({setup}) and Extern(@{other}, OrderSum(1)) == 0", "({setup}) and Extern(@{name}, OrderSum(1)) < 2",
    "({setup}) and Extern(@combined, OrderSum(side * fillfraction)) < 0.2",
    "({setup}) and Extern(@{other}, OrderSum(1, symbol)) == 0", "({setup}) and Extern(@combined, OrderSum(C > 30)) < 3")
_OS_SCORES = ("ROC(C, 5) - 0.01 * Extern(@{name}, OrderSum(1))",
              "C / MA(C, 10) + Extern(@combined, OrderSum(side * fillfraction))",
              "-ROC(C, 3) + 0.001 * Extern(@{other}, OrderSum(1))")
_OS_QTYS = {"shares": ("10 + 5 * OrderSum(1)", "40 - 7 * Extern(@combined, OrderSum(1))",
                       "25 * (1 - OrderSum(side * fillfraction))", "15 + OrderSum(C > 30, symbol)"),
            "percent": ("0.15 - 0.03 * OrderSum(1)", "0.1 + 0.2 * Extern(@combined, OrderSum(side * fillfraction))")}
_OS_MAX_SETUPS = ("if(OrderSum(1) >= 2, 0, 3)", "3 - OrderSum(1)", "if(Extern(@combined, OrderSum(1)) >= 3, 1, 2)")
_OS_SKIPS = ("OrderSum(1) >= 2", "Extern(@{other}, OrderSum(1)) >= 1", "OrderSum(side * fillfraction) > 0.1",
             "Extern(@combined, PositionSum(1) + OrderSum(1)) >= 4", "OrderSum(C > 30) + PosCount >= 3")


def ordersum_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """OrderSum counting the working orders: in runtime entry setups and setup scores (all
    working orders), Quantity (those other than the order sized), MaxSetups and, under the
    Python selectors, SetupSkip (SEL-2); often longer-lived limit and stop orders, from a
    fifty-ninth generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([133000, seed, _ORDERSUM_FAMILIES.index(family)])
    names = [st.name for st in strategies]
    if rng.random() < 0.6:
        options["entry_order_days"] = int(rng.choice([2, 3, 5]))
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        other = str(rng.choice(names))
        if rng.random() < 0.4:
            changes["entry_setup"] = str(rng.choice(_OS_SETUPS)).format(setup=strategy.entry_setup, other=other,
                                                                       name=strategy.name)
        if rng.random() < 0.3:
            changes["setup_score"] = str(rng.choice(_OS_SCORES)).format(other=other, name=strategy.name)
        unit = "percent" if strategy.qty_type == "percent" else "shares"
        if strategy.qty_type in ("percent", "shares") and rng.random() < 0.4:
            changes["quantity_expr"] = str(rng.choice(_OS_QTYS[unit]))
        if rng.random() < 0.25:
            changes["max_setups"] = str(rng.choice(_OS_MAX_SETUPS))
        if rng.random() < 0.4:
            changes["setup_skip"] = str(rng.choice(_OS_SKIPS)).format(other=other)
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


_GUARD_STRIPPED_FAMILIES = ("subset_a", "mode", "selector")


def guard_stripped_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Allocator-enforced guards with no runtime SetupSkip, from a sixtieth generator."""
    strategies, frame, options, capital = guard_case(seed, family)
    rng = np.random.default_rng([135000, seed, _GUARD_STRIPPED_FAMILIES.index(family)])
    rng.integers(2)  # Preserve subsequent seeded draws after removing the guard choice.
    realtest = options.get("selector_mode", "realtest") == "realtest"
    # (the compiler keeps an hourly draw's guard in the runtime SetupSkip)
    strips = realtest and options.get("timeframe") != "1h"
    if strips and not (options.get("full_rt_compatibility") or options.get("use_library_data_block")
                       or options.get("exposure_mode") == "weight"):
        options["full_rt_compatibility"] = True
    out = []
    for strategy in strategies:
        skip = None
        if strips and rng.random() < 0.8:
            skip = _GUARDS[strategy.side][0]
        out.append(dataclasses.replace(strategy, setup_skip=skip))
    return out, frame, options, capital


_RUNTIME_ID_FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "capital", "latency", "spill",
                        "partial", "hetero")
# side and OrderNetExp are refused in EntrySkip (no entry fill and no allocation pass there: both read 0);
# PosCount/PendingCount/NetExp keep the draw count
_ID_ENTRY_SKIPS = ("PendingCount > 1", "(PosCount > 2) | (V < 30000)", "(NetExp > 0.4) & (PendingCount == 0)",
                   "0.1 * PosCount < NetExp - 0.5")


def order_lifetime_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Working-order lifetimes from entry_order_calendar_days beside entry_order_days (an order
    expires at whichever age comes first), and FlatExpr EntrySkips reading the allocator counts and
    NetExp, from a sixty-first generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([137000, seed, _RUNTIME_ID_FAMILIES.index(family)])
    if rng.random() < 0.7:
        options["entry_order_calendar_days"] = int(rng.choice([1, 2, 3]))
        if rng.random() < 0.5:
            options["entry_order_days"] = int(rng.choice([0, 1, 2, 4]))
    out = []
    for strategy in strategies:
        if rng.random() < 0.4:
            strategy = dataclasses.replace(strategy, entry_skip=str(rng.choice(_ID_ENTRY_SKIPS)))
        out.append(strategy)
    return out, frame, options, capital


_MATERIALIZATION_FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "capital", "latency",
                             "partial", "spill", "hetero", "guard", "guard_clock", "mixed_clock",
                             "exit_slots", "caps", "lifetime", "target")
_MAT_LIMITS = {"long": ("IIF(C > MA(C, 5), C * 0.996, nan)", "IIF(V > 40000, nan, C * 0.998)"),
               "short": ("IIF(C < MA(C, 5), C * 1.004, nan)", "IIF(V > 40000, nan, C * 1.002)")}
_MAT_STOPS = {"long": ("IIF(ROC(C, 3) > 0, Highest(H, 3), nan)",),
              "short": ("IIF(ROC(C, 3) < 0, Lowest(L, 3), nan)",)}
_MAT_SKIPS = ("NetExp > {cap}", "OrderNetExp > 0.05", "(NetExp < -{cap}) | (OrderNetExp < -0.2)",
              "(NetExp > {cap}) | (V < 30000)")


def materialization_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """In-market order accounting: stop and limit entries whose order price is NaN on some
    bars beside market entries (materialization-aware, such a candidate is no order and takes
    no slot, cap or same-symbol count), same-symbol limits per strategy and per StatsGroup,
    and SetupSkips and stripped guards reading NetExp and OrderNetExp from the whole book or
    from the orders only (setupskip_netexp_source), from a sixty-fourth generator."""
    build = {"guard": lambda s: guard_case(s, "subset_a"), "guard_clock": lambda s: guard_case(s, "clock"),
             "mixed_clock": lambda s: mixed_clock_case(s, "caps"),
             "exit_slots": lambda s: exit_slots_case(s, "subset_a"),
             "caps": lambda s: group_caps_case(s, "subset_a"),
             "lifetime": lambda s: order_lifetime_case(s, "subset_a"),
             "target": lambda s: target_case(s, "subset_a")}.get(family) or _formula_build(family)
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([141000, seed, _MATERIALIZATION_FAMILIES.index(family)])
    options["setupskip_netexp_source"] = str(rng.choice(["portfolio", "order_only"]))
    if options.get("selector_mode", "realtest") == "realtest" and rng.random() < 0.5:
        names = [st.name for st in strategies if str(getattr(st, "position_mode", "orders")) != "target"]
        members = names if rng.random() < 0.5 else names[: max(1, len(names) // 2)]
        options["stats_groups"] = [*(options.get("stats_groups") or []),
                                   {"name": "mss", "strategies": members,
                                    "max_same_symbol": int(rng.integers(1, 3))}]
        options["allow_multi_strategy_same_symbol"] = bool(rng.random() < 0.6)
    guarded = family in ("guard", "guard_clock")
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if str(getattr(strategy, "position_mode", "orders")) != "target":
            draw = rng.random()
            if draw < 0.4:
                changes.update(entry_limit=str(rng.choice(_MAT_LIMITS[strategy.side])), entry_stop=None,
                               entry_time=None)
            elif draw < 0.6:
                changes.update(entry_stop=str(rng.choice(_MAT_STOPS[strategy.side])), entry_limit=None,
                               entry_time=None)
            if not guarded and rng.random() < 0.4:
                changes["setup_skip"] = str(rng.choice(_MAT_SKIPS)).format(cap=float(rng.choice([0.2, 0.4, 0.8])))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


_TC_RELEASE_FAMILIES = ("subset_a", "mode", "tracker", "cash", "mixed_clock", "caps", "category", "spill",
                        "latency", "lifetime")


def thisclose_release_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The ThisClose release pass, from a sixty-ninth generator (salted with the family):
    market ThisClose entries beside next-bar limit and stop orders placed away from the
    market (many end unfilled), under tight strategy MaxPositions and a StatsGroup with
    slot, new-position and money caps, so a bar's dead orders free their reservations for
    that bar's ThisClose candidates."""
    build = {"mixed_clock": lambda s: mixed_clock_case(s, "caps"),
             "caps": lambda s: group_caps_case(s, "subset_a"),
             "category": lambda s: category_case(s, "mode"),
             "lifetime": lambda s: order_lifetime_case(s, "subset_a")}.get(family) or _formula_build(family)
    strategies, frame, options, capital = build(seed)
    rng = np.random.default_rng([171000, seed, _TC_RELEASE_FAMILIES.index(family)])
    out = []
    for k, strategy in enumerate(strategies):
        if str(getattr(strategy, "position_mode", "orders")) == "target":
            out.append(strategy)
            continue
        short = strategy.side == "short"
        clocked = getattr(strategy, "decision_timeframe", None) is not None
        changes: dict[str, Any] = {"max_positions": int(rng.integers(1, 3))}
        if k % 2 == 1 or rng.random() < 0.2:  # a market ThisClose entry
            changes.update(entry_time="this_close", entry_limit=None, entry_stop=None)
        elif not clocked or strategy.entry_limit is not None or strategy.entry_stop is not None:
            if rng.random() < 0.6:
                far = float(rng.choice([0.99, 0.98]))
                changes.update(entry_limit=f"C * {2.0 - far}" if short else f"C * {far}", entry_stop=None)
            else:
                changes.update(entry_stop="Lowest(L, 3) * 0.995" if short else "Highest(H, 3) * 1.005",
                               entry_limit=None)
            changes["entry_time"] = None
        out.append(dataclasses.replace(strategy, **changes))
    if options.get("selector_mode", "realtest") == "realtest":
        names = [st.name for st in out if str(getattr(st, "position_mode", "orders")) != "target"
                 and not getattr(st, "is_tracker", False)]
        group: dict[str, Any] = {"name": "tcr", "strategies": names, "max_positions": int(rng.integers(1, 4))}
        for key, values in (("max_new_positions", [1, 2]), ("max_invested", [20_000.0, 45_000.0])):
            if rng.random() < 0.4:
                group[key] = values[int(rng.integers(0, 2))]
        options["rt_group_caps"] = True
        options["stats_groups"] = [*(options.get("stats_groups") or []), group]
    return out, frame, options, capital


_LIBRARY_ALIAS_FAMILIES = ("subset_a", "mode", "selector", "tracker", "hetero", "partial")


def library_alias_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Library items named in another case (CanTrade read as cantrade, VolRank as volrank) by
    runtime entry setups and scores, beside working-order counts, from a sixty-fifth generator:
    the matrix table holds both spellings as one array."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([143000, seed, _LIBRARY_ALIAS_FAMILIES.index(family)])
    options["library"] = {**dict(options.get("library") or {}),
                          "CanTrade": f"C > MA(C, {int(rng.integers(4, 12))})", "VolRank": "V * C / 1000000"}
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if rng.random() < 0.7:
            gate = str(rng.choice(["cantrade", "CANTRADE", "cantrade or volrank > 2"]))
            changes["entry_setup"] = f"({strategy.entry_setup}) and ({gate}) and Extern(@combined, OrderSum(1)) < 4"
        if rng.random() < 0.4:
            changes["setup_score"] = str(rng.choice(["volrank + Extern(@combined, OrderSum(1))",
                                                     "VOLRANK * (1 + cantrade)"]))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


_EXIT_MA_FAMILIES = ("subset_a", "mode", "selector", "tracker", "hetero", "partial", "spill", "latency")
_EXIT_MAS = ("(C < rt_ma(C, {k}) and C < FillPrice * 1.03) or BarsHeld >= 6",
             "C > rt_ma(C, {k}) * (1 + 0 * FillPrice) and BarsHeld >= 2",
             "rt_ma(V, {k}) < V * 0.8 or C < FillPrice * 0.97",
             "(rt_ma(H, {k}) - rt_ma(L, 3)) > 0.02 * FillPrice and BarsHeld >= 1")


def exit_ma_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The imported MA (rt_ma: N physical source bars, or a partial start with
    UseAvailableBars) inside runtime exit rules, over gappy panels, from a sixty-sixth
    generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([145000, seed, _EXIT_MA_FAMILIES.index(family)])
    draw = rng.random()
    if draw < 0.3:
        options["use_available_bars"] = True
    elif draw < 0.6:
        options["rt_library_use_available_bars"] = bool(rng.random() < 0.5)
    out = []
    for strategy in strategies:
        if rng.random() < 0.75:
            rule = str(rng.choice(_EXIT_MAS)).format(k=int(rng.integers(3, 15)))
            strategy = dataclasses.replace(strategy, exit_rule=rule)
        out.append(strategy)
    return out, frame, options, capital


_SETUPSUM_SKIPS = ("SetupSum(1) > 3", "SetupSum(1, Symbol) > 1", "Extern(@combined, SetupSum(C > 30)) >= 4",
                   "SetupSum(side) + PosCount > 4", "Extern(@{other}, SetupSum(1)) >= 2",
                   "(SetupSum(okflag * C) > 400) | (NetExp > 0.6)")
_SETUPSUM_MAX_SETUPS = ("SetupSum(1) - 1", "if(SetupSum(C > 40) >= 3, 1, 2)", "Extern(@combined, SetupSum(1)) / 2")


def setupsum_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """SetupSum in SetupSkip (RealTest's allocation: the candidates its call has reached; the
    Python selectors: the bar's entry setups) and MaxSetups (the bar's entry setups), over
    the formula families, from a sixty-second generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([139000, seed, _ORDERSUM_FAMILIES.index(family)])
    names = [st.name for st in strategies]
    out = []
    for strategy in strategies:
        changes: dict[str, Any] = {}
        if rng.random() < 0.6:
            form = str(rng.choice(_SETUPSUM_SKIPS)).format(other=str(rng.choice(names)))
            if "Symbol" in form and getattr(strategy, "decision_timeframe", None) is not None:
                form = _SETUPSUM_SKIPS[0]  # (on a clock the compiler reads Symbol as a clock column)
            changes["setup_skip"] = form
        if rng.random() < 0.3:
            changes["max_setups"] = str(rng.choice(_SETUPSUM_MAX_SETUPS))
        out.append(dataclasses.replace(strategy, **changes) if changes else strategy)
    return out, frame, options, capital


_TARGET_SCORE_FAMILIES = ("subset_a", "mode", "selector", "tracker", "capital", "cash", "ledger")
_TARGET_SCORES = ("C / C[5] + 0 * SetupSum(1)", "C[3] / C + 0.001 * TradeStatSum(1)",
                  "C / C[5] - 0.01 * Extern(@combined, PositionSum(1))", "C / C[5] + 0.0001 * SetupSum(C > 30)",
                  "C / C[5] - 0.002 * TradeStatAvg(T.Profit > 0, 3)", "C[3] / C + 0.0001 * TradeStatMax(T.Profit, 2)",
                  "Extern(@combined, Equity) / 1e7 + C / C[5]")


def target_score_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Runtime SetupScores of target strategies (SetupSum over the bar's entry setups, the
    closed-trade context, scoped values), evaluated at the decision row in the target
    quantity's context, from a sixty-third generator over target_case."""
    strategies, frame, options, capital = target_case(seed, family)
    rng = np.random.default_rng([141000, seed, _TARGET_SCORE_FAMILIES.index(family)])
    out = []
    for strategy in strategies:
        if getattr(strategy, "position_mode", "orders") == "target" and rng.random() < 0.7:
            strategy = dataclasses.replace(strategy, setup_score=str(rng.choice(_TARGET_SCORES)))
        out.append(strategy)
    return out, frame, options, capital


_MIX_ENTRY_SKIPS = ("OrderSum(1) >= 2", "Extern(@combined, OrderSum(1)) >= 3", "OrderSum(side * fillfraction) > 0.1",
                    "OrderSum(1, symbol) + PosCount >= 3")


def mixed_entry_skip_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Mixed clocks (mixed_clock_case) and AST-family EntrySkips reading OrderSum: the pass's
    whole order set (MIX-2), from a sixty-fourth generator."""
    strategies, frame, options, capital = mixed_clock_case(seed, family)
    rng = np.random.default_rng([143000, seed, _MIXED_CLOCK_FAMILIES.index(family)])
    out = [dataclasses.replace(st, entry_skip=str(rng.choice(_MIX_ENTRY_SKIPS))) if rng.random() < 0.6 else st
           for st in strategies]
    return out, frame, options, capital


_POM_FAMILIES = ("mode", "selector", "tracker", "cash", "capital", "spill", "partial")


def price_on_market_case(seed: int, family: str = "mode") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """price_on_market="close": a market entry without an entry time (outside RealTest's
    allocator mode) fills at the close of its fill bar, with the close class, from a
    sixty-fifth generator over the run-mode families (whose loose draws drop the entry time)."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([145000, seed, _POM_FAMILIES.index(family)])
    options["price_on_market"] = "close"
    if rng.random() < 0.6:  # without allocator_mode an omitted market entry time stays None
        options.pop("allocator_mode", None)
        out = [dataclasses.replace(st, entry_time=None)
               if (st.entry_limit is None and st.entry_stop is None and getattr(st, "decision_timeframe", None) is None
                   and st.entry_time == "next_open" and rng.random() < 0.7) else st
               for st in strategies]
    else:
        out = list(strategies)
    return out, frame, options, capital


_SCOPE_BAR_SKIPS = ("Extern(@{other}, StrategyBarsPerYear) != 252 and NetExp > 0.4",
                    "Extern(@{other}, S.BPM) * 0 + Extern(@{other}, S.BPW) > 6",
                    "(Extern(@{other}, StrategyBarsPerQuarter) > 70) & (PosCount >= 2)")


def scope_bars_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """A one-strategy Extern scope's bars per period (RES-7) in AST-family SetupSkips, from a
    sixty-sixth generator over the formula families (hourly draws give other counts)."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([147000, seed, _ORDERSUM_FAMILIES.index(family)])
    names = [st.name for st in strategies]
    out = [dataclasses.replace(st, setup_skip=str(rng.choice(_SCOPE_BAR_SKIPS)).format(other=str(rng.choice(names))))
           if rng.random() < 0.6 else st for st in strategies]
    return out, frame, options, capital



def alloc_minus_orders_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """alloc_minus_orders (D.4): every sizing base less its working orders' notional (at the
    open; scheduled NextClose bases at the valuation close), over the formula families with
    longer-lived orders, from a sixty-seventh generator."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([149000, seed, _ORDERSUM_FAMILIES.index(family)])
    options["alloc_minus_orders"] = True
    if rng.random() < 0.6:
        options["entry_order_days"] = int(rng.choice([2, 3, 5]))
    return strategies, frame, options, capital


def price_step_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """The global directional order-price step (price_round_step_ge1 / _lt1, a Photon option)
    before RealTest PriceRound on every entry and exit level (PRS-1), over the formula families,
    from a sixty-eighth generator: steps on and off PriceRound's grid, strategies with and
    without their own PriceRound."""
    strategies, frame, options, capital = _formula_build(family)(seed)
    rng = np.random.default_rng([151000, seed, _ORDERSUM_FAMILIES.index(family)])
    options["price_round_step_ge1"] = float(rng.choice([0.03, 0.1, 0.125, 0.2, 0.25, 0.5]))
    options["price_round_step_lt1"] = float(rng.choice([0.0, 0.001, 0.01]))
    out = [dataclasses.replace(st, price_round=None) if rng.random() < 0.3 else st for st in strategies]
    return out, frame, options, capital


def catalogue_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Imported functions prepared once and consumed by the compiled bar core."""
    from photontest.normalize import normalize_expression
    strategies, frame, options, capital = _formula_build(family)(seed)
    definitions = {
        'NativeWhen': 'WhenTrue(C>C[1],C+1,10,2)',
        'NativeSum': 'SumSince(C>C[1],C+1)',
        'NativeSumSecond': 'SumSince(C>C[1],C+1,5,2)',
        'NativeTop': 'Top(C*1000,2)',
        'NativePeak': 'Peak(C,5)', 'NativePeakBars': 'PeakBars(C,5)',
        'NativeTrough': 'Trough(C,5)', 'NativeTroughBars': 'TroughBars(C,5)',
        'NativeProduct': 'Product(C/100,3)',
        'NativeSequence': 'Sequence(5,C>C[1],C<C[1])',
        'NativeRank': 'Rank(C,5)', 'NativePercent': 'PercentRank(C,5)',
        'NativeRankN': 'RankN(2,C,5)', 'NativePercentN': 'PercentRankN(50,C,5)',
        'NativeIntercept': 'YInt(C,5)', 'NativeSpike': 'SigSpike(5)',
        'NativeSlope':'Slope(C,BarNum*2,5)', 'NativeLinReg':'LinReg(C,5)',
        'NativeStdErr':'StdErr(C,5)', 'NativeHVOL':'HVOL(5,252)',
        'NativeSkew':'Skewness(C,5)', 'NativeCount':'CountTrue(C>C[1],5)',
        'NativeCountAll':'CountTrue(C>C[1])', 'NativeCross':'Cross(C,C[1])',
        'NativeMath': 'Exp(0)+Sign(C)+MaxN(2,1,2,3)+Rescale(C,0,100,0,1,True)',
        'NativeBranch': 'Select(C>0,Switch(Sign(C),1,Item("NativeMath"),0),0)+InSet(1,1,2)',
        'NativeTrig': 'Sine(30)+Cosine(60)+Tangent(45)',
        'NativeDate': 'NthOfMonth(1,2)+Days(20240101,20240103)',
        'NativeDateParts': 'DateDay(BarDate)+DateMonth(BarDate)',
        'NativeString': 'ToNum(Left("12345",3))+Find("AbCd","bc")+Match(ToLower("AbC"),"abc")+ToNum(Format("{#2}",12.25))',
    }
    library = dict(options.get('library') or {})
    library.update({name:normalize_expression(value,source='realtest',resolve_functions=True)
                    for name,value in definitions.items()})
    options = {**options,'library':library}
    keys = tuple(definitions)
    out = []
    for index,strategy in enumerate(strategies):
        # Every prepared function affects a score/gate across the seeded family;
        # retain sizing, exits, clocks and accounting of the base corpus case.
        score = ' + '.join(f'NoNan({key})' for key in keys)
        out.append(dataclasses.replace(strategy, setup_score=f'({strategy.setup_score}) + 0.001 * ({score})',
                                       entry_setup=f'({strategy.entry_setup}) and NativeMath>0'))
    return out,frame,options,capital


def catalogue_trade_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Source-specific empty-history TradeStat lowering on the existing core opcodes."""
    from photontest.normalize import normalize_expression
    strategies,frame,options,capital = _formula_build(family)(seed)
    out = []
    for strategy in strategies:
        skip = 'TradeStatAvg(T.Profit,2) < -25 or TradeStatSum(T.Profit,3) < -100'
        rule = 'BarsHeld>=3 or TradeStatMax(T.Profit,2)>100 or TradeStatStdDev(T.NetPct,2)>0.03 or TradeStatMin(T.Profit,2)<-100'
        out.append(dataclasses.replace(strategy,setup_skip=normalize_expression(skip,source='realtest'),
                                       exit_rule=normalize_expression(rule,source='realtest')))
    return out,frame,options,capital


def catalogue_group_case(seed: int, family: str = "subset_a") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Supplied numeric classification columns use the shared prepared group path."""
    from photontest.normalize import normalize_expression
    strategies,frame,options,capital = _formula_build(family)(seed)
    frame=frame.copy()
    names=sorted(frame.index.get_level_values('symbol').unique())
    codes=frame.index.get_level_values('symbol').map({name:index for index,name in enumerate(names)}).to_numpy()
    groups={'ByGroup':'group','ByMkt':'market','ByEcon':'econ','ByCII':'cii','ByListNum':'list_num'}
    library=dict(options.get('library') or {})
    keys=[]
    for offset,(function,column) in enumerate(groups.items()):
        frame[column]=100000000+(codes+offset)%3
        key='Native'+function
        library[key]=normalize_expression(f'#Count #{function} C',source='realtest')
        keys.append(key)
    options={**options,'library':library}
    score=' + '.join(keys)
    out=[dataclasses.replace(strategy,setup_score=f'({strategy.setup_score}) + 0.001 * ({score})') for strategy in strategies]
    return out,frame,options,capital


def benchmark_case(seed: int, family: str = 'daily') -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Importer path for independent AccountSize basis, fixed start, and clocks/scopes."""
    import tempfile
    from pathlib import Path
    from photontest.rts_import import import_rts
    from photontest.realtest_execution import _engine_options, _strategy_from_dict
    if family not in {'daily', 'weekly', 'extern', 'cost', 'sleeves', 'cap'}:
        raise ValueError(f'Unknown Benchmark corpus family: {family}')
    rng = np.random.default_rng(67000 + seed)
    frame = _frame(rng, pd.bdate_range('2025-01-02', periods=45), 4, gaps=False, nan_fields=False)
    frame['BenchSymbol'] = (frame.index.get_level_values('symbol') == 'S00').astype(float)
    clock = 'Weekly' if family == 'weekly' else 'Daily'
    quantity = '1 + Extern(@bench, S.Positions)' if family == 'extern' else '2'
    benchmark_fields = ''
    ordinary_fields = ''
    qty_type = 'Shares'
    bench_quantity = int(rng.integers(80, 120))
    compounded = 'False'
    if family == 'cost':
        benchmark_fields = '    Commission: 2\n'
        ordinary_fields = '    Commission: 2\n'
    elif family == 'sleeves':
        ordinary_fields = '    StartPercent: 100\n    Compounded: True\n'
        qty_type, bench_quantity, compounded = 'Percent', 50, 'True'
    elif family == 'cap':
        frame['BenchSymbol'] = frame.index.get_level_values('symbol').isin(['S00', 'S01']).astype(float)
        benchmark_fields = f'    MaxInvested: {int(rng.integers(500, 1200))}\n'
        bench_quantity = 5
    source = f'''Benchmark: bench
    BarSize: {clock}
    EntrySetup: BenchSymbol and C > C[1]
    ExitRule: C < C[1]
    EntryTime: NextOpen
    ExitTime: ThisClose
    QtyType: {qty_type}
    Quantity: {bench_quantity}
    QtyRound: 0
    MaxPositions: {2 if family == "cap" else 1}
    Compounded: {compounded}
    StrategyScore: 100
{benchmark_fields}Strategy: Real
{ordinary_fields}    EntrySetup: not BenchSymbol and C > C[1]
    ExitRule: BarsHeld >= 2
    EntryTime: NextOpen
    ExitTime: ThisClose
    QtyType: Shares
    Quantity: {quantity}
    QtyRound: 0
    MaxPositions: 2
Combined:
    MaxPositions: 2
'''
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'benchmark.rts'
        path.write_text(source)
        cfg, notes = import_rts(path)
    errors = [note for note in notes if note.level == 'error']
    if errors:
        raise ValueError(str(errors))
    strategies = [_strategy_from_dict(payload, parameters={}) for payload in cfg['strategies']]
    options = _engine_options(cfg, {'initial_capital': 1000, 'engine_options': cfg['engine_options']})
    options.update(parallel_indicators=False, fee_bps=0.0, slippage_bps=0.0)
    return strategies, frame, options, 1000.0


def realtest_statistics_case(seed: int, scope: str = 'own'):
    """Daily imported statistic reads, partial closes and source-specific accounting.

    The seeded price changes exercise both winning and losing pieces. Native
    definitions are asserted separately; this family checks every carried value
    and every bar against the other engine, including snapshot rewinds.
    """
    from photontest.normalize import normalize_expression
    rng = np.random.default_rng(73100 + seed)
    dates = pd.bdate_range('2024-08-26', periods=16)
    frame = _frame(rng, dates, 3, gaps=False, nan_fields=False)
    def source(expr):
        if scope == 'group':
            expr = re.sub(r'\bS\.(WinAmt|Exits)\b', r'Extern(@Pair,S.\1)', expr)
        elif scope == 'start_tweq':
            expr = re.sub(r'\bS\.(DDPct|MaxDDPct)\b', '0', expr)
        elif scope == 'previous':
            expr = re.sub(r'\bS\.(WinAmt|WinPct|Exits|Entries|NetPct|TWEQ)\b', r'S.\1[1]', expr)
        if scope == 'extern':
            expr = re.sub(r'\bS\.(\w+)', r'Extern(@s0,S.\1)', expr)
        elif scope == 'combined':
            expr = re.sub(r'\bS\.(\w+)', r'Combined(S.\1)', expr)
        return normalize_expression(expr, source='realtest')
    strategies = []
    for k in range(2):
        strategies.append(AdvancedStrategy(
            name=f's{k}', side='long' if k == 0 else 'short',
            entry_setup='bar_num % 4 == 1', entry_time='this_close',
            exit_rule=source('BarsHeld >= 3 or S.DDBars >= 2 or S.WinAmt > 500'),
            exit_time='this_close', max_positions=3,
            qty_type='shares', quantity_expr=source(
                '1 + S.Number / 100 + S.StartEquity / 100000 + S.Wins + S.Losses + '
                'S.Entries + S.Exits + S.WinPct + S.LossPct + S.WinPctAlloc + S.LossPctAlloc'),
            setup_skip=source('S.Exposure > 0.75 or S.WinAmt > 500 or S.LossAmt > 500 or '
                              'S.TWEQ < 0.01 or S.DDDlr > 1000 or S.MaxDDDlr > 2000 or '
                              'S.DDPct > 0.5 or S.MaxDDPct > 0.5 or S.MaxDDBars > 10'
                              # bare S.NetPct always read 0 and is refused (Wave Q11); [1] reads stay
                              + (' or S.NetPct != 0' if scope == 'previous' else '')),
            exit_qty=source('if(ExitNum == 0, 0.33 + min(0.1,S.Exposure), 1)'),
            allocation=.7 if k == 0 else .3,
            allocation_basis='start' if scope == 'start_tweq' else None,
        ))
    options = {'bar_core': 'off', 'use_prev_bar_for_entries': False,
               'fee_bps': 0., 'slippage_bps': 0., 'shared_cash': True,
               'use_combined_equity': True, 'allow_multi_strategy_same_symbol': True,
               'allow_opposite_same_sym': True, 'liquidate_on_end': True}
    if scope == 'group':
        options['stats_groups'] = [{'name': 'Pair', 'strategies': ['s0', 's1']}]
    return strategies, frame, options, 10000.


def realtest_intraday_winamt_case(seed: int, scope: str = 'own'):
    """Native-settled intraday WinAmt accumulates only already closed daily pieces."""
    from photontest.normalize import normalize_expression
    rng = np.random.default_rng(74100 + seed)
    dates = pd.date_range('2024-09-06 20:00', periods=20, freq='h')
    frame = _frame(rng, dates, 3, gaps=False, nan_fields=False)
    frame.attrs.update(timeframe='1h', bar_label='end')
    expression = 'S.WinAmt'
    if scope == 'extern':
        expression = 'Extern(@Fast,S.WinAmt)'
    elif scope == 'combined':
        expression = 'Combined(S.WinAmt)'
    strategies = [AdvancedStrategy(name='Fast', side='long', entry_setup='bar_num % 3 == 1',
        entry_time='this_close', exit_rule='BarsHeld >= 1', exit_time='this_close',
        quantity_expr=normalize_expression('1 + '+expression+'/100', source='realtest'),
        qty_type='shares', max_positions=3),
        AdvancedStrategy(name='Slow', side='short', entry_setup='true', entry_time='next_open',
        exit_rule='BarsHeld >= 1', exit_time='next_close', quantity=1., qty_type='shares',
        decision_timeframe='1d', allow_missing_bar=True)]
    options = {'bar_core': 'off', 'use_prev_bar_for_entries': False, 'fee_bps': 0.,
        'slippage_bps': 0., 'shared_cash': True, 'use_combined_equity': True,
        'allow_multi_strategy_same_symbol': True, 'allow_opposite_same_sym': True,
        'liquidate_on_end': True, 'time_index_guard': 'off'}
    return strategies, frame, options, 10000.


def source_execution_case(seed: int, family: str = "partial") -> tuple[list[Any], pd.DataFrame, dict[str, Any], float]:
    """Source lowering on the existing partial, entry-limit, and formula paths."""
    from photontest.rts_import import normalize_imported_rts_expression
    from photontest.rts_import import RTSStrategy, _convert_strategy
    if family == "partial":
        strategies, frame, options, capital = partial_exit_case(seed, "mode")
        out = []
        for index, strategy in enumerate(strategies):
            step = (0, .1, 1, 10)[(seed + index) % 4]
            notes = []
            translated = _convert_strategy(RTSStrategy("Partial", {
                "QtyRound": str(step), "ExitQty": "Shares / 3",
                "ExitLimitQty": "Shares / 2", "ExitStopQty": "Shares / 4",
            }), {}, notes)
            assert not [note for note in notes if note.level == "error"]
            out.append(dataclasses.replace(strategy, qty_round=step,
                exit_qty=translated["exit_qty"], exit_limit_qty=translated["exit_limit_qty"],
                exit_stop_qty=translated["exit_stop_qty"]))
        return out, frame, options, capital
    strategies, frame, options, capital = subset_a_case(seed)
    if family == "group":
        existing = options.get("stats_groups") or {}
        groups = ([{"name": name, **row} for name, row in existing.items()]
                  if isinstance(existing, dict) else list(existing))
        for strategy in strategies:
            groups.append({"name": "source_" + strategy.name, "strategies": [strategy.name],
                "max_entries": normalize_imported_rts_expression("Max(0,2-S.Positions)")})
        return strategies, frame, {**options, "stats_groups": groups}, capital
    if family in {"nan", "nan_nested"}:
        formulas = (("IF(NaN,1,0)", "NaN and 1", "not NaN") if family == "nan" else
                    ("IF(NaN and 1,11,22)", "IF((NaN) and 1,11,22)",
                     "not (NaN or 1)", "not ((NaN) or 1)", "5 and 7", "5 or 7"))
        out = []
        for index, strategy in enumerate(strategies):
            formula = formulas[(seed + index) % len(formulas)]
            gate = normalize_imported_rts_expression(formula)
            changes = {"entry_setup": f"({strategy.entry_setup}) and ({gate})"}
            if family == "nan_nested":
                changes.update(qty_type="shares", quantity_expr=normalize_imported_rts_expression("5 or 7"))
            out.append(dataclasses.replace(strategy, **changes))
        return out, frame, options, capital
    raise ValueError(f"unknown source execution family {family!r}")


def _missing_weekly_build(sparse, policy, explicit=False, future=101.):
    dates = pd.bdate_range('2024-08-26', '2024-09-20').difference(
        pd.DatetimeIndex(['2024-09-02']))
    rows = []
    for date in dates:
        for symbol in ['AAA', 'BBB']:
            if sparse and symbol == 'AAA' and date == pd.Timestamp('2024-09-09'):
                continue
            price = 102. if date >= pd.Timestamp('2024-09-16') else 101.
            if date == pd.Timestamp('2024-09-10'):
                price = future
            rows.append((date, symbol, price, 130., 70., 100., 1000.))
    frame = pd.DataFrame(rows, columns=['date','symbol','O','H','L','C','V']).set_index(['date','symbol'])
    strategy = AdvancedStrategy(
        name='Week', side='long', entry_setup='Symbol == AAA and BarDate == 20240906',
        exit_rule='BarsHeld >= 1', qty_type='shares', quantity=10.,
        entry_time='next_open', exit_time='next_open', bar_size='weekly',
        decision_timeframe='1w' if explicit else None,
        allow_missing_bar=policy, qty_round=0., price_round=0.,
    )
    return [strategy], frame, {'timeframe':'1d', 'time_index_guard':'off',
        'rt_source_lifecycle':True, 'liquidate_on_end':False}, 10000.



def _missing_target_build(kind, sparse, future=100.):
    # Projection of native f_target_*_thisclose_* decision dates and quantities.
    _, frame, options, capital = _missing_weekly_build(False, True)
    if sparse:
        frame = frame.drop((pd.Timestamp('2024-09-13'), 'AAA'))
    frame.loc[(pd.Timestamp('2024-09-16'), 'AAA'), ['O','C']] = future
    initial, final = {'add':(10,20),'trim':(20,7),'flatten':(10,0),'reverse':(10,-8)}[kind]
    strategy = AdvancedStrategy(
        name='Target', side='long', entry_setup='', exit_rule='', position_mode='target',
        quantity_expr=f'IF(Symbol == AAA, IF(BarDate < 20240906, 0, IF(BarDate < 20240913, {initial}, IF(BarDate < 20240920, {final}, 0))), 0)',
        qty_type='shares', entry_time='this_close', exit_time='this_close', bar_size='weekly',
        allow_missing_bar=True, qty_round=0., price_round=0.,
    )
    return [strategy], frame, options, capital


def _missing_close_build(kind="rule", timing="next_close", sparse=False,
                         touch=True, future=False, policy=True):
    """Projection of the held fixed_f_close/weekly_nextclose native controls."""
    _, frame, options, capital = _missing_weekly_build(False, policy)
    # Keep the last tested week complete under Photon's existing causal
    # trailing-period policy; the extra Monday never supplies an exit price.
    following = frame.loc[[pd.Timestamp("2024-09-20")]].copy()
    following.index = pd.MultiIndex.from_product(
        [pd.DatetimeIndex(["2024-09-23"]), ["AAA", "BBB"]], names=["date", "symbol"])
    frame = pd.concat([frame, following])
    if sparse:
        frame = frame.drop((pd.Timestamp("2024-09-13"), "AAA"))
    if kind != "rule" and touch:
        for date in ("2024-09-12", "2024-09-13"):
            if (pd.Timestamp(date), "AAA") in frame.index:
                frame.loc[(pd.Timestamp(date), "AAA"), "C"] = 120. if kind == "limit" else 80.
    if future:
        for date in pd.bdate_range("2024-09-16", "2024-09-20"):
            frame.loc[(date, "AAA"), ["O", "H", "C"]] = [901., 910., 900.]
    fields = {} if kind == "rule" else {
        "exit_" + kind: f"IF(BarDate >= 20240906, {110 if kind == 'limit' else 90}, 0)",
        "exit_" + kind + "_time": timing,
    }
    strategy = AdvancedStrategy(
        name="Week", side="long", entry_setup="Symbol == AAA and BarDate < 20240906",
        exit_rule="BarDate == 20240906" if kind == "rule" else "0",
        entry_time="this_close", exit_time=timing, bar_size="weekly",
        quantity=10., qty_type="shares", qty_round=0., price_round=0.,
        allow_missing_bar=policy, max_positions=1, **fields,
    )
    return [strategy], frame, options, capital


def _missing_target_open_build(kind, sparse):
    """Held NextOpen adjustment projected onto causal in-window decisions."""
    _, frame, options, capital = _missing_weekly_build(sparse, True)
    initial, final = {"add": (10,20), "trim": (20,7), "flatten": (10,0), "reverse": (10,-8)}[kind]
    strategy = AdvancedStrategy(
        name="Target", side="long", entry_setup="", exit_rule="", position_mode="target",
        quantity_expr=f"IF(Symbol == AAA, IF(BarDate < 20240906, {initial}, {final}), 0)",
        qty_type="shares", entry_time="next_open", exit_time="next_open", bar_size="weekly",
        allow_missing_bar=True, qty_round=0., price_round=0.,
    )
    return [strategy], frame, options, capital



def missing_clock_case(seed: int, family: str = "weekly_open"):
    """Physical fills with projected native decision dates.

    Imported daily BarDate context is not claimed as original RTS parity.
    """
    if family == "weekly_open":
        return _missing_weekly_build(bool(seed % 2), bool((seed // 2) % 2), bool(seed % 2))
    if family == "weekly_target":
        return _missing_target_build(("add", "trim", "flatten", "reverse")[seed % 4], True)
    if family == "weekly_close":
        return _missing_close_build(policy=bool(seed % 2), sparse=bool((seed // 2) % 2))
    if family == "weekly_levels":
        return _missing_close_build(kind="stop" if seed % 2 else "limit",
                                   timing="this_close" if seed < 2 else "next_close", sparse=True)
    if family == "weekly_target_open":
        return _missing_target_open_build(("add", "trim", "flatten", "reverse")[seed % 4], True)
    raise ValueError(f"unknown missing clock family {family!r}")


def data_input_close_case(seed: int, family: str = "dvf"):
    """Native daily ThisClose round trips, with DVF sizing or warmed indicators.

    The DVF family uses the ordinary reader/aligner before the shared cache sees
    the external column. Exact authored RTS integration is checked separately.
    """
    import tempfile
    from pathlib import Path
    from photontest.data_value_files import read_data_value_file, align_data_value_file

    dates = pd.bdate_range('2025-01-06', periods=10)
    close = 100. + np.arange(len(dates)) + seed
    frame = pd.DataFrame({'O': close, 'H': close + 1., 'L': close - 1.,
                          'C': close, 'V': 1000.},
        index=pd.MultiIndex.from_product([dates, ['ALPHA']], names=['date', 'symbol']))
    if family in {'foreign_ma', 'available_foreign_ma'}:
        frame = pd.DataFrame({'O': 200., 'H': 201., 'L': 199., 'C': 200., 'V': 1000.},
            index=pd.MultiIndex.from_product([dates, ['ALPHA', 'BTCUSDT']], names=['date','symbol']))
        for index, date in enumerate(dates):
            if index in {2, 5}:
                frame = frame.drop((date, 'BTCUSDT'))
            else:
                frame.loc[(date, 'BTCUSDT'), ['O','H','L','C']] = 10. + index
        quantity = '1'
        library = {'ForeignMA': f'Extern(BTCUSDT, C > rt_ma(C,{3+seed}))'}
    elif family in {'dvf', 'idle_benchmark'}:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'values.csv'
            path.write_text('Date,Symbol,DvfFill\n' + ''.join(
                f'{dates[index].date()},ALPHA,{value}\n'
                for index, value in [(0, 2 + seed), (2, 4 + seed), (6, 6 + seed)]))
            frame['DvfFill'] = align_data_value_file(read_data_value_file(path), 'DvfFill',
                dates, ['ALPHA'], np.ones((len(dates), 1), dtype=np.bool_), fill=True)[:, 0]
        quantity = 'DvfFill'
        library = {}
    elif family in {'warmup', 'available_ma'}:
        quantity = 'ProbeMA3'
        library = {'ProbeMA3': 'rt_ma(C,3)'}
    else:
        raise ValueError(f'unknown data input family {family!r}')
    strategy = AdvancedStrategy(name='Probe', side='long',
        entry_setup='C>100 and ForeignMA>0' if family in {'foreign_ma', 'available_foreign_ma'} else '1',
        entry_time='this_close', exit_rule='1', exit_time='this_close',
        qty_type='shares', quantity_expr=quantity, qty_round=0., max_positions=1)
    options = {'timeframe': '1d', 'selector_mode': 'realtest', 'allocator_mode': 'realtest',
               'rt_selection_mode': 'turns', 'use_prev_bar_for_entries': False,
               'liquidate_on_end': True, 'fee_bps': 0., 'slippage_bps': 0., 'library': library}
    if family == 'warmup':
        options['analysis_start'] = dates[4].date().isoformat()
    if family in {'available_ma', 'available_foreign_ma'}:
        options['use_available_bars'] = bool(seed % 2)
    else:
        options['rt_library_use_available_bars'] = False
    strategies = [strategy]
    if family == 'idle_benchmark':
        strategies.append(AdvancedStrategy(name='Idle', side='long', entry_setup='0',
            entry_time='next_open', exit_rule='0', qty_type='shares', quantity=1., is_tracker=True))
    return strategies, frame, options, 1000000.
def realtest_exposure_missing_close_case(seed: int, scope: str = 'own'):
    """A held member misses the formula close used for another entry."""
    from photontest.normalize import normalize_expression
    dates = pd.bdate_range('2024-09-02', periods=4)
    price = float(10 + seed)
    frame = pd.DataFrame({field: price for field in ('O', 'H', 'L', 'C')},
        index=pd.MultiIndex.from_product([dates, ['AAA', 'BBB']], names=['date', 'symbol']))
    frame['V'] = 1000.
    frame['first'] = False
    frame['second'] = False
    frame.loc[(dates[0], 'AAA'), 'first'] = True
    frame.loc[(dates[2], 'BBB'), 'second'] = True
    frame = frame.drop((dates[2], 'AAA'))
    expression = {'own': 'S.Exposure', 'extern': 'Extern(@Main,S.Exposure)',
                  'combined': 'Combined(S.Exposure)'}[scope]
    quantity = normalize_expression('1+' + expression, source='realtest')
    fields = dict(side='long', exit_rule='false', entry_time='this_close',
                  qty_type='shares', qty_round=0., max_positions=2)
    if scope == 'own':
        strategies = [AdvancedStrategy(name='Main', entry_setup='first or second',
                                       quantity_expr=quantity, **fields)]
    else:
        strategies = [AdvancedStrategy(name='Main', entry_setup='first', quantity=1., **fields),
                      AdvancedStrategy(name='Observer', entry_setup='second',
                                       quantity_expr=quantity, **fields)]
    return strategies, frame, {'timeframe': '1d', 'time_index_guard': 'off',
        'use_prev_bar_for_entries': False, 'liquidate_on_end': True,
        'parallel_indicators': False, 'rt_source_lifecycle': True}, 10000.


def symbol_end_case(seed: int, family: str = "daily"):
    """Terminal symbol bars, interior gaps, costs and opposing logical holdings."""
    from tests.engine_corpus import _random_walk_frame
    dates = (pd.bdate_range("2024-01-02", periods=64) if family == "daily"
             else pd.date_range("2024-01-02 10:00", periods=64, freq="h"))
    frame = _random_walk_frame(dates, ["END", "CTRL", "GAP"], seed=22000 + seed)
    end_row = 20 + seed % 20
    drop_end = (frame.index.get_level_values(1) == "END") & (frame.index.get_level_values(0) > dates[end_row])
    drop_gap = (frame.index.get_level_values(1) == "GAP") & frame.index.get_level_values(0).isin(dates[10:13])
    frame = frame[~(drop_end | drop_gap)].copy()
    strategies = [AdvancedStrategy(name=name, side=side, symbols=[symbol],
        entry_setup="C > 0", entry_time="this_close" if seed % 2 else "next_open",
        exit_rule="False", qty_type="shares", quantity=1, max_positions=1)
        for name, side, symbol in [("LongEnd", "long", "END"), ("ShortEnd", "short", "END"), ("Gap", "long", "GAP")]]
    options = {"allocator_mode": "realtest", "selector_mode": "realtest", "rt_selection_mode": "turns",
        "allow_opposite_same_sym": True, "rt_source_lifecycle": True, "liquidate_on_end": True,
        "qty_round_step": 0, "fee_model": "commission", "commission_fixed": float(seed % 3),
        "slippage_bps": float(seed % 4), "accounting_audit": True}
    if family == "hourly":
        options.update(timeframe="1h", market="crypto", bar_label="end", time_index_guard="off")
        frame.attrs.update(timeframe="1h", bar_label="end")
    return strategies, frame, options, 100_000.0
