"""Run the bar loop in the compiled core when the program allows it (plan 4.1, 10.2).

``run_simulation`` calls ``run_core`` right before its bar loop with its setup
locals. The core builds its program from them; a program outside the core's
features returns the reason and the loop runs exactly as before. Otherwise the
core runs every bar and ``write_back`` puts the outcome into the loop's
``SimulationState``, so everything after the loop is unchanged. A kernel stop
with any status other than OK also returns a reason: the loop then runs the
whole run itself, and raises the same errors the core stopped on.

A resumed run (a ``LoopSnapshot``) restores the loop's locals first; the core then
starts from them: ``init_state`` loads the closed trades so far, ``run_core`` seeds the
cross-bar scratch from the loop-bound values, and ``write_back`` adds only the new
trades. Target continuation stays on the loop: core init does not restore its FIFO
lot pool, planner maps or audit records/context, as its census reason states.

Eligibility never changes results, only speed; ``tests/test_core_results.py``
compares whole results between the two paths.
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np

from photontest.engine.core import layout as L
from photontest.engine.core import program as prog
from photontest.engine.core.kernel import run_bars
from photontest.engine.core.structs import pack_program, pack_scratch, pack_state

# SimulationState array -> kernel getter; the loop's final values after the last bar.
_STATE_ARRAYS = {
    "active": lambda k: k.I[L.I_ACTIVE],
    "shares": lambda k: k.F[L.F_SHARES],
    "fill_price": lambda k: k.F[L.F_FILL],
    "fill_price_exec": lambda k: k.F[L.F_FILL_EXEC],
    "bars_held": lambda k: k.I[L.I_BARS_HELD],
    "entry_bar_idx": lambda k: k.I[L.I_ENTRY_BAR],
    "entry_fill_qty": lambda k: k.F[L.F_ENTRY_QTY],
    "exit_num": lambda k: k.I[L.I_EXIT_NUM],
    "high_since_entry": lambda k: k.F[L.F_HI],
    "low_since_entry": lambda k: k.F[L.F_LO],
    "close_high_since_entry": lambda k: k.F[L.F_CHI],
    "close_low_since_entry": lambda k: k.F[L.F_CLO],
    "prev_exit_stop": lambda k: k.PXS,
    "prev_exit_limit": lambda k: k.PXL,
    "prev_exit_stop_row": lambda k: k.PXS_ROW,
    "prev_exit_limit_row": lambda k: k.PXL_ROW,
    "pend_entry": lambda k: k.I[L.I_PEND],
    "pend_entry_age": lambda k: k.I[L.I_PEND_AGE],
    "pend_entry_stop_px": lambda k: k.F[L.F_P_STOP],
    "pend_entry_limit_px": lambda k: k.F[L.F_P_LIMIT],
    "pend_entry_limit_extra": lambda k: k.F[L.F_P_EXTRA],
    "pend_entry_shares": lambda k: k.F[L.F_P_SHARES],
    "pend_next_open_exits": lambda k: k.I[L.I_P_EXIT],
    "pend_next_open_exit_qty_pct": lambda k: k.F[L.F_PX_QPCT],
    "exited_this_bar": lambda k: k.I[L.I_EXITED],
    "exited_any_this_bar": lambda k: k.X_ANY,
    "was_active_prev_close": lambda k: k.I[L.I_WAS_ACTIVE],
    "entry_category": lambda k: k.I[L.I_ECAT],  # None without a category matrix
    "latent_entry": lambda k: k.I[L.I_LAT],
    "latent_entry_age": lambda k: k.I[L.I_LAT_AGE],
    "latent_entry_shares": lambda k: k.F[L.F_LAT_SH],
    "latent_signal_bar": lambda k: k.I[L.I_LAT_SIG],
    "latent_entry_qref": lambda k: k.F[L.F_LAT_QREF],
    "pyramid_level": lambda k: k.I[L.I_PYR_LVL],
    "pend_exit_drain": lambda k: k.F[L.F_XDRAIN],
    "pend_entry_unfilled_qty": lambda k: k.F[L.F_P_UNFILLED],
    "pyramid_best_px": lambda k: k.F[L.F_PYR_BEST],
    "trade_mae": lambda k: k.F[L.F_MAE],  # None without track_excursions
    "trade_mfe": lambda k: k.F[L.F_MFE],
    "maintenance_exit_pending": lambda k: k.I[L.I_MX_PEND],  # None outside the schedule mode
    "maintenance_exit_attempts": lambda k: k.I[L.I_MX_ATT],
}


class Runner:
    """The kernel with its packed program and scratch; ``St`` may be replaced."""

    def __init__(self, P: prog.Program) -> None:
        self.P = P
        self.W = prog.make_scratch(P)
        self._p = pack_program(P)
        self._w = pack_scratch(self.W)

    def run(self, St: L.State, t0: int, t1: int) -> tuple[L.State, int]:
        status = run_bars(self._p, pack_state(St), self._w, t0, t1)
        while status == L.ST_GROW:
            start = int(St.AI[L.AI_STATUS_BAR])
            St = prog.grow(St)
            status = run_bars(self._p, pack_state(St), self._w, start, t1)
        return St, int(status)


def write_back(P: prog.Program, St: L.State, loc: dict[str, Any], begin: int, stop: int
               ) -> list[dict[str, Any]]:
    """Put the core's outcome of bars ``begin <= t < stop`` into the loop's state; return the
    bar-loop warnings."""
    state = loc["state"]
    for name, get in _STATE_ARRAYS.items():
        target = getattr(state, name)
        if target is not None:
            target[...] = np.asarray(get(St)).astype(target.dtype, copy=False)
    loc["futures_margin_units"][...] = St.FCM
    loc["futures_margin_history"][...] = St.FCH
    loc["free_cash_history"][...] = St.FCF
    loc["interest_history"][...] = St.IH
    state.cash[0] = St.A[L.A_CASH]
    if state.cash_strat is not None:
        state.cash_strat[...] = St.SF[L.SF_CASH]
    if state.ledger_component_totals is not None:  # rebuilt in place, in first-appearance order
        ranks = [(int(St.AI[L.AI_LCT_RANK + k]), k) for k in range(len(L.LCT_NAMES))]
        state.ledger_component_totals.clear()
        for rank, k in sorted(r for r in ranks if r[0] >= 0):
            state.ledger_component_totals[L.LCT_NAMES[k]] = float(St.A[L.A_LCT + k])
    state.equity_curves[...] = St.EQ
    state.strategy_net_equity_curves[...] = St.NET
    state.exposure_notional[...] = St.EXP
    if St.DIV_REPORT.size:
        loc["rts_output_capture"]["dividends"][...] = St.DIV_REPORT
    loaded = sum(len(records) for records in state.trades)  # a resumed run's trades so far
    for si, records in enumerate(prog.trades(P, St, loc, loaded)):
        state.trades[si].extend(records)
    if P.LEDGER:
        loc["_account_events"].extend(prog.ledger_events(P, St, loc))
    state.maintenance_terminal_status = L.MX_TERM_NAMES[int(St.AI[L.AI_MX_TERM])]
    if state.maintenance_decisions is not None:
        state.maintenance_decisions.extend(prog.maintenance_decisions(P, St))
    if P.BETA:  # one beta_exposure_series row per bar, as the loop appends them
        calc = loc["beta_calculation"]
        bench = int(loc["beta_benchmark_index"])
        state.beta_constraint_counts["constrained_order_count"] = int(St.AI[L.AI_BETA_CON])
        state.beta_constraint_counts["missing_beta_block_count"] = int(St.AI[L.AI_BETA_MISS])
        for t in range(begin, stop):
            state.beta_exposure_series.append({
                "date": calc.dates[t],
                "net_beta_exposure": float(St.BX[t, L.BX_NET]),
                "gross_beta_exposure": float(St.BX[t, L.BX_GROSS]),
                "unknown_beta_notional": float(St.BX[t, L.BX_UNKNOWN]),
                "benchmark": calc.policy.benchmark,
                "benchmark_observation_date": calc.dates[t] if np.isfinite(calc.values[t, bench]) else None,
            })
    recording = loc["rts_output_capture"].get("result_recording", {})
    if P.PNL:
        for key, values in (("position_income", St.PI), ("position_profit", St.PP),
                            ("external_flows", St.FLOW), ("symbol_baseline", St.SYM_BASE), ("symbol_income", St.SYM_INCOME),
                            ("symbol_profit", St.SYM_PROFIT)):
            recording[key][...] = values
    for t, si, j, code, cap, owner in St.RF:  # A3c: kept without include_refused_entries too
        if cap == "qty_nonfinite":
            state.nonfinite_quantity_events.append((int(t), int(si), int(j)))
    if P.REFUSED:
        names = loc["runtime_strategy_names"]
        symbols = loc["runtime_symbols"]
        for t, si, j, code, cap, owner in St.RF:
            owner_type = "account" if owner == -1 else "strategy" if owner == -2 else "stats_group"
            owner_name = "account" if owner == -1 else names[si] if owner == -2 else str(loc["stats_group_names"][owner])
            if owner_type == "stats_group" and owner_name.startswith("__strategy_caps_"):
                members = np.flatnonzero(loc["stats_group_members"][owner])
                if len(members) == 1:
                    owner_type, owner_name = "strategy", names[int(members[0])]
            recording["refused_entries"].append(dict(
                date=str(loc["portfolio"].bar_dates[t]) if loc["portfolio"].bar_dates is not None else str(t),
                strategy=names[si], symbol=symbols[j] if j < len(symbols) else f"SYM{j}",
                reason_code=int(code), cap_name=cap, cap_owner_type=owner_type, cap_owner=owner_name))
    if P.TGT_ON:
        prog.target_records(P, St, loc)
    return prog.warnings(P, St, loc)


class Handoff:
    """The loop's carried values before bar ``row``, built from the kernel. It is
    restored through the same code as a ``LoopSnapshot`` (``materialize`` returns the
    payload itself: its arrays are the loop's own, already written)."""

    def __init__(self, row: int, payload: dict[str, Any]) -> None:
        self.row = row
        self.payload = payload

    def materialize(self) -> dict[str, Any]:
        return self.payload


# Loop-carried array -> kernel getter (the inverse of program.init_state).
_CARRY_ARRAYS = {
    'rt_statistics': lambda k: k.SF[L.SF_RT_STATS:L.SF_RT_STATS+11],
    'rt_account_statistics': lambda k: k.A[L.A_RT_STATS:L.A_RT_STATS+11],
    "rt_group_statistics": lambda k: k.GRS,
    "rt_stat_history": lambda k: k.RTH,
    "rt_account_history": lambda k: k.RTHA,
    "rt_group_history": lambda k: k.RTHG,
    "rt_stat_history_rows": lambda k: k.RTHR,
    "pending_qty_price_reference": lambda k: k.F[L.F_P_QREF],
    "entry_commission_open": lambda k: k.F[L.F_E_COMM],
    "entry_allocation_open": lambda k: k.F[L.F_E_ALLOC],
    "entry_fraction_allocation_open": lambda k: k.F[L.F_E_FRAC_ALLOC],
    "entry_qty_price_open": lambda k: k.F[L.F_E_QPX],
    "raw_entry_open": lambda k: k.F[L.F_E_RAW],
    "last_trade_profit": lambda k: k.F[L.F_LAST_PROFIT],
    "last_trade_bars_held": lambda k: k.F[L.F_LAST_BARS],
    "scheduled_exit_stop_px": lambda k: k.F[L.F_SX_STOP_PX],
    "scheduled_exit_limit_px": lambda k: k.F[L.F_SX_LIMIT_PX],
    "scheduled_exit_stop_qty_pct": lambda k: k.F[L.F_SX_STOP_Q],
    "scheduled_exit_limit_qty_pct": lambda k: k.F[L.F_SX_LIMIT_Q],
    "entry_target_shares": lambda k: k.F[L.F_TARGET_SH],
    "pend_entry_priority": lambda k: k.I[L.I_P_PRIO],
    "next_close_equity_base_history": lambda k: k.NCH[0],
    "next_close_cash_base_history": lambda k: k.NCH[1],
    "pending_owner_expiry_row": lambda k: k.I[L.I_P_OWNER_EXP],
    "scheduled_exit_stop_owner_key": lambda k: k.I[L.I_SX_STOP_KEY],
    "scheduled_exit_limit_owner_key": lambda k: k.I[L.I_SX_LIMIT_KEY],
    "entry_was_reduced": lambda k: k.I[L.I_REDUCED],
    "realized_pnl": lambda k: k.SF[L.SF_REALIZED],
    "cum_commission_paid": lambda k: k.SF[L.SF_CUM_COMM],
    "strat_equity_live": lambda k: k.SF[L.SF_EQ_LIVE],
    "strat_equity_peak": lambda k: k.SF[L.SF_EQ_PEAK],
    "prev_close_equity_strat": lambda k: k.SF[L.SF_PREV_CLOSE_EQ],
    "prev_period_win_pct": lambda k: k.SF[L.SF_PREV_WIN_PCT],
    "prev_period_loss_pct": lambda k: k.SF[L.SF_PREV_LOSS_PCT],
    "prev_period_win_pct_alloc": lambda k: k.SF[L.SF_PREV_WIN_PCT_ALLOC],
    "prev_period_loss_pct_alloc": lambda k: k.SF[L.SF_PREV_LOSS_PCT_ALLOC],
    "strat_drawdown_bars": lambda k: k.SI[L.SI_DD_BARS],
    "new_entries_bar_strat": lambda k: k.SI[L.SI_NEW_ENTRIES],
    "last_strategy_budget_owner": lambda k: k.SI[L.SI_LAST_BUDGET_OWNER],
    "prev_period_entries": lambda k: k.SI[L.SI_PREV_ENTRIES],
    "prev_period_exits": lambda k: k.SI[L.SI_PREV_EXITS],
    "prev_period_wins": lambda k: k.SI[L.SI_PREV_WINS],
    "prev_period_losses": lambda k: k.SI[L.SI_PREV_LOSSES],
    "group_entry_counts": lambda k: k.GE[L.GE_COUNT],
    "group_entry_allowances": lambda k: k.GE[L.GE_ALLOW],
    "last_observed_close_marks": lambda k: k.MK,
    "stats_group_cap_position_counts": lambda k: k.CB[L.CB_POS],
    "stats_group_cap_new_counts": lambda k: k.CB[L.CB_NEW],
    "stats_group_cap_long_values": lambda k: k.CB[L.CB_LV],
    "stats_group_cap_short_values": lambda k: k.CB[L.CB_SV],
    "cat_counts": lambda k: k.CC,
    "roll_accrued_open": lambda k: k.F[L.F_ROLL_ACC],
    "funding_accrued_open": lambda k: k.F[L.F_FUND_ACC],
    "dividend_accrued_open": lambda k: k.DVA,
    "futures_margin_units": lambda k: k.FCM,
    "futures_margin_history": lambda k: k.FCH,
    "free_cash_history": lambda k: k.FCF,
    "interest_history": lambda k: k.IH,
    "rt_investment": lambda k: k.RINV,
    "entry_trade_value_open": lambda k: k.TV_IN,
    "last_trade_reason": lambda k: k.TV_REASON,
    "stats_group_cap_new_values": lambda k: k.BN,
    "stats_group_cap_symbol_values": lambda k: k.BY,
    "stats_group_cap_category_values": lambda k: k.BC,
    "stats_group_cap_free_cash": lambda k: k.BF,
    "tracker_analytic_carry": lambda k: k.SF[L.SF_TRK_CARRY],
    "owner_fee_carry": lambda k: k.OF,
    "_strat_scores": lambda k: k.SF[L.SF_SCORE],
    "exp_group_long_val": lambda k: k.EG[L.EG_L],
    "exp_group_short_val": lambda k: k.EG[L.EG_S],
}


def handoff(P: prog.Program, St: L.State, W: Any, loc: dict[str, Any], row: int) -> Handoff:
    """The loop's carried values before bar ``row``, after the kernel ran the bars before
    it and ``write_back`` filled the loop's state.

    Carried values the kernel does not model belong to features it refuses and keep
    their loop values; so does ``_snapshot_memo``, a cache of strategy runtime values
    that no expression in the core's scope reads. Loop-bound names rebound in every
    bar before any read get neutral values: ``_deferred_close_batches`` (``[]``) and
    the four ``setupskip_*_for_eval`` exposures (the loop's live values).
    ``tests/test_core_handoff.py`` compares the rest with the loop's own snapshot.
    """
    state = loc["state"]
    # Restoring a dict, set or dataclass empties the live object before refilling it,
    # so those are passed as copies; arrays and lists are written in place.
    carry = {name: (copy.deepcopy(value) if isinstance(value, (dict, set))
                    or (dataclasses.is_dataclass(value) and not isinstance(value, type)) else value)
             for name, value in loc["_loop_carry"]().items()}
    for name, get in _CARRY_ARRAYS.items():
        target = carry.get(name)
        if isinstance(target, np.ndarray):
            source = np.asarray(get(St))[..., : target.shape[-1]] if target.ndim == 1 else get(St)
            target[...] = np.asarray(source).astype(target.dtype, copy=False)
    carry["stats_group_cap_session"] = int(St.BS[0]) if P.BND_NEW else -1
    kinds = carry["entry_kind_open"]
    kinds[...] = np.asarray([L.KIND_NAMES[int(v)] for v in St.I[L.I_E_KIND].ravel()],
                            dtype=object).reshape(kinds.shape).astype(kinds.dtype)
    if carry["previous_valuation_close_prices"] is not None:  # kept for the symbols that can carry
        np.copyto(carry["previous_valuation_close_prices"], W.vclose, where=P.CARRY_FROM < P.D)
    for si, records in enumerate(state.trades):
        for record in records:
            carry["last_trade_records"][si][int(record["symbol_idx"])] = record
    carry["stats_group_cap_handled"] = {
        (name, int(si), int(j))
        for phase, name in enumerate(("main", "reentry", "release"))
        for si, j in zip(*np.nonzero(St.HANDLED[phase]))
    }
    carry["stats_group_cap_zero_materialization"] = {
        (name, int(si), int(j))
        for phase, name in enumerate(("main", "reentry", "release"))
        for si, j in zip(*np.nonzero(St.ZM[phase]))
    } if St.ZM.size else set()
    carry.update(
        _accounting_side2_degraded_warned=bool(St.AI[L.AI_SIDE2_WARNED]),
        prev_close_equity_portfolio=float(St.A[L.A_PREV_CLOSE_EQ]),
        new_entries_bar=int(St.AI[L.AI_NEW_ENTRIES]),
        last_test_budget_owner=int(St.AI[L.AI_LAST_TEST_OWNER]),
        order_priority_counter=int(St.AI[L.AI_ORDER_COUNTER]),
        new_exposure_blocked=bool(St.AI[L.AI_BLOCKED]),
        _cap_ruin_warned=[bool(St.AI[L.AI_CAP_WARNED])],
        _lev_bp_warned=[bool(St.AI[L.AI_LEV_WARNED])],
        _liq_warned=[bool(St.AI[L.AI_LIQ_WARNED])],
        cum_exogenous_carry=float(St.A[L.A_EXO]),
    )
    if P.LEDGER:  # write_back has already appended the core's events to the live list
        carry.update(
            _account_events=list(loc["_account_events"]),
            _account_event_sequence=int(loc["_account_event_sequence"]) + int(St.AI[L.AI_NLEDGER]),
            _account_position_mark_value=float(St.A[L.A_LEDGER_MARK]),
        )
    prev = row - 1
    o, h, l, c = (loc[name][prev] for name in ("o", "h", "l", "c"))
    pho, phc, ok_open = o, c, loc["valid_close_mask"][prev]
    if P.COARSE:  # the program's rows and the published marks as they stand after bar prev
        o, h, l, c = P.PXO[prev], P.PXH[prev], P.PXL[prev], P.PXC1[prev]
        pho, phc, ok_open = P.PHO[prev], P.PHC[prev], P.OK_OPEN[prev]
        carry["coarse_published_marks"][...] = c[P.COARSE_J]
        closes = np.asarray(loc["c"][:row], dtype=np.float64)
        published = np.isfinite(closes) & (closes > 0.0)
        published[:, P.COARSE_J] = False
        last = prev - np.argmax(published[::-1], axis=0)
        carry["fine_published_marks"][...] = np.where(
            published.any(axis=0), closes[last, np.arange(closes.shape[1])], np.nan)
    # the loop's valuation rows: float64 copies on a run that carries marks, the carried
    # symbols' (CARRY_FROM <= prev) from the core, else the raw rows
    carry_run = bool((P.CARRY_FROM < P.D).any())
    carrying = P.CARRY_FROM <= prev
    valuation_open = np.where(carrying, W.vopen, o) if carry_run else o
    valuation_close = np.where(carrying, W.vclose, c) if carry_run else c
    eq_base_strat = St.SF[L.SF_EQ_BASE].copy()
    loop = {
        "_deferred_close_batches": [],
        "_deferred_close_union": W.dc_union.copy() if P.DEFER else None,
        "_bp_long_offset": float(W.a3[0]),  # A3: the held longs' open less decision-close value
        "_exp_px": W.vexp.copy(),  # A3: the decision-close marks of the last core bar
        "_rt_exit_release": W.rel.copy() if W.rel.any() else None,
        "_tmask": loc["tracker_mask"] if loc["has_trackers"] else None,
        "core_pnl": float(St.A[L.A_CORE_PNL]),
        "entry_budget_base_combined": (float(St.A[L.A_BUDGET]) if P.CAP
                                       else loc.get("entry_budget_base_combined")),
        "entry_budget_base_strat": St.SF[L.SF_BUDGET].copy() if P.CAP else loc.get("entry_budget_base_strat"),
        "eq_base_combined": float(St.A[L.A_EQ_BASE]),
        "eq_base_strat": eq_base_strat,
        "eq_mtm": float(St.A[L.A_EQ_MTM]),
        "eq_open": float(St.A[L.A_EQ_OPEN]),
        "gross_exp_open": float(St.A[L.A_GE_OPEN]),
        "long_exp_open": float(St.A[L.A_LE_OPEN]),
        "long_val_open": float(St.A[L.A_LONG_OPEN]),
        "net_exp_open": float(St.A[L.A_NE_OPEN]),
        "open_eligible_bar": ok_open,
        "pend_was": St.I[L.I_PEND_WAS].astype(np.bool_),
        "phase_close_prices": phc,
        "phase_open_prices": pho,
        "px_close": c,
        "px_high": h,
        "px_low": l,
        "px_open": o,
        "setupskip_eq_base_combined": float(St.A[L.A_SS_EQ_BASE]),
        "setupskip_eq_base_strat": (St.SF[L.SF_SS_EQ_BASE].copy() if P.SS_PREV else eq_base_strat),
        "setupskip_eq_mtm": float(St.A[L.A_SS_EQ_MTM]),
        "short_exp_open": float(St.A[L.A_SE_OPEN]),
        "short_val_open": float(St.A[L.A_SHORT_OPEN]),
        "valuation_close_prices": valuation_close,
        "valuation_open_prices": valuation_open,
    }
    if not P.CAP:
        for name in ("entry_budget_base_combined", "entry_budget_base_strat"):
            if name not in loc:
                loop.pop(name)
    for name in ("setupskip_account_exp_for_eval", "setupskip_gross_exp_for_eval",
                 "setupskip_long_exp_for_eval", "setupskip_net_exp_for_eval",
                 "setupskip_short_exp_for_eval"):
        if name in loc:
            loop[name] = loc[name]
    # a dict field (ledger_component_totals, the target state's dicts) is restored by emptying
    # the live one: pass copies
    fields = {f.name: (dict(value) if isinstance(value := getattr(state, f.name), dict) else value)
              for f in dataclasses.fields(state)}
    if state.target_state is not None:
        target = copy.copy(state.target_state)
        for f in dataclasses.fields(target):
            if isinstance(getattr(target, f.name), dict):
                setattr(target, f.name, dict(getattr(target, f.name)))
        fields["target_state"] = target
    return Handoff(row, {"state": fields, "carry": carry, "loop": loop})


def run_core(loc: dict[str, Any], begin: int, stop: int
             ) -> tuple[list[dict[str, Any]] | None, str, Handoff | None]:
    """Run bars ``begin <= t < stop`` in the core. Returns (bar-loop warnings, "core",
    handoff) when it did, where the handoff is None when ``stop`` is the last bar and
    otherwise holds the loop's state before bar ``stop``; or (None, reason, None) when
    the loop must run instead."""
    try:
        P = prog.build_program(loc)
    except prog.Unsupported as exc:
        return None, f"unsupported: {exc}", None
    except prog.BUILD_ERRORS as exc:  # an input the program builder did not expect
        return None, f"program build error: {type(exc).__name__}: {exc}", None
    runner = Runner(P)
    # a resumed run: the cross-bar scratch the loop carries as loop-bound values
    W = runner.W
    if loc.get("_rt_exit_release") is not None:
        W.rel[...] = loc["_rt_exit_release"]
    if P.DEFER and loc.get("_deferred_close_union") is not None:
        W.dc_union[...] = loc["_deferred_close_union"]
    if (P.CARRY_FROM < P.D).any() and loc.get("valuation_open_prices") is not None:
        W.vopen[...] = loc["valuation_open_prices"]
        W.vclose[...] = loc["valuation_close_prices"]
    St, status = runner.run(prog.init_state(P, loc), begin, stop)
    if status != L.ST_OK:
        return None, (f"kernel status {status} detail {int(St.AI[L.AI_STATUS_DETAIL])} "
                      f"at bar {int(St.AI[L.AI_STATUS_BAR])}"), None
    warnings = write_back(P, St, loc, begin, stop)
    return warnings, "core", (handoff(P, St, runner.W, loc, stop) if stop < P.D else None)
