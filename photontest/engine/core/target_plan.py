"""``target_planning.plan_targets`` without beta, on arrays, bit for bit.

The kernel's target boundary lays one decision batch out as arrays and calls
``plan``; strings stay outside (symbols and strategy names enter as ranks of the
loop's sort order, errors leave as codes the bridge turns into the loop's
messages). Every step keeps the planner's operation order: CPython 3.12
``sum()`` of floats (Neumaier-compensated, ``_pysum``), Python ``min``/``max``
argument semantics, ``math.isclose`` tolerances and the dict orders of the
account-position book (an ordered map: value, presence and insertion order per
symbol).
"""
from __future__ import annotations

import numpy as np
from numba import njit
from photontest.engine.target_execution import symbol_point_value
from photontest.step_rounding import round_approved_delta, round_to_step

from photontest.engine.core.layout import (
    CF_APP, CF_CLOSE, CF_FAPP, CF_OPEN, CF_PROJ, CF_REQ, CF_RND, CF_TGT, CI_ELIG, CI_J, CI_REASON, CI_S,
    R_BELOW, R_CONSTRAINED, R_INELIGIBLE, R_PLANNED, TGE_ALLOC, TGE_CAP, TGE_NET_BOUNDS, TGE_NONE, TGE_PRICE,
    TGE_REDUCTION, TGE_SYMCAP, TGE_TARGET, TGE_UNSUP, TU_SHARES, TU_VALUE,
)
from photontest.engine.core.numerics import pymax, pymin

# caps[k]: max_symbol_exposure, max_long, max_short, max_gross, min_net, max_net (NaN: None)
CAP_SYM, CAP_LONG, CAP_SHORT, CAP_GROSS, CAP_MIN_NET, CAP_MAX_NET = range(6)
# metric codes (the planner's metrics dict keys)
M_LONG, M_SHORT, M_GROSS, M_NET = range(4)


@njit(cache=True)
def pysum_map(vals, n, mode):
    """CPython 3.12 sum() over (max(v, 0.0) | max(-v, 0.0) | abs(v) | v) for v in vals[:n]."""
    if n == 0:
        return 0.0
    s = 0.0
    c = 0.0
    for k in range(n):
        v = vals[k]
        if mode == M_LONG:
            x = pymax(v, 0.0)
        elif mode == M_SHORT:
            x = pymax(-v, 0.0)
        elif mode == M_GROSS:
            x = abs(v)
        else:
            x = v
        if k == 0:
            s = 0.0 + x
            continue
        t = s + x
        if abs(s) >= abs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    if c != 0.0 and np.isfinite(c):
        s = s + c
    return s


@njit(cache=True)
def isclose0(x):
    """math.isclose(x, 0.0, abs_tol=1e-12)."""
    return abs(x) <= 1e-12


@njit(cache=True)
def toward_zero(q, lot):
    return round_to_step(q, lot)


@njit(cache=True)
def round_delta(projected, target, lot):
    if target == 0:
        return -projected
    if projected != 0 and projected * target < 0:
        return round_to_step(toward_zero(target, lot), 0.0, 0, projected)
    return round_to_step(target, lot, 0, projected)


@njit(cache=True)
def leg_quantities(projected, delta):
    if projected != 0 and projected * delta < 0:
        close = pymin(abs(projected), abs(delta))
        return close, pymax(0.0, abs(delta) - close)
    return 0.0, abs(delta)


@njit(cache=True)
def risk_increasing(projected, delta):
    desired = projected + delta
    if delta == 0.0:
        return 0.0
    if projected == 0.0:
        return abs(delta)
    if projected * desired < 0.0:
        return pymax(0.0, abs(delta) - abs(projected))
    if projected * desired > 0.0 and abs(desired) > abs(projected):
        return abs(delta)
    return 0.0


@njit(cache=True)
def _eligibility(projected, delta):
    desired = projected + delta
    if projected == 0:
        return 0.0
    if desired == 0:
        return delta
    if projected * desired > 0 and abs(desired) <= abs(projected):
        return delta
    if projected * desired < 0:
        return -projected
    return 0.0


@njit(cache=True)
def _symbol_cap(projected, delta, cap):
    desired = projected + delta
    if desired == 0 or (projected != 0 and projected * desired > 0 and abs(desired) <= abs(projected)):
        return delta
    if projected != 0 and projected * desired < 0:
        return np.copysign(pymin(abs(desired), cap), desired) - projected
    if abs(projected) >= cap:
        return 0.0
    return np.copysign(pymin(abs(desired), cap), desired) - projected


@njit(cache=True)
def map_get(mq, mon, m, j):
    return mq[m, j] if mon[m, j] else 0.0


@njit(cache=True)
def map_set(mq, mon, mord, mn, m, j, v):
    """dict[key] = v: a new key goes to the end."""
    if not mon[m, j]:
        mon[m, j] = True
        mord[m, mn[m]] = j
        mn[m] += 1
    mq[m, j] = v


@njit(cache=True)
def map_copy(mq, mon, mord, mn, src, dst):
    for k in range(mq.shape[1]):
        mq[dst, k] = mq[src, k]
        mon[dst, k] = mon[src, k]
        mord[dst, k] = mord[src, k]
    mn[dst] = mn[src]


@njit(cache=True)
def metrics(mq, mon, mord, mn, m, prices, pv, capital, oj, ov, buf, out):
    """_account_metrics(positions) into out[M_*]; with ``oj >= 0`` the positions with
    positions[oj] = ov (appended when absent). Unpriced symbols are skipped. Returns -1 (a
    symbol whose price failed the snapshot before TGT-2)."""
    k = 0
    for r in range(mn[m]):
        j = mord[m, r]
        q = ov if j == oj else mq[m, j]
        if q == 0:
            continue
        px = prices[j]
        if not (np.isfinite(px) and px > 0):
            continue  # an unpriced symbol is held: no notional
        buf[k] = (q * px) * symbol_point_value(pv, j)
        k += 1
    if oj >= 0 and not mon[m, oj] and ov != 0:
        px = prices[oj]
        if np.isfinite(px) and px > 0:
            buf[k] = (ov * px) * symbol_point_value(pv, oj)
            k += 1
    for mode in range(4):
        out[mode] = pysum_map(buf, k, mode) / capital
    return -1


@njit(cache=True)
def _delta_allowed(mq, mon, mord, mn, prices, pv, capital, caps, j, delta, before, buf, after):
    """_portfolio_delta_allowed: (allowed, error code, error detail)."""
    metrics(mq, mon, mord, mn, 0, prices, pv, capital, j, map_get(mq, mon, 0, j) + delta, buf, after)
    for k in range(3):
        cap = caps[CAP_LONG + k]
        if cap != cap:
            continue
        if not np.isfinite(cap) or cap < 0:
            return False, TGE_CAP, k
        if after[k] <= cap + 1e-12:
            continue
        if after[k] <= before[k] + 1e-12:
            continue
        return False, TGE_NONE, 0
    max_net = caps[CAP_MAX_NET]
    min_net = caps[CAP_MIN_NET]
    if max_net == max_net:
        if after[M_NET] > max_net + 1e-12 and after[M_NET] > before[M_NET] + 1e-12:
            return False, TGE_NONE, 0
    if min_net == min_net:
        if after[M_NET] < min_net - 1e-12 and after[M_NET] < before[M_NET] - 1e-12:
            return False, TGE_NONE, 0
    return True, TGE_NONE, 0


@njit(cache=True)
def _portfolio_caps(mq, mon, mord, mn, prices, pv, capital, caps, j, delta, buf, met):
    """_apply_portfolio_caps (the positions' own metrics are computed once: they cannot change
    between the bisection's calls). Returns (allowed delta, error code, error detail)."""
    before = met[0]
    after = met[1]
    metrics(mq, mon, mord, mn, 0, prices, pv, capital, -1, 0.0, buf, before)
    ok, err, ed = _delta_allowed(mq, mon, mord, mn, prices, pv, capital, caps, j, delta, before, buf, after)
    if err != TGE_NONE:
        return 0.0, err, ed
    if ok:
        return delta, TGE_NONE, 0
    low = 0.0
    high = 1.0
    for _ in range(60):
        middle = (low + high) / 2.0
        ok, err, ed = _delta_allowed(mq, mon, mord, mn, prices, pv, capital, caps, j, delta * middle, before,
                                     buf, after)
        if err != TGE_NONE:
            return 0.0, err, ed
        if ok:
            low = middle
        else:
            high = middle
    return delta * low, TGE_NONE, 0


@njit(cache=True)
def _before(cf, ci, sscore, setup, a, b):
    """The candidate sort key of a precedes b's: (closes first, strategy score and setup
    score descending with NaN last, strategy name, symbol)."""
    ka = 0 if leg_quantities(cf[a, CF_PROJ], cf[a, CF_RND])[0] > 0 else 1
    kb = 0 if leg_quantities(cf[b, CF_PROJ], cf[b, CF_RND])[0] > 0 else 1
    if ka != kb:
        return ka < kb
    sa, sb = ci[a, CI_S], ci[b, CI_S]
    for step in range(2):
        x = sscore[sa] if step == 0 else setup[sa, ci[a, CI_J]]
        y = sscore[sb] if step == 0 else setup[sb, ci[b, CI_J]]
        if (x != x) != (y != y):
            return y != y
        if x == x and -x != -y:
            return -x < -y
    return False  # the caller breaks ties on (name rank, symbol rank)


@njit(cache=True)
def _sort(cf, ci, sscore, setup, nrank, srank, perm, tmp, n):
    """A stable merge sort of perm[:n] (the keys are unique: the order is total)."""
    width = 1
    while width < n:
        lo = 0
        while lo < n:
            mid = min(lo + width, n)
            hi = min(lo + 2 * width, n)
            i, k, o = lo, mid, lo
            while i < mid and k < hi:
                a, b = perm[i], perm[k]
                take_b = _before(cf, ci, sscore, setup, b, a)
                if not take_b and not _before(cf, ci, sscore, setup, a, b):
                    na, nb = nrank[ci[a, CI_S]], nrank[ci[b, CI_S]]
                    take_b = nb < na or (nb == na and srank[ci[b, CI_J]] < srank[ci[a, CI_J]])
                if take_b:
                    tmp[o] = b
                    k += 1
                else:
                    tmp[o] = a
                    i += 1
                o += 1
            while i < mid:
                tmp[o] = perm[i]
                i += 1
                o += 1
            while k < hi:
                tmp[o] = perm[k]
                k += 1
                o += 1
            lo = hi
        for i in range(n):
            perm[i] = tmp[i]
        width *= 2


@njit(cache=True)
def settled_target(unit, rv, a, px, pv, j, pos, work, won):
    """The target of a decided cell already at it (the plan makes no adjustment there), else NaN, with the plan's
    conversion and tolerance: a decision too, so its target replaces an older prior target."""
    if rv != rv or not np.isfinite(rv) or not (np.isfinite(px) and px > 0):
        return np.nan
    if unit == TU_SHARES:
        target = rv
    elif unit == TU_VALUE:
        target = rv / (px * symbol_point_value(pv, j))
    else:
        if not np.isfinite(a) or a <= 0:
            return np.nan
        target = (rv * a) / (px * symbol_point_value(pv, j))
    projected = pos + (work if won else 0.0)
    if isclose0(projected):
        projected = 0.0
    return target if isclose0(target - projected) else np.nan


@njit(cache=True)
def plan(nd, unit, alloc, sscore, mpt, nrank, raw, elig, setup, pos, work, won, sord, srank, prices, capital,
         pv, lot, mdw, mtv, drb, caps, mq, mon, mord, mn, cf, ci, perm, ptmp, buf, gcnt, goff, gidx, gord, forced,
         admitted, resid, met, held):
    """plan_targets for ``nd`` strategies (rows of the per-strategy inputs, in request
    order). Map 0 of (mq, mon, mord, mn) holds the request's account positions on entry.
    Returns (adjustments, error code, error strategy row, error symbol); the adjustments
    are rows perm[:n] of (cf, ci) in plan order, with the planner's diagnostics
    residuals in resid (NaN: none) and the symbols held without a reference price in held."""
    N = prices.shape[0]
    if caps[CAP_MIN_NET] == caps[CAP_MIN_NET] and caps[CAP_MAX_NET] == caps[CAP_MAX_NET] \
            and caps[CAP_MIN_NET] > caps[CAP_MAX_NET]:
        return 0, TGE_NET_BOUNDS, -1, -1
    # candidates: strategies in request order, symbols by name
    for j in range(N):
        held[j] = False
    n = 0
    for s in range(nd):
        for r in range(N):
            j = sord[r]
            rv = raw[s, j]
            if rv != rv:
                continue
            if not np.isfinite(rv):
                return 0, TGE_TARGET, s, j
            px = prices[j]
            if not (np.isfinite(px) and px > 0):
                held[j] = True  # no reference price: the symbol is held
                continue
            if unit[s] == TU_SHARES:
                target = rv
            elif unit[s] == TU_VALUE:
                target = rv / (px * symbol_point_value(pv, j))
            else:
                a = alloc[s]
                if not np.isfinite(a) or a <= 0:
                    return 0, TGE_ALLOC, s, j
                target = (rv * a) / (px * symbol_point_value(pv, j))
            projected = pos[s, j] + (work[s, j] if won[s, j] else 0.0)
            if isclose0(projected):
                projected = 0.0  # mirror the loop's cancellation-dust rule
            requested = target - projected
            if isclose0(requested):
                continue
            if not (np.isfinite(target) and np.isfinite(projected) and np.isfinite(requested)):
                return 0, TGE_UNSUP, s, j  # the loop's adjustment id or rounding would raise
            cf[n, CF_PROJ] = projected
            cf[n, CF_TGT] = target
            cf[n, CF_REQ] = requested
            cf[n, CF_RND] = round_delta(projected, target, lot)
            ci[n, CI_S] = s
            ci[n, CI_J] = j
            ci[n, CI_ELIG] = 1 if elig[s, j] else 0
            perm[n] = n
            n += 1
    _sort(cf, ci, sscore, setup, nrank, srank, perm, ptmp, n)
    # the account book: the snapshot plus working orders, else attributed plus working
    if mn[0] > 0:
        for s in range(nd):
            for j in range(N):
                if won[s, j]:
                    map_set(mq, mon, mord, mn, 0, j, map_get(mq, mon, 0, j) + work[s, j])
    else:
        for s in range(nd):
            for j in range(N):
                map_set(mq, mon, mord, mn, 0, j,
                        (map_get(mq, mon, 0, j) + pos[s, j]) + (work[s, j] if won[s, j] else 0.0))
    map_copy(mq, mon, mord, mn, 0, 1)
    # preliminary: eligibility, MaxPerTurn, lot rounding
    for s in range(nd):
        admitted[s] = 0
    for k in range(n):
        c = perm[k]
        s = ci[c, CI_S]
        projected = cf[c, CF_PROJ]
        approved = cf[c, CF_RND]
        if ci[c, CI_ELIG] == 0:
            approved = _eligibility(projected, approved)
        close_q, open_q = leg_quantities(projected, approved)
        if open_q > 0 and admitted[s] >= mpt[s]:
            approved = -projected if close_q > 0 else 0.0
        approved = round_approved_delta(projected, approved, lot)
        if isclose0(approved):
            approved = 0.0
        cf[c, CF_APP] = approved
        if risk_increasing(projected, approved) > 0.0:
            admitted[s] += 1
    # symbols in first-appearance order, each with its candidates in plan order
    for j in range(N):
        gcnt[j] = 0
        forced[j] = False
    ng = 0
    for k in range(n):
        j = ci[perm[k], CI_J]
        if gcnt[j] == 0:
            gord[ng] = j
            ng += 1
        gcnt[j] += 1
    off = 0
    for g in range(ng):
        j = gord[g]
        goff[j] = off
        off += gcnt[j]
        gcnt[j] = 0
    for k in range(n):
        c = perm[k]
        j = ci[c, CI_J]
        gidx[goff[j] + gcnt[j]] = c
        gcnt[j] += 1
    symcap = caps[CAP_SYM]
    for g in range(ng):
        j = gord[g]
        lo = goff[j]
        cnt = gcnt[j]
        current = map_get(mq, mon, 0, j)
        for r in range(cnt):
            buf[r] = cf[gidx[lo + r], CF_APP]
        net_delta = pysum_map(buf, cnt, M_NET)
        has_cap = symcap == symcap
        cap_q = 0.0
        if has_cap:
            if not np.isfinite(symcap) or symcap < 0:
                return 0, TGE_SYMCAP, -1, -1
            cap_q = (capital * symcap) / (prices[j] * symbol_point_value(pv, j))
            allowed = _symbol_cap(current, net_delta, cap_q)
        else:
            allowed = net_delta
        allowed, err, ed = _portfolio_caps(mq, mon, mord, mn, prices, pv, capital, caps, j, allowed, buf, met)
        if err != TGE_NONE:
            return 0, err, -1, ed
        allowed = round_approved_delta(current, allowed, lot)
        if has_cap and abs(current) > cap_q and abs(current + allowed) < abs(current):
            forced[j] = True
        excess = net_delta - allowed
        if not isclose0(excess):
            direction = np.copysign(1.0, excess)
            remaining = abs(excess)
            for r in range(cnt - 1, -1, -1):
                c = gidx[lo + r]
                delta = cf[c, CF_APP]
                if delta * direction <= 0.0:
                    continue
                reduction = pymin(remaining, risk_increasing(cf[c, CF_PROJ], delta))
                cf[c, CF_APP] = delta - direction * reduction
                remaining -= reduction
                if remaining <= 1e-12:
                    break
            if remaining > 1e-9:
                # the risk-increasing legs cannot absorb the excess: the reduction legs stand
                # and the symbol ends past the cap (a forced breach)
                forced[j] = True
                for r in range(cnt):
                    buf[r] = cf[gidx[lo + r], CF_APP]
                allowed = pysum_map(buf, cnt, M_NET)
        map_set(mq, mon, mord, mn, 0, j, current + allowed)
    # owned-exposure reduction, bound by bound (gross, long, short, max net, min net)
    cur = met[0]
    for b in range(5):
        metric = (M_GROSS, M_LONG, M_SHORT, M_NET, M_NET)[b]
        bound = caps[(CAP_GROSS, CAP_LONG, CAP_SHORT, CAP_MAX_NET, CAP_MIN_NET)[b]]
        lower = b == 4
        if bound != bound:
            continue
        for _ in range(n + 1):
            metrics(mq, mon, mord, mn, 0, prices, pv, capital, -1, 0.0, buf, cur)
            value = cur[metric]
            breach = value < bound - 1e-12 if lower else value > bound + 1e-12
            if not breach:
                break
            required = abs(value - bound) * capital
            changed = False
            for k in range(n - 1, -1, -1):
                c = perm[k]
                j = ci[c, CI_J]
                owner = cf[c, CF_PROJ] + cf[c, CF_APP]
                acct = map_get(mq, mon, 0, j)
                if (metric == M_LONG or (metric == M_NET and not lower)) and not (owner > 0.0 and acct > 0.0):
                    continue
                if metric == M_SHORT or (metric == M_NET and lower):
                    if not (owner < 0.0 and acct < 0.0):
                        continue
                if metric == M_GROSS and (owner == 0.0 or owner * acct <= 0.0):
                    continue
                need = round_to_step(pymax(0.0, required / (prices[j] * symbol_point_value(pv, j)) - 1e-12), lot, True)
                if not np.isfinite(need):
                    return 0, TGE_UNSUP, -1, j  # math.ceil raises
                remove = pymin(pymin(abs(owner), abs(acct)), need)
                if remove <= 0.0:
                    continue
                signed = -np.copysign(remove, owner)
                cf[c, CF_APP] += signed
                map_set(mq, mon, mord, mn, 0, j, acct + signed)
                forced[j] = True
                changed = True
                break
            if not changed:
                break
    # finalize: lot rounding, deadband, reasons
    for k in range(n):
        c = perm[k]
        j = ci[c, CI_J]
        projected = cf[c, CF_PROJ]
        target = cf[c, CF_TGT]
        approved = round_approved_delta(projected, cf[c, CF_APP], lot)
        requested = cf[c, CF_REQ]
        constrained = not (approved == requested or (np.isfinite(approved) and np.isfinite(requested)
                                                     and abs(requested - approved) <= 1e-12))
        trade_value = (abs(approved) * prices[j]) * symbol_point_value(pv, j)
        bypass = target == 0 or (projected != 0 and projected * target < 0) or forced[j]
        # the drift band holds a same-side position within drb * |target| of the target
        in_band = not bypass and drb > 0 and projected * target > 0 and abs(target - projected) <= drb * abs(target)
        below = in_band or (not bypass and ((mdw > 0 and trade_value / capital < mdw)
                                            or (mtv > 0 and trade_value < mtv)))
        if below:
            approved = 0.0
        close_q, open_q = leg_quantities(projected, approved)
        cf[c, CF_FAPP] = approved
        cf[c, CF_CLOSE] = close_q
        cf[c, CF_OPEN] = open_q
        ci[c, CI_REASON] = (R_BELOW if below else R_INELIGIBLE if (ci[c, CI_ELIG] == 0 and constrained)
                            else R_CONSTRAINED if constrained else R_PLANNED)
    # diagnostics: the bounds' residuals of the executable plan
    map_copy(mq, mon, mord, mn, 1, 2)
    for k in range(n):
        c = perm[k]
        j = ci[c, CI_J]
        map_set(mq, mon, mord, mn, 2, j, map_get(mq, mon, 2, j) + cf[c, CF_FAPP])
    metrics(mq, mon, mord, mn, 2, prices, pv, capital, -1, 0.0, buf, cur)
    for b in range(5):
        metric = (M_GROSS, M_LONG, M_SHORT, M_NET, M_NET)[b]
        bound = caps[(CAP_GROSS, CAP_LONG, CAP_SHORT, CAP_MAX_NET, CAP_MIN_NET)[b]]
        resid[b] = np.nan
        if bound != bound:
            continue
        r = pymax(0.0, bound - cur[metric]) if b == 4 else pymax(0.0, cur[metric] - bound)
        if r > 1e-12:
            resid[b] = r
    return n, TGE_NONE, -1, -1
