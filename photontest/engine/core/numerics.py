"""Bit-exact numeric helpers shared by the kernel (plan 4.9).

* ``npsum`` reproduces NumPy 2.2 ``np.add.reduce`` / ``np.nansum`` on a
  C-contiguous float64 buffer: an accumulator starting at 0.0 plus one pairwise
  sum per 8192-element chunk (the ufunc buffer size). Numba's own ``np.sum`` is
  sequential and differs in the last bits.
* ``round_nearest`` reproduces ``round_price_nearest_step``: Decimal ties of
  ``repr(price) / repr(step)`` round half away from zero, everything else is
  ``np.round(p / step) * step`` (half to even). The tie test uses the step's
  decimal digits (``step_digits``) so no Decimal or repr is needed at runtime;
  a candidate tie whose decimal is too long for that test (a float32 tick such as
  9.999999747378752e-05) calls the Python function itself.
* ``pymax`` / ``pymin`` follow Python's builtin argument-order semantics.
"""
from __future__ import annotations

from decimal import Decimal

import numpy as np
from numba import njit, objmode

from photontest.engine.driver_fill_math import round_price_nearest_step


@njit(cache=True)
def advance_realtest_statistics(out, profit, allocation, compounded, native_start=np.nan, drawdown_compounded=False):
    """Advance completed native statistics once, using net PnL and that period's allocation."""
    values = out
    pct = profit / allocation if allocation != 0.0 else 0.0
    values[1] = pct
    native = np.isfinite(native_start)
    values[0] = values[0] * (1.0 + pct) if compounded or not native else values[0] + profit
    values[2] += profit
    values[3] = max(values[3], values[2])
    values[4] = max(values[4], values[0])
    values[6] = values[3] - values[2]
    if native:
        values[5] = ((values[4] - values[0]) / values[4] if values[4] != 0.0 else 0.0) if drawdown_compounded else (values[6] / native_start if native_start != 0.0 else 0.0)
    else:
        values[5] = ((values[4] - values[0]) / values[4] if values[4] != 0.0 else 0.0) if compounded else (values[6] / allocation if allocation != 0.0 else 0.0)
    values[7] = values[7] + 1.0 if values[6] > 0.0 else 0.0
    values[8] = max(values[8], values[5])
    values[9] = max(values[9], values[6])
    values[10] = max(values[10], values[7])


@njit(cache=True)
def flow_free_profit(profit, current, previous):
    """A statistic period's profit once a cash flow (owner CashList, account CashInOut) came out of it. The flow sits
    inside the curve's own sums, so taking it back out can leave a rounding residual of a few ulps of the curve (1000.01
    deposited on 100000: -5.2e-12) that S.DDBars would count as a drawdown bar. That residual is no profit: zero.
    Rust stats.rs flow_free_profit is the same."""
    scale = max(abs(current), abs(previous))
    return 0.0 if abs(profit) <= 8.0 * 2.220446049250313e-16 * scale else profit


CHUNK = 8192
_POW10 = np.array([10.0**k for k in range(23)], dtype=np.float64)


@njit(cache=True)
def _block(a, lo, n):
    """NumPy's pairwise base case: n <= 128 elements."""
    if n < 8:
        r = 0.0
        for i in range(n):
            r += a[lo + i]
        return r
    r0 = a[lo]
    r1 = a[lo + 1]
    r2 = a[lo + 2]
    r3 = a[lo + 3]
    r4 = a[lo + 4]
    r5 = a[lo + 5]
    r6 = a[lo + 6]
    r7 = a[lo + 7]
    i = 8
    stop = n - (n % 8)
    while i < stop:
        r0 += a[lo + i]
        r1 += a[lo + i + 1]
        r2 += a[lo + i + 2]
        r3 += a[lo + i + 3]
        r4 += a[lo + i + 4]
        r5 += a[lo + i + 5]
        r6 += a[lo + i + 6]
        r7 += a[lo + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[lo + i]
        i += 1
    return res


@njit(cache=True)
def _pairwise(a, lo, n):
    """NumPy DOUBLE_pairwise_sum, iteratively: split at n//2 rounded down to 8."""
    if n <= 128:
        return _block(a, lo, n)
    # Post-order walk with explicit stacks: phase 0 = descend, 1 = combine.
    los = np.empty(64, np.int64)
    ns = np.empty(64, np.int64)
    phase = np.empty(64, np.int64)
    vals = np.empty(64, np.float64)
    top = 0
    nv = 0
    los[0] = lo
    ns[0] = n
    phase[0] = 0
    top = 1
    while top > 0:
        k = top - 1
        m = ns[k]
        if phase[k] == 1:
            right = vals[nv - 1]
            left = vals[nv - 2]
            nv -= 2
            vals[nv] = left + right
            nv += 1
            top -= 1
            continue
        if m <= 128:
            vals[nv] = _block(a, los[k], m)
            nv += 1
            top -= 1
            continue
        n2 = m // 2
        n2 -= n2 % 8
        phase[k] = 1
        los[top] = los[k] + n2
        ns[top] = m - n2
        phase[top] = 0
        los[top + 1] = los[k]
        ns[top + 1] = n2
        phase[top + 1] = 0
        top += 2
    return vals[0]


@njit(cache=True)
def npsum(a, n):
    """np.add.reduce over the first ``n`` elements of a flat float64 buffer."""
    acc = 0.0
    lo = 0
    while lo < n:
        m = n - lo
        if m > CHUNK:
            m = CHUNK
        acc += _pairwise(a, lo, m)
        lo += m
    return acc


@njit(cache=True)
def _block_sparse(pos, val, a, b, lo, n):
    """``_block`` of a buffer that is zero except ``val[a:b]`` at ``pos[a:b]`` (inside [lo, lo+n)).
    A zero term changes no partial sum but a signed zero, and a zero partial sum reaches only an
    addition with a non-zero value or the caller's +0.0 accumulator, so dropping the zero terms
    gives the same value bit for bit."""
    if n < 8:
        r = 0.0
        for e in range(a, b):
            r += val[e]
        return r
    stop = lo + n - (n % 8)
    r0 = 0.0
    r1 = 0.0
    r2 = 0.0
    r3 = 0.0
    r4 = 0.0
    r5 = 0.0
    r6 = 0.0
    r7 = 0.0
    e = a
    while e < b and pos[e] < stop:
        lane = (pos[e] - lo) & 7
        v = val[e]
        if lane == 0:
            r0 += v
        elif lane == 1:
            r1 += v
        elif lane == 2:
            r2 += v
        elif lane == 3:
            r3 += v
        elif lane == 4:
            r4 += v
        elif lane == 5:
            r5 += v
        elif lane == 6:
            r6 += v
        else:
            r7 += v
        e += 1
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while e < b:
        res += val[e]
        e += 1
    return res


@njit(cache=True)
def _split(pos, a, b, x):
    """The first index in [a, b) whose position is >= x (positions ascending)."""
    while a < b:
        mid = (a + b) >> 1
        if pos[mid] < x:
            a = mid + 1
        else:
            b = mid
    return a


@njit(cache=True)
def _pairwise_sparse(pos, val, a, b, lo, n):
    """``_pairwise`` of the same sparse buffer; a subtree without terms is 0.0."""
    if a == b:
        return 0.0
    if n <= 128:
        return _block_sparse(pos, val, a, b, lo, n)
    los = np.empty(64, np.int64)
    ns = np.empty(64, np.int64)
    ea = np.empty(64, np.int64)
    eb = np.empty(64, np.int64)
    phase = np.empty(64, np.int64)
    vals = np.empty(64, np.float64)
    nv = 0
    los[0] = lo
    ns[0] = n
    ea[0] = a
    eb[0] = b
    phase[0] = 0
    top = 1
    while top > 0:
        k = top - 1
        m = ns[k]
        if phase[k] == 1:
            right = vals[nv - 1]
            left = vals[nv - 2]
            nv -= 2
            vals[nv] = left + right
            nv += 1
            top -= 1
            continue
        if ea[k] == eb[k]:
            vals[nv] = 0.0
            nv += 1
            top -= 1
            continue
        if m <= 128:
            vals[nv] = _block_sparse(pos, val, ea[k], eb[k], los[k], m)
            nv += 1
            top -= 1
            continue
        n2 = m // 2
        n2 -= n2 % 8
        mid = _split(pos, ea[k], eb[k], los[k] + n2)
        phase[k] = 1
        los[top] = los[k] + n2
        ns[top] = m - n2
        ea[top] = mid
        eb[top] = eb[k]
        phase[top] = 0
        los[top + 1] = los[k]
        ns[top + 1] = n2
        ea[top + 1] = ea[k]
        eb[top + 1] = mid
        phase[top + 1] = 0
        top += 2
    return vals[0]


@njit(cache=True)
def npsum_sparse(pos, val, m, n):
    """``npsum`` of an ``n``-element buffer that is zero except ``val[:m]`` at the strictly
    ascending positions ``pos[:m]``: the same NumPy chunks and pairwise tree, visiting only
    the subtrees that hold a term. Bit-identical to ``npsum`` of the dense buffer."""
    acc = 0.0
    lo = 0
    e = 0
    while lo < n:
        w = n - lo
        if w > CHUNK:
            w = CHUNK
        f = _split(pos, e, m, lo + w)
        if f > e:
            acc += _pairwise_sparse(pos, val, e, f, lo, w)
        e = f
        lo += w
    return acc


@njit(cache=True)
def pymax(a, b):
    return b if b > a else a


@njit(cache=True)
def pymin(a, b):
    return b if b < a else a


def step_digits(step: float) -> tuple[int, int]:
    """Decimal digits of ``repr(step)``: step == s_int * 10**-e exactly."""
    if not np.isfinite(step) or step <= 0.0:
        return 0, 0
    sign, digits, exponent = Decimal(repr(float(step))).as_tuple()
    s_int = int("".join(map(str, digits)))
    if exponent > 0:
        s_int *= 10**exponent
        exponent = 0
    return s_int, -exponent


@njit(cache=True)
def _round_nearest_py(p, step):
    with objmode(out="float64"):
        out = round_price_nearest_step(p, step)
    return out


@njit(cache=True)
def round_nearest(p, step, s_int, e):
    """round_price_nearest_step(p, step); ``s_int``/``e``: the step's decimal digits."""
    if not np.isfinite(p):
        return p
    if not np.isfinite(step) or step <= 0.0:
        return p
    m = np.rint(2.0 * p / step)
    if m % 2.0 != 0.0:
        if not abs(m) < 4503599627370496.0 or s_int <= 0:
            return _round_nearest_py(p, step)
        # At most 15 significant digits: such a decimal is the shortest repr of
        # the double it rounds to, so float equality is the Decimal tie test.
        big = abs(m) * 5.0 * s_int
        power = e + 1
        if big >= 1e15 or power > 22:
            return _round_nearest_py(p, step)
        candidate = (m * 5.0 * s_int) / _POW10[power]
        if candidate == p:
            half = (abs(m) + 1.0) / 2.0
            value = half * s_int
            if value >= 9007199254740992.0 or e > 22:
                return _round_nearest_py(p, step)
            out = value / _POW10[e]
            return out if m > 0 else -out
    return np.rint(p / step) * step


@njit(cache=True)
def apply_cost_bps(raw, side, is_entry, bps):
    if not np.isfinite(raw):
        return raw
    k = bps / 1e4
    if k == 0.0:
        return raw
    if side > 0:
        return raw * (1.0 + k) if is_entry else raw * (1.0 - k)
    return raw * (1.0 - k) if is_entry else raw * (1.0 + k)


@njit(cache=True)
def f64_bits(x):
    buf = np.empty(1, dtype=np.float64)
    buf[0] = x
    return buf.view(np.uint64)[0]


@njit(cache=True)
def f32_bits(x):
    buf = np.empty(1, dtype=np.float32)
    buf[0] = x
    return buf.view(np.uint32)[0]
