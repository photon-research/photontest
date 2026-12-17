"""The compiled/vectorised indicator and DataValueFile helpers equal their former loops bit for bit.

Each reference is a per-element specification. The DVF reference includes the
native-settled calendar and duplicate rules. Random inputs carry NaN,
infinities, signed zeros and ties.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_value_files import align_data_value_file
from photontest.indicators_v2 import _ema_2d, _roll_std_2d, _vol_rank_2d


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))


def _vol_rank_reference(vol, w, dtype):
    # Ranked over each column's own (non-NaN) bars; a missing bar is NaN.
    D, N = vol.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if w <= 1:
        return out
    for j in range(N):
        rows = np.flatnonzero(~np.isnan(vol[:, j]))
        x = vol[rows, j]
        ranks = np.full(D, np.nan, dtype=np.float64)
        for r in range(w - 1, len(x)):
            win = x[r - w + 1 : r + 1]
            idx = np.searchsorted(np.sort(win), win[-1], side="right")
            ranks[rows[r]] = (idx / float(w)) * 100.0
        out[:, j] = ranks.astype(dtype, copy=False)
    return out


def _roll_std_reference(arr, w, dtype, use_available_bars):
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if w <= 1:
        return out
    for j in range(N):
        x = arr[:, j].astype(np.float64)
        if x.size < w:
            continue
        isnan = np.isnan(x)
        x_filled = np.where(isnan, 0.0, x)
        csum = np.cumsum(x_filled)
        csum2 = np.cumsum(x_filled * x_filled)
        ccount = np.cumsum((~isnan).astype(np.int32))
        vals = np.full(D, np.nan)
        for i in range(D):
            s = csum[i] - (csum[i - w] if i - w >= 0 else 0.0)
            s2 = csum2[i] - (csum2[i - w] if i - w >= 0 else 0.0)
            cnt = ccount[i] - (ccount[i - w] if i - w >= 0 else 0)
            if cnt == w or (use_available_bars and cnt >= 2):
                mean = s / cnt
                vals[i] = np.sqrt(max(0.0, (s2 / cnt) - (mean * mean)))
        out[:, j] = vals.astype(dtype, copy=False)
    return out


def _ema_reference(arr, window, dtype):
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if window <= 1:
        return arr.astype(dtype, copy=True)
    alpha = 2.0 / (window + 1.0)
    for j in range(N):
        x = np.asarray(arr[:, j], dtype=np.float64)
        finite = ~np.isnan(x)
        if not finite.any():
            continue
        # Wave D16: the running mean of the first `window` values seeds the recursion (RealTest's EMA).
        y = np.full(D, np.nan)
        total, count, previous = 0.0, 0, np.nan
        for t in range(D):
            if np.isnan(x[t]):
                y[t] = previous  # a missing bar carries the previous value (review P1-3)
                continue
            if count < window:
                total += x[t]
                count += 1
                previous = total / count
            else:
                previous = alpha * x[t] + (1.0 - alpha) * previous
            y[t] = previous
        out[:, j] = y.astype(dtype, copy=False)
    return out


def _panel(rng, trial):
    D, N = int(rng.integers(1, 160)), int(rng.integers(1, 5))
    if trial % 3 == 0:
        x = rng.integers(0, 4, (D, N)).astype(float)  # many ties
    else:
        x = rng.lognormal(3.0, 1.5, (D, N)) * (1 if trial % 2 else -1)
    x[rng.random((D, N)) < 0.15] = np.nan
    if trial % 4 == 0:
        x[rng.random((D, N)) < 0.05] = np.inf
        x[rng.random((D, N)) < 0.05] = -np.inf
        x[rng.random((D, N)) < 0.05] = -0.0
    if trial % 5 == 0:
        x[:, 0] = np.nan
    return x


@pytest.mark.parametrize("trial", range(12))
def test_rolling_kernels_equal_reference_loops(trial: int) -> None:
    rng = np.random.default_rng(trial)
    x = _panel(rng, trial)
    with np.errstate(all="ignore"):
        for src in (x, x.astype(np.float32)):
            for dtype in (np.float32, np.float64):
                for w in (0, 1, 2, 5, 20, 200):
                    assert _same(_vol_rank_2d(src, w, dtype), _vol_rank_reference(src, w, dtype))
                    assert _same(_ema_2d(src, w, dtype), _ema_reference(src, w, dtype))
                    for uab in (False, True):
                        assert _same(
                            _roll_std_2d(src, w, dtype, use_available_bars=uab),
                            _roll_std_reference(src, w, dtype, uab),
                        )


def _align_reference(raw, field, dates, symbols, valid, *, align=False, fill=False, pad=False,
                     intraday=False):
    output = np.full((len(dates), len(symbols)), np.nan)
    index = {symbol: i for i, symbol in enumerate(symbols)}
    date_only = not raw.attrs.get("has_time", "Time" in raw.columns)
    grid = dates.normalize() if date_only else dates
    inception_stamps = [None] * len(symbols)
    for date, symbol, value in zip(pd.to_datetime(raw["Date"], format="mixed"), raw["Symbol"].astype(str), pd.to_numeric(raw[field], errors="coerce")):
        column = index.get(symbol)
        # Native ignores blank duplicate cells; the last finite value wins.
        if column is None or not np.isfinite(value):
            continue
        stamp = pd.Timestamp(date)
        stamp = stamp.tz_localize(dates.tz) if dates.tz is not None else stamp
        if date_only:
            stamp = stamp.normalize()
        positions = np.flatnonzero(valid[:, column])
        if not len(positions) or stamp > grid[positions[-1]]:
            continue
        prehistory = stamp < grid[positions[0]]
        if prehistory and not align:
            continue
        union = np.flatnonzero(grid == stamp)
        # Pre-history can start at inception; interior union gaps stay missing.
        if not len(union) and not prehistory:
            continue
        if date_only and intraday:
            # A later date proves completion; a truncated day's last bar does not.
            completed = np.flatnonzero(dates >= stamp + pd.DateOffset(days=1))
            if not len(completed):
                continue
            position = int(completed[0])
        else:
            position = int(positions[0] if prehistory else union[-1] if date_only else union[0])
        if align:
            while position < len(grid) and not valid[position, column]:
                position += 1
            if position == len(grid):
                continue
        elif date_only and not intraday:
            same_day = positions[grid[positions] == stamp]
            if not len(same_day):
                continue
            position = int(same_day[-1])
        elif not valid[position, column]:
            continue
        if align and position == positions[0]:
            previous = inception_stamps[column]
            if previous is not None and stamp < previous:
                continue
            inception_stamps[column] = stamp
        output[position, column] = value
    if fill:
        for column in range(output.shape[1]):
            last = np.nan
            for position in range(output.shape[0]):
                if valid[position, column]:
                    if np.isnan(output[position, column]):
                        output[position, column] = last
                    else:
                        last = output[position, column]
    elif pad:
        output[valid & np.isnan(output)] = 0.0
    return output


@pytest.mark.parametrize("trial", range(24))
def test_data_value_alignment_equals_reference_loop(trial: int) -> None:
    rng = np.random.default_rng(100 + trial)
    tz = (None, "America/New_York")[trial % 2]
    freq = ("D", "h", "B")[(trial // 2) % 3]
    dates = pd.date_range("2024-03-01", periods=int(rng.integers(1, 60)), freq=freq, tz=tz)
    symbols = ["A", "B", "C"]
    valid = rng.random((len(dates), len(symbols))) < 0.7
    if trial % 4 == 0:
        valid[:, 0] = False
    base = dates.tz_localize(None) if tz else dates
    lo, hi = base[0] - pd.Timedelta(days=3), base[-1] + pd.Timedelta(days=3)
    rows = int(rng.integers(0, 80))
    stamps = [
        base[int(rng.integers(0, len(base)))] if rng.random() < 0.5 else lo + (hi - lo) * float(rng.random())
        for _ in range(rows)
    ]
    raw = pd.DataFrame({
        "Date": [str(stamp.normalize() if rng.random() < 0.3 else stamp) for stamp in stamps],
        "Symbol": [str(rng.choice(symbols + ["ZZ"])) for _ in range(rows)],
        "Step": [str(round(float(rng.normal()), 4)) if rng.random() > 0.1 else "" for _ in range(rows)],
    })
    for has_time in (False, True):
        sample = raw.copy()
        if not has_time:
            # Date-only inputs contain dates. Combined timed Date values are refused.
            sample["Date"] = pd.to_datetime(sample["Date"], format="mixed").dt.date.astype(str)
        sample.attrs["has_time"] = has_time
        for tags in ({}, {"align": True}, {"fill": True}, {"pad": True}, {"align": True, "fill": True}):
            got = align_data_value_file(sample, "Step", dates, symbols, valid,
                                        intraday=freq == "h", **tags)
            assert _same(got, _align_reference(sample, "Step", dates, symbols, valid,
                                                intraday=freq == "h", **tags))


def _extrema_cache(rng, D: int, N: int):
    from photontest.shared_cache import SharedDataCache

    dates = pd.date_range("2024-01-01 10:00", periods=D, freq="h")
    symbols = [f"S{j}" for j in range(N)]
    # Prices with full float64 mantissas (not float32-representable), ties, zeros and
    # negative values; missing bars, late listings and NaN fields.
    close = np.exp(np.cumsum(rng.normal(0, 0.03, (D, N)), axis=0)) * 10.0 ** rng.integers(-2, 4, N)
    tie = rng.random((D, N)) < 0.2
    close[tie] = np.round(close[tie], 1)
    close[:, 0] = np.where(rng.random(D) < 0.3, 0.0, close[:, 0] - close[:, 0].mean())
    high = close * (1 + rng.random((D, N)) * 0.01)
    low = close * (1 - rng.random((D, N)) * 0.01)
    frame = pd.DataFrame({
        "O": close.ravel(), "H": np.maximum(high, close).ravel(), "L": np.minimum(low, close).ravel(),
        "C": close.ravel(), "V": rng.integers(1, 10**6, D * N).astype(float),
    }, index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]))
    frame.loc[rng.random(len(frame)) < 0.08, ["H", "L"]] = np.nan
    late = frame.index.get_level_values("symbol") == symbols[-1]
    frame = frame[~(late & (frame.index.get_level_values("date") < dates[D // 3]))]
    frame = frame[rng.random(len(frame)) > 0.05]
    return SharedDataCache.from_df(frame, dtype="float64", validation_mode="off")


def test_float64_build_refuses_other_families() -> None:
    from photontest.engine.indicators import compute_indicators

    cache = _extrema_cache(np.random.default_rng(3), 20, 2)
    with pytest.raises(ValueError, match="mfi"):
        compute_indicators(cache, {"mfi": {5}, "highest_base": {"H": {3}}}, dtype=np.float64)


# ---- Setup kernels that release the GIL (setup on many cores) -----------------------------
# Each compiled kernel below runs with nogil=True so setup threads compute in parallel. The
# reference is the same kernel's Python code (``py_func``) run through the same wrapper.

def _gappy(rng, D: int, N: int, dtype=np.float64) -> np.ndarray:
    values = np.exp(np.cumsum(rng.normal(0, 0.03, (D, N)), axis=0)) * 10.0
    values[rng.random((D, N)) < 0.1] = np.nan
    values[: D // 4, -1] = np.nan
    values[:, 0] = np.where(rng.random(D) < 0.3, np.round(values[:, 0], 1), values[:, 0])
    return values.astype(dtype)


def _kernel_cases():
    import photontest.indicators_v2 as iv2

    return [
        (iv2, "_wilder_rma_col", lambda x: iv2.wilder_rma_2d(x, 5)),
        (iv2, "_wilder_rma_available_bars_col", lambda x: iv2.rma_2d(x, 5, use_available_bars=True)),
        (iv2, "_mean_abs_dev_2d_numba", lambda x: iv2.cci_2d(x * 1.01, x * 0.99, x, 7)),
        (iv2, "_ema_kernel", lambda x: iv2._ema_2d(x, 6, np.float64)),
        (iv2, "_roll_extrema_kernel", lambda x: (iv2._roll_max_2d(x, 6, np.float64), iv2._roll_min_2d(x, 6, np.float64, False))),
        (iv2, "_percentrank_kernel", lambda x: iv2._percentrank_2d(x, 9, np.float64)),
        (iv2, "_wilder_ema_kernel", lambda x: (iv2._wilder_ema_2d(x, 5, np.float64, True), iv2._wilder_ema_2d(x, 5, np.float32, False))),
        (iv2, "_first_valid_rows", lambda x: iv2._wilder_ema_2d(x.astype(np.float32), 4, np.float64, True)),
        (iv2, "_vol_rank_kernel", lambda x: iv2._vol_rank_2d(x, 8, np.float64)),
    ]


@pytest.mark.parametrize("case", range(9))
def test_setup_kernels_release_the_gil_and_equal_their_python_code(case: int, monkeypatch) -> None:
    module, name, run = _kernel_cases()[case]
    kernel = getattr(module, name)
    assert kernel.targetoptions.get("nogil") is True
    for trial in range(3):
        values = _gappy(np.random.default_rng(700 + trial), 60 + 17 * trial, 4)
        compiled = run(values)
        with monkeypatch.context() as patch:
            patch.setattr(module, name, kernel.py_func)
            reference = run(values)
        pairs = zip(compiled, reference) if isinstance(compiled, tuple) else [(compiled, reference)]
        for got, want in pairs:
            assert _same(np.asarray(got), np.asarray(want)), name


def _wilder_ema_reference(arr, period, dtype, use_available_bars):
    """``_wilder_ema_2d`` before the first-row search moved into a nogil kernel."""
    from photontest.indicators_v2 import _wilder_ema_kernel

    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if period <= 1 or D == 0:
        return arr.astype(dtype, copy=True)
    p = int(period)
    starts = np.full(N, -1, dtype=np.int64)
    seeds = np.full(N, np.nan, dtype=np.float64)
    for j in range(N):
        x = arr[:, j].astype(np.float64)
        valid_idx = np.where(~np.isnan(x))[0]
        if valid_idx.size == 0:
            continue
        start = int(valid_idx[0])
        if not use_available_bars:
            first = start + p - 1
            if first >= D:
                continue
            window = x[start : first + 1]
            mask = ~np.isnan(window)
            if not mask.any():
                continue
            starts[j] = first
            seeds[j] = float(window[mask].mean())
        else:
            starts[j] = start
    _wilder_ema_kernel(arr, out, p, starts, seeds, use_available_bars)
    return out


@pytest.mark.parametrize("use_available_bars", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wilder_ema_first_rows_equal_the_former_loop(use_available_bars: bool, dtype) -> None:
    from photontest.indicators_v2 import _wilder_ema_2d

    for trial in range(4):
        rng = np.random.default_rng(800 + trial)
        values = _gappy(rng, int(rng.integers(1, 90)), int(rng.integers(1, 6)), dtype)
        values[:, rng.integers(0, values.shape[1])] = np.nan  # an empty column
        for period in (1, 2, 5, 40, 200):
            for out_dtype in (np.float32, np.float64):
                assert _same(
                    _wilder_ema_2d(values, period, out_dtype, use_available_bars=use_available_bars),
                    _wilder_ema_reference(values, period, out_dtype, use_available_bars),
                )


def _gather_reference(values, source_rows, fill_value):
    """``_gather_scheduled_rows`` before it ran in row blocks."""
    if source_rows.ndim == 1:
        out = np.full_like(values, fill_value)
        execution_rows = np.flatnonzero(source_rows >= 0)
        if execution_rows.size:
            out[execution_rows] = values[source_rows[execution_rows]]
        return out
    d, n = values.shape
    out = np.empty_like(values)
    for t in range(d):
        for j in range(n):
            source = source_rows[t, j]
            if source >= d:
                raise IndexError("scheduled source row is out of bounds")
            out[t, j] = values[source, j] if source >= 0 else fill_value
    return out


@pytest.mark.parametrize("workers", [1, 3])
def test_scheduled_row_gather_in_row_blocks_equals_the_former_gather(workers: int) -> None:
    from photontest.engine.compiler import _gather_scheduled_rows, _gather_scheduled_rows_per_symbol
    from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler

    assert _gather_scheduled_rows_per_symbol.targetoptions.get("nogil") is True
    rng = np.random.default_rng(6)
    for D, N in ((50, 4), (7, 3), (1, 2)):
        floats = _gappy(rng, D, N)
        cases = [
            (floats, rng.integers(-1, D, D), np.nan),
            (floats, rng.integers(-1, D, (D, N)), np.nan),
            (floats > 10, rng.integers(-1, D, D), False),
            (floats > 10, rng.integers(-1, D, (D, N)), False),
            (rng.integers(0, 9, (D, N)).astype(np.int64), rng.integers(-1, D, (D, N)), -1),
        ]
        with use_scheduler(SetupScheduler(workers)):
            for values, rows, fill in cases:
                assert _same(_gather_scheduled_rows(values, rows, fill_value=fill),
                             _gather_reference(values, rows, fill))
            with pytest.raises(IndexError):
                _gather_scheduled_rows(floats, np.full((D, N), D), fill_value=np.nan)


@pytest.mark.parametrize("workers", [1, 4])
def test_clock_rows_dense_in_row_blocks_equals_the_gather(workers: int) -> None:
    from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler
    from photontest.engine.strategy_clock import ClockRows

    rng = np.random.default_rng(7)
    values = _gappy(rng, 30, 5)
    bar_to_row = np.sort(rng.integers(0, 30, 97)).astype(np.int32)
    rows = ClockRows(values, bar_to_row)
    with use_scheduler(SetupScheduler(workers)):
        dense = rows.dense()
    assert _same(dense, values[bar_to_row]) and not dense.flags.writeable
