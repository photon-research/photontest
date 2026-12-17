from __future__ import annotations

import numpy as np
import pandas as pd
import warnings


_VALIDATE_CHUNK_ROWS = 1_000_000


def _column_float_slice(series: pd.Series, start: int, stop: int) -> np.ndarray:
    chunk = series.iloc[start:stop]
    if pd.api.types.is_float_dtype(chunk.dtype):
        return chunk.to_numpy(copy=False)
    if pd.api.types.is_integer_dtype(chunk.dtype):
        return chunk.to_numpy(dtype=np.float64, copy=False)
    return pd.to_numeric(chunk, errors="coerce").to_numpy(dtype=np.float64, copy=False)


def _validate_ohlcv_frame_strict(df: pd.DataFrame, *, context: str = "data") -> None:
    required = ["O", "H", "L", "C"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{context} is missing required OHLC columns: {missing}")

    n_rows = len(df)
    if n_rows == 0:
        return

    o_col, h_col, l_col, c_col = df["O"], df["H"], df["L"], df["C"]
    v_col = df["V"] if "V" in df.columns else None

    # Validate in bounded chunks so large panels (15M-25M rows) do not allocate
    # multiple full-frame float64/bool temporaries simultaneously (~0.7-1.3 GB).
    # Preserve the exact error priority across the whole frame:
    # 1. partial OHLC rows
    # 2. non-finite O/C
    # 3. non-positive O/C
    # 4. non-finite H/L
    # 5. non-positive H/L
    # 6. OHLC invariants (L <= O <= H, L <= C <= H)
    # 7. non-finite V
    # 8. negative V
    first_error: tuple[int, str] | None = None
    # the bad rows of each error class: count and the first few row positions, so the message names them
    bad_rows: dict[int, list] = {}
    skipped = False  # a later chunk skipped some checks after an earlier error: the count is a lower bound

    def record(priority: int, message: str, positions: np.ndarray) -> None:
        nonlocal first_error
        seen = bad_rows.setdefault(priority, [0, []])
        seen[0] += int(positions.size)
        seen[1].extend(int(p) for p in positions[:_EXAMPLE_ROWS - len(seen[1])])
        if first_error is None or priority < first_error[0]:
            first_error = (priority, message)

    for start in range(0, n_rows, _VALIDATE_CHUNK_ROWS):
        stop = min(start + _VALIDATE_CHUNK_ROWS, n_rows)
        o_arr = _column_float_slice(o_col, start, stop)
        h_arr = _column_float_slice(h_col, start, stop)
        l_arr = _column_float_slice(l_col, start, stop)
        c_arr = _column_float_slice(c_col, start, stop)

        o_na = np.isnan(o_arr)
        h_na = np.isnan(h_arr)
        l_na = np.isnan(l_arr)
        c_na = np.isnan(c_arr)
        row_mask = ~(o_na & h_na & l_na & c_na)
        if not row_mask.any():
            continue

        has_oc = (~o_na) & (~c_na)
        has_hl = (~h_na) & (~l_na)
        partial = row_mask & ~(has_oc & has_hl)
        if partial.any():
            raise ValueError(f"{context} contains partial OHLC rows"
                             f"{_bad_rows_text(df, int(partial.sum()), start + np.flatnonzero(partial), stop < n_rows)}")

        if first_error is not None and first_error[0] <= 2:
            skipped = True
            continue

        all_present = bool(row_mask.all())
        rows = None if all_present else np.flatnonzero(row_mask)

        def where(bad: np.ndarray) -> np.ndarray:
            local = np.flatnonzero(bad)
            return start + (local if rows is None else rows[local])

        o_vals = o_arr if all_present else o_arr[row_mask]
        c_vals = c_arr if all_present else c_arr[row_mask]
        bad = ~(np.isfinite(o_vals) & np.isfinite(c_vals))
        if bad.any():
            record(2, f"{context} contains non-finite OHLC values", where(bad))
            continue
        bad = ~((o_vals > 0) & (c_vals > 0))
        if bad.any():
            record(3, f"{context} must contain positive prices", where(bad))
            continue

        h_vals = h_arr if all_present else h_arr[row_mask]
        l_vals = l_arr if all_present else l_arr[row_mask]
        bad = ~(np.isfinite(h_vals) & np.isfinite(l_vals))
        if bad.any():
            record(4, f"{context} contains non-finite OHLC values", where(bad))
            continue
        bad = ~((h_vals > 0) & (l_vals > 0))
        if bad.any():
            record(5, f"{context} must contain positive prices", where(bad))
            continue
        bad = ~((l_vals <= o_vals) & (o_vals <= h_vals) & (l_vals <= c_vals) & (c_vals <= h_vals))
        if bad.any():
            record(6, f"{context} violates OHLC invariants", where(bad))
            continue

        if v_col is not None and first_error is not None and first_error[0] == 7:
            skipped = True
        if v_col is not None and (first_error is None or first_error[0] > 7):
            v_arr = _column_float_slice(v_col, start, stop)
            v_vals = v_arr if all_present else v_arr[row_mask]
            bad = ~np.isfinite(v_vals)
            if bad.any():
                record(7, f"{context} contains non-finite volume values", where(bad))
            else:
                bad = ~(v_vals >= 0)
                if bad.any():
                    record(8, f"{context} must contain non-negative volume", where(bad))

    if first_error is not None:
        count, positions = bad_rows[first_error[0]]
        raise ValueError(first_error[1] + _bad_rows_text(df, count, np.asarray(positions), skipped))


_EXAMPLE_ROWS = 5


def _bad_rows_text(df: pd.DataFrame, count: int, positions: np.ndarray, lower_bound: bool = False) -> str:
    """': 3 rows, first: AAA 2020-01-02, ...': the bad rows by symbol and date when the frame has them."""
    columns = {str(col).casefold(): col for col in df.columns}
    symbol, date = columns.get("symbol"), columns.get("date")
    names = []
    for pos in positions[:_EXAMPLE_ROWS]:
        parts = [df[col].iloc[pos] for col in (symbol, date) if col is not None]
        if not parts:
            label = df.index[pos]
            parts = list(label) if isinstance(label, tuple) else [label]
        names.append(" ".join(str(p.date()) if isinstance(p, pd.Timestamp) and p == p.normalize() else str(p)
                              for p in parts))
    noun = "row" if count == 1 else "rows"
    return f": {'at least ' if lower_bound else ''}{count} {noun}, first: {', '.join(names)}"


def validate_ohlcv_frame(
    df: pd.DataFrame,
    *,
    context: str = "data",
    mode: str = "strict",
) -> bool:
    if mode not in {"strict", "warn", "off"}:
        mode = "strict"
    if mode == "off":
        return True
    try:
        _validate_ohlcv_frame_strict(df, context=context)
        return True
    except ValueError as exc:
        if mode == "warn":
            warnings.warn(str(exc), UserWarning, stacklevel=2)
            return False
        raise


def _describe_matrix_violations(mask: np.ndarray, *, limit: int = 5) -> str:
    rows, cols = np.nonzero(mask)
    pairs = ", ".join(f"(bar={int(r)}, col={int(c)})" for r, c in zip(rows[:limit], cols[:limit]))
    extra = int(mask.sum()) - min(limit, int(mask.sum()))
    suffix = f" and {extra} more" if extra > 0 else ""
    return f"{pairs}{suffix}"


def complete_ohlc_mask(
    O: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
) -> np.ndarray:
    """Return cells containing four finite OHLC prices."""

    return np.isfinite(O) & np.isfinite(H) & np.isfinite(L) & np.isfinite(C)


def ohlc_in_range_mask(
    O: np.ndarray, H: np.ndarray, L: np.ndarray, C: np.ndarray,
) -> np.ndarray:
    """Return cells whose opens and closes lie within an ordered high-low range."""
    return (L <= O) & (O <= H) & (L <= C) & (C <= H)


def _validate_ohlcv_matrices_strict(
    O: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    V: np.ndarray | None = None,
    *,
    context: str = "cache",
) -> None:
    """Validate (D, N) OHLC matrices already in engine layout.

    Only cells with four finite prices or four NaNs are valid. The latter are
    warmup/out-of-universe padding; mixed missing/non-finite cells are malformed.
    """
    full = complete_ohlc_mask(O, H, L, C)
    padding = np.isnan(O) & np.isnan(H) & np.isnan(L) & np.isnan(C)
    malformed = ~(full | padding)
    if malformed.any():
        raise ValueError(
            f"{context} contains partial or non-finite OHLC at "
            f"{_describe_matrix_violations(malformed)}"
        )
    if not full.any():
        return
    nonpositive = full & ((O <= 0) | (H <= 0) | (L <= 0) | (C <= 0))
    if nonpositive.any():
        raise ValueError(
            f"{context} contains non-positive prices at {_describe_matrix_violations(nonpositive)}"
        )
    invalid = full & ((H < L) | (O > H) | (O < L) | (C > H) | (C < L))
    if invalid.any():
        raise ValueError(
            f"{context} violates OHLC invariants (H>=L, L<=O<=H, L<=C<=H) at "
            f"{_describe_matrix_violations(invalid)}"
        )
    if V is not None:
        bad_volume = full & np.isfinite(V) & (V < 0)
        if bad_volume.any():
            raise ValueError(
                f"{context} contains negative volume at {_describe_matrix_violations(bad_volume)}"
            )


def validate_ohlcv_matrices(
    O: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    V: np.ndarray | None = None,
    *,
    context: str = "cache",
    mode: str = "warn",
) -> bool:
    """Engine-boundary validation for pre-built (D, N) OHLC matrices.

    Used for inputs that bypass ``SharedDataCache.from_df`` (caches loaded from
    disk, hand-built caches, direct matrix injection). Returns True when clean.
    """
    if mode not in {"strict", "warn", "off"}:
        mode = "warn"
    if mode == "off":
        return True
    try:
        _validate_ohlcv_matrices_strict(O, H, L, C, V, context=context)
        return True
    except ValueError as exc:
        if mode == "warn":
            warnings.warn(str(exc), UserWarning, stacklevel=2)
            return False
        raise


def flat_zero_volume_tail(o, h, l, c, v, *, min_bars: int = 2) -> tuple[int, int, int] | None:
    """A symbol's data that ends in a flat zero-volume run: (first index, last index, bars).

    Flat means O == H == L == C at one unchanged price; rows without any OHLC value are
    skipped. Such a tail often follows a delisting in vendor data, so a held position would
    sit at a stale price. This only reports; it changes no valuation.
    """
    o, h, l, c, v = (np.asarray(x, dtype=np.float64) for x in (o, h, l, c, v))
    observed = np.flatnonzero(~(np.isnan(o) & np.isnan(h) & np.isnan(l) & np.isnan(c)))
    if not len(observed):
        return None
    price = c[observed[-1]]
    i = len(observed)
    while i > 0:
        r = observed[i - 1]
        if not (v[r] == 0 and o[r] == price and h[r] == price and l[r] == price and c[r] == price):
            break
        i -= 1
    bars = len(observed) - i
    return (int(observed[i]), int(observed[-1]), bars) if bars >= min_bars else None


def flat_zero_volume_tail_warning(symbol: str, first_date, last_date, bars: int, bar: int) -> dict:
    """The coverage warning payload for one flat zero-volume tail (all engines)."""
    return {
        "stage": "data", "handler": "flat_zero_volume_tail", "strategy": None,
        "symbol": symbol, "bar": int(bar), "expression": None,
        "exception_type": "DataCoverageWarning", "fallback_action": "none",
        "message": (f"{symbol}: data ends in {bars} flat zero-volume bars from {first_date} to "
                    f"{last_date}; a position held there is valued at a stale price"),
    }
