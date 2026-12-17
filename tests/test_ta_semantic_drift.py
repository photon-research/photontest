from __future__ import annotations

import numpy as np

from photontest.expr_ast import Number
from photontest.ta_namespace import compute_ta_matrix, ta_ast_to_matrix_name


def _base_ohlcv() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    close = np.array(
        [
            [10.0, 20.0],
            [11.0, 18.0],
            [13.0, 19.0],
            [12.0, 17.0],
            [15.0, 22.0],
        ],
        dtype=np.float64,
    )
    open_ = close - 0.5
    high = close + 1.0
    low = close - 1.0
    volume = np.array(
        [
            [100.0, 50.0],
            [120.0, 40.0],
            [130.0, 80.0],
            [110.0, 60.0],
            [180.0, 90.0],
        ],
        dtype=np.float64,
    )
    return open_, high, low, close, volume


def test_ta_rsi_snapshot_matches_pinned_normalized_output() -> None:
    open_, high, low, close, volume = _base_ohlcv()
    matrix_name = ta_ast_to_matrix_name("ta.rsi", [Number(2)])
    out = compute_ta_matrix(matrix_name, O=open_, H=high, L=low, C=close, V=volume, np_dtype=np.float64)

    expected = np.array(
        [
            [np.nan, np.nan],
            [100.0, 0.0],
            [100.0, 33.33333333],
            [60.0, 14.28571429],
            [88.23529412, 77.77777778],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-7, atol=1e-7, equal_nan=True)


def test_ta_cmf_snapshot_matches_pinned_normalized_output() -> None:
    open_, high, low, close, volume = _base_ohlcv()
    matrix_name = ta_ast_to_matrix_name("ta.cmf", [Number(2)])
    out = compute_ta_matrix(matrix_name, O=open_, H=high, L=low, C=close, V=volume, np_dtype=np.float64)

    expected = np.array(
        [
            [np.nan, np.nan],
            [0.25, 0.25],
            [0.25, 0.25],
            [0.25, 0.25],
            [0.25, 0.25],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-7, atol=1e-7, equal_nan=True)


def _compute_rsi(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    *,
    dtype: np.dtype,
) -> np.ndarray:
    matrix_name = ta_ast_to_matrix_name("ta.rsi", [Number(2)])
    return compute_ta_matrix(
        matrix_name,
        O=open_.astype(dtype),
        H=high.astype(dtype),
        L=low.astype(dtype),
        C=close.astype(dtype),
        V=volume.astype(dtype),
        np_dtype=dtype,
    )


def test_ta_rsi_vector_matches_independent_symbol_evaluation() -> None:
    open_, high, low, close, volume = _base_ohlcv()
    vector = _compute_rsi(open_, high, low, close, volume, dtype=np.dtype("float64"))

    for symbol_index in range(close.shape[1]):
        scalar = _compute_rsi(
            open_[:, symbol_index : symbol_index + 1],
            high[:, symbol_index : symbol_index + 1],
            low[:, symbol_index : symbol_index + 1],
            close[:, symbol_index : symbol_index + 1],
            volume[:, symbol_index : symbol_index + 1],
            dtype=np.dtype("float64"),
        )
        np.testing.assert_allclose(
            vector[:, symbol_index], scalar[:, 0], rtol=0.0, atol=0.0, equal_nan=True
        )


def test_ta_rsi_ignores_leading_prelisting_padding() -> None:
    open_, high, low, close, volume = _base_ohlcv()
    compact = _compute_rsi(open_, high, low, close, volume, dtype=np.dtype("float64"))
    pad = np.full((3, close.shape[1]), np.nan, dtype=np.float64)
    padded = _compute_rsi(
        np.vstack((pad, open_)),
        np.vstack((pad, high)),
        np.vstack((pad, low)),
        np.vstack((pad, close)),
        np.vstack((pad, volume)),
        dtype=np.dtype("float64"),
    )

    assert np.isnan(padded[:3]).all()
    np.testing.assert_allclose(padded[3:], compact, rtol=0.0, atol=0.0, equal_nan=True)


def test_ta_rsi_dtype_and_price_scale_do_not_change_semantics() -> None:
    open_, high, low, close, volume = _base_ohlcv()
    baseline = _compute_rsi(open_, high, low, close, volume, dtype=np.dtype("float64"))
    float32 = _compute_rsi(open_, high, low, close, volume, dtype=np.dtype("float32"))
    scaled = _compute_rsi(
        open_ * 100.0,
        high * 100.0,
        low * 100.0,
        close * 100.0,
        volume,
        dtype=np.dtype("float64"),
    )

    np.testing.assert_allclose(float32, baseline, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(scaled, baseline, rtol=1e-12, atol=1e-12, equal_nan=True)
