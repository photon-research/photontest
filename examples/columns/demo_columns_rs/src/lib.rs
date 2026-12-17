//! The Rust half of the example column `demo_columns_rs:momentum_z`.
//!
//! PhotonTest never calls this directly. The Python wrapper in
//! python/demo_columns_rs/__init__.py carries the `@pt.column` marker, turns the
//! close prices into a NumPy array, calls `momentum_z` here and turns the result
//! back into a DataFrame.

use numpy::ndarray::Array2;
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

/// Cross-sectional z-score of each symbol's return over `lookback` rows.
///
/// `close` has one row per date and one column per symbol; a missing price is NaN.
/// The result has the same shape. A date with fewer than two returns is NaN, like
/// pandas' `std` with its default of one degree of freedom.
#[pyfunction]
fn momentum_z<'py>(py: Python<'py>, close: PyReadonlyArray2<'py, f64>, lookback: usize) -> Bound<'py, PyArray2<f64>> {
    let close = close.as_array();
    let (rows, symbols) = close.dim();
    let mut out = Array2::<f64>::from_elem((rows, symbols), f64::NAN);
    let mut ret = vec![f64::NAN; symbols];
    for t in lookback..rows {
        let (mut sum, mut count) = (0.0, 0usize);
        for j in 0..symbols {
            ret[j] = close[[t, j]] / close[[t - lookback, j]] - 1.0;
            if ret[j].is_finite() {
                sum += ret[j];
                count += 1;
            }
        }
        if count < 2 {
            continue;
        }
        let mean = sum / count as f64;
        let var = ret.iter().filter(|r| r.is_finite()).map(|r| (r - mean) * (r - mean)).sum::<f64>()
            / (count - 1) as f64;
        let std = var.sqrt();
        for j in 0..symbols {
            if ret[j].is_finite() {
                out[[t, j]] = (ret[j] - mean) / std;
            }
        }
    }
    PyArray2::from_owned_array(py, out)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(momentum_z, m)?)?;
    Ok(())
}
