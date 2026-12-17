"""Example PhotonTest column computed in Rust.

A compiled function cannot carry the ``@pt.column`` marker, so this thin wrapper
does: it passes the close prices to Rust as a NumPy array and puts the dates and
symbols back on the result. Guide: docs/guides/COLUMNS_AND_LEARN.md
"""
import pandas as pd

import photontest as pt
from demo_columns_rs._native import momentum_z as _momentum_z


@pt.column(outputs="z", warmup=lambda lookback=60: lookback)
def momentum_z(bars, lookback=60):
    """Same as demo_columns.features:momentum_z, computed in Rust."""
    close = bars.C
    values = _momentum_z(close.to_numpy(dtype="float64"), int(lookback))
    return pd.DataFrame(values, index=close.index, columns=close.columns)
