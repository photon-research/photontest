"""Two example PhotonTest columns, written with pandas.

A column function gets ``bars`` and the keyword parameters from the script.
``bars.O``, ``bars.H``, ``bars.L``, ``bars.C`` and ``bars.V`` are DataFrames with
one row per date and one column per symbol. It returns one DataFrame of the same
shape per output. Guide: docs/guides/COLUMNS_AND_LEARN.md
"""
import photontest as pt


@pt.column(outputs="z", warmup=lambda lookback=60: lookback)
def momentum_z(bars, lookback=60):
    """How far each symbol's return over `lookback` bars is above the day's average, in standard deviations."""
    ret = bars.C / bars.C.shift(lookback) - 1
    return ret.sub(ret.mean(axis=1), axis=0).div(ret.std(axis=1), axis=0)


@pt.column(outputs=["pos", "width"], warmup=lambda length=20: length)
def channel(bars, length=20):
    """Where the close sits in its `length`-bar high-low channel (0 = low, 1 = high), and the channel's width."""
    high = bars.H.rolling(length).max()
    low = bars.L.rolling(length).min()
    return {"pos": (bars.C - low) / (high - low), "width": (high - low) / bars.C}
