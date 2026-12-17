import pandas as pd
import numpy as np


def _make_multiindex_df(n: int = 60) -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    close = np.linspace(100, 70, n)
    df = pd.DataFrame(
        {"O": close + 0.1, "H": close + 0.2, "L": close - 0.2, "C": close, "V": np.full(n, 1000)},
        index=dates,
    )
    idx = pd.MultiIndex.from_product([df.index, ["QQQ"]], names=["date", "symbol"])
    return pd.DataFrame(np.repeat(df.values, 1, axis=0), index=idx, columns=df.columns)


