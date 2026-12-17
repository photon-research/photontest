# make_demo_data.py: write columns_demo.csv, made-up daily bars for six symbols.
import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
dates = pd.bdate_range("2020-01-01", periods=750)
frames = []
for k, symbol in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]):
    close = 40 * (1 + k) * np.exp(np.cumsum(rng.normal(0.0003 * (k - 2), 0.015, len(dates))))
    open_ = close * (1 + rng.normal(0, 0.004, len(dates)))
    frames.append(pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"), "Symbol": symbol, "Open": open_.round(4),
        "High": (np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, len(dates)))).round(4),
        "Low": (np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, len(dates)))).round(4),
        "Close": close.round(4), "Volume": rng.integers(100_000, 1_000_000, len(dates))}))
pd.concat(frames).to_csv("columns_demo.csv", index=False)
