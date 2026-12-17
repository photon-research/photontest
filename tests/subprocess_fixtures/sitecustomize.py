"""Offline yfinance shim for the isolated subprocess smoke test."""

import os


if os.environ.get("PHOTONTEST_TEST_SUBPROCESS_SYNTHETIC") == "1":
    import pandas as pd
    import yfinance as yf

    from photontest.data import _synthetic_series_for_yf

    def _offline_download(tickers, *, start=None, end=None, period="1y", interval="1d", **_kwargs):
        if isinstance(tickers, str):
            symbols = [item for item in tickers.replace(",", " ").split() if item]
        else:
            symbols = [str(item) for item in tickers]
        effective_end = end or pd.Timestamp.today().normalize()
        frames = {}
        for symbol in symbols:
            frame = _synthetic_series_for_yf(
                symbol,
                start=start,
                end=effective_end,
                period=period,
                interval=interval,
            ).rename(
                columns={
                    "O": "Open",
                    "H": "High",
                    "L": "Low",
                    "C": "Close",
                    "V": "Volume",
                }
            ).drop(columns=["symbol"])
            frame.index.name = "Date"
            frames[symbol] = frame
        if len(frames) == 1:
            return next(iter(frames.values()))
        return pd.concat(frames, axis=1)

    yf.download = _offline_download
    yf.Tickers = lambda *_args, **_kwargs: object()
