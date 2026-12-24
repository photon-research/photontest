"""Yahoo daily bars come back with plain dates, like the CSV and flexdata daily loaders.

Yahoo stamps every bar in the exchange's time zone. For daily bars that turned the dates
time-zone aware: a user script comparing them with a plain date crashed, and month-end
helpers that build plain dates quietly matched nothing (a 0% backtest). Intraday bars keep
the zone, because the session code uses it to place bars correctly across clock changes.
"""
import pandas as pd

from photontest.data import load_yfinance, load_yfinance_multiple


class _NewYorkTicker:
    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    def history(self, *args, interval: str = "1d", **kwargs) -> pd.DataFrame:
        if interval == "1d":
            stamps = ["2024-01-02", "2024-01-03", "2024-01-04"]
            name = "Date"
        else:
            stamps = ["2024-01-02 09:30", "2024-01-02 10:30", "2024-01-02 11:30"]
            name = "Datetime"
        index = pd.DatetimeIndex(stamps, name=name).tz_localize("America/New_York")
        return pd.DataFrame(
            {
                "Open": [1.0, 2.0, 3.0],
                "High": [1.5, 2.5, 3.5],
                "Low": [0.5, 1.5, 2.5],
                "Close": [1.2, 2.2, 3.2],
                "Volume": [10, 20, 30],
            },
            index=index,
        )


def test_daily_yahoo_bars_have_plain_exchange_dates(monkeypatch) -> None:
    monkeypatch.setattr("photontest.data.yf.Ticker", _NewYorkTicker)

    df = load_yfinance_multiple(["SPY", "QQQ"], start="2024-01-01", end="2024-01-05")

    dates = df.index.get_level_values("date")
    assert dates.tz is None
    assert list(dates.unique()) == list(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    assert int((dates >= pd.Timestamp("2024-01-03")).sum()) == 4


def test_intraday_yahoo_bars_keep_the_exchange_time_zone(monkeypatch) -> None:
    monkeypatch.setattr("photontest.data.yf.Ticker", _NewYorkTicker)

    df = load_yfinance("SPY", period="5d", interval="1h")

    assert str(df.index.tz) == "America/New_York"
    assert df.index[0] == pd.Timestamp("2024-01-02 09:30", tz="America/New_York")
