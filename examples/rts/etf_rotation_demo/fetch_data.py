"""Download and validate the daily bars used by the demo."""

from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal

HERE = Path(__file__).resolve().parent
DATA = HERE / "etf_demo_data.parquet"
RANKED = ("SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC")
SYMBOLS = (*RANKED, "BIL")
WARMUP = 252
RATE = "DGS3MO"
START = "2006-01-01"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def fetch_data():
    import yfinance as yf

    cache = HERE / ".cache"
    cache.mkdir(exist_ok=True)
    yf.set_tz_cache_location(str(cache / "yahoo"))
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert("America/New_York").date()
    schedule = mcal.get_calendar("NYSE").schedule(START, today)
    sessions = schedule.index[schedule["market_close"] < now]
    end = (sessions[-1] + pd.Timedelta(days=1)).date().isoformat()
    raw = yf.download(
        list(SYMBOLS), start=START, end=end, interval="1d", auto_adjust=False,
        group_by="ticker", ignore_tz=True, keepna=True, progress=False, threads=2,
    )

    bars = {}
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    for symbol in SYMBOLS:
        if symbol not in raw.columns.get_level_values(0):
            raise ValueError(f"Yahoo returned no bars for {symbol}")
        bars[symbol] = raw[symbol][fields].dropna(how="all")
        if bars[symbol].empty:
            raise ValueError(f"Yahoo returned no bars for {symbol}")

    # Yahoo leaves the newest close empty for hours after the bell: end at the last session every fund completed
    # (at most three sessions back; an older gap still fails below).
    for _ in range(3):
        if all(frame.reindex([sessions[-1]]).notna().all(axis=None) for frame in bars.values()):
            break
        sessions = sessions[:-1]
    bars = {symbol: frame.loc[:sessions[-1]] for symbol, frame in bars.items()}

    first = max(frame.index.min() for frame in bars.values())
    common_sessions = sessions[sessions >= first]
    if len(common_sessions) <= WARMUP + 1:
        raise ValueError("Yahoo returned too little shared history for the 252-session warm-up")

    adjusted = {}
    for symbol, frame in bars.items():
        frame = frame.loc[first:sessions[-1]]
        missing = common_sessions.difference(frame.index)
        extra = frame.index.difference(common_sessions)
        if len(missing) or len(extra) or frame.index.has_duplicates:
            raise ValueError(f"{symbol} has missing, extra or duplicate bars; "
                             f"missing {list(missing.date[:5])}, extra {list(extra.date[:5])}")
        bad = frame.isin([float("inf"), float("-inf")]).any(axis=1) | frame.isna().any(axis=1)
        bad |= (frame[fields[:-1]] <= 0).any(axis=1) | (frame["Volume"] < 0)
        if bad.any():
            raise ValueError(f"{symbol} has an incomplete or invalid bar on {frame.index[bad][0].date()}")

        # Use the same total-return factor for O/H/L/C. Keep Yahoo volume as reported.
        prices = frame[["Open", "High", "Low", "Close"]].mul(frame["Adj Close"] / frame["Close"], axis=0)
        prices.columns = list("OHLC")
        adjusted[symbol] = prices.assign(V=frame["Volume"])

    rates = pd.read_csv(f"{FRED}?id={RATE}&cosd={START}&coed={sessions[-1].date()}",
                        index_col=0, parse_dates=True, na_values=".")
    rate = rates[RATE].dropna()
    if rate.empty or rate.index.min() >= first or (sessions[-1] - rate.index.max()).days > 10:
        raise ValueError(f"FRED {RATE} does not cover the ETF history")
    adjusted[RATE] = pd.DataFrame({field: rate for field in "OHLC"}).assign(V=0)
    panel = pd.concat(adjusted, names=["symbol", "date"]).swaplevel().sort_index()
    temporary = DATA.with_suffix(".parquet.tmp")
    panel.to_parquet(temporary)
    temporary.replace(DATA)
    print(f"Yahoo ETF bars: {first.date()} to {sessions[-1].date()} "
          f"({len(common_sessions):,} sessions); FRED {RATE} through {rate.index.max().date()}.")
    return DATA


if __name__ == "__main__":
    fetch_data()
