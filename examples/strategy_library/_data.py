"""Shared calendar, data preparation, and execution helpers for examples."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from photontest.advanced_strategy import AdvancedStrategy
from photontest.tf_resolve import aggregate_to_timeframe

ETF_OPTIONS = {"fee_model": "price_impact", "slippage_bps": 1.0,
               "shared_cash": True, "account_model": "usd_cash_equities",
               "liquidate_on_end": False}

STOCK_OPTIONS = {
    'fee_model': 'commission', 'entry_fee_rate': 1.0, 'exit_fee_rate': 1.0,
    'open_slip_bps': 0.0, 'close_slip_bps': 0.0,
    'stop_slip_bps': 1.0, 'limit_slip_bps': 0.0,
    'use_available_bars': False, 'liquidate_on_end': True,
}


def sessions(dates, calendar="NYSE", period="M"):
    """Full boundary months, derived from the exchange calendar, never prices."""
    dates = pd.DatetimeIndex(dates)
    start = dates.min().to_period(period).start_time
    end = dates.max().to_period(period).end_time
    return mcal.get_calendar(calendar).valid_days(start, end).tz_localize(None)


def clock(dates, frequency="monthly", offset=0, calendar="NYSE"):
    """Last scheduled session of each period, optionally earlier by sessions."""
    periods = {"weekly": "W-FRI", "monthly": "M", "quarterly": "Q"}
    if frequency not in periods or offset < 0:
        raise ValueError("use weekly/monthly/quarterly and a nonnegative offset")
    schedule = sessions(dates, calendar, periods[frequency])
    groups = pd.Series(schedule, index=schedule).groupby(schedule.to_period(periods[frequency]))
    ends = groups.apply(lambda group: group.iloc[-1-offset] if len(group) > offset else pd.NaT)
    return pd.DatetimeIndex(dates).isin(ends.dropna())



def positive_close_panel(data, symbols):
    """Require synchronous positive closes; never fill missing asset history."""
    prices = data.loc[(slice(None), symbols), "C"].unstack("symbol").sort_index()
    prices = prices.loc[:, symbols]
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError("Each decision date requires a positive close for both assets")
    return prices

def target_strategy(name, symbols):
    return AdvancedStrategy(name=name, side="long", symbols=list(symbols),
        position_mode="target", entry_setup="", exit_rule="",
        qty_type="weight", quantity_expr="b2_target",
        entry_time="next_open", exit_time="next_open")


def target_frame(data, weights):
    """NaN between clocks holds quantity; zero at a clock exits a sleeve."""
    result = data.copy()
    result["b2_target"] = weights.stack(future_stack=True).reindex(result.index)
    return result


def close_panel(data, symbols):
    panel = data["C"].unstack("symbol").reindex(columns=symbols).sort_index()
    if panel.isna().any().any():
        raise ValueError("supply complete common-date adjusted bars for all required symbols")
    return panel


def run_example(module, symbols):
    """CLI: python -m <example> /path/to/user-bars.parquet [--symbol ES]."""
    import argparse
    import json
    from photontest.engine.run import run_backtest
    from photontest.metrics.reporting import calculate_metrics
    parser = argparse.ArgumentParser(description=module.__doc__)
    parser.add_argument("parquet", help="User-supplied (date,symbol) OHLCV parquet")
    parser.add_argument("--symbol", choices=symbols if len(symbols) <= 2 else None)
    args = parser.parse_args()
    data = pd.read_parquet(args.parquet)
    symbol = args.symbol or symbols[0]
    if symbol in ("ES", "NQ"):
        raise ValueError("continuous futures require a verified raw-price/roll input; see module docstring")
    if hasattr(module, "create_strategies"):
        strategies = module.create_strategies()
        prepared = module.prepare_data(data)
        options = dict(module.ENGINE_OPTIONS)
    else:
        strategies = [module.create_strategy(symbol)]
        prepared = module.prepare_data(data.loc[(slice(None), [symbol]), :])
        options = dict(ETF_OPTIONS)
    options["instrument_metadata_by_symbol"] = {
        s: {"price_currency": "USD", "point_value": 1.0}
        for s in prepared.index.get_level_values("symbol").unique()}
    results = run_backtest(strategies, prepared, initial_capital=1_000_000, options=options)
    account = results[-1] if isinstance(results, list) else results
    print(json.dumps(calculate_metrics(account), default=str, indent=2))


POINT_VALUE = {"SPY": 1.0, "QQQ": 1.0, "ES": 50.0, "NQ": 20.0}


def regular_sessions(data: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Keep complete RTH sessions; reject mixed-contract futures sessions.

    Input has (date, symbol), O/H/L/C/V, minute-start labels, and for futures
    a `contract` column from raw, include_contract=True FlexData reads.
    Callers checking a roll map can supply `roll_map_valid` (0/1) per bar;
    a mismatched session is skipped, including its next-day close signal.
    Naive timestamps mean New York time; aware timestamps are converted.
    Incomplete/half-day sessions are excluded as an explicit data-quality
    convention. It is not a predictor or an early-close trading recipe.
    """
    if symbol not in POINT_VALUE:
        raise ValueError(f"Expected one of {list(POINT_VALUE)}")
    if data.attrs.get("bar_label", "start") != "start":
        raise ValueError("Supply minute-start labels")
    frame = data.xs(symbol, level="symbol").copy().sort_index()
    dates = pd.DatetimeIndex(frame.index)
    dates = dates.tz_localize("America/New_York") if dates.tz is None else dates.tz_convert("America/New_York")
    frame.index = dates
    if not dates.is_unique:
        raise ValueError("Duplicate minute bars")
    minute = dates.hour * 60 + dates.minute
    frame = frame.loc[(minute >= 570) & (minute < 960)]
    groups = frame.groupby(frame.index.normalize())
    complete = groups.size().eq(390)
    # Count alone is insufficient when the labels contain seconds or gaps.
    aligned = groups.apply(lambda g: bool((g.index.second == 0).all() and (g.index.microsecond == 0).all()))
    keep = complete & aligned
    price = frame[["O", "H", "L", "C"]]
    valid_bar = (np.isfinite(price).all(axis=1) & price.gt(0).all(axis=1)
                 & frame.H.ge(frame[["O", "C"]].max(axis=1))
                 & frame.L.le(frame[["O", "C"]].min(axis=1))
                 & frame.H.ge(frame.L) & np.isfinite(frame.V) & frame.V.ge(0))
    valid_session = valid_bar.groupby(frame.index.normalize()).all()
    invalid_prices = int((~valid_session).sum())
    keep &= valid_session
    mixed = 0
    roll_mismatch = 0
    if symbol in ("ES", "NQ"):
        if "contract" not in frame:
            raise ValueError("Raw futures require dated-contract identity")
        identity = groups["contract"].agg(lambda x: x.notna().all() and x.nunique() == 1)
        mixed = int((~identity).sum())
        keep &= identity
        if "roll_map_valid" in frame:
            roll_valid = groups["roll_map_valid"].agg(lambda x: x.notna().all() and x.gt(0).all())
            roll_mismatch = int((~roll_valid).sum())
            keep &= roll_valid
    rejected = int((~keep).sum())
    previous_close = groups["C"].last().shift(1).where(keep.shift(1, fill_value=False))
    if symbol in ("ES", "NQ"):
        contract = groups["contract"].first()
        previous_close = previous_close.where(contract.eq(contract.shift(1)))
    frame["previous_session_close"] = frame.index.normalize().map(previous_close).to_numpy()
    frame = frame.loc[frame.index.normalize().isin(keep.index[keep])].copy()
    if frame.empty:
        raise ValueError("No complete, single-contract RTH sessions")
    frame["session_minute"] = frame.index.hour * 60 + frame.index.minute - 570
    frame["flat_at_close"] = (frame["session_minute"] == 389).astype(float)
    frame["symbol"] = symbol
    frame.index.name = "date"
    frame = frame.reset_index().set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1m", bar_label="start", timezone="America/New_York",
                       rejected_sessions=rejected, mixed_contract_sessions=mixed,
                       invalid_price_sessions=invalid_prices, roll_map_mismatch_sessions=roll_mismatch)
    return frame


def aggregate_minutes(data: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """PhotonTest's session-anchored aggregation; labels remain period starts."""
    dates = pd.DatetimeIndex(data.index.get_level_values("date").unique())
    ids = pd.factorize(dates.normalize())[0]
    return aggregate_to_timeframe(data, minutes, ids, 1)

def futures_commission(symbol: str) -> str | None:
    """Dollar half-spread plus $1.50 per contract/side, using raw notional.

    Active-window p75 half ticks: ES 0.5, NQ 1.0; tick=0.25. The guide's
    near-close window overrides these: ES 0.5, NQ 1.5 half ticks. That row
    provides a median (not p75) near-close estimate, disclosed in reports.
    Dollar spread is booked as commission rather than moving fill prices.
    """
    if symbol == "ES":
        return "Shares * (1.5 + 0.5 * 0.25 * 50)"
    if symbol == "NQ":
        # Stop, limit and NextOpen fills read the bar before the fill, so minute 374 prices a fill at 15:45.
        return "Shares * (1.5 + if(session_minute >= 374, 1.5, 1) * 0.25 * 20)"
    return None


def engine_options(symbol: str, *, leverage: float = 1.0) -> dict:
    futures = symbol in ("ES", "NQ")
    return {"timeframe": "1m", "bars_per_session": 390, "bar_label": "start",
            "timezone": "America/New_York", "selector_mode": "realtest",
            "point_value": POINT_VALUE[symbol], "qty_round_step": 1.0,
            "fee_model": "commission", "shared_cash": True,
            "enable_leverage": leverage > 1, "max_leverage": leverage,
            "exposure_mode": "weight", "max_gross_exposure": leverage,
            "open_slip_bps": 0.0 if futures else 1.0,
            "close_slip_bps": 0.0 if futures else 1.0,
            "stop_slip_bps": 0.0 if futures else 2.0,
            "limit_slip_bps": 0.0 if futures else 1.0}


def crypto_engine_options(symbols: list[str]) -> dict:
    """Explicit USDT linear-perp economics; continuous fractional example lots."""
    return {
        "account_model": "usdt_crypto_linear_perp", "asset_class": "crypto_linear_perp",
        "calendar": "24/7", "timeframe": "1d",
        "instrument_metadata_by_symbol": {
            s: {"price_currency": "USDT", "point_value": 1.0} for s in symbols
        },
        "shared_cash": True, "return_portfolio": True,
        "exposure_mode": "weight",
        "max_gross_exposure": 1.0, "max_net_exposure": 1.0,
        "max_symbol_exposure": 0.50, "enable_leverage": False,
        "qty_lot_size": 1e-8, "fee_model": "commission",
        "entry_fee_rate": 4.5, "exit_fee_rate": 4.5, "slippage_bps": 1.0,
        "accrue_funding": True, "liquidate_on_end": True,
    }


def load_crypto_market_data(symbols: list[str], start: str, end: str,
                     *, truncate_missing_funding: bool = False) -> pd.DataFrame:
    """Read OHLCV via PhotonTest's offline FlexData adapter and join daily funding.

    Funding is summed on UTC date with min_count=1. Validate every observed price
    row so missing history cannot silently look free. Funding timestamp coverage
    and the daily closing-notional approximation must be audited in research.
    The crypto momentum example requests truncation at the first missing funding or price day;
    read from the common history origin so a later window cannot resurrect a tail.
    """
    import photondata as fd
    from photontest.data import load_flexdata

    data = load_flexdata(symbols, start=start, end=end, market="crypto", timeframe="1d",
                         realtime=False, sync=False)
    parts = []
    exclusions = []
    for symbol in symbols:
        if symbol not in data.index.get_level_values("symbol"):
            continue  # future listings outside this period have no price rows
        # FlexData end dates are midnight-inclusive: read the whole last UTC day.
        stop = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
        bars = data.xs(symbol, level="symbol").copy()
        if not truncate_missing_funding:
            gaps = pd.date_range(bars.index.min(), pd.Timestamp(end).normalize()).difference(bars.index)
            if len(gaps):
                raise ValueError(f"Missing daily prices for {symbol}: {len(gaps)} days, first {gaps[0]}")
        rates = fd.crypto_funding(symbol, start=start, end=stop - pd.Timedelta(nanoseconds=1))
        rates = rates.loc[rates.index < stop]
        daily = rates["funding_rate"].groupby(pd.to_datetime(rates.index).normalize()).sum(min_count=1)
        bars["funding_rate"] = daily.reindex(bars.index)
        missing = bars.index[~np.isfinite(bars.funding_rate)]
        if len(missing) and not truncate_missing_funding:
            raise ValueError(f"Missing daily funding for {symbol}: {len(missing)} bars, first {missing[0]}")
        if truncate_missing_funding:
            price_gaps = pd.date_range(bars.index.min(), bars.index.max()).difference(bars.index)
            cutoffs = list(missing) + list(price_gaps)
            if cutoffs:
                # Keep one complete funded prefix; never resurrect after a gap.
                # Endpoint settlement is a research proxy, not a venue fill.
                cutoff = min(cutoffs)
                exclusions.append({"symbol": symbol, "cutoff": str(cutoff.date()),
                                   "reason": "funding" if cutoff in missing else "price_gap",
                                   "missing_funding_rows": len(missing),
                                   "excluded_rows": int((bars.index >= cutoff).sum())})
                bars = bars.loc[bars.index < cutoff]
                if bars.empty:
                    continue
        bars["symbol"] = symbol
        parts.append(bars.reset_index(names="date").set_index(["date", "symbol"]))
    if not parts:
        raise ValueError("No offline Binance USD-M bars in the requested period")
    result = pd.concat(parts).sort_index()
    result.attrs["funding_exclusions"] = exclusions
    return result
