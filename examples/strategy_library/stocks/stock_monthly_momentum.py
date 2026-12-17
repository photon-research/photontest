"""Monthly stock momentum with a SPY regime filter (S2).

1. At each last monthly close, rank current PIT S&P 500 members by 12-1 return.
2. Score = previous month-end close / close twelve month-ends ago - 1.
3. Enter only if SPY's signal close > its 200-session SMA; otherwise hold cash.
4. Sell every holding at the next open after month-end, then buy the top ten.
5. Each new position uses 1/N of equity; no entry between monthly signals.

Source: Jegadeesh and Titman (1993), doi:10.1111/j.1540-6261.1993.tb04702.x.
This is a long-only teaching adaptation; the SPY filter, skip-month and sizing
come from the batch brief, not an exact replication of the paper's portfolios.
Shows a monthly clock, PIT membership, ranking and an Extern symbol regime.
Adapt lookback_months in prepare_data and n_held in create_strategy.
Supply split/dividend-adjusted daily union bars, a membership column and SPY;
call prepare_data before run_backtest. Calendar months, not 21-bar proxies.
Use membership_column='pit_member'; exclude SPY from that stock membership.
The reserved is_in_universe mask must describe bar availability, preserving
SPY indicators and held-position exits when a stock leaves the index.
"""
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import STOCK_OPTIONS

ENGINE_OPTIONS = {**STOCK_OPTIONS, 'block_same_bar_reentry': False}


def prepare_data(data, *, lookback_months=12):
    """Add a causal calendar-month score without filling absent daily bars."""
    if lookback_months < 2:
        raise ValueError('lookback_months must be at least two (one month is skipped)')
    closes = data['C'].unstack('symbol').sort_index()
    monthly = closes.resample('ME').last()
    scores = monthly.shift(1) / monthly.shift(lookback_months) - 1
    scores.index = scores.index.to_period('M')
    daily = scores.reindex(closes.index.to_period('M'))
    daily.index = closes.index
    result = data.copy()
    result['momentum_12_1'] = daily.stack(future_stack=True).reindex(data.index)
    # Extern prepares MA with partial history; explicitly require 200 SPY bars.
    result['spy_ready'] = False
    spy_rows = result.index.get_level_values('symbol') == 'SPY'
    ready = closes['SPY'].notna().rolling(200, min_periods=200).sum().eq(200)
    result.loc[spy_rows, 'spy_ready'] = ready.reindex(result.loc[spy_rows].index.get_level_values('date')).to_numpy()
    return result


def create_strategy(symbols=None, *, n_held=10):
    """Exit and rank anew each month; use ordinary orders, not target weights."""
    return AdvancedStrategy(
        name='StockMonthlyMomentum', side='long', symbols=symbols,
        entry_setup='pit_member & EndOfMonth & (momentum_12_1 > -1) & Extern($SPY, spy_ready & (C > MA(C, 200)))',
        setup_score='momentum_12_1', exit_rule='EndOfMonth',
        entry_time='next_open', exit_time='next_open',
        max_positions=n_held, qty_type='percent', quantity=1 / n_held, qty_price='fill_price',
    )
