"""Short-term stock mean reversion in an uptrend (S1).

1. Select point-in-time S&P 500 members above their 200-session SMA.
2. Require Wilder RSI(2) < 10; rank by the largest three-session decline.
3. Buy the next open, allocating 10% of equity; at most ten positions.
4. Sell explicitly at the close when C > SMA(5).
5. Also sell at the tenth held session's close, counting entry as session one.

Source: Connors and Alvarez, Short Term Trading Strategies That Work (2008).
The ranking, time cap and portfolio sizing are the batch brief's adaptation.
Shows PIT membership, SetupScore/MaxPositions and explicit close execution.
Adapt rsi_threshold/max_positions without changing the timing contract.
Supply a daily (date, symbol) O/H/L/C/V panel with pit_member; use FlexData
union-plus-membership, split/dividend-adjusted prices, and no delisting ffill.
Use membership_column='pit_member' so native exit indicators also work after
index removal. The reserved is_in_universe mask must describe bar availability.
"""
from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import STOCK_OPTIONS

ENGINE_OPTIONS = dict(STOCK_OPTIONS)


def create_strategy(symbols=None, *, rsi_threshold=10, max_positions=10):
    """Create ordinary entry orders; 10% is a fraction, not ten shares."""
    return AdvancedStrategy(
        name='StockMeanReversion', side='long', symbols=symbols,
        entry_setup=f'pit_member & (C > MA(C, 200)) & (RSI(2) < {rsi_threshold})',
        setup_score='-(C / C[3] - 1)',
        entry_time='next_open', exit_time='this_close',
        exit_rule='(C > MA(C, 5)) | (bars_held >= 9)',
        max_positions=max_positions, qty_type='percent', quantity=0.10, qty_price='fill_price',
    )
