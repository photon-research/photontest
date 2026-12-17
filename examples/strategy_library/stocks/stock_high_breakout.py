"""52-week closing-high breakout with an ATR close trailing stop (S3).

1. Current PIT S&P 500 members must close above the previous 252-session high.
2. Their 200-session SMA must exceed its value twenty sessions earlier.
3. Rank by 20-session mean dollar volume; buy at the next open.
4. Allocate 10% of equity per entry with at most ten positions.
5. Exit next open after C < highest close since entry - 3 * ATR(20).

Source: George and Hwang (2004), doi:10.1111/j.1540-6261.2004.00695.x.
The paper studies nearness to the 52-week high; the breakout, trend gate and
ATR exit are the batch brief's teaching adaptation, not its published strategy.
Shows PIT membership, ranking, ATR and the maintained close watermark.
Adapt atr_multiple/max_positions. The trailing threshold is tested at the
close and submits a market order for next open: it is not an intraday stop.
Supply daily split/dividend-adjusted union bars plus pit_member.
"""
from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import STOCK_OPTIONS

ENGINE_OPTIONS = dict(STOCK_OPTIONS)


def create_strategy(symbols=None, *, atr_multiple=3.0, max_positions=10):
    """Keep the watermark in position state; do not use a rolling-high proxy."""
    return AdvancedStrategy(
        name='StockHighBreakout', side='long', symbols=symbols,
        entry_setup='pit_member & (C > HHV(C, 252)[1]) & (MA(C, 200) > MA(C, 200)[20])',
        setup_score='MA(C * V, 20)',
        exit_rule=f'C < close_high_since_entry - {atr_multiple} * ATR(20)',
        entry_time='next_open', exit_time='next_open',
        max_positions=max_positions, qty_type='percent', quantity=0.10, qty_price='fill_price',
    )
