"""Load once, compare two strategies, inspect results. Synthetic demonstration only.

Run from the repository: .venv/bin/python examples/native_daily_compare.py
Add --plot to display the equity curves. No provider or broker is contacted.
"""
# %% Imports and one shared dataset
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.shared_cache import SharedDataCache
from photontest.result_helpers import summary, trades_frame
from photontest.examples.research_journey import demo_data

data = demo_data()
dates = data.index.get_level_values('date').unique()
cache = SharedDataCache.from_df(data)

# %% Change one parameter and reuse the cache
results = {}
for holding_bars in (3, 8):
    strategy = AdvancedStrategy(
        name=f'Hold{holding_bars}', side='long',
        entry_setup='C > MA(C,3)',
        exit_rule=f'bars_held >= {holding_bars}',
        max_positions=3, qty_type='percent', quantity=0.2,
    )
    # Signal at the completed bar; default next-open execution. 0.2 means 20%.
    # Entry/exit fee rates use basis points: 1 bp per side is a demo assumption.
    results[strategy.name] = run_backtest(strategy, cache, initial_capital=100_000,
        options={'fee_model': 'commission', 'entry_fee_rate': 1, 'exit_fee_rate': 1})

# %% Metrics, trades and comparable equity curves
print('SYNTHETIC DEMONSTRATION: not market or strategy evidence')
for name, result in results.items():
    print(f'\n{name}\n{summary(result)}')
print('\nFirst trades of Hold3:')
print(trades_frame(results['Hold3']).head(3).to_string(index=False))
equity = pd.DataFrame({name: result['equity_curve'] for name, result in results.items()}, index=dates)
print('\nEnding equity:\n', equity.iloc[-1].to_string())
if '--plot' in sys.argv:
    import plotly.express as px
    px.line(equity, title='Synthetic example: two holding periods, same data and costs',
            labels={'value': 'Equity', 'index': 'Date', 'variable': 'Variant'}).show()
