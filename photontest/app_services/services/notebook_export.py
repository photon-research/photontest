"""Generate Python code snippets for reproducing analysis in notebooks."""
from typing import Optional
from ..domain.models import ResultModel


def generate_run_snippet(run_id: str, result: Optional[ResultModel] = None) -> str:
    """Generate Python code to load and analyze a run.
    
    Args:
        run_id: The run ID to load
        result: Optional ResultModel for additional context
    """
    snippet = f'''# PhotonTest Analysis - Run {run_id[:8]}
# Generated code snippet to reproduce this analysis in a notebook

from photontest.app_services.services.result_store import ResultStore
from photontest.app_services.services.analytics import (
    calculate_monthly_returns, calculate_symbol_performance,
    calculate_trade_statistics
)
import pandas as pd
import plotly.graph_objects as go

# Load the run
store = ResultStore()
result = store.load_result("{run_id}")

# Access key data
trades_df = pd.DataFrame(result.trades)
equity = result.equity_curves.get("Combined", [])
dates = result.equity_dates
metrics = result.portfolio_metrics

# Print summary
total_return_pct = metrics.get("TotalReturnPct")
if total_return_pct is None:
    total_return_pct = metrics.get("Total Return", metrics.get("TotalReturn", 0)) * 100
sharpe = metrics.get("Sharpe", metrics.get("Sharpe Ratio", 0))
max_dd = metrics.get("MaxDD", metrics.get("Max Drawdown", 0))
print(f"Total Return: {{float(total_return_pct):.2f}}%")
print(f"Sharpe: {{float(sharpe):.2f}}")
print(f"Max Drawdown: {{float(max_dd)*100:.2f}}%")
print(f"Total Trades: {{len(trades_df)}}")

# Quick equity chart
fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=equity, mode='lines', name='Equity'))
fig.update_layout(title="Equity Curve", xaxis_title="Date", yaxis_title="Equity")
fig.show()

# Trade statistics
stats = calculate_trade_statistics(result.trades)
print(f"\\nWin Rate: {{stats['win_rate']*100:.1f}}%")
print(f"Profit Factor: {{stats['profit_factor']:.2f}}")
print(f"Avg Win: ${{stats['avg_win']:.2f}}")
print(f"Avg Loss: ${{stats['avg_loss']:.2f}}")

# Symbol performance
symbol_perf = calculate_symbol_performance(result.trades)
print("\\nTop 10 Symbols by P&L:")
for row in (symbol_perf[:10] if symbol_perf else []):
    print(f"  {{row['symbol']}}: ${{row['total_pnl']:,.0f}} ({{row['trades']}} trades)")

# Monthly returns heatmap data
monthly = calculate_monthly_returns(result)
print("\\nMonthly Returns available in 'monthly' dict")

# Access trades DataFrame for custom analysis
print(f"\\nTrades DataFrame columns: {{list(trades_df.columns)}}")
# trades_df.groupby(trades_df.get('strategy', trades_df.get('strategy_name')))['pnl'].sum()  # P&L by strategy (if present)
# trades_df.groupby('symbol')['pnl'].sum().sort_values(ascending=False)  # P&L by symbol
'''
    return snippet


def generate_import_snippet(import_id: str, name: str = "") -> str:
    """Generate Python code to load and analyze an imported trade list."""
    snippet = f'''# PhotonTest Analysis - Imported Trades: {name or import_id[:8]}
# Generated code snippet for external trade analysis

from photontest.app_services.services.import_store import get_import_store
from photontest.app_services.services.trade_import import to_result_model
from photontest.app_services.services.analytics import (
    calculate_monthly_returns, calculate_symbol_performance,
    calculate_trade_statistics
)
import pandas as pd
import plotly.graph_objects as go

# Load the imported trade list
store = get_import_store()
imported = store.load("{import_id}")
result = to_result_model(imported)

# Access data
trades_df = pd.DataFrame(result.trades)
equity = result.equity_curves.get("Combined", [])
dates = result.equity_dates
metrics = result.portfolio_metrics

# Print summary
print(f"Source: {{imported.source_path}}")
print(f"Format: {{imported.format_detected}}")
print(f"Trades: {{imported.trade_count}}")
print(f"Strategies: {{', '.join(imported.strategies)}}")
print(f"\\nTotal P&L: ${{metrics.get('Total P&L', 0):,.2f}}")
print(f"Sharpe Ratio: {{metrics.get('Sharpe Ratio', 0):.2f}}")
print(f"Max Drawdown: {{metrics.get('Max Drawdown', 0)*100:.2f}}%")

# Equity chart
fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=equity, mode='lines', name='Equity'))
fig.update_layout(title="Equity Curve", xaxis_title="Date", yaxis_title="Equity")
fig.show()

# Strategy breakdown
by_strategy = trades_df.groupby('strategy').agg({{
    'pnl': ['sum', 'count', 'mean'],
}}).round(2)
print("\\nP&L by Strategy:")
print(by_strategy)

# Symbol performance
symbol_perf = calculate_symbol_performance(result.trades)
print(f"\\n{{len(symbol_perf)}} unique symbols traded")
'''
    return snippet


def generate_compare_snippet(run_id_a: str, run_id_b: str) -> str:
    """Generate Python code to compare two runs."""
    snippet = f'''# PhotonTest Comparison
# Run A: {run_id_a[:8]} vs Run B: {run_id_b[:8]}

from photontest.app_services.services.result_store import ResultStore
import pandas as pd
import plotly.graph_objects as go

store = ResultStore()
result_a = store.load_result("{run_id_a}")
result_b = store.load_result("{run_id_b}")

# Compare key metrics
metrics_compare = []
for key in ['Total Return', 'Sharpe Ratio', 'Max Drawdown', 'Win Rate', 'Profit Factor']:
    val_a = result_a.portfolio_metrics.get(key, 0)
    val_b = result_b.portfolio_metrics.get(key, 0)
    diff = val_b - val_a
    metrics_compare.append({{'Metric': key, 'Run A': val_a, 'Run B': val_b, 'Delta': diff}})

print(pd.DataFrame(metrics_compare).to_string(index=False))

# Overlay equity curves
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=result_a.equity_dates, 
    y=result_a.equity_curves.get("Combined", []),
    name="Run A"
))
fig.add_trace(go.Scatter(
    x=result_b.equity_dates,
    y=result_b.equity_curves.get("Combined", []),
    name="Run B"
))
fig.update_layout(title="Equity Comparison", xaxis_title="Date", yaxis_title="Equity")
fig.show()

# Trade count comparison
trades_a = pd.DataFrame(result_a.trades)
trades_b = pd.DataFrame(result_b.trades)
print(f"\\nTrades: {{len(trades_a)}} (A) vs {{len(trades_b)}} (B)")
'''
    return snippet


def generate_trades_snippet(run_id: str) -> str:
    """Generate Python code for detailed trade analysis."""
    snippet = f'''# PhotonTest Trade Analysis - Run {run_id[:8]}

from photontest.app_services.services.result_store import ResultStore
import pandas as pd
import plotly.express as px

store = ResultStore()
result = store.load_result("{run_id}")
trades = pd.DataFrame(result.trades)

# Convert dates
trades['entry_date'] = pd.to_datetime(trades['entry_date'])
trades['exit_date'] = pd.to_datetime(trades['exit_date'])

# Basic stats
print(f"Total trades: {{len(trades)}}")
print(f"Winners: {{(trades['pnl'] > 0).sum()}}")
print(f"Losers: {{(trades['pnl'] < 0).sum()}}")
print(f"Win rate: {{(trades['pnl'] > 0).mean()*100:.1f}}%")

# P&L distribution
fig = px.histogram(trades, x='pnl', nbins=50, title="P&L Distribution")
fig.show()

# By strategy
print("\\nBy Strategy:")
print(trades.groupby('strategy')['pnl'].agg(['sum', 'count', 'mean']).round(2))

# By symbol (top 10)
print("\\nTop 10 Symbols:")
print(trades.groupby('symbol')['pnl'].sum().sort_values(ascending=False).head(10))

# By month
trades['month'] = trades['exit_date'].dt.to_period('M')
monthly = trades.groupby('month')['pnl'].sum()
print("\\nMonthly P&L:")
print(monthly.tail(12))

# Trade duration analysis
if 'bars_held' in trades.columns:
    print(f"\\nAvg holding period: {{trades['bars_held'].mean():.1f}} bars")
    print(f"Max holding period: {{trades['bars_held'].max()}} bars")

# Filter examples
# long_trades = trades[trades['side'] == 'long']
# big_winners = trades[trades['pnl'] > trades['pnl'].quantile(0.9)]
# recent = trades[trades['exit_date'] > '2023-01-01']
'''
    return snippet
