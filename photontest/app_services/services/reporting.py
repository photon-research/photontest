"""Reporting and export services."""
from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Optional

from ..domain.models import ResultModel, RunRecord
from ..domain.settings import ALL_METRICS, format_metric_value, get_metric_color_hint
from .analytics import (
    calculate_monthly_returns,
    calculate_symbol_performance,
    calculate_trade_statistics,
)


def export_metrics_csv(result: ResultModel) -> bytes:
    """Export portfolio metrics to CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Metric", "Value"])
    for k, v in sorted(result.portfolio_metrics.items()):
        writer.writerow([k, v])
    return output.getvalue().encode('utf-8')

def export_trades_csv(result: ResultModel) -> bytes:
    """Export all trades to CSV."""
    if not result.trades:
        return b"No trades"
    
    output = io.StringIO()
    keys = sorted({k for t in result.trades for k in (t or {}).keys()})
    writer = csv.DictWriter(output, fieldnames=keys)
    writer.writeheader()
    writer.writerows(result.trades)
    return output.getvalue().encode('utf-8')

def generate_html_report(
    result: ResultModel,
    record: Optional[RunRecord] = None,
    include_charts: bool = True
) -> str:
    """Generate comprehensive HTML report.
    
    Args:
        result: ResultModel with all data
        record: Optional RunRecord for metadata
        include_charts: Retained for API compatibility.
    
    Returns:
        HTML string
    """
    # Calculate all metrics
    trade_stats = calculate_trade_statistics(result.trades)
    monthly_rets = calculate_monthly_returns(result)
    symbol_perf = calculate_symbol_performance(result.trades)
    
    # Build HTML
    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Backtest Report - {record.spec.portfolio_name if record else result.run_id}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a1a; color: #e0e0e0; padding: 40px; line-height: 1.6;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        h1 {{ color: #fff; font-size: 2rem; margin-bottom: 8px; }}
        h2 {{ color: #90caf9; font-size: 1.3rem; margin: 24px 0 12px 0; border-bottom: 1px solid #333; padding-bottom: 8px; }}
        h3 {{ color: #a5d6a7; font-size: 1rem; margin: 16px 0 8px 0; }}
        .subtitle {{ color: #888; font-size: 0.9rem; margin-bottom: 24px; }}
        .card {{ background: #252525; border-radius: 8px; padding: 20px; margin-bottom: 16px; }}
        .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 12px; }}
        .metric {{ background: #2d2d2d; border-radius: 6px; padding: 12px; text-align: center; }}
        .metric-value {{ font-size: 1.4rem; font-weight: 600; color: #fff; }}
        .metric-value.positive {{ color: #81c784; }}
        .metric-value.negative {{ color: #e57373; }}
        .metric-label {{ font-size: 0.75rem; color: #888; text-transform: uppercase; margin-top: 4px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
        th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #333; }}
        th {{ background: #2d2d2d; color: #90caf9; font-weight: 500; }}
        tr:hover {{ background: #2a2a2a; }}
        .monthly-grid {{ display: grid; grid-template-columns: repeat(13, 1fr); gap: 4px; font-size: 0.75rem; }}
        .monthly-cell {{ padding: 8px 4px; text-align: center; border-radius: 4px; }}
        .monthly-header {{ background: #2d2d2d; color: #888; }}
        .monthly-positive {{ background: rgba(129, 199, 132, 0.3); color: #81c784; }}
        .monthly-negative {{ background: rgba(229, 115, 115, 0.3); color: #e57373; }}
        .monthly-neutral {{ background: #2d2d2d; color: #888; }}
        .footer {{ margin-top: 40px; padding-top: 20px; border-top: 1px solid #333; color: #666; font-size: 0.8rem; text-align: center; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{record.spec.portfolio_name if record else 'Backtest Report'}</h1>
        <p class="subtitle">
            Run ID: {result.run_id[:12]} | 
            {record.spec.start_date if record else ''} → {record.spec.end_date if record else ''} |
            Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
        </p>
"""
    
    # Key Metrics Section - use centralized formatting
    html += """
        <h2>Key Metrics</h2>
        <div class="card">
            <div class="metrics-grid">
"""
    pm = result.portfolio_metrics
    key_metric_keys = [
        "CAGR", "Sharpe", "Sortino", "MaxDD", "Volatility", "MAR",
        "Calmar", "Trades", "PctWins", "ProfitFactor", "Expectancy", "TharpSQN"
    ]
    
    for key in key_metric_keys:
        value = pm.get(key)
        meta = ALL_METRICS.get(key, {"label": key})
        label = meta.get("label", key)
        display = format_metric_value(key, value)
        if display == "-":
            display = "n/a"
        color_hint = get_metric_color_hint(key, value)
        css_class = color_hint if color_hint != "neutral" else ""
        
        html += f"""
                <div class="metric">
                    <div class="metric-value {css_class}">{display}</div>
                    <div class="metric-label">{label}</div>
                </div>
"""
    
    html += """
            </div>
        </div>
"""
    
    # Risk Metrics Section - use centralized formatting
    html += """
        <h2>Risk Metrics</h2>
        <div class="card">
            <div class="metrics-grid">
"""
    risk_metric_keys = [
        "VaR99", "UlcerIndex", "RorToUlcerIndex", "Skew", 
        "KRatio", "R2", "InformationRatio", "BurkeRatio"
    ]
    
    for key in risk_metric_keys:
        value = pm.get(key)
        meta = ALL_METRICS.get(key, {"label": key})
        label = meta.get("label", key)
        display = format_metric_value(key, value)
        if display == "-":
            display = "n/a"
        color_hint = get_metric_color_hint(key, value)
        css_class = color_hint if color_hint != "neutral" else ""
        
        html += f"""
                <div class="metric">
                    <div class="metric-value {css_class}">{display}</div>
                    <div class="metric-label">{label}</div>
                </div>
"""
    
    html += """
            </div>
        </div>
"""
    
    # Monthly Returns Heatmap
    if monthly_rets:
        html += """
        <h2>Monthly Returns</h2>
        <div class="card">
            <div class="monthly-grid">
                <div class="monthly-cell monthly-header">Year</div>
"""
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        for m in months:
            html += f'<div class="monthly-cell monthly-header">{m}</div>\n'
        
        for year in sorted(monthly_rets.keys()):
            html += f'<div class="monthly-cell monthly-header">{year}</div>\n'
            for m in months:
                val = monthly_rets[year].get(m)
                if val is not None:
                    pct = val * 100
                    css = "monthly-positive" if pct > 0 else "monthly-negative" if pct < 0 else "monthly-neutral"
                    html += f'<div class="monthly-cell {css}">{pct:.1f}%</div>\n'
                else:
                    html += '<div class="monthly-cell monthly-neutral">-</div>\n'
        
        html += """
            </div>
        </div>
"""
    
    # Trade Statistics
    html += """
        <h2>Trade Statistics</h2>
        <div class="card">
            <table>
                <tr><th>Statistic</th><th>Value</th></tr>
"""
    trade_items = [
        ("Total Trades", trade_stats["total_trades"]),
        ("Winners", trade_stats["winners"]),
        ("Losers", trade_stats["losers"]),
        ("Win Rate", f"{trade_stats['win_rate']*100:.1f}%"),
        ("Avg Win", f"${trade_stats['avg_win']:,.0f}"),
        ("Avg Loss", f"${trade_stats['avg_loss']:,.0f}"),
        ("Max Win", f"${trade_stats['max_win']:,.0f}"),
        ("Max Loss", f"${trade_stats['max_loss']:,.0f}"),
        ("Profit Factor", f"{trade_stats['profit_factor']:.2f}"),
        ("Expectancy", f"${trade_stats['expectancy']:,.0f}"),
        ("Avg Bars Held", f"{trade_stats['avg_bars_held']:.1f}"),
        ("Max Consec Wins", trade_stats["max_consecutive_wins"]),
        ("Max Consec Losses", trade_stats["max_consecutive_losses"]),
    ]
    
    for label, value in trade_items:
        html += f"<tr><td>{label}</td><td>{value}</td></tr>\n"
    
    html += """
            </table>
        </div>
"""
    
    # Top Symbols
    if symbol_perf:
        html += """
        <h2>Top Symbols</h2>
        <div class="card">
            <table>
                <tr><th>Symbol</th><th>Trades</th><th>P&L</th><th>Win Rate</th><th>Contribution</th></tr>
"""
        for s in symbol_perf[:15]:
            pnl_class = "positive" if s["total_pnl"] > 0 else "negative"
            html += f"""
                <tr>
                    <td>{s['symbol']}</td>
                    <td>{s['trades']}</td>
                    <td class="{pnl_class}">${s['total_pnl']:,.0f}</td>
                    <td>{s['win_rate']*100:.1f}%</td>
                    <td>{s['contribution']*100:.1f}%</td>
                </tr>
"""
        html += """
            </table>
        </div>
"""
    
    # Footer
    html += f"""
        <div class="footer">
            Generated by PhotonTest GUI | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>
"""
    
    return html
