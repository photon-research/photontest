"""
Comprehensive performance dashboard
"""
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from .core import ChartEngine, ChartTheme

class PerformanceDashboard(ChartEngine):
    """Comprehensive performance dashboard combining multiple charts"""
    
    def create(self, results: Dict[str, Any], metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create comprehensive performance dashboard
        
        Args:
            results: Backtest results from any PhotonTest engine
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional chart options
        
        Returns:
            Plotly figure with comprehensive dashboard
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data):
            return self._create_empty_chart("Insufficient data for dashboard")
        
        # Create comprehensive dashboard layout
        fig = make_subplots(
            rows=3, cols=2,
            row_heights=[0.4, 0.3, 0.3],
            subplot_titles=['Equity Curve & Drawdown', 'Returns Distribution', 
                          'Trade P&L', 'Rolling Metrics',
                          'Risk Metrics', 'Performance Summary'],
            specs=[[{"secondary_y": True}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        equity_curve = np.array(data['equity_curve'])
        dates = self.create_date_axis(len(equity_curve), kwargs.get('start_date'), dates=data.get('dates'))
        
        # Equity curve
        fig.add_trace(
            go.Scatter(
                x=dates, y=equity_curve,
                mode='lines', name='Equity',
                line=dict(color=self.theme.equity_color, width=2)
            ),
            row=1, col=1
        )
        
        # Drawdown on secondary y-axis
        peak = np.maximum.accumulate(equity_curve)
        with np.errstate(divide='ignore', invalid='ignore'):
            drawdown = (equity_curve - peak) / peak * 100.0
        drawdown = np.nan_to_num(drawdown, nan=0.0, posinf=0.0, neginf=0.0)
        
        fig.add_trace(
            go.Scatter(
                x=dates, y=drawdown,
                mode='lines', name='Drawdown',
                line=dict(color=self.theme.drawdown_color, width=1),
                fill='tozeroy',
                yaxis='y2'
            ),
            row=1, col=1, secondary_y=True
        )
        
        # Returns distribution
        if data['calculator'] and len(data['calculator'].returns) > 0:
            returns = data['calculator'].returns * 100
            fig.add_trace(
                go.Histogram(
                    x=returns, nbinsx=30, name='Returns',
                    marker_color=self.theme.returns_color, opacity=0.7
                ),
                row=1, col=2
            )
        
        # Trade P&L
        if data['trades']:
            trades_df = pd.DataFrame(data['trades'])
            if 'pnl' in trades_df.columns:
                fig.add_trace(
                    go.Bar(
                        x=list(range(1, len(trades_df) + 1)),
                        y=trades_df['pnl'],
                        name='Trade P&L',
                        marker_color=[self.theme.success_color if pnl > 0 else self.theme.danger_color 
                                    for pnl in trades_df['pnl']]
                    ),
                    row=2, col=1
                )
        
        # Key metrics summary
        if data['metrics']:
            metrics_data = data['metrics']
            key_metrics = ['ROR', 'Sharpe', 'MaxDD', 'PctWins']
            values = [metrics_data.get(metric, 0) for metric in key_metrics]
            
            fig.add_trace(
                go.Bar(
                    x=key_metrics, y=values, name='Key Metrics',
                    marker_color=self.theme.primary_color
                ),
                row=3, col=1
            )
        
        fig.update_layout(
            title=f'Performance Dashboard - {data["strategy_name"]}',
            height=self.theme.dashboard_height,
            showlegend=True
        )
        
        self.add_watermark(fig)
        return fig
    
    def _create_empty_chart(self, message: str) -> go.Figure:
        """Create empty chart with message"""
        fig = self.create_figure(title='Performance Dashboard')
        fig.add_annotation(
            text=message,
            xref='paper', yref='paper',
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        return fig
