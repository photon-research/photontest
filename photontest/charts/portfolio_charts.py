"""
Portfolio comparison and analysis charts
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from .core import ChartEngine, ChartTheme

class PortfolioChart(ChartEngine):
    """Portfolio comparison and analysis charts"""
    
    def create(self, portfolio_results: List[Dict], portfolio_metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create portfolio comparison chart
        
        Args:
            portfolio_results: List of strategy results
            portfolio_metrics: Portfolio-level metrics (optional)
            **kwargs: Additional chart options
        
        Returns:
            Plotly figure with portfolio analysis
        """
        if not portfolio_results:
            return self._create_empty_chart("No portfolio results provided")
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Strategy Returns', 'Strategy Sharpe Ratios', 
                          'Combined Equity Curves', 'Correlation Matrix']
        )
        
        strategy_names = []
        returns = []
        sharpes = []
        return_series: Dict[str, np.ndarray] = {}
        
        # Process each strategy
        for results in portfolio_results:
            data = self.prepare_data(results)
            if self.validate_data(data):
                strategy_names.append(data['strategy_name'])
                
                # Get metrics
                metrics = data['metrics']
                returns.append(metrics.get('ROR', 0) * 100)
                sharpes.append(metrics.get('Sharpe', 0))
                calc = data.get("calculator")
                if calc is not None and hasattr(calc, "returns"):
                    try:
                        rs = np.asarray(calc.returns, dtype=float)
                        rs = rs[np.isfinite(rs)]
                        if rs.size > 1:
                            return_series[data['strategy_name']] = rs
                    except Exception:
                        pass
        
        if not strategy_names:
            return self._create_empty_chart("No valid strategy data found")
        
        # Strategy returns comparison
        fig.add_trace(
            go.Bar(x=strategy_names, y=returns, name='Returns (%)',
                   marker_color=self.theme.primary_color),
            row=1, col=1
        )
        
        # Strategy Sharpe ratios
        fig.add_trace(
            go.Bar(x=strategy_names, y=sharpes, name='Sharpe Ratios',
                   marker_color=self.theme.success_color),
            row=1, col=2
        )
        
        # Combined equity curves
        colors = px.colors.qualitative.Set1
        for i, results in enumerate(portfolio_results):
            data = self.prepare_data(results)
            if self.validate_data(data):
                equity_curve = np.asarray(data['equity_curve'], dtype=float)
                if equity_curve.size < 2 or (not np.isfinite(equity_curve[0])) or equity_curve[0] == 0:
                    continue
                normalized_equity = equity_curve / equity_curve[0] * 100000.0
                
                fig.add_trace(
                    go.Scatter(
                        x=list(range(len(normalized_equity))),
                        y=normalized_equity,
                        mode='lines',
                        name=data['strategy_name'],
                        line=dict(color=colors[i % len(colors)], width=2)
                    ),
                    row=2, col=1
                )

        # Correlation matrix (simple, based on aligned return series)
        if len(return_series) >= 2:
            names = list(return_series.keys())
            min_len = min(len(return_series[n]) for n in names)
            if min_len >= 2:
                mat = np.vstack([return_series[n][-min_len:] for n in names])
                corr = np.corrcoef(mat)
                corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
                fig.add_trace(
                    go.Heatmap(
                        z=corr,
                        x=names,
                        y=names,
                        zmin=-1.0,
                        zmax=1.0,
                        colorscale="RdBu",
                        reversescale=True,
                        showscale=True,
                        colorbar=dict(title="Corr", x=1.02),
                    ),
                    row=2, col=2,
                )
        
        fig.update_layout(
            title='Portfolio Analysis',
            height=700,
            showlegend=True
        )
        
        self.add_watermark(fig)
        return fig
    
    def _create_empty_chart(self, message: str) -> go.Figure:
        """Create empty chart with message"""
        fig = self.create_figure(title='Portfolio Analysis')
        fig.add_annotation(
            text=message,
            xref='paper', yref='paper',
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        return fig
