"""
Drawdown analysis and underwater charts
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from .core import ChartEngine, ChartTheme

class DrawdownChart(ChartEngine):
    """Drawdown analysis and underwater charts"""
    
    def create(self, results: Dict[str, Any], metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create comprehensive drawdown analysis chart
        
        Args:
            results: Backtest results from any PhotonTest engine
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional chart options
        
        Returns:
            Plotly figure with drawdown analysis
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data):
            return self._create_empty_chart("Insufficient data for drawdown analysis")
        
        equity_curve = np.array(data['equity_curve'])
        dates = self.create_date_axis(len(equity_curve), kwargs.get('start_date'), dates=data.get('dates'))
        
        # Calculate drawdown series
        peak = np.maximum.accumulate(equity_curve)
        with np.errstate(divide='ignore', invalid='ignore'):
            drawdown = (equity_curve - peak) / peak * 100.0
        drawdown = np.nan_to_num(drawdown, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Create figure with subplots using default chart styling
        fig = self.create_subplots(
            rows=3,
            cols=1,
            row_heights=[0.4, 0.3, 0.3],
            subplot_titles=['Equity Curve with Peaks', 'Underwater Chart', 'Drawdown Statistics'],
            vertical_spacing=0.08,
            shared_xaxes=True
        )
        
        # Top plot: Equity curve with peaks
        fig.add_trace(
            go.Scatter(
                x=dates, y=equity_curve,
                mode='lines', name='Equity',
                line=dict(color=self.theme.equity_color, width=2),
                hovertemplate='Date: %{x}<br>Equity: %{y:$,.0f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=dates, y=peak,
                mode='lines', name='Peak',
                line=dict(color=self.theme.success_color, width=1, dash='dot'),
                hovertemplate='Date: %{x}<br>Peak: %{y:$,.0f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Middle plot: Underwater chart (drawdown)
        fig.add_trace(
            go.Scatter(
                x=dates, y=drawdown,
                mode='lines', name='Drawdown',
                fill='tozeroy',
                line=dict(color=self.theme.drawdown_color, width=1),
                fillcolor=f'rgba({",".join(map(str, self._hex_to_rgb(self.theme.drawdown_color)))}, 0.4)',
                hovertemplate='Date: %{x}<br>Drawdown: %{y:.2f}%<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Bottom plot: Drawdown duration analysis
        self._add_drawdown_duration_analysis(fig, drawdown, dates)
        
        # Add drawdown statistics annotations
        self._add_drawdown_stats(fig, drawdown, data['metrics'])
        
        fig.update_layout(
            title=f'Drawdown Analysis - {data["strategy_name"]}',
            showlegend=True,
            hovermode='x unified'
        )
        
        # Update axes
        fig.update_yaxes(title_text='Portfolio Value ($)', row=1, col=1, tickformat='$,.0f')
        # Drawdown values are already in percentage units (e.g. -27.5 means
        # -27.5%), so use a numeric formatter rather than percentage to avoid
        # double-scaling on the axis.
        fig.update_yaxes(title_text='Drawdown (%)', row=2, col=1, tickformat='.1f')
        fig.update_yaxes(title_text='Duration (Days)', row=3, col=1)
        fig.update_xaxes(title_text='Date', row=3, col=1)
        
        self.add_watermark(fig)
        return fig
    
    def create_underwater_chart(self, results: Dict[str, Any], 
                               metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create focused underwater chart showing drawdown periods
        
        Args:
            results: Backtest results
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options
        
        Returns:
            Plotly figure with underwater chart
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data):
            return self._create_empty_chart("Insufficient data for underwater chart")
        
        equity_curve = np.array(data['equity_curve'])
        dates = self.create_date_axis(len(equity_curve), kwargs.get('start_date'), dates=data.get('dates'))
        
        # Calculate drawdown
        peak = np.maximum.accumulate(equity_curve)
        with np.errstate(divide='ignore', invalid='ignore'):
            drawdown = (equity_curve - peak) / peak * 100.0
        drawdown = np.nan_to_num(drawdown, nan=0.0, posinf=0.0, neginf=0.0)
        
        fig = self.create_figure(
            title=f'Underwater Chart - {data["strategy_name"]}',
            height=400
        )
        
        # Main underwater area
        fig.add_trace(
            go.Scatter(
                x=dates, y=drawdown,
                mode='lines',
                fill='tozeroy',
                name='Drawdown',
                line=dict(color=self.theme.drawdown_color, width=1),
                fillcolor=f'rgba({",".join(map(str, self._hex_to_rgb(self.theme.drawdown_color)))}, 0.5)',
                hovertemplate='Date: %{x}<br>Drawdown: %{y:.2f}%<extra></extra>'
            )
        )
        
        # Highlight major drawdown periods
        self._highlight_major_drawdowns(fig, drawdown, dates)
        
        fig.update_layout(
            yaxis_title='Drawdown (%)',
            xaxis_title='Date',
            # Drawdown is expressed directly in percent units.
            yaxis=dict(tickformat='.1f')
        )
        
        self.add_watermark(fig)
        return fig
    
    def create_drawdown_distribution(self, results: Dict[str, Any], 
                                   metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create drawdown distribution analysis
        
        Args:
            results: Backtest results
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options
        
        Returns:
            Plotly figure with drawdown distribution
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data):
            return self._create_empty_chart("Insufficient data for drawdown distribution")
        
        equity_curve = np.array(data['equity_curve'])
        
        # Calculate drawdown
        peak = np.maximum.accumulate(equity_curve)
        with np.errstate(divide='ignore', invalid='ignore'):
            drawdown = (equity_curve - peak) / peak * 100.0
        drawdown = np.nan_to_num(drawdown, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Remove zero drawdowns for distribution
        non_zero_dd = drawdown[drawdown < -0.01]  # Less than -0.01%
        
        if len(non_zero_dd) == 0:
            return self._create_empty_chart("No significant drawdowns found")
        
        # Create subplots with default styling
        fig = self.create_subplots(
            rows=2,
            cols=2,
            subplot_titles=['Drawdown Histogram', 'Drawdown vs Time',
                            'Drawdown Duration', 'Recovery Time Analysis'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Histogram of drawdowns
        fig.add_trace(
            go.Histogram(
                x=non_zero_dd,
                nbinsx=30,
                name='Drawdown Distribution',
                marker_color=self.theme.drawdown_color,
                opacity=0.7
            ),
            row=1, col=1
        )
        
        # Drawdown scatter plot over time
        dates = self.create_date_axis(len(drawdown), kwargs.get('start_date'), dates=data.get('dates'))
        fig.add_trace(
            go.Scatter(
                x=dates, y=drawdown,
                mode='markers',
                name='Drawdown Points',
                marker=dict(
                    color=drawdown,
                    colorscale='Reds',
                    size=4,
                    opacity=0.6
                )
            ),
            row=1, col=2
        )
        
        # Drawdown duration analysis
        durations = self._calculate_drawdown_durations(drawdown)
        if durations:
            fig.add_trace(
                go.Histogram(
                    x=durations,
                    nbinsx=20,
                    name='Duration Distribution',
                    marker_color=self.theme.warning_color,
                    opacity=0.7
                ),
                row=2, col=1
            )
        
        # Recovery time analysis
        recovery_times = self._calculate_recovery_times(equity_curve)
        if recovery_times:
            fig.add_trace(
                go.Box(
                    y=recovery_times,
                    name='Recovery Times',
                    marker_color=self.theme.info_color,
                    boxpoints='outliers'
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title=f'Drawdown Distribution Analysis - {data["strategy_name"]}',
            showlegend=False,
            height=600
        )
        
        self.add_watermark(fig)
        return fig
    
    def create_rolling_drawdown(self, results: Dict[str, Any], window: Optional[int] = None,
                               metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create rolling maximum drawdown chart
        
        Args:
            results: Backtest results
            window: Rolling window size (defaults to periods_per_year)
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options
        
        Returns:
            Plotly figure with rolling drawdown analysis
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data):
            return self._create_empty_chart("Insufficient data for rolling drawdown")
        
        calc = data.get("calculator")
        equity_curve = np.asarray(
            getattr(calc, "equity_curve", data.get("equity_curve", [])),
            dtype=float,
        )
        if window is None:
            window = int(getattr(calc, "periods_per_year", 252))
        
        if len(equity_curve) < window:
            return self._create_empty_chart(f"Need at least {window} periods for rolling analysis")
        
        # Calculate rolling drawdown
        equity_series = pd.Series(equity_curve)
        rolling_peak = equity_series.rolling(window).max()
        with np.errstate(divide='ignore', invalid='ignore'):
            rolling_dd = (equity_series - rolling_peak) / rolling_peak * 100
        rolling_dd = rolling_dd.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        rolling_max_dd = rolling_dd.rolling(window).min().fillna(0.0)
        
        date_candidates = data.get("metric_dates") or data.get("dates")
        dates = self.create_date_axis(len(equity_curve), kwargs.get('start_date'), dates=date_candidates)
        
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.6, 0.4],
            subplot_titles=[f'Rolling {window}-Period Maximum Drawdown', 'Drawdown Percentiles'],
            shared_xaxes=True
        )
        
        # Rolling max drawdown
        fig.add_trace(
            go.Scatter(
                x=dates, y=rolling_max_dd,
                mode='lines',
                name=f'{window}-Period Max DD',
                line=dict(color=self.theme.drawdown_color, width=2),
                hovertemplate='Date: %{x}<br>Max DD: %{y:.2f}%<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Add percentile bands
        if len(rolling_max_dd.dropna()) > 10:
            rolling_dd_clean = rolling_max_dd.dropna()
            p25 = rolling_dd_clean.quantile(0.25)
            p75 = rolling_dd_clean.quantile(0.75)
            
            fig.add_hline(y=p25, line_dash="dash", line_color=self.theme.info_color,
                         annotation_text="25th Percentile", row=1, col=1)
            fig.add_hline(y=p75, line_dash="dash", line_color=self.theme.warning_color,
                         annotation_text="75th Percentile", row=1, col=1)
        
        # Drawdown percentiles over time
        rolling_dd_series = pd.Series(rolling_dd.rolling(window).quantile(0.05)).fillna(0.0)  # 5th percentile
        fig.add_trace(
            go.Scatter(
                x=dates, y=rolling_dd_series,
                mode='lines',
                name='5th Percentile DD',
                line=dict(color=self.theme.secondary_color, width=1),
                hovertemplate='Date: %{x}<br>5th Percentile: %{y:.2f}%<extra></extra>'
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            title=f'Rolling Drawdown Analysis - {data["strategy_name"]}',
            showlegend=True
        )
        
        # Rolling drawdowns are also in percentage units already.
        fig.update_yaxes(title_text='Max Drawdown (%)', row=1, col=1, tickformat='.1f')
        fig.update_yaxes(title_text='Drawdown (%)', row=2, col=1, tickformat='.1f')
        fig.update_xaxes(title_text='Date', row=2, col=1)
        
        self.add_watermark(fig)
        return fig
    
    def _add_drawdown_duration_analysis(self, fig: go.Figure, drawdown: np.ndarray, dates: List[str]):
        """Add drawdown duration analysis to bottom subplot"""
        # Calculate drawdown periods
        in_drawdown = drawdown < -0.01  # More than 0.01% drawdown
        duration = np.zeros_like(drawdown)
        
        current_duration = 0
        for i, is_dd in enumerate(in_drawdown):
            if is_dd:
                current_duration += 1
                duration[i] = current_duration
            else:
                current_duration = 0
        
        # Plot duration
        fig.add_trace(
            go.Scatter(
                x=dates, y=duration,
                mode='lines',
                name='DD Duration',
                line=dict(color=self.theme.warning_color, width=1),
                fill='tozeroy',
                fillcolor=f'rgba({",".join(map(str, self._hex_to_rgb(self.theme.warning_color)))}, 0.3)',
                hovertemplate='Date: %{x}<br>Duration: %{y} periods<extra></extra>'
            ),
            row=3, col=1
        )
    
    def _add_drawdown_stats(self, fig: go.Figure, drawdown: np.ndarray, metrics: Dict):
        """Add drawdown statistics as annotations"""
        stats = []
        
        # Basic drawdown stats
        max_dd = np.min(drawdown)
        avg_dd = np.mean(drawdown[drawdown < 0])
        
        stats.append(f'Max Drawdown: {max_dd:.2f}%')
        if not np.isnan(avg_dd):
            stats.append(f'Avg Drawdown: {avg_dd:.2f}%')
        
        # From metrics if available
        if metrics:
            if 'MaxDD' in metrics:
                stats.append(f'Max DD (Metrics): {metrics["MaxDD"]:.2f}%')
            if '_UlcerIndex_Overall' in metrics:
                stats.append(f'Ulcer Index: {metrics["_UlcerIndex_Overall"]:.2f}')
        
        # Add annotations
        y_pos = 0.95
        for stat in stats[:4]:  # Limit to 4 stats
            fig.add_annotation(
                text=stat,
                xref='paper', yref='paper',
                x=0.02, y=y_pos,
                showarrow=False,
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='gray',
                borderwidth=1,
                font=dict(size=10)
            )
            y_pos -= 0.05
    
    def _highlight_major_drawdowns(self, fig: go.Figure, drawdown: np.ndarray, dates: List[str]):
        """Highlight major drawdown periods"""
        negative_dd = drawdown[drawdown < 0]
        if len(negative_dd) == 0:
            return
        threshold = np.percentile(negative_dd, 10)  # Bottom 10%
        
        major_dd_periods = drawdown <= threshold
        if not np.any(major_dd_periods):
            return
        
        # Find continuous periods
        periods = []
        start = None
        for i, is_major in enumerate(major_dd_periods):
            if is_major and start is None:
                start = i
            elif not is_major and start is not None:
                periods.append((start, i-1))
                start = None
        if start is not None:
            periods.append((start, len(major_dd_periods)-1))
        
        # Add shapes for major drawdown periods
        for start_idx, end_idx in periods:
            fig.add_vrect(
                x0=dates[start_idx], x1=dates[end_idx],
                fillcolor=self.theme.danger_color,
                opacity=0.2,
                layer="below",
                line_width=0,
            )
    
    def _calculate_drawdown_durations(self, drawdown: np.ndarray) -> List[int]:
        """Calculate drawdown duration periods"""
        durations = []
        current_duration = 0
        
        for dd in drawdown:
            if dd < -0.01:  # In drawdown
                current_duration += 1
            else:
                if current_duration > 0:
                    durations.append(current_duration)
                    current_duration = 0
        
        if current_duration > 0:
            durations.append(current_duration)
        
        return durations
    
    def _calculate_recovery_times(self, equity_curve: np.ndarray) -> List[int]:
        """Calculate time to recover from drawdowns"""
        recovery_times = []
        peak_indices = []
        
        # Find peaks
        peak = np.maximum.accumulate(equity_curve)
        for i in range(1, len(equity_curve)):
            if equity_curve[i] > peak[i-1]:
                peak_indices.append(i)
        
        # Calculate recovery times between peaks
        for i in range(1, len(peak_indices)):
            recovery_time = peak_indices[i] - peak_indices[i-1]
            recovery_times.append(recovery_time)
        
        return recovery_times
    
    def _hex_to_rgb(self, hex_color: str) -> tuple:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def _create_empty_chart(self, message: str) -> go.Figure:
        """Create empty chart with message"""
        fig = self.create_figure(title='Drawdown Analysis')
        fig.add_annotation(
            text=message,
            xref='paper', yref='paper',
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        return fig
