"""
Core charting infrastructure for PhotonTest
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass


@dataclass
class ChartTheme:
    """Chart theming and styling configuration"""
    
    # Color palette
    primary_color: str = '#1f77b4'
    secondary_color: str = '#ff7f0e'
    success_color: str = '#2ca02c'
    danger_color: str = '#d62728'
    warning_color: str = '#ff7f0e'
    info_color: str = '#17a2b8'
    
    # Chart colors
    equity_color: str = '#1f77b4'
    drawdown_color: str = '#d62728'
    benchmark_color: str = '#2ca02c'
    returns_color: str = '#ff7f0e'
    
    # Background colors
    background_color: str = 'white'
    grid_color: str = '#e5e5e5'
    
    # Font settings
    font_family: str = 'Arial, sans-serif'
    font_size: int = 12
    title_font_size: int = 16
    
    # Chart dimensions
    default_width: int = 900
    default_height: int = 500
    dashboard_width: int = 1200
    dashboard_height: int = 800
    
    @classmethod
    def dark_theme(cls):
        """Create dark theme variant"""
        return cls(
            primary_color='#1f77b4',
            background_color='#2e2e2e',
            grid_color='#404040'
        )
    
    @classmethod
    def professional_theme(cls):
        """Create professional theme for presentations"""
        return cls(
            primary_color='#003f5c',
            secondary_color='#58508d',
            success_color='#bc5090',
            danger_color='#ff6361',
            font_family='Helvetica, Arial, sans-serif'
        )


# Global default chart theme (dark by default for better contrast)
DEFAULT_CHART_THEME: ChartTheme = ChartTheme.dark_theme()


def set_default_chart_theme(theme: ChartTheme) -> None:
    """
    Set the global default chart theme used by ChartEngine when no theme
    is explicitly provided.
    """
    global DEFAULT_CHART_THEME
    DEFAULT_CHART_THEME = theme

class ChartEngine:
    """Core chart engine with common functionality"""
    
    def __init__(self, theme: Optional[ChartTheme] = None):
        self.theme = theme or DEFAULT_CHART_THEME
        self._setup_default_layout()
    
    def _setup_default_layout(self):
        """Setup default layout configuration"""
        # Derive a sensible default text color based on background
        bg = (self.theme.background_color or "").lower()
        text_color = "#e0e0e0" if bg not in ("white", "#ffffff", "#fff") else "#000000"
        # Cache text color for downstream helpers
        self._text_color = text_color

        self.default_layout = {
            'font': {
                'family': self.theme.font_family,
                'size': self.theme.font_size,
                'color': text_color,
            },
            'plot_bgcolor': self.theme.background_color,
            'paper_bgcolor': self.theme.background_color,
            'xaxis': {
                'gridcolor': self.theme.grid_color,
                'showgrid': True,
                'color': text_color,
            },
            'yaxis': {
                'gridcolor': self.theme.grid_color,
                'showgrid': True,
                'color': text_color,
            },
            'width': self.theme.default_width,
            'height': self.theme.default_height,
            'margin': dict(l=60, r=30, t=60, b=40)
        }
    
    def create_figure(self, **layout_kwargs) -> go.Figure:
        """Create a new figure with default styling"""
        layout = self.default_layout.copy()
        layout.update(layout_kwargs)
        
        fig = go.Figure()
        fig.update_layout(**layout)
        # Ensure all axes use the configured text color
        xaxis_cfg = layout.get('xaxis', {})
        yaxis_cfg = layout.get('yaxis', {})
        if 'color' in xaxis_cfg:
            fig.update_xaxes(color=xaxis_cfg['color'])
        if 'color' in yaxis_cfg:
            fig.update_yaxes(color=yaxis_cfg['color'])
        # Ensure legend and title text also use the configured color
        if hasattr(self, "_text_color"):
            fig.update_layout(
                font=dict(
                    family=self.theme.font_family,
                    size=self.theme.font_size,
                    color=self._text_color,
                ),
                legend=dict(font=dict(color=self._text_color)),
            )
            if fig.layout.title:
                fig.update_layout(title=dict(font=dict(color=self._text_color)))
        return fig
    
    def create_subplots(self, rows: int, cols: int = 1, **kwargs) -> go.Figure:
        """Create subplots with default styling"""
        fig = make_subplots(rows=rows, cols=cols, **kwargs)
        fig.update_layout(**self.default_layout)
        # Apply axis text color to all subplot axes
        xaxis_cfg = self.default_layout.get('xaxis', {})
        yaxis_cfg = self.default_layout.get('yaxis', {})
        if 'color' in xaxis_cfg:
            fig.update_xaxes(color=xaxis_cfg['color'])
        if 'color' in yaxis_cfg:
            fig.update_yaxes(color=yaxis_cfg['color'])
        if hasattr(self, "_text_color"):
            fig.update_layout(
                font=dict(
                    family=self.theme.font_family,
                    size=self.theme.font_size,
                    color=self._text_color,
                ),
                legend=dict(font=dict(color=self._text_color)),
            )
            if fig.layout.title:
                fig.update_layout(title=dict(font=dict(color=self._text_color)))
        return fig
    
    def add_hover_template(self, trace, template: str):
        """Add consistent hover template to trace"""
        trace.update(hovertemplate=template + '<extra></extra>')
        return trace
    
    def format_currency(self, value: float) -> str:
        """Format currency values consistently"""
        if abs(value) >= 1e6:
            return f'${value/1e6:.2f}M'
        elif abs(value) >= 1e3:
            return f'${value/1e3:.1f}K'
        else:
            return f'${value:.2f}'
    
    def format_percentage(self, value: float) -> str:
        """Format percentage values consistently"""
        return f'{value:.2%}'
    
    def add_annotations(self, fig: go.Figure, annotations: List[Dict]):
        """Add annotations to figure with consistent styling"""
        for annotation in annotations:
            fig.add_annotation(
                font=dict(size=self.theme.font_size - 1),
                **annotation
            )
    
    def prepare_data(self, results: Dict[str, Any], metrics: Optional[Dict] = None) -> Dict:
        """Prepare data from results for charting"""
        from ..metrics import MetricsCalculator, calculate_metrics
        from ..metrics.calculator import bar_table
        
        # Calculate metrics if not provided
        if metrics is None and results:
            metrics = calculate_metrics(results)
        
        # Create metrics calculator for additional data
        calc = MetricsCalculator(results) if results else None
        equity_dates = (results.get('daily_dates') or results.get('bar_dates')) if results else []
        metric_dates: List[Any] = []
        if calc is not None and isinstance(getattr(calc, "results", None), dict):
            metric_dates = calc.results.get('daily_dates') or calc.results.get('bar_dates') or []
        
        return {
            'results': results,
            'metrics': metrics or {},
            'calculator': calc,
            'equity_curve': results.get('equity_curve', []) if results else [],
            # Percent below the last high per value of equity_curve, on the money the percentages are of.
            'drawdown': np.asarray([] if (table := bar_table(results or {})) is None else table['drawdown_pct']),
            # Backward-compatible generic dates alias used by many chart modules.
            'dates': equity_dates,
            # Date axis matching raw equity_curve in results.
            'equity_dates': equity_dates,
            # Date axis matching calc-based metrics/returns (may be daily-aggregated).
            'metric_dates': metric_dates,
            'trades': results.get('trades', []) if results else [],
            'strategy_name': results.get('strategy_name', 'Strategy') if results else 'Strategy'
        }
    
    def validate_data(self, data: Dict) -> bool:
        """Validate that data is suitable for charting"""
        if not data.get('results'):
            return False
        
        equity_curve = data.get('equity_curve', [])
        if len(equity_curve) < 2:
            return False
        
        return True
    
    def create_date_axis(
        self,
        length: int,
        start_date: Optional[str] = None,
        dates: Optional[List[Any]] = None,
    ) -> List[str]:
        """Create date axis for time series charts"""
        if length <= 0:
            return []
        if dates is not None and len(dates) > 0:
            dts = pd.to_datetime(list(dates), errors='coerce')
            dts = [d for d in dts if not pd.isna(d)]
            if dts:
                if len(dts) >= length:
                    dts = dts[-length:]
                has_time = any((d.hour != 0 or d.minute != 0 or d.second != 0) for d in dts)
                fmt = '%Y-%m-%d %H:%M' if has_time else '%Y-%m-%d'
                labels = [d.strftime(fmt) for d in dts]
                if len(labels) < length:
                    missing = length - len(labels)
                    return [f'Period {i}' for i in range(missing)] + labels
                return labels
        if start_date:
            dates = pd.date_range(start=start_date, periods=length, freq='D')
            return dates.strftime('%Y-%m-%d').tolist()
        else:
            return [f'Period {i}' for i in range(length)]
    
    def add_watermark(self, fig: go.Figure, text: str = 'PhotonTest'):
        """Add watermark to chart"""
        fig.add_annotation(
            text=text,
            xref='paper', yref='paper',
            x=0.95, y=0.05,
            showarrow=False,
            font=dict(size=10, color='lightgray'),
            opacity=0.5
        )
