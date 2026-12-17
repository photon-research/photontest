"""
Trade-level analysis and visualization
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from .core import ChartEngine, ChartTheme

class TradeChart(ChartEngine):
    """Trade-level analysis and visualization"""
    
    def create(self, results: Dict[str, Any], metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create comprehensive trade analysis chart
        
        Args:
            results: Backtest results from any PhotonTest engine
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional chart options
        
        Returns:
            Plotly figure with trade analysis
        """
        data = self.prepare_data(results, metrics)
        
        if not data['trades']:
            return self._create_empty_chart("No trades found in results")
        
        trades_df = pd.DataFrame(data['trades'])
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['P&L Distribution', 'Trade Duration', 
                          'Cumulative P&L', 'Win/Loss Analysis'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # P&L Distribution
        self._add_pnl_distribution(fig, trades_df, row=1, col=1)
        
        # Trade Duration
        self._add_duration_analysis(fig, trades_df, row=1, col=2)
        
        # Cumulative P&L
        self._add_cumulative_pnl(fig, trades_df, row=2, col=1)
        
        # Win/Loss Analysis
        self._add_win_loss_analysis(fig, trades_df, row=2, col=2)
        
        # Add trade statistics
        self._add_trade_stats(fig, trades_df, data['metrics'])
        
        fig.update_layout(
            title=f'Trade Analysis - {data["strategy_name"]}',
            showlegend=True,
            height=700
        )
        
        self.add_watermark(fig)
        return fig
    
    def create_pnl_distribution(self, results: Dict[str, Any], 
                               metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create detailed P&L distribution analysis
        
        Args:
            results: Backtest results
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options
        
        Returns:
            Plotly figure with P&L distribution
        """
        data = self.prepare_data(results, metrics)
        
        if not data['trades']:
            return self._create_empty_chart("No trades found for P&L analysis")
        
        trades_df = pd.DataFrame(data['trades'])
        
        if 'pnl' not in trades_df.columns:
            return self._create_empty_chart("No P&L data found in trades")
        
        pnl_values = trades_df['pnl'].values
        
        # Separate wins and losses
        wins = pnl_values[pnl_values > 0]
        losses = pnl_values[pnl_values < 0]
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Overall P&L Distribution', 'Wins vs Losses', 
                          'P&L Box Plot', 'P&L Over Time'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Overall distribution
        fig.add_trace(
            go.Histogram(
                x=pnl_values,
                nbinsx=50,
                name='P&L Distribution',
                marker_color=self.theme.primary_color,
                opacity=0.7
            ),
            row=1, col=1
        )
        
        # Wins vs Losses
        if len(wins) > 0:
            fig.add_trace(
                go.Histogram(
                    x=wins,
                    nbinsx=30,
                    name='Wins',
                    marker_color=self.theme.success_color,
                    opacity=0.7
                ),
                row=1, col=2
            )
        
        if len(losses) > 0:
            fig.add_trace(
                go.Histogram(
                    x=losses,
                    nbinsx=30,
                    name='Losses',
                    marker_color=self.theme.danger_color,
                    opacity=0.7
                ),
                row=1, col=2
            )
        
        # Box plot
        fig.add_trace(
            go.Box(
                y=pnl_values,
                name='P&L Box Plot',
                marker_color=self.theme.info_color,
                boxpoints='outliers'
            ),
            row=2, col=1
        )
        
        # P&L over time
        if 'entry_date' in trades_df.columns:
            trades_sorted = trades_df.sort_values('entry_date')
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(trades_sorted))),
                    y=trades_sorted['pnl'],
                    mode='markers',
                    name='Trade P&L',
                    marker=dict(
                        color=trades_sorted['pnl'],
                        colorscale='RdYlGn',
                        size=6,
                        colorbar=dict(title="P&L", x=1.02)
                    ),
                    hovertemplate='Trade #%{x}<br>P&L: %{y:$,.2f}<extra></extra>'
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title=f'P&L Distribution Analysis - {data["strategy_name"]}',
            height=700
        )
        
        self.add_watermark(fig)
        return fig
    
    def create_trade_sequence(self, results: Dict[str, Any], 
                             metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create trade sequence and streak analysis
        
        Args:
            results: Backtest results
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options
        
        Returns:
            Plotly figure with trade sequence analysis
        """
        data = self.prepare_data(results, metrics)
        
        if not data['trades']:
            return self._create_empty_chart("No trades found for sequence analysis")
        
        trades_df = pd.DataFrame(data['trades'])
        
        if 'pnl' not in trades_df.columns:
            return self._create_empty_chart("No P&L data found in trades")
        
        # Sort trades by entry date if available
        if 'entry_date' in trades_df.columns:
            trades_df = trades_df.sort_values('entry_date')
        
        pnl_values = trades_df['pnl'].values
        cumulative_pnl = np.cumsum(pnl_values)
        
        # Calculate win/loss streaks
        wins_losses = (pnl_values > 0).astype(int)
        streaks = self._calculate_streaks(wins_losses)
        
        fig = make_subplots(
            rows=3, cols=1,
            row_heights=[0.4, 0.3, 0.3],
            subplot_titles=['Cumulative P&L by Trade', 'Individual Trade P&L', 'Win/Loss Streaks'],
            shared_xaxes=True
        )
        
        trade_numbers = list(range(1, len(pnl_values) + 1))
        
        # Cumulative P&L
        fig.add_trace(
            go.Scatter(
                x=trade_numbers,
                y=cumulative_pnl,
                mode='lines+markers',
                name='Cumulative P&L',
                line=dict(color=self.theme.primary_color, width=2),
                marker=dict(size=4),
                hovertemplate='Trade #%{x}<br>Cumulative P&L: %{y:$,.2f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Individual trade P&L
        colors = [self.theme.success_color if pnl > 0 else self.theme.danger_color for pnl in pnl_values]
        fig.add_trace(
            go.Bar(
                x=trade_numbers,
                y=pnl_values,
                name='Trade P&L',
                marker_color=colors,
                hovertemplate='Trade #%{x}<br>P&L: %{y:$,.2f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Win/Loss streaks
        fig.add_trace(
            go.Scatter(
                x=trade_numbers,
                y=streaks,
                mode='lines+markers',
                name='Win Streak',
                line=dict(color=self.theme.info_color, width=2),
                marker=dict(size=4),
                hovertemplate='Trade #%{x}<br>Streak: %{y}<extra></extra>'
            ),
            row=3, col=1
        )
        
        fig.update_layout(
            title=f'Trade Sequence Analysis - {data["strategy_name"]}',
            height=800
        )
        
        fig.update_yaxes(title_text='Cumulative P&L ($)', row=1, col=1)
        fig.update_yaxes(title_text='Trade P&L ($)', row=2, col=1)
        fig.update_yaxes(title_text='Streak Length', row=3, col=1)
        fig.update_xaxes(title_text='Trade Number', row=3, col=1)
        
        self.add_watermark(fig)
        return fig
    
    def create_trade_timing(self, results: Dict[str, Any], 
                           metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create trade timing and duration analysis
        
        Args:
            results: Backtest results
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options
        
        Returns:
            Plotly figure with trade timing analysis
        """
        data = self.prepare_data(results, metrics)
        
        if not data['trades']:
            return self._create_empty_chart("No trades found for timing analysis")
        
        trades_df = pd.DataFrame(data['trades'])
        
        required_cols = ['entry_date', 'exit_date', 'pnl']
        if not all(col in trades_df.columns for col in required_cols):
            return self._create_empty_chart("Missing required trade timing data")
        
        # Calculate trade metrics
        trades_df['duration'] = trades_df['exit_date'] - trades_df['entry_date']
        trades_df['is_win'] = trades_df['pnl'] > 0
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Duration vs P&L', 'Duration Distribution', 
                          'Entry Time Analysis', 'Hold Time Analysis'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Duration vs P&L scatter
        fig.add_trace(
            go.Scatter(
                x=trades_df['duration'],
                y=trades_df['pnl'],
                mode='markers',
                name='Trades',
                marker=dict(
                    color=trades_df['pnl'],
                    colorscale='RdYlGn',
                    size=8,
                    opacity=0.7,
                    colorbar=dict(title="P&L ($)", x=0.48)
                ),
                hovertemplate='Duration: %{x} periods<br>P&L: %{y:$,.2f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Duration distribution
        fig.add_trace(
            go.Histogram(
                x=trades_df['duration'],
                nbinsx=30,
                name='Duration Dist',
                marker_color=self.theme.info_color,
                opacity=0.7
            ),
            row=1, col=2
        )
        
        # Entry timing (if we have enough data)
        if len(trades_df) > 10:
            # Best-effort: support both numeric bar indices and datetime entry dates.
            ppy = int(getattr(data.get("calculator"), "periods_per_year", 252))
            try:
                calc = data.get("calculator")
                if calc is not None and hasattr(calc, "periods_per_year"):
                    ppy = int(getattr(calc, "periods_per_year"))
            except Exception:
                pass
            entry_col = trades_df["entry_date"]
            if np.issubdtype(entry_col.dtype, np.number):
                entry_periods = entry_col % ppy
            else:
                dt = pd.to_datetime(entry_col, errors="coerce")
                valid = dt.notna()
                if valid.any():
                    # Use day-of-year as a stable "entry period in year" proxy.
                    entry_periods = dt[valid].dt.day_of_year
                else:
                    entry_periods = pd.Series(dtype=float)
            fig.add_trace(
                go.Histogram(
                    x=entry_periods,
                    nbinsx=50,
                    name='Entry Timing',
                    marker_color=self.theme.primary_color,
                    opacity=0.7
                ),
                row=2, col=1
            )
        
        # Hold time by outcome
        win_durations = trades_df[trades_df['is_win']]['duration']
        loss_durations = trades_df[~trades_df['is_win']]['duration']
        
        if len(win_durations) > 0:
            fig.add_trace(
                go.Box(
                    y=win_durations,
                    name='Win Duration',
                    marker_color=self.theme.success_color,
                    boxpoints='outliers'
                ),
                row=2, col=2
            )
        
        if len(loss_durations) > 0:
            fig.add_trace(
                go.Box(
                    y=loss_durations,
                    name='Loss Duration',
                    marker_color=self.theme.danger_color,
                    boxpoints='outliers'
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title=f'Trade Timing Analysis - {data["strategy_name"]}',
            showlegend=False,
            height=700
        )
        
        self.add_watermark(fig)
        return fig
    
    def _add_pnl_distribution(self, fig: go.Figure, trades_df: pd.DataFrame, row: int, col: int):
        """Add P&L distribution to subplot"""
        if 'pnl' not in trades_df.columns:
            return
        
        fig.add_trace(
            go.Histogram(
                x=trades_df['pnl'],
                nbinsx=30,
                name='P&L Distribution',
                marker_color=self.theme.primary_color,
                opacity=0.7
            ),
            row=row, col=col
        )
    
    def _add_duration_analysis(self, fig: go.Figure, trades_df: pd.DataFrame, row: int, col: int):
        """Add trade duration analysis to subplot"""
        if 'bars_held' in trades_df.columns:
            duration_col = 'bars_held'
        elif 'duration' in trades_df.columns:
            duration_col = 'duration'
        elif 'entry_date' in trades_df.columns and 'exit_date' in trades_df.columns:
            trades_df['duration'] = trades_df['exit_date'] - trades_df['entry_date']
            duration_col = 'duration'
        else:
            return
        
        fig.add_trace(
            go.Histogram(
                x=trades_df[duration_col],
                nbinsx=20,
                name='Duration',
                marker_color=self.theme.info_color,
                opacity=0.7
            ),
            row=row, col=col
        )
    
    def _add_cumulative_pnl(self, fig: go.Figure, trades_df: pd.DataFrame, row: int, col: int):
        """Add cumulative P&L to subplot"""
        if 'pnl' not in trades_df.columns:
            return
        
        # Sort by entry date if available
        if 'entry_date' in trades_df.columns:
            trades_sorted = trades_df.sort_values('entry_date')
        else:
            trades_sorted = trades_df
        
        cumulative_pnl = trades_sorted['pnl'].cumsum()
        
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(cumulative_pnl) + 1)),
                y=cumulative_pnl,
                mode='lines',
                name='Cumulative P&L',
                line=dict(color=self.theme.success_color, width=2),
                hovertemplate='Trade #%{x}<br>Cumulative P&L: %{y:$,.2f}<extra></extra>'
            ),
            row=row, col=col
        )
    
    def _add_win_loss_analysis(self, fig: go.Figure, trades_df: pd.DataFrame, row: int, col: int):
        """Add win/loss analysis to subplot"""
        if 'pnl' not in trades_df.columns:
            return
        
        wins = trades_df[trades_df['pnl'] > 0]['pnl']
        losses = trades_df[trades_df['pnl'] < 0]['pnl']
        
        if len(wins) > 0:
            fig.add_trace(
                go.Box(
                    y=wins,
                    name='Wins',
                    marker_color=self.theme.success_color,
                    boxpoints='outliers'
                ),
                row=row, col=col
            )
        
        if len(losses) > 0:
            fig.add_trace(
                go.Box(
                    y=losses,
                    name='Losses',
                    marker_color=self.theme.danger_color,
                    boxpoints='outliers'
                ),
                row=row, col=col
            )
    
    def _add_trade_stats(self, fig: go.Figure, trades_df: pd.DataFrame, metrics: Dict):
        """Add trade statistics as annotations"""
        stats = []
        
        if 'pnl' in trades_df.columns:
            total_trades = len(trades_df)
            wins = len(trades_df[trades_df['pnl'] > 0])
            win_rate = wins / total_trades if total_trades > 0 else 0
            
            stats.append(f'Total Trades: {total_trades}')
            stats.append(f'Win Rate: {win_rate:.1%}')
            
            if wins > 0:
                avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean()
                stats.append(f'Avg Win: ${avg_win:,.2f}')
            
            losses = len(trades_df[trades_df['pnl'] < 0])
            if losses > 0:
                avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean()
                stats.append(f'Avg Loss: ${avg_loss:,.2f}')
        
        # From metrics if available
        if metrics:
            if 'ProfitFactor' in metrics:
                stats.append(f'Profit Factor: {metrics["ProfitFactor"]:.2f}')
        
        # Add annotations
        y_pos = 0.95
        for stat in stats[:6]:  # Limit to 6 stats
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
    
    def _calculate_streaks(self, wins_losses: np.ndarray) -> np.ndarray:
        """Calculate win/loss streaks"""
        streaks = np.zeros_like(wins_losses, dtype=float)
        current_streak = 0
        current_type = None
        
        for i, is_win in enumerate(wins_losses):
            if current_type is None:
                current_type = is_win
                current_streak = 1 if is_win else -1
            elif current_type == is_win:
                current_streak += 1 if is_win else -1
            else:
                current_type = is_win
                current_streak = 1 if is_win else -1
            
            streaks[i] = current_streak
        
        return streaks
    
    def _create_empty_chart(self, message: str) -> go.Figure:
        """Create empty chart with message"""
        fig = self.create_figure(title='Trade Analysis')
        fig.add_annotation(
            text=message,
            xref='paper', yref='paper',
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        return fig
