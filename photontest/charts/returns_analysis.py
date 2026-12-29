"""
Returns analysis and distribution charts
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Any, Optional, Union
from .core import ChartEngine, ChartTheme

class ReturnsChart(ChartEngine):
    """Returns analysis and distribution charts"""

    def _resolve_return_dates(
        self,
        n_returns: int,
        metric_dates: Optional[List[Any]],
        equity_dates: Optional[List[Any]],
    ) -> Optional[List[Any]]:
        """Resolve a date vector aligned to calc.returns length."""
        if n_returns <= 0:
            return []
        md = list(metric_dates or [])
        ed = list(equity_dates or [])
        if len(md) >= n_returns + 1:
            return md[-(n_returns + 1):][1:]
        if len(md) >= n_returns:
            return md[-n_returns:]
        if len(ed) >= n_returns + 1:
            return ed[-(n_returns + 1):][1:]
        if len(ed) >= n_returns:
            return ed[-n_returns:]
        return None
    
    def create(self, results: Dict[str, Any], metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create comprehensive returns analysis chart
        
        Args:
            results: Backtest results from any PhotonTest engine
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional chart options
        
        Returns:
            Plotly figure with returns analysis
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data) or not data['calculator']:
            return self._create_empty_chart("Insufficient data for returns analysis")
        
        calc = data['calculator']
        if len(calc.returns) < 10:
            return self._create_empty_chart("Need at least 10 periods for returns analysis")
        
        returns = calc.returns * 100  # Convert to percentage
        ret_dates = self._resolve_return_dates(
            len(calc.returns),
            data.get('metric_dates'),
            data.get('equity_dates'),
        )
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Returns Distribution', 'Returns Over Time', 
                          'Q-Q Plot (Normal)', 'Rolling Volatility'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Returns histogram
        fig.add_trace(
            go.Histogram(
                x=returns,
                nbinsx=50,
                name='Returns Distribution',
                marker_color=self.theme.returns_color,
                opacity=0.7,
                histnorm='probability density'
            ),
            row=1, col=1
        )
        
        # Add normal distribution overlay
        self._add_normal_overlay(fig, returns, row=1, col=1)
        
        # Returns time series
        dates = self.create_date_axis(len(returns), kwargs.get('start_date'), dates=ret_dates)
        fig.add_trace(
            go.Scatter(
                x=dates, y=returns,
                mode='lines',
                name='Returns',
                line=dict(color=self.theme.primary_color, width=1),
                hovertemplate='Date: %{x}<br>Return: %{y:.2f}%<extra></extra>'
            ),
            row=1, col=2
        )
        
        # Q-Q plot
        self._add_qq_plot(fig, returns, row=2, col=1)
        
        # Rolling volatility
        self._add_rolling_volatility(fig, returns, dates, row=2, col=2, periods_per_year=getattr(calc, "periods_per_year", 252))
        
        # Add statistics annotations
        self._add_returns_stats(fig, returns, data['metrics'])
        
        fig.update_layout(
            title=f'Returns Analysis - {data["strategy_name"]}',
            showlegend=False,
            height=700
        )
        
        self.add_watermark(fig)
        return fig
    
    def create_returns_distribution(self, results: Dict[str, Any], 
                                  metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create detailed returns distribution analysis
        
        Args:
            results: Backtest results
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options
        
        Returns:
            Plotly figure with returns distribution analysis
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data) or not data['calculator']:
            return self._create_empty_chart("Insufficient data for returns distribution")
        
        calc = data['calculator']
        returns = calc.returns * 100
        
        fig = self.create_figure(
            title=f'Returns Distribution Analysis - {data["strategy_name"]}',
            height=500
        )
        
        # Main histogram
        fig.add_trace(
            go.Histogram(
                x=returns,
                nbinsx=60,
                name='Returns',
                marker_color=self.theme.returns_color,
                opacity=0.7,
                histnorm='probability density'
            )
        )
        
        # Add normal distribution overlay
        self._add_normal_overlay(fig, returns)
        
        # Add percentile lines
        percentiles = [1, 5, 25, 75, 95, 99]
        colors = ['red', 'orange', 'yellow', 'yellow', 'orange', 'red']
        
        for p, color in zip(percentiles, colors):
            value = np.percentile(returns, p)
            fig.add_vline(
                x=value,
                line_dash="dash",
                line_color=color,
                annotation_text=f'{p}th: {value:.2f}%',
                annotation_position="top"
            )
        
        # Add distribution statistics
        self._add_distribution_stats(fig, returns, data['metrics'])
        
        fig.update_layout(
            xaxis_title='Returns (%)',
            yaxis_title='Density',
            showlegend=True
        )
        
        self.add_watermark(fig)
        return fig
    
    def create_rolling_metrics(self, results: Dict[str, Any], window: Optional[int] = None,
                              metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create rolling returns metrics chart
        
        Args:
            results: Backtest results
            window: Rolling window size (defaults to periods_per_year)
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options
        
        Returns:
            Plotly figure with rolling metrics
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data) or not data['calculator']:
            return self._create_empty_chart("Insufficient data for rolling metrics")
        
        calc = data['calculator']
        if window is None:
            window = int(getattr(calc, "periods_per_year", 252))
        if len(calc.returns) < window:
            return self._create_empty_chart(f"Need at least {window} periods for rolling analysis")
        
        returns_series = pd.Series(calc.returns)
        ret_dates = self._resolve_return_dates(
            len(calc.returns),
            data.get('metric_dates'),
            data.get('equity_dates'),
        )
        dates = self.create_date_axis(len(returns_series), kwargs.get('start_date'), dates=ret_dates)
        ppy = int(getattr(calc, "periods_per_year", 252))
        
        # Calculate rolling metrics
        rolling_mean = returns_series.rolling(window).mean() * ppy * 100  # Annualized %
        rolling_vol = returns_series.rolling(window).std() * np.sqrt(ppy) * 100  # Annualized %
        with np.errstate(divide="ignore", invalid="ignore"):
            rolling_sharpe = rolling_mean / rolling_vol
        rolling_sharpe = rolling_sharpe.replace([np.inf, -np.inf], np.nan)
        rolling_skew = returns_series.rolling(window).skew()
        rolling_kurt = returns_series.rolling(window).kurt()
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=['Rolling Return (%)', 'Rolling Volatility (%)',
                          'Rolling Sharpe Ratio', 'Rolling Skewness',
                          'Rolling Kurtosis', 'Return vs Volatility'],
            vertical_spacing=0.08,
            horizontal_spacing=0.1
        )
        
        # Rolling return
        fig.add_trace(
            go.Scatter(x=dates, y=rolling_mean, name='Return',
                      line=dict(color=self.theme.primary_color)),
            row=1, col=1
        )
        
        # Rolling volatility
        fig.add_trace(
            go.Scatter(x=dates, y=rolling_vol, name='Volatility',
                      line=dict(color=self.theme.warning_color)),
            row=1, col=2
        )
        
        # Rolling Sharpe
        fig.add_trace(
            go.Scatter(x=dates, y=rolling_sharpe, name='Sharpe',
                      line=dict(color=self.theme.success_color)),
            row=2, col=1
        )
        
        # Rolling skewness
        fig.add_trace(
            go.Scatter(x=dates, y=rolling_skew, name='Skewness',
                      line=dict(color=self.theme.info_color)),
            row=2, col=2
        )
        
        # Rolling kurtosis
        fig.add_trace(
            go.Scatter(x=dates, y=rolling_kurt, name='Kurtosis',
                      line=dict(color=self.theme.secondary_color)),
            row=3, col=1
        )
        
        # Return vs Volatility scatter
        valid_mask = ~(np.isnan(rolling_mean) | np.isnan(rolling_vol))
        fig.add_trace(
            go.Scatter(
                x=rolling_vol[valid_mask], y=rolling_mean[valid_mask],
                mode='markers', name='Risk-Return',
                marker=dict(color=self.theme.primary_color, size=4, opacity=0.6),
                hovertemplate='Vol: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>'
            ),
            row=3, col=2
        )
        
        fig.update_layout(
            title=f'Rolling Returns Metrics ({window}-Period Window)',
            showlegend=False,
            height=800
        )
        
        self.add_watermark(fig)
        return fig
    
    def create_monthly_returns_heatmap(self, results: Dict[str, Any], 
                                     metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create monthly returns heatmap
        
        Args:
            results: Backtest results
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options (including start_date)
        
        Returns:
            Plotly figure with monthly returns heatmap
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data) or not data['calculator']:
            return self._create_empty_chart("Insufficient data for monthly analysis")
        
        calc = data['calculator']
        
        # Use actual daily dates when available, otherwise fall back to synthetic daily range.
        ret_dates = self._resolve_return_dates(
            len(calc.returns),
            data.get('metric_dates'),
            data.get('equity_dates'),
        ) or []
        if ret_dates:
            dates = pd.to_datetime(ret_dates)
        else:
            start_date = kwargs.get('start_date', '2020-01-01')
            dates = pd.date_range(start=start_date, periods=len(calc.returns), freq='D')
        
        # Create returns series with dates
        returns_series = pd.Series(calc.returns, index=dates)
        
        # Resample to monthly returns
        monthly_returns = (1 + returns_series).resample('ME').prod() - 1
        monthly_returns *= 100  # Convert to percentage
        
        if len(monthly_returns) < 2:
            return self._create_empty_chart("Need at least 2 months of data")
        
        # Create pivot table for heatmap
        monthly_df = monthly_returns.to_frame('returns')
        monthly_df['year'] = monthly_df.index.year
        monthly_df['month'] = monthly_df.index.month
        
        pivot_table = monthly_df.pivot(index='year', columns='month', values='returns')
        
        # Month names
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        fig = go.Figure(data=go.Heatmap(
            z=pivot_table.values,
            x=[month_names[i-1] for i in pivot_table.columns],
            y=pivot_table.index,
            colorscale='RdYlGn',
            zmid=0,
            hovertemplate='Year: %{y}<br>Month: %{x}<br>Return: %{z:.2f}%<extra></extra>',
            colorbar=dict(title="Returns (%)")
        ))
        
        fig.update_layout(
            title=f'Monthly Returns Heatmap - {data["strategy_name"]}',
            xaxis_title='Month',
            yaxis_title='Year',
            height=max(400, len(pivot_table.index) * 30)
        )
        
        self.add_watermark(fig)
        return fig
    
    def create_correlation_analysis(self, strategy_results: List[Dict], **kwargs) -> go.Figure:
        """
        Create correlation analysis between multiple strategies
        
        Args:
            strategy_results: List of strategy results
            **kwargs: Additional options
        
        Returns:
            Plotly figure with correlation analysis
        """
        if len(strategy_results) < 2:
            return self._create_empty_chart("Need at least 2 strategies for correlation analysis")
        
        # Prepare returns data
        returns_data = {}
        min_length = float('inf')
        
        for results in strategy_results:
            data = self.prepare_data(results)
            if self.validate_data(data) and data['calculator']:
                calc = data['calculator']
                strategy_name = data['strategy_name']
                returns_data[strategy_name] = calc.returns * 100
                min_length = min(min_length, len(calc.returns))
        
        if len(returns_data) < 2:
            return self._create_empty_chart("Insufficient valid strategy data")
        
        # Truncate all series to same length
        for name in returns_data:
            returns_data[name] = returns_data[name][-min_length:]
        
        # Create DataFrame
        returns_df = pd.DataFrame(returns_data)
        
        # Calculate correlation matrix
        corr_matrix = returns_df.corr()
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Correlation Heatmap', 'Returns Scatter Matrix'],
            column_widths=[0.5, 0.5]
        )
        
        # Correlation heatmap
        fig.add_trace(
            go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.index,
                colorscale='RdBu',
                zmid=0,
                zmin=-1, zmax=1,
                hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>',
                colorbar=dict(title="Correlation", x=0.45)
            ),
            row=1, col=1
        )
        
        # Scatter plot for first two strategies (if available)
        if len(returns_df.columns) >= 2:
            strategy1, strategy2 = returns_df.columns[:2]
            fig.add_trace(
                go.Scatter(
                    x=returns_df[strategy1], y=returns_df[strategy2],
                    mode='markers',
                    name=f'{strategy1} vs {strategy2}',
                    marker=dict(size=4, opacity=0.6, color=self.theme.primary_color),
                    hovertemplate=f'{strategy1}: %{{x:.2f}}%<br>{strategy2}: %{{y:.2f}}%<extra></extra>'
                ),
                row=1, col=2
            )
            
            # Add trend line
            z = np.polyfit(returns_df[strategy1], returns_df[strategy2], 1)
            p = np.poly1d(z)
            x_trend = np.linspace(returns_df[strategy1].min(), returns_df[strategy1].max(), 100)
            fig.add_trace(
                go.Scatter(
                    x=x_trend, y=p(x_trend),
                    mode='lines',
                    name='Trend',
                    line=dict(color=self.theme.danger_color, dash='dash'),
                    showlegend=False
                ),
                row=1, col=2
            )
        
        fig.update_layout(
            title='Strategy Correlation Analysis',
            height=500
        )
        
        # Update subplot axes
        fig.update_xaxes(title_text=strategy1 if len(returns_df.columns) >= 2 else 'Strategy 1', row=1, col=2)
        fig.update_yaxes(title_text=strategy2 if len(returns_df.columns) >= 2 else 'Strategy 2', row=1, col=2)
        
        self.add_watermark(fig)
        return fig
    
    def _add_normal_overlay(self, fig: go.Figure, returns: np.ndarray, row: int | None = None, col: int | None = None):
        """Add normal distribution overlay to histogram"""
        mu, sigma = np.mean(returns), np.std(returns)
        if (not np.isfinite(mu)) or (not np.isfinite(sigma)) or sigma == 0:
            return
        x_norm = np.linspace(returns.min(), returns.max(), 100)
        y_norm = stats.norm.pdf(x_norm, mu, sigma)
        
        fig.add_trace(
            go.Scatter(
                x=x_norm, y=y_norm,
                mode='lines',
                name='Normal Distribution',
                line=dict(color=self.theme.danger_color, width=2, dash='dash')
            ),
            row=row, col=col
        )
    
    def _add_qq_plot(self, fig: go.Figure, returns: np.ndarray, row: int, col: int):
        """Add Q-Q plot against normal distribution"""
        theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(returns)))
        sample_quantiles = np.sort(returns)
        
        fig.add_trace(
            go.Scatter(
                x=theoretical_quantiles, y=sample_quantiles,
                mode='markers',
                name='Q-Q Plot',
                marker=dict(size=3, color=self.theme.info_color, opacity=0.6)
            ),
            row=row, col=col
        )
        
        # Add diagonal line
        min_val = min(theoretical_quantiles.min(), sample_quantiles.min())
        max_val = max(theoretical_quantiles.max(), sample_quantiles.max())
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val], y=[min_val, max_val],
                mode='lines',
                name='Normal Line',
                line=dict(color=self.theme.danger_color, dash='dash'),
                showlegend=False
            ),
            row=row, col=col
        )
    
    def _add_rolling_volatility(self, fig: go.Figure, returns: np.ndarray, dates: List[str], 
                               row: int, col: int, window: int = 30, periods_per_year: int = 252):
        """Add rolling volatility chart"""
        returns_series = pd.Series(returns)
        rolling_vol = returns_series.rolling(window).std() * np.sqrt(int(periods_per_year))  # Annualized
        
        fig.add_trace(
            go.Scatter(
                x=dates, y=rolling_vol,
                mode='lines',
                name=f'{window}D Rolling Vol',
                line=dict(color=self.theme.warning_color, width=1)
            ),
            row=row, col=col
        )
    
    def _add_returns_stats(self, fig: go.Figure, returns: np.ndarray, metrics: Dict):
        """Add returns statistics as annotations"""
        stat_lines: list[str] = []
        
        # Basic statistics
        stat_lines.append(f'Mean: {np.mean(returns):.3f}%')
        stat_lines.append(f'Std Dev: {np.std(returns):.3f}%')
        stat_lines.append(f'Skewness: {stats.skew(returns):.3f}')
        stat_lines.append(f'Kurtosis: {stats.kurtosis(returns):.3f}')
        
        # From metrics if available
        if metrics:
            if 'Sharpe' in metrics:
                stat_lines.append(f'Sharpe: {metrics["Sharpe"]:.3f}')
        
        # Add annotations
        y_pos = 0.95
        for stat in stat_lines[:5]:  # Limit to 5 stats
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
    
    def _add_distribution_stats(self, fig: go.Figure, returns: np.ndarray, metrics: Dict):
        """Add detailed distribution statistics"""
        stats_text = []
        
        # Distribution statistics
        mean_ret = np.mean(returns)
        std_ret = np.std(returns)
        skew_ret = stats.skew(returns)
        kurt_ret = stats.kurtosis(returns)
        
        stats_text.append(f'Mean: {mean_ret:.3f}%')
        stats_text.append(f'Std Dev: {std_ret:.3f}%')
        stats_text.append(f'Skewness: {skew_ret:.3f}')
        stats_text.append(f'Kurtosis: {kurt_ret:.3f}')
        
        # Percentiles
        p1, p5, p95, p99 = np.percentile(returns, [1, 5, 95, 99])
        stats_text.append(f'VaR 5%: {-p5:.3f}%')
        stats_text.append(f'VaR 1%: {-p1:.3f}%')
        
        # Normality test
        _, p_value = stats.jarque_bera(returns)
        normality = "Normal" if p_value > 0.05 else "Non-Normal"
        stats_text.append(f'Distribution: {normality}')
        
        # Add as text box
        text = '<br>'.join(stats_text)
        fig.add_annotation(
            text=text,
            xref='paper', yref='paper',
            x=0.98, y=0.98,
            xanchor='right', yanchor='top',
            showarrow=False,
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor='gray',
            borderwidth=1,
            font=dict(size=10)
        )
    
    def _create_empty_chart(self, message: str) -> go.Figure:
        """Create empty chart with message"""
        fig = self.create_figure(title='Returns Analysis')
        fig.add_annotation(
            text=message,
            xref='paper', yref='paper',
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        return fig
