"""
Equity curve and performance visualization
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from .core import ChartEngine, ChartTheme

class EquityCurveChart(ChartEngine):
    """Equity curve and performance charts"""
    
    def create(self, results: Dict[str, Any], metrics: Optional[Dict] = None, 
               benchmark: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create comprehensive equity curve chart
        
        Args:
            results: Backtest results from any PhotonTest engine
            metrics: Pre-calculated metrics (optional)
            benchmark: Benchmark results for comparison (optional)
            **kwargs: Additional chart options
        
        Returns:
            Plotly figure with equity curve and performance metrics
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data):
            return self._create_empty_chart("Insufficient data for equity curve")
        
        # Create subplots: equity curve + drawdown
        fig = make_subplots(
            rows=2, cols=1,
            row_heights=[0.7, 0.3],
            subplot_titles=['Equity Curve', 'Drawdown'],
            vertical_spacing=0.08,
            shared_xaxes=True
        )
        
        # Prepare data
        equity_curve = np.asarray(data['equity_curve'], dtype=float)
        dates = self.create_date_axis(len(equity_curve), kwargs.get('start_date'), dates=data.get('dates'))
        
        # Calculate drawdown for second subplot
        peak = np.maximum.accumulate(equity_curve)
        with np.errstate(divide='ignore', invalid='ignore'):
            drawdown = (equity_curve - peak) / peak * 100.0
        drawdown = np.nan_to_num(drawdown, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Main equity curve
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=equity_curve,
                mode='lines',
                name=data['strategy_name'],
                line=dict(color=self.theme.equity_color, width=2),
                hovertemplate='Date: %{x}<br>Equity: %{y:$,.0f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Add benchmark if provided
        if benchmark:
            benchmark_data = self.prepare_data(benchmark)
            if self.validate_data(benchmark_data):
                benchmark_equity = np.asarray(benchmark_data['equity_curve'], dtype=float)
                # Normalize benchmark to same starting value when possible.
                if (
                    benchmark_equity.size > 0
                    and np.isfinite(benchmark_equity[0])
                    and benchmark_equity[0] != 0
                    and np.isfinite(equity_curve[0])
                ):
                    benchmark_normalized = benchmark_equity * (equity_curve[0] / benchmark_equity[0])
                else:
                    benchmark_normalized = benchmark_equity
                
                fig.add_trace(
                    go.Scatter(
                        x=dates[:len(benchmark_normalized)],
                        y=benchmark_normalized,
                        mode='lines',
                        name='Benchmark',
                        line=dict(color=self.theme.benchmark_color, width=1, dash='dash'),
                        hovertemplate='Date: %{x}<br>Benchmark: %{y:$,.0f}<extra></extra>'
                    ),
                    row=1, col=1
                )
        
        # Drawdown chart
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=drawdown,
                mode='lines',
                name='Drawdown',
                fill='tozeroy',
                line=dict(color=self.theme.drawdown_color, width=1),
                fillcolor=f'rgba({",".join(map(str, self._hex_to_rgb(self.theme.drawdown_color)))}, 0.3)',
                hovertemplate='Date: %{x}<br>Drawdown: %{y:.2f}%<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Add performance annotations
        self._add_performance_annotations(fig, data['metrics'])
        
        # Update layout
        fig.update_layout(
            title=f'Performance Analysis - {data["strategy_name"]}',
            showlegend=True,
            hovermode='x unified'
        )
        
        # Update axes
        fig.update_xaxes(title_text='Date', row=2, col=1)
        fig.update_yaxes(title_text='Portfolio Value ($)', row=1, col=1, tickformat='$,.0f')
        # Drawdown values are already in percentage units (e.g. -27.5 means -27.5%).
        fig.update_yaxes(title_text='Drawdown (%)', row=2, col=1, tickformat='.1f')
        
        self.add_watermark(fig)
        return fig
    
    def create_multi_strategy(self, strategy_results: List[Dict], 
                            portfolio_metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create multi-strategy equity curve comparison
        
        Args:
            strategy_results: List of individual strategy results
            portfolio_metrics: Portfolio-level metrics (optional)
            **kwargs: Additional chart options
        
        Returns:
            Plotly figure comparing multiple strategies
        """
        if not strategy_results:
            return self._create_empty_chart("No strategy results provided")
        
        fig = self.create_figure(
            title='Multi-Strategy Performance Comparison',
            height=600
        )
        
        colors = px.colors.qualitative.Set1
        
        for i, results in enumerate(strategy_results):
            data = self.prepare_data(results)
            if not self.validate_data(data):
                continue
                
            equity_curve = np.array(data['equity_curve'])
            dates = self.create_date_axis(len(equity_curve), kwargs.get('start_date'), dates=data.get('dates'))
            strategy_name = data['strategy_name']
            
            # Normalize to starting value for comparison
            if len(equity_curve) < 2 or (not np.isfinite(equity_curve[0])) or equity_curve[0] == 0:
                continue
            normalized_equity = equity_curve / equity_curve[0] * 100000.0
            
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=normalized_equity,
                    mode='lines',
                    name=strategy_name,
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate=f'{strategy_name}<br>Date: %{{x}}<br>Value: %{{y:$,.0f}}<extra></extra>'
                )
            )
        
        # Add combined portfolio if metrics provided
        if portfolio_metrics and 'equity_curve' in portfolio_metrics:
            portfolio_equity = np.array(portfolio_metrics['equity_curve'])
            dates = self.create_date_axis(
                len(portfolio_equity),
                kwargs.get('start_date'),
                dates=portfolio_metrics.get('daily_dates') or portfolio_metrics.get('bar_dates'),
            )
            
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=portfolio_equity,
                    mode='lines',
                    name='Combined Portfolio',
                    line=dict(color='black', width=3),
                    hovertemplate='Portfolio<br>Date: %{x}<br>Value: %{y:$,.0f}<extra></extra>'
                )
            )
        
        fig.update_layout(
            yaxis_title='Portfolio Value ($)',
            xaxis_title='Date',
            hovermode='x unified'
        )
        
        self.add_watermark(fig)
        return fig

    def create_multi_strategy_percent(
        self,
        strategy_results: List[Dict[str, Any]],
        portfolio_result: Optional[Dict[str, Any]] = None,
        show_components: bool = True,
        weight_mode: str = "standalone",
        **kwargs
    ) -> go.Figure:
        """
        Create multi-strategy equity comparison chart in percentage space.

        Args:
            strategy_results: List of individual strategy engine results.
            portfolio_result: Optional portfolio-level result with an
                              equity_curve; if omitted, a combined curve
                              can be derived externally or left out.
            show_components: If True, plot one line per strategy in addition
                             to the portfolio curve. If False, only show the
                             portfolio curve.
            **kwargs: Additional chart options (e.g. start_date).

        Returns:
            Plotly figure with percentage equity curves.
        """
        if not strategy_results and not portfolio_result:
            return self._create_empty_chart("No strategy or portfolio results provided")

        fig = self.create_figure(
            title='Portfolio Performance (Cumulative % Return)',
            height=600
        )

        colors = px.colors.qualitative.Set1
        start_date = kwargs.get('start_date')

        # Per-strategy percentage curves:
        # - Prefer TWEQ-style equity if available (equity_curve_tweq)
        # - Fall back to engine equity_curve otherwise.
        # - Optionally scale by strategy weight (weight_mode='weighted').
        if show_components:
            for i, results in enumerate(strategy_results):
                data = self.prepare_data(results)
                if not self.validate_data(data):
                    continue

                # Prefer TWEQ equity if present and sensible
                tweq_curve = np.asarray(results.get("equity_curve_tweq") or [], dtype=float)
                if tweq_curve.size > 1 and np.isfinite(tweq_curve[0]) and tweq_curve[0] > 0:
                    base_curve = tweq_curve
                else:
                    base_curve = np.array(data['equity_curve'], dtype=float)

                if len(base_curve) < 2 or base_curve[0] == 0:
                    continue
                pct_curve = base_curve / base_curve[0] - 1.0

                # Optional weight scaling for contribution-style view
                w = float(results.get("tweq_weight", 1.0 / max(len(strategy_results), 1)))
                if weight_mode == "weighted":
                    pct_curve = pct_curve * w
                dates = self.create_date_axis(len(pct_curve), start_date, dates=data.get('dates'))
                strategy_name = data['strategy_name']

                fig.add_trace(
                    go.Scatter(
                        x=dates,
                        y=pct_curve,
                        mode='lines',
                        name=strategy_name,
                        line=dict(color=colors[i % len(colors)], width=2),
                        hovertemplate=f'{strategy_name}<br>Date: %{{x}}<br>Return: %{{y:.2%}}<extra></extra>'
                    )
                )

        # Portfolio curve
        if portfolio_result is not None:
            pdata = self.prepare_data(portfolio_result)
            if self.validate_data(pdata):
                peq = np.array(pdata['equity_curve'], dtype=float)
                if len(peq) >= 2 and peq[0] != 0:
                    pct_portfolio = peq / peq[0] - 1.0
                    dates = self.create_date_axis(len(pct_portfolio), start_date, dates=pdata.get('dates'))
                    pname = pdata.get('strategy_name') or 'PORTFOLIO'

                    fig.add_trace(
                        go.Scatter(
                            x=dates,
                            y=pct_portfolio,
                            mode='lines',
                            name=pname,
                            line=dict(color='black', width=3),
                            hovertemplate=f'{pname}<br>Date: %{{x}}<br>Return: %{{y:.2%}}<extra></extra>'
                        )
                    )

        fig.update_layout(
            yaxis_title='Cumulative Return (%)',
            xaxis_title='Date',
            hovermode='x unified'
        )
        fig.update_yaxes(tickformat='.1%')

        self.add_watermark(fig)
        return fig

    def create_multi_strategy_percent_rtstats(
        self,
        strategy_results: List[Dict[str, Any]],
        portfolio_result: Optional[Dict[str, Any]] = None,
        show_components: bool = True,
        weight_mode: str = "standalone",
        **kwargs,
    ) -> go.Figure:
        """
        Create multi-strategy cumulative % return chart using RealTest-style
        stats equity per strategy.

        This is analogous to ``create_multi_strategy_percent`` but prefers
        ``equity_curve_rtstats`` (or, if absent, ``equity_curve_alloc``)
        for per-strategy curves. The portfolio curve still uses the
        combined equity.
        """
        if not strategy_results and not portfolio_result:
            return self._create_empty_chart("No strategy or portfolio results provided")

        fig = self.create_figure(
            title="Per-Strategy Equity (RT-style, Cumulative % Return)",
            height=600,
        )

        colors = px.colors.qualitative.Set1
        start_date = kwargs.get("start_date")

        if show_components:
            for i, results in enumerate(strategy_results):
                data = self.prepare_data(results)
                if not self.validate_data(data):
                    continue

                # Prefer RT-stats style equity if available, then allocated
                # equity, then raw equity_curve as fallback.
                rt_curve = np.asarray(
                    results.get("equity_curve_rtstats")
                    or results.get("equity_curve_alloc")
                    or data.get("equity_curve", []),
                    dtype=float,
                )
                if rt_curve.size < 2 or rt_curve[0] == 0:
                    continue
                pct_curve = rt_curve / rt_curve[0] - 1.0

                if weight_mode == "weighted":
                    w = float(
                        results.get(
                            "tweq_weight",
                            1.0 / max(len(strategy_results), 1),
                        )
                    )
                    pct_curve = pct_curve * w

                dates = self.create_date_axis(len(pct_curve), start_date, dates=data.get('dates'))
                strategy_name = data["strategy_name"]

                fig.add_trace(
                    go.Scatter(
                        x=dates,
                        y=pct_curve,
                        mode="lines",
                        name=strategy_name,
                        line=dict(color=colors[i % len(colors)], width=2),
                        hovertemplate=(
                            f"{strategy_name}<br>Date: %{{x}}"
                            "<br>Return: %{y:.2%}<extra></extra>"
                        ),
                    )
                )

        # Portfolio curve (same as in create_multi_strategy_percent)
        if portfolio_result is not None:
            pdata = self.prepare_data(portfolio_result)
            if self.validate_data(pdata):
                peq = np.array(pdata["equity_curve"], dtype=float)
                if len(peq) >= 2 and peq[0] != 0:
                    pct_portfolio = peq / peq[0] - 1.0
                    dates = self.create_date_axis(len(pct_portfolio), start_date, dates=pdata.get('dates'))
                    pname = pdata.get("strategy_name") or "PORTFOLIO"

                    fig.add_trace(
                        go.Scatter(
                            x=dates,
                            y=pct_portfolio,
                            mode="lines",
                            name=pname,
                            line=dict(color="black", width=3),
                            hovertemplate=(
                                f"{pname}<br>Date: %{{x}}"
                                "<br>Return: %{y:.2%}<extra></extra>"
                            ),
                        )
                    )

        fig.update_layout(
            yaxis_title="Cumulative Return (%)",
            xaxis_title="Date",
            hovermode="x unified",
        )
        fig.update_yaxes(tickformat=".1%")

        self.add_watermark(fig)
        return fig
    
    def create_rolling_performance(self, results: Dict[str, Any], 
                                 window: Optional[int] = None, metrics: Optional[Dict] = None, **kwargs) -> go.Figure:
        """
        Create rolling performance metrics chart
        
        Args:
            results: Backtest results
            window: Rolling window size (defaults to periods_per_year)
            metrics: Pre-calculated metrics (optional)
            **kwargs: Additional options
        
        Returns:
            Plotly figure with rolling performance metrics
        """
        data = self.prepare_data(results, metrics)
        
        if not self.validate_data(data) or not data['calculator']:
            return self._create_empty_chart("Insufficient data for rolling analysis")
        
        calc = data['calculator']
        if window is None:
            window = int(getattr(calc, "periods_per_year", 252))
        if len(calc.returns) < window:
            return self._create_empty_chart(f"Need at least {window} periods for rolling analysis")
        
        # Calculate rolling metrics
        returns_series = pd.Series(calc.returns)
        # Align equity-derived rolling DD to return periods (len = len(returns)).
        equity_arr = np.asarray(calc.equity_curve, dtype=float)
        equity_series = pd.Series(equity_arr[1:] if equity_arr.size > 1 else equity_arr)
        ppy = int(getattr(calc, "periods_per_year", 252))
        rolling_return = returns_series.rolling(window).mean() * ppy * 100  # Annualized %
        rolling_vol = returns_series.rolling(window).std() * np.sqrt(ppy) * 100  # Annualized %
        with np.errstate(divide="ignore", invalid="ignore"):
            rolling_sharpe = rolling_return / rolling_vol
        rolling_sharpe = rolling_sharpe.replace([np.inf, -np.inf], np.nan)
        
        # Rolling max drawdown
        def window_drawdown(values):
            peaks = np.maximum.accumulate(values)
            with np.errstate(divide="ignore", invalid="ignore"):
                drawdowns = (values - peaks) / peaks * 100.0
            finite = drawdowns[np.isfinite(drawdowns)]
            return float(finite.min()) if finite.size else 0.0

        rolling_max_dd = equity_series.rolling(window).apply(window_drawdown, raw=True)
        
        metric_dates = data.get("metric_dates") or []
        equity_dates = data.get("equity_dates") or []
        n_returns = len(calc.returns)
        if len(metric_dates) >= n_returns + 1:
            ret_dates = metric_dates[-(n_returns + 1):][1:]
        elif len(metric_dates) >= n_returns:
            ret_dates = metric_dates[-n_returns:]
        elif len(equity_dates) >= n_returns + 1:
            ret_dates = equity_dates[-(n_returns + 1):][1:]
        elif len(equity_dates) >= n_returns:
            ret_dates = equity_dates[-n_returns:]
        else:
            ret_dates = None
        dates = self.create_date_axis(len(rolling_return), kwargs.get('start_date'), dates=ret_dates)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Rolling Return (%)', 'Rolling Volatility (%)', 
                          'Rolling Sharpe Ratio', 'Rolling Max Drawdown (%)'],
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # Rolling return
        fig.add_trace(
            go.Scatter(x=dates, y=rolling_return, name='Return',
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
        
        # Rolling max drawdown
        fig.add_trace(
            go.Scatter(x=dates, y=rolling_max_dd, name='Max DD',
                      line=dict(color=self.theme.danger_color)),
            row=2, col=2
        )
        
        fig.update_layout(
            title=f'Rolling Performance Analysis ({window}-Period Window)',
            showlegend=False,
            height=600
        )
        
        self.add_watermark(fig)
        return fig
    
    def _add_performance_annotations(self, fig: go.Figure, metrics: Dict):
        """Add key performance metrics as annotations"""
        if not metrics:
            return
        
        annotations = []
        y_pos = 0.95
        
        key_metrics = [
            ('Total Return', 'ROR', '%'),
            ('Sharpe Ratio', 'Sharpe', ''),
            ('Max Drawdown', 'MaxDD', '%'),
            ('Win Rate', 'PctWins', '%')
        ]
        
        for label, key, suffix in key_metrics:
            if key in metrics:
                value = metrics[key]
                if suffix == '%':
                    text = f'{label}: {value:.2%}'
                else:
                    text = f'{label}: {value:.2f}'
                
                annotations.append({
                    'text': text,
                    'xref': 'paper', 'yref': 'paper',
                    'x': 0.02, 'y': y_pos,
                    'showarrow': False,
                    'bgcolor': 'rgba(255,255,255,0.8)',
                    'bordercolor': 'gray',
                    'borderwidth': 1
                })
                y_pos -= 0.06
        
        self.add_annotations(fig, annotations)
    
    def _hex_to_rgb(self, hex_color: str) -> tuple:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def _create_empty_chart(self, message: str) -> go.Figure:
        """Create empty chart with message"""
        fig = self.create_figure(title='Equity Curve Chart')
        fig.add_annotation(
            text=message,
            xref='paper', yref='paper',
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        return fig
