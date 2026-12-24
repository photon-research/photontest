"""
Reporting helpers for multi-strategy / portfolio analysis.

Provides:
- calculate_stats: curated metrics Series for a single results dict
- PortfolioReport: convenience wrapper to compute and display stats table
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .calculator import MetricsCalculator, calendar_periods_per_year
from .portfolio_metrics import PortfolioMetrics


_DEFAULT_METRIC_COLUMNS: List[str] = [
    # Performance / risk core (ordering adjusted later)
    "Sharpe",
    "Sharpe_1y",
    "ROR",
    "ROR_1y",
    "Expectancy",
    "Expectancy_1Y",
    "RorToUlcerIndex",
    "RorToUlcerIndex_1y",
    # Additional metrics (kept for completeness; may not all be present)
    "Sortino",
    "Sortino_1y",
    "Volatility",
    "Volatility_1Y",
    "VaR99",
    "VaR99_1Y",
    "Skew",
    "MaxDD",
    "MaxDD_1y",
    "MAR",
    "MAR_1y",
    "Calmar",
    "Exits",
    "Trades_per_year",
    "PctWins",
    "AvgWin",
    "AvgLoss",
    "WinLen",
    "LossLen",
    "ProfitFactor",
    "TharpSQN",
    "MAE",
    "MFE",
    # Trading activity and cost (Turnover in times per year, TotalCosts in money)
    "Turnover",
    "TotalCosts",
    "CostDragPctYr",
    # These will be moved to the end in the final table
    "Trades_per_year",
    "Periods",
    "NetProfit",
]


def _report_unit_labels(columns) -> Dict[str, str]:
    fractions = {"PctWins", "VaR99", "VaR99_1Y"}
    percentages = {"ROR", "ROR_1y", "ROR_contrib", "MaxDD", "MaxDD_1y", "Volatility", "Volatility_1Y",
                   "CostDragPctYr"}
    return {column: f"{column} ({'fraction' if column in fractions else '%'})"
            for column in columns if column in fractions | percentages}


def _dark_report_cmap():
    try:
        import seaborn as sns
    except ModuleNotFoundError:
        return None
    return sns.dark_palette("#69d", reverse=False, as_cmap=True)


def calculate_metrics(
    results: Dict[str, Any],
    risk_free_rate: float = 0.0,
    periods_per_year: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Calculate comprehensive metrics for backtest results.

    This mirrors the top-level calculate_metrics API but is defined
    here to avoid circular imports between metrics.__init__ and this module.
    """
    calculator = MetricsCalculator(results, risk_free_rate, periods_per_year)
    return calculator.calculate_all()


def calculate_portfolio_metrics(
    portfolio_results: Union[Iterable[Dict[str, Any]], Dict[str, Any]],
    risk_free_rate: float = 0.0,
    periods_per_year: Optional[int] = None,
    *, portfolio_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Calculate portfolio-level metrics from an authoritative portfolio result.
    """
    portfolio_calc = PortfolioMetrics(portfolio_results, risk_free_rate, periods_per_year, portfolio_result=portfolio_result)
    return portfolio_calc.calculate_all()


def calculate_stats(
    results: Dict[str, Any],
    risk_free_rate: float = 0.0,
    periods_per_year: Optional[int] = None,
    metric_keys: Optional[Sequence[str]] = None,
) -> pd.Series:
    """
    Calculate a curated set of metrics for a single strategy or portfolio.

    This is a thin wrapper around ``calculate_metrics`` that returns a
    pandas Series with a stable column ordering suitable for tabular
    comparison across strategies.
    """
    all_metrics = calculate_metrics(
        results,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    keys = list(metric_keys) if metric_keys is not None else _DEFAULT_METRIC_COLUMNS
    data: Dict[str, Any] = {}
    for key in keys:
        if key in all_metrics:
            data[key] = all_metrics[key]
    return pd.Series(data)


class PortfolioReport:
    """Convenience wrapper for multi-strategy / portfolio diagnostics."""

    def __init__(
        self,
        per_strategy_results: Iterable[Dict[str, Any]],
        portfolio_result: Optional[Dict[str, Any]] = None,
        risk_free_rate: float = 0.0,
        periods_per_year: Optional[int] = None,
        metric_keys: Optional[Sequence[str]] = None,
        use_tweq_equity: bool = True,
        use_weighted_metrics: bool = True,
    ):
        self.per_strategy_results: List[Dict[str, Any]] = list(per_strategy_results)
        if portfolio_result is None:
            raise ValueError("portfolio_result is required; strategy curves cannot be aligned by position")
        self.portfolio_result: Dict[str, Any] = portfolio_result
        self.risk_free_rate = risk_free_rate
        # None: each result annualizes on its own data calendar; the attribute reports the book's basis.
        self._explicit_periods_per_year = periods_per_year
        self.periods_per_year = (int(periods_per_year) if periods_per_year is not None else calendar_periods_per_year(
            portfolio_result.get("bar_dates"), portfolio_result.get("trading_days_per_year"),
            portfolio_result.get("session_labels")))
        self.metric_keys = list(metric_keys) if metric_keys is not None else None
        self.use_tweq_equity = use_tweq_equity
        self.use_weighted_metrics = use_weighted_metrics
        self._stats_df: Optional[pd.DataFrame] = None

    def _strategy_name_from_result(self, result: Dict[str, Any], index: int) -> str:
        name = result.get("strategy_name") or result.get("name")
        if isinstance(name, str) and name:
            return name
        return f"Strategy{index + 1}"

    def calculate_stats(self, refresh: bool = False) -> pd.DataFrame:
        """
        Calculate statistics for all strategies and the combined portfolio.

        Returns a DataFrame indexed by strategy / portfolio name.
        """
        if self._stats_df is not None and not refresh:
            return self._stats_df

        rows: List[pd.Series] = []
        index: List[str] = []

        keys = self.metric_keys if self.metric_keys is not None else _DEFAULT_METRIC_COLUMNS

        # Per-strategy stats
        for idx, res in enumerate(self.per_strategy_results):
            name = self._strategy_name_from_result(res, idx)

            metrics_input = res
            # When available and enabled, prefer TWEQ equity for per-strategy
            # metrics; this reflects strategy-only performance while the
            # portfolio row still uses the combined equity.
            if self.use_tweq_equity and isinstance(res, dict) and "equity_curve_tweq" in res:
                raw_tweq_curve = res.get("equity_curve_tweq")
                tweq_curve = np.asarray(raw_tweq_curve if raw_tweq_curve is not None else [], dtype=float)
                if tweq_curve.size > 1:
                    valid = np.isfinite(tweq_curve) & (tweq_curve > 0)
                    if valid.any():
                        start = int(np.argmax(valid))
                        trimmed = tweq_curve[start:]
                        if trimmed.size > 1 and trimmed[0] > 0:
                            metrics_input = {key: value for key, value in res.items() if key != "equity_curve_percent"}
                            metrics_input["equity_curve"] = trimmed.tolist()
                            metrics_input["initial_capital"] = float(trimmed[0])
                            metrics_input["final_equity"] = float(trimmed[-1])

            series = calculate_stats(
                metrics_input,
                risk_free_rate=self.risk_free_rate,
                periods_per_year=self._explicit_periods_per_year,
                metric_keys=keys,
            )

            # Optional contribution-style metrics scaled by strategy weight
            if self.use_weighted_metrics:
                try:
                    w = float(res.get("tweq_weight", 1.0 / max(len(self.per_strategy_results), 1)))
                    if "ROR" in series:
                        series["ROR_contrib"] = w * series["ROR"]
                    if "NetProfit" in series:
                        series["NetProfit_contrib"] = w * series["NetProfit"]
                except Exception:
                    pass

            rows.append(series)
            index.append(name)

        # Portfolio stats
        portfolio_name = "PORTFOLIO"
        portfolio_series = calculate_stats(
            self.portfolio_result,
            risk_free_rate=self.risk_free_rate,
            periods_per_year=self._explicit_periods_per_year,
            metric_keys=keys,
        )

        rows.append(portfolio_series)
        index.append(portfolio_name)

        df = pd.DataFrame(rows, index=index)

        # Reorder columns and drop internal metrics for final output
        if not df.empty:
            # Drop metrics that look "internal" (leading underscore)
            cols = [c for c in df.columns if not str(c).startswith("_")]

            # Preferred leading order
            lead_order = [
                "Sharpe",
                "Sharpe_1y",
                "ROR",
                "ROR_1y",
                "Expectancy",
                "Expectancy_1Y",
                "RorToUlcerIndex",
                "RorToUlcerIndex_1y",
            ]
            # Trailing order (Trades_per_year just before Periods)
            tail_order = ["Trades_per_year", "Periods", "NetProfit"]

            lead = [c for c in lead_order if c in cols]
            tail = [c for c in tail_order if c in cols]
            middle = [c for c in cols if c not in lead and c not in tail]

            ordered_cols = lead + middle + tail
            df = df[ordered_cols]

            # Scale ROR-style columns to percentage units for display/table
            for col in ["ROR", "ROR_1y", "ROR_contrib"]:
                if col in df.columns:
                    df[col] = df[col] * 100.0

        self._stats_df = df
        return df

    def display_stats(
        self,
        axis: int = 0,
        dark: bool = True,
    ) -> pd.DataFrame:
        """
        Display the statistics table with background gradient highlighting.

        In notebook environments this uses ``display``; in plain scripts it
        falls back to printing and returns the DataFrame.
        """
        df = self.calculate_stats()
        try:
            from IPython.display import display  # type: ignore

            if dark:
                # Use a dark-friendly gradient so white text remains readable
                cmap = _dark_report_cmap()
                if cmap is None:
                    styled = df.style.background_gradient(axis=axis)
                else:
                    styled = df.style.background_gradient(cmap=cmap, axis=axis)
                styles = [
                    {
                        "selector": "th",
                        "props": [("background-color", "#222222"), ("color", "#eeeeee")],
                    },
                ]
                styled = styled.set_table_styles(styles)
                styled = styled.set_properties(**{"color": "#eeeeee"})
            else:
                styled = df.style.background_gradient(axis=axis)

            unit_labels = _report_unit_labels(df.columns)
            styled = styled.format_index(lambda column: unit_labels.get(column, column), axis=1)
            display(styled)
        except Exception:
            print(df.rename(columns=_report_unit_labels(df.columns)))
        return df


def build_portfolio_report(
    per_strategy_results: Iterable[Dict[str, Any]],
    portfolio_result: Optional[Dict[str, Any]] = None,
    risk_free_rate: float = 0.0,
    periods_per_year: Optional[int] = None,
    metric_keys: Optional[Sequence[str]] = None,
    use_tweq_equity: bool = True,
) -> PortfolioReport:
    """
    Convenience constructor for PortfolioReport.

    Parameters closely mirror the PortfolioReport constructor to keep
    the top-level API simple for notebooks.
    """
    return PortfolioReport(
        per_strategy_results=per_strategy_results,
        portfolio_result=portfolio_result,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
        metric_keys=metric_keys,
        use_tweq_equity=use_tweq_equity,
    )


def show_portfolio_report(
    results_or_report: Union[Iterable[Dict[str, Any]], PortfolioReport],
    risk_free_rate: float = 0.0,
    periods_per_year: Optional[int] = None,
    show_components: bool = True,
    show_drawdown: bool = True,
    start_date: Optional[str] = None,
    dark_theme: bool = True,
    use_tweq_equity: bool = True,
    show_equity_tweq: bool = True,
    show_equity_rtstats: bool = True,
) -> PortfolioReport:
    """
    High-level helper: show portfolio equity, optional drawdown, and stats table.

    Accepts either:
        - an iterable of engine results dicts (per-strategy and optionally
          a portfolio result with strategy_name == "PORTFOLIO"), or
        - an existing PortfolioReport instance.

    Returns the PortfolioReport used, so callers can further inspect
    ``report.calculate_stats()`` or reuse the underlying results.
    """
    if isinstance(results_or_report, PortfolioReport):
        report = results_or_report
    else:
        per_strategy: List[Dict[str, Any]] = []
        portfolio_result: Optional[Dict[str, Any]] = None
        for res in results_or_report:
            name = res.get("strategy_name")
            if name == "PORTFOLIO":
                portfolio_result = res
            else:
                per_strategy.append(res)
        report = build_portfolio_report(
            per_strategy_results=per_strategy,
            portfolio_result=portfolio_result,
            risk_free_rate=risk_free_rate,
            periods_per_year=periods_per_year,
            use_tweq_equity=use_tweq_equity,
        )

    # Lazy import to avoid hard dependency at module import time
    try:
        from ..charts import (
            create_portfolio_equity_percent,
            create_portfolio_equity_percent_rtstats,
            create_drawdown_chart,
        )
    except Exception:
        create_portfolio_equity_percent = None  # type: ignore[assignment]
        create_portfolio_equity_percent_rtstats = None  # type: ignore[assignment]
        create_drawdown_chart = None  # type: ignore[assignment]

    per_strategy_results = report.per_strategy_results
    portfolio_result = report.portfolio_result

    if create_portfolio_equity_percent is not None and show_equity_tweq:
        try:
            fig_eq = create_portfolio_equity_percent(
                per_strategy_results,
                portfolio_result=portfolio_result,
                show_components=show_components,
                weight_mode="weighted" if use_tweq_equity else "standalone",
                start_date=start_date,
            )
            fig_eq.show()
        except Exception:
            pass

    # Optional RealTest-style per-strategy equity view beneath the primary chart.
    if (
        create_portfolio_equity_percent_rtstats is not None
        and show_equity_rtstats
    ):
        try:
            fig_eq_rt = create_portfolio_equity_percent_rtstats(
                per_strategy_results,
                portfolio_result=portfolio_result,
                show_components=show_components,
                # Stats-style curves are naturally standalone; keep them
                # unweighted by default.
                weight_mode="standalone",
                start_date=start_date,
            )
            fig_eq_rt.show()
        except Exception:
            pass

    if show_drawdown and portfolio_result is not None and create_drawdown_chart is not None:
        try:
            fig_dd = create_drawdown_chart(portfolio_result, start_date=start_date)
            fig_dd.show()
        except Exception:
            pass

    report.display_stats(dark=dark_theme)
    return report
