"""An ``Ensemble`` block (B26) seen as one and as its parts, from one run's P&L attribution (S7).

``ensemble_view(run_result, script)`` reads a run made with ``include_pnl_attribution=True`` and returns, per
ensemble block in ``script.ensembles`` (empty for a script without one):

- ``whole``: the block's auto StatsGroup, named after the block, which holds every copy;
- ``copies``: each copy with its axis values;
- ``pnl`` and ``contributions``: daily P&L and daily contribution returns (P&L divided by the prior day's book
  equity, summed per day, the B18 book report basis), one column for the whole and one per copy;
- ``grids``: per pair of axes (or the one axis) the copies laid out by their axis values. A cell holds the copies
  with those two values, their daily contributions added; with two axes that is one copy.

Metrics per whole, copy and cell: total P&L, annualized mean contribution (x252) and Sharpe of the contribution
returns for the full run, 2018+ and 2025+, and the recency-weighted Sharpe (4-year half-life) of the contribution
returns compounded into an equity curve. They are in-book contributions, not the copy run alone.

The grid only describes the one run. Nothing is picked: there is no plateau score, no best cell and no slice over
a third axis. No engine calls.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from photontest.metrics.calculator import calendar_periods_per_year
from photontest.research.book_report import PERIODS, _contributions
from photontest.research.script_robustness import _hl_sharpe, _sharpe

GRID_METRICS = ("annual_full", "sharpe_full")


def _daily_pnl(attribution, key):
    dates = pd.to_datetime(attribution["dates"])
    frame = pd.DataFrame({name: np.asarray(values, dtype=float) for name, values in attribution[key].items()},
                         index=dates)
    return frame.groupby(dates.normalize()).sum()


def contribution_metrics(contrib: pd.Series, pnl: pd.Series | None = None) -> dict[str, Any]:
    """Total P&L, annualized mean contribution and Sharpe per period, and the half-life Sharpe of one series."""
    metrics: dict[str, Any] = {"pnl": float(pnl.sum()) if pnl is not None else float("nan")}
    periods = calendar_periods_per_year(contrib.index)
    for period, start in PERIODS.items():
        part = contrib if start is None else contrib[contrib.index >= start]
        metrics[f"annual_{period}"] = float(part.mean() * periods) if len(part) else float("nan")
        metrics[f"sharpe_{period}"] = _sharpe(part.to_numpy(), periods) if len(part) else float("nan")
    # The first day's return is kept by starting the compounded curve at 1.0 on that day.
    equity = np.r_[1.0, np.cumprod(1.0 + contrib.to_numpy())]
    dates = [contrib.index[0], *contrib.index] if len(contrib) else []
    metrics["hl_sharpe"] = _hl_sharpe([str(d) for d in dates], equity.tolist())
    return metrics


def _grid(axes, copies, contrib):
    labels = [label for label, _ in axes]
    values = dict(axes)
    shape = [len(values[label]) for label in labels]
    cells: dict[tuple, list[str]] = {}
    for name, axis_values in copies:
        key = tuple(values[label].index(axis_values[label]) for label in labels)
        cells.setdefault(key, []).append(name)
    out: dict[str, Any] = {"axes": {label: list(values[label]) for label in labels}}
    grids = {metric: np.full(shape, np.nan) for metric in GRID_METRICS}
    counts = np.zeros(shape, dtype=int)
    for key, names in cells.items():
        metrics = contribution_metrics(contrib[names].sum(axis=1))
        for metric in GRID_METRICS:
            grids[metric][key] = metrics[metric]
        counts[key] = len(names)
    out.update({metric: grid.tolist() for metric, grid in grids.items()})
    out["copies"] = counts.tolist()
    return out


def ensemble_view(run_result, script) -> dict[str, Any]:
    """Per ensemble block: the whole, its copies and the axis grids; see the module docstring."""
    ensembles = getattr(script, "ensembles", ())
    if not ensembles:
        return {}
    attribution = getattr(run_result, "pnl_attribution", run_result)
    if not attribution:
        raise ValueError("ensemble_view needs a run made with include_pnl_attribution=True")
    contrib_copies = _contributions(attribution, "by_strategy")
    contrib_groups = _contributions(attribution, "by_stats_group")
    pnl_copies = _daily_pnl(attribution, "by_strategy")
    pnl_groups = _daily_pnl(attribution, "by_stats_group")
    view = {}
    for ensemble in ensembles:
        block = ensemble.block
        names = [name for name, _ in ensemble.copies]
        contrib = pd.concat([contrib_groups[[block]], contrib_copies[names]], axis=1)
        pnl = pd.concat([pnl_groups[[block]], pnl_copies[names]], axis=1)
        axes = [(label, list(values)) for label, values in ensemble.axes]
        copies = [(name, dict(values)) for name, values in ensemble.copies]
        pairs = [(a,) for a, _ in axes] if len(axes) == 1 else \
            [(axes[i][0], axes[j][0]) for i in range(len(axes)) for j in range(i + 1, len(axes))]
        view[block] = {
            "axes": axes,
            "whole": {"name": block, "metrics": contribution_metrics(contrib[block], pnl[block])},
            "copies": [{"name": name, "axes": values, "metrics": contribution_metrics(contrib[name], pnl[name])}
                       for name, values in copies],
            "pnl": pnl, "contributions": contrib,
            "grids": {pair: _grid([(label, dict(axes)[label]) for label in pair], copies, contrib) for pair in pairs},
        }
    return view


def ensemble_table(block_view: dict[str, Any]) -> pd.DataFrame:
    """One row for the whole, then its copies indented underneath; axis values, P&L and the metrics."""
    labels = [label for label, _ in block_view["axes"]]
    rows = [{"name": block_view["whole"]["name"], **{label: "all" for label in labels},
             **block_view["whole"]["metrics"]}]
    rows += [{"name": " " + copy["name"], **copy["axes"], **copy["metrics"]} for copy in block_view["copies"]]
    return pd.DataFrame(rows)


def ensemble_figures(view: dict[str, Any]) -> dict[str, list]:
    """Plotly figures (dark template) per block: a heatmap per axis pair, a bar chart for a one-axis block."""
    import plotly.graph_objects as go

    figures = {}
    for block, block_view in view.items():
        figures[block] = []
        for pair, grid in block_view["grids"].items():
            sharpe, annual = np.asarray(grid["sharpe_full"]), np.asarray(grid["annual_full"])
            text = [f"{a:.2%}" if np.isfinite(a) else "" for a in annual.ravel()]
            if len(pair) == 1:
                figure = go.Figure(go.Bar(x=grid["axes"][pair[0]], y=sharpe, text=text, textposition="outside"))
                figure.update_layout(xaxis_title=pair[0], yaxis_title="Sharpe of in-book contribution")
            else:
                figure = go.Figure(go.Heatmap(
                    z=sharpe, x=grid["axes"][pair[1]], y=grid["axes"][pair[0]],
                    text=np.asarray(text, dtype=object).reshape(sharpe.shape), texttemplate="%{z:.2f}<br>%{text}",
                    colorscale="Viridis", colorbar={"title": "Sharpe"}))
                figure.update_layout(xaxis_title=pair[1], yaxis_title=pair[0])
            figure.update_xaxes(type="category")
            if len(pair) == 2:
                figure.update_yaxes(type="category")
            figure.update_layout(template="plotly_dark",
                                 title=f"{block}: Sharpe and annual contribution by {' x '.join(pair)}, full period")
            figures[block].append(figure)
    return figures
