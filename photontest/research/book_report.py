"""Book report for a multi-sleeve RTS script (B18), with the netting view of opposing legs (A2).

``build_book_report(script, ...)`` runs the book once with P&L attribution and once per unit (a StatsGroup, or a
Strategy with ``units="strategies"``) with that unit's Strategy blocks removed, and returns plain data:

- ``leave_one_out``: per unit and period (full, 2018+, 2025+) the mean daily return of the book minus the book
  without the unit, annualized (x252, or x365 on data that trades on weekends: ``periods_per_year``), with a
  Newey-West t-statistic. This is the kill/resize evidence.
- ``null_controls``: the identity control runs the book through the same Strategy-subset transformation with
  nothing removed and must equal the book exactly, else the report raises. ``inactive_control=True`` also adds a
  never-trading Strategy (``EntrySetup: 0``); use it only where adding a Strategy keeps the allocation declarations
  valid (StartPercent splits and literal Allocations depend on the Strategy list).
- ``core``: the core each run used and any fallback (also listed in ``warnings``).
- ``contributions``: daily contribution returns per unit (P&L / prior day's book equity) and the book's return.
- ``stress``, ``conditional``: unit contributions inside stress episodes, on the benchmark's worst 5% days and
  while the benchmark was more than 10% below its high at the previous close. Sums of contributions are a
  ``linear_proxy``: they rank attention only.
- ``beta``: per unit from its contribution returns compounded into an equity curve, against the benchmark close,
  through ``calculate_benchmark_metrics`` ("n/a" when it refuses).
- ``capacity``: each fill's value, scaled from the book's starting capital to ``account_size``, as a part of its symbol's
  usual day (``research.capacity``, as in ``photontest robust``); p50/p95/max per unit. None when the data has no volume.
- ``netting``: per symbol per day the gross exposure sum|position| x C against the netted |sum position| x C,
  and the commission opposite fills sharing a symbol, bar and fill time (open and close apart) would save:
  min(buy, sell) shares at each side's commission per share. That saving is a linear-cost estimate.
- ``ensembles`` (only for a script with an ``Ensemble`` block, B26): each block as one and as its copies, from the
  book run's attribution (``photontest.research.ensemble_view``). An ensemble block counts as one Strategy unit.

``write_book_report_html(report, path, layout)`` writes one dark standalone page. ``layout`` is the workspace's
``report_table_layout`` module, passed in so PhotonTest never imports a workspace path.
"""
from __future__ import annotations

import html
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.metrics.calculator import calendar_periods_per_year
from photontest.research.capacity import of_usual_day, order_fills
from photontest.rts_variants import _snapshot, _strategy_groups, book_family, execute_plan, script_holdout, variant_source

PERIODS = {"full": None, "2018+": "2018-01-01", "2025+": "2025-01-01"}
DEFAULT_EPISODES = {
    "2008 GFC": ("2008-09-15", "2009-03-09"),
    "2011 downgrade": ("2011-07-22", "2011-10-03"),
    "2015 August": ("2015-08-17", "2015-08-25"),
    "2018 Volmageddon": ("2018-01-26", "2018-02-08"),
    "2018 Q4": ("2018-10-01", "2018-12-31"),
    "2020 Covid crash": ("2020-02-19", "2020-03-23"),
    "2022 H1": ("2022-01-01", "2022-06-30"),
    "2025 tariff shock": ("2025-04-02", "2025-04-08"),
}
IDENTITY = "Null control (identity)"
INACTIVE = "Null control (inactive strategy)"
_RUN_KWARGS = {"data", "engine_options", "source_text"}


def newey_west_t(values: Sequence[float], lags: int | None = None) -> tuple[float, int]:
    """t-statistic of the mean with a Bartlett-weighted Newey-West variance; lags floor(4 (T/100)^(2/9))."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if lags is None:
        lags = int(math.floor(4 * (n / 100) ** (2 / 9))) if n else 0
    if n < 2:
        return float("nan"), lags
    d = x - x.mean()
    variance = float(d @ d) / n
    for lag in range(1, min(lags, n - 1) + 1):
        variance += 2 * (1 - lag / (lags + 1)) * float(d[lag:] @ d[:-lag]) / n
    if variance <= 0:
        return float("nan"), lags
    return float(x.mean() / math.sqrt(variance / n)), lags


def null_control_delta(book: Mapping[str, list], control: Mapping[str, list], name: str = "identity") -> float:
    """Largest absolute difference between two daily equity curves ({dates, values}); raises unless exactly 0."""
    if list(book["dates"]) != list(control["dates"]):
        raise RuntimeError(f"Null control ({name}) failed: its dates differ from the book's")
    diff = max((abs(a - b) for a, b in zip(book["values"], control["values"])), default=0.0)
    if diff != 0.0:
        raise RuntimeError(f"Null control ({name}) failed: it moved the book's equity by up to {diff!r}; "
                           "the leave-one-out deltas are not trustworthy")
    return 0.0


def _daily_equity(portfolio: Mapping[str, Any]) -> dict[str, list]:
    # The same daily curve rts_variants.run_variant reports, so control and book compare exactly.
    from photontest.metrics.calculator import calendar_dates
    daily_result = portfolio
    if portfolio.get("is_intraday"):
        from photontest.metrics.intraday_aggregation import aggregate_results_to_daily
        daily_result = aggregate_results_to_daily(portfolio)
    dates = calendar_dates(daily_result.get("daily_dates", daily_result["bar_dates"]))
    daily = pd.Series(daily_result["equity_curve"], index=dates).groupby(dates.normalize()).last()
    curve = {"dates": [d.date().isoformat() for d in daily.index], "values": daily.tolist()}
    return json.loads(json.dumps(curve))


def _returns(curve: Mapping[str, list]) -> pd.Series:
    return pd.Series(curve["values"], index=pd.to_datetime(curve["dates"]), dtype=float).pct_change().dropna()


def _fills(trades, data, dates):
    """One row per fill: bar, date, symbol, strategy, direction (+1 buy, -1 sell), shares, price, value,
    commission and fill time (the trade's timestamp, else open or close by the fill price; None for intrabar)."""
    opens = data["O"] if "O" in data.columns else None
    closes = data["C"]
    rows = []
    for trade in trades:
        if trade.get("tracker"):
            continue
        sign = 1 if trade.get("side", "long") == "long" else -1
        shares = float(trade["shares"])
        point_value = float(trade.get("point_value", 1.0) or 1.0)
        for leg, direction in (("entry", sign), ("exit", -sign)):
            bar = int(trade[f"{leg}_date"])
            if not 0 <= bar < len(dates):
                continue
            key = (dates[bar], trade["symbol"])
            price = float(trade.get(f"{leg}_price", float("nan")))
            raw = float(trade.get(f"raw_{leg}_price", price))
            stamp = trade.get(f"{leg}_timestamp")
            if stamp is not None:
                when = str(stamp)
            else:
                at_open = opens is not None and key in opens.index and bool(np.isclose(raw, float(opens[key]), rtol=1e-6))
                at_close = key in closes.index and bool(np.isclose(raw, float(closes[key]), rtol=1e-6))
                # An open == close bar cannot tell the two fills apart; they share one fill time.
                when = "open_or_close" if at_open and at_close else "open" if at_open else "close" if at_close else None
            rows.append({"bar": bar, "date": dates[bar], "symbol": trade["symbol"],
                         "strategy": trade.get("strategy", trade.get("strategy_name")), "direction": direction,
                         "shares": shares, "point_value": point_value,
                         "value": abs(shares * price * point_value),
                         "commission": float(trade.get(f"{leg}_commission", 0.0) or 0.0), "when": when})
    return pd.DataFrame(rows, columns=["bar", "date", "symbol", "strategy", "direction", "shares", "point_value",
                                       "value", "commission", "when"])


def netting_view(trades: Sequence[Mapping[str, Any]], data: pd.DataFrame, bar_dates: Sequence[Any],
                 equity: Sequence[float] | None = None) -> dict[str, Any]:
    """Gross against netted exposure per symbol and day, and the commission opposite fills would save.

    ``trades`` carry bar indices into ``bar_dates`` (as engine results do); a position is held at the close of
    its entry bar through the bar before its exit bar. ``data`` is the (date, symbol) panel with ``C`` (and
    ``O`` for telling open from close fills). ``equity`` per bar adds the exposure as a share of equity.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(list(bar_dates)))
    fills = _fills(trades, data, dates)
    days = dates.normalize()
    if fills.empty:
        daily = pd.DataFrame({"gross": 0.0, "netted": 0.0}, index=days.unique())
        by_symbol = pd.DataFrame(columns=["mean_gross", "mean_netted", "offset_share", "commission_saved"])
        return {"daily": daily, "by_symbol": by_symbol,
                "summary": {"mean_gross": 0.0, "mean_netted": 0.0, "offset_share": float("nan"),
                            "commission_saved": 0.0, "commission_total": 0.0,
                            "commission_basis": "linear_cost_estimate"}}
    # Signed position change of each fill, per strategy; cumulated per symbol and strategy.
    fills["dq"] = fills["direction"] * fills["shares"] * fills["point_value"]
    changes = fills.groupby(["symbol", "strategy", "bar"])["dq"].sum()
    positions = changes.groupby(level=["symbol", "strategy"]).cumsum().unstack("strategy")
    positions = positions.groupby(level="symbol").ffill().fillna(0.0)
    positions = positions.where(positions.abs() > 1e-9, 0.0)
    n = len(dates)
    gross = positions.abs().sum(axis=1).unstack("symbol").reindex(range(n)).ffill().fillna(0.0)
    netted = positions.sum(axis=1).abs().unstack("symbol").reindex(range(n)).ffill().fillna(0.0)
    close = data["C"].astype(float).unstack("symbol").reindex(dates).reindex(columns=gross.columns).ffill()
    close.index = range(n)
    gross_value = (gross * close).fillna(0.0)
    netted_value = (netted * close).fillna(0.0)
    gross_daily = gross_value.groupby(days).last()
    netted_daily = netted_value.groupby(days).last()
    daily = pd.DataFrame({"gross": gross_daily.sum(axis=1), "netted": netted_daily.sum(axis=1)})
    if equity is not None:
        eq = pd.Series(np.asarray(equity, dtype=float)).groupby(days).last()
        daily["gross_share"] = daily["gross"] / eq
        daily["netted_share"] = daily["netted"] / eq

    # Opposite fills of one symbol at one bar and fill time; intrabar fills (None) never net.
    saved = {}
    for (symbol, _bar, _when), group in fills.dropna(subset=["when"]).groupby(["symbol", "bar", "when"]):
        buys, sells = group[group["direction"] > 0], group[group["direction"] < 0]
        matched = min(buys["shares"].sum(), sells["shares"].sum())
        if matched > 0:
            saved[symbol] = saved.get(symbol, 0.0) + (matched / buys["shares"].sum() * buys["commission"].sum()
                                                      + matched / sells["shares"].sum() * sells["commission"].sum())
    by_symbol = pd.DataFrame({"mean_gross": gross_daily.mean(), "mean_netted": netted_daily.mean()})
    by_symbol["offset_share"] = 1 - by_symbol["mean_netted"] / by_symbol["mean_gross"].where(by_symbol["mean_gross"] > 0)
    by_symbol["commission_saved"] = pd.Series(saved, dtype=float).reindex(by_symbol.index).fillna(0.0)
    by_symbol = by_symbol.sort_values(["commission_saved", "mean_gross"], ascending=False)
    total_gross = float(daily["gross"].sum())
    summary = {"mean_gross": float(daily["gross"].mean()), "mean_netted": float(daily["netted"].mean()),
               "offset_share": 1 - float(daily["netted"].sum()) / total_gross if total_gross > 0 else float("nan"),
               "commission_saved": float(sum(saved.values())), "commission_total": float(fills["commission"].sum()),
               "commission_basis": "linear_cost_estimate"}
    if equity is not None:
        summary.update(mean_gross_share=float(daily["gross_share"].mean()),
                       mean_netted_share=float(daily["netted_share"].mean()))
    return {"daily": daily, "by_symbol": by_symbol, "summary": summary}


def capacity_table(trades: Sequence[Mapping[str, Any]], data: pd.DataFrame, bar_dates: Sequence[Any],
                   units: Mapping[str, Sequence[str]], *, scale: float = 1.0) -> pd.DataFrame | None:
    """Fill value x ``scale`` as a part of its symbol's usual day: p50, p95 and max per unit (None without volume)."""
    fills = order_fills(trades, bar_dates)
    if (parts := of_usual_day(fills, data)) is None:
        return None
    fills["ratio"] = parts * scale
    rows = []
    for unit, members in units.items():
        ratio = fills.loc[fills["strategy"].isin(list(members)), "ratio"].dropna().to_numpy()
        rows.append({"unit": unit, "fills": len(ratio),
                     "p50": float(np.percentile(ratio, 50)) if len(ratio) else float("nan"),
                     "p95": float(np.percentile(ratio, 95)) if len(ratio) else float("nan"),
                     "max": float(ratio.max()) if len(ratio) else float("nan")})
    return pd.DataFrame(rows, columns=["unit", "fills", "p50", "p95", "max"])


def _load_frame(path, parsed, index, data, engine_options):
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.realtest_execution import _raise_rts_refusal, _rts_data_spec, _rts_input_bindings
    from photontest.rts_check import script_default_data
    from photontest.rts_import import import_rts

    default = script_default_data(parsed, data)
    aside = script_holdout(path, index, parsed, default)
    config, notes = import_rts(path, _script=parsed, file_bindings=_rts_input_bindings(parsed, None), default_data=default,
                               holdout_start=aside)
    _raise_rts_refusal(index, notes, config)
    return load_data(_rts_data_spec(config, engine_options), holdout_start=aside)


def _run_book(path, parsed, source_text, data, engine_options, frame):
    from photontest.realtest_execution import run_rts

    with tempfile.TemporaryDirectory(prefix="book-report-") as folder:
        # Exports go to a scratch folder, as in run_variant, so both runs do the same work.
        fields = parsed.source_model.execution_settings.raw_fields
        bindings = {value.strip('"'): str(Path(folder) / f"{key}.csv") for key, value in fields.items()
                    if key.casefold().startswith("save") and key.casefold().endswith("as")}
        return run_rts(path, source_text=source_text, data=data, engine_options=engine_options,
                       _loaded_data=frame, output_dir=folder, file_bindings=bindings,
                       include_pnl_attribution=True, trial_log=False)


def _contributions(attribution, key):
    prior = np.asarray(attribution["contribution_prior_equity"], dtype=float)
    dates = pd.to_datetime(attribution["dates"])

    def share(values):
        values = np.asarray(values, dtype=float)
        return np.divide(values, prior, out=np.zeros_like(values), where=prior != 0)

    frame = pd.DataFrame({name: share(values) for name, values in attribution[key].items()}, index=dates)
    frame.insert(0, "Book", share(attribution["portfolio_pnl"]))
    return frame.groupby(dates.normalize()).sum()


def _benchmark_close(benchmark, data):
    if isinstance(benchmark, pd.Series):
        series = benchmark.astype(float)
        series.index = pd.to_datetime(series.index).normalize()
        return series.sort_index(), str(benchmark.name or "benchmark")
    symbols = data.index.get_level_values("symbol")
    if benchmark is None or benchmark not in set(symbols):
        return None, str(benchmark)
    series = data["C"].xs(benchmark, level="symbol").astype(float)
    series.index = pd.to_datetime(series.index).normalize()
    return series.groupby(level=0).last(), str(benchmark)


def _leave_one_out(book, rows, nw_lags, periods_per_year):
    out = []
    base = _returns(book)
    for label, members, row in rows:
        if row.get("status") != "completed":
            for period in PERIODS:
                out.append({"unit": label, "members": ", ".join(members), "period": period, "days": 0,
                            "mean_daily_delta": float("nan"), "annual_delta": float("nan"),
                            "t_stat": float("nan"), "nw_lags": nw_lags, "error": row.get("error")})
            continue
        delta = (base - _returns(row["equity"])).dropna()
        for period, start in PERIODS.items():
            part = delta if start is None else delta[delta.index >= start]
            mean = float(part.mean()) if len(part) else float("nan")
            t, lags = newey_west_t(part.to_numpy(), nw_lags) if len(part) else (float("nan"), nw_lags)
            out.append({"unit": label, "members": ", ".join(members), "period": period, "days": int(len(part)),
                        "mean_daily_delta": mean, "annual_delta": mean * periods_per_year, "t_stat": t,
                        "nw_lags": lags, "error": None})
    return pd.DataFrame(out)


def _stress(contrib, bench_returns, episodes):
    rows = []
    for name, (start, end) in episodes.items():
        part = contrib.loc[start:end]
        if part.empty:
            continue
        row = {"episode": name, "start": start, "end": end, "days": len(part),
               "Book": float(np.prod(1 + part["Book"]) - 1)}
        row.update({unit: float(part[unit].sum()) for unit in contrib.columns if unit != "Book"})
        if bench_returns is not None:
            bench = bench_returns.loc[start:end]
            row["Benchmark"] = float(np.prod(1 + bench) - 1) if len(bench) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _conditional(contrib, bench_close, periods_per_year):
    if bench_close is None:
        return None
    close = bench_close.reindex(contrib.index.union(bench_close.index)).ffill()
    bench = close.pct_change().reindex(contrib.index)
    worst = bench <= bench.quantile(0.05)
    # Drawdown state at the previous close: known before the day's return.
    deep = (close / close.cummax() - 1 < -0.10).shift(1, fill_value=False).reindex(contrib.index, fill_value=False)
    rows = []
    for unit in contrib.columns:
        rows.append({"unit": unit, "worst5_days": int(worst.sum()),
                     "worst5_mean_daily": float(contrib.loc[worst, unit].mean()) if worst.any() else float("nan"),
                     "bench_dd10_days": int(deep.sum()),
                     "bench_dd10_annual": float(contrib.loc[deep, unit].mean() * periods_per_year) if deep.any()
                     else float("nan")})
    return pd.DataFrame(rows)


def _beta(contrib, bench_close, periods_per_year):
    from photontest.metrics.benchmark import calculate_benchmark_metrics

    rows = []
    for unit in contrib.columns:
        if bench_close is None:
            rows.append({"unit": unit, "beta": "n/a", "note": "no benchmark series"})
            continue
        common = contrib.index.intersection(bench_close.index)
        equity = np.cumprod(1 + contrib[unit].reindex(common).to_numpy())
        try:
            metrics = calculate_benchmark_metrics(equity.tolist(), bench_close.reindex(common).tolist(),
                                                  periods_per_year=periods_per_year, benchmark_id="benchmark")
            rows.append({"unit": unit, "beta": float(metrics["Beta"]), "note": ""})
        except ValueError as exc:
            rows.append({"unit": unit, "beta": "n/a", "note": str(exc)})
    return pd.DataFrame(rows)


def build_book_report(script, *, benchmark: str | pd.Series | None = "SPY", account_size: float | None = None,
                      units: str = "groups", nw_lags: int | None = None,
                      stress: Mapping[str, tuple[str, str]] = DEFAULT_EPISODES, workers: int = 2,
                      inactive_control: bool = False, **run_kwargs) -> dict[str, Any]:
    """Book report data for an RTS script; see the module docstring. ``run_kwargs``: data, engine_options,
    source_text (as for ``run_rts``). ``benchmark`` is a symbol in the script's data or a close series."""
    unknown = sorted(set(run_kwargs) - _RUN_KWARGS)
    if unknown:
        raise TypeError(f"build_book_report got unexpected arguments {unknown}; allowed: {sorted(_RUN_KWARGS)}")
    if units not in {"groups", "strategies"}:
        raise ValueError("units must be 'groups' or 'strategies'")
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 4:
        raise ValueError("workers must be an integer between 1 and 4")
    data, engine_options = run_kwargs.get("data"), run_kwargs.get("engine_options")
    source_text = run_kwargs.get("source_text")
    path, parsed, index, _ = _snapshot(script, source_text)
    names, groups = _strategy_groups(parsed)
    warnings = []
    candidates = groups if units == "groups" else {name: [name] for name in names}
    unit_members = {}
    for name, members in candidates.items():
        if name.casefold() == "combined" or not members or set(members) == set(names):
            warnings.append(f"{name} is not a leave-one-out unit (it holds no strategy or all of them)")
        else:
            unit_members[name] = members
    if not unit_members:
        raise ValueError("Nothing to leave out: the book needs two or more strategies"
                         + (" and a StatsGroup that holds some but not all of them" if units == "groups" else ""))

    frame = _load_frame(path, parsed, index, data, engine_options)
    result = _run_book(path, parsed, source_text, data, engine_options, frame)
    portfolio = next((r for r in result.results if r.get("strategy_name") == "PORTFOLIO"), result.results[0])
    attribution = result.pnl_attribution
    if attribution is None:
        raise RuntimeError("The book run returned no P&L attribution")
    book = _daily_equity(portfolio)

    identity = variant_source(path, keep=names, source_text=source_text)
    controls = [(IDENTITY, identity)]
    if inactive_control:
        control = "NullControl"
        while control.casefold() in {n.casefold() for n in names}:
            control += "_"
        controls.append((INACTIVE, identity + f"Strategy: {control}\n    Side: Long\n    QtyType: Shares\n"
                                              "    Quantity: 1\n    EntrySetup: 0\n"))
    labelled = [(label, [], text) for label, text in controls]
    labelled += [(unit, members, variant_source(path, drop=members, source_text=source_text))
                 for unit, members in unit_members.items()]
    whole = book_family(path, source_text, data)
    jobs = [{"variant_id": str(i + 1), "numbers": {}, "unit": {"kind": "book_report", "name": label}, "book": whole,
             "path": str(path), "execution_text": text, "data": data, "engine_options": engine_options}
            for i, (label, _, text) in enumerate(labelled)]
    rows = execute_plan({"kind": "rows", "workers": workers, "jobs": jobs})
    by_label = {row["unit"]["name"]: row for row in rows}

    null_controls = []
    for label, _ in controls:
        row = by_label[label]
        if row.get("status") != "completed":
            raise RuntimeError(f"{label} failed to run: {row.get('error')}")
        name = label[len("Null control ("):-1]
        null_controls.append({"control": name, "max_abs_diff": null_control_delta(book, row["equity"], name)})

    core = {"base": {"core_path": result.core_path, "core_fallback": result.core_fallback},
            "runs": [{"run": row["unit"]["name"], "status": row.get("status"), "core_path": row.get("core_path"),
                      "core_fallback": row.get("core_fallback")} for row in rows]}
    for run in [{"run": "Book", **core["base"]}, *core["runs"]]:
        if run.get("core_fallback"):
            warnings.append(f"{run['run']} fell back to the {run.get('core_path')} core: {run['core_fallback']}")
    if {run["core_path"] for run in core["runs"] if run["status"] == "completed"} - {result.core_path}:
        warnings.append("Runs used different cores; compare deltas with care")

    periods_per_year = calendar_periods_per_year(book["dates"])
    loo = _leave_one_out(book, [(IDENTITY, [], by_label[IDENTITY])]
                         + [(unit, members, by_label[unit]) for unit, members in unit_members.items()], nw_lags,
                         periods_per_year)
    for row in loo[loo["error"].notna()].drop_duplicates("unit").itertuples():
        warnings.append(f"Leave-one-out run without {row.unit} failed: {row.error}")

    key = "by_stats_group" if units == "groups" else "by_strategy"
    contrib = _contributions(attribution, key)
    # Attribution and fills name the copies of an Ensemble block; its auto StatsGroup is the block as one unit.
    copies_of = {ensemble.block: [name for name, _ in ensemble.copies] for ensemble in parsed.ensembles}
    if units == "strategies" and copies_of:
        groups_contrib = _contributions(attribution, "by_stats_group")
        for block in copies_of:
            contrib[block] = groups_contrib[block]
    contrib = contrib[["Book"] + [unit for unit in unit_members if unit in contrib.columns]]
    bench_close, bench_label = _benchmark_close(benchmark, frame)
    if bench_close is None and benchmark is not None:
        warnings.append(f"Benchmark {bench_label} is not in the script's data; beta and benchmark views are n/a")
    bench_returns = None
    if bench_close is not None:
        bench_returns = bench_close.pct_change().reindex(contrib.index)

    trades = [t if "strategy" in t else {**t, "strategy": portfolio.get("strategy_name")}
              for t in portfolio.get("trades", [])]
    initial = float(portfolio.get("initial_capital") or 0.0)
    scale = float(account_size) / initial if account_size and initial > 0 else 1.0

    def strategies(members):
        return [name for member in members for name in copies_of.get(member, [member])]

    capacity = capacity_table(trades, frame, portfolio["bar_dates"],
                              {unit: strategies(members) for unit, members in {"Book": names, **unit_members}.items()},
                              scale=scale)
    if capacity is None:
        warnings.append("The data has no volume; capacity is n/a")
    netting = netting_view(trades, frame, portfolio["bar_dates"], portfolio.get("equity_curve"))

    report = {
        "script": str(path), "units_kind": units, "units": unit_members, "benchmark": bench_label,
        "account_size": account_size if account_size else initial, "initial_capital": initial,
        "first_date": book["dates"][0] if book["dates"] else None,
        "last_date": book["dates"][-1] if book["dates"] else None,
        "periods": list(PERIODS), "periods_per_year": periods_per_year, "core": core, "null_controls": null_controls,
        "leave_one_out": loo, "contributions": contrib, "stress": _stress(contrib, bench_returns, stress),
        "conditional": _conditional(contrib, bench_close, periods_per_year),
        "beta": _beta(contrib, bench_close, periods_per_year),
        "capacity": capacity, "netting": netting, "warnings": warnings,
    }
    if parsed.ensembles:
        from photontest.research.ensemble_view import ensemble_view

        report["ensembles"] = ensemble_view(result, parsed)
    return report


def book_report_figures(report: Mapping[str, Any]) -> dict[str, Any]:
    """Plotly figures (dark template) for a report: leave-one-out deltas, cumulative contributions, netting."""
    import plotly.graph_objects as go

    figures = {}
    full = report["leave_one_out"]
    full = full[full["period"] == "full"]
    figures["leave_one_out"] = go.Figure(go.Bar(
        x=full["unit"], y=full["annual_delta"] * 100,
        text=[f"t={t:.2f}" if np.isfinite(t) else "" for t in full["t_stat"]], textposition="outside"))
    figures["leave_one_out"].update_layout(template="plotly_dark", title="Book minus book without the unit, full period",
                                           yaxis_title="annualized return delta, %")
    contrib = report["contributions"]
    figures["contributions"] = go.Figure([go.Scatter(x=contrib.index, y=contrib[col].cumsum() * 100, name=col,
                                                     mode="lines") for col in contrib.columns])
    figures["contributions"].update_layout(template="plotly_dark", yaxis_title="cumulative contribution, %",
                                           title="Cumulative contribution returns (linear_proxy)")
    daily = report["netting"]["daily"]
    share = "gross_share" in daily.columns
    figures["netting"] = go.Figure([
        go.Scatter(x=daily.index, y=daily["gross_share" if share else "gross"] * (100 if share else 1),
                   name="gross", mode="lines"),
        go.Scatter(x=daily.index, y=daily["netted_share" if share else "netted"] * (100 if share else 1),
                   name="netted", mode="lines")])
    figures["netting"].update_layout(template="plotly_dark", title="Gross against netted exposure",
                                     yaxis_title="% of equity" if share else "dollars")
    if report.get("ensembles"):
        from photontest.research.ensemble_view import ensemble_figures

        figures["ensembles"] = ensemble_figures(report["ensembles"])
    return figures


_FORMATS = {"pct": "{:.2%}", "pct3": "{:.3%}", "num": "{:.2f}", "num3": "{:.3f}", "int": "{:,.0f}", "usd": "{:,.2f}"}


def _fmt(kind):
    def render(value):
        if isinstance(value, str):
            return value
        if value is None or not np.isfinite(value):
            return "n/a"
        return _FORMATS[kind].format(value)
    return render


def _table(layout, frame, *, higher=(), lower=(), formats=None):
    formats = {col: _fmt(kind) for col, kind in (formats or {}).items() if col in frame.columns}
    if (set(higher) | set(lower)) & set(frame.columns):
        return layout.style_comparison_table(frame, higher_is_better=list(higher), lower_is_better=list(lower),
                                             formats=formats).to_html()
    return frame.style.hide(axis="index").format(formats).to_html()


def write_book_report_html(report: Mapping[str, Any], path: str | Path, layout) -> Path:
    """One dark standalone HTML page; ``layout`` is the workspace ``report_table_layout`` module."""
    figures = book_report_figures(report)
    esc = html.escape
    periods = report["periods"]
    loo = layout.pivot_variant_period_metrics(report["leave_one_out"], variant_col="unit", period_col="period",
                                              metrics=["annual_delta", "t_stat", "days"], period_order=periods)
    order = list(dict.fromkeys(report["leave_one_out"]["unit"]))
    loo = loo.set_index("unit").loc[order].reset_index()  # the null control first, then the units as authored
    loo_cols = {f"annual_delta_{p}": "pct" for p in periods} | {f"t_stat_{p}": "num" for p in periods} \
        | {f"days_{p}": "int" for p in periods}
    parts = [f"<h1>Book report: {esc(Path(report['script']).name)}</h1>",
             f"<p>{esc(str(report['first_date']))} to {esc(str(report['last_date']))}. Units: "
             f"{esc(report['units_kind'])}. Benchmark: {esc(str(report['benchmark']))}. Book core: "
             f"{esc(str(report['core']['base']['core_path']))}.</p>"]
    controls = "; ".join(f"{c['control']}: moved the book by {c['max_abs_diff']}" for c in report["null_controls"])
    parts.append(f"<p>Null controls passed ({esc(controls)}).</p>")
    if report["warnings"]:
        parts.append("<ul class='warn'>" + "".join(f"<li>{esc(w)}</li>" for w in report["warnings"]) + "</ul>")
    parts += ["<h2>Leave one out</h2>",
              "<p>Each row is the book minus the book rerun without that unit: mean daily return delta, "
              f"annualized (x{report['periods_per_year']}), with a Newey-West t-statistic. Positive means the unit adds return. This is the "
              "evidence for keeping, resizing or dropping a unit; the null control row must be exactly zero.</p>",
              _table(layout, loo, higher=[c for c in loo.columns if c.startswith(("annual_delta", "t_stat"))],
                     formats=loo_cols),
              layout.plotly_figure_html(figures["leave_one_out"]),
              "<h2>Contributions</h2>",
              "<p>Daily P&amp;L of each unit divided by the prior day's book equity, summed over time. Sums of "
              "contributions are a linear_proxy: they rank attention only and are not removal effects.</p>",
              layout.plotly_figure_html(figures["contributions"])]
    if report.get("ensembles"):
        from photontest.research.ensemble_view import ensemble_table

        metric_cols = {f"annual_{p}": "pct" for p in periods} | {f"sharpe_{p}": "num" for p in periods} \
            | {"hl_sharpe": "num", "pnl": "usd"}
        parts += ["<h2>Ensembles</h2>",
                  "<p>Each Ensemble block as one (its StatsGroup, first row) and as its copies (indented). Numbers are "
                  "in-book contributions from this one run: daily P&amp;L divided by the prior day's book equity. "
                  f"annual: mean x{report['periods_per_year']}; sharpe: Sharpe of those daily contributions; hl_sharpe: weighted with a 4-year "
                  "half-life. They are not the copy run alone and not removal effects. The charts lay the copies out "
                  "by their axis values; a cell with more than one copy (a third axis) adds their contributions. "
                  "They describe the run; no cell is chosen.</p>"]
        for block, block_view in report["ensembles"].items():
            table = ensemble_table(block_view)
            table = table[[c for c in table.columns if c not in metric_cols] + list(metric_cols)]
            parts += [f"<h3>{esc(block)}</h3>", _table(layout, table, formats=metric_cols)]
            parts += [layout.plotly_figure_html(figure) for figure in figures["ensembles"][block]]
    stress = report["stress"]
    if len(stress):
        numeric = [c for c in stress.columns if c not in {"episode", "start", "end", "days"}]
        parts += ["<h2>Stress episodes</h2>",
                  "<p>Book and benchmark: compounded return in the window. Units: summed contributions "
                  "(linear_proxy). Episodes outside the data are left out.</p>",
                  _table(layout, stress, higher=numeric, formats={c: "pct" for c in numeric})]
    if report["conditional"] is not None:
        parts += ["<h2>Bad benchmark days</h2>",
                  "<p>Mean daily contribution on the benchmark's worst 5% days, and annualized mean contribution "
                  "while the benchmark was more than 10% below its high at the previous close (linear_proxy).</p>",
                  _table(layout, report["conditional"], higher=["worst5_mean_daily", "bench_dd10_annual"],
                         formats={"worst5_mean_daily": "pct3", "bench_dd10_annual": "pct", "worst5_days": "int",
                                  "bench_dd10_days": "int"})]
    parts += ["<h2>Beta</h2>", "<p>Each unit's contribution returns compounded into an equity curve, against the "
              "benchmark close.</p>", _table(layout, report["beta"], formats={"beta": "num3"})]
    if report["capacity"] is not None:
        parts += ["<h2>Capacity</h2>",
                  f"<p>Fill value at an account of {report['account_size']:,.0f} as a part of the money its symbol "
                  "usually trades in a day (the median of the 20 days before the fill).</p>",
                  _table(layout, report["capacity"], lower=["p50", "p95", "max"],
                         formats={"p50": "pct", "p95": "pct", "max": "pct", "fills": "int"})]
    summary = report["netting"]["summary"]
    by_symbol = report["netting"]["by_symbol"].head(20).reset_index(names="symbol")
    parts += ["<h2>Netting of opposing legs</h2>",
              f"<p>Mean gross exposure {summary['mean_gross']:,.0f}, netted {summary['mean_netted']:,.0f} "
              f"({summary['offset_share']:.1%} offset). Commission opposite fills at the same symbol, bar and fill "
              f"time would save: {summary['commission_saved']:,.2f} of {summary['commission_total']:,.2f} "
              "(a linear-cost estimate: commission per share times matched shares; spread, minimums and tiers "
              "are not modelled). The backtest itself keeps both legs.</p>",
              layout.plotly_figure_html(figures["netting"])]
    if len(by_symbol):
        parts.append(_table(layout, by_symbol, higher=["commission_saved", "offset_share"],
                            formats={"mean_gross": "usd", "mean_netted": "usd", "offset_share": "pct",
                                     "commission_saved": "usd"}))
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Book report</title>
<style>body{{margin:0;padding:16px;background:#111;color:#ddd;font-family:sans-serif;max-width:1200px}}
table{{border-collapse:collapse;margin:8px 0;font-size:13px}}th,td{{border:1px solid #333;padding:3px 8px}}
th{{background:#222}}.warn li{{color:#f0b060}}h2{{margin-top:28px}}</style>
</head><body>
{chr(10).join(parts)}
{layout.plotly_loader_html()}
</body></html>
"""
    out = Path(path)
    out.write_text(page, encoding="utf-8")
    return out
