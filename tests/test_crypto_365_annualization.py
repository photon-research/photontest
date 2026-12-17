"""Annualization basis (owner 2026-11-21, "Yes, use 365"): daily data that trades on weekends (24/7 crypto)
annualizes on 365 periods a year on every metric surface; stock and futures data keeps 252.

Before, only calculate_metrics_safe, PhotonDesk run_stats and S.BPY used 365; MetricsCalculator, calculate_stats,
summary() and the research helpers used 252 (2 calendar years read as 2.9 years).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.app_services.adapters.photontest_adapter import calculate_metrics_safe
from photontest.app_services.domain.models import ResultModel
from photontest.app_services.services.regime_analysis import RegimePeriod, RegimeType, analyze_regime_performance
from photontest.app_services.services.trade_import import calculate_metrics as import_metrics
from photontest.metrics.calculator import MetricsCalculator, calendar_periods_per_year
from photontest.metrics.reporting import calculate_stats
from photontest.research import rts_walk_forward, script_robustness
from photontest.research.ensemble_view import contribution_metrics

KEYS = ("Sharpe", "ROR", "Volatility", "MAR", "MaxDD")


def _result(dates) -> dict:
    rng = np.random.default_rng(3)
    equity = 100000 * np.cumprod(1 + rng.normal(0.0008, 0.01, len(dates)))
    return {"equity_curve": equity.tolist(), "initial_capital": 100000.0, "final_equity": float(equity[-1]),
            "trades": [], "bar_dates": [d.strftime("%Y-%m-%d") for d in dates], "trading_days_per_year": 252,
            "timeframe": "1d", "is_intraday": False, "strategy_name": "PORTFOLIO"}


def _surfaces(result) -> list[dict]:
    calc = MetricsCalculator(dict(result)).calculate_all()
    stats = calculate_stats(dict(result), metric_keys=(*KEYS, "PeriodsPerYear")).to_dict()
    safe = calculate_metrics_safe(dict(result))
    return [calc, stats, safe]


def test_seven_day_daily_data_annualizes_on_365_everywhere():
    result = _result(pd.date_range("2022-01-01", "2023-12-31"))
    surfaces = _surfaces(result)
    for metrics in surfaces:
        assert metrics["PeriodsPerYear"] == 365
        for key in KEYS:
            assert metrics[key] == pytest.approx(surfaces[0][key], rel=1e-12), key
    assert surfaces[0]["_years"] == pytest.approx(2.0)  # 730 daily returns over two calendar years
    explicit = MetricsCalculator(dict(result), periods_per_year=365).calculate_all()
    assert all(surfaces[0][key] == explicit[key] for key in KEYS)
    printed = dict(line.split() for line in pt.summary(result).splitlines()[2:])
    assert float(printed["PeriodsPerYear"]) == 365
    assert float(printed["Sharpe"]) == pytest.approx(surfaces[0]["Sharpe"], rel=1e-5)
    # an explicit basis still wins
    assert MetricsCalculator(dict(result), periods_per_year=252).calculate_all()["PeriodsPerYear"] == 252


def test_five_day_daily_data_keeps_252_bit_identical():
    result = _result(pd.bdate_range("2022-01-03", "2023-12-29"))
    explicit = MetricsCalculator(dict(result), periods_per_year=252).calculate_all()
    for metrics in _surfaces(result):
        assert metrics["PeriodsPerYear"] == 252
        assert all(metrics[key] == explicit[key] for key in KEYS)


def test_calendar_rule_reads_stored_date_and_label_forms():
    every_day = pd.date_range("2024-03-01", "2024-04-30")
    # ISO strings across a daylight-saving change carry two UTC offsets
    stored = [f"{d:%Y-%m-%d}T00:00:00{'-05:00' if d < pd.Timestamp('2024-03-10') else '-04:00'}" for d in every_day]
    assert calendar_periods_per_year(stored, 252) == 365
    weekdays = pd.bdate_range("2024-03-01", "2024-04-30")
    assert calendar_periods_per_year([f"{d:%Y-%m-%d}T16:00:00-04:00" for d in weekdays], 252) == 252
    assert calendar_periods_per_year(list(every_day), 252, [f"{d:%Y-%m-%d}" for d in every_day]) == 365
    assert calendar_periods_per_year(list(weekdays), 252, [int(f"{d:%Y%m%d}") for d in weekdays]) == 252


def _hours(start, end):
    return pd.date_range(start, end, freq="1h", tz="UTC")


def test_only_data_with_both_weekend_days_is_24_7():
    hours = _hours("2024-01-01", "2024-03-31 23:00")
    cme = hours[(hours.day_of_week < 5) | ((hours.day_of_week == 6) & (hours.hour >= 23))]
    cme = cme[~((cme.day_of_week == 4) & (cme.hour >= 22))]
    assert calendar_periods_per_year(list(cme), 252) == 252
    days = pd.date_range("2024-01-01", "2025-12-31")
    assert calendar_periods_per_year(days[days.day_of_week != 5], 252) == 252  # FX daily with Sunday bars
    assert calendar_periods_per_year(days[days.day_of_week != 6], 252) == 252  # Asian night sessions: Saturday only
    assert calendar_periods_per_year(days, 252) == 365
    assert calendar_periods_per_year(list(hours), 252) == 365
    gaps = np.random.default_rng(1).random(len(days)) > 0.15
    assert calendar_periods_per_year(days[gaps], 252) == 365


def test_regime_and_trade_import_use_the_calendar():
    every_day, weekdays = pd.date_range("2024-01-01", periods=120), pd.bdate_range("2024-01-01", periods=120)
    equity = (100000 * np.cumprod(1 + np.random.default_rng(2).normal(0.001, 0.01, 120))).tolist()

    def regime(dates):
        result = ResultModel(run_id="r", portfolio_metrics={}, strategy_metrics=[], equity_curves={"Combined": equity},
                             equity_dates=[str(d.date()) for d in dates], drawdowns={"Combined": [0.0] * 120}, trades=[])
        period = RegimePeriod(RegimeType.BULL, str(dates[0].date()), str(dates[-1].date()), 120, 0, 119)
        return analyze_regime_performance(result, [period])[0]

    assert regime(every_day).sharpe == pytest.approx(regime(weekdays).sharpe * math.sqrt(365 / 252))
    assert regime(every_day).cagr == pytest.approx(regime(weekdays).cagr * 365 / 252)
    trades = [{"pnl": 10.0, "exit_date": "2024-01-02"}]
    crypto = import_metrics(trades, equity, 100000.0, [str(d.date()) for d in every_day])["Sharpe Ratio"]
    stock = import_metrics(trades, equity, 100000.0, [str(d.date()) for d in weekdays])["Sharpe Ratio"]
    assert crypto == pytest.approx(stock * math.sqrt(365 / 252))


def _returns(dates):
    return pd.Series(np.random.default_rng(5).normal(0.001, 0.01, len(dates)), index=dates)


def test_research_sharpes_scale_with_the_calendar():
    weekdays = pd.bdate_range("2020-01-01", periods=1500)
    every_day = pd.date_range("2020-01-01", periods=1500)
    scale = math.sqrt(365 / 252)
    returns = _returns(weekdays)
    crypto = pd.Series(returns.to_numpy(), index=every_day)
    assert rts_walk_forward._sharpe(crypto) == pytest.approx(rts_walk_forward._sharpe(returns) * scale)
    age = (every_day[-1] - every_day).days.to_numpy() / 365.25
    weights = 0.5 ** (age / 4.0)
    mean = np.average(crypto.to_numpy(), weights=weights)
    deviation = math.sqrt(np.average((crypto.to_numpy() - mean) ** 2, weights=weights))
    assert rts_walk_forward.weighted_sharpe(crypto, every_day[-1]) == pytest.approx(mean / deviation * math.sqrt(365))
    plain = returns.to_numpy()
    assert rts_walk_forward._sharpe(returns) == pytest.approx(plain.mean() / plain.std() * math.sqrt(252))
    boot = script_robustness.bootstrap_ranges(crypto, n_sims=20)
    boot_252 = script_robustness.bootstrap_ranges(returns.to_numpy(), n_sims=20)
    assert boot["sharpe"]["p50"] == pytest.approx(boot_252["sharpe"]["p50"] * scale)
    equity = np.r_[1.0, np.cumprod(1.0 + plain)]
    rets = equity[1:] / equity[:-1] - 1.0
    hl_mean = np.average(rets, weights=weights)
    hl_deviation = math.sqrt(np.average((rets - hl_mean) ** 2, weights=weights))
    assert script_robustness._hl_sharpe([str(d) for d in [every_day[0], *every_day]], equity.tolist()) == \
        pytest.approx(hl_mean / hl_deviation * math.sqrt(365))
    ensemble = contribution_metrics(crypto)
    ensemble_252 = contribution_metrics(returns)
    assert ensemble["annual_full"] == pytest.approx(crypto.mean() * 365)
    assert ensemble_252["annual_full"] == pytest.approx(returns.mean() * 252)
    assert ensemble["sharpe_full"] == pytest.approx(ensemble_252["sharpe_full"] * scale)


def test_a_declared_basis_other_than_the_default_wins_over_the_calendar() -> None:
    days = pd.date_range("2024-01-01", "2024-12-31")
    assert calendar_periods_per_year(days, 260) == 260
    assert calendar_periods_per_year(days, 252) == 365
    assert calendar_periods_per_year(days) == 365


@pytest.mark.parametrize("labels", [["d0", "d1", "d3"], ["2023-12-01", "2023-13-01"], [0, "x"]])
def test_labels_that_are_not_dates_use_the_declared_basis(labels) -> None:
    assert calendar_periods_per_year(labels, 252) == 252
    assert calendar_periods_per_year(labels, 365) == 365
