"""Canonical curve metrics, and the payload contracts that depend on them.

Consolidation is only safe if the public shape survives. `AgentSession.run_rolling_oos_test`
consumes `app_services` walk-forward and backs agent tools and MCP, so its payload keys
and units are asserted here, not assumed.
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest.metrics.curve_metrics import (
    MIN_DECISION_GRADE_OBSERVATIONS,
    CurveMetrics,
    curve_metrics,
)

RISING = [100000, 101000, 100500, 102000, 103000, 102500, 104000, 105000, 104200, 106000, 107000, 106500]


def test_uses_sample_standard_deviation_not_population() -> None:
    """The divergence that silently changed every window's Sharpe.

    Canonical uses ddof=1; both replaced copies used numpy's default ddof=0, which
    inflates Sharpe on small samples.
    """
    returns = np.diff(np.array(RISING, dtype=float)) / np.array(RISING, dtype=float)[:-1]
    population = float(np.mean(returns) / np.std(returns) * np.sqrt(252))
    sample = float(np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(252))

    actual = curve_metrics(RISING).sharpe
    assert actual == pytest.approx(sample, rel=1e-6)
    assert actual != pytest.approx(population, rel=1e-6)
    assert actual < population  # ddof=1 is the more conservative estimate


def test_short_window_reports_a_value_and_flags_the_sample() -> None:
    """Replaces the fake zero.

    `app_services` returned 0 below ten returns, which reads as 'no excess return'
    rather than 'insufficient evidence'. The value is now reported and flagged.
    """
    short = [100000, 101000, 100500, 102000, 103000]
    result = curve_metrics(short)

    assert result.n_observations == 4
    assert result.insufficient_sample is True
    assert result.sharpe != 0.0


def test_long_window_is_not_flagged() -> None:
    result = curve_metrics(RISING)
    assert result.n_observations >= MIN_DECISION_GRADE_OBSERVATIONS
    assert result.insufficient_sample is False


def test_max_dd_is_a_positive_percentage_and_the_legacy_view_is_a_negative_fraction() -> None:
    """The 100x sign-flipped units trap, pinned in both directions."""
    result = curve_metrics(RISING)
    assert result.max_dd > 0
    assert result.max_dd_signed_fraction < 0
    assert result.max_dd_signed_fraction == pytest.approx(-result.max_dd / 100.0)

    # Legacy construction, for units comparison only.
    arr = np.array(RISING, dtype=float)
    legacy = float(((arr - np.maximum.accumulate(arr)) / np.maximum.accumulate(arr)).min())
    assert result.max_dd_signed_fraction == pytest.approx(legacy, rel=1e-9)


def test_non_positive_prior_equity_does_not_produce_inf_or_nan() -> None:
    """PhotonDesk's copy divided without guarding this."""
    wiped = [100000.0, 50000.0, 0.0, 10000.0, 20000.0]
    result = curve_metrics(wiped)
    assert np.isfinite(result.sharpe)
    assert np.isfinite(result.max_dd)


def test_degenerate_curves_are_safe() -> None:
    assert curve_metrics([]).insufficient_sample is True
    assert curve_metrics([100000.0]).sharpe == 0.0
    flat = curve_metrics([100000.0] * 30)
    assert flat.sharpe == 0.0
    assert flat.max_dd == pytest.approx(0.0)


def test_annualization_basis_is_honoured() -> None:
    daily = curve_metrics(RISING, periods_per_year=252)
    crypto = curve_metrics(RISING, periods_per_year=365)
    assert crypto.periods_per_year == 365
    assert crypto.sharpe == pytest.approx(daily.sharpe * np.sqrt(365 / 252), rel=1e-6)


def test_total_return_matches_the_curve() -> None:
    assert curve_metrics(RISING).total_return == pytest.approx(RISING[-1] / RISING[0] - 1.0)


def test_as_dict_exposes_the_sample_size_contract() -> None:
    keys = set(curve_metrics(RISING).as_dict())
    assert {"sharpe", "max_dd", "n_observations", "insufficient_sample"} <= keys


def test_result_is_immutable() -> None:
    result = curve_metrics(RISING)
    with pytest.raises(Exception):
        result.sharpe = 1.0  # type: ignore[misc]
    assert isinstance(result, CurveMetrics)


# --- payload compatibility for the migrated consumers ---------------------------


def _result_model(equity: list[float]):
    from datetime import date, timedelta

    from photontest.app_services.domain.models import ResultModel

    start = date(2026, 1, 1)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(len(equity))]
    return ResultModel(
        run_id="curve-metrics-test",
        portfolio_metrics={},
        strategy_metrics=[],
        equity_curves={"Combined": equity},
        equity_dates=dates,
        drawdowns={},
        trades=[],
    )


def test_app_services_walk_forward_payload_is_unchanged() -> None:
    """Field names and units that agent tools and MCP depend on."""
    from photontest.app_services.services.walk_forward import run_walk_forward_analysis

    equity = [100000 + 500 * i + (300 if i % 3 == 0 else -200) for i in range(60)]
    result = run_walk_forward_analysis(_result_model([float(v) for v in equity]), n_windows=4)

    for field in (
        "n_windows",
        "windows",
        "avg_sharpe",
        "min_sharpe",
        "max_sharpe",
        "sharpe_std",
        "consistency_ratio",
        "first_half_sharpe",
        "second_half_sharpe",
        "degradation_pct",
        "full_period_sharpe",
        "full_period_return",
    ):
        assert hasattr(result, field), f"payload lost field {field!r}"

    for window in result.windows:
        assert window.max_dd <= 0, "max_dd must stay a negative fraction for consumers"
        assert np.isfinite(window.sharpe)


def test_private_metric_helpers_are_gone() -> None:
    """Deletion proof: the duplicates must not survive as dead code."""
    from photontest.app_services.services import walk_forward as module

    assert not hasattr(module, "_calculate_sharpe")
    assert not hasattr(module, "_calculate_max_dd")


def test_photondesk_wf_metrics_keeps_units_and_adds_sample_size(monkeypatch) -> None:
    from pathlib import Path

    # syspath_prepend, NOT a bare sys.path.insert: photondesk/backend contains its own
    # `tests` package, and leaving it at sys.path[0] for the rest of the session shadowed the
    # repo's `tests` package for every later isolated-worker child — the worker could not
    # import the test module to unpickle its strategy and died with BrokenPipeError. This one
    # leak was the poison behind the whole order-dependent failure group (S17); monkeypatch
    # reverts the path at teardown.
    backend = Path(__file__).resolve().parent.parent / "photondesk" / "backend"
    monkeypatch.syspath_prepend(str(backend))
    walk_forward = pytest.importorskip(
        "photondesk.services.walk_forward", reason="PhotonDesk backend not importable here"
    )
    _compute_wf_metrics = walk_forward._compute_wf_metrics

    payload = _compute_wf_metrics([100000.0 + 400 * i for i in range(40)], opening=100000.0)
    assert {"sharpe", "cagr", "max_dd", "total_return"} <= set(payload)
    assert payload["max_dd"] <= 0
    assert payload["n_observations"] == 40
    assert payload["insufficient_sample"] is False
    assert payload["sharpe"] == round(payload["sharpe"], 4)


# --- annualization basis and sample-size wiring (final-review fixes) -------------


def test_app_services_resolves_basis_from_the_result_not_a_literal() -> None:
    """Codex final review: the integration hardcoded the 252 default.

    The basis must come from the result's recorded metadata, because timeframe alone
    cannot distinguish 252-day equities from 365-day crypto.
    """
    from photontest.app_services.services.walk_forward import _resolve_periods_per_year

    class _Result:
        portfolio_metrics = {"trading_days_per_year": 365}

    assert _resolve_periods_per_year(_Result(), None) == 365
    assert _resolve_periods_per_year(_Result(), 252) == 252  # explicit override wins

    class _Bare:
        portfolio_metrics: dict = {}

    assert _resolve_periods_per_year(_Bare(), None) == 252  # documented default


def test_app_services_basis_changes_reported_sharpe() -> None:
    """Proves the basis is actually threaded, not merely accepted."""
    from photontest.app_services.services.walk_forward import run_walk_forward_analysis

    equity = [float(100000 + 500 * i + (300 if i % 3 == 0 else -200)) for i in range(60)]
    daily = run_walk_forward_analysis(_result_model(equity), n_windows=4, periods_per_year=252)
    crypto = run_walk_forward_analysis(_result_model(equity), n_windows=4, periods_per_year=365)

    assert daily.full_period_sharpe != pytest.approx(crypto.full_period_sharpe)
    assert crypto.full_period_sharpe == pytest.approx(
        daily.full_period_sharpe * np.sqrt(365 / 252), rel=1e-6
    )


def test_app_services_windows_expose_the_sample_size_contract() -> None:
    """Codex final review: the agent/MCP path did not expose insufficient_sample."""
    from photontest.app_services.services.walk_forward import run_walk_forward_analysis

    equity = [float(100000 + 400 * i) for i in range(60)]
    result = run_walk_forward_analysis(_result_model(equity), n_windows=4)

    assert result.windows, "expected at least one window"
    for window in result.windows:
        assert hasattr(window, "n_observations")
        assert hasattr(window, "insufficient_sample")
        assert window.n_observations > 0
        assert window.insufficient_sample is (
            window.n_observations < 10
        ), "flag must agree with the observation count"


def test_photondesk_wf_metrics_accepts_a_basis(monkeypatch) -> None:
    from pathlib import Path

    # See the syspath note in test_photondesk_wf_metrics_keeps_units_and_adds_sample_size.
    backend = Path(__file__).resolve().parent.parent / "photondesk" / "backend"
    monkeypatch.syspath_prepend(str(backend))
    walk_forward = pytest.importorskip(
        "photondesk.services.walk_forward", reason="PhotonDesk backend not importable here"
    )
    curve = [100000.0 + 400 * i for i in range(40)]
    daily = walk_forward._compute_wf_metrics(curve, opening=100000.0, equity_series={"trading_days_per_year": 252})
    crypto = walk_forward._compute_wf_metrics(curve, opening=100000.0, equity_series={"trading_days_per_year": 365})
    assert daily["sharpe"] != crypto["sharpe"]


# --- recorded temporal contract, session aggregation, trade indices (A2-05/A2-06) ---


def test_app_services_reads_the_basis_from_the_temporal_contract() -> None:
    """The adapter records the basis in temporal_contract, not in formatted metrics."""
    from dataclasses import replace

    from photontest.app_services.services.walk_forward import run_walk_forward_analysis

    equity = [float(100000 + 500 * i + (300 if i % 3 == 0 else -200)) for i in range(60)]
    crypto = replace(_result_model(equity), temporal_contract={"is_intraday": False, "trading_days_per_year": 365})
    result = run_walk_forward_analysis(crypto, n_windows=4)
    assert result.full_period_sharpe == pytest.approx(curve_metrics(equity, periods_per_year=365).sharpe)


def test_app_services_aggregates_intraday_bars_to_sessions_before_windowing() -> None:
    from photontest.app_services.domain.models import ResultModel
    from photontest.app_services.services.walk_forward import run_walk_forward_analysis

    sessions, per_session = 60, 4
    bars = [100000.0 + 300 * i + (500 if i % 7 == 0 else -150) for i in range(sessions * per_session)]
    labels = [20240000 + s for s in range(sessions) for _ in range(per_session)]
    dates = [f"2024-01-01T{10 + b:02d}:00:00" for _ in range(sessions) for b in range(per_session)]
    result = ResultModel(
        run_id="intraday", portfolio_metrics={}, strategy_metrics=[],
        equity_curves={"Combined": bars}, equity_dates=dates, drawdowns={},
        # A trade entering on bar 4 * 20 + 1 belongs to session 20, the second window.
        trades=[{"entry_date": 81, "entry_date_idx": 81, "pnl": 5.0}],
        temporal_contract={"is_intraday": True, "trading_days_per_year": 252, "bars_per_session": per_session},
        session_labels=labels,
        session_policy={"kind": "calendar_day", "market": "equity", "timezone": "naive", "boundary_time": "00:00"},
    )
    out = run_walk_forward_analysis(result, n_windows=4)
    closes = bars[per_session - 1::per_session]
    assert out.full_period_sharpe == pytest.approx(curve_metrics(closes, periods_per_year=252).sharpe)
    assert [w.days for w in out.windows] == [15, 15, 15, 15]
    assert [w.n_trades for w in out.windows] == [0, 1, 0, 0]


def test_app_services_counts_trades_by_their_entry_bar_index() -> None:
    """Engine trades carry integer entry-bar indices, which are not ISO dates."""
    from dataclasses import replace

    from photontest.app_services.services.walk_forward import run_walk_forward_analysis

    equity = [float(100000 + 400 * i) for i in range(60)]
    trades = [{"entry_date": 12, "entry_date_idx": 12, "pnl": 10.0},
              {"entry_date": 50, "entry_date_idx": 50, "pnl": -5.0}]
    out = run_walk_forward_analysis(replace(_result_model(equity), trades=trades), n_windows=4)
    assert [w.n_trades for w in out.windows] == [1, 0, 0, 1]
    assert [w.win_rate for w in out.windows] == [1.0, 0, 0, 0.0]


def test_app_services_first_window_counts_the_first_day() -> None:
    """Opens with 100, closes its first day at 110 and stays there: 10%, in the first window and in the whole run."""
    from dataclasses import replace

    from photontest.app_services.services.walk_forward import run_walk_forward_analysis

    run = replace(_result_model([110.0] * 60), portfolio_metrics={"Initial Capital": 100.0})
    out = run_walk_forward_analysis(run, n_windows=4)
    assert [w.return_pct for w in out.windows] == pytest.approx([10.0, 0.0, 0.0, 0.0])
    assert [w.pnl for w in out.windows] == pytest.approx([10.0, 0.0, 0.0, 0.0])
    assert out.windows[0].n_observations == 15
    assert out.full_period_return == pytest.approx(10.0)


def test_app_services_windows_start_from_the_previous_window_close() -> None:
    """The move from one window's last mark to the next window's first belongs to the later window."""
    from photontest.app_services.services.walk_forward import run_walk_forward_analysis

    # Flat except one jump between the first and second window (bar 14 -> bar 15).
    equity = [100000.0] * 15 + [110000.0] * 45
    out = run_walk_forward_analysis(_result_model(equity), n_windows=4)

    assert [w.pnl for w in out.windows] == pytest.approx([0.0, 10000.0, 0.0, 0.0])
    assert out.windows[1].return_pct == pytest.approx(10.0)
    assert sum(w.pnl for w in out.windows) == pytest.approx(equity[-1] - equity[0])
    # Exported curves and dates stay aligned to each window's own bars.
    assert [len(c) for c in out.window_equity_curves] == [15, 15, 15, 15]
    assert out.window_equity_curves[1][0] == 110000.0
    assert [w.days for w in out.windows] == [15, 15, 15, 15]
