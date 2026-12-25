from __future__ import annotations

import math

import pandas as pd
import pytest

from photontest.research import optimizer as OPT
from photontest.research.walk_forward import cross_validated_optimize, walk_forward_optimize


def _frame(n: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rows = []
    for i, date in enumerate(dates):
        close = 100.0 + i
        rows.append((date, "AAA", close, close + 1.0, close - 1.0, close, 1_000.0))
    return pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])


def _traded(cache, options) -> list:
    """The dates a run trades: the ones before ``analysis_start`` are only read."""
    start = (options or {}).get("analysis_start")
    return [date for date in cache.all_dates if start is None or date >= pd.Timestamp(start)]


def _build(config):
    return [{"q": config["q"]}], {}


def test_cv_selects_on_training_and_reports_validation_separately(monkeypatch):
    calls: list[tuple[int, float]] = []

    def fake(strategies, cache, _capital, options=None):
        q = float(strategies[0]["q"])
        n_dates = len(_traded(cache, options))
        calls.append((n_dates, q))
        # Training folds have 30 dates; validation folds have 10. Candidate 0
        # wins training, while candidate 1 looks better only on validation.
        score = (200.0 if q == 0.0 else 110.0) if n_dates > 10 else (
            120.0 if q == 0.0 else 300.0
        )
        equity = [100.0 + (score - 100.0) * i / max(1, n_dates - 1) for i in range(n_dates)]
        return {
            "equity_curve": equity,
            "bar_dates": _traded(cache, options),
            "initial_capital": 100.0,
            "final_equity": score,
            "trades": [],
        }

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    result = cross_validated_optimize(
        _build,
        _frame(),
        {"q": [0.0, 1.0]},
        objective=lambda _metrics, run: run["final_equity"],
        n_splits=4,
        warmup_bars=0,
        capture_candidate_returns=True,
    )

    assert result.best_config == {"q": 0.0}
    # candidates x (six training segments + four validation folds): the two middle folds
    # train on the runs before and after their test block separately (RES-00)
    assert len(calls) == 2 * (6 + 4)
    assert len(result.folds) == 4
    assert all(fold["training_sample"]["role"] == "training" for fold in result.folds)
    assert all(fold["validation_sample"]["role"] == "validation" for fold in result.folds)
    by_q = {row.config["q"]: row for row in result.scored}
    assert by_q[1.0].validation_score > by_q[0.0].validation_score
    assert by_q[0.0].selection_score > by_q[1.0].selection_score
    assert len(result.selected_oos_returns) == 4


def test_cv_warmup_is_loaded_but_excluded_from_validation_returns(monkeypatch):
    validation_lengths: list[int] = []

    def fake(strategies, cache, _capital, options=None):
        n = len(_traded(cache, options))
        # An equity point per loaded date makes scored return length observable.
        equity = [100.0 + i for i in range(n)]
        validation_lengths.append(n)
        return {
            "equity_curve": equity,
            "bar_dates": _traded(cache, options),
            "initial_capital": equity[0],
            "final_equity": equity[-1],
            "trades": [],
        }

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    result = cross_validated_optimize(
        _build,
        _frame(),
        {"q": [0.0]},
        objective=lambda _metrics, run: run["final_equity"],
        n_splits=4,
        warmup_bars=3,
        capture_candidate_returns=True,
    )

    row = result.scored[0]
    assert [len(values) for values in row.fold_returns] == [10, 10, 10, 10]
    assert [fold["validation_sample"]["warmup_bars"] for fold in result.folds] == [0, 3, 3, 3]
    assert all(fold["validation_sample"]["start"] for fold in result.folds)


def test_cv_metrics_use_each_result_annualization_basis(monkeypatch):
    observed: list[tuple[float, float]] = []

    def fake(strategies, cache, _capital, options=None):
        equity = [100.0 + i for i in range(len(_traded(cache, options)))]
        return {
            "equity_curve": equity,
            "bar_dates": _traded(cache, options),
            "initial_capital": equity[0],
            "final_equity": equity[-1],
            "trading_days_per_year": 365,
            "trades": [],
        }

    def objective(metrics, _result):
        observed.append((metrics["_years"], metrics["Periods"]))
        return metrics["NetProfit"]

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    result = cross_validated_optimize(
        _build,
        _frame(),
        {"q": [0.0]},
        objective=objective,
        n_splits=4,
        warmup_bars=0,
    )

    assert result.status == "ok"
    assert len(observed) == 10  # six training segments plus four validation evaluations
    assert all(years == pytest.approx(periods / 365) for years, periods in observed)


def test_cv_rejects_oos_labeled_objective_before_engine_work(monkeypatch):
    def should_not_run(*_args, **_kwargs):
        raise AssertionError("invalid objective must be rejected before CV execution")

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", should_not_run)
    with pytest.raises(ValueError, match=r"cannot end in \*_oos"):
        cross_validated_optimize(
            _build,
            _frame(),
            {"q": [0.0]},
            objective="sharpe_oos",
            n_splits=4,
            warmup_bars=0,
        )


def test_wfo_rejects_oos_labeled_objective_before_engine_work(monkeypatch):
    def should_not_run(*_args, **_kwargs):
        raise AssertionError("invalid objective must be rejected before WFO execution")

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", should_not_run)
    with pytest.raises(ValueError, match=r"cannot end in \*_oos"):
        walk_forward_optimize(
            _build,
            _frame(),
            {"q": [0.0]},
            objective="sharpe_oos",
            n_windows=2,
            warmup_bars=0,
        )


def test_cv_candidate_fold_failure_is_explicit_and_ineligible(monkeypatch):
    def fake(strategies, cache, _capital, options=None):
        if float(strategies[0]["q"]) == 1.0:
            raise RuntimeError("broken candidate")
        equity = [100.0 + i for i in range(len(_traded(cache, options)))]
        return {
            "equity_curve": equity,
            "bar_dates": _traded(cache, options),
            "initial_capital": 100.0,
            "final_equity": 101.0,
            "trades": [],
        }

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    result = cross_validated_optimize(
        _build,
        _frame(),
        {"q": [0.0, 1.0]},
        objective=lambda _metrics, run: run["final_equity"],
        n_splits=4,
        warmup_bars=0,
        capture_candidate_returns=True,
    )

    broken = next(row for row in result.scored if row.config["q"] == 1.0)
    assert broken.status == "error"
    assert broken.selection_score is None
    assert broken.validation_score is None
    assert broken.fold_returns == [None, None, None, None]
    assert all(cell["status"] == "error" for cell in broken.fold_results)
    assert result.best_config == {"q": 0.0}


def test_wfo_changing_candidate_sets_are_unioned_not_silently_dropped(monkeypatch):
    import photontest.research.walk_forward as wfo_module

    candidate_sets = [[0.0, 1.0], [1.0, 2.0]]
    call_index = 0

    def fake_optimize(*_args, **_kwargs):
        nonlocal call_index
        values = candidate_sets[call_index]
        call_index += 1
        trials = [
            OPT.Trial(
                trial_id=index,
                config={"q": value},
                objective=10.0 - index,
                metrics={"Sharpe": 1.0},
                status="ok",
            )
            for index, value in enumerate(values)
        ]
        return OPT.OptimizeResult(
            best=trials[0], trials=trials, n_trials=len(trials),
            direction="max", method="genetic", seed=0,
        )

    def fake_engine(strategies, cache, _capital, options=None):
        q = float(strategies[0]["q"])
        equity = [100.0 + q + index for index in range(len(_traded(cache, options)))]
        return {
            "equity_curve": equity,
            "bar_dates": _traded(cache, options),
            "initial_capital": equity[0],
            "final_equity": equity[-1],
            "trades": [],
        }

    monkeypatch.setattr(wfo_module, "optimize", fake_optimize)
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake_engine)
    result = wfo_module.walk_forward_optimize(
        _build,
        _frame(18),
        {"q": [0.0, 1.0, 2.0]},
        objective=lambda _metrics, run: run["final_equity"],
        n_windows=2,
        warmup_bars=2,
        capture_candidate_oos=True,
    )

    receipt = result.candidate_oos_returns
    assert receipt["status"] == "ok"
    assert receipt["n_candidates"] == 3
    assert [len(item["configs"]) for item in receipt["candidate_sets"]] == [2, 2]
    assert len(receipt["cells"]) == 2 * 3
    assert all(cell["status"] == "ok" for cell in receipt["cells"])
    assert len(receipt["matrix"][0]) == 3
    assert len(receipt["matrix"]) == 12  # one return per OOS bar, including each first bar
    q0_index = receipt["configs"].index({"q": 0.0})
    assert receipt["matrix"][0][q0_index] == pytest.approx(102.0 / 101.0 - 1.0)
    assert result.windows[0].oos_return == pytest.approx(107.0 / 101.0 - 1.0)
    assert result.windows[0].oos_return == pytest.approx(
        math.prod(1.0 + row[q0_index] for row in receipt["matrix"][:6]) - 1.0
    )
