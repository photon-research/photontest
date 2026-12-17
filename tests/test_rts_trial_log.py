"""B19: opt-in trial log (honest N, family Sharpes, DSR) and sealed holdout for RTS -test/-optimize."""
import json

import numpy as np
import pandas as pd
import pytest

import photontest.realtest_execution as rte
from photontest.app_services.adapters.photontest_adapter import load_data
from photontest.cli import main
from photontest.metrics.overfitting import _per_period_sharpe, deflated_sharpe_ratio
from photontest.realtest_execution import run_rts
from photontest.research.trial_registry import TrialRegistry
from photontest.rts_check import script_default_data
from photontest.rts_import import import_rts
from photontest.rts_variants import _snapshot, list_numbers, sweep_script

HOLD = """Settings:
    StartDate: 2024-01-02
    EndDate: Latest
Strategy: Hold
    Side: Long
    Quantity: 10
    QtyType: Shares
    EntrySetup: BarNum = 1
    ExitRule: 0
"""
TREND = """Settings:
    StartDate: 2024-01-02
    EndDate: Latest
Parameters:
    len: 2, 5 def 3 {x}
    q: 10, 20 def 10 {x}
Strategy: Trend
    Side: Long
    Quantity: q
    QtyType: Shares
    EntrySetup: C > MA(C, len)
    ExitRule: C < MA(C, len)
OptimizeSettings:
    OptNoDialog: True
    OptimizeMode: Combinatorial
    OptScoreCol: NetProfit
    OptSortResults: False
    OptKeepNoTrades: True
"""


@pytest.fixture
def case(tmp_path):
    dates = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(7)
    closes = 100 * np.cumprod(1 + rng.normal(0.001, 0.015, len(dates)))
    lines = [f"{d.date()},AAA,{c:.2f},{c * 1.01:.2f},{c * 0.99:.2f},{c:.2f},10000" for d, c in zip(dates, closes)]
    bars = tmp_path / "bars.csv"
    bars.write_text("Date,Symbol,Open,High,Low,Close,Volume\n" + "\n".join(lines) + "\n")
    script = tmp_path / "case.rts"
    script.write_text(HOLD)
    return script, str(bars), tmp_path / "log" / "trials.db"


def _portfolio_returns(result):
    row = next((r for r in result.results if r.get("strategy_name") == "PORTFOLIO"), result.results[0])
    dates = pd.to_datetime(row["bar_dates"])
    equity = pd.Series(row["equity_curve"], index=dates).groupby(dates.normalize()).last().to_numpy()
    return equity[1:] / equity[:-1] - 1


def test_without_options_nothing_is_written_and_results_are_identical(case, tmp_path):
    script, data, log = case
    plain = run_rts(script, data=data)
    assert plain.trial_log is None
    assert not log.exists() and not (tmp_path / "trial_registry.db").exists()
    logged = run_rts(script, data=data, trial_log=log)
    assert json.dumps(plain.results, default=str, sort_keys=True) == json.dumps(logged.results, default=str,
                                                                                 sort_keys=True)
    assert plain.data_used == logged.data_used


def test_test_run_logs_one_trial_and_a_duplicate_config_counts_once(case):
    script, data, log = case
    first = run_rts(script, data=data, trial_log=log)
    info = first.trial_log
    assert info["n_trials"] == 1 and info["n_sharpes"] == 1
    assert info["sharpe"] == pytest.approx(_per_period_sharpe(_portfolio_returns(first)))
    # One finite Sharpe cannot estimate the trial spread: no DSR, said plainly.
    assert info["dsr"] is None and info["dsr_status"] == "insufficient_evidence"
    assert info["holdout_start"] is None and info["holdout_opened"] is False
    again = run_rts(script, data=data, trial_log=log).trial_log
    assert again["registry_key"] == info["registry_key"]
    assert again["n_trials"] == 1 and again["n_sharpes"] == 1
    registry = TrialRegistry(log)
    try:
        assert registry.family_sharpes(info["registry_key"]) == [pytest.approx(info["sharpe"])]
    finally:
        registry.close()


def test_number_edit_stays_in_family_structural_edit_opens_a_new_one(case):
    script, data, log = case
    first = run_rts(script, data=data, trial_log=log).trial_log
    script.write_text(HOLD.replace("Quantity: 10", "Quantity: 17"))
    edited = run_rts(script, data=data, trial_log=log)
    info = edited.trial_log
    assert info["registry_key"] == first["registry_key"]
    assert info["n_trials"] == 2 and info["n_sharpes"] == 2
    registry = TrialRegistry(log)
    try:
        sharpes = registry.family_sharpes(info["registry_key"])
        expected = deflated_sharpe_ratio(_portfolio_returns(edited), sharpes,
                                         n_trials=registry.trial_count(info["registry_key"]))
    finally:
        registry.close()
    assert info["dsr_status"] == "ok" and info["dsr"] == pytest.approx(expected)
    script.write_text(HOLD.replace("ExitRule: 0", "ExitRule: BarNum > 30"))
    structural = run_rts(script, data=data, trial_log=log).trial_log
    assert structural["registry_key"] != info["registry_key"]
    assert structural["n_trials"] == 1


def test_failed_attempt_counts_in_n_but_adds_no_sharpe(case, monkeypatch):
    script, data, log = case
    script.write_text(HOLD.replace("Quantity: 10", "Quantity: 17"))
    original = rte._run_photon

    def failing(*args, **kwargs):
        raise RuntimeError("engine stopped")

    monkeypatch.setattr(rte, "_run_photon", failing)
    with pytest.raises(RuntimeError, match="engine stopped"):
        run_rts(script, data=data, trial_log=log)
    monkeypatch.setattr(rte, "_run_photon", original)
    script.write_text(HOLD)
    info = run_rts(script, data=data, trial_log=log).trial_log
    assert info["n_trials"] == 2 and info["n_sharpes"] == 1
    assert info["dsr_status"] == "insufficient_evidence"


def test_test_run_and_sweep_share_one_family(case):
    script, data, log = case
    name = next(n["name"] for n in list_numbers(script) if ".quantity@" in n["name"])
    sweep = sweep_script(script, [name], mode="list", values=[10, 20], data=data, registry_path=log)
    assert sweep["n_trials"] == 2
    info = run_rts(script, data=data, trial_log=log).trial_log
    # Same structure and data: one family; Quantity 10 is the sweep's first variant, so N stays 2.
    assert info["registry_key"].split("|")[0] == sweep["registry_key"].split("|")[0]
    assert info["registry_key"].split("|")[-1] == sweep["registry_key"].split("|")[-1]
    assert info["n_trials"] == 2


def test_optimize_logs_every_trial_and_deflates_the_best(case):
    script, data, log = case
    script.write_text(TREND)
    result = run_rts(script, mode="optimize", data=data, trial_log=log)
    trials = result.optimization.trials
    assert len(trials) == 6  # len 3 (the default), 2, 5 by q 10, 20
    info = result.trial_log
    assert info["n_trials"] == 6
    assert 3 <= info["n_sharpes"] <= 6
    assert info["dsr_status"] == "ok" and 0.0 <= info["dsr"] <= 1.0
    # The defaults trial is the configuration a plain -test runs: no new trial.
    test = run_rts(script, data=data, trial_log=log).trial_log
    assert test["n_trials"] == 6
    # Optimizing again finds every configuration already counted.
    assert run_rts(script, mode="optimize", data=data, trial_log=log).trial_log["n_trials"] == 6


def test_holdout_clips_before_execution_including_supplied_data(case):
    script, data, log = case
    full = run_rts(script, data=data)
    sealed = run_rts(script, data=data, holdout_start="2024-03-01")
    dates = pd.to_datetime(sealed.results[0]["bar_dates"])
    assert dates.max() == pd.Timestamp("2024-02-29")
    assert sealed.data_used["last_bar"].startswith("2024-02-29")
    assert sealed.trial_log == {"registry_key": None, "n_trials": None, "n_sharpes": None, "sharpe": None,
                                "dsr": None, "dsr_status": None, "holdout_start": "2024-03-01",
                                "holdout_opened": False}
    path, authored, _, _ = _snapshot(script)
    config, _ = import_rts(path, _script=authored, default_data=script_default_data(authored, data))
    frame = load_data(rte._rts_data_spec(config))
    shared = run_rts(script, data=data, holdout_start="2024-03-01", _loaded_data=frame)
    assert pd.to_datetime(shared.results[0]["bar_dates"]).max() == pd.Timestamp("2024-02-29")
    assert pd.to_datetime(full.results[0]["bar_dates"]).max() > pd.Timestamp("2024-03-01")


def test_optimize_holdout_clips_before_preparation(case, monkeypatch):
    script, data, log = case
    script.write_text(TREND)
    seen = []
    original = rte._rts_opt_windows

    def windows(config, frame, settings):
        seen.append(frame.index.get_level_values("date").max())
        return original(config, frame, settings)

    monkeypatch.setattr(rte, "_rts_opt_windows", windows)
    result = run_rts(script, mode="optimize", data=data, trial_log=log, holdout_start="2024-03-01")
    assert seen == [pd.Timestamp("2024-02-29")]
    assert result.trial_log["holdout_start"] == "2024-03-01"


def test_opening_the_holdout_is_logged_once_and_adds_no_trial(case):
    script, data, log = case
    with pytest.raises(ValueError, match="trial_log"):
        run_rts(script, data=data, holdout_start="2024-03-01", open_holdout="final look")
    with pytest.raises(ValueError, match="holdout_start"):
        run_rts(script, data=data, trial_log=log, open_holdout="final look")
    run_rts(script, data=data, trial_log=log, holdout_start="2024-03-01")
    opened = run_rts(script, data=data, trial_log=log, holdout_start="2024-03-01", open_holdout="final look")
    assert opened.trial_log["holdout_opened"] is True
    assert opened.trial_log["n_trials"] == 1
    assert pd.to_datetime(opened.results[0]["bar_dates"]).max() > pd.Timestamp("2024-03-01")
    with pytest.raises(ValueError, match="already opened"):
        run_rts(script, data=data, trial_log=log, holdout_start="2024-03-01", open_holdout="again")
    again = run_rts(script, data=data, trial_log=log, holdout_start="2024-03-01", open_holdout="again",
                    reopen=True)
    assert again.trial_log["holdout_opened"] is True
    registry = TrialRegistry(log)
    try:
        assert len(registry.holdout_opens(f"rts:{script.resolve()}")) == 2
    finally:
        registry.close()


def test_holdout_refuses_a_parent_timeframe_source(case):
    script, data, log = case
    with pytest.raises(ValueError, match="Parent"):
        run_rts(script, data=data, holdout_start="2024-03-01",
                engine_options={"tf_data": {"1d": {"data_source": data}}})


def test_scan_refuses_trial_options(case):
    script, data, log = case
    with pytest.raises(ValueError, match="Test and Optimize"):
        run_rts(script, mode="scan", data=data, trial_log=log)


def test_cli_trial_log_and_holdout(case, capsys):
    script, data, log = case
    assert main(["-test", str(script), "--data", data, "--json"]) == 0
    assert "trial_log" not in json.loads(capsys.readouterr().out)
    assert not log.exists()
    assert main(["-test", str(script), "--data", data, "--json", "--trial-log", str(log),
                 "--holdout-start", "2024-03-01"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["trial_log"]["n_trials"] == 1
    assert summary["trial_log"]["holdout_start"] == "2024-03-01"
    assert main(["-test", str(script), "--data", data, "--trial-log", str(log)]) == 0
    text = capsys.readouterr().out
    # The same configuration on the full range: still one trial, one Sharpe (the latest).
    assert "trials in family: 1 (Sharpe logged for 1)" in text and "DSR: insufficient evidence" in text
