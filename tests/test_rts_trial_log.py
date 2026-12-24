"""The count of tries of a script (Test, Optimize, sweep, walk-forward) and the sealed holdout of RTS -test/-optimize."""
import json
import time

import numpy as np
import pandas as pd
import pytest

import photontest.realtest_execution as rte
from photontest.app_services.adapters.photontest_adapter import load_data
from photontest.cli import main
from photontest.cli_results import build_report
from photontest.metrics.overfitting import deflated_sharpe_ratio
from photontest.realtest_execution import run_rts
from photontest.research.trial_registry import TrialRegistry, default_registry_path
from photontest.research.tries import log_tries, luck_sharpe, tries_line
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


def _runs(script, data, log, *texts, **kwargs):
    for text in texts:
        script.write_text(text)
        result = run_rts(script, data=data, trial_log=log, **kwargs)
    return result.trial_log


def test_counting_changes_no_result_and_can_be_switched_off(case, monkeypatch, tmp_path):
    script, data, log = case
    off = run_rts(script, data=data, trial_log=False)
    assert off.trial_log is None and not log.exists() and not (tmp_path / "trial_registry.db").exists()
    counted = run_rts(script, data=data)  # the computer's own registry (this test's folder)
    assert counted.trial_log["n_trials"] == 1 and (tmp_path / "trial_registry.db").exists()
    same = lambda result: json.dumps(result.results, default=str, sort_keys=True)
    assert same(off) == same(counted) and off.data_used == counted.data_used
    monkeypatch.setenv("PHOTONTEST_TRIAL_REGISTRY_PATH", "off")
    assert run_rts(script, data=data).trial_log is None


def test_the_first_counted_test_says_what_is_kept_and_only_once(case):
    script, data, log = case
    notes = [[note for note in run_rts(script, data=data, trial_log=log).notes if "counts the tests" in note] for _ in range(2)]
    assert len(notes[0]) == 1 and not notes[1]
    for word in (str(log), "Nothing leaves the computer", "PHOTONTEST_TRIAL_REGISTRY_PATH=off"):
        assert word in notes[0][0]


def test_a_second_identical_run_adds_nothing_and_the_sharpe_is_the_reported_one(case):
    script, data, log = case
    first = run_rts(script, data=data, trial_log=log)
    info, book = first.trial_log, build_report(first.results)["book"]
    assert (info["n_trials"], info["n_sharpes"], info["history"]) == (1, 1, "recorded")
    assert info["sharpe"] == book["sharpe"] and info["luck_sharpe"] is None  # one try: nothing was searched
    assert tries_line(info) == "tries of this script: 1"
    again = run_rts(script, data=data, trial_log=log).trial_log
    assert "counts the tests" in info["count_note"] and again == {**info, "count_note": None}


def test_renames_comments_and_fresh_prices_keep_the_count_and_a_new_rule_starts_one(case):
    import os
    script, data, log = case
    first = _runs(script, data, log, HOLD)
    os.utime(data, (1, 1))
    renamed = script.with_name("other.rts")
    more = _runs(renamed, data, log, "// a remark\n" + HOLD, HOLD.replace("Quantity: 10", "Quantity: 17"))
    assert more["registry_key"] == first["registry_key"] and more["n_trials"] == 2
    options = run_rts(script, data=data, trial_log=log, engine_options={"capital_factor": 2.0}).trial_log
    assert options["registry_key"] == first["registry_key"] and options["n_trials"] == 3
    changed = _runs(script, data, log, HOLD.replace("ExitRule: 0", "ExitRule: BarNum > 30"))
    assert changed["registry_key"] != first["registry_key"] and changed["n_trials"] == 1


def test_the_luck_line_rises_with_every_try_and_near_copies_cannot_lower_it():
    """The review's case: five spread-out tries, then 50 near copies. The old score went up; the bar must too."""
    rng = np.random.default_rng(5)
    best = rng.normal(0, 0.01, 2500)
    best += 0.08 * best.std() - best.mean()
    spread = [-0.08, -0.04, 0.0, 0.04, 0.08]
    copies = spread + list(np.linspace(-0.005, 0.005, 50))
    assert deflated_sharpe_ratio(best, copies) > deflated_sharpe_ratio(best, spread) + 0.3  # why it is not shown
    bars = [luck_sharpe(n, 2500 / 252) for n in range(5, 200)]
    assert bars == sorted(bars) and luck_sharpe(55, 2500 / 252) > luck_sharpe(5, 2500 / 252)
    assert luck_sharpe(4, 10) is None and luck_sharpe(5, 0) is None


@pytest.mark.parametrize("tries", [10, 100])
def test_the_luck_line_is_what_the_best_of_many_noise_series_reaches(tries):
    rng = np.random.default_rng(tries)
    returns = rng.normal(0, 0.01, (300, 1260, tries))
    best = (returns.mean(axis=1) / returns.std(axis=1, ddof=1)).max(axis=1) * np.sqrt(252)
    assert luck_sharpe(tries, 5) == pytest.approx(best.mean(), rel=0.06)


def test_the_luck_line_needs_five_finished_tries_over_comparable_days(case):
    script, data, log = case
    short = HOLD.replace("EndDate: Latest", "EndDate: 2024-01-19")
    for quantity in range(1, 7):  # six tries over a quarter of the days: not comparable
        info = _runs(script, data, log, short.replace("Quantity: 10", f"Quantity: {quantity}"))
    info = _runs(script, data, log, *(HOLD.replace("Quantity: 10", f"Quantity: {q}") for q in range(1, 5)))
    assert info["n_sharpes"] == 10 and info["n_comparable"] == 4 and info["luck_sharpe"] is None
    assert "Luck" not in tries_line(info)
    info = _runs(script, data, log, HOLD.replace("Quantity: 10", "Quantity: 5"))
    assert info["n_comparable"] == 5 and info["luck_sharpe"] == pytest.approx(luck_sharpe(5, info["years"]))


def test_comparable_counts_shared_trading_days_not_calendar_days(tmp_path):
    registry = TrialRegistry(tmp_path / "t.db")
    days = [f"2024-06-{day:02d}" for day in (4, 5, 6, 7, 10, 11, 12)]
    try:
        registry.log_family("v2:x", [], {"three": {"sharpe": 1.0, "first_day": "2024-06-07", "last_day": "2024-06-11"}})
        assert registry.log_family("v2:x", [], {}, days)[0]["n_comparable"] == 0  # 3 of 7
        registry.log_family("v2:x", [], {"four": {"sharpe": 1.0, "first_day": "2024-06-06", "last_day": "2024-06-11"}})
        assert registry.log_family("v2:x", [], {}, days)[0]["n_comparable"] == 1
    finally:
        registry.close()


def test_another_bound_file_and_another_asked_end_are_other_setups(case, tmp_path):
    from photontest.research.rts_walk_forward import walk_forward_script
    script, data, log = case
    script.write_text(HOLD.replace("Settings:", "Import:\n    DataSource: CSV\n    CSVFile: prices.csv\n"
                                   "    CSVFields: Date, Symbol, Open, High, Low, Close, Volume\nSettings:"))
    for place in ("old", "new"):
        (tmp_path / place).mkdir()
        (tmp_path / place / "bars.csv").write_text(open(data).read())
        info = run_rts(script, file_bindings={"prices.csv": tmp_path / place / "bars.csv"}, trial_log=log).trial_log
    assert info["n_trials"] == 2
    script.write_text(TREND)
    for end in ("2024-03-01", "2024-03-15"):
        walk_forward_script(script, {"len": [2, 3]}, first_oos="2024-02-15", oos_months=1, min_is_years=0.05, data=data,
                            trial_log=log, end=end)
    assert run_rts(script, data=data, trial_log=log).trial_log["n_trials"] == 5


def test_an_ensembles_list_is_part_of_the_setup(case):
    script, data, log = case
    book = TREND.replace("len: 2, 5 def 3 {x}", "len: 2, 3, 5").replace("Strategy: Trend", "Strategy: Trend\n    Ensemble: len")
    first = _runs(script, data, log, book)
    second = _runs(script, data, log, book.replace("len: 2, 3, 5", "len: 2, 4, 5"))
    assert first["registry_key"] == second["registry_key"] and second["n_trials"] == 2


def test_a_run_the_engine_stopped_counts_as_tried_not_as_finished(case, monkeypatch):
    script, data, log = case
    original = rte._run_photon

    def failing(*args, **kwargs):
        raise RuntimeError("engine stopped")

    monkeypatch.setattr(rte, "_run_photon", failing)
    with pytest.raises(RuntimeError, match="engine stopped"):
        run_rts(script, data=data, trial_log=log)
    monkeypatch.setattr(rte, "_run_photon", original)
    info = _runs(script, data, log, HOLD.replace("Quantity: 10", "Quantity: 17"))
    assert (info["n_trials"], info["n_sharpes"]) == (2, 1)


def test_older_entries_stay_and_read_as_history_unknown(case):
    script, data, log = case
    registry = TrialRegistry(log)
    registry.record_trials("old|space|Sharpe|data", ["x", "y"])
    registry.close()
    info = _runs(script, data, log, HOLD)
    assert info["n_trials"] == 1 and info["history"] == "unknown"
    registry = TrialRegistry(log)
    try:
        assert registry.trial_count("old|space|Sharpe|data") == 2
    finally:
        registry.close()


@pytest.mark.parametrize("trouble", ["folder is a file", "busy", "newer", "read only"])
def test_a_registry_that_cannot_be_written_never_stops_a_test(case, trouble, monkeypatch):
    import sqlite3
    script, data, log = case
    if trouble == "folder is a file":
        log.parent.write_text("")
    else:
        TrialRegistry(log).close()
    holder = sqlite3.connect(log) if trouble in {"busy", "newer"} else None
    if trouble == "read only":
        log.chmod(0o444)
        log.parent.chmod(0o555)
    monkeypatch.setattr("photontest.research.trial_registry.PATIENCE", 0.05)
    if trouble == "busy":
        holder.execute("BEGIN EXCLUSIVE")
    elif trouble == "newer":
        holder.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
        holder.commit()
    result = run_rts(script, data=data, trial_log=log)
    assert result.results and result.trial_log["n_trials"] is None
    assert any("was not counted" in note for note in result.notes)
    started = time.perf_counter()
    assert log_tries(log, "v2:x", ["y"], keys=["v2:x"])[0] == {}
    assert time.perf_counter() - started < 0.1  # it does not wait for the file either
    log.parent.chmod(0o755)
    if holder is not None:
        holder.close()


def test_two_programs_counting_at_once_lose_nothing_silently(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    log = tmp_path / "shared.db"
    TrialRegistry(log).close()

    def count(name):
        return [log_tries(log, "v2:x", [f"{name}{i}"], keys=["v2:x"]) for i in range(40) if not time.sleep(0.002)]

    with ThreadPoolExecutor(2) as pool:
        said = [answer for answers in pool.map(count, "ab") for answer in answers]
    counted = sum(bool(counts) for counts, _ in said)  # a very busy computer may miss one, but then the run says so
    assert counted > 40 and all(counts or "not counted" in note for counts, note in said)
    assert log_tries(log, "v2:x", keys=["v2:x"], wait=True)[0]["n_trials"] == counted


def test_counting_costs_little(case):
    from photontest.cli_results import book_line
    from photontest.realtest_execution import _parse_rts_located, _rts_trial_log, _rts_trial_start
    from photontest.rts_variants import setup_hash
    script, data, log = case
    results = run_rts(script, data=data, trial_log=log).results
    authored, index = _parse_rts_located(script, mode="test", file_bindings=None, source_text=None)
    spent = []
    for _ in range(5):
        started = time.perf_counter()
        start = _rts_trial_start(index, authored, script, log)
        book = book_line(results)
        _rts_trial_log(start, {}, [setup_hash(start)], {setup_hash(start): book}, book)
        spent.append(time.perf_counter() - started)
    assert min(spent) < 0.02


def test_test_run_sweep_and_walk_forward_share_one_family(case):
    from photontest.research.rts_walk_forward import walk_forward_script
    script, data, log = case
    name = next(n["name"] for n in list_numbers(script) if ".quantity@" in n["name"])
    sweep = sweep_script(script, [name], mode="list", values=[10, 20], data=data, registry_path=log)
    assert sweep["n_trials"] == 2 and sweep["n_sharpes"] == 2
    info = run_rts(script, data=data, trial_log=log).trial_log
    # Quantity 10 is the sweep's first variant, so the count stays 2.
    assert info["registry_key"] == sweep["registry_key"] and info["n_trials"] == 2
    script.write_text(TREND)
    walk_forward_script(script, {"len": [2, 3, 5]}, first_oos="2024-02-15", oos_months=1, min_is_years=0.05, data=data, trial_log=log)
    after = run_rts(script, data=data, trial_log=log).trial_log  # len 3 is one of the three candidates
    assert after["n_trials"] == 3 and after["n_sharpes"] == 3


def test_optimize_logs_every_trial_and_reports_its_best(case):
    script, data, log = case
    script.write_text(TREND)
    result = run_rts(script, mode="optimize", data=data, trial_log=log)
    trials = result.optimization.trials
    assert len(trials) == 6  # len 3 (the default), 2, 5 by q 10, 20
    info = result.trial_log
    assert info["n_trials"] == 6 and info["n_sharpes"] == 6
    assert info["luck_sharpe"] == pytest.approx(luck_sharpe(6, info["years"]))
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
    assert sealed.trial_log["holdout_start"] == "2024-03-01" and sealed.trial_log["holdout_opened"] is False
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


def test_an_opening_is_recorded_in_the_computers_own_file(case):
    script, data, log = case
    with pytest.raises(ValueError, match="trial_log"):
        run_rts(script, data=data, trial_log=False, holdout_start="2024-03-01", open_holdout="final look")
    info = run_rts(script, data=data, trial_log=log, holdout_start="2024-03-01").trial_log
    run_rts(script, data=data, trial_log=log, open_holdout="final look")
    registry = TrialRegistry(default_registry_path())  # the days belong to this computer, not to one count file
    try:
        assert [row["reason"] for row in registry.holdout_opens(info["registry_key"])] == ["final look"]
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
    assert main(["-test", str(script), "--data", data, "--json", "--no-trial-log"]) == 0
    assert "trial_log" not in json.loads(capsys.readouterr().out)
    assert not log.exists()
    assert main(["-test", str(script), "--data", data, "--json", "--trial-log", str(log),
                 "--holdout-start", "2024-03-01"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["trial_log"]["n_trials"] == 1
    assert summary["trial_log"]["holdout_start"] == "2024-03-01"
    assert main(["-test", str(script), "--data", data, "--trial-log", str(log)]) == 0
    text = capsys.readouterr().out
    assert "tries of this script: 1\n" in text and "DSR" not in text
