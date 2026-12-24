"""One cutoff and one opening record per project: a rename, an edit, a sweep or a saved run cannot get around it."""
import json

import numpy as np
import pandas as pd
import pytest

from photontest.cli import main
from photontest.realtest_execution import run_rts
from photontest.research.trial_registry import default_registry_path
from photontest.rts_variants import list_numbers, reusable_data_used, sweep_script
from photontest_mcp.variant_tools import compact_analysis

SCRIPT = """Settings:
    StartDate: 2024-01-02
    EndDate: Latest
Strategy: Trend
    Side: Long
    Quantity: 10
    QtyType: Shares
    EntrySetup: C > MA(C, 3)
    ExitRule: C < MA(C, 3)
"""
CUT, BEFORE = "2024-03-01", pd.Timestamp("2024-02-29")


@pytest.fixture
def case(tmp_path):
    dates = pd.bdate_range("2024-01-01", periods=80)
    closes = 100 * np.cumprod(1 + np.random.default_rng(7).normal(0.001, 0.015, len(dates)))
    bars = tmp_path / "bars.csv"
    bars.write_text("Date,Symbol,Open,High,Low,Close,Volume\n" + "".join(
        f"{d.date()},AAA,{c:.2f},{c * 1.01:.2f},{c * 0.99:.2f},{c:.2f},10000\n" for d, c in zip(dates, closes)))
    script = tmp_path / "case.rts"
    script.write_text(SCRIPT)
    return script, str(bars)


def last(result):
    return pd.to_datetime(result.results[0]["bar_dates"]).max()


def test_the_cutoff_stays_for_later_runs_renames_and_changed_rules(case):
    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    assert last(run_rts(script, data=data)) == BEFORE  # nothing said: still set aside
    renamed = script.with_name("renamed.rts")
    renamed.write_text(SCRIPT)
    assert last(run_rts(renamed, data=data)) == BEFORE
    renamed.write_text(SCRIPT.replace("ExitRule: C < MA(C, 3)", "ExitRule: BarsHeld >= 2"))
    assert last(run_rts(renamed, data=data)) == BEFORE  # a new rule under a known name
    other = script.with_name("other.rts")
    other.write_text(SCRIPT.replace("ExitRule: C < MA(C, 3)", "ExitRule: C < O"))
    assert last(run_rts(other, data=data)) > BEFORE  # another script is another project


def test_a_cut_run_says_so_first_with_the_date_and_the_ways_on(case, capsys):
    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    note = run_rts(script, data=data).notes[0]
    for words in ("stops on 2024-02-29", "from 2024-03-01 on are set aside", "opened once, with a reason"):
        assert words in note
    assert "--" not in note
    assert main(["-test", str(script), "--data", data]) == 0
    said = capsys.readouterr().out.splitlines()[1]
    assert "stops on 2024-02-29" in said and "--open-holdout" in said and "--new-project" in said


def test_the_date_is_fixed_until_newer_data_than_anything_seen(case):
    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    for date in ("2024-03-15", "2024-02-15"):
        with pytest.raises(ValueError, match="already set aside from 2024-03-01"):
            run_rts(script, data=data, holdout_start=date)
    run_rts(script, data=data, open_holdout="final look")
    run_rts(script, data=data, holdout_start="2024-06-03")  # after every day this project has seen
    assert last(run_rts(script, data=data)) > pd.Timestamp("2024-04-01")


def test_a_period_an_earlier_run_saw_is_called_already_viewed(case):
    script, data = case
    fresh = run_rts(script, data=data, holdout_start=CUT)
    assert "Already viewed" not in fresh.notes[0] and fresh.trial_log["holdout_viewed"] is None
    other = script.with_name("other.rts")
    other.write_text(SCRIPT.replace("MA(C, 3)", "MA(O, 3)"))
    run_rts(other, data=data)
    seen = run_rts(other, data=data, holdout_start=CUT)
    assert "Already viewed" in seen.notes[0] and seen.trial_log["holdout_viewed"] == "2024-04-19"


def test_opening_shows_the_held_out_days_alone_once_for_one_setup(case):
    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    before = run_rts(script, data=data).trial_log["n_trials"]
    opened = run_rts(script, data=data, open_holdout="final look")
    dates = pd.to_datetime(opened.results[0]["bar_dates"])
    assert dates.min() == pd.Timestamp(CUT) and dates.max() == pd.Timestamp("2024-04-19")
    # The indicators are warm: MA(C, 3) is known on the first held-out day.
    assert min(trade["entry_date"] for trade in opened.results[0]["trades"]) <= 2
    assert opened.trial_log["holdout_opened"] is True and opened.trial_log["holdout_opening"] == 1
    assert run_rts(script, data=data).trial_log["n_trials"] == before  # a look is no new try
    assert last(run_rts(script, data=data)) == BEFORE  # and the days stay set aside for the work after it
    script.with_name("copy.rts").write_text(SCRIPT.replace("Quantity: 10", "Quantity: 20"))
    with pytest.raises(ValueError, match="already opened.*final look"):
        run_rts(script.with_name("copy.rts"), data=data, open_holdout="again")
    assert run_rts(script, data=data, open_holdout="again", reopen=True).trial_log["holdout_opening"] == 2
    with pytest.raises(ValueError, match="one setup"):
        run_rts(script, mode="optimize", data=data, open_holdout="best of many")
    with pytest.raises(ValueError, match="Nothing is set aside"):
        fresh = script.with_name("fresh.rts")
        fresh.write_text(SCRIPT.replace("MA(C, 3)", "MA(O, 3)"))
        run_rts(fresh, data=data, open_holdout="look")


def test_a_script_that_starts_inside_the_days_set_aside(case):
    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    late = SCRIPT.replace("StartDate: 2024-01-02", "StartDate: 2024-03-18")
    with pytest.raises(ValueError, match="from 2024-03-01 on are set aside"):  # never a bare "no data"
        run_rts(script, data=data, source_text=late)
    opened = run_rts(script, data=data, source_text=late, open_holdout="final look")
    assert pd.to_datetime(opened.results[0]["bar_dates"]).min() == pd.Timestamp("2024-03-18")


def test_a_new_script_under_an_old_name_can_start_a_new_project(case):
    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    script.write_text(SCRIPT.replace("MA(C, 3)", "MA(O, 9)"))
    assert last(run_rts(script, data=data)) == BEFORE
    assert last(run_rts(script, data=data, new_project=True)) > BEFORE
    assert last(run_rts(script, data=data)) > BEFORE  # it stays its own project
    script.with_name("old.rts").write_text(SCRIPT)
    assert last(run_rts(script.with_name("old.rts"), data=data)) == BEFORE  # the first one keeps its days


def test_research_tools_and_uncounted_runs_stop_there_too(case):
    from photontest.research.rts_walk_forward import walk_forward_script

    script, data = case
    script.write_text(SCRIPT.replace("Strategy:", "Parameters:\n    Len: 2, 3 def 3\nStrategy:").replace("MA(C, 3)", "MA(C, Len)"))
    run_rts(script, data=data, holdout_start=CUT)
    assert last(run_rts(script, data=data, trial_log=False)) == BEFORE
    name = next(n["name"] for n in list_numbers(script) if ".quantity@" in n["name"])
    sweep = sweep_script(script, [name], mode="list", values=[10, 20], data=data)
    rows = sweep["variants"]
    assert "stops on 2024-02-29" in compact_analysis(sweep, 0, 10, None)["holdout_note"]
    assert {row["equity"]["dates"][-1] for row in rows} == {"2024-02-29"}
    walked = walk_forward_script(script, {"Len": [2, 3]}, first_oos="2024-02-01", oos_months=1, min_is_years=0.05, data=data)
    assert walked.windows["oos_end"].max() == BEFORE and last(walked.stitched) == BEFORE
    assert run_rts(script, mode="optimize", data=data).data_used["last_bar"].startswith("2024-02-29")
    used = reusable_data_used(script, source_text=script.read_text(), data=data)
    assert used["last_bar"].startswith("2024-02-29")


def test_scripts_without_a_file_of_their_own_are_not_one_project(case):
    """PhotonDesk runs sweeps of unsaved sessions under one stand-in path."""
    script, data = case
    stand_in = script.with_name("session.rts")
    texts = SCRIPT, SCRIPT.replace("MA(C, 3)", "MA(O, 3)")
    for text in texts:
        run_rts(stand_in, source_text=text, data=data)
    run_rts(script, data=data, holdout_start=CUT)
    assert last(run_rts(stand_in, source_text=texts[0], data=data)) == BEFORE  # the same rules
    assert last(run_rts(stand_in, source_text=texts[1], data=data)) > BEFORE


def test_another_count_file_or_no_count_does_not_get_around_the_date(case, tmp_path):
    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    other = tmp_path / "other.db"
    elsewhere = run_rts(script, data=data, trial_log=other)
    assert last(elsewhere) == BEFORE and elsewhere.trial_log["n_trials"] == 1 and "stops on 2024-02-29" in elsewhere.notes[0]
    with pytest.raises(ValueError, match="already set aside from 2024-03-01"):
        run_rts(script, data=data, trial_log=other, holdout_start="2024-04-01")
    uncounted = run_rts(script, data=data, trial_log=False)
    assert last(uncounted) == BEFORE and "A run that is not counted stops there too." in uncounted.notes[0]


def test_order_sheets_read_todays_bars(case):
    script, data = case
    script.write_text(SCRIPT.replace("EntrySetup: C > MA(C, 3)", "EntrySetup: 1").replace("ExitRule: C < MA(C, 3)", "ExitRule: 0"))
    plain = run_rts(script, mode="orders", data=data).data_used
    run_rts(script, data=data, holdout_start=CUT)
    sealed = run_rts(script, mode="orders", data=data)
    assert sealed.data_used == plain and sealed.data_used["last_bar"].startswith("2024-04-19")


def test_a_date_that_cannot_be_kept_stops_the_run(case, monkeypatch, tmp_path):
    import sqlite3
    from photontest.research import trial_registry

    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    run_rts(script, data=data, open_holdout="look")
    monkeypatch.setattr(trial_registry, "PATIENCE", 0.05)
    holder = sqlite3.connect(default_registry_path())
    holder.execute("BEGIN EXCLUSIVE")
    for asked in ({"holdout_start": "2024-06-03"}, {"new_project": True}):
        with pytest.raises(ValueError, match="Nothing was set aside"):
            run_rts(script, data=data, **asked)
    holder.close()
    assert last(run_rts(script, data=data)) == BEFORE  # the date there was still holds
    (tmp_path / "blocked").write_text("")
    monkeypatch.setenv("PHOTONTEST_TRIAL_REGISTRY_PATH", str(tmp_path / "blocked" / "t.db"))
    with pytest.raises(ValueError, match="Nothing was set aside"):
        run_rts(script, data=data, holdout_start=CUT)


def test_a_date_that_cannot_be_read_is_said_in_the_first_line(case, monkeypatch):
    import sqlite3
    import time
    from photontest.research import trial_registry

    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    monkeypatch.setattr(trial_registry, "PATIENCE", 0.3)
    holder = sqlite3.connect(default_registry_path())
    holder.execute("BEGIN EXCLUSIVE")
    started = time.perf_counter()
    result = run_rts(script, data=data)
    assert time.perf_counter() - started > 0.25  # it waited for the other program first
    holder.close()
    assert last(result) > BEFORE
    assert "could not be checked" in result.notes[0] and "the whole period is shown" in result.notes[0]


def test_the_command_line_takes_the_three_options(case, capsys):
    script, data = case
    assert main(["-test", str(script), "--data", data, "--json", "--holdout-start", CUT]) == 0
    assert json.loads(capsys.readouterr().out)["trial_log"]["holdout_start"] == CUT
    assert main(["-test", str(script), "--data", data, "--open-holdout", "final look"]) == 0
    assert "held-out days alone" in capsys.readouterr().out
    script.write_text(SCRIPT.replace("MA(C, 3)", "MA(O, 9)"))
    assert main(["-test", str(script), "--data", data, "--json", "--new-project"]) == 0
    assert json.loads(capsys.readouterr().out)["trial_log"]["holdout_start"] is None
    assert default_registry_path().exists()


# --- one record, every research tool obeys (Codex review of batch 3a) ------------------------------------------------

BOOK = """Settings:
    StartDate: 2024-01-02
    EndDate: Latest
Strategy: One
    Side: Long
    Quantity: 10
    QtyType: Shares
    EntrySetup: C > MA(C, 3)
    ExitRule: C < MA(C, 3)
Strategy: Two
    Side: Long
    Quantity: 5
    QtyType: Shares
    EntrySetup: C < MA(C, 5)
    ExitRule: C > MA(C, 5)
"""


def test_the_date_is_kept_in_one_file_wherever_the_run_counts(case, tmp_path):
    script, data = case
    counted = run_rts(script, data=data, trial_log=tmp_path / "other.db", holdout_start=CUT)
    assert last(counted) == BEFORE and last(run_rts(script, data=data)) == BEFORE
    assert run_rts(script, data=data, trial_log=tmp_path / "other.db", open_holdout="look").trial_log["holdout_opening"] == 1
    with pytest.raises(ValueError, match="already opened"):
        run_rts(script, data=data, open_holdout="look")


def test_a_reference_pack_stops_there_and_a_check_says_why_it_cannot_run(case, tmp_path, capsys):
    script, data = case
    full = tmp_path / "full"
    assert main(["reference", "make", str(script), "--data", data, "--out", str(full)]) == 0
    run_rts(script, data=data, holdout_start=CUT)
    assert main(["reference", "make", str(script), "--data", data, "--out", str(tmp_path / "pack")]) == 0
    assert "from 2024-03-01 on are set aside" in "".join(capsys.readouterr())
    cases = [json.loads(path.read_text())["cases"][0]["expected"] for path in (full, tmp_path / "pack")]
    assert "2024-04-" in json.dumps(cases[0]) and "2024-04-" not in json.dumps(cases[1])
    assert main(["reference", "check", str(full), "--data", data]) != 0
    assert "set aside" in "".join(capsys.readouterr())


def test_orders_and_scan_say_that_they_read_todays_bars(case):
    script, data = case
    script.write_text(SCRIPT + "Scan:\n    Filter: C > 0\n    Last: C\n")
    assert not any("set aside" in note for note in run_rts(script, mode="scan", data=data).notes)
    run_rts(script, data=data, holdout_start=CUT)
    for mode in ("orders", "scan"):
        result = run_rts(script, mode=mode, data=data)
        assert "today's bars" in result.notes[0] and "2024-03-01" in result.notes[0]
        assert result.data_used["last_bar"].startswith("2024-04-19")


def test_a_renamed_book_with_one_strategy_picked_still_stops_there(case):
    from photontest.research.book_report import build_book_report
    from photontest.research.rts_walk_forward import walk_forward_script
    from photontest.rts_variants import alone, run_script

    script, data = case
    script.write_text(BOOK.replace("Strategy: One", "Parameters:\n    Len: 3\nStrategy: One").replace("MA(C, 3)", "MA(C, Len)"))
    run_rts(script, data=data, holdout_start=CUT)
    copy = script.with_name("copy.rts")
    script.rename(copy)
    assert last(run_script(copy, keep=["One"], data=data, trial_log=False)) == BEFORE
    rows = alone(copy, data=data, only=["One"], include_portfolio=False)["units"]
    assert [row["equity"]["dates"][-1] for row in rows] == ["2024-02-29"]
    walked = walk_forward_script(copy, {"Len": [2, 3]}, first_oos="2024-02-01", oos_months=1, min_is_years=0.05, data=data, keep=["One"])
    assert walked.windows["oos_end"].max() == BEFORE and last(walked.stitched) == BEFORE
    report = build_book_report(copy, units="strategies", workers=1, data=data, benchmark="AAA")
    assert "2024-04" not in json.dumps(report, default=str)


def test_a_second_program_gets_the_first_ones_date(case, tmp_path):
    from photontest.research.trial_registry import TrialRegistry

    first, second = TrialRegistry(tmp_path / "r.db"), TrialRegistry(tmp_path / "r.db")
    try:
        assert first.set_aside(["v2:a", "path:b"], CUT)["start"] == CUT
        with pytest.raises(ValueError, match="already set aside from 2024-03-01"):
            second.set_aside(["v2:a", "path:b"], "2024-02-01")
        assert second.set_aside(["v2:a"], CUT)["start"] == CUT
    finally:
        first.close(), second.close()


def test_a_batch_that_could_not_be_counted_is_said_in_the_result(case, monkeypatch):
    import sqlite3
    from photontest.research import trial_registry

    script, data = case
    run_rts(script, data=data)
    monkeypatch.setattr(trial_registry, "PATIENCE", 0.05)
    holder = sqlite3.connect(default_registry_path())
    holder.execute("BEGIN EXCLUSIVE")
    name = next(n["name"] for n in list_numbers(script) if ".quantity@" in n["name"])
    result = sweep_script(script, [name], mode="list", values=[10, 20], data=data)
    holder.close()
    assert len(result["variants"]) == 2 and "were not counted" in result["count_note"]


def test_a_run_that_fails_uses_up_no_opening(case, monkeypatch, tmp_path):
    import photontest.realtest_execution as rte

    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    original = rte._run_photon
    monkeypatch.setattr(rte, "_run_photon", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("engine stopped")))
    with pytest.raises(RuntimeError):
        run_rts(script, data=data, open_holdout="look")
    monkeypatch.setattr(rte, "_run_photon", original)
    # An export that cannot be written uses up nothing either, whoever writes it.
    script.write_text(SCRIPT.replace("EndDate: Latest", "EndDate: Latest\n    SaveTradesAs: out/trades.csv"))
    (script.parent / "out").mkdir()
    (script.parent / "out").chmod(0o555)
    with pytest.raises(OSError):
        run_rts(script, data=data, open_holdout="look")
    assert main(["-test", str(script), "--data", data, "--open-holdout", "look", "--output", str(script.parent / "out" / "x")]) == 2
    (script.parent / "out").chmod(0o755)
    assert run_rts(script, data=data, open_holdout="look").trial_log["holdout_opening"] == 1
    assert [path.name for path in (script.parent / "out").iterdir()] == ["trades.csv"]
    calls = []
    monkeypatch.setattr(rte, "_run_photon", lambda *a, **k: calls.append(1))
    with pytest.raises(ValueError, match="already opened"):
        run_rts(script, data=data, open_holdout="again")
    assert not calls  # refused before anything runs


def test_a_count_and_a_warning_are_both_shown(case, tmp_path, monkeypatch):
    """The tries went to their own file, and the days shown could not be noted in the computer's."""
    import sqlite3
    from photontest.research import trial_registry
    from photontest.research.tries import tries_words

    script, data = case
    run_rts(script, data=data)
    monkeypatch.setattr(trial_registry, "PATIENCE", 0.05)
    holder = sqlite3.connect(default_registry_path())
    holder.execute("BEGIN IMMEDIATE")
    name = next(n["name"] for n in list_numbers(script) if ".quantity@" in n["name"])
    counts = sweep_script(script, [name], mode="list", values=[10, 20], data=data, registry_path=tmp_path / "other.db")
    holder.close()
    assert counts["n_trials"] == 2 and "last day" in counts["count_note"] and "not counted" not in counts["count_note"]
    shown, about = tries_words(counts)
    assert "tries of this script: 2." in shown and counts["count_note"] in shown and about is None


def test_a_program_that_crashed_while_writing_does_not_uncover_the_days(case, tmp_path, monkeypatch):
    """It leaves its journal beside the file, which only a connection that may write can undo."""
    import shutil
    import sqlite3

    script, data = case
    run_rts(script, data=data, holdout_start=CUT)
    file = default_registry_path()
    writer = sqlite3.connect(file, isolation_level=None)
    writer.execute("PRAGMA cache_size=5")
    writer.execute("BEGIN IMMEDIATE")
    writer.executemany("INSERT INTO trials VALUES (?, ?, ?)", [("v2:x" * 20, str(i) * 20, "now") for i in range(20000)])
    crashed = tmp_path / "crashed"
    crashed.mkdir()
    for suffix in ("", "-journal"):
        shutil.copy(f"{file}{suffix}", crashed / f"t.db{suffix}")
    writer.close()
    monkeypatch.setenv("PHOTONTEST_TRIAL_REGISTRY_PATH", str(crashed / "t.db"))
    assert last(run_rts(script, data=data, trial_log=False)) == BEFORE
