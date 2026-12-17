"""StatsGroup ``Using: @Group`` (B3, a PhotonTest extension): a reference stands for that group's members.

The importer replaces each ``@Group`` in a StatsGroup's ``Using`` list with the referenced group's members at parse
end, so everything later (Budget, caps, ``alone()``, conversion) sees plain strategy names. Only membership is
copied: the referenced group's caps and Budget stay with it. A script without ``@`` references imports exactly as
before.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest.rts_import as rts_import
from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts
from photontest.rts_import import import_rts, parse_rts_file
from photontest.rts_variants import alone, variant_source

PYTHON_LOOP = {"core": "python", "bar_core": "off"}


def _script(tmp_path, groups, *, sizes=("10", "10", "10")):
    tmp_path.mkdir(parents=True, exist_ok=True)
    csv = tmp_path / "bars.csv"
    dates = pd.bdate_range("2023-01-02", "2024-06-28")
    rng = np.random.default_rng(5)
    rows = []
    for k in range(4):
        close = 50 * (k + 1) * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(dates))))
        opens = close * (1 + rng.normal(0, 0.004, len(dates)))
        rows += [(d.strftime("%m/%d/%Y"), f"S{k}", o, max(o, c) * 1.01, min(o, c) * 0.99, c, 1e6)
                 for d, o, c in zip(dates, opens, close)]
    pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(csv, index=False)
    a, b, c = sizes
    text = f"""Import:
    DataSource: CSV
    CSVFile: {csv}
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    ImportMode: Full
    SaveAs: g.rtd

Settings:
    DataFile: g.rtd
    AccountSize: 100000

Strategy: DipA
    Side: Long
    EntrySetup: C < MA(C, 10) * 0.98
    ExitRule: BarsHeld >= 3
    QtyType: Percent
    Quantity: {a}

Strategy: DipB
    Side: Long
    EntrySetup: C < MA(C, 5) * 0.985
    ExitRule: BarsHeld >= 2
    QtyType: Percent
    Quantity: {b}

Strategy: Trend
    Side: Long
    EntrySetup: C > MA(C, 20)
    ExitRule: C < MA(C, 20)
    QtyType: Percent
    Quantity: {c}

{groups}
"""
    script = tmp_path / "g.rts"
    script.write_text(text)
    return script, {str(csv): str(csv)}


def _imported(script, bindings):
    return import_rts(script, file_bindings=bindings, read_bars=False)


def _errors(notes):
    return [n for n in notes if n.level == "error"]


def _members(script):
    return {g.name: g.members for g in parse_rts_file(script).stats_groups}


def _same_run(a, b):
    rows_a = {r["strategy_name"]: r for r in a.results}
    rows_b = {r["strategy_name"]: r for r in b.results}
    assert rows_a.keys() == rows_b.keys()
    assert sum(len(r.get("trades") or []) for r in a.results) > 20
    for name in rows_a:
        for key in ("trades", "equity_curve", "portfolio_equity_curve", "final_equity", "position_history"):
            np.testing.assert_equal(rows_a[name].get(key), rows_b[name].get(key), err_msg=f"{name}.{key}")
    pd.testing.assert_frame_equal(a.tables["stats"], b.tables["stats"])


DIPS = "StatsGroup: Dips\n    Using: DipA, DipB\n"


def test_ref_equals_spelled_out(tmp_path):
    ref = _script(tmp_path, DIPS + "\nStatsGroup: Book\n    Using: @Dips, Trend\n    MaxPositions: 4\n")
    (tmp_path / "hand").mkdir()
    hand = (tmp_path / "hand" / "g.rts", ref[1])  # the same script and bars, the list spelled out
    hand[0].write_text(ref[0].read_text().replace("Using: @Dips, Trend", "Using: DipA, DipB, Trend"))
    assert _members(ref[0])["Book"] == ["DipA", "DipB", "Trend"]
    config, notes = _imported(*ref)
    assert not _errors(notes), notes
    assert config == _imported(*hand)[0]
    _same_run(run_rts(ref[0], file_bindings=ref[1], engine_options=dict(PYTHON_LOOP)),
              run_rts(hand[0], file_bindings=hand[1], engine_options=dict(PYTHON_LOOP)))


def test_nested_refs_case_insensitive_and_deduplicated(tmp_path):
    groups = ("StatsGroup: Top\n    Using: @mid, DipA, Trend\n\n"
              "StatsGroup: Mid\n    Using: @DIPS, DipB\n\n" + DIPS)
    script, bindings = _script(tmp_path, groups)
    assert _members(script) == {"Top": ["DipA", "DipB", "Trend"], "Mid": ["DipA", "DipB"], "Dips": ["DipA", "DipB"]}
    assert not _errors(_imported(script, bindings)[1])


ERRORS = {
    "unknown": ("StatsGroup: Book\n    Using: @Nope, Trend\n", "Nope"),
    "combined": ("Combined:\n    MaxPositions: 5\n\nStatsGroup: Book\n    Using: @Combined, Trend\n", "Combined"),
    "self": ("StatsGroup: Book\n    Using: @Book, Trend\n", "cycle"),
    "cycle": ("StatsGroup: G1\n    Using: @G2, DipA\n\nStatsGroup: G2\n    Using: @G1, DipB\n", "cycle"),
    "empty_group": ("StatsGroup: Empty\n    MaxPositions: 2\n\nStatsGroup: Book\n    Using: @Empty, Trend\n", "Empty"),
}


@pytest.mark.parametrize("case", sorted(ERRORS))
def test_ref_errors(tmp_path, case):
    groups, word = ERRORS[case]
    script, bindings = _script(tmp_path, groups)
    _config, notes = _imported(script, bindings)
    errors = [n for n in _errors(notes) if n.path.endswith(".Using") and " Using @" in n.message]
    assert errors and word.casefold() in errors[0].message.casefold(), [(n.path, n.message) for n in notes]
    assert any(d.severity == "error" and " Using @" in d.message for d in check_rts(script, file_bindings=bindings))


def test_caps_not_inherited(tmp_path):
    script, bindings = _script(tmp_path, "StatsGroup: Dips\n    Using: DipA, DipB\n    MaxPositions: 1\n    "
                                         "MaxExposure: 20\n\nStatsGroup: Book\n    Using: @Dips, Trend\n")
    groups = {g["id"]: g for g in _imported(script, bindings)[0]["groups"]}
    assert groups["Dips"]["max_positions"] == 1 and groups["Dips"]["max_gross_exposure"] == 0.2
    assert groups["Book"]["strategies"] == ["DipA", "DipB", "Trend"]
    assert groups["Book"].get("max_positions") is None and groups["Book"].get("max_gross_exposure") is None


def test_budget_not_inherited(tmp_path):
    """Budget stays with the group that declares it; a group reaching its members by @ adds none."""
    script, bindings = _script(tmp_path, "StatsGroup: Dips\n    Using: DipA, DipB\n    Budget: 50\n\n"
                                         "StatsGroup: Book\n    Using: @Dips, Trend\n")
    config, notes = _imported(script, bindings)
    assert not _errors(notes), notes
    assert {s["name"]: s["quantity"] for s in config["strategies"]} == {"DipA": 0.05, "DipB": 0.05, "Trend": 0.1}


def test_budget_on_ref_group_overlapping_budget_refused(tmp_path):
    script, bindings = _script(tmp_path, "StatsGroup: Dips\n    Using: DipA, DipB\n    Budget: 50\n\n"
                                         "StatsGroup: Book\n    Using: @Dips, Trend\n    Budget: 40\n")
    _config, notes = _imported(script, bindings)
    budget = [n for n in _errors(notes) if n.path.endswith(".Budget") and "already in budgeted" in n.message]
    assert budget, [(n.path, n.message) for n in notes]


def test_budget_on_ref_group_scales_members(tmp_path):
    script, bindings = _script(tmp_path, DIPS + "\nStatsGroup: Book\n    Using: @Dips, Trend\n    Budget: 40\n")
    config, notes = _imported(script, bindings)
    assert not _errors(notes), notes
    assert {s["name"]: s["quantity"] for s in config["strategies"]} == {"DipA": 0.04, "DipB": 0.04, "Trend": 0.04}


def test_alone_units(tmp_path):
    script, _bindings = _script(tmp_path, DIPS + "\nStatsGroup: Book\n    Using: @Dips, Trend\n")
    result = alone(script)
    assert all(r["status"] == "completed" for r in result["units"]), result
    assert {r["unit"]["name"] for r in result["units"]} == {"Portfolio", "DipA", "DipB", "Trend", "Dips", "Book"}


def test_variant_source_drop_empties_referenced_group(tmp_path):
    script, bindings = _script(tmp_path, DIPS + "\nStatsGroup: Book\n    Using: @Dips, Trend\n")
    text = variant_source(script, drop=["DipA", "DipB"])
    assert "@" not in text and "StatsGroup: Dips" not in text
    assert "Using: Trend" in text
    kept = variant_source(script, drop=["DipA"])
    assert "Using: DipB, Trend" in kept and "@" not in kept
    edited = tmp_path / "edited.rts"
    edited.write_text(text)
    assert not _errors(_imported(edited, bindings)[1])


def test_no_ref_identical(tmp_path, monkeypatch):
    """Without @ references the expansion is the identity: configs equal an import that skips the step."""
    from pathlib import Path
    fixtures = sorted(Path(__file__).parent.joinpath("fixtures").rglob("*.rts"))
    sample = [p for p in fixtures if "statsgroup" in p.read_text(errors="ignore").casefold()][:15]
    sample += [_script(tmp_path, DIPS + "\nStatsGroup: Book\n    Using: DipA, DipB, Trend\n")[0]]
    assert len(sample) >= 5

    def imported(path):
        try:
            config, notes = import_rts(path, read_bars=False)
        except Exception as exc:  # the fixture's own refusal, the same on both sides
            return type(exc).__name__, str(exc)
        return config, [(n.level, n.path, n.message) for n in notes]

    with_step = [imported(p) for p in sample]
    calls = []
    monkeypatch.setattr(rts_import, "_expand_group_refs", lambda groups, notes: calls.append(1) or groups)
    without_step = [imported(p) for p in sample]
    assert calls
    assert with_step == without_step
