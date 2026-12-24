"""One identity for a try: its family (what a script is) and its setup (what somebody could pick)."""
import time

import pytest

from photontest.realtest_execution import _parse_rts_located
from photontest.rts_variants import list_numbers, make_variant, research_identity, setup_hash, variant_source

SCRIPT = """Settings:
    DataFile: data/bars.csv
    StartDate: 2020-01-01
    EndDate: Latest
    SaveTradesAs: trades.csv
Parameters:
    Len: 10, 20 def 10
Data:
    Slow: MA(C, 200) * -1.5
Strategy: Trend
    Side: Long
    Quantity: 10
    EntrySetup: C > MA(C, Len) and C > Slow
    ExitRule: C < MA(C, Len)
"""


def identity(tmp_path, text, name="a.rts", **kwargs):
    path = tmp_path / name
    path.write_text(text)
    authored, index = _parse_rts_located(path, mode="test", file_bindings=None, source_text=None)
    return research_identity(index, authored, **kwargs)


@pytest.mark.parametrize("change", [
    lambda s: "// a remark\n" + s, lambda s: s.replace("Quantity: 10", "Quantity: 10 // ten"),
    lambda s: s.replace("C > MA(C, Len)", "c>ma( C,Len )"), lambda s: s.replace("trades.csv", "other.csv"),
    lambda s: s.replace("MA(C, 200)", "MA(C, 200.0)"), lambda s: s + "Graphs:\n    Mine: S.Equity\n",
    lambda s: s.replace("Len: 10, 20 def 10", "Len: 10")])
def test_what_changes_no_trade_is_the_same_setup(tmp_path, change):
    first, second = identity(tmp_path, SCRIPT), identity(tmp_path, change(SCRIPT), name="renamed.rts")
    assert first["family"] == second["family"] and setup_hash(first) == setup_hash(second)


@pytest.mark.parametrize("change", [
    lambda s: s.replace("MA(C, 200)", "MA(C, 150)"), lambda s: s.replace("-1.5", "2"),
    lambda s: s.replace("def 10", "def 20"), lambda s: s.replace("10, 20 def 10", "5, 10, 15, 20 def 15"),
    lambda s: s.replace("2020-01-01", "2015-06-01"), lambda s: s.replace("EndDate: Latest", "EndDate: 2024-01-01")])
def test_another_number_or_window_is_another_setup_of_the_same_family(tmp_path, change):
    first, second = identity(tmp_path, SCRIPT), identity(tmp_path, change(SCRIPT))
    assert first["family"] == second["family"] and setup_hash(first) != setup_hash(second)


@pytest.mark.parametrize("change", [
    lambda s: s.replace("ExitRule: C < MA(C, Len)", "ExitRule: C < MA(C, Len) or BarsHeld > 5"),
    lambda s: s.replace("Side: Long", "Side: Short"), lambda s: s.replace("data/bars.csv", "data/other.csv")])
def test_a_changed_rule_or_other_data_starts_a_family(tmp_path, change):
    assert identity(tmp_path, SCRIPT)["family"] != identity(tmp_path, change(SCRIPT))["family"]


def test_bindings_and_options_that_change_a_result_are_another_setup(tmp_path):
    plain = identity(tmp_path, SCRIPT)
    for other in (dict(bindings={"data/bars.csv": "/x/new.csv"}), dict(engine_options={"capital_factor": 2.0})):
        changed = identity(tmp_path, SCRIPT, **other)
        assert changed["family"] == plain["family"] and setup_hash(changed) != setup_hash(plain)
    assert setup_hash(identity(tmp_path, SCRIPT, engine_options={"core": "rust_only"})) == setup_hash(plain)


def test_data_counts_by_name_not_by_folder_or_file_time(tmp_path):
    first = identity(tmp_path, SCRIPT, data=str(tmp_path / "one" / "prices.parquet"))
    assert first["family"] == identity(tmp_path, SCRIPT, data="/elsewhere/prices.parquet")["family"]
    assert first["family"] != identity(tmp_path, SCRIPT, data="/elsewhere/crypto.parquet")["family"]


def test_optimize_sweep_and_test_name_one_setup_alike(tmp_path):
    base = identity(tmp_path, SCRIPT)
    tested = setup_hash(identity(tmp_path, SCRIPT.replace("def 10", "def 20")))
    assert setup_hash(base, parameters={"Len": 20}) == tested
    assert setup_hash(identity(tmp_path, variant_source(tmp_path / "a.rts", params={"Len": 20}, source_text=SCRIPT))) == tested
    slow = next(row["name"] for row in list_numbers(tmp_path / "a.rts", source_text=SCRIPT) if row["value"] == 200)
    swept = make_variant(tmp_path / "a.rts", {slow: 150}, source_text=SCRIPT)["execution_text"]
    assert setup_hash(identity(tmp_path, swept)) == setup_hash(identity(tmp_path, SCRIPT.replace("200", "150")))


def test_it_costs_a_few_milliseconds(tmp_path):
    path = tmp_path / "a.rts"
    path.write_text(SCRIPT)
    authored, index = _parse_rts_located(path, mode="test", file_bindings=None, source_text=None)
    research_identity(index, authored)
    started = time.perf_counter()
    setup_hash(research_identity(index, authored))
    assert time.perf_counter() - started < 0.05
