"""Behaviour tests for practical reference-pack comparisons."""

from __future__ import annotations

import datetime
import importlib.util
import json
import shutil

import pytest

from photontest import doctor, reference
from photontest.cli import main
from tools.select_test_gates import select_test_gates


def _trade(index, *, strategy="Trend", symbol=None, qty=100, entry=100, exit=101, pnl=100):
    return [strategy, symbol or f"SYM{index}", "long", "2023-01-02", "2023-01-05", qty, entry, exit, pnl]


def _result(trades, *, metrics=None):
    if metrics is None:
        metrics = {"PORTFOLIO": {"Sharpe": 1.0, "ROR": 0.1, "MaxDD": 10.0}}
    return {"trades": trades, "metrics": metrics}


def _compare(old, new):
    from photontest.reference_compare import compare_results

    return compare_results(old, new)


def _failed(report):
    return {check["name"] for check in report["checks"] if check["failed"]}


@pytest.mark.parametrize(("metric", "boundary", "moved"), [
    ("Sharpe", 1.09, 1.091),
    ("ROR", 0.109, 0.1091),
    ("MaxDD", 9.1, 9.09),
])
def test_book_metric_limits_are_strict(metric, boundary, moved):
    old = _result([])
    new = _result([])
    new["metrics"]["PORTFOLIO"][metric] = boundary
    assert not _failed(_compare(old, new))
    new["metrics"]["PORTFOLIO"][metric] = moved
    assert _failed(_compare(old, new)) == {f"Book {metric}"}


def test_book_match_uses_larger_trade_count_and_counts_duplicates():
    old = [_trade(0, pnl=0)] * 100
    assert not _failed(_compare(_result(old), _result(old[:-1])))
    assert _failed(_compare(_result(old), _result(old[:-2]))) == {"Book trade match"}


def test_unmatched_money_includes_both_sides_and_losses():
    common = [_trade(i, pnl=1) for i in range(99)]
    old = _result([*common, _trade(100, pnl=-2)])
    new = _result([*common, _trade(101, pnl=2)])
    assert _failed(_compare(old, new)) == {"Money in unmatched trades"}


def test_price_check_counts_each_matched_trade_once_and_uses_entry_and_exit():
    old = [_trade(i) for i in range(100)]
    new = [_trade(0, entry=100.02, exit=101.03), _trade(1, entry=100.01), *old[2:]]
    assert not _failed(_compare(_result(old), _result(new)))
    new[1] = _trade(1, exit=100.98)
    assert _failed(_compare(_result(old), _result(new))) == {"Prices"}


def test_matched_money_uses_absolute_changes_and_absolute_old_pnl():
    old = _result([_trade(0, pnl=-100), _trade(1, pnl=100)])
    at_limit = _result([_trade(0, pnl=-99), _trade(1, pnl=99)])
    moved = _result([_trade(0, pnl=-98), _trade(1, pnl=98)])
    assert not _failed(_compare(old, at_limit))
    assert _failed(_compare(old, moved)) == {"Matched-trade money"}


def test_duplicate_keys_pair_by_quantity_then_entry_and_exit():
    old = [_trade(0, qty=qty, entry=entry, exit=exit, pnl=pnl) for qty, entry, exit, pnl in [
        (9.999, 100, 103, 100), (100, 100, 102, 200), (100, 101, 102, 300), (100, 101, 103, 400),
    ]]
    new = [trade.copy() for trade in reversed(old)]
    new[3][5] = 10.001
    assert not _failed(_compare(_result(old), _result(new)))


def test_small_changes_and_compounding_quantity_are_informational():
    old = _result([_trade(i) for i in range(5)])
    new = _result([_trade(i, qty=100.02, entry=100.005, pnl=100.2) for i in range(5)])
    new["metrics"]["PORTFOLIO"]["Sharpe"] += 0.02
    report = _compare(old, new)
    assert not _failed(report)
    assert report["quantity_moves"] == 5


def _sleeves(small_count, matched, sharpe):
    return _result(
        [_trade(i, strategy="Small", pnl=0) for i in range(matched)]
        + [_trade(i, strategy="Small", symbol=f"unmatched{i}", pnl=0) for i in range(small_count - matched)]
        + [_trade(i, strategy="Large") for i in range(1000)],
        metrics={"PORTFOLIO": {"Sharpe": 1.0}, "Small": {"Sharpe": sharpe}, "Large": {"Sharpe": 1.0}},
    )


def test_strategy_match_gate_includes_strategies_with_100_trades():
    old = _sleeves(100, 100, 1.0)
    assert not _failed(_compare(old, _sleeves(100, 95, 1.0)))
    assert _failed(_compare(old, _sleeves(100, 94, 1.0))) == {"Small trade match"}


def test_strategy_sharpe_gate_includes_strategies_with_100_trades():
    old = _sleeves(100, 100, 1.0)
    assert not _failed(_compare(old, _sleeves(100, 100, 1.1)))
    assert _failed(_compare(old, _sleeves(100, 100, 1.11))) == {"Small Sharpe"}


def test_strategy_under_100_trades_does_not_gate():
    assert not _failed(_compare(_sleeves(99, 99, 1.0), _sleeves(99, 94, 2.0)))


def test_none_metrics_and_single_metric_row():
    old = _result([], metrics={"Trend": {"Sharpe": None, "ROR": 0.2}})
    new = _result([], metrics={"Trend": {"Sharpe": None, "ROR": 0.2}})
    assert not _failed(_compare(old, new))
    new["metrics"]["Trend"]["Sharpe"] = 0.0
    assert _failed(_compare(old, new)) == {"Book Sharpe"}
    assert _failed(_compare(new, old)) == {"Book Sharpe"}


def test_no_book_metric_checks_with_several_rows_and_no_portfolio():
    old = _result([], metrics={"Trend": {"Sharpe": 1}, "Other": {"Sharpe": 2}})
    new = _result([], metrics={"Trend": {"Sharpe": 3}, "Other": {"Sharpe": 4}})
    assert not any(check["name"].startswith("Book Sharpe") for check in _compare(old, new)["checks"])


needs_rust = pytest.mark.skipif(importlib.util.find_spec("photon_rust_core") is None, reason="needs the Rust core")


@pytest.fixture
def pack_path(tmp_path):
    folder = tmp_path / "pack"
    shutil.copytree(reference.SHIPPED_PACK.parent, folder)
    return folder / reference.SHIPPED_PACK.name


def _change_sharpe(pack_path):
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    metrics = pack["cases"][0]["expected"]["metrics"]
    next(iter(metrics.values()))["Sharpe"] += 5
    pack_path.write_text(json.dumps(pack), encoding="utf-8")


def _compare_cli(pack_path, *args):
    return main(["reference", "compare", str(pack_path), *args])


@needs_rust
def test_demo_pack_passes_and_json_includes_every_book_check(pack_path, capsys):
    assert _compare_cli(pack_path) == 0
    assert capsys.readouterr().out.count("no material change") == 2
    assert _compare_cli(pack_path, "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["exit_code"] == 0
    for case in report["cases"]:
        assert case["core_path"] == ["rust"]
        assert {check["name"] for check in case["checks"]} == {
            "Book Sharpe", "Book ROR", "Book MaxDD", "Book trade match", "Money in unmatched trades",
            "Prices", "Matched-trade money",
        }
        assert all(not check["failed"] for check in case["checks"])


@needs_rust
def test_moved_demo_pack_names_the_check(pack_path, capsys):
    _change_sharpe(pack_path)
    assert _compare_cli(pack_path) == 1
    out = capsys.readouterr().out
    assert "MOVED python_api_daily" in out
    assert "Book Sharpe" in out and "limit" in out
    assert "Most changed strategies:" in out


@needs_rust
def test_changed_data_prevents_acceptance(pack_path, capsys):
    old = pack_path.read_bytes()
    bars = pack_path.with_name("demo_trend_bars.csv")
    with bars.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    assert _compare_cli(pack_path, "--accept", "new bars") == 3
    assert reference.NOT_COMPARABLE in capsys.readouterr().out
    assert pack_path.read_bytes() == old
    assert not pack_path.with_suffix(".previous.json").exists()
    assert not pack_path.with_suffix(".accepted.log").exists()


@pytest.mark.parametrize("reason", ["", "   ", "one\ntwo", "one\r", "one\u2028two"])
def test_accept_requires_a_nonblank_single_line_before_reading_pack(pack_path, capsys, reason):
    old = pack_path.read_bytes()
    assert _compare_cli(pack_path, "--accept", reason, "--json") == 2
    assert "one line" in json.loads(capsys.readouterr().out)["message"]
    assert pack_path.read_bytes() == old
    assert not pack_path.with_suffix(".previous.json").exists()
    assert not pack_path.with_suffix(".accepted.log").exists()
    assert _compare_cli(pack_path.with_name("missing.json"), "--accept", reason, "--json") == 2
    assert "one line" in json.loads(capsys.readouterr().out)["message"]


@needs_rust
def test_accept_replaces_expected_and_keeps_previous_and_log(pack_path, capsys):
    original = json.loads(pack_path.read_text(encoding="utf-8"))
    _change_sharpe(pack_path)
    modified = pack_path.read_bytes()
    log = pack_path.with_suffix(".accepted.log")
    log.write_text("earlier acceptance\n", encoding="utf-8")
    assert _compare_cli(pack_path, "--accept", "verify accepted result", "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["exit_code"] == 0 and report["accepted"]
    assert report["cases"][0]["status"] == "fail"
    assert pack_path.with_suffix(".previous.json").read_bytes() == modified
    updated = json.loads(pack_path.read_text(encoding="utf-8"))
    assert [case["expected"] for case in updated["cases"]] == [case["expected"] for case in original["cases"]]
    assert updated["created"] == {**reference._environment(), "date": datetime.date.today().isoformat()}
    earlier, accepted = log.read_text(encoding="utf-8").splitlines()
    assert earlier == "earlier acceptance"
    assert all(str(value) in accepted for value in (
        updated["created"]["date"], updated["created"]["git_commit"], "verify accepted result", "trades", "Sharpe",
    ))
    assert _compare_cli(pack_path) == 0


@needs_rust
def test_stale_source_digest_blocks_the_run(pack_path, capsys, monkeypatch):
    import photon_rust_core

    def unexpected_run(*args, **kwargs):
        pytest.fail("a stale core must not run")

    monkeypatch.setattr(photon_rust_core, "SOURCE_DIGEST", "stale")
    monkeypatch.setattr(doctor, "source_root", lambda: pack_path.parent)
    monkeypatch.setattr(doctor, "rust_source_digest", lambda path: "current")
    monkeypatch.setattr(reference, "builtin_run", unexpected_run)
    monkeypatch.setattr(reference, "_run_rts", unexpected_run)
    assert _compare_cli(pack_path) == 2
    assert "pip install ./rust_core" in capsys.readouterr().out


@needs_rust
def test_python_fallback_cannot_be_accepted(pack_path, capsys, monkeypatch):
    monkeypatch.setattr(reference, "builtin_run", lambda name: [{"core_path": "python"}])
    old = pack_path.read_bytes()
    assert _compare_cli(pack_path, "--accept", "fallback result") == 2
    assert "not rust" in capsys.readouterr().out
    assert pack_path.read_bytes() == old
    assert not pack_path.with_suffix(".previous.json").exists()



@pytest.mark.parametrize("path", ["photontest/reference.py", "photontest/reference_compare.py"])
def test_reference_changes_select_compare_tests(path):
    selection = select_test_gates([path], quick=True)
    assert "tests/test_reference_compare.py" in selection["pytest_by_shard"].get("dependents", [])
