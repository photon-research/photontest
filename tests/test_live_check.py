"""``photontest -check SCRIPT --live``: what keeps a script from trading live, from PhotonTest alone."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

import photontest.data
from photontest import live_check, quickstart
from photontest.cli import main

SCRIPT = """Import:
  DataSource: Yahoo
  IncludeList: SPY, QQQ
Settings:
  AccountSize: 50000
  AccountType: Cash
Strategy: Dip
  Side: Long
  EntrySetup: C < C[1]
  ExitRule: C > C[1]
  QtyType: Shares
  Quantity: 10
"""
UNSAID = SCRIPT.replace("  AccountType: Cash\n", "")


def _ask(tmp_path, capsys, text, *more):
    path = tmp_path / "book.rts"
    path.write_text(text)
    return main(["-check", str(path), "--live", *more]), capsys.readouterr().out


def test_a_script_that_can_trade_says_what_it_buys_and_what_live_needs(tmp_path, capsys):
    code, out = _ask(tmp_path, capsys, SCRIPT)
    assert code == 0 and out.splitlines() == [
        "Dip may buy: SPY, QQQ", "Live can read this script. The start still tests it on today's prices and looks at the account.",
        "To trade it you need PhotonLive Pro, sold separately, and an Alpaca paper account: https://github.com/photon-research/photontest#free-and-paid"]


def test_every_reason_has_its_file_its_line_and_what_to_write_instead(tmp_path, capsys):
    (tmp_path / "rules.rts").write_text("Data:\n  Own: Column(\"a:b\")\n")
    bad = SCRIPT.replace("Strategy: Dip", "Include: rules.rts\nStrategy: Dip").replace("Side: Long", "Side: Short") + "  ExitStop: FillPrice * 0.95\n"
    code, out = _ask(tmp_path, capsys, bad)
    assert code == 2 and out.startswith("Fix these before it can start:\n1. ")
    assert {"rules.rts:2", "book.rts:9", "book.rts:14"} <= set(re.findall(r"Where: (.*)", out))
    assert "Live scripts can only buy (Side: Long)." in out and "ExitRule" not in out
    code, out = _ask(tmp_path, capsys, bad, "--json")
    answer = json.loads(out)
    assert code == 2 and answer["status"] == "refused" and answer["script"] is None and len(answer["problems"]) == 3
    assert set(answer["problems"][0]) == {"where", "problem", "fix"}


def test_what_a_test_refuses_live_names_at_the_same_line(tmp_path, capsys):
    for rule, said in (("Extern($^VIX, C) > 20", "Unexpected character '$'"), ("C > C[-1]", "reads a bar that has not come yet"),
                       ("Closs > 5", "Unknown variable 'closs'")):
        code, out = _ask(tmp_path, capsys, SCRIPT.replace("C < C[1]", rule))
        assert code == 2 and said in out and "Where: book.rts:9\n" in out, out
        main(["-check", str(tmp_path / "book.rts")])
        assert said in capsys.readouterr().out


def test_a_note_that_live_leaves_out_and_a_parameter_named_like_a_section_refuse_nothing(tmp_path, capsys):
    assert _ask(tmp_path, capsys, SCRIPT + "  EntryTradeValue: C[-1]\n")[0] == 0
    assert _ask(tmp_path, capsys, SCRIPT + "Scan:\n  WalkForward: C\n")[0] == 0
    code, out = _ask(tmp_path, capsys, SCRIPT + "  EntryTradeValue: Foo(C)\n")
    assert code == 2 and "Unknown function 'foo'" in out
    walk = SCRIPT.replace("Strategy: Dip", "Parameters:\n  WalkForward: 1\nStrategy: Dip").replace("C < C[1]", "C < C[WalkForward]")
    assert _ask(tmp_path, capsys, walk)[0] == 0


def test_a_script_without_an_account_type_is_tested_for_borrowing(tmp_path, capsys, monkeypatch):
    days = pd.bdate_range("2024-01-02", periods=60)
    close = 100 + 5 * np.sin(np.arange(60) / 3)
    frame = pd.concat({symbol: pd.DataFrame({"O": close, "H": close + 1, "L": close - 1, "C": close, "V": 1e6}, index=days)
                       for symbol in ("SPY", "QQQ")}, names=["symbol", "date"]).swaplevel().sort_index()
    monkeypatch.setattr(photontest.data, "load_saved_yahoo", lambda symbols: frame)
    assert "never borrowed in its test" in _ask(tmp_path, capsys, UNSAID)[1]
    code, out = _ask(tmp_path, capsys, UNSAID.replace("QtyType: Shares\n  Quantity: 10", "QtyType: Percent\n  Quantity: 90"))
    assert code == 2 and "This script borrows: on 2024-" in out and "AccountType: Cash" in out


def test_a_period_end_without_a_calendar_is_named_as_the_start_would(tmp_path, capsys):
    text = SCRIPT.replace("Strategy: Dip", "Library:\n  Last: EndOfMonth\nStrategy: Dip").replace("ExitRule: C > C[1]", "ExitRule: Last")
    code, out = _ask(tmp_path, capsys, text)
    assert code == 2 and "Dip: uses EndOfMonth" in out and "Add Calendar: NYSE to Settings" in out and "Where: book.rts:9" in out
    assert _ask(tmp_path, capsys, text.replace("  AccountType: Cash\n", "  AccountType: Cash\n  Calendar: NYSE\n"))[0] == 0


def test_a_file_that_is_missing_or_no_script_and_an_option_that_does_not_fit(tmp_path, capsys):
    assert main(["-check", str(tmp_path / "none.rts"), "--live"]) == 2
    assert _ask(tmp_path, capsys, SCRIPT + "Strategy: Dip\n")[0] == 2
    with pytest.raises(SystemExit):
        _ask(tmp_path, capsys, SCRIPT, "--data", "yahoo:SPY")
    assert "--live reads the script as it is" in capsys.readouterr().err


@pytest.mark.parametrize("name", quickstart.READY)
def test_the_ready_scripts_can_trade(name, capsys):
    assert main(["-check", str(quickstart.SCRIPT.with_name(name)), "--live"]) == 0
    assert live_check.CAN_READ in capsys.readouterr().out
