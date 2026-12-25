"""B27 field shorthand (SHORTHAND_IMPL_PLAN task S2): ``Default:``, ``Hold:``, ``Symbols:`` weights and ``Filter:``.

Each shorthand is lowered to plain RealTest text when the script is imported, so a short script must import to
the same strategies and trade exactly like its hand-written lowered form. Order of lowering: ``Hold`` (on each
block's own fields), the template overlay, ``Symbols``, ``Filter``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts
from photontest.rts_import import _resolve_effective_strategies, import_rts, parse_rts_file

PYTHON_LOOP = {"core": "python", "bar_core": "off"}
RUST = {"core": "rust"}
CORES = pytest.mark.parametrize("options", [PYTHON_LOOP, RUST], ids=["python", "rust"])


def _bars(folder):
    folder.mkdir(parents=True, exist_ok=True)
    csv = folder / "bars.csv"
    if not csv.exists():
        dates = pd.bdate_range("2023-01-02", "2024-06-28")
        rng = np.random.default_rng(5)
        rows = []
        for k in range(4):
            close = 50 * (k + 1) * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(dates))))
            opens = close * (1 + rng.normal(0, 0.004, len(dates)))
            rows += [(d.strftime("%m/%d/%Y"), f"S{k}", o, max(o, c) * 1.01, min(o, c) * 0.99, c, 1e6)
                     for d, o, c in zip(dates, opens, close)]
        pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(csv, index=False)
    return csv


HEAD = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    ImportMode: Full

Settings:
    AccountSize: 100000
    StartDate: Earliest
    EndDate: Latest

Data:
    Up: C > MA(C, 10)
"""


def _write(folder, body, name="case.rts"):
    _bars(folder)
    path = folder / name
    path.write_text(HEAD + body)
    return path


def _imported(path):
    config, notes = import_rts(path, read_bars=False)
    errors = [note for note in notes if note.level == "error"]
    assert not errors, errors
    return config


def _effective(path):
    notes = []
    strategies = _resolve_effective_strategies(parse_rts_file(path), notes)
    assert not [note for note in notes if note.level == "error"], notes
    return {strategy.name: strategy.fields for strategy in strategies}


def _run(path, options):
    result = run_rts(path, engine_options=dict(options))
    if options.get("core") == "rust":
        assert result.core_path == "rust"
    return result


def _assert_same(short, hand, options=PYTHON_LOOP, *, min_trades=10):
    assert _imported(short)["strategies"] == _imported(hand)["strategies"]
    a, b = _run(short, options), _run(hand, options)
    rows_a = {row["strategy_name"]: row for row in a.results}
    rows_b = {row["strategy_name"]: row for row in b.results}
    assert rows_a.keys() == rows_b.keys()
    assert sum(len(row.get("trades") or []) for row in a.results) >= min_trades
    for name in rows_a:
        for key in ("trades", "equity_curve", "portfolio_equity_curve", "final_equity", "position_history"):
            np.testing.assert_equal(rows_a[name].get(key), rows_b[name].get(key), err_msg=f"{name}.{key}")
    return a


def _errors(path):
    return [(item.line, item.message) for item in check_rts(path) if item.severity == "error"]


# -- Default: -------------------------------------------------------------------------------------------------

BASE = """
Template: Base
    Side: Long
    Quantity: 10
    ExitRule: BarsHeld >= 3

Template: Other
    Side: Long
    Quantity: 20
    ExitRule: BarsHeld >= 5
"""


def test_default_template(tmp_path):
    short = _write(tmp_path / "a", "\nDefault: Base\n" + BASE + """
Strategy: A
    EntrySetup: Up

Strategy: B
    Using: Other
    EntrySetup: not Up

Benchmark: Bench
    EntrySetup: Symbol = $S0
""")
    hand = _write(tmp_path / "b", BASE + """
Strategy: A
    Using: Base
    EntrySetup: Up

Strategy: B
    Using: Other
    EntrySetup: not Up

Benchmark: Bench
    Using: Base
    EntrySetup: Symbol = $S0
""")
    _assert_same(short, hand)
    assert _effective(short) == _effective(hand)


# -- Hold: ----------------------------------------------------------------------------------------------------


@CORES
def test_hold_while(tmp_path, options):
    if options is RUST:
        pytest.importorskip("photon_rust_core")
    short = _write(tmp_path / "a", """
Strategy: A
    Side: Long
    Quantity: 10
    Hold: While Up and C > C[1]
""")
    hand = _write(tmp_path / "b", """
Strategy: A
    Side: Long
    Quantity: 10
    EntrySetup: Up and C > C[1]
    ExitRule: not (Up and C > C[1])
""")
    _assert_same(short, hand, options)
    assert _effective(short)["A"] == _effective(hand)["A"]


@CORES
def test_hold_overnight(tmp_path, options):
    if options is RUST:
        pytest.importorskip("photon_rust_core")
    short = _write(tmp_path / "a", """
Strategy: A
    Side: Long
    Quantity: 10
    EntrySetup: not Up
    Hold: Overnight
""")
    hand = _write(tmp_path / "b", """
Strategy: A
    Side: Long
    Quantity: 10
    EntrySetup: not Up
    ExitRule: 1
    ExitTime: NextOpen
""")
    _assert_same(short, hand, options)
    assert _effective(short)["A"] == _effective(hand)["A"]


def test_hold_overrides_template_exit(tmp_path):
    short = _write(tmp_path / "a", BASE + """
Strategy: A
    Using: Base
    Hold: While Up
""")
    hand = _write(tmp_path / "b", BASE + """
Strategy: A
    Using: Base
    EntrySetup: Up
    ExitRule: not (Up)
""")
    _assert_same(short, hand)
    assert _effective(short)["A"]["ExitRule"] == "not (Up)"


def test_hold_in_template(tmp_path):
    short = _write(tmp_path / "a", """
Template: T
    Side: Long
    Quantity: 10
    Hold: Overnight

Strategy: A
    Using: T
    EntrySetup: not Up
""")
    assert _effective(short)["A"] == {"Side": "Long", "Quantity": "10", "ExitRule": "1", "ExitTime": "NextOpen",
                                      "EntrySetup": "not Up"}


# -- Symbols: and Filter: -------------------------------------------------------------------------------------


def test_symbols_filter_only(tmp_path):
    short = _write(tmp_path / "a", """
Strategy: A
    Side: Long
    Quantity: 10
    EntrySetup: Up
    ExitRule: BarsHeld >= 3
    Symbols: S0, S2
""")
    hand = _write(tmp_path / "b", """
Strategy: A
    Side: Long
    Quantity: 10
    EntrySetup: InSet(Symbol, $S0, $S2) and (Up)
    ExitRule: BarsHeld >= 3
""")
    result = _assert_same(short, hand)
    assert {trade["symbol"] for trade in result.results[0]["trades"]} == {"S0", "S2"}
    one = _write(tmp_path / "c", """
Strategy: A
    Side: Long
    Quantity: 10
    EntrySetup: Up
    ExitRule: BarsHeld >= 3
    Symbols: S1
""")
    assert _effective(one)["A"]["EntrySetup"] == "Symbol = $S1 and (Up)"


@CORES
def test_symbols_weights_two(tmp_path, options):
    if options is RUST:
        pytest.importorskip("photon_rust_core")
    short = _write(tmp_path / "a", """
Strategy: A
    Side: Long
    QtyType: Percent
    Quantity: 30
    EntrySetup: Up
    ExitRule: BarsHeld >= 3
    Symbols: S0 2, S1 1
""")
    hand = _write(tmp_path / "b", """
Strategy: A
    Side: Long
    QtyType: Percent
    Quantity: (30) * IF(Symbol = $S0, 2 / 3, 1 / 3)
    EntrySetup: InSet(Symbol, $S0, $S1) and (Up)
    ExitRule: BarsHeld >= 3
""")
    _assert_same(short, hand, options)


def test_symbols_weights_three(tmp_path):
    short = _write(tmp_path / "a", """
Strategy: A
    Side: Long
    QtyType: Percent
    Quantity: 30
    EntrySetup: Up
    ExitRule: BarsHeld >= 3
    Symbols: S0 3, S1 2.5, S3 0.5
""")
    hand = _write(tmp_path / "b", """
Strategy: A
    Side: Long
    QtyType: Percent
    Quantity: (30) * IF(Symbol = $S0, 3 / 6, IF(Symbol = $S1, 2.5 / 6, 0.5 / 6))
    EntrySetup: InSet(Symbol, $S0, $S1, $S3) and (Up)
    ExitRule: BarsHeld >= 3
""")
    _assert_same(short, hand)


def test_symbols_weights_sum_one(tmp_path):
    short = _write(tmp_path / "a", """
Strategy: A
    Side: Long
    Quantity: 100
    EntrySetup: Up
    ExitRule: BarsHeld >= 3
    Symbols: S0 0.6, S1 0.4
""")
    assert _effective(short)["A"]["Quantity"] == "(100) * IF(Symbol = $S0, 0.6, 0.4)"


def test_filter_from_template(tmp_path):
    short = _write(tmp_path / "a", """
Template: T
    Side: Long
    Quantity: 10
    ExitRule: BarsHeld >= 3
    Filter: C > 60

Strategy: A
    Using: T
    EntrySetup: Up

Strategy: B
    Using: T
    EntrySetup: not Up
    Filter: C > 100
""")
    hand = _write(tmp_path / "b", """
Template: T
    Side: Long
    Quantity: 10
    ExitRule: BarsHeld >= 3

Strategy: A
    Using: T
    EntrySetup: (C > 60) and (Up)

Strategy: B
    Using: T
    EntrySetup: (C > 100) and (not Up)
""")
    _assert_same(short, hand)


def test_order_of_lowering(tmp_path):
    short = _write(tmp_path / "a", """
Template: T
    Side: Long
    Quantity: 30
    Filter: C > 60

Strategy: A
    Using: T
    Hold: While Up
    Symbols: S0 1, S1 1
""")
    assert _effective(short)["A"] == {
        "Side": "Long",
        "Quantity": "(30) * IF(Symbol = $S0, 1 / 2, 1 / 2)",
        "EntrySetup": "(C > 60) and (InSet(Symbol, $S0, $S1) and (Up))",
        "ExitRule": "not (Up)",
    }


def test_plain_script_untouched(tmp_path):
    """No shorthand key: the effective fields are exactly the template overlay, as before."""
    plain = _write(tmp_path / "a", BASE + "\nStrategy: A\n    Using: Base\n    EntrySetup: Up\n")
    script = parse_rts_file(plain)
    assert _effective(plain)["A"] == {"Side": "Long", "Quantity": "10", "ExitRule": "BarsHeld >= 3",
                                      "EntrySetup": "Up"}
    assert script.strategies[0].fields == {"Using": "Base", "EntrySetup": "Up"}


# -- refusals -------------------------------------------------------------------------------------------------

REFUSALS = {
    "default_unknown": ("\nDefault: Nope\n" + BASE + "\nStrategy: A\n    EntrySetup: Up\n", "Default: Nope",
                        "no Template named 'Nope'"),
    "default_twice": ("\nDefault: Base\nDefault: Other\n" + BASE + "\nStrategy: A\n    EntrySetup: Up\n",
                      "Default: Other", "only one Default"),
    "default_items": ("\nDefault: Base\n    Side: Long\n" + BASE + "\nStrategy: A\n    EntrySetup: Up\n",
                      "Default: Base", "takes no items"),
    "hold_with_entry": ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    EntrySetup: Up\n    Hold: While Up\n",
                        "    Hold: While Up", "Hold: While also writes EntrySetup"),
    "hold_overnight_with_exit": ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    EntrySetup: Up\n"
                                 "    ExitTime: ThisClose\n    Hold: Overnight\n",
                                 "    Hold: Overnight", "Hold: Overnight also writes ExitTime"),
    "hold_unknown": ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    EntrySetup: Up\n    Hold: Forever\n",
                     "    Hold: Forever", "Hold must be 'While <condition>' or 'Overnight'"),
    "hold_in_template": ("\nTemplate: T\n    Side: Long\n    ExitRule: 0\n    Hold: While Up\n"
                         "\nStrategy: A\n    Using: T\n    Quantity: 1\n",
                         "    Hold: While Up", "Hold: While also writes ExitRule"),
    # No EntrySetup at all: the importer's existing refusal (at the strategy) comes first.
    "symbols_no_entry": ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    ExitRule: 1\n    Symbols: S0, S1\n",
                         "Strategy: A", "has no EntrySetup after applying its template"),
    "symbols_weights_no_quantity": ("\nStrategy: A\n    Side: Long\n    EntrySetup: Up\n    ExitRule: 1\n"
                                    "    Symbols: S0 1, S1 2\n", "    Symbols: S0 1, S1 2",
                                    "has no explicit Quantity to scale"),
    "symbols_weights_qtyfinal": ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    QtyFinal: 5\n"
                                 "    EntrySetup: Up\n    ExitRule: 1\n    Symbols: S0 1, S1 2\n",
                                 "    Symbols: S0 1, S1 2", "sets QtyFinal, which Symbols weights would not scale"),
    "symbols_weights_exitqty": ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    ExitQty: 5\n"
                                "    EntrySetup: Up\n    ExitRule: 1\n    Symbols: S0 1, S1 2\n",
                                "    Symbols: S0 1, S1 2",
                                "sets ExitQty, an absolute share count that Symbols weights would not scale"),
    "symbols_weight_zero": ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    EntrySetup: Up\n    ExitRule: 1\n"
                            "    Symbols: S0 1, S1 0\n", "    Symbols: S0 1, S1 0", "weight for S1 must be a number above 0"),
    "symbols_some_weights": ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    EntrySetup: Up\n    ExitRule: 1\n"
                             "    Symbols: S0 1, S1\n", "    Symbols: S0 1, S1", "give every symbol a weight or none"),
    "symbols_duplicate": ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    EntrySetup: Up\n    ExitRule: 1\n"
                          "    Symbols: S0, s0\n", "    Symbols: S0, s0", "lists S0 twice"),
    "filter_no_entry": ("\nTemplate: T\n    Side: Long\n    Quantity: 1\n    ExitRule: 1\n    Filter: Up\n"
                        "\nStrategy: A\n    Using: T\n", "Strategy: A", "has no EntrySetup after applying its template"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_refusals(tmp_path, case):
    body, line_text, message = REFUSALS[case]
    path = _write(tmp_path, body)
    errors = _errors(path)
    line = (HEAD + body).splitlines().index(line_text) + 1
    assert any(found_line == line and message in found_message for found_line, found_message in errors), errors
    assert str(path)  # the diagnostics carry the authored file (check_rts locates by file:line)
    with pytest.raises(Exception):
        _run(path, PYTHON_LOOP)


@pytest.mark.parametrize("body, line_text", [
    ("\nStrategy: A\n    Side: Long\n    Quantity: 1\n    Hold: While NoSuchFunction(C, 3) > 1\n",
     "    Hold: While NoSuchFunction(C, 3) > 1"),
    ("\nDefault: T\n\nTemplate: T\n    Side: Long\n    Quantity: 1\n    ExitRule: 1\n    Filter: NoSuchFunction(C, 3) > 1\n"
     "\nStrategy: A\n    EntrySetup: Up\n", "    Filter: NoSuchFunction(C, 3) > 1"),
])
def test_error_in_lowered_field_points_at_shorthand(tmp_path, body, line_text):
    path = _write(tmp_path, body)
    line = (HEAD + body).splitlines().index(line_text) + 1
    errors = _errors(path)
    assert errors and all(found == line for found, _ in errors), errors


def test_check_and_audit_name_the_short_forms(tmp_path):
    import contextlib
    import io

    from photontest.cli import _rts_check_main
    from photontest.rt_audit import audit_rts_file

    path = _write(tmp_path, "\nDefault: T\n\nTemplate: T\n    Side: Long\n    Quantity: 30\n    Filter: C > 60\n"
                            "\nStrategy: A\n    Hold: While Up\n    Symbols: S0 1, S1 1\n")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert _rts_check_main([str(path)]) == 0
    assert out.getvalue().splitlines()[-2:] == [
        "PhotonTest additions (not RealTest): Default template, Hold, Symbols, Filter", "check: ok. Prices and history are checked by the test."]
    report = audit_rts_file(path)
    assert not [finding for finding in report.findings if finding.compatibility_class in {"unknown", "unsupported"}]
    assert {finding.construct for finding in report.findings if finding.compatibility_class == "translated"
            and finding.message.startswith("PhotonTest addition")} == {"Default template", "Hold", "Symbols", "Filter"}


def test_error_in_an_included_template_filter(tmp_path):
    """Binding correction 7: the location of an error inside a lowered item from an Include file."""
    (tmp_path / "sleeves").mkdir(parents=True)
    included = tmp_path / "sleeves" / "base.rts"
    included.write_text("Template: T\n    Side: Long\n    Quantity: 1\n    ExitRule: 1\n"
                        "    Filter: NoSuchFunction(C, 3) > 1\n")
    path = _write(tmp_path, "\nInclude: sleeves/base.rts\n\nStrategy: A\n    Using: T\n    EntrySetup: Up\n")
    errors = [item for item in check_rts(path) if item.severity == "error"]
    assert errors and all((item.file, item.line) == (str(included), 5) for item in errors), errors


@CORES
def test_symbols_on_a_target_strategy_set_its_symbol_scope(tmp_path, options):
    # A DynamicSizing strategy has no EntrySetup: Symbols: becomes its symbol scope (the Python symbols= field), with
    # weights scaling its Quantity as on an ordinary strategy. It trades like the hand-written zero-outside form.
    if options is RUST:
        pytest.importorskip("photon_rust_core")
    short = _write(tmp_path / "a", """
Strategy: T
    DynamicSizing: True
    QtyType: Percent
    Quantity: IF(Up, 40, 10)
    Symbols: S0 3, S2 1
""")
    hand = _write(tmp_path / "b", """
Strategy: T
    DynamicSizing: True
    QtyType: Percent
    Quantity: IF(InSet(Symbol, $S0, $S2), (IF(Up, 40, 10)) * IF(Symbol = $S0, 3 / 4, 1 / 4), 0)
""")
    strategy = _imported(short)["strategies"][0]
    assert strategy["symbols"] == ["S0", "S2"] and strategy["position_mode"] == "target"
    a, b = _run(short, options), _run(hand, options)
    fills_a, fills_b = a.results[0]["target"], b.results[0]["target"]
    assert {fill["symbol"] for fill in fills_a["fills"]} == {"S0", "S2"}
    np.testing.assert_equal(a.results[0]["equity_curve"], b.results[0]["equity_curve"])
