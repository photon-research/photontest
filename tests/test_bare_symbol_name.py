"""A symbol's name without its dollar sign is an unknown name, never a number.

`Symbol = SPY` in a script ran in the Python engine with SPY's column number, counted from 0, against codes counted
from 1: it traded the symbol before SPY in the alphabet (find 21, 2026-12-24)."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy, run_backtest
from photontest.expr_ast import ast_to_string
from photontest.expr_parser import parse_expression
from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts

DAYS = pd.bdate_range("2023-01-02", periods=30)
SCRIPT = """Settings:
	StartDate: 2023-01-02
	EndDate: 2023-02-10
	BarSize: Daily
	AccountSize: 100000
Strategy: a
	Side: Long
	EntrySetup: {setup}
	ExitRule: BarsHeld >= 3
	Quantity: 10
"""


def _prices(**extra):
    rows = [(day, symbol, close, close + 1, close - 1, close, 1e6) for start, symbol in enumerate(("GLD", "SHY", "SPY"))
            for day, close in zip(DAYS, 50.0 * (start + 1) + np.arange(len(DAYS)))]
    return pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).assign(**extra)


def _script(tmp_path, setup, **extra):
    (tmp_path / "bare.rts").write_text(SCRIPT.format(setup=setup))
    _prices(**extra).to_csv(tmp_path / "prices.csv", index=False)
    return tmp_path / "bare.rts", str(tmp_path / "prices.csv")


@pytest.mark.parametrize("setup", ["Symbol = SPY", "Symbol <> SPY and C > 0", "SPY = Symbol", "InSet(Symbol, SPY)", "Symbol = GLD or Symbol = $SPY"])
def test_a_script_that_forgets_the_dollar_sign_stops_and_names_it(tmp_path, setup):
    path, data = _script(tmp_path, setup)
    ticker = "GLD" if "GLD" in setup else "SPY"
    errors = [row.message for row in check_rts(path, data=data) if row.severity == "error"]
    assert len(errors) == 1 and f"Unknown variable '{ticker.lower()}'. Did you mean ${ticker}?" in errors[0], errors
    for core in ("python", "rust"):
        with pytest.raises(Exception, match=rf"Did you mean \${ticker}\?"):
            run_rts(path, data=data, engine_options={"core": core}, trial_log=False)


@pytest.mark.parametrize("core", ["python", "rust"])
@pytest.mark.parametrize("setup", ["C > SPY", "Symbol = $SPY and C > SPY"])
def test_a_symbols_name_is_no_value_in_a_script(tmp_path, setup, core):
    path, data = _script(tmp_path, setup)
    with pytest.raises(Exception, match="Unknown variable 'spy'"):
        run_rts(path, data=data, engine_options={"core": core}, trial_log=False)


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_column_with_a_symbols_name_stays_a_column(tmp_path, core):
    path, data = _script(tmp_path, "C > SPY", SPY=120.0)
    assert not [row for row in check_rts(path, data=data) if row.severity == "error"]
    trades = run_rts(path, data=data, engine_options={"core": core}, trial_log=False).results[0]["trades"]
    assert {trade["symbol"] for trade in trades} == {"SHY", "SPY"}  # SHY rises from 100 to 129


@pytest.fixture(params=["python", "rust"])
def run(request):
    """The symbols that each strategy trades in a Python run, one strategy per setup."""
    prices = _prices().rename(columns={"Date": "date", "Symbol": "symbol", "Open": "O", "High": "H", "Low": "L",
                                       "Close": "C", "Volume": "V"}).set_index(["date", "symbol"]).sort_index()

    def run(*setups, fields={}, **library):
        rows = [AdvancedStrategy(name=f"S{n}", side="long", entry_setup=setup, exit_rule="bars_held >= 3",
                                 qty_type="shares", quantity=1, **fields) for n, setup in enumerate(setups)]
        result = run_backtest(rows if len(rows) > 1 else rows[0], prices, 1e5, {"core": request.param, "library": library})
        return [{trade["symbol"] for trade in row["trades"]} for row in (result[:len(rows)] if len(rows) > 1 else [result])]

    return run


def test_the_python_form_names_a_symbol_beside_symbol(run):
    # whatever else the formula or the other strategy reads
    assert run("Symbol == SPY") == run("SPY == Symbol") == run("Symbol - SPY == 0") == [{"SPY"}]
    assert run("InSet(Symbol, SPY, GLD)") == run("Symbol == If(C > 0, SPY, GLD) or Symbol == GLD") == [{"GLD", "SPY"}]
    assert run("Symbol == SPY and C >= Extern(SPY, C)") == run("Symbol == t", t="SPY") == [{"SPY"}]
    assert run("Symbol == SPY", "C < Extern(SPY, C)") == [{"SPY"}, {"GLD", "SHY"}]


@pytest.mark.parametrize("fields", [{"setup_skip": "", "quantity_expr": " "}, {"qty_round": "1."}, {"price_round": "0.01"},
                                    {"exit_time": "ThisClose"}])
def test_a_text_that_is_no_formula_changes_nothing(run, fields):
    """Every text of a strategy was read as a formula to find symbol names in it: `qty_round="1."` and an empty field stopped the run."""
    assert run("Symbol == SPY", fields=fields) == [{"SPY"}]


@pytest.mark.parametrize("name", ["$SPY", '"SPY"'])
def test_the_python_form_reads_the_dollar_sign_and_a_text_as_the_symbol(run, name):
    """`Symbol == $SPY` never traded, and `InSet(Symbol, $GLD)` bought SHY on the Rust core (find 23)."""
    assert run(f"Symbol == {name}") == run(f"{name} == Symbol") == run(f"InSet(Symbol, {name})") == [{"SPY"}]
    assert run(f"Symbol != {name}") == [{"GLD", "SHY"}]
    assert run(f"Symbol == {name} and C >= Extern({name}, C)") == run("k > 0", k=f"InSet(Symbol, {name})") == [{"SPY"}]
    with pytest.raises(Exception, match=r"Unknown variable '\$NOSUCH'"):
        run("Symbol == " + name.replace("SPY", "NOSUCH"))


@pytest.mark.parametrize("setups,library", [
    (["Symbol == SPY and C > SPY"], {}), (["Symbol == $SPY and C > $SPY"], {}), (["Symbol == SPY", "C > SPY"], {}),
    (["__rts_symbol == SPY"], {}), (["C > t"], {"t": "SPY"}), (["Symbol == t and C > t"], {"t": "SPY"}),
])
def test_the_python_form_knows_no_symbol_as_a_number(run, setups, library):
    with pytest.raises(Exception, match=r"(?i)Unknown variable '\$?spy'"):
        run(*setups, **library)


@pytest.mark.parametrize("text", ['Symbol == "BTC/USDT"', "InSet(Symbol, $SPY, \"1INCH\")", "Symbol == $BRK.B"])
def test_a_symbol_beside_symbol_survives_its_text_form(text):
    assert parse_expression(ast_to_string(parse_expression(text))) == parse_expression(text)
