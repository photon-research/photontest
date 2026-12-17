"""StatsGroup caps as formulas (a PhotonTest extension, plan batch 5): MaxPositions, MaxExposure, MaxNetExp and
MinNetExp may follow a per-bar value such as market breadth or the account drawdown. Each is evaluated once per bar
on the book at the decision close, like MaxNewPos; both cores alike.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("photon_rust_core")


def _rts(tmp_path, body, core, edit=None):
    from photontest.realtest_execution import run_rts
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    dates = pd.date_range("2024-01-01", periods=140, freq="D")
    rows = []
    for k in range(8):
        close = 100 * np.exp(np.cumsum(rng.normal(0.001 * (k - 3), 0.02, len(dates))))
        for d, c in zip(dates, close):
            rows.append((d.strftime("%m/%d/%Y"), f"S{k}", c, c * 1.01, c * 0.99, c, 1e6))
    csv = tmp_path / "bars.csv"
    pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(csv, index=False)
    text = f"""Import:
    DataSource: CSV
    CSVFile: {csv}
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    ImportMode: Full
    SaveAs: caps.rtd

Settings:
    DataFile: caps.rtd
    AccountSize: 100000

Data:
    breadth: #avg(C > MA(C, 10))

Strategy: LongA
    Side: Long
    EntrySetup: BarNum > 12 and C > MA(C, 5)
    ExitRule: BarsHeld >= 6
    MaxPositions: 4
    QtyType: Percent
    Quantity: 10

Strategy: LongB
    Side: Long
    EntrySetup: BarNum > 12 and C > MA(C, 20)
    ExitRule: BarsHeld >= 9
    MaxPositions: 4
    QtyType: Percent
    Quantity: 10
{body}"""
    text = edit(text) if edit else text
    script = tmp_path / "caps.rts"
    script.write_text(text)
    return run_rts(script, source_text=text, file_bindings={str(csv): str(csv)}, engine_options={"core": core},
                   output_dir=str(tmp_path / f"out_{core}")).results


def _trades(result):
    return [t for r in result for t in r.get("trades") or [] if r.get("strategy_name") in {"LongA", "LongB"}]


def _equal_on_rust(tmp_path, body, edit=None):
    from photontest.engine.rust.compare import compare_results
    reference = _rts(tmp_path, body, "python", edit)
    result = _rts(tmp_path, body, "rust", edit)
    assert result[-1]["core_path"] == "rust" and not result[-1].get("core_fallback"), result[-1].get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    return reference


@pytest.mark.parametrize("cap", [
    "MaxPositions: IIF(breadth > 0.5, 6, 2)",
    "MaxExposure: IIF(breadth > 0.5, 60, 25)",
    "MaxNetExp: 20 + 40 * breadth",
    "MaxPositions: IIF(Combined(S.DDPct) > 0.02, 2, 8)",
])
def test_a_formula_group_cap_follows_its_value_on_both_cores(tmp_path, cap):
    body = f"\nStatsGroup: book\n    Using: LongA, LongB\n    {cap}\n"
    capped = _equal_on_rust(tmp_path, body)
    free = _rts(tmp_path / "free", "", "python")
    assert _trades(capped) and len(_trades(free)) > len(_trades(capped))  # the cap held some entries


def test_a_formula_group_cap_may_not_read_one_members_own_values():
    from photontest.engine.strategy_numbers import check_book_level_formula
    from photontest.expr_parser import parse_expression
    with pytest.raises(ValueError, match="Combined"):
        check_book_level_formula(parse_expression("IIF(RTDDPct > 0.05, 1, 4)"), "cap", {"rtddpct"})
    check_book_level_formula(parse_expression("IIF(Extern(@combined, RTDDPct) > 0.05, 1, 4)"), "cap", {"rtddpct"})


SHORTS = """
Strategy: ShortC
    Side: Short
    EntrySetup: BarNum > 12 and C < MA(C, 5)
    ExitRule: BarsHeld >= 5
    MaxPositions: 4
    QtyType: Percent
    Quantity: 10
"""


def test_a_formula_min_net_exp_holds_shorts_on_both_cores(tmp_path):
    body = SHORTS + "\nStatsGroup: book\n    Using: ShortC\n    MinNetExp: -12 - 12 * breadth\n"
    capped = _equal_on_rust(tmp_path, body)
    free = _rts(tmp_path / "free", SHORTS, "python")
    shorts = lambda result: [t for r in result for t in r.get("trades") or [] if r.get("strategy_name") == "ShortC"]
    assert shorts(capped) and len(shorts(free)) > len(shorts(capped))


def test_a_strategy_level_formula_cap_on_both_cores(tmp_path):
    capped = _equal_on_rust(tmp_path, SHORTS.replace("    MaxPositions: 4\n", "    MaxPositions: 4\n    MaxExposure: 10 + 20 * breadth\n"))
    assert [t for r in capped for t in r.get("trades") or [] if r.get("strategy_name") == "ShortC"]


@pytest.mark.parametrize("cap, message", [
    ("MaxPositions: 10 - S.Positions", "Combined"),
    ("MaxPositions: IIF(S.DDPct > 0.02, 2, 8)", "Combined"),
    ("MaxPositions: IIF(C > MA(C, 20), 8, 2)", "differs by symbol"),
])
@pytest.mark.parametrize("core", ["python", "rust"])
def test_a_formula_group_cap_reading_one_members_values_is_refused_on_both_cores(tmp_path, cap, message, core):
    with pytest.raises(Exception, match=message):
        _rts(tmp_path, f"\nStatsGroup: book\n    Using: LongA, LongB\n    {cap}\n", core)


def test_a_negative_static_exposure_stays_an_unsupported_key(tmp_path):
    with pytest.raises(Exception, match="NOT imported"):
        _rts(tmp_path, "\nStatsGroup: book\n    Using: LongA, LongB\n    MaxExposure: -10\n", "python")


def test_a_new_position_budget_shared_by_a_group_on_both_cores(tmp_path):
    """A MaxNewPos formula over several members: one budget of new positions per bar for the whole group."""
    body = "\nStatsGroup: book\n    Using: LongA, LongB\n    MaxNewPos: IIF(breadth > 0.5, 2, 0)\n"
    capped = _equal_on_rust(tmp_path, body)
    free = _rts(tmp_path / "free", "", "python")
    assert _trades(capped) and len(_trades(free)) > len(_trades(capped))


def test_a_shared_budget_holds_when_its_first_member_has_no_setup(tmp_path):
    """The budget is the group's every bar, whoever has setups: LongA (the first member) never sets up, LongB still
    trades up to the budget (a Rust core that needed the first member's setup would block LongB)."""
    body = ("\nStatsGroup: book\n    Using: LongA, LongB\n    MaxNewPos: IIF(breadth > 0.5, 1, 0)\n")
    def quiet(result):
        return [t for r in result for t in r.get("trades") or [] if r.get("strategy_name") == "LongB"]
    silent = lambda text: text.replace("    EntrySetup: BarNum > 12 and C > MA(C, 5)", "    EntrySetup: 0")
    capped = _equal_on_rust(tmp_path, body, silent)
    free = _rts(tmp_path / "free", "", "python", silent)
    assert quiet(capped) and len(quiet(free)) > len(quiet(capped))
