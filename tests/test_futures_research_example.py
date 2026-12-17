from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]


def test_bounded_futures_example_runs_and_states_its_account_contract(capsys) -> None:
    namespace = runpy.run_path(str(ROOT / "examples" / "futures_research_example.py"))
    namespace["main"]()
    output = capsys.readouterr().out
    assert "trades=4" in output
    assert "account_model=usd_futures_margin" in output
