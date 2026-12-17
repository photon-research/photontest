"""W5 #22b: every strategy field the RTS importer emits reaches the AdvancedStrategy the run builds.

``_strategy_from_dict`` kept a hand list of keys and silently dropped real strategy fields (``qty_final``,
``allow_pyramid``, ``max_pyramid``, ``symbols``). An RTS script with ``QtyFinal`` then ran with the plain
``Quantity`` and no warning.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from photontest.realtest_execution import _strategy_from_dict, run_rts


def _script(tmp_path: Path, extra: str) -> Path:
    days = pd.bdate_range("2025-03-03", periods=10)
    rows = [(d.strftime("%Y-%m-%d"), "AAA", 10.0, 10.0, 10.0, 10.0, 100_000) for d in days]
    pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(
        tmp_path / "daily.csv", index=False)
    path = tmp_path / "qty_final.rts"
    path.write_text(
        "Import:\n"
        "    DataSource: CSV\n"
        "    CSVFile: daily.csv\n"
        "    CSVFields: Date,Symbol,Open,High,Low,Close,Volume\n"
        "    BarSize: Daily\n"
        "\n"
        "Settings:\n"
        "    StartDate: 2025-03-03\n"
        "    EndDate: 2025-03-14\n"
        "    BarSize: Daily\n"
        "    AccountSize: 100000\n"
        "\n"
        "Strategy: QF\n"
        "    Side: Long\n"
        "    QtyType: Shares\n"
        "    Quantity: 100\n"
        f"{extra}"
        "    MaxPositions: 1\n"
        "    EntrySetup: Shares = 0\n"
        "    ExitRule: BarsHeld >= 2\n"
    )
    return path


def _quantities(path: Path) -> list[float]:
    result = run_rts(path, engine_options={"core": "rust_only"})
    raw = result.results[0] if isinstance(result.results, (list, tuple)) else result.results
    assert raw["core_path"] == "rust"
    trades = pd.DataFrame(raw["trades"])
    assert not trades.empty
    column = next(c for c in ("quantity", "shares", "qty") if c in trades.columns)
    return sorted(set(trades[column].abs().astype(float)))


def test_rts_qty_final_changes_the_order_quantity_on_rust(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    final = tmp_path / "final"
    final.mkdir()
    assert _quantities(_script(plain, "")) == [100.0]
    # QtyFinal is in QtyType units (shares here) and replaces the sized quantity after allocation
    assert _quantities(_script(final, "    QtyFinal: 7\n")) == [7.0]


def test_strategy_from_dict_keeps_every_strategy_init_field() -> None:
    payload = {"name": "s", "entry_setup": "C > 0", "exit_rule": "False", "qty_final": "7",
               "allow_pyramid": True, "max_pyramid": 3, "symbols": ["AAA", "BBB"]}
    strategy = _strategy_from_dict(payload, parameters={"k": 2})
    assert strategy.qty_final == "7"
    assert strategy.allow_pyramid is True
    assert strategy.max_pyramid == 3
    assert strategy.symbols == ["AAA", "BBB"]
    # The run's parameters bind explicitly; a payload key named ``parameters`` does not replace them
    assert _strategy_from_dict({**payload, "parameters": {"k": 9}}, parameters={"k": 2}).parameters == {"k": 2}


def test_strategy_from_dict_ignores_non_field_keys() -> None:
    # Importer metadata that is not a strategy field stays out of the constructor
    strategy = _strategy_from_dict({"name": "s", "rts_notes": ["x"], "_private": 1}, parameters={})
    assert strategy.name == "s"



def test_imported_example_strategy_keys_are_all_fields() -> None:
    # Every key the importer emits on the shipped RTS examples reaches the strategy, except named metadata
    from dataclasses import fields

    pytest.importorskip("photondata")  # some examples read the PhotonData catalog
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.rts_import import import_rts

    accepted = {item.name for item in fields(AdvancedStrategy) if item.init}
    ignored = {"strategy_type"}  # importer metadata ("dsl"), not a strategy setting
    scripts = sorted((Path(__file__).parents[1] / "examples" / "rts").glob("*.rts"))
    assert scripts
    for script in scripts:
        config, _notes = import_rts(script)
        for strategy in config["strategies"]:
            assert set(strategy) - accepted - ignored == set(), (script.name, strategy["name"])
