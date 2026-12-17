"""Direct RealTest execution carries the same cost fields as managed runs."""
from pathlib import Path

import pandas as pd
import pytest

from photontest.realtest_execution import _build_data_requirements, _strategy_from_dict
from photontest.rts_import import import_rts, parse_rts_file


SLIP_FIELDS = [
    ("OpenSlip", "open_slip"),
    ("CloseSlip", "close_slip"),
    ("LimitSlip", "limit_slip"),
    ("StopSlip", "stop_slip"),
]


@pytest.mark.parametrize("field,value", [
    *( (field, "C * 0.01") for _, field in SLIP_FIELDS ),
    ("ignore_dividends", True),
    ("owner_fees_in_out", [["2025-01-08", 100.0], ["2025-01-08", -25.0]]),
])
def test_direct_adapter_carries_normalized_cost_field(field, value):
    strategy = _strategy_from_dict({"name": "Costs", field: value}, parameters={})
    assert getattr(strategy, field) == value


def test_direct_adapter_omits_unused_cost_features():
    strategy = _strategy_from_dict({"name": "Plain"}, parameters={})
    assert all(getattr(strategy, field) is None for _, field in SLIP_FIELDS)
    assert strategy.ignore_dividends is False
    assert strategy.owner_fees_in_out is None


def test_direct_adapter_carries_authored_dividend_and_signed_fees(tmp_path: Path):
    (tmp_path / "fees.csv").write_text("Date,Amount\n2025-01-08,100\n2025-01-08,-25\n")
    source = tmp_path / "costs.rts"
    source.write_text("Strategy: Costs\n    EntrySetup: True\n    ExitRule: False\n"
                      "    IgnoreDividends: True\n    FeesList: fees.csv\n")
    config, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    strategy = _strategy_from_dict(config["strategies"][0], parameters={})
    assert strategy.ignore_dividends is True
    assert strategy.owner_fees_in_out == [["2025-01-08", 100.0], ["2025-01-08", -25.0]]


@pytest.mark.parametrize("authored,field", SLIP_FIELDS)
def test_slip_formula_missing_column_has_authored_source_ref(tmp_path: Path, authored, field):
    source = tmp_path / "missing_cost_column.rts"
    source.write_text("Strategy: Costs\n    EntrySetup: True\n    ExitRule: False\n"
                      f"    {authored}: cost_column * 0.01\n")
    config, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    requirements = _build_data_requirements(
        source_path=source, script=parse_rts_file(source),
        data=pd.DataFrame(columns=["O", "H", "L", "C", "V"]), imported_config=config,
    )
    assert requirements["status"] == "missing_required_columns"
    assert requirements["missing_columns"] == ["cost_column"]
    assert requirements["required_columns"][0]["source_refs"] == [{
        "path": f"Costs.{field}", "line": 4, "text": f"{authored}: cost_column * 0.01",
    }]
