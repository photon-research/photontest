from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from photontest.realtest_strategy_elements import (
    REALTEST_STRATEGY_ELEMENTS,
    strategy_element_disposition,
)
from photontest.rt_audit import audit_rts_file
from photontest.rts_import import REALTEST_UNLIMITED_POSITIONS, import_rts


def _write(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "case.rts"
    path.write_text(
        "\n".join(
            [
                "Strategy: Demo",
                "    Side: Long",
                "    EntrySetup: True",
                "    ExitRule: False",
                *(f"    {line}" for line in extra.splitlines() if line),
            ]
        ),
        encoding="utf-8",
    )
    return path


def _errors(notes, suffix: str):
    return [note for note in notes if note.level == "error" and note.path.lower().endswith(suffix.lower())]


def test_registry_is_case_insensitive_and_every_entry_has_one_disposition() -> None:
    assert len(REALTEST_STRATEGY_ELEMENTS) >= 90
    assert {item.disposition for item in REALTEST_STRATEGY_ELEMENTS.values()} == {
        "mapped",
        "metadata",
        "unsupported",
    }
    for key, item in REALTEST_STRATEGY_ELEMENTS.items():
        assert key == key.lower()
        assert strategy_element_disposition(item.name.swapcase()) == item


@pytest.mark.parametrize(
    "field",
    [
        "ExitScore",
        "CalendarSym",  # CashInOut is mapped since wave V3 (tests/test_rts_cashinout.py)
        "FeesInOut", "Collateral",
    ],
)
def test_execution_relevant_elements_never_import_silently(
    tmp_path: Path, field: str
) -> None:
    _cfg, notes = import_rts(_write(tmp_path, f"{field.swapcase()}: 1"))
    errors = _errors(notes, f".{field}")
    assert len(errors) == 1
    assert "NOT applied" in errors[0].message


def test_unknown_strategy_element_fails_closed(tmp_path: Path) -> None:
    _cfg, notes = import_rts(_write(tmp_path, "FutureEconomicControl: 10"))
    errors = _errors(notes, ".FutureEconomicControl")
    assert len(errors) == 1
    assert "Unknown or unclassified" in errors[0].message


def test_strategy_bar_size_is_an_explicit_photon_native_mapping() -> None:
    item = strategy_element_disposition("BarSize")
    assert item is not None and item.disposition == "mapped"


@pytest.mark.parametrize("field", ["Category", "MaxSameCat"])
def test_category_cap_elements_are_explicit_photon_native_mappings(field: str) -> None:
    item = strategy_element_disposition(field)
    assert item is not None and item.disposition == "mapped"


def test_metadata_is_preserved_in_source_without_blocking(tmp_path: Path) -> None:
    cfg, notes = import_rts(_write(tmp_path, "DebugEntry: C"))
    assert not _errors(notes, ".DebugEntry")
    assert cfg["realtest_source"]["strategies"][0]["fields"]["DebugEntry"] == "C"


def test_omitted_realtest_sizing_defaults_are_explicit(tmp_path: Path) -> None:
    cfg, notes = import_rts(_write(tmp_path))
    strategy = cfg["strategies"][0]

    assert not [note for note in notes if note.level == "error"]
    assert strategy["qty_type"] == "shares"
    assert strategy["quantity_expr"] == "equity / C"
    assert "quantity" not in strategy
    assert strategy["max_positions"] == REALTEST_UNLIMITED_POSITIONS


@pytest.mark.parametrize("extra", ["", "QtyType: Shares", "QtyType: Percent", "QtyType: Value"])
def test_omitted_quantity_invests_the_full_current_allocation(tmp_path: Path, extra: str) -> None:
    from photontest.engine.run import run_backtest
    from photontest.realtest_execution import _strategy_from_dict

    cfg, _notes = import_rts(_write(tmp_path, extra))
    strategy = _strategy_from_dict(cfg["strategies"][0], parameters={})
    data = pd.DataFrame(
        {
            "O": [10.0, 10.0, 10.0],
            "H": [10.0, 10.0, 10.0],
            "L": [10.0, 10.0, 10.0],
            "C": [10.0, 10.0, 10.0],
            "V": [10_000.0, 10_000.0, 10_000.0],
        },
        index=pd.date_range("2026-01-01", periods=3),
    )
    result = run_backtest(
        strategy,
        data,
        initial_capital=1_000.0,
        options={**cfg["engine_options"], "liquidate_on_end": True},
    )

    assert result["trades"][0]["shares"] == pytest.approx(100.0)
    assert result["trades"][0]["entry_price"] == pytest.approx(10.0)


def test_every_import_uses_realtest_selection_turns(tmp_path: Path) -> None:
    cfg, _notes = import_rts(_write(tmp_path, "MaxPerTurn: 2"))
    assert cfg["engine_options"]["selector_mode"] == "realtest"
    assert cfg["engine_options"]["rt_selection_mode"] == "turns"
    assert cfg["strategies"][0]["max_per_turn"] == 2


def test_audit_surfaces_registry_refusal_with_source_location(tmp_path: Path) -> None:
    report = audit_rts_file(_write(tmp_path, "ExitScore: 1"))
    findings = [finding for finding in report.findings if finding.path.lower() == "demo.exitscore"]
    assert findings
    assert findings[0].compatibility_class == "unsupported"
    assert findings[0].source_span == {
        "start_line": 5,
        "end_line": 5,
        "start_column": 5,
        "end_column": 14,
    }
