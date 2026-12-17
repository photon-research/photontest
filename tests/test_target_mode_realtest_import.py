from __future__ import annotations

from pathlib import Path

import pytest

from photontest.rts_import import import_rts


def _import(tmp_path: Path, body: str):
    path = tmp_path / "target.rts"
    path.write_text(body, encoding="utf-8")
    return import_rts(path)


@pytest.mark.parametrize(
    ("qty_type", "quantity", "expected_type", "expected_expr"),
    [
        ("Shares", "-3", "shares", "-3.0"),
        ("Value", "250", "money", "250.0"),
        ("Percent", "25", "percent", "0.25"),
    ],
)
def test_dynamic_sizing_lowers_to_native_target_mode(
    tmp_path: Path,
    qty_type: str,
    quantity: str,
    expected_type: str,
    expected_expr: str,
) -> None:
    config, notes = _import(
        tmp_path,
        f"""
Strategy: Rotation
    DynamicSizing: True
    Quantity: {quantity}
    QtyType: {qty_type}
    EntryTime: ThisClose
    ExitTime: ThisClose
""",
    )

    assert not [note for note in notes if note.level == "error"]
    strategy = config["strategies"][0]
    assert strategy["position_mode"] == "target"
    assert strategy["qty_type"] == expected_type
    assert strategy["quantity_expr"] == expected_expr
    assert strategy["entry_time"] == strategy["exit_time"] == "this_close"
    assert "dynamic_sizing" not in strategy
    assert "side" not in strategy
    assert "max_positions" not in strategy


def test_dynamic_sizing_refuses_omitted_quantity(tmp_path: Path) -> None:
    config, notes = _import(
        tmp_path,
        """
Strategy: Rotation
    DynamicSizing: True
    EntryTime: NextOpen
    ExitTime: NextOpen
""",
    )

    assert config["strategies"][0]["position_mode"] == "target"
    assert "quantity_expr" not in config["strategies"][0]
    assert any(
        note.level == "error" and note.path.endswith(".Quantity") for note in notes
    )


def test_dynamic_sizing_refuses_mismatched_timing_and_order_fields(
    tmp_path: Path,
) -> None:
    _config, notes = _import(
        tmp_path,
        """
Strategy: Rotation
    DynamicSizing: True
    Quantity: 2
    EntryTime: ThisClose
    ExitTime: NextOpen
    EntrySetup: C > O
    ExitRule: C < O
""",
    )

    errors = [note for note in notes if note.level == "error"]
    assert any("must match" in note.message for note in errors)
    assert any("incompatible" in note.message for note in errors)
