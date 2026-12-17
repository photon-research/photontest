from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.driver_runtime import (
    build_runtime_symbol_context_data,
    validate_target_runtime_identifiers,
)


def test_target_runtime_context_exposes_absolute_shares_side_and_weighted_basis() -> None:
    data = build_runtime_symbol_context_data(
        base_data={},
        symbol_scalars={},
        bars_held=3,
        fill_price=101.5,
        position_shares=4.0,
        side=-1.0,
        symbol_index=2,
        is_exit=0.0,
    )

    assert data["Shares"] == 4.0
    assert data["Side"] == -1.0
    assert data["FillPrice"] == 101.5


def test_target_runtime_identifier_validation_accepts_combined_position_fields() -> None:
    validate_target_runtime_identifiers("Shares + Side + FillPrice + C")


@pytest.mark.parametrize("name", ["EntryDate", "EntryBar", "EntryTime"])
def test_target_runtime_identifier_validation_rejects_undefined_lot_fields(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        validate_target_runtime_identifiers(f"C > 0 and {name} > 0")


def test_target_runtime_identifier_validation_does_not_match_substrings() -> None:
    validate_target_runtime_identifiers("MyEntryDateFilter + C")
