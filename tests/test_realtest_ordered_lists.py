from __future__ import annotations

from pathlib import Path

import pytest

from photontest.realtest_artifacts import ArtifactValidationError
from photontest.realtest_execution import read_ordered_csv_symbol_lists
from photontest.realtest_source_models import RealTestOrderedIncludeList, RealTestSourceModel


def test_ordered_lists_round_trip_and_bind_first_list_and_membership() -> None:
    model = RealTestSourceModel(
        ordered_include_lists=[
            RealTestOrderedIncludeList(name="Core", symbols=["AAA", "BBB"]),
            RealTestOrderedIncludeList(name="core", symbols=["BBB", "CCC"]),
            RealTestOrderedIncludeList(symbols=["DDD"]),
        ]
    )

    assert RealTestSourceModel.from_dict(model.to_dict()) == model
    assert model.first_list_number("bbb") == 1
    assert model.first_list_number("ccc") == 2
    assert model.first_list_number("missing") == 0
    assert model.is_in_list("CCC", 2)
    assert not model.is_in_list("CCC", 1)
    assert model.is_in_list("CCC", "CORE")
    assert not model.is_in_list("AAA", 0)


def test_empty_ordered_payload_is_omitted_but_nonempty_payload_counts_as_content() -> None:
    empty = RealTestSourceModel()
    populated = RealTestSourceModel(
        ordered_include_lists=[RealTestOrderedIncludeList(symbols=["AAA"])]
    )

    assert "ordered_include_lists" not in empty.to_dict()
    assert not empty.has_content()
    assert populated.has_content()
    assert RealTestSourceModel.from_dict(populated.to_dict()) == populated


def test_ordered_membership_uses_csv_space_normalization() -> None:
    model = RealTestSourceModel(
        ordered_include_lists=[RealTestOrderedIncludeList(symbols=["A A"])]
    )

    assert model.first_list_number("A_A") == 1
    assert model.is_in_list("A_A", 1)


def test_ordered_reader_keeps_repeated_overlapping_and_untagged_lists() -> None:
    _, excludes, lists = read_ordered_csv_symbol_lists(
        {
            "includelist": ['AAA, BBB {"Core"}', 'BBB, CCC {"core"}', "DDD"],
            "excludelist": ["AAA"],
        }
    )

    assert excludes == {"AAA"}
    assert [(item.name, item.symbols) for item in lists] == [
        ("Core", ["AAA", "BBB"]),
        ("core", ["BBB", "CCC"]),
        (None, ["DDD"]),
    ]
    model = RealTestSourceModel(ordered_include_lists=lists)
    assert model.first_list_number("BBB") == 1
    assert model.is_in_list("CCC", "CORE")


def test_exclusions_do_not_take_ordinals_and_empty_include_list_does() -> None:
    _, _, lists = read_ordered_csv_symbol_lists(
        {"includelist": ["", "BBB"], "excludelist": ["AAA"]}
    )
    model = RealTestSourceModel(ordered_include_lists=lists)

    assert [item.symbols for item in lists] == [[], ["BBB"]]
    assert model.first_list_number("BBB") == 2


def test_ordered_reader_expands_local_files_and_keeps_earlier_ordinals(tmp_path: Path) -> None:
    path = tmp_path / "universe.txt"
    path.write_text("aaa\nBBB\nAAA\n", encoding="utf-8")
    recipe = {
        "sourcepath": str(tmp_path / "source.rts"),
        "includelist": ['universe.txt {"First"}', "CCC"],
    }

    _, _, before = read_ordered_csv_symbol_lists(recipe)
    _, _, after = read_ordered_csv_symbol_lists(
        {**recipe, "includelist": [*recipe["includelist"], "DDD"]}
    )
    before_model = RealTestSourceModel(ordered_include_lists=before)
    after_model = RealTestSourceModel(ordered_include_lists=after)

    assert before[0].symbols == ["aaa", "BBB"]
    assert before_model.first_list_number("CCC") == after_model.first_list_number("CCC") == 2
    assert after_model.first_list_number("DDD") == 3


@pytest.mark.parametrize("declaration", ["AAA > BBB", 'AAA { // 2020-01-01 "X"}'])
def test_ordered_reader_refuses_aliases_and_date_exclusions(declaration: str) -> None:
    with pytest.raises(ArtifactValidationError, match="unsupported|requires literal"):
        read_ordered_csv_symbol_lists({"includelist": [declaration]})

    with pytest.raises(ArtifactValidationError, match="unsupported|requires literal"):
        read_ordered_csv_symbol_lists({"excludelist": [declaration]})
