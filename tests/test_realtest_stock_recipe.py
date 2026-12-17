"""Bounded stock-recipe loading through the public FlexData seam."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import photontest.data as data_module
from photontest.data import load_realtest_stock_recipe
from photontest.realtest_source_models import RealTestOrderedIncludeList


def _panel(symbols: list[str], dates: list[str] | None = None) -> pd.DataFrame:
    days = pd.DatetimeIndex(dates or ["2025-01-02", "2025-01-03"])
    index = pd.MultiIndex.from_product([days, symbols], names=["date", "symbol"])
    return pd.DataFrame(
        {"O": 10.0, "H": 11.0, "L": 9.0, "C": 10.5, "V": 100.0},
        index=index,
    )


def _patch_bars(monkeypatch, frame: pd.DataFrame, calls: list | None = None):
    def fake_load(symbols, **kwargs):
        if calls is not None:
            calls.append((list(symbols), kwargs))
        return frame.copy()

    monkeypatch.setattr(data_module, "load_flexdata", fake_load)


def _patch_membership(monkeypatch, result, calls: list | None = None):
    def fake_index_membership(index, **kwargs):
        if calls is not None:
            calls.append((index, kwargs))
        return result

    monkeypatch.setitem(
        __import__("sys").modules,
        "photondata",
        SimpleNamespace(index_membership=fake_index_membership),
    )


def test_supplied_ordered_lists_keep_order_and_use_explicit_read_only_symbols(monkeypatch):
    lists = [
        RealTestOrderedIncludeList(name="first", symbols=["AAA", "BBB"]),
        RealTestOrderedIncludeList(name="Second", symbols=["BBB", "CCC"]),
    ]
    calls = []
    _patch_bars(monkeypatch, _panel(["AAA", "BBB", "CCC"]), calls)

    result = load_realtest_stock_recipe(
        {"DataSource": "FlexData"},
        start="2025-01-02",
        end="2025-01-03",
        supplied_lists=lists,
        flexdata_kwargs={"market": "us_equities", "source": "local"},
    )

    symbols, kwargs = calls[0]
    assert symbols == ["AAA", "BBB", "CCC"]
    assert kwargs == {
        "start": "2025-01-02",
        "end": "2025-01-03",
        "realtime": False,
        "market": "us_equities",
        "source": "local",
        "sync": False,
    }
    assert result.attrs["ordered_include_lists"] == [
        {"name": "first", "symbols": ["AAA", "BBB"]},
        {"name": "Second", "symbols": ["BBB", "CCC"]},
    ]


def test_authored_bar_size_is_used_and_cannot_conflict(monkeypatch):
    calls = []
    _patch_bars(monkeypatch, _panel(["AAA"]), calls)
    load_realtest_stock_recipe({"IncludeList": "AAA", "BarSize": "Daily"})
    assert calls[0][1]["timeframe"] == "1d"
    with pytest.raises(ValueError, match="BarSize.*conflict"):
        load_realtest_stock_recipe({"IncludeList": "AAA", "BarSize": "Daily"}, flexdata_kwargs={"timeframe": "1h"})


@pytest.mark.parametrize("setting", [{"DataSource": "CSI"}, {"Update": "True"},
                                     {"Fundamentals": "epsactualq"}, {"Classification": "TRBC"}])
def test_unproved_native_stock_instructions_refuse_before_bar_reads(monkeypatch, setting):
    calls = []
    _patch_bars(monkeypatch, _panel(["AAA"]), calls)
    with pytest.raises(ValueError, match="unproved|deferred"):
        load_realtest_stock_recipe({"IncludeList": "AAA", **setting})
    assert not calls


@pytest.mark.parametrize('provider', ['FlexData', 'CSV'])
@pytest.mark.parametrize('control,value', [
    ('RemoveLatest', 'True'), ('NoWeekends', 'True'),
    ('StartDate', '2025-01-03'), ('EndDate', '2025-01-02'),
    ('ExcludeIf', 'C < 10'),
])
def test_unapplied_admission_controls_refuse_before_stock_reads(monkeypatch, provider, control, value):
    calls = []
    _patch_bars(monkeypatch, _panel(['AAA']), calls)
    with pytest.raises(ValueError, match=control):
        load_realtest_stock_recipe({'DataSource': provider, 'IncludeList': 'AAA', control: value})
    assert not calls


def test_missing_requested_symbol_is_reported_exactly(monkeypatch):
    _patch_bars(monkeypatch, _panel(["AAA"]))

    with pytest.raises(ValueError, match=r"missing=\['BBB'\], extra=\[\]"):
        load_realtest_stock_recipe(
            {"IncludeList": "AAA, BBB"},
            supplied_lists=[RealTestOrderedIncludeList(symbols=["AAA", "BBB"])],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"supplied_lists": [RealTestOrderedIncludeList(symbols=["AAA"])]},
        {
            "supplied_lists": [RealTestOrderedIncludeList(symbols=["AAA"])],
            "identity_coverage": {"AAA": "entity-a"},
        },
    ],
)
def test_current_and_past_requires_independent_identity_and_bar_coverage(kwargs):
    with pytest.raises(ValueError, match="independently supplied identity and bar coverage"):
        load_realtest_stock_recipe(
            {"IncludeList": 'Current & Past S&P 500 {"members"}'}, **kwargs
        )


def test_current_and_past_accepts_matching_independent_coverage(monkeypatch):
    frame = _panel(["AAA", "BBB"])
    _patch_bars(monkeypatch, frame)
    lists = [RealTestOrderedIncludeList(name="members", symbols=["AAA", "BBB"])]

    result = load_realtest_stock_recipe(
        {"DataSource": "FlexData", "IncludeList": 'Current & Past S&P 500 {"members"}'},
        supplied_lists=lists,
        identity_coverage={"AAA": "entity-a", "BBB": "entity-b"},
        bar_coverage=frame.index,
    )

    pd.testing.assert_frame_equal(result, frame)


def test_current_and_past_rejects_ambiguous_identity_and_changed_bar_keys(monkeypatch):
    frame = _panel(["AAA", "BBB"])
    _patch_bars(monkeypatch, frame)
    lists = [RealTestOrderedIncludeList(name="members", symbols=["AAA", "BBB"])]
    recipe = {"IncludeList": 'Current & Past S&P 500 {"members"}'}

    with pytest.raises(ValueError, match="identity coverage is incomplete or ambiguous"):
        load_realtest_stock_recipe(
            recipe,
            supplied_lists=lists,
            identity_coverage={"AAA": "same", "BBB": "same"},
            bar_coverage=frame.index,
        )

    wrong_bars = frame.index[:-1]
    with pytest.raises(ValueError, match="does not match independently supplied bar coverage"):
        load_realtest_stock_recipe(
            recipe,
            supplied_lists=lists,
            identity_coverage={"AAA": "entity-a", "BBB": "entity-b"},
            bar_coverage=wrong_bars,
        )


def test_missing_offline_membership_cache_fails_clearly(monkeypatch):
    _patch_bars(monkeypatch, _panel(["AAA", "BBB"]))
    membership_calls = []
    _patch_membership(monkeypatch, None, membership_calls)

    with pytest.raises(ValueError, match="membership history is unavailable"):
        load_realtest_stock_recipe(
            {"DataSource": "FlexData", "IncludeList": "AAA, BBB", "Constituency": "$SPX"},
            bindings={"membership": {"dates": ["2025-01-02", "2025-01-03"]}},
        )

    index, kwargs = membership_calls[0]
    assert index == "GSPC.INDX"
    assert kwargs["offline"] is True
    assert kwargs["cache"] is True
    assert kwargs["refresh"] is False
    assert list(pd.DatetimeIndex(kwargs["dates"])) == list(
        pd.DatetimeIndex(["2025-01-02", "2025-01-03"])
    )


@pytest.mark.parametrize(
    "membership_binding",
    [True, {"dates": ["2025-01-02"]}],
)
def test_membership_requires_complete_explicit_date_coverage(monkeypatch, membership_binding):
    _patch_bars(monkeypatch, _panel(["AAA", "BBB"]))
    calls = []
    _patch_membership(monkeypatch, pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"]), calls)

    with pytest.raises(ValueError, match="membership.*coverage|membership.*dates"):
        load_realtest_stock_recipe(
            {"DataSource": "FlexData", "IncludeList": "AAA, BBB", "Constituency": "$SPX"},
            bindings={"membership": membership_binding},
        )
    assert calls == []


def test_membership_adds_flag_without_filtering_union_price_bars(monkeypatch):
    frame = _panel(["AAA", "BBB"])
    _patch_bars(monkeypatch, frame)
    member_pairs = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2025-01-02"), "AAA")], names=["date", "symbol"]
    )
    _patch_membership(monkeypatch, member_pairs)

    result = load_realtest_stock_recipe(
        {"DataSource": "FlexData", "IncludeList": "AAA, BBB", "Constituency": "$SPX"},
        bindings={"membership": {"dates": ["2025-01-02", "2025-01-03"]}},
    )

    assert result.index.equals(frame.index)
    assert result["InSPX"].to_dict() == {
        (pd.Timestamp("2025-01-02"), "AAA"): 1.0,
        (pd.Timestamp("2025-01-02"), "BBB"): 0.0,
        (pd.Timestamp("2025-01-03"), "AAA"): 0.0,
        (pd.Timestamp("2025-01-03"), "BBB"): 0.0,
    }


def test_future_membership_perturbation_cannot_change_loaded_history(monkeypatch):
    frame = _panel(["AAA", "BBB"], ["2025-01-02", "2025-01-03"])
    _patch_bars(monkeypatch, frame)
    day_one = pd.Timestamp("2025-01-02")
    future = pd.Timestamp("2025-01-04")
    baseline = pd.MultiIndex.from_tuples([(day_one, "AAA")], names=["date", "symbol"])
    perturbed = pd.MultiIndex.from_tuples(
        [(day_one, "AAA"), (future, "BBB")], names=["date", "symbol"]
    )
    recipe = {"DataSource": "FlexData", "IncludeList": "AAA, BBB", "Constituency": "$SPX"}
    bindings = {"membership": {"dates": ["2025-01-02", "2025-01-03"]}}

    _patch_membership(monkeypatch, baseline)
    first = load_realtest_stock_recipe(recipe, bindings=bindings)
    _patch_membership(monkeypatch, perturbed)
    second = load_realtest_stock_recipe(recipe, bindings=bindings)

    pd.testing.assert_frame_equal(first, second)
    assert list(first.index.get_level_values("date").unique()) == list(
        pd.DatetimeIndex([day_one, pd.Timestamp("2025-01-03")])
    )


def test_local_list_file_expansion_preserves_overlap_and_exclude_ordinals(tmp_path, monkeypatch):
    list_file = tmp_path / "members.txt"
    list_file.write_text("AAA\nBBB\n", encoding="utf-8")
    _patch_bars(monkeypatch, _panel(["BBB", "CCC"]))

    result = load_realtest_stock_recipe(
        {
            "IncludeList": [f'"{list_file}" {{"file-list"}}', 'BBB, CCC {"second"}'],
            "ExcludeList": "AAA",
        }
    )

    assert list(result.index.get_level_values("symbol").unique()) == ["BBB", "CCC"]
    assert result.attrs["ordered_include_lists"] == [
        {"name": "file-list", "symbols": ["AAA", "BBB"]},
        {"name": "second", "symbols": ["BBB", "CCC"]},
    ]


def test_norgate_source_refuses_before_flexdata_load(monkeypatch):
    calls = []
    _patch_bars(monkeypatch, _panel(["AAA"]), calls)

    with pytest.raises(ValueError, match="Norgate|provider alias|native"):
        load_realtest_stock_recipe(
            {"DataSource": "Norgate", "IncludeList": "AAA"},
            supplied_lists=[RealTestOrderedIncludeList(symbols=["AAA"])],
        )
    assert calls == []
