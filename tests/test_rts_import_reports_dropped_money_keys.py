"""G-4: money and risk elements the importer cannot honour must be reported, not dropped.

`Commission`, `MaxPerTurn`, the four `*Slip` keys, `MaxEntries`,
and `MaxSameCat` were read into the strategy dict and silently ignored. Import
and StatsGroup blocks had reported their unconsumed keys for a while; Strategy — the one block
where the money is — did not.

The omissions are not symmetric, which is why these are **errors** rather than warnings:
dropping `Commission` or a slip makes the migrated result look *better* than RealTest, while
dropping a cap makes it take trades RealTest would have refused.

Checked on the MERGED template+strategy dict, because RealTest's Template block exists
precisely to hold shared settings like `Commission` — so inspecting only the strategy body
would miss exactly the scripts most likely to declare them.
"""
from __future__ import annotations

import pathlib
import tempfile

import pytest

from photontest.rts_import import import_rts

MONEY_RISK_KEYS = [
    ("OpenSlip", "2"),
    ("CloseSlip", "2"),
    ("LimitSlip", "1"),
    ("StopSlip", "3"),
    ("MaxEntries", "5"),
]


def test_category_and_max_same_cat_are_imported_as_photon_native_fields() -> None:
    body = "\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        "    Category: SectorCode",
        "    MaxSameCat: 0",
    ])
    cfg, notes = _import(body)

    assert not _errors_for(notes, "Category")
    assert not _errors_for(notes, "MaxSameCat")
    assert cfg["strategies"][0]["category"] == "SectorCode"
    assert cfg["strategies"][0]["max_same_cat"] == 0


def _import(body: str):
    path = pathlib.Path(tempfile.mkdtemp()) / "case.rts"
    path.write_text(body, encoding="utf-8")
    return import_rts(str(path))


def _errors_for(notes, key: str) -> list:
    return [n for n in notes if n.level == "error" and str(n.path).endswith(f".{key}")]


@pytest.mark.parametrize("key,value", MONEY_RISK_KEYS)
def test_supported_money_or_risk_keys_reach_the_engine(key: str, value: str) -> None:
    body = "\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: C > C[1]",
        "    ExitRule: C < C[1]",
        f"    {key}: {value}",
    ])
    cfg, notes = _import(body)

    if key == "MaxEntries":
        # Native f_maxentries_1/2/99 now settle this one-member strategy cap.
        assert not _errors_for(notes, key)
        assert cfg["engine_options"]["stats_groups"]["__strategy_caps_0_Demo"]["max_entries"] == value
        return

    assert not _errors_for(notes, key)
    field = {"OpenSlip": "open_slip", "CloseSlip": "close_slip",
             "LimitSlip": "limit_slip", "StopSlip": "stop_slip"}[key]
    from photontest.realtest_execution import _strategy_from_dict
    adapted = _strategy_from_dict(cfg["strategies"][0], parameters={})
    assert float(getattr(adapted, field)) == float(value)


def test_supported_commission_and_max_per_turn_reach_the_execution_adapter() -> None:
    body = "\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        "    Commission: 0.005",
        "    MaxPerTurn: 2",
    ])
    cfg, notes = _import(body)

    assert not _errors_for(notes, "Commission")
    assert not _errors_for(notes, "MaxPerTurn")
    strategy = cfg["strategies"][0]
    assert strategy["commission_fixed"] == 0.005
    assert strategy["max_per_turn"] == 2
    assert cfg["engine_options"]["fee_model"] == "commission"

    from photontest.realtest_execution import _strategy_from_dict

    adapted = _strategy_from_dict(strategy, parameters={})
    assert adapted.commission_fixed == 0.005
    assert adapted.max_per_turn == 2


def test_supported_entry_skip_and_gross_exposure_are_imported() -> None:
    body = "\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        "    EntrySkip: OrderSum(1) > 2",
        "    MaxExposure: 0.5",
    ])
    cfg, notes = _import(body)

    assert not _errors_for(notes, "EntrySkip")
    assert not _errors_for(notes, "MaxExposure")
    assert cfg["strategies"][0]["entry_skip"] == "ordersum(1) > 2"
    assert cfg["groups"][0]["max_gross_exposure"] == 0.005


def test_omitted_realtest_max_per_turn_lowers_to_source_default() -> None:
    cfg, notes = _import("\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
    ]))

    assert not _errors_for(notes, "MaxPerTurn")
    assert cfg["strategies"][0]["max_per_turn"] == 1


def test_unresolved_explicit_max_per_turn_reports_source_value_and_path() -> None:
    cfg, notes = _import("\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        "    MaxPerTurn: runtime_only_count",
    ]))

    errors = _errors_for(notes, "MaxPerTurn")
    assert len(errors) == 1
    assert errors[0].path == "Demo.MaxPerTurn"
    assert errors[0].original == "runtime_only_count"
    assert "max_per_turn" not in cfg["strategies"][0]


@pytest.mark.parametrize(
    ("qty_type", "expected"),
    [("Shares", "shares"), ("Value", "money"), ("Percent", "percent")],
)
def test_realtest_quantity_units_lower_to_canonical_engine_units(
    qty_type: str, expected: str
) -> None:
    cfg, notes = _import("\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        f"    QtyType: {qty_type}",
        "    Quantity: 25",
    ]))

    assert not _errors_for(notes, "QtyType")
    assert cfg["strategies"][0]["qty_type"] == expected


@pytest.mark.parametrize(("source_value", "fraction"), [(0.5, 0.005), (1, 0.01), (25, 0.25)])
def test_realtest_percent_values_are_always_percentage_points(
    source_value: float, fraction: float
) -> None:
    cfg, _notes = _import("\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        "    QtyType: Percent",
        f"    Quantity: {source_value}",
    ]))

    assert cfg["strategies"][0]["quantity"] == pytest.approx(fraction)


def test_realtest_value_quantity_reaches_money_sizing_and_lot_rounding() -> None:
    cfg, _notes = _import("\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        "    QtyType: Value",
        "    Quantity: 1000",
    ]))
    strategy = cfg["strategies"][0]

    from photontest.engine.driver_fill_math import calc_shares

    unrounded = calc_shares(
        strategy["qty_type"],
        strategy["quantity"],
        price=24.0,
        equity_base=10_000.0,
        cash_base=10_000.0,
    )
    rounded = int(unrounded // 10) * 10

    assert unrounded == pytest.approx(1000 / 24)
    assert rounded == 40
    assert rounded * 24 <= 1000 < (rounded + 10) * 24


@pytest.mark.parametrize("key", ["Allocation"])
def test_unimplemented_economic_keys_are_execution_blocking(key: str) -> None:
    body = "\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        f"    {key}: C * 1000",
    ])
    _cfg, notes = _import(body)

    errors = _errors_for(notes, key)
    assert errors
    # General runtime allocations remain unsupported after bounded constant widening.
    assert "Combined(S.Equity), S.Equity or S.StartEquity" in errors[0].message


def test_min_free_cash_reaches_the_owner_cap() -> None:
    cfg, notes = _import("\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        "    MinFreeCash: 1000",
    ]))

    assert not _errors_for(notes, "MinFreeCash")
    assert cfg["engine_options"]["stats_groups"]["__strategy_caps_0_Demo"]["min_free_cash"] == 1000.


def test_unknown_realtest_quantity_unit_is_rejected() -> None:
    _cfg, notes = _import("\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: True",
        "    ExitRule: False",
        "    QtyType: ContractsOfMystery",
        "    Quantity: 25",
    ]))

    assert _errors_for(notes, "QtyType")


def test_a_template_authored_commission_is_imported_and_applied() -> None:
    """Template is exactly where a RealTest user puts shared costs.

    Inspecting only the strategy body would miss the scripts most likely to declare them,
    which is why the check runs on the merged dict.
    """
    body = "\n".join([
        "Template: Shared",
        "    Commission: 0.01",
        "",
        "Strategy: Demo",
        "    Using: Shared",
        "    Side: Long",
        "    EntrySetup: C > C[1]",
        "    ExitRule: C < C[1]",
    ])
    _cfg, notes = _import(body)

    assert not _errors_for(notes, "Commission")
    assert _cfg["strategies"][0]["commission_fixed"] == 0.01
    assert _cfg["engine_options"]["fee_model"] == "commission"


def test_a_clean_strategy_produces_no_money_risk_errors() -> None:
    """The check must not cry wolf on a script that declares nothing unsupported."""
    body = "\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: C > C[1]",
        "    ExitRule: C < C[1]",
        "    MaxPositions: 5",
        "    QtyType: Percent",
        "    Quantity: 20",
    ])
    _cfg, notes = _import(body)

    spurious = [
        n for n in notes
        if n.level == "error" and "NOT applied by this importer" in str(n.message)
    ]
    assert not spurious, f"clean script produced spurious errors: {spurious}"


def test_mapped_entry_time_is_not_reported_as_unknown() -> None:
    body = "\n".join([
        "Strategy: Demo",
        "    Side: Long",
        "    EntrySetup: C > C[1]",
        "    ExitRule: C < C[1]",
        "    EntryTime: NextClose",
    ])
    _cfg, notes = _import(body)

    assert not _errors_for(notes, "EntryTime"), (
        "EntryTime is consumed by the importer and must not be reported as dropped"
    )


@pytest.mark.parametrize(
    ("start_percent", "allocation", "basis"),
    [
        (None, "Combined(S.Equity)", None),
        (None, " combined( s.equity ) ", None),
        ("50", "S.Equity", None),
        (None, "Combined(S.Equity) * 0.1", "combined"),
        (None, "S.Equity", "own"),
        (None, "S.StartEquity", "start"),
        ("50", "Combined(S.Equity)", "combined"),
        ("50", "S.Equity * 2", "own"),
    ],
)
def test_allocation_imports_the_default_or_a_basis(start_percent, allocation, basis) -> None:
    """S5-4 (RealTest jobs 5f0ec059, 4261b693, e85502d4): an explicit Allocation equal to the
    default (Combined(S.Equity) without StartPercent, S.Equity with it) sizes exactly as an
    omitted one; scaled, own-equity and fixed allocations change S.Alloc and import as the
    strategy's allocation basis (step 6; tests/test_allocation_basis.py)."""
    lines = ["Strategy: Demo", "    Side: Long", "    EntrySetup: True", "    ExitRule: False"]
    if start_percent is not None:
        lines.append(f"    StartPercent: {start_percent}")
    plain_cfg, plain_notes = _import("\n".join(lines))
    cfg, notes = _import("\n".join([*lines, f"    Allocation: {allocation}"]))

    assert not _errors_for(notes, "Allocation")
    if basis is None:
        assert {k: v for k, v in cfg.items() if k != "realtest_source"} == {
            k: v for k, v in plain_cfg.items() if k != "realtest_source"
        }
    else:
        assert cfg["strategies"][0]["allocation_basis"] == basis
