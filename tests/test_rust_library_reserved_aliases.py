"""use_library_data_block reserved aliases: Python and rust_only on the same run, ordinary and Orders.

[PY] run.py copies quantity_multiplier, max_positions_multiplier, basemaxexposure, maxlongnetexposure,
maxshortnetexposure (to ``*_rt``) and CanTrade (to ``CanTrade_like``) once the Library resolves; the engine itself
reads the source names the same way with the block off (driver.py get_compat_matrix takes the base name first).

Row 54 (plan 543): a base-clock strategy field reads an alias of a static Library formula on Rust as in Python;
#Rank under the block ranks the Library and strategy fields in realtest mode (ties by symbol name, run.py) and Data
items by rt_rank_mode (expression_preparation); Data definitions run beside the block."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.engine_corpus import result_items

pytest.importorskip("photon_rust_core")


def _frame(columns=()):
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-02", periods=80)
    symbols = [f"S{i}" for i in range(4)]
    close = (100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(dates), len(symbols))), axis=0))).ravel()
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    open_ = close * (1 + rng.normal(0, .003, close.size))
    # a valid bar: the high and low hold both the open and the close
    frame = pd.DataFrame(dict(O=open_, H=np.maximum(open_, close) * 1.01, L=np.minimum(open_, close) * 0.99,
                              C=close, V=1e6), index=index)
    for name, value in dict(columns).items():
        frame[name] = (frame.C > frame.C.groupby(level="symbol").shift(1)).astype(float) if value == "up" else value
    return frame


def _strategies(gate="C > C[1]", quantity_expr=None, skip=True):
    common = dict(qty_type="percent", quantity=0.3, max_positions=4, exit_rule="BarsHeld >= 3")
    return [
        AdvancedStrategy(name="L", side="long", entry_setup=gate, setup_score="C / C[1]", quantity_expr=quantity_expr,
                         setup_skip="NetExp > maxlongnetexposure" if skip else None, **common),
        AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", setup_score="C[1] / C",
                         setup_skip="NetExp < -maxshortnetexposure" if skip else None, **common),
    ]


def _options(core, library, **extra):
    return {"allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True, "qty_round_step": 0,
            "exposure_mode": "weight", "max_long_net_exposure": 1.0, "max_short_net_exposure": 1.0,
            "use_library_data_block": True, "core": core, "library": library, **extra}


def _trades(core, frame, library, **fields):
    result = run_backtest(_strategies(**fields), frame, 100_000., _options(core, library))
    items = result_items(result)
    if core == "rust_only":
        assert all(item.get("core_path") == "rust" for item in items)
    return sorted((item.get("name"), t["symbol"], t["entry_date"], t["exit_date"], round(t["shares"], 6))
                  for item in items[:2] for t in item["trades"])


# The net caps are not a multiple of the 0.3 position size: a net exposure exactly at a cap is a float tie of the
# positions' weights, which [PY] and Rust may round to either side (the rank-tie cases met it at 0.3).
_CAPS = {"basemaxexposure": 1.0, "maxlongnetexposure": 0.35, "maxshortnetexposure": 0.35}
# Runs Rust takes: no formula names an alias, and the caps are Library numbers (scalars)
CASES = {
    "caps_library_number": dict(library=dict(_CAPS)),
    "multipliers_library": dict(library={**_CAPS, "quantity_multiplier": "0.5 + 0 * C",
                                         "max_positions_multiplier": "0.8 + 0 * C"},
                                quantity_expr="quantity_multiplier * 0.3 / max_positions_multiplier"),
    "cantrade_input": dict(library=dict(_CAPS), columns={"CanTrade": "up"}, gate="CanTrade"),
    # Crypto book live: number caps and max_positions_multiplier in the Library, CanTrade an input (its provider output)
    "crypto_like": dict(library={**_CAPS, "max_positions_multiplier": 0.8, "global_volatility_multiplier": 1.0},
                      columns={"CanTrade": "up"}, gate="CanTrade and C > C[1]",
                      quantity_expr="global_volatility_multiplier * 30 / 100"),
    # row 54: cap inputs with valid cells (the stripped guard is the formula the core evaluates)
    "caps_input": dict(library={}, columns=_CAPS),
    # Row 54: an alias of a static Library formula, read by a strategy field
    "multiplier_rt": dict(library={**_CAPS, "quantity_multiplier": "0.5 + 0.5 * (C > C[1])"},
                          quantity_expr="quantity_multiplier_rt * 0.3"),
    "cantrade_like_library": dict(library={**_CAPS, "CanTrade": "C > C[1]"}, gate="CanTrade_like"),
    # Row 54: ties. realtest ranks 1..k by symbol name; default gives the tied symbols their average rank
    "library_rank_ties": dict(library={**_CAPS, "UpRank": "#Rank(C > C[1])"}, gate="UpRank <= 1"),
    "strategy_rank_ties": dict(library=dict(_CAPS), gate="#Rank(C > C[1]) <= 1"),
    # Data definitions: no SetupSkip, as [PY]'s strategy-clock preparation cannot read the Library caps
    # (test_data_definitions_with_a_library_number_read_refuse)
    "data_definition": dict(library=dict(_CAPS), gate="C > C[1] and Dollar > 0", skip=False,
                            options={"data_definitions": {"Dollar": {"expression": "MA(V * C, 5)", "bar_size": "1d"}}}),
    "data_rank_ties": dict(library=dict(_CAPS), gate="UpRank <= 1", skip=False,
                           options={"data_definitions": {"UpRank": {"expression": "#Rank(C > C[1])",
                                                                    "bar_size": "1d"}}}),
}
# Runs Rust refuses: a formula names an alias, or a cap source is a Library formula
REFUSED = {
    "caps_read_as_rt": (dict(library={key: str(value) for key, value in _CAPS.items()} | dict(_CAPS),
                             quantity_expr="0.3 * maxlongnetexposure_rt / basemaxexposure_rt"), "reserved alias"),
    "multipliers_rt": (dict(library={**_CAPS, "Quantity_Multiplier": "0.5 + 0 * C"},
                            quantity_expr="quantity_multiplier_rt * 0.3"), "reserved alias quantity_multiplier_rt"),
    # the source is an input column, not a Library formula
    "cantrade_like": (dict(library=dict(_CAPS), columns={"CanTrade": "up"}, gate="CanTrade_like"),
                      "reserved alias cantrade_like"),
    "alias_in_cross_sectional": (dict(library={**_CAPS, "quantity_multiplier": "C"},
                                      gate="#Rank(quantity_multiplier_rt) <= 2"), "reserved alias quantity_multiplier_rt"),
    "cantrade_like_in_extern": (dict(library=dict(_CAPS), columns={"CanTrade": "up"},
                                     gate="Extern(S0, CanTrade_like) > 0"), "reserved alias cantrade_like"),
    "alias_in_library_item": (dict(library={**_CAPS, "Gate": "CanTrade_like"}, columns={"CanTrade": "up"},
                                   gate="Gate"), "reserved alias cantrade_like"),
    # a Library formula cap feeds [PY]'s stripped guard, whose scalar fallback on invalid cells is not mirrored
    "caps_library_formula": (dict(library={key: f"{value} + 0 * C" for key, value in _CAPS.items()}),
                             "a stripped SetupSkip exposure guard over the Library formula maxlongnetexposure"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_ordinary_run_matches_python(case):
    spec = CASES[case]
    frame = _frame(spec.get("columns", {}))
    fields = {key: spec[key] for key in ("gate", "quantity_expr", "skip") if key in spec}
    results = {}
    for core in ("python", "rust_only"):
        results[core] = run_backtest(_strategies(**fields), frame, 100_000.,
                                     _options(core, spec["library"], **spec.get("options", {})))
    assert all(item.get("core_path") == "rust" for item in result_items(results["rust_only"]))
    assert any(item["trades"] for item in result_items(results["python"]))
    report = compare_results(results["python"], results["rust_only"], kind="case")
    assert report.passed, report.text()


def _entries_by_day(core, **spec):
    result = run_backtest(_strategies(gate=spec["gate"], skip=False), _frame(), 100_000.,
                          _options(core, spec["library"], **spec.get("options", {})))
    long = result_items(result)[0]
    return {t["entry_date"]: sorted(x["symbol"] for x in long["trades"] if x["entry_date"] == t["entry_date"])
            for t in long["trades"]}


def test_rank_ties_follow_the_python_mode_per_formula():
    # The tie rule decides the entries (no SetupSkip on either run): realtest admits one up symbol a day (rank 1 by
    # name), the average rank admits an up symbol only on a day it is the only one.
    entries = {case: _entries_by_day("python", **CASES[case]) for case in ("library_rank_ties", "data_rank_ties")}
    assert all(len(symbols) == 1 for symbols in entries["library_rank_ties"].values())
    assert entries["library_rank_ties"] != entries["data_rank_ties"]


@pytest.mark.parametrize("case", ["crypto_like", "cantrade_input", "multipliers_library"])
def test_orders_run_matches_python(case):
    spec = CASES[case]
    frame = _frame(spec.get("columns", {}))
    fields = {key: spec[key] for key in ("gate", "quantity_expr") if key in spec}
    exports = []
    for core in ("python", "rust_only"):
        orders = emit_next_bar_orders(_strategies(**fields), frame, 100_000., _options(core, spec["library"]))
        assert all(item.get("core_path", "python") == ("rust" if core == "rust_only" else "python")
                   for item in result_items(orders.result))
        exports.append(orders)
    python, rust = exports
    assert rust.timestamp == python.timestamp
    for field, sort_by in [("positions", ["owner", "symbol"]), ("targets", ["owner", "symbol"]), ("orders", None)]:
        lhs, rhs = getattr(python, field), getattr(rust, field)
        if sort_by:
            lhs, rhs = lhs.sort_values(sort_by), rhs.sort_values(sort_by)
        pd.testing.assert_frame_equal(lhs.reset_index(drop=True), rhs.reset_index(drop=True),
                                      check_dtype=False, rtol=1e-6, atol=1e-8)
    assert not python.positions.empty or not python.orders.empty


@pytest.mark.parametrize("case", list(REFUSED))
def test_alias_reads_and_matrix_caps_refuse(case):
    spec, match = REFUSED[case]
    fields = {key: spec[key] for key in ("gate", "quantity_expr") if key in spec}
    with pytest.raises(RustFallbackRefused, match=match):
        run_backtest(_strategies(**fields), _frame(spec.get("columns", {})), 100_000.,
                     _options("rust_only", spec["library"]))


def test_data_definitions_with_a_library_number_read_refuse():
    # [PY] strategy-clock preparation (Data definitions) cannot read a Library number in SetupSkip: its ValueError;
    # Rust refuses the run, so it stays on Python
    spec = CASES["data_definition"]
    options = spec["options"]
    with pytest.raises(ValueError, match="Unknown variable 'maxlongnetexposure'"):
        run_backtest(_strategies(gate=spec["gate"]), _frame(), 100_000., _options("python", spec["library"], **options))
    with pytest.raises(RustFallbackRefused, match="Data definitions and a strategy formula reading the Library number "
                                                  "maxlongnetexposure, maxshortnetexposure"):
        run_backtest(_strategies(gate=spec["gate"]), _frame(), 100_000.,
                     _options("rust_only", spec["library"], **options))


# REVIEW 12-16 16:46: one case sits exactly AT the tie: net caps 0.3 = the 0.3 position size, so SetupSkip
# `NetExp > maxlongnetexposure` compares a net exposure equal to the cap (open item "net-cap exact tie").
_TIE_CAPS = {"basemaxexposure": 1.0, "maxlongnetexposure": 0.3, "maxshortnetexposure": 0.3}


@pytest.mark.xfail(strict=True, reason="open item 2026-12-16 'net-cap exact tie' (rust_stats_parity OPEN_ITEMS): at "
                   "NetExp exactly equal to the cap Python and Rust decide SetupSkip apart (18/73 trades match)")
@pytest.mark.parametrize("case", ["library_rank_ties", "strategy_rank_ties"])
def test_net_cap_exactly_at_the_position_size(case):
    spec = {**CASES[case], "library": {**CASES[case]["library"], **_TIE_CAPS}}
    frame = _frame(spec.get("columns", {}))
    results = {core: run_backtest(_strategies(gate=spec["gate"]), frame, 100_000., _options(core, spec["library"]))
               for core in ("python", "rust_only")}
    assert all(item.get("core_path") == "rust" for item in result_items(results["rust_only"]))
    report = compare_results(results["python"], results["rust_only"], kind="case")
    assert report.passed, report.text()
