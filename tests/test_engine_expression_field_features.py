"""Generated matrices and selector aliases used in only one expression field still resolve.

Regression: premarket and opening-session feature injection, the legacy ``*_avail``
helper scan and selector-alias binding each kept a short fixed field list, so a
feature, helper or alias used only in e.g. ``entry_score`` or ``commission`` failed
with ``Unknown variable``.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

import photontest as pt
from photontest.engine.run import run_backtest
from photontest.selectors import strategy_selector_dependency_metadata
from tests.engine_fixtures import make_ohlcv
from tests.test_opening_session_wrappers import _make_intraday_opening_frame
from tests.test_premarket_wrappers import _make_intraday_premarket_frame
from tests.test_selector_aliases import (
    _make_intraday_selector_frame,
    _selector_spec,
    _strategy as _selector_strategy,
)

_COMMISSION = {"fee_model": "commission"}
_SESSIONS = {
    "premarket": (
        _make_intraday_premarket_frame,
        {"timeframe": "5m", "bars_per_session": 6},
        "BarTime == 930",
        "premarket_gap_pct",
    ),
    "opening": (
        _make_intraday_opening_frame,
        {"timeframe": "5m"},
        "SessionBarNum >= 1",
        "overnight_gap_pct",
    ),
}


def _fingerprint(result: dict) -> tuple[str, bytes]:
    return (
        json.dumps(result["trades"], sort_keys=True, default=str),
        np.asarray(result["equity_curve"], dtype=np.float64).tobytes(),
    )


def _session_strategy(entry_setup: str, **fields) -> pt.AdvancedStrategy:
    return pt.AdvancedStrategy(
        name="s",
        side="long",
        entry_setup=entry_setup,
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="shares",
        quantity=2,
        **fields,
    )


@pytest.mark.parametrize(
    ("session", "field", "expression", "options"),
    [
        ("premarket", "entry_score", "premarket_gap_pct", {}),
        ("premarket", "entry_score", "PremarketGap()", {}),
        ("premarket", "qty_final", "1 + (premarket_gap_pct > 0.0125)", {}),
        ("premarket", "entry_skip", "premarket_gap_pct > 0.0125", {}),
        ("premarket", "commission", "0.5 * (premarket_gap_pct > 0.0125)", _COMMISSION),
        ("opening", "entry_score", "-overnight_gap_pct", {}),
        ("opening", "qty_final", "1 + (overnight_gap_pct > 0.02)", {}),
        ("opening", "entry_skip", "overnight_gap_pct > 0.02", {}),
        ("opening", "commission", "0.5 * (overnight_gap_pct > 0.02)", _COMMISSION),
    ],
)
def test_session_feature_used_only_in_one_field_matches_the_anchored_run(
    session, field, expression, options
):
    make_frame, base_options, setup, feature = _SESSIONS[session]
    df = make_frame()

    def run(entry_setup, **fields):
        strategy = _session_strategy(entry_setup, **fields)
        return run_backtest(strategy, df, options={**base_options, **options})

    plain = run(setup)
    only = run(setup, **{field: expression})
    # The never-true clause only makes entry_setup reference the feature.
    anchored = run(f"({setup}) | ({feature} > 1e9)", **{field: expression})

    assert _fingerprint(only) == _fingerprint(anchored)
    assert _fingerprint(only) != _fingerprint(plain), f"{field} had no effect"


@pytest.mark.parametrize("field", ["entry_setup", "qty_final"])
def test_user_column_named_like_a_session_feature_is_read_not_replaced(field):
    df = _make_intraday_opening_frame()
    values = np.linspace(0.0, 2.0, len(df))

    def run(frame, name):
        condition = f"{name} > 1"
        fields = (
            {"entry_setup": f"SessionBarNum >= 1 & {condition}"}
            if field == "entry_setup"
            else {"entry_setup": "SessionBarNum >= 1", field: f"1 + ({condition})"}
        )
        strategy = _session_strategy(**fields)
        return run_backtest(strategy, frame, options={"timeframe": "5m"})

    colliding = run(df.assign(adv_20=values), "adv_20")
    renamed = run(df.assign(user_adv=values), "user_adv")

    assert _fingerprint(colliding) == _fingerprint(renamed)


def test_generated_feature_still_refuses_to_overwrite_a_user_column():
    df = _make_intraday_opening_frame().assign(adv_20=1.0)
    strategy = _session_strategy("SessionBarNum >= 1", entry_score="overnight_gap_pct")

    with pytest.raises(ValueError, match="collide with existing matrix names: adv_20"):
        run_backtest(strategy, df, options={"timeframe": "5m"})


@pytest.mark.parametrize("field", ["entry_setup", "qty_final"])
def test_library_item_named_like_a_session_feature_is_used_on_daily_data(field):
    # Daily data cannot build session features; the library item must not request them.
    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB"), seed=7)

    def run(name):
        condition = f"{name} > 5e5"
        fields = (
            {"entry_setup": f"C > O & {condition}"}
            if field == "entry_setup"
            else {"entry_setup": "C > O", field: f"1 + ({condition})"}
        )
        return run_backtest(
            _session_strategy(**fields),
            df,
            options={"library": {name: "V * C"}},
        )

    assert _fingerprint(run("adv_20")) == _fingerprint(run("user_adv"))


@pytest.mark.parametrize(
    ("field", "expression", "options"),
    [
        ("qty_final", "10 * (C > ma_20_avail) + 1", {}),
        ("entry_skip", "C > ma_5_avail", {}),
        ("category", "C > ma_5_avail", {}),
        ("commission", "5 * (C > ma_5_avail)", _COMMISSION),
    ],
)
def test_realtest_avail_helper_used_only_in_one_field_matches_the_anchored_run(
    field, expression, options
):
    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB", "CCC"), seed=7)
    helper = re.search(r"\w+_avail", expression).group(0)
    extra = {field: expression}
    if field == "category":
        extra["max_same_cat"] = 1

    def run(entry_setup, **fields):
        strategy = pt.AdvancedStrategy(
            name="s",
            side="long",
            entry_setup=entry_setup,
            exit_rule="BarsHeld >= 3",
            max_positions=2,
            qty_type="percent",
            quantity=0.3,
            **fields,
        )
        return run_backtest(
            strategy, df, 10_000.0, {"full_rt_compatibility": True, **options}
        )

    plain = run("C > O")
    only = run("C > O", **extra)
    anchored = run(f"(C > O) | ({helper} > 1e9)", **extra)

    assert _fingerprint(only) == _fingerprint(anchored)
    assert _fingerprint(only) != _fingerprint(plain), f"{field} had no effect"


@pytest.mark.parametrize(
    ("field", "expression", "options"),
    [
        ("commission", "1 + SelectedToday", _COMMISSION),
        ("category", "SelectionRank", {}),
        ("qty_round", "1 + SelectedToday", {}),
        ("price_round", "0.01 + 0.01 * SelectedToday", {}),
    ],
)
def test_selector_alias_is_bound_in_every_expression_field(field, expression, options):
    df = _make_intraday_selector_frame()
    spec = _selector_spec(strategy_name="alias_fields", strategy_index=0)
    strategy = _selector_strategy("AliasFields", selector_spec=spec)
    setattr(strategy, field, expression)

    assert field in strategy_selector_dependency_metadata(strategy)["alias_fields"]
    result = run_backtest(strategy, df, options={"timeframe": "5m", **options})
    assert result["selector_scope_id"] == spec.scope_id


@pytest.mark.parametrize(
    ("field", "template", "options"),
    [
        ("commission", "1e-6 * {name}", _COMMISSION),
        ("slippage", "1e-9 * {name}", {}),
        ("category", "{name} > 5e5", {}),
    ],
)
def test_strategy_var_named_like_a_session_feature_is_used_on_daily_data(
    field, template, options
):
    # The compiler substitutes vars in these fields; the var must not request session features.
    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB"), seed=7)

    def run(name):
        extra = {"max_same_cat": 1} if field == "category" else {}
        strategy = _session_strategy("C > O", **{field: template.format(name=name)}, **extra)
        # A next-open fill's Slippage reads completed bars only (P7-L M1).
        strategy.vars = {name: "V[1] * C[1]" if field == "slippage" else "V * C"}
        return run_backtest(strategy, df, options=dict(options))

    assert _fingerprint(run("adv_20")) == _fingerprint(run("user_adv"))


@pytest.mark.parametrize(("field", "text"), [("price_round", ".01"), ("qty_round", "1.")])
def test_numeric_text_rounding_step_is_not_parsed_as_an_expression(field, text):
    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB", "CCC"), seed=7)

    def run(value):
        strategy = pt.AdvancedStrategy(
            name="s",
            side="long",
            entry_setup="C > O",
            entry_limit="C * 0.99",
            exit_rule="bars_held >= 2",
            max_positions=2,
            qty_type="shares",
            quantity=7,
            **{field: value},
        )
        return run_backtest(strategy, df, options={})

    assert _fingerprint(run(text)) == _fingerprint(run(float(text)))


def test_library_item_named_like_a_required_helper_is_not_required():
    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB", "CCC"), seed=7)
    strategy = pt.AdvancedStrategy(
        name="s",
        side="long",
        entry_setup="C > O",
        exit_rule="bars_held >= 2",
        max_positions=2,
        qty_type="percent",
        quantity=0.3,
        qty_final="10 * (1 + up_day)",
    )
    result = run_backtest(
        strategy,
        df,
        options={
            "full_rt_compatibility": True,
            "strict_exceptions": True,
            "library": {"up_day": "C > O"},
        },
    )

    assert result["trades"]
    assert not result.get("build_warnings")


@pytest.mark.parametrize(
    "fields",
    [
        {"entry_score": "adv_20"},
        {"entry_skip": "adv_20 < 0"},
        {"qty_final": "1 + (adv_20 > 1e6)"},
    ],
)
def test_strategy_var_named_like_a_feature_applies_in_every_field(fields):
    # Vars substitute in every expression field, so a var named like the generated
    # adv_20 feature replaces it everywhere and no feature is read.
    df = _make_intraday_opening_frame()
    entry_setup = "SessionBarNum >= 1 & adv_20 > 5e5"
    options = {"timeframe": "5m"}

    strategy = _session_strategy(entry_setup, **fields)
    strategy.vars = {"adv_20": "V * C"}
    literal = _session_strategy(
        entry_setup.replace("adv_20", "(V * C)"),
        **{field: text.replace("adv_20", "(V * C)") for field, text in fields.items()},
    )

    assert _fingerprint(run_backtest(strategy, df, options=options)) == _fingerprint(
        run_backtest(literal, df, options=options)
    )


def test_strategy_var_named_like_a_required_helper_is_not_required():
    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB", "CCC"), seed=7)
    strategy = pt.AdvancedStrategy(
        name="s",
        side="long",
        entry_setup="C > O",
        exit_rule="bars_held >= 2",
        max_positions=2,
        qty_type="percent",
        quantity=0.3,
        commission="0.1 * up_day",
    )
    strategy.vars = {"up_day": "(C > O)"}
    result = run_backtest(
        strategy,
        df,
        options={"full_rt_compatibility": True, "strict_exceptions": True, "fee_model": "commission"},
    )

    assert result["trades"]
    assert not result.get("build_warnings")
