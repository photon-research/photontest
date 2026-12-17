import dataclasses

from photontest.advanced_strategy import AdvancedStrategy


def _make_base_strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="BaseStrategy",
        side="long",
        entry_setup="C > MA_20",
        exit_rule="C < MA_20",
        entry_limit="C * 0.99",
        exit_limit="fill_price * 1.05",
        entry_stop=None,
        exit_stop=None,
        max_positions=5,
        qty_type="percent",
        quantity=0.25,
        slippage="0.0015 * fill_price",
        indicators=["ma", "rsi"],
    )


def test_from_base_inherits_and_overrides():
    base = _make_base_strategy()
    derived = AdvancedStrategy.from_base(
        base,
        name="DerivedStrategy",
        entry_setup="C > MA_50",
    )

    # Name and entry_setup overridden
    assert derived.name == "DerivedStrategy"
    assert derived.entry_setup == "C > MA_50"

    # Core configuration inherited from base
    assert derived.exit_rule == base.exit_rule
    assert derived.entry_limit == base.entry_limit
    assert derived.exit_limit == base.exit_limit
    assert derived.max_positions == base.max_positions
    assert derived.qty_type == base.qty_type
    assert derived.quantity == base.quantity
    assert derived.slippage == base.slippage
    assert derived.indicators == base.indicators


def test_apply_using_inherits_only_missing_fields():
    base = _make_base_strategy()

    # New strategy with some fields explicitly set, others left empty/None
    # Start with a mostly empty strategy; required fields must satisfy validation
    s2 = AdvancedStrategy(
        name="PartialDerived",
        side="long",
        entry_setup="C > MA_10",  # explicit override
        exit_rule=None,           # to be inherited
        entry_limit="",           # empty string -> inherit
        exit_limit=None,          # inherit
        max_positions=1,          # minimal valid value, will be preserved
        qty_type="percent",
        quantity=0.1,             # explicit override
        slippage=None,            # inherit
        indicators=[],            # inherit
    )

    s2.apply_using(base)

    # Explicit fields preserved
    assert s2.entry_setup == "C > MA_10"
    assert s2.max_positions == 1
    assert s2.quantity == 0.1

    # Missing/empty fields inherited from base
    assert s2.exit_rule == base.exit_rule
    assert s2.entry_limit == base.entry_limit
    assert s2.exit_limit == base.exit_limit
    assert s2.slippage == base.slippage
    assert s2.indicators == base.indicators
