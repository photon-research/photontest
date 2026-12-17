from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.dsl_field_contract import (
    FIELD_CONTRACTS,
    PUBLIC_FIELD_ORDER,
    RUNTIME_IDENTIFIER_DESCRIPTIONS,
    find_unsupported_runtime_identifiers,
)
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.app_services.services.expression_validator import validate_expression


def _mats(d: int = 4, n: int = 1) -> dict[str, np.ndarray]:
    price = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    return {
        "O": price.copy(),
        "H": price.copy(),
        "L": price.copy(),
        "C": price.copy(),
        "entry": entry,
        "is_in_universe": np.ones((d, n), dtype=bool),
    }


def _strategy(**overrides):
    base = {
        "name": "s",
        "side": "long",
        "max_positions": 1,
        "qty_type": "shares",
        "quantity": 1.0,
        "entry_setup": "entry",
        "setup_score": "1",
        "exit_rule": "bars_held >= 2",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_field_contract_covers_required_public_fields():
    required = {
        "entry_setup",
        "daily_setup",
        "setup_score",
        "entry_limit",
        "entry_stop",
        "exit_rule",
        "exit_stop",
        "exit_limit",
        "max_setups",
        "quantity_expr",
        "slippage",
        "setup_skip",
    }
    assert required.issubset(FIELD_CONTRACTS)
    assert required.issubset(set(PUBLIC_FIELD_ORDER))
    for field_name in required:
        contract = FIELD_CONTRACTS[field_name]
        assert contract.evaluation_basis
        assert contract.placeholder_semantics


def test_published_matrix_lists_required_fields():
    doc_path = Path(__file__).resolve().parents[1] / "docs/reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md"
    text = doc_path.read_text(encoding="utf-8")
    for field_name in (
        "entry_setup",
        "setup_score",
        "entry_limit",
        "entry_stop",
        "exit_rule",
        "exit_stop",
        "exit_limit",
        "max_setups",
        "quantity_expr",
        "slippage",
        "setup_skip",
    ):
        assert f"`{field_name}`" in text


def test_published_matrix_lists_all_code_authority_runtime_identifiers():
    doc_path = Path(__file__).resolve().parents[1] / "docs/reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md"
    text = doc_path.read_text(encoding="utf-8")
    for identifier in sorted(RUNTIME_IDENTIFIER_DESCRIPTIONS):
        assert f"`{identifier}`" in text


def test_published_matrix_lists_runtime_aggregate_helpers():
    doc_path = Path(__file__).resolve().parents[1] / "docs/reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md"
    text = doc_path.read_text(encoding="utf-8")
    for helper_name in (
        "PositionSum(expr)",
        "SetupSum(expr)",
        "TradeStatAvg",
        "TradeStatMin",
        "TradeStatMax",
        "TradeStatSum",
    ):
        assert f"`{helper_name}`" in text


def _first_legal_field(identifier: str) -> str:
    for field_name, contract in FIELD_CONTRACTS.items():
        if identifier in contract.allowed_runtime_identifiers:
            return field_name
    raise AssertionError(f"No legal field found for runtime identifier {identifier}")


@pytest.mark.parametrize("identifier", sorted(RUNTIME_IDENTIFIER_DESCRIPTIONS))
def test_validator_accepts_each_runtime_identifier_in_one_legal_field(identifier: str):
    field_name = _first_legal_field(identifier)
    result = validate_expression(f"{identifier} >= 0", field_name=field_name)
    assert result.valid is True
    assert not result.warnings


def test_side_is_available_in_commission_sizing_and_authored_futures_contexts():
    with_side = {"commission", "quantity_expr", "qty_final", "futures_margin", "roll_cost", "reduce"}
    assert all("side" in FIELD_CONTRACTS[name].allowed_runtime_identifiers for name in with_side)
    assert all(
        "side" not in contract.allowed_runtime_identifiers
        for name, contract in FIELD_CONTRACTS.items()
        if name not in with_side
    )
    assert validate_expression("Side * fill_value", field_name="commission").valid
    assert any(
        "not available in slippage" in warning.message
        for warning in validate_expression("Side > 0", field_name="slippage").warnings
    )
    assert not find_unsupported_runtime_identifiers(
        "PositionSum(Side < 0, Symbol)", "setup_skip"
    )
    assert find_unsupported_runtime_identifiers("Side < 0", "setup_skip") == ["side"]


def test_compiler_rejects_fill_price_in_entry_limit():
    with pytest.raises(ValueError, match="entry_limit does not support runtime identifiers: fill_price"):
        compile_portfolio([_strategy(entry_limit="fill_price * 1.01")], _mats(), options={}, initial_capital=100_000.0)


def test_compiler_rejects_bars_held_in_quantity_expr():
    with pytest.raises(ValueError, match="quantity_expr does not support runtime identifiers: bars_held"):
        compile_portfolio([_strategy(quantity_expr="bars_held + 1")], _mats(), options={}, initial_capital=100_000.0)


def test_compiler_allows_allocator_runtime_identifiers_in_setup_skip_and_max_setups():
    portfolio = compile_portfolio(
        [
            _strategy(
                setup_skip="NetExp > 0.5",
                max_setups="1 + (PendingCount > 0)",
            )
        ],
        _mats(),
        options={},
        initial_capital=100_000.0,
    )
    compiled = portfolio.strategies[0]
    assert compiled.setup_skip_ast is not None
    assert compiled.max_setups_ast is not None


def test_compiler_allows_audited_s_alias_subset_in_allocator_fields():
    portfolio = compile_portfolio(
        [
            _strategy(
                setup_skip="S.NetExp > 0.5 | S.Pending >= 0",
                max_setups="1 + (S.Positions >= 0)",
                quantity_expr="S.Equity / C",
            )
        ],
        _mats(),
        options={},
        initial_capital=100_000.0,
    )
    compiled = portfolio.strategies[0]
    assert compiled.setup_skip_ast is not None
    assert compiled.max_setups_ast is not None
    assert compiled.quantity_ast is not None


def test_compiler_allows_position_runtime_identifiers_inside_positionsum_in_allocator_fields():
    portfolio = compile_portfolio(
        [
            _strategy(
                quantity_expr="1 + PositionSum(position_shares * (C > fill_price))",
                setup_skip="PositionSum(position_shares * (C - fill_price)) > 0",
            )
        ],
        _mats(d=3, n=2),
        options={},
        initial_capital=100_000.0,
    )
    compiled = portfolio.strategies[0]
    assert compiled.quantity_ast is None
    assert compiled.quantity_fallback_ast is not None
    assert compiled.setup_skip_ast is None
    assert compiled.setup_skip_fallback_ast is not None


def test_compiler_rejects_trade_history_runtime_identifier_in_slippage():
    with pytest.raises(ValueError, match="slippage does not support runtime identifiers: t_profit"):
        compile_portfolio([_strategy(slippage="t_profit")], _mats(), options={}, initial_capital=100_000.0)


def test_validator_flags_field_misuse_for_runtime_identifier():
    result = validate_expression("fill_price > 0", field_name="quantity_expr")
    assert result.valid is True
    assert any("not available in quantity_expr" in warning.message for warning in result.warnings)


def test_validator_accepts_field_legal_allocator_identifier():
    result = validate_expression("NetExp > 0.5 & PendingCount >= 0", field_name="setup_skip")
    assert result.valid is True
    assert not result.warnings


def test_validator_accepts_audited_s_alias_subset_in_matching_fields():
    result = validate_expression("S.Equity > 0 & S.Positions >= 0", field_name="exit_rule")
    assert result.valid is True
    assert not result.warnings


def test_validator_accepts_strategy_state_alias_subset_in_exit_fields():
    result = validate_expression("S.M2M >= S.DDDlr & S.MFE >= S.MAE & S.DDBars >= 0 & S.DDPct >= 0", field_name="exit_rule")
    assert result.valid is True
    assert not result.warnings


def test_compiler_allows_strategy_state_alias_subset_in_exit_fields():
    portfolio = compile_portfolio(
        [_strategy(exit_rule="S.M2M >= S.DDDlr & S.MFE >= S.MAE & S.DDBars >= 0 & S.DDPct >= 0")],
        _mats(),
        options={},
        initial_capital=100_000.0,
    )
    compiled = portfolio.strategies[0]
    assert compiled.exit_rule_ast is not None


def test_compiler_allows_strategy_bar_period_aliases_in_runtime_fields():
    portfolio = compile_portfolio(
        [_strategy(setup_skip="S.BPY >= 252", quantity_expr="S.BPM")],
        _mats(),
        options={},
        initial_capital=100_000.0,
    )
    compiled = portfolio.strategies[0]
    assert compiled.setup_skip_ast is not None
    assert compiled.quantity_ast is not None


def test_compiler_allows_strategy_entry_exit_count_aliases_in_runtime_fields():
    portfolio = compile_portfolio(
        [_strategy(setup_skip="S.Entries >= 0", exit_rule="S.Exits >= 0")],
        _mats(),
        options={},
        initial_capital=100_000.0,
    )
    compiled = portfolio.strategies[0]
    assert compiled.setup_skip_ast is not None
    assert compiled.exit_rule_ast is not None


def test_compiler_allows_strategy_win_loss_aliases_in_runtime_fields():
    portfolio = compile_portfolio(
        [_strategy(setup_skip="S.Wins >= 0 & S.WinPct >= 0", exit_rule="S.Losses >= 0 & S.LossPct >= 0")],
        _mats(),
        options={},
        initial_capital=100_000.0,
    )
    compiled = portfolio.strategies[0]
    assert compiled.setup_skip_ast is not None
    assert compiled.exit_rule_ast is not None


def test_validator_rejects_s_alias_where_underlying_runtime_field_is_illegal():
    result = validate_expression("S.Positions > 0", field_name="entry_setup")
    assert result.valid is True
    assert any("not available in entry_setup" in warning.message for warning in result.warnings)


def _exit_qty_mats(d: int = 30) -> dict[str, np.ndarray]:
    c = np.full((d, 1), 100.0)
    return {"O": c.copy(), "H": c + 1.0, "L": c - 1.0, "C": c.copy(), "V": np.full((d, 1), 1e6),
            "is_in_universe": np.ones((d, 1), dtype=bool), "entry": np.ones((d, 1), dtype=bool)}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize(
    ("field", "formula", "name"),
    [
        ("exit_qty", "Shares", "fill_shares"),
        ("exit_qty", "Shares * 0.5", "fill_shares"),
        ("exit_qty", "FillValue", "fill_value"),
        ("exit_qty", "Side", "side"),
        ("exit_qty", "Shares * (RTExits >= 0)", "fill_shares"),  # the RealTest-runtime-name path
        ("exit_stop_qty", "Shares", "fill_shares"),
        ("exit_limit_qty", "FillValue", "fill_value"),
        ("entry_skip", "BarsHeld > 100", "bars_held"),  # read 0: never skipped, on the loop and the core
        # OrderNetExp outside SetupSkip: no field but SetupSkip is evaluated in its allocation pass; with working
        # orders each read 0 on the loop (the core handed all but commission to the loop, and read 0 there too)
        ("entry_skip", "OrderNetExp != 0", "OrderNetExp"),
        ("quantity_expr", "IIF(OrderNetExp != 0, 1, 5)", "OrderNetExp"),
        ("qty_final", "IIF(OrderNetExp != 0, 1, Shares)", "OrderNetExp"),
        ("exit_rule", "BarsHeld >= 2 or OrderNetExp != 0", "OrderNetExp"),
        ("entry_score", "C + 1000 * OrderNetExp", "OrderNetExp"),
        ("strategy_score", "1000 * OrderNetExp", "OrderNetExp"),
        ("exit_stop", "FillPrice * IIF(OrderNetExp != 0, 0.999, 0.5)", "OrderNetExp"),
        ("exit_limit", "FillPrice * IIF(OrderNetExp != 0, 1.001, 2)", "OrderNetExp"),
        ("max_setups", "IIF(OrderNetExp != 0, 0, 4)", "OrderNetExp"),
        ("exit_qty", "IIF(order_net_exp != 0, 0.5, 1)", "OrderNetExp"),
        ("slippage", "IIF(OrderNetExp != 0, 0.05, 0)", "OrderNetExp"),
        ("commission", "IIF(OrderNetExp != 0, 100, 0)", "OrderNetExp"),
        ("entry_score", "FillValue + 1", "fill_value"),
    ],
)
def test_exit_qty_formula_reading_a_name_the_contract_forbids_is_refused(bar_core, field, formula, name):
    # Shares/FillValue/Side have no value on the exit-quantity path, so ExitQty read 0 and
    # e.g. exit_qty="Shares" never exited by the rule (1 trade instead of 8) in both engines.
    strategy = _strategy(**{"exit_rule": "BarsHeld >= 2", "quantity": 10.0, "exit_stop": "50", "exit_limit": "200",
                            field: formula})
    with pytest.raises(ValueError, match=f"{field} does not support runtime identifiers: {name}"):
        portfolio = compile_portfolio([strategy], _exit_qty_mats(), options={}, initial_capital=1e6)
        run_simulation(portfolio, selector_mode="realtest", options={"bar_core": bar_core})


@pytest.mark.parametrize(
    ("field", "formula", "name"),
    [
        ("qty_final", "BarsHeld + 5", "bars_held"),
        ("strategy_score", "FillValue + 1", "fill_value"),
        ("entry_skip", "BarsHeld > 100", "bars_held"),
        ("entry_skip", "Shares > 0", "fill_shares"),
        ("entry_skip", "Side > 0", "side"),
        ("entry_skip", "S.DDPct > 0.1", "StrategyDrawdownPct"),
        ("entry_skip", "Extern(@other, BarsHeld) > 3", "bars_held"),  # the scope has no BarsHeld either
        ("entry_skip", "OrderSum(1) >= 0 and order_net_exp != 0", "OrderNetExp"),  # the AST family (loop only)
        ("entry_score", "FillValue + 1", "fill_value"),
        ("entry_score", "StrategyEquity + C", "StrategyEquity"),
    ],
)
def test_other_fields_refuse_a_name_their_contract_forbids(field, formula, name):
    with pytest.raises(ValueError, match=f"{field} does not support runtime identifiers: {name}"):
        compile_portfolio([_strategy(**{field: formula})], _exit_qty_mats(), options={}, initial_capital=1e6)


@pytest.mark.parametrize("formula", [
    "Extern(@other, Shares) > 0",  # another strategy's live position: the scope's Shares, not this entry's fill
    "Extern(@combined, Shares + 0) > 5",
    "Extern(@other, position_shares) > 0",
    "Extern(@other, PosCount) + NetExp > 1",
    "PositionSum(BarsHeld > 3, 1) > 0",  # a position-scoped item
    "AccountEquity * 0.1 > OwnEquity",
])
def test_entry_skip_keeps_scoped_reads_and_its_legal_names(formula):
    other = _strategy(name="other")
    compile_portfolio([other, _strategy(name="p", entry_skip=formula)], _exit_qty_mats(), options={},
                      initial_capital=1e6)


def test_exit_qty_and_qty_final_keep_their_legal_runtime_names():
    portfolio = compile_portfolio(
        [_strategy(exit_qty="Min(1, 5 / position_shares)", qty_final="Shares + 5 * Side")],
        _exit_qty_mats(), options={}, initial_capital=1e6)
    compiled = portfolio.strategies[0]
    assert compiled.exit_qty_ast is not None and compiled.qty_final_ast is not None


@pytest.mark.parametrize("core", ["python", "rust"])
@pytest.mark.parametrize(
    ("field", "formula", "name"),
    [("exit_qty", "Shares", "fill_shares"), ("exit_stop_qty", "Side", "side"), ("qty_final", "BarsHeld + 5", "bars_held"),
     ("entry_skip", "BarsHeld == 0", "bars_held"), ("entry_skip", "Side > 0", "side"),
     ("entry_skip", "OrderNetExp > 0.1", "OrderNetExp"),
     ("entry_score", "FillValue + C", "fill_value")],
)
def test_backtest_refuses_a_forbidden_name_on_both_cores(core, field, formula, name):
    # The Rust core ran these formulas; its lowering now refuses them, so the run falls back and Python reports it.
    if core == "rust":
        pytest.importorskip("photon_rust_core")
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range("2024-01-02", periods=12)
    frame = pd.DataFrame({"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1000.0},
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="p", side="long", entry_setup="1", setup_score="1", exit_rule="BarsHeld >= 2",
                                exit_stop="1", qty_type="shares", quantity=4.0, **{field: formula})
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "rt_selection_mode": "turns",
               "shared_cash": True, "use_combined_equity": True, "realtest_cost_semantics": True,
               "fee_model": "commission", "liquidate_on_end": True, "allow_negative_free_cash": True,
               "qty_round_step": 0.0, "rt_source_lifecycle": True, "core": core}
    legal = AdvancedStrategy(name="p", side="long", entry_setup="1", setup_score="1", exit_rule="BarsHeld >= 2",
                             exit_stop="1", qty_type="shares", quantity=4.0, exit_qty="0.5")
    if core == "rust":
        assert run_backtest([legal], frame, 10_000.0, options)["core_path"] == "rust"  # the setup runs on Rust
    with pytest.raises(ValueError, match=f"{field} does not support runtime identifiers: {name}"):
        run_backtest([strategy], frame, 10_000.0, options)
