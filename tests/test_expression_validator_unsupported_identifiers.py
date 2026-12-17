from photontest.app_services.services.expression_validator import validate_expression


def test_validator_accepts_trailing_high_alias():
    r = validate_expression("C < trailing_high")
    assert r.valid is True
    assert not any("Unsupported identifier 'trailing_high'" in w.message for w in r.warnings)


def test_validator_accepts_phase2_base_position_state_names():
    r = validate_expression("position_shares > 0 & is_exit == 0")
    assert r.valid is True
    assert not any("Unsupported identifier 'position_shares'" in w.message for w in r.warnings)
    assert not any("Unsupported identifier 'is_exit'" in w.message for w in r.warnings)


def test_validator_flags_fill_price_outside_its_field_contract():
    r = validate_expression("fill_price > 0", field_name="quantity_expr")
    assert r.valid is True
    assert any("not available in quantity_expr" in w.message for w in r.warnings)


def test_validator_accepts_allocator_runtime_identifiers_when_field_allows_them():
    r = validate_expression("NetExp > 0.5 & PendingCount >= 0", field_name="setup_skip")
    assert r.valid is True
    assert not r.warnings


def test_validator_accepts_audited_s_alias_allocator_identifiers():
    r = validate_expression("S.NetExp > 0.5 & S.Pending >= 0", field_name="setup_skip")
    assert r.valid is True
    assert not r.warnings


def test_validator_accepts_strategy_runtime_aliases_in_exit_fields():
    r = validate_expression("S.M2M >= S.DDDlr & S.MFE >= S.MAE & S.DDBars >= 0 & S.DDPct >= 0", field_name="exit_rule")
    assert r.valid is True
    assert not r.warnings


def test_validator_rejects_strategy_runtime_aliases_outside_exit_fields():
    r = validate_expression("S.M2M > 0", field_name="entry_setup")
    assert r.valid is True
    assert any("not available in entry_setup" in w.message for w in r.warnings)


def test_validator_accepts_strategy_bar_period_aliases_in_runtime_fields():
    r = validate_expression("S.BPY >= 252 & S.BPW > 4", field_name="setup_skip")
    assert r.valid is True
    assert not r.warnings


def test_validator_accepts_strategy_entry_exit_count_aliases_in_runtime_fields():
    r = validate_expression("S.Entries >= 0 & S.Exits >= 0", field_name="setup_skip")
    assert r.valid is True
    assert not r.warnings


def test_validator_accepts_strategy_win_loss_aliases_in_runtime_fields():
    r = validate_expression("S.Wins >= 0 & S.Losses >= 0 & S.WinPct >= 0 & S.LossPct >= 0", field_name="setup_skip")
    assert r.valid is True
    assert not r.warnings


def test_validator_accepts_strategy_alloc_weighted_win_loss_aliases_in_runtime_fields():
    r = validate_expression("S.WinPctAlloc >= 0 & S.LossPctAlloc >= 0", field_name="setup_skip")
    assert r.valid is True
    assert not r.warnings


def test_validator_accepts_unrealized_runtime_identifiers_in_exit_fields():
    r = validate_expression("unrealized_pnl < 0 | unrealized_pct <= -0.05", field_name="exit_rule")
    assert r.valid is True
    assert not r.warnings


def test_validator_accepts_runtime_aggregate_helpers_in_supported_fields():
    r = validate_expression(
        "PositionSum(position_shares * (C > fill_price)) > 0 & SetupSum(C > 100) >= 0",
        field_name="setup_skip",
    )
    assert r.valid is True
    assert not any("Unknown function 'PositionSum'" in w.message for w in r.warnings)
    assert not any("Unknown function 'SetupSum'" in w.message for w in r.warnings)


def test_validator_flags_unrealized_runtime_identifiers_outside_exit_fields():
    r = validate_expression("unrealized_pnl < 0", field_name="quantity_expr")
    assert r.valid is True
    assert any("not available in quantity_expr" in w.message for w in r.warnings)


def test_validator_accepts_entry_setup_extern_strategy_gate_without_equals_error():
    r = validate_expression("Extern(@shorts, Shares = 0) & C > C[1]", field_name="entry_setup")
    assert not r.errors
    assert not any("Unknown identifier 'Shares'" in w.message for w in r.warnings)


def test_validator_accepts_strategy_gate_in_promoted_live_fields():
    r = validate_expression("Extern(@shorts, Shares = 0)", field_name="exit_rule", live_safe=True)
    assert r.valid is True
    assert not r.warnings


def test_validator_flags_strategy_gate_in_unpromoted_live_fields():
    r = validate_expression("Extern(@shorts, Shares = 0)", field_name="setup_score")
    assert any("gating is not supported in setup_score" in w.message for w in r.warnings)


def test_validator_accepts_narrow_dependency_marker_in_quantity_expr():
    r = validate_expression("Extern(s0) * 1", field_name="quantity_expr")
    assert not r.errors
    assert not any("dependency markers are not supported" in w.message for w in r.warnings)


def test_validator_accepts_dependency_marker_in_live_price_fields():
    for field_name in ("entry_limit", "entry_stop", "exit_limit", "exit_stop", "limit_extra"):
        r = validate_expression("Extern(s0) * 1", field_name=field_name, live_safe=True)
        assert not r.errors
        assert not any("dependency markers are not supported" in w.message for w in r.warnings)


def test_validator_accepts_symbol_extern_in_promoted_live_fields():
    for field_name, expression in (
        ("entry_setup", "Extern(BTCUSDT, C > MA(C, 50))"),
        ("setup_skip", "Extern(BTCUSDT, C > MA(C, 50))"),
        ("setup_score", "Extern(BTCUSDT, C > MA(C, 50)) * 1"),
        ("quantity_expr", "Extern(BTCUSDT, C > MA(C, 50)) * 1"),
        ("entry_limit", "Extern(BTCUSDT, C) * 0.99"),
        ("entry_stop", "Extern(\"BTCUSDT\", C) * 1.01"),
        ("exit_rule", "Extern(BTCUSDT, C > MA(C, 50))"),
        ("exit_limit", "Extern(BTCUSDT, C) * 1.02"),
        ("exit_stop", "Extern(BTCUSDT, C) * 0.98"),
    ):
        r = validate_expression(expression, field_name=field_name)
        assert r.valid is True
        assert not any("library/preprocessing feature" in w.message for w in r.warnings)


def test_validator_flags_outer_position_state_inside_symbol_extern():
    for runtime_name in ("bars_held", "fill_price", "S.M2M"):
        result = validate_expression(
            f"Extern(BTCUSDT, {runtime_name} > 0)",
            field_name="exit_rule", live_safe=True,
        )

        assert result.valid is True
        assert any("referenced-symbol market-data snapshot" in warning.message for warning in result.warnings)


def test_validator_keeps_outer_position_state_outside_symbol_extern():
    result = validate_expression(
        "Extern(BTCUSDT, C > C[1]) & bars_held > 0 & fill_price > 0",
        field_name="exit_rule",
    )

    assert result.valid is True
    assert not any("referenced-symbol market-data snapshot" in warning.message for warning in result.warnings)


def test_validator_does_not_treat_quoted_extern_text_as_runtime_state():
    result = validate_expression(
        'Extern(BTCUSDT, ta.sma(C, length=20, label="fill_price"))',
        field_name="exit_rule",
    )

    assert not any("referenced-symbol market-data snapshot" in warning.message for warning in result.warnings)


def test_validator_flags_unpromoted_crypto_symbol_runtime_state_extern():
    for expression in (
        'Extern("BTC/USDT", S.M2M > 0)',
        'Extern("BTC/USDT:USDT", S.M2M > 0)',
    ):
        result = validate_expression(expression, field_name="entry_setup", live_safe=True)
        assert result.valid is True
        assert any("Extern" in warning.message or "not available in entry_setup" in warning.message for warning in result.warnings)


def test_validator_flags_unpromoted_crypto_strategy_state_extern_reads():
    for expression in (
        'Extern(@leader, FillPrice > 0)',
        'Extern(@leader, BarsHeld > 0)',
    ):
        result = validate_expression(expression, field_name="exit_rule", live_safe=True)
        assert result.valid is True
        assert any("Extern" in warning.message or "not supported" in warning.message for warning in result.warnings)


def test_validator_accepts_barsleft_session_calendar_family():
    r = validate_expression("BarsLeft <= 1 & SessionBarNum >= 1 & EndOfDay >= 0", field_name="exit_rule")
    assert r.valid is True
    assert not r.warnings
