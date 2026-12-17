import pytest


def test_indicator_request_collection_includes_ma_and_rsi():
    from photontest.engine.analysis import collect_indicator_requests
    from photontest.advanced_strategy import AdvancedStrategy

    strat = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="C > MA(C,20)",
        exit_rule="RSI(14) < 30",
        setup_score="ROC(20)",
        max_positions=3,
        qty_type="percent",
        quantity=0.1,
    )
    req = collect_indicator_requests(strategies=[strat], library_exprs=["#rank(MA(V*C,25))"])
    assert "ma" in req and 20 in req["ma"]
    assert "rsi" in req and 14 in req["rsi"]


def test_indicator_request_collection_includes_ta_namespace_requests():
    from photontest.engine.analysis import collect_indicator_requests
    from photontest.advanced_strategy import AdvancedStrategy

    strat = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="ta.rsi(2) > 50",
        exit_rule="",
        setup_score="ta.kc(5, 1.5).upper - C",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    req = collect_indicator_requests(strategies=[strat], library_exprs=[])
    ta_names = req.get("ta_names", set())
    assert any(name.startswith("ta__rsi__") for name in ta_names)
    assert any(name.startswith("ta__kc__") for name in ta_names)


def test_hoist_cross_sectionals_rewrites_and_returns_synthetic_map():
    from photontest.engine.analysis import hoist_cross_sectionals

    rewritten, synthetic = hoist_cross_sectionals(" #rank(ROC(20)) <= 40 ")
    assert "_xsec_" in rewritten
    assert "#rank(ROC(20))" in synthetic.values()


def test_analyze_portfolio_hoists_inline_rank_into_synthetic_library():
    from photontest.engine.analysis import analyze_portfolio
    from photontest.advanced_strategy import AdvancedStrategy

    strat = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="#rank(ROC(20)) <= 40",
        exit_rule="",
        setup_score="",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    res = analyze_portfolio(strategies=[strat], options={"library": {}})
    assert any(v.startswith("#rank(") for v in res.synthetic_library.values())
    assert "_xsec_" in res.strategies_rewritten[0].entry_setup


def test_negative_offset_rejected():
    from photontest.engine.analysis import parse_and_validate

    with pytest.raises(ValueError, match="lookahead"):
        parse_and_validate("C[-1] > C")


def test_strategy_and_library_text_is_normalized_as_photontest_source(monkeypatch):
    """The legacy helper normalization (RealTest source with function resolution) is removed."""
    from photontest.advanced_strategy import AdvancedStrategy
    import photontest.engine.analysis as analysis

    calls = []

    def _fake_normalize(expr, *, source, resolve_functions):
        calls.append({"source": source, "resolve_functions": resolve_functions})
        return expr

    monkeypatch.setattr(analysis, "normalize_expression", _fake_normalize)

    strat = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="C > 0",
        exit_rule="",
        setup_score="",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    for options in ({"library": {"x": "C"}}, {"library": {"x": "C"}, "full_rt_compatibility": True},
                    {"library": {"x": "C"}, "use_library_data_block": True}):
        calls.clear()
        analysis.analyze_portfolio(strategies=[strat], options=options)
        assert calls and all(c == {"source": "photontest", "resolve_functions": False} for c in calls)

