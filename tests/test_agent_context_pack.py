from photontest_agent.context_pack import get_compact_context, get_full_context


def test_context_pack_mentions_supported_indicators_and_position_vars():
    compact = get_compact_context()
    full = get_full_context()
    assert "HHV(H,252)" in compact
    assert "MA(V,30)" in compact
    assert "fill_price" in compact
    assert "high_since_entry" in full
    assert "trailing_high" in full
    assert "Market fills on next bar" in compact
    assert "gap_aware_exits" not in full  # removed: exits are always gap-aware
    assert "positionsum(" in full
    assert "#rank" in full
    assert "#rank(-MA(V*C,30)) <= 50" in full
    assert "use_library_data_block" in full
    assert "use_legacy_helpers" not in full
    assert "(C > MA(20)) & (RSI(14) < 30)" in compact
    assert "analysis_start" in full
    assert "flexdata_universe" in full
    assert "sp500" in full



