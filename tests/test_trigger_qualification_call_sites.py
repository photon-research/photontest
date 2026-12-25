from __future__ import annotations


def test_forced_eod_liquidation_bypasses_trigger_qualification(monkeypatch) -> None:
    import numpy as np

    from photontest.engine import driver
    from photontest.engine.compiler import compile_portfolio

    def _unexpected_trigger(*args, **kwargs):
        raise AssertionError("forced liquidation must bypass trigger qualification")

    monkeypatch.setattr(driver, "_price_qualifies_limit", _unexpected_trigger)
    monkeypatch.setattr(driver, "_price_qualifies_stop", _unexpected_trigger)

    prices = np.asarray([[10.0], [11.0], [12.0]], dtype=np.float64)
    entry = np.asarray([[True], [False], [False]])
    mats = {
        "O": prices,
        "H": prices,
        "L": prices,
        "C": prices,
        "is_in_universe": np.ones_like(entry),
        "entry": entry,
    }

    strategy = type(
        "_S",
        (),
        {
            "name": "forced_close",
            "side": "long",
            "max_positions": 1,
            "qty_type": "shares",
            "quantity": 1.0,
            "entry_setup": "entry",
            "setup_score": "1",
            "entry_limit": None,
            "entry_stop": None,
            "exit_rule": "0",
        },
    )()
    portfolio = compile_portfolio(
        [strategy], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0
    )
    state = driver.run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"liquidate_on_end": True},
    )
    assert state.trades[0][0]["exit_kind"] == "eod"
