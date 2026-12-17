from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import run_backtest as managed_run
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.engine.run import run_backtest
from photontest.rts_import import import_rts


@pytest.mark.parametrize("path", ["direct", "managed"])
@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("authored, cap", [("12", 12), ("round(10 * max_positions_multiplier, 0)", 8)])
def test_flat_native_controls_use_the_authored_cap(tmp_path, monkeypatch, path, bar_core, authored, cap):
    script = tmp_path / "cap.rts"
    script.write_text(f"""Library:
    max_positions_multiplier: 0.8
Strategy: Probe
    Side: Long
    EntrySetup: 1
    ExitRule: BarsHeld = 1
    QtyType: Shares
    Quantity: 1
    MaxPositions: {authored}
    MaxPerTurn: 99
""")
    cfg, notes = import_rts(script)
    assert not [note for note in notes if note.level == "error"]
    assert cfg["strategies"][0]["max_positions"] == cap
    dates = pd.date_range("2026-01-01", periods=3)
    symbols = [f"AAA{i:02}" for i in range(12)]
    frame = pd.DataFrame(
        {"O": 100.0, "H": 100.0, "L": 100.0, "C": 100.0, "V": 1000.0},
        index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]),
    )
    options = {
        "bar_core": bar_core, "liquidate_on_end": True,
        "library": {"max_positions_multiplier": 0.8},
        "instrument_metadata_by_symbol": {s: {"price_currency": "USD", "point_value": 1.0} for s in symbols},
    }
    import photontest.engine.run as run_module
    real_simulation = run_module.run_simulation
    paths = []

    def capture(portfolio, **kwargs):
        state = real_simulation(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", capture)
    if path == "direct":
        result = run_backtest([AdvancedStrategy(
            name="Probe", side="long", entry_setup="1", exit_rule="BarsHeld = 1",
            qty_type="shares", quantity=1, max_positions=cap,
        )], frame, 100_000.0, options)
        trades = result["trades"]
    else:
        cfg["engine_options"] = options
        portfolio = PortfolioConfig.from_dict(cfg)
        spec = RunSpec("Probe", "synthetic", str(dates[0].date()), str(dates[-1].date()),
                       engine_options=dict(options, use_portfolio_config=True))
        trades = managed_run(spec, frame, portfolio_config=portfolio)["trades"]
    assert paths == (["core"] if bar_core == "auto" else [None])
    assert len(trades) == 2 * cap
    assert all(float(trade["shares"]) == 1.0 for trade in trades)


@pytest.mark.parametrize("value", [True, False])
def test_removed_multiplier_option_names_the_replacement(value):
    from photontest.engine.options import validate_photon_options
    with pytest.raises(ValueError, match="write the multiplication into MaxPositions"):
        validate_photon_options({"apply_global_max_positions_multiplier": value})
