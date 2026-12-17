"""The f_score_* controls select +10 ahead of NaN/Inf and -10."""
import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.engine.run import run_backtest
from photontest.rts_import import import_rts


@pytest.mark.parametrize("field", ["SetupScore", "EntryScore"])
@pytest.mark.parametrize("value", ["NaN", "Inf", "(S.Positions-S.Positions)/(S.Positions-S.Positions)",
                                   "(S.Positions+1)/(S.Positions-S.Positions)"])
def test_native_nonfinite_score_does_not_beat_positive_score(tmp_path, field, value):
    source = tmp_path / "scores.rts"
    cap = "MaxSetups" if field == "SetupScore" else "MaxEntries"
    source.write_text(f"""Strategy: Probe
    EntrySetup: BarNum = 1
    EntryTime: NextOpen
    ExitRule: False
    QtyType: Shares
    Quantity: 10
    QtyRound: 0
    MaxPositions: 3
    {cap}: 1
    {field}: IF(C=100,{value},IF(C=110,10,-10))
""")
    raw, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    config = PortfolioConfig.from_dict(raw)
    index = pd.MultiIndex.from_product([pd.date_range("2024-09-03", periods=4),
                                       ["AAA", "BBB", "CCC"]], names=["date", "symbol"])
    frame = pd.DataFrame({field: [100., 110., 120.] * 4 for field in ("O", "H", "L", "C")}, index=index)
    frame["V"] = 1000.
    if field == "SetupScore" and "S.Positions" in value:
        # Native accepts this context; Photon clearly refuses this runtime field.
        with pytest.raises(ValueError, match="setup_score does not support runtime identifiers: PosCount"):
            run_backtest(build_advanced_strategies_from_config(config), frame, 10000., config.engine_options)
        return
    result = run_backtest(build_advanced_strategies_from_config(config), frame, 10000.,
                         {**config.engine_options, "liquidate_on_end": True,
                          "time_index_guard": "off", "bar_core": "auto"})
    assert [trade["symbol"] for trade in result["trades"]] == ["BBB"]
