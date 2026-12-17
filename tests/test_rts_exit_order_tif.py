"""The RTS Test path carries the exit TIFs ({TIF: Day} on ExitStop and ExitLimit), as it carries the entry TIF (F2).

realtest_execution._strategy_from_dict dropped exit_stop_tif and exit_limit_tif, so an imported Day exit on a
strategy clock ran as a one-bar (bar) exit. Hourly decisions on 30-minute bars (the scheduled Day exit of
tests/test_scheduled_market_execution.py): a Day level is frozen for its session, a bar level is renewed at every
decision.
"""
from pathlib import Path

import pytest

import photontest.engine.run as run_module
from photontest.realtest_execution import run_rts
from tests.test_step_inputs import _digest

BARS = [  # time, SYNTH (O, H, L, C), LIM (O, H, L, C)
    ("2025-01-06,11:30", (101, 102, 100, 101), (101, 102, 100, 101)),
    ("2025-01-06,12:00", (100, 101, 99, 100), (100, 101, 99, 100)),
    ("2025-01-07,08:30", (100, 101, 99, 100), (100, 101, 99, 101)),
    ("2025-01-07,09:00", (120, 121, 100, 120), (105, 108, 100, 106)),
    ("2025-01-07,09:30", (115, 116, 105, 115), (106, 112, 105, 107)),
    ("2025-01-07,10:00", (115, 116, 105, 115), (107, 109, 105, 108)),
    ("2025-01-07,10:30", (100, 101, 99, 100), (108, 109, 107, 108)),
    ("2025-01-07,11:00", (100, 101, 99, 100), (108, 109, 107, 108)),
    ("2025-01-07,11:30", (95, 96, 85, 95), (108, 109, 107, 108)),
    ("2025-01-07,12:00", (95, 96, 85, 95), (108, 109, 107, 108)),
    ("2025-01-08,09:00", (120, 121, 105, 120), (108, 109, 107, 108)),
]

SCRIPT = """Import:
    DataSource: CSV
    CSVFields: Date,Time,Symbol,Open,High,Low,Close,Volume
    CSVFile: bars.csv
    BarSize: 30-Minute
    BarTimes: End

Settings:
    StartDate: 2025-01-06
    EndDate: 2025-01-08
    BarSize: 30-Minute
    AccountSize: 100000
{strategies}"""

STRATEGY = """
Strategy: {name}
    Side: Long
    BarSize: Hourly
    QtyType: Shares
    Quantity: 1
    QtyRound: 0
    PriceRound: 0
    MaxPositions: 1
    EntrySetup: Symbol = ${symbol} and C = 100
    {exit}{tif}
"""


def _script(tmp_path: Path, tif: str) -> Path:
    rows = "".join(f"{when},{sym},{o},{h},{l},{c},1000\n"
                   for when, synth, lim in BARS for sym, (o, h, l, c) in (("SYNTH", synth), ("LIM", lim)))
    (tmp_path / "bars.csv").write_text("Date,Time,Symbol,Open,High,Low,Close,Volume\n" + rows)
    strategies = "".join(STRATEGY.format(name=name, symbol=symbol, exit=exit_, tif=tif)
                         for name, symbol, exit_ in (("Stop", "SYNTH", "ExitStop: C - 10"),
                                                     ("Limit", "LIM", "ExitLimit: C + 10")))
    path = tmp_path / "control.rts"
    path.write_text(SCRIPT.format(strategies=strategies))
    return path


def _run(path, options):
    states, portfolios = [], []
    real_run = run_module.run_simulation

    def wrapper(portfolio, **kwargs):
        portfolios.append(portfolio)
        states.append(real_run(portfolio, **kwargs))
        return states[-1]

    run_module.run_simulation = wrapper
    try:
        result = run_rts(path, engine_options=options)
    finally:
        run_module.run_simulation = real_run
    trades = sorted((row["strategy_name"], str(t["entry_timestamp"]), t["entry_price"], str(t["exit_timestamp"]),
                     t["exit_price"])
                    for row in result.results if row.get("strategy_name") != "PORTFOLIO"
                    for t in row.get("trades") or [])
    return trades, states[0], portfolios[0]


# Day: the stop stays at 90 (entry decision close 100 - 10) through 2025-01-07 and fills at 11:30 (low 85); the
# limit stays at 110 and fills on the 09:30 bar (high 112). Bar: the levels renew from the 09:00 close: the stop
# (120 - 10 = 110) exits at 110 on the 09:30 bar and the strategy re-enters; the limit (106 + 10 = 116) never
# fills and the position closes at the test end.
DAY = [("Limit", "2025-01-07 08:00:00", 100.0, "2025-01-07 09:30:00", 110.0),
       ("Stop", "2025-01-07 08:00:00", 100.0, "2025-01-07 11:30:00", 90.0)]
BAR = [("Limit", "2025-01-07 08:00:00", 100.0, "2025-01-08 09:00:00", 108.0),
       ("Stop", "2025-01-07 08:00:00", 100.0, "2025-01-07 09:30:00", 110.0),
       ("Stop", "2025-01-07 11:00:00", 95.0, "2025-01-07 11:30:00", 90.0)]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_rts_day_exit_orders_rest_for_their_session(tmp_path, bar_core):
    day, state, portfolio = _run(_script(tmp_path, " {TIF: Day}"), {"core": "python", "bar_core": bar_core})
    assert [getattr(s, "exit_stop_tif") for s in portfolio.strategies] == ["day", None]
    assert [getattr(s, "exit_limit_tif") for s in portfolio.strategies] == [None, "day"]
    assert state.core_path == ("core" if bar_core == "auto" else None)
    bar, _, _ = _run(_script(tmp_path, ""), {"core": "python", "bar_core": bar_core})
    assert day == DAY
    assert bar == BAR


def test_rts_day_exit_orders_match_on_loop_and_core(tmp_path):
    path = _script(tmp_path, " {TIF: Day}")
    loop = _run(path, {"core": "python", "bar_core": "off"})
    core = _run(path, {"core": "python", "bar_core": "auto"})
    assert loop[0] == core[0]
    assert _digest(core[1]) == _digest(loop[1])
