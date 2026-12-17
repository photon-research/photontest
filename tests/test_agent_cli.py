from __future__ import annotations

from types import SimpleNamespace

import pytest

from photontest_agent.__main__ import cmd_run


@pytest.mark.parametrize(
    ("entry_signal_matches", "expected_guidance"),
    [
        (0, "probe_signals"),
        (4, "capacity and fill conditions"),
    ],
)
def test_run_result_explains_zero_trades(
    entry_signal_matches: int,
    expected_guidance: str,
    capsys: pytest.CaptureFixture[str],
):
    class Session:
        def run_backtest_and_wait(self, **_kwargs):
            return {
                "status": "completed",
                "metrics": {"Trades": 0},
                "entry_signal_matches": entry_signal_matches,
                "error": None,
            }

    args = SimpleNamespace(
        portfolio_name="Offline",
        data_source="demo_etf",
        start_date="2024-01-01",
        end_date="2024-02-01",
        capital=10_000.0,
    )

    with pytest.raises(SystemExit, match="0"):
        cmd_run(args, Session())

    assert expected_guidance in capsys.readouterr().out
