"""Smoke run of tools/perf_live_intraday_bench.py on a tiny book, so the offline bench does not rot (W1-2 row 2.1).
The timings themselves are not checked."""
import pytest

from tools import perf_live_intraday_bench as bench


@pytest.mark.parametrize("core", ["python", "rust"])
def test_live_bench_runs_on_a_tiny_book(core, capsys):
    assert bench.main(["--symbols=5", "--sessions=2", "--events=2", f"--core={core}"]) == 0
    out = capsys.readouterr().out
    assert "cold read" in out and "event 1 " in out and "median total" in out


def test_backtest_bench_runs_on_a_tiny_book(capsys):
    assert bench.main(["--symbols=5", "--sessions=2", "--backtest"]) == 0
    assert "core {'rust'}" in capsys.readouterr().out
