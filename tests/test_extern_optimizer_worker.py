from __future__ import annotations

import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.research.optimizer import optimize
from photontest.shared_cache import SharedDataCache


def _cache() -> SharedDataCache:
    dates = pd.date_range("2026-01-02", periods=8, freq="B")
    rows = []
    for bar, date in enumerate(dates):
        for symbol, base in (("LOCAL", 10.0), ("SPY", 100.0)):
            close = base + bar
            rows.append((date, symbol, close, close, close, close, 1_000.0))
    frame = pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])
    return SharedDataCache.from_df(frame)


def _build(config: dict) -> tuple[list[AdvancedStrategy], dict]:
    strategy = AdvancedStrategy(
        name="extern-worker",
        side="long",
        symbols=["LOCAL"],
        entry_setup="Extern($SPY, C > C[1])",
        setup_score="Extern($SPY, C)",
        entry_time="this_close",
        exit_rule=f"BarsHeld >= {int(config['hold'])}",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    return [strategy], {"use_prev_bar_for_entries": False, "liquidate_on_end": True}


def test_extern_optimizer_worker_matches_serial() -> None:
    kwargs = dict(
        build=_build,
        cache=_cache(),
        param_space={"hold": [1, 2]},
        objective=lambda _metrics, result: float(result["final_equity"]),
        capture_returns=True,
        seed=17,
    )
    serial = optimize(**kwargs, n_workers=1)
    parallel = optimize(**kwargs, n_workers=2)

    assert [trial.status for trial in serial.trials] == ["ok", "ok"]
    assert [trial.config for trial in serial.trials] == [
        trial.config for trial in parallel.trials
    ]
    np.testing.assert_array_equal(
        [trial.objective for trial in serial.trials],
        [trial.objective for trial in parallel.trials],
    )
    assert [trial.returns for trial in serial.trials] == [
        trial.returns for trial in parallel.trials
    ]
