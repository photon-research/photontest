"""Real Photon V3 serial/process-pool identity gates for Phase O."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.metrics.calculator import MetricsCalculator
from photontest.research.optimizer import _grid_configs, _select_portfolio_result, optimize
from photontest.shared_cache import SharedDataCache


def _cache():
    dates = pd.date_range("2024-01-01", periods=64, freq="D")
    rows = []
    for symbol_index, symbol in enumerate(("AAA", "BBB")):
        offset = symbol_index * 12.0
        for i, date in enumerate(dates):
            close = 100.0 + offset + i * 0.8 + (i % 5) * 0.1
            rows.append((date, symbol, close - 0.2, close + 0.5,
                         close - 0.5, close, 1000.0 + symbol_index))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
    return SharedDataCache.from_df(frame.set_index(["date", "symbol"]))


def _build(cfg):
    # Every shape selects a structurally different AST for both strategies; the
    # options also vary per cell so a worker must not retain compiled state from
    # its previous trial.
    if cfg["shape"] == "trend":
        entry_a = "C > MA(C, 3)"
        entry_b = "C > MA(C, 5)"
    else:
        entry_a = "C < MA(C, 2)"
        entry_b = "C < MA(C, 4)"
    profile = int(cfg["profile"])
    hold = 3 + profile
    quantity = float(cfg["quantity"])
    strategy_a = AdvancedStrategy(
        name="phase_o_long",
        side="long",
        entry_setup=entry_a,
        exit_rule=f"bars_held >= {hold}",
        max_positions=1,
        qty_type="percent",
        quantity=quantity,
    )
    strategy_b = AdvancedStrategy(
        name="phase_o_short",
        side="short",
        entry_setup=entry_b,
        exit_rule=f"bars_held >= {hold + 1}",
        max_positions=1,
        qty_type="percent",
        quantity=quantity / 2.0,
    )
    return [strategy_a, strategy_b], {
        "liquidate_on_end": profile == 0,
        "fee_model": "commission",  # L2: commission_fixed is refused under price_impact (it was ignored)
        "commission_fixed": float(profile),
        "slippage_bps": float(profile * 2),
    }


def test_real_v3_serial_run_backtest_equals_optimizer_process_pool_per_cell():
    cache = _cache()
    param_space = {
        "quantity": [0.2, 0.5, 0.8],
        "shape": ["trend", "mean_reversion"],
        "profile": [0, 1],
    }
    configs = _grid_configs(param_space)
    expected = []
    for config in configs:
        strategies, options = _build(config)
        port = _select_portfolio_result(
            run_backtest(strategies, cache, 100_000.0, options=options)
        )
        expected.append({
            "final_equity": port["final_equity"],
            "trades": port.get("trades") or [],
            "metrics": MetricsCalculator(port).calculate_all(),
        })

    result = optimize(
        _build,
        cache,
        param_space,
        objective=lambda metrics, port: port.get("final_equity"),
        method="grid",
        n_workers=2,
        max_trials=len(configs),
    )

    assert result.n_trials == len(expected)
    assert len({tuple(sorted(trial.config.items())) for trial in result.trials}) == len(configs)
    for trial, serial, config in zip(result.trials, expected, configs):
        assert trial.config == config
        assert trial.status == "ok"
        assert trial.final_equity == serial["final_equity"]
        assert trial.trades == serial["trades"]
        # Trade statistics without a sample are NaN (783a1c3d); NaN equals NaN here.
        assert pd.Series(trial.metrics).equals(pd.Series(serial["metrics"]))


def test_optimizer_import_does_not_preload_v3_engine() -> None:
    probe = "import sys; import photontest.research.optimizer; print('photontest.engine.run' in sys.modules)"
    completed = subprocess.run([sys.executable, "-c", probe], check=True, capture_output=True, text=True)
    assert completed.stdout.strip() == "False"


def test_spawn_child_pins_numeric_libraries_before_research_import() -> None:
    """Inspect the child process after bootstrap, not merely initializer source order."""
    probe = (
        "import pickle; from photontest_bootstrap import initialize_optimizer_worker; "
        "initialize_optimizer_worker(pickle.dumps(None)); "
        "import json, os, numba; "
        "print(json.dumps({'env': {k: os.environ.get(k) for k in "
        "('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', "
        "'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}, "
        "'numba_threads': numba.get_num_threads()}))"
    )
    child_env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        child_env[name] = "32"
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=child_env,
    )
    state = json.loads(completed.stdout.strip().splitlines()[-1])
    assert state["numba_threads"] == 1
    assert set(state["env"].values()) == {"1"}


def test_real_spawn_pool_from_cli_entrypoint_inherits_pins() -> None:
    """The parent CLI import must not initialize a worker with hostile settings."""
    probe = """
import json
import os

from photontest.research import cli
from photontest.research.optimizer import run_independent_batch


def main():
    states = run_independent_batch(
        [cli._environment_fingerprint, cli._environment_fingerprint],
        workers=2,
    )
    print(json.dumps({
        "states": states,
        "parent_env": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
    }))


if __name__ == "__main__":
    main()
"""
    child_env = os.environ.copy()
    numeric_names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    for name in numeric_names:
        child_env[name] = "32"
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        env=child_env,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["parent_env"] == {name: "32" for name in numeric_names}
    assert len(payload["states"]) == 2
    for state in payload["states"]:
        policy = state["numeric_thread_policy"]
        assert set(policy["environment"].values()) == {"1"}
        assert policy["numba_threads"] == 1
        assert all(
            row["num_threads"] == 1
            for row in policy["threadpools"]
            if "num_threads" in row
        )
