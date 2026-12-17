"""Generate (or regenerate) the capital-sizing golden baseline fixture.

Run from the repo root at a KNOWN-GOOD commit (pre-capital-sizing HEAD):
    PYTHONPATH=$PWD <venv-python> tests/capital_sizing_golden_gen.py

The fixture freezes the economic output of a small deterministic portfolio so
tests/test_capital_sizing_core.py can prove that default options leave the
engine bit-identical. Regenerate only with explicit justification.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast

from tests.engine_fixtures import make_ohlcv

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "capital_sizing_golden_baseline.json"

ECONOMIC_FIELDS = (
    "name",
    "initial_capital",
    "final_equity",
    "equity_curve",
    "portfolio_equity_curve",
    "gross_exposure_frac",
    "long_exposure_frac",
    "short_exposure_frac",
    "net_exposure_frac",
    "trades",
    "order_history",
)


def build_scenario():
    df = make_ohlcv(n_bars=30, symbols=("AAA", "BBB", "CCC"), seed=7)
    s1 = AdvancedStrategy(
        name="s1", side="long", entry_setup="C > O", exit_rule="C < O",
        max_positions=2, qty_type="percent", quantity=0.4,
    )
    s2 = AdvancedStrategy(
        name="s2", side="long", entry_setup="C > 0", exit_rule="0",
        max_positions=1, qty_type="percent", quantity=0.3,
    )
    return [s1, s2], df


def run_scenario(options=None):
    strategies, df = build_scenario()
    opts = {"engine": "photon"}
    if options:
        opts.update(options)
    return run_backtest_advanced_fast(strategies, df, 100000.0, opts)


def economic_payload(results) -> list[dict]:
    payload = []
    for r in results:
        entry = {}
        for field in ECONOMIC_FIELDS:
            if field in r:
                entry[field] = r[field]
        payload.append(entry)
    return json.loads(json.dumps(payload, sort_keys=True, default=str))


def main() -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    payload = {
        "baseline_commit": commit,
        "results": economic_payload(run_scenario()),
    }
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(payload, sort_keys=True, indent=1, default=str))
    print(f"wrote {FIXTURE_PATH} at commit {commit}")


if __name__ == "__main__":
    main()
