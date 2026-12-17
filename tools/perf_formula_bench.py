"""Speed check of the Rust formula engine on a fixed synthetic stock panel (offline, no data files).

    python tools/perf_formula_bench.py [--symbols=2000] [--days=3000] [--repeat=15]

Builds a seeded random-walk daily panel, runs one formula-heavy long strategy with the Rust core
(core="rust_only") once to warm up and then --repeat times, and prints the wall and CPU seconds of each
run, their medians, and a digest of the results (trades, equity, warnings, metrics). Two builds of the
Rust core give the same digest when they give the same results, so this compares speed and checks
results in one go. Writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import warnings

import numpy as np
import pandas as pd

import photontest as pt
import photon_rust_core


def panel(symbols: int, days: int) -> pd.DataFrame:
    rng = np.random.default_rng(20261203)
    dates = pd.bdate_range("2012-01-02", periods=days)
    steps = rng.normal(0.0003, 0.02, size=(days, symbols))
    close = 20.0 * np.exp(np.cumsum(steps, axis=0)) * rng.uniform(0.5, 5.0, size=symbols)
    spread = np.abs(rng.normal(0.0, 0.01, size=(days, symbols)))
    frame = pd.DataFrame({
        "O": (close * (1 + rng.normal(0.0, 0.005, size=(days, symbols)))).ravel(),
        "H": (close * (1 + spread)).ravel(),
        "L": (close * (1 - spread)).ravel(),
        "C": close.ravel(),
        "V": rng.integers(10_000, 5_000_000, size=(days, symbols)).astype(float).ravel(),
    }, index=pd.MultiIndex.from_product([dates, [f"S{i:04d}" for i in range(symbols)]], names=["date", "symbol"]))
    frame["H"] = frame[["O", "H", "C"]].max(axis=1)
    frame["L"] = frame[["O", "L", "C"]].min(axis=1)
    return frame


STRATEGY = dict(
    name="PerfFormulas", side="long",
    # many binary operators with a literal on one side: the work step 11a changes
    entry_setup=("(C > 5) and (V * C > 1000000) and (RSI(C, 3) < 20) and (C > MA(C, 200) * 1.0)"
                 " and (ATR(10) / C > 0.005) and ((H - L) / C < 0.2) and (C / MA(C, 20) - 1 < -0.03)"),
    entry_limit="C - 0.75 * ATR(10)",
    exit_rule="bars_held >= 3 or C > MA(C, 5) * 1.0 or C < 0.9 * MA(C, 20)",
    setup_score="ATR(10) / C * 100 + (50 - RSI(C, 3)) / 100",
    max_positions=10, max_setups=10, qty_type="percent", quantity=0.10,
)
OPTIONS = {"core": "rust_only", "shared_cash": True, "use_prev_bar_for_entries": True,
           "price_on_market": "open", "fee_model": "commission", "commission_fixed": 0.0,
           "slippage_bps": 1.0, "qty_round_mode": "floor", "qty_round_step": 1.0, "qty_min": 1.0}


def canon(v):
    if isinstance(v, dict):
        return {str(k): canon(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [canon(x) for x in v]
    if isinstance(v, np.ndarray):
        return [canon(x) for x in v.tolist()]
    if isinstance(v, pd.DataFrame):
        return canon(v.to_dict("split"))
    if isinstance(v, (np.floating, float)):
        return repr(float(v))
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    return repr(v)


def run(data: pd.DataFrame) -> tuple[float, float, str, int]:
    keep = ("trades", "equity_curve", "engine_warnings", "warnings", "metrics", "bar_dates", "exposure_curve")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wall, cpu = time.perf_counter(), time.process_time()
        res = pt.run_backtest_advanced_fast(pt.AdvancedStrategy(**STRATEGY), data, 1_000_000.0, OPTIONS)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    rows = res if isinstance(res, list) else [res]
    paths = {r.get("core_path") for r in rows}
    if paths != {"rust"}:
        raise SystemExit(f"not the Rust core: {paths}")
    parts = [[{k: r.get(k) for k in keep if k in r} for r in rows],
             sorted({f"{w.category.__name__}: {w.message}" for w in caught})]
    digest = hashlib.sha256(json.dumps(canon(parts), sort_keys=True).encode()).hexdigest()[:16]
    return wall, cpu, digest, sum(len(r.get("trades") or []) for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=2000)
    ap.add_argument("--days", type=int, default=3000)
    ap.add_argument("--repeat", type=int, default=15)
    a = ap.parse_args()
    print(f"rust core {getattr(photon_rust_core, 'SOURCE_DIGEST', '?')}, {a.symbols} symbols x {a.days} days")
    data = panel(a.symbols, a.days)
    _, _, first, trades = run(data)
    print(f"warmup done: digest {first}, {trades} trades")
    walls, cpus = [], []
    for i in range(a.repeat):
        wall, cpu, digest, _ = run(data)
        if digest != first:
            print(f"RESULT DIFFERS in run {i + 1}: {digest} vs {first}")
            return 1
        walls.append(wall)
        cpus.append(cpu)
        print(f"run {i + 1}: wall {wall:.3f} s, cpu {cpu:.3f} s")
    print(f"median wall {statistics.median(walls):.3f} s, median cpu {statistics.median(cpus):.3f} s, "
          f"min wall {min(walls):.3f} s")
    print(f"RESULT digest {first}, trades {trades}, runs {a.repeat}, all the same")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
