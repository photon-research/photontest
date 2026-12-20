"""Time and peak memory of a weights book (``photontest.tree``) on a seeded synthetic panel (offline, no data files).

    python tools/bench_weight_book.py [--symbols=500] [--years=10] [--leaves=4] [--step-years=2] [--trackers]
                                      [--backtest] [--json=FILE]

The book: ``--leaves`` textbook leaves (moving-average trend, short-term reversal, breakout, low volatility), each in
its own node, the slots taking turns (close_to_close, day, overnight); close-to-close nodes carry a vol_target; the
book adds a hedge on the first symbol and an interval cap. It measures, in this process:

- ``fold``: the column function over the full history (every output);
- ``checks``: the provider run with its look-ahead checks (all outputs computed once, then the reruns), minus nothing:
  the time a run spends on the column;
- ``step``: the fold over the last ``--step-years`` of history (what a live step recomputes);
- ``backtest`` (with ``--backtest``): the sleeve (``pt.weights``) under ``core="rust_only"``: column providers
  (fold and checks again, in the run) and the engine together; with ``--trackers`` also one tracker per node;
- the peak resident memory (``ru_maxrss``) after each stage.

Prints one line per stage; ``--json FILE`` also writes them as JSON. Measures only; it never fails on a number.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def panel(symbols: int, days: int):
    """Seeded daily random-walk bars, (date, symbol) MultiIndex."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(20261218)
    dates = pd.bdate_range("2010-01-04", periods=days)
    close = 20.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, size=(days, symbols)), axis=0))
    close *= rng.uniform(0.5, 5.0, size=symbols)
    gap = 1 + rng.normal(0.0, 0.004, size=(days, symbols))
    spread = np.abs(rng.normal(0.0, 0.01, size=(days, symbols)))
    open_ = close * gap
    frame = pd.DataFrame({
        "O": open_.ravel(), "H": (np.maximum(open_, close) * (1 + spread)).ravel(),
        "L": (np.minimum(open_, close) * (1 - spread)).ravel(), "C": close.ravel(),
        "V": rng.integers(100_000, 5_000_000, size=(days, symbols)).astype(float).ravel(),
    }, index=pd.MultiIndex.from_product([dates, [f"S{i:04d}" for i in range(symbols)]], names=["date", "symbol"]))
    return frame


# Textbook leaves: pure functions of bars, wide weights on decision rows.

def trend(bars, lookback=100):
    up = bars.C > bars.C.rolling(lookback, min_periods=lookback // 2).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)


def reversal(bars, lookback=5, top=20):
    move = bars.C / bars.C.shift(lookback) - 1
    low = move.rank(axis=1) <= top
    return low.astype(float) / top


def breakout(bars, lookback=50):
    high = bars.C >= bars.C.rolling(lookback, min_periods=lookback).max()
    return high.astype(float).div(high.sum(axis=1).clip(lower=1), axis=0)


def low_vol(bars, lookback=60, top=50):
    vol = (bars.C / bars.C.shift(1) - 1).rolling(lookback, min_periods=lookback).std()
    calm = vol.rank(axis=1) <= top
    return calm.astype(float) / top


LEAVES = ((trend, 100), (reversal, 5), (breakout, 50), (low_vol, 60))
SLOTS = ("close_to_close", "day", "overnight")


def build_book(leaves: int):
    from photontest import tree as t

    nodes = []
    for i in range(leaves):
        fn, lookback = LEAVES[i % len(LEAVES)]
        slot = SLOTS[i % len(SLOTS)]
        overlays = [t.vol_target(0.10, lookback=60)] if slot == "close_to_close" else []
        nodes.append(t.node(f"n{i}", t.leaf(fn, warmup=lookback, lookback=lookback), slot=slot,
                            weight=1.0 / leaves, overlays=overlays))
    return t.book(*nodes, event_overlays=[t.hedge("S0000", lookback=60), t.interval_cap(overnight=1.0, day=1.5)])


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _bars(frame):
    wide = {key: frame[key].unstack("symbol") for key in ("O", "H", "L", "C", "V")}
    return SimpleNamespace(**wide), wide


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--symbols", type=int, default=500)
    parser.add_argument("--years", type=float, default=10.0)
    parser.add_argument("--leaves", type=int, default=4)
    parser.add_argument("--step-years", type=float, default=2.0)
    parser.add_argument("--trackers", action="store_true", help="also read every node output (trackers)")
    parser.add_argument("--backtest", action="store_true", help="run the sleeve under rust_only")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    import numpy as np

    from photontest import tree as t
    from photontest.feature_providers import (
        compute_feature_providers,
        load_feature_providers,
        normalize_feature_provider_specs,
    )

    days = int(round(args.years * 252))
    rows: list[dict] = []

    def stage(name: str, seconds: float, **extra) -> None:
        row = {"stage": name, "seconds": round(seconds, 3), "peak_mb": round(_peak_mb(), 1), **extra}
        rows.append(row)
        print(f"{name:9s} {seconds:9.3f} s   peak {row['peak_mb']:9.1f} MB   {extra or ''}", flush=True)

    print(f"host {platform.node()}  cpus {os.cpu_count()}  load {os.getloadavg()[0]:.1f}  "
          f"symbols {args.symbols}  days {days}  leaves {args.leaves}", flush=True)
    start = time.perf_counter()
    frame = panel(args.symbols, days)
    bars, wide = _bars(frame)
    stage("panel", time.perf_counter() - start)

    book = build_book(args.leaves)
    fn = t.column(book)
    start = time.perf_counter()
    outputs = fn(bars)
    stage("fold", time.perf_counter() - start, outputs=len(outputs))

    # The provider path with its look-ahead checks: the module must be importable and trusted.
    module = sys.modules[__name__]
    module.BOOK = fn
    name = __name__ if __name__ != "__main__" else "tools.bench_weight_book"
    sys.modules.setdefault(name, module)
    os.environ["PHOTONTEST_TRUSTED_COLUMN_MODULES"] = name
    from photontest.columns import Column

    reads = ["book_open", "book_close"] + ([f"n{i}_{e}" for i in range(args.leaves) for e in ("open", "close")]
                                          if args.trackers else [])
    specs = [Column(f"{name}:BOOK", out=out, alias=f"W_{out}") for out in reads]
    cache = SimpleNamespace(all_dates=wide["C"].index, symbols=list(wide["C"].columns))
    mats = {key: np.ascontiguousarray(value.to_numpy(dtype=float)) for key, value in wide.items()}
    loaded = load_feature_providers(normalize_feature_provider_specs({"feature_providers": specs}),
                                    engine_mode="backtest")
    start = time.perf_counter()
    compute_feature_providers(loaded, cache, mats, engine_mode="backtest", options={})
    stage("checks", time.perf_counter() - start, columns=len(specs))

    step_rows = int(round(args.step_years * 252))
    recent = SimpleNamespace(**{key: value.iloc[-step_rows:] for key, value in wide.items()})
    start = time.perf_counter()
    fn(recent)
    stage("step", time.perf_counter() - start, rows=step_rows)

    if args.backtest:
        import photontest as pt

        strategies, columns = pt.weights("Book", f"{name}:BOOK", trackers=args.trackers)
        start = time.perf_counter()
        result = pt.run_backtest_advanced_fast(strategies, frame, initial_capital=1_000_000,
                                               options={"core": "rust_only", "feature_providers": columns})
        seconds = time.perf_counter() - start
        results = result if isinstance(result, list) else [result]
        fills = sum(len((item.get("target") or {}).get("external_fills") or []) for item in results
                    if item.get("strategy_name") == "Book")
        stage("backtest", seconds, core=results[0].get("core_path"), fills=fills)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"symbols": args.symbols, "days": days, "leaves": args.leaves, "stages": rows}, handle,
                      indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
