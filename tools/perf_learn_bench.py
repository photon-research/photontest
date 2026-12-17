"""Time and peak memory of Learn on a fixed synthetic stock panel (offline, no data files).

    python tools/perf_learn_bench.py [--symbols=500] [--days=2520] [--model=trees] [--budget=fast]
                                     [--cores=python,rust_only] [--repeat=1] [--json=FILE]

Runs ``photontest warmup`` once (so no run pays for compiling), then one fresh process per measurement, so each peak
memory is its own. For each core it runs the same long strategy without Learn (the baseline: the strategy reads a
plain formula under the same name), then with one Learn item (target FwdRet(5), four features, the default monthly
refits and window; ``--budget normal`` or ``thorough`` searches, ``--model ladder`` with a budget searches the
ladder) three times through the fit store: cold (empty store), warm (every fit stored), and after
``store.clean()`` (cold again). The store is a temporary folder (``PHOTONTEST_LEARN_STORE``), deleted at the end.
Each child builds the seeded random-walk panel, runs once and reports:

- the wall and CPU seconds of the run (CPU time counts every thread of the process);
- the wall and CPU seconds of the Learn step itself (``photontest.learn.prepass.run_learn``), its refits, the learner
  fits it actually ran (none when every fit came from the store) and a digest of its forecasts;
- the trade count, a digest of the sorted trade records (symbol, entry and exit bar, entry and exit price, quantity)
  and final equity;
- the process's peak resident memory (``ru_maxrss``) after building the panel and after the run.

Prints the machine (host name, processor, logical cores, load), the library versions, OMP_NUM_THREADS and
RAYON_NUM_THREADS, then one line per run and the warm Learn step time of each core. ``--json FILE`` also writes
everything as JSON. It exits 1 when any two Learn runs (cores and store states) differ in forecasts or trades, or the
baseline runs differ in trades.
"""
from __future__ import annotations

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time

FEATURES = ["(C - L) / (H - L)", "RSI(C, 2)", "ROC(C, 5)", "C / MA(C, 50) - 1"]
BASELINE = "50 - RSI(C, 2)"   # the no-Learn run reads this formula as "Pred"
STRATEGY = dict(
    name="LearnBench", side="long", entry_setup="Pred > 0 and C > MA(C, 200)",
    exit_rule="Pred < 0 or bars_held >= 10", setup_score="Pred",
    max_positions=20, qty_type="percent", quantity=0.05,
)
OPTIONS = {"shared_cash": True, "use_prev_bar_for_entries": True, "price_on_market": "open",
           "fee_model": "commission", "commission_fixed": 0.0, "slippage_bps": 1.0, "qty_round_mode": "floor",
           "qty_round_step": 1.0, "qty_min": 1.0}


def panel(symbols: int, days: int):
    """The seeded daily panel of tools/perf_formula_bench.py."""
    import numpy as np
    import pandas as pd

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


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # KiB on Linux


def child(core: str, learn: bool, symbols: int, days: int, model: str, budget: str = "fast") -> dict:
    """One measured run in this (fresh) process."""
    import hashlib
    import warnings

    import numpy as np

    import photontest as pt
    from photontest.learn import learners
    import photontest.learn.prepass as prepass

    data = panel(symbols, days)
    peak_panel = _peak_mb()
    step: dict = {}
    original = prepass.run_learn

    def timed_run_learn(*args, **kwargs):
        wall, cpu = time.perf_counter(), time.process_time()
        outputs, block, notes = original(*args, **kwargs)
        step["wall"] = time.perf_counter() - wall
        step["cpu"] = time.process_time() - cpu
        step["fits"] = [item["fits"] for item in block["items"]]
        step["digest"] = hashlib.sha256(b"".join(np.ascontiguousarray(values).tobytes()
                                                 for values in outputs.values())).hexdigest()[:16]
        return outputs, block, notes

    prepass.run_learn = timed_run_learn
    fits = []
    real_fit = learners.fit

    def counted_fit(*args, **kwargs):
        fits.append(1)
        return real_fit(*args, **kwargs)

    learners.fit = counted_fit
    options = {**OPTIONS, "core": core}
    if learn:
        options["learn"] = [pt.Learn("FwdRet(5)", FEATURES, alias="Pred", model=None if model == "ladder" else model,
                                     budget=budget)]
    else:
        options["library"] = {"Pred": BASELINE}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wall, cpu = time.perf_counter(), time.process_time()
        result = pt.run_backtest_advanced_fast(pt.AdvancedStrategy(**STRATEGY), data, 1_000_000.0, options)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    rows = result if isinstance(result, list) else [result]
    trades = sorted(json.dumps([str(trade["symbol"]), str(trade["entry_date"]), str(trade["exit_date"]),
                                trade["entry_price"], trade["exit_price"], trade["shares"]])
                    for row in rows for trade in row.get("trades") or ())
    return {
        "core": core, "learn": learn, "core_path": rows[0].get("core_path") or core, "wall_s": wall, "cpu_s": cpu,
        "learn_wall_s": step.get("wall"), "learn_cpu_s": step.get("cpu"), "fits": step.get("fits"),
        "learner_fits": len(fits), "forecast_digest": step.get("digest"), "trades": len(trades),
        "trade_digest": hashlib.sha256("\n".join(trades).encode()).hexdigest()[:16],
        "final_equity": rows[0].get("final_equity"), "peak_rss_after_panel_mb": peak_panel,
        "peak_rss_mb": _peak_mb(),
    }


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _processor() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def machine() -> dict:
    from photontest.engine.setup_scheduler import setup_scheduler

    return {
        "host": platform.node(), "processor": _processor(), "logical_cpus": os.cpu_count(),
        "platform": platform.platform(), "python": platform.python_version(),
        "load_average": [round(value, 2) for value in os.getloadavg()],
        "setup_workers": setup_scheduler(None).workers,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS"),
        "versions": {name: _version(name) for name in ("photontest", "numpy", "pandas", "lightgbm")},
    }


def _line(run: dict) -> str:
    what = f"learn {run['store']:<11}" if run["learn"] else f"{'baseline':<17}"
    text = (f"{run['core']:<10} {what} core_path {run['core_path']}: wall {run['wall_s']:.1f} s, "
            f"cpu {run['cpu_s']:.1f} s, peak RSS {run['peak_rss_mb']:.0f} MB "
            f"(after the panel {run['peak_rss_after_panel_mb']:.0f} MB), "
            f"trades {run['trades']} ({run['trade_digest']})")
    if run["learn"]:
        text += (f"; Learn step wall {run['learn_wall_s']:.1f} s, cpu {run['learn_cpu_s']:.1f} s, fits {run['fits']}, "
                 f"learner fits run {run['learner_fits']}, forecasts {run['forecast_digest']}")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", type=int, default=500)
    ap.add_argument("--days", type=int, default=2520)
    ap.add_argument("--model", default="trees", choices=["trees", "ridge", "ladder"])
    ap.add_argument("--budget", default="fast", choices=["fast", "normal", "thorough"])
    ap.add_argument("--cores", default="python,rust_only")
    ap.add_argument("--repeat", type=int, default=1, help="baseline and warm runs per core, each a fresh process")
    ap.add_argument("--json", metavar="FILE", help="also write the results as JSON")
    ap.add_argument("--child", nargs=2, metavar=("CORE", "KIND"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        print(json.dumps(child(a.child[0], a.child[1] == "learn", a.symbols, a.days, a.model, a.budget)))
        return 0

    warmup = Path(sys.executable).with_name("photontest")
    subprocess.run([str(warmup), "warmup"], check=True, stdout=subprocess.DEVNULL)
    folder = tempfile.mkdtemp(prefix="perf-learn-store-")
    os.environ["PHOTONTEST_LEARN_STORE"] = folder   # the children inherit it
    from photontest.learn import store

    model = "" if a.model == "ladder" else f", model = {a.model}"
    budget = "" if a.budget == "fast" else f", budget = {a.budget}"
    info = {"machine": machine(), "symbols": a.symbols, "days": a.days, "model": a.model, "budget": a.budget,
            "learn": f"Learn(target = FwdRet(5), features = [{', '.join(FEATURES)}]{model}{budget})", "runs": []}
    print(json.dumps(info["machine"]))
    print(f"{a.symbols} symbols x {a.days} days; {info['learn']}, default retrain and window")

    def measure(core: str, kind: str, state: str | None = None) -> dict:
        done = subprocess.run([sys.executable, __file__, "--child", core, kind, "--symbols", str(a.symbols),
                               "--days", str(a.days), "--model", a.model, "--budget", a.budget],
                              check=True, capture_output=True, text=True)
        run = {**json.loads(done.stdout.strip().splitlines()[-1]), "store": state}
        info["runs"].append(run)
        print(_line(run), flush=True)
        return run

    warm_lines = []
    try:
        for core in a.cores.split(","):
            for _ in range(max(1, a.repeat)):
                measure(core, "baseline")
            store.clean()
            cold = measure(core, "learn", "cold")
            warm = [measure(core, "learn", "warm") for _ in range(max(1, a.repeat))]
            store.clean()
            measure(core, "learn", "after clean")
            warm_lines.append(f"{core}: warm Learn step {min(run['learn_wall_s'] for run in warm):.2f} s wall "
                              f"(cold {cold['learn_wall_s']:.1f} s), learner fits run when warm "
                              f"{max(run['learner_fits'] for run in warm)}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    for line in warm_lines:
        print(line)

    def same(key: str, learn: bool) -> bool:
        return len({run[key] for run in info["runs"] if run["learn"] == learn}) == 1

    forecasts = same("forecast_digest", True)
    trades = same("trade_digest", True) and same("trade_digest", False)
    print(f"forecasts the same in every Learn run (cores, cold, warm, after clean): {forecasts}; trades the same: "
          f"{trades}")
    if a.json:
        Path(a.json).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return 0 if forecasts and trades else 1


if __name__ == "__main__":
    raise SystemExit(main())
