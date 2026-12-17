"""Run the ETF demo one backtest at a time and write its comparison chart."""

from contextlib import contextmanager
from hashlib import file_digest
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

from fetch_data import DATA, HERE, WARMUP, fetch_data

RESULTS = HERE / "results"
CLI = Path(sys.executable).parent / ("photontest.exe" if os.name == "nt" else "photontest")
VARIANTS = [
    ("rotation", "Rotation", "rotation.rts", {}),
    ("dip", "Dip alone", "rotation_dip.rts", {"RotationOn": 0}),
    ("combined", "Rotation + dip", "rotation_dip.rts", {}),
    ("double_cost", "Rotation + dip, 2x costs", "rotation_dip.rts", {"CostMultiple": 2}),
    ("delayed", "Rotation + dip, 1 bar later", "rotation_dip.rts", {"FillDelay": 1}),
    ("spy", "SPY buy and hold", "spy.rts", {}),
]


@contextmanager
def variant_script(name, parameters):
    if not parameters:
        yield HERE / name
        return

    # The CLI does not take parameter overrides. Keep the example scripts intact.
    with TemporaryDirectory(dir=RESULTS) as tmp:
        folder = Path(tmp)
        for script in HERE.glob("*.rts"):
            source = script.read_text(encoding="utf-8")
            if script.name == "demo_settings.rts":
                source = source.replace("DataFile: etf_demo_data.parquet", "DataFile: ../../etf_demo_data.parquet")
                for key, value in parameters.items():
                    source = re.sub(rf"(?m)^(    {key}: ).*$", rf"\g<1>{value}", source)
            (folder / script.name).write_text(source, encoding="utf-8")
        yield folder / name


def backtest(key, script, parameters):
    folder = RESULTS / key
    with variant_script(script, parameters) as path:
        cli = subprocess.run(
            [str(CLI), "-test", str(path), "--core", "rust_only", "--output", str(folder), "--json"],
            cwd=HERE, capture_output=True, text=True,
            env={**os.environ, "RAYON_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
    if cli.returncode != 0:
        raise RuntimeError(f"{key} failed.\n{cli.stdout}{cli.stderr}")
    report = json.loads(cli.stdout)
    if report["core_path"] != "rust":
        raise RuntimeError(f"{key} did not run on the Rust core")
    (folder / "run.json").write_text(cli.stdout, encoding="utf-8")
    equity = pd.read_csv(folder / "equity.csv", parse_dates=["time"], index_col="time")["equity"]
    trades = pd.read_csv(folder / "trades.csv", parse_dates=["entry_time", "exit_time"])
    return equity, trades


def window_stats(equity, trades, start):
    first = equity.index.searchsorted(start)
    window = equity.iloc[first - 1:]  # Keep the prior close as the starting value.
    years = (window.index[-1] - window.index[0]).days / 365.25
    daily = window.pct_change().dropna()
    cagr = (window.iloc[-1] / window.iloc[0]) ** (1 / years) - 1
    sharpe = daily.mean() / daily.std() * 252**0.5
    max_dd = (1 - window / window.cummax()).max()
    trades_per_year = trades["exit_time"].ge(equity.index[first]).sum() / years
    return f"{cagr:.2%} / {sharpe:.2f} / {max_dd:.2%} / {trades_per_year:.1f}"


def save_chart(combined, spy, start):
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache" / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for series, name, color in [(combined, "Rotation + dip", "#187a75"), (spy, "SPY", "#355daf")]:
        first = series.index.searchsorted(start)
        series = series.iloc[first - 1:]
        ax.plot(series.index, 100 * series / series.iloc[0], label=name, color=color, linewidth=1.6)
    ax.set(title="Growth of $100 after trading and borrowing costs", ylabel="Account value (log scale)", yscale="log")
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.savefig(RESULTS / "equity.png", dpi=160)
    plt.close(fig)


def main():
    started = perf_counter()
    if not DATA.exists():
        fetch_data()
    panel = pd.read_parquet(DATA, columns=["C"])
    dates = panel.xs("SPY", level="symbol").index
    start = dates[WARMUP]
    print(f"ETF data: {dates[0].date()} to {dates[-1].date()}; first test date {start.date()}.", flush=True)
    with DATA.open("rb") as file:
        print(f"Data SHA-256: {file_digest(file, 'sha256').hexdigest()}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    backtests_started = perf_counter()
    runs = {key: backtest(key, script, parameters) for key, _, script, parameters in VARIANTS}
    elapsed = perf_counter() - backtests_started
    print("\nCAGR / Sharpe / MaxDD / trades per year")
    print("| Variant | Full | 2018+ | 2025+ |")
    print("| --- | --- | --- | --- |")
    for key, label, _, _ in VARIANTS:
        equity, trades = runs[key]
        cells = [window_stats(equity, trades, date) for date in (start, "2018-01-01", "2025-01-01")]
        print(f"| {label} | {' | '.join(cells)} |")

    save_chart(runs["combined"][0], runs["spy"][0], start)
    print(f"\nBacktests (Rust): {elapsed:.1f} s. Total: {perf_counter() - started:.1f} s.")
    print(f"Chart: {RESULTS / 'equity.png'}")


if __name__ == "__main__":
    main()
