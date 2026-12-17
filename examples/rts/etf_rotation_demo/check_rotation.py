"""Check the monthly choices with pandas and audit the exported trading costs."""

import pandas as pd

from fetch_data import DATA, RANKED, WARMUP
from run_demo import RESULTS


def read_trades(key):
    return pd.read_csv(RESULTS / key / "trades.csv", parse_dates=["entry_time", "exit_time"])


def check_months(bars, trades, delay=0, show_sample=False):
    close = bars["C"].unstack("symbol")[list(RANKED)].dropna()
    momentum = sum(close.pct_change(n, fill_method=None) for n in (21, 63, 126, 252)) / 4
    month_ends = momentum.groupby(momentum.index.to_period("M")).tail(1).iloc[:-1]
    sleeve = trades[trades["strategy"].isin(["Rotation", "Reserve"])]
    checked = 0
    showed_reserve = False
    for signal_date, scores in month_ends.iterrows():
        signal = close.index.get_loc(signal_date)
        fill_bar = signal + 1 + delay
        if signal < WARMUP or fill_bar >= len(close):
            continue
        fill_date = close.index[fill_bar]
        leaders = scores.sort_values(ascending=False, kind="stable").head(3)
        expected = set(leaders[leaders > 0].index)
        if (leaders <= 0).any():
            expected.add("BIL")

        fills = sleeve.loc[sleeve["entry_time"].eq(fill_date), "symbol"]
        # EOD trades opened on the last session still had a valid entry.
        still_held = sleeve.loc[
            (sleeve["entry_time"] < fill_date) & (sleeve["exit_time"] > fill_date), "symbol"
        ]
        if set(fills) != expected or fills.duplicated().any() or not still_held.empty:
            raise AssertionError(f"{signal_date.date()} -> {fill_date.date()}: expected {sorted(expected)}; "
                                 f"bought {list(fills)}; still held {list(still_held)}")

        reserve_sample = "BIL" in expected and not showed_reserve
        if show_sample and (checked == 0 or reserve_sample):
            ranking = ", ".join(f"{symbol} {score:.2%}" for symbol, score in leaders.items())
            held = ", ".join(symbol if score > 0 else "BIL" for symbol, score in leaders.items())
            print(f"{signal_date.date()} leaders: {ranking}; {fill_date.date()} held {held}.")
            showed_reserve |= reserve_sample
        checked += 1
    print(f"PASS: {checked} month-end picks (fill delay {delay} bar).")


def check_costs(bars, trades, multiple=1, show_samples=False):
    open_timed = trades["strategy"].isin(["Rotation", "Reserve"])
    entry = pd.MultiIndex.from_frame(trades[["entry_time", "symbol"]], names=["date", "symbol"])
    exit_ = pd.MultiIndex.from_frame(trades[["exit_time", "symbol"]], names=["date", "symbol"])
    raw_entry = bars.loc[entry, "O"].where(open_timed.to_numpy(), bars.loc[entry, "C"]).to_numpy()
    raw_exit = bars.loc[exit_, "O"].where(
        (open_timed & trades["exit_reason"].ne("eod")).to_numpy(), bars.loc[exit_, "C"]
    ).to_numpy()
    expected_bps = 2 * multiple
    entry_bps = (trades["entry_price"] / raw_entry - 1) * 10_000
    exit_bps = (1 - trades["exit_price"] / raw_exit) * 10_000
    expected_commission = trades["quantity"].mul(0.005).clip(lower=1) * 2 * multiple
    # The engine rounds each commission to cents and prepared prices use float32.
    if not ((entry_bps - expected_bps).abs().le(0.005).all()
            and (exit_bps - expected_bps).abs().le(0.005).all()
            and (trades["commission"] - expected_commission).abs().le(0.010001).all()):
        bad = trades.loc[
            (entry_bps - expected_bps).abs().gt(0.005)
            | (exit_bps - expected_bps).abs().gt(0.005)
            | (trades["commission"] - expected_commission).abs().gt(0.010001)
        ]
        raise AssertionError(f"Unexpected costs:\n{bad.head()}")
    print(f"PASS: {len(trades)} trades with {expected_bps} bp slippage per fill and {multiple}x commission.")

    if show_samples:
        for sleeve in ("Rotation", "Dip"):
            rows = trades[trades["strategy"].eq(sleeve)]
            if rows.empty:
                print(f"{sleeve}: zero trades.")
                continue
            row = rows.iloc[0]
            print(f"{sleeve} {row.symbol}, {row.entry_time.date()} to {row.exit_time.date()}, "
                  f"{row.quantity:.0f} shares: raw {raw_entry[row.name]:.5f} / {raw_exit[row.name]:.5f}, "
                  f"fills {row.entry_price:.5f} / {row.exit_price:.5f}; "
                  f"${row.commission:.2f} commission, {entry_bps[row.name]:.2f} / {exit_bps[row.name]:.2f} bp slippage.")


def main():
    bars = pd.read_parquet(DATA)
    for key in ("rotation", "dip", "combined", "double_cost", "delayed", "spy"):
        print(key)
        trades = read_trades(key)
        if key in {"rotation", "combined", "double_cost", "delayed"}:
            check_months(bars, trades, delay=int(key == "delayed"), show_sample=key == "rotation")
        check_costs(bars, trades, multiple=2 if key == "double_cost" else 1, show_samples=key == "combined")


if __name__ == "__main__":
    main()
