"""Complete Demo: SPY trend, ETF momentum rotation and a T-bill reserve.

Idea: Join two well-known public rules in one cash account: hold SPY while it is
above its moving averages, and rotate monthly into the ETFs with the strongest
positive momentum. Size every risky position to its recent volatility.
Mechanism: Three sleeves share one account. TrendSPY is a target-weight sleeve that
rebalances each session. MomentumRotation ranks nine funds at each month-end and
rebuilds its three slots. CashReserve puts the rotation budget that the slots leave
unused into BIL.
Knobs: Sleeve weights, moving-average lengths, momentum lookbacks, volatility
targets, the fund list, and the cost per fill.
Not: Investment advice, an optimized allocation, or evidence of future returns.

Rules (signals read the close of the signal session; every fill is at the next open):
1. TrendSPY, up to 40% of the account: target weight 40% times the share of SPY's
   50-, 100- and 200-day averages that the close is above, times Min(1, 15 / HVOL(20)).
   HVOL(20) is the 20-session volatility in percent per year. The target is
   recomputed each session and the difference trades at the next open.
2. MomentumRotation, 60%: on the last NYSE session of each month score each fund by
   the average of its 21-, 63-, 126- and 252-session returns, in percent. Rank all
   nine funds, BIL included. Buy each risky ETF that ranks in the top three with a
   score above zero, at 20% of the account times Min(1, 10 / HVOL(20)). At the next
   month-end sell them all and rebuild the slots at the following open.
3. CashReserve: at the same month-end BIL gets the part of the rotation's 60% that the
   slots leave unused: empty slots, BIL's own slot, and the part of each slot cut by its
   volatility cap. It is sold and rebuilt each month with the rotation.
4. Every sleeve waits until each fund has 252 prior sessions. Holdings are whole
   shares and the account never borrows. Each fill pays 0.01% (1 bp) adverse slippage
   and no commission. The final session sells all holdings.
5. Ranks and sums run over every symbol in the data: pass bars for exactly
   DEFAULT_SYMBOLS on common dates (fetch_data.py --book complete_demo).
Sources: moving-average timing, Faber (2007), https://mebfaber.com/white-papers/;
momentum ranking, Jegadeesh and Titman (1993),
https://doi.org/10.1111/j.1540-6261.1993.tb04702.x; positive-trend filter and
volatility-scaled positions, Moskowitz, Ooi and Pedersen (2012),
https://doi.org/10.1016/j.jfineco.2011.11.003; volatility-managed portfolios,
Moreira and Muir (2017), https://doi.org/10.1111/jofi.12513.
The three averages come from the Demo Long RTS book. The rotation score, fund list
and BIL reserve come from the ETF rotation demo; unlike that demo, BIL is ranked too
and can take a slot. The weights and volatility targets were picked from a small grid
of round numbers (20 variants), not optimized finely.
RTS twin: examples/rts/books/complete_demo.rts. Results: examples/rts/books/README.md.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


TREND_SYMBOL = "SPY"
ROTATION_SYMBOLS = ["SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC"]
CASH_SYMBOL = "BIL"
DEFAULT_SYMBOLS = [*ROTATION_SYMBOLS, CASH_SYMBOL]
TREND_WEIGHT = 0.40
ROTATION_WEIGHT = 0.60
SLOTS = 3

READY = "(C[252] > 0)"
MOMENTUM = "(ROC(C, 21) + ROC(C, 63) + ROC(C, 126) + ROC(C, 252)) / 4"
# Ranked over every fund in the data; on BIL's own row this is BIL's own flag.
SELECTED = f"({READY} & ({MOMENTUM} > 0) & (#rank({MOMENTUM}) <= {SLOTS}))"
SLOT_SCALE = "Min(1, 10 / HVOL(20))"
TREND_LAYERS = "((C > MA(C, 50)) + (C > MA(C, 100)) + (C > MA(C, 200))) / 3"


def strategy_specs(symbols: list[str] | None = None, *, trend_symbol: str = TREND_SYMBOL,
                   cash_symbol: str = CASH_SYMBOL, slippage_per_side: float = 0.0001) -> list[dict]:
    """Return the three sleeves as plain dicts, shared by the preset and the runner."""
    rotation = list(symbols or ROTATION_SYMBOLS)
    slot = ROTATION_WEIGHT / SLOTS
    common = {"side": "long", "entry_time": "next_open", "exit_time": "next_open",
              "slippage": f"{slippage_per_side} * fill_price"}
    # Target weights are fractions of the account; order sleeves size from the account too.
    orders = {**common, "allocation_basis": "combined"}
    return [
        {**common, "name": "TrendSPY", "symbols": [trend_symbol], "position_mode": "target",
         "entry_setup": "", "exit_rule": "", "qty_type": "weight", "strategy_score": 3,
         "quantity_expr": f"{READY} * {TREND_WEIGHT} * {TREND_LAYERS} * Min(1, 15 / HVOL(20))"},
        {**orders, "name": "MomentumRotation", "symbols": rotation, "strategy_score": 2,
         "entry_setup": f"EndOfMonth & {SELECTED}", "exit_rule": "EndOfMonth",
         "setup_score": MOMENTUM, "max_positions": SLOTS, "qty_type": "percent",
         "quantity": slot, "quantity_expr": f"{slot} * {SLOT_SCALE}"},
        {**orders, "name": "CashReserve", "symbols": [cash_symbol], "strategy_score": 1,
         "entry_setup": f"EndOfMonth & {READY}", "exit_rule": "EndOfMonth", "max_positions": 1,
         "qty_type": "percent", "quantity": ROTATION_WEIGHT,
         "quantity_expr": (f"{slot} * ({SLOTS} - #sum({SELECTED} * {SLOT_SCALE})"
                           f" + {SELECTED} * {SLOT_SCALE})")},
    ]


def create_strategies(symbols: list[str] | None = None, **kwargs) -> list["AdvancedStrategy"]:
    """Create the three sleeves. `symbols` replaces the rotation's eight ETFs."""
    from photontest.advanced_strategy import AdvancedStrategy

    return [AdvancedStrategy(**spec) for spec in strategy_specs(symbols, **kwargs)]


ENGINE_OPTIONS = {
    "shared_cash": True,
    "return_portfolio": True,
    "calendar": "NYSE",
    "qty_round_step": 1.0,
    "liquidate_on_end": True,
}


PORTFOLIO_CONFIG = {
    "name": "CompleteDemoMultiStrategy",
    "description": (
        "Three sleeves in one cash account: SPY above its 50/100/200-day averages with "
        "volatility-scaled target weights, a monthly top-three momentum rotation across eight "
        "ETFs with volatility-capped slots, and a BIL reserve for the unused rotation budget."
    ),
    "strategies": strategy_specs(),
    "data_source": "yfinance:" + ",".join(DEFAULT_SYMBOLS),
    "start_date": "2007-05-30",
    "end_date": "2026-12-12",
    "initial_capital": 100000.0,
    "engine_options": dict(ENGINE_OPTIONS),
}


if __name__ == "__main__":
    import argparse

    import pandas as pd
    from photontest.engine.run import run_backtest

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parquet", help="Adjusted daily bars from fetch_data.py --book complete_demo")
    args = parser.parse_args()
    bars = pd.read_parquet(args.parquet)
    results = run_backtest(create_strategies(), bars, initial_capital=PORTFOLIO_CONFIG["initial_capital"],
                           options={**ENGINE_OPTIONS, "core": "rust_only"})
    if not all(row["core_path"] == "rust" for row in results):
        raise RuntimeError("expected a Rust core run")
    book = next(row for row in results if row["strategy_name"] == "PORTFOLIO")
    equity = pd.Series(book["equity_curve"], index=pd.to_datetime(book["bar_dates"]))
    # Measure from the close before the first fill; the warm-up year holds only cash.
    equity = equity.iloc[max(0, int(equity.ne(equity.iloc[0]).to_numpy().argmax()) - 1):]
    daily = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    print(f"{equity.index[0].date()} to {equity.index[-1].date()}, core {book['core_path']}")
    print(f"annual return {(equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1:.2%}, "
          f"Sharpe {daily.mean() / daily.std() * 252 ** 0.5:.2f}, "
          f"max drawdown {(1 - equity / equity.cummax()).max():.2%}")
    for row in results:
        print(f"{row['strategy_name']:<18} net profit {row['equity_curve'][-1] - row['initial_capital']:>12,.0f}")
