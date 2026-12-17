"""WS1.3 / Invariant I3: truncating the data tail never changes any prior bar's
equity OR any order/fill/trade that completed strictly before the truncation point.

Black-box property test over the public ``run_backtest``: running on ``data[:T]``
vs ``data[:T+k]`` must yield identical equity AND an identical trade prefix (trades
whose ``exit_date < T``). A leak can surface as a different fill/trade even when the
equity curve coincidentally matches, so we compare the trade prefix, not just equity.

Archetype kwargs are expressed in real ``AdvancedStrategy`` DSL fields: stop-losses
via ``exit_stop`` (price expression), and cross-sectional ranking via ``setup_score``
(higher score enters first) + ``max_setups`` (top-N selection per bar) — the plan's
placeholder ``stop_loss_pct`` / ``ranking`` / ``ranking_ascending`` kwargs are not
constructor fields, per the plan's "drop any kwargs the constructor rejects" note.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest


def _df(d: int) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=d, freq="D")
    rng = np.random.default_rng(7)
    rows = []
    for sym in ("AAA", "BBB", "CCC"):
        px = 100.0
        for i, dt in enumerate(dates):
            px *= float(np.exp(rng.normal(0.0003, 0.012)))
            rows.append((dt, sym, px * 0.999, px * 1.006, px * 0.994, px, 1_000_000.0))
    return (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"]).sort_index())


# Multiple archetypes: breakout w/ stop, cross-sectional ranking, dynamic sizing, MR exit.
_ARCHETYPES = {
    "breakout_stop": dict(side="long", entry_setup="C > Highest(C, 5)[1]",
                          exit_rule="bars_held >= 4", max_positions=2,
                          qty_type="percent", quantity=0.4,
                          exit_stop="fill_price * 0.95"),
    "ranking": dict(side="long", entry_setup="C > C[1]",
                    setup_score="ROC(C, 5)", max_setups=2,
                    exit_rule="bars_held >= 3", max_positions=2,
                    qty_type="percent", quantity=0.3),
    # Genuinely dynamic per-bar sizing via raw-OHLC quantity_expr (a precomputed
    # indicator like RSI is not resolvable in the runtime quantity_expr context).
    "dynamic_size": dict(side="long", entry_setup="C > C[1]",
                         exit_rule="bars_held >= 3", max_positions=3,
                         qty_type="percent", quantity_expr="0.2 + 0.1 * (C > C[1])"),
    "mr_exit": dict(side="long", entry_setup="C < Lowest(C, 5)[1]",
                    exit_rule="C > MA(C, 5)", max_positions=2,
                    qty_type="percent", quantity=0.35),
}


def _strat(name: str) -> AdvancedStrategy:
    return AdvancedStrategy(name=name, **_ARCHETYPES[name])


def _run(df, name, d):
    uniq = sorted(df.index.get_level_values("date").unique())
    sub = df[df.index.get_level_values("date") <= uniq[d - 1]]
    res = run_backtest([_strat(name)], sub, initial_capital=1_000_000.0,
                       options={"liquidate_on_end": False})
    return res[0] if isinstance(res, list) else res


def _trade_prefix(result, T):
    # Canonical, order-stable view of every trade that CLOSED strictly before bar T.
    # Public result["trades"] carries `symbol` (str) + `side` (str), not int indices.
    out = []
    for tr in result.get("trades", []):
        if int(tr["exit_date"]) < T:
            out.append((int(tr["entry_date"]), int(tr["exit_date"]), str(tr["symbol"]),
                        str(tr["side"]), round(float(tr["shares"]), 9),
                        round(float(tr["entry_price"]), 9), round(float(tr["exit_price"]), 9),
                        round(float(tr["pnl"]), 6)))
    return sorted(out)


@pytest.mark.parametrize("name", list(_ARCHETYPES))
@pytest.mark.parametrize("T,k", [(20, 5), (25, 10), (30, 7)])
def test_tail_truncation_invariance(name, T, k):
    full = _df(60)
    short = _run(full, name, T)
    long = _run(full, name, T + k)
    # (1) Equity prefix bars < T must be float-exact (ignoring warmup NaNs).
    a = np.asarray(short["portfolio_equity_curve"], dtype=float)[:T]
    b = np.asarray(long["portfolio_equity_curve"], dtype=float)[:T]
    finite = np.isfinite(a) & np.isfinite(b)
    np.testing.assert_allclose(a[finite], b[finite], rtol=0, atol=1e-9)
    # (2) Every trade that completed before T must be IDENTICAL in both runs.
    assert _trade_prefix(short, T) == _trade_prefix(long, T), (
        f"[{name}] tail extension changed a trade that closed before bar {T}")
