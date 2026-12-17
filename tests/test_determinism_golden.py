"""WS1.4 / Invariant I4: identical inputs → float-exact identical results."""
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest

# 3 bps slippage is an engine option, not an AdvancedStrategy ctor kwarg.
_OPTIONS = {"slippage_bps": 3.0}


def _df(d: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=d, freq="D")
    rng = np.random.default_rng(11)
    rows = []
    for sym in ("AAA", "BBB", "CCC"):
        px = 80.0
        for i, dt in enumerate(dates):
            px *= float(np.exp(rng.normal(0.0002, 0.012)))
            rows.append((dt, sym, px * 0.998, px * 1.007, px * 0.993, px, 1_000_000.0))
    return (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"]).sort_index())


def _strat() -> AdvancedStrategy:
    return AdvancedStrategy(name="det", side="long", entry_setup="C > C[1]",
                            exit_rule="bars_held >= 3", max_positions=2,
                            qty_type="percent", quantity=0.3)


def test_two_runs_same_process_are_float_exact():
    df = _df()
    a = run_backtest([_strat()], df, initial_capital=1_000_000.0, options=_OPTIONS)
    b = run_backtest([_strat()], df, initial_capital=1_000_000.0, options=_OPTIONS)
    ra = a[0] if isinstance(a, list) else a
    rb = b[0] if isinstance(b, list) else b
    np.testing.assert_array_equal(ra["portfolio_equity_curve"], rb["portfolio_equity_curve"])
    assert ra["final_equity"] == rb["final_equity"]
    assert len(ra["trades"]) == len(rb["trades"])


def test_fresh_process_matches_final_equity():
    # Guards against numba-cache / import-order nondeterminism across processes.
    df = _df()
    ref = run_backtest([_strat()], df, initial_capital=1_000_000.0, options=_OPTIONS)
    ref_final = (ref[0] if isinstance(ref, list) else ref)["final_equity"]
    script = textwrap.dedent('''
        import numpy as np, pandas as pd
        from photontest.advanced_strategy import AdvancedStrategy
        from photontest.engine.run import run_backtest
        dates = pd.date_range("2021-01-01", periods=40, freq="D")
        rng = np.random.default_rng(11); rows = []
        for sym in ("AAA","BBB","CCC"):
            px = 80.0
            for i, dt in enumerate(dates):
                px *= float(np.exp(rng.normal(0.0002, 0.012)))
                rows.append((dt, sym, px*0.998, px*1.007, px*0.993, px, 1_000_000.0))
        df = pd.DataFrame(rows, columns=["date","symbol","O","H","L","C","V"]).set_index(["date","symbol"]).sort_index()
        s = AdvancedStrategy(name="det", side="long", entry_setup="C > C[1]",
                             exit_rule="bars_held >= 3", max_positions=2,
                             qty_type="percent", quantity=0.3)
        r = run_backtest([s], df, initial_capital=1_000_000.0, options={"slippage_bps": 3.0})
        r = r[0] if isinstance(r, list) else r
        print(repr(r["final_equity"]))
    ''')
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert eval(out.stdout.strip()) == ref_final
