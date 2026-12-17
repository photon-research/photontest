"""Binding isolation constraint: the production engine must run with the fast modules
absent (they are an opt-in accelerator, never a default-path dependency).

Runs a fresh interpreter that BLOCKS `photontest.parallel` / `photontest.fast` via a
meta_path finder, then imports photontest and runs a default allocator_mode=realtest backtest.
If the default path imported a fast module, the import is blocked and the run fails.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_default_engine_runs_with_fast_modules_blocked():
    script = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path
        BLOCKED = ("photontest.parallel", "photontest.fast")
        class _Blocker:
            def find_spec(self, name, path=None, target=None):
                if any(name == b or name.startswith(b + ".") for b in BLOCKED):
                    raise ImportError("blocked import of " + name + " (removability check)")
                return None
        sys.meta_path.insert(0, _Blocker())

        import numpy as np
        import pandas as pd
        import photontest  # default package import must not pull a fast module
        from photontest.advanced_strategy import AdvancedStrategy
        from photontest.engine.run import run_backtest

        rows = []
        for i in range(25):
            close = 100.0 + np.sin(i / 3.0) + i * 0.1
            rows.append((
                pd.Timestamp("2024-01-01") + pd.Timedelta(days=i),
                "AAA", close - 0.5, close + 1.0, close - 1.0, close, 1_000.0,
            ))
        frame = (
            pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"])
            .sort_index()
        )
        strategy = AdvancedStrategy(
            name="removability",
            side="long",
            entry_setup="C > C[1]",
            exit_rule="bars_held >= 2",
            max_positions=1,
            qty_type="percent",
            quantity=0.5,
        )
        res = run_backtest([strategy], frame, initial_capital=100_000.0)
        assert res.get("portfolio_equity_curve"), "no portfolio equity result"
        assert "photontest.parallel" not in sys.modules, "default path imported photontest.parallel!"
        assert "photontest.fast" not in sys.modules, "default path imported photontest.fast!"
        print("REMOVABLE_OK")
        """
    )
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert r.returncode == 0 and "REMOVABLE_OK" in r.stdout, r.stdout + r.stderr
