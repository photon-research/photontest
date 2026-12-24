"""A futures target book on offline data: the reference pack's ``target_futures_daily`` case.

``demo_futures()`` is a deterministic continuous futures symbol (``MES.n.0``, point value 5) with a supplied roll-cost
matrix (two rolls); ``FUTURES_TARGET`` asks for 30 contracts long in an up-trend and 20 short in a down-trend, with a
FuturesMargin of 4,000 per contract. On the Rust core each held contract pays or receives the roll on its own side,
and the target's cash check reads the native futures free cash: on 100,000 the margin holds the long at 25 contracts
(the notional, 25 x 5,000 x 5, is far above the account).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FUTURES_TARGET = {"name": "FuturesTarget", "side": "long", "entry_setup": "", "exit_rule": "",
                  "position_mode": "target", "qty_type": "shares", "quantity_expr": "IIF(C > C[5], 30, -20)",
                  "futures_margin": "4000"}
FUTURES_OPTIONS = {"point_value": 5.0, "selector_mode": "realtest", "allocator_mode": "realtest",
                   "roll_cost_policy": "apply"}


def demo_futures() -> pd.DataFrame:
    """120 daily bars of a zigzag around 5,000 (exact in binary floats) and two supplied rolls (points, front minus
    back) on bars 40 and 100."""
    from photontest.futures_identity import PreparedRollCosts, attach_prepared_roll_costs

    bars = 120
    steps = np.where((np.arange(bars) // 20) % 2 == 0, 12.5, -10.0)
    steps[0] = 0.0
    close = 5000.0 + np.cumsum(steps)
    gap = np.zeros(bars)
    gap[[40, 100]] = (2.5, -1.75)
    prepared = PreparedRollCosts(matrix=gap[:, None], event_id_matrix=np.full((bars, 1), "", dtype=object),
                                 event_ids=(), dataset_identities=(), policy_id="demo-supplied",
                                 timing="current_open", cost_basis="legacy_directional_gap")
    column = close[:, None]
    matrices = attach_prepared_roll_costs({"O": column - 1.0, "H": column + 3.0, "L": column - 3.0, "C": column,
                                           "V": np.full_like(column, 100_000.0)}, prepared)
    index = pd.MultiIndex.from_product([pd.bdate_range("2024-01-02", periods=bars), ["MES.n.0"]],
                                       names=["date", "symbol"])
    frame = pd.DataFrame({key: value[:, 0] for key, value in matrices.items() if isinstance(value, np.ndarray)},
                         index=index)
    frame.attrs.update({key: value for key, value in matrices.items() if not isinstance(value, np.ndarray)})
    return frame
