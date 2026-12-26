"""``Round(x)`` of the Python-style language on the Rust core: the nearest whole number, ties to even, as np.round and
round() give it. With digits the two Python evaluators differ, so Rust refuses that form by name."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.engine.rust.lower import lower
from tests.test_rust_quick_wins_543 import _equal_on_rust, _run, _trades


def _panel():
    dates = pd.bdate_range("2024-03-04", periods=60)
    x = np.arange(len(dates))
    frames = []
    for k, symbol in enumerate(("AAA", "BBB")):
        c = np.round((20 + 3 * np.sin(x * 0.4 + k) + 0.05 * x) * 2) / 2  # many exact halves
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": c, "H": c + 1, "L": c - 1, "C": c, "V": 1e6}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


@pytest.mark.parametrize("fields", [
    {"quantity_expr": "Round(1000 / C)"}, {"quantity_expr": "Round(C)"}, {"quantity_expr": "round(C * 0.5, 0)"},
    {"entry_setup": "Round(C) % 2 == 0", "quantity": 7.}, {"exit_rule": "Round(BarsHeld / 2) >= 2", "quantity": 7.},
    {"setup_score": "Round(C / 3)", "quantity": 7., "max_positions": 1}],
    ids=["size", "halves", "zero-digits", "setup", "runtime", "score"])
def test_round_to_a_whole_number_matches_python(fields):
    strategy = AdvancedStrategy(**{"name": "R", "side": "long", "entry_setup": "C > C[1]", "qty_type": "shares",
                                   "exit_rule": "BarsHeld >= 3", "max_positions": 2, **fields})
    loop, _ = _equal_on_rust([strategy], _panel(), {"selector_mode": "realtest", "liquidate_on_end": True})
    trades = _trades(loop)
    assert len(trades) > 5
    if fields.get("quantity_expr") == "Round(C)":
        assert {shares % 2 for *_, shares in trades} >= {0.} and all(shares == int(shares) for *_, shares in trades)


def test_round_with_digits_is_refused_by_name():
    strategy = AdvancedStrategy(name="R", side="long", entry_setup="Round(C, 1) > 5", exit_rule="0", quantity=1.)
    assert dict(lower([strategy], {}).refusals) == {"function:Round with digits": 1}
    with pytest.raises(RustFallbackRefused, match="Round with digits"):
        _run([strategy], _panel(), {"selector_mode": "realtest"}, "rust_only")
