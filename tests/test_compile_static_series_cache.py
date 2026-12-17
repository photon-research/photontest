"""A static formula on the per-bar loop computes each inline rolling series once."""
import numpy as np

import photontest.engine.indicator_registry as registry
from photontest.engine.compiler import compile_static
from photontest.expr_eval import RowContext, eval_row
from photontest.expr_parser import parse_expression


def _matrices():
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (60, 4)), axis=0))
    close[10:13, 2] = np.nan
    return {"c": close}


def test_inline_percentrank_series_is_computed_once_and_values_do_not_change(monkeypatch):
    matrices = _matrices()
    ast = parse_expression("PercentRank(ROC(C, 3), 20) <= 50")
    expected = np.array([
        np.asarray(eval_row(ast, RowContext(
            data={"c": matrices["c"][r]}, bar=r, all_data=matrices, dtype=np.dtype("float64"),
        )))
        for r in range(60)
    ])

    calls = []
    real = registry.apply_post_process
    monkeypatch.setattr(registry, "apply_post_process", lambda *a, **k: (calls.append(a[0]), real(*a, **k))[1])
    out = compile_static(ast, matrices)

    assert calls.count("percentrank") == 1
    np.testing.assert_array_equal(out.astype(float), expected.astype(float))
