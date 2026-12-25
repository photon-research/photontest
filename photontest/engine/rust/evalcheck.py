"""Small-panel evaluator checks against the Python engine's prepared Library matrices.

The hook stops the backtest immediately after preparation. No indicator is computed in
this module: the oracle and its input OHLCV matrices come from ``run_backtest`` itself.
Results cover the complete union calendar, including missing and pre-listing rows.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExpressionCheck:
    max_relative_difference: float
    nan_positions_agree: bool
    oracle_dtype: str
    tolerance: float
    passed: bool


class _Prepared(Exception):
    """Leave the engine at its existing diagnostic hook, before simulating bars."""


def check_expressions(texts, frame, *, options=None, rel=1e-6, base_timeframe="1d", exact=None):
    """Return an ordered ``{text: ExpressionCheck}`` for static formulas.

    Relative differences use ``max(1, abs(oracle))`` as the denominator, so values
    near zero have an absolute tolerance. The tolerance is at least eight epsilons
    of the actual oracle matrix dtype. Unsupported Rust operations raise ValueError;
    Python preparation errors propagate instead of being treated as parity.
    ``exact=True`` needs every finite value equal by ``==`` (tolerance 0, NaN
    positions and infinities still agree); ``exact=None`` reads the
    ``PHOTON_RUST_COMPARE_EXACT`` switch.
    """
    from photontest.engine.rust.compare import exact_from_env

    if not np.isfinite(rel) or rel < 0:
        raise ValueError("rel must be finite and non-negative")
    if exact is None:
        exact = exact_from_env()
    reports = {}
    for text, (oracle, actual) in expression_values(texts, frame, options=options, base_timeframe=base_timeframe)[1].items():
        expected = oracle.ravel()
        actual = actual.ravel()
        nan_agree = bool(np.array_equal(np.isnan(expected), np.isnan(actual)))
        finite = np.isfinite(expected) & np.isfinite(actual)
        same_nonfinite = bool(np.array_equal(np.isposinf(expected), np.isposinf(actual))
                              and np.array_equal(np.isneginf(expected), np.isneginf(actual)))
        delta = np.abs(actual[finite] - expected[finite]) / np.maximum(1., np.abs(expected[finite]))
        maximum = float(np.max(delta, initial=0.))
        precision = np.finfo(oracle.dtype).eps if oracle.dtype.kind == "f" else 0.
        tolerance = 0. if exact else max(float(rel), 8 * precision)
        within = (bool(np.array_equal(actual[finite], expected[finite])) if exact
                  else maximum <= tolerance)
        reports[text] = ExpressionCheck(maximum, nan_agree, str(oracle.dtype), tolerance,
                                        nan_agree and same_nonfinite and within)
    return reports


def expression_values(texts, frame, *, options=None, base_timeframe="1d"):
    """``(symbols, {text: (Python's values, the Rust core's)})``, each a (symbols, rows) matrix over the union calendar."""
    import photon_rust_core
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    from photontest.engine.rust.lower import canonical_clock, lower
    from photontest.engine.rust.spec import prepare_static_inputs
    from photontest.expr_ast import Variable, walk
    from photontest.expr_parser import parse_expression
    from photontest.normalize import normalize_expression

    texts = list(texts)
    if not texts:
        return [], {}
    clock = canonical_clock(base_timeframe)
    if clock not in {"1h", "1d"}:
        raise ValueError("evalcheck supports daily and hourly base_timeframe")
    opts = deepcopy(dict(options or {}))
    library = dict(opts.get("library") or {})
    names = []
    for i, text in enumerate(texts):
        name = f"evalcheck_probe_{i}"
        while name.lower() in {str(k).lower() for k in library}:
            name += "_"
        names.append(name)
        library[name] = text
    # Raw Symbol filters are runtime-only in the Photon library path. Use the
    # engine's RealTest symbol bindings so their oracle is prepared as a matrix.
    for name, expression in library.items():
        if isinstance(expression, str) and any(isinstance(node, Variable) and node.name.lower() == "symbol"
                                               for node in walk(parse_expression(expression))):
            library[name] = normalize_expression(expression, source="realtest")
    opts.update(library=library, timeframe=clock, core="python")
    strategies = [AdvancedStrategy(name=f"evalcheck_{i}", side="long",
                                  entry_setup=f"IsNaN({name})", exit_rule="0")
                  for i, name in enumerate(names)]
    captured = {}

    def capture(values):
        portfolio = values["portfolio"]
        captured.update(matrices=values["mats"], dates=pd.DatetimeIndex(portfolio.bar_dates),
                        symbols=list(portfolio.symbols))
        raise _Prepared

    opts["_setup_locals_sink"] = capture
    try:
        run_backtest(strategies, frame.copy(deep=True), 100_000., opts)
    except _Prepared:
        pass
    if not captured:
        raise RuntimeError("Python engine did not reach its preparation hook")
    matrices = captured["matrices"]
    reference = [np.asarray(matrices[name]) for name in names]
    rows, symbols = reference[0].shape
    # Input values are exactly the engine's price precision, widened to f64.
    fields = [np.ascontiguousarray(np.asarray(matrices[f]).T, dtype=np.float64).ravel()
              for f in ("O", "H", "L", "C", "V")]
    offsets = np.arange(symbols + 1, dtype=np.int64) * rows
    bar_ms = 3_600_000 if clock == "1h" else 86_400_000
    t = np.tile(captured["dates"].as_unit("ns").asi8 // 1_000_000, symbols)
    program = lower(strategies, library, data_definitions=opts.get("data_definitions"), parameters=opts.get("parameters"),
                    base_timeframe=clock, options=opts, producer_plan=False)
    if program.refusals:
        raise ValueError(f"Rust lowering refused: {dict(program.refusals)}")
    extra_columns = prepare_static_inputs(program, captured["dates"], captured["symbols"],
                                          np.logical_and.reduce([np.isfinite(np.asarray(matrices[f])) for f in "OHLCV"]),
                                          base_timeframe=clock,
                                          data_definitions=opts.get("data_definitions"))
    nodes = [program.nodes[table["entry_setup"]].args[0] for table in program.strategies]
    from photontest.engine.rust import spec as rust_spec
    rust_spec._CORE_CALLED = True  # starts the core's thread pool (research.forked)
    columns = photon_rust_core.evaluate(program.to_json(), nodes, offsets, t, *fields, bar_ms,
                                        symbol_names=captured["symbols"], extra_columns=extra_columns)
    return captured["symbols"], {text: (oracle.T, np.asarray(column).reshape(symbols, rows))
                                 for text, oracle, column in zip(texts, reference, columns, strict=True)}
