"""Process-wide input hooks used only by the engine parity tests."""
from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import numpy as np

@contextlib.contextmanager
def _corpus_input_option(key: str) -> Iterator[dict[str, Any]]:
    """Consume a corpus input declaration before public engine-key validation."""
    import photontest.engine.run as run_module

    validate = run_module.validate_photon_options
    pending: dict[str, Any] = {}

    def wrapper(options: Any, *args: Any, **kwargs: Any) -> Any:
        clean = dict(options or {})
        pending["value"] = clean.pop(key, None)
        return validate(clean, *args, **kwargs)

    run_module.validate_photon_options = wrapper
    try:
        yield pending
    finally:
        run_module.validate_photon_options = validate



@contextlib.contextmanager
def roll_cost_inputs() -> Iterator[None]:
    """Put the non-array roll inputs (source, basis) into the compiled matrices."""
    import photontest.engine.run as run_module

    real = run_module.run_simulation

    def wrapper(portfolio: Any, **kw: Any) -> Any:
        opts = dict(kw.pop("options", None) or {})
        spec = input_spec.get("value")
        if spec is not None and "futures_roll_cost" in portfolio.matrices:
            portfolio.matrices["roll_cost_source"] = "corpus_roll_case"
            if spec["basis"]:
                portfolio.matrices["futures_roll_cost_basis"] = spec["basis"]
        return real(portfolio, options=opts, **kw)

    with _corpus_input_option("_corpus_roll") as input_spec:
        run_module.run_simulation = wrapper
        try:
            yield
        finally:
            run_module.run_simulation = real



@contextlib.contextmanager
def corporate_action_inputs() -> Iterator[None]:
    """The frame route leaves a symbol's missing rows NaN in every column; a NaN dividend or
    split cell poisons a held position's cash or shares. Fill them as the data layer's dense
    action matrices do (0 dividend, 1.0 split ratio)."""
    import photontest.engine.run as run_module

    real = run_module.run_simulation

    def wrapper(portfolio: Any, **kw: Any) -> Any:
        opts = dict(kw.pop("options", None) or {})
        if input_spec.get("value"):
            m = portfolio.matrices
            for key, fill in (("dividend", 0.0), ("dividends", 0.0), ("Dividends", 0.0), ("DIV", 0.0),
                              ("split_ratio", 1.0)):
                if key in m:
                    arr = np.asarray(m[key], dtype=np.float64)
                    m[key] = np.where(np.isnan(arr), fill, arr)
        return real(portfolio, options=opts, **kw)

    with _corpus_input_option("_corpus_actions") as input_spec:
        run_module.run_simulation = wrapper
        try:
            yield
        finally:
            run_module.run_simulation = real



@contextlib.contextmanager
def cash_flow_inputs() -> Iterator[None]:
    """Put the (D,) cash_in_out / fees_in_out series into the compiled matrices: run_backtest has
    no route for a per-bar account series (a frame column becomes a (D, N) matrix)."""
    import photontest.engine.run as run_module

    real = run_module.run_simulation

    def wrapper(portfolio: Any, **kw: Any) -> Any:
        opts = dict(kw.pop("options", None) or {})
        spec = input_spec.get("value")
        if spec is not None:
            d = int(np.asarray(portfolio.matrices["C"]).shape[0])
            rng = np.random.default_rng(spec["seed"])
            hit = rng.random(d) < spec["density"]
            hit[: max(1, d // 20)] = False  # not before the first positions
            sign = np.where(rng.random(d) < spec["deposit_share"], 1.0, -1.0)
            flow = np.where(hit, np.round(sign * spec["scale"] * rng.uniform(0.2, 1.0, d), 2), 0.0)
            fee_hit = rng.random(d) < spec["density"]
            fee = np.where(fee_hit, np.round(spec["fee_scale"] * rng.uniform(0.1, 1.0, d), 4), 0.0)
            if spec["rebates"]:
                fee[rng.random(d) < 0.3] *= -1.0
            if spec["offset"] and spec["flows"] and spec["fees"]:
                same = hit & (rng.random(d) < 0.3)
                fee[same] = flow[same]
            n = d + 1 if spec["bad_shape"] else d
            if spec["flows"]:
                portfolio.matrices[spec["flow_key"]] = np.resize(flow, n)
            if spec["fees"]:
                portfolio.matrices[spec["fee_key"]] = np.resize(fee, n)
        return real(portfolio, options=opts, **kw)

    with _corpus_input_option("_corpus_cash_flows") as input_spec:
        run_module.run_simulation = wrapper
        try:
            yield
        finally:
            run_module.run_simulation = real


# 8b A: a NextOpen EntrySetup or SetupScore reading a scope's account through Extern reads the decision-close book,
# which the compiled core hands to the loop (as the 8a formula caps; one core view for them is a later speed item).
A_LOOP_PATH = "read the book at the formula bar's close (loop path)"


def is_a_loop_path(path: Any) -> bool:
    """The core path of a run that A sends to the loop."""
    text = str(path or "")
    return A_LOOP_PATH in text and ("'entry_setup'" in text or "'setup_score'" in text)


def a_loop_path(mismatch: Any, build: Any) -> bool:
    """For a parity case whose core is A's loop path: the auto run takes that path and gives the loop's values."""
    if not is_a_loop_path(mismatch):
        return False
    import warnings

    from photontest.engine.state_digest import state_digest
    from tests.test_step_inputs import _simulate

    states = {}
    for mode in ("off", "auto"):
        strategies, frame, options, capital = build()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, states[mode], _ = _simulate(strategies, frame, dict(options, bar_core=mode), capital)
    assert is_a_loop_path(states["auto"].core_path), states["auto"].core_path
    states["auto"].core_path = None
    assert state_digest(states["auto"]) == state_digest(states["off"])
    return True

