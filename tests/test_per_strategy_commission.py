"""Per-strategy commission (R2 / S-D.1).

The contract these tests enforce is in `docs/specs/PER_STRATEGY_COST_CONTRACT_2026-07-26.md`.
Three of its rules exist because the obvious implementation of each would pass every
existing gate while being economically wrong:

- **`None` is not zero.** Coercing an unset field would turn "inherit the global rate" into
  "this strategy trades free". The portfolio total would just be lower and look deliberate.
- **The estimate must agree with the debit.** Three of the six commission sites are cash
  *feasibility estimates*. Teaching a debit about per-strategy rates but not its paired
  estimate misjudges affordability while still booking the right total — byte-identity, the
  financial digest and the reconciliation ratchet would all stay green.
- **A cost the model cannot charge must be reported.** Silently dropping it is a fail-open.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest


def _prices(bars: int = 30, symbols: tuple[str, ...] = ("AAA", "BBB")) -> pd.DataFrame:
    """An oscillating-but-rising series, so entries fire repeatedly and exits are regular."""
    dates = pd.date_range("2024-01-01", periods=bars, freq="D")
    rows = []
    for sym_i, sym in enumerate(symbols):
        base = 50.0 + 10.0 * sym_i
        for i, d in enumerate(dates):
            c = base + np.sin(i / 3.0 + sym_i) * 3.0 + i * 0.1
            rows.append((d, sym, c - 0.2, c + 0.6, c - 0.6, c, 1_000_000.0))
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def _strategy(name: str, **cost_kwargs: object) -> AdvancedStrategy:
    return AdvancedStrategy(
        name=name,
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 3",
        max_positions=2,
        qty_type="percent",
        quantity=0.4,
        **cost_kwargs,  # type: ignore[arg-type]
    )


BASE_OPTIONS = {
    "fee_model": "commission",
    "entry_fee_rate": 10.0,  # bps
    "exit_fee_rate": 10.0,
    "commission_fixed": 0.0,
    "initial_capital": 100_000.0,
}


def _run(strategies: list[AdvancedStrategy], **overrides: object) -> list[dict]:
    """Always a list, one result per strategy.

    `run_backtest` returns a bare dict for a single strategy and a list for several. An
    earlier version of this helper took `res[0]`, which silently discarded the second
    strategy — and the cross-contamination tests would have passed while measuring nothing.
    """
    opts = {**BASE_OPTIONS, **overrides}
    initial = float(opts.pop("initial_capital", 100_000.0))  # type: ignore[arg-type]
    res = run_backtest(strategies, _prices(), initial_capital=initial, options=opts)
    return res if isinstance(res, list) else [res]


SYNTHETIC_CURVES = {"PORTFOLIO", "UNALLOCATED_CASH"}


def _trades(results: list[dict], strategy: str | None = None) -> pd.DataFrame:
    """Real strategy results only, selected by name.

    `run_backtest` returns one entry per strategy PLUS `UNALLOCATED_CASH` and `PORTFOLIO`.
    Summing everything would double-count via PORTFOLIO, and indexing positionally is
    fragile — both mistakes were made getting here.
    """
    picked = [
        r
        for r in results
        if (r.get("strategy_name") or r.get("name")) not in SYNTHETIC_CURVES
        and (strategy is None or (r.get("strategy_name") or r.get("name")) == strategy)
    ]
    assert picked, f"no strategy result named {strategy!r} in {[r.get('strategy_name') for r in results]}"
    frames = []
    for r in picked:
        t = r.get("trades")
        frames.append(pd.DataFrame(t) if not isinstance(t, pd.DataFrame) else t)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _total_commission(results: list[dict], strategy: str | None = None) -> float:
    df = _trades(results, strategy)
    if df.empty:
        return 0.0
    cols = [c for c in ("entry_commission", "exit_commission") if c in df.columns]
    if not cols:
        pytest.skip("tradelist does not expose commission columns")
    return float(sum(pd.to_numeric(df[c], errors="coerce").fillna(0.0).sum() for c in cols))


# --- inheritance and precedence ------------------------------------------------------


def test_absent_fields_inherit_the_global_rate() -> None:
    """The byte-identity case: declaring nothing must behave exactly as before."""
    plain = _run([_strategy("s")])
    explicit_none = _run([_strategy("s", commission_rate=None, commission_fixed=None)])
    assert _total_commission(plain) == pytest.approx(_total_commission(explicit_none))
    assert _total_commission(plain) > 0.0, "fixture must actually charge commission"


def test_zero_overrides_the_global_rather_than_inheriting_it() -> None:
    """`0.0` and `None` must not be conflated — this is the silent-free-trades defect."""
    inherited = _total_commission(_run([_strategy("s")]))
    zeroed = _total_commission(_run([_strategy("s", commission_rate=0.0)]))
    assert inherited > 0.0
    assert zeroed == pytest.approx(0.0)


def test_per_strategy_rate_scales_the_charge() -> None:
    """Near-2x, not exactly 2x — and the gap is the point.

    Commission is debited from cash, cash drives percent sizing, so a larger charge buys
    slightly smaller positions and the notional it applies to shrinks. Measured 1819.01
    against a naive 1825.84, i.e. 0.37% low. An exact-2x assertion would only hold if the
    charge never reached the account, so the inexactness is evidence the debit is real.
    """
    at_global = _total_commission(_run([_strategy("s")]))
    doubled = _total_commission(_run([_strategy("s", commission_rate=20.0)]))
    assert doubled == pytest.approx(at_global * 2.0, rel=0.01)
    assert doubled < at_global * 2.0, "the extra charge must shrink subsequent notional"


def test_side_specific_rate_beats_the_both_sides_rate() -> None:
    """Precedence: entry/exit_commission_rate -> commission_rate -> global."""
    both = _run([_strategy("s", commission_rate=20.0)])
    split = _run([_strategy("s", commission_rate=20.0, exit_commission_rate=0.0)])
    # Exits now free, entries unchanged, so the total must fall but stay positive.
    assert 0.0 < _total_commission(split) < _total_commission(both)


def test_fixed_charge_is_currency_not_bps() -> None:
    """A fixed charge must not scale with notional."""
    no_fixed = _total_commission(_run([_strategy("s", commission_rate=0.0)]))
    with_fixed = _total_commission(
        _run([_strategy("s", commission_rate=0.0, commission_fixed=1.0)])
    )
    assert no_fixed == pytest.approx(0.0)
    # Every fill costs exactly 1.0, so the total is a whole number of fills.
    assert with_fixed > 0.0
    assert with_fixed == pytest.approx(round(with_fixed), abs=1e-9)


def test_two_strategies_with_different_costs_are_charged_separately() -> None:
    results = _run([_strategy("cheap", commission_rate=0.0), _strategy("dear", commission_rate=40.0)])
    cheap = _total_commission(results, "cheap")
    dear = _total_commission(results, "dear")
    assert cheap == pytest.approx(0.0)
    assert dear > 0.0
    # NOT asserted: total == cheap + dear. That is tautological — the unfiltered helper
    # concatenates the same per-strategy frames it just summed, so it would hold however
    # wrong the rates were. Flagged by a review; removing it is better than keeping a check
    # that cannot fail.
    assert dear > cheap


def test_one_strategys_cost_does_not_leak_into_another() -> None:
    """Guards the defect a defaulted `si_` would cause: everyone billed strategy 0's rate."""
    isolated = _total_commission(_run([_strategy("a", commission_rate=0.0)]), "a")
    alongside = _total_commission(
        _run([_strategy("a", commission_rate=0.0), _strategy("b", commission_rate=50.0)]), "a"
    )
    assert isolated == pytest.approx(0.0)
    assert alongside == pytest.approx(0.0), "strategy b's rate must not reach strategy a"


# --- invalid values ------------------------------------------------------------------


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), "not a number", True, False])
def test_invalid_value_falls_back_to_the_global_not_to_zero(bad: object) -> None:
    """Falling back to zero would make a typo look like a free strategy.

    A negative value is rejected on purpose: it is a *credit*, which is how RealTest
    scripts express funding, and admitting it would double-count against native funding
    accrual. That is deferred as S-D.3.

    `True`/`False` are in the list because `bool` is an `int` subclass: `float(True)` is 1.0,
    so a caller writing `commission_rate=True` to mean "enable commission" was charged 1 bp
    silently — measured identical to passing `1.0`. A bool is never a rate.
    """
    inherited = _total_commission(_run([_strategy("s")]))
    with_bad = _total_commission(_run([_strategy("s", commission_rate=bad)]))
    assert with_bad == pytest.approx(inherited)


def _warning_handlers(results: list[dict]) -> list[str]:
    """Handlers reported by the run.

    `run_backtest` wires the driver's warning sink into the result rather than letting it
    fall through to a Python warning, so `pytest.warns` sees nothing — the events land in
    `engine_warning_details`. Asserting on the channel the caller actually receives.
    """
    out: list[str] = []
    for r in results:
        for event in r.get("engine_warning_details") or []:
            out.append(str(event.get("handler", "")))
    return out


def test_declaring_a_cost_under_price_impact_is_refused() -> None:
    """A declared cost the model cannot charge is a fail-open on an economic control (L2: refused)."""
    with pytest.raises(ValueError, match="declared but fee_model is 'price_impact'"):
        _run([_strategy("s", commission_rate=25.0)], fee_model="price_impact")


def test_no_report_when_the_model_can_charge_the_cost() -> None:
    """Guards the above from passing on an unrelated or unconditional warning."""
    handlers = _warning_handlers(_run([_strategy("s", commission_rate=25.0)]))
    assert "commission/per_strategy_ignored" not in handlers, handlers


# --- path completeness: the estimate must agree with the debit -----------------------


def test_affordability_uses_the_same_per_strategy_cost_as_the_debit() -> None:
    """The defect no economic gate detects.

    Three of the six commission sites are cash-feasibility *estimates*. If an estimate used
    the global rate while the debit used the strategy's, the run would schedule or reject
    orders against a cost the account never books — and the commission total would still be
    right. The observable consequence is trade *count*, so that is what this asserts: a
    punitive commission that the estimate respects must reduce the number of fills.

    Honest limit, raised in review: this is *evidence*, not proof. It shows the charge reaches
    the account and constrains sizing; it does not prove the estimate and its debit compute an
    identical number for the same fill. The structural guard below — every site routing through
    one seam with a required strategy index, and no inline commission arithmetic — is what
    actually rules out divergence.
    """
    capital = 10_000.0
    cheap = _run([_strategy("s", commission_rate=0.0)], initial_capital=capital)
    punitive = _run(
        [_strategy("s", commission_rate=9_000.0)],  # 90% of notional per fill
        initial_capital=capital,
    )

    def n_trades(results: list[dict]) -> int:
        return int(len(_trades(results, "s")))

    assert n_trades(cheap) > 0, "fixture must produce trades to compare against"
    assert n_trades(punitive) < n_trades(cheap), (
        "a commission large enough to exhaust cash must reduce fills; if it does not, the "
        "feasibility estimate is ignoring the per-strategy rate the debit charges"
    )


def test_serialised_config_is_unchanged_when_no_field_is_set() -> None:
    """Byte-identity-when-off is what lets the ratchet vouch for this change."""
    result = _run([_strategy("s")])[0]
    cfg = result.get("config") or result.get("resolved_options") or {}
    leaked = [
        k for k in cfg
        if k in {"commission_rate", "entry_commission_rate", "exit_commission_rate"}
        and isinstance(cfg.get(k), dict)
    ]
    assert not leaked, f"per-strategy plumbing leaked into serialised config: {leaked}"
    assert np.isfinite(_total_commission([result]))


def test_every_commission_site_resolves_per_strategy() -> None:
    """Structural guard for the defect no economic gate can see.

    Three of the six commission sites are cash-feasibility *estimates*, not debits. If one
    resolved a per-strategy rate and its paired estimate did not, the run would schedule or
    reject orders against a cost the account never books — while aggregate commission stayed
    correct, so byte-identity, the financial digest and the reconciliation ratchet would all
    pass. The single seam makes divergence impossible only as long as every caller supplies a
    strategy index, which is what this asserts against the source.
    """
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "photontest" / "engine" / "driver.py").read_text(
        encoding="utf-8"
    )
    def _call_args(text: str, open_paren: int) -> str:
        """Argument text with balanced parens — `float(sh_)` broke a `[^)]*` regex."""
        depth, i = 0, open_paren
        while i < len(text):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    return text[open_paren + 1 : i]
            i += 1
        raise AssertionError("unbalanced parentheses after _commission_for(")

    calls = [
        _call_args(src, m.end() - 1)
        for m in re.finditer(r"_commission_for\(", src)
        # Exclude the definition: the match starts at the name, so `def ` sits before it.
        if not src[max(0, m.start() - 4) : m.start()].endswith("def ")
    ]
    assert len(calls) >= 7, f"expected at least the seven known sites, found {len(calls)}"
    missing = [c for c in calls if "si_=" not in c]
    assert not missing, (
        "every commission site must name its strategy index; these do not, and would "
        f"silently charge another strategy's rate: {missing}"
    )

    # The stronger guard, added after the first version of this test missed a site that did
    # not call the seam AT ALL: one entry path wrote the commission expression out inline
    # against the global rate. Checking call sites cannot find a site that makes no call, so
    # look for the arithmetic shape instead.
    inline = [
        m.group(0)[:90]
        for m in re.finditer(r"\*\s*\(\s*(?:entry|exit)_fee_rate\s*/\s*1e4\s*\)", src)
    ]
    assert not inline, (
        "commission must be resolved through `_commission_for`, not written out inline "
        f"against the global rate: {inline}"
    )


def test_per_strategy_validation_uses_the_same_strictness_flag_as_the_globals() -> None:
    """A caller who asks to fail closed must not get a raise for one and a warning for the other.

    Verified against the global option: a bad `entry_fee_rate` is accepted and clamped under
    `strict_money=True` and raises only under `strict_exceptions=True`. The per-strategy
    fields mirror those globals, so they must answer to the same flag. The contract originally
    named `strict_money`, which was wrong.
    """
    from photontest.engine.options import validate_photon_options

    with pytest.raises(ValueError, match="entry_fee_rate"):
        validate_photon_options({"fee_model": "commission", "entry_fee_rate": -5.0,
                                 "strict_exceptions": True})
    # Same flag, same outcome for the per-strategy field.
    with pytest.raises(RuntimeError, match="commission"):
        _run([_strategy("s", commission_rate=-1.0)], strict_exceptions=True)


def test_reported_and_ignored_without_strict_mode() -> None:
    """Default mode must report rather than raise, and must not charge the bad value."""
    results = _run([_strategy("s", commission_rate=-1.0)])
    handlers = _warning_handlers(results)
    assert any("commission" in h for h in handlers), handlers
    assert _total_commission(results) == pytest.approx(_total_commission(_run([_strategy("s")])))
