"""Canonical metrics for a bare equity curve.

Some analyses hold only an equity curve — a walk-forward window, a stitched
out-of-sample segment — with no engine result to hand. Before this existed, each such
caller wrote its own Sharpe and max-drawdown, and the copies disagreed with the
canonical definitions and with each other:

===============================  ===============  ===============  ==============
Behaviour                        app_services     PhotonDesk       canonical
===============================  ===============  ===============  ==============
Std degrees of freedom           ddof=0           ddof=0           ddof=1
Minimum sample                   0 below 10       2                n/a
Non-positive prior equity        filtered         unguarded        sanitized
Rounding                         none             round(., 4)      none
Max-drawdown NaN                 nan_to_num       unguarded        sanitized
Annualization                    252 literal      252 literal      periods_per_year
===============================  ===============  ===============  ==============

This module adds no metric math. It funnels a curve into ``MetricsCalculator`` — which
already owns return sanitization, drawdown construction, intraday session-daily
aggregation and the annualization basis — and returns the canonical values.

It also fixes a reporting defect neither copy handled: a short window used to report
Sharpe ``0``, which reads as "no excess return" when it means "not enough evidence".
The result therefore carries ``n_observations`` and ``insufficient_sample`` so callers
can distinguish the two.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

DEFAULT_PERIODS_PER_YEAR = 252

#: Below this many return observations an annualized Sharpe is not decision-grade.
#: The value is reported regardless; only ``insufficient_sample`` flags it.
MIN_DECISION_GRADE_OBSERVATIONS = 10


@dataclass(frozen=True)
class CurveMetrics:
    """Canonical risk metrics for one equity curve."""

    #: Annualized Sharpe, sample standard deviation (``ddof=1``) per the canonical
    #: definition. Both replaced copies used ``ddof=0``.
    sharpe: float
    #: Maximum drawdown as a POSITIVE PERCENTAGE, matching the result contract's
    #: ``MaxDD``. The replaced copies returned a negative FRACTION, so a boundary that
    #: must preserve an existing payload should use :attr:`max_dd_signed_fraction`.
    max_dd: float
    total_return: float
    n_observations: int
    insufficient_sample: bool
    periods_per_year: int

    @property
    def max_dd_signed_fraction(self) -> float:
        """Max drawdown as a negative fraction, the legacy walk-forward convention.

        Provided so callers can adopt canonical *math* without changing their public
        payload units. Keeping the two conventions explicit is deliberate: silently
        swapping a negative fraction for a positive percentage is a 100x sign-flipped
        break that no test would obviously catch.
        """
        return -self.max_dd / 100.0

    def as_dict(self) -> dict[str, float | int | bool]:
        return {
            "sharpe": self.sharpe,
            "max_dd": self.max_dd,
            "total_return": self.total_return,
            "n_observations": self.n_observations,
            "insufficient_sample": self.insufficient_sample,
            "periods_per_year": self.periods_per_year,
        }


def curve_metrics(
    equity: Sequence[float],
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
    risk_free_rate: float = 0.0,
    initial_capital: float | None = None,
) -> CurveMetrics:
    """Canonical metrics for ``equity``, computed through ``MetricsCalculator``.

    Args:
        equity: Equity curve values in account currency.
        periods_per_year: Annualization basis. For intraday work, aggregate to
            session-daily upstream and pass trading days per year — do not pass a
            bar count, which is not what the result contract means.
        risk_free_rate: Annual risk-free rate as a fraction.
        initial_capital: Defaults to the first equity value.
    """
    # Imported here to keep the module import-light and avoid a metrics import cycle.
    from .calculator import MetricsCalculator

    values = [float(v) for v in equity]
    n_observations = max(len(values) - 1, 0)
    insufficient = n_observations < MIN_DECISION_GRADE_OBSERVATIONS

    if len(values) < 2:
        return CurveMetrics(
            sharpe=0.0,
            max_dd=0.0,
            total_return=0.0,
            n_observations=n_observations,
            insufficient_sample=True,
            periods_per_year=periods_per_year,
        )

    start = float(initial_capital) if initial_capital is not None else values[0]
    calculator = MetricsCalculator(
        {"equity_curve": values, "initial_capital": start, "final_equity": values[-1]},
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )

    from .basic_metrics import BasicMetrics
    from .risk_metrics import RiskMetrics

    sharpe = float(RiskMetrics(calculator).calculate().get("Sharpe", 0.0))
    # BasicMetrics reports MaxDD as a positive percentage magnitude; see
    # CurveMetrics.max_dd_signed_fraction for the legacy walk-forward convention.
    max_dd = float(BasicMetrics(calculator).calculate().get("MaxDD", 0.0))
    total_return = (values[-1] / start - 1.0) if start else 0.0

    return CurveMetrics(
        sharpe=sharpe,
        max_dd=max_dd,
        total_return=float(total_return),
        n_observations=n_observations,
        insufficient_sample=insufficient,
        periods_per_year=periods_per_year,
    )
