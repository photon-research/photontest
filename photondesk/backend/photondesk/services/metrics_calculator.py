"""Extended metrics calculator for fields the run summary does not contain.

The run summary already supplies CAGR, MaxDD, win rate, and trade expectancy.
This endpoint only derives recovery factor and win/loss streak lengths.

MaxDD is a percent on the wire (for example -10.0 means a 10% drawdown), while
equity returns are decimal fractions, so recovery factor converts MaxDD once.
"""


def compute_extended_metrics(
    metrics: dict | None,
    equity_series: dict | None,
    trades: list[dict] | None,
) -> dict:
    """Compute extended risk metrics from a completed run's data."""
    metrics = metrics or {}
    trades = trades or []

    # MaxDD is a PERCENT on the wire (e.g. -10.0 == 10% drawdown). Convert to a
    # decimal fraction to keep its units aligned with the equity return.
    max_dd_frac = (metrics.get("MaxDD") or 0.0) / 100.0

    recovery_factor = 0.0
    if equity_series and "curves" in equity_series:
        portfolio_curve = equity_series["curves"].get(
            "Portfolio", equity_series["curves"].get("Combined", [])
        )
        if len(portfolio_curve) >= 2 and portfolio_curve[0] != 0 and max_dd_frac != 0:
            total_return = (portfolio_curve[-1] - portfolio_curve[0]) / portfolio_curve[0]
            # total_return is a decimal; MaxDD must be a decimal too (max_dd_frac).
            recovery_factor = total_return / abs(max_dd_frac)

    max_consec_wins = 0
    max_consec_losses = 0
    current_wins = 0
    current_losses = 0
    for t in trades:
        if t.get("pnl", 0) > 0:
            current_wins += 1
            current_losses = 0
            max_consec_wins = max(max_consec_wins, current_wins)
        else:
            current_losses += 1
            current_wins = 0
            max_consec_losses = max(max_consec_losses, current_losses)

    return {
        "recovery_factor": round(recovery_factor, 4),
        "max_consecutive_wins": max_consec_wins,
        "max_consecutive_losses": max_consec_losses,
    }
