"""Extended metrics calculator for fields the run summary does not contain.

The run summary already supplies CAGR, MaxDD, win rate, and trade expectancy.
This endpoint only derives recovery factor and win/loss streak lengths.

The recovery factor is the run's total return over its deepest fall, both as saved.
"""

from photontest.app_services.services.analytics import account_trades


def compute_extended_metrics(
    metrics: dict | None,
    trades: list[dict] | None,
) -> dict:
    """Compute extended risk metrics from a completed run's data."""
    metrics = metrics or {}
    trades = account_trades(trades or [])

    # Both are the run's own percentages.
    fall = abs(metrics.get("MaxDD") or 0.0)
    recovery_factor = (metrics.get("TotalReturnPct") or 0.0) / fall if fall else 0.0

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
