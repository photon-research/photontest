"""Extended metrics edge cases."""

from photondesk.services.metrics_calculator import compute_extended_metrics


def test_extended_metrics_with_null_win_rate_do_not_fail():
    """A target book has no closed trades: PctWins (and possibly CAGR/MaxDD) are null."""
    out = compute_extended_metrics({"CAGR": None, "MaxDD": None, "PctWins": None}, None, [])
    assert out == {
        "recovery_factor": 0.0,
        "max_consecutive_wins": 0,
        "max_consecutive_losses": 0,
    }
