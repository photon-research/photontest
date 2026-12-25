"""Extended metrics edge cases."""

from photondesk.services.metrics_calculator import compute_extended_metrics


def test_extended_metrics_with_null_win_rate_do_not_fail():
    """A target book has no closed trades: PctWins (and possibly CAGR/MaxDD) are null."""
    out = compute_extended_metrics({"CAGR": None, "MaxDD": None, "PctWins": None}, [])
    assert out == {
        "recovery_factor": 0.0,
        "max_consecutive_wins": 0,
        "max_consecutive_losses": 0,
    }


def test_recovery_reads_the_run_s_own_return_and_fall():
    """Up 10% with a fall of at most 10%, then a withdrawal: 1, not the withdrawal over the fall."""
    assert compute_extended_metrics({"TotalReturnPct": 10.0, "MaxDD": 10.0}, [])["recovery_factor"] == 1.0


def test_a_tracker_s_trades_are_no_streak_of_the_account():
    wins = [{"pnl": 1.0}] * 2 + [{"pnl": 1.0, "is_tracker": True, "account_participating": False}] * 5
    assert compute_extended_metrics({}, wins)["max_consecutive_wins"] == 2
