"""Minimal Photon-native mixed-clock strategy configuration."""

from photontest import AdvancedStrategy


strategies = [
    AdvancedStrategy(
        name="daily_mean_reversion",
        side="long",
        bar_size="daily",
        entry_setup="RSI(2) < 10",
        exit_rule="RSI(2) > 60",
    ),
    AdvancedStrategy(
        name="weekly_trend",
        side="long",
        bar_size="weekly",
        entry_setup="C > MA(C, 20)",
        exit_rule="BarsHeld >= 4 or C < MA(C, 10)",
        entry_time="this_close",
        exit_time="next_open",
    ),
]
