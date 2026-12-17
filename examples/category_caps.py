"""Minimal Photon-native strategy and StatsGroup category-cap configuration."""

from photontest import AdvancedStrategy


strategies = [
    AdvancedStrategy(
        name="value_a",
        side="long",
        entry_setup="RSI(2) < 10",
        exit_rule="RSI(2) > 60",
        category="sector_code",
        max_same_cat=2,
    ),
    AdvancedStrategy(
        name="value_b",
        side="long",
        entry_setup="C < MA(C, 20) * 0.95",
        exit_rule="C > MA(C, 20)",
        category="sector_code",
    ),
]

# Pass through engine options. The shared cap counts both member strategies.
stats_groups = {
    "value_book": {
        "strategies": ["value_a", "value_b"],
        "max_same_category": 3,
    }
}
