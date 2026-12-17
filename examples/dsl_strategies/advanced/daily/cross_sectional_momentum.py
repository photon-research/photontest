"""Cross-Sectional Momentum with Rank Selection

Classic Jegadeesh & Titman (1993) momentum factor: buy the top-ranked
stocks by 12-month return, rebalance monthly. The #rank aggregation
function ranks across the entire universe at each bar.

Why it works: momentum is one of the most robust cross-sectional factors,
documented across decades, markets, and asset classes.

Universe: sector ETFs as a proxy for diversified equity momentum.
Timeframe: daily bars.

DSL features showcased: #rank() cross-sectional aggregation, ROC(),
EndOfMonth calendar rebalancing, setup_score, multi-position portfolio.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from photontest.advanced_strategy import AdvancedStrategy

SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLB", "XLU", "XLRE"]

strategy = AdvancedStrategy(
    slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
    name="CrossSectional_Mom",
    side="long",
    # NOTE on #rank semantics (Bug 35, fixed 2026-07-31): #rank follows RealTest's
    # #Rank convention - an INTEGER rank where 1 = the highest value in the universe
    # on that bar. The original version of this example used the retired V1 engine's
    # percentile idiom (0..1 thresholds); under integer ranks its exit condition
    # (#rank < 0.5) could never be true, so positions never closed.
    entry_setup=(
        "EndOfMonth == 1"
        " & C > MA(C, 200)"                     # trend filter
        " & #rank(ROC(252)) <= 3"                # top 3 by 12-month momentum
    ),
    exit_rule="EndOfMonth == 1 & #rank(ROC(252)) > 5",  # exit fallen leaders (out of top half)
    setup_score="ROC(252)",                      # rank by annual return
    max_positions=3,
    qty_type="percent",
    quantity=0.30,
)
