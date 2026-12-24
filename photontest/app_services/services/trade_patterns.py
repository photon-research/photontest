"""Trade pattern analysis service - discover patterns in trade data."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Sequence, Tuple
from datetime import date
from collections import defaultdict
import numpy as np
from .analytics import account_trades
from .walk_forward import entry_day


@dataclass
class TimePattern:
    """Performance pattern by time dimension."""
    dimension: str  # day_of_week or month
    values: Dict[str, Dict]  # e.g. {"Monday": {"trades": 50, "win_rate": 0.6, "avg_pnl": 100}}
    best_period: str
    worst_period: str


@dataclass
class StreakPattern:
    """Win/loss streak patterns."""
    max_win_streak: int
    max_loss_streak: int
    avg_win_streak: float
    avg_loss_streak: float
    current_streak: int  # positive = wins, negative = losses
    streak_distribution: Dict[int, int]  # streak_length -> count


@dataclass
class HoldingPattern:
    """Patterns related to holding periods."""
    avg_hold_winners: float  # bars
    avg_hold_losers: float
    optimal_hold_range: Tuple[int, int]  # bars range with best win rate
    hold_vs_pnl: List[Tuple[int, float]]  # [(hold_days, avg_pnl), ...]


@dataclass
class TradePatternAnalysis:
    """Complete trade pattern analysis."""
    total_trades: int
    time_patterns: Dict[str, TimePattern]
    streak_pattern: StreakPattern
    holding_pattern: HoldingPattern
    insights: List[str]  # Human-readable insights


DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def analyze_time_patterns(trades: List[Dict], dates: Sequence[str]) -> Dict[str, TimePattern]:
    """Performance by weekday and month of entry. ``dates`` are the run's ``equity_dates``."""
    entries = [date.fromisoformat(entry_day(t, dates)) for t in trades]
    pnls = np.array([float(t.get("pnl") or 0) for t in trades])
    patterns = {}
    for dimension, names, keys in (("day_of_week", DAYS, np.array([d.weekday() for d in entries])),
                                   ("month", MONTHS, np.array([d.month - 1 for d in entries]))):
        values = {}
        for key in np.unique(keys):
            group = pnls[keys == key]
            values[names[key]] = {
                "trades": len(group),
                "win_rate": float((group > 0).mean()),
                "avg_pnl": float(group.mean()),
                "total_pnl": float(group.sum()),
            }
        average = {name: row["avg_pnl"] for name, row in values.items()}
        patterns[dimension] = TimePattern(dimension=dimension, values=values,
                                          best_period=max(average, key=average.get),
                                          worst_period=min(average, key=average.get))
    return patterns


def analyze_streaks(trades: List[Dict]) -> StreakPattern:
    """Analyze win/loss streak patterns."""
    if not trades:
        return StreakPattern(0, 0, 0, 0, 0, {})
    
    # Sort by entry date
    sorted_trades = sorted(trades, key=lambda t: t.get("EntryDate", t.get("entry_date", "")))
    
    streaks = []
    current = 0
    
    for t in sorted_trades:
        pnl = float(t.get("PnL", t.get("pnl", 0)) or 0)
        is_win = pnl > 0
        
        if current == 0:
            current = 1 if is_win else -1
        elif (is_win and current > 0) or (not is_win and current < 0):
            current += 1 if is_win else -1
        else:
            streaks.append(current)
            current = 1 if is_win else -1
    
    if current != 0:
        streaks.append(current)
    
    win_streaks = [s for s in streaks if s > 0]
    loss_streaks = [abs(s) for s in streaks if s < 0]
    
    # Distribution
    dist = defaultdict(int)
    for s in streaks:
        dist[s] += 1
    
    return StreakPattern(
        max_win_streak=max(win_streaks) if win_streaks else 0,
        max_loss_streak=max(loss_streaks) if loss_streaks else 0,
        avg_win_streak=np.mean(win_streaks) if win_streaks else 0,
        avg_loss_streak=np.mean(loss_streaks) if loss_streaks else 0,
        current_streak=current,
        streak_distribution=dict(dist),
    )


def analyze_holding(trades: List[Dict]) -> HoldingPattern:
    """Analyze holding period patterns."""
    winners_hold = []
    losers_hold = []
    hold_pnl = []
    
    for t in trades:
        pnl = float(t.get("PnL", t.get("pnl", 0)) or 0)
        bars = int(t.get("BarsHeld", t.get("bars_held", t.get("Bars", 0))) or 0)
        
        if bars > 0:
            hold_pnl.append((bars, pnl))
            if pnl > 0:
                winners_hold.append(bars)
            else:
                losers_hold.append(bars)
    
    # Find optimal holding range
    if hold_pnl:
        # Bucket by hold time
        buckets = defaultdict(list)
        for bars, pnl in hold_pnl:
            bucket = (bars // 5) * 5  # 5-bar buckets
            buckets[bucket].append(pnl)
        
        best_bucket = 0
        best_win_rate = 0
        for bucket, pnls in buckets.items():
            if len(pnls) >= 5:  # Minimum sample
                wr = sum(1 for p in pnls if p > 0) / len(pnls)
                if wr > best_win_rate:
                    best_win_rate = wr
                    best_bucket = bucket
        
        optimal_range = (best_bucket, best_bucket + 5)
    else:
        optimal_range = (0, 0)
    
    # Sample for chart
    sampled = sorted(hold_pnl, key=lambda x: x[0])[:100]
    
    return HoldingPattern(
        avg_hold_winners=np.mean(winners_hold) if winners_hold else 0,
        avg_hold_losers=np.mean(losers_hold) if losers_hold else 0,
        optimal_hold_range=optimal_range,
        hold_vs_pnl=sampled,
    )


def generate_insights(
    time_patterns: Dict[str, TimePattern],
    streak: StreakPattern,
    holding: HoldingPattern,
    trades: List[Dict]
) -> List[str]:
    """Generate human-readable insights from patterns."""
    insights = []
    
    # Day of week insight
    if "day_of_week" in time_patterns:
        dow = time_patterns["day_of_week"]
        if dow.best_period and dow.worst_period and dow.best_period != dow.worst_period:
            best_wr = dow.values.get(dow.best_period, {}).get("win_rate", 0)
            worst_wr = dow.values.get(dow.worst_period, {}).get("win_rate", 0)
            if best_wr - worst_wr > 0.1:
                insights.append(f"📅 {dow.best_period} has {best_wr*100:.0f}% win rate vs {worst_wr*100:.0f}% on {dow.worst_period}")
    
    # Month insight
    if "month" in time_patterns:
        month = time_patterns["month"]
        if month.best_period and month.worst_period and month.best_period != month.worst_period:
            best_pnl = month.values.get(month.best_period, {}).get("avg_pnl", 0)
            worst_pnl = month.values.get(month.worst_period, {}).get("avg_pnl", 0)
            if best_pnl > 0 and worst_pnl < 0:
                insights.append(f"📆 Best month: {month.best_period} (avg ${best_pnl:,.0f}), Worst: {month.worst_period} (avg ${worst_pnl:,.0f})")
    
    # Streak insight
    if streak.max_win_streak >= 5:
        insights.append(f"🔥 Max win streak: {streak.max_win_streak} trades")
    if streak.max_loss_streak >= 5:
        insights.append(f"⚠️ Max loss streak: {streak.max_loss_streak} trades - consider position sizing rules")
    
    # Current streak insight
    if abs(streak.current_streak) >= 3:
        if streak.current_streak > 0:
            insights.append(f"📈 Currently on {streak.current_streak}-trade win streak")
        else:
            insights.append(f"📉 Currently on {abs(streak.current_streak)}-trade loss streak")
    
    # Holding insight
    if holding.avg_hold_winners > 0 and holding.avg_hold_losers > 0:
        if holding.avg_hold_winners > holding.avg_hold_losers * 1.5:
            insights.append(f"✅ Good! Winners held {holding.avg_hold_winners:.1f} bars vs losers {holding.avg_hold_losers:.1f} bars")
        elif holding.avg_hold_losers > holding.avg_hold_winners * 1.5:
            insights.append(f"⚠️ Losers held longer ({holding.avg_hold_losers:.1f} bars) than winners ({holding.avg_hold_winners:.1f} bars)")
    
    if holding.optimal_hold_range[0] > 0:
        insights.append(f"📊 Optimal holding period: {holding.optimal_hold_range[0]}-{holding.optimal_hold_range[1]} bars")
    
    # Overall trade stats
    if trades:
        total_pnl = sum(float(t.get("PnL", t.get("pnl", 0)) or 0) for t in trades)
        winners = sum(1 for t in trades if (t.get("PnL", t.get("pnl", 0)) or 0) > 0)
        win_rate = winners / len(trades) if trades else 0
        if win_rate > 0.6:
            insights.append(f"💪 Strong win rate: {win_rate*100:.0f}%")
        elif win_rate < 0.4:
            insights.append(f"⚠️ Low win rate ({win_rate*100:.0f}%) - review entry criteria")
    
    return insights


def run_pattern_analysis(trades: List[Dict], dates: Sequence[str]) -> TradePatternAnalysis:
    """Patterns in the account's trades. ``dates`` are the run's ``equity_dates``: trades point into them."""
    trades = account_trades(trades)
    if not trades:
        return TradePatternAnalysis(
            total_trades=0,
            time_patterns={},
            streak_pattern=StreakPattern(0, 0, 0, 0, 0, {}),
            holding_pattern=HoldingPattern(0, 0, (0, 0), []),
            insights=["No trades to analyze"],
        )
    time_patterns = analyze_time_patterns(trades, dates)
    streak = analyze_streaks(trades)
    holding = analyze_holding(trades)
    return TradePatternAnalysis(
        total_trades=len(trades),
        time_patterns=time_patterns,
        streak_pattern=streak,
        holding_pattern=holding,
        insights=generate_insights(time_patterns, streak, holding, trades),
    )
