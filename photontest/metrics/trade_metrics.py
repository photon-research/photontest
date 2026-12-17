"""
Trade-Level Metrics - Statistics based on individual trades

Invariants / gotchas:
- If per-trade `mae_pnl` / `mfe_pnl` are present (engine-emitted), MAE/MFE use those;
  fallback is a legacy realized-PnL proxy. The engine emits them as signed fractions of
  the entry value, so they are turned into money (x |shares| x entry_price x point_value)
  before the percent-of-capital read.
- Turnover/TotalCosts/CostDragPctYr read two trade shapes. Advanced-engine trades carry
  `direct_costs` and a signed `slippage` (its PnL effect, adverse fills negative), so the cost
  is `direct_costs - slippage`. Protocol-engine trades carry `commission` and `slippage` as a
  positive cost, so the cost is `commission + slippage`.
- No result shape exposes a complete fill list, so these metrics use closed trade records plus,
  where the result has them (protocol engine), `open_positions` entry fills and entry costs.
  Advanced-engine results expose no open positions: a position still open at the end, or the
  remaining lots after a partial reduction, are not counted there.
"""
import numpy as np
from typing import Dict, Any


def _excursion_money(trade, key):
    """The trade's engine excursion (a signed fraction of the entry value) in money, or None."""
    try:
        value = float(trade.get(key)) * abs(float(trade.get("shares"))) * float(trade.get("entry_price")) \
            * float(trade.get("point_value") or 1.0)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


class TradeMetrics:
    """Trade-level statistics calculation"""
    
    def __init__(self, calculator):
        self.calc = calculator
        self.trade_df = calculator.get_trade_data()
    
    def calculate(self) -> Dict[str, Any]:
        """Calculate all trade metrics"""
        metrics = {}
        
        if self.trade_df.empty or len(self.calc.trades) == 0:
            metrics = self._empty_trade_metrics()
            metrics.update(self._cost_metrics())
            return metrics
        
        # Basic trade counts
        num_trades = len(self.calc.trades)
        metrics['Exits'] = num_trades
        metrics['Trades'] = num_trades
        # Normalized activity: trades per year based on the effective
        # backtest length and configured periods_per_year.
        years = float(self.calc.periods) / float(self.calc.periods_per_year) if self.calc.periods_per_year > 0 else 0.0
        metrics['Trades_per_year'] = (num_trades / years) if years > 0.0 else 0.0
        wins, losses = self._count_wins_losses()
        metrics['_wins'] = wins
        metrics['_losses'] = losses
        metrics['PctWins'] = wins / len(self.calc.trades) if len(self.calc.trades) > 0 else 0.0
        
        # Trade expectancy and averages
        metrics['Expectancy'] = self._expectancy()
        metrics['Expectancy_1Y'] = self._expectancy_1y()
        metrics['AvgWin'] = self._avg_win()
        metrics['AvgLoss'] = self._avg_loss()
        
        # Trade duration
        metrics['WinLen'] = self._avg_win_length()
        metrics['LossLen'] = self._avg_loss_length()
        
        # Profit factor
        metrics['ProfitFactor'] = self._profit_factor()
        
        # Tharp's System Quality Number
        metrics['TharpSQN'] = self._tharp_sqn()
        
        # MAE/MFE (simplified)
        metrics['MAE'] = self._mae()
        metrics['MFE'] = self._mfe()

        metrics.update(self._cost_metrics())
        return metrics

    def _cost_metrics(self) -> Dict[str, float]:
        """Turnover (annual fill notional / mean equity, in times per year), TotalCosts
        (commission plus adverse slippage, in money) and CostDragPctYr (annual costs as a
        percentage of mean equity)."""
        notional = 0.0
        costs = 0.0
        for trade in self.calc.trades:
            point_value = float(trade.get('point_value', 1.0) or 1.0)
            prices = abs(float(trade.get('entry_price') or 0.0)) + abs(float(trade.get('exit_price') or 0.0))
            notional += abs(float(trade.get('shares') or 0.0)) * prices * point_value
            if 'direct_costs' in trade:
                costs += float(trade.get('direct_costs') or 0.0) - float(trade.get('slippage') or 0.0)
            else:
                costs += float(trade.get('commission') or 0.0) + float(trade.get('slippage') or 0.0)
        for position in self.calc.results.get('open_positions') or []:
            point_value = float(position.get('point_value', 1.0) or 1.0)
            notional += abs(float(position.get('shares') or 0.0)) * abs(float(position.get('fill_price') or 0.0)) * point_value
            costs += float(position.get('entry_commission') or 0.0) + float(position.get('entry_slippage') or 0.0)
        years = float(self.calc.periods) / float(self.calc.periods_per_year) if self.calc.periods_per_year > 0 else 0.0
        mean_equity = float(np.mean(self.calc.equity_curve)) if len(self.calc.equity_curve) else 0.0
        if years <= 0.0 or not mean_equity > 0.0:
            turnover = drag = float('nan') if notional or costs else 0.0
        else:
            turnover = notional / years / mean_equity
            drag = costs / years / mean_equity * 100.0
        return {'Turnover': turnover, 'TotalCosts': costs, 'CostDragPctYr': drag}
    
    def _empty_trade_metrics(self) -> Dict[str, Any]:
        """Keep activity counts at zero; trade statistics require a sample"""
        return {
            'Exits': 0,
            'Trades': 0,
            'Trades_per_year': 0.0,
            '_wins': 0,
            '_losses': 0,
            'PctWins': float('nan'),
            'Expectancy': float('nan'),
            'Expectancy_1Y': float('nan'),
            'AvgWin': float('nan'),
            'AvgLoss': float('nan'),
            'WinLen': float('nan'),
            'LossLen': float('nan'),
            'ProfitFactor': float('nan'),
            'TharpSQN': float('nan'),
            'MAE': float('nan'),
            'MFE': float('nan')
        }
    
    def _count_wins_losses(self) -> tuple:
        """Count winning and losing trades"""
        wins = 0
        losses = 0
        
        for trade in self.calc.trades:
            pnl = trade.get('pnl', 0)
            if pnl is None:
                pnl = 0
            
            if pnl > 0:
                wins += 1
            elif pnl < 0:
                losses += 1
        
        return wins, losses
    
    def _expectancy(self) -> float:
        """Average trade expectancy as % of capital used per trade."""
        return self._mean_trade_pct(self.calc.trades)

    @staticmethod
    def _trade_pcts(trades):
        values = []
        for trade in trades:
            pnl = trade.get('pnl', 0)
            entry_price = trade.get('entry_price')
            shares = trade.get('shares')
            if pnl is None or entry_price is None or shares is None:
                continue
            capital_used = abs(shares) * entry_price * float(trade.get('point_value', 1.0) or 1.0)
            if capital_used > 0:
                values.append(pnl / capital_used * 100.0)
        return values

    @classmethod
    def _mean_trade_pct(cls, trades) -> float:
        values = cls._trade_pcts(trades)
        return float(np.mean(values)) if values else float('nan')

    def _expectancy_1y(self) -> float:
        """Expectancy of the trades that exited in the last year of bars (MET-01), % of
        capital used per trade. A trade is dated by its exit bar index on the result's bar axis
        (the intraday bars when the curve was aggregated to days); undated trades are left out."""
        n_days = len(self.calc.equity_curve)
        bar_curve = self.calc.results.get("equity_curve_bars")
        n_bars = len(bar_curve if bar_curve is not None else self.calc.equity_curve)
        first_bar = n_bars - self.calc.periods_per_year * n_bars / max(n_days, 1)
        recent_trades = []
        for trade in self.calc.trades:
            exit_bar = next(
                (trade[key] for key in ("exit_bar_idx", "exit_date_idx", "exit_date") if key in trade),
                None,
            )
            if (isinstance(exit_bar, (int, np.integer)) and not isinstance(exit_bar, bool)
                    and exit_bar >= first_bar):
                recent_trades.append(trade)
        return self._mean_trade_pct(recent_trades)
    
    def _avg_win(self) -> float:
        """Average winning return on the capital used by each trade."""
        return self._mean_trade_pct([
            trade for trade in self.calc.trades if (trade.get('pnl') or 0) > 0
        ])

    def _avg_loss(self) -> float:
        """Average losing return as a positive percentage of each trade's capital."""
        return -self._mean_trade_pct([
            trade for trade in self.calc.trades if (trade.get('pnl') or 0) < 0
        ])

    def _avg_win_length(self) -> float:
        """Average length of winning trades"""
        win_lengths = []
        for trade in self.calc.trades:
            pnl = trade.get('pnl', 0)
            bars_held = trade.get('bars_held', 1)
            if pnl is not None and pnl > 0:
                win_lengths.append(bars_held)
        
        return np.mean(win_lengths) if win_lengths else float('nan')
    
    def _avg_loss_length(self) -> float:
        """Average length of losing trades"""
        loss_lengths = []
        for trade in self.calc.trades:
            pnl = trade.get('pnl', 0)
            bars_held = trade.get('bars_held', 1)
            if pnl is not None and pnl < 0:
                loss_lengths.append(bars_held)
        
        return np.mean(loss_lengths) if loss_lengths else float('nan')
    
    def _profit_factor(self) -> float:
        """Profit Factor (Gross Profit / Gross Loss)"""
        gross_profit = 0.0
        gross_loss = 0.0
        
        for trade in self.calc.trades:
            pnl = trade.get('pnl', 0)
            if pnl is not None:
                if pnl > 0:
                    gross_profit += pnl
                elif pnl < 0:
                    gross_loss += abs(pnl)
        
        if gross_loss > 0:
            return gross_profit / gross_loss
        # If no losses but there are profits, PF is effectively infinite
        if gross_profit > 0:
            return float('inf')
        return float('nan')
    
    def _tharp_sqn(self) -> float:
        """Van Tharp's System Quality Number"""
        if not self.calc.trades:
            return float('nan')
        
        trade_pcts = self._trade_pcts(self.calc.trades)

        if len(trade_pcts) <= 1:
            return float('nan')
        
        avg_trade_pct = np.mean(trade_pcts)
        std_trade_pct = np.std(trade_pcts, ddof=0)
        
        if std_trade_pct == 0:
            return float('nan')
        
        return np.sqrt(len(trade_pcts)) * avg_trade_pct / std_trade_pct
    
    def _mae(self) -> float:
        """Maximum Adverse Excursion (percent of initial capital)."""
        if not self.calc.trades or not self.calc.initial_capital:
            return 0.0
        # Prefer engine-emitted intratrade excursions when present.
        mae_pcts = []
        for trade in self.calc.trades:
            mae_pnl = _excursion_money(trade, "mae_pnl")
            if mae_pnl is None:
                continue
            mae_pcts.append(abs(min(0.0, mae_pnl)) / float(self.calc.initial_capital) * 100.0)
        if mae_pcts:
            return float(np.max(mae_pcts))
        # Fallback (legacy): treat MAE as largest realized loss magnitude.
        legacy = []
        for trade in self.calc.trades:
            pnl = trade.get("pnl", 0)
            if pnl is not None and pnl < 0:
                legacy.append(abs(float(pnl)) / float(self.calc.initial_capital) * 100.0)
        return float(np.max(legacy)) if legacy else 0.0
    
    def _mfe(self) -> float:
        """Maximum Favorable Excursion (percent of initial capital)."""
        if not self.calc.trades or not self.calc.initial_capital:
            return 0.0
        # Prefer engine-emitted intratrade excursions when present.
        mfe_pcts = []
        for trade in self.calc.trades:
            mfe_pnl = _excursion_money(trade, "mfe_pnl")
            if mfe_pnl is None:
                continue
            mfe_pcts.append(max(0.0, mfe_pnl) / float(self.calc.initial_capital) * 100.0)
        if mfe_pcts:
            return float(np.max(mfe_pcts))
        # Fallback (legacy): treat MFE as largest realized gain.
        legacy = []
        for trade in self.calc.trades:
            pnl = trade.get("pnl", 0)
            if pnl is not None and pnl > 0:
                legacy.append(float(pnl) / float(self.calc.initial_capital) * 100.0)
        return float(np.max(legacy)) if legacy else 0.0
