"""
Trade-Level Metrics - Statistics based on individual trades

Invariants / gotchas:
- MAE/MFE are the single worst and best point any trade reached, its exit included, in percent of the starting money.
  They need a run that recorded them (`track_excursions`); without that they are not available.
- Turnover/TotalCosts/CostDragPctYr read two trade shapes. Advanced-engine trades carry
  `direct_costs` and a signed `slippage` (its PnL effect, adverse fills negative), so the cost
  is `direct_costs - slippage`. Protocol-engine trades carry `commission` and `slippage` as a
  positive cost, so the cost is `commission + slippage`.
- No result shape exposes a complete fill list, so these metrics use closed trade records plus,
  where the result has them (protocol engine), `open_positions` entry fills and entry costs.
  Advanced-engine results expose no open positions: a position still open at the end, or the
  remaining lots after a partial reduction, are not counted there.
"""
from collections import defaultdict
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np


_CLOSED_BY = {"market": "exit rule", "eod": "end of data", "end_of_data": "end of data", "data_ended": "end of data",
              "target": "target change"}


def closed_by(kind: Any) -> str:
    """An engine exit kind in words. ``market`` is any rule that closes at the next price, a time limit included."""
    return _CLOSED_BY.get(kind, str(kind).replace("_", " "))


def _above_price(paid: float, price: float) -> float:
    """How far the fill ``paid`` lies above its price. Rounding is no cost, so the price is first rounded as the fill was: to
    the decimals the fill has. A fill that was not rounded has more than the eight looked for."""
    for decimals in range(2, 9):
        if abs(round(paid, decimals) - paid) <= 1e-12 * abs(paid):
            return round(round(paid, decimals) - round(price, decimals), decimals)
    return paid - price


#: What a trade carries when its run converted currencies: what it cost and brought in the account's money, by the core,
#: and the rates of its two fills.
CURRENCY_FACTS = ("entry_value", "exit_value", "entry_rate", "exit_rate")


def trade_facts(trade: Mapping[str, Any]) -> dict[str, Any]:
    """What every screen says about a trade, in money: ``commission`` and ``slippage_cost`` paid, the ``worst_point`` and
    ``best_point`` of its profit from the entry to the exit (only when the run recorded them), and ``closed_by``."""
    engine = "direct_costs" in trade  # its slippage is an effect on the profit, so a cost is negative
    slipped = float(trade.get("slippage") or 0.0) * (-1.0 if engine else 1.0)
    if slipped and trade.get("raw_entry_price") and trade.get("raw_exit_price"):
        lost = [_above_price(trade[f"{leg}_price"], trade[f"raw_{leg}_price"]) * trade.get(f"{leg}_rate", 1.0) for leg in ("entry", "exit")]
        slipped = (lost[0] - lost[1]) * trade["shares"] * (-1 if trade.get("side") == "short" else 1) * float(trade.get("point_value") or 1.0)
    paid = ["direct_costs"] if engine else ["commission"] if "commission" in trade else ["entry_commission", "exit_commission"]
    facts = {"commission": sum(float(trade.get(key) or 0.0) for key in paid),
             "slippage_cost": 0.0 + slipped}
    for name, key in (("worst_point", "mae_pnl"), ("best_point", "mfe_pnl")):
        value = trade.get(name)
        if value is None and trade.get(key) is not None:  # the engine's are signed fractions of the entry value
            value = float(trade[key]) * trade["entry_value"] if "entry_value" in trade else float(trade[key]) * abs(float(
                trade.get("shares") or "nan")) * float(trade.get("entry_price") or "nan") * float(trade.get("point_value") or 1.0)
        if value is not None and np.isfinite(value):
            facts[name] = float(value)
    kind = trade.get("exit_kind")
    return {**facts, **({"closed_by": closed_by(kind)} if kind else {})}


def _bars(row: Mapping[str, Any]) -> range:
    """The bars of a result row as a target strategy numbers them, from the first data bar. A date window's row holds
    fewer bars than the target records it carries."""
    first, curve = int(row.get("source_bar_offset") or 0), row.get("equity_curve_bars") or row.get("equity_curve")
    return range(first, first + len(curve) if curve is not None and len(curve) else 2**62)


def own_fills(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The fills of a target strategy inside the row's bars."""
    bars = _bars(row)
    return [fill for fill in (row.get("target") or {}).get("fills") or [] if int(fill["bar_index"]) in bars]


def _price_costs(fills: Iterable[Mapping[str, Any]]) -> dict[tuple, float]:
    """What one unit lost against its price in the fills of a strategy, symbol, bar and direction (1 buy, -1 sell)."""
    lost, size = defaultdict(float), defaultdict(float)
    for fill in fills:
        side = 1 if fill["signed_quantity"] > 0 else -1
        key = fill["strategy_name"], fill["symbol"], int(fill["bar_index"]), side
        size[key] += abs(fill["signed_quantity"])
        lost[key] += abs(fill["signed_quantity"]) * side * _above_price(fill["execution_price"], fill["formula_price"]) * fill["point_value"]
    return {key: lost[key] / size[key] for key in lost if size[key]}


def closed_trades(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A result row's trades and, in the same shape, the positions a target strategy closed in its bars; it has fills and
    no trades. Dates are bar numbers of the row."""
    target, bars = row.get("target") or {}, _bars(row)
    fills = target.get("fills") or [] if target.get("trade_episodes") else []
    points, lost = {fill["symbol"]: fill["point_value"] for fill in fills}, _price_costs(fills)

    def slippage(item):
        name, side = (item["strategy_name"], item["symbol"]), int(item["side"])
        return -item["quantity"] * (lost.get((*name, int(item["opened_bar"]), side), 0.0)
                                    + lost.get((*name, int(item["closed_bar"]), -side), 0.0))

    return list(row.get("trades") or []) + [{
        "strategy": item["strategy_name"], "symbol": item["symbol"], "side": "long" if int(item["side"]) > 0 else "short",
        "entry_date": int(item["opened_bar"]) - bars.start, "exit_date": int(item["closed_bar"]) - bars.start,
        "entry_price": item["entry_execution_price"], "exit_price": item["exit_execution_price"],
        "shares": item["quantity"], "pnl": item["net_pnl"], "bars_held": int(item["closed_bar"]) - int(item["opened_bar"]),
        "entry_commission": item["entry_commission"], "exit_commission": item["exit_commission"],
        "direct_costs": item["entry_commission"] + item["exit_commission"],
        "slippage": slippage(item),
        "point_value": points.get(item["symbol"]) or 1.0, "exit_kind": "target",
        **{key: item[key] for key in ("point_value", "simulated", *CURRENCY_FACTS) if key in item},
    } for item in target.get("trade_episodes") or [] if int(item["closed_bar"]) in bars]


def closed_by_test_end(row: Mapping[str, Any]) -> list[bool]:
    """For each of ``closed_trades``, whether only the end of the test closed it. A target strategy's fill records say why it
    closed: what is left at the end is closed last, so a slot's last closed quantities are that fill's."""
    trades, target = closed_trades(row), row.get("target") or {}
    start, left = _bars(row).start, defaultdict(float)
    for fill in target.get("fills") or ():
        if fill["execution_boundary"] == "eod":
            left[fill["strategy_name"], fill["symbol"], int(fill["bar_index"]) - start] += fill["closed_quantity"]
    ended = [trade.get("exit_kind") == "eod" for trade in trades]
    for at in reversed(range(len(trades))):
        trade = trades[at]
        key = trade.get("strategy"), trade.get("symbol"), trade.get("exit_date")
        if trade.get("exit_kind") == "target" and left.get(key, 0.0) > 1e-9:
            ended[at], left[key] = True, left[key] - trade["shares"]
    return ended


def money_traded(trade: Mapping[str, Any], local: float) -> float:
    """What a trade bought and sold, in the account's money: the core's numbers when it converted currencies, else ``local``."""
    return trade["entry_value"] + trade["exit_value"] if "entry_value" in trade else local


def currency_profit(trades: Iterable[Mapping[str, Any]]) -> float:
    """The part of closed trades' profit that the exchange rates made, as RealTest's NetFx: the money put in, at the rate of the
    exit instead of the entry's."""
    return sum(trade["entry_value"] * (trade["exit_rate"] / trade["entry_rate"] - 1.0) * (-1 if trade.get("side") == "short" else 1)
               for trade in trades if "entry_value" in trade)


def in_account_money(closes: Any, currency: Mapping[str, Any] | None) -> Any:
    """A symbol's closes in the account's money, by the ``currency`` block of a result that converted currencies."""
    import pandas as pd

    row = None if closes is None or not currency else currency["rates"].get(currency["symbols"].get(closes.name))
    if row is None:
        return closes
    days = pd.DatetimeIndex(closes.index)
    rate = pd.Series(row, pd.DatetimeIndex(currency["dates"])).groupby(level=0).last()
    return closes * rate.reindex((days.tz_localize(None) if days.tz is not None else days).normalize()).to_numpy()


def best_share(profits: Iterable[float], count: int = 5) -> float | None:
    """The part of all winning trades' profit that the ``count`` best trades made; None without a winner."""
    won = sorted((float(profit) for profit in profits if profit and profit > 0), reverse=True)
    return sum(won[:count]) / sum(won) if won else None


def traded_and_paid(trades: Iterable[Mapping[str, Any]], fills: Sequence[Mapping[str, Any]] = ()) -> tuple[float, float]:
    """The money bought and sold, and the execution costs of it: commission, and fills worse than their price. A target
    strategy's are counted from its ``fills``, not from its closed positions."""
    notional = costs = 0.0
    for fill in fills:
        size = abs(fill['signed_quantity']) * fill['point_value']
        notional += size * abs(fill['execution_price'])
        costs += fill['commission'] + _above_price(fill['execution_price'], fill['formula_price']) * fill['signed_quantity'] * fill['point_value']
    for trade in trades:
        if fills and trade.get('exit_kind') == 'target':
            continue
        prices = abs(float(trade.get('entry_price') or 0.0)) + abs(float(trade.get('exit_price') or 0.0))
        notional += money_traded(trade, abs(float(trade.get('shares') or 0.0)) * prices * float(trade.get('point_value', 1.0) or 1.0))
        facts = trade_facts(trade)
        costs += facts['commission'] + facts['slippage_cost']
    return notional, costs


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
        
        metrics['MAE'] = self._point('worst_point')
        metrics['MFE'] = self._point('best_point')

        metrics.update(self._cost_metrics())
        return metrics

    def _cost_metrics(self) -> Dict[str, float]:
        """Turnover (annual fill notional / mean equity, in times per year), TotalCosts
        (commission plus adverse slippage, in money) and CostDragPctYr (annual costs as a
        percentage of mean equity)."""
        notional, costs = traded_and_paid(self.calc.trades, own_fills(self.calc.results))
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
            capital_used = trade.get('entry_value', abs(shares) * entry_price * float(trade.get('point_value', 1.0) or 1.0))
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
    
    def _point(self, name: str) -> float:
        """The deepest worst point or the highest best point of any single trade, in percent of the starting money; NaN
        when the run did not record them."""
        points = [facts[name] for trade in self.calc.trades if name in (facts := trade_facts(trade))]
        if not points or not self.calc.initial_capital:
            return float('nan')
        return max(0.0, *points) / self.calc.initial_capital * 100.0 if name == "best_point" else (
            -min(0.0, *points) / self.calc.initial_capital * 100.0)
