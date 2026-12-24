// G4 Rolling (plan 4.4): how the run's numbers moved over time. Equity:
// drawdown, Sharpe and CAGR over the trailing 3, 6 and 12 months. Trades:
// expectancy, profit factor and win rate of the last 20, 50 and 100 trades.
// Values are computed over the whole run and shown for the results period
// (a window can reach back before the period starts).

import { useMemo } from "react";
import LineChart, { type LineSeries } from "./LineChart";
import { useSettingsStore } from "@/stores/settingsStore";
import { colorForIndex } from "@/constants/tokens";
import { dailyCloses, rollingEquityStats, rollingTradeStats, type RollingEquity, type RollingTrades } from "@/utils/rolling";
import { earned, growth } from "@/utils/returns";
import { ALL_PERIOD, day, primaryCurveKey, resolveWindow, tradeExitIndex, type ResultWindow } from "@/utils/resultPeriod";
import type { EquitySeries, TradeRecord } from "@/types/run";

const MONTHS = [3, 6, 12] as const;
const TRADE_COUNTS = [20, 50, 100] as const;

interface Props {
  equitySeries: EquitySeries | null;
  trades?: TradeRecord[] | null;
  window?: ResultWindow | null;
}

/** Points whose date falls inside the window. */
function clip(x: string[], y: (number | null)[], win: ResultWindow): { x: string[]; y: (number | null)[] } {
  const keep = x.map((d, i) => [day(d), i] as const).filter(([d]) => d >= win.start && d <= win.end).map(([, i]) => i);
  return { x: keep.map((i) => x[i]), y: keep.map((i) => y[i]) };
}

export default function RollingTab({ equitySeries, trades, window: windowProp }: Props) {
  const colorBlindSafe = useSettingsStore((s) => s.colorBlindSafe);
  const win = useMemo(() => windowProp ?? resolveWindow(ALL_PERIOD, equitySeries), [windowProp, equitySeries]);

  const equity = useMemo(() => {
    if (!equitySeries) return null;
    const key = primaryCurveKey(equitySeries.curves);
    if (!key) return null;
    const own = earned(equitySeries, key);
    const closes = dailyCloses(equitySeries.dates, growth(own), equitySeries.session_labels);
    const perYear = equitySeries.trading_days_per_year ?? 252;
    return MONTHS.map((m) => ({ months: m, stats: rollingEquityStats(closes, m, perYear, own.added) }));
  }, [equitySeries]);

  const tradeStats = useMemo(() => {
    if (!equitySeries || !trades?.length) return null;
    const dated = trades
      .filter((t) => !t.is_tracker && t.account_participating !== false)
      .map((t) => ({ t, idx: tradeExitIndex(t) }))
      .filter((r): r is { t: TradeRecord; idx: number } => r.idx !== null && r.idx < equitySeries.dates.length)
      .sort((a, b) => a.idx - b.idx);
    const exits = dated.map((r) => equitySeries.dates[r.idx]);
    return TRADE_COUNTS.map((n) => ({ n, stats: rollingTradeStats(dated.map((r) => r.t), exits, n) }));
  }, [equitySeries, trades]);

  if (!equitySeries || !equity || !win) {
    return <div className="h-full flex items-center justify-center text-tiny text-slate-500">No equity data</div>;
  }

  const eqSeries = (pick: (s: RollingEquity) => (number | null)[]): LineSeries[] =>
    equity.map(({ months, stats }, i) => ({ name: `${months} months`, color: colorForIndex(i, colorBlindSafe), ...clip(stats.days, pick(stats), win) }));
  const trSeries = (pick: (s: RollingTrades) => (number | null)[]): LineSeries[] =>
    (tradeStats ?? []).map(({ n, stats }, i) => ({
      name: `last ${n} trades`,
      color: colorForIndex(i, colorBlindSafe),
      ...clip(stats.x, pick(stats).map((v) => (v === null || Number.isFinite(v) ? v : null)), win),
    }));

  return (
    <div data-testid="rolling-tab">
      <div className="px-3 pt-2 text-mini text-slate-500">
        Each point covers the months or trades up to that date, so a window can start before the period. Daily closes; Sharpe and CAGR are annualized as in the engine metrics.
      </div>
      <LineChart testId="rolling-drawdown" title="Rolling max drawdown" note="Deepest fall below the running peak inside the window" filename="rolling-max-drawdown" series={eqSeries((s) => s.maxDD)} ySuffix="%" />
      <LineChart testId="rolling-sharpe" title="Rolling Sharpe" note="Daily returns, annualized" filename="rolling-sharpe" series={eqSeries((s) => s.sharpe)} zeroLine />
      <LineChart testId="rolling-cagr" title="Rolling CAGR" note="Return over the window, annualized" filename="rolling-cagr" series={eqSeries((s) => s.cagr)} ySuffix="%" zeroLine />
      {tradeStats === null ? (
        <div className="px-3 py-4 text-mini text-slate-500">No closed trades</div>
      ) : (
        <>
          <LineChart testId="rolling-expectancy" title="Expectancy of the last N trades" note="Average P&L per trade, % of the capital the trade used" filename="rolling-expectancy" series={trSeries((s) => s.expectancy)} ySuffix="%" zeroLine />
          <LineChart testId="rolling-pf" title="Profit factor of the last N trades" note="Gross profit / gross loss; no point while the window has no loss" filename="rolling-profit-factor" series={trSeries((s) => s.profitFactor)} />
          <LineChart testId="rolling-winrate" title="Win rate of the last N trades" filename="rolling-win-rate" series={trSeries((s) => s.winRate)} ySuffix="%" />
        </>
      )}
    </div>
  );
}
