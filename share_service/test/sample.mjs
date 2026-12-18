// A made-up page in the shape `photontest share` sends (photontest/share.py build_payload).
export function samplePayload() {
  const t = [];
  const v = [];
  const b = [];
  const start = Date.UTC(2018, 0, 2);
  for (let i = 0; i < 600; i += 1) {
    t.push(new Date(start + i * 2 * 86400000).toISOString().slice(0, 10));
    v.push(Math.round((100 * Math.exp(i * 0.0011) * (1 + 0.04 * Math.sin(i / 17))) * 1000) / 1000);
    b.push(Math.round((100 * Math.exp(i * 0.0008) * (1 + 0.07 * Math.sin(i / 23))) * 1000) / 1000);
  }
  return {
    v: 1,
    kind: "backtest",
    title: "Classic ETF Portfolio",
    made_with: { photontest: "0.10.2", core: "rust" },
    period: { first: t[0], last: t[t.length - 1], bars: "daily" },
    metrics: { annual_return: 0.110227, max_drawdown: 0.115565, sharpe: 1.194899, total_return: 0.9, trades: 3119,
      win_rate: 0.61 },
    equity: { t, v },
    benchmark: { name: "SPY", v: b, metrics: { annual_return: 0.101945, max_drawdown: 0.551895, sharpe: 0.593712,
      total_return: 0.6 } },
    years: [{ y: 2018, r: 0.18, b: 0.02, part: true }, { y: 2019, r: 0.141, b: -0.05 }, { y: 2020, r: -0.02, b: 0.11 },
      { y: 2021, r: 0.07, b: 0.2, part: true }],
    strategies: [
      { name: "Rotation", trades: 688, annual_return: 0.0466, max_drawdown: 0.088, sharpe: 0.85 },
      { name: "QqqDip", trades: 226, annual_return: 0.0178, max_drawdown: 0.0395, sharpe: 0.69 },
    ],
    trades: { count: 3119, long: 3119, short: 0, per_year: 157.1, win_rate: 0.61, profit_factor: 1.8,
      avg_trade: 0.0021, avg_hold_days: 6.4, symbols: 9, top: [["SPY", 900], ["QQQ", 700]] },
    settings: [["DataFile", "quickstart_etfs.parquet"], ["BarSize", "Daily"], ["Leverage", "1"]],
    script: null,
    public: false,
  };
}
