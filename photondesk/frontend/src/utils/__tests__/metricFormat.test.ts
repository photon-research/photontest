import { describe, it, expect } from "vitest";
import {
  fixed,
  int,
  keyPctFromFraction,
  money,
  moneyCents,
  num2,
  pctRaw,
  formatMetric,
  metricLabel,
  metricPolarity,
  metricDelta,
  extendedMetricsToDisplay,
  METRIC_META,
  METRIC_GROUPS,
} from "../metricFormat";

describe("metricFormat", () => {
  it("formats Expectancy once-correctly (already a percent, append %)", () => {
    // Real stored value 0.695 means 0.70% per trade — NOT 69.5%, NOT a bare number.
    expect(formatMetric("Expectancy", 0.6952)).toBe("0.70%");
    expect(formatMetric("Expectancy", 1.2345)).toBe("1.23%");
  });

  it("formats a fraction-based pct metric (CAGR) with ×100", () => {
    expect(formatMetric("CAGR", 0.0544)).toBe("5.4%");
  });

  it("formats an already-percent metric (MaxDD) without ×100", () => {
    expect(formatMetric("MaxDD", 10.695)).toBe("10.7%");
  });

  it("formats the win-rate fraction (PctWins) as a percent", () => {
    expect(formatMetric("PctWins", 0.40625)).toBe("40.6%");
  });

  it("formats a ratio metric (Sharpe) to two decimals", () => {
    expect(formatMetric("Sharpe", 1.4239)).toBe("1.42");
  });

  it("formats an integer metric (Trades) as a whole number", () => {
    expect(formatMetric("Trades", 142.4)).toBe("142");
  });

  it("falls back to a two-decimal number for unknown keys", () => {
    expect(formatMetric("SomeNewEngineMetric", 3.14159)).toBe("3.14");
  });

  it("exposes labels, polarity, and group for known metrics", () => {
    expect(metricLabel("MaxDD")).toBe("Worst fall");
    expect(metricLabel("PctWins")).toBe("Winners");
    expect(metricLabel("Trades_per_year")).toBe("Trades/Yr");
    expect(metricLabel("AvgExposure")).toBe("AvgExp");
    expect(metricPolarity("MaxDD")).toBe("lower");
    expect(METRIC_META.CAGR.group).toBe("Return");
    expect(METRIC_META.Sharpe.group).toBe("Risk");
    expect(METRIC_META.Expectancy.group).toBe("Trade");
  });

  it("defaults label/polarity for unknown keys", () => {
    expect(metricLabel("Mystery")).toBe("Mystery");
    expect(metricPolarity("Mystery")).toBe("neutral");
  });

  it("covers every group with at least one metric", () => {
    for (const group of METRIC_GROUPS) {
      const has = Object.values(METRIC_META).some((m) => m.group === group);
      expect(has).toBe(true);
    }
  });

  // X9: each metric carries a plain-English explanation surfaced as a tooltip.
  it("exposes a human description for headline metrics (X9)", () => {
    for (const key of ["CAGR", "Sharpe", "MaxDD", "PctWins", "ProfitFactor", "Calmar"]) {
      expect(METRIC_META[key].desc?.length).toBeGreaterThan(0);
    }
  });

  // X7: the previously orphaned extended metrics are now first-class registry
  // entries so FullStatsTable/KpiCards format, label, group, and color them
  // consistently with every other metric.
  describe("orphaned extended metrics (X7)", () => {
    it("registers Recovery Factor as a higher-is-better Risk ratio", () => {
      expect(METRIC_META.RecoveryFactor.group).toBe("Risk");
      expect(metricPolarity("RecoveryFactor")).toBe("higher");
      expect(metricLabel("RecoveryFactor")).toBe("Recovery Factor");
      // Ratio → plain two-decimal number.
      expect(formatMetric("RecoveryFactor", 2.345)).toBe("2.35");
      expect(METRIC_META.RecoveryFactor.desc?.length).toBeGreaterThan(0);
    });

    it("registers Max Consecutive Wins as a neutral Trade count", () => {
      expect(METRIC_META.MaxConsecWins.group).toBe("Trade");
      expect(metricPolarity("MaxConsecWins")).toBe("neutral");
      expect(metricLabel("MaxConsecWins")).toBe("Max Consec. Wins");
      // Whole-number count.
      expect(formatMetric("MaxConsecWins", 7)).toBe("7");
    });

    it("registers Max Consecutive Losses as a lower-is-better Trade count", () => {
      expect(METRIC_META.MaxConsecLosses.group).toBe("Trade");
      expect(metricPolarity("MaxConsecLosses")).toBe("lower");
      expect(metricLabel("MaxConsecLosses")).toBe("Max Consec. Losses");
      expect(formatMetric("MaxConsecLosses", 4)).toBe("4");
    });
  });
});

// X7: map the snake_case ExtendedMetrics payload from /extended-metrics onto the
// canonical registry keys. Only the genuinely orphaned metrics (recovery factor,
// W/L streaks) are returned by that endpoint.
describe("extendedMetricsToDisplay (X7)", () => {
  const EXT = {
    recovery_factor: 2.34,
    max_consecutive_wins: 7,
    max_consecutive_losses: 4,
  };

  it("maps recovery factor and W/L streaks to registry keys", () => {
    const out = extendedMetricsToDisplay(EXT);
    expect(out.RecoveryFactor).toBe(2.34);
    expect(out.MaxConsecWins).toBe(7);
    expect(out.MaxConsecLosses).toBe(4);
  });

  it("does not surface metrics the engine `metrics` dict already provides", () => {
    const out = extendedMetricsToDisplay(EXT);
    expect(out.Sortino).toBeUndefined();
    expect(out.Calmar).toBeUndefined();
    expect(out.Expectancy).toBeUndefined();
    expect(out.AvgWin).toBeUndefined();
    expect(out.AvgLoss).toBeUndefined();
  });

  it("returns an empty object for null/undefined input", () => {
    expect(extendedMetricsToDisplay(null)).toEqual({});
    expect(extendedMetricsToDisplay(undefined)).toEqual({});
  });

  it("omits non-finite values so no surface renders NaN", () => {
    const out = extendedMetricsToDisplay({
      ...EXT,
      recovery_factor: NaN,
      max_consecutive_wins: 7,
    } as never);
    expect(out.RecoveryFactor).toBeUndefined();
    expect(out.MaxConsecWins).toBe(7);
  });
});

// X9: run-to-run KPI deltas. metricDelta compares a current value against a
// previous run's value and reports the signed change plus whether the change is
// an improvement for that metric's polarity.
describe("metricDelta (X9)", () => {
  it("returns null when there is no previous value", () => {
    expect(metricDelta("Sharpe", 1.2, undefined)).toBeNull();
    expect(metricDelta("Sharpe", 1.2, null)).toBeNull();
  });

  it("returns null when the change is negligible (no flicker on identical reruns)", () => {
    expect(metricDelta("Sharpe", 1.2, 1.2)).toBeNull();
  });

  it("marks a rising higher-is-better metric as an improvement", () => {
    const d = metricDelta("Sharpe", 1.05, 0.87);
    expect(d).not.toBeNull();
    expect(d!.diff).toBeCloseTo(0.18, 6);
    expect(d!.improved).toBe(true);
    expect(d!.text).toBe("+0.18");
  });

  it("marks a falling higher-is-better metric as a regression", () => {
    const d = metricDelta("CAGR", 0.05, 0.08);
    expect(d).not.toBeNull();
    expect(d!.improved).toBe(false);
    // CAGR is a fraction shown ×100, so the delta is formatted in the same units.
    expect(d!.text).toBe("-3.0%");
  });

  it("treats a falling lower-is-better metric (MaxDD) as an improvement", () => {
    const d = metricDelta("MaxDD", 8, 12);
    expect(d).not.toBeNull();
    expect(d!.improved).toBe(true);
    expect(d!.text).toBe("-4.0%");
  });

  it("treats a rising lower-is-better metric (MaxDD) as a regression", () => {
    const d = metricDelta("MaxDD", 15, 10);
    expect(d!.improved).toBe(false);
    expect(d!.text).toBe("+5.0%");
  });

  it("never reports a neutral metric as improved/regressed", () => {
    const d = metricDelta("Trades", 150, 100);
    expect(d).not.toBeNull();
    expect(d!.improved).toBeNull();
    expect(d!.text).toBe("+50");
  });
});

describe("a number that rounds to nothing", () => {
  it("has no sign, in any unit", () => {
    expect([pctRaw(-0.001), keyPctFromFraction(-0.0001), num2(-0.004), money(-0.3), moneyCents(-0.001), int(-0.2), fixed(-0, 1)])
      .toEqual(["0.00%", "0.0%", "0.00", "0", "0.00", "0", "0.0"]);
    expect([fixed(-0.05, 2), money(-1200), fixed(-Infinity, 1)]).toEqual(["-0.05", (-1200).toLocaleString(), "-Infinity"]);
  });
});
