# Benchmark Beta Policy

Photon can constrain portfolio beta to a named benchmark in ordinary order mode and target-position mode. The same calculation and cap projection are used in backtests and live planning.

```yaml
Settings:
    BetaBenchmark: SPY
    BetaLookback: 60
    BetaMinPeriods: 30
    MinNetBetaExposure: -0.25
    MaxNetBetaExposure: 0.75
    MaxGrossBetaExposure: 1.25
    BetaOverrides: VXX=-4
```

Python/config form:

```python
"beta_policy": {
    "benchmark": "SPY",
    "lookback": 60,
    "min_periods": 30,
    "min_net_beta_exposure": -0.25,
    "max_net_beta_exposure": 0.75,
    "max_gross_beta_exposure": 1.25,
    "overrides": {"VXX": -4.0},
}
```

Beta at decision row `t` uses paired returns available through that decision boundary. The benchmark itself has structural beta `1`. An override replaces the rolling estimate for that symbol; it is useful for products such as inverse-volatility or leveraged ETFs whose economic equity exposure is poorly described by raw notional.

Definitions:

- net beta exposure is `sum(signed_weight * beta)`;
- gross beta exposure is `sum(abs(signed_weight * beta))`;
- raw net/gross exposure caps remain separate and are applied as their own constraints;
- signed beta bounds are intervals, so asymmetric `[-0.25, 0.75]` and symmetric `[-0.50, 0.50]` policies are both valid.

Missing beta is fail-closed for a risk-increasing order or target leg. A reduction or flattening leg is still allowed. Target projection is reduction-only and applies gross beta first, then signed bounds, in existing owner priority order. An unchanged authored target can therefore be reduced later when the causal beta row changes.

Beta-constrained ordinary allocation uses the integrated
`selector_mode="realtest"` path because it needs the allocator's running-book state.
Photon requires that selector explicitly and rejects an omitted or different selector
rather than silently changing allocation or cash semantics.

All constrained instruments and the benchmark must share the same decision calendar in
this first version. A row where an instrument trades but the benchmark has no valid close
is rejected as an unsupported calendar or stale benchmark observation; Photon does not
carry Friday equity beta into a weekend crypto decision. Data providers must preserve a
missing observation as missing; once an upstream source has replaced it with an ordinary
finite price, Photon cannot distinguish that value from a genuine unchanged close.

Feature-off behavior and result schemas are unchanged. When configured, results add `beta_policy_schema`, `beta_exposure_series`, and `beta_constraint_summary`. Target plans retain the safest reduction when fixed or unmanaged exposure makes a bound infeasible and report the remaining raw or beta residual. Live diagnostics identify the benchmark observation row, beta source, constrained decisions, and any such residual. Live evaluation does not by itself authorize broker mutation; existing live cohort and broker gates still apply.

Runnable example: `examples/benchmark_beta_target.py` and `examples/dsl_strategies/pts/benchmark_beta_target.pts`.
