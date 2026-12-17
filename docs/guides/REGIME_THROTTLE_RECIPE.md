# Regime-throttle recipe

Use this Photon-native recipe when a RealTest migration uses `MaxExposure` as a
market-regime throttle. It controls new position size or blocks new entries; it does
not dynamically resize existing positions or claim exact RealTest `MaxExposure` parity.

## Halve new position size below SPY's 200-day average

With `qty_type="percent"`, this expression sizes new positions at 10% of equity when
SPY is at or above its 200-day average and 5% when SPY is below it:

```python
strategy = {
    "qty_type": "percent",
    "quantity_expr": "0.10 * (1 - 0.5 * Extern(SPY, C < MA(C, 200)))",
}
```

## Gate new entries below SPY's 200-day average

Use this instead when the regime should block new entries completely:

```python
strategy = {
    "setup_skip": "Extern(SPY, C < MA(C, 200))",
}
```

`SPY` must be present in the resolved input universe with enough history for
`MA(C, 200)`. Open positions keep their normal exit rules in both variants. Rerun
`photontest rt-audit strategy.rts` after replacing the unsupported source field.
