# Photon regular research Scan

`photontest.research.run_scan` is the Photon-native expression/filter/rank data-query workflow.
It uses the normal Photon DSL, library resolver, indicator engine, and shared expression
preparation. It is not a trading engine and does not claim native RealTest Scan parity.

```python
from photontest.research import ScanSort, ScanSpec, run_scan

result = run_scan(
    ScanSpec(
        columns={
            "close": "C",
            "trend": "C / MA(C, 200) - 1",
            "rank": "#rank(C / MA(C, 200))",
        },
        filter="trend > 0 & rank <= 20",
        sort=(ScanSort("date"), ScanSort("rank")),
        start="2025-01-01",
        end="2025-12-31",
    ),
    data,
    library=library,
)
frame = result.to_pandas()
```

Columns evaluate in declared order. An earlier named column may be referenced by later columns.
Self, forward, and unknown references fail explicitly. Names beginning with `_` are computed and
may be used by later columns, filtering, or sorting, but are omitted from the visible result.

Expressions use the complete supplied history before the inclusive `start`/`end` output slice, so
indicator warmup is preserved. Cross-sectional rank resets on each economic date. Sorting is
stable, uses date and symbol as final tie-breakers, and puts `NaN` last in both directions. Empty
results retain the requested visible schema.

CSV and Parquet are adapter concerns:

```python
from photontest.research.cli import export_scan_result

export_scan_result(result, "scan.csv")
export_scan_result(result, "scan.parquet")
```

Unsupported forms fail closed: TestScan or position/account/trade state, multiple filters,
`FilterNum`, duplicate identity rows, order/basket generation, formatting directives, arbitrary
Python expressions, streaming, and distributed Scan execution.
