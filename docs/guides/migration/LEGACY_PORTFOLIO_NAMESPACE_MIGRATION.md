# Removed Portfolio API Migration

Status: current migration guidance for APIs removed on 2026-07-30

The retired portfolio engine, V1/V0 engines, and the proposed
`photontest.legacy` compatibility namespace are not shipped. Historical source
remains available in Git history, but current installations deliberately fail
instead of silently running a different economic contract.

## Current path

Use `AdvancedStrategy` and the Photon V3 entry point for declarative strategies:

```python
from photontest import AdvancedStrategy, run_backtest_advanced_fast
from photontest.extern_parser import parse_extern_expression
```

`run_backtest_advanced_fast` is a stable historical function name that now
dispatches only to Photon V3. New lower-level integrations may call
`photontest.engine.run.run_backtest` directly. Omit the `engine` field, or use
`engine="photon"` where an explicit value is required.

For trusted-local callback strategies, use `PythonStrategy` and
`run_backtest_protocol` instead of the removed single-strategy engines.

## Migrating saved configurations

- Replace `engine="portfolio_deprecated"`, `engine="v1"`, and
  `engine="legacy"` with the Photon default only after validating the migrated
  strategy. The runtime refuses these values rather than pretending parity.
- Rebuild retired `PortfolioStrategy`/registry constructs as ordinary lists of
  `AdvancedStrategy` objects plus supported Photon portfolio options.
- Replace imports of `parse_extern_expression` from old portfolio modules with
  `photontest.extern_parser.parse_extern_expression`.
- Treat frozen V1/portfolio results as historical comparison artifacts, not as
  executable current configurations.

New create, clone, and save flows do not emit retired engine names. Missing
`engine` on older artifacts follows the normal Photon default path.
