# Opt-in model-assisted development

`agent_develop_strategy.py` uses synthetic market data and calls the external model provider
in your agent settings. The model calls require network access and may incur charges.
After the [source install](../../../README.md), configure the provider and run this from
the repository root with the virtual environment active:

```bash
python docs/agent/examples/agent_develop_strategy.py
```

For a demo that runs offline, use the [quick start](../../guides/QUICK_START.md).
