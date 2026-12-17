"""Golden-run contract fixtures (R-0/F1).

Snapshots the *shape* (key set + per-key type) of a real ``demo_etf``
multi-strategy backtest so the engine ↔ frontend contract can't silently
drift. See ``conftest``-style helpers in ``shape.py`` and the committed
``demo_run_shape.json`` snapshot.
"""
