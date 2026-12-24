"""Census: lower RTS scripts without data and count what the Rust core would need (spec PLAN 5).

    python -m photontest.engine.rust.census [PATHS...] [--json OUT]

PATHS are .rts files or folders (searched recursively). Default: the repository's RTS fixture corpora.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from photontest.engine.rust.lower import Program, lower
from photontest.engine.rust.normalize import normalize

DEFAULT_ROOTS = ("tests/fixtures",)
SUPPORTED_OPS: frozenset[str] = frozenset()  # grows with the Rust core (phase 2 onward)


def lower_config(config: Mapping[str, Any], input_fields: tuple[str, ...] = ()) -> Program:
    """The lowered formulas of an imported script's strategies, without data."""
    from photontest.realtest_execution import _engine_options, _strategy_from_dict

    norm = normalize([_strategy_from_dict(item, parameters=config.get("parameters") or {})
                      for item in config["strategies"]], _engine_options(config, {}))
    return lower(norm.strategies, norm.library, norm.options.get("data_definitions"), norm.options.get("parameters"),
                 str(norm.options.get("timeframe") or "1d"), options=norm.options, input_fields=input_fields)


def census_script(path: Path) -> dict[str, Any]:
    from photontest.rts_import import import_rts

    try:
        config, _notes = import_rts(path)
        if not config.get("strategies"):
            return {"path": str(path), "status": "no_strategies"}
        program = lower_config(config)
    except Exception as exc:  # the Python engine refuses or errors on it too; counted, not fatal
        return {"path": str(path), "status": "front_end_error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    missing = sorted(op for op in program.ops if op not in SUPPORTED_OPS)
    return {
        "path": str(path),
        "status": "refused" if (missing or program.refusals) else "supported",
        "strategies": len(program.strategies),
        "nodes": len(program.nodes),
        "ops": dict(program.ops),
        "refusals": dict(program.refusals),
        "flags": dict(Counter(f for flags in program.flags for f in flags)),
    }


def _paths(args: list[str]) -> list[Path]:
    roots = [Path(a) for a in args] or [Path(r) for r in DEFAULT_ROOTS]
    out: list[Path] = []
    for root in roots:
        out.extend([root] if root.is_file() else sorted(root.rglob("*.rts")))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    rows = [census_script(p) for p in _paths(args.paths)]
    status = Counter(r["status"] for r in rows)
    ops: Counter = Counter()
    scripts_per_op: Counter = Counter()
    refusals: Counter = Counter()
    for r in rows:
        ops.update(r.get("ops", {}))
        scripts_per_op.update(r.get("ops", {}).keys())
        refusals.update(r.get("refusals", {}))
    print(f"{len(rows)} scripts in {time.perf_counter() - started:.1f}s: {dict(status)}")
    print("ops by scripts using them (top 60):")
    for op, n in scripts_per_op.most_common(60):
        print(f"  {n:5d}  {op}")
    print("unresolved names / refusals (top 40):")
    for key, n in refusals.most_common(40):
        print(f"  {n:5d}  {key}")
    if args.json:
        args.json.write_text(json.dumps({"rows": rows, "scripts_per_op": dict(scripts_per_op),
                                         "refusals": dict(refusals)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
