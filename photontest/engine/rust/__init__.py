"""Optional Rust backtest core (`options["core"] = "rust"`).

The Python engine stays the reference and the default. A run asks for the Rust core with ``core: rust``; anything the
Rust core cannot run exactly falls back to the Python engine for the whole run, and the result says why
(``core_path``). Spec: docs/specs/RUST_CORE_SEMANTICS.md.
"""
