from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.rts_import import import_rts
from photontest.app_services.services.expression_validator import validate_expression


def _load_manifest(path: Path) -> dict[str, object]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Corpus manifest must be a JSON object: {path}")
    _validate_manifest(manifest, path)
    return manifest


def _validate_manifest(manifest: dict[str, object], path: Path) -> None:
    rts_files = manifest.get("rts_files", [])
    validator_expressions = manifest.get("validator_expressions", [])

    if not isinstance(rts_files, list):
        raise ValueError(f"Corpus manifest 'rts_files' must be a list: {path}")
    if not isinstance(validator_expressions, list):
        raise ValueError(f"Corpus manifest 'validator_expressions' must be a list: {path}")

    for index, item in enumerate(rts_files):
        if not isinstance(item, dict):
            raise ValueError(f"Corpus manifest rts_files[{index}] must be an object: {path}")
        rel_path = item.get("path")
        expected_note_messages = item.get("expected_note_messages", [])
        if not isinstance(rel_path, str) or not rel_path:
            raise ValueError(f"Corpus manifest rts_files[{index}].path must be a non-empty string: {path}")
        if not isinstance(expected_note_messages, list) or not all(isinstance(msg, str) for msg in expected_note_messages):
            raise ValueError(
                f"Corpus manifest rts_files[{index}].expected_note_messages must be a list of strings: {path}"
            )

    for index, item in enumerate(validator_expressions):
        if not isinstance(item, dict):
            raise ValueError(f"Corpus manifest validator_expressions[{index}] must be an object: {path}")
        expression = item.get("expression")
        expected_warnings = item.get("expected_warnings", [])
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError(
                f"Corpus manifest validator_expressions[{index}].expression must be a non-empty string: {path}"
            )
        if not isinstance(expected_warnings, list) or not all(isinstance(msg, str) for msg in expected_warnings):
            raise ValueError(
                f"Corpus manifest validator_expressions[{index}].expected_warnings must be a list of strings: {path}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the representative DSL corpus gate.")
    parser.add_argument(
        "--manifest",
        default="docs/dev/DSL_CORPUS_MANIFEST.json",
        help="Path to the checked-in corpus manifest",
    )
    args = parser.parse_args()

    root = ROOT
    manifest_path = root / args.manifest
    manifest = _load_manifest(manifest_path)

    rts_results = []
    for item in manifest.get("rts_files", []):
        rel_path = item["path"]
        expected = set(item.get("expected_note_messages", []))
        full_path = root / rel_path
        _cfg, notes = import_rts(full_path)
        actual = [note.message for note in notes]
        rts_results.append(
            {
                "path": rel_path,
                "note_count": len(notes),
                "expected_note_messages": sorted(expected),
                "surprise_note_messages": sorted(set(actual) - expected),
                "notes": [
                    {"level": note.level, "path": note.path, "message": note.message}
                    for note in notes
                ],
            }
        )

    validator_results = []
    for item in manifest.get("validator_expressions", []):
        expr = item["expression"]
        expected = set(item.get("expected_warnings", []))
        result = validate_expression(expr)
        actual = [warn.message for warn in result.warnings]
        validator_results.append(
            {
                "expression": expr,
                "valid": bool(result.valid),
                "errors": [err.message for err in result.errors],
                "warnings": actual,
                "expected_warnings": sorted(expected),
                "surprise_warnings": sorted(set(actual) - expected),
            }
        )

    payload = {
        "manifest": str(manifest_path.relative_to(root)),
        "rts_results": rts_results,
        "validator_results": validator_results,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))

    surprise_note_count = sum(len(item["surprise_note_messages"]) for item in rts_results)
    surprise_warning_count = sum(len(item["surprise_warnings"]) for item in validator_results)
    invalid_expression_count = sum(0 if item["valid"] else 1 for item in validator_results)
    if surprise_note_count or surprise_warning_count or invalid_expression_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()