"""The script each run used: kept at submit, read back, compared between runs."""

from __future__ import annotations

import difflib

from photondesk.routes.run_diff import config_diff

_CONTEXT = 3


def _without_name(config: dict | None) -> dict | None:
    # Renaming a portfolio changes the config name but not the run.
    if not isinstance(config, dict):
        return config
    return {k: v for k, v in config.items() if k != "name"}


def snapshot_source(session, portfolio_config: dict) -> dict:
    """The script to keep with a new run.

    The portfolio's own text is kept when it parses to the config the run uses.
    Otherwise (a guided edit after a source edit leaves the text behind, or the
    text is invalid) the script is written from the run's config, and marked so.
    """
    from photondesk.routes.sessions import _parse_and_validate_json, _parse_and_validate_pts

    text, fmt = session.source_text, session.source_format
    if text and session.source_sync_status == "synced":
        if fmt not in ("pts", "json"):
            return {"source_text": text, "source_format": fmt, "source_kind": "session"}
        parse = _parse_and_validate_pts if fmt == "pts" else _parse_and_validate_json
        parsed, _diagnostics, errored = parse(text)
        if not errored and parsed is not None:
            effective = dict(parsed)
            for key in ("data_source", "start_date", "end_date", "engine_options"):
                if portfolio_config.get(key) is not None and parsed.get(key) is None:
                    effective[key] = portfolio_config[key]
            if not config_diff(_without_name(effective), _without_name(portfolio_config)):
                return {"source_text": text, "source_format": fmt, "source_kind": "session"}
    return {**generated_source(portfolio_config), "source_kind": "generated"}


def generated_source(portfolio_config: dict | None) -> dict:
    """PTS written from a config; None text when the writer cannot express it."""
    try:
        from photontest.pts_writer import write_pts

        return {"source_text": write_pts(portfolio_config or {}), "source_format": "pts"}
    except Exception:
        return {"source_text": None, "source_format": None}


def run_source(stored: dict) -> dict:
    """A run's script for display; runs from before v5 get one written from their config."""
    out = {
        "run_id": stored["id"],
        "session_id": stored["session_id"],
        "run_number": stored["run_number"],
        "label": stored.get("label"),
        "portfolio_config": stored.get("portfolio_config"),
    }
    if stored.get("source_text") is not None:
        return {
            **out,
            "source_text": stored["source_text"],
            "source_format": stored.get("source_format") or "pts",
            "source_kind": stored.get("source_kind") or "session",
        }
    return {**out, **generated_source(stored.get("portfolio_config")), "source_kind": "generated"}


def diff_lines(a_text: str, b_text: str) -> tuple[list[dict], int, int]:
    """Line diff a -> b with line numbers and 3 lines of context; gaps mark skipped lines."""
    a_lines = a_text.splitlines()
    b_lines = b_text.splitlines()
    matcher = difflib.SequenceMatcher(a=a_lines, b=b_lines, autojunk=False)
    lines: list[dict] = []
    added = removed = 0
    for group in matcher.get_grouped_opcodes(_CONTEXT):
        if lines:
            lines.append({"op": "gap"})
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for k in range(i2 - i1):
                    lines.append({"op": "same", "a": i1 + k + 1, "b": j1 + k + 1, "text": a_lines[i1 + k]})
                continue
            for k in range(i1, i2):
                lines.append({"op": "del", "a": k + 1, "text": a_lines[k]})
                removed += 1
            for k in range(j1, j2):
                lines.append({"op": "add", "b": k + 1, "text": b_lines[k]})
                added += 1
    return lines, added, removed


def diff_sources(a: dict, b: dict) -> dict:
    lines, added, removed = diff_lines(a.get("source_text") or "", b.get("source_text") or "")
    return {
        "a": a,
        "b": b,
        "lines": lines,
        "added": added,
        "removed": removed,
        "config_changes": config_diff(a.get("portfolio_config"), b.get("portfolio_config")),
    }
