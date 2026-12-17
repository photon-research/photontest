from tools.audit_exception_handlers import (
    classify_broad_exception_handlers,
    summarize_exception_risk_hints,
)


def test_audit_classifies_silent_surfaced_and_allowlisted_handlers(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text(
        "\n".join(
            [
                "import logging",
                "def silent():",
                "    try:",
                "        work()",
                "    except Exception:",
                "        return None",
                "def surfaced():",
                "    try:",
                "        work()",
                "    except Exception:",
                "        logging.exception('failed')",
                "        return None",
                "def allowed():",
                "    try:",
                "        work()",
                "    except Exception:",
                "        pass",
                "",
            ]
        ),
        encoding="utf-8",
    )
    allow = {(str(sample), 16)}

    hits = classify_broad_exception_handlers([sample], allowlist=allow)

    by_line = {hit.line: hit.classification for hit in hits}
    assert by_line[5] == "silent_unallowlisted"
    assert by_line[10] == "surfaced_or_raises"
    assert by_line[16] == "silent_allowlisted"


def test_audit_records_enclosing_scope_and_execution_risk_hint(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text(
        "\n".join(
            [
                "class Broker:",
                "    def submit_order(self):",
                "        try:",
                "            return self.client.submit()",
                "        except Exception as exc:",
                "            return {'error': str(exc)}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    [hit] = classify_broad_exception_handlers([sample])

    assert hit.classification == "ambiguous_unsurfaced"
    assert hit.scope == "Broker.submit_order"
    assert hit.risk_hint == "execution_adjacent"
    assert summarize_exception_risk_hints([hit]) == {
        "ambiguous_unsurfaced": {"execution_adjacent": 1}
    }


def test_audit_treats_critical_logs_as_surfaced(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text(
        "\n".join(
            [
                "import logging",
                "def fail_closed():",
                "    try:",
                "        work()",
                "    except Exception:",
                "        logging.critical('safety fallback failed', exc_info=True)",
                "        return None",
                "",
            ]
        ),
        encoding="utf-8",
    )

    [hit] = classify_broad_exception_handlers([sample])

    assert hit.classification == "surfaced_or_raises"
