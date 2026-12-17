"""Tests for the bounded MCP optimize-result cache (P2.14).

The ``AgentSession._optimize_cache`` holds OptimizeResult/WFOResult objects so
``run_overfitting_gate`` / ``compute_sensitivity_surface`` / etc. can recompute
verdicts from a STORED result without re-running the sweep. It MUST be bounded so
a long-lived session that runs many optimizations cannot grow it without limit,
and its in-process volatility (lost on restart, not cross-session/durable) MUST be
documented in the tool docstrings the agent reads.
"""
from pathlib import Path

import pytest

from photontest_agent import AgentSession
from photontest_agent.session import _OPTIMIZE_CACHE_MAX_ENTRIES

pytestmark = pytest.mark.skipif(
    not Path(__file__).parent.parent.joinpath("photontest/__init__.py").exists(),
    reason="photontest not available",
)


class TestOptimizeCacheBounded:
    def test_cache_does_not_grow_unbounded(self):
        session = AgentSession()
        cache = session._optimize_cache
        # Insert well past the bound.
        n = _OPTIMIZE_CACHE_MAX_ENTRIES + 50
        for i in range(n):
            cache[f"opt_{i}"] = object()
        assert len(cache) <= _OPTIMIZE_CACHE_MAX_ENTRIES

    def test_oldest_entries_are_evicted_first(self):
        session = AgentSession()
        cache = session._optimize_cache
        cap = _OPTIMIZE_CACHE_MAX_ENTRIES
        keys = [f"opt_{i}" for i in range(cap + 5)]
        for k in keys:
            cache[k] = object()
        # The first 5 (oldest) keys should have been evicted.
        for k in keys[:5]:
            assert cache.get(k) is None
            assert k not in cache
        # The most-recent `cap` keys survive.
        for k in keys[5:]:
            assert cache.get(k) is not None

    def test_get_marks_recency_so_active_id_is_not_evicted(self):
        session = AgentSession()
        cache = session._optimize_cache
        cap = _OPTIMIZE_CACHE_MAX_ENTRIES
        first = "opt_first"
        cache[first] = object()
        # Fill the rest of the cache exactly to capacity.
        for i in range(cap - 1):
            cache[f"opt_fill_{i}"] = object()
        assert len(cache) == cap
        # Touch the oldest entry so it becomes most-recently-used.
        assert cache.get(first) is not None
        # One more insert must NOT evict the freshly-touched entry.
        cache["opt_new"] = object()
        assert cache.get(first) is not None
        assert cache.get("opt_new") is not None

    def test_reinserting_existing_key_updates_value_without_growth(self):
        session = AgentSession()
        cache = session._optimize_cache
        sentinel = object()
        cache["opt_x"] = object()
        before = len(cache)
        cache["opt_x"] = sentinel
        assert len(cache) == before
        assert cache.get("opt_x") is sentinel


class TestOptimizeCacheVolatilityDocumented:
    @pytest.mark.parametrize(
        "method_name",
        ["run_optimize", "run_walk_forward_optimize", "run_overfitting_gate"],
    )
    def test_tool_docstring_documents_in_process_volatility(self, method_name):
        doc = getattr(AgentSession, method_name).__doc__ or ""
        low = doc.lower()
        # Must flag that this cache is in-process / not durable across restarts.
        assert "in-process" in low or "in process" in low
        assert "restart" in low or "not durable" in low or "not persisted" in low
