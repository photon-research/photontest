"""Tests for the strategy development workflow module."""

from pathlib import Path

import pytest

from photontest_agent.workflow import (
    StrategyDevelopmentWorkflow, StrategyDevResult, WorkflowStep,
)
from photontest_agent.context_pack import (
    get_compact_context, get_full_context, get_strategy_generation_prompt,
    get_debugging_prompt, STRATEGY_SYNTAX_GUIDE,
)
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE

pytestmark = pytest.mark.skipif(
    not Path(__file__).parent.parent.joinpath("photontest/__init__.py").exists(),
    reason="photontest not available"
)


class _SessionStub:
    def __init__(self):
        self.last_run_kwargs = None

    def validate_portfolio(self, config):
        return {"valid": True, "errors": [], "warnings": []}

    def probe_signals(self, *args, **kwargs):
        return {"total_bars": 10, "entry_matches": 1}

    def run_backtest_and_wait(self, **kwargs):
        self.last_run_kwargs = kwargs
        return {"status": "completed", "metrics": {"Sharpe": 1.0}}


def _config() -> PortfolioConfig:
    return PortfolioConfig(
        name="Generated",
        strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
    )


def test_workflow_uses_shared_default_engine_for_backtest(monkeypatch):
    session = _SessionStub()
    workflow = StrategyDevelopmentWorkflow(session=session)
    monkeypatch.setattr(workflow, "generate_strategy_config", lambda description, data_source: (_config(), "ok"))

    result = workflow.run_development_workflow(
        description="test",
        data_source="demo_etf",
        start_date="2024-01-01",
        end_date="2024-02-01",
    )

    assert result.success is True
    assert session.last_run_kwargs is not None
    assert session.last_run_kwargs["engine_options"]["engine"] == DEFAULT_ENGINE


def test_workflow_preserves_explicit_benchmark_source_when_building_engine_options(monkeypatch):
    session = _SessionStub()
    workflow = StrategyDevelopmentWorkflow(session=session)
    monkeypatch.setattr(workflow, "generate_strategy_config", lambda description, data_source: (_config(), "ok"))

    result = workflow.run_development_workflow(
        description="test",
        data_source="demo_etf",
        start_date="2024-01-01",
        end_date="2024-02-01",
        benchmark_source="yfinance:SPY",
    )

    assert result.success is True
    assert session.last_run_kwargs["engine_options"]["benchmark_source"] == "yfinance:SPY"
    assert session.last_run_kwargs["engine_options"]["engine"] == DEFAULT_ENGINE


class TestWorkflowStep:
    def test_step_creation(self):
        step = WorkflowStep(name="Test Step", status="pending")
        assert step.name == "Test Step"
        assert step.status == "pending"
        assert step.result is None
        assert step.error is None


class TestStrategyDevResult:
    def test_default_result(self):
        result = StrategyDevResult(success=False)
        assert result.success is False
        assert result.portfolio_config is None
        assert result.iterations == 0
        assert result.steps == []

    def test_result_with_config(self):
        config = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_10")]
        )
        result = StrategyDevResult(success=True, portfolio_config=config, iterations=2)
        assert result.success is True
        assert result.portfolio_config.name == "Test"
        assert result.iterations == 2


class TestContextPack:
    def test_compact_context_not_empty(self):
        context = get_compact_context()
        assert len(context) > 100
        assert "StrategyConfig" in context
        assert "entry_setup" in context

    def test_full_context_includes_all_sections(self):
        context = get_full_context()
        assert "StrategyConfig" in context
        assert "PortfolioConfig" in context
        assert "Common Errors" in context
        assert "Debugging" in context

    def test_strategy_generation_prompt(self):
        prompt = get_strategy_generation_prompt()
        assert "PhotonTest" in prompt
        assert "entry_setup" in prompt

    def test_debugging_prompt(self):
        prompt = get_debugging_prompt()
        assert "Unknown indicator" in prompt
        assert "Division by zero" in prompt

    def test_syntax_guide_has_examples(self):
        assert "MA(20)" in STRATEGY_SYNTAX_GUIDE
        assert "RSI(14)" in STRATEGY_SYNTAX_GUIDE
        assert "bars_held" in STRATEGY_SYNTAX_GUIDE


class TestStrategyDevelopmentWorkflow:
    def test_workflow_initialization(self):
        workflow = StrategyDevelopmentWorkflow()
        assert workflow.session is not None
        assert workflow.max_iterations == 5
        workflow.close()

    def test_workflow_with_custom_session(self):
        from photontest_agent import AgentSession
        session = AgentSession()
        workflow = StrategyDevelopmentWorkflow(session=session)
        assert workflow.session is session
        workflow.close()


class TestWorkflowJsonExtraction:
    def test_extracts_json_from_json_fence_when_multiple_code_blocks(self):
        from photontest_agent.workflow import _extract_first_valid_json
        text = """Here is some text.

```python
print("not json")
```

```json
{"name":"X","strategies":[]}
```
"""
        assert _extract_first_valid_json(text) == '{"name":"X","strategies":[]}'

    def test_extracts_json_from_generic_fence(self):
        from photontest_agent.workflow import _extract_first_valid_json
        text = """``` \n{\"name\":\"X\",\"strategies\":[]}\n```"""
        assert _extract_first_valid_json(text) == '{"name":"X","strategies":[]}'

    def test_raises_when_no_json_present(self):
        from photontest_agent.workflow import _extract_first_valid_json
        with pytest.raises(ValueError):
            _extract_first_valid_json("hello world")


class TestWorkflowIntegration:
    """Integration tests that require LLM (skipped without config)."""
    
    @pytest.fixture
    def check_llm_configured(self):
        from photontest.app_services.domain.llm_settings import get_llm_settings
        settings = get_llm_settings()
        if not settings.is_configured():
            pytest.skip("LLM not configured")
    
    @pytest.mark.slow
    def test_generate_strategy_config_mock(self):
        """Test that workflow can be instantiated (LLM calls mocked)."""
        # This test just verifies the workflow structure works
        # Actual LLM calls would be tested with integration tests
        workflow = StrategyDevelopmentWorkflow()
        assert workflow.llm_client is None  # Not initialized until needed
        workflow.close()

