"""Strategy development workflow - high-level orchestration for strategy-from-English."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

from .session import AgentSession, AgentSessionConfig
from .context_pack import get_strategy_generation_prompt, get_debugging_prompt
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.domain.llm_settings import get_llm_settings
from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE
from photontest.app_services.services.llm_provider import LLMClient, Message

def _extract_first_valid_json(text: str) -> str:
    """Extract the first parseable JSON object from an LLM response."""
    candidates: list[str] = []
    for m in re.finditer(r"```json\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL):
        candidates.append(m.group(1).strip())
    for m in re.finditer(r"```\s*(.*?)```", text, flags=re.DOTALL):
        candidates.append(m.group(1).strip())
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        candidates.append(text[brace_start:brace_end + 1].strip())
    last_err: Exception | None = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return cand
        except Exception as e:
            last_err = e
            continue
    if last_err:
        raise ValueError(f"Failed to parse JSON from response: {last_err}")
    raise ValueError("No JSON found in response")

@dataclass
class WorkflowStep:
    """A step in the strategy development workflow."""
    name: str
    status: str  # pending, running, success, failed, skipped
    result: Optional[Any] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None

@dataclass
class StrategyDevResult:
    """Result of a strategy development workflow."""
    success: bool
    portfolio_config: Optional[PortfolioConfig] = None
    validation: Optional[Dict] = None
    backtest_result: Optional[Dict] = None
    iterations: int = 0
    steps: List[WorkflowStep] = field(default_factory=list)
    final_message: str = ""

class StrategyDevelopmentWorkflow:
    """Orchestrates the strategy-from-English workflow with debug loop."""
    
    def __init__(self, session: Optional[AgentSession] = None):
        self.session = session or AgentSession(AgentSessionConfig(permissions="write_safe"))
        self.llm_client: Optional[LLMClient] = None
        self.max_iterations = 5
    
    def _get_llm_client(self) -> LLMClient:
        if self.llm_client is None:
            settings = get_llm_settings()
            if not settings.is_configured():
                raise ValueError("LLM provider not configured")
            self.llm_client = LLMClient(settings)
        return self.llm_client
    
    def _call_llm(self, prompt: str, system: str = "") -> str:
        """Call LLM and return response text."""
        client = self._get_llm_client()
        messages = []
        if system:
            messages.append(Message(role="system", content=system))
        messages.append(Message(role="user", content=prompt))
        response = client.chat(messages)
        return response.content
    
    def generate_strategy_config(
        self,
        description: str,
        data_source: Optional[str] = None,
    ) -> Tuple[Optional[PortfolioConfig], str]:
        """Generate a PortfolioConfig from a plain English description.
        
        Returns: (config, explanation) or (None, error_message)
        """
        system_prompt = get_strategy_generation_prompt()
        
        user_prompt = f"""Convert this trading idea into a PhotonTest PortfolioConfig JSON:

TRADING IDEA: {description}

{"DATA SOURCE: " + data_source if data_source else ""}

Requirements:
1. Create a valid JSON PortfolioConfig
2. Include appropriate indicators in the indicators list
3. Use reasonable defaults for position sizing
4. Explain your choices briefly

Respond with:
1. The complete PortfolioConfig as a JSON code block
2. A brief explanation of the strategy logic
"""
        
        response = self._call_llm(user_prompt, system_prompt)
        
        # Extract JSON from response
        config = None
        try:
            json_str = _extract_first_valid_json(response)
            config = PortfolioConfig.from_json(json_str)
        except Exception as e:
            return None, f"Failed to parse strategy config: {e}\n\nLLM response:\n{response[:500]}"
        
        return config, response
    
    def fix_strategy_errors(
        self,
        config: PortfolioConfig,
        errors: List[str],
        logs: Optional[List[str]] = None,
    ) -> Tuple[Optional[PortfolioConfig], str]:
        """Fix errors in a strategy config using LLM.
        
        Returns: (fixed_config, explanation) or (None, error_message)
        """
        system_prompt = get_debugging_prompt()
        
        current_json = config.to_json()
        logs_text = "\n".join(logs[-30:]) if logs else "No logs available"
        
        user_prompt = f"""Fix these errors in the PhotonTest strategy:

CURRENT CONFIG:
```json
{current_json}
```

ERRORS:
{chr(10).join(f"- {e}" for e in errors)}

EXECUTION LOGS:
```
{logs_text}
```

Instructions:
1. Analyze the errors
2. Fix the config
3. Return the corrected JSON
4. Explain what you fixed

Respond with the fixed PortfolioConfig as a JSON code block.
"""
        
        response = self._call_llm(user_prompt, system_prompt)
        
        # Extract fixed config
        config = None
        try:
            json_str = _extract_first_valid_json(response)
            config = PortfolioConfig.from_json(json_str)
        except Exception as e:
            return None, f"Failed to parse fixed config: {e}"
        
        return config, response
    
    def run_development_workflow(
        self,
        description: str,
        data_source: str,
        start_date: str,
        end_date: str,
        initial_capital: Optional[float] = None,
        on_step: Optional[callable] = None,
        benchmark_source: Optional[str] = None,
    ) -> StrategyDevResult:
        """Run complete strategy development workflow with debug loop.
        
        Args:
            description: Plain English strategy description
            data_source: Data source path
            start_date: Backtest start date
            end_date: Backtest end date
            initial_capital: Starting capital (None: the generated portfolio's own capital)
            on_step: Optional callback for step updates
            benchmark_source: Optional benchmark like 'yfinance:SPY' (Step 13)
        
        Returns:
            StrategyDevResult with final config and results
        """
        result = StrategyDevResult(success=False)
        
        def add_step(name: str, status: str = "pending") -> WorkflowStep:
            step = WorkflowStep(name=name, status=status, started_at=datetime.now().isoformat())
            result.steps.append(step)
            if on_step:
                on_step(step)
            return step
        
        def complete_step(step: WorkflowStep, status: str, result_data: Any = None, error: str = None):
            step.status = status
            step.result = result_data
            step.error = error
            step.finished_at = datetime.now().isoformat()
            if on_step:
                on_step(step)
        
        # Step 1: Generate initial strategy
        step = add_step("Generate Strategy", "running")
        try:
            config, explanation = self.generate_strategy_config(description, data_source)
            if config is None:
                complete_step(step, "failed", error=explanation)
                result.final_message = explanation
                return result
            result.portfolio_config = config
            complete_step(step, "success", result_data={"name": config.name, "strategies": len(config.strategies)})
        except Exception as e:
            complete_step(step, "failed", error=str(e))
            result.final_message = f"Generation failed: {e}"
            return result
        
        # Iteration loop
        for iteration in range(self.max_iterations):
            result.iterations = iteration + 1
            
            # Step 2: Validate
            step = add_step(f"Validate (iter {iteration + 1})", "running")
            validation = self.session.validate_portfolio(result.portfolio_config)
            result.validation = validation
            
            if not validation["valid"]:
                complete_step(step, "failed", result_data=validation, error="; ".join(validation["errors"]))
                
                # Try to fix
                fix_step = add_step(f"Fix Errors (iter {iteration + 1})", "running")
                fixed_config, fix_explanation = self.fix_strategy_errors(
                    result.portfolio_config, validation["errors"]
                )
                if fixed_config is None:
                    complete_step(fix_step, "failed", error=fix_explanation)
                    result.final_message = f"Could not fix validation errors: {validation['errors']}"
                    return result
                result.portfolio_config = fixed_config
                complete_step(fix_step, "success")
                continue  # Re-validate
            
            complete_step(step, "success", result_data=validation)

            # Step 3: Probe signals (cheap smoke test)
            probe_step = add_step(f"Probe Signals (iter {iteration + 1})", "running")
            try:
                probe = self.session.probe_signals(
                    result.portfolio_config,
                    data_source=data_source,
                    start_date=start_date,
                    end_date=end_date,
                    max_dates=1500,
                )
                if probe.get("error"):
                    complete_step(probe_step, "failed", error=probe["error"])
                    result.final_message = f"Signal probe failed: {probe['error']}"
                    return result
                complete_step(probe_step, "success", result_data=probe)
                if probe.get("total_bars", 0) > 0 and probe.get("entry_matches", 0) == 0:
                    # Treat as fixable "runtime-like" issue and attempt correction
                    fix_step = add_step(f"Fix Signal (iter {iteration + 1})", "running")
                    msg = (
                        "Entry signal matched 0 bars on sampled data. "
                        "Likely missing indicator/variable or too strict threshold. "
                        f"Probe: {probe}"
                    )
                    fixed_config, fix_explanation = self.fix_strategy_errors(
                        result.portfolio_config, [msg]
                    )
                    if fixed_config is None:
                        complete_step(fix_step, "failed", error=fix_explanation)
                        result.final_message = msg
                        return result
                    result.portfolio_config = fixed_config
                    complete_step(fix_step, "success")
                    continue  # Re-validate
            except Exception as e:
                complete_step(probe_step, "failed", error=str(e))
                result.final_message = f"Signal probe error: {e}"
                return result
            
            # Step 4: Run backtest
            step = add_step(f"Run Backtest (iter {iteration + 1})", "running")
            try:
                # Step 13: Build engine_options with benchmark
                engine_opts = {"engine": DEFAULT_ENGINE, "use_portfolio_config": True}
                if benchmark_source:
                    engine_opts["benchmark_source"] = benchmark_source
                bt_result = self.session.run_backtest_and_wait(
                    portfolio_name=result.portfolio_config.name,
                    data_source=data_source,
                    start_date=start_date,
                    end_date=end_date,
                    initial_capital=initial_capital,
                    portfolio_config=result.portfolio_config,
                    engine_options=engine_opts,
                )
                result.backtest_result = bt_result
                
                if bt_result["status"] == "completed":
                    complete_step(step, "success", result_data=bt_result.get("metrics", {}))
                    result.success = True
                    result.final_message = "Strategy developed and backtested successfully!"
                    return result
                else:
                    # Backtest failed - try to fix
                    error_msg = bt_result.get("error", "Unknown error")
                    logs = self.session.get_run_logs(bt_result["run_id"])
                    complete_step(step, "failed", error=error_msg)
                    
                    fix_step = add_step(f"Fix Runtime Error (iter {iteration + 1})", "running")
                    fixed_config, fix_explanation = self.fix_strategy_errors(
                        result.portfolio_config, [error_msg], logs
                    )
                    if fixed_config is None:
                        complete_step(fix_step, "failed", error=fix_explanation)
                        result.final_message = f"Could not fix runtime error: {error_msg}"
                        return result
                    result.portfolio_config = fixed_config
                    complete_step(fix_step, "success")
                    # Continue to next iteration
            except Exception as e:
                complete_step(step, "failed", error=str(e))
                result.final_message = f"Backtest error: {e}"
                return result
        
        result.final_message = f"Max iterations ({self.max_iterations}) reached without success"
        return result
    
    def close(self):
        """Clean up resources."""
        if self.llm_client:
            self.llm_client.close()


def develop_strategy(
    description: str,
    data_source: str,
    start_date: str,
    end_date: str,
    initial_capital: Optional[float] = None,
    on_step: Optional[callable] = None,
) -> StrategyDevResult:
    """Convenience function to develop a strategy from English description.
    
    Example:
        result = develop_strategy(
            description="Buy when RSI drops below 30 and price is below the 20-day MA",
            data_source="./data/crypto.csv",
            start_date="2023-01-01",
            end_date="2024-01-01",
        )
        if result.success:
            print(f"Strategy: {result.portfolio_config.name}")
            print(f"CAGR: {result.backtest_result['metrics']['CAGR']}")
    """
    workflow = StrategyDevelopmentWorkflow()
    try:
        return workflow.run_development_workflow(
            description, data_source, start_date, end_date, initial_capital, on_step
        )
    finally:
        workflow.close()

