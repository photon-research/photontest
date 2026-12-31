"""The permissions of an agent session."""
import pytest


def test_agent_session_rejects_unknown_permission_tier() -> None:
    from photontest_agent.session import AgentSessionConfig

    with pytest.raises(ValueError, match="permissions must be one of"):
        AgentSessionConfig(permissions="typo")


def test_agent_session_live_mutations_default_off_and_require_bool() -> None:
    from photontest_agent.session import AgentSessionConfig

    assert AgentSessionConfig().live_mutations_enabled is False
    assert AgentSessionConfig(live_mutations_enabled=True).live_mutations_enabled is True
    with pytest.raises(ValueError, match="live_mutations_enabled must be a bool"):
        AgentSessionConfig(live_mutations_enabled="yes")
