"""Focused contract tests for the optional, read-only embedded copilot."""

import asyncio
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.db import get_connection, init_db
from photondesk.models import SessionCreate
from photondesk.services.agent_message_store import AgentMessageStore
from photondesk.services.agent_service import AgentService
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore


@pytest.fixture
def service():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "desk.db"
        init_db(path)
        connection = get_connection(path)
        sessions = SessionStore(connection)
        messages = AgentMessageStore(connection)
        client = MagicMock()
        client.chat.return_value.content = "Read-only explanation"
        yield AgentService(sessions, RunStore(connection), messages, llm_client=client), sessions, messages, client
        connection.close()


def test_turn_uses_no_tools_and_persists_only_user_and_assistant(service):
    agent, sessions, messages, client = service
    session = sessions.create(SessionCreate(name="test", portfolio_config={"strategies": [{"name": "RSI"}], "api_key": "nope"}))
    result = agent.run_turn(session.id, "Explain the setup")
    assert result["role"] == "assistant"
    assert [item["role"] for item in messages.list_messages(session.id)] == ["user", "assistant"]
    assert client.chat.call_args.kwargs["tools"] is None
    prompt = client.chat.call_args.args[0][0].content
    assert "nope" not in prompt
    assert "api_key" not in prompt


def test_provider_context_keeps_known_research_fields_and_drops_nested_extensions(service):
    agent, sessions, _, _ = service
    session = sessions.create(SessionCreate(
        name="test",
        data_source="/private/market-data.parquet",
        portfolio_config={
            "name": "Safe portfolio",
            "strategies": [{
                "name": "RSI",
                "entry_setup": "RSI(2) < 10",
                "python_parameters": {"lookback": 20, "api_key": "nested-key"},
                "broker": {"account_id": "broker-account-value"},
                "provenance": {"blob": "strategy-provenance-value"},
            }],
            "selectors": {
                "momentum": {
                    "score": "ROC(20)",
                    "top_n": 5,
                    "account_id": "selector-account-value",
                },
            },
            "groups": [{
                "name": "core",
                "members": ["RSI"],
                "max_positions": 3,
                "broker": "group-broker-value",
            }],
            "parameters": {
                "lookback": 20,
                "secret_token": "parameter-secret-value",
                "extension": {"account": "nested-parameter-value"},
                "broker_account": "DU123",
                "account_id": "DU456",
                "live_broker": "ibkr-private-value",
                "provenance": "s3://private/blob",
            },
            "engine_options": {
                "engine": "photon",
                "timeframe": "daily",
                "portfolio_config_path": "/private/config.json",
                "custom_extension": {"account": "engine-account-value"},
            },
            "live_hints": {"broker": "live-broker-value"},
            "data_provenance": {"raw": "provenance-value"},
        },
    ))

    prompt = agent.build_system_prompt(session.id)

    for expected in (
        "Safe portfolio",
        "RSI(2) < 10",
        "lookback",
        "ROC(20)",
        "max_positions",
        "photon",
        "daily",
    ):
        assert expected in prompt
    for excluded in (
        "nested-key",
        "broker-account-value",
        "strategy-provenance-value",
        "selector-account-value",
        "group-broker-value",
        "parameter-secret-value",
        "nested-parameter-value",
        "DU123",
        "DU456",
        "ibkr-private-value",
        "s3://private/blob",
        "/private/config.json",
        "engine-account-value",
        "live-broker-value",
        "provenance-value",
        "/private/market-data.parquet",
    ):
        assert excluded not in prompt


def test_history_and_provider_context_use_query_limits(service):
    agent, sessions, messages, client = service
    session = sessions.create(SessionCreate(name="test"))
    for index in range(205):
        role = "user" if index % 2 == 0 else "assistant"
        messages.create(session.id, role, f"message-{index:03d}")

    displayed = messages.list_messages(session.id, limit=200)
    assert len(displayed) == 200
    assert displayed[0]["content"] == "message-005"

    agent.run_turn(session.id, "latest question")
    provider_messages = client.chat.call_args.args[0]
    assert len(provider_messages) == 1 + 20
    assert provider_messages[1].content == "message-186"
    assert provider_messages[-1].content == "latest question"


def test_process_guard_refuses_second_turn_and_releases_after_failure(service):
    agent, sessions, _, client = service
    session = sessions.create(SessionCreate(name="test"))
    assert agent.try_acquire_turn()
    assert not agent.try_acquire_turn()
    client.chat.side_effect = RuntimeError("provider failure")
    result = agent.run_turn_with_held_lock(session.id, "hello")
    assert result["content"] == "The configured provider could not complete this request."
    assert agent.try_acquire_turn()
    agent.release_turn()


def test_readiness_uses_one_server_opt_in_and_shared_settings(monkeypatch):
    import photondesk.main as main
    import photontest.app_services.domain.llm_settings as settings_module
    from photontest.app_services.domain.llm_settings import (
        LLMProvider,
        LLMSettings,
        ProviderConfig,
    )

    store = MagicMock()
    monkeypatch.setattr(settings_module, "get_llm_settings_store", lambda: store)
    monkeypatch.delenv("PHOTONDESK_EMBEDDED_AGENT", raising=False)

    capability, settings = main._embedded_agent_readiness()
    assert capability == {
        "status": "disabled",
        "reason_code": "EMBEDDED_AGENT_DISABLED",
        "provider": None,
        "model": None,
    }
    assert settings is None
    store.load.assert_not_called()

    monkeypatch.setenv("PHOTONDESK_EMBEDDED_AGENT", "on")
    blocked_settings = LLMSettings(
        active_provider=LLMProvider.OPENAI,
        providers={
            "openai": ProviderConfig(
                provider=LLMProvider.OPENAI,
                api_key="",
                base_url="https://provider.invalid/v1",
                default_model="test-model",
            ),
        },
    )
    store.load.return_value = blocked_settings
    capability, settings = main._embedded_agent_readiness()
    assert capability == {
        "status": "blocked",
        "reason_code": "PROVIDER_CONFIGURATION_REQUIRED",
        "provider": "openai",
        "model": "test-model",
    }
    assert settings is None

    ready_settings = LLMSettings(
        active_provider=LLMProvider.LOCAL,
        providers={
            "local": ProviderConfig(
                provider=LLMProvider.LOCAL,
                api_key="",
                base_url="http://127.0.0.1:11434/v1",
                default_model="local-test",
                enabled=True,
            ),
        },
    )
    store.load.return_value = ready_settings
    capability, settings = main._embedded_agent_readiness()
    assert capability == {
        "status": "ready",
        "reason_code": "READY",
        "provider": "local",
        "model": "local-test",
    }
    assert settings is ready_settings


def test_settings_load_failure_blocks_only_the_optional_copilot(monkeypatch):
    import photondesk.main as main
    import photontest.app_services.domain.llm_settings as settings_module

    store = MagicMock()
    store.load.side_effect = PermissionError("settings unavailable")
    monkeypatch.setattr(settings_module, "get_llm_settings_store", lambda: store)
    monkeypatch.setenv("PHOTONDESK_EMBEDDED_AGENT", "on")
    get_connection = MagicMock(side_effect=AssertionError("must not open agent DB"))
    monkeypatch.setattr(main, "get_connection", get_connection)
    previous = (
        main._agent_message_store,
        main._agent_service,
        main._embedded_agent_capability,
    )
    try:
        main._initialize_embedded_agent()
        assert main._embedded_agent_capability == {
            "status": "blocked",
            "reason_code": "PROVIDER_SETTINGS_UNAVAILABLE",
            "provider": None,
            "model": None,
        }
        assert main._agent_message_store is None
        assert main._agent_service is None
        get_connection.assert_not_called()
    finally:
        (
            main._agent_message_store,
            main._agent_service,
            main._embedded_agent_capability,
        ) = previous


def test_disabled_initialization_constructs_no_agent_connection(monkeypatch):
    import photondesk.main as main

    previous = (
        main._agent_message_store,
        main._agent_service,
        main._embedded_agent_capability,
    )
    monkeypatch.setattr(
        main,
        "_embedded_agent_readiness",
        lambda: ({
            "status": "disabled",
            "reason_code": "EMBEDDED_AGENT_DISABLED",
            "provider": None,
            "model": None,
        }, None),
    )
    get_connection = MagicMock(side_effect=AssertionError("must not open agent DB"))
    monkeypatch.setattr(main, "get_connection", get_connection)
    try:
        main._initialize_embedded_agent()
        assert main._agent_message_store is None
        assert main._agent_service is None
        get_connection.assert_not_called()
    finally:
        (
            main._agent_message_store,
            main._agent_service,
            main._embedded_agent_capability,
        ) = previous


@pytest.mark.asyncio
async def test_chat_runs_off_event_loop_and_history_delete_is_busy_then_idempotent(service):
    import photondesk.main as main

    agent, sessions, messages, _ = service
    session = sessions.create(SessionCreate(name="test"))

    class BlockingClient:
        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()

        def chat(self, _messages, *, tools):
            assert tools is None
            self.started.set()
            assert self.release.wait(timeout=2)
            return SimpleNamespace(content="finished")

    blocking_client = BlockingClient()
    agent._llm_client = blocking_client
    previous = (
        main._session_store,
        main._agent_service,
        main._embedded_agent_capability,
    )
    main._session_store = sessions
    main._agent_service = agent
    main._embedded_agent_capability = {
        "status": "ready",
        "reason_code": "READY",
        "provider": "local",
        "model": "test",
    }
    try:
        async with AsyncClient(
            transport=ASGITransport(app=main.app),
            base_url="http://test",
        ) as http:
            chat = asyncio.create_task(http.post(
                f"/api/sessions/{session.id}/agent/chat",
                json={"message": "explain"},
            ))
            assert await asyncio.to_thread(blocking_client.started.wait, 1)

            busy = await http.delete(f"/api/sessions/{session.id}/agent/history")
            assert busy.status_code == 409

            blocking_client.release.set()
            response = await chat
            assert response.status_code == 200
            assert response.json()["message"]["content"] == "finished"

            deleted = await http.delete(f"/api/sessions/{session.id}/agent/history")
            assert deleted.status_code == 204
            assert messages.list_messages(session.id) == []
            assert (
                await http.delete(f"/api/sessions/{session.id}/agent/history")
            ).status_code == 204
    finally:
        (
            main._session_store,
            main._agent_service,
            main._embedded_agent_capability,
        ) = previous


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, reason_code",
    [
        ("disabled", "EMBEDDED_AGENT_DISABLED"),
        ("blocked", "PROVIDER_CONFIGURATION_REQUIRED"),
    ],
)
async def test_unavailable_history_delete_is_idempotent_and_chat_is_unavailable(
    status,
    reason_code,
):
    import photondesk.main as main
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "desk.db"
        init_db(path)
        connection = get_connection(path)
        main._session_store = SessionStore(connection)
        main._session_store.create(SessionCreate(name="test"))
        session_id = main._session_store.list()[0].id
        main._embedded_agent_capability = {
            "status": status,
            "reason_code": reason_code,
            "provider": None,
            "model": None,
        }
        main._agent_service = None
        original_path = main.DB_PATH
        main.DB_PATH = path
        try:
            async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as http:
                assert (await http.get("/api/sessions/agent/capability")).json()["status"] == status
                assert (await http.get("/api/capabilities")).status_code == 404
                assert (await http.post("/api/capabilities/preflight", json={})).status_code == 404
                assert (await http.post(f"/api/sessions/{session_id}/agent/chat", json={"message": "hello"})).status_code == 503
                assert (await http.delete(f"/api/sessions/{session_id}/agent/history")).status_code == 204
        finally:
            main.DB_PATH = original_path
            main._session_store = None
            connection.close()
