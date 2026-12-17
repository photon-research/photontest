import pytest
import httpx
from photontest.app_services.services.llm_provider import LLMClient, Message
from photontest.app_services.domain.llm_settings import LLMSettings, LLMProvider


class _Resp:
    def __init__(self, data):
        self._data = data
        self.status_code = 200
        self.text = ""

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


class _HTTP:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return _Resp(self.payload)


class _ChatResp:
    def __init__(self, status_code: int, data):
        self.status_code = status_code
        self._data = data
        self.text = ""
        self.request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        self.response = httpx.Response(status_code, request=self.request)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("bad status", request=self.request, response=self.response)

    def json(self):
        return self._data


def test_list_models_openai_compatible_parses_data_ids(monkeypatch):
    settings = LLMSettings(active_provider=LLMProvider.OPENAI)
    cfg = settings.providers[LLMProvider.OPENAI.value]
    cfg.api_key = "x"
    client = LLMClient(settings)
    client._http_client = _HTTP({"data": [{"id": "gpt-4o"}, {"id": "o1"}]})
    models = client.list_models()
    assert models == ["gpt-4o", "o1"]


def test_list_models_openrouter_parses_ids(monkeypatch):
    settings = LLMSettings(active_provider=LLMProvider.OPENROUTER)
    cfg = settings.providers[LLMProvider.OPENROUTER.value]
    cfg.api_key = ""
    client = LLMClient(settings)
    client._http_client = _HTTP({"data": [{"id": "anthropic/claude-opus-4"}, {"id": "openai/gpt-4o"}]})
    models = client.list_models()
    assert "anthropic/claude-opus-4" in models


def test_list_models_google_parses_models_name(monkeypatch):
    settings = LLMSettings(active_provider=LLMProvider.GOOGLE)
    cfg = settings.providers[LLMProvider.GOOGLE.value]
    cfg.api_key = "x"
    client = LLMClient(settings)
    client._http_client = _HTTP({"models": [{"name": "models/gemini-2.0-pro"}, {"name": "models/gemini-2.0-flash"}]})
    models = client.list_models()
    assert models == ["gemini-2.0-flash", "gemini-2.0-pro"]


def test_list_models_anthropic_returns_empty_on_failure(monkeypatch):
    class _BadHTTP:
        def get(self, url, **kwargs):
            raise RuntimeError("nope")
    settings = LLMSettings(active_provider=LLMProvider.ANTHROPIC)
    cfg = settings.providers[LLMProvider.ANTHROPIC.value]
    cfg.api_key = "x"
    client = LLMClient(settings)
    client._http_client = _BadHTTP()
    assert client.list_models() == []


def test_openrouter_chat_sends_reasoning_by_default():
    settings = LLMSettings(active_provider=LLMProvider.OPENROUTER)
    cfg = settings.providers[LLMProvider.OPENROUTER.value]
    cfg.api_key = "x"

    class _HTTPChat:
        def __init__(self):
            self.calls = []

        def post(self, url, **kwargs):
            self.calls.append(kwargs.get("json", {}))
            return _ChatResp(200, {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "model": "google/gemini-3-flash-preview",
                "usage": {},
            })

    client = LLMClient(settings)
    mock_http = _HTTPChat()
    client._http_client = mock_http
    resp = client.chat([Message(role="user", content="hi")], max_tokens=16)
    assert resp.content == "ok"
    assert len(mock_http.calls) == 1
    assert mock_http.calls[0].get("reasoning") == {"effort": "high"}


def test_openrouter_chat_retries_without_reasoning_on_400():
    settings = LLMSettings(active_provider=LLMProvider.OPENROUTER)
    cfg = settings.providers[LLMProvider.OPENROUTER.value]
    cfg.api_key = "x"

    class _HTTPChatFallback:
        def __init__(self):
            self.calls = []

        def post(self, url, **kwargs):
            payload = kwargs.get("json", {})
            self.calls.append(payload)
            if len(self.calls) == 1:
                return _ChatResp(400, {"error": {"message": "unsupported reasoning"}})
            return _ChatResp(200, {
                "choices": [{"message": {"content": "ok2"}, "finish_reason": "stop"}],
                "model": "google/gemini-3-flash-preview",
                "usage": {},
            })

    client = LLMClient(settings)
    mock_http = _HTTPChatFallback()
    client._http_client = mock_http
    resp = client.chat([Message(role="user", content="hello")], max_tokens=16)
    assert resp.content == "ok2"
    assert len(mock_http.calls) == 2
    assert mock_http.calls[0].get("reasoning") == {"effort": "high"}
    assert "reasoning" not in mock_http.calls[1]


