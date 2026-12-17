"""LLM Provider Service - unified interface for multiple LLM providers."""
from __future__ import annotations
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Iterator, Callable
from ..domain.llm_settings import (
    LLMProvider, LLMSettings, ProviderConfig, 
    get_llm_settings, get_llm_settings_store
)

logger = logging.getLogger(__name__)

@dataclass
class Message:
    """Chat message."""
    role: str  # "system", "user", "assistant", "tool"
    content: str
    tool_calls: Optional[List[Dict]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None  # For tool results
    
    def to_dict(self) -> dict:
        d = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d

@dataclass
class ToolDefinition:
    """Tool definition for function calling."""
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON Schema
    
    def to_openai_format(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }

@dataclass
class LLMResponse:
    """Unified response from LLM."""
    content: str = ""
    tool_calls: List[Dict] = field(default_factory=list)
    finish_reason: str = "stop"
    model: str = ""
    usage: Dict[str, int] = field(default_factory=dict)
    raw_response: Optional[Dict] = None

class LLMClient:
    """Unified client for multiple LLM providers."""
    
    def __init__(self, settings: Optional[LLMSettings] = None):
        self.settings = settings or get_llm_settings()
        self._http_client = None
    
    @property
    def http_client(self):
        if self._http_client is None:
            import httpx
            self._http_client = httpx.Client(timeout=self.settings.timeout_seconds)
        return self._http_client
    
    def close(self):
        """Close the HTTP client if it was created."""
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None
    
    def get_active_config(self) -> ProviderConfig:
        """Get the active provider configuration."""
        config = self.settings.get_active_config()
        if not config:
            raise ValueError(f"No configuration for provider: {self.settings.active_provider}")
        return config

    def list_models(self, provider: Optional[LLMProvider] = None) -> List[str]:
        """List available models for a provider (best-effort).
        
        Notes:
        - OpenAI/OpenRouter/LOCAL are treated as OpenAI-compatible and use GET /models.
        - Google uses GET /models with the key in an authentication header.
        - Anthropic may not support model listing on all API versions; we fall back to empty list.
        
        Returns:
            Sorted list of model IDs. Empty list means "unavailable".
        """
        if provider is None:
            config = self.get_active_config()
        else:
            config = self.settings.providers.get(provider.value)
            if config is None:
                raise ValueError(f"No configuration for provider: {provider.value}")
        prov = config.provider
        base = (config.base_url or "").rstrip("/")
        if not base:
            return []
        timeout_s = min(20.0, float(getattr(self.settings, "timeout_seconds", 20.0) or 20.0))
        if prov in (LLMProvider.OPENAI, LLMProvider.OPENROUTER, LLMProvider.LOCAL):
            url = f"{base}/models"
            headers = {"Content-Type": "application/json", **(config.extra_headers or {})}
            if config.api_key:
                headers["Authorization"] = f"Bearer {config.api_key}"
            if prov == LLMProvider.OPENROUTER:
                headers.setdefault("HTTP-Referer", "https://photontest.app")
                headers.setdefault("X-Title", "PhotonTest Agent")
            resp = self.http_client.get(url, headers=headers, timeout=timeout_s)
            resp.raise_for_status()
            return _parse_model_list_json(resp.json())
        if prov == LLMProvider.GOOGLE:
            url = f"{base}/models"
            headers = {"Content-Type": "application/json", **(config.extra_headers or {})}
            if config.api_key:
                headers["x-goog-api-key"] = config.api_key
            resp = self.http_client.get(url, headers=headers, timeout=timeout_s)
            resp.raise_for_status()
            data = resp.json()
            out: List[str] = []
            if isinstance(data, dict) and isinstance(data.get("models"), list):
                for item in data["models"]:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("name") or item.get("id") or item.get("model")
                    if not name:
                        continue
                    name = str(name)
                    if name.startswith("models/"):
                        name = name.split("/", 1)[1]
                    out.append(name)
            return sorted(set(out))
        if prov == LLMProvider.ANTHROPIC:
            # Best-effort: Anthropic model listing is not always available; avoid breaking UI.
            try:
                url = f"{base}/models"
                headers = {
                    "x-api-key": config.api_key,
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                }
                resp = self.http_client.get(url, headers=headers, timeout=timeout_s)
                resp.raise_for_status()
                return _parse_model_list_json(resp.json())
            except Exception:
                return []
        return []
    
    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[ToolDefinition]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request."""
        config = self.get_active_config()
        provider = config.provider
        model = model or config.default_model
        temperature = temperature if temperature is not None else self.settings.temperature
        max_tokens = max_tokens or self.settings.max_tokens
        # Retry transient failures (429/5xx/network) to improve UX.
        max_retries = int(getattr(self.settings, "max_retries", 0) or 0)
        last_err: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                if provider in (LLMProvider.OPENAI, LLMProvider.OPENROUTER, LLMProvider.LOCAL):
                    return self._chat_openai_compatible(
                        config, messages, tools, model, temperature, max_tokens, stream
                    )
                elif provider == LLMProvider.ANTHROPIC:
                    return self._chat_anthropic(
                        config, messages, tools, model, temperature, max_tokens
                    )
                elif provider == LLMProvider.GOOGLE:
                    return self._chat_google(
                        config, messages, tools, model, temperature, max_tokens
                    )
                else:
                    raise ValueError(f"Unsupported provider: {provider}")
            except Exception as e:
                last_err = e
                # Only retry on obvious transient cases.
                try:
                    import httpx
                    if isinstance(e, httpx.HTTPStatusError):
                        code = e.response.status_code
                        if code not in (429, 500, 502, 503, 504):
                            raise
                    elif not isinstance(e, httpx.RequestError):
                        raise
                except Exception:
                    break
                if attempt >= max_retries:
                    break
                sleep_s = min(8.0, 0.5 * (2 ** attempt))
                time.sleep(sleep_s)
        raise last_err if last_err else RuntimeError("LLM request failed")
    
    def _chat_openai_compatible(
        self,
        config: ProviderConfig,
        messages: List[Message],
        tools: Optional[List[ToolDefinition]],
        model: str,
        temperature: float,
        max_tokens: int,
        stream: bool = False,
    ) -> LLMResponse:
        """Chat with OpenAI-compatible APIs (OpenAI, OpenRouter, Ollama)."""
        base = (config.base_url or "").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {"Content-Type": "application/json", **(config.extra_headers or {})}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        # OpenRouter-specific headers
        if config.provider == LLMProvider.OPENROUTER:
            headers["HTTP-Referer"] = "https://photontest.app"
            headers["X-Title"] = "PhotonTest Agent"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if config.provider == LLMProvider.OPENAI and (model == "o1" or model.startswith("o1-")):
            payload["max_completion_tokens"] = payload.pop("max_tokens")
            payload.pop("temperature")
        if tools:
            payload["tools"] = [t.to_openai_format() for t in tools]
            payload["tool_choice"] = "auto"
        if (
            config.provider == LLMProvider.OPENROUTER
            and bool(getattr(self.settings, "openrouter_reasoning_enabled", True))
        ):
            effort = str(getattr(self.settings, "openrouter_reasoning_effort", "high") or "high").lower()
            if effort not in {"low", "medium", "high"}:
                effort = "high"
            payload["reasoning"] = {"effort": effort}
        response = self.http_client.post(url, headers=headers, json=payload)
        # Some models reject reasoning params; retry once without them.
        if (
            response.status_code == 400
            and config.provider == LLMProvider.OPENROUTER
            and "reasoning" in payload
        ):
            retry_payload = dict(payload)
            retry_payload.pop("reasoning", None)
            response = self.http_client.post(url, headers=headers, json=retry_payload)
        response.raise_for_status()
        data = response.json()
        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})
        return LLMResponse(
            content=message.get("content", "") or "",
            tool_calls=message.get("tool_calls", []),
            finish_reason=choice.get("finish_reason", "stop"),
            model=data.get("model", model),
            usage=data.get("usage", {}),
            raw_response=data,
        )

    def _chat_anthropic(
        self,
        config: ProviderConfig,
        messages: List[Message],
        tools: Optional[List[ToolDefinition]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Chat with Anthropic API."""
        base = (config.base_url or "").rstrip("/")
        url = f"{base}/messages"
        headers = {
            "x-api-key": config.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        system_prompt = ""
        anthropic_messages = []
        for m in messages:
            if m.role == "system":
                system_prompt = m.content
            elif m.role == "assistant":
                if getattr(m, "tool_calls", None):
                    blocks: List[Dict[str, Any]] = []
                    if m.content:
                        blocks.append({"type": "text", "text": m.content})
                    for tc in getattr(m, "tool_calls", None) or []:
                        func = tc.get("function", {})
                        name = func.get("name", "")
                        raw_args = func.get("arguments", "{}")
                        try:
                            inp = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                        except Exception:
                            inp = {}
                        blocks.append({
                            "type": "tool_use",
                            "id": tc.get("id") or f"call_{name}",
                            "name": name,
                            "input": inp,
                        })
                    anthropic_messages.append({"role": "assistant", "content": blocks})
                else:
                    anthropic_messages.append({"role": "assistant", "content": m.content})
            elif m.role == "tool":
                anthropic_messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": getattr(m, "tool_call_id", None) or (getattr(m, "name", None) or "tool_call"),
                        "content": m.content,
                    }],
                })
            else:
                anthropic_messages.append({"role": m.role, "content": m.content})
        payload: Dict[str, Any] = {
            "model": model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if tools:
            payload["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        response = self.http_client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        content_blocks = data.get("content", [])
        text_content = ""
        tool_calls = []
        for block in content_blocks:
            if block.get("type") == "text":
                text_content += block.get("text", "")
            elif block.get("type") == "tool_use":
                tool_calls.append({
                    "id": block.get("id"),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": json.dumps(block.get("input", {})),
                    },
                })
        return LLMResponse(
            content=text_content,
            tool_calls=tool_calls,
            finish_reason=data.get("stop_reason", "stop"),
            model=data.get("model", model),
            usage={
                "prompt_tokens": data.get("usage", {}).get("input_tokens", 0),
                "completion_tokens": data.get("usage", {}).get("output_tokens", 0),
            },
            raw_response=data,
        )

    def _chat_google(
        self,
        config: ProviderConfig,
        messages: List[Message],
        tools: Optional[List[ToolDefinition]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Chat with Google Gemini API."""
        base = (config.base_url or "").rstrip("/")
        url = f"{base}/models/{model}:generateContent"
        contents = []
        system_instruction = None
        for m in messages:
            if m.role == "system":
                system_instruction = {"parts": [{"text": m.content}]}
            elif m.role == "assistant":
                parts: List[Dict[str, Any]] = []
                if m.content:
                    parts.append({"text": m.content})
                if getattr(m, "tool_calls", None):
                    for tc in getattr(m, "tool_calls", None) or []:
                        func = tc.get("function", {})
                        name = func.get("name", "")
                        raw_args = func.get("arguments", "{}")
                        try:
                            args_obj = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                        except Exception:
                            args_obj = {}
                        parts.append({"functionCall": {"name": name, "args": args_obj}})
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif m.role == "tool":
                fn_name = getattr(m, "name", None) or "tool"
                contents.append({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {"name": fn_name, "response": {"result": m.content}},
                    }],
                })
            else:
                role = "user" if m.role == "user" else "model"
                contents.append({"role": role, "parts": [{"text": m.content}]})
        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = system_instruction
        if tools:
            payload["tools"] = [{
                "functionDeclarations": [
                    {"name": t.name, "description": t.description, "parameters": t.parameters}
                    for t in tools
                ]
            }]
        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["x-goog-api-key"] = config.api_key
        response = self.http_client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        candidates = data.get("candidates", [{}])
        if not candidates:
            return LLMResponse(content="", finish_reason="error")
        content = candidates[0].get("content", {})
        parts = content.get("parts", [])
        text_content = ""
        tool_calls = []
        for part in parts:
            if "text" in part:
                text_content += part["text"]
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append({
                    "id": f"call_{fc['name']}",
                    "type": "function",
                    "function": {
                        "name": fc["name"],
                        "arguments": json.dumps(fc.get("args", {})),
                    },
                })
        return LLMResponse(
            content=text_content,
            tool_calls=tool_calls,
            finish_reason=candidates[0].get("finishReason", "STOP"),
            model=model,
            usage=data.get("usageMetadata", {}),
            raw_response=data,
        )


def _parse_model_list_json(data: Any) -> List[str]:
    """Parse common model-list response shapes into a sorted list of IDs."""
    items: List[Any] = []
    if isinstance(data, dict):
        if isinstance(data.get("data"), list):
            items = data["data"]
        elif isinstance(data.get("models"), list):
            items = data["models"]
        elif isinstance(data.get("result"), list):
            items = data["result"]
    out: List[str] = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
            continue
        if not isinstance(item, dict):
            continue
        mid = item.get("id") or item.get("name") or item.get("model") or item.get("slug")
        if mid:
            out.append(str(mid))
    # De-dup + stable sort
    return sorted(set(out))

# Convenience functions
_client: Optional[LLMClient] = None

def get_llm_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client

def reset_llm_client():
    """Reset client (e.g., after settings change)."""
    global _client
    if _client:
        _client.close()
    _client = None

def chat_completion(
    messages: List[Message],
    tools: Optional[List[ToolDefinition]] = None,
    **kwargs
) -> LLMResponse:
    """Quick chat completion with current settings."""
    return get_llm_client().chat(messages, tools, **kwargs)

