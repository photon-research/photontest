"""Read-only embedded PhotonDesk copilot."""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Any

from photondesk.services.agent_message_store import AgentMessageStore
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photontest.app_services.domain.portfolio_config import StrategyConfig
from photontest.app_services.services.engine_options_schema import UI_VISIBLE_KEYS
from photontest.selectors.contracts import SELECTOR_PUBLIC_KEYS

logger = logging.getLogger(__name__)

MAX_USER_MESSAGE_CHARS = 8_000
MAX_HISTORY_MESSAGES = 20
MAX_DISPLAY_MESSAGES = 200
MAX_CONTEXT_CHARS = 24_000
_SECRET_KEY_PARTS = ("api_key", "apikey", "secret", "password", "token", "access_key", "private_key")
_PRIVATE_DYNAMIC_KEY_PARTS = (
    "account", "broker", "credential", "live", "path", "provenance", "uri", "url",
)
_PORTFOLIO_CONTEXT_SCALARS = {
    "name", "description", "initial_capital", "account_model", "benchmark_source",
}
_STRATEGY_CONTEXT_KEYS = frozenset(
    key for key in StrategyConfig.__dataclass_fields__ if not key.startswith("_")
)
_ENGINE_CONTEXT_KEYS = UI_VISIBLE_KEYS | {
    "adjustment_policy", "commission_fixed", "commission_rate", "corporate_action_policy",
    "dividend_policy", "entry_fee_rate", "exit_fee_rate", "exit_time", "fee_model",
    "include_funding_rates", "slippage_bps", "split_policy",
}
_GROUP_CONTEXT_KEYS = {
    "id", "name", "members", "strategies", "max_same_symbol", "max_same_category",
    "max_positions", "max_new_positions", "max_invested", "max_long_invested",
    "max_short_invested", "cap_long", "cap_short", "cap_net", "cap_gross",
}
_DROP = object()


class _Message:
    """Small adapter for the shared LLM client message protocol."""

    def __init__(self, role: str, content: str) -> None:
        self.role = role
        self.content = content

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


def _is_secret_key(key: str) -> bool:
    lower_key = key.lower()
    return any(part in lower_key for part in _SECRET_KEY_PARTS)


def _is_private_dynamic_key(key: str) -> bool:
    lower_key = key.lower()
    return _is_secret_key(key) or any(
        part in lower_key for part in _PRIVATE_DYNAMIC_KEY_PARTS
    )


def _redact(value: Any, key: str = "") -> Any:
    """Keep only ordinary research values out of the provider prompt."""
    if _is_secret_key(key):
        return "[redacted]"
    if isinstance(value, dict):
        return {str(k): _redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str) and (
        value.startswith(("/", "\\\\"))
        or re.match(r"^[A-Za-z]:[\\\\/]", value) is not None
        or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", value) is not None
    ):
        return "[redacted external location]"
    return value


def _safe_leaf(value: Any, key: str = "") -> Any:
    if _is_secret_key(key):
        return _DROP
    if value is None or isinstance(value, (str, int, float, bool)):
        return _redact(value, key)
    if isinstance(value, list) and all(
        item is None or isinstance(item, (str, int, float, bool))
        for item in value
    ):
        return [_redact(item) for item in value]
    return _DROP


def _safe_dynamic_mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    for raw_key, item in value.items():
        key = str(raw_key)
        if _is_private_dynamic_key(key):
            continue
        safe = _safe_leaf(item, key)
        if safe is not _DROP:
            result[key] = safe
    return result


def _safe_selector(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    for key in SELECTOR_PUBLIC_KEYS:
        if key in value:
            safe = _safe_leaf(value[key], key)
            if safe is not _DROP:
                result[key] = safe
    return result


def _safe_strategy(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    for key in _STRATEGY_CONTEXT_KEYS:
        if key not in value:
            continue
        if key in {"python_parameters", "vars"}:
            safe_mapping = _safe_dynamic_mapping(value[key])
            if safe_mapping:
                result[key] = safe_mapping
            continue
        if key == "selector":
            selector = _safe_selector(value[key])
            if selector:
                result[key] = selector
            continue
        safe = _safe_leaf(value[key], key)
        if safe is not _DROP:
            result[key] = safe
    return result


def _safe_session_context(config: dict[str, Any]) -> dict[str, Any]:
    context: dict[str, Any] = {}
    for key in _PORTFOLIO_CONTEXT_SCALARS:
        if key in config:
            safe = _safe_leaf(config[key], key)
            if safe is not _DROP:
                context[key] = safe

    strategies = [
        safe for item in config.get("strategies") or []
        if (safe := _safe_strategy(item))
    ]
    if strategies:
        context["strategies"] = strategies

    selectors = config.get("selectors")
    if isinstance(selectors, dict):
        safe_selectors = {
            str(name): safe
            for name, item in selectors.items()
            if not _is_secret_key(str(name)) and (safe := _safe_selector(item))
        }
        if safe_selectors:
            context["selectors"] = safe_selectors

    groups = config.get("groups")
    if isinstance(groups, list):
        safe_groups = []
        for group in groups:
            if not isinstance(group, dict):
                continue
            safe_group = {
                key: safe
                for key in _GROUP_CONTEXT_KEYS
                if key in group and (safe := _safe_leaf(group[key], key)) is not _DROP
            }
            if safe_group:
                safe_groups.append(safe_group)
        if safe_groups:
            context["groups"] = safe_groups

    parameters = _safe_dynamic_mapping(config.get("parameters"))
    if parameters:
        context["parameters"] = parameters

    engine_options = config.get("engine_options")
    if isinstance(engine_options, dict):
        safe_engine_options = {
            key: safe
            for key in _ENGINE_CONTEXT_KEYS
            if key in engine_options
            and (safe := _safe_leaf(engine_options[key], key)) is not _DROP
        }
        if safe_engine_options:
            context["engine_options"] = safe_engine_options
    return context


class AgentService:
    """One bounded, writer-free chat turn for the active research session."""

    def __init__(
        self,
        session_store: SessionStore,
        run_store: RunStore,
        message_store: AgentMessageStore,
        *,
        llm_client: Any,
    ) -> None:
        self.session_store = session_store
        self.run_store = run_store
        self.message_store = message_store
        self._llm_client = llm_client
        self._turn_lock = threading.Lock()

    def try_acquire_turn(self) -> bool:
        """Acquire the process-wide guard without queueing another browser turn."""
        return self._turn_lock.acquire(blocking=False)

    def release_turn(self) -> None:
        if self._turn_lock.locked():
            self._turn_lock.release()

    def close(self) -> None:
        close = getattr(self._llm_client, "close", None)
        if callable(close):
            close()

    def build_system_prompt(self, session_id: str) -> str:
        session = self.session_store.get(session_id)
        context: dict[str, Any] = {}
        if session is not None:
            config = session.portfolio_config or {}
            if isinstance(config, str):
                try:
                    config = json.loads(config)
                except ValueError:
                    config = {}
            if isinstance(config, dict):
                context["session"] = _safe_session_context(config)
            context["dates"] = {
                "start": _redact(session.start_date),
                "end": _redact(session.end_date),
                "data_source": _redact(session.data_source),
            }
        try:
            latest = self.run_store.latest_completed_run(session_id)
            if latest is not None:
                context["latest_completed_run"] = _redact({
                    "run_number": latest.run_number,
                    "sharpe": latest.sharpe,
                    "duration_ms": latest.duration_ms,
                })
        except Exception:
            logger.info("Could not load latest metrics for embedded copilot", exc_info=True)
        encoded = json.dumps(context, default=str, sort_keys=True)
        if len(encoded) > MAX_CONTEXT_CHARS:
            encoded = encoded[:MAX_CONTEXT_CHARS] + "…[truncated]"
        return (
            "You are the PhotonDesk embedded research copilot. Explain the active "
            "session, strategy expressions, and the supplied latest metrics. You are "
            "read-only: do not claim to save, validate, run, probe, compare, optimize, "
            "or change any configuration. Suggest edits only as text for the user to "
            "apply in the native editor.\n\n"
            f"Read-only session context:\n{encoded}"
        )

    def run_turn_with_held_lock(self, session_id: str, user_message: str) -> dict:
        """Run the already-guarded turn and always release the guard on completion."""
        try:
            return self.run_turn(session_id, user_message)
        finally:
            self.release_turn()

    def run_turn(self, session_id: str, user_message: str) -> dict:
        message = user_message.strip()
        if not message:
            raise ValueError("Message must not be empty")
        if len(message) > MAX_USER_MESSAGE_CHARS:
            raise ValueError(f"Message exceeds {MAX_USER_MESSAGE_CHARS} characters")

        self.message_store.create(session_id, "user", message)
        history = self.message_store.list_messages(
            session_id,
            limit=MAX_HISTORY_MESSAGES,
        )
        messages = [_Message("system", self.build_system_prompt(session_id))]
        messages.extend(
            _Message(item["role"], item["content"])
            for item in history
            if item["role"] in {"user", "assistant"}
        )
        try:
            response = self._llm_client.chat(messages, tools=None)
            content = str(getattr(response, "content", "") or "")
        except Exception:
            logger.warning("Embedded copilot provider request failed", exc_info=True)
            content = "The configured provider could not complete this request."
        return self.message_store.create(session_id, "assistant", content)
