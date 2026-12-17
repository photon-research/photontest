"""LLM Provider Settings - configuration for AI agent integrations."""
from __future__ import annotations
import json
import os
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, Any, List

from ..services.io_utils import atomic_write_json

DEFAULT_LLM_CONFIG_DIR = Path.home() / ".local" / "share" / "photontest_gui"
LEGACY_LLM_CONFIG_DIR = Path.home() / ".photontest_gui"
DEFAULT_AGENT_MAX_TOKENS = 8192
OPENROUTER_DEFAULT_MODEL = "google/gemini-3-flash-preview"
OPENROUTER_LEGACY_DEFAULT_MODELS = {
    "",
    "google/gemini-3.0-flash-thinking",
    "anthropic/claude-sonnet-4.5",
    "anthropic/claude-sonnet-4",
}

class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENROUTER = "openrouter"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    LOCAL = "local"  # Ollama, LM Studio, etc.


class ContextPackMode(str, Enum):
    """How much built-in strategy documentation to include in agent prompts."""
    FULL = "full"
    COMPACT = "compact"

@dataclass
class ProviderConfig:
    """Configuration for a single LLM provider."""
    provider: LLMProvider
    api_key: str = ""
    base_url: Optional[str] = None  # Override for local/custom endpoints
    default_model: str = ""
    enabled: bool = True
    # Provider-specific options
    extra_headers: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        d = asdict(self)
        d["provider"] = self.provider.value
        return d
    
    @classmethod
    def from_dict(cls, d: dict) -> "ProviderConfig":
        return cls(
            provider=LLMProvider(d["provider"]),
            api_key=d.get("api_key", ""),
            base_url=d.get("base_url"),
            default_model=d.get("default_model", ""),
            enabled=d.get("enabled", True),
            extra_headers=d.get("extra_headers", {}),
        )

# Default configurations for each provider
DEFAULT_PROVIDER_CONFIGS: Dict[LLMProvider, ProviderConfig] = {
    LLMProvider.OPENROUTER: ProviderConfig(
        provider=LLMProvider.OPENROUTER,
        base_url="https://openrouter.ai/api/v1",
        default_model=OPENROUTER_DEFAULT_MODEL,
    ),
    LLMProvider.OPENAI: ProviderConfig(
        provider=LLMProvider.OPENAI,
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o",
    ),
    LLMProvider.ANTHROPIC: ProviderConfig(
        provider=LLMProvider.ANTHROPIC,
        base_url="https://api.anthropic.com/v1",
        default_model="claude-sonnet-4-20250514",
    ),
    LLMProvider.GOOGLE: ProviderConfig(
        provider=LLMProvider.GOOGLE,
        base_url="https://generativelanguage.googleapis.com/v1beta",
        default_model="gemini-2.0-flash",
    ),
    LLMProvider.LOCAL: ProviderConfig(
        provider=LLMProvider.LOCAL,
        base_url="http://localhost:11434/v1",  # Ollama default
        default_model="llama3.2",
        enabled=False,
    ),
}

# Quick model list for Agent page dropdown (commonly used, curated)
AGENT_QUICK_MODELS: List[str] = [
    "google/gemini-3-flash-preview",     # Default (OpenRouter; current Gemini 3 Flash slug)
    "anthropic/claude-sonnet-4.6",       # Strong quality/speed balance
    "anthropic/claude-opus-4.6",         # Highest quality, higher cost
    "openai/gpt-5.4",                    # GPT flagship
    "anthropic/claude-sonnet-4.5",       # Stable fallback
    "openai/gpt-4o-mini",                # Fast fallback
    "deepseek/deepseek-chat-v3.1",       # Budget fallback
]

# Popular models by provider (for UI dropdown)
POPULAR_MODELS: Dict[LLMProvider, List[str]] = {
    LLMProvider.OPENROUTER: [
        "google/gemini-3-flash-preview",
        "anthropic/claude-sonnet-4.6",
        "anthropic/claude-opus-4.6",
        "openai/gpt-5.4",
        "anthropic/claude-sonnet-4.5",
        "anthropic/claude-opus-4.5",
        "anthropic/claude-opus-4",
        "anthropic/claude-sonnet-4",
        "openai/gpt-5.2-pro",
        "openai/gpt-5.2",
        "openai/gpt-4o",
        "openai/gpt-4o-mini",
        "google/gemini-3-pro-preview",
        "google/gemini-2.5-pro",
        "deepseek/deepseek-chat-v3.1",
        "deepseek/deepseek-r1",
    ],
    LLMProvider.OPENAI: [
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4-turbo",
        "o1",
        "o1-mini",
    ],
    LLMProvider.ANTHROPIC: [
        "claude-sonnet-4-20250514",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "claude-3-opus-20240229",
    ],
    LLMProvider.GOOGLE: [
        "gemini-2.0-flash",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
    ],
    LLMProvider.LOCAL: [
        "llama3.2",
        "llama3.1:70b",
        "codellama",
        "mistral",
        "mixtral",
    ],
}

@dataclass
class LLMSettings:
    """Complete LLM settings for the application."""
    active_provider: LLMProvider = LLMProvider.OPENROUTER
    providers: Dict[str, ProviderConfig] = field(default_factory=dict)
    # Agent behavior settings
    max_retries: int = 3
    timeout_seconds: float = 120.0
    temperature: float = 0.7
    max_tokens: int = DEFAULT_AGENT_MAX_TOKENS
    # OpenRouter reasoning controls ("thinking mode")
    openrouter_reasoning_enabled: bool = True
    openrouter_reasoning_effort: str = "high"  # low | medium | high
    # System prompt customization
    custom_system_prompt: str = ""
    include_context_pack: bool = True
    context_pack_mode: ContextPackMode = ContextPackMode.FULL
    # Chat features
    ai_chat_titles: bool = True  # Auto-generate chat titles using AI
    
    def __post_init__(self):
        # Initialize with defaults if empty
        if not self.providers:
            for provider, config in DEFAULT_PROVIDER_CONFIGS.items():
                self.providers[provider.value] = ProviderConfig(
                    provider=config.provider,
                    base_url=config.base_url,
                    default_model=config.default_model,
                    enabled=config.enabled,
                )
    
    def get_active_config(self) -> Optional[ProviderConfig]:
        """Get the currently active provider configuration."""
        return self.providers.get(self.active_provider.value)
    
    def set_api_key(self, provider: LLMProvider, api_key: str):
        """Set API key for a provider."""
        if provider.value in self.providers:
            self.providers[provider.value].api_key = api_key
    
    def is_configured(self, provider: Optional[LLMProvider] = None) -> bool:
        """Check if a provider (or active provider) has required config."""
        provider = provider or self.active_provider
        config = self.providers.get(provider.value)
        if not config or not config.enabled:
            return False
        # Local provider doesn't need API key
        if provider == LLMProvider.LOCAL:
            return bool(config.base_url)
        return bool(config.api_key)
    
    def to_dict(self) -> dict:
        return {
            "active_provider": self.active_provider.value,
            "providers": {k: v.to_dict() for k, v in self.providers.items()},
            "max_retries": self.max_retries,
            "timeout_seconds": self.timeout_seconds,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "openrouter_reasoning_enabled": self.openrouter_reasoning_enabled,
            "openrouter_reasoning_effort": self.openrouter_reasoning_effort,
            "custom_system_prompt": self.custom_system_prompt,
            "include_context_pack": self.include_context_pack,
            "context_pack_mode": self.context_pack_mode.value,
            "ai_chat_titles": self.ai_chat_titles,
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "LLMSettings":
        providers = {}
        for k, v in d.get("providers", {}).items():
            providers[k] = ProviderConfig.from_dict(v)
        try:
            context_pack_mode = ContextPackMode(d.get("context_pack_mode", "full"))
        except Exception:
            context_pack_mode = ContextPackMode.FULL
        return cls(
            active_provider=LLMProvider(d.get("active_provider", "openrouter")),
            providers=providers,
            max_retries=d.get("max_retries", 3),
            timeout_seconds=d.get("timeout_seconds", 120.0),
            temperature=d.get("temperature", 0.7),
            max_tokens=d.get("max_tokens", DEFAULT_AGENT_MAX_TOKENS),
            openrouter_reasoning_enabled=d.get("openrouter_reasoning_enabled", True),
            openrouter_reasoning_effort=d.get("openrouter_reasoning_effort", "high"),
            custom_system_prompt=d.get("custom_system_prompt", ""),
            include_context_pack=d.get("include_context_pack", True),
            context_pack_mode=context_pack_mode,
            ai_chat_titles=d.get("ai_chat_titles", True),
        )

class LLMSettingsStore:
    """Persistence for LLM settings with secure API key handling."""
    
    def __init__(self, config_dir: Optional[Path] = None):
        self._use_legacy = config_dir is None
        if config_dir is None:
            config_dir = DEFAULT_LLM_CONFIG_DIR
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.config_dir / "llm_settings.json"
        self.legacy_settings_path = LEGACY_LLM_CONFIG_DIR / "llm_settings.json"
        self._settings: Optional[LLMSettings] = None
    
    def load(self) -> LLMSettings:
        """Load settings from disk, merging with env vars for API keys."""
        if self._settings is not None:
            return self._settings
        load_path = self.settings_path
        if self._use_legacy and (not load_path.exists()) and self.legacy_settings_path.exists():
            load_path = self.legacy_settings_path
        if load_path.exists():
            try:
                with open(load_path) as f:
                    self._settings = LLMSettings.from_dict(json.load(f))
            except Exception:
                self._settings = LLMSettings()
        else:
            self._settings = LLMSettings()
        changed = self._apply_provider_defaults_and_migrations()
        # Override API keys from environment variables (more secure)
        self._load_env_keys()
        if changed:
            self.save(self._settings)
        return self._settings

    def _apply_provider_defaults_and_migrations(self) -> bool:
        """Ensure provider entries exist and apply safe default-model migrations."""
        if self._settings is None:
            return False
        changed = False
        for provider, default_cfg in DEFAULT_PROVIDER_CONFIGS.items():
            if provider.value not in self._settings.providers:
                self._settings.providers[provider.value] = ProviderConfig(
                    provider=default_cfg.provider,
                    base_url=default_cfg.base_url,
                    default_model=default_cfg.default_model,
                    enabled=default_cfg.enabled,
                )
                changed = True
        openrouter_cfg = self._settings.providers.get(LLMProvider.OPENROUTER.value)
        if openrouter_cfg:
            current_model = (openrouter_cfg.default_model or "").strip()
            if current_model in OPENROUTER_LEGACY_DEFAULT_MODELS:
                openrouter_cfg.default_model = OPENROUTER_DEFAULT_MODEL
                changed = True
            if not openrouter_cfg.base_url:
                openrouter_cfg.base_url = DEFAULT_PROVIDER_CONFIGS[LLMProvider.OPENROUTER].base_url
                changed = True
        if self._settings.openrouter_reasoning_effort not in {"low", "medium", "high"}:
            self._settings.openrouter_reasoning_effort = "high"
            changed = True
        return changed
    
    def _load_env_keys(self):
        """Load API keys from environment variables."""
        if self._settings is None:
            return
        env_mapping = {
            LLMProvider.OPENROUTER: "OPENROUTER_API_KEY",
            LLMProvider.OPENAI: "OPENAI_API_KEY",
            LLMProvider.ANTHROPIC: "ANTHROPIC_API_KEY",
            LLMProvider.GOOGLE: "GOOGLE_API_KEY",
        }
        for provider, env_var in env_mapping.items():
            key = os.environ.get(env_var)
            if key and provider.value in self._settings.providers:
                self._settings.providers[provider.value].api_key = key
    
    def save(self, settings: LLMSettings):
        """Save settings to disk.
        
        - If an API key is provided via environment variable, we do NOT persist it to disk.
        - On POSIX, we attempt to set file permissions to 0600.
        """
        self._settings = settings
        data = settings.to_dict()
        # If env vars are set, avoid persisting those keys to disk.
        env_mapping = {
            LLMProvider.OPENROUTER: "OPENROUTER_API_KEY",
            LLMProvider.OPENAI: "OPENAI_API_KEY",
            LLMProvider.ANTHROPIC: "ANTHROPIC_API_KEY",
            LLMProvider.GOOGLE: "GOOGLE_API_KEY",
        }
        for provider, env_var in env_mapping.items():
            if os.environ.get(env_var):
                prov = data.get("providers", {}).get(provider.value)
                if isinstance(prov, dict):
                    prov["api_key"] = ""
        atomic_write_json(self.settings_path, data, indent=2, chmod=0o600)
    
    def get(self) -> LLMSettings:
        """Get current settings (loads if needed)."""
        return self.load()
    
    def update(self, **kwargs) -> LLMSettings:
        """Update specific settings fields."""
        settings = self.load()
        for k, v in kwargs.items():
            if hasattr(settings, k):
                setattr(settings, k, v)
        self.save(settings)
        return settings

# Global singleton
_store: Optional[LLMSettingsStore] = None

def get_llm_settings_store() -> LLMSettingsStore:
    global _store
    if _store is None:
        _store = LLMSettingsStore()
    return _store

def get_llm_settings() -> LLMSettings:
    return get_llm_settings_store().get()

