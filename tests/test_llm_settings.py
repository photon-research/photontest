"""Tests for LLM settings and provider configuration."""
import pytest
import tempfile
import json
from pathlib import Path
from photontest.app_services.domain.llm_settings import (
    LLMProvider, ProviderConfig, LLMSettings, LLMSettingsStore, ContextPackMode,
    DEFAULT_PROVIDER_CONFIGS, POPULAR_MODELS, DEFAULT_AGENT_MAX_TOKENS
)


class TestLLMProvider:
    def test_provider_enum_values(self):
        assert LLMProvider.OPENROUTER.value == "openrouter"
        assert LLMProvider.OPENAI.value == "openai"
        assert LLMProvider.ANTHROPIC.value == "anthropic"
        assert LLMProvider.GOOGLE.value == "google"
        assert LLMProvider.LOCAL.value == "local"


class TestProviderConfig:
    def test_default_values(self):
        config = ProviderConfig(provider=LLMProvider.OPENAI)
        assert config.api_key == ""
        assert config.enabled is True
        assert config.extra_headers == {}

    def test_to_dict_from_dict_roundtrip(self):
        config = ProviderConfig(
            provider=LLMProvider.OPENROUTER,
            api_key="test-key",
            base_url="https://example.com",
            default_model="test-model",
        )
        d = config.to_dict()
        restored = ProviderConfig.from_dict(d)
        assert restored.provider == config.provider
        assert restored.api_key == config.api_key
        assert restored.base_url == config.base_url
        assert restored.default_model == config.default_model


class TestLLMSettings:
    def test_default_initialization(self):
        settings = LLMSettings()
        assert settings.active_provider == LLMProvider.OPENROUTER
        assert len(settings.providers) > 0
        assert "openrouter" in settings.providers
        assert settings.context_pack_mode == ContextPackMode.FULL
        assert settings.max_tokens == DEFAULT_AGENT_MAX_TOKENS
        assert settings.openrouter_reasoning_enabled is True
        assert settings.openrouter_reasoning_effort == "high"

    def test_get_active_config(self):
        settings = LLMSettings()
        config = settings.get_active_config()
        assert config is not None
        assert config.provider == LLMProvider.OPENROUTER

    def test_set_api_key(self):
        settings = LLMSettings()
        settings.set_api_key(LLMProvider.OPENAI, "sk-test123")
        assert settings.providers["openai"].api_key == "sk-test123"

    def test_is_configured_without_key(self):
        settings = LLMSettings()
        assert settings.is_configured() is False

    def test_is_configured_with_key(self):
        settings = LLMSettings()
        settings.set_api_key(LLMProvider.OPENROUTER, "test-key")
        assert settings.is_configured() is True

    def test_local_provider_no_key_needed(self):
        settings = LLMSettings()
        settings.active_provider = LLMProvider.LOCAL
        settings.providers["local"].base_url = "http://localhost:11434/v1"
        settings.providers["local"].enabled = True  # Must enable local provider
        assert settings.is_configured(LLMProvider.LOCAL) is True

    def test_to_dict_from_dict_roundtrip(self):
        settings = LLMSettings()
        settings.active_provider = LLMProvider.ANTHROPIC
        settings.temperature = 0.5
        settings.max_tokens = 2048
        settings.openrouter_reasoning_enabled = False
        settings.openrouter_reasoning_effort = "medium"
        settings.context_pack_mode = ContextPackMode.COMPACT
        d = settings.to_dict()
        restored = LLMSettings.from_dict(d)
        assert restored.active_provider == settings.active_provider
        assert restored.temperature == settings.temperature
        assert restored.max_tokens == settings.max_tokens
        assert restored.openrouter_reasoning_enabled is False
        assert restored.openrouter_reasoning_effort == "medium"
        assert restored.context_pack_mode == settings.context_pack_mode


class TestLLMSettingsStore:
    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LLMSettingsStore(Path(tmpdir))
            settings = LLMSettings()
            settings.active_provider = LLMProvider.OPENAI
            settings.temperature = 0.3
            store.save(settings)
            # Clear cache and reload
            store._settings = None
            loaded = store.load()
            assert loaded.active_provider == LLMProvider.OPENAI
            assert loaded.temperature == 0.3

    def test_update(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = LLMSettingsStore(Path(tmpdir))
            store.update(temperature=0.9, max_tokens=8000)
            settings = store.get()
            assert settings.temperature == 0.9
            assert settings.max_tokens == 8000


class TestDefaultConfigs:
    def test_all_providers_have_defaults(self):
        for provider in LLMProvider:
            assert provider in DEFAULT_PROVIDER_CONFIGS

    def test_all_providers_have_models(self):
        for provider in LLMProvider:
            assert provider in POPULAR_MODELS
            assert len(POPULAR_MODELS[provider]) > 0

    def test_default_urls_set(self):
        for provider, config in DEFAULT_PROVIDER_CONFIGS.items():
            assert config.base_url is not None
            assert config.default_model != ""

