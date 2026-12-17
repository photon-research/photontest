"""Tests for LiveHints dataclass and PortfolioConfig serialization."""
import pytest
from photontest.app_services.domain.portfolio_config import LiveHints, PortfolioConfig, StrategyConfig


class TestLiveHints:
    def test_default_values(self):
        h = LiveHints()
        assert h.asset_class == "equity"
        assert h.schedule == ""
        assert h.universe_source == ""
        assert h.lookback_days == 252

    def test_custom_values(self):
        h = LiveHints(asset_class="crypto", schedule="crypto_daily",
                      universe_source="bybit", lookback_days=60)
        assert h.asset_class == "crypto"
        assert h.schedule == "crypto_daily"
        assert h.universe_source == "bybit"
        assert h.lookback_days == 60

    def test_to_dict(self):
        h = LiveHints(asset_class="futures", schedule="equities_pre_open", lookback_days=90)
        d = h.to_dict()
        assert d["asset_class"] == "futures"
        assert d["schedule"] == "equities_pre_open"
        assert d["lookback_days"] == 90
        assert "universe_source" in d

    def test_from_dict_roundtrip(self):
        original = LiveHints(asset_class="crypto", schedule="crypto_daily",
                             universe_source="bybit", lookback_days=120)
        restored = LiveHints.from_dict(original.to_dict())
        assert restored.asset_class == original.asset_class
        assert restored.schedule == original.schedule
        assert restored.universe_source == original.universe_source
        assert restored.lookback_days == original.lookback_days

    def test_from_dict_ignores_unknown_keys(self):
        d = {"asset_class": "equity", "schedule": "manual", "unknown_future_field": "xyz",
             "universe_source": "", "lookback_days": 252}
        h = LiveHints.from_dict(d)
        assert h.asset_class == "equity"

    def test_from_dict_partial(self):
        h = LiveHints.from_dict({"asset_class": "crypto"})
        assert h.asset_class == "crypto"
        assert h.lookback_days == 252  # default


class TestPortfolioConfigWithLiveHints:
    def _make_pc(self, with_hints=True):
        strategies = [StrategyConfig(name="mom", side="long",
                                     entry_setup="close>open", exit_rule="close<open")]
        hints = LiveHints(asset_class="equity", schedule="equities_pre_open",
                          lookback_days=252) if with_hints else None
        return PortfolioConfig(name="test_portfolio", strategies=strategies,
                               live_hints=hints)

    def test_portfolio_with_hints_to_dict(self):
        pc = self._make_pc(with_hints=True)
        d = pc.to_dict()
        assert "live_hints" in d
        assert d["live_hints"]["asset_class"] == "equity"
        assert d["live_hints"]["schedule"] == "equities_pre_open"

    def test_portfolio_without_hints_to_dict(self):
        pc = self._make_pc(with_hints=False)
        d = pc.to_dict()
        # live_hints key should be absent or None
        assert d.get("live_hints") is None

    def test_portfolio_roundtrip_with_hints(self):
        pc = self._make_pc(with_hints=True)
        restored = PortfolioConfig.from_dict(pc.to_dict())
        assert restored.live_hints is not None
        assert restored.live_hints.asset_class == "equity"
        assert restored.live_hints.schedule == "equities_pre_open"
        assert restored.live_hints.lookback_days == 252

    def test_portfolio_roundtrip_without_hints(self):
        pc = self._make_pc(with_hints=False)
        restored = PortfolioConfig.from_dict(pc.to_dict())
        assert restored.live_hints is None

    def test_portfolio_from_dict_without_hints_key(self):
        """Legacy portfolios without live_hints key should deserialize safely."""
        d = {"name": "legacy", "strategies": []}
        pc = PortfolioConfig.from_dict(d)
        assert pc.live_hints is None

    def test_live_hints_not_persisted_across_strategies(self):
        """live_hints field is portfolio-level, not per-strategy."""
        pc = self._make_pc(with_hints=True)
        d = pc.to_dict()
        for s in d.get("strategies", []):
            assert "live_hints" not in s

    def test_hints_serialized_as_dict_not_nested_object(self):
        """to_dict should produce plain dicts, not LiveHints instances."""
        pc = self._make_pc(with_hints=True)
        d = pc.to_dict()
        assert isinstance(d["live_hints"], dict)
