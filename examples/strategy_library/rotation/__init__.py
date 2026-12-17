"""Rotation strategies."""

from .risk_on_risk_off import PORTFOLIO_CONFIG as RiskOnRiskOffMomentumSwitch
from .sector_momentum import PORTFOLIO_CONFIG as SectorRotationMomentum
from .sector_rotation_with_defensive_fallback import PORTFOLIO_CONFIG as SectorRotationWithDefensiveFallback

__all__ = [
	"RiskOnRiskOffMomentumSwitch",
	"SectorRotationMomentum",
	"SectorRotationWithDefensiveFallback",
]








