"""Domain models for PhotonTest GUI."""
from .models import RunSpec, RunRecord, RunStatus, ResultModel
from .annotations import Annotation, AnnotationType, ResearchSession, RunTag, TRADE_TAGS
from .settings import ALL_METRICS, format_metric_value, get_metric_color_hint
from .portfolio_config import PortfolioConfig, StrategyConfig, DEMO_PORTFOLIOS

__all__ = [
    # Models
    "RunSpec", "RunRecord", "RunStatus", "ResultModel",
    # Annotations
    "Annotation", "AnnotationType", "ResearchSession", "RunTag", "TRADE_TAGS",
    # Settings
    "ALL_METRICS", "format_metric_value", "get_metric_color_hint",
    # Portfolio
    "PortfolioConfig", "StrategyConfig", "DEMO_PORTFOLIOS",
]
