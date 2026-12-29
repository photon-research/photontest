"""Portfolio configuration storage service."""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import json
import logging
import os
from ..domain.portfolio_config import PortfolioConfig, get_all_builtin_portfolios, is_builtin_portfolio
from .io_utils import atomic_write_json

logger = logging.getLogger(__name__)

LEGACY_DATA_DIR = Path.home() / ".photontest_gui"


def _default_data_dir() -> Path:
    """Resolve the process environment when a store is constructed."""
    return Path(
        os.environ.get(
            "PHOTONTEST_GUI_DATA_DIR",
            Path.home() / ".local" / "share" / "photontest_gui",
        )
    )


def _file_name(name: str) -> str:
    """The file of the portfolio ``name``, always in the store's own folder."""
    if not name or name == ".." or "/" in name or "\\" in name:
        raise ValueError(f"A portfolio name has no / or \\ and is not empty, got {name!r}")
    return f"{name}.json"


class PortfolioStore:
    """Manages portfolio configuration persistence."""
    
    def __init__(self, data_dir: Optional[Path] = None):
        use_legacy = data_dir is None
        if data_dir is None:
            data_dir = _default_data_dir()
        self.data_dir = Path(data_dir)
        self.portfolios_dir = self.data_dir / "portfolios"
        self.portfolios_dir.mkdir(parents=True, exist_ok=True)
        # Backward-compat: also read legacy portfolios, if present.
        self._read_dirs: list[Path] = [self.portfolios_dir]
        legacy_dir = LEGACY_DATA_DIR / "portfolios"
        if use_legacy and legacy_dir != self.portfolios_dir and legacy_dir.exists():
            self._read_dirs.append(legacy_dir)
        self._cache: dict[str, PortfolioConfig] = {}

    def _iter_portfolio_files(self) -> list[Path]:
        """List all portfolio json files across read dirs (dedup by resolved path)."""
        seen: set[Path] = set()
        out: list[Path] = []
        for d in self._read_dirs:
            for f in d.glob("*.json"):
                try:
                    rp = f.resolve()
                except Exception:
                    rp = f
                if rp in seen:
                    continue
                seen.add(rp)
                out.append(f)
        return out
    
    def list_portfolios(self, include_demos: bool = True) -> list[PortfolioConfig]:
        """List all available portfolios."""
        portfolios = []
        # Add built-in portfolios first (demos + strategy library)
        if include_demos:
            portfolios.extend(get_all_builtin_portfolios().values())
        existing_names = {p.name for p in portfolios}
        # Load saved portfolios
        for f in self._iter_portfolio_files():
            try:
                config = self.load(f.stem)
                if config and config.name not in existing_names:
                    portfolios.append(config)
                    existing_names.add(config.name)
            except Exception as e:
                logger.warning(f"Failed to load portfolio {f}: {e}")
        return sorted(portfolios, key=lambda p: p.name)
    
    def get(self, name: str) -> Optional[PortfolioConfig]:
        """Get portfolio by name (built-in or saved)."""
        builtins = get_all_builtin_portfolios()
        if name in builtins:
            return builtins[name]
        return self.load(name)
    
    def load(self, name: str) -> Optional[PortfolioConfig]:
        """Load a saved portfolio config."""
        if name in self._cache:
            return self._cache[name]
        candidates = [d / _file_name(name) for d in self._read_dirs]
        for path in candidates:
            if not path.exists():
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    config = PortfolioConfig.from_dict(json.load(f))
                self._cache[name] = config
                return config
            except Exception as e:
                logger.warning(f"Failed to parse portfolio config {path}: {e}")
                return None
        return None
    
    def save(self, config: PortfolioConfig) -> Path:
        """Save a portfolio config."""
        if is_builtin_portfolio(config.name):
            raise ValueError(f"Portfolio name '{config.name}' is reserved (built-in)")
        path = self.portfolios_dir / _file_name(config.name)
        atomic_write_json(path, config.to_dict(), indent=2)
        self._cache[config.name] = config
        return path
    
    def delete(self, name: str) -> bool:
        """Delete a saved portfolio config."""
        path = self.portfolios_dir / _file_name(name)
        if path.exists():
            path.unlink()
            self._cache.pop(name, None)
            return True
        if is_builtin_portfolio(name):
            return False  # Built-in portfolios aren't stored on disk
        return False
    
    def delete_all(self) -> int:
        """Delete all saved portfolios on disk. Returns count deleted."""
        deleted = 0
        for f in self._iter_portfolio_files():
            name = f.stem
            try:
                f.unlink()
            except Exception:
                continue
            self._cache.pop(name, None)
            deleted += 1
        return deleted
    
    def count_user_portfolios(self) -> int:
        """Count saved portfolios on disk (built-in demos excluded)."""
        return len(self._iter_portfolio_files())
    
    def duplicate(self, name: str, new_name: str) -> Optional[PortfolioConfig]:
        """Duplicate a portfolio with a new name."""
        original = self.get(name)
        if not original:
            return None
        new_config = PortfolioConfig.from_dict(original.to_dict())
        new_config.name = new_name
        # Ensure duplicate gets fresh timestamps on save.
        new_config.created_at = None
        new_config.updated_at = None
        self.save(new_config)
        return new_config

# Global singleton
_store: Optional[PortfolioStore] = None

def get_portfolio_store() -> PortfolioStore:
    global _store
    if _store is None:
        _store = PortfolioStore()
    return _store
