"""Persistence store for imported trade lists."""
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import json
from .trade_import import ImportedTradeList
from .io_utils import atomic_write_json
from .portfolio_store import _default_data_dir


class ImportStore:
    """Stores and retrieves imported trade lists."""
    
    def __init__(self, storage_dir: Optional[Path] = None):
        if storage_dir is None:
            storage_dir = _default_data_dir() / "imports"
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, ImportedTradeList] = {}
    
    def _path_for(self, import_id: str) -> Path:
        return self.storage_dir / f"{import_id}.json"
    
    def save(self, imported: ImportedTradeList) -> str:
        """Save an imported trade list to disk."""
        data = asdict(imported)
        path = self._path_for(imported.id)
        atomic_write_json(path, data, indent=2)
        self._cache[imported.id] = imported
        return imported.id
    
    def load(self, import_id: str) -> Optional[ImportedTradeList]:
        """Load an imported trade list by ID."""
        if import_id in self._cache:
            return self._cache[import_id]
        
        path = self._path_for(import_id)
        if not path.exists():
            return None
        
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        
        imported = ImportedTradeList(**data)
        self._cache[import_id] = imported
        return imported
    
    def delete(self, import_id: str) -> bool:
        """Delete an imported trade list."""
        path = self._path_for(import_id)
        if path.exists():
            path.unlink()
        self._cache.pop(import_id, None)
        return True
    
    def list_all(self) -> List[Dict]:
        """List all imported trade lists (summary info only)."""
        imports = []
        for path in self.storage_dir.glob("import_*.json"):
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                imports.append({
                    "id": data["id"],
                    "name": data["name"],
                    "source_path": data["source_path"],
                    "format": data["format_detected"],
                    "trade_count": data["trade_count"],
                    "strategies": data["strategies"],
                    "date_range": data["date_range"],
                    "import_date": data["import_date"],
                    "total_pnl": data["metrics"].get("Total P&L", 0),
                })
            except (json.JSONDecodeError, KeyError):
                continue
        
        # Sort by import date (newest first)
        imports.sort(key=lambda x: x["import_date"], reverse=True)
        return imports


# Global singleton
_store: Optional[ImportStore] = None


def get_import_store() -> ImportStore:
    """Get the global import store instance."""
    global _store
    if _store is None:
        _store = ImportStore()
    return _store
