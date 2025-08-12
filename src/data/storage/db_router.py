# src/data/storage/db_router.py
from __future__ import annotations

from pathlib import Path
from typing import Dict
from .database import TradingDatabase

_ALIAS = {
    "1m": "1m", "1min": "1m", "m1": "1m",
    "2m": "2m",
    "5m": "5m", "5min": "5m", "m5": "5m",
    "15m": "15m", "15min": "15m", "m15": "15m",
    "30m": "30m",
    "60m": "1h", "1h": "1h", "hour": "1h", "hourly": "1h",
    "4h": "4h",
    "1d": "1d", "day": "1d", "daily": "1d",
    "1wk": "1wk", "1w": "1wk", "weekly": "1wk",
    "1mo": "1mo", "1mth": "1mo", "monthly": "1mo",
}

def canonical_tf(tf: str) -> str:
    return _ALIAS.get((tf or "").lower(), (tf or "").lower())

class DatabaseRouter:
    """
    Returns a cached TradingDatabase for each timeframe at:
      <db_root>/trading_data_<timeframe>.db
    """
    def __init__(self, db_root: str = "data/db"):
        self.db_root = Path(db_root)
        self.db_root.mkdir(parents=True, exist_ok=True)
        self._pool: Dict[str, TradingDatabase] = {}

    def path_for(self, timeframe: str) -> Path:
        tf = canonical_tf(timeframe)
        return self.db_root / f"trading_data_{tf}.db"

    def get(self, timeframe: str) -> TradingDatabase:
        tf = canonical_tf(timeframe)
        if tf not in self._pool:
            self._pool[tf] = TradingDatabase(str(self.path_for(tf)))
        return self._pool[tf]

    def close_all(self):
        for db in self._pool.values():
            try:
                db.close()
            except Exception:
                pass
        self._pool.clear()
