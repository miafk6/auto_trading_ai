#!/usr/bin/env python3
"""
Feature preparation script (robust, DB-locked OHLCV)

Key guarantees
--------------
1) Prices come from DB only.
2) After all merges/feature/label steps, we RE-IMPOSE DB OHLCV by timestamp.
3) We drop any duplicate/colliding price columns (Open/High/... variants, *_x, *_y).
3) We drop any duplicate/colliding price columns (Open/High/... variants, *_x, *_y).
4) Timestamps normalized to tz-naive ISO ('YYYY-MM-DD HH:MM:SS').
5) Robust alignment for intraday (exact; tries small offsets if needed).

Supports:
- Single DB: --db-path ... [--timeframes 1d 1h ...]
- Multi DB scan: --db-root data/db --db-glob trading_data_*.db
  Writes to <out-root>/<timeframe>/ to avoid mixing TFs.
"""

import sys
import re
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import traceback

# --- import paths ---
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.features.preprocessor import DataPreprocessor
from src.features.feature_engineer import AdvancedFeatureEngineer
from src.features.label_creator import LabelCreator
from src.features.feature_selector import FeatureSelector
from src.ml.data_splitter import TimeSeriesDataSplitter
from src.data.storage.database import TradingDatabase
from src.data.processors.technical_indicators import TechnicalIndicators
from src.data.processors.candlestick_patterns import CandlestickPatterns


# ------------------------- Logging -------------------------

def setup_logging():
    Path("logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler("logs/feature_preparation.log", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ------------------------- Helpers -------------------------

def to_iso_ts(series: pd.Series) -> pd.Series:
    """Normalize datetimes to tz-naive ISO strings ['YYYY-MM-DD HH:MM:SS']."""
    s = pd.to_datetime(series, errors="coerce")
    try:
        s = s.dt.tz_localize(None)
    except Exception:
        pass
    out = s.dt.strftime("%Y-%m-%d %H:%M:%S")
    return out.fillna("")


def _tf_kind(tf: str) -> str:
    s = (tf or "").lower()
    if s.endswith("m") or s.endswith("h"):
        return "intraday"
    if s in {"1d", "d", "daily", "day"}:
        return "daily"
    if s in {"1wk", "1w", "weekly", "week"}:
        return "weekly"
    if s in {"1mo", "1mth", "monthly", "month"}:
        return "monthly"
    return "daily"


def _week_end_key(series_like) -> pd.Series:
    dt = pd.to_datetime(series_like, errors="coerce")
    per = dt.dt.to_period("W-FRI")
    return per.dt.end_time.dt.date.astype("string")


def _month_end_key(series_like) -> pd.Series:
    dt = pd.to_datetime(series_like, errors="coerce")
    per = dt.dt.to_period("M")
    return per.dt.end_time.dt.date.astype("string")


def _safe_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            s = out[c]
            if isinstance(s, pd.DataFrame):
                s = s.bfill(axis=1).iloc[:, 0]
            out[c] = pd.to_numeric(s, errors="coerce")
    return out


def get_tickers_to_process(db: TradingDatabase, args_tickers: List[str] | None,
                           timeframe: str | None = None) -> List[str]:
    log = logging.getLogger(__name__)
    if args_tickers:
        log.info(f"Using tickers from CLI: {args_tickers}")
        return args_tickers
    try:
        tf = timeframe or "1d"
        available = db.get_available_tickers(tf)
        if available:
            log.info(f"Using ALL available DB tickers ({len(available)}) for timeframe '{tf}'")
            return available
    except Exception as e:
        log.warning(f"Could not read available tickers: {e}")
    default = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "GOOGL", "JPM", "V", "JNJ"]
    log.info(f"Using defaults: {default}")
    return default


# -------- Timeframe parsing for multi-DB mode --------

_ALIAS = {
    "1d": "1d", "daily": "1d", "day": "1d",
    "1wk": "1wk", "1w": "1wk", "weekly": "1wk", "week": "1wk",
    "1h": "1h", "hour": "1h", "hourly": "1h",
    "4h": "4h",
    "15m": "15m", "15min": "15m", "m15": "15m",
    "5m": "5m", "5min": "5m", "m5": "5m",
    "1m": "1m", "1min": "1m", "m1": "1m",
    "1mo": "1mo", "1mth": "1mo", "monthly": "1mo", "month": "1mo",
}

_TF_PATTERNS = [
    r"(?<!\d)(1d|daily|day)(?![a-z0-9])",
    r"(?<!\d)(1wk|1w|weekly|week)(?![a-z0-9])",
    r"(?<!\d)(4h)(?![a-z0-9])",
    r"(?<!\d)(1h|hourly|hour)(?![a-z0-9])",
    r"(?<!\d)(15m|15min|m15)(?![a-z0-9])",
    r"(?<!\d)(5m|5min|m5)(?![a-z0-9])",
    r"(?<!\d)(1m|1min|m1)(?![a-z0-9])",
    r"(?<!\d)(1mo|1mth|monthly|month)(?![a-z0-9])",
]

def infer_timeframe_from_name(name: str) -> Optional[str]:
    s = name.lower()
    for pat in _TF_PATTERNS:
        m = re.search(pat, s)
        if m:
            raw = m.group(1)
            return _ALIAS.get(raw, raw)
    return None


# ------------------------- Pipeline -------------------------

class FeaturePreparationPipeline:
    """Feature pipeline with DB price re-impose step and robust TF alignment."""

    def __init__(self, db_path: str, out_dir: str):
        self.db_path = Path(db_path)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.db: TradingDatabase | None = None
        self.preprocessor = DataPreprocessor()
        self.engineer = AdvancedFeatureEngineer()
        self.labeler = LabelCreator()
        self.selector = FeatureSelector()
        self.splitter = TimeSeriesDataSplitter()

        self.stats: Dict[str, Any] = {
            "total_tickers": 0,
            "successful_tickers": 0,
            "failed_tickers": 0,
            "total_features_saved": 0,
            "processing_errors": [],
            "ticker_results": {}
        }

        self.log = logging.getLogger(__name__)

    # ---------- DB ----------

    def initialize_database(self) -> bool:
        if not self.db_path.exists():
            self.log.error(f"DB not found: {self.db_path}")
            return False
        try:
            self.db = TradingDatabase(str(self.db_path))
            summary = self.db.get_data_summary()
            self.log.info(f"DB connected. Summary: {summary}")
            return True
        except Exception as e:
            self.log.error(f"DB init failed: {e}")
            return False

    # ---------- Normalizers ----------

    def _normalize_price_df(self, df: pd.DataFrame, ticker: str, tf: str) -> pd.DataFrame:
        """Return: ['ticker','timeframe','timestamp','open','high','low','close','volume']"""
        cols = ["ticker", "timeframe", "timestamp", "open", "high", "low", "close", "volume"]
        if df is None or df.empty:
            return pd.DataFrame(columns=cols)

        out = df.copy()
        if "Date" not in out.columns:
            if out.index.name in ("Date", "date", "timestamp", "Timestamp"):
                out = out.reset_index().rename(columns={out.index.name: "Date"})
            elif len(out.index) and not isinstance(out.index, pd.RangeIndex):
                out = out.reset_index().rename(columns={"index": "Date"})

        needed = ["Date", "Open", "High", "Low", "Close"]
        miss = [c for c in needed if c not in out.columns]
        if miss:
            self.log.error(f"{ticker} {tf}: missing price cols {miss}")
            return pd.DataFrame(columns=cols)

        out = out.rename(columns={
            "Date": "timestamp",
            "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
        })

        out["timestamp"] = to_iso_ts(out["timestamp"])
        out = out[out["timestamp"] != ""].copy()
        out = _safe_numeric(out, ["open", "high", "low", "close", "volume"])

        out["ticker"] = ticker
        out["timeframe"] = tf
        out = out.dropna(subset=["open", "high", "low", "close"])
        out = out.drop_duplicates(subset=["ticker", "timeframe", "timestamp"], keep="last")
        out = out.sort_values("timestamp").reset_index(drop=True)
        return out[cols]

    def _normalize_indicators(self, df: pd.DataFrame, ticker: str, tf: str) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["ticker", "timeframe", "timestamp"])
        out = df.copy()
        date_col = next((c for c in ["Date", "date", "timestamp", "Timestamp"] if c in out.columns), None)
        if not date_col:
            return pd.DataFrame(columns=["ticker", "timeframe", "timestamp"])
        if date_col != "timestamp":
            out = out.rename(columns={date_col: "timestamp"})
        out["timestamp"] = to_iso_ts(out["timestamp"])
        out = out[out["timestamp"] != ""].copy()
        out["ticker"] = ticker
        out["timeframe"] = tf

        for c in list(out.columns):
            if c not in {"ticker", "timeframe", "timestamp"}:
                out[c] = pd.to_numeric(out[c], errors="coerce")

        reserved = {
            "ticker", "timeframe", "timestamp",
            "open", "high", "low", "close", "volume",
            "Open", "High", "Low", "Close", "Volume", "Date", "date", "Adj Close", "adj_close", "adjclose"
        }
        rename = {c: f"ind_{c}" for c in out.columns if c not in {"ticker", "timeframe", "timestamp"} and c in reserved}
        if rename:
            out = out.rename(columns=rename)

        front = ["ticker", "timeframe", "timestamp"]
        rest = [c for c in out.columns if c not in front]
        out = out[front + rest].drop_duplicates(subset=front, keep="last").sort_values("timestamp").reset_index(drop=True)
        return out

    def _normalize_patterns(self, df: pd.DataFrame, ticker: str, tf: str) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["ticker", "timeframe", "timestamp"])
        out = df.copy()
        date_col = next((c for c in ["Date", "date", "timestamp", "Timestamp"] if c in out.columns), None)
        if not date_col:
            return pd.DataFrame(columns=["ticker", "timeframe", "timestamp"])
        if date_col != "timestamp":
            out = out.rename(columns={date_col: "timestamp"})
        out["timestamp"] = to_iso_ts(out["timestamp"])
        out = out[out["timestamp"] != ""].copy()
        out["ticker"] = ticker
        out["timeframe"] = tf

        for c in list(out.columns):
            if c not in {"ticker", "timeframe", "timestamp"}:
                out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")

        reserved = {
            "ticker", "timeframe", "timestamp",
            "open", "high", "low", "close", "volume",
            "Open", "High", "Low", "Close", "Volume", "Date", "date", "Adj Close", "adj_close", "adjclose"
        }
        rename = {c: f"pat_{c}" for c in out.columns if c not in {"ticker", "timeframe", "timestamp"} and c in reserved}
        if rename:
            out = out.rename(columns=rename)

        front = ["ticker", "timeframe", "timestamp"]
        rest = [c for c in out.columns if c not in front]
        out = out[front + rest].drop_duplicates(subset=front, keep="last").sort_values("timestamp").reset_index(drop=True)
        return out

    # ---------- DB re-impose (robust) ----------

    @staticmethod
    def _normalize_ts_inplace(df: pd.DataFrame, col: str = "timestamp"):
        if col in df.columns:
            df[col] = to_iso_ts(df[col])

    @staticmethod
    def _try_intraday_merge(feat_df: pd.DataFrame, db_df: pd.DataFrame, offsets: List[pd.Timedelta]) -> Tuple[pd.DataFrame, float, pd.Timedelta]:
        """
        Try multiple time offsets to maximize DB coverage for intraday timestamps.
        Returns best (merged_df, coverage, offset).
        """
        best = (feat_df.copy(), 0.0, pd.Timedelta(0))
        if feat_df.empty or db_df.empty:
            return best

        # Prepare DB lock once
        lock_base = db_df.rename(columns={
            "Open": "open_db", "High": "high_db", "Low": "low_db", "Close": "close_db", "Volume": "volume_db", "Date": "Date"
        }).copy()
        lock_base["timestamp"] = to_iso_ts(lock_base["Date"])
        lock_base = lock_base[["timestamp", "open_db", "high_db", "low_db", "close_db", "volume_db"]]

        # Feat df in datetime for shifting
        f = feat_df.copy()
        f["ts_dt"] = pd.to_datetime(f["timestamp"], errors="coerce")

        for off in offsets:
            f_off = f.copy()
            f_off["timestamp"] = to_iso_ts(f_off["ts_dt"] + off)
            cand = f_off.merge(lock_base, on="timestamp", how="left")
            cov = float(cand["close_db"].notna().mean()) if "close_db" in cand.columns else 0.0
            if cov > best[1]:
                best = (cand.drop(columns=["ts_dt"]), cov, off)
                if cov >= 0.999:  # essentially perfect
                    break

        return best

    def _merge_db_prices(self, tf: str, feat_df: pd.DataFrame, db_price_df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
        """
        Merge DB prices into feature frame according to TF rules.
        Returns (merged_df, coverage_ratio).
        """
        out = feat_df.copy()
        db = db_price_df.copy()

        # Normalize timestamps on both sides
        self._normalize_ts_inplace(out, "timestamp")
        db["timestamp"] = to_iso_ts(db["Date"])
        db = db.rename(columns={
            "Open": "open_db", "High": "high_db", "Low": "low_db", "Close": "close_db", "Volume": "volume_db"
        })

        kind = _tf_kind(tf)

        if kind == "intraday":
            # Try a set of offsets to handle UTC/local shifts from upstream transforms
            offsets = [pd.Timedelta(0), pd.Timedelta(minutes=30), pd.Timedelta(hours=1),
                       pd.Timedelta(hours=-1), pd.Timedelta(hours=2), pd.Timedelta(hours=-2)]
            merged, coverage, used_off = self._try_intraday_merge(out, db_price_df, offsets)
            if used_off != pd.Timedelta(0):
                self.log.warning(f"[align] Intraday offset used for coverage: {used_off} on TF={tf}")
            out = merged
        elif kind == "weekly":
            out["week_key"] = _week_end_key(out["timestamp"])
            db["week_key"] = _week_end_key(db["timestamp"])
            lock = db[["week_key", "open_db", "high_db", "low_db", "close_db", "volume_db"]]
            out = out.merge(lock, on="week_key", how="left")
            out = out.drop(columns=["week_key"], errors="ignore")
            coverage = float(out["close_db"].notna().mean()) if "close_db" in out.columns else 0.0
        elif kind == "monthly":
            out["month_key"] = _month_end_key(out["timestamp"])
            db["month_key"] = _month_end_key(db["timestamp"])
            lock = db[["month_key", "open_db", "high_db", "low_db", "close_db", "volume_db"]]
            out = out.merge(lock, on="month_key", how="left")
            out = out.drop(columns=["month_key"], errors="ignore")
            coverage = float(out["close_db"].notna().mean()) if "close_db" in out.columns else 0.0
        else:
            out["trade_date"] = pd.to_datetime(out["timestamp"], errors="coerce").dt.date.astype("string")
            db["trade_date"] = pd.to_datetime(db["timestamp"], errors="coerce").dt.date.astype("string")
            lock = db[["trade_date", "open_db", "high_db", "low_db", "close_db", "volume_db"]]
            out = out.merge(lock, on="trade_date", how="left")
            out = out.drop(columns=["trade_date"], errors="ignore")
            coverage = float(out["close_db"].notna().mean()) if "close_db" in out.columns else 0.0

        # Overwrite canonical OHLCV with DB where available
        for src, key in [("open", "open_db"), ("high", "high_db"), ("low", "low_db"),
                         ("close", "close_db"), ("volume", "volume_db")]:
            if src in out.columns and key in out.columns:
                m = out[key].notna()
                if m.any():
                    out.loc[m, src] = pd.to_numeric(out.loc[m, key], errors="coerce")

        # Drop helper/dup columns
        drop_cols = ["open_db", "high_db", "low_db", "close_db", "volume_db",
                     "Open", "High", "Low", "Close", "Volume",
                     "open_x", "high_x", "low_x", "close_x", "volume_x",
                     "open_y", "high_y", "low_y", "close_y", "volume_y",
                     "Adj Close", "adj_close", "adjclose"]
        out = out.drop(columns=[c for c in drop_cols if c in out.columns], errors="ignore")

        # Compute coverage if not set (intraday branch returns merged directly)
        if kind == "intraday":
            coverage = float(out["close"].notna().mean())  # after overwrite; proxy (still fine)

        return out, coverage

    def _reimpose_db_prices(self, ticker: str, tf: str, df: pd.DataFrame) -> pd.DataFrame:
        """
        Force OHLCV to match DB, with robust alignment per TF.
        Logs coverage and mismatch stats for diagnostics.
        """
        if df is None or df.empty or self.db is None:
            return df

        out = df.copy()

        # Ensure timestamp column exists and normalized
        if "timestamp" not in out.columns and "Date" in out.columns:
            out["timestamp"] = to_iso_ts(out["Date"])
        if "timestamp" not in out.columns:
            self.log.warning(f"{ticker} {tf}: no 'timestamp' column; skipping reimpose.")
            return out
        self._normalize_ts_inplace(out, "timestamp")

        # Pull DB prices
        db_prices = self.db.get_price_data(ticker, tf)
        if db_prices is None or db_prices.empty:
            self.log.warning(f"{ticker} {tf}: DB returned no price rows; skipping reimpose.")
            return out

        merged, coverage = self._merge_db_prices(tf, out, db_prices)

        if coverage < 0.95:
            self.log.warning(f"[reimpose] {ticker} {tf}: low DB coverage={coverage:.3f}. "
                             f"Check timestamp alignment/preprocessing.")

        # Diagnostics: verify a sample of exact matches where possible
        try:
            probe = merged[["timestamp", "open", "high", "low", "close"]].copy()
            db_probe = db_prices[["Date", "Open", "High", "Low", "Close"]].rename(
                columns={"Date": "timestamp", "Open": "open_db", "High": "high_db",
                         "Low": "low_db", "Close": "close_db"}
            )
            db_probe["timestamp"] = to_iso_ts(db_probe["timestamp"])

            kind = _tf_kind(tf)
            if kind == "intraday":
                align_left = probe.merge(db_probe, on="timestamp", how="left")
            elif kind == "weekly":
                probe["week_key"] = _week_end_key(probe["timestamp"])
                db_probe["week_key"] = _week_end_key(db_probe["timestamp"])
                align_left = probe.merge(db_probe[["week_key", "open_db", "high_db", "low_db", "close_db"]],
                                         on="week_key", how="left")
            elif kind == "monthly":
                probe["month_key"] = _month_end_key(probe["timestamp"])
                db_probe["month_key"] = _month_end_key(db_probe["timestamp"])
                align_left = probe.merge(db_probe[["month_key", "open_db", "high_db", "low_db", "close_db"]],
                                         on="month_key", how="left")
            else:
                probe["trade_date"] = pd.to_datetime(probe["timestamp"], errors="coerce").dt.date.astype("string")
                db_probe["trade_date"] = pd.to_datetime(db_probe["timestamp"], errors="coerce").dt.date.astype("string")
                align_left = probe.merge(db_probe[["trade_date", "open_db", "high_db", "low_db", "close_db"]],
                                         on="trade_date", how="left")

            mask = align_left.get("close_db").notna() if "close_db" in align_left.columns else pd.Series(False)
            mismatches = 0.0
            if mask.any():
                m_close = (align_left.loc[mask, "close"].round(6) != align_left.loc[mask, "close_db"].round(6)).mean()
                m_open  = (align_left.loc[mask, "open"].round(6)  != align_left.loc[mask, "open_db"].round(6)).mean()
                mismatches = float(max(m_close, m_open))
            self.log.info(f"[reimpose] {ticker} {tf}: coverage={coverage:.3f} mismatch_rate~={mismatches:.3f}")
        except Exception as e:
            self.log.warning(f"[reimpose] diagnostics failed for {ticker} {tf}: {e}")

        return merged

    # ---------- Load & Merge ----------

    def load_ticker_data(self, ticker: str, tfs: List[str]) -> Dict[str, pd.DataFrame]:
        data: Dict[str, pd.DataFrame] = {}

        for tf in tfs:
            self.log.info(f"Loading {ticker} {tf}")

            # Prices (from DB)
            prices = self.db.get_price_data(ticker, tf)
            price_df = self._normalize_price_df(prices, ticker, tf)
            if price_df.empty:
                self.log.warning(f"No price rows for {ticker} {tf}")
                continue

            merged = price_df

            # Indicators
            try:
                ind = self.db.get_technical_indicators(ticker, tf)
                ind_df = self._normalize_indicators(ind, ticker, tf)
                if not ind_df.empty:
                    merged = merged.merge(ind_df, on=["ticker", "timeframe", "timestamp"], how="left")
            except Exception as e:
                self.log.warning(f"Indicator merge failed for {ticker} {tf}: {e}")

            # Patterns
            try:
                pat = self.db.get_candlestick_patterns(ticker, tf)
                pat_df = self._normalize_patterns(pat, ticker, tf)
                if not pat_df.empty:
                    merged = merged.merge(pat_df, on=["ticker", "timeframe", "timestamp"], how="left")
            except Exception as e:
                self.log.warning(f"Pattern merge failed for {ticker} {tf}: {e}")

            data[tf] = merged.sort_values("timestamp").reset_index(drop=True)
            self.log.info(f"Loaded {len(merged)} rows, {len(merged.columns)} cols for {ticker} {tf}")

        return data

    # ---------- Features ----------

    def process_ticker(self, ticker: str, data_by_tf: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        self.log.info(f"Processing features for {ticker}")

        try:
            # Preprocess
            try:
                pre = self.preprocessor.preprocess_pipeline(data_by_tf)
                if not pre:
                    self.log.warning("Preprocess returned empty; using raw")
                    pre = data_by_tf
            except Exception as e:
                self.log.error(f"Preprocess error: {e}")
                pre = data_by_tf

            # Engineer
            try:
                eng = self.engineer.create_advanced_features(pre)
                if not eng:
                    self.log.warning("Feature engineering empty; using preprocessed")
                    eng = pre
            except Exception as e:
                self.log.error(f"Feature engineering error: {e}")
                eng = pre

            # Label
            try:
                lab = self.labeler.create_labels(eng)
                if not lab:
                    self.log.warning("Labeling empty; using engineered")
                    lab = eng
            except Exception as e:
                self.log.error(f"Labeling error: {e}")
                lab = eng

            # Final: RE-IMPOSE DB prices per timeframe (protects canonical OHLCV)
            fixed: Dict[str, pd.DataFrame] = {}
            for tf, df in lab.items():
                fixed_df = self._reimpose_db_prices(ticker, tf, df)
                fixed_df = self._final_sanitize_columns(fixed_df)
                self._log_scale_anomaly(fixed_df, ticker, tf)  # warn if looks scaled
                fixed[tf] = fixed_df

            return fixed

        except Exception as e:
            self.log.error(f"Critical processing error for {ticker}: {e}")
            self.log.error(traceback.format_exc())
            return data_by_tf

    # ---------- Save ----------

    def _final_sanitize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop any stray price duplicates and keep canonical price columns only.
        """
        df = df.copy()

        # canonical names to keep if present
        keep_core = ["ticker", "timeframe", "timestamp", "open", "high", "low", "close", "volume"]

        # remove *_x/*_y or capitalized OHLCV leftovers and adjusted variants
        drop_dups = [
            "Open", "High", "Low", "Close", "Volume",
            "open_x", "high_x", "low_x", "close_x", "volume_x",
            "open_y", "high_y", "low_y", "close_y", "volume_y",
            "Adj Close", "adj_close", "adjclose"
        ]
        df = df.drop(columns=[c for c in drop_dups if c in df.columns], errors="ignore")

        # put core columns in front
        front = [c for c in keep_core if c in df.columns]
        rest = [c for c in df.columns if c not in front]
        return df[front + rest]

    def _log_scale_anomaly(self, df: pd.DataFrame, ticker: str, tf: str):
        try:
            if {"close", "volume"}.issubset(df.columns) and len(df) >= 50:
                p99c = pd.to_numeric(df["close"], errors="coerce").quantile(0.99)
                p99v = pd.to_numeric(df["volume"], errors="coerce").quantile(0.99)
                if p99c < 5 and p99v < 50_000:
                    self.log.warning(f"[scale] {ticker} {tf}: prices/volumes look down-scaled "
                                     f"(Close p99={p99c:.4f}, Vol p99={int(p99v)})")
        except Exception:
            pass

    def save_ticker(self, ticker: str, data_by_tf: Dict[str, pd.DataFrame]) -> bool:
        ok_any = False
        for tf, df in data_by_tf.items():
            try:
                df = self._final_sanitize_columns(df)

                # Ensure meta columns
                if "ticker" not in df.columns:
                    df["ticker"] = ticker
                if "timeframe" not in df.columns:
                    df["timeframe"] = tf
                if "timestamp" not in df.columns and "Date" in df.columns:
                    df["timestamp"] = to_iso_ts(df["Date"])

                out_parq = self.out_dir / f"{ticker}_{tf}_features.parquet"
                #out_csv  = self.out_dir / f"{ticker}_{tf}_features.csv"
                df.to_parquet(out_parq, index=False)
               #df.to_csv(out_csv, index=False)

                feat_count = len([c for c in df.columns if c not in {"ticker", "timeframe", "timestamp", "Date", "date"}])
                self.stats["total_features_saved"] += feat_count
                self.log.info(f"Saved {ticker} {tf}: {len(df)} rows, {feat_count} features -> {out_parq.name}")
                ok_any = True
            except Exception as e:
                self.log.error(f"Save failed for {ticker} {tf}: {e}")
                self.stats["processing_errors"].append(f"{ticker} {tf} save: {e}")
        return ok_any

    # ---------- Orchestration ----------

    def run(self, tickers: List[str], tfs: List[str], target_horizon: int,
            do_select: bool, do_splits: bool) -> Dict[str, Any]:

        self.log.info("=== Feature preparation start ===")
        self.log.info(f"Tickers={len(tickers)}  TFs={tfs}  Out={self.out_dir}")

        self.stats["total_tickers"] = len(tickers)
        all_data: Dict[str, Dict[str, pd.DataFrame]] = {}

        for i, tic in enumerate(tickers, 1):
            self.log.info("\n" + "=" * 60)
            self.log.info(f"[{i}/{len(tickers)}] {tic}")
            self.log.info("=" * 60)

            try:
                loaded = self.load_ticker_data(tic, tfs)
                if not loaded:
                    self.stats["failed_tickers"] += 1
                    self.stats["ticker_results"][tic] = {"status": "failed", "reason": "no data"}
                    continue

                processed = self.process_ticker(tic, loaded)
                if not processed:
                    self.stats["failed_tickers"] += 1
                    self.stats["ticker_results"][tic] = {"status": "failed", "reason": "processing"}
                    continue

                if self.save_ticker(tic, processed):
                    all_data[tic] = processed
                    self.stats["successful_tickers"] += 1
                    self.stats["ticker_results"][tic] = {
                        "status": "success",
                        "timeframes": list(processed.keys()),
                        "total_records": sum(len(df) for df in processed.values())
                    }
                else:
                    self.stats["failed_tickers"] += 1
                    self.stats["ticker_results"][tic] = {"status": "failed", "reason": "save"}

            except Exception as e:
                self.log.error(f"Critical error {tic}: {e}")
                self.log.error(traceback.format_exc())
                self.stats["failed_tickers"] += 1
                self.stats["processing_errors"].append(f"{tic}: {e}")
                self.stats["ticker_results"][tic] = {"status": "failed", "reason": f"critical: {e}"}

        # Summary JSON
        self._save_summary(all_data)

        if do_select and all_data:
            self._run_feature_selection(all_data, target_horizon)

        if do_splits and all_data:
            self._run_splits(all_data, target_horizon)

        self.log.info("\n" + "=" * 60)
        self.log.info("=== Feature preparation done ===")
        self.log.info(f"Success: {self.stats['successful_tickers']}/{self.stats['total_tickers']}")
        self.log.info(f"Failed : {self.stats['failed_tickers']}/{self.stats['total_tickers']}")
        self.log.info(f"Features saved: {self.stats['total_features_saved']}")
        if self.stats["processing_errors"]:
            self.log.warning("Errors:")
            for e in self.stats["processing_errors"]:
                self.log.warning(f"  - {e}")

        return {
            "status": "completed",
            "statistics": self.stats,
            "processed_tickers": list(all_data.keys()),
            "output_directory": str(self.out_dir)
        }

    # ---------- Summary / FS / Splits ----------

    def _save_summary(self, all_processed: Dict[str, Dict[str, pd.DataFrame]]):
        try:
            summary = {
                "processing_timestamp": datetime.now().isoformat(),
                "total_tickers": len(all_processed),
                "ticker_summary": {},
                "global_statistics": self.stats
            }
            for t, tf_map in all_processed.items():
                t_sum = {
                    "timeframes": list(tf_map.keys()),
                    "total_records": sum(len(df) for df in tf_map.values()),
                    "feature_counts": {}
                }
                for tf, df in tf_map.items():
                    feats = [c for c in df.columns if c not in {"ticker", "timeframe", "timestamp", "Date", "date"}]
                    t_sum["feature_counts"][tf] = len(feats)
                summary["ticker_summary"][t] = t_sum

            out = self.out_dir / "feature_preparation_summary.json"
            with open(out, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, default=str)
            self.log.info(f"Summary saved: {out}")
        except Exception as e:
            self.log.error(f"Summary save failed: {e}")

    def _run_feature_selection(self, all_processed: Dict[str, Dict[str, pd.DataFrame]], horizon: int):
        try:
            for t, tf_map in all_processed.items():
                for tf, df in tf_map.items():
                    target = f"label_{horizon}d"
                    if target not in df.columns:
                        self.log.warning(f"{t} {tf}: no {target}")
                        continue
                    exclude = {"timestamp", "ticker", "timeframe", "Date", "date"}
                    exclude.update([c for c in df.columns if c.startswith("future_") or c.startswith("label_")])
                    feats = [c for c in df.columns if c not in exclude]
                    X = df[feats].dropna()
                    if X.empty:
                        self.log.warning(f"{t} {tf}: no rows after dropna for FS")
                        continue
                    y = df.loc[X.index, target]
                    X_sel = self.selector.select_features(X, y, method="comprehensive")
                    keep = ["timestamp", "ticker", "timeframe"] + list(X_sel.columns) + [target]
                    out = df.loc[X.index, keep]
                    out_path = self.out_dir / f"{t}_{tf}_selected_features.parquet"
                    out.to_parquet(out_path, index=False)
                    self.selector.get_feature_report().to_csv(self.out_dir / f"{t}_{tf}_feature_report.csv", index=False)
                    self.log.info(f"Feature selection kept {len(X_sel.columns)} for {t} {tf}")
        except Exception as e:
            self.log.error(f"Feature selection failed: {e}")

    def _run_splits(self, all_processed: Dict[str, Dict[str, pd.DataFrame]], horizon: int):
        try:
            combined = []
            for t, tf_map in all_processed.items():
                for tf, df in tf_map.items():
                    d = df.copy()
                    if "ticker" not in d.columns:
                        d["ticker"] = t
                    if "timeframe" not in d.columns:
                        d["timeframe"] = tf
                    if "timestamp" not in d.columns and "Date" in d.columns:
                        d["timestamp"] = to_iso_ts(d["Date"])
                    combined.append(d)
            if not combined:
                self.log.warning("No data to split")
                return
            data = pd.concat(combined, ignore_index=True)
            target = f"label_{horizon}d"
            if target in data.columns and not data.empty:
                splits = self.splitter.split_data(data, target)
                for name, (X, y) in splits.items():
                    s = X.copy()
                    s[target] = y
                    s.to_parquet(self.out_dir / f"{name}_split.parquet", index=False)
                    self.log.info(f"Saved {name} split: {len(s)}")
            else:
                self.log.warning(f"No target column {target} for splits")
        except Exception as e:
            self.log.error(f"Splitting failed: {e}")

    def cleanup(self):
        try:
            if self.db:
                self.db.close()
        except Exception:
            pass


# ------------------------- CLI -------------------------

def run_single_db(db_path: Path, out_root: Path, timeframes: Optional[List[str]],
                  tickers: Optional[List[str]], target_horizon: int,
                  do_select: bool, do_splits: bool) -> int:
    log = logging.getLogger(__name__)
    tf_list: List[str] = timeframes or []
    inferred_tf: Optional[str] = None

    if not tf_list:
        inferred_tf = infer_timeframe_from_name(db_path.name)
        if not inferred_tf:
            log.error(f"Could not infer timeframe from DB name: {db_path.name}. Provide --timeframes.")
            return 1
        tf_list = [inferred_tf]

    # If exactly one TF, write to per-TF subfolder
    out_dir = out_root / tf_list[0] if len(tf_list) == 1 else out_root

    pipe = FeaturePreparationPipeline(str(db_path), str(out_dir))
    if not pipe.initialize_database():
        return 1

    try:
        # Prefer tickers visible in this DB for THIS TF
        tix = get_tickers_to_process(pipe.db, tickers, timeframe=tf_list[0] if len(tf_list) == 1 else None)
        if not tix:
            log.error("No tickers to process")
            return 1

        log.info(f"=== DB: {db_path} | OUT: {out_dir} | TFs: {tf_list} ===")
        res = pipe.run(
            tickers=tix,
            tfs=tf_list,
            target_horizon=target_horizon,
            do_select=do_select,
            do_splits=do_splits
        )
        return 0 if res["statistics"]["successful_tickers"] > 0 else 1
    finally:
        pipe.cleanup()


def main():
    p = argparse.ArgumentParser(description="Prepare features with DB-locked prices")

    # Single-DB (original)
    p.add_argument("--db-path", help="Path to a single SQLite DB (original mode)")
    p.add_argument("--timeframes", nargs="+", help="Timeframes (e.g., 1d, 1h, 4h, 15m, 1wk, 1mo)")
    p.add_argument("--output-dir", default="data/processed_features",
                   help="Output directory (used directly in single-DB + multi-TF; in multi-DB, becomes root)")

    # Multi-DB scanning
    p.add_argument("--db-root", help="Folder containing multiple SQLite DB files (e.g., data/db)")
    p.add_argument(
        "--db-glob", nargs="+", default=["trading_data_*.db"],
        help="One or more glob patterns (space-separated), e.g. trading_data_1h.db trading_data_1wk.db"
    )
    p.add_argument("--out-root", help="Root where per-TF folders will be created; defaults to --output-dir")

    # Common args
    p.add_argument("--tickers", nargs="+", help="Tickers to process (default: all in DB)")
    p.add_argument("--target-horizon", type=int, default=10, help="Prediction horizon (days)")
    p.add_argument("--feature-selection", action="store_true", help="Run feature selection")
    p.add_argument("--create-splits", action="store_true", help="Create train/valid/test splits")

    args = p.parse_args()
    log = setup_logging()

    # Determine mode
    single_db = args.db_path is not None
    multi_db = args.db_root is not None

    if single_db and multi_db:
        log.error("Provide either --db-path (single DB mode) OR --db-root (multi-DB scan mode), not both.")
        return 1
    if not single_db and not multi_db:
        log.error("You must provide --db-path OR --db-root.")
        return 1

    out_root = Path(args.out_root) if args.out_root else Path(args.output_dir)

    if single_db:
        db_path = Path(args.db_path)
        return run_single_db(
            db_path=db_path,
            out_root=out_root,
            timeframes=args.timeframes,
            tickers=args.tickers,
            target_horizon=args.target_horizon,
            do_select=args.feature_selection,
            do_splits=args.create_splits
        )

    # Multi-DB scan mode
    db_root = Path(args.db_root)
    if not db_root.exists():
        log.error(f"DB root does not exist: {db_root}")
        return 1

    # Collect DB files from multiple patterns
    db_files: List[Path] = []
    for pat in args.db_glob:
        db_files.extend(db_root.glob(pat))
    db_files = sorted(set(db_files))

    if not db_files:
        log.error(f"No DB files matched {args.db_glob} in {db_root}")
        return 1

    success = 0
    for db_path in db_files:
        tf = infer_timeframe_from_name(db_path.name)
        if not tf:
            log.warning(f"Could not infer timeframe from DB name: {db_path.name}; skipping.")
            continue

        # Force per-DB to run only its inferred TF, and write to per-TF subfolder
        rc = run_single_db(
            db_path=db_path,
            out_root=out_root,
            timeframes=[tf],
            tickers=args.tickers,
            target_horizon=args.target_horizon,
            do_select=args.feature_selection,
            do_splits=args.create_splits
        )
        if rc == 0:
            success += 1

    log.info("\n" + "=" * 80)
    log.info(f"Completed. Successful DBs: {success}/{len(db_files)}")
    return 0 if success > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

