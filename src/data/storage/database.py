# src/data/storage/database.py
from __future__ import annotations

import sqlite3
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from contextlib import contextmanager
import threading

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# -------------------- Utilities --------------------

def _to_python(x: Any) -> Any:
    if isinstance(x, (np.bool_, np.bool8)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [_to_python(item) for item in x]
    if isinstance(x, dict):
        return {k: _to_python(v) for k, v in x.items()}
    return x


def _json_dumps_safe(obj: Dict[str, Any]) -> str:
    if obj is None:
        return "{}"
    try:
        return json.dumps({k: _to_python(v) for k, v in obj.items()}, ensure_ascii=False)
    except (TypeError, ValueError) as e:
        logger.warning(f"JSON serialization failed: {e}")
        return "{}"


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    pragmas = [
        "PRAGMA journal_mode=WAL;",
        "PRAGMA synchronous=NORMAL;",
        "PRAGMA foreign_keys=ON;",
        "PRAGMA temp_store=MEMORY;",
        "PRAGMA cache_size=-64000;"
    ]
    for pragma in pragmas:
        conn.execute(pragma)


def _validate_table_name(table_name: str) -> str:
    allowed = {
        'price_data', 'technical_indicators', 'candlestick_patterns',
        'market_sentiment', 'training_labels'
    }
    if table_name not in allowed:
        raise ValueError(f"Invalid table name: {table_name}")
    return table_name


def _to_iso_ts_str(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        ts = pd.to_datetime(value, errors="coerce")
        if pd.isna(ts):
            return None
        try:
            ts = ts.tz_localize(None)
        except Exception:
            pass
        return ts.strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        logger.warning(f"Timestamp conversion failed for {value}: {e}")
        return None


def _flatten_and_collapse_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if isinstance(out.columns, pd.MultiIndex):
        new_cols = []
        for col_tuple in out.columns:
            if isinstance(col_tuple, tuple) and len(col_tuple) >= 2:
                level_0, level_1 = col_tuple[0], col_tuple[1]
                if str(level_1).lower() in ['open', 'high', 'low', 'close', 'volume', 'adj close']:
                    new_cols.append(str(level_1))
                elif str(level_0).lower() in ['open', 'high', 'low', 'close', 'volume', 'adj close']:
                    new_cols.append(str(level_0))
                else:
                    new_cols.append(f"{level_0}_{level_1}")
            else:
                new_cols.append(str(col_tuple[0]) if isinstance(col_tuple, tuple) else str(col_tuple))
        out.columns = new_cols

    if out.columns.duplicated().any():
        cols = list(out.columns)
        keep = {}
        seen = set()

        for col in cols:
            if col in seen:
                continue
            matching_indices = [i for i, c in enumerate(cols) if c == col]
            if len(matching_indices) == 1:
                keep[col] = out.iloc[:, matching_indices[0]]
            else:
                duplicate_data = out.iloc[:, matching_indices]
                non_null_counts = duplicate_data.count()
                best_col_idx = non_null_counts.idxmax()
                primary_series = duplicate_data.iloc[:, best_col_idx]
                combined_series = primary_series.copy()
                for idx in matching_indices:
                    if idx != best_col_idx:
                        combined_series = combined_series.fillna(duplicate_data.iloc[:, idx])
                keep[col] = combined_series
            seen.add(col)

        out = pd.DataFrame(keep, index=out.index)

    for price_col in ["Open", "High", "Low", "Close", "Volume", "Adj Close"]:
        if out.columns.tolist().count(price_col) > 1:
            cols = [c for c in out.columns if c == price_col]
            nn = out[cols].count()
            keep_col = nn.idxmax()
            drop_cols = [c for c in cols if c != keep_col]
            out = out.drop(columns=drop_cols)

    return out


def debug_multiindex_columns(df: pd.DataFrame, ticker: str = "DEBUG") -> None:
    if isinstance(df.columns, pd.MultiIndex):
        print(f"\n=== MultiIndex Debug for {ticker} ===")
        print(f"Number of levels: {df.columns.nlevels}")
        print(f"Level names: {df.columns.names}")
        print("Level 0 values:", df.columns.get_level_values(0).unique().tolist())
        print("Level 1 values:", df.columns.get_level_values(1).unique().tolist())
        print("First 5 column tuples:", df.columns[:5].tolist())
        print("==========================================\n")
    else:
        print(f"\n=== Regular Columns for {ticker} ===")
        print("Columns:", df.columns.tolist())
        print("=======================================\n")


# -------------------- Database --------------------

class TradingDatabase:
    """
    SQLite database for storing trading data (price/indicators/patterns/sentiment).
    All timestamps are stored as ISO strings in 'timestamp' columns.
    """

    def __init__(self, db_path: str = "data/trading_data.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize_database()

    @contextmanager
    def _get_connection(self):
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=30.0)
            _apply_pragmas(conn)
            yield conn
        except sqlite3.Error as e:
            if conn:
                conn.rollback()
            logger.error(f"Database error: {e}")
            raise
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"Unexpected error: {e}")
            raise
        finally:
            if conn:
                conn.close()

    def _table_exists(self, table_name: str) -> bool:
        table_name = _validate_table_name(table_name)
        try:
            with self._get_connection() as conn:
                row = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                    (table_name,)
                ).fetchone()
            return row is not None
        except Exception as e:
            logger.error(f"Error checking table existence: {e}")
            return False

    def _get_table_columns(self, table_name: str) -> set:
        table_name = _validate_table_name(table_name)
        try:
            with self._get_connection() as conn:
                rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
            return {r[1] for r in rows}
        except Exception as e:
            logger.error(f"Error getting table columns for {table_name}: {e}")
            return set()

    def _initialize_database(self):
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS price_data (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticker TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        open REAL,
                        high REAL,
                        low REAL,
                        close REAL,
                        volume INTEGER,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE (ticker, timeframe, timestamp)
                    );
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS technical_indicators (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticker TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        indicators TEXT NOT NULL DEFAULT '{}',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE (ticker, timeframe, timestamp)
                    );
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS candlestick_patterns (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticker TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        patterns TEXT NOT NULL DEFAULT '{}',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE (ticker, timeframe, timestamp)
                    );
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS market_sentiment (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        date TEXT NOT NULL,
                        sentiment_data TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE (date)
                    );
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS training_labels (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticker TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        label INTEGER NOT NULL,
                        lookforward_days INTEGER,
                        threshold REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE (ticker, timestamp, timeframe, lookforward_days, threshold)
                    );
                """)

                for sql in [
                    "CREATE INDEX IF NOT EXISTS idx_price_ticker_time ON price_data(ticker, timestamp)",
                    "CREATE INDEX IF NOT EXISTS idx_price_timeframe ON price_data(timeframe)",
                    "CREATE INDEX IF NOT EXISTS idx_indicators_ticker_time ON technical_indicators(ticker, timestamp)",
                    "CREATE INDEX IF NOT EXISTS idx_patterns_ticker_time ON candlestick_patterns(ticker, timestamp)",
                    "CREATE INDEX IF NOT EXISTS idx_sentiment_date ON market_sentiment(date)",
                    "CREATE INDEX IF NOT EXISTS idx_labels_ticker_time ON training_labels(ticker, timestamp)",
                ]:
                    conn.execute(sql)

                conn.commit()
                logger.info("Database initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing database: {e}")
            raise

    # ---- helpers ----

    def _is_intraday_tf(self, timeframe: str) -> bool:
        s = (timeframe or "").lower()
        return s.endswith("m") or s.endswith("h")

    def _intraday_daily_ratio_guard(self, ticker: str, timeframe: str, df: pd.DataFrame) -> bool:
        """Compare intraday closes to same-day daily closes if available; block if scale is off."""
        try:
            if not self._is_intraday_tf(timeframe):
                return True
            if "Date" not in df.columns or df.empty:
                return True

            daily = self.get_price_data(ticker, "1d")
            if daily.empty:
                return True  # allow if no daily baseline

            d1 = daily.copy()
            d1["d"] = pd.to_datetime(d1["Date"]).dt.date

            h1 = df.copy()
            h1["d"] = pd.to_datetime(h1["Date"]).dt.date

            common_days = sorted(set(h1["d"]).intersection(set(d1["d"])))
            if len(common_days) < 5:
                return True

            ratios = []
            for d in common_days[-20:]:
                intr = pd.to_numeric(h1.loc[h1["d"] == d, "Close"], errors="coerce").dropna()
                ref = pd.to_numeric(d1.loc[d1["d"] == d, "Close"], errors="coerce").dropna()
                if intr.empty or ref.empty:
                    continue
                ratios.append(float(intr.iloc[-1]) / float(ref.iloc[-1]))

            if not ratios:
                return True

            rmed = float(np.median(ratios))
            if rmed < 0.6 or rmed > 1.6:
                logger.error(
                    "%s %s: intraday/daily median ratio %.3f indicates adjusted/scaled data. Refusing to store.",
                    ticker, timeframe, rmed
                )
                return False
            return True
        except Exception as e:
            logger.warning(f"{ticker} {timeframe}: intraday/daily guard failed: {e}")
            return True

    # ---- Price data operations ----

    def store_price_data(self, ticker: str, data: pd.DataFrame, timeframe: str = "1d"):
        """
        Bulk upsert price rows with robust column handling:
        - scope MultiIndex to ticker
        - drop adjusted columns (Adj Close) before flattening
        - flatten & collapse duplicates
        - coerce numeric
        - guard against adjusted intraday writes
        """
        if data is None or data.empty:
            logger.warning("No data provided for storage")
            return
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Ticker must be a non-empty string")

        try:
            with self._lock:
                df = data.copy()

                # Scope to ticker if MultiIndex
                if isinstance(df.columns, pd.MultiIndex):
                    level0 = df.columns.get_level_values(0)
                    unique_syms = pd.Index(level0).astype(str).unique()
                    if ticker in unique_syms.tolist():
                        df = df.loc[:, df.columns.get_level_values(0) == ticker]
                        df.columns = df.columns.get_level_values(-1)
                    else:
                        logger.warning(
                            f"{ticker}: MultiIndex has symbols {list(unique_syms)} but not '{ticker}'. "
                            f"Selecting first symbol '{unique_syms[0]}' to avoid merging across symbols."
                        )
                        df = df.loc[:, df.columns.get_level_values(0) == unique_syms[0]]
                        df.columns = df.columns.get_level_values(-1)

                # Remove adjusted columns so they can't collide into Close
                for adj_name in ["Adj Close", "adj_close", "adjclose"]:
                    if adj_name in df.columns:
                        df = df.drop(columns=[adj_name])

                # Flatten/collapse duplicates
                df = _flatten_and_collapse_columns(df)

                # Ensure Date
                if "Date" not in df.columns:
                    if df.index.name in ("Date", "date", "timestamp", "Timestamp"):
                        df = df.reset_index().rename(columns={df.index.name: "Date"})
                    elif len(df.index) and not isinstance(df.index, pd.RangeIndex):
                        df = df.reset_index().rename(columns={"index": "Date"})

                # Normalize Date
                if "Date" in df.columns:
                    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                    if hasattr(df["Date"].dt, "tz"):
                        df["Date"] = df["Date"].dt.tz_localize(None)

                # Coerce OHLCV numeric
                for col in ["Open", "High", "Low", "Close", "Volume", "open", "high", "low", "close", "volume"]:
                    if col in df.columns:
                        s = df[col]
                        if isinstance(s, pd.DataFrame):
                            s = s.bfill(axis=1).iloc[:, 0]
                        df[col] = pd.to_numeric(s, errors="coerce")

                # Intraday/daily guard
                if not self._intraday_daily_ratio_guard(ticker, timeframe, df):
                    return

                # Build records
                records = []
                for _, row in df.iterrows():
                    raw_time = None
                    for tcol in ["Date", "timestamp", "date", "Timestamp"]:
                        if tcol in row.index and pd.notna(row[tcol]):
                            raw_time = row[tcol]
                            break
                    if raw_time is None:
                        raw_time = row.name

                    ts_str = _to_iso_ts_str(raw_time)
                    if ts_str is None:
                        continue

                    def pick(row_s: pd.Series, candidates):
                        for c in candidates:
                            if c in row_s.index and pd.notna(row_s[c]):
                                return float(row_s[c])
                        return None

                    open_  = pick(row, ["Open", "open"])
                    high_  = pick(row, ["High", "high"])
                    low_   = pick(row, ["Low", "low"])
                    close_ = pick(row, ["Close", "close"])
                    vol    = pick(row, ["Volume", "volume"])

                    if vol is not None:
                        try:
                            vol = int(vol)
                        except Exception:
                            vol = None

                    if close_ is None or close_ <= 0:
                        continue

                    records.append((ticker, ts_str, timeframe, open_, high_, low_, close_, vol))

                if not records:
                    logger.warning(f"No valid records to store for {ticker}")
                    return

                with self._get_connection() as conn:
                    conn.executemany("""
                        INSERT OR REPLACE INTO price_data
                        (ticker, timestamp, timeframe, open, high, low, close, volume)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, records)
                    conn.commit()

                logger.info(f"Stored {len(records)} price records for {ticker} ({timeframe})")

        except Exception as e:
            logger.error(f"Error storing price data for {ticker}: {e}")
            raise

    def get_price_data(
        self,
        ticker: str,
        timeframe: str = "1d",
        start_ts: Optional[str] = None,
        end_ts: Optional[str] = None,
    ) -> pd.DataFrame:
        try:
            params = [ticker, timeframe]
            where = ["ticker = ? AND timeframe = ?"]
            if start_ts:
                where.append("timestamp >= ?"); params.append(start_ts)
            if end_ts:
                where.append("timestamp <= ?"); params.append(end_ts)

            query = f"""
                SELECT timestamp, open, high, low, close, volume
                FROM price_data
                WHERE {' AND '.join(where)}
                ORDER BY timestamp
            """

            with self._get_connection() as conn:
                df = pd.read_sql_query(query, conn, params=params)

            if df.empty:
                return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])

            df["Date"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df = df.drop(columns=["timestamp"]).rename(columns={
                "open": "Open", "high": "High", "low": "Low",
                "close": "Close", "volume": "Volume"
            })

            for c in ["Open", "High", "Low", "Close", "Volume"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")

            df = df.sort_values("Date").reset_index(drop=True)
            return df[["Date", "Open", "High", "Low", "Close", "Volume"]]

        except Exception as e:
            logger.error(f"Error retrieving price data for {ticker}: {e}")
            return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])

    # ---- Indicators ----

    def store_technical_indicators(self, ticker: str, data: pd.DataFrame, timeframe: str = "1d"):
        if data is None or data.empty:
            logger.warning("No indicator data provided")
            return
        try:
            with self._lock:
                recs = []
                for _, row in data.iterrows():
                    raw_time = None
                    for tcol in ['timestamp', 'Date', 'date', 'Timestamp']:
                        if tcol in row.index and pd.notna(row[tcol]):
                            raw_time = row[tcol]
                            break
                    ts_str = _to_iso_ts_str(raw_time)
                    if ts_str is None:
                        continue

                    exclude = {
                        'Date', 'date', 'timestamp', 'Timestamp', 'Ticker', 'ticker',
                        'Open', 'High', 'Low', 'Close', 'Volume', 'open', 'high', 'low', 'close', 'volume'
                    }
                    indicators = {}
                    for col in data.columns:
                        if col not in exclude:
                            val = row[col]
                            if pd.notna(val):
                                indicators[col] = _to_python(val)

                    recs.append((ticker, ts_str, timeframe, _json_dumps_safe(indicators)))

                if recs:
                    with self._get_connection() as conn:
                        conn.executemany("""
                            INSERT OR REPLACE INTO technical_indicators
                            (ticker, timestamp, timeframe, indicators)
                            VALUES (?, ?, ?, ?)
                        """, recs)
                        conn.commit()
                    logger.info(f"Stored indicators for {len(recs)} timestamps for {ticker} ({timeframe})")

        except Exception as e:
            logger.error(f"Error storing technical indicators for {ticker}: {e}")
            raise

    def get_technical_indicators(self, ticker: str, timeframe: str = "1d") -> pd.DataFrame:
        try:
            with self._get_connection() as conn:
                df = pd.read_sql_query("""
                    SELECT timestamp, indicators
                    FROM technical_indicators
                    WHERE ticker = ? AND timeframe = ?
                    ORDER BY timestamp
                """, conn, params=(ticker, timeframe))

            if df.empty:
                return pd.DataFrame(columns=["Date"])

            df["Date"] = pd.to_datetime(df["timestamp"], errors="coerce")
            rows = []
            for _, r in df.iterrows():
                try:
                    d = json.loads(r["indicators"]) if r["indicators"] else {}
                except json.JSONDecodeError:
                    d = {}
                d["Date"] = r["Date"]
                rows.append(d)

            out = pd.DataFrame(rows)
            for c in out.columns:
                if c != "Date":
                    out[c] = pd.to_numeric(out[c], errors="coerce")
            return out.sort_values("Date").drop_duplicates(subset=["Date"])
        except Exception as e:
            logger.error(f"Error retrieving technical indicators for {ticker}: {e}")
            return pd.DataFrame(columns=["Date"])

    # ---- Candlestick patterns ----

    def store_candlestick_patterns(self, ticker: str, data: pd.DataFrame, timeframe: str = "1d"):
        if data is None or data.empty:
            logger.warning("No pattern data provided")
            return
        try:
            with self._lock:
                recs = []
                for _, row in data.iterrows():
                    raw_time = None
                    for tcol in ['timestamp', 'Date', 'date', 'Timestamp']:
                        if tcol in row.index and pd.notna(row[tcol]):
                            raw_time = row[tcol]
                            break
                    ts_str = _to_iso_ts_str(raw_time)
                    if ts_str is None:
                        continue

                    exclude = {'Date', 'date', 'timestamp', 'Timestamp', 'Ticker', 'ticker', 'Timeframe'}
                    patterns = {}
                    for col in data.columns:
                        if col not in exclude:
                            val = row[col]
                            if pd.notna(val):
                                try:
                                    patterns[col] = int(_to_python(val))
                                except (ValueError, TypeError):
                                    patterns[col] = _to_python(val)

                    recs.append((ticker, ts_str, timeframe, _json_dumps_safe(patterns)))

                if recs:
                    with self._get_connection() as conn:
                        conn.executemany("""
                            INSERT OR REPLACE INTO candlestick_patterns
                            (ticker, timestamp, timeframe, patterns)
                            VALUES (?, ?, ?, ?)
                        """, recs)
                        conn.commit()
                    logger.info(f"Stored patterns for {len(recs)} timestamps for {ticker} ({timeframe})")
        except Exception as e:
            logger.error(f"Error storing candlestick patterns for {ticker}: {e}")
            raise

    def get_candlestick_patterns(self, ticker: str, timeframe: str = "1d") -> pd.DataFrame:
        try:
            with self._get_connection() as conn:
                df = pd.read_sql_query("""
                    SELECT timestamp, patterns
                    FROM candlestick_patterns
                    WHERE ticker = ? AND timeframe = ?
                    ORDER BY timestamp
                """, conn, params=(ticker, timeframe))

            if df.empty:
                return pd.DataFrame(columns=["Date"])

            df["Date"] = pd.to_datetime(df["timestamp"], errors="coerce")
            rows = []
            for _, r in df.iterrows():
                try:
                    d = json.loads(r["patterns"]) if r["patterns"] else {}
                except json.JSONDecodeError:
                    d = {}
                d["Date"] = r["Date"]
                rows.append(d)

            out = pd.DataFrame(rows)
            for c in out.columns:
                if c != "Date":
                    out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
            return out.sort_values("Date").drop_duplicates(subset=["Date"])
        except Exception as e:
            logger.error(f"Error retrieving candlestick patterns for {ticker}: {e}")
            return pd.DataFrame(columns=["Date"])

    # ---- Market sentiment ----

    def store_market_sentiment(self, date: str, sentiment_data: Dict[str, Any]):
        if not sentiment_data:
            logger.warning("No sentiment data provided")
            return
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO market_sentiment (date, sentiment_data)
                    VALUES (?, ?)
                """, (date, _json_dumps_safe(sentiment_data)))
                conn.commit()
            logger.info(f"Stored market sentiment for {date}")
        except Exception as e:
            logger.error(f"Error storing market sentiment for {date}: {e}")
            raise

    def get_market_sentiment(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        try:
            params, where = [], []
            if start_date:
                where.append("date >= ?"); params.append(start_date)
            if end_date:
                where.append("date <= ?"); params.append(end_date)

            query = f"""
                SELECT date, sentiment_data
                FROM market_sentiment
                {'WHERE ' + ' AND '.join(where) if where else ''}
                ORDER BY date
            """
            with self._get_connection() as conn:
                df = pd.read_sql_query(query, conn, params=params)

            if df.empty:
                return pd.DataFrame(columns=["Date"])
            df["Date"] = pd.to_datetime(df["date"], errors="coerce")
            return df[["Date", "sentiment_data"]]
        except Exception as e:
            logger.error(f"Error retrieving market sentiment: {e}")
            return pd.DataFrame(columns=["Date"])

    # ---- Discovery & utils ----

    def get_available_tickers(self, timeframe: str = "1d") -> List[str]:
        try:
            with self._get_connection() as conn:
                rows = conn.execute("""
                    SELECT DISTINCT ticker
                    FROM price_data
                    WHERE timeframe = ?
                    ORDER BY ticker
                """, (timeframe,)).fetchall()
            return [r[0] for r in rows]
        except Exception as e:
            logger.error(f"Error getting available tickers: {e}")
            return []

    def get_data_summary(self) -> Dict[str, Any]:
        try:
            with self._get_connection() as conn:
                summary = {}
                for table in ['price_data', 'technical_indicators', 'candlestick_patterns', 'market_sentiment']:
                    try:
                        cnt = conn.execute(f"SELECT COUNT(*) FROM {_validate_table_name(table)}").fetchone()[0]
                        summary[f"{table}_count"] = cnt
                    except Exception as e:
                        logger.warning(f"Error counting {table}: {e}")
                        summary[f"{table}_count"] = 0

                try:
                    tickers = conn.execute("SELECT COUNT(DISTINCT ticker) FROM price_data").fetchone()[0]
                    summary["unique_tickers"] = tickers
                except Exception:
                    summary["unique_tickers"] = 0

                try:
                    start, end = conn.execute(
                        "SELECT MIN(timestamp), MAX(timestamp) FROM price_data"
                    ).fetchone()
                    summary["date_range"] = {"start": start, "end": end}
                except Exception:
                    summary["date_range"] = {"start": None, "end": None}

                return summary
        except Exception as e:
            logger.error(f"Error getting data summary: {e}")
            return {}

    def execute_query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        try:
            with self._get_connection() as conn:
                return pd.read_sql_query(sql, conn, params=params)
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            raise

    # Context manager no-op
    def __enter__(self) -> "TradingDatabase": return self
    def __exit__(self, exc_type, exc_val, exc_tb): pass
    def close(self): pass
