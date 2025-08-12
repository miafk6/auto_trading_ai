import yfinance as yf
import pandas as pd
from typing import Optional, List
import logging
from .base_collector import BaseDataCollector

logger = logging.getLogger(__name__)

# Exchange tz for US stocks
_US_EASTERN = "America/New_York"

class YahooFinanceCollector(BaseDataCollector):
    def __init__(self, rate_limit=1200):
        super().__init__(rate_limit=rate_limit)
        self.supported_intervals = [
            "1m","2m","5m","15m","30m","60m","90m",
            "1h","1d","5d","1wk","1mo","3mo"
        ]

    def get_available_timeframes(self) -> List[str]:
        return list(self.supported_intervals)

    @property
    def available_timeframes(self) -> List[str]:
        return list(self.supported_intervals)

    # --- Robust column flattener/collapser ---
    def _flatten_and_collapse(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flatten MultiIndex columns and collapse duplicate names via first non-null across dups."""
        out = df.copy()

        # 1) Flatten MultiIndex to top-level names
        if isinstance(out.columns, pd.MultiIndex):
            out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]

        # 2) Collapse duplicates: pick first non-null across duplicate columns
        if out.columns.duplicated().any():
            collapsed = {}
            cols = list(out.columns)
            used = set()
            for col in cols:
                if col in used:
                    continue
                same = [c for c in cols if c == col]
                if len(same) == 1:
                    collapsed[col] = out[col]
                else:
                    subset = out.loc[:, same]
                    # prefer leftmost non-null per row
                    series = subset.bfill(axis=1).iloc[:, 0]
                    collapsed[col] = series
                used.add(col)
            out = pd.DataFrame(collapsed, index=out.index)

        return out

    def _normalize(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Normalize raw yfinance DataFrame to columns: Date, Open, High, Low, Close, Volume, Ticker (optional)."""
        if df is None or df.empty:
            return df

        out = df.copy()

        # Flatten and collapse duplicates *first*
        out = self._flatten_and_collapse(out)

        # Ensure Date is a column
        if out.index.name and str(out.index.name).lower() in ("date", "datetime"):
            out = out.reset_index().rename(columns={out.index.name: "Date"})
        elif "Date" not in out.columns:
            out = out.reset_index().rename(columns={"index": "Date"})

        # Standardize lowercase OHLCV if present
        for want, alt in [("Open", "open"), ("High", "high"), ("Low", "low"),
                          ("Close", "close"), ("Volume", "volume")]:
            if want not in out.columns and alt in out.columns:
                out[want] = out[alt]

        # Coerce Date to tz-naive datetime
        if "Date" in out.columns:
            out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
            # drop tz if present
            try:
                out["Date"] = out["Date"].dt.tz_localize(None)
            except Exception:
                pass

        # Keep only expected columns (plus Ticker)
        keep = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in out.columns]
        out = out[keep].copy()

        # Coerce OHLCV to numeric, guarding against accidental DataFrame
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col in out.columns:
                s = out[col]
                if isinstance(s, pd.DataFrame):
                    s = s.bfill(axis=1).iloc[:, 0]
                out[col] = pd.to_numeric(s, errors="coerce")

        # Drop rows missing criticals
        need = [c for c in ["Date", "Open", "High", "Low", "Close"] if c in out.columns]
        if need:
            out = out.dropna(subset=need)

        # Final ordering & de-duplication
        if "Date" in out.columns:
            out = out.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

        # Add Ticker for convenience (optional)
        out["Ticker"] = ticker

        return out

    def fetch_historical_data(self, ticker: str, interval: str = "1d", period: str = "2y") -> Optional[pd.DataFrame]:
        """Fetch historical data with retries and robust normalization."""
        import time

        if interval not in self.supported_intervals:
            logger.error(f"Unsupported interval {interval}. Supported: {self.supported_intervals}")
            return None

        # Try yfinance.download first (works fine for single ticker)
        for attempt in range(2):
            try:
                raw = yf.download(
                    tickers=ticker,
                    period=period,
                    interval=interval,
                    auto_adjust=False,
                    progress=False,
                    threads=False,   # valid for yf.download
                    prepost=False,
                )
                if raw is not None and not raw.empty:
                    norm = self._normalize(raw, ticker)
                    if norm is not None and not norm.empty:
                        logger.info(f"Fetched {len(norm)} records for {ticker} ({interval}) via download()")
                        return norm
                    else:
                        logger.warning(f"Normalization yielded empty for {ticker} [{interval},{period}]")
                else:
                    logger.warning(f"Empty download() for {ticker} [{interval},{period}] (attempt {attempt + 1})")
            except Exception as e:
                logger.error(f"Download failed for {ticker} {interval},{period} (attempt {attempt + 1}): {e}")
            time.sleep(0.5)

        # Fallback: Ticker.history (no threads kw here)
        for attempt in range(2):
            try:
                t = yf.Ticker(ticker)
                raw = t.history(period=period, interval=interval, auto_adjust=False, prepost=False)
                if raw is not None and not raw.empty:
                    norm = self._normalize(raw, ticker)
                    if norm is not None and not norm.empty:
                        logger.info(f"Fetched {len(norm)} records for {ticker} ({interval}) via history()")
                        return norm
                    else:
                        logger.warning(f"Normalization yielded empty for {ticker} [{interval},{period}]")
                else:
                    logger.warning(f"Empty history() for {ticker} [{interval},{period}] (attempt {attempt + 1})")
            except Exception as e:
                logger.error(f"History failed for {ticker} {interval},{period} (attempt {attempt + 1}): {e}")
            time.sleep(0.5)

        logger.warning(f"No data returned for {ticker} after all attempts.")
        return None

