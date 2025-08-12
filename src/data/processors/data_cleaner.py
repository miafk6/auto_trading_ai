# src/data/processors/data_cleaner.py
import pandas as pd
import numpy as np
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class DataCleaner:
    """Clean and validate trading data (price + indicators)."""

    @staticmethod
    def clean_price_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean OHLCV price data.

        Steps:
          1) Copy & normalize columns to numeric, normalize Date to tz-naive
          2) Drop rows with missing critical columns (OHLCV)
          3) Enforce price relationships: High >= Low; Open/Close within [Low, High]
          4) Remove extreme outliers via z-score (guarding std=0)
          5) Detect potential splits (informational log)
          6) Sort by Date, drop duplicate dates (keep last)
        """
        try:
            if df is None or df.empty:
                return pd.DataFrame()

            cleaned = df.copy()
            # --- Ensure unique columns (keep last) ---
            if cleaned.columns.duplicated().any():
                cleaned = cleaned.loc[:, ~cleaned.columns.duplicated(keep="last")]

            # --- Ensure a Date column exists or create from index if possible
            if 'Date' not in cleaned.columns:
                if cleaned.index.name in ('Date', 'date', 'timestamp', 'Timestamp'):
                    cleaned = cleaned.reset_index().rename(columns={cleaned.index.name: 'Date'})
                else:
                    # if the index looks date-like, use it
                    if len(cleaned.index) and not isinstance(cleaned.index, pd.RangeIndex):
                        cleaned = cleaned.reset_index().rename(columns={'index': 'Date'})

            # --- Normalize Date to datetime (tz-naive)
            if 'Date' in cleaned.columns:
                cleaned['Date'] = pd.to_datetime(cleaned['Date'], errors='coerce')
                if hasattr(cleaned['Date'].dt, 'tz'):
                    cleaned['Date'] = cleaned['Date'].dt.tz_localize(None)

            # --- Coerce OHLCV to numeric
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                if col in cleaned.columns:
                    s = cleaned[col]
                    # If a DataFrame somehow slips through (duplicate name), collapse to first column
                    if isinstance(s, pd.DataFrame):
                        s = s.iloc[:, 0]
                    cleaned[col] = pd.to_numeric(s, errors='coerce')

            # --- Drop rows missing critical OHLCV or Date (if present)
            crit = [c for c in ['Open', 'High', 'Low', 'Close', 'Volume'] if c in cleaned.columns]
            drop_cols = crit.copy()
            if 'Date' in cleaned.columns:
                drop_cols.append('Date')
            if drop_cols:
                cleaned = cleaned.dropna(subset=drop_cols)

            if cleaned.empty:
                logger.info("All rows dropped during NA filtering of critical columns.")
                return cleaned

            # --- Enforce price relationships (remove violators)
            cleaned = DataCleaner._validate_price_relationships(cleaned)
            if cleaned.empty:
                logger.info("All rows removed by price relationship validation.")
                return cleaned

            # --- Remove outliers robustly
            cleaned = DataCleaner._remove_price_outliers(cleaned)
            if cleaned.empty:
                logger.info("All rows removed as outliers.")
                return cleaned

            # --- Detect potential splits (informational)
            DataCleaner._detect_splits(cleaned)

            # --- Sort by Date & de-duplicate by Date (if present)
            if 'Date' in cleaned.columns:
                cleaned = (
                    cleaned.sort_values('Date')
                           .drop_duplicates(subset=['Date'], keep='last')
                           .reset_index(drop=True)
                )

            logger.info(f"Cleaned data: {len(df)} -> {len(cleaned)} rows")
            return cleaned

        except Exception as e:
            logger.error(f"Error cleaning price data: {e}", exc_info=True)
            # Return input to avoid breaking the pipeline completely
            return df

    @staticmethod
    def _validate_price_relationships(df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate that High >= Low and Open/Close within [Low, High].
        Removes offending rows.
        """
        out = df.copy()

        # Ensure required columns exist; if not, return as-is
        for col in ['Open', 'High', 'Low', 'Close']:
            if col not in out.columns:
                return out

        # High >= Low
        mask_bad_hilo = out['High'] < out['Low']
        if mask_bad_hilo.any():
            logger.warning(f"Removing {int(mask_bad_hilo.sum())} rows with High < Low")
            out = out.loc[~mask_bad_hilo]

        if out.empty:
            return out

        # Open within [Low, High]
        mask_bad_open = (out['Open'] > out['High']) | (out['Open'] < out['Low'])
        if mask_bad_open.any():
            logger.warning(f"Removing {int(mask_bad_open.sum())} rows with invalid Open (outside High/Low)")
            out = out.loc[~mask_bad_open]

        if out.empty:
            return out

        # Close within [Low, High]
        mask_bad_close = (out['Close'] > out['High']) | (out['Close'] < out['Low'])
        if mask_bad_close.any():
            logger.warning(f"Removing {int(mask_bad_close.sum())} rows with invalid Close (outside High/Low)")
            out = out.loc[~mask_bad_close]

        return out

    @staticmethod
    def _remove_price_outliers(df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
        """
        Remove outliers using z-score per column.
        Guards std==0 to avoid division by zero.
        """
        out = df.copy()
        cols = [c for c in ['Open', 'High', 'Low', 'Close'] if c in out.columns]
        for col in cols:
            series = out[col].astype(float)
            std = series.std(skipna=True)
            if not np.isfinite(std) or std == 0:
                # no variation; skip outlier removal for this column
                continue
            z_scores = (series - series.mean(skipna=True)) / std
            mask_out = z_scores.abs() > threshold
            if mask_out.any():
                logger.warning(f"Removing {int(mask_out.sum())} outliers from {col}")
                out = out.loc[~mask_out]
                if out.empty:
                    break
        return out

    @staticmethod
    def _detect_splits(df: pd.DataFrame) -> None:
        """
        Detect potential stock splits via large one-step Close jumps (informational).
        Logs dates if Date present; no mutation of data.
        """
        if df is None or df.empty or 'Close' not in df.columns:
            return

        work = df.copy()
        if 'Date' in work.columns:
            work = work.sort_values('Date')

        close = pd.to_numeric(work['Close'], errors='coerce')
        prev = close.shift(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = prev / close

        # Potential 2:1 split (very rough heuristic)
        mask = (ratio > 1.8) & (ratio < 2.2)
        if mask.any():
            if 'Date' in work.columns:
                split_dates = work.loc[mask, 'Date'].dt.strftime('%Y-%m-%d').tolist()
                logger.info(f"Potential stock splits detected on: {split_dates}")
            else:
                logger.info(f"Potential stock splits detected at {int(mask.sum())} rows (no Date column).")

    @staticmethod
    def clean_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean technical indicators:
          - Replace inf with NaN
          - Forward-fill then back-fill indicator columns (non-OHLCV/meta)
        """
        try:
            if df is None or df.empty:
                return pd.DataFrame()

            cleaned = df.copy()
            cleaned = cleaned.replace([np.inf, -np.inf], np.nan)

            meta = {'Date', 'Ticker', 'Open', 'High', 'Low', 'Close', 'Volume',
                    'date', 'timestamp', 'Timestamp', 'ticker'}
            indicator_cols = [c for c in cleaned.columns if c not in meta]

            # Fill nans for indicators with ffill/bfill; keep Date etc. untouched
            for col in indicator_cols:
                cleaned[col] = cleaned[col].ffill().bfill()

            logger.info(f"Cleaned technical indicators for {len(indicator_cols)} columns")
            return cleaned

        except Exception as e:
            logger.error(f"Error cleaning technical indicators: {e}", exc_info=True)
            return df

    @staticmethod
    def validate_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate data quality and return metrics.

        - total_rows
        - date_range (start/end/days)
        - missing_data per column
        - data_gaps (vs. expected business days)
        - quality_score (simple bounded score)
        """
        try:
            metrics: Dict[str, Any] = {
                'total_rows': int(len(df)),
                'date_range': None,
                'missing_data': {},
                'data_gaps': 0,
                'quality_score': 0.0,
            }

            if df is None or df.empty:
                return metrics

            if 'Date' not in df.columns:
                return metrics

            d = pd.to_datetime(df['Date'], errors='coerce').dropna().dt.normalize().sort_values()
            if d.empty:
                return metrics

            start, end = d.iloc[0], d.iloc[-1]
            metrics['date_range'] = {
                'start': start,
                'end': end,
                'days': int((end - start).days),
            }

            # Expected sessions: business days (Mon–Fri).
            expected_dates = pd.bdate_range(start, end).date
            actual_dates = set(d.dt.date)
            expected_set = set(expected_dates)
            gap_count = len(expected_set - actual_dates)
            metrics['data_gaps'] = int(max(0, gap_count))

            # Missing data counts per column
            miss_total = 0
            for col in df.columns:
                m = int(pd.isna(df[col]).sum())
                if m:
                    metrics['missing_data'][col] = {
                        'count': m,
                        'percentage': (m / len(df)) * 100.0,
                    }
                    miss_total += m

            # Quality score (bounded)
            total_cells = float(len(df) * len(df.columns))
            missing_ratio = (miss_total / total_cells) if total_cells else 0.0
            session_count = max(1, len(expected_set))
            gap_ratio = metrics['data_gaps'] / session_count

            score = (
                100.0
                - 100.0 * min(missing_ratio, 0.2)
                - 50.0 * min(gap_ratio, 0.1)
            )
            metrics['quality_score'] = float(max(0.0, min(100.0, score)))
            return metrics

        except Exception as e:
            logger.error(f"Error validating data quality: {e}", exc_info=True)
            return {'error': str(e)}
