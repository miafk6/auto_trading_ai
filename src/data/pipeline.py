# src/data/pipeline.py
from __future__ import annotations

import time
import logging
from typing import Dict, List, Any
import numpy as np
import pandas as pd
from datetime import datetime
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))


from data.collectors.yahoo_collector import YahooFinanceCollector
from data.processors.data_cleaner import DataCleaner
from data.processors.technical_indicators import TechnicalIndicators
from data.processors.candlestick_patterns import CandlestickPatterns
from data.processors.market_sentiment import MarketSentimentAnalyzer
from data.storage.db_router import DatabaseRouter
from utils.logger import setup_logger

logger = setup_logger(__name__)


class TradingDataPipeline:
    """Complete data processing pipeline - SINGLE THREADED for data integrity."""

    def __init__(self, db_root: str | None = None, db_path: str | None = None, max_workers: int = 1):
        """
        Backward-compatible:
        - Prefer db_root (folder containing trading_data_<tf>.db files)
        - If db_path is provided (legacy), use its parent folder as db_root
        """
        # Resolve db_root
        if db_root and db_path:
            logger.warning("Both db_root and db_path provided. Using db_root and ignoring db_path.")
        if not db_root and db_path:
            # If a DB file was passed (legacy), use its parent folder
            p = Path(db_path)
            self.db_root = str(p.parent)
            logger.warning("TradingDataPipeline: 'db_path' is deprecated; using its parent folder as db_root: %s", self.db_root)
        else:
            self.db_root = db_root or "data/db"

        # Single-thread, per-TF DB router
        self.collector = YahooFinanceCollector()
        self.sentiment_analyzer = MarketSentimentAnalyzer()
        self.db_router = DatabaseRouter(self.db_root)
        self.max_workers = 1  # enforce single-thread

        self.stats = {
            'processed_tickers': 0,
            'failed_tickers': 0,
            'total_records': 0,
            'processing_time': 0,
            'skipped_tickers': 0,
            'price_validation_failures': 0
        }


    # ------------------ helpers ------------------

    def _db(self, timeframe: str):
        return self.db_router.get(timeframe)

    def _standardize_price_data(self, data: pd.DataFrame, ticker: str = "UNKNOWN") -> pd.DataFrame:
        """Standardize incoming price data."""
        if data is None or data.empty:
            return pd.DataFrame(columns=["Date","Open","High","Low","Close","Volume"])

        df = data.copy()

        # Normalize column names if needed
        colmap = {
            'date': 'Date', 'timestamp': 'Date', 'Datetime': 'Date',
            'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close',
            'volume': 'Volume', 'adj_close': 'Adj Close', 'adjclose': 'Adj Close'
        }
        for old, new in colmap.items():
            if old in df.columns and new not in df.columns:
                df = df.rename(columns={old: new})

        # Ensure Date column exists
        if "Date" not in df.columns:
            if df.index.name in ['Date', 'date', 'timestamp', 'Datetime', 'Timestamp']:
                df = df.reset_index().rename(columns={df.index.name: 'Date'})
            elif len(df.index) and not isinstance(df.index, pd.RangeIndex):
                df = df.reset_index().rename(columns={'index': 'Date'})

        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            try:
                df["Date"] = df["Date"].dt.tz_localize(None)
            except Exception:
                pass

        # Drop adjusted column so it can’t leak
        if "Adj Close" in df.columns:
            df = df.drop(columns=["Adj Close"])

        # Coerce numerics
        for col in ["Open","High","Low","Close","Volume"]:
            if col in df.columns:
                s = df[col]
                if isinstance(s, pd.DataFrame):
                    s = s.bfill(axis=1).iloc[:,0]
                df[col] = pd.to_numeric(s, errors="coerce")

        # Clean basic validity
        df = df.dropna(subset=["Date","Close"])
        df = df[df["Close"] > 0]
        df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
        return df[["Date","Open","High","Low","Close","Volume"]].copy()

    @staticmethod
    def _resample_to_4h(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty or 'Date' not in df.columns:
            return pd.DataFrame(columns=["Date","Open","High","Low","Close","Volume"])
        work = df.sort_values('Date').set_index('Date')
        agg = {'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}
        out = work.resample('4H').agg(agg).dropna(subset=['Open','High','Low','Close'])
        return out.reset_index()

    def _prepare_data_for_storage(self, data: pd.DataFrame, ticker: str) -> pd.DataFrame:
        if data is None or data.empty:
            return pd.DataFrame()
        df = data.copy()

        required = ['Date','Open','High','Low','Close','Volume']
        miss = [c for c in required if c not in df.columns]
        if miss:
            logger.error(f"{ticker}: missing columns {miss}")
            return pd.DataFrame()

        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.dropna(subset=['Date'])
        df = df.sort_values('Date').drop_duplicates(subset=['Date'], keep='last').reset_index(drop=True)

        for c in ['Open','High','Low','Close','Volume']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.dropna(subset=['Open','High','Low','Close'])
        if 'Volume' in df.columns:
            df['Volume'] = df['Volume'].fillna(0).astype(float)
        return df[required]

    # ------------------ pipeline steps ------------------

    def run_full_pipeline(self,
                          tickers: List[str],
                          timeframes: List[str] = ["1d"],
                          period: str = "2y",
                          update_sentiment: bool = False,
                          batch_size: int = 100,
                          delay_between_requests: float = 0.1) -> Dict[str, Any]:
        start_time = time.time()
        logger.info(f"Starting pipeline for {len(tickers)} tickers, TFs={timeframes} -> DB root: {self.db_root}")

        try:
            # Step 1: prices
            price_results = self._process_price_data_single_thread(
                tickers, timeframes, period, batch_size, delay_between_requests
            )

            # Step 2: indicators
            indicator_results = self._process_technical_indicators(tickers, timeframes)

            # Step 3: patterns
            pattern_results = self._process_candlestick_patterns(tickers, timeframes)

            # Step 4: sentiment
            if update_sentiment:
                sentiment_results = self._process_market_sentiment()
            else:
                sentiment_results = {"status": "skipped"}

            self.stats['processing_time'] = time.time() - start_time

            results = {
                'status': 'completed',
                'statistics': self.stats,
                'price_data': price_results,
                'technical_indicators': indicator_results,
                'candlestick_patterns': pattern_results,
                'market_sentiment': sentiment_results,
                'processing_time_minutes': self.stats['processing_time'] / 60
            }

            logger.info(f"Pipeline completed in {results['processing_time_minutes']:.2f} minutes")
            logger.info(f"Success: {self.stats['processed_tickers']}, Failed: {self.stats['failed_tickers']}, Skipped: {self.stats['skipped_tickers']}")
            return results

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            return {
                'status': 'failed',
                'error': str(e),
                'statistics': self.stats
            }

    def _process_price_data_single_thread(self, tickers: List[str], timeframes: List[str],
                                          period: str, batch_size: int = 100,
                                          delay: float = 0.1) -> Dict[str, Any]:
        results = {'successful': [], 'failed': [], 'skipped': []}
        total_combinations = len(tickers) * len(timeframes)
        current = 0

        logger.info(f"Processing {total_combinations} combinations in batches of {batch_size}")

        for i, ticker in enumerate(tickers):
            if i % 100 == 0:
                logger.info(f"Progress: {i}/{len(tickers)} tickers processed")

            # Skip only if the FIRST timeframe has recent data in its own DB
            if timeframes:
                if self._should_skip_ticker(ticker, timeframes[0]):
                    results['skipped'].append({'ticker': ticker, 'reason': 'recent_data_exists'})
                    self.stats['skipped_tickers'] += 1
                    continue

            for timeframe in timeframes:
                current += 1
                try:
                    result = self._process_single_ticker_price(ticker, timeframe, period)
                    if result.get('success'):
                        results['successful'].append({
                            'ticker': ticker, 'timeframe': timeframe, 'records': result.get('records', 0)
                        })
                        self.stats['processed_tickers'] += 1
                        self.stats['total_records'] += result.get('records', 0)
                        if self.stats['processed_tickers'] % 50 == 0:
                            logger.info(f"✅ Processed {self.stats['processed_tickers']} tickers successfully")
                    else:
                        results['failed'].append({
                            'ticker': ticker, 'timeframe': timeframe, 'error': result.get('error', 'Unknown')
                        })
                        self.stats['failed_tickers'] += 1
                        logger.warning(f"❌ {ticker} ({timeframe}): {result.get('error', 'Unknown')}")
                except Exception as e:
                    logger.error(f"❌ Critical error {ticker} {timeframe}: {e}")
                    results['failed'].append({'ticker': ticker, 'timeframe': timeframe, 'error': str(e)})
                    self.stats['failed_tickers'] += 1

                if delay > 0:
                    time.sleep(delay)
                if current % batch_size == 0:
                    logger.info(f"Processed {current}/{total_combinations} - taking brief pause...")
                    time.sleep(1.0)

        logger.info(f"Price data processing complete: {len(results['successful'])} successful, "
                    f"{len(results['failed'])} failed, {len(results['skipped'])} skipped")
        return results

    def _should_skip_ticker(self, ticker: str, timeframe: str = "1d") -> bool:
        try:
            existing = self._db(timeframe).get_price_data(ticker, timeframe)
            if existing.empty:
                return False
            latest_date = pd.to_datetime(existing['Date'].max())
            days_old = (pd.Timestamp.now() - latest_date).days
            if days_old <= 7:
                logger.debug(f"Skipping {ticker} - has recent data ({days_old} days old)")
                return True
        except Exception as e:
            logger.debug(f"Error checking existing data for {ticker}: {e}")
        return False

    def _process_single_ticker_price(self, ticker: str, timeframe: str, period: str) -> Dict[str, Any]:
        try:
            fetch_interval = '1h' if timeframe == '4h' else timeframe
            raw_data = self.collector.fetch_historical_data(ticker, interval=fetch_interval, period=period)
            if raw_data is None or raw_data.empty:
                return {'success': False, 'error': 'No data from Yahoo Finance'}

            original_close = raw_data['Close'].iloc[-1] if 'Close' in raw_data.columns and not raw_data.empty else None

            standardized = self._standardize_price_data(raw_data, ticker)
            if standardized is None or standardized.empty:
                return {'success': False, 'error': 'Standardization failed'}

            if original_close is not None and 'Close' in standardized.columns and not standardized.empty:
                std_close = standardized['Close'].iloc[-1]
                if abs(float(original_close) - float(std_close)) > 0.01:
                    logger.warning(f"{ticker}: Price changed during standardization: {original_close:.4f} -> {std_close:.4f}")
                    self.stats['price_validation_failures'] += 1

            cleaned = DataCleaner.clean_price_data(standardized)
            if cleaned is None or cleaned.empty:
                return {'success': False, 'error': 'Data cleaning failed'}

            if timeframe == '4h':
                cleaned = self._resample_to_4h(cleaned)
                if cleaned is None or cleaned.empty:
                    return {'success': False, 'error': '4H resampling failed'}

            storage_ready = self._prepare_data_for_storage(cleaned, ticker)
            if storage_ready is None or storage_ready.empty:
                return {'success': False, 'error': 'Storage preparation failed'}

            # Write to the DB for this timeframe
            self._db(timeframe).store_price_data(ticker, storage_ready, timeframe)

            return {
                'success': True,
                'records': len(storage_ready),
                'date_range': {
                    'start': storage_ready['Date'].min().strftime('%Y-%m-%d %H:%M:%S'),
                    'end': storage_ready['Date'].max().strftime('%Y-%m-%d %H:%M:%S')
                }
            }

        except Exception as e:
            logger.error(f"Error processing {ticker} ({timeframe}): {e}")
            return {'success': False, 'error': str(e)}

    def _process_technical_indicators(self, tickers: List[str], timeframes: List[str]) -> Dict[str, Any]:
        results = {'successful': [], 'failed': []}
        for ticker in tickers:
            for timeframe in timeframes:
                try:
                    db = self._db(timeframe)
                    price_data = db.get_price_data(ticker, timeframe)
                    if price_data.empty:
                        continue
                    indicators = TechnicalIndicators.calculate_all_indicators(price_data)
                    if indicators.empty:
                        continue
                    cleaned = DataCleaner.clean_technical_indicators(indicators)
                    if cleaned.empty:
                        continue
                    db.store_technical_indicators(ticker, cleaned, timeframe)
                    results['successful'].append({'ticker': ticker, 'timeframe': timeframe})
                except Exception as e:
                    logger.debug(f"Indicator error {ticker} {timeframe}: {e}")
                    results['failed'].append({'ticker': ticker, 'timeframe': timeframe, 'error': str(e)})
        return results

    def _process_candlestick_patterns(self, tickers: List[str], timeframes: List[str]) -> Dict[str, Any]:
        results = {'successful': [], 'failed': []}
        for ticker in tickers:
            for timeframe in timeframes:
                try:
                    db = self._db(timeframe)
                    price_data = db.get_price_data(ticker, timeframe)
                    if price_data.empty:
                        continue
                    patterns = CandlestickPatterns.detect_all_patterns(price_data)
                    if patterns.empty:
                        continue
                    db.store_candlestick_patterns(ticker, patterns, timeframe)
                    results['successful'].append({'ticker': ticker, 'timeframe': timeframe})
                except Exception as e:
                    logger.debug(f"Pattern error {ticker} {timeframe}: {e}")
                    results['failed'].append({'ticker': ticker, 'timeframe': timeframe, 'error': str(e)})
        return results

    def _process_market_sentiment(self) -> Dict[str, Any]:
        try:
            sentiment_data = self.sentiment_analyzer.get_market_sentiment()
            if not sentiment_data:
                return {'success': False, 'error': 'No sentiment data'}
            current_date = datetime.now().strftime('%Y-%m-%d')
            # store sentiment in a canonical DB, e.g., daily
            self._db("1d").store_market_sentiment(current_date, sentiment_data)
            return {'success': True, 'date': current_date,
                    'overall_sentiment': sentiment_data.get('overall_sentiment', 'Unknown')}
        except Exception as e:
            logger.error(f"Sentiment processing error: {e}")
            return {'success': False, 'error': str(e)}

    # ------------------ utilities ------------------

    def cleanup(self):
        try:
            self.db_router.close_all()
        except Exception:
            pass
