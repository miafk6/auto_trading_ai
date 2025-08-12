#!/usr/bin/env python3
"""
Enhanced Feature Preparation Pipeline for Production-Scale Trading System

Key Enhancements for 2000+ Tickers:
------------------------------------
1) Multi-processing ticker-level feature generation
2) Incremental feature computation (only new data)
3) Cross-sectional features (relative strength, sector analysis)
4) Feature versioning and caching
5) Memory-efficient processing with chunking
6) Advanced feature engineering for buy/sell prediction
7) Rolling window management for incremental updates
"""

import sys
import re
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Set
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import traceback
import multiprocessing
from functools import partial
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
import sqlite3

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


class ProductionFeaturePipeline:
    """Production-ready feature pipeline for 2000+ tickers with incremental processing"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.log = logging.getLogger(__name__)

        # Feature cache directory
        self.feature_cache = Path(config.get('feature_cache_dir', 'data/feature_cache'))
        self.feature_cache.mkdir(parents=True, exist_ok=True)

        # Output directories
        self.output_root = Path(config.get('output_dir', 'data/features'))
        self.output_root.mkdir(parents=True, exist_ok=True)

        # Processing settings
        self.max_workers = config.get('max_workers', min(32, multiprocessing.cpu_count()))
        self.chunk_size = config.get('chunk_size', 50)  # tickers per chunk
        self.lookback_days = config.get('lookback_days', 252)  # 1 year for features

        # Feature versioning
        self.feature_version = config.get('feature_version', datetime.now().strftime('%Y%m%d'))

        # Initialize processors
        self.preprocessor = DataPreprocessor()
        self.engineer = AdvancedFeatureEngineer()
        self.labeler = LabelCreator()

        self.stats = {
            'total_tickers': 0,
            'processed_tickers': 0,
            'failed_tickers': 0,
            'features_generated': 0,
            'processing_time': 0,
            'errors': []
        }

    def run_incremental_features(self, db_paths: List[Path],
                                 since_date: Optional[str] = None,
                                 tickers: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run incremental feature generation for all timeframes"""

        start_time = datetime.now()
        self.log.info(f"Starting incremental feature generation (version: {self.feature_version})")

        # Determine date range for incremental processing
        if since_date is None:
            since_date = self._get_last_feature_date()

        self.log.info(f"Processing features since: {since_date}")

        # Process each timeframe database
        all_results = {}
        for db_path in db_paths:
            tf = self._infer_timeframe_from_name(db_path.name)
            if not tf:
                self.log.warning(f"Could not infer timeframe from {db_path.name}")
                continue

            self.log.info(f"Processing timeframe: {tf}")
            tf_results = self._process_timeframe_incremental(
                db_path, tf, since_date, tickers
            )
            all_results[tf] = tf_results

        # Generate cross-sectional features
        if len(all_results) > 0:
            self._generate_cross_sectional_features(all_results, since_date)

        # Update feature metadata
        self._update_feature_metadata(all_results)

        processing_time = (datetime.now() - start_time).total_seconds()
        self.stats['processing_time'] = processing_time

        self.log.info(f"Feature generation completed in {processing_time:.2f} seconds")
        return {
            'status': 'completed',
            'version': self.feature_version,
            'stats': self.stats,
            'results_by_timeframe': all_results
        }

    def _process_timeframe_incremental(self, db_path: Path, timeframe: str,
                                       since_date: str, tickers: Optional[List[str]]) -> Dict[str, Any]:
        """Process all tickers for a single timeframe incrementally"""

        # Get available tickers
        with TradingDatabase(str(db_path)) as db:
            available_tickers = db.get_available_tickers(timeframe)
            if tickers:
                available_tickers = [t for t in available_tickers if t in tickers]

        if not available_tickers:
            self.log.warning(f"No tickers found for {timeframe}")
            return {'processed': 0, 'failed': 0}

        self.log.info(f"Processing {len(available_tickers)} tickers for {timeframe}")
        self.stats['total_tickers'] += len(available_tickers)

        # Create ticker chunks for parallel processing
        ticker_chunks = self._chunk_tickers(available_tickers, self.chunk_size)

        # Process chunks in parallel
        results = {'processed': 0, 'failed': 0, 'errors': []}

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all chunks
            future_to_chunk = {
                executor.submit(
                    process_ticker_chunk,
                    chunk, str(db_path), timeframe, since_date,
                    self.lookback_days, str(self.output_root),
                    self.feature_version
                ): chunk for chunk in ticker_chunks
            }

            # Collect results
            for future in as_completed(future_to_chunk):
                chunk = future_to_chunk[future]
                try:
                    chunk_result = future.result()
                    results['processed'] += chunk_result['processed']
                    results['failed'] += chunk_result['failed']
                    results['errors'].extend(chunk_result['errors'])

                    self.log.info(f"Chunk completed: {chunk_result['processed']} processed, "
                                  f"{chunk_result['failed']} failed")
                except Exception as e:
                    self.log.error(f"Chunk {chunk[:3]}... failed: {e}")
                    results['failed'] += len(chunk)
                    results['errors'].append(f"Chunk {chunk[:3]}: {str(e)}")

        self.stats['processed_tickers'] += results['processed']
        self.stats['failed_tickers'] += results['failed']
        self.stats['errors'].extend(results['errors'])

        return results

    def _generate_cross_sectional_features(self, tf_results: Dict[str, Any], since_date: str):
        """Generate universe-wide cross-sectional features"""
        self.log.info("Generating cross-sectional features")

        try:
            # Load all processed features for cross-sectional analysis
            daily_features = self._load_features_for_cross_sectional('1d', since_date)
            if daily_features.empty:
                self.log.warning("No daily features found for cross-sectional analysis")
                return

            # Generate relative strength features
            cross_features = self._calculate_cross_sectional_features(daily_features)

            # Save cross-sectional features
            cs_output_dir = self.output_root / 'cross_sectional' / self.feature_version
            cs_output_dir.mkdir(parents=True, exist_ok=True)

            cross_features.to_parquet(cs_output_dir / f'cross_sectional_{since_date}.parquet')

            self.log.info(f"Cross-sectional features saved: {len(cross_features)} rows")

        except Exception as e:
            self.log.error(f"Cross-sectional feature generation failed: {e}")
            self.stats['errors'].append(f"Cross-sectional: {str(e)}")

    def _calculate_cross_sectional_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate universe-relative features for each date"""

        cross_features = []

        # Group by date for cross-sectional analysis
        for date, date_group in df.groupby('date'):
            if len(date_group) < 50:  # Need minimum universe size
                continue

            date_features = date_group.copy()

            # Feature columns (excluding metadata)
            feature_cols = [col for col in date_features.columns
                            if col not in ['ticker', 'date', 'timestamp', 'timeframe']]

            # Calculate z-scores (relative strength)
            for col in feature_cols:
                if date_features[col].std() > 0:  # Avoid division by zero
                    date_features[f'{col}_zscore'] = (
                                                             date_features[col] - date_features[col].mean()
                                                     ) / date_features[col].std()

                    # Percentile ranks
                    date_features[f'{col}_rank'] = date_features[col].rank(pct=True)

            # Sector/Industry relative features (if available)
            if 'sector' in date_features.columns:
                for sector, sector_group in date_features.groupby('sector'):
                    if len(sector_group) > 5:  # Minimum sector size
                        sector_mask = date_features['sector'] == sector
                        for col in ['close', 'volume', 'rsi']:
                            if col in date_features.columns:
                                sector_mean = sector_group[col].mean()
                                date_features.loc[sector_mask, f'{col}_sector_rel'] = (
                                        date_features.loc[sector_mask, col] / sector_mean - 1
                                )

            cross_features.append(date_features)

        if cross_features:
            return pd.concat(cross_features, ignore_index=True)
        else:
            return pd.DataFrame()

    def _load_features_for_cross_sectional(self, timeframe: str, since_date: str) -> pd.DataFrame:
        """Load features from all tickers for cross-sectional analysis"""

        feature_dir = self.output_root / timeframe / self.feature_version
        if not feature_dir.exists():
            return pd.DataFrame()

        # Load all ticker feature files
        all_features = []
        for feature_file in feature_dir.glob('*_features.parquet'):
            try:
                df = pd.read_parquet(feature_file)
                # Filter by date if needed
                if since_date and 'timestamp' in df.columns:
                    df = df[df['timestamp'] >= since_date]
                if not df.empty:
                    df['date'] = pd.to_datetime(df['timestamp']).dt.date
                    all_features.append(df)
            except Exception as e:
                self.log.warning(f"Could not load {feature_file}: {e}")

        if all_features:
            return pd.concat(all_features, ignore_index=True)
        else:
            return pd.DataFrame()

    def _get_last_feature_date(self) -> str:
        """Get the most recent date for which features were generated"""

        try:
            metadata_file = self.feature_cache / 'feature_metadata.json'
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    return metadata.get('last_feature_date', '2020-01-01')
        except Exception:
            pass

        # Default to 30 days ago if no metadata
        return (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')

    def _update_feature_metadata(self, results: Dict[str, Any]):
        """Update feature generation metadata"""

        metadata = {
            'last_feature_date': datetime.now().strftime('%Y-%m-%d'),
            'feature_version': self.feature_version,
            'last_update': datetime.now().isoformat(),
            'stats': self.stats,
            'timeframes': list(results.keys())
        }

        metadata_file = self.feature_cache / 'feature_metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

    def _chunk_tickers(self, tickers: List[str], chunk_size: int) -> List[List[str]]:
        """Split tickers into chunks for parallel processing"""
        return [tickers[i:i + chunk_size] for i in range(0, len(tickers), chunk_size)]

    def _infer_timeframe_from_name(self, name: str) -> Optional[str]:
        """Infer timeframe from database filename"""
        _ALIAS = {
            "1d": "1d", "daily": "1d", "day": "1d",
            "1h": "1h", "hour": "1h", "hourly": "1h",
            "4h": "4h", "5m": "5m", "15m": "15m", "1m": "1m"
        }

        name_lower = name.lower()
        for pattern, tf in _ALIAS.items():
            if pattern in name_lower:
                return tf
        return None


def process_ticker_chunk(tickers: List[str], db_path: str, timeframe: str,
                         since_date: str, lookback_days: int,
                         output_root: str, feature_version: str) -> Dict[str, Any]:
    """Process a chunk of tickers - runs in separate process"""

    logger = logging.getLogger(f'chunk_{tickers[0]}')
    results = {'processed': 0, 'failed': 0, 'errors': []}

    try:
        # Initialize processors in worker process
        preprocessor = DataPreprocessor()
        engineer = AdvancedFeatureEngineer()
        labeler = LabelCreator()

        # Create output directory
        output_dir = Path(output_root) / timeframe / feature_version
        output_dir.mkdir(parents=True, exist_ok=True)

        # Process each ticker
        with TradingDatabase(db_path) as db:
            for ticker in tickers:
                try:
                    # Load data with lookback for rolling features
                    end_date = datetime.now()
                    start_date = end_date - timedelta(days=lookback_days)

                    # Get price data
                    price_data = db.get_price_data(
                        ticker, timeframe,
                        start_date=start_date.strftime('%Y-%m-%d'),
                        end_date=end_date.strftime('%Y-%m-%d')
                    )

                    if price_data is None or price_data.empty:
                        logger.warning(f"No price data for {ticker}")
                        results['failed'] += 1
                        continue

                    # Normalize data
                    normalized_data = normalize_price_data(price_data, ticker, timeframe)

                    # Get technical indicators
                    try:
                        indicators = db.get_technical_indicators(ticker, timeframe)
                        if indicators is not None and not indicators.empty:
                            indicators = normalize_indicators(indicators, ticker, timeframe)
                            # Merge with price data
                            normalized_data = normalized_data.merge(
                                indicators,
                                on=['ticker', 'timeframe', 'timestamp'],
                                how='left'
                            )
                    except Exception as e:
                        logger.warning(f"Could not load indicators for {ticker}: {e}")

                    # Process through pipeline
                    data_by_tf = {timeframe: normalized_data}

                    # Preprocess
                    preprocessed = preprocessor.preprocess_pipeline(data_by_tf)
                    if not preprocessed:
                        preprocessed = data_by_tf

                    # Engineer features
                    engineered = engineer.create_advanced_features(preprocessed)
                    if not engineered:
                        engineered = preprocessed

                    # Create labels
                    labeled = labeler.create_labels(engineered)
                    if not labeled:
                        labeled = engineered

                    # Filter to recent data only (for incremental processing)
                    final_data = labeled[timeframe]
                    if since_date:
                        final_data = final_data[final_data['timestamp'] >= since_date]

                    if final_data.empty:
                        results['failed'] += 1
                        continue

                    # Save features
                    output_file = output_dir / f'{ticker}_features.parquet'
                    final_data.to_parquet(output_file, index=False)

                    results['processed'] += 1

                except Exception as e:
                    logger.error(f"Failed to process {ticker}: {e}")
                    results['failed'] += 1
                    results['errors'].append(f"{ticker}: {str(e)}")

    except Exception as e:
        logger.error(f"Chunk processing failed: {e}")
        results['failed'] += len(tickers)
        results['errors'].append(f"Chunk error: {str(e)}")

    return results


def normalize_price_data(df: pd.DataFrame, ticker: str, timeframe: str) -> pd.DataFrame:
    """Normalize price data to standard format"""
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    # Rename columns to standard format
    column_mapping = {
        'Date': 'timestamp',
        'Open': 'open', 'High': 'high', 'Low': 'low',
        'Close': 'close', 'Volume': 'volume'
    }

    df = df.rename(columns=column_mapping)

    # Add metadata
    df['ticker'] = ticker
    df['timeframe'] = timeframe

    # Convert timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')

    # Ensure numeric types
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove invalid rows
    df = df.dropna(subset=['open', 'high', 'low', 'close'])

    return df.sort_values('timestamp').reset_index(drop=True)


def normalize_indicators(df: pd.DataFrame, ticker: str, timeframe: str) -> pd.DataFrame:
    """Normalize technical indicators to standard format"""
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    # Rename date column
    if 'Date' in df.columns:
        df['timestamp'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d %H:%M:%S')

    # Add metadata
    df['ticker'] = ticker
    df['timeframe'] = timeframe

    # Convert numeric columns
    for col in df.columns:
        if col not in ['ticker', 'timeframe', 'timestamp', 'Date']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


def setup_logging():
    """Setup logging configuration"""
    Path("logs").mkdir(exist_ok=True)

    # Create formatters
    detailed_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    simple_formatter = logging.Formatter("%(levelname)s - %(message)s")

    # File handler
    file_handler = logging.FileHandler("logs/production_features.log", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(detailed_formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)

    # Configure root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def main():
    parser = argparse.ArgumentParser(
        description="Production Feature Generation for Large-Scale Trading System"
    )

    # Data source
    parser.add_argument("--db-root", required=True,
                        help="Root directory containing timeframe databases")
    parser.add_argument("--db-glob", nargs="+", default=["trading_data_*.db"],
                        help="Database file patterns to process")

    # Processing options
    parser.add_argument("--since-date",
                        help="Process features since date (YYYY-MM-DD). If not specified, uses last run date")
    parser.add_argument("--tickers", nargs="+",
                        help="Specific tickers to process (default: all available)")
    parser.add_argument("--max-workers", type=int, default=min(32, multiprocessing.cpu_count()),
                        help="Maximum number of parallel workers")
    parser.add_argument("--chunk-size", type=int, default=50,
                        help="Number of tickers per processing chunk")

    # Output options
    parser.add_argument("--output-dir", default="data/features",
                        help="Output directory for processed features")
    parser.add_argument("--feature-cache", default="data/feature_cache",
                        help="Directory for feature caching and metadata")
    parser.add_argument("--feature-version",
                        default=datetime.now().strftime('%Y%m%d'),
                        help="Feature version identifier")

    # Advanced options
    parser.add_argument("--lookback-days", type=int, default=252,
                        help="Number of historical days to load for feature calculation")

    args = parser.parse_args()

    # Setup logging
    logger = setup_logging()
    logger.info("Starting production feature generation pipeline")

    # Validate inputs
    db_root = Path(args.db_root)
    if not db_root.exists():
        logger.error(f"Database root directory does not exist: {db_root}")
        return 1

    # Find database files
    db_files = []
    for pattern in args.db_glob:
        db_files.extend(db_root.glob(pattern))

    if not db_files:
        logger.error(f"No database files found matching patterns: {args.db_glob}")
        return 1

    logger.info(f"Found {len(db_files)} database files to process")

    # Create pipeline configuration
    config = {
        'output_dir': args.output_dir,
        'feature_cache_dir': args.feature_cache,
        'feature_version': args.feature_version,
        'max_workers': args.max_workers,
        'chunk_size': args.chunk_size,
        'lookback_days': args.lookback_days
    }

    # Initialize and run pipeline
    pipeline = ProductionFeaturePipeline(config)

    try:
        results = pipeline.run_incremental_features(
            db_paths=db_files,
            since_date=args.since_date,
            tickers=args.tickers
        )

        # Log final results
        logger.info("=" * 60)
        logger.info("FEATURE GENERATION COMPLETED")
        logger.info("=" * 60)
        logger.info(f"Status: {results['status']}")
        logger.info(f"Version: {results['version']}")
        logger.info(f"Total tickers: {results['stats']['total_tickers']}")
        logger.info(f"Processed: {results['stats']['processed_tickers']}")
        logger.info(f"Failed: {results['stats']['failed_tickers']}")
        logger.info(f"Processing time: {results['stats']['processing_time']:.2f}s")

        if results['stats']['errors']:
            logger.warning(f"Encountered {len(results['stats']['errors'])} errors")
            for error in results['stats']['errors'][:5]:  # Show first 5 errors
                logger.warning(f"  - {error}")

        return 0 if results['stats']['processed_tickers'] > 0 else 1

    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())