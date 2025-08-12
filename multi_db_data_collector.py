#!/usr/bin/env python3
"""
Multi-Database Data Collector
- Works with separate databases for each timeframe
- Updates trading_data_1d.db, trading_data_1h.db, trading_data_15m.db, etc.
- Handles parallel updates across multiple databases
- Ensures data consistency across timeframes
"""

import sys
import os
import pandas as pd
import numpy as np
import yfinance as yf
import sqlite3
import logging
import schedule
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import concurrent.futures
from threading import Lock

# Add project path
sys.path.append(str(Path(__file__).parent.parent / "src"))

# Import your existing modules
from data.storage.database import TradingDatabase
from data.storage.db_router import DatabaseRouter
from data.processors.technical_indicators import TechnicalIndicators
from data.processors.candlestick_patterns import CandlestickPatterns
from data.processors.market_sentiment import MarketSentimentAnalyzer


class MultiDatabaseDataCollector:
    """Data collector for multiple timeframe-specific databases"""

    def __init__(self,
                 db_root: str = "data/db",
                 ticker_file: str = "filtered_us_stocks_over_1usd.csv"):

        self.db_root = Path(db_root)
        self.db_root.mkdir(parents=True, exist_ok=True)
        self.ticker_file = Path(ticker_file)

        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)

        # Initialize database router
        self.db_router = DatabaseRouter(str(self.db_root))

        # Database file mapping
        self.db_files = {
            '1d': self.db_root / "trading_data_1d.db",
            '1wk': self.db_root / "trading_data_1wk.db",
            '1h': self.db_root / "trading_data_1h.db",
            '15m': self.db_root / "trading_data_15m.db",
            '5m': self.db_root / "trading_data_5m.db"
        }

        # Initialize processors
        self.sentiment_analyzer = MarketSentimentAnalyzer()

        # Configuration for each timeframe
        self.timeframe_config = {
            '1d': {
                'period': '5d',  # Get last 5 days
                'priority': 1,  # Highest priority
                'update_frequency': 'daily',
                'batch_size': 100,  # Larger batches for daily
                'max_workers': 6
            },
            '1wk': {
                'period': '2mo',  # Get last 2 months
                'priority': 2,
                'update_frequency': 'weekly',
                'batch_size': 150,
                'max_workers': 6
            },
            '1h': {
                'period': '7d',  # Get last 7 days
                'priority': 3,
                'update_frequency': 'daily',
                'batch_size': 50,  # Smaller batches for intraday
                'max_workers': 4
            },
            '15m': {
                'period': '3d',  # Get last 3 days
                'priority': 4,
                'update_frequency': 'daily',
                'batch_size': 30,
                'max_workers': 3
            },
            '5m': {
                'period': '2d',  # Get last 2 days
                'priority': 5,
                'update_frequency': 'daily',
                'batch_size': 20,  # Smallest batches (rate limiting)
                'max_workers': 2
            }
        }

        # Track statistics per database
        self.stats_per_db = {}
        for tf in self.timeframe_config.keys():
            self.stats_per_db[tf] = {
                'last_update': None,
                'successful_updates': 0,
                'failed_updates': 0,
                'total_records': 0
            }

        self.logger.info(f"📚 Multi-Database Data Collector initialized")
        self.logger.info(f"   Database files: {list(self.db_files.keys())}")

    def _setup_logging(self):
        """Setup logging for multi-database operations"""

        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        from logging.handlers import RotatingFileHandler

        # Main data collector log
        main_handler = RotatingFileHandler(
            log_dir / "multi_db_collector.log",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=3
        )
        main_handler.setLevel(logging.INFO)

        # Per-timeframe logs
        self.timeframe_loggers = {}
        for tf in self.timeframe_config.keys():
            tf_handler = RotatingFileHandler(
                log_dir / f"data_collection_{tf}.log",
                maxBytes=5 * 1024 * 1024,  # 5MB
                backupCount=2
            )
            tf_handler.setLevel(logging.INFO)

            tf_logger = logging.getLogger(f"collector_{tf}")
            tf_logger.addHandler(tf_handler)
            self.timeframe_loggers[tf] = tf_logger

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        main_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # Configure main logger
        main_logger = logging.getLogger(__name__)
        main_logger.addHandler(main_handler)
        main_logger.addHandler(console_handler)

    def get_ticker_list(self) -> List[str]:
        """Get comprehensive ticker list from all databases or file"""

        tickers = set()

        # Try to load from ticker file first
        if self.ticker_file.exists():
            try:
                df = pd.read_csv(self.ticker_file)
                if 'Ticker' in df.columns:
                    file_tickers = df['Ticker'].dropna().astype(str).str.strip().str.upper().unique()
                    tickers.update([t for t in file_tickers if t and len(t) <= 5 and t != 'NAN'])
                    self.logger.info(f"📋 Loaded {len(tickers)} tickers from {self.ticker_file}")
            except Exception as e:
                self.logger.warning(f"Error reading ticker file: {e}")

        # Also get tickers from existing databases
        for timeframe, db_file in self.db_files.items():
            if db_file.exists():
                try:
                    db = self.db_router.get(timeframe)
                    db_tickers = db.get_available_tickers(timeframe)
                    tickers.update(db_tickers)
                    self.logger.info(f"📊 Added {len(db_tickers)} existing tickers from {timeframe} database")
                except Exception as e:
                    self.logger.warning(f"Error reading tickers from {timeframe} database: {e}")

        ticker_list = sorted(list(tickers))

        if not ticker_list:
            # Ultimate fallback
            ticker_list = [
                'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'V', 'JNJ',
                'WMT', 'PG', 'UNH', 'DIS', 'HD', 'MA', 'BAC', 'ADBE', 'CRM', 'NFLX',
                'PYPL', 'INTC', 'VZ', 'KO', 'PFE', 'T', 'XOM', 'CVX', 'ABBV', 'MRK'
            ]
            self.logger.warning(f"Using fallback ticker list: {len(ticker_list)} tickers")

        self.logger.info(f"📋 Total unique tickers to process: {len(ticker_list)}")
        return ticker_list

    def update_timeframe_database(self, timeframe: str, tickers: List[str]) -> Dict:
        """Update a specific timeframe database"""

        tf_logger = self.timeframe_loggers.get(timeframe, self.logger)
        tf_config = self.timeframe_config[timeframe]

        tf_logger.info(f"🔄 Updating {timeframe} database with {len(tickers)} tickers...")

        start_time = datetime.now()
        successful = 0
        failed = 0
        total_records = 0

        # Get database connection
        db = self.db_router.get(timeframe)

        # Process tickers in batches
        batch_size = tf_config['batch_size']
        max_workers = tf_config['max_workers']

        for i in range(0, len(tickers), batch_size):
            batch = tickers[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(tickers) + batch_size - 1) // batch_size

            tf_logger.info(f"📦 {timeframe} batch {batch_num}/{total_batches}: {len(batch)} tickers")

            # Process batch with parallel execution
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_ticker = {
                    executor.submit(self._update_single_ticker, ticker, timeframe, tf_config): ticker
                    for ticker in batch
                }

                for future in concurrent.futures.as_completed(future_to_ticker):
                    ticker = future_to_ticker[future]
                    try:
                        result = future.result()

                        if result['success']:
                            successful += 1
                            total_records += result.get('records', 0)
                            tf_logger.debug(f"✅ {ticker}: {result.get('records', 0)} records")
                        else:
                            failed += 1
                            tf_logger.warning(f"❌ {ticker}: {result.get('error', 'Unknown error')}")

                    except Exception as e:
                        failed += 1
                        tf_logger.error(f"❌ {ticker}: {e}")

            # Progress update
            progress = ((i + len(batch)) / len(tickers)) * 100
            tf_logger.info(f"📈 {timeframe} progress: {progress:.1f}% ({successful} successful, {failed} failed)")

        # Update statistics
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        self.stats_per_db[timeframe].update({
            'last_update': end_time.isoformat(),
            'successful_updates': successful,
            'failed_updates': failed,
            'total_records': total_records
        })

        result = {
            'timeframe': timeframe,
            'status': 'completed',
            'duration_seconds': duration,
            'statistics': {
                'total_tickers': len(tickers),
                'successful_tickers': successful,
                'failed_tickers': failed,
                'success_rate': (successful / len(tickers)) * 100 if tickers else 0,
                'total_records': total_records,
                'records_per_second': total_records / duration if duration > 0 else 0
            }
        }

        tf_logger.info(f"✅ {timeframe} database updated: {successful}/{len(tickers)} tickers ({duration:.1f}s)")

        return result

    def _update_single_ticker(self, ticker: str, timeframe: str, config: Dict) -> Dict:
        """Update single ticker for specific timeframe"""

        try:
            # Download data
            data = yf.download(
                ticker,
                period=config['period'],
                interval=timeframe,
                auto_adjust=False,
                progress=False,
                threads=False
            )

            if data is None or data.empty:
                return {'success': False, 'error': 'No data returned'}

            # Clean data
            data = self._clean_data(data, ticker, timeframe)

            if data.empty:
                return {'success': False, 'error': 'Data cleaning failed'}

            # Get database connection
            db = self.db_router.get(timeframe)

            # Store price data
            db.store_price_data(ticker, data, timeframe)

            # Generate and store technical indicators
            try:
                indicators = TechnicalIndicators.calculate_all_indicators(data)
                if not indicators.empty:
                    db.store_technical_indicators(ticker, indicators, timeframe)
            except Exception as e:
                self.logger.warning(f"Indicator generation failed for {ticker} {timeframe}: {e}")

            # Generate and store candlestick patterns
            try:
                patterns = CandlestickPatterns.detect_all_patterns(data)
                if not patterns.empty:
                    db.store_candlestick_patterns(ticker, patterns, timeframe)
            except Exception as e:
                self.logger.warning(f"Pattern generation failed for {ticker} {timeframe}: {e}")

            return {'success': True, 'records': len(data)}

        except Exception as e:
            return {'success': False, 'error': str(e)}

    def _clean_data(self, df: pd.DataFrame, ticker: str, timeframe: str) -> pd.DataFrame:
        """Clean downloaded data for database storage"""

        if df is None or df.empty:
            return pd.DataFrame()

        cleaned = df.copy()

        # Handle MultiIndex columns
        if isinstance(cleaned.columns, pd.MultiIndex):
            cleaned.columns = [col[1] if isinstance(col, tuple) else col for col in cleaned.columns]

        # Standardize column names
        column_mapping = {
            'Adj Close': 'Close',
            'adj close': 'Close',
            'open': 'Open',
            'high': 'High',
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        }
        cleaned = cleaned.rename(columns=column_mapping)

        # Ensure required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in cleaned.columns]

        if missing_cols:
            self.logger.warning(f"{ticker} {timeframe}: Missing columns {missing_cols}")
            return pd.DataFrame()

        # Convert to numeric
        for col in required_cols:
            cleaned[col] = pd.to_numeric(cleaned[col], errors='coerce')

        # Remove invalid data
        cleaned = cleaned.dropna(subset=['Open', 'High', 'Low', 'Close'])

        # Validate price relationships
        invalid_prices = (
                (cleaned['High'] < cleaned['Low']) |
                (cleaned['High'] < cleaned['Open']) |
                (cleaned['High'] < cleaned['Close']) |
                (cleaned['Low'] > cleaned['Open']) |
                (cleaned['Low'] > cleaned['Close']) |
                (cleaned['Close'] <= 0)
        )

        if invalid_prices.any():
            self.logger.warning(f"{ticker} {timeframe}: Removing {invalid_prices.sum()} invalid price rows")
            cleaned = cleaned[~invalid_prices]

        # Add timestamp column for database
        cleaned = cleaned.reset_index()
        if 'Date' in cleaned.columns:
            cleaned['timestamp'] = pd.to_datetime(cleaned['Date']).dt.strftime('%Y-%m-%d %H:%M:%S')

        return cleaned

    def run_full_data_collection(self) -> Dict:
        """Run data collection for all timeframes and databases"""

        start_time = datetime.now()
        self.logger.info(f"🚀 Starting multi-database collection at {start_time}")

        # Get ticker list
        tickers = self.get_ticker_list()

        if not tickers:
            self.logger.error("❌ No tickers to process!")
            return {'status': 'failed', 'error': 'No tickers available'}

        # Backup databases before updates
        self._backup_all_databases()

        # Process each timeframe database
        timeframe_results = {}
        overall_success = True

        # Sort timeframes by priority
        sorted_timeframes = sorted(
            self.timeframe_config.items(),
            key=lambda x: x[1]['priority']
        )

        for timeframe, config in sorted_timeframes:
            self.logger.info(f"\n📊 Processing {timeframe} database...")

            try:
                # Update this timeframe's database
                result = self.update_timeframe_database(timeframe, tickers)
                timeframe_results[timeframe] = result

                # Check success rate
                success_rate = result['statistics']['success_rate']
                if success_rate < 70:  # Threshold for acceptable success rate
                    self.logger.warning(f"⚠️ Low success rate for {timeframe}: {success_rate:.1f}%")

                # Brief pause between timeframes to respect rate limits
                time.sleep(10)

            except Exception as e:
                self.logger.error(f"❌ Failed to update {timeframe} database: {e}")
                timeframe_results[timeframe] = {
                    'status': 'failed',
                    'error': str(e),
                    'statistics': {'success_rate': 0}
                }
                overall_success = False

        # Update market sentiment (store in daily database)
        try:
            self._update_market_sentiment()
        except Exception as e:
            self.logger.warning(f"⚠️ Market sentiment update failed: {e}")

        # Calculate overall statistics
        end_time = datetime.now()
        total_duration = (end_time - start_time).total_seconds()

        # Aggregate results
        total_successful = sum(
            r['statistics']['successful_tickers'] for r in timeframe_results.values() if 'statistics' in r)
        total_failed = sum(r['statistics']['failed_tickers'] for r in timeframe_results.values() if 'statistics' in r)
        total_records = sum(r['statistics']['total_records'] for r in timeframe_results.values() if 'statistics' in r)

        overall_result = {
            'status': 'completed' if overall_success else 'completed_with_errors',
            'start_time': start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'total_duration_seconds': total_duration,
            'timeframe_results': timeframe_results,
            'overall_statistics': {
                'total_tickers_processed': len(tickers),
                'total_successful_updates': total_successful,
                'total_failed_updates': total_failed,
                'total_records_updated': total_records,
                'databases_updated': len([r for r in timeframe_results.values() if r.get('status') == 'completed']),
                'overall_success_rate': (total_successful / (len(tickers) * len(self.timeframe_config))) * 100
            }
        }

        self.logger.info(f"✅ Multi-database collection completed in {total_duration:.1f} seconds")
        self.logger.info(f"📊 Overall statistics:")
        self.logger.info(
            f"   • Databases updated: {overall_result['overall_statistics']['databases_updated']}/{len(self.timeframe_config)}")
        self.logger.info(f"   • Total records: {total_records:,}")
        self.logger.info(
            f"   • Overall success rate: {overall_result['overall_statistics']['overall_success_rate']:.1f}%")

        # Save collection report
        self._save_collection_report(overall_result)

        return overall_result

    def _backup_all_databases(self):
        """Backup all database files before updates"""

        self.logger.info("💾 Backing up all databases...")

        backup_dir = Path("backups/databases")
        backup_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M')

        import shutil

        for timeframe, db_file in self.db_files.items():
            if db_file.exists():
                try:
                    backup_file = backup_dir / f"trading_data_{timeframe}_{timestamp}.db"
                    shutil.copy2(db_file, backup_file)
                    self.logger.info(f"💾 Backed up {timeframe} database")
                except Exception as e:
                    self.logger.warning(f"⚠️ Backup failed for {timeframe}: {e}")

    def _update_market_sentiment(self):
        """Update market sentiment in daily database"""

        try:
            self.logger.info("📈 Updating market sentiment...")

            sentiment_data = self.sentiment_analyzer.get_market_sentiment()
            today = datetime.now().strftime('%Y-%m-%d')

            # Store in daily database
            daily_db = self.db_router.get('1d')
            daily_db.store_market_sentiment(today, sentiment_data)

            self.logger.info("✅ Market sentiment updated in daily database")

        except Exception as e:
            self.logger.error(f"❌ Market sentiment update failed: {e}")

    def check_database_health(self) -> Dict:
        """Check health of all timeframe databases"""

        health_report = {
            'timestamp': datetime.now().isoformat(),
            'overall_status': 'healthy',
            'databases': {},
            'issues': []
        }

        for timeframe, db_file in self.db_files.items():
            db_health = {
                'exists': db_file.exists(),
                'size_mb': 0,
                'latest_data': None,
                'ticker_count': 0,
                'record_count': 0,
                'status': 'unknown'
            }

            if db_file.exists():
                try:
                    # Database size
                    db_health['size_mb'] = round(db_file.stat().st_size / (1024 * 1024), 1)

                    # Check data recency and content
                    with sqlite3.connect(db_file) as conn:
                        # Latest data
                        latest_query = "SELECT MAX(timestamp) FROM price_data"
                        latest_result = conn.execute(latest_query).fetchone()
                        db_health['latest_data'] = latest_result[0] if latest_result[0] else None

                        # Ticker count
                        ticker_query = "SELECT COUNT(DISTINCT ticker) FROM price_data"
                        ticker_result = conn.execute(ticker_query).fetchone()
                        db_health['ticker_count'] = ticker_result[0] if ticker_result else 0

                        # Record count
                        record_query = "SELECT COUNT(*) FROM price_data"
                        record_result = conn.execute(record_query).fetchone()
                        db_health['record_count'] = record_result[0] if record_result else 0

                    # Determine health status
                    if db_health['latest_data']:
                        latest_date = pd.to_datetime(db_health['latest_data'])
                        age_hours = (datetime.now() - latest_date).total_seconds() / 3600

                        if age_hours < 24:
                            db_health['status'] = 'fresh'
                        elif age_hours < 168:  # 1 week
                            db_health['status'] = 'stale'
                        else:
                            db_health['status'] = 'very_stale'
                    else:
                        db_health['status'] = 'empty'

                    # Check for issues
                    if db_health['ticker_count'] < 100:
                        health_report['issues'].append(f"{timeframe}: Only {db_health['ticker_count']} tickers")

                    if db_health['status'] in ['stale', 'very_stale', 'empty']:
                        health_report['issues'].append(f"{timeframe}: Data is {db_health['status']}")

                except Exception as e:
                    db_health['status'] = 'error'
                    db_health['error'] = str(e)
                    health_report['issues'].append(f"{timeframe}: Database error - {e}")
            else:
                db_health['status'] = 'missing'
                health_report['issues'].append(f"{timeframe}: Database file missing")

            health_report['databases'][timeframe] = db_health

        # Determine overall health
        if health_report['issues']:
            health_report['overall_status'] = 'issues_detected'

        healthy_dbs = sum(1 for db in health_report['databases'].values() if db['status'] in ['fresh', 'stale'])
        if healthy_dbs < len(self.db_files) * 0.8:  # Less than 80% healthy
            health_report['overall_status'] = 'degraded'

        return health_report

    def run_incremental_updates(self) -> Dict:
        """Run incremental updates only for stale databases"""

        self.logger.info("🔄 Running incremental updates...")

        # Check which databases need updates
        health = self.check_database_health()

        stale_timeframes = []
        for tf, db_info in health['databases'].items():
            if db_info['status'] in ['stale', 'very_stale', 'empty', 'missing']:
                stale_timeframes.append(tf)

        if not stale_timeframes:
            self.logger.info("✅ All databases are fresh. No updates needed.")
            return {'status': 'no_updates_needed'}

        self.logger.info(f"📊 Updating stale databases: {stale_timeframes}")

        # Get ticker list
        tickers = self.get_ticker_list()

        # Update only stale timeframes
        results = {}
        for timeframe in stale_timeframes:
            try:
                result = self.update_timeframe_database(timeframe, tickers)
                results[timeframe] = result
            except Exception as e:
                self.logger.error(f"❌ Incremental update failed for {timeframe}: {e}")
                results[timeframe] = {'status': 'failed', 'error': str(e)}

        return {
            'status': 'completed',
            'updated_timeframes': stale_timeframes,
            'results': results
        }

    def _save_collection_report(self, result: Dict):
        """Save collection report"""

        reports_dir = Path("reports/multi_db_collection")
        reports_dir.mkdir(parents=True, exist_ok=True)

        report_file = reports_dir / f"collection_{datetime.now().strftime('%Y%m%d_%H%M')}.json"

        with open(report_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)

        # Also save summary CSV
        summary_data = []
        for tf, result in result.get('timeframe_results', {}).items():
            if 'statistics' in result:
                stats = result['statistics']
                summary_data.append({
                    'Timeframe': tf,
                    'Status': result.get('status', 'unknown'),
                    'Tickers_Processed': stats.get('total_tickers', 0),
                    'Success_Rate': f"{stats.get('success_rate', 0):.1f}%",
                    'Records_Added': stats.get('total_records', 0),
                    'Duration_Seconds': result.get('duration_seconds', 0)
                })

        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            csv_file = reports_dir / f"collection_summary_{datetime.now().strftime('%Y%m%d')}.csv"
            summary_df.to_csv(csv_file, index=False)

    def get_database_info(self) -> Dict:
        """Get information about all databases"""

        info = {}

        for timeframe, db_file in self.db_files.items():
            if db_file.exists():
                try:
                    db = self.db_router.get(timeframe)
                    summary = db.get_data_summary()

                    info[timeframe] = {
                        'file_path': str(db_file),
                        'file_size_mb': round(db_file.stat().st_size / (1024 * 1024), 1),
                        'price_data_count': summary.get('price_data_count', 0),
                        'unique_tickers': summary.get('unique_tickers', 0),
                        'date_range': summary.get('date_range', {}),
                        'indicators_count': summary.get('technical_indicators_count', 0),
                        'patterns_count': summary.get('candlestick_patterns_count', 0)
                    }

                except Exception as e:
                    info[timeframe] = {'error': str(e)}
            else:
                info[timeframe] = {'status': 'file_not_found'}

        return info


def main():
    """Main function for multi-database data collector"""

    import argparse

    parser = argparse.ArgumentParser(description="Multi-Database Data Collector")
    parser.add_argument('--db-root', default='data/db', help='Root directory for database files')
    parser.add_argument('--ticker-file', default='filtered_us_stocks_over_1usd.csv', help='Ticker file')
    parser.add_argument('--run-once', action='store_true', help='Run collection once')
    parser.add_argument('--incremental', action='store_true', help='Run incremental update')
    parser.add_argument('--health-check', action='store_true', help='Check database health')
    parser.add_argument('--info', action='store_true', help='Show database information')
    parser.add_argument('--timeframe', help='Update specific timeframe only')

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    try:
        # Initialize multi-database collector
        collector = MultiDatabaseDataCollector(args.db_root, args.ticker_file)

        if args.info:
            # Show database information
            info = collector.get_database_info()
            print(f"\n📚 Database Information:")
            print(f"{'Timeframe':<10} {'Size (MB)':<12} {'Tickers':<10} {'Records':<12} {'Latest Data'}")
            print("-" * 70)

            for tf, db_info in info.items():
                if 'error' in db_info:
                    print(f"{tf:<10} {'ERROR':<12} {'-':<10} {'-':<12} {db_info['error']}")
                elif 'status' in db_info:
                    print(f"{tf:<10} {'MISSING':<12} {'-':<10} {'-':<12} File not found")
                else:
                    latest = db_info.get('date_range', {}).get('end', 'Unknown')
                    print(f"{tf:<10} {db_info['file_size_mb']:<12} {db_info['unique_tickers']:<10} "
                          f"{db_info['price_data_count']:<12} {latest}")

        elif args.health_check:
            # Run health check
            health = collector.check_database_health()
            print(f"\n🔍 Database Health Report:")
            print(f"   Overall Status: {health['overall_status'].upper()}")

            for tf, db_info in health['databases'].items():
                status_emoji = {
                    'fresh': '🟢',
                    'stale': '🟡',
                    'very_stale': '🔴',
                    'empty': '⚫',
                    'missing': '❌',
                    'error': '💥'
                }.get(db_info['status'], '❓')

                print(f"   {tf:<6}: {status_emoji} {db_info['status']:<10} | "
                      f"{db_info['ticker_count']:>4} tickers | "
                      f"{db_info['size_mb']:>6.1f} MB")

            if health['issues']:
                print(f"\n⚠️ Issues Found:")
                for issue in health['issues']:
                    print(f"   • {issue}")

        elif args.incremental:
            # Run incremental update
            print(f"🔄 Running incremental updates...")
            result = collector.run_incremental_updates()

            if result['status'] == 'completed':
                print(f"✅ Incremental updates completed!")
                print(f"   Updated timeframes: {result['updated_timeframes']}")
            elif result['status'] == 'no_updates_needed':
                print(f"✅ All databases are fresh - no updates needed!")
            else:
                print(f"❌ Incremental updates failed")

        elif args.timeframe:
            # Update specific timeframe only
            timeframe = args.timeframe
            if timeframe not in collector.timeframe_config:
                print(f"❌ Unknown timeframe: {timeframe}")
                print(f"   Available: {list(collector.timeframe_config.keys())}")
                return

            print(f"📊 Updating {timeframe} database only...")
            tickers = collector.get_ticker_list()
            result = collector.update_timeframe_database(timeframe, tickers)

            if result['status'] == 'completed':
                stats = result['statistics']
                print(f"✅ {timeframe} database updated!")
                print(f"   Success Rate: {stats['success_rate']:.1f}%")
                print(f"   Records Added: {stats['total_records']:,}")
                print(f"   Duration: {result['duration_seconds']:.1f} seconds")
            else:
                print(f"❌ {timeframe} update failed: {result.get('error')}")

        elif args.run_once:
            # Run full collection once
            print(f"🚀 Running complete multi-database collection...")
            result = collector.run_full_data_collection()

            if result['status'] in ['completed', 'completed_with_errors']:
                stats = result['overall_statistics']
                print(f"\n✅ Multi-database collection completed!")
                print(f"   📊 Databases Updated: {stats['databases_updated']}/{len(collector.timeframe_config)}")
                print(f"   📈 Overall Success Rate: {stats['overall_success_rate']:.1f}%")
                print(f"   📝 Total Records: {stats['total_records_updated']:,}")
                print(f"   ⏱️  Total Duration: {result['total_duration_seconds']:.1f} seconds")

                print(f"\n📊 Per-Timeframe Results:")
                for tf, tf_result in result['timeframe_results'].items():
                    if 'statistics' in tf_result:
                        tf_stats = tf_result['statistics']
                        print(f"   {tf:<6}: {tf_stats['success_rate']:>5.1f}% | "
                              f"{tf_stats['total_records']:>8,} records | "
                              f"{tf_result.get('duration_seconds', 0):>6.1f}s")
            else:
                print(f"❌ Collection failed: {result.get('error')}")

        else:
            # Show usage and database status
            print(f"📚 Multi-Database Data Collector")
            print(f"")
            print(f"Your database structure:")
            for tf, db_file in collector.db_files.items():
                exists = "✅" if db_file.exists() else "❌"
                print(f"  {exists} {tf:<6}: {db_file}")
            print(f"")
            print(f"Usage:")
            print(f"  --run-once      Update all databases")
            print(f"  --incremental   Update only stale databases")
            print(f"  --timeframe 1d  Update specific timeframe only")
            print(f"  --health-check  Check all database health")
            print(f"  --info          Show detailed database info")
            print(f"")
            print(f"Examples:")
            print(f"  python multi_db_data_collector.py --run-once")
            print(f"  python multi_db_data_collector.py --timeframe 1d")
            print(f"  python multi_db_data_collector.py --health-check")

    except KeyboardInterrupt:
        print(f"\n🛑 Data collector stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        logging.error(f"Data collector error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()