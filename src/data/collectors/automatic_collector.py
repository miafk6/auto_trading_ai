#!/usr/bin/env python3
"""
Automated Data Collection System
- Downloads fresh market data daily
- Updates database with latest prices and indicators
- Handles multiple timeframes (1d, 1wk, 1h, 15m, 5m)
- Manages data quality and error handling
- Runs as scheduled service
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
from data.processors.technical_indicators import TechnicalIndicators
from data.processors.candlestick_patterns import CandlestickPatterns
from data.processors.market_sentiment import MarketSentimentAnalyzer


class AutomatedDataCollector:
    """Automated system to keep database updated with fresh market data"""

    def __init__(self, db_path: str = "data/trading_data.db", ticker_file: str = "filtered_us_stocks_over_1usd.csv"):

        self.db_path = Path(db_path)
        self.ticker_file = Path(ticker_file)

        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)

        # Initialize database connection
        self.db = TradingDatabase(str(self.db_path))

        # Initialize processors
        self.sentiment_analyzer = MarketSentimentAnalyzer()

        # Data collection configuration
        self.config = {
            'timeframes': {
                '1d': {'period': '5d', 'priority': 1},  # Daily - get last 5 days
                '1wk': {'period': '1mo', 'priority': 2},  # Weekly - get last month
                '1h': {'period': '5d', 'priority': 3},  # Hourly - get last 5 days
                '15m': {'period': '2d', 'priority': 4},  # 15min - get last 2 days
                '5m': {'period': '1d', 'priority': 5}  # 5min - get last day only
            },
            'batch_size': 50,  # Process tickers in batches
            'max_workers': 4,  # Parallel downloads
            'retry_attempts': 3,  # Retry failed downloads
            'rate_limit_delay': 0.1,  # Delay between requests
            'market_hours_only': False,  # Allow updates outside market hours
            'weekend_updates': True,  # Update on weekends
            'backup_enabled': True  # Backup database before updates
        }

        # Track collection statistics
        self.stats = {
            'last_update': None,
            'total_tickers_processed': 0,
            'successful_updates': 0,
            'failed_updates': 0,
            'errors': []
        }

        # Thread safety
        self._db_lock = Lock()

        self.logger.info("📡 Automated Data Collector initialized")

    def _setup_logging(self):
        """Setup logging with rotation"""

        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        from logging.handlers import RotatingFileHandler

        # File handler
        file_handler = RotatingFileHandler(
            log_dir / "data_collector.log",
            maxBytes=5 * 1024 * 1024,  # 5MB
            backupCount=3
        )
        file_handler.setLevel(logging.INFO)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # Format
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # Configure logger
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    def get_ticker_list(self) -> List[str]:
        """Get list of tickers to update"""

        if self.ticker_file.exists():
            try:
                df = pd.read_csv(self.ticker_file)
                if 'Ticker' in df.columns:
                    tickers = df['Ticker'].dropna().astype(str).str.strip().str.upper().unique().tolist()
                    # Filter valid tickers
                    tickers = [t for t in tickers if t and len(t) <= 5 and t != 'NAN']
                    self.logger.info(f"📋 Loaded {len(tickers)} tickers from {self.ticker_file}")
                    return tickers
                else:
                    self.logger.error(f"No 'Ticker' column in {self.ticker_file}")
            except Exception as e:
                self.logger.error(f"Error reading ticker file: {e}")

        # Fallback to database tickers
        try:
            tickers = self.db.get_available_tickers('1d')
            self.logger.info(f"📋 Using {len(tickers)} tickers from database")
            return tickers
        except Exception as e:
            self.logger.error(f"Error getting tickers from database: {e}")

        # Ultimate fallback
        default_tickers = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'V', 'JNJ',
            'WMT', 'PG', 'UNH', 'DIS', 'HD', 'MA', 'BAC', 'ADBE', 'CRM', 'NFLX'
        ]
        self.logger.warning(f"Using default tickers: {len(default_tickers)}")
        return default_tickers

    def collect_data_for_ticker(self, ticker: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Collect data for single ticker and timeframe"""

        try:
            period = self.config['timeframes'][timeframe]['period']

            # Download data using yfinance
            data = yf.download(
                ticker,
                period=period,
                interval=timeframe,
                auto_adjust=False,
                progress=False,
                threads=False
            )

            if data is None or data.empty:
                return None

            # Clean and normalize data
            data = self._clean_downloaded_data(data, ticker)

            # Add timestamp for database storage
            data = data.reset_index()
            if 'Date' in data.columns:
                data['timestamp'] = pd.to_datetime(data['Date']).dt.strftime('%Y-%m-%d %H:%M:%S')

            return data

        except Exception as e:
            self.logger.warning(f"Failed to collect {timeframe} data for {ticker}: {e}")
            return None

    def _clean_downloaded_data(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Clean downloaded data before storage"""

        if df is None or df.empty:
            return df

        cleaned = df.copy()

        # Handle MultiIndex columns (yfinance sometimes returns these)
        if isinstance(cleaned.columns, pd.MultiIndex):
            # Flatten MultiIndex - keep the price column names
            cleaned.columns = [col[1] if isinstance(col, tuple) else col for col in cleaned.columns]

        # Standardize column names
        column_mapping = {
            'Adj Close': 'Close',  # Use regular close, not adjusted
            'adj close': 'Close',
            'open': 'Open',
            'high': 'High',
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        }

        cleaned = cleaned.rename(columns=column_mapping)

        # Ensure required columns exist
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            if col not in cleaned.columns:
                self.logger.warning(f"Missing {col} column for {ticker}")
                return pd.DataFrame()

        # Convert to numeric and handle errors
        for col in required_cols:
            cleaned[col] = pd.to_numeric(cleaned[col], errors='coerce')

        # Remove rows with missing OHLC data
        cleaned = cleaned.dropna(subset=['Open', 'High', 'Low', 'Close'])

        # Validate price relationships
        invalid_prices = (
                (cleaned['High'] < cleaned['Low']) |
                (cleaned['High'] < cleaned['Open']) |
                (cleaned['High'] < cleaned['Close']) |
                (cleaned['Low'] > cleaned['Open']) |
                (cleaned['Low'] > cleaned['Close'])
        )

        if invalid_prices.any():
            self.logger.warning(f"Removing {invalid_prices.sum()} invalid price rows for {ticker}")
            cleaned = cleaned[~invalid_prices]

        return cleaned

    def update_ticker_data(self, ticker: str) -> Dict[str, bool]:
        """Update all timeframes for a single ticker"""

        results = {}

        # Sort timeframes by priority (daily first, then weekly, etc.)
        sorted_timeframes = sorted(
            self.config['timeframes'].items(),
            key=lambda x: x[1]['priority']
        )

        for timeframe, config in sorted_timeframes:
            try:
                # Collect raw data
                data = self.collect_data_for_ticker(ticker, timeframe)

                if data is None or data.empty:
                    results[timeframe] = False
                    continue

                # Store price data
                with self._db_lock:
                    self.db.store_price_data(ticker, data, timeframe)

                # Generate and store technical indicators
                indicators = TechnicalIndicators.calculate_all_indicators(data)
                if not indicators.empty:
                    self.db.store_technical_indicators(ticker, indicators, timeframe)

                # Generate and store candlestick patterns
                patterns = CandlestickPatterns.detect_all_patterns(data)
                if not patterns.empty:
                    self.db.store_candlestick_patterns(ticker, patterns, timeframe)

                results[timeframe] = True

                # Small delay to respect rate limits
                time.sleep(self.config['rate_limit_delay'])

            except Exception as e:
                self.logger.error(f"Error updating {ticker} {timeframe}: {e}")
                results[timeframe] = False

        return results

    def run_daily_data_collection(self) -> Dict:
        """Run complete daily data collection"""

        start_time = datetime.now()
        self.logger.info(f"🔄 Starting daily data collection at {start_time}")

        # Backup database if enabled
        if self.config['backup_enabled']:
            self._backup_database()

        # Get ticker list
        tickers = self.get_ticker_list()

        if not tickers:
            self.logger.error("❌ No tickers to process!")
            return {'status': 'failed', 'error': 'No tickers available'}

        # Process tickers in batches with parallel processing
        successful_tickers = 0
        failed_tickers = 0
        total_updates = 0

        batch_size = self.config['batch_size']

        for i in range(0, len(tickers), batch_size):
            batch = tickers[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(tickers) + batch_size - 1) // batch_size

            self.logger.info(f"📦 Processing batch {batch_num}/{total_batches}: {len(batch)} tickers")

            # Process batch with parallel execution
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.config['max_workers']) as executor:
                future_to_ticker = {executor.submit(self.update_ticker_data, ticker): ticker for ticker in batch}

                for future in concurrent.futures.as_completed(future_to_ticker):
                    ticker = future_to_ticker[future]
                    try:
                        results = future.result()

                        # Count successes and failures
                        ticker_successful = any(results.values())
                        if ticker_successful:
                            successful_tickers += 1
                            total_updates += sum(results.values())
                        else:
                            failed_tickers += 1

                        if ticker_successful:
                            self.logger.debug(f"✅ Updated {ticker}: {sum(results.values())}/{len(results)} timeframes")
                        else:
                            self.logger.warning(f"❌ Failed to update {ticker}")

                    except Exception as e:
                        failed_tickers += 1
                        self.logger.error(f"❌ Error processing {ticker}: {e}")

            # Progress update
            progress = ((i + len(batch)) / len(tickers)) * 100
            self.logger.info(f"📈 Progress: {progress:.1f}% ({successful_tickers} successful, {failed_tickers} failed)")

        # Update market sentiment
        self._update_market_sentiment()

        # Calculate final statistics
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        collection_result = {
            'status': 'completed',
            'start_time': start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'duration_seconds': duration,
            'statistics': {
                'total_tickers': len(tickers),
                'successful_tickers': successful_tickers,
                'failed_tickers': failed_tickers,
                'success_rate': (successful_tickers / len(tickers)) * 100,
                'total_timeframe_updates': total_updates
            }
        }

        # Update internal stats
        self.stats.update({
            'last_update': end_time.isoformat(),
            'total_tickers_processed': self.stats['total_tickers_processed'] + len(tickers),
            'successful_updates': self.stats['successful_updates'] + successful_tickers,
            'failed_updates': self.stats['failed_updates'] + failed_tickers
        })

        self.logger.info(f"✅ Data collection completed in {duration:.1f} seconds")
        self.logger.info(f"📊 Success rate: {collection_result['statistics']['success_rate']:.1f}%")

        # Save collection report
        self._save_collection_report(collection_result)

        return collection_result

    def _update_market_sentiment(self):
        """Update market sentiment data"""

        try:
            self.logger.info("📈 Updating market sentiment...")

            sentiment_data = self.sentiment_analyzer.get_market_sentiment()
            today = datetime.now().strftime('%Y-%m-%d')

            self.db.store_market_sentiment(today, sentiment_data)
            self.logger.info("✅ Market sentiment updated")

        except Exception as e:
            self.logger.error(f"❌ Failed to update market sentiment: {e}")

    def _backup_database(self):
        """Create database backup before updates"""

        try:
            backup_dir = Path("backups/database")
            backup_dir.mkdir(parents=True, exist_ok=True)

            backup_file = backup_dir / f"trading_data_{datetime.now().strftime('%Y%m%d_%H%M')}.db"

            import shutil
            shutil.copy2(self.db_path, backup_file)

            self.logger.info(f"💾 Database backed up to {backup_file}")

        except Exception as e:
            self.logger.warning(f"⚠️ Database backup failed: {e}")

    def _save_collection_report(self, result: Dict):
        """Save data collection report"""

        reports_dir = Path("reports/data_collection")
        reports_dir.mkdir(parents=True, exist_ok=True)

        report_file = reports_dir / f"collection_{datetime.now().strftime('%Y%m%d')}.json"

        with open(report_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)

    def get_data_freshness(self) -> Dict:
        """Check how fresh the data is in database"""

        freshness = {}

        try:
            with sqlite3.connect(self.db_path) as conn:
                for timeframe in self.config['timeframes'].keys():
                    query = """
                            SELECT MAX(timestamp) as latest_timestamp, COUNT(DISTINCT ticker) as ticker_count
                            FROM price_data
                            WHERE timeframe = ? \
                            """

                    result = pd.read_sql_query(query, conn, params=[timeframe])

                    latest_timestamp = result['latest_timestamp'].iloc[0]
                    ticker_count = result['ticker_count'].iloc[0]

                    if latest_timestamp:
                        latest_date = pd.to_datetime(latest_timestamp)
                        age_hours = (datetime.now() - latest_date).total_seconds() / 3600

                        freshness[timeframe] = {
                            'latest_timestamp': latest_timestamp,
                            'age_hours': age_hours,
                            'ticker_count': ticker_count,
                            'is_stale': age_hours > 24  # Consider stale if > 24 hours old
                        }
                    else:
                        freshness[timeframe] = {
                            'latest_timestamp': None,
                            'age_hours': None,
                            'ticker_count': 0,
                            'is_stale': True
                        }

        except Exception as e:
            self.logger.error(f"Error checking data freshness: {e}")

        return freshness

    def is_update_needed(self) -> bool:
        """Check if data update is needed"""

        freshness = self.get_data_freshness()

        # Check if any timeframe is stale
        for tf, info in freshness.items():
            if info['is_stale']:
                self.logger.info(f"📅 Update needed: {tf} data is {info.get('age_hours', 'unknown')} hours old")
                return True

        return False

    def run_incremental_update(self) -> Dict:
        """Run incremental update (only missing/recent data)"""

        self.logger.info("🔄 Running incremental data update...")

        # Get data freshness
        freshness = self.get_data_freshness()

        # Determine what needs updating
        updates_needed = []

        for timeframe, info in freshness.items():
            if info['is_stale'] or info['ticker_count'] < 100:  # Arbitrary threshold
                updates_needed.append(timeframe)

        if not updates_needed:
            self.logger.info("✅ All data is fresh. No update needed.")
            return {'status': 'no_update_needed'}

        self.logger.info(f"📊 Updating timeframes: {updates_needed}")

        # Run collection for needed timeframes only
        original_timeframes = self.config['timeframes'].copy()

        # Temporarily limit to needed timeframes
        self.config['timeframes'] = {tf: original_timeframes[tf] for tf in updates_needed}

        try:
            result = self.run_daily_data_collection()
            result['update_type'] = 'incremental'
            result['updated_timeframes'] = updates_needed

        finally:
            # Restore original configuration
            self.config['timeframes'] = original_timeframes

        return result

    def monitor_data_quality(self) -> Dict:
        """Monitor data quality and identify issues"""

        quality_report = {
            'timestamp': datetime.now().isoformat(),
            'overall_status': 'healthy',
            'timeframe_quality': {},
            'issues': []
        }

        try:
            with sqlite3.connect(self.db_path) as conn:
                for timeframe in self.config['timeframes'].keys():

                    # Check data gaps
                    gap_query = """
                                SELECT ticker,
                                       COUNT(*)       as record_count,
                                       MIN(timestamp) as first_record,
                                       MAX(timestamp) as last_record
                                FROM price_data
                                WHERE timeframe = ?
                                GROUP BY ticker
                                HAVING COUNT(*) < 10 \
                                """

                    gaps_df = pd.read_sql_query(gap_query, conn, params=[timeframe])

                    # Check for price anomalies
                    anomaly_query = """
                                    SELECT ticker, timestamp, close
                                    FROM price_data
                                    WHERE timeframe = ?
                                      AND (close <= 0 \
                                       OR close \
                                        > 10000) \
                                    """

                    anomalies_df = pd.read_sql_query(anomaly_query, conn, params=[timeframe])

                    quality_report['timeframe_quality'][timeframe] = {
                        'tickers_with_gaps': len(gaps_df),
                        'price_anomalies': len(anomalies_df),
                        'status': 'healthy' if len(gaps_df) < 10 and len(anomalies_df) == 0 else 'issues'
                    }

                    if len(gaps_df) >= 10:
                        quality_report['issues'].append(f"{timeframe}: {len(gaps_df)} tickers with insufficient data")

                    if len(anomalies_df) > 0:
                        quality_report['issues'].append(f"{timeframe}: {len(anomalies_df)} price anomalies detected")

        except Exception as e:
            quality_report['overall_status'] = 'error'
            quality_report['issues'].append(f"Quality check failed: {e}")

        # Determine overall status
        if quality_report['issues']:
            quality_report['overall_status'] = 'issues_detected'

        return quality_report

    def schedule_data_collection(self):
        """Set up scheduled data collection"""

        # Daily collection after market close
        schedule.every().day.at("17:00").do(self.run_daily_data_collection)

        # Weekend collection (for any missed data)
        schedule.every().saturday.at("10:00").do(self.run_incremental_update)

        # Quality monitoring
        schedule.every().day.at("08:00").do(self.monitor_data_quality)

        self.logger.info("📅 Data collection scheduled:")
        self.logger.info("   • Daily collection: 5:00 PM")
        self.logger.info("   • Weekend update: Saturday 10:00 AM")
        self.logger.info("   • Quality check: Daily 8:00 AM")

        # Run scheduler
        while True:
            try:
                schedule.run_pending()
                time.sleep(60)  # Check every minute

            except KeyboardInterrupt:
                self.logger.info("🛑 Scheduler stopped by user")
                break
            except Exception as e:
                self.logger.error(f"❌ Scheduler error: {e}")
                time.sleep(300)  # Wait 5 minutes before retrying


def main():
    """Main function"""

    import argparse

    parser = argparse.ArgumentParser(description="Automated Data Collection System")
    parser.add_argument('--db-path', default='data/trading_data.db', help='Database path')
    parser.add_argument('--ticker-file', default='filtered_us_stocks_over_1usd.csv', help='Ticker list file')
    parser.add_argument('--run-once', action='store_true', help='Run collection once and exit')
    parser.add_argument('--check-freshness', action='store_true', help='Check data freshness')
    parser.add_argument('--incremental', action='store_true', help='Run incremental update only')
    parser.add_argument('--quality-check', action='store_true', help='Run data quality check')

    args = parser.parse_args()

    try:
        # Initialize collector
        collector = AutomatedDataCollector(args.db_path, args.ticker_file)

        if args.check_freshness:
            # Check data freshness
            freshness = collector.get_data_freshness()
            print(f"\n📊 Data Freshness Report:")
            for tf, info in freshness.items():
                age = f"{info['age_hours']:.1f} hours" if info['age_hours'] else "No data"
                status = "🟢 Fresh" if not info['is_stale'] else "🔴 Stale"
                print(f"   {tf:4}: {age:12} | {info['ticker_count']:4} tickers | {status}")

        elif args.quality_check:
            # Run quality check
            quality = collector.monitor_data_quality()
            print(f"\n🔍 Data Quality Report:")
            print(f"   Overall Status: {quality['overall_status'].upper()}")

            for tf, info in quality['timeframe_quality'].items():
                print(
                    f"   {tf}: {info['status']} ({info['tickers_with_gaps']} gaps, {info['price_anomalies']} anomalies)")

            if quality['issues']:
                print(f"\n⚠️ Issues Found:")
                for issue in quality['issues']:
                    print(f"   • {issue}")

        elif args.incremental:
            # Run incremental update
            result = collector.run_incremental_update()
            print(f"📊 Incremental update: {result['status']}")

        elif args.run_once:
            # Run full collection once
            result = collector.run_daily_data_collection()

            if result['status'] == 'completed':
                stats = result['statistics']
                print(f"\n✅ Data collection completed!")
                print(f"   📊 Processed: {stats['total_tickers']} tickers")
                print(f"   ✅ Successful: {stats['successful_tickers']}")
                print(f"   ❌ Failed: {stats['failed_tickers']}")
                print(f"   📈 Success Rate: {stats['success_rate']:.1f}%")
                print(f"   ⏱️  Duration: {result['duration_seconds']:.1f} seconds")
            else:
                print(f"❌ Collection failed: {result.get('error', 'Unknown error')}")

        else:
            # Run scheduled collection
            print(f"🚀 Starting automated data collection service...")
            print(f"📅 Schedule: Daily at 5:00 PM, Saturday at 10:00 AM")
            print(f"💡 Press Ctrl+C to stop")

            collector.schedule_data_collection()

    except KeyboardInterrupt:
        print(f"\n🛑 Data collection stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()