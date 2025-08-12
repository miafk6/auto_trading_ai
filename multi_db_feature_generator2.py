#!/usr/bin/env python3
"""
Multi-Database Feature Generator
- Works with separate databases: trading_data_1d.db, trading_data_1h.db, etc.
- Generates robust features from multiple timeframes
- Ensures no fake numbers by enforcing minimum periods
- Optimized for your database architecture
"""
import sys
import pandas as pd
import numpy as np
import sqlite3
import logging
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Import database router
sys.path.append(str(Path(__file__).parent.parent / "src"))
from data.storage.db_router import DatabaseRouter


class MultiDatabaseFeatureGenerator:
    """Generate features from multiple timeframe-specific databases"""

    def __init__(self, db_root: str = "data/db"):
        self.db_root = Path(db_root)

        # Setup logging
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

        # Verify databases exist
        self._verify_databases()

        # Minimum periods to ensure no fake numbers (reduced for faster processing)
        self.MIN_PERIODS = {
            '1d': 50,  # 50 days (~2.5 months)
            '1wk': 20,  # 20 weeks (~5 months)
            '1h': 80,  # 80 hours (~2 weeks)
            '15m': 150,  # 150 15-min bars (~2.5 days)
            '5m': 200  # 200 5-min bars (~1 day)
        }

        # Feature weights by timeframe (for composite features)
        self.timeframe_weights = {
            '1d': 0.4,  # Primary timeframe for daily trading
            '1h': 0.25,  # Important for intraday context
            '15m': 0.2,  # Short-term momentum
            '5m': 0.1,  # Very short-term signals
            '1wk': 0.05  # Long-term trend context
        }

        self.logger.info(f"📚 Multi-Database Feature Generator initialized")
        self.logger.info(f"   Available databases: {[tf for tf, path in self.db_files.items() if path.exists()]}")

    def _verify_databases(self):
        """Verify database files exist and are accessible"""

        missing_dbs = []
        available_dbs = []

        for timeframe, db_path in self.db_files.items():
            if db_path.exists():
                try:
                    # Test connection
                    with sqlite3.connect(db_path) as conn:
                        cursor = conn.execute("SELECT COUNT(*) FROM price_data LIMIT 1")
                        available_dbs.append(timeframe)
                except Exception as e:
                    self.logger.warning(f"Database {timeframe} exists but not accessible: {e}")
                    missing_dbs.append(timeframe)
            else:
                missing_dbs.append(timeframe)

        if missing_dbs:
            self.logger.warning(f"⚠️ Missing databases: {missing_dbs}")

        if not available_dbs:
            raise ValueError("❌ No accessible databases found!")

        self.logger.info(f"✅ Verified {len(available_dbs)} accessible databases")

    def get_all_tickers(self) -> List[str]:
        """Get unique tickers across all databases"""

        all_tickers = set()

        for timeframe, db_file in self.db_files.items():
            if db_file.exists():
                try:
                    db = self.db_router.get(timeframe)
                    tickers = db.get_available_tickers(timeframe)
                    all_tickers.update(tickers)
                    self.logger.info(f"📊 {timeframe}: {len(tickers)} tickers")
                except Exception as e:
                    self.logger.warning(f"Error getting tickers from {timeframe}: {e}")

        ticker_list = sorted(list(all_tickers))
        self.logger.info(f"📋 Total unique tickers: {len(ticker_list)}")

        return ticker_list

    def load_multi_timeframe_data(self,
                                  ticker: str,
                                  target_date: str,
                                  lookback_days: int = 252) -> Dict[str, pd.DataFrame]:
        """Load data for a ticker from multiple timeframe databases"""

        end_date = datetime.strptime(target_date, '%Y-%m-%d')
        start_date = end_date - timedelta(days=lookback_days * 2)  # Extra buffer

        data = {}

        for timeframe, db_file in self.db_files.items():
            if not db_file.exists():
                continue

            try:
                db = self.db_router.get(timeframe)

                # Get price data
                price_data = db.get_price_data(
                    ticker=ticker,
                    timeframe=timeframe,
                    start_ts=start_date.strftime('%Y-%m-%d'),
                    end_ts=target_date
                )

                if price_data.empty:
                    continue

                # Convert Date to timestamp for consistency
                if 'Date' in price_data.columns:
                    price_data['timestamp'] = pd.to_datetime(price_data['Date']).dt.strftime('%Y-%m-%d %H:%M:%S')

                # Get technical indicators
                try:
                    indicators = db.get_technical_indicators(ticker, timeframe)
                    if not indicators.empty and 'Date' in indicators.columns:
                        indicators['timestamp'] = pd.to_datetime(indicators['Date']).dt.strftime('%Y-%m-%d %H:%M:%S')

                        # Merge indicators with price data
                        price_data = price_data.merge(
                            indicators.drop(columns=['Date'], errors='ignore'),
                            on='timestamp',
                            how='left'
                        )
                except Exception as e:
                    self.logger.warning(f"Could not load indicators for {ticker} {timeframe}: {e}")

                # Get candlestick patterns
                try:
                    patterns = db.get_candlestick_patterns(ticker, timeframe)
                    if not patterns.empty and 'Date' in patterns.columns:
                        patterns['timestamp'] = pd.to_datetime(patterns['Date']).dt.strftime('%Y-%m-%d %H:%M:%S')

                        # Merge patterns with data
                        price_data = price_data.merge(
                            patterns.drop(columns=['Date'], errors='ignore'),
                            on='timestamp',
                            how='left'
                        )
                except Exception as e:
                    self.logger.warning(f"Could not load patterns for {ticker} {timeframe}: {e}")

                # Only keep if we have sufficient data
                if len(price_data) >= self.MIN_PERIODS.get(timeframe, 50):
                    # Sort by timestamp and reset index
                    price_data['timestamp'] = pd.to_datetime(price_data['timestamp'])
                    price_data = price_data.sort_values('timestamp').reset_index(drop=True)
                    data[timeframe] = price_data

                    self.logger.debug(f"✅ Loaded {ticker} {timeframe}: {len(price_data)} records")
                else:
                    self.logger.debug(
                        f"⚠️ Insufficient data for {ticker} {timeframe}: {len(price_data)} < {self.MIN_PERIODS.get(timeframe, 50)}")

            except Exception as e:
                self.logger.warning(f"Error loading {ticker} {timeframe}: {e}")

        return data

    def generate_features_for_ticker(self,
                                     ticker: str,
                                     target_date: str,
                                     lookback_days: int = 252) -> Optional[pd.DataFrame]:
        """Generate comprehensive features for a single ticker from all databases"""

        # Load multi-timeframe data
        data = self.load_multi_timeframe_data(ticker, target_date, lookback_days)

        if not data:
            return None

        # Must have at least daily data
        if '1d' not in data:
            return None

        features = {}

        # Generate features for each available timeframe
        for timeframe, df in data.items():
            tf_features = self._generate_timeframe_features(df, timeframe)

            # Add timeframe suffix to feature names
            for feature_name, value in tf_features.items():
                features[f"{feature_name}_{timeframe}"] = value

        # Generate cross-timeframe features
        if len(data) > 1:
            cross_tf_features = self._generate_cross_timeframe_features(data)
            features.update(cross_tf_features)

        # Create feature DataFrame
        if not features:
            return None

        feature_df = pd.DataFrame([features])
        feature_df['ticker'] = ticker
        feature_df['date'] = target_date

        return feature_df

    def _generate_timeframe_features(self, df: pd.DataFrame, timeframe: str) -> Dict:
        """Generate features for a specific timeframe with NO fake numbers"""

        features = {}
        min_periods = self.MIN_PERIODS.get(timeframe, 50)

        if len(df) < min_periods:
            self.logger.warning(f"Insufficient data for {timeframe}: {len(df)} < {min_periods}")
            return features

        # Ensure we have required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in df.columns for col in required_cols):
            self.logger.warning(f"Missing required columns for {timeframe}")
            return features

        # Convert to lowercase for consistency
        df_work = df.copy()
        df_work.columns = [col.lower() if col in required_cols else col for col in df_work.columns]

        # Price momentum features (with strict minimum periods)
        for period in [5, 10, 20]:
            if len(df_work) >= period + min_periods:
                returns = df_work['close'].pct_change(period)
                if not pd.isna(returns.iloc[-1]):
                    features[f'momentum_{period}'] = returns.iloc[-1]

        # Volatility features (with strict minimum periods)
        for period in [10, 20]:
            if len(df_work) >= period + min_periods:
                returns = df_work['close'].pct_change()
                vol = returns.rolling(period, min_periods=period).std()
                if not pd.isna(vol.iloc[-1]):
                    features[f'volatility_{period}'] = vol.iloc[-1]

        # Technical indicators (only if we have enough data)

        # RSI (need 14 + buffer)
        if len(df_work) >= 25:
            rsi = self._calculate_rsi_strict(df_work['close'], 14)
            if not pd.isna(rsi.iloc[-1]):
                features['rsi'] = rsi.iloc[-1]
                features['rsi_oversold'] = 1 if rsi.iloc[-1] < 30 else 0
                features['rsi_overbought'] = 1 if rsi.iloc[-1] > 70 else 0

        # MACD (need 26 + 9 + buffer)
        if len(df_work) >= 40:
            macd, signal, histogram = self._calculate_macd_strict(df_work['close'])
            if not pd.isna(macd.iloc[-1]):
                features['macd'] = macd.iloc[-1]
                features['macd_signal'] = signal.iloc[-1]
                features['macd_histogram'] = histogram.iloc[-1]
                features['macd_bullish'] = 1 if macd.iloc[-1] > signal.iloc[-1] else 0

        # Moving averages (only with sufficient data)
        for period in [10, 20, 50]:
            if len(df_work) >= period + 10:  # Period + buffer
                sma = df_work['close'].rolling(period, min_periods=period).mean()
                if not pd.isna(sma.iloc[-1]):
                    features[f'sma_{period}'] = df_work['close'].iloc[-1] / sma.iloc[-1] - 1
                    features[f'price_above_sma_{period}'] = 1 if df_work['close'].iloc[-1] > sma.iloc[-1] else 0

        # Bollinger Bands (need 20 + buffer)
        if len(df_work) >= 30:
            bb_upper, bb_lower, bb_middle = self._calculate_bollinger_strict(df_work['close'], 20)
            if not pd.isna(bb_upper.iloc[-1]):
                current_price = df_work['close'].iloc[-1]
                bb_width = bb_upper.iloc[-1] - bb_lower.iloc[-1]
                if bb_width > 0:
                    features['bb_position'] = (current_price - bb_lower.iloc[-1]) / bb_width
                    features['bb_squeeze'] = bb_width / bb_middle.iloc[-1]

        # Volume features
        if 'volume' in df_work.columns and len(df_work) >= 25:
            vol_sma = df_work['volume'].rolling(20, min_periods=20).mean()
            if not pd.isna(vol_sma.iloc[-1]) and vol_sma.iloc[-1] > 0:
                features['volume_ratio'] = df_work['volume'].iloc[-1] / vol_sma.iloc[-1]

            # Price-volume correlation (need sufficient data)
            if len(df_work) >= 30:
                price_returns = df_work['close'].pct_change().tail(20)
                volume_returns = df_work['volume'].pct_change().tail(20)
                pv_corr = price_returns.corr(volume_returns)
                if not pd.isna(pv_corr):
                    features['price_volume_corr'] = pv_corr

        # Price action patterns
        if len(df_work) >= 10:
            # Recent price patterns
            recent_highs = df_work['high'].tail(5)
            recent_lows = df_work['low'].tail(5)

            if len(recent_highs) >= 5:
                features['higher_highs'] = 1 if recent_highs.iloc[-1] > recent_highs.iloc[0] else 0
                features['lower_lows'] = 1 if recent_lows.iloc[-1] < recent_lows.iloc[0] else 0

        # Add timeframe-specific context
        features['timeframe_priority'] = self.timeframe_weights.get(timeframe, 0.1)
        features['data_points_available'] = len(df_work)
        features['data_quality_score'] = min(len(df_work) / min_periods, 2.0)  # Cap at 2.0

        return features

    def _generate_cross_timeframe_features(self, data: Dict[str, pd.DataFrame]) -> Dict:
        """Generate features that combine multiple timeframes"""

        features = {}

        # Trend alignment across timeframes
        trend_signals = {}

        for timeframe, df in data.items():
            if len(df) >= 25:  # Need sufficient data for trend
                # Simple trend: price vs 20-period SMA
                sma_20 = df['close'].rolling(20, min_periods=20).mean()
                if not pd.isna(sma_20.iloc[-1]):
                    trend_signals[timeframe] = 1 if df['close'].iloc[-1] > sma_20.iloc[-1] else 0

        if len(trend_signals) >= 2:
            # Calculate trend alignment
            features['trend_alignment'] = sum(trend_signals.values()) / len(trend_signals)

            # Specific timeframe combinations
            if '1d' in trend_signals and '1h' in trend_signals:
                features['daily_hourly_alignment'] = int(trend_signals['1d'] == trend_signals['1h'])

            if '1h' in trend_signals and '15m' in trend_signals:
                features['hourly_15m_alignment'] = int(trend_signals['1h'] == trend_signals['15m'])

        # Cross-timeframe momentum divergence
        momentum_signals = {}

        for timeframe, df in data.items():
            if len(df) >= 15:
                momentum_period = {'1d': 5, '1h': 10, '15m': 20, '5m': 30}.get(timeframe, 10)
                if len(df) >= momentum_period + 5:
                    momentum = df['close'].pct_change(momentum_period)
                    if not pd.isna(momentum.iloc[-1]):
                        momentum_signals[timeframe] = momentum.iloc[-1]

        if len(momentum_signals) >= 2:
            # Calculate momentum consistency
            mom_values = list(momentum_signals.values())
            features['momentum_consistency'] = 1 if all(m > 0 for m in mom_values) or all(
                m < 0 for m in mom_values) else 0

            # Specific momentum divergences
            if '1d' in momentum_signals and '1h' in momentum_signals:
                features['daily_hourly_momentum_diff'] = momentum_signals['1d'] - momentum_signals['1h']

        # Volume convergence across timeframes
        volume_ratios = {}

        for timeframe, df in data.items():
            if 'volume' in df.columns and len(df) >= 25:
                vol_avg = df['volume'].rolling(20, min_periods=20).mean()
                if not pd.isna(vol_avg.iloc[-1]) and vol_avg.iloc[-1] > 0:
                    volume_ratios[timeframe] = df['volume'].iloc[-1] / vol_avg.iloc[-1]

        if len(volume_ratios) >= 2:
            # High volume across timeframes indicates strong signal
            features['volume_surge_alignment'] = sum(1 for v in volume_ratios.values() if v > 1.5) / len(volume_ratios)

        return features

    def generate_features_for_all_tickers(self,
                                          target_date: str = None,
                                          lookback_days: int = 252,
                                          max_tickers: int = None) -> pd.DataFrame:
        """Generate features for all tickers using multi-database architecture"""

        if target_date is None:
            target_date = datetime.now().strftime('%Y-%m-%d')

        self.logger.info(f"🎯 Generating features for {target_date}")

        # Get ticker list
        tickers = self.get_all_tickers()

        if max_tickers:
            tickers = tickers[:max_tickers]
            self.logger.info(f"📊 Limited to {max_tickers} tickers for processing")

        all_features = []
        successful = 0
        failed = 0

        # Process tickers with progress tracking
        for i, ticker in enumerate(tickers, 1):
            if i % 100 == 0:
                self.logger.info(f"📈 Progress: {i}/{len(tickers)} ({(i / len(tickers) * 100):.1f}%)")

            try:
                features = self.generate_features_for_ticker(ticker, target_date, lookback_days)

                if features is not None and not features.empty:
                    all_features.append(features)
                    successful += 1
                else:
                    failed += 1

            except Exception as e:
                self.logger.warning(f"❌ Failed {ticker}: {e}")
                failed += 1

        if not all_features:
            self.logger.error("❌ No features generated!")
            return pd.DataFrame()

        # Combine all features
        combined_features = pd.concat(all_features, ignore_index=True)

        # Add market-wide features
        combined_features = self._add_market_features(combined_features, target_date)

        # Final validation and cleaning
        combined_features = self._validate_features(combined_features)

        self.logger.info(f"✅ Feature generation complete:")
        self.logger.info(f"   📊 Successful: {successful}/{len(tickers)} ({(successful / len(tickers) * 100):.1f}%)")
        self.logger.info(f"   📈 Feature matrix: {combined_features.shape}")
        self.logger.info(f"   🎯 Ready for ML model")

        return combined_features

    def _add_market_features(self, df: pd.DataFrame, target_date: str) -> pd.DataFrame:
        """Add market-wide features from daily database"""

        try:
            # Get market sentiment from daily database
            daily_db = self.db_router.get('1d')
            sentiment_data = daily_db.get_market_sentiment()

            if not sentiment_data.empty:
                # Get sentiment for target date or most recent
                target_sentiment = sentiment_data[
                    sentiment_data['Date'] <= target_date
                    ].tail(1)

                if not target_sentiment.empty:
                    try:
                        sentiment_json = json.loads(target_sentiment['sentiment_data'].iloc[0])
                        df['market_sentiment_score'] = sentiment_json.get('sentiment_score', 0)
                        df['market_regime'] = hash(
                            sentiment_json.get('market_regime', 'Unknown')) % 10  # Simple encoding
                    except (json.JSONDecodeError, KeyError):
                        pass

        except Exception as e:
            self.logger.warning(f"Could not add market features: {e}")

        # Add time-based features
        date_obj = pd.to_datetime(target_date)
        df['day_of_week'] = date_obj.dayofweek
        df['month'] = date_obj.month
        df['quarter'] = date_obj.quarter
        df['is_month_end'] = date_obj.is_month_end
        df['is_quarter_end'] = date_obj.is_quarter_end

        return df

    def _validate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Final feature validation and cleaning"""

        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan)

        # Get numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        # Fill NaN with 0 for numeric columns
        df[numeric_cols] = df[numeric_cols].fillna(0)

        # Remove columns that are all zeros (failed features)
        zero_cols = numeric_cols[(df[numeric_cols] == 0).all()]
        if len(zero_cols) > 0:
            self.logger.warning(f"🗑️ Removing {len(zero_cols)} all-zero feature columns")
            df = df.drop(columns=zero_cols)

        # Remove columns with excessive missing values
        missing_threshold = 0.5  # 50% missing data threshold
        high_missing_cols = []

        for col in numeric_cols:
            if col in df.columns:
                missing_pct = (df[col] == 0).sum() / len(df)
                if missing_pct > missing_threshold:
                    high_missing_cols.append(col)

        if high_missing_cols:
            self.logger.warning(f"🗑️ Removing {len(high_missing_cols)} high-missing feature columns")
            df = df.drop(columns=high_missing_cols)

        return df

    # Helper methods for technical indicators with strict minimum periods
    def _calculate_rsi_strict(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI with strict minimum periods"""
        if len(prices) < window + 5:  # Need extra buffer
            return pd.Series([np.nan] * len(prices), index=prices.index)

        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window, min_periods=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window, min_periods=window).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _calculate_macd_strict(self, prices: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate MACD with strict minimum periods"""
        if len(prices) < 35:  # Need 26 + 9
            empty = pd.Series([np.nan] * len(prices), index=prices.index)
            return empty, empty, empty

        ema_12 = prices.ewm(span=12, min_periods=12).mean()
        ema_26 = prices.ewm(span=26, min_periods=26).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(span=9, min_periods=9).mean()
        histogram = macd - signal

        return macd, signal, histogram

    def _calculate_bollinger_strict(self, prices: pd.Series, window: int = 20) -> Tuple[
        pd.Series, pd.Series, pd.Series]:
        """Calculate Bollinger Bands with strict minimum periods"""
        if len(prices) < window + 5:
            empty = pd.Series([np.nan] * len(prices), index=prices.index)
            return empty, empty, empty

        sma = prices.rolling(window=window, min_periods=window).mean()
        std = prices.rolling(window=window, min_periods=window).std()

        upper = sma + (std * 2)
        lower = sma - (std * 2)

        return upper, lower, sma

    def get_database_summary(self) -> Dict:
        """Get summary of all databases"""

        summary = {
            'timestamp': datetime.now().isoformat(),
            'databases': {},
            'total_tickers': 0,
            'total_records': 0
        }

        all_tickers = set()

        for timeframe, db_file in self.db_files.items():
            if db_file.exists():
                try:
                    db = self.db_router.get(timeframe)
                    db_summary = db.get_data_summary()

                    tickers = db.get_available_tickers(timeframe)
                    all_tickers.update(tickers)

                    summary['databases'][timeframe] = {
                        'file_size_mb': round(db_file.stat().st_size / (1024 * 1024), 1),
                        'tickers': len(tickers),
                        'price_records': db_summary.get('price_data_count', 0),
                        'indicators_records': db_summary.get('technical_indicators_count', 0),
                        'patterns_records': db_summary.get('candlestick_patterns_count', 0),
                        'date_range': db_summary.get('date_range', {})
                    }

                    summary['total_records'] += db_summary.get('price_data_count', 0)

                except Exception as e:
                    summary['databases'][timeframe] = {'error': str(e)}
            else:
                summary['databases'][timeframe] = {'status': 'missing'}

        summary['total_tickers'] = len(all_tickers)

        return summary


def main():
    """Main function for multi-database feature generator"""

    import argparse

    parser = argparse.ArgumentParser(description="Multi-Database Feature Generator")
    parser.add_argument('--db-root', default='data/db', help='Root directory containing database files')
    parser.add_argument('--target-date', help='Target date for feature generation (YYYY-MM-DD)')
    parser.add_argument('--lookback-days', type=int, default=252, help='Lookback period in days')
    parser.add_argument('--max-tickers', type=int, help='Maximum number of tickers to process')
    parser.add_argument('--output-file', default='data/features/multi_db_features.csv', help='Output file')
    parser.add_argument('--summary', action='store_true', help='Show database summary')
    parser.add_argument('--test-ticker', help='Test feature generation for single ticker')

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    try:
        # Initialize feature generator
        generator = MultiDatabaseFeatureGenerator(args.db_root)

        if args.summary:
            # Show database summary
            summary = generator.get_database_summary()
            print(f"\n📚 Multi-Database Summary:")
            print(f"   Total Unique Tickers: {summary['total_tickers']:,}")
            print(f"   Total Records: {summary['total_records']:,}")
            print(f"\n📊 Per-Database Details:")
            print(f"{'Timeframe':<10} {'Size (MB)':<12} {'Tickers':<10} {'Records':<12} {'Latest Data'}")
            print("-" * 70)

            for tf, info in summary['databases'].items():
                if 'error' in info:
                    print(f"{tf:<10} {'ERROR':<12} {'-':<10} {'-':<12} {info['error']}")
                elif 'status' in info:
                    print(f"{tf:<10} {'MISSING':<12} {'-':<10} {'-':<12} Database file missing")
                else:
                    latest = info.get('date_range', {}).get('end', 'Unknown')
                    print(f"{tf:<10} {info['file_size_mb']:<12} {info['tickers']:<10} "
                          f"{info['price_records']:<12} {latest}")

        elif args.test_ticker:
            # Test feature generation for single ticker
            ticker = args.test_ticker.upper()
            target_date = args.target_date or datetime.now().strftime('%Y-%m-%d')

            print(f"🧪 Testing feature generation for {ticker} on {target_date}...")

            features = generator.generate_features_for_ticker(ticker, target_date, args.lookback_days)

            if features is not None and not features.empty:
                print(f"✅ Generated {len(features.columns) - 2} features for {ticker}")  # -2 for ticker and date

                # Show sample features
                feature_cols = [col for col in features.columns if col not in ['ticker', 'date']]
                sample_features = features[feature_cols].iloc[0].head(10)

                print(f"\n📊 Sample Features:")
                for feature, value in sample_features.items():
                    print(f"   {feature:<30}: {value:>10.4f}")

                if len(feature_cols) > 10:
                    print(f"   ... and {len(feature_cols) - 10} more features")
            else:
                print(f"❌ No features generated for {ticker}")

        else:
            # Generate features for all tickers
            target_date = args.target_date or datetime.now().strftime('%Y-%m-%d')

            print(f"🚀 Generating features for all tickers...")
            print(f"   Target Date: {target_date}")
            print(f"   Lookback: {args.lookback_days} days")
            print(f"   Database Root: {args.db_root}")

            features = generator.generate_features_for_all_tickers(
                target_date=target_date,
                lookback_days=args.lookback_days,
                max_tickers=args.max_tickers
            )

            if not features.empty:
                # Create output directory
                output_file = Path(args.output_file)
                output_file.parent.mkdir(parents=True, exist_ok=True)

                # Save features
                features.to_csv(output_file, index=False)

                print(f"\n✅ Feature generation completed!")
                print(f"   📊 Processed Tickers: {len(features)}")
                print(f"   📈 Feature Count: {len(features.columns) - 2}")  # -2 for ticker and date
                print(f"   💾 Saved to: {output_file}")

                # Show feature summary
                numeric_cols = features.select_dtypes(include=[np.number]).columns
                print(f"\n📊 Feature Summary:")
                print(f"   Non-zero features: {(features[numeric_cols] != 0).sum().sum():,}")
                print(f"   Average features per ticker: {(features[numeric_cols] != 0).sum(axis=1).mean():.1f}")

                # Show top features by variance (most informative)
                feature_variance = features[numeric_cols].var().sort_values(ascending=False)
                print(f"\n🎯 Top 5 Most Variable Features:")
                for i, (feature, variance) in enumerate(feature_variance.head().items(), 1):
                    print(f"   {i}. {feature:<30}: {variance:.6f}")
            else:
                print(f"❌ No features generated!")

    except Exception as e:
        print(f"❌ Error: {e}")
        logging.error(f"Feature generator error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()