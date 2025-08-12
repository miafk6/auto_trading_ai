#!/usr/bin/env python3
"""
Feature Testing and Inspection Tool
- Test feature generation for specific tickers
- Save results to CSV for analysis
- Detailed feature inspection and validation
"""

import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import json
import os
import sqlite3

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')

# Import your feature generator
try:
    from multi_db_feature_generator import MultiDatabaseFeatureGenerator
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print(f"📂 Current directory: {os.getcwd()}")
    print(f"📂 Script directory: {os.path.dirname(os.path.abspath(__file__))}")
    print(f"📂 Available Python files:")
    py_files = [f for f in os.listdir('.') if f.endswith('.py')]
    for f in py_files:
        print(f"   • {f}")
    print(f"\n💡 Make sure these files exist in the same directory:")
    print(f"   • multi_db_feature_generator.py")
    print(f"   • multi_db_data_collector.py")
    print(f"   • ml_stock_ranking_model.py")
    sys.exit(1)


class FeatureTester:
    """Tool for testing and inspecting feature generation"""

    def __init__(self, db_root: str = "data/db"):
        self.db_root = db_root
        try:
            self.feature_generator = MultiDatabaseFeatureGenerator(db_root)
        except Exception as e:
            print(f"❌ Error initializing feature generator: {e}")
            self.feature_generator = None
        self.output_dir = Path("feature_tests")
        self.output_dir.mkdir(exist_ok=True)

    def check_database_schema(self, timeframe: str = "1d") -> dict:
        """Check the actual database schema to understand column names"""

        db_path = Path(self.db_root) / f"trading_data_{timeframe}.db"

        schema_info = {
            'db_path': str(db_path),
            'exists': db_path.exists(),
            'columns': [],
            'sample_data': None,
            'ticker_count': 0
        }

        if not db_path.exists():
            return schema_info

        try:
            with sqlite3.connect(db_path) as conn:
                # Get column info
                columns = conn.execute("PRAGMA table_info(price_data)").fetchall()
                schema_info['columns'] = [col[1] for col in columns]

                # Get sample data
                sample = pd.read_sql_query("SELECT * FROM price_data LIMIT 3", conn)
                schema_info['sample_data'] = sample

                # Get ticker count
                ticker_count = conn.execute("SELECT COUNT(DISTINCT ticker) FROM price_data").fetchone()[0]
                schema_info['ticker_count'] = ticker_count

        except Exception as e:
            schema_info['error'] = str(e)

        return schema_info

    def check_ticker_availability(self, ticker: str) -> dict:
        """Check if ticker exists across all databases"""

        availability = {}

        timeframes = ['1d', '1wk', '1h', '15m', '5m']

        for tf in timeframes:
            db_path = Path(self.db_root) / f"trading_data_{tf}.db"

            if not db_path.exists():
                availability[tf] = {'status': 'db_missing'}
                continue

            try:
                with sqlite3.connect(db_path) as conn:
                    count = conn.execute(
                        "SELECT COUNT(*) FROM price_data WHERE ticker = ?",
                        (ticker,)
                    ).fetchone()[0]

                    if count > 0:
                        # Get date range
                        date_range = conn.execute(
                            "SELECT MIN(timestamp), MAX(timestamp) FROM price_data WHERE ticker = ?",
                            (ticker,)
                        ).fetchone()

                        availability[tf] = {
                            'status': 'available',
                            'records': count,
                            'date_range': date_range
                        }
                    else:
                        availability[tf] = {'status': 'no_data'}

            except Exception as e:
                availability[tf] = {'status': 'error', 'error': str(e)}

        return availability

    def test_specific_tickers(self,
                              tickers: list,
                              target_date: str = None,
                              lookback_days: int = 252,
                              save_csv: bool = True) -> pd.DataFrame:
        """
        Test feature generation for specific tickers

        Args:
            tickers: List of ticker symbols to test
            target_date: Date for feature generation (YYYY-MM-DD format)
            lookback_days: Number of days to look back for features
            save_csv: Whether to save results to CSV
        """

        if self.feature_generator is None:
            print("❌ Feature generator not available")
            return pd.DataFrame()

        if target_date is None:
            target_date = datetime.now().strftime('%Y-%m-%d')

        print(f"🔧 Testing feature generation for {len(tickers)} tickers...")
        print(f"📅 Target Date: {target_date}")
        print(f"📊 Lookback Days: {lookback_days}")
        print(f"🎯 Tickers: {', '.join(tickers)}")
        print(f"=" * 60)

        # First, check data availability for each ticker
        print(f"\n🔍 Checking data availability first...")
        for ticker in tickers:
            availability = self.check_ticker_availability(ticker)
            available_timeframes = [tf for tf, info in availability.items() if info.get('status') == 'available']
            print(
                f"   {ticker}: Available in {len(available_timeframes)}/5 timeframes ({', '.join(available_timeframes)})")

        # Check database schema
        print(f"\n📋 Database Schema Check:")
        schema = self.check_database_schema("1d")
        if schema['exists']:
            print(f"   Database columns: {', '.join(schema['columns'])}")
        else:
            print(f"   ❌ 1d database not found")
            return pd.DataFrame()

        # Try to generate features
        test_features_list = []

        for ticker in tickers:
            print(f"\n🔄 Generating features for {ticker}...")

            try:
                # Check if method exists
                if hasattr(self.feature_generator, 'generate_features_for_ticker'):
                    ticker_features = self.feature_generator.generate_features_for_ticker(
                        ticker=ticker,
                        target_date=target_date,
                        lookback_days=lookback_days
                    )
                elif hasattr(self.feature_generator, 'generate_features_for_all_tickers'):
                    print(f"   ⚠️ Using generate_features_for_all_tickers (slower)...")
                    all_features = self.feature_generator.generate_features_for_all_tickers(
                        target_date=target_date,
                        lookback_days=lookback_days
                    )
                    ticker_features = all_features[
                        all_features['ticker'] == ticker] if not all_features.empty else pd.DataFrame()
                else:
                    print(f"   ❌ No suitable feature generation method found")
                    continue

                if ticker_features is not None and not ticker_features.empty:
                    test_features_list.append(ticker_features)
                    print(f"   ✅ {ticker}: {len(ticker_features.columns) - 2} features generated")
                else:
                    print(f"   ❌ {ticker}: No features generated")

            except Exception as e:
                print(f"   ❌ {ticker}: Error - {e}")
                # Show more details about the error
                if "close" in str(e).lower():
                    print(f"      💡 This looks like a column name issue")
                    print(f"      💡 Your database columns: {', '.join(schema['columns'])}")

        # Combine results
        if test_features_list:
            test_features = pd.concat(test_features_list, ignore_index=True)
        else:
            test_features = pd.DataFrame()

        if test_features.empty:
            print(f"❌ No features generated for any of the requested tickers!")
            print(f"🔍 This could mean:")
            print(f"   • Tickers don't exist in your databases")
            print(f"   • Insufficient historical data for the lookback period")
            print(f"   • Database column name mismatch")
            print(f"   • Feature generator compatibility issues")
            return pd.DataFrame()

        print(f"✅ Features generated successfully!")
        print(f"   Successfully processed: {len(test_features)} / {len(tickers)} requested tickers")
        print(f"   Total features per ticker: {len(test_features.columns) - 2}")

        # Show which tickers were successful
        successful_tickers = test_features['ticker'].unique()
        failed_tickers = [t for t in tickers if t not in successful_tickers]

        if len(successful_tickers) > 0:
            print(f"   ✅ Successful: {', '.join(successful_tickers)}")
        if failed_tickers:
            print(f"   ❌ Failed: {', '.join(failed_tickers)}")

        # Save to CSV if requested
        if save_csv:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = self.output_dir / f"feature_test_{timestamp}.csv"
            test_features.to_csv(output_file, index=False)
            print(f"💾 Features saved to: {output_file}")

            # Also save a summary
            self._save_feature_summary(test_features, output_file.with_suffix('.json'))

    def test_specific_tickers(self,
                              tickers: list,
                              target_date: str = None,
                              lookback_days: int = 252,
                              save_csv: bool = True,
                              show_all_features: bool = True) -> pd.DataFrame:
        """
        Test feature generation for specific tickers

        Args:
            tickers: List of ticker symbols to test
            target_date: Date for feature generation (YYYY-MM-DD format)
            lookback_days: Number of days to look back for features
            save_csv: Whether to save results to CSV
            show_all_features: Whether to display all features in detail
        """

        if self.feature_generator is None:
            print("❌ Feature generator not available")
            return pd.DataFrame()

        if target_date is None:
            target_date = datetime.now().strftime('%Y-%m-%d')

        print(f"🔧 Testing feature generation for {len(tickers)} tickers...")
        print(f"📅 Target Date: {target_date}")
        print(f"📊 Lookback Days: {lookback_days}")
        print(f"🎯 Tickers: {', '.join(tickers)}")
        print(f"=" * 60)

        # First, check data availability for each ticker
        print(f"\n🔍 Checking data availability first...")
        for ticker in tickers:
            availability = self.check_ticker_availability(ticker)
            available_timeframes = [tf for tf, info in availability.items() if info.get('status') == 'available']
            print(
                f"   {ticker}: Available in {len(available_timeframes)}/5 timeframes ({', '.join(available_timeframes)})")

        # Check database schema
        print(f"\n📋 Database Schema Check:")
        schema = self.check_database_schema("1d")
        if schema['exists']:
            print(f"   Database columns: {', '.join(schema['columns'])}")
        else:
            print(f"   ❌ 1d database not found")
            return pd.DataFrame()

        # Try to generate features
        test_features_list = []

        for ticker in tickers:
            print(f"\n🔄 Generating features for {ticker}...")

            try:
                # Check if method exists
                if hasattr(self.feature_generator, 'generate_features_for_ticker'):
                    ticker_features = self.feature_generator.generate_features_for_ticker(
                        ticker=ticker,
                        target_date=target_date,
                        lookback_days=lookback_days
                    )
                elif hasattr(self.feature_generator, 'generate_features_for_all_tickers'):
                    print(f"   ⚠️ Using generate_features_for_all_tickers (slower)...")
                    all_features = self.feature_generator.generate_features_for_all_tickers(
                        target_date=target_date,
                        lookback_days=lookback_days
                    )
                    ticker_features = all_features[
                        all_features['ticker'] == ticker] if not all_features.empty else pd.DataFrame()
                else:
                    print(f"   ❌ No suitable feature generation method found")
                    continue

                if ticker_features is not None and not ticker_features.empty:
                    test_features_list.append(ticker_features)
                    feature_count = len(ticker_features.columns) - 2  # Exclude ticker and date
                    print(f"   ✅ {ticker}: {feature_count} features generated")

                    # Show ALL features for this ticker if requested
                    if show_all_features:
                        self._show_all_ticker_features(ticker, ticker_features)
                else:
                    print(f"   ❌ {ticker}: No features generated")

            except Exception as e:
                print(f"   ❌ {ticker}: Error - {e}")
                # Show more details about the error
                if "close" in str(e).lower():
                    print(f"      💡 This looks like a column name issue")
                    print(f"      💡 Your database columns: {', '.join(schema['columns'])}")

        # Combine results
        if test_features_list:
            test_features = pd.concat(test_features_list, ignore_index=True)
        else:
            test_features = pd.DataFrame()

        if test_features.empty:
            print(f"❌ No features generated for any of the requested tickers!")
            print(f"🔍 This could mean:")
            print(f"   • Tickers don't exist in your databases")
            print(f"   • Insufficient historical data for the lookback period")
            print(f"   • Database column name mismatch")
            print(f"   • Feature generator compatibility issues")
            return pd.DataFrame()

        print(f"✅ Features generated successfully!")
        print(f"   Successfully processed: {len(test_features)} / {len(tickers)} requested tickers")
        print(f"   Total features per ticker: {len(test_features.columns) - 2}")

        # Show which tickers were successful
        successful_tickers = test_features['ticker'].unique()
        failed_tickers = [t for t in tickers if t not in successful_tickers]

        if len(successful_tickers) > 0:
            print(f"   ✅ Successful: {', '.join(successful_tickers)}")
        if failed_tickers:
            print(f"   ❌ Failed: {', '.join(failed_tickers)}")

        # Save to CSV if requested
        if save_csv:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = self.output_dir / f"feature_test_{timestamp}.csv"
            test_features.to_csv(output_file, index=False)
            print(f"\n💾 Features saved to: {output_file}")

            # Also save a detailed summary
            self._save_detailed_feature_summary(test_features, output_file.with_suffix('.json'))

            # Save feature explanations
            self._save_feature_explanations(test_features, output_file.parent / f"feature_explanations_{timestamp}.txt")

        # Display comprehensive feature analysis
        self._display_comprehensive_analysis(test_features)

        return test_features

    def _show_all_ticker_features(self, ticker: str, ticker_features: pd.DataFrame):
        """Show ALL features for a single ticker in organized format"""

        print(f"\n📊 ALL FEATURES FOR {ticker}")
        print(f"=" * 80)

        ticker_data = ticker_features.iloc[0]
        feature_cols = [col for col in ticker_features.columns if col not in ['ticker', 'date']]

        # Organize features by category
        categories = {
            'Basic Price Info': [col for col in feature_cols if any(x in col.lower() for x in
                                                                    ['close_price', 'open_price', 'high_price',
                                                                     'low_price', 'daily_range', 'daily_return'])],
            'Moving Averages (Raw Values)': [col for col in feature_cols if 'sma_' in col and '_value' in col],
            'Moving Averages (Ratios)': [col for col in feature_cols if 'sma_' in col and '_ratio' in col],
            'Moving Averages (Signals)': [col for col in feature_cols if
                                          'sma_' in col and ('above' in col or '_distance' in col)],
            'Momentum (Percentage)': [col for col in feature_cols if 'momentum_' in col and '_pct' in col],
            'Momentum (Price Change)': [col for col in feature_cols if 'momentum_' in col and '_price' in col],
            'Volatility (Returns)': [col for col in feature_cols if 'volatility_' in col and '_pct' in col],
            'Volatility (Annualized)': [col for col in feature_cols if 'volatility_' in col and '_annual' in col],
            'Volatility (Price)': [col for col in feature_cols if 'volatility_' in col and '_price' in col],
            'RSI Indicators': [col for col in feature_cols if 'rsi' in col.lower()],
            'MACD Indicators': [col for col in feature_cols if 'macd' in col.lower()],
            'Bollinger Bands (Raw)': [col for col in feature_cols if
                                      'bb_' in col and any(x in col for x in ['upper', 'lower', 'middle', 'width'])],
            'Bollinger Bands (Normalized)': [col for col in feature_cols if 'bb_' in col and any(
                x in col for x in ['position', 'squeeze', 'distance'])],
            'Volume Features': [col for col in feature_cols if 'volume' in col.lower() and 'bb_' not in col],
            'Cross-Timeframe': [col for col in feature_cols if
                                any(x in col for x in ['alignment', 'consistency', 'divergence'])],
            'Market Context': [col for col in feature_cols if any(
                x in col.lower() for x in ['day_of_week', 'month', 'quarter', 'market_', 'sentiment'])],
            'Data Quality': [col for col in feature_cols if
                             any(x in col for x in ['data_points', 'data_quality', 'timeframe_priority'])],
        }

        # Add remaining features to "Other"
        classified = set()
        for cat_features in categories.values():
            classified.update(cat_features)
        categories['Other'] = [col for col in feature_cols if col not in classified]

        # Display each category
        for category, cols in categories.items():
            if cols:
                print(f"\n🏷️ {category} ({len(cols)} features):")
                print(f"{'-' * 60}")
                for col in sorted(cols):
                    value = ticker_data[col]
                    if pd.isna(value):
                        print(f"   {col:<45}: NaN")
                    elif isinstance(value, (int, float)):
                        if abs(value) < 0.001 and value != 0:
                            print(f"   {col:<45}: {value:.8f}")
                        else:
                            print(f"   {col:<45}: {value:.6f}")
                    else:
                        print(f"   {col:<45}: {value}")

    def _save_detailed_feature_summary(self, features: pd.DataFrame, summary_file: Path):
        """Save comprehensive feature summary to JSON"""

        feature_cols = [col for col in features.columns if col not in ['ticker', 'date']]

        summary = {
            'timestamp': datetime.now().isoformat(),
            'total_tickers': len(features),
            'total_features': len(feature_cols),
            'tickers_tested': features['ticker'].tolist(),
            'feature_names': feature_cols,
            'feature_statistics': {},
            'data_quality': {},
            'feature_categories': {}
        }

        # Categorize features
        categories = {
            'price_features': [col for col in feature_cols if
                               any(x in col.lower() for x in ['price', 'close', 'open', 'high', 'low'])],
            'moving_averages': [col for col in feature_cols if 'sma_' in col],
            'momentum': [col for col in feature_cols if 'momentum_' in col],
            'volatility': [col for col in feature_cols if 'volatility_' in col],
            'rsi': [col for col in feature_cols if 'rsi' in col.lower()],
            'macd': [col for col in feature_cols if 'macd' in col.lower()],
            'bollinger': [col for col in feature_cols if 'bb_' in col],
            'volume': [col for col in feature_cols if 'volume' in col.lower()],
            'cross_timeframe': [col for col in feature_cols if any(x in col for x in ['alignment', 'consistency'])],
            'market_context': [col for col in feature_cols if
                               any(x in col.lower() for x in ['day_of_week', 'month', 'quarter', 'market_'])]
        }

        for category, cols in categories.items():
            summary['feature_categories'][category] = {
                'count': len(cols),
                'features': cols
            }

        # Feature statistics
        numeric_features = features.select_dtypes(include=[np.number])
        for col in numeric_features.columns:
            if col not in ['ticker', 'date']:
                col_stats = {
                    'mean': float(numeric_features[col].mean()),
                    'std': float(numeric_features[col].std()),
                    'min': float(numeric_features[col].min()),
                    'max': float(numeric_features[col].max()),
                    'missing_count': int(features[col].isnull().sum())
                }
                summary['feature_statistics'][col] = col_stats

        # Data quality metrics
        missing_counts = features.isnull().sum()
        summary['data_quality'] = {
            'total_missing_values': int(missing_counts.sum()),
            'features_with_missing': len(missing_counts[missing_counts > 0]),
            'completeness_percentage': float((1 - missing_counts.sum() / (len(features) * len(features.columns))) * 100)
        }

        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"📋 Detailed feature summary saved to: {summary_file}")

    def _save_feature_explanations(self, features: pd.DataFrame, explanation_file: Path):
        """Save human-readable feature explanations"""

        feature_cols = [col for col in features.columns if col not in ['ticker', 'date']]

        explanations = {
            # Price features
            'close_price': 'Current closing price',
            'open_price': 'Current opening price',
            'high_price': 'Current high price',
            'low_price': 'Current low price',
            'daily_range': 'High - Low price range',
            'daily_return': 'Single day return percentage',

            # Moving averages
            'sma_10_value': 'Raw 10-day Simple Moving Average price',
            'sma_10_ratio': 'Price vs 10-day SMA (negative = below SMA)',
            'sma_20_value': 'Raw 20-day Simple Moving Average price',
            'sma_20_ratio': 'Price vs 20-day SMA (negative = below SMA)',
            'sma_50_value': 'Raw 50-day Simple Moving Average price',
            'sma_50_ratio': 'Price vs 50-day SMA (negative = below SMA)',
            'price_above_sma_10': '1 if price above 10-day SMA, 0 if below',
            'price_above_sma_20': '1 if price above 20-day SMA, 0 if below',
            'price_above_sma_50': '1 if price above 50-day SMA, 0 if below',
            'sma_10_distance': 'Price distance from 10-day SMA in dollars',
            'sma_20_distance': 'Price distance from 20-day SMA in dollars',
            'sma_50_distance': 'Price distance from 50-day SMA in dollars',

            # Momentum
            'momentum_5_pct': '5-period percentage return',
            'momentum_10_pct': '10-period percentage return',
            'momentum_20_pct': '20-period percentage return',
            'momentum_5_price': '5-period price change in dollars',
            'momentum_10_price': '10-period price change in dollars',
            'momentum_20_price': '20-period price change in dollars',

            # Volatility
            'volatility_10_pct': '10-period return volatility (std dev)',
            'volatility_20_pct': '20-period return volatility (std dev)',
            'volatility_10_annual': '10-period annualized volatility',
            'volatility_20_annual': '20-period annualized volatility',
            'volatility_10_price': '10-period price volatility (std dev)',
            'volatility_20_price': '20-period price volatility (std dev)',

            # RSI
            'rsi': 'Relative Strength Index (0-100, <30=oversold, >70=overbought)',
            'rsi_oversold': '1 if RSI < 30 (oversold), 0 otherwise',
            'rsi_overbought': '1 if RSI > 70 (overbought), 0 otherwise',

            # MACD
            'macd': 'MACD line (12EMA - 26EMA)',
            'macd_signal': 'MACD signal line (9EMA of MACD)',
            'macd_histogram': 'MACD histogram (MACD - Signal)',
            'macd_bullish': '1 if MACD > Signal (bullish), 0 otherwise',

            # Bollinger Bands
            'bb_upper': 'Upper Bollinger Band value',
            'bb_lower': 'Lower Bollinger Band value',
            'bb_middle': 'Middle Bollinger Band (20-day SMA)',
            'bb_width': 'Bollinger Band width (upper - lower)',
            'bb_position': 'Position within bands (0=lower, 1=upper)',
            'bb_squeeze': 'Band squeeze indicator (width/middle)',
            'bb_upper_distance': 'Distance from upper band in dollars',
            'bb_lower_distance': 'Distance from lower band in dollars',

            # Volume
            'volume': 'Current volume',
            'volume_ratio': 'Current volume vs 20-day average',
            'price_volume_corr': 'Price-volume correlation (-1 to 1)',

            # Pattern recognition
            'higher_highs': '1 if recent highs are trending up',
            'lower_lows': '1 if recent lows are trending down',

            # Cross-timeframe
            'trend_alignment': 'Cross-timeframe trend alignment (0-1)',
            'daily_hourly_alignment': '1 if daily and hourly trends align',
            'hourly_15m_alignment': '1 if hourly and 15m trends align',
            'momentum_consistency': '1 if momentum consistent across timeframes',
            'daily_hourly_momentum_diff': 'Daily vs hourly momentum difference',
            'volume_surge_alignment': 'Volume surge across timeframes (0-1)',
        }

        with open(explanation_file, 'w') as f:
            f.write("FEATURE EXPLANATIONS\n")
            f.write("=" * 60 + "\n\n")

            # Get actual features in the data
            actual_features = [col for col in features.columns if col not in ['ticker', 'date']]

            f.write(f"Total Features Generated: {len(actual_features)}\n\n")

            for feature in sorted(actual_features):
                # Find explanation (handle timeframe suffixes)
                base_feature = feature
                for suffix in ['_1d', '_1h', '_15m', '_5m', '_1wk']:
                    if feature.endswith(suffix):
                        base_feature = feature.replace(suffix, '')
                        break

                explanation = explanations.get(base_feature, 'Custom feature - see code for details')
                f.write(f"{feature:<40}: {explanation}\n")

        print(f"📖 Feature explanations saved to: {explanation_file}")

    def _display_comprehensive_analysis(self, features: pd.DataFrame):
        """Display comprehensive analysis of all features"""

        if features.empty:
            return

        print(f"\n📊 COMPREHENSIVE FEATURE ANALYSIS")
        print(f"=" * 80)

        feature_cols = [col for col in features.columns if col not in ['ticker', 'date']]

        # Basic statistics
        print(f"📈 Overview:")
        print(f"   • Total Tickers: {len(features)}")
        print(f"   • Total Features: {len(feature_cols)}")
        print(f"   • Date: {features['date'].iloc[0] if 'date' in features.columns else 'N/A'}")

        # Feature type breakdown
        timeframe_counts = {}
        for tf in ['1d', '1h', '15m', '5m', '1wk']:
            tf_features = [col for col in feature_cols if f'_{tf}' in col]
            if tf_features:
                timeframe_counts[tf] = len(tf_features)

        if timeframe_counts:
            print(f"\n⏰ Features by Timeframe:")
            for tf, count in timeframe_counts.items():
                print(f"   • {tf:<4}: {count:>3} features")

        # Statistical summary for numeric features
        numeric_features = features.select_dtypes(include=[np.number])
        if len(numeric_features.columns) > 2:  # More than just ticker columns
            print(f"\n📊 Statistical Summary:")
            print(f"   • Mean range: {numeric_features.mean().min():.6f} to {numeric_features.mean().max():.6f}")
            print(f"   • Std range: {numeric_features.std().min():.6f} to {numeric_features.std().max():.6f}")

            # Show most variable features
            feature_variance = numeric_features.var().sort_values(ascending=False)
            non_zero_variance = feature_variance[feature_variance > 0]

            if len(non_zero_variance) > 0:
                print(f"\n🎯 Most Variable Features (top 10):")
                for i, (feature, variance) in enumerate(non_zero_variance.head(10).items(), 1):
                    print(f"   {i:2}. {feature:<35}: {variance:.8f}")

        # Check for potential issues
        print(f"\n🔍 Data Quality Check:")
        missing_counts = features.isnull().sum()
        features_with_missing = missing_counts[missing_counts > 0]

        if len(features_with_missing) > 0:
            print(f"   ⚠️ Features with missing values: {len(features_with_missing)}")
            for feature, count in features_with_missing.head(5).items():
                print(f"      • {feature}: {count} missing")
        else:
            print(f"   ✅ No missing values found!")

        # Check for constant features
        if len(numeric_features.columns) > 2:
            constant_features = []
            for col in feature_cols:
                if col in numeric_features.columns:
                    if numeric_features[col].nunique() <= 1:
                        constant_features.append(col)

            if constant_features:
                print(f"   ⚠️ Constant features: {len(constant_features)}")
                for feature in constant_features[:5]:
                    print(f"      • {feature}")
            else:
                print(f"   ✅ No constant features found!")

    def show_all_features_for_ticker(self, ticker: str, target_date: str = None, save_csv: bool = True):
        """Convenience method to show ALL features for a single ticker"""

        return self.test_specific_tickers(
            tickers=[ticker],
            target_date=target_date,
            save_csv=save_csv,
            show_all_features=True
        )

    def _display_feature_analysis(self, features: pd.DataFrame):
        """Display detailed analysis of generated features"""

        if features.empty:
            return

        print(f"\n📊 FEATURE ANALYSIS")
        print(f"=" * 60)

        # Basic info
        print(f"Tickers analyzed: {len(features)}")
        print(f"Features per ticker: {len(features.columns) - 2}")
        print(f"Date range: {features['date'].iloc[0] if 'date' in features.columns else 'N/A'}")

        # Feature categories (based on common naming patterns)
        feature_cols = [col for col in features.columns if col not in ['ticker', 'date']]

        categories = {
            'Price Features': [col for col in feature_cols if
                               any(x in col.lower() for x in ['price', 'close', 'open', 'high', 'low'])],
            'Moving Averages': [col for col in feature_cols if any(x in col.lower() for x in ['ma_', 'sma_', 'ema_'])],
            'Volume Features': [col for col in feature_cols if 'volume' in col.lower()],
            'Volatility Features': [col for col in feature_cols if
                                    any(x in col.lower() for x in ['vol', 'std', 'atr'])],
            'Technical Indicators': [col for col in feature_cols if
                                     any(x in col.lower() for x in ['rsi', 'macd', 'bb_', 'stoch'])],
            'Returns': [col for col in feature_cols if 'return' in col.lower()],
            'Cross-Timeframe': [col for col in feature_cols if
                                any(x in col for x in ['1h_', '15m_', '5m_', '1d_', '1wk_'])],
            'Other': []
        }

        # Add remaining features to "Other"
        classified = set()
        for cat_features in categories.values():
            classified.update(cat_features)
        categories['Other'] = [col for col in feature_cols if col not in classified]

        print(f"\n🏷️ Feature Categories:")
        for category, cols in categories.items():
            if cols:
                print(f"   • {category}: {len(cols)} features")

        # Show feature statistics
        print(f"\n📈 Feature Statistics:")
        numeric_features = features.select_dtypes(include=[np.number])

        if len(numeric_features.columns) > 0:
            print(f"   • Mean values range: {numeric_features.mean().min():.4f} to {numeric_features.mean().max():.4f}")
            print(
                f"   • Standard deviation range: {numeric_features.std().min():.4f} to {numeric_features.std().max():.4f}")

        # Check for missing values
        missing_counts = features.isnull().sum()
        features_with_missing = missing_counts[missing_counts > 0]

        if len(features_with_missing) > 0:
            print(f"\n⚠️ Features with missing values:")
            for feature, count in features_with_missing.items():
                print(f"   • {feature}: {count} missing ({count / len(features) * 100:.1f}%)")
        else:
            print(f"\n✅ No missing values found!")

        # Show sample values for each ticker
        print(f"\n🎯 Sample Feature Values by Ticker:")
        print(f"{'-' * 80}")

        for ticker in features['ticker'].unique():
            ticker_data = features[features['ticker'] == ticker].iloc[0]
            print(f"\n📈 {ticker}:")

            # Show a selection of key features
            key_features = [col for col in feature_cols[:8]]  # First 8 features
            for feature in key_features:
                if feature in ticker_data:
                    value = ticker_data[feature]
                    if pd.isna(value):
                        print(f"   {feature:<25}: NaN")
                    elif isinstance(value, (int, float)):
                        print(f"   {feature:<25}: {value:.6f}")
                    else:
                        print(f"   {feature:<25}: {value}")

            if len(feature_cols) > 8:
                print(f"   ... and {len(feature_cols) - 8} more features")

    def _save_feature_summary(self, features: pd.DataFrame, summary_file: Path):
        """Save detailed feature summary to JSON"""

        feature_cols = [col for col in features.columns if col not in ['ticker', 'date']]

        summary = {
            'timestamp': datetime.now().isoformat(),
            'total_tickers': len(features),
            'total_features': len(feature_cols),
            'tickers_tested': features['ticker'].tolist(),
            'feature_names': feature_cols,
            'feature_statistics': {},
            'data_quality': {}
        }

        # Feature statistics
        numeric_features = features.select_dtypes(include=[np.number])
        for col in numeric_features.columns:
            if col not in ['ticker', 'date']:
                summary['feature_statistics'][col] = {
                    'mean': float(numeric_features[col].mean()),
                    'std': float(numeric_features[col].std()),
                    'min': float(numeric_features[col].min()),
                    'max': float(numeric_features[col].max()),
                    'missing_count': int(features[col].isnull().sum())
                }

        # Data quality metrics
        missing_counts = features.isnull().sum()
        summary['data_quality'] = {
            'total_missing_values': int(missing_counts.sum()),
            'features_with_missing': len(missing_counts[missing_counts > 0]),
            'completeness_percentage': float((1 - missing_counts.sum() / (len(features) * len(features.columns))) * 100)
        }

        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"📋 Feature summary saved to: {summary_file}")

    def inspect_ticker_features(self, ticker: str, target_date: str = None, detailed: bool = True):
        """Detailed inspection of features for a single ticker"""

        if self.feature_generator is None:
            print("❌ Feature generator not available")
            return

        if target_date is None:
            target_date = datetime.now().strftime('%Y-%m-%d')

        print(f"\n🔍 DETAILED FEATURE INSPECTION: {ticker}")
        print(f"=" * 60)

        # First check data availability
        availability = self.check_ticker_availability(ticker)
        available_timeframes = [tf for tf, info in availability.items() if info.get('status') == 'available']

        if not available_timeframes:
            print(f"❌ No data found for {ticker} in any timeframe")
            return

        print(f"📊 Data Available: {', '.join(available_timeframes)} timeframes")

        try:
            # Try single ticker method first
            if hasattr(self.feature_generator, 'generate_features_for_ticker'):
                ticker_features = self.feature_generator.generate_features_for_ticker(
                    ticker=ticker,
                    target_date=target_date,
                    lookback_days=252
                )
            else:
                # Fallback to all tickers method
                print("   ⚠️ Using generate_features_for_all_tickers (slower)...")
                all_features = self.feature_generator.generate_features_for_all_tickers(
                    target_date=target_date,
                    lookback_days=252
                )
                ticker_features = all_features[
                    all_features['ticker'] == ticker] if not all_features.empty else pd.DataFrame()

            if ticker_features is None or ticker_features.empty:
                print(f"❌ No features generated for {ticker}")

                # Show database schema for debugging
                schema = self.check_database_schema("1d")
                if schema['exists']:
                    print(f"🔍 Database Schema Debug:")
                    print(f"   Columns: {', '.join(schema['columns'])}")
                    if schema['sample_data'] is not None:
                        print(f"   Sample data:")
                        print(schema['sample_data'].head(2))
                return

            ticker_data = ticker_features.iloc[0]
            feature_cols = [col for col in ticker_features.columns if col not in ['ticker', 'date']]

            print(f"📊 Basic Info:")
            print(f"   • Ticker: {ticker}")
            print(f"   • Date: {ticker_data.get('date', 'N/A')}")
            print(f"   • Total Features: {len(feature_cols)}")

            if detailed:
                print(f"\n📈 All Features for {ticker}:")
                print(f"{'-' * 60}")

                # Group features by category for better display
                categories = {
                    'Price & Returns': [col for col in feature_cols if
                                        any(x in col.lower() for x in ['price', 'return', 'close', 'open'])],
                    'Moving Averages': [col for col in feature_cols if
                                        any(x in col.lower() for x in ['ma_', 'sma_', 'ema_'])],
                    'Volume': [col for col in feature_cols if 'volume' in col.lower()],
                    'Volatility': [col for col in feature_cols if any(x in col.lower() for x in ['vol', 'std', 'atr'])],
                    'Technical Indicators': [col for col in feature_cols if
                                             any(x in col.lower() for x in ['rsi', 'macd', 'bb_', 'stoch'])],
                    'Cross-Timeframe': [col for col in feature_cols if
                                        any(x in col for x in ['1h_', '15m_', '5m_', '1d_', '1wk_'])],
                }

                # Add remaining features to "Other"
                classified = set()
                for cat_features in categories.values():
                    classified.update(cat_features)
                categories['Other'] = [col for col in feature_cols if col not in classified]

                for category, cols in categories.items():
                    if cols:
                        print(f"\n🏷️ {category} ({len(cols)} features):")
                        for col in sorted(cols):
                            value = ticker_data[col]
                            if pd.isna(value):
                                print(f"   {col:<35}: NaN")
                            elif isinstance(value, (int, float)):
                                print(f"   {col:<35}: {value:.6f}")
                            else:
                                print(f"   {col:<35}: {value}")
            else:
                # Just show summary
                print(f"\n📋 Feature Summary (first 15 features):")
                for col in feature_cols[:15]:
                    value = ticker_data[col]
                    if pd.isna(value):
                        print(f"   {col:<25}: NaN")
                    elif isinstance(value, (int, float)):
                        print(f"   {col:<25}: {value:.6f}")
                    else:
                        print(f"   {col:<25}: {value}")

                if len(feature_cols) > 15:
                    print(f"   ... and {len(feature_cols) - 15} more features")

        except Exception as e:
            print(f"❌ Error inspecting {ticker}: {e}")

    def quick_feature_check(self, ticker: str):
        """Quick feature check for a single ticker"""

        if self.feature_generator is None:
            print("❌ Feature generator not available")
            return

        print(f"⚡ Quick check for {ticker}...")

        # First check if ticker exists
        availability = self.check_ticker_availability(ticker)
        available_timeframes = [tf for tf, info in availability.items() if info.get('status') == 'available']

        if not available_timeframes:
            print(f"❌ No data found for {ticker} in any database")
            return

        print(f"📊 {ticker} data available in: {', '.join(available_timeframes)}")

        try:
            target_date = datetime.now().strftime('%Y-%m-%d')

            # Try single ticker method
            if hasattr(self.feature_generator, 'generate_features_for_ticker'):
                ticker_features = self.feature_generator.generate_features_for_ticker(
                    ticker=ticker,
                    target_date=target_date,
                    lookback_days=60  # Shorter lookback for quick check
                )
            else:
                print("   ⚠️ Using slower all-tickers method...")
                all_features = self.feature_generator.generate_features_for_all_tickers(
                    target_date=target_date,
                    lookback_days=60
                )
                ticker_features = all_features[
                    all_features['ticker'] == ticker] if not all_features.empty else pd.DataFrame()

            if ticker_features is None or ticker_features.empty:
                print(f"❌ No features generated for {ticker}")

                # Show debugging info
                schema = self.check_database_schema("1d")
                print(f"🔍 Debug Info:")
                print(f"   Database columns: {', '.join(schema['columns'])}")
                return

            ticker_data = ticker_features.iloc[0]
            feature_cols = [col for col in ticker_features.columns if col not in ['ticker', 'date']]

            print(f"✅ Found {len(feature_cols)} features for {ticker}")

            # Show key metrics
            key_metrics = ['close_price', 'volume', 'rsi_14', 'ma_20', 'volatility_20d']
            available_metrics = [col for col in feature_cols if any(metric in col.lower() for metric in key_metrics)]

            if available_metrics:
                print(f"🔑 Key Metrics:")
                for metric in available_metrics[:5]:
                    value = ticker_data[metric]
                    print(f"   {metric}: {value:.4f}" if not pd.isna(value) else f"   {metric}: NaN")
            else:
                print(f"🔑 First 5 Features:")
                for col in feature_cols[:5]:
                    value = ticker_data[col]
                    print(f"   {col}: {value:.4f}" if not pd.isna(value) else f"   {col}: NaN")

        except Exception as e:
            print(f"❌ Error in quick check: {e}")

            # Show database schema for debugging
            schema = self.check_database_schema("1d")
            print(f"🔍 Database Schema:")
            print(f"   Columns: {', '.join(schema['columns'])}")

    def batch_test_popular_tickers(self, save_csv: bool = True) -> pd.DataFrame:
        """Test features for a batch of popular tickers"""

        popular_tickers = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA',
            'NVDA', 'META', 'NFLX', 'CRM', 'ADBE',
            'SPY', 'QQQ', 'IWM', 'VTI', 'VOO'
        ]

        print(f"🚀 Batch testing popular tickers...")

        return self.test_specific_tickers(
            tickers=popular_tickers,
            save_csv=save_csv
        )

    def compare_tickers(self, tickers: list, target_date: str = None) -> pd.DataFrame:
        """Compare features across multiple tickers side by side"""

        features = self.test_specific_tickers(tickers, target_date, save_csv=False)

        if features.empty:
            return features

        print(f"\n🔄 TICKER COMPARISON")
        print(f"=" * 80)

        feature_cols = [col for col in features.columns if col not in ['ticker', 'date']]

        # Create comparison matrix
        comparison = features.set_index('ticker')[feature_cols].T

        # Save comparison
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        comp_file = self.output_dir / f"ticker_comparison_{timestamp}.csv"
        comparison.to_csv(comp_file)
        print(f"💾 Ticker comparison saved to: {comp_file}")

        # Show key differences
        print(f"\n📊 Key Feature Differences:")
        for feature in feature_cols[:10]:  # Show first 10 features
            if feature in comparison.index:
                row = comparison.loc[feature]
                if row.dtype in ['float64', 'int64']:
                    print(
                        f"   {feature:<25}: min={row.min():.4f}, max={row.max():.4f}, range={row.max() - row.min():.4f}")

        return comparison

    def test_historical_features(self,
                                 tickers: list,
                                 days_back: list = [1, 7, 30],
                                 save_csv: bool = True) -> dict:
        """Test feature generation for historical dates"""

        print(f"📅 Testing historical feature generation...")
        print(f"🎯 Tickers: {', '.join(tickers)}")
        print(f"📆 Days back: {days_back}")

        historical_features = {}

        for days in days_back:
            test_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
            print(f"\n🔄 Testing date: {test_date} ({days} days ago)")

            features = self.test_specific_tickers(
                tickers=tickers,
                target_date=test_date,
                save_csv=False
            )

            if not features.empty:
                historical_features[test_date] = features
                print(f"✅ Generated features for {len(features)} tickers")
            else:
                print(f"❌ No features generated for {test_date}")

        # Save combined historical data
        if save_csv and historical_features:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

            for date, features in historical_features.items():
                output_file = self.output_dir / f"historical_features_{date}_{timestamp}.csv"
                features.to_csv(output_file, index=False)
                print(f"💾 Historical features saved: {output_file}")

        return historical_features

    def validate_features(self, features: pd.DataFrame) -> dict:
        """Validate feature quality and identify potential issues"""

        validation_results = {
            'timestamp': datetime.now().isoformat(),
            'overall_status': 'passed',
            'checks': {},
            'warnings': [],
            'errors': []
        }

        if features.empty:
            validation_results['overall_status'] = 'failed'
            validation_results['errors'].append("No features to validate")
            return validation_results

        feature_cols = [col for col in features.columns if col not in ['ticker', 'date']]

        # Check 1: Missing values
        missing_counts = features[feature_cols].isnull().sum()
        high_missing = missing_counts[missing_counts > len(features) * 0.5]

        validation_results['checks']['missing_values'] = {
            'total_missing': int(missing_counts.sum()),
            'features_with_high_missing': len(high_missing),
            'status': 'passed' if len(high_missing) == 0 else 'warning'
        }

        if len(high_missing) > 0:
            validation_results['warnings'].append(f"{len(high_missing)} features have >50% missing values")

        # Check 2: Infinite values
        numeric_features = features.select_dtypes(include=[np.number])
        inf_counts = np.isinf(numeric_features).sum()
        features_with_inf = inf_counts[inf_counts > 0]

        validation_results['checks']['infinite_values'] = {
            'features_with_inf': len(features_with_inf),
            'status': 'passed' if len(features_with_inf) == 0 else 'error'
        }

        if len(features_with_inf) > 0:
            validation_results['errors'].append(f"{len(features_with_inf)} features contain infinite values")
            validation_results['overall_status'] = 'failed'

        # Check 3: Constant features
        constant_features = []
        for col in feature_cols:
            if features[col].dtype in ['float64', 'int64']:
                if features[col].nunique() <= 1:
                    constant_features.append(col)

        validation_results['checks']['constant_features'] = {
            'count': len(constant_features),
            'features': constant_features,
            'status': 'passed' if len(constant_features) == 0 else 'warning'
        }

        if constant_features:
            validation_results['warnings'].append(f"{len(constant_features)} features are constant")

        # Check 4: Feature ranges
        extreme_ranges = []
        for col in feature_cols:
            if features[col].dtype in ['float64', 'int64']:
                feature_range = features[col].max() - features[col].min()
                if feature_range > 1e6 or (feature_range > 0 and feature_range < 1e-6):
                    extreme_ranges.append(col)

        validation_results['checks']['feature_ranges'] = {
            'extreme_ranges_count': len(extreme_ranges),
            'features': extreme_ranges,
            'status': 'passed' if len(extreme_ranges) == 0 else 'warning'
        }

        if extreme_ranges:
            validation_results['warnings'].append(f"{len(extreme_ranges)} features have extreme ranges")

        return validation_results


def main():
    """Main function for feature testing"""

    parser = argparse.ArgumentParser(description="Feature Testing and Inspection Tool")
    parser.add_argument('--db-root', default='data/db', help='Root directory for database files')
    parser.add_argument('--tickers', nargs='+', help='Specific tickers to test (e.g., AAPL MSFT GOOGL)')
    parser.add_argument('--date', help='Target date for features (YYYY-MM-DD)')
    parser.add_argument('--lookback', type=int, default=252, help='Lookback days for features')
    parser.add_argument('--inspect', help='Detailed inspection of single ticker')
    parser.add_argument('--quick', help='Quick check for single ticker')
    parser.add_argument('--popular', action='store_true', help='Test popular tickers batch')
    parser.add_argument('--compare', nargs='+', help='Compare features across tickers')
    parser.add_argument('--historical', nargs='+', help='Test historical features for tickers')
    parser.add_argument('--no-save', action='store_true', help='Don\'t save CSV files')
    parser.add_argument('--check-schema', help='Check database schema for timeframe (e.g., 1d, 5m)')
    parser.add_argument('--check-data', help='Check data availability for specific ticker')

    args = parser.parse_args()

    try:
        tester = FeatureTester(args.db_root)

        if args.check_schema:
            # Check database schema
            schema = tester.check_database_schema(args.check_schema)
            print(f"\n📋 Database Schema: {args.check_schema}")
            print(f"=" * 50)
            print(f"File: {schema['db_path']}")
            print(f"Exists: {schema['exists']}")

            if schema['exists']:
                print(f"Columns: {', '.join(schema['columns'])}")
                print(f"Tickers: {schema['ticker_count']:,}")

                if schema['sample_data'] is not None:
                    print(f"\nSample Data:")
                    print(schema['sample_data'])

                if 'error' in schema:
                    print(f"Error: {schema['error']}")

        elif args.check_data:
            # Check data availability for ticker
            availability = tester.check_ticker_availability(args.check_data)
            print(f"\n📊 Data Availability: {args.check_data}")
            print(f"=" * 50)

            for timeframe, info in availability.items():
                status = info['status']
                if status == 'available':
                    print(
                        f"✅ {timeframe:<4}: {info['records']:>6,} records | {info['date_range'][0]} to {info['date_range'][1]}")
                elif status == 'no_data':
                    print(f"❌ {timeframe:<4}: No data found")
                elif status == 'db_missing':
                    print(f"❌ {timeframe:<4}: Database file missing")
                else:
                    print(f"❌ {timeframe:<4}: {status}")

        elif args.quick:
            # Quick feature check
            tester.quick_feature_check(args.quick)

        elif args.inspect:
            # Detailed single ticker inspection
            tester.inspect_ticker_features(args.inspect, args.date, detailed=True)

        elif args.popular:
            # Test popular tickers
            features = tester.batch_test_popular_tickers(save_csv=not args.no_save)

            if not features.empty:
                validation = tester.validate_features(features)
                print(f"\n✅ Feature validation: {validation['overall_status']}")
                if validation['warnings']:
                    for warning in validation['warnings']:
                        print(f"⚠️ {warning}")

        elif args.compare and len(args.compare) >= 2:
            # Compare tickers
            tester.compare_tickers(args.compare, args.date)

        elif args.historical:
            # Test historical features
            tester.test_historical_features(
                tickers=args.historical,
                save_csv=not args.no_save
            )

        elif args.tickers:
            # Test specific tickers with full feature display
            features = tester.test_specific_tickers(
                tickers=args.tickers,
                target_date=args.date,
                lookback_days=args.lookback,
                save_csv=not args.no_save,
                show_all_features=True  # Show ALL features
            )

            if not features.empty:
                # Run validation
                validation = tester.validate_features(features)
                print(f"\n🔍 Feature Validation Results:")
                print(f"Overall Status: {validation['overall_status'].upper()}")

                if validation['warnings']:
                    print(f"Warnings:")
                    for warning in validation['warnings']:
                        print(f"   ⚠️ {warning}")

                if validation['errors']:
                    print(f"Errors:")
                    for error in validation['errors']:
                        print(f"   ❌ {error}")

                # Show CSV file location again
                print(f"\n💾 Complete feature data saved to CSV in: feature_tests/ directory")

        else:
            # Show usage examples
            print(f"🧪 Feature Testing Tool")
            print(f"=" * 50)
            print(f"")
            print(f"Diagnostic Commands:")
            print(f"  --check-schema 1d      Check database schema for 1d timeframe")
            print(f"  --check-data AAPL      Check data availability for AAPL")
            print(f"")
            print(f"Feature Testing Commands:")
            print(f"  --tickers AAPL MSFT    Test specific tickers (shows ALL features)")
            print(f"  --quick AAPL           Quick check for single ticker")
            print(f"  --inspect NVDA         Detailed inspection")
            print(f"  --popular              Test popular tickers batch")
            print(f"  --compare AAPL MSFT    Compare tickers side by side")
            print(f"  --historical AAPL      Test historical features")
            print(f"")
            print(f"Examples:")
            print(f"  python test_features.py --check-data AAPL")
            print(f"  python test_features.py --check-schema 1d")
            print(f"  python test_features.py --tickers AAPL")
            print(f"  python test_features.py --quick TSLA")
            print(f"")
            print(f"💡 Use --tickers AAPL to see ALL features and save to CSV")
            print(f"💡 Start with --check-data and --check-schema to diagnose issues")

    except KeyboardInterrupt:
        print(f"\n🛑 Feature testing stopped by user")
    except Exception as e:
        print(f"❌ Feature testing error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()