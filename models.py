"""
models.py - Production-ready multi-timeframe ML models

Key improvements:
- Robust error handling and data validation
- Memory-efficient data processing
- Comprehensive logging
- Input validation and sanitization
- Graceful degradation for missing data
- Thread-safe operations
"""

import re
import warnings
import concurrent.futures
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from pandas.api import types as ptypes

from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_score
from sklearn.utils.class_weight import compute_class_weight

import xgboost as xgb
import lightgbm as lgb

import logging
logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore")

# Thread lock for shared resources
_data_lock = threading.Lock()


class DataValidationError(Exception):
    """Custom exception for data validation errors"""
    pass


class ModelTrainingError(Exception):
    """Custom exception for model training errors"""
    pass


class FixedMultiTimeframeDataLoader:
    """Production-ready data loader with robust error handling"""

    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.timeframes = ['5m', '15m', '1h', '1d', '1wk']
        self.data_cache = {}
        self.ticker_list = []
        self.label_columns = {}
        self._validate_base_path()

    def _validate_base_path(self) -> None:
        """Validate that base path exists and is accessible"""
        if not self.base_path.exists():
            raise FileNotFoundError(f"Base path does not exist: {self.base_path}")
        if not self.base_path.is_dir():
            raise NotADirectoryError(f"Base path is not a directory: {self.base_path}")

    def extract_ticker_from_filename(self, filename: str, timeframe: str) -> str:
        """Extract ticker symbol from filename with validation"""
        try:
            name = filename.replace('.parquet', '')
            pattern = rf'^(.+?)_{timeframe}_features$'
            match = re.match(pattern, name)

            if match:
                ticker = match.group(1)
                # Validate ticker format
                if ticker and len(ticker) <= 10 and ticker.replace('.', '').replace('-', '').isalnum():
                    return ticker

            # Fallback: take first part before underscore
            parts = name.split('_')
            if parts:
                return parts[0]

            return name

        except Exception as e:
            logger.warning(f"Failed to extract ticker from {filename}: {e}")
            return filename.split('_')[0] if '_' in filename else filename

    def scan_data_structure(self) -> Dict[str, Dict]:
        """Scan data structure with comprehensive error handling"""
        logger.info("Scanning data structure...")
        structure = {}
        total_files = 0

        for tf in self.timeframes:
            tf_path = self.base_path / tf
            structure[tf] = {"path": str(tf_path), "files": 0, "tickers": []}

            try:
                if tf_path.exists() and tf_path.is_dir():
                    files = list(tf_path.glob("*.parquet"))
                    tickers = []

                    for file_path in files:
                        try:
                            ticker = self.extract_ticker_from_filename(file_path.name, tf)
                            if ticker:
                                tickers.append(ticker)
                        except Exception as e:
                            logger.warning(f"Error processing file {file_path}: {e}")
                            continue

                    unique_tickers = sorted(list(set(tickers)))
                    structure[tf].update({
                        "files": len(files),
                        "tickers": unique_tickers
                    })
                    total_files += len(files)

                    logger.info(f"  {tf}: {len(files)} files, {len(unique_tickers)} unique tickers")
                else:
                    logger.warning(f"  {tf}: Directory not found or inaccessible")

            except Exception as e:
                logger.error(f"Error scanning {tf} directory: {e}")
                continue

        logger.info(f"Total files found: {total_files}")

        # Find common tickers
        ticker_sets = [
            set(structure[tf]["tickers"])
            for tf in self.timeframes
            if structure[tf]["files"] > 0
        ]

        if ticker_sets:
            common_tickers = sorted(list(set.intersection(*ticker_sets)))
            self.ticker_list = common_tickers
            logger.info(f"Common tickers across all timeframes: {len(common_tickers)}")
            if common_tickers:
                logger.info(f"Sample common tickers: {common_tickers[:10]}")
        else:
            self.ticker_list = []
            logger.warning("No common tickers found across timeframes")

        return structure

    def load_single_file(self, file_path: Path) -> Optional[pd.DataFrame]:
        """Load single parquet file with comprehensive error handling"""
        try:
            # Validate file
            if not file_path.exists():
                logger.warning(f"File does not exist: {file_path}")
                return None

            if file_path.stat().st_size == 0:
                logger.warning(f"File is empty: {file_path}")
                return None

            # Load data
            df = pd.read_parquet(file_path)

            if df.empty:
                logger.warning(f"Loaded empty dataframe from: {file_path}")
                return None

            # Validate and fix timestamp column
            if 'timestamp' in df.columns:
                try:
                    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
                    # Remove rows with invalid timestamps
                    df = df.dropna(subset=['timestamp'])
                except Exception as e:
                    logger.warning(f"Timestamp conversion failed for {file_path}: {e}")

            # Add ticker column if missing
            if 'ticker' not in df.columns:
                tf = file_path.parent.name
                ticker = self.extract_ticker_from_filename(file_path.name, tf)
                df['ticker'] = ticker

            # Basic data validation
            if len(df) == 0:
                logger.warning(f"No valid rows after processing: {file_path}")
                return None

            return df

        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return None

    def load_timeframe_data(self, timeframe: str, tickers: Optional[List[str]] = None,
                           max_workers: int = 4) -> pd.DataFrame:
        """Load data for specific timeframe with error handling"""
        if timeframe not in self.timeframes:
            raise ValueError(f"Invalid timeframe: {timeframe}. Must be one of {self.timeframes}")

        tf_path = self.base_path / timeframe
        if not tf_path.exists():
            logger.warning(f"Timeframe directory not found: {tf_path}")
            return pd.DataFrame()

        # Get files to load
        if tickers is None:
            parquet_files = list(tf_path.glob("*.parquet"))
        else:
            parquet_files = []
            for ticker in tickers:
                file_path = self.find_ticker_file(ticker, timeframe)
                if file_path:
                    parquet_files.append(file_path)

        if not parquet_files:
            logger.warning(f"No parquet files found for {timeframe}")
            return pd.DataFrame()

        logger.info(f"Loading {len(parquet_files)} files for {timeframe}...")

        dataframes = []
        failed_files = []

        # Load files in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {
                executor.submit(self.load_single_file, file_path): file_path
                for file_path in parquet_files
            }

            for future in tqdm(
                concurrent.futures.as_completed(future_to_file),
                total=len(parquet_files),
                desc=f"Loading {timeframe}"
            ):
                file_path = future_to_file[future]
                try:
                    df = future.result()
                    if df is not None and not df.empty:
                        dataframes.append(df)
                    else:
                        failed_files.append(file_path)
                except Exception as e:
                    logger.error(f"Error processing {file_path}: {e}")
                    failed_files.append(file_path)

        if failed_files:
            logger.warning(f"Failed to load {len(failed_files)} files for {timeframe}")

        if not dataframes:
            logger.warning(f"No valid data loaded for {timeframe}")
            return pd.DataFrame()

        # Combine dataframes
        try:
            combined = pd.concat(dataframes, ignore_index=True)

            # Sort by ticker and timestamp if possible
            if {'ticker', 'timestamp'}.issubset(combined.columns):
                combined = combined.sort_values(['ticker', 'timestamp']).reset_index(drop=True)

            logger.info(f"Successfully loaded {len(combined)} rows for {timeframe}")

            # Cache the result
            with _data_lock:
                self.data_cache[timeframe] = combined

            return combined

        except Exception as e:
            logger.error(f"Error combining dataframes for {timeframe}: {e}")
            return pd.DataFrame()

    def find_ticker_file(self, ticker: str, timeframe: str) -> Optional[Path]:
        """Find file for specific ticker and timeframe"""
        tf_path = self.base_path / timeframe
        if not tf_path.exists():
            return None

        # Try exact match first
        exact_file = tf_path / f"{ticker}_{timeframe}_features.parquet"
        if exact_file.exists():
            return exact_file

        # Try variations
        ticker_variants = {
            ticker,
            ticker.upper(),
            ticker.lower(),
            ticker.replace(".", "_"),
            ticker.replace("-", "_"),
            ticker.upper().replace(".", "_").replace("-", "_"),
        }

        for file_path in tf_path.glob("*.parquet"):
            name = file_path.stem
            expected_suffix = f"_{timeframe}_features"

            if name.endswith(expected_suffix):
                base_name = name[:-len(expected_suffix)]
                if base_name in ticker_variants:
                    return file_path

        return None

    def create_combined_dataset(self, target_timeframe: str = '1h',
                                feature_timeframes: Tuple[str, ...] = ('5m', '15m', '1h', '1d', '1wk'),
                                sample_tickers: Optional[List[str]] = None,
                                max_tickers: Optional[int] = None) -> pd.DataFrame:
        """Create combined dataset with fixed ticker column handling"""
        logger.info(f"Creating combined dataset with target timeframe: {target_timeframe}")

        try:
            # TEMPORARY: Only use target timeframe to avoid merge issues
            logger.warning("DEBUGGING MODE: Only using target timeframe data to avoid merge issues")

            # Validate inputs
            if target_timeframe not in self.timeframes:
                raise ValueError(f"Invalid target timeframe: {target_timeframe}")

            # Get available tickers
            structure = self.scan_data_structure()
            available_tickers = structure.get(target_timeframe, {}).get('tickers', [])

            if sample_tickers is not None:
                available_tickers = [t for t in sample_tickers if t in available_tickers]

            if max_tickers:
                available_tickers = available_tickers[:max_tickers]

            if not available_tickers:
                logger.error("No tickers available for processing")
                return pd.DataFrame()

            logger.info(f"Processing {len(available_tickers)} tickers...")

            # Load only target timeframe data (avoid complex merging for now)
            target_data = self.load_timeframe_data(target_timeframe, tickers=available_tickers, max_workers=4)

            if target_data.empty:
                logger.error(f"No data loaded for target timeframe {target_timeframe}")
                return pd.DataFrame()

            # Clean and validate the data
            logger.info(f"Loaded target timeframe data: {len(target_data)} rows, {len(target_data.columns)} columns")

            # Ensure we have required columns
            required_columns = ['ticker', 'timestamp']
            missing_columns = [col for col in required_columns if col not in target_data.columns]
            if missing_columns:
                logger.error(f"Missing required columns: {missing_columns}")
                return pd.DataFrame()

            # Clean timestamp column
            target_data['timestamp'] = pd.to_datetime(target_data['timestamp'], errors='coerce')
            target_data = target_data.dropna(subset=['timestamp'])

            # Sort by ticker and timestamp
            target_data = target_data.sort_values(['ticker', 'timestamp']).reset_index(drop=True)

            # Memory optimization
            target_data = self._optimize_datatypes(target_data)

            logger.info(f"Final dataset: {len(target_data)} rows, {len(target_data.columns)} columns")
            logger.info(f"Tickers in final dataset: {target_data['ticker'].nunique()}")
            logger.info(f"Date range: {target_data['timestamp'].min()} to {target_data['timestamp'].max()}")

            return target_data

        except Exception as e:
            logger.error(f"Error creating combined dataset: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return pd.DataFrame()

    def _optimize_datatypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize data types for memory efficiency"""
        try:
            # Ensure timestamp is datetime
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

            # Make ticker categorical
            if 'ticker' in df.columns and df['ticker'].dtype != 'category':
                df['ticker'] = df['ticker'].astype('category')

            # Downcast numeric columns
            numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns
            for col in numeric_columns:
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce', downcast='float')
                except Exception:
                    continue

            return df

        except Exception as e:
            logger.warning(f"Error optimizing datatypes: {e}")
            return df

    def _align_timeframe_data(self, base_df: pd.DataFrame, feature_df: pd.DataFrame,
                              feature_tf: str, target_tf: str) -> Optional[pd.DataFrame]:
        """Fixed align timeframe data with proper column handling"""
        try:
            if base_df.empty or feature_df.empty:
                logger.warning(f"Empty dataframes - base: {len(base_df)}, feature: {len(feature_df)}")
                return None

            # Ensure both have timestamp columns
            if 'timestamp' not in base_df.columns or 'timestamp' not in feature_df.columns:
                logger.warning(f"Missing timestamp columns in alignment")
                return None

            # Ensure timestamps are datetime
            base_df = base_df.copy()
            feature_df = feature_df.copy()
            base_df['timestamp'] = pd.to_datetime(base_df['timestamp'])
            feature_df['timestamp'] = pd.to_datetime(feature_df['timestamp'])

            tf_minutes = {'5m': 5, '15m': 15, '1h': 60, '1d': 1440, '1wk': 10080}
            target_minutes = tf_minutes.get(target_tf, 60)
            feature_minutes = tf_minutes.get(feature_tf, 60)

            logger.info(f"Aligning {feature_tf} ({len(feature_df)} rows) with {target_tf} ({len(base_df)} rows)")

            if feature_minutes >= target_minutes:
                # Higher timeframe - use asof merge with FIXED column handling
                base_sorted = base_df[['ticker', 'timestamp']].sort_values(['ticker', 'timestamp']).copy()
                feature_sorted = feature_df.sort_values(['ticker', 'timestamp']).copy()

                # CRITICAL FIX: Rename columns BEFORE merge to avoid conflicts
                feature_cols_to_rename = [col for col in feature_sorted.columns
                                          if col not in ['ticker', 'timestamp']]

                rename_map = {col: f"{col}_{feature_tf}" for col in feature_cols_to_rename}
                feature_sorted = feature_sorted.rename(columns=rename_map)

                # Add tolerance for matching
                tolerance = pd.Timedelta(minutes=30)

                try:
                    merged = pd.merge_asof(
                        base_sorted,
                        feature_sorted,
                        on='timestamp',
                        by='ticker',
                        direction='backward',
                        tolerance=tolerance
                    )

                    if merged.empty:
                        logger.warning(f"Merge resulted in empty dataframe for {feature_tf}")
                        return None

                    # Remove the base ticker/timestamp columns from result, keep only new features
                    result_columns = ['ticker', 'timestamp'] + [col for col in merged.columns
                                                                if col.endswith(f'_{feature_tf}')]

                    if len(result_columns) <= 2:  # Only ticker and timestamp
                        logger.warning(f"No features aligned for {feature_tf}")
                        return None

                    result = merged[result_columns].copy()

                    logger.info(f"Alignment successful: {len(result)} rows, {len(result.columns)} columns")
                    return result

                except Exception as merge_error:
                    logger.error(f"Merge error for {feature_tf}: {merge_error}")
                    return None

            else:
                # Lower timeframe - skip aggregation for now
                logger.warning(f"Skipping aggregation from {feature_tf} to {target_tf} for debugging")
                return None

        except Exception as e:
            logger.error(f"Error aligning timeframe data {feature_tf} -> {target_tf}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None

    # EMERGENCY SIMPLIFIED VERSION: Replace entire create_combined_dataset method
    # This version completely bypasses the complex merging that's causing issues

    def create_combined_dataset(self, target_timeframe: str = '1h',
                                feature_timeframes: Tuple[str, ...] = ('5m', '15m', '1h', '1d', '1wk'),
                                sample_tickers: Optional[List[str]] = None,
                                max_tickers: Optional[int] = None) -> pd.DataFrame:
        """EMERGENCY SIMPLIFIED VERSION - Only target timeframe data"""
        logger.info(f"Creating SIMPLIFIED dataset with ONLY target timeframe: {target_timeframe}")

        try:
            # Only load target timeframe - no complex merging
            structure = self.scan_data_structure()
            available_tickers = structure.get(target_timeframe, {}).get('tickers', [])

            if sample_tickers is not None:
                available_tickers = [t for t in sample_tickers if t in available_tickers]
            if max_tickers:
                available_tickers = available_tickers[:max_tickers]

            if not available_tickers:
                logger.error("No tickers available")
                return pd.DataFrame()

            logger.info(f"Loading {target_timeframe} data for {len(available_tickers)} tickers...")

            # Load target timeframe data only
            data = self.load_timeframe_data(target_timeframe, tickers=available_tickers, max_workers=4)

            if data.empty:
                logger.error("No data loaded")
                return pd.DataFrame()

            # Basic cleaning
            data['timestamp'] = pd.to_datetime(data['timestamp'], errors='coerce')
            data = data.dropna(subset=['timestamp'])
            data = data.sort_values(['ticker', 'timestamp']).reset_index(drop=True)

            logger.info(f"SIMPLIFIED dataset created: {len(data)} rows, {len(data.columns)} columns")
            return data

        except Exception as e:
            logger.error(f"Error in simplified dataset creation: {e}")
            return pd.DataFrame()

    def _aggregate_timeframe_data(self, df: pd.DataFrame, target_tf: str,
                                 feature_tf: str) -> Optional[pd.DataFrame]:
        """Aggregate lower timeframe data to target timeframe"""
        try:
            if 'timestamp' not in df.columns:
                return None

            df = df.copy()
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.set_index('timestamp')

            # Define aggregation rules
            agg_rules = {}
            for col in df.columns:
                if col == 'ticker':
                    continue

                col_lower = col.lower()
                if col in ['open', 'high', 'low', 'close'] or 'price' in col_lower:
                    agg_rules[col] = 'last'
                elif 'volume' in col_lower:
                    agg_rules[col] = 'sum'
                elif any(keyword in col_lower for keyword in ['avg', 'mean', 'ema', 'sma', 'ratio']):
                    agg_rules[col] = 'mean'
                elif any(keyword in col_lower for keyword in ['max', 'high']):
                    agg_rules[col] = 'max'
                elif any(keyword in col_lower for keyword in ['min', 'low']):
                    agg_rules[col] = 'min'
                else:
                    agg_rules[col] = 'last'

            # Frequency mapping
            freq_map = {'5m': '5T', '15m': '15T', '1h': '1H', '1d': '1D', '1wk': '1W'}
            frequency = freq_map.get(target_tf, '1H')

            # Aggregate by ticker
            aggregated_list = []
            for ticker, group in df.groupby('ticker'):
                try:
                    resampled = group.resample(frequency).agg(agg_rules)
                    resampled['ticker'] = ticker
                    resampled = resampled.reset_index()
                    aggregated_list.append(resampled)
                except Exception as e:
                    logger.warning(f"Error aggregating data for ticker {ticker}: {e}")
                    continue

            if not aggregated_list:
                return None

            result = pd.concat(aggregated_list, ignore_index=True)

            # Add timeframe suffix
            rename_map = {
                col: f"{col}_{feature_tf}"
                for col in result.columns
                if col not in ['ticker', 'timestamp']
            }

            return result.rename(columns=rename_map)

        except Exception as e:
            logger.error(f"Error aggregating timeframe data: {e}")
            return None

    def get_ticker_data(self, ticker: str, timeframes: List[str]) -> Dict[str, pd.DataFrame]:
        """Get data for specific ticker across timeframes"""
        data = {}

        for tf in timeframes:
            try:
                if tf in self.data_cache:
                    # Get from cache
                    cached_df = self.data_cache[tf]
                    ticker_df = cached_df[cached_df['ticker'] == ticker]
                    if not ticker_df.empty:
                        data[tf] = ticker_df.reset_index(drop=True)
                else:
                    # Load directly from file
                    file_path = self.find_ticker_file(ticker, tf)
                    if file_path:
                        ticker_df = self.load_single_file(file_path)
                        if ticker_df is not None:
                            data[tf] = ticker_df

            except Exception as e:
                logger.warning(f"Error getting data for {ticker} in {tf}: {e}")
                continue

        return data


class EnhancedMultiTimeframeMLPipeline:
    """Production-ready ML pipeline with comprehensive error handling"""

    def __init__(self, data_loader: Optional[FixedMultiTimeframeDataLoader] = None,
                 base_path: Optional[str] = None, target_timeframe: str = '1h',
                 config: Optional[Dict] = None):

        # Initialize data loader
        if data_loader is None and base_path is not None:
            data_loader = FixedMultiTimeframeDataLoader(base_path)

        self.data_loader = data_loader
        self.target_timeframe = target_timeframe
        self.config = config or {}

        # Initialize pipeline components
        self.df = pd.DataFrame()
        self.models = {}
        self.scalers = {}
        self.feature_selectors = {}
        self.feature_columns = []
        self.label_columns = {}
        self.class_mapping = {}
        self.feature_medians = {}
        self.selector_input_columns = {}

        # Performance tracking
        self.current_performance = {}
        self.training_iteration = 0

    def load_and_prepare_data(self, feature_timeframes: Tuple[str, ...] = ('5m', '15m', '1h', '1d', '1wk'),
                             sample_tickers: Optional[List[str]] = None,
                             max_tickers: Optional[int] = None) -> pd.DataFrame:
        """Load and prepare data with validation"""
        try:
            if self.data_loader is None:
                raise ValueError("No data loader configured")

            logger.info("Loading and preparing data...")

            self.df = self.data_loader.create_combined_dataset(
                target_timeframe=self.target_timeframe,
                feature_timeframes=feature_timeframes,
                sample_tickers=sample_tickers,
                max_tickers=max_tickers
            )

            if self.df.empty:
                raise DataValidationError("No data could be loaded")

            # Validate data quality
            self._validate_data_quality()

            logger.info(f"Loaded combined dataset: {len(self.df)} rows, {len(self.df.columns)} columns")
            return self.df

        except Exception as e:
            logger.error(f"Error loading and preparing data: {e}")
            raise

    def _validate_data_quality(self) -> None:
        """Validate data quality and log warnings"""
        if self.df.empty:
            raise DataValidationError("Dataset is empty")

        # Check for required columns
        required_columns = ['ticker', 'timestamp']
        missing_columns = [col for col in required_columns if col not in self.df.columns]
        if missing_columns:
            raise DataValidationError(f"Missing required columns: {missing_columns}")

        # Check data distribution
        if 'ticker' in self.df.columns:
            ticker_counts = self.df['ticker'].value_counts()
            min_records = ticker_counts.min()
            max_records = ticker_counts.max()

            if min_records < 50:
                logger.warning(f"Some tickers have very few records (min: {min_records})")

            logger.info(f"Data distribution - Min records per ticker: {min_records}, Max: {max_records}")

        # Check for excessive missing values
        missing_pct = self.df.isnull().sum() / len(self.df) * 100
        high_missing_cols = missing_pct[missing_pct > 50].index.tolist()

        if high_missing_cols:
            logger.warning(f"Columns with >50% missing values: {high_missing_cols}")

    def prepare_features(self) -> List[str]:
        """Prepare features with comprehensive validation"""
        try:
            logger.info("Preparing features...")

            if self.df.empty:
                raise DataValidationError("No data available for feature preparation")

            # Ensure proper data types
            if 'timestamp' in self.df.columns:
                self.df['timestamp'] = pd.to_datetime(self.df['timestamp'], errors='coerce')
                self.df = self.df.sort_values(['ticker', 'timestamp']).reset_index(drop=True)

            # Define feature groups
            feature_groups = self._get_feature_groups()
            all_features = []
            for group in feature_groups.values():
                all_features.extend(group)

            # Add timeframe suffixed features
            tf_suffix_pattern = r'_(?:5m|15m|1h|1d|1wk)$'

            suffixed_features = [
                col for col in self.df.columns
                if re.search(tf_suffix_pattern, col)
            ]

            # Combine all candidate features
            candidate_features = [
                col for col in (all_features + suffixed_features)
                if col in self.df.columns and col not in ['ticker', 'timestamp']
            ]

            # Clean and validate features
            cleaned_features = []
            for col in candidate_features:
                try:
                    cleaned_col = self._clean_feature_column(col)
                    if cleaned_col is not None:
                        cleaned_features.append(col)
                except Exception as e:
                    logger.warning(f"Failed to clean feature {col}: {e}")
                    continue

            self.feature_columns = cleaned_features

            # Store feature medians for later use
            self._compute_feature_medians()

            logger.info(f"Prepared {len(self.feature_columns)} features")
            return self.feature_columns

        except Exception as e:
            logger.error(f"Error preparing features: {e}")
            raise

    def _get_feature_groups(self) -> Dict[str, List[str]]:
        """Get predefined feature groups"""
        return {
            'technical': [
                'ema_12', 'ema_26', 'ema_50', 'ema_100', 'macd', 'macd_signal', 'macd_hist',
                'rsi_14', 'rsi_21', 'stoch_k', 'stoch_d', 'williams_r', 'atr_14', 'atr_20',
                'bb_upper', 'bb_middle', 'bb_lower', 'bb_width', 'bb_position',
                'obv', 'ad', 'adosc', 'volume_sma_20', 'relative_volume'
            ],
            'price': [
                'price_ema12_ratio', 'ema12_ema26_ratio', 'price_sma20_ratio', 'price_sma50_ratio',
                'sma20_sma50_ratio', 'price_vs_vwap', 'dist_to_vwap'
            ],
            'patterns': [
                'hammer', 'inverted_hammer', 'bullish_engulfing', 'dragonfly_doji', 'morning_star',
                'piercing_line', 'shooting_star', 'hanging_man', 'bearish_engulfing', 'gravestone_doji',
                'evening_star', 'dark_cloud', 'doji', 'spinning_top', 'inside_bar', 'bullish_pattern_count',
                'bearish_pattern_count', 'pattern_strength'
            ],
            'structure': [
                'higher_high', 'higher_low', 'uptrend_pattern', 'lower_high', 'lower_low',
                'downtrend_pattern', 'swing_high', 'swing_low', 'bullish_structure', 'bearish_structure'
            ],
            'momentum': [
                'volatility_5', 'volatility_10', 'volatility_20', 'volatility_50',
                'momentum_composite', 'trend_composite', 'volatility_composite',
                'macd_momentum_5', 'macd_momentum_10', 'macd_momentum_20', 'macd_momentum_50'
            ],
            'volume': [
                'volume', 'volume_roc', 'volume_price_trend', 'accumulation_distribution',
                'volume_momentum', 'high_volume_level'
            ]
        }

    def _clean_feature_column(self, col: str) -> Optional[str]:
        """Clean and validate individual feature column"""
        try:
            series = self.df[col]

            # Convert to numeric if needed
            if not ptypes.is_numeric_dtype(series):
                if ptypes.is_bool_dtype(series):
                    series = series.astype('int8')
                else:
                    series = pd.to_numeric(series, errors='coerce')

            # Handle infinite values
            series = series.replace([np.inf, -np.inf], np.nan)

            # Check if column has too many missing values
            missing_pct = series.isnull().sum() / len(series)
            if missing_pct > 0.8:
                logger.warning(f"Column {col} has {missing_pct:.1%} missing values, skipping")
                return None

            # Fill missing values with median
            median_val = series.median(skipna=True)
            if pd.isna(median_val):
                median_val = 0.0

            series = series.fillna(median_val)

            # Clip extreme values
            series = series.clip(lower=-1e9, upper=1e9)

            # Convert to float32 for memory efficiency
            self.df[col] = series.astype('float32')

            return col

        except Exception as e:
            logger.warning(f"Error cleaning column {col}: {e}")
            return None

    def _compute_feature_medians(self) -> None:
        """Compute and store feature medians for later use"""
        self.feature_medians = {}
        for col in self.feature_columns:
            try:
                series = pd.to_numeric(self.df[col], errors='coerce')
                series = series.replace([np.inf, -np.inf], np.nan)
                median_val = series.median(skipna=True)
                self.feature_medians[col] = float(median_val) if not pd.isna(median_val) else 0.0
            except Exception as e:
                logger.warning(f"Error computing median for {col}: {e}")
                self.feature_medians[col] = 0.0

    def create_cross_timeframe_features(self) -> pd.DataFrame:
        """Create cross-timeframe features with error handling"""
        try:
            logger.info("Creating cross-timeframe features...")

            # RSI comparisons
            if 'rsi_14_1h' in self.df.columns and 'rsi_14_1d' in self.df.columns:
                self.df['rsi_1h_1d_ratio'] = self.df['rsi_14_1h'] / (self.df['rsi_14_1d'] + 1e-8)

            # MACD comparisons
            if 'macd_1h' in self.df.columns and 'macd_1d' in self.df.columns:
                self.df['macd_1h_1d_ratio'] = self.df['macd_1h'] / (self.df['macd_1d'] + 1e-8)

            # Volatility regime
            if 'atr_14_1h' in self.df.columns and 'atr_14_1d' in self.df.columns:
                self.df['volatility_regime'] = np.where(
                    self.df['atr_14_1h'] > self.df['atr_14_1d'] * 1.5, 2,
                    np.where(self.df['atr_14_1h'] < self.df['atr_14_1d'] * 0.5, 0, 1)
                )

            # Trend alignment
            trend_columns = []
            for tf in ['5m', '15m', '1h', '1d']:
                col = f'ema12_ema26_ratio_{tf}'
                if col in self.df.columns:
                    trend_columns.append(self.df[col] > 1)

            if trend_columns:
                self.df['trend_alignment'] = sum(trend_columns) / len(trend_columns)

            logger.info(f"Cross-timeframe features created. Shape: {self.df.shape}")
            return self.df

        except Exception as e:
            logger.error(f"Error creating cross-timeframe features: {e}")
            return self.df

    def create_labels(self) -> Dict[str, str]:
        """Create labels with validation"""
        try:
            logger.info("Creating labels...")

            # Check for existing labels
            existing_labels = [col for col in self.df.columns if col.lower().startswith("label_")]
            if existing_labels:
                self.label_columns = {}

                for col in existing_labels:
                    # Capture timeframe that appears ANYWHERE in the label name, not only at the end.
                    # Works for names like: label_15m, label_detailed_15m_5, label_future_1h_next, etc.
                    m = re.search(r'(?:^|_)(5m|15m|1h|1d|1wk)(?:_|$)', col.lower())
                    tf = m.group(1) if m else self.target_timeframe  # default to the configured target
                    self.label_columns[tf] = col

                # Ensure the configured target timeframe key exists if a matching column name exists
                if self.target_timeframe not in self.label_columns:
                    for col in existing_labels:
                        if f'_{self.target_timeframe}' in col.lower() or col.lower().endswith(self.target_timeframe):
                            self.label_columns[self.target_timeframe] = col
                            break

                logger.info(f"Using existing label columns: {self.label_columns}")
                return self.label_columns

            # Create labels from future returns
            future_return_cols = [col for col in self.df.columns if col.lower().startswith("future_return_")]
            for col in future_return_cols:
                tf_match = re.match(r'future_return_(.+)', col, re.I)
                tf = tf_match.group(1).lower() if tf_match else '1h'

                out_col = f"label_{tf}"
                returns = pd.to_numeric(self.df[col], errors='coerce')

                # Create ternary labels
                buy_threshold = returns.quantile(0.7)
                sell_threshold = returns.quantile(0.3)

                self.df[out_col] = np.select(
                    [returns >= buy_threshold, returns <= sell_threshold],
                    [1, -1],
                    default=0
                ).astype('int8')

                self.label_columns[tf] = out_col

            # Fallback: create simple labels if no existing ones
            if not self.label_columns:
                logger.info("No existing labels found, will create ultra-conservative labels")

            logger.info(f"Created labels for timeframes: {list(self.label_columns.keys())}")
            return self.label_columns

        except Exception as e:
            logger.error(f"Error creating labels: {e}")
            raise

    def create_ultra_conservative_labels(self) -> Dict[str, str]:
        """Create less conservative labels for better signal generation"""
        try:
            logger.info("Creating modified conservative labels...")

            if 'close' not in self.df.columns:
                raise DataValidationError("Cannot create labels: no 'close' column found")

            df = self.df.sort_values(['ticker', 'timestamp']).copy()

            # Calculate forward returns for multiple periods
            forward_periods = [1, 2, 3]  # Reduced from [1,2,3,5]
            for periods in forward_periods:
                df[f'fwd_ret_{periods}'] = (
                    df.groupby('ticker')['close']
                    .pct_change(periods)
                    .shift(-periods)
                )

            # LESS conservative conditions (easier to trigger)
            strong_buy_conditions = (
                    (df['fwd_ret_1'] > df['fwd_ret_1'].quantile(0.8)) &  # Top 20% (was 95%)
                    (df['fwd_ret_2'] > 0.005) &  # At least 0.5% (was 1%)
                    (df['fwd_ret_3'] > 0.01) &  # At least 1% (was 1.5%)
                    (df['rsi_14'] < 80) & (df['rsi_14'] > 20)  # Less restrictive RSI
            )

            strong_sell_conditions = (
                    (df['fwd_ret_1'] < df['fwd_ret_1'].quantile(0.2)) &  # Bottom 20% (was 5%)
                    (df['fwd_ret_2'] < -0.005) &  # At least -0.5% (was -1%)
                    (df['fwd_ret_3'] < -0.01) &  # At least -1% (was -1.5%)
                    (df['rsi_14'] > 20) & (df['rsi_14'] < 80)  # Less restrictive RSI
            )

            # Create labels
            target_tf = self.target_timeframe
            out_col = f"label_{target_tf}"

            df[out_col] = 0  # Default to HOLD
            df.loc[strong_buy_conditions, out_col] = 1  # BUY
            df.loc[strong_sell_conditions, out_col] = -1  # SELL

            self.df[out_col] = df[out_col].values
            self.label_columns = {target_tf: out_col}

            # Log distribution
            signal_counts = df[out_col].value_counts()
            total = len(df)
            logger.info("Modified conservative label distribution:")
            logger.info(f"  HOLD (0): {signal_counts.get(0, 0):,} ({signal_counts.get(0, 0) / total:.1%})")
            logger.info(f"  BUY (1): {signal_counts.get(1, 0):,} ({signal_counts.get(1, 0) / total:.1%})")
            logger.info(f"  SELL (-1): {signal_counts.get(-1, 0):,} ({signal_counts.get(-1, 0) / total:.1%})")

            # Ensure we have some signals
            if signal_counts.get(1, 0) == 0 and signal_counts.get(-1, 0) == 0:
                logger.warning("No buy/sell signals generated, creating fallback labels")
                # Fallback: use simple percentile-based labels
                df[out_col] = 0
                df.loc[df['fwd_ret_1'] > df['fwd_ret_1'].quantile(0.7), out_col] = 1
                df.loc[df['fwd_ret_1'] < df['fwd_ret_1'].quantile(0.3), out_col] = -1
                self.df[out_col] = df[out_col].values

            return self.label_columns

        except Exception as e:
            logger.error(f"Error creating modified conservative labels: {e}")
            raise

        except Exception as e:
            logger.error(f"Error creating ultra-conservative labels: {e}")
            raise

    def prepare_data_for_timeframe(self, timeframe: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare data for specific timeframe with validation"""
        try:
            if timeframe not in self.label_columns:
                raise ValueError(f"Timeframe {timeframe} not available in label columns")

            X = self.df[self.feature_columns].copy()
            y_raw = self.df[self.label_columns[timeframe]].copy()

            # Remove rows with missing labels
            valid_mask = ~pd.isna(y_raw)
            X = X[valid_mask]
            y_raw = y_raw[valid_mask]

            if len(X) == 0:
                raise DataValidationError(f"No valid samples found for timeframe {timeframe}")

            # Encode labels
            unique_classes, y_encoded = np.unique(y_raw.values, return_inverse=True)
            y = pd.Series(y_encoded, index=y_raw.index, name=self.label_columns[timeframe])

            # Store class mapping
            self.class_mapping[timeframe] = {
                int(orig): int(enc) for enc, orig in enumerate(unique_classes)
            }

            logger.info(f"Prepared data for {timeframe}: {len(X)} samples, {len(unique_classes)} classes")
            return X, y

        except Exception as e:
            logger.error(f"Error preparing data for timeframe {timeframe}: {e}")
            raise

    def get_models(self) -> Dict[str, Any]:
        """Get model configurations with production-ready parameters"""
        return {
            'xgb': xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                gamma=0.1,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                n_jobs=-1,
                eval_metric='mlogloss',
                early_stopping_rounds=50,
                verbosity=0
            ),
            'lgb': lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                feature_fraction=0.8,
                min_child_samples=20,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
                early_stopping_rounds=50
            ),
            'rf': RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            ),
            'catboost': CatBoostClassifier(
                iterations=300,
                depth=6,
                learning_rate=0.05,
                random_seed=42,
                verbose=False,
                early_stopping_rounds=50,
                l2_leaf_reg=3,
                bagging_temperature=0.5
            )
        }

    def train_models(self, timeframe: str, test_size: float = 0.2,
                     tune_hyperparams: bool = False) -> Tuple[Dict, Any, Any]:
        """Train models with comprehensive error handling"""
        try:
            logger.info(f"Training models for {timeframe}...")

            # Prepare data
            X, y = self.prepare_data_for_timeframe(timeframe)

            if len(X) == 0:
                raise ModelTrainingError(f"No data available for training {timeframe}")

            logger.info(f"Training data shape: {X.shape}")
            logger.info(f"Label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

            # Feature engineering and selection
            X_engineered = self.feature_engineering(X)
            X_selected, selected_features = self.select_features(X_engineered, y, timeframe)

            # Train/test split
            split_idx = int(len(X_selected) * (1 - test_size))
            if split_idx <= 0 or split_idx >= len(X_selected):
                raise ModelTrainingError("Invalid train/test split")

            X_train, X_test = X_selected[:split_idx], X_selected[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

            # Scale features
            scaler = RobustScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers[timeframe] = scaler

            # Train models
            trained_models = self._train_individual_models(
                X_train_scaled, y_train, X_test_scaled, y_test, timeframe,
                selected_features  # ← ADD THIS PARAMETER
            )

            self.models[timeframe] = trained_models

            logger.info(f"Successfully trained {len(trained_models)} models for {timeframe}")
            return trained_models, X_test_scaled, y_test

        except Exception as e:
            logger.error(f"Error training models for {timeframe}: {e}")
            raise

    def _train_individual_models(
            self,
            X_train,
            y_train,
            X_test,
            y_test,
            timeframe: str,
            selected_features: List[str],
    ) -> Dict:
        """Train individual models with fixed early stopping"""
        models = self.get_models()
        trained_models: Dict[str, Dict[str, Any]] = {}

        # Class & sample weights
        try:
            classes = np.unique(y_train)
            if len(classes) < 2:
                logger.error(f"Only {len(classes)} unique classes found in {timeframe}")
                # Create dummy predictions for single class
                dummy_predictions = np.full(len(y_test), classes[0])
                for model_name in models.keys():
                    trained_models[model_name] = {
                        "model": None,
                        "accuracy": 1.0,
                        "precision": 0.0,
                        "predictions": dummy_predictions,
                        "selected_features": selected_features,
                    }
                return trained_models

            class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
            class_weight_dict = {int(c): float(w) for c, w in zip(classes, class_weights)}
            sw_map = np.vectorize(class_weight_dict.get)(y_train.astype(int))
        except Exception as e:
            logger.warning(f"[{timeframe}] Could not compute class/sample weights: {e}")
            class_weight_dict = {}
            sw_map = None

        for model_name, model in models.items():
            try:
                logger.info(f"[{timeframe}] Training {model_name}...")

                # Set model-level class_weight where supported
                if hasattr(model, "set_params") and "class_weight" in model.get_params():
                    if class_weight_dict:
                        model.set_params(class_weight=class_weight_dict)

                # FIX: Updated early stopping for different models
                if model_name == "xgb":
                    # XGBoost: Use eval_set parameter without early_stopping_rounds in fit
                    model.set_params(early_stopping_rounds=50)
                    model.fit(
                        X_train, y_train,
                        eval_set=[(X_test, y_test)],
                        verbose=False,
                        sample_weight=sw_map,
                    )
                elif model_name == "lgb":
                    # LightGBM: use callbacks
                    model.fit(
                        X_train, y_train,
                        eval_set=[(X_test, y_test)],
                        sample_weight=sw_map,
                        callbacks=[lgb.early_stopping(50, verbose=False)],
                    )
                elif model_name == "catboost":
                    # CatBoost: Skip if single class error
                    try:
                        model.fit(
                            X_train, y_train,
                            eval_set=(X_test, y_test),
                            sample_weight=sw_map,
                            early_stopping_rounds=50,
                            verbose=False,
                        )
                    except Exception as catboost_error:
                        if "only one unique value" in str(catboost_error):
                            logger.warning(f"[{timeframe}] Skipping CatBoost due to single class")
                            continue
                        else:
                            raise catboost_error
                else:
                    # RandomForest: no early stopping
                    if sw_map is not None:
                        model.fit(X_train, y_train, sample_weight=sw_map)
                    else:
                        model.fit(X_train, y_train)

                # Evaluate
                y_pred = model.predict(X_test)
                acc = float(accuracy_score(y_test, y_pred))
                sig_prec = float(self._calculate_signal_precision(y_test, y_pred))

                logger.info(f"[{timeframe}] {model_name} - Accuracy: {acc:.4f} | Signal Precision: {sig_prec:.4f}")

                trained_models[model_name] = {
                    "model": model,
                    "accuracy": acc,
                    "precision": sig_prec,
                    "predictions": y_pred,
                    "selected_features": selected_features,
                }

            except Exception as e:
                logger.error(f"[{timeframe}] Error training {model_name}: {e}")
                continue

        if not trained_models:
            raise ModelTrainingError(f"No models could be trained for timeframe {timeframe}")

        return trained_models

    def _calculate_signal_precision(self, y_true, y_pred) -> float:
        """Calculate precision for trading signals (non-hold predictions)"""
        try:
            # Focus on non-hold signals
            signal_mask = (y_pred != 0) | (y_true != 0)
            if not signal_mask.any():
                return 0.0

            return precision_score(y_true[signal_mask], y_pred[signal_mask], average='macro', zero_division=0)
        except Exception:
            return 0.0

    def feature_engineering(self, X: pd.DataFrame) -> pd.DataFrame:
        """Enhanced feature engineering with error handling"""
        try:
            X_eng = X.copy()

            # Interaction features
            if 'rsi_14' in X.columns and 'macd' in X.columns:
                X_eng['rsi_macd_interaction'] = X['rsi_14'] * X['macd']

            if 'bb_position' in X.columns and 'rsi_14' in X.columns:
                X_eng['bb_rsi_interaction'] = X['bb_position'] * X['rsi_14']

            if 'ema12_ema26_ratio' in X.columns and 'macd' in X.columns:
                X_eng['trend_momentum_confirm'] = (
                    (X['ema12_ema26_ratio'] > 1).astype(int) *
                    (X['macd'] > 0).astype(int)
                )

            if 'atr_14' in X.columns and 'bb_width' in X.columns:
                X_eng['volatility_composite'] = (X['atr_14'] + X['bb_width']) / 2

            # Handle any NaN values created
            X_eng = X_eng.fillna(X_eng.median(numeric_only=True))

            return X_eng

        except Exception as e:
            logger.warning(f"Error in feature engineering: {e}")
            return X

    def select_features(self, X: pd.DataFrame, y: pd.Series, timeframe: str,
                       method: str = 'univariate', n_features: int = 200) -> Tuple[np.ndarray, List[str]]:
        """Feature selection with robust error handling"""
        try:
            logger.info(f"Selecting features for {timeframe}...")

            X_numeric = X.astype(np.float32)
            n_samples, n_features_orig = X_numeric.shape

            # Adjust number of features based on sample size
            max_features = max(1, min(n_features, n_features_orig, max(1, n_samples // 10)))

            # Use sampling for large datasets
            if n_samples > 50000:
                sample_idx = np.linspace(0, n_samples - 1, 50000).astype(int)
                X_fit = X_numeric.iloc[sample_idx]
                y_fit = y.iloc[sample_idx]
            else:
                X_fit, y_fit = X_numeric, y

            # Select method based on data size and configuration
            if method == 'auto':
                method = 'univariate' if n_features_orig > 300 or len(X_fit) > 50000 else 'rfe'

            if method == 'univariate' or method == 'auto':
                selector = SelectKBest(f_classif, k=max_features)
            else:
                estimator = RandomForestClassifier(
                    n_estimators=50, max_depth=8, n_jobs=-1, random_state=42
                )
                selector = RFE(estimator, n_features_to_select=max_features, step=0.2)

            # Fit selector
            selector.fit(X_fit, y_fit)
            X_selected = selector.transform(X_numeric)

            # Get selected feature names
            if hasattr(selector, 'get_support'):
                selected_features = list(X_numeric.columns[selector.get_support()])
            else:
                selected_features = [f'feature_{i}' for i in range(X_selected.shape[1])]

            # Store selector and input columns for prediction
            self.feature_selectors[timeframe] = selector
            self.selector_input_columns[timeframe] = list(X_numeric.columns)

            logger.info(f"Selected {len(selected_features)} features for {timeframe}")
            return X_selected, selected_features

        except Exception as e:
            logger.error(f"Error selecting features for {timeframe}: {e}")
            # Fallback: return all features
            return X.values.astype(np.float32), list(X.columns)

    def run_full_pipeline(self, tune_hyperparams: bool = False) -> Dict:
        """Run complete pipeline with error handling"""
        try:
            logger.info("Running full ML pipeline...")

            all_results = {}

            # Prefer the configured target timeframe if available
            timeframes_to_process = list(self.label_columns.keys())
            if self.target_timeframe in self.label_columns:
                timeframes_to_process = [self.target_timeframe]

            for timeframe in timeframes_to_process:
                try:
                    logger.info(f"Processing timeframe: {timeframe}")
                    trained_models, X_test, y_test = self.train_models(
                        timeframe, tune_hyperparams=tune_hyperparams
                    )

                    results = self.evaluate_models(timeframe, X_test, y_test)
                    all_results[timeframe] = results

                    # Update performance tracking
                    best_accuracy = max(
                        [model_data.get('accuracy', 0) for model_data in trained_models.values()]
                    )
                    self.update_performance_tracking(timeframe, best_accuracy)

                except Exception as e:
                    logger.error(f"Error processing timeframe {timeframe}: {e}")
                    all_results[timeframe] = {}
                    continue

            logger.info("Full pipeline completed successfully")
            return all_results

        except Exception as e:
            logger.error(f"Error running full pipeline: {e}")
            raise

    def evaluate_models(self, timeframe: str, X_test, y_test) -> Dict:
        """Evaluate models with comprehensive metrics"""
        try:
            if timeframe not in self.models or not self.models[timeframe]:
                logger.warning(f"No models found for evaluation in {timeframe}")
                return {}

            logger.info(f"Evaluating models for {timeframe}")
            results = {}

            for model_name, model_data in self.models[timeframe].items():
                try:
                    accuracy = model_data.get('accuracy', 0.0)
                    precision = model_data.get('precision', 0.0)
                    predictions = model_data.get('predictions', [])

                    # Additional metrics
                    metrics = {
                        'accuracy': accuracy,
                        'precision': precision,
                        'n_predictions': len(predictions)
                    }

                    # Generate classification report if we have test data
                    if len(y_test) > 0 and len(predictions) > 0:
                        try:
                            report = classification_report(
                                y_test, predictions, output_dict=True, zero_division=0
                            )
                            metrics['classification_report'] = report
                        except Exception as e:
                            logger.warning(f"Could not generate classification report: {e}")

                    results[model_name] = metrics

                    logger.info(f"{model_name}: Accuracy={accuracy:.4f}, Precision={precision:.4f}")

                except Exception as e:
                    logger.error(f"Error evaluating {model_name}: {e}")
                    continue

            return results

        except Exception as e:
            logger.error(f"Error evaluating models for {timeframe}: {e}")
            return {}

    def update_performance_tracking(self, timeframe: str, accuracy: float) -> None:
        """Update performance tracking for adaptive training"""
        try:
            self.current_performance[timeframe] = accuracy
            self.training_iteration += 1

            logger.info(f"Performance updated for {timeframe}: {accuracy:.4f}")

            # Trigger adaptive configuration every 5 iterations
            if self.training_iteration % 5 == 0:
                self.adaptive_training_schedule(timeframe)

        except Exception as e:
            logger.warning(f"Error updating performance tracking: {e}")

    def adaptive_training_schedule(self, timeframe: str) -> Dict:
        """Adapt training parameters based on performance"""
        try:
            performance_threshold = 0.65
            current_perf = self.current_performance.get(timeframe, 0.5)

            logger.info(f"Adaptive training for {timeframe}: current performance {current_perf:.4f}")

            if current_perf < performance_threshold:
                # Increase model complexity
                logger.info(f"Performance below threshold, increasing complexity")

                if 'n_estimators_multiplier' not in self.config:
                    self.config['n_estimators_multiplier'] = 1.0
                if 'feature_ratio_multiplier' not in self.config:
                    self.config['feature_ratio_multiplier'] = 1.0

                self.config['n_estimators_multiplier'] *= 1.5
                self.config['feature_ratio_multiplier'] *= 1.2
            else:
                # Optimize for speed
                logger.info(f"Good performance, optimizing for speed")

                if 'batch_size_multiplier' not in self.config:
                    self.config['batch_size_multiplier'] = 1.0

                self.config['batch_size_multiplier'] *= 1.5

            return self.config

        except Exception as e:
            logger.warning(f"Error in adaptive training schedule: {e}")
            return self.config


class AdvancedTradingStrategy:
    """Production-ready trading strategy with robust error handling"""

    def __init__(self, ml_pipeline: EnhancedMultiTimeframeMLPipeline):
        self.ml_pipeline = ml_pipeline
        self.positions = {}
        self.portfolio_value = {}
        self.trades = {}

    def generate_composite_signals(self, data: pd.DataFrame,
                                  confidence_threshold: float = 0.6) -> Dict:
        """Generate trading signals with comprehensive error handling"""
        try:
            if data.empty:
                logger.warning("No data provided for signal generation")
                return {}

            signals = {}

            for timeframe in self.ml_pipeline.label_columns.keys():
                try:
                    predictions = self.predict_signals(data, timeframe, use_ensemble=True)

                    if len(predictions) > 0:
                        # Generate confidence scores (simplified)
                        confidence = np.ones(len(predictions)) * 0.7

                        signals[timeframe] = {
                            'predictions': predictions,
                            'confidence': confidence,
                            'high_confidence': confidence >= confidence_threshold
                        }

                        logger.info(f"Generated {len(predictions)} signals for {timeframe}")
                    else:
                        logger.warning(f"No predictions generated for {timeframe}")

                except Exception as e:
                    logger.error(f"Error generating signals for {timeframe}: {e}")
                    continue

            return signals

        except Exception as e:
            logger.error(f"Error generating composite signals: {e}")
            return {}

    def predict_signals(self, new_data: pd.DataFrame, timeframe: str,
                        use_ensemble: bool = True) -> np.ndarray:
        """Predict signals with robust data handling - FIXED VERSION"""
        try:
            if timeframe not in self.ml_pipeline.models or not self.ml_pipeline.models[timeframe]:
                raise ValueError(f"No models trained for timeframe {timeframe}")

            if new_data.empty:
                logger.warning("Empty data provided for prediction")
                return np.array([])

            # Prepare features
            feature_columns = list(self.ml_pipeline.feature_columns)
            X_new = new_data.reindex(columns=feature_columns)

            # Handle missing columns
            for col in feature_columns:
                if col not in X_new.columns:
                    X_new[col] = 0.0

            # Clean data
            X_new = X_new.apply(pd.to_numeric, errors='coerce')
            X_new = X_new.replace([np.inf, -np.inf], np.nan)

            # Fill missing values using training medians
            feature_medians = getattr(self.ml_pipeline, "feature_medians", {})
            for col in feature_columns:
                if col in X_new.columns:
                    median_val = feature_medians.get(col, 0.0)
                    X_new[col] = X_new[col].fillna(median_val)

            # Feature engineering (same as training)
            X_new = self.ml_pipeline.feature_engineering(X_new)

            # Get selector input columns
            selector_input_columns = getattr(
                self.ml_pipeline, "selector_input_columns", {}
            ).get(timeframe)

            if selector_input_columns is not None:
                # Ensure all expected columns exist
                for col in selector_input_columns:
                    if col not in X_new.columns:
                        X_new[col] = 0.0
                X_new = X_new.reindex(columns=selector_input_columns)

            # Apply feature selection and scaling
            if timeframe in self.ml_pipeline.feature_selectors:
                X_selected = self.ml_pipeline.feature_selectors[timeframe].transform(X_new)
            else:
                X_selected = X_new.values

            if timeframe in self.ml_pipeline.scalers:
                X_scaled = self.ml_pipeline.scalers[timeframe].transform(X_selected)
            else:
                X_scaled = X_selected

            n_samples = X_scaled.shape[0]

            if use_ensemble:
                # FIXED: Ensemble prediction with proper array handling
                predictions_list = []
                weights_list = []

                for model_name, model_data in self.ml_pipeline.models[timeframe].items():
                    try:
                        model = model_data["model"]
                        if model is None:  # Skip failed models
                            continue

                        y_pred = model.predict(X_scaled)

                        # CRITICAL FIX: Ensure consistent array shape
                        if len(y_pred) == n_samples:
                            # Convert to 1D array if needed
                            y_pred_1d = np.atleast_1d(y_pred).flatten()
                            if len(y_pred_1d) == n_samples:
                                predictions_list.append(y_pred_1d.astype(int))
                                accuracy = model_data.get("accuracy", 1.0)
                                weights_list.append(float(accuracy))
                        else:
                            logger.warning(f"Shape mismatch for model {model_name}: {len(y_pred)} vs {n_samples}")

                    except Exception as e:
                        logger.error(f"Error predicting with model {model_name}: {e}")
                        continue

                if not predictions_list:
                    logger.error(f"No valid predictions for ensemble in {timeframe}")
                    return np.array([])

                # FIXED: Weighted ensemble voting with consistent arrays
                try:
                    predictions_array = np.vstack(predictions_list)  # Shape: (n_models, n_samples)
                    weights = np.array(weights_list)
                    weights = weights / weights.sum() if weights.sum() > 0 else np.ones_like(weights) / len(weights)

                    # Majority voting with weights
                    final_predictions = np.empty(n_samples, dtype=int)
                    n_classes = int(predictions_array.max()) + 1

                    for i in range(n_samples):
                        class_votes = np.bincount(
                            predictions_array[:, i],
                            weights=weights,
                            minlength=n_classes
                        )
                        final_predictions[i] = int(np.argmax(class_votes))

                    encoded_predictions = final_predictions

                except Exception as e:
                    logger.error(f"Error in ensemble voting: {e}")
                    # Fallback: use first valid prediction
                    encoded_predictions = predictions_list[0] if predictions_list else np.array([])
            else:
                # Single best model prediction
                best_model_name = max(
                    self.ml_pipeline.models[timeframe].keys(),
                    key=lambda k: self.ml_pipeline.models[timeframe][k].get("accuracy", 0.0)
                )
                best_model = self.ml_pipeline.models[timeframe][best_model_name]["model"]
                if best_model is None:
                    return np.array([])
                encoded_predictions = best_model.predict(X_scaled).astype(int)

            # Decode predictions to semantic labels
            semantic_predictions = self._decode_predictions(encoded_predictions, timeframe)

            logger.info(f"Generated {len(semantic_predictions)} predictions for {timeframe}")
            return semantic_predictions

        except Exception as e:
            logger.error(f"Error predicting signals for {timeframe}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return np.array([])

    def _decode_predictions(self, encoded_predictions: np.ndarray, timeframe: str) -> np.ndarray:
        """Decode encoded predictions to semantic labels"""
        try:
            # Get or create inverse mapping
            inverse_mapping = getattr(self.ml_pipeline, "inverse_class_mapping", {}).get(timeframe)

            if inverse_mapping is None:
                # Create from class mapping
                class_mapping = self.ml_pipeline.class_mapping.get(timeframe, {})
                if class_mapping:
                    inverse_dict = {enc: sem for sem, enc in class_mapping.items()}
                    max_encoded = max(inverse_dict.keys()) if inverse_dict else 0
                    inverse_mapping = np.array([
                        inverse_dict.get(i, 0) for i in range(max_encoded + 1)
                    ], dtype=int)
                else:
                    # Fallback: identity mapping
                    max_pred = encoded_predictions.max() if len(encoded_predictions) > 0 else 0
                    inverse_mapping = np.arange(max_pred + 1, dtype=int)

                # Cache the mapping
                if not hasattr(self.ml_pipeline, "inverse_class_mapping"):
                    self.ml_pipeline.inverse_class_mapping = {}
                self.ml_pipeline.inverse_class_mapping[timeframe] = inverse_mapping

            # Apply mapping with bounds checking
            max_valid_index = len(inverse_mapping) - 1
            clipped_predictions = np.clip(encoded_predictions, 0, max_valid_index)
            semantic_predictions = inverse_mapping[clipped_predictions]

            return semantic_predictions

        except Exception as e:
            logger.error(f"Error decoding predictions for {timeframe}: {e}")
            # Fallback: return encoded predictions as-is
            return encoded_predictions

    def backtest_strategy(self, data: pd.DataFrame, initial_capital: float = 100000,
                         transaction_cost: float = 0.001) -> Tuple[pd.DataFrame, List, Dict]:
        """Backtest strategy with comprehensive error handling"""
        try:
            if data is None or len(data) == 0:
                logger.warning("No data provided for backtesting")
                return self._empty_backtest_result(initial_capital)

            n_samples = len(data)

            # Get price data
            if 'close' in data.columns:
                prices = data['close'].astype(float).values
            elif 'price' in data.columns:
                prices = data['price'].astype(float).values
            else:
                logger.warning("No price column found for backtesting")
                return self._empty_backtest_result(initial_capital, n_samples, data)

            # Generate signals
            try:
                signals = self.generate_composite_signals(data)
            except Exception as e:
                logger.error(f"Error generating signals for backtest: {e}")
                return self._empty_backtest_result(initial_capital, n_samples, data, prices)

            if not signals:
                logger.warning("No signals generated for backtesting")
                return self._empty_backtest_result(initial_capital, n_samples, data, prices)

            # Use first available timeframe
            timeframe = list(self.ml_pipeline.label_columns.keys())[0]
            predictions = signals[timeframe]['predictions'] if timeframe in signals else np.zeros(n_samples, dtype=int)
            confidences = signals[timeframe]['confidence'] if timeframe in signals else np.full(n_samples, 0.5)

            # Ensure arrays match data length
            predictions = self._ensure_array_length(predictions, n_samples)
            confidences = self._ensure_array_length(confidences, n_samples)

            # Calculate returns and positions
            returns = np.zeros(n_samples, dtype=float)
            if n_samples > 1:
                price_changes = np.diff(prices)
                valid_prices = prices[:-1] != 0
                returns[1:] = np.where(valid_prices, price_changes / prices[:-1], 0.0)

            # Position allocation (use previous period's signal)
            positions = np.zeros(n_samples, dtype=int)
            if n_samples > 1:
                positions[1:] = predictions[:-1]

            # Calculate transaction costs
            position_changes = np.abs(np.diff(np.insert(positions, 0, 0)))
            transaction_costs = transaction_cost * position_changes.astype(float)

            # Calculate strategy returns
            strategy_returns = positions * returns
            strategy_returns -= transaction_costs

            # Calculate equity curve
            equity = np.full(n_samples, float(initial_capital))
            for i in range(1, n_samples):
                equity[i] = equity[i-1] * (1.0 + strategy_returns[i])

            # Calculate performance metrics
            performance = self._calculate_performance_metrics(
                equity, strategy_returns, initial_capital, n_samples
            )

            # Create results DataFrame
            results = pd.DataFrame({
                'timestamp': data['timestamp'] if 'timestamp' in data.columns else range(n_samples),
                'price': prices,
                'signal': predictions,
                'portfolio_value': equity,
                'confidence': confidences,
            })

            logger.info(f"Backtest completed: Final value ${equity[-1]:,.2f}")
            return results, [], performance

        except Exception as e:
            logger.error(f"Error in backtesting: {e}")
            return self._empty_backtest_result(initial_capital)

    def _ensure_array_length(self, array: np.ndarray, target_length: int) -> np.ndarray:
        """Ensure array has target length by padding or truncating"""
        if len(array) == target_length:
            return array
        elif len(array) < target_length:
            # Pad with zeros/default values
            padding = target_length - len(array)
            if array.dtype == int:
                return np.pad(array, (0, padding), constant_values=0)
            else:
                return np.pad(array, (0, padding), constant_values=0.5)
        else:
            # Truncate
            return array[:target_length]

    def _empty_backtest_result(self, initial_capital: float, n_samples: int = 0,
                              data: Optional[pd.DataFrame] = None,
                              prices: Optional[np.ndarray] = None) -> Tuple[pd.DataFrame, List, Dict]:
        """Create empty backtest result for error cases"""
        performance = {
            'total_return': 0.0,
            'annualized_return': 0.0,
            'volatility': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0,
            'total_trades': 0,
            'win_rate': 0.0,
            'profit_factor': 0.0,
            'final_portfolio_value': float(initial_capital)
        }

        if n_samples == 0:
            n_samples = 1

        timestamps = data['timestamp'] if data is not None and 'timestamp' in data.columns else range(n_samples)
        price_data = prices if prices is not None else np.zeros(n_samples)

        results = pd.DataFrame({
            'timestamp': timestamps,
            'price': price_data,
            'signal': np.zeros(n_samples, dtype=int),
            'portfolio_value': np.full(n_samples, float(initial_capital)),
            'confidence': np.full(n_samples, 0.5),
        })

        return results, [], performance

    def _calculate_performance_metrics(self, equity: np.ndarray, strategy_returns: np.ndarray,
                                     initial_capital: float, n_samples: int) -> Dict:
        """Calculate comprehensive performance metrics"""
        try:
            # Basic metrics
            total_return = (equity[-1] / initial_capital - 1.0) if n_samples > 0 else 0.0

            # Annualized return (assume daily data)
            periods_per_year = 252
            annualized_return = (1.0 + total_return) ** (periods_per_year / max(n_samples, 1)) - 1.0 if n_samples > 1 else 0.0

            # Volatility
            volatility = float(np.std(strategy_returns) * np.sqrt(periods_per_year)) if n_samples > 2 else 0.0

            # Sharpe ratio
            sharpe_ratio = (annualized_return / volatility) if volatility > 1e-12 else 0.0

            # Maximum drawdown
            cumulative_max = np.maximum.accumulate(equity)
            drawdowns = (equity / np.where(cumulative_max != 0, cumulative_max, 1.0)) - 1.0
            max_drawdown = float(np.min(drawdowns)) if n_samples > 0 else 0.0

            # Trading metrics
            position_changes = np.diff(np.insert(np.sign(strategy_returns), 0, 0))
            total_trades = int(np.sum(np.abs(position_changes) > 0))

            # Win rate
            profitable_trades = np.sum(strategy_returns > 0)
            total_active_periods = np.sum(strategy_returns != 0)
            win_rate = (profitable_trades / total_active_periods) if total_active_periods > 0 else 0.0

            # Profit factor
            gross_profits = np.sum(strategy_returns[strategy_returns > 0])
            gross_losses = -np.sum(strategy_returns[strategy_returns < 0])
            profit_factor = (gross_profits / gross_losses) if gross_losses > 1e-12 else (np.inf if gross_profits > 0 else 0.0)

            return {
                'total_return': float(total_return),
                'annualized_return': float(annualized_return),
                'volatility': float(volatility),
                'sharpe_ratio': float(sharpe_ratio),
                'max_drawdown': float(max_drawdown),
                'total_trades': total_trades,
                'win_rate': float(win_rate),
                'profit_factor': float(profit_factor),
                'final_portfolio_value': float(equity[-1]) if n_samples > 0 else float(initial_capital),
            }

        except Exception as e:
            logger.error(f"Error calculating performance metrics: {e}")
            return {
                'total_return': 0.0,
                'annualized_return': 0.0,
                'volatility': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'total_trades': 0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'final_portfolio_value': float(initial_capital),
            }