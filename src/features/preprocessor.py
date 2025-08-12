# Fix 2: src/features/preprocessor.py (Updated version)

import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
from sklearn.impute import KNNImputer
import logging
from typing import Dict, List, Tuple, Optional
import yaml
from pathlib import Path


class DataPreprocessor:
    """Handles data cleaning, normalization, and basic preprocessing"""

    def __init__(self, config_path: str = "config/feature_config.yaml"):
        # Load config with robust error handling
        self.config = self._load_config_safely(config_path)
        self.scalers = {}
        self.imputers = {}
        self.logger = logging.getLogger(__name__)

    def _load_config_safely(self, config_path: str) -> Dict:
        """Load configuration with fallback to defaults"""
        try:
            if Path(config_path).exists():
                with open(config_path, 'r') as f:
                    config = yaml.safe_load(f)

                # Validate config structure
                if self._validate_config(config):
                    print(f"✅ Loaded config from {config_path}")
                    return config
                else:
                    print(f"⚠️ Invalid config structure, using defaults")
                    return self._get_default_config()
            else:
                print(f"⚠️ Config file not found: {config_path}, using defaults")
                return self._get_default_config()

        except Exception as e:
            print(f"⚠️ Error loading config: {e}, using defaults")
            return self._get_default_config()

    def _validate_config(self, config: Dict) -> bool:
        """Validate configuration structure"""
        required_keys = [
            ['preprocessing', 'normalization', 'method'],
            ['preprocessing', 'missing_data', 'fill_method'],
            ['targets', 'horizons']
        ]

        for key_path in required_keys:
            current = config
            for key in key_path:
                if key not in current:
                    print(f"⚠️ Missing config key: {'.'.join(key_path)}")
                    return False
                current = current[key]

        return True

    def _get_default_config(self) -> Dict:
        """Get default configuration"""
        return {
            'preprocessing': {
                'normalization': {
                    'method': 'robust',
                    'outlier_threshold': 3.0
                },
                'missing_data': {
                    'fill_method': 'forward_fill',
                    'max_missing_ratio': 0.1
                }
            },
            'timeframes': {
                'rolling_windows': [5, 10, 20, 50, 100]
            },
            'targets': {
                'horizons': [5, 10, 20],
                'thresholds': {
                    'buy': 0.05,
                    'sell': -0.03
                },
                'confidence_method': 'volatility_adjusted'
            },
            'feature_selection': {
                'correlation_threshold': 0.85,
                'max_features': 100,
                'importance_threshold': 0.01
            }
        }

    def preprocess_pipeline(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Complete preprocessing pipeline for all timeframes"""
        processed_data = {}

        for timeframe, df in data.items():
            print(f"🔄 Preprocessing {timeframe} data...")

            try:
                # 1. Clean data
                df_clean = self._clean_data(df, timeframe)

                # 2. Handle missing values
                df_filled = self._handle_missing_data(df_clean, timeframe)

                # 3. Remove outliers
                df_no_outliers = self._remove_outliers(df_filled, timeframe)

                # 4. Normalize features
                df_normalized = self._normalize_features(df_no_outliers, timeframe)

                processed_data[timeframe] = df_normalized
                print(f"✅ Completed preprocessing for {timeframe}: {df_normalized.shape}")

            except Exception as e:
                print(f"❌ Error preprocessing {timeframe}: {e}")
                # Return original data if preprocessing fails
                processed_data[timeframe] = df

        return processed_data

    def _clean_data(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Basic data cleaning"""
        df = df.copy()

        # Remove duplicate timestamps if timestamp column exists
        if 'timestamp' in df.columns:
            original_len = len(df)
            df = df.drop_duplicates(subset=['timestamp'], keep='last')
            df = df.sort_values('timestamp')

            if len(df) < original_len:
                print(f"  🧹 Removed {original_len - len(df)} duplicate timestamps")

        # Validate OHLC relationships if OHLC columns exist
        ohlc_cols = ['open', 'high', 'low', 'close']
        if all(col in df.columns for col in ohlc_cols):
            invalid_ohlc = (
                    (df['high'] < df['low']) |
                    (df['high'] < df['open']) |
                    (df['high'] < df['close']) |
                    (df['low'] > df['open']) |
                    (df['low'] > df['close'])
            )

            if invalid_ohlc.sum() > 0:
                print(f"  ⚠️ Fixed {invalid_ohlc.sum()} invalid OHLC rows")
                df = df[~invalid_ohlc]

        return df

    def _handle_missing_data(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Handle missing values based on configuration"""
        df = df.copy()

        # Safely get config values with defaults
        try:
            method = self.config['preprocessing']['missing_data']['fill_method']
        except KeyError:
            method = 'forward_fill'
            print(f"  ⚠️ Using default missing data method: {method}")

        try:
            max_ratio = self.config['preprocessing']['missing_data']['max_missing_ratio']
        except KeyError:
            max_ratio = 0.1
            print(f"  ⚠️ Using default max missing ratio: {max_ratio}")

        # Check missing data ratio
        missing_ratio = df.isnull().sum() / len(df)
        high_missing_cols = missing_ratio[missing_ratio > max_ratio].index.tolist()

        if high_missing_cols:
            print(f"  🗑️ Dropping {len(high_missing_cols)} columns with >{max_ratio * 100}% missing data")
            df = df.drop(columns=high_missing_cols)

        # Fill missing values
        if method == "forward_fill":
            df = df.fillna(method='ffill').fillna(method='bfill')
        elif method == "knn":
            # Use KNN imputer for technical indicators
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                imputer_key = f"{timeframe}_knn"
                if imputer_key not in self.imputers:
                    self.imputers[imputer_key] = KNNImputer(n_neighbors=5)
                    df[numeric_cols] = self.imputers[imputer_key].fit_transform(df[numeric_cols])
                else:
                    df[numeric_cols] = self.imputers[imputer_key].transform(df[numeric_cols])

        # Fill any remaining NaNs
        df = df.fillna(0)

        return df

    def _remove_outliers(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Remove statistical outliers"""
        df = df.copy()

        try:
            threshold = self.config['preprocessing']['normalization']['outlier_threshold']
        except KeyError:
            threshold = 3.0
            print(f"  ⚠️ Using default outlier threshold: {threshold}")

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col not in ['timestamp']]

        outliers_removed = 0
        for col in numeric_cols:
            if df[col].notna().sum() < 2:  # Need at least 2 values
                continue

            # Use IQR method for price-based columns, Z-score for indicators
            if any(price_term in col.lower() for price_term in ['price', 'open', 'high', 'low', 'close']):
                # IQR method for prices
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                if IQR > 0:
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
                else:
                    outliers = pd.Series([False] * len(df), index=df.index)
            else:
                # Z-score method for indicators
                col_mean = df[col].mean()
                col_std = df[col].std()
                if col_std > 0:
                    z_scores = np.abs((df[col] - col_mean) / col_std)
                    outliers = z_scores > threshold
                else:
                    outliers = pd.Series([False] * len(df), index=df.index)

            if outliers.sum() > 0:
                outliers_removed += outliers.sum()
                df.loc[outliers, col] = np.nan

        if outliers_removed > 0:
            print(f"  🧹 Removed {outliers_removed} outlier values")

        # Forward fill the NaN values created by outlier removal
        df = df.fillna(method='ffill').fillna(method='bfill').fillna(0)

        return df

    def _normalize_features(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Normalize features based on their type"""
        # print(f"  ⚠️ Skipping normalization to preserve raw price relationships")
        df = df.copy()


        try:
            method = self.config['preprocessing']['normalization']['method']
        except KeyError:
            method = 'robust'
            print(f"  ⚠️ Using default normalization method: {method}")

        # Get scaler
        scaler_key = f"{timeframe}_{method}"
        if scaler_key not in self.scalers:
            if method == "robust":
                self.scalers[scaler_key] = RobustScaler()
            elif method == "standard":
                self.scalers[scaler_key] = StandardScaler()
            elif method == "minmax":
                self.scalers[scaler_key] = MinMaxScaler()
            else:
                # Default to robust scaler
                self.scalers[scaler_key] = RobustScaler()

        # Separate different types of features
        price_cols = [col for col in df.columns if
                      any(term in col.lower() for term in ['open', 'high', 'low', 'close', 'volume'])]
        indicator_cols = [col for col in df.columns if
                          col not in price_cols and col not in ['timestamp', 'ticker', 'timeframe']]

        # Normalize indicators (not raw prices)
        if indicator_cols and len(df) > 0:
            try:
                # Only normalize numeric columns with sufficient data
                numeric_indicators = []
                for col in indicator_cols:
                    if df[col].dtype in ['float64', 'float32', 'int64', 'int32'] and df[col].notna().sum() > 1:
                        numeric_indicators.append(col)

                if numeric_indicators:
                    # Check for constant features before scaling
                    non_constant_indicators = []
                    for col in numeric_indicators:
                        if df[col].std() > 1e-8:  # Not constant
                            non_constant_indicators.append(col)

                    if non_constant_indicators:
                        df[non_constant_indicators] = self.scalers[scaler_key].fit_transform(
                            df[non_constant_indicators])
                        print(f"  📏 Normalized {len(non_constant_indicators)} indicator features")

            except Exception as e:
                print(f"  ⚠️ Normalization warning: {e}")

        return df


    def get_feature_stats(self, data: Dict[str, pd.DataFrame]) -> Dict:
        """Get preprocessing statistics"""
        stats = {}

        for timeframe, df in data.items():
            if 'timestamp' in df.columns:
                date_range = (df['timestamp'].min(), df['timestamp'].max())
            else:
                date_range = ('N/A', 'N/A')

            stats[timeframe] = {
                'total_features': len(df.columns),
                'missing_ratio': df.isnull().sum().sum() / (len(df) * len(df.columns)) if len(df) > 0 else 0,
                'date_range': date_range,
                'total_records': len(df)
            }

        return stats
