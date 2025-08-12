import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
from sklearn.model_selection import TimeSeriesSplit
import yaml
import logging


class TimeSeriesDataSplitter:
    """Specialized data splitting for time series trading data"""

    def __init__(self, config_path: str = "config/model_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.logger = logging.getLogger(__name__)

    def split_data(self, df: pd.DataFrame, target_col: str) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
        """Main data splitting function"""

        method = self.config['data_split']['method']

        if method == "time_series":
            return self._time_series_split(df, target_col)
        elif method == "walk_forward":
            return self._walk_forward_split(df, target_col)
        else:
            raise ValueError(f"Unknown split method: {method}")

    def _time_series_split(self, df: pd.DataFrame, target_col: str) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
        """Time-based split maintaining temporal order"""

        # Sort by timestamp
        df_sorted = df.sort_values('timestamp').copy()

        # Remove rows with missing targets
        df_clean = df_sorted.dropna(subset=[target_col])

        # Calculate split indices
        total_samples = len(df_clean)
        train_ratio = self.config['data_split']['train_ratio']
        val_ratio = self.config['data_split']['validation_ratio']
        gap_days = self.config['data_split']['gap_days']

        train_end_idx = int(total_samples * train_ratio)
        val_end_idx = int(total_samples * (train_ratio + val_ratio))

        # Add gaps to prevent data leakage
        if gap_days > 0:
            # Convert gap days to number of samples (approximate)
            gap_samples = self._days_to_samples(df_clean, gap_days)

            val_start_idx = min(train_end_idx + gap_samples, total_samples)
            test_start_idx = min(val_end_idx + gap_samples, total_samples)
        else:
            val_start_idx = train_end_idx
            test_start_idx = val_end_idx

        # Create splits
        train_df = df_clean.iloc[:train_end_idx]
        val_df = df_clean.iloc[val_start_idx:val_end_idx]
        test_df = df_clean.iloc[test_start_idx:]

        # Separate features and targets
        feature_cols = [col for col in df_clean.columns if col not in [target_col, 'timestamp']]

        splits = {
            'train': (train_df[feature_cols], train_df[target_col]),
            'validation': (val_df[feature_cols], val_df[target_col]),
            'test': (test_df[feature_cols], test_df[target_col])
        }

        # Log split information
        self.logger.info(f"Data split completed:")
        self.logger.info(
            f"  Train: {len(train_df)} samples ({train_df['timestamp'].min()} to {train_df['timestamp'].max()})")
        self.logger.info(
            f"  Validation: {len(val_df)} samples ({val_df['timestamp'].min()} to {val_df['timestamp'].max()})")
        self.logger.info(
            f"  Test: {len(test_df)} samples ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})")

        return splits

    def _walk_forward_split(self, df: pd.DataFrame, target_col: str) -> Dict[str, List[Tuple[pd.DataFrame, pd.Series]]]:
        """Walk-forward analysis splits"""

        cv_folds = self.config['validation']['cv_folds']

        # Create time series cross-validator
        tscv = TimeSeriesSplit(n_splits=cv_folds)

        df_clean = df.dropna(subset=[target_col]).sort_values('timestamp')
        feature_cols = [col for col in df_clean.columns if col not in [target_col, 'timestamp']]

        splits = {
            'walk_forward': []
        }

        for fold, (train_idx, val_idx) in enumerate(tscv.split(df_clean)):
            train_data = df_clean.iloc[train_idx]
            val_data = df_clean.iloc[val_idx]

            train_split = (train_data[feature_cols], train_data[target_col])
            val_split = (val_data[feature_cols], val_data[target_col])

            splits['walk_forward'].append({
                'fold': fold,
                'train': train_split,
                'validation': val_split,
                'train_period': (train_data['timestamp'].min(), train_data['timestamp'].max()),
                'val_period': (val_data['timestamp'].min(), val_data['timestamp'].max())
            })

        return splits

    def _days_to_samples(self, df: pd.DataFrame, days: int) -> int:
        """Convert days to approximate number of samples"""

        if 'timestamp' not in df.columns:
            return days  # Fallback

        # Calculate average time between samples
        time_diffs = df['timestamp'].diff().dropna()
        avg_time_diff = time_diffs.mean()

        # Convert days to samples
        samples = int(pd.Timedelta(days=days) / avg_time_diff)

        return max(1, samples)

    def validate_splits(self, splits: Dict) -> List[str]:
        """Validate data splits for common issues"""

        issues = []

        if 'train' in splits and 'validation' in splits and 'test' in splits:
            train_X, train_y = splits['train']
            val_X, val_y = splits['validation']
            test_X, test_y = splits['test']

            # Check minimum sample sizes
            min_samples = 100
            if len(train_y) < min_samples:
                issues.append(f"Training set too small: {len(train_y)} < {min_samples}")
            if len(val_y) < min_samples // 2:
                issues.append(f"Validation set too small: {len(val_y)} < {min_samples // 2}")
            if len(test_y) < min_samples // 2:
                issues.append(f"Test set too small: {len(test_y)} < {min_samples // 2}")

            # Check class distribution
            for split_name, (X, y) in [('train', (train_X, train_y)), ('val', (val_X, val_y)),
                                       ('test', (test_X, test_y))]:
                class_counts = y.value_counts()
                min_class_ratio = class_counts.min() / len(y)
                if min_class_ratio < 0.01:
                    issues.append(f"{split_name} set has severe class imbalance: {min_class_ratio:.3f}")

            # Check feature consistency
            if not all(train_X.columns.equals(val_X.columns) and train_X.columns.equals(test_X.columns)):
                issues.append("Feature columns not consistent across splits")

        return issues