"""
enhanced_data_splitting.py - Enhanced Data Splitting & Ticker Management

This module provides better control over:
1. Train/Test/Validation splits
2. Ticker-level splits (some tickers for training, others for testing)
3. Time-based splits (earlier data for training, recent for testing)
4. Cross-validation strategies for time series
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class EnhancedDataSplitter:
    """
    Advanced data splitting for multi-timeframe trading systems
    """

    def __init__(self, ml_pipeline):
        self.ml_pipeline = ml_pipeline
        self.split_config = {}

    def create_ticker_splits(self, method='random', train_ratio=0.7, val_ratio=0.15,
                           test_ratio=0.15, random_state=42):
        """
        Split tickers into train/validation/test sets

        Parameters:
        method: str, 'random' or 'alphabetical' or 'custom'
        train_ratio: float, proportion of tickers for training
        val_ratio: float, proportion of tickers for validation
        test_ratio: float, proportion of tickers for testing
        """

        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Ratios must sum to 1.0")

        # Get all available tickers
        if 'ticker' not in self.ml_pipeline.df.columns:
            raise ValueError("No ticker column found in data")

        all_tickers = self.ml_pipeline.df['ticker'].unique()
        n_tickers = len(all_tickers)

        print(f"Total tickers available: {n_tickers}")

        if method == 'random':
            np.random.seed(random_state)
            shuffled_tickers = np.random.permutation(all_tickers)
        elif method == 'alphabetical':
            shuffled_tickers = sorted(all_tickers)
        else:
            shuffled_tickers = all_tickers

        # Calculate split indices
        train_end = int(n_tickers * train_ratio)
        val_end = train_end + int(n_tickers * val_ratio)

        ticker_splits = {
            'train_tickers': shuffled_tickers[:train_end].tolist(),
            'val_tickers': shuffled_tickers[train_end:val_end].tolist(),
            'test_tickers': shuffled_tickers[val_end:].tolist()
        }

        print(f"Ticker splits:")
        print(f"  Train: {len(ticker_splits['train_tickers'])} tickers")
        print(f"  Validation: {len(ticker_splits['val_tickers'])} tickers")
        print(f"  Test: {len(ticker_splits['test_tickers'])} tickers")

        self.split_config['ticker_splits'] = ticker_splits
        return ticker_splits

    def create_time_splits(self, method='percentage', train_ratio=0.7, val_ratio=0.15,
                          test_ratio=0.15, split_date=None, lookback_days=None):
        """
        Split data by time periods

        Parameters:
        method: str, 'percentage', 'date', or 'rolling'
        train_ratio: float, proportion of time for training
        val_ratio: float, proportion of time for validation
        test_ratio: float, proportion of time for testing
        split_date: str, specific date to split on (YYYY-MM-DD)
        lookback_days: int, days to look back for rolling splits
        """

        if 'timestamp' not in self.ml_pipeline.df.columns:
            raise ValueError("No timestamp column found in data")

        df_sorted = self.ml_pipeline.df.sort_values('timestamp')

        if method == 'percentage':
            total_rows = len(df_sorted)
            train_end = int(total_rows * train_ratio)
            val_end = train_end + int(total_rows * val_ratio)

            time_splits = {
                'train_end_idx': train_end,
                'val_end_idx': val_end,
                'train_start_date': df_sorted['timestamp'].iloc[0],
                'train_end_date': df_sorted['timestamp'].iloc[train_end-1],
                'val_start_date': df_sorted['timestamp'].iloc[train_end],
                'val_end_date': df_sorted['timestamp'].iloc[val_end-1],
                'test_start_date': df_sorted['timestamp'].iloc[val_end],
                'test_end_date': df_sorted['timestamp'].iloc[-1]
            }

        elif method == 'date':
            if split_date is None:
                raise ValueError("split_date required for date method")

            split_date = pd.to_datetime(split_date)
            val_split_date = split_date + timedelta(days=30)  # 30 days for validation

            train_mask = df_sorted['timestamp'] < split_date
            val_mask = (df_sorted['timestamp'] >= split_date) & (df_sorted['timestamp'] < val_split_date)
            test_mask = df_sorted['timestamp'] >= val_split_date

            time_splits = {
                'train_mask': train_mask,
                'val_mask': val_mask,
                'test_mask': test_mask,
                'split_date': split_date,
                'val_split_date': val_split_date
            }

        elif method == 'rolling':
            if lookback_days is None:
                lookback_days = 365  # Default 1 year

            latest_date = df_sorted['timestamp'].max()
            test_start = latest_date - timedelta(days=int(lookback_days * test_ratio))
            val_start = test_start - timedelta(days=int(lookback_days * val_ratio))
            train_start = val_start - timedelta(days=int(lookback_days * train_ratio))

            time_splits = {
                'train_start': train_start,
                'val_start': val_start,
                'test_start': test_start,
                'latest_date': latest_date
            }

        print(f"Time splits created using {method} method")
        self.split_config['time_splits'] = time_splits
        return time_splits

    def get_split_datasets(self, split_type='both'):
        """
        Get actual train/val/test datasets based on splits

        Parameters:
        split_type: str, 'ticker_only', 'time_only', or 'both'

        Returns:
        dict with train_df, val_df, test_df
        """

        if split_type == 'ticker_only':
            return self._get_ticker_split_datasets()
        elif split_type == 'time_only':
            return self._get_time_split_datasets()
        elif split_type == 'both':
            return self._get_combined_split_datasets()
        else:
            raise ValueError("split_type must be 'ticker_only', 'time_only', or 'both'")

    def _get_ticker_split_datasets(self):
        """Split by tickers only"""
        if 'ticker_splits' not in self.split_config:
            raise ValueError("Must call create_ticker_splits() first")

        splits = self.split_config['ticker_splits']

        train_df = self.ml_pipeline.df[
            self.ml_pipeline.df['ticker'].isin(splits['train_tickers'])
        ].copy()

        val_df = self.ml_pipeline.df[
            self.ml_pipeline.df['ticker'].isin(splits['val_tickers'])
        ].copy()

        test_df = self.ml_pipeline.df[
            self.ml_pipeline.df['ticker'].isin(splits['test_tickers'])
        ].copy()

        return {
            'train_df': train_df,
            'val_df': val_df,
            'test_df': test_df
        }

    def _get_time_split_datasets(self):
        """Split by time only"""
        if 'time_splits' not in self.split_config:
            raise ValueError("Must call create_time_splits() first")

        splits = self.split_config['time_splits']
        df_sorted = self.ml_pipeline.df.sort_values('timestamp')

        if 'train_end_idx' in splits:  # Percentage method
            train_df = df_sorted.iloc[:splits['train_end_idx']].copy()
            val_df = df_sorted.iloc[splits['train_end_idx']:splits['val_end_idx']].copy()
            test_df = df_sorted.iloc[splits['val_end_idx']:].copy()

        elif 'train_mask' in splits:  # Date method
            train_df = df_sorted[splits['train_mask']].copy()
            val_df = df_sorted[splits['val_mask']].copy()
            test_df = df_sorted[splits['test_mask']].copy()

        else:  # Rolling method
            train_df = df_sorted[
                (df_sorted['timestamp'] >= splits['train_start']) &
                (df_sorted['timestamp'] < splits['val_start'])
            ].copy()

            val_df = df_sorted[
                (df_sorted['timestamp'] >= splits['val_start']) &
                (df_sorted['timestamp'] < splits['test_start'])
            ].copy()

            test_df = df_sorted[
                df_sorted['timestamp'] >= splits['test_start']
            ].copy()

        return {
            'train_df': train_df,
            'val_df': val_df,
            'test_df': test_df
        }

    def _get_combined_split_datasets(self):
        """Split by both tickers and time"""
        if 'ticker_splits' not in self.split_config or 'time_splits' not in self.split_config:
            raise ValueError("Must call both create_ticker_splits() and create_time_splits() first")

        # First split by time
        time_datasets = self._get_time_split_datasets()

        # Then split each time period by tickers
        ticker_splits = self.split_config['ticker_splits']

        combined_datasets = {}

        for period, df in time_datasets.items():
            if period == 'train_df':
                # Use train tickers for train period
                tickers_to_use = ticker_splits['train_tickers']
            elif period == 'val_df':
                # Use validation tickers for validation period
                tickers_to_use = ticker_splits['val_tickers']
            else:  # test_df
                # Use test tickers for test period
                tickers_to_use = ticker_splits['test_tickers']

            combined_datasets[period] = df[
                df['ticker'].isin(tickers_to_use)
            ].copy()

        return combined_datasets

    def create_cross_validation_splits(self, n_splits=5, method='time_series'):
        """
        Create cross-validation splits for time series data

        Parameters:
        n_splits: int, number of CV splits
        method: str, 'time_series' or 'ticker_based'
        """

        if method == 'time_series':
            # Time series split - respects temporal order
            tscv = TimeSeriesSplit(n_splits=n_splits)
            cv_splits = []

            df_sorted = self.ml_pipeline.df.sort_values('timestamp')

            for train_idx, test_idx in tscv.split(df_sorted):
                cv_splits.append({
                    'train_df': df_sorted.iloc[train_idx].copy(),
                    'test_df': df_sorted.iloc[test_idx].copy()
                })

        elif method == 'ticker_based':
            # Split by tickers for each fold
            all_tickers = self.ml_pipeline.df['ticker'].unique()
            np.random.shuffle(all_tickers)

            fold_size = len(all_tickers) // n_splits
            cv_splits = []

            for i in range(n_splits):
                start_idx = i * fold_size
                end_idx = (i + 1) * fold_size if i < n_splits - 1 else len(all_tickers)

                test_tickers = all_tickers[start_idx:end_idx]
                train_tickers = all_tickers[~np.isin(all_tickers, test_tickers)]

                train_df = self.ml_pipeline.df[
                    self.ml_pipeline.df['ticker'].isin(train_tickers)
                ].copy()

                test_df = self.ml_pipeline.df[
                    self.ml_pipeline.df['ticker'].isin(test_tickers)
                ].copy()

                cv_splits.append({
                    'train_df': train_df,
                    'test_df': test_df,
                    'train_tickers': train_tickers.tolist(),
                    'test_tickers': test_tickers.tolist()
                })

        self.split_config['cv_splits'] = cv_splits
        print(f"Created {len(cv_splits)} cross-validation splits using {method} method")
        return cv_splits

    def print_split_summary(self):
        """Print summary of all splits"""
        print("\n" + "="*60)
        print("              DATA SPLIT SUMMARY")
        print("="*60)

        if 'ticker_splits' in self.split_config:
            splits = self.split_config['ticker_splits']
            print(f"\n📊 Ticker Splits:")
            print(f"  Train Tickers: {len(splits['train_tickers'])}")
            print(f"  Val Tickers: {len(splits['val_tickers'])}")
            print(f"  Test Tickers: {len(splits['test_tickers'])}")

            # Show some example tickers
            print(f"\n  Example Train Tickers: {splits['train_tickers'][:5]}")
            print(f"  Example Test Tickers: {splits['test_tickers'][:5]}")

        if 'time_splits' in self.split_config:
            print(f"\n📅 Time Splits:")
            splits = self.split_config['time_splits']

            if 'train_end_date' in splits:
                print(f"  Train Period: {splits['train_start_date']} to {splits['train_end_date']}")
                print(f"  Val Period: {splits['val_start_date']} to {splits['val_end_date']}")
                print(f"  Test Period: {splits['test_start_date']} to {splits['test_end_date']}")

        # Get actual dataset sizes
        try:
            datasets = self.get_split_datasets()
            print(f"\n📈 Dataset Sizes:")
            for name, df in datasets.items():
                print(f"  {name}: {len(df):,} rows")

        except Exception as e:
            print(f"\n⚠️  Could not calculate dataset sizes: {e}")

class EnhancedMLPipelineWithSplits:
    """
    Enhanced ML Pipeline with proper train/test/validation splits
    """

    def __init__(self, ml_pipeline):
        self.ml_pipeline = ml_pipeline
        self.data_splitter = EnhancedDataSplitter(ml_pipeline)
        self.split_results = {}

    def setup_data_splits(self, ticker_split_method='random', time_split_method='percentage',
                         ticker_ratios=(0.7, 0.15, 0.15), time_ratios=(0.7, 0.15, 0.15),
                         split_type='both'):
        """
        Setup comprehensive data splits

        Parameters:
        ticker_split_method: str, how to split tickers ('random', 'alphabetical')
        time_split_method: str, how to split time ('percentage', 'date', 'rolling')
        ticker_ratios: tuple, (train, val, test) ratios for tickers
        time_ratios: tuple, (train, val, test) ratios for time
        split_type: str, 'ticker_only', 'time_only', or 'both'
        """

        print("Setting up data splits...")

        if split_type in ['ticker_only', 'both']:
            # Create ticker splits
            self.data_splitter.create_ticker_splits(
                method=ticker_split_method,
                train_ratio=ticker_ratios[0],
                val_ratio=ticker_ratios[1],
                test_ratio=ticker_ratios[2]
            )

        if split_type in ['time_only', 'both']:
            # Create time splits
            self.data_splitter.create_time_splits(
                method=time_split_method,
                train_ratio=time_ratios[0],
                val_ratio=time_ratios[1],
                test_ratio=time_ratios[2]
            )

        # Get the actual datasets
        self.datasets = self.data_splitter.get_split_datasets(split_type=split_type)

        # Print summary
        self.data_splitter.print_split_summary()

        return self.datasets

    def train_with_validation(self, timeframe, use_validation=True):
        """
        Train models with proper validation

        Parameters:
        timeframe: str, timeframe to train for
        use_validation: bool, whether to use validation set for model selection
        """

        if not hasattr(self, 'datasets'):
            raise ValueError("Must call setup_data_splits() first")

        print(f"\nTraining models for {timeframe} with validation...")

        # Prepare datasets for this timeframe
        train_X, train_y = self._prepare_timeframe_data(self.datasets['train_df'], timeframe)
        val_X, val_y = self._prepare_timeframe_data(self.datasets['val_df'], timeframe)
        test_X, test_y = self._prepare_timeframe_data(self.datasets['test_df'], timeframe)

        print(f"Train set: {len(train_X)} samples")
        print(f"Validation set: {len(val_X)} samples")
        print(f"Test set: {len(test_X)} samples")

        # Train models
        models = self.ml_pipeline.get_models()
        trained_models = {}

        for name, model in models.items():
            print(f"\nTraining {name}...")

            # Train on training set
            model.fit(train_X, train_y)

            # Evaluate on validation set
            val_pred = model.predict(val_X)
            val_accuracy = (val_pred == val_y).mean()

            # Evaluate on test set
            test_pred = model.predict(test_X)
            test_accuracy = (test_pred == test_y).mean()

            print(f"  Validation Accuracy: {val_accuracy:.4f}")
            print(f"  Test Accuracy: {test_accuracy:.4f}")

            trained_models[name] = {
                'model': model,
                'val_accuracy': val_accuracy,
                'test_accuracy': test_accuracy,
                'val_predictions': val_pred,
                'test_predictions': test_pred
            }

        self.split_results[timeframe] = {
            'models': trained_models,
            'val_y': val_y,
            'test_y': test_y,
            'train_size': len(train_X),
            'val_size': len(val_X),
            'test_size': len(test_X)
        }

        return trained_models

    def _prepare_timeframe_data(self, df, timeframe):
        """Prepare features and labels for a specific timeframe from a dataset"""
        if df.empty:
            return np.array([]), np.array([])

        # Temporarily set the ML pipeline's df to this subset
        original_df = self.ml_pipeline.df
        self.ml_pipeline.df = df

        try:
            # Prepare features and labels
            self.ml_pipeline.prepare_features()
            self.ml_pipeline.create_labels()

            if timeframe not in self.ml_pipeline.label_columns:
                raise ValueError(f"Timeframe {timeframe} not available in labels")

            X, y = self.ml_pipeline.prepare_data_for_timeframe(timeframe)
            X = self.ml_pipeline.feature_engineering(X)

            return X.values, y.values

        finally:
            # Restore original df
            self.ml_pipeline.df = original_df

    def evaluate_split_performance(self):
        """Evaluate performance across all splits"""
        print("\n" + "="*60)
        print("          SPLIT PERFORMANCE EVALUATION")
        print("="*60)

        for timeframe, results in self.split_results.items():
            print(f"\n📊 {timeframe} Results:")
            print(f"  Dataset Sizes - Train: {results['train_size']}, "
                  f"Val: {results['val_size']}, Test: {results['test_size']}")

            print(f"\n  Model Performance:")
            for model_name, model_data in results['models'].items():
                val_acc = model_data['val_accuracy']
                test_acc = model_data['test_accuracy']

                # Check for overfitting
                overfit_warning = "⚠️ " if (val_acc - test_acc) > 0.05 else ""

                print(f"    {model_name:8s}: Val={val_acc:.4f}, Test={test_acc:.4f} {overfit_warning}")

    def get_best_models(self, metric='val_accuracy'):
        """Get best performing models based on validation or test accuracy"""
        best_models = {}

        for timeframe, results in self.split_results.items():
            best_model_name = max(
                results['models'].keys(),
                key=lambda k: results['models'][k][metric]
            )

            best_models[timeframe] = {
                'model_name': best_model_name,
                'model': results['models'][best_model_name]['model'],
                'performance': results['models'][best_model_name]
            }

        return best_models