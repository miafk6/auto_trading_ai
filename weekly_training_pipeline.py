#!/usr/bin/env python3
"""
Weekly Model Training Pipeline for Buy/Sell Prediction

This script handles:
1. Loading processed features from all timeframes
2. Feature selection and scaling
3. Model training with cross-validation
4. Model evaluation and deployment
5. Prediction generation for current universe
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import json
import logging
import joblib
from typing import Dict, List, Tuple, Optional, Any
import warnings

warnings.filterwarnings('ignore')

# ML imports
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import lightgbm as lgb
import optuna


class WeeklyTrainingPipeline:
    """Weekly model training and deployment pipeline"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Paths
        self.features_root = Path(config['features_dir'])
        self.models_dir = Path(config['models_dir'])
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Training parameters
        self.training_window_days = config.get('training_window_days', 1095)  # 3 years
        self.validation_days = config.get('validation_days', 60)  # 2 months
        self.min_samples_per_ticker = config.get('min_samples_per_ticker', 100)

        # Feature selection
        self.max_features = config.get('max_features', 200)
        self.feature_selection_methods = config.get('feature_selection_methods',
                                                    ['univariate', 'importance'])

        # Model parameters
        self.target_horizons = config.get('target_horizons', ['5d', '10d'])
        self.model_types = config.get('model_types', ['lgb', 'rf'])

        # Version
        self.model_version = datetime.now().strftime('%Y%m%d_%H%M')

        self.results = {
            'training_date': datetime.now().isoformat(),
            'model_version': self.model_version,
            'performance': {},
            'feature_importance': {},
            'deployment_status': {}
        }

    def run_weekly_training(self) -> Dict[str, Any]:
        """Execute the complete weekly training pipeline"""

        self.logger.info(f"Starting weekly training pipeline (version: {self.model_version})")

        try:
            # 1. Load and prepare training data
            training_data = self._load_training_data()
            if training_data.empty:
                raise ValueError("No training data available")

            # 2. Generate labels for data that now has complete forward returns
            training_data = self._update_labels(training_data)

            # 3. Train models for each target horizon
            for horizon in self.target_horizons:
                self.logger.info(f"Training models for horizon: {horizon}")

                # Prepare data for this horizon
                X, y, feature_names = self._prepare_training_data(training_data, horizon)

                if len(y.unique()) < 2:
                    self.logger.warning(f"Insufficient class diversity for {horizon}")
                    continue

                # Feature selection
                selected_features, feature_scores = self._select_features(X, y, feature_names)
                X_selected = X[selected_features]

                # Train and evaluate models
                best_model, best_scaler, model_performance = self._train_models(
                    X_selected, y, horizon
                )

                if best_model is not None:
                    # Save model artifacts
                    self._save_model_artifacts(
                        best_model, best_scaler, selected_features,
                        horizon, model_performance
                    )

                    # Generate predictions for current universe
                    predictions = self._generate_predictions(
                        best_model, best_scaler, selected_features, horizon
                    )

                    # Store results
                    self.results['performance'][horizon] = model_performance
                    self.results['feature_importance'][horizon] = feature_scores

                    self.logger.info(f"Model training completed for {horizon}")
                else:
                    self.logger.error(f"Model training failed for {horizon}")

            # 4. Update deployment metadata
            self._update_deployment_metadata()

            self.logger.info("Weekly training pipeline completed successfully")
            return self.results

        except Exception as e:
            self.logger.error(f"Training pipeline failed: {e}")
            self.results['error'] = str(e)
            return self.results

    def _load_training_data(self) -> pd.DataFrame:
        """Load processed features from all timeframes and tickers"""

        self.logger.info("Loading training data")

        # Find the most recent feature version
        feature_version = self._get_latest_feature_version()
        if not feature_version:
            raise ValueError("No feature versions found")

        self.logger.info(f"Using feature version: {feature_version}")

        # Load features from primary timeframe (1d)
        primary_tf = '1d'
        feature_dir = self.features_root / primary_tf / feature_version

        if not feature_dir.exists():
            raise ValueError(f"Feature directory not found: {feature_dir}")

        # Load all ticker feature files
        all_features = []
        ticker_count = 0

        for feature_file in feature_dir.glob('*_features.parquet'):
            try:
                df = pd.read_parquet(feature_file)

                # Basic data quality checks
                if len(df) < self.min_samples_per_ticker:
                    continue

                # Ensure required columns exist
                if 'timestamp' not in df.columns or 'close' not in df.columns:
                    continue

                # Add derived features
                df = self._add_derived_features(df)

                all_features.append(df)
                ticker_count += 1

                if ticker_count % 100 == 0:
                    self.logger.info(f"Loaded features for {ticker_count} tickers")

            except Exception as e:
                self.logger.warning(f"Could not load {feature_file}: {e}")

        if not all_features:
            return pd.DataFrame()

        # Combine all features
        combined_features = pd.concat(all_features, ignore_index=True)

        # Load cross-sectional features if available
        cs_features = self._load_cross_sectional_features(feature_version)
        if not cs_features.empty:
            combined_features = self._merge_cross_sectional_features(
                combined_features, cs_features
            )

        # Apply time-based filtering for training window
        end_date = datetime.now() - timedelta(days=10)  # Avoid label leakage
        start_date = end_date - timedelta(days=self.training_window_days)

        combined_features['date'] = pd.to_datetime(combined_features['timestamp']).dt.date
        combined_features = combined_features[
            (combined_features['date'] >= start_date.date()) &
            (combined_features['date'] <= end_date.date())
            ]

        self.logger.info(f"Loaded training data: {len(combined_features)} rows, "
                         f"{ticker_count} tickers")

        return combined_features.sort_values(['ticker', 'timestamp']).reset_index(drop=True)

    def _update_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Update labels for data that now has complete forward returns"""

        self.logger.info("Updating labels with complete forward return data")

        df = df.copy()

        # Calculate forward returns for each horizon
        for horizon in self.target_horizons:
            horizon_days = int(horizon.replace('d', ''))

            # Group by ticker to calculate forward returns
            def calc_forward_returns(group):
                group = group.sort_values('timestamp')
                group[f'future_return_{horizon}'] = (
                    group['close'].pct_change(horizon_days).shift(-horizon_days)
                )
                return group

            df = df.groupby('ticker').apply(calc_forward_returns).reset_index(drop=True)

            # Create classification labels
            future_returns = df[f'future_return_{horizon}']

            # Dynamic thresholds based on volatility
            buy_threshold = future_returns.quantile(0.7)  # Top 30%
            sell_threshold = future_returns.quantile(0.3)  # Bottom 30%

            df[f'label_{horizon}'] = np.where(
                future_returns > buy_threshold, 2,  # Strong buy
                np.where(future_returns < sell_threshold, 0, 1)  # Hold/weak
            )

            # Binary buy signal (for focused model)
            df[f'buy_signal_{horizon}'] = (future_returns > buy_threshold).astype(int)

        return df

    def _prepare_training_data(self, df: pd.DataFrame, horizon: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Prepare features and target for model training"""

        target_col = f'label_{horizon}'
        if target_col not in df.columns:
            raise ValueError(f"Target column {target_col} not found")

        # Remove rows with missing targets
        valid_data = df.dropna(subset=[target_col]).copy()

        # Define feature columns (exclude metadata and future-looking columns)
        exclude_cols = {
            'ticker', 'timeframe', 'timestamp', 'date',
            'open', 'high', 'low', 'close', 'volume'  # Keep raw prices out
        }

        # Exclude future-looking columns
        exclude_cols.update([col for col in valid_data.columns
                             if col.startswith(('future_', 'label_')) and col != target_col])

        feature_cols = [col for col in valid_data.columns if col not in exclude_cols]

        # Handle missing values in features
        X = valid_data[feature_cols].copy()

        # Forward fill then backward fill
        X = X.groupby(valid_data['ticker']).fillna(method='ffill').fillna(method='bfill')

        # Fill remaining NAs with median
        for col in X.columns:
            if X[col].isna().any():
                X[col].fillna(X[col].median(), inplace=True)

        y = valid_data[target_col]

        self.logger.info(f"Training data prepared: {len(X)} samples, {len(feature_cols)} features")
        self.logger.info(f"Class distribution: {y.value_counts().to_dict()}")

        return X, y, feature_cols

    def _select_features(self, X: pd.DataFrame, y: pd.Series,
                         feature_names: List[str]) -> Tuple[List[str], Dict[str, float]]:
        """Select best features using multiple methods"""

        self.logger.info(f"Selecting features from {len(feature_names)} candidates")

        selected_features = set()
        feature_scores = {}

        # Method 1: Univariate feature selection
        if 'univariate' in self.feature_selection_methods:
            selector = SelectKBest(score_func=f_classif, k=min(self.max_features, len(feature_names)))
            selector.fit(X, y)

            univariate_features = [feature_names[i] for i in selector.get_support(indices=True)]
            selected_features.update(univariate_features)

            # Store scores
            for i, score in enumerate(selector.scores_):
                feature_scores[f"{feature_names[i]}_univariate"] = score

        # Method 2: Tree-based feature importance
        if 'importance' in self.feature_selection_methods:
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X, y)

            importance_scores = pd.Series(rf.feature_importances_, index=feature_names)
            top_important = importance_scores.nlargest(min(self.max_features // 2, len(feature_names)))
            selected_features.update(top_important.index.tolist())

            # Store importance scores
            for feature, importance in importance_scores.items():
                feature_scores[f"{feature}_importance"] = importance

        # Method 3: Mutual information
        if 'mutual_info' in self.feature_selection_methods:
            mi_scores = mutual_info_classif(X, y, random_state=42)
            mi_series = pd.Series(mi_scores, index=feature_names)
            top_mi = mi_series.nlargest(min(self.max_features // 3, len(feature_names)))
            selected_features.update(top_mi.index.tolist())

            # Store MI scores
            for feature, score in mi_series.items():
                feature_scores[f"{feature}_mutual_info"] = score

        # Ensure we don't exceed max features
        selected_features = list(selected_features)[:self.max_features]

        self.logger.info(f"Selected {len(selected_features)} features")

        return selected_features, feature_scores

    def _train_models(self, X: pd.DataFrame, y: pd.Series,
                      horizon: str) -> Tuple[Any, Any, Dict[str, float]]:
        """Train multiple models and select the best one"""

        self.logger.info(f"Training models for {horizon}")

        # Time series split for validation
        tscv = TimeSeriesSplit(n_splits=5)

        best_model = None
        best_scaler = None
        best_score = -np.inf
        model_performances = {}

        # Define models to try
        models = {}

        if 'lgb' in self.model_types:
            models['lightgbm'] = lgb.LGBMClassifier(
                objective='multiclass',
                num_class=len(y.unique()),
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )

        if 'rf' in self.model_types:
            models['random_forest'] = RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            )

        if 'gb' in self.model_types:
            models['gradient_boost'] = GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42
            )

        # Try different scalers
        scalers = {
            'standard': StandardScaler(),
            'robust': RobustScaler()
        }

        # Train each model with each scaler
        for model_name, model in models.items():
            for scaler_name, scaler in scalers.items():
                try:
                    # Scale features
                    X_scaled = pd.DataFrame(
                        scaler.fit_transform(X),
                        columns=X.columns,
                        index=X.index
                    )

                    # Cross-validation
                    cv_scores = cross_val_score(
                        model, X_scaled, y,
                        cv=tscv,
                        scoring='roc_auc_ovr',
                        n_jobs=-1
                    )

                    mean_score = cv_scores.mean()
                    std_score = cv_scores.std()

                    model_key = f"{model_name}_{scaler_name}"
                    model_performances[model_key] = {
                        'mean_cv_score': mean_score,
                        'std_cv_score': std_score,
                        'cv_scores': cv_scores.tolist()
                    }

                    self.logger.info(f"{model_key}: CV Score = {mean_score:.4f} (+/- {std_score:.4f})")

                    # Select best model
                    if mean_score > best_score:
                        best_score = mean_score
                        best_model = model
                        best_scaler = scaler

                        # Retrain on full dataset
                        X_scaled_full = pd.DataFrame(
                            scaler.fit_transform(X),
                            columns=X.columns
                        )
                        best_model.fit(X_scaled_full, y)

                except Exception as e:
                    self.logger.error(f"Training failed for {model_name}_{scaler_name}: {e}")

        if best_model is None:
            self.logger.error("No models trained successfully")
            return None, None, {}

        self.logger.info(f"Best model selected with CV score: {best_score:.4f}")

        return best_model, best_scaler, model_performances

    def _save_model_artifacts(self, model: Any, scaler: Any,
                              selected_features: List[str], horizon: str,
                              performance: Dict[str, Any]):
        """Save model artifacts for deployment"""

        model_dir = self.models_dir / f"model_{horizon}_{self.model_version}"
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        joblib.dump(model, model_dir / 'model.pkl')

        # Save scaler
        joblib.dump(scaler, model_dir / 'scaler.pkl')

        # Save feature list
        with open(model_dir / 'features.json', 'w') as f:
            json.dump(selected_features, f, indent=2)

        # Save metadata
        metadata = {
            'horizon': horizon,
            'model_version': self.model_version,
            'training_date': datetime.now().isoformat(),
            'n_features': len(selected_features),
            'performance': performance,
            'model_type': type(model).__name__,
            'scaler_type': type(scaler).__name__
        }

        with open(model_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        self.logger.info(f"Model artifacts saved to {model_dir}")

    def _generate_predictions(self, model: Any, scaler: Any,
                              features: List[str], horizon: str) -> pd.DataFrame:
        """Generate predictions for current universe"""

        self.logger.info(f"Generating predictions for {horizon}")

        try:
            # Load most recent features
            current_features = self._load_current_features(features)

            if current_features.empty:
                self.logger.warning("No current features available for predictions")
                return pd.DataFrame()

            # Prepare features
            X_current = current_features[features]
            X_scaled = pd.DataFrame(
                scaler.transform(X_current),
                columns=features,
                index=X_current.index
            )

            # Generate predictions
            predictions = model.predict(X_scaled)
            probabilities = model.predict_proba(X_scaled)

            # Create results dataframe
            results = pd.DataFrame({
                'ticker': current_features['ticker'],
                'timestamp': current_features['timestamp'],
                'prediction': predictions,
                'confidence': probabilities.max(axis=1),
                'buy_probability': probabilities[:, 2] if probabilities.shape[1] > 2 else probabilities[:, 1],
                'hold_probability': probabilities[:, 1] if probabilities.shape[1] > 2 else 1 - probabilities[:, 1],
                'sell_probability': probabilities[:, 0] if probabilities.shape[1] > 2 else 0
            })

            # Save predictions
            predictions_dir = self.models_dir / 'predictions'
            predictions_dir.mkdir(exist_ok=True)

            results.to_parquet(
                predictions_dir / f'predictions_{horizon}_{self.model_version}.parquet',
                index=False
            )

            self.logger.info(f"Generated predictions for {len(results)} tickers")

            return results

        except Exception as e:
            self.logger.error(f"Prediction generation failed: {e}")
            return pd.DataFrame()

    def _load_current_features(self, required_features: List[str]) -> pd.DataFrame:
        """Load the most recent features for all tickers"""

        # Get latest feature version
        feature_version = self._get_latest_feature_version()
        feature_dir = self.features_root / '1d' / feature_version

        current_features = []
        for feature_file in feature_dir.glob('*_features.parquet'):
            try:
                df = pd.read_parquet(feature_file)

                # Get most recent row for each ticker
                if not df.empty:
                    latest_row = df.iloc[-1:].copy()
                    current_features.append(latest_row)

            except Exception as e:
                self.logger.warning(f"Could not load {feature_file}: {e}")

        if current_features:
            combined = pd.concat(current_features, ignore_index=True)

            # Ensure all required features are present
            missing_features = set(required_features) - set(combined.columns)
            if missing_features:
                self.logger.warning(f"Missing features for prediction: {missing_features}")
                # Fill with median or zero
                for feature in missing_features:
                    combined[feature] = 0

            return combined

        return pd.DataFrame()

    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features that improve prediction accuracy"""

        df = df.copy()

        # Price momentum features
        if 'close' in df.columns:
            df['returns_1d'] = df['close'].pct_change(1)
            df['returns_5d'] = df['close'].pct_change(5)
            df['returns_10d'] = df['close'].pct_change(10)
            df['returns_20d'] = df['close'].pct_change(20)

            # Volatility features
            df['vol_10d'] = df['returns_1d'].rolling(10).std()
            df['vol_30d'] = df['returns_1d'].rolling(30).std()

        # Volume features
        if 'volume' in df.columns:
            df['volume_sma_10'] = df['volume'].rolling(10).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma_10']

        # Technical indicator combinations
        if 'rsi' in df.columns:
            df['rsi_oversold'] = (df['rsi'] < 30).astype(int)
            df['rsi_overbought'] = (df['rsi'] > 70).astype(int)

        if 'macd' in df.columns and 'macd_signal' in df.columns:
            df['macd_bullish'] = (df['macd'] > df['macd_signal']).astype(int)

        return df

    def _load_cross_sectional_features(self, feature_version: str) -> pd.DataFrame:
        """Load cross-sectional (relative) features"""

        cs_dir = self.features_root / 'cross_sectional' / feature_version
        if not cs_dir.exists():
            return pd.DataFrame()

        cs_files = list(cs_dir.glob('cross_sectional_*.parquet'))
        if not cs_files:
            return pd.DataFrame()

        # Load most recent cross-sectional features
        latest_file = max(cs_files, key=lambda x: x.stem)

        try:
            return pd.read_parquet(latest_file)
        except Exception as e:
            self.logger.warning(f"Could not load cross-sectional features: {e}")
            return pd.DataFrame()

    def _merge_cross_sectional_features(self, main_df: pd.DataFrame,
                                        cs_df: pd.DataFrame) -> pd.DataFrame:
        """Merge cross-sectional features with main features"""

        if cs_df.empty:
            return main_df

        # Merge on ticker and date
        main_df['date'] = pd.to_datetime(main_df['timestamp']).dt.date
        cs_df['date'] = pd.to_datetime(cs_df['timestamp']).dt.date

        merged = main_df.merge(
            cs_df[['ticker', 'date'] + [col for col in cs_df.columns
                                        if col.endswith(('_zscore', '_rank', '_sector_rel'))]],
            on=['ticker', 'date'],
            how='left'
        )

        return merged.drop(columns=['date'])

    def _get_latest_feature_version(self) -> Optional[str]:
        """Get the most recent feature version"""

        primary_tf_dir = self.features_root / '1d'
        if not primary_tf_dir.exists():
            return None

        versions = [d.name for d in primary_tf_dir.iterdir() if d.is_dir()]
        if not versions:
            return None

        return max(versions)  # Assuming version format allows lexical sorting

    def _update_deployment_metadata(self):
        """Update deployment metadata"""

        metadata = {
            'last_training_date': datetime.now().isoformat(),
            'model_version': self.model_version,
            'training_results': self.results,
            'horizons_trained': list(self.results['performance'].keys()),
            'deployment_ready': len(self.results['performance']) > 0
        }

        metadata_file = self.models_dir / 'deployment_metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)


def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/weekly_training.log'),
            logging.StreamHandler()
        ]
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Weekly Model Training Pipeline")

    parser.add_argument("--features-dir", default="data/features",
                        help="Directory containing processed features")
    parser.add_argument("--models-dir", default="models",
                        help="Directory to save trained models")
    parser.add_argument("--config", help="Training configuration JSON file")

    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    # Load configuration
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = {
            'features_dir': args.features_dir,
            'models_dir': args.models_dir,
            'training_window_days': 1095,  # 3 years
            'target_horizons': ['5d', '10d'],
            'model_types': ['lgb', 'rf'],
            'max_features': 200
        }

    # Run training pipeline
    pipeline = WeeklyTrainingPipeline(config)
    results = pipeline.run_weekly_training()

    # Print results
    logger.info("Training completed!")
    logger.info(f"Results: {json.dumps(results, indent=2, default=str)}")

    return 0 if 'error' not in results else 1


if __name__ == "__main__":
    sys.exit(main())