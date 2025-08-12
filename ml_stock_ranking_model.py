#!/usr/bin/env python3
"""
ML Model for Stock Ranking and Pattern Recognition
- Learns from historical patterns across 4000+ tickers
- Reduces noisy trades by focusing on high-probability setups
- Generates daily top 20 stock recommendations
- Optimized for day trading and swing trading profits
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings('ignore')

from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime, timedelta
from pathlib import Path


class StockRankingMLModel:
    """ML Model for learning patterns and ranking stocks for daily trading"""

    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)

        self.logger = logging.getLogger(__name__)

        # Model components
        self.scaler = RobustScaler()
        self.feature_selector = SelectKBest(f_regression, k=50)
        self.model = None
        self.feature_names = None
        self.is_trained = False

        # Model configuration
        self.config = {
            'target_horizons': [1, 2, 3, 5],  # Days ahead to predict
            'min_samples_per_ticker': 100,  # Minimum samples for training
            'max_features': 50,  # Top features to use
            'noise_threshold': 0.005,  # 0.5% minimum move to be signal
            'top_n_recommendations': 20,  # Daily recommendations
            'model_type': 'ensemble'  # ensemble, random_forest, gradient_boosting
        }

    def prepare_training_data(self, features_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare training data with targets for pattern learning"""

        self.logger.info("Preparing training data...")

        # Sort by ticker and date
        df = features_df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['ticker', 'date']).reset_index(drop=True)

        # Create forward-looking targets (future returns)
        targets = []

        for horizon in self.config['target_horizons']:
            target_col = f'target_{horizon}d'
            df[target_col] = np.nan

            for ticker in df['ticker'].unique():
                ticker_mask = df['ticker'] == ticker
                ticker_data = df[ticker_mask].copy()

                if len(ticker_data) < self.config['min_samples_per_ticker']:
                    continue

                # Calculate future returns
                for i in range(len(ticker_data) - horizon):
                    current_idx = ticker_data.index[i]
                    future_idx = ticker_data.index[i + horizon]

                    current_price = ticker_data.loc[
                        ticker_data.index[i], 'close'] if 'close' in ticker_data.columns else None
                    future_price = ticker_data.loc[
                        ticker_data.index[i + horizon], 'close'] if 'close' in ticker_data.columns else None

                    if current_price and future_price and current_price > 0:
                        return_pct = (future_price - current_price) / current_price
                        df.loc[current_idx, target_col] = return_pct

        # Create composite target (weighted average of horizons)
        target_cols = [f'target_{h}d' for h in self.config['target_horizons']]
        weights = [0.4, 0.3, 0.2, 0.1]  # More weight on shorter horizons

        df['composite_target'] = 0
        valid_mask = True

        for i, col in enumerate(target_cols):
            if col in df.columns:
                df['composite_target'] += df[col].fillna(0) * weights[i]
                valid_mask = valid_mask & df[col].notna()

        # Filter out noisy signals (small movements)
        noise_threshold = self.config['noise_threshold']
        df['is_signal'] = (np.abs(df['composite_target']) > noise_threshold) & valid_mask

        # Keep only signals for training
        signal_data = df[df['is_signal']].copy()

        if signal_data.empty:
            raise ValueError("No signal data found after filtering!")

        # Prepare features and targets
        feature_cols = [col for col in signal_data.columns
                        if col not in ['ticker', 'date', 'composite_target', 'is_signal'] + target_cols]

        X = signal_data[feature_cols].copy()
        y = signal_data['composite_target'].copy()

        # Remove any remaining non-numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X = X[numeric_cols]

        # Handle infinite and missing values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)

        self.logger.info(f"Training data prepared: {len(X)} samples, {len(X.columns)} features")
        self.logger.info(f"Target statistics: mean={y.mean():.4f}, std={y.std():.4f}")

        return X, y

    def train_model(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Train the ML model on historical patterns"""

        self.logger.info("Training ML model...")

        # Feature scaling
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

        # Feature selection
        X_selected = self.feature_selector.fit_transform(X_scaled, y)
        selected_features = X.columns[self.feature_selector.get_support()]
        self.feature_names = selected_features.tolist()

        self.logger.info(f"Selected {len(self.feature_names)} features for training")

        # Model selection and training
        if self.config['model_type'] == 'ensemble':
            self.model = self._create_ensemble_model()
        elif self.config['model_type'] == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=20,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1
            )
        else:  # gradient_boosting
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )

        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = cross_val_score(self.model, X_selected, y, cv=tscv, scoring='neg_mean_squared_error')

        # Final training on all data
        self.model.fit(X_selected, y)

        # Model evaluation
        y_pred = self.model.predict(X_selected)

        training_metrics = {
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'mse': mean_squared_error(y, y_pred),
            'mae': mean_absolute_error(y, y_pred),
            'r2': r2_score(y, y_pred),
            'feature_count': len(self.feature_names),
            'training_samples': len(X)
        }

        self.is_trained = True

        self.logger.info(f"Model training complete:")
        self.logger.info(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        self.logger.info(f"  R² Score: {training_metrics['r2']:.4f}")
        self.logger.info(f"  MAE: {training_metrics['mae']:.4f}")

        return training_metrics

    def _create_ensemble_model(self):
        """Create ensemble model for better performance"""
        from sklearn.ensemble import VotingRegressor

        # Create base models
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            random_state=42,
            n_jobs=-1
        )

        gb = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )

        # Create ensemble
        ensemble = VotingRegressor([
            ('rf', rf),
            ('gb', gb)
        ])

        return ensemble

    def predict_daily_rankings(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Generate daily stock rankings from features"""

        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions!")

        self.logger.info(f"Generating predictions for {len(features_df)} stocks...")

        # Prepare features
        feature_cols = [col for col in features_df.columns
                        if col not in ['ticker', 'date']]

        X = features_df[feature_cols].copy()

        # Keep only selected features
        available_features = [f for f in self.feature_names if f in X.columns]
        if len(available_features) < len(self.feature_names) * 0.8:
            self.logger.warning(f"Only {len(available_features)}/{len(self.feature_names)} features available")

        X = X[available_features]

        # Handle missing values
        X = X.fillna(0)
        X = X.replace([np.inf, -np.inf], 0)

        # Scale features
        X_scaled = self.scaler.transform(X)

        # Make predictions
        predictions = self.model.predict(X_scaled)

        # Create results DataFrame
        results = pd.DataFrame({
            'ticker': features_df['ticker'],
            'date': features_df['date'],
            'predicted_return': predictions,
            'prediction_score': self._calculate_prediction_confidence(X_scaled, predictions)
        })

        # Rank stocks
        results['rank'] = results['predicted_return'].rank(ascending=False)
        results = results.sort_values('predicted_return', ascending=False)

        # Add additional filters for quality
        results = self._apply_quality_filters(results, features_df)

        return results

    def get_top_recommendations(self, predictions_df: pd.DataFrame, top_n: int = None) -> pd.DataFrame:
        """Get top N stock recommendations with reasoning"""

        if top_n is None:
            top_n = self.config['top_n_recommendations']

        # Apply filters and get top stocks
        filtered_predictions = self._apply_trading_filters(predictions_df)
        top_stocks = filtered_predictions.head(top_n)

        # Add recommendation reasoning
        top_stocks = self._add_recommendation_reasoning(top_stocks)

        self.logger.info(f"Generated {len(top_stocks)} recommendations")

        return top_stocks

    def _calculate_prediction_confidence(self, X: np.ndarray, predictions: np.ndarray) -> np.ndarray:
        """Calculate confidence scores for predictions"""

        if hasattr(self.model, 'estimators_'):
            # For ensemble models, use prediction variance
            if hasattr(self.model, 'estimators_'):
                individual_preds = np.array([estimator.predict(X) for estimator in self.model.estimators_])
                confidence = 1 / (1 + np.std(individual_preds, axis=0))
            else:
                confidence = np.abs(predictions)  # Use magnitude as proxy
        else:
            confidence = np.abs(predictions)

        return confidence

    def _apply_quality_filters(self, results: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
        """Apply quality filters to remove low-quality predictions"""

        # Merge with features for filtering
        merged = results.merge(features_df, on=['ticker', 'date'], how='left')

        # Filter criteria
        filters = pd.Series(True, index=merged.index)

        # Volume filter (if available)
        if 'volume_ratio' in merged.columns:
            filters &= merged['volume_ratio'] > 0.5  # Decent volume

        # Volatility filter
        if 'volatility_20d' in merged.columns:
            filters &= merged['volatility_20d'] > 0.01  # Some volatility for trading
            filters &= merged['volatility_20d'] < 0.1  # Not too volatile

        # Price filter (avoid penny stocks if price available)
        price_cols = [col for col in merged.columns if 'price' in col.lower() or 'close' in col.lower()]
        if price_cols:
            price_col = price_cols[0]
            filters &= merged[price_col] > 5  # Above $5

        # Prediction confidence filter
        filters &= merged['prediction_score'] > merged['prediction_score'].quantile(0.3)

        return results[filters].reset_index(drop=True)

    def _apply_trading_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply filters specific to trading requirements"""

        filtered = df.copy()

        # Minimum predicted return threshold
        min_return = 0.01  # 1% minimum expected return
        filtered = filtered[filtered['predicted_return'] > min_return]

        # Remove extreme predictions (likely errors)
        return_threshold = filtered['predicted_return'].quantile(0.95)
        filtered = filtered[filtered['predicted_return'] <= return_threshold]

        return filtered

    def _add_recommendation_reasoning(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add reasoning for each recommendation"""

        df = df.copy()

        # Simple reasoning based on prediction strength
        df['reasoning'] = df.apply(lambda row: self._generate_reasoning(row), axis=1)

        # Add risk level
        df['risk_level'] = pd.cut(
            df['predicted_return'],
            bins=[0, 0.02, 0.05, np.inf],
            labels=['Low', 'Medium', 'High']
        )

        return df

    def _generate_reasoning(self, row) -> str:
        """Generate reasoning text for a recommendation"""

        pred_return = row['predicted_return']
        confidence = row['prediction_score']

        if pred_return > 0.05:
            strength = "Strong"
        elif pred_return > 0.03:
            strength = "Moderate"
        else:
            strength = "Weak"

        if confidence > 0.7:
            conf_text = "high confidence"
        elif confidence > 0.5:
            conf_text = "medium confidence"
        else:
            conf_text = "low confidence"

        return f"{strength} bullish signal with {conf_text} (expected: {pred_return:.2%})"

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from trained model"""

        if not self.is_trained:
            raise ValueError("Model must be trained first!")

        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'estimators_'):
            # For voting ensemble, average importances
            importances = np.mean([est.feature_importances_ for est in self.model.estimators_], axis=0)
        else:
            return pd.DataFrame()

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)

        return importance_df

    def save_model(self, model_name: str = 'stock_ranking_model'):
        """Save trained model and components"""

        if not self.is_trained:
            raise ValueError("No trained model to save!")

        model_path = self.model_dir / f"{model_name}.joblib"

        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_selector': self.feature_selector,
            'feature_names': self.feature_names,
            'config': self.config,
            'trained_date': datetime.now().isoformat()
        }

        joblib.dump(model_data, model_path)
        self.logger.info(f"Model saved to {model_path}")

        return model_path

    def load_model(self, model_name: str = 'stock_ranking_model'):
        """Load trained model and components"""

        model_path = self.model_dir / f"{model_name}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model_data = joblib.load(model_path)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_selector = model_data['feature_selector']
        self.feature_names = model_data['feature_names']
        self.config.update(model_data.get('config', {}))
        self.is_trained = True

        self.logger.info(f"Model loaded from {model_path}")
        self.logger.info(f"Model trained on: {model_data.get('trained_date', 'Unknown')}")

        return True

    def retrain_with_new_data(self, new_features_df: pd.DataFrame) -> Dict:
        """Retrain model with new data (incremental learning simulation)"""

        if not self.is_trained:
            raise ValueError("Initial model must be trained first!")

        self.logger.info("Retraining model with new data...")

        # Prepare new training data
        X_new, y_new = self.prepare_training_data(new_features_df)

        # Scale new features using existing scaler
        X_new_scaled = self.scaler.transform(X_new[self.feature_names])

        # Retrain model (for tree-based models, this is full retrain)
        self.model.fit(X_new_scaled, y_new)

        # Evaluate on new data
        y_pred = self.model.predict(X_new_scaled)

        retrain_metrics = {
            'mse': mean_squared_error(y_new, y_pred),
            'mae': mean_absolute_error(y_new, y_pred),
            'r2': r2_score(y_new, y_pred),
            'samples': len(X_new)
        }

        self.logger.info(f"Model retrained with {len(X_new)} new samples")
        self.logger.info(f"New R² Score: {retrain_metrics['r2']:.4f}")

        return retrain_metrics


def main():
    """Example usage of the ML model"""

    # Setup logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # Initialize model
    model = StockRankingMLModel(model_dir="models")

    # Load features (assuming they exist from feature generator)
    try:
        features_df = pd.read_csv("data/features/daily_features.csv")
        print(f"Loaded features: {features_df.shape}")

        # Prepare training data
        X, y = model.prepare_training_data(features_df)

        # Train model
        metrics = model.train_model(X, y)
        print(f"Training metrics: {metrics}")

        # Save model
        model.save_model()

        # Generate predictions for latest date
        latest_date = features_df['date'].max()
        latest_features = features_df[features_df['date'] == latest_date]

        predictions = model.predict_daily_rankings(latest_features)
        top_recommendations = model.get_top_recommendations(predictions)

        print(f"\nTop 20 recommendations for {latest_date}:")
        print(top_recommendations[['ticker', 'predicted_return', 'reasoning', 'risk_level']].head(20))

        # Feature importance
        importance = model.get_feature_importance()
        print(f"\nTop 10 most important features:")
        print(importance.head(10))

    except FileNotFoundError:
        print("Features file not found. Run feature generator first.")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()