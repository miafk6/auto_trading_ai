"""
optimization.py - Complete optimization module for production trading system

Contains all required optimization classes and utilities for:
- Model hyperparameter optimization
- Configuration management
- Performance tracking and monitoring
- Model persistence and versioning
- System optimization and tuning
"""

import json
import logging
import joblib
import os
import time
import threading
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pickle

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Data class for performance metrics"""
    timestamp: datetime
    timeframe: str
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    prediction_count: int
    confidence_avg: float
    training_time: Optional[float] = None
    prediction_time: Optional[float] = None


@dataclass
class OptimizationResult:
    """Data class for optimization results"""
    model_name: str
    timeframe: str
    best_params: Dict
    best_score: float
    cv_scores: List[float]
    optimization_time: float
    total_trials: int
    improvement: float


class ModelOptimizer:
    """Advanced model optimizer with hyperparameter tuning"""

    def __init__(self, optimization_method: str = 'random', max_iterations: int = 50,
                 cv_folds: int = 3, scoring: str = 'accuracy', n_jobs: int = -1):
        self.optimization_method = optimization_method
        self.max_iterations = max_iterations
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.optimization_history = []

        # Parameter grids for different models
        self.param_grids = self._get_parameter_grids()

    def _get_parameter_grids(self) -> Dict[str, Dict]:
        """Get parameter grids for different model types"""
        return {
            'xgb': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [3, 4, 5, 6, 8],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'subsample': [0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
                'min_child_weight': [1, 3, 5],
                'gamma': [0, 0.1, 0.2, 0.5],
                'reg_alpha': [0, 0.01, 0.1, 1],
                'reg_lambda': [0, 0.01, 0.1, 1]
            },
            'lgb': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [3, 4, 5, 6, 8],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'subsample': [0.7, 0.8, 0.9, 1.0],
                'feature_fraction': [0.7, 0.8, 0.9, 1.0],
                'min_child_samples': [10, 20, 30, 50],
                'reg_alpha': [0, 0.01, 0.1, 1],
                'reg_lambda': [0, 0.01, 0.1, 1],
                'num_leaves': [31, 50, 70, 100]
            },
            'rf': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [5, 8, 10, 12, 15, None],
                'min_samples_split': [2, 5, 10, 15],
                'min_samples_leaf': [1, 2, 4, 8],
                'max_features': ['sqrt', 'log2', 0.5, 0.7, 0.9],
                'bootstrap': [True, False]
            },
            'catboost': {
                'iterations': [100, 200, 300, 500],
                'depth': [3, 4, 5, 6, 8],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'l2_leaf_reg': [1, 3, 5, 7, 9],
                'border_count': [32, 50, 100, 200],
                'bagging_temperature': [0, 0.5, 1.0]
            }
        }

    def optimize_hyperparameters(self, model, X, y, model_name: str = 'unknown',
                                 timeframe: str = 'unknown') -> Tuple[Any, OptimizationResult]:
        """
        Optimize hyperparameters for a given model

        Args:
            model: The model to optimize
            X: Training features
            y: Training labels
            model_name: Name of the model for tracking
            timeframe: Timeframe for tracking

        Returns:
            Tuple of (optimized_model, optimization_result)
        """
        try:
            logger.info(f"Starting hyperparameter optimization for {model_name} ({timeframe})")
            start_time = time.time()

            # Get parameter grid for this model type
            param_grid = self._get_model_param_grid(model_name)
            if not param_grid:
                logger.warning(f"No parameter grid found for {model_name}, skipping optimization")
                return model, self._create_dummy_optimization_result(model_name, timeframe)

            # Choose optimization method
            if self.optimization_method == 'grid':
                optimizer = GridSearchCV(
                    model, param_grid, cv=self.cv_folds, scoring=self.scoring,
                    n_jobs=self.n_jobs, verbose=0, error_score='raise'
                )
            else:  # random search
                optimizer = RandomizedSearchCV(
                    model, param_grid, n_iter=self.max_iterations, cv=self.cv_folds,
                    scoring=self.scoring, n_jobs=self.n_jobs, verbose=0,
                    random_state=42, error_score='raise'
                )

            # Perform optimization
            optimizer.fit(X, y)

            # Calculate optimization time
            optimization_time = time.time() - start_time

            # Calculate improvement
            baseline_score = self._get_baseline_score(model, X, y)
            improvement = optimizer.best_score_ - baseline_score

            # Create optimization result
            result = OptimizationResult(
                model_name=model_name,
                timeframe=timeframe,
                best_params=optimizer.best_params_,
                best_score=optimizer.best_score_,
                cv_scores=optimizer.cv_results_['mean_test_score'].tolist(),
                optimization_time=optimization_time,
                total_trials=len(optimizer.cv_results_['mean_test_score']),
                improvement=improvement
            )

            # Store optimization history
            self.optimization_history.append(result)

            logger.info(f"Optimization completed for {model_name}: "
                        f"Best score={optimizer.best_score_:.4f}, "
                        f"Improvement={improvement:.4f}, "
                        f"Time={optimization_time:.2f}s")

            return optimizer.best_estimator_, result

        except Exception as e:
            logger.error(f"Error optimizing hyperparameters for {model_name}: {e}")
            return model, self._create_dummy_optimization_result(model_name, timeframe)

    def _get_model_param_grid(self, model_name: str) -> Dict:
        """Get parameter grid for specific model"""
        model_key = model_name.lower()

        # Map common model names to parameter grids
        model_mapping = {
            'xgboost': 'xgb',
            'xgbclassifier': 'xgb',
            'lightgbm': 'lgb',
            'lgbmclassifier': 'lgb',
            'randomforest': 'rf',
            'randomforestclassifier': 'rf',
            'catboost': 'catboost',
            'catboostclassifier': 'catboost'
        }

        grid_key = model_mapping.get(model_key, model_key)
        return self.param_grids.get(grid_key, {})

    def _get_baseline_score(self, model, X, y) -> float:
        """Get baseline score using default parameters"""
        try:
            from sklearn.model_selection import cross_val_score
            scores = cross_val_score(model, X, y, cv=self.cv_folds, scoring=self.scoring)
            return np.mean(scores)
        except Exception as e:
            logger.warning(f"Could not calculate baseline score: {e}")
            return 0.5  # Default baseline

    def _create_dummy_optimization_result(self, model_name: str, timeframe: str) -> OptimizationResult:
        """Create dummy optimization result for failed optimizations"""
        return OptimizationResult(
            model_name=model_name,
            timeframe=timeframe,
            best_params={},
            best_score=0.0,
            cv_scores=[],
            optimization_time=0.0,
            total_trials=0,
            improvement=0.0
        )

    def get_optimization_summary(self) -> Dict:
        """Get summary of all optimization runs"""
        if not self.optimization_history:
            return {}

        summary = {
            'total_optimizations': len(self.optimization_history),
            'avg_improvement': np.mean([r.improvement for r in self.optimization_history]),
            'total_time': sum([r.optimization_time for r in self.optimization_history]),
            'best_results': {}
        }

        # Group by model and timeframe
        for result in self.optimization_history:
            key = f"{result.model_name}_{result.timeframe}"
            if key not in summary['best_results'] or result.best_score > summary['best_results'][key]['score']:
                summary['best_results'][key] = {
                    'score': result.best_score,
                    'params': result.best_params,
                    'improvement': result.improvement
                }

        return summary


class ConfigurationManager:
    """Advanced configuration management with validation and versioning"""

    def __init__(self, config_path: str = "config.json", backup_count: int = 5):
        self.config_path = Path(config_path)
        self.backup_count = backup_count
        self.config = {}
        self.config_history = deque(maxlen=backup_count)
        self.validation_rules = self._get_validation_rules()

        # Load initial configuration
        self.load_config()

    def _get_validation_rules(self) -> Dict:
        """Define validation rules for configuration parameters"""
        return {
            'data.base_path': {'type': str, 'required': True, 'validator': self._validate_path},
            'data.target_timeframes': {'type': list, 'required': True, 'validator': self._validate_timeframes},
            'data.feature_timeframes': {'type': list, 'required': True, 'validator': self._validate_timeframes},
            'data.max_tickers': {'type': int, 'min': 1, 'max': 10000},
            'data.batch_size': {'type': int, 'min': 10, 'max': 1000},
            'models.min_precision': {'type': float, 'min': 0.0, 'max': 1.0},
            'models.min_confidence': {'type': float, 'min': 0.0, 'max': 1.0},
            'models.models_dir': {'type': str, 'required': True},
            'training.test_size': {'type': float, 'min': 0.1, 'max': 0.5},
            'training.cv_folds': {'type': int, 'min': 2, 'max': 10},
            'production.prediction_frequency': {'type': int, 'min': 10, 'max': 3600},
            'production.max_consecutive_errors': {'type': int, 'min': 1, 'max': 100},
            'logging.level': {'type': str, 'choices': ['DEBUG', 'INFO', 'WARNING', 'ERROR']}
        }

    def load_config(self) -> Dict:
        """Load configuration with validation"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)

                # Validate configuration
                if self.validate_config(config):
                    # Backup current config before loading new one
                    if self.config:
                        self.config_history.append(self.config.copy())

                    self.config = config
                    logger.info(f"Configuration loaded from {self.config_path}")
                else:
                    logger.error("Configuration validation failed")
                    if not self.config:  # No fallback config
                        self.config = self._get_default_config()
            else:
                logger.warning(f"Config file {self.config_path} not found, using defaults")
                self.config = self._get_default_config()
                self.save_config()

            return self.config

        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            if not self.config:
                self.config = self._get_default_config()
            return self.config

    def save_config(self, config: Optional[Dict] = None) -> bool:
        """Save configuration to file"""
        try:
            config_to_save = config or self.config

            # Create backup of existing config
            if self.config_path.exists():
                backup_path = self.config_path.with_suffix(f'.bak.{int(time.time())}')
                self.config_path.rename(backup_path)

                # Clean old backups
                self._cleanup_old_backups()

            # Save new configuration
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(config_to_save, f, indent=2, default=str)

            logger.info(f"Configuration saved to {self.config_path}")
            return True

        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
            return False

    def validate_config(self, config: Dict) -> bool:
        """Validate configuration against rules"""
        try:
            validation_errors = []

            for rule_path, rule in self.validation_rules.items():
                try:
                    value = self._get_nested_value(config, rule_path)

                    # Check if required
                    if rule.get('required', False) and value is None:
                        validation_errors.append(f"Required field missing: {rule_path}")
                        continue

                    # Skip validation if value is None and not required
                    if value is None:
                        continue

                    # Type validation
                    if 'type' in rule and not isinstance(value, rule['type']):
                        validation_errors.append(
                            f"Type mismatch for {rule_path}: expected {rule['type'].__name__}, got {type(value).__name__}")
                        continue

                    # Range validation
                    if 'min' in rule and hasattr(value, '__lt__') and value < rule['min']:
                        validation_errors.append(f"Value too small for {rule_path}: {value} < {rule['min']}")

                    if 'max' in rule and hasattr(value, '__gt__') and value > rule['max']:
                        validation_errors.append(f"Value too large for {rule_path}: {value} > {rule['max']}")

                    # Choices validation
                    if 'choices' in rule and value not in rule['choices']:
                        validation_errors.append(f"Invalid choice for {rule_path}: {value} not in {rule['choices']}")

                    # Custom validator
                    if 'validator' in rule:
                        if not rule['validator'](value):
                            validation_errors.append(f"Custom validation failed for {rule_path}")

                except Exception as e:
                    validation_errors.append(f"Error validating {rule_path}: {e}")

            if validation_errors:
                logger.error(f"Configuration validation errors: {validation_errors}")
                return False

            logger.info("Configuration validation passed")
            return True

        except Exception as e:
            logger.error(f"Error during configuration validation: {e}")
            return False

    def _get_nested_value(self, config: Dict, path: str) -> Any:
        """Get nested value from config using dot notation"""
        keys = path.split('.')
        value = config

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return None

        return value

    def _validate_path(self, path: str) -> bool:
        """Validate that path exists or can be created"""
        try:
            path_obj = Path(path)
            if path_obj.exists():
                return True

            # Try to create parent directories
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            return True

        except Exception:
            return False

    def _validate_timeframes(self, timeframes: List[str]) -> bool:
        """Validate timeframe list"""
        valid_timeframes = ['5m', '15m', '1h', '1d', '1wk']
        return all(tf in valid_timeframes for tf in timeframes)

    def _cleanup_old_backups(self) -> None:
        """Clean up old backup files"""
        try:
            backup_pattern = f"{self.config_path.stem}.bak.*"
            backup_files = list(self.config_path.parent.glob(backup_pattern))

            # Sort by modification time (newest first)
            backup_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)

            # Remove old backups beyond backup_count
            for backup_file in backup_files[self.backup_count:]:
                backup_file.unlink()
                logger.debug(f"Removed old backup: {backup_file}")

        except Exception as e:
            logger.warning(f"Error cleaning up backups: {e}")

    def _get_default_config(self) -> Dict:
        """Get default configuration"""
        return {
            "data": {
                "base_path": "./data/processed_features",
                "target_timeframes": ["1h"],
                "feature_timeframes": ["5m", "15m", "1h", "1d", "1wk"],
                "max_tickers": 100,
                "batch_size": 200
            },
            "models": {
                "min_precision": 0.65,
                "min_confidence": 0.7,
                "models_dir": "models"
            },
            "training": {
                "test_size": 0.2,
                "cv_folds": 3
            },
            "production": {
                "prediction_frequency": 300,
                "max_consecutive_errors": 10
            },
            "logging": {
                "level": "INFO"
            }
        }

    def get_config(self) -> Dict:
        """Get current configuration"""
        return self.config.copy()

    def update_config(self, updates: Dict) -> bool:
        """Update configuration with new values"""
        try:
            # Create updated config
            updated_config = self.config.copy()
            self._deep_update(updated_config, updates)

            # Validate updated config
            if self.validate_config(updated_config):
                # Backup current config
                self.config_history.append(self.config.copy())

                # Apply updates
                self.config = updated_config

                # Save to file
                return self.save_config()
            else:
                logger.error("Updated configuration failed validation")
                return False

        except Exception as e:
            logger.error(f"Error updating configuration: {e}")
            return False

    def _deep_update(self, base_dict: Dict, update_dict: Dict) -> None:
        """Deep update nested dictionary"""
        for key, value in update_dict.items():
            if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value

    def rollback_config(self, steps: int = 1) -> bool:
        """Rollback configuration to previous version"""
        try:
            if len(self.config_history) < steps:
                logger.error(f"Cannot rollback {steps} steps, only {len(self.config_history)} versions available")
                return False

            # Get target config
            for _ in range(steps):
                if self.config_history:
                    self.config = self.config_history.pop()

            # Save rolled back config
            return self.save_config()

        except Exception as e:
            logger.error(f"Error rolling back configuration: {e}")
            return False


class PerformanceTracker:
    """Advanced performance tracking with analytics and alerts"""

    def __init__(self, retention_days: int = 30, alert_threshold: float = 0.1):
        self.retention_days = retention_days
        self.alert_threshold = alert_threshold
        self.performance_history: List[PerformanceMetrics] = []
        self.performance_cache = defaultdict(list)
        self.baseline_performance = {}
        self.alerts_sent = set()
        self._lock = threading.Lock()

    def record_performance(self, timeframe: str, model_name: str, metrics: Dict) -> None:
        """Record performance metrics"""
        try:
            with self._lock:
                performance_metric = PerformanceMetrics(
                    timestamp=datetime.now(),
                    timeframe=timeframe,
                    model_name=model_name,
                    accuracy=metrics.get('accuracy', 0.0),
                    precision=metrics.get('precision', 0.0),
                    recall=metrics.get('recall', 0.0),
                    f1_score=metrics.get('f1_score', 0.0),
                    prediction_count=metrics.get('prediction_count', 0),
                    confidence_avg=metrics.get('confidence_avg', 0.0),
                    training_time=metrics.get('training_time'),
                    prediction_time=metrics.get('prediction_time')
                )

                self.performance_history.append(performance_metric)

                # Update cache for quick access
                cache_key = f"{timeframe}_{model_name}"
                self.performance_cache[cache_key].append(performance_metric)

                # Clean old records
                self._cleanup_old_records()

                # Check for performance degradation
                self._check_performance_degradation(performance_metric)

                logger.debug(f"Recorded performance for {model_name} ({timeframe}): "
                             f"Accuracy={performance_metric.accuracy:.3f}")

        except Exception as e:
            logger.error(f"Error recording performance: {e}")

    def get_recent_performance(self, timeframe: str, model_name: str = None,
                               limit: int = 10) -> List[PerformanceMetrics]:
        """Get recent performance metrics"""
        try:
            with self._lock:
                if model_name:
                    cache_key = f"{timeframe}_{model_name}"
                    return self.performance_cache[cache_key][-limit:]
                else:
                    # Get all models for timeframe
                    filtered = [
                        metric for metric in self.performance_history
                        if metric.timeframe == timeframe
                    ]
                    return sorted(filtered, key=lambda x: x.timestamp)[-limit:]

        except Exception as e:
            logger.error(f"Error getting recent performance: {e}")
            return []

    def get_performance_summary(self, timeframe: str, days: int = 7) -> Dict:
        """Get performance summary for timeframe"""
        try:
            cutoff_time = datetime.now() - timedelta(days=days)

            recent_metrics = [
                metric for metric in self.performance_history
                if metric.timeframe == timeframe and metric.timestamp > cutoff_time
            ]

            if not recent_metrics:
                return {}

            # Calculate statistics
            accuracies = [m.accuracy for m in recent_metrics]
            precisions = [m.precision for m in recent_metrics]
            prediction_counts = [m.prediction_count for m in recent_metrics]
            confidence_avgs = [m.confidence_avg for m in recent_metrics]

            summary = {
                'timeframe': timeframe,
                'period_days': days,
                'total_records': len(recent_metrics),
                'accuracy': {
                    'mean': np.mean(accuracies),
                    'std': np.std(accuracies),
                    'min': np.min(accuracies),
                    'max': np.max(accuracies),
                    'trend': self._calculate_trend([m.accuracy for m in recent_metrics[-10:]])
                },
                'precision': {
                    'mean': np.mean(precisions),
                    'std': np.std(precisions),
                    'min': np.min(precisions),
                    'max': np.max(precisions)
                },
                'prediction_stats': {
                    'total_predictions': sum(prediction_counts),
                    'avg_predictions_per_record': np.mean(prediction_counts),
                    'avg_confidence': np.mean(confidence_avgs)
                },
                'model_breakdown': self._get_model_breakdown(recent_metrics)
            }

            return summary

        except Exception as e:
            logger.error(f"Error getting performance summary: {e}")
            return {}

    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction from recent values"""
        if len(values) < 3:
            return 'insufficient_data'

        try:
            # Simple linear trend
            x = np.arange(len(values))
            slope = np.polyfit(x, values, 1)[0]

            if slope > 0.01:
                return 'improving'
            elif slope < -0.01:
                return 'declining'
            else:
                return 'stable'

        except Exception:
            return 'unknown'

    def _get_model_breakdown(self, metrics: List[PerformanceMetrics]) -> Dict:
        """Get performance breakdown by model"""
        model_stats = defaultdict(list)

        for metric in metrics:
            model_stats[metric.model_name].append(metric.accuracy)

        breakdown = {}
        for model_name, accuracies in model_stats.items():
            breakdown[model_name] = {
                'count': len(accuracies),
                'avg_accuracy': np.mean(accuracies),
                'best_accuracy': np.max(accuracies),
                'worst_accuracy': np.min(accuracies)
            }

        return breakdown

    def _cleanup_old_records(self) -> None:
        """Remove old performance records"""
        cutoff_time = datetime.now() - timedelta(days=self.retention_days)

        # Clean main history
        self.performance_history = [
            metric for metric in self.performance_history
            if metric.timestamp > cutoff_time
        ]

        # Clean cache
        for cache_key, metrics in self.performance_cache.items():
            self.performance_cache[cache_key] = [
                metric for metric in metrics
                if metric.timestamp > cutoff_time
            ]

    def _check_performance_degradation(self, current_metric: PerformanceMetrics) -> None:
        """Check for performance degradation and send alerts"""
        try:
            baseline_key = f"{current_metric.timeframe}_{current_metric.model_name}"

            # Get baseline performance
            if baseline_key not in self.baseline_performance:
                # Use recent average as baseline
                recent_metrics = self.get_recent_performance(
                    current_metric.timeframe, current_metric.model_name, limit=10
                )
                if len(recent_metrics) >= 5:
                    baseline_accuracy = np.mean([m.accuracy for m in recent_metrics[:-1]])
                    self.baseline_performance[baseline_key] = baseline_accuracy
                return

            baseline_accuracy = self.baseline_performance[baseline_key]
            degradation = baseline_accuracy - current_metric.accuracy

            # Check if degradation exceeds threshold
            if degradation > self.alert_threshold:
                alert_key = f"{baseline_key}_{datetime.now().date()}"

                if alert_key not in self.alerts_sent:
                    self._send_degradation_alert(current_metric, baseline_accuracy, degradation)
                    self.alerts_sent.add(alert_key)

                    # Clean old alert records
                    self._cleanup_old_alerts()

        except Exception as e:
            logger.error(f"Error checking performance degradation: {e}")

    def _send_degradation_alert(self, metric: PerformanceMetrics, baseline: float, degradation: float) -> None:
        """Send performance degradation alert"""
        logger.warning(f"PERFORMANCE DEGRADATION ALERT: "
                       f"{metric.model_name} ({metric.timeframe}) - "
                       f"Current: {metric.accuracy:.3f}, "
                       f"Baseline: {baseline:.3f}, "
                       f"Degradation: {degradation:.3f}")

    def _cleanup_old_alerts(self) -> None:
        """Clean up old alert records"""
        current_date = datetime.now().date()
        self.alerts_sent = {
            alert for alert in self.alerts_sent
            if not alert.endswith(str(current_date - timedelta(days=1)))
        }

    def export_performance_data(self, filepath: str, format: str = 'json') -> bool:
        """Export performance data to file"""
        try:
            with self._lock:
                if format.lower() == 'json':
                    data = [asdict(metric) for metric in self.performance_history]
                    # Convert datetime objects to strings
                    for record in data:
                        record['timestamp'] = record['timestamp'].isoformat()

                    with open(filepath, 'w') as f:
                        json.dump(data, f, indent=2, default=str)

                elif format.lower() == 'csv':
                    df = pd.DataFrame([asdict(metric) for metric in self.performance_history])
                    df.to_csv(filepath, index=False)

                else:
                    raise ValueError(f"Unsupported format: {format}")

                logger.info(f"Performance data exported to {filepath}")
                return True

        except Exception as e:
            logger.error(f"Error exporting performance data: {e}")
            return False

    def import_performance_data(self, filepath: str) -> bool:
        """Import performance data from file"""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)

            imported_metrics = []
            for record in data:
                # Convert string timestamp back to datetime
                record['timestamp'] = datetime.fromisoformat(record['timestamp'])
                imported_metrics.append(PerformanceMetrics(**record))

            with self._lock:
                self.performance_history.extend(imported_metrics)

                # Rebuild cache
                self.performance_cache.clear()
                for metric in self.performance_history:
                    cache_key = f"{metric.timeframe}_{metric.model_name}"
                    self.performance_cache[cache_key].append(metric)

            logger.info(f"Imported {len(imported_metrics)} performance records from {filepath}")
            return True

        except Exception as e:
            logger.error(f"Error importing performance data: {e}")
            return False


class ModelPersistence:
    """Advanced model persistence with versioning and metadata"""

    def __init__(self, base_path: str):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.base_path / "model_registry.json"
        self.model_registry = self._load_model_registry()
        self._lock = threading.Lock()

    def _load_model_registry(self) -> Dict:
        """Load model registry from file"""
        try:
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load model registry: {e}")

        return {"models": {}, "version": "1.0", "created": datetime.now().isoformat()}

    def _save_model_registry(self) -> None:
        """Save model registry to file"""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.model_registry, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Error saving model registry: {e}")

    def save_pipeline(self, pipeline, name: str, metadata: Optional[Dict] = None) -> str:
        """Save ML pipeline with comprehensive metadata"""
        try:
            with self._lock:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                version = self._get_next_version(name)

                # Create unique filename
                filename = f"pipeline_{name}_v{version}_{timestamp}.pkl"
                filepath = self.base_path / filename

                # Prepare pipeline data
                pipeline_data = {
                    'models': getattr(pipeline, 'models', {}),
                    'scalers': getattr(pipeline, 'scalers', {}),
                    'feature_selectors': getattr(pipeline, 'feature_selectors', {}),
                    'feature_columns': getattr(pipeline, 'feature_columns', []),
                    'label_columns': getattr(pipeline, 'label_columns', {}),
                    'class_mapping': getattr(pipeline, 'class_mapping', {}),
                    'feature_medians': getattr(pipeline, 'feature_medians', {}),
                    'selector_input_columns': getattr(pipeline, 'selector_input_columns', {}),
                    'target_timeframe': getattr(pipeline, 'target_timeframe', '1h'),
                    'config': getattr(pipeline, 'config', {}),
                    'creation_metadata': {
                        'timestamp': timestamp,
                        'version': version,
                        'name': name,
                        'python_version': os.sys.version,
                        'user_metadata': metadata or {}
                    }
                }

                # Calculate model statistics
                model_stats = self._calculate_model_statistics(pipeline_data['models'])
                pipeline_data['model_statistics'] = model_stats

                # Save pipeline
                joblib.dump(pipeline_data, filepath, compress=3)

                # Update registry
                registry_entry = {
                    'name': name,
                    'version': version,
                    'timestamp': timestamp,
                    'filepath': str(filepath),
                    'file_size': filepath.stat().st_size,
                    'model_count': len(pipeline_data['models']),
                    'feature_count': len(pipeline_data['feature_columns']),
                    'target_timeframe': pipeline_data['target_timeframe'],
                    'model_statistics': model_stats,
                    'metadata': metadata or {},
                    'checksum': self._calculate_checksum(filepath)
                }

                if name not in self.model_registry['models']:
                    self.model_registry['models'][name] = []

                self.model_registry['models'][name].append(registry_entry)
                self._save_model_registry()

                logger.info(f"Pipeline saved: {filepath} (version {version})")
                return str(filepath)

        except Exception as e:
            logger.error(f"Error saving pipeline: {e}")
            raise

    def load_pipeline(self, pipeline, identifier: str, version: Optional[str] = None) -> bool:
        """Load ML pipeline by name/path and optional version"""
        try:
            with self._lock:
                filepath = self._resolve_filepath(identifier, version)
                if not filepath or not Path(filepath).exists():
                    raise FileNotFoundError(f"Pipeline not found: {identifier}")

                # Verify checksum if available
                if not self._verify_checksum(filepath):
                    logger.warning(f"Checksum verification failed for {filepath}")

                # Load pipeline data
                pipeline_data = joblib.load(filepath)

                # Restore pipeline components
                pipeline.models = pipeline_data.get('models', {})
                pipeline.scalers = pipeline_data.get('scalers', {})
                pipeline.feature_selectors = pipeline_data.get('feature_selectors', {})
                pipeline.feature_columns = pipeline_data.get('feature_columns', [])
                pipeline.label_columns = pipeline_data.get('label_columns', {})
                pipeline.class_mapping = pipeline_data.get('class_mapping', {})
                pipeline.feature_medians = pipeline_data.get('feature_medians', {})
                pipeline.selector_input_columns = pipeline_data.get('selector_input_columns', {})
                pipeline.target_timeframe = pipeline_data.get('target_timeframe', '1h')
                pipeline.config = pipeline_data.get('config', {})

                # Validate loaded pipeline
                if not self._validate_loaded_pipeline(pipeline):
                    raise ValueError("Loaded pipeline failed validation")

                logger.info(f"Pipeline loaded from {filepath}")
                return True

        except Exception as e:
            logger.error(f"Error loading pipeline: {e}")
            return False

    def list_saved_models(self, name: Optional[str] = None) -> List[Dict]:
        """List available saved models with metadata"""
        try:
            models = []

            if name and name in self.model_registry['models']:
                # Return models for specific name
                models.extend(self.model_registry['models'][name])
            else:
                # Return all models
                for model_name, model_versions in self.model_registry['models'].items():
                    models.extend(model_versions)

            # Sort by timestamp (most recent first)
            models.sort(key=lambda x: x['timestamp'], reverse=True)

            # Add status information
            for model in models:
                filepath = Path(model['filepath'])
                model['status'] = 'available' if filepath.exists() else 'missing'
                if filepath.exists():
                    model['current_size'] = filepath.stat().st_size
                    model['size_match'] = model['current_size'] == model.get('file_size', 0)

            return models

        except Exception as e:
            logger.error(f"Error listing saved models: {e}")
            return []

    def delete_model(self, name: str, version: Optional[str] = None) -> bool:
        """Delete saved model(s)"""
        try:
            with self._lock:
                if name not in self.model_registry['models']:
                    logger.warning(f"Model name not found: {name}")
                    return False

                models_to_delete = []

                if version:
                    # Delete specific version
                    for i, model in enumerate(self.model_registry['models'][name]):
                        if model['version'] == version:
                            models_to_delete.append((i, model))
                            break
                else:
                    # Delete all versions
                    models_to_delete = list(enumerate(self.model_registry['models'][name]))

                # Delete files and registry entries
                deleted_count = 0
                for i, model in reversed(models_to_delete):  # Reverse to maintain indices
                    try:
                        filepath = Path(model['filepath'])
                        if filepath.exists():
                            filepath.unlink()

                        del self.model_registry['models'][name][i]
                        deleted_count += 1

                    except Exception as e:
                        logger.error(f"Error deleting model file {model['filepath']}: {e}")

                # Remove empty model name entry
                if not self.model_registry['models'][name]:
                    del self.model_registry['models'][name]

                # Save updated registry
                self._save_model_registry()

                logger.info(f"Deleted {deleted_count} model(s) for {name}")
                return deleted_count > 0

        except Exception as e:
            logger.error(f"Error deleting model: {e}")
            return False

    def cleanup_old_models(self, keep_count: int = 5) -> int:
        """Clean up old model versions, keeping only the most recent ones"""
        try:
            deleted_count = 0

            with self._lock:
                for name, models in self.model_registry['models'].items():
                    if len(models) > keep_count:
                        # Sort by timestamp (newest first)
                        models.sort(key=lambda x: x['timestamp'], reverse=True)

                        # Delete old models
                        models_to_delete = models[keep_count:]
                        for model in models_to_delete:
                            try:
                                filepath = Path(model['filepath'])
                                if filepath.exists():
                                    filepath.unlink()
                                    deleted_count += 1
                            except Exception as e:
                                logger.error(f"Error deleting old model {model['filepath']}: {e}")

                        # Keep only recent models in registry
                        self.model_registry['models'][name] = models[:keep_count]

                # Save updated registry
                self._save_model_registry()

            logger.info(f"Cleaned up {deleted_count} old model files")
            return deleted_count

        except Exception as e:
            logger.error(f"Error cleaning up old models: {e}")
            return 0

    def _get_next_version(self, name: str) -> str:
        """Get next version number for model name"""
        if name not in self.model_registry['models']:
            return "1.0"

        versions = [model['version'] for model in self.model_registry['models'][name]]

        # Find highest version number
        max_version = 0.0
        for version in versions:
            try:
                version_num = float(version)
                max_version = max(max_version, version_num)
            except ValueError:
                continue

        return f"{max_version + 0.1:.1f}"

    def _resolve_filepath(self, identifier: str, version: Optional[str] = None) -> Optional[str]:
        """Resolve identifier to filepath"""
        # If identifier is already a filepath
        if Path(identifier).exists():
            return identifier

        # Look up in registry
        if identifier in self.model_registry['models']:
            models = self.model_registry['models'][identifier]

            if version:
                # Find specific version
                for model in models:
                    if model['version'] == version:
                        return model['filepath']
            else:
                # Return latest version
                if models:
                    latest = max(models, key=lambda x: x['timestamp'])
                    return latest['filepath']

        return None

    def _calculate_model_statistics(self, models: Dict) -> Dict:
        """Calculate statistics about saved models"""
        stats = {
            'total_models': 0,
            'models_by_timeframe': defaultdict(int),
            'models_by_type': defaultdict(int)
        }

        for timeframe, timeframe_models in models.items():
            if isinstance(timeframe_models, dict):
                for model_name in timeframe_models.keys():
                    stats['total_models'] += 1
                    stats['models_by_timeframe'][timeframe] += 1
                    stats['models_by_type'][model_name] += 1

        return dict(stats)

    def _calculate_checksum(self, filepath: Path) -> str:
        """Calculate MD5 checksum of file"""
        try:
            import hashlib
            hash_md5 = hashlib.md5()
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            logger.warning(f"Could not calculate checksum for {filepath}: {e}")
            return ""

    def _verify_checksum(self, filepath: str) -> bool:
        """Verify file checksum against registry"""
        try:
            # Find model in registry
            for models in self.model_registry['models'].values():
                for model in models:
                    if model['filepath'] == filepath:
                        stored_checksum = model.get('checksum')
                        if stored_checksum:
                            current_checksum = self._calculate_checksum(Path(filepath))
                            return stored_checksum == current_checksum
            return True  # No checksum to verify
        except Exception as e:
            logger.warning(f"Error verifying checksum: {e}")
            return True  # Assume valid if we can't verify

    def _validate_loaded_pipeline(self, pipeline) -> bool:
        """Validate that loaded pipeline has required components"""
        required_attrs = ['models', 'feature_columns', 'label_columns']

        for attr in required_attrs:
            if not hasattr(pipeline, attr):
                logger.error(f"Loaded pipeline missing required attribute: {attr}")
                return False

        # Check that we have at least one model
        if not pipeline.models:
            logger.error("Loaded pipeline has no models")
            return False

        # Check that we have feature columns
        if not pipeline.feature_columns:
            logger.error("Loaded pipeline has no feature columns")
            return False

        return True

    def get_model_info(self, name: str, version: Optional[str] = None) -> Optional[Dict]:
        """Get detailed information about a specific model"""
        try:
            if name not in self.model_registry['models']:
                return None

            models = self.model_registry['models'][name]

            if version:
                # Find specific version
                for model in models:
                    if model['version'] == version:
                        return model.copy()
            else:
                # Return latest version
                if models:
                    return max(models, key=lambda x: x['timestamp']).copy()

            return None

        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return None

    def export_registry(self, filepath: str) -> bool:
        """Export model registry to file"""
        try:
            with open(filepath, 'w') as f:
                json.dump(self.model_registry, f, indent=2, default=str)

            logger.info(f"Model registry exported to {filepath}")
            return True

        except Exception as e:
            logger.error(f"Error exporting registry: {e}")
            return False

    def import_registry(self, filepath: str, merge: bool = True) -> bool:
        """Import model registry from file"""
        try:
            with open(filepath, 'r') as f:
                imported_registry = json.load(f)

            with self._lock:
                if merge and 'models' in self.model_registry:
                    # Merge registries
                    for name, models in imported_registry.get('models', {}).items():
                        if name in self.model_registry['models']:
                            self.model_registry['models'][name].extend(models)
                        else:
                            self.model_registry['models'][name] = models
                else:
                    # Replace registry
                    self.model_registry = imported_registry

                self._save_model_registry()

            logger.info(f"Model registry imported from {filepath}")
            return True

        except Exception as e:
            logger.error(f"Error importing registry: {e}")
            return False


class SystemOptimizer:
    """System-wide optimization and tuning"""

    def __init__(self, config_manager: ConfigurationManager,
                 performance_tracker: PerformanceTracker):
        self.config_manager = config_manager
        self.performance_tracker = performance_tracker
        self.optimization_history = []

    def optimize_system_parameters(self) -> Dict:
        """Optimize system parameters based on performance data"""
        try:
            logger.info("Starting system parameter optimization...")

            optimization_results = {}

            # Get current performance
            current_config = self.config_manager.get_config()

            # Optimize prediction frequency
            freq_result = self._optimize_prediction_frequency()
            if freq_result:
                optimization_results['prediction_frequency'] = freq_result

            # Optimize batch sizes
            batch_result = self._optimize_batch_sizes()
            if batch_result:
                optimization_results['batch_sizes'] = batch_result

            # Optimize memory settings
            memory_result = self._optimize_memory_settings()
            if memory_result:
                optimization_results['memory_settings'] = memory_result

            # Apply optimizations if beneficial
            if self._should_apply_optimizations(optimization_results):
                self._apply_optimizations(optimization_results)

            logger.info("System parameter optimization completed")
            return optimization_results

        except Exception as e:
            logger.error(f"Error in system optimization: {e}")
            return {}

    def _optimize_prediction_frequency(self) -> Optional[Dict]:
        """Optimize prediction frequency based on performance"""
        try:
            # Analyze prediction performance vs frequency
            # This is a simplified implementation
            current_freq = self.config_manager.config.get('production', {}).get('prediction_frequency', 300)

            # Get recent performance data
            recent_performance = self.performance_tracker.get_performance_summary('1h', days=7)

            if not recent_performance:
                return None

            avg_accuracy = recent_performance.get('accuracy', {}).get('mean', 0)

            # Simple optimization: if accuracy is high, we can reduce frequency slightly
            # if accuracy is low, increase frequency
            if avg_accuracy > 0.8:
                recommended_freq = min(current_freq * 1.2, 600)  # Max 10 minutes
            elif avg_accuracy < 0.6:
                recommended_freq = max(current_freq * 0.8, 60)  # Min 1 minute
            else:
                recommended_freq = current_freq

            if abs(recommended_freq - current_freq) > 30:  # Only if significant change
                return {
                    'current_frequency': current_freq,
                    'recommended_frequency': recommended_freq,
                    'reason': f'Based on recent accuracy: {avg_accuracy:.3f}',
                    'expected_improvement': 'Better resource utilization'
                }

            return None

        except Exception as e:
            logger.error(f"Error optimizing prediction frequency: {e}")
            return None

    def _optimize_batch_sizes(self) -> Optional[Dict]:
        """Optimize batch sizes for data processing"""
        try:
            current_batch_size = self.config_manager.config.get('data', {}).get('batch_size', 200)

            # Simple heuristic: adjust batch size based on available memory
            try:
                import psutil
                memory = psutil.virtual_memory()
                available_gb = memory.available / (1024 ** 3)

                if available_gb > 8:
                    recommended_batch_size = min(current_batch_size * 1.5, 500)
                elif available_gb < 2:
                    recommended_batch_size = max(current_batch_size * 0.7, 50)
                else:
                    recommended_batch_size = current_batch_size

                if abs(recommended_batch_size - current_batch_size) > 50:
                    return {
                        'current_batch_size': current_batch_size,
                        'recommended_batch_size': int(recommended_batch_size),
                        'reason': f'Based on available memory: {available_gb:.1f}GB',
                        'expected_improvement': 'Better memory utilization'
                    }

            except ImportError:
                pass

            return None

        except Exception as e:
            logger.error(f"Error optimizing batch sizes: {e}")
            return None

    def _optimize_memory_settings(self) -> Optional[Dict]:
        """Optimize memory-related settings"""
        try:
            recommendations = {}

            current_config = self.config_manager.get_config()

            # Check if memory efficient mode should be enabled
            memory_efficient = current_config.get('data', {}).get('memory_efficient', True)

            try:
                import psutil
                memory = psutil.virtual_memory()
                available_gb = memory.available / (1024 ** 3)

                if available_gb < 4 and not memory_efficient:
                    recommendations['memory_efficient'] = {
                        'current': memory_efficient,
                        'recommended': True,
                        'reason': f'Low available memory: {available_gb:.1f}GB'
                    }
                elif available_gb > 8 and memory_efficient:
                    recommendations['memory_efficient'] = {
                        'current': memory_efficient,
                        'recommended': False,
                        'reason': f'Sufficient memory available: {available_gb:.1f}GB'
                    }

            except ImportError:
                pass

            return recommendations if recommendations else None

        except Exception as e:
            logger.error(f"Error optimizing memory settings: {e}")
            return None

    def _should_apply_optimizations(self, optimization_results: Dict) -> bool:
        """Determine if optimizations should be applied"""
        # Simple policy: apply if we have any recommendations
        return bool(optimization_results)

    def _apply_optimizations(self, optimization_results: Dict) -> None:
        """Apply optimization recommendations"""
        try:
            config_updates = {}

            # Apply prediction frequency optimization
            if 'prediction_frequency' in optimization_results:
                freq_result = optimization_results['prediction_frequency']
                config_updates.setdefault('production', {})['prediction_frequency'] = freq_result[
                    'recommended_frequency']
                logger.info(f"Applied prediction frequency optimization: {freq_result['recommended_frequency']}s")

            # Apply batch size optimization
            if 'batch_sizes' in optimization_results:
                batch_result = optimization_results['batch_sizes']
                config_updates.setdefault('data', {})['batch_size'] = batch_result['recommended_batch_size']
                logger.info(f"Applied batch size optimization: {batch_result['recommended_batch_size']}")

            # Apply memory settings optimization
            if 'memory_settings' in optimization_results:
                memory_results = optimization_results['memory_settings']
                for setting, result in memory_results.items():
                    config_updates.setdefault('data', {})[setting] = result['recommended']
                    logger.info(f"Applied memory setting optimization: {setting}={result['recommended']}")

            # Update configuration
            if config_updates:
                success = self.config_manager.update_config(config_updates)
                if success:
                    logger.info("System optimizations applied successfully")

                    # Record optimization
                    self.optimization_history.append({
                        'timestamp': datetime.now().isoformat(),
                        'optimizations': optimization_results,
                        'applied': True
                    })
                else:
                    logger.error("Failed to apply system optimizations")

        except Exception as e:
            logger.error(f"Error applying optimizations: {e}")


# Utility functions
def create_default_optimizer(max_iterations: int = 30) -> ModelOptimizer:
    """Create default model optimizer"""
    return ModelOptimizer(
        optimization_method='random',
        max_iterations=max_iterations,
        cv_folds=3,
        scoring='accuracy',
        n_jobs=-1
    )


def create_production_config_manager(config_path: str = "config.json") -> ConfigurationManager:
    """Create production configuration manager"""
    return ConfigurationManager(config_path=config_path, backup_count=5)


def create_performance_tracker(retention_days: int = 30) -> PerformanceTracker:
    """Create performance tracker with specified retention"""
    return PerformanceTracker(retention_days=retention_days, alert_threshold=0.1)


def create_model_persistence(models_dir: str = "models") -> ModelPersistence:
    """Create model persistence manager"""
    return ModelPersistence(base_path=models_dir)


# Example usage and testing
if __name__ == "__main__":
    # Example of how to use the optimization module

    # Create components
    config_manager = create_production_config_manager()
    performance_tracker = create_performance_tracker()
    model_persistence = create_model_persistence()
    optimizer = create_default_optimizer()

    print("Optimization module initialized successfully!")
    print(f"Configuration loaded: {bool(config_manager.config)}")
    print(f"Model persistence ready: {model_persistence.base_path.exists()}")
    print(f"Performance tracker ready: {len(performance_tracker.performance_history)} records")

    # Test configuration validation
    config = config_manager.get_config()
    is_valid = config_manager.validate_config(config)
    print(f"Configuration valid: {is_valid}")

    # List any existing models
    models = model_persistence.list_saved_models()
    print(f"Existing models: {len(models)}")

    print("\nOptimization module ready for production use!")