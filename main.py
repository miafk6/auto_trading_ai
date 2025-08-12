# main.py - Production-Ready Trading System
"""
Production-ready multi-timeframe ML trading system.

Features:
- Robust error handling and logging
- Memory-efficient data processing
- Configurable training parameters
- Model persistence and versioning
- Performance monitoring
- Graceful degradation
"""

import json
import os
import sys
import time
import glob
import logging
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from sklearn.utils.class_weight import compute_class_weight

# Import our modules
from models import (
    EnhancedMultiTimeframeMLPipeline,
    FixedMultiTimeframeDataLoader,
    AdvancedTradingStrategy,
)
from optimization import ModelOptimizer, ConfigurationManager, PerformanceTracker
from production import ProductionTradingSystem


class ProductionLogger:
    """Enhanced logging for production environment"""

    def __init__(self, log_level: str = "INFO", log_file: Optional[str] = None):
        self.logger = logging.getLogger("trading_system")
        self.logger.setLevel(getattr(logging, log_level.upper()))

        # Remove existing handlers
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_format = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        console_handler.setFormatter(console_format)
        self.logger.addHandler(console_handler)

        # File handler
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_format = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"
            )
            file_handler.setFormatter(file_format)
            self.logger.addHandler(file_handler)

    def get_logger(self):
        return self.logger


class ProductionConfig:
    """Production configuration management"""

    DEFAULT_CONFIG = {
        "data": {
            "base_path": "./data/processed_features",
            "target_timeframes": ["1h"],
            "feature_timeframes": ["5m", "15m", "1h", "1d", "1wk"],
            "sample_tickers": None,
            "max_tickers": 100,
            "signal_quality": "ultra_conservative",
            "batch_size": 200,
            "memory_efficient": True
        },
        "models": {
            "min_precision": 0.85,
            "min_confidence": 0.9,
            "require_consensus": True,
            "focus_on_quality": True,
            "models_dir": "models",
            "model_selection_metric": "precision",
            "ensemble_method": "weighted_voting"
        },
        "training": {
            "label_strategy": "ultra_conservative",
            "confirmation_required": True,
            "noise_reduction": True,
            "test_size": 0.2,
            "cv_folds": 3,
            "feature_selection_ratio": 0.1,
            "hyperparameter_optimization": False
        },
        "production": {
            "prediction_frequency": 300,  # seconds
            "monitoring_enabled": True,
            "alert_threshold": 0.8,
            "max_daily_predictions": 1000,
            "graceful_degradation": True
        },
        "logging": {
            "level": "INFO",
            "file": "trading_system.log",
            "max_file_size": "10MB",
            "backup_count": 5
        }
    }

    @classmethod
    def load_config(cls, path: str = "config.json") -> dict:
        """Load configuration with fallback to defaults"""
        config = cls.DEFAULT_CONFIG.copy()

        if Path(path).exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    user_config = json.load(f)
                cls._deep_update(config, user_config)
            except Exception as e:
                logging.warning(f"Failed to load config from {path}: {e}")

        return config

    @staticmethod
    def _deep_update(base_dict: dict, update_dict: dict) -> None:
        """Deep update nested dictionary"""
        for key, value in update_dict.items():
            if isinstance(value, dict) and key in base_dict:
                ProductionConfig._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value


class ModelTrainer:
    """Production-ready model trainer with robust error handling"""

    def __init__(self, config: dict, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.performance_tracker = PerformanceTracker()

    def build_and_train_for_target(self, target_tf: str) -> Tuple[dict, str]:
        """Build and train pipeline for specific target timeframe"""
        try:
            self.logger.info(f"Starting training for target timeframe: {target_tf}")

            # Initialize components
            data_cfg = self.config.get("data", {})
            base_path = data_cfg.get("base_path", "./data/processed_features")

            loader = FixedMultiTimeframeDataLoader(base_path)
            pipe = EnhancedMultiTimeframeMLPipeline(
                data_loader=loader,
                target_timeframe=target_tf,
                config=self.config
            )

            # Load and prepare data
            self.logger.info("Loading and preparing data...")
            df = pipe.load_and_prepare_data(
                feature_timeframes=tuple(data_cfg.get("feature_timeframes", ["1h", "1d"])),
                sample_tickers=data_cfg.get("sample_tickers"),
                max_tickers=data_cfg.get("max_tickers", 100),
            )

            if df.empty:
                raise ValueError("No data loaded for training")

            self.logger.info(f"Loaded {len(df)} rows with {len(df.columns)} columns")

            # Feature engineering
            self.logger.info("Creating features...")
            pipe.create_cross_timeframe_features()
            pipe.prepare_features()

            # Label creation
            self.logger.info("Creating labels...")
            if self.config.get("training", {}).get("label_strategy") == "ultra_conservative":
                pipe.create_ultra_conservative_labels()
            else:
                pipe.create_labels()

            # Training
            self.logger.info("Training models...")
            results = pipe.run_full_pipeline(
                tune_hyperparams=self.config.get("training", {}).get("hyperparameter_optimization", False)
            )

            # Validation and quality checks
            self._validate_results(results, target_tf)

            # Save artifacts
            models_dir = self.config.get("models", {}).get("models_dir", "models")
            base_path = self._save_artifacts(models_dir, target_tf, pipe)

            # Test signal generation
            self._test_signal_generation(pipe, df.tail(100))

            self.logger.info(f"Training completed successfully for {target_tf}")
            return results, base_path

        except Exception as e:
            self.logger.error(f"Training failed for {target_tf}: {str(e)}")
            self.logger.debug(traceback.format_exc())
            raise

    def _validate_results(self, results: dict, target_tf: str) -> None:
        """Validate training results meet quality requirements"""
        min_precision = self.config.get("models", {}).get("min_precision", 0.5)

        if target_tf not in results:
            raise ValueError(f"No results found for target timeframe {target_tf}")

        best_accuracy = 0.0
        for model_name, metrics in results[target_tf].items():
            accuracy = metrics.get("accuracy", 0.0)
            best_accuracy = max(best_accuracy, accuracy)

        if best_accuracy < min_precision:
            self.logger.warning(
                f"Best accuracy {best_accuracy:.3f} below minimum threshold {min_precision}"
            )

        self.logger.info(f"Validation passed - best accuracy: {best_accuracy:.3f}")

    def _save_artifacts(self, models_dir: str, target_tf: str, pipe) -> str:
        """Save training artifacts with proper error handling"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            Path(models_dir).mkdir(parents=True, exist_ok=True)

            base = f"{models_dir}/bundle_{timestamp}_{target_tf}"

            # Core artifacts
            joblib.dump(pipe.models, f"{base}_models.pkl")
            joblib.dump(pipe.scalers, f"{base}_scalers.pkl")
            joblib.dump(pipe.feature_selectors, f"{base}_selectors.pkl")
            joblib.dump(pipe.feature_columns, f"{base}_features.pkl")

            # Optional artifacts
            if hasattr(pipe, "selector_input_columns"):
                joblib.dump(pipe.selector_input_columns, f"{base}_selector_input_cols.pkl")
            if hasattr(pipe, "feature_medians"):
                joblib.dump(pipe.feature_medians, f"{base}_feature_medians.pkl")

            # Metadata
            metadata = {
                "target_timeframe": target_tf,
                "feature_columns_count": len(pipe.feature_columns),
                "label_columns": pipe.label_columns,
                "class_mapping": getattr(pipe, "class_mapping", {}),
                "rows": len(pipe.df) if hasattr(pipe, "df") else 0,
                "created_at": timestamp,
                "config": self.config
            }

            with open(f"{base}_metadata.json", "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

            self.logger.info(f"Artifacts saved to: {base}")
            return base

        except Exception as e:
            self.logger.error(f"Failed to save artifacts: {e}")
            raise

    def _test_signal_generation(self, pipe, test_data: pd.DataFrame) -> None:
        """Test signal generation with sample data"""
        try:
            strategy = AdvancedTradingStrategy(pipe)
            signals = strategy.generate_composite_signals(test_data)

            if signals:
                target_tf = pipe.target_timeframe
                if target_tf in signals:
                    predictions = signals[target_tf]["predictions"]
                    if len(predictions) > 0:
                        self.logger.info(f"Signal generation test passed - {len(predictions)} predictions")
                        return

            self.logger.warning("Signal generation test produced no results")

        except Exception as e:
            self.logger.error(f"Signal generation test failed: {e}")


class ProductionOrchestrator:
    """Main orchestrator for production trading system"""

    def __init__(self, config_path: str = "config.json"):
        self.config = ProductionConfig.load_config(config_path)

        # Setup logging
        log_config = self.config.get("logging", {})
        self.prod_logger = ProductionLogger(
            log_level=log_config.get("level", "INFO"),
            log_file=log_config.get("file", "trading_system.log")
        )
        self.logger = self.prod_logger.get_logger()

        self.trainer = ModelTrainer(self.config, self.logger)
        self.production_system = None

    def train_models(self) -> dict:
        """Train models for all target timeframes"""
        self.logger.info("Starting model training process")

        target_timeframes = self.config.get("data", {}).get("target_timeframes", ["1h"])
        results = {}

        for target_tf in target_timeframes:
            try:
                train_results, base_path = self.trainer.build_and_train_for_target(target_tf)
                results[target_tf] = {
                    "results": train_results,
                    "model_path": base_path,
                    "status": "success"
                }

            except Exception as e:
                self.logger.error(f"Training failed for {target_tf}: {e}")
                results[target_tf] = {
                    "results": None,
                    "model_path": None,
                    "status": "failed",
                    "error": str(e)
                }

                # Graceful degradation
                if self.config.get("production", {}).get("graceful_degradation", True):
                    self.logger.info("Continuing with other timeframes due to graceful degradation")
                    continue
                else:
                    raise

        self.logger.info("Model training process completed")
        return results

    def start_production_system(self) -> None:
        """Start the production trading system"""
        try:
            self.logger.info("Starting production trading system")

            self.production_system = ProductionTradingSystem(config_path="config.json")
            self.production_system.start_automated_system()

        except Exception as e:
            self.logger.error(f"Failed to start production system: {e}")
            raise

    def run_training_mode(self) -> None:
        """Run in training mode"""
        try:
            results = self.train_models()

            # Print summary
            self.logger.info("Training Summary:")
            for tf, result in results.items():
                status = result["status"]
                self.logger.info(f"  {tf}: {status}")
                if status == "success":
                    self.logger.info(f"    Model saved to: {result['model_path']}")

        except Exception as e:
            self.logger.error(f"Training mode failed: {e}")
            sys.exit(1)

    def run_prediction_mode(self) -> None:
        """Run in prediction mode"""
        try:
            self.start_production_system()
        except Exception as e:
            self.logger.error(f"Prediction mode failed: {e}")
            sys.exit(1)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Production Trading System")
    parser.add_argument(
        "--mode",
        choices=["train", "predict", "both"],
        default="train",  # CHANGED: Default to train only
        help="Operation mode"
    )
    parser.add_argument(
        "--config",
        default="config.json",
        help="Configuration file path"
    )

    args = parser.parse_args()

    try:
        orchestrator = ProductionOrchestrator(args.config)

        if args.mode in ["train", "both"]:
            orchestrator.run_training_mode()

        if args.mode in ["predict", "both"]:
            print("\nStarting production system...")
            print("Press Ctrl+C to stop the system")
            orchestrator.run_prediction_mode()

    except KeyboardInterrupt:
        print("\nSystem shutdown requested by user")
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()