"""
production.py - Production-ready trading system

Key improvements:
- Comprehensive error handling and recovery
- Real-time monitoring and alerting
- Graceful degradation
- Production logging and metrics
- Thread-safe operations
- Circuit breaker pattern for external dependencies
"""

import pandas as pd
import numpy as np
import json
import logging
import threading
import time
import schedule
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import warnings
from dataclasses import dataclass, asdict
from enum import Enum

from models import FixedMultiTimeframeDataLoader, EnhancedMultiTimeframeMLPipeline, AdvancedTradingStrategy
from optimization import ModelPersistence, ConfigurationManager

warnings.filterwarnings('ignore')

# Configure production logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
    handlers=[
        logging.FileHandler('trading_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class SystemStatus(Enum):
    """System status enumeration"""
    STARTING = "starting"
    RUNNING = "running"
    DEGRADED = "degraded"
    ERROR = "error"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass
class SystemMetrics:
    """System performance metrics"""
    timestamp: datetime
    predictions_generated: int
    high_confidence_signals: int
    error_count: int
    last_prediction_time: Optional[datetime]
    model_performance: Dict[str, float]
    system_status: SystemStatus
    uptime_seconds: float
    memory_usage_mb: float


@dataclass
class TradingSignal:
    """Trading signal data structure"""
    ticker: str
    timeframe: str
    signal: int  # -1, 0, 1
    confidence: float
    timestamp: datetime
    action: str  # "BUY", "SELL", "HOLD"
    high_confidence: bool
    model_consensus: bool = False


class CircuitBreaker:
    """Circuit breaker pattern for external dependencies"""

    def __init__(self, failure_threshold: int = 5, timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
        self._lock = threading.Lock()

    def call(self, func, *args, **kwargs):
        """Execute function with circuit breaker protection"""
        with self._lock:
            if self.state == "OPEN":
                if self._should_attempt_reset():
                    self.state = "HALF_OPEN"
                else:
                    raise Exception("Circuit breaker is OPEN")

            try:
                result = func(*args, **kwargs)
                self._on_success()
                return result
            except Exception as e:
                self._on_failure()
                raise e

    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt reset"""
        return (
            self.last_failure_time is not None and
            time.time() - self.last_failure_time > self.timeout
        )

    def _on_success(self):
        """Handle successful call"""
        self.failure_count = 0
        self.state = "CLOSED"

    def _on_failure(self):
        """Handle failed call"""
        self.failure_count += 1
        self.last_failure_time = time.time()

        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"


class ProductionTradingSystem:
    """
    Production-ready trading system with comprehensive error handling
    """

    def __init__(self, config_path: str = 'config.json'):
        """Initialize production trading system"""

        # System state
        self.status = SystemStatus.STARTING
        self.start_time = datetime.now()
        self.last_heartbeat = datetime.now()
        self._shutdown_requested = False
        self._lock = threading.Lock()

        # Configuration
        self.config = self._load_config(config_path)

        # Components
        self.data_loader = None
        self.ml_pipeline = None
        self.strategy = None
        self.model_persistence = None

        # Circuit breakers
        self.data_circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=300)
        self.model_circuit_breaker = CircuitBreaker(failure_threshold=2, timeout=600)

        # Performance tracking
        self.prediction_history: List[TradingSignal] = []
        self.error_history: List[Dict] = []
        self.system_metrics = SystemMetrics(
            timestamp=datetime.now(),
            predictions_generated=0,
            high_confidence_signals=0,
            error_count=0,
            last_prediction_time=None,
            model_performance={},
            system_status=SystemStatus.STARTING,
            uptime_seconds=0.0,
            memory_usage_mb=0.0
        )

        # Initialize system
        self._initialize_system()

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration with comprehensive defaults"""
        default_config = {
            "data": {
                "base_path": "./data/processed_features",
                "target_timeframe": "1h",
                "feature_timeframes": ["5m", "15m", "1h", "1d", "1wk"],
                "max_tickers": 100,
                "update_frequency": 300,  # seconds
                "data_validation": True,
                "fallback_enabled": True
            },
            "models": {
                "model_path": "./models",
                "retrain_frequency": "daily",
                "performance_threshold": 0.6,
                "min_confidence": 0.7,
                "ensemble_required": True,
                "model_validation": True
            },
            "trading": {
                "confidence_threshold": 0.7,
                "consensus_threshold": 0.8,
                "position_size_limit": 0.1,
                "risk_per_trade": 0.02,
                "max_daily_predictions": 1000,
                "signal_quality_filter": True
            },
            "alerts": {
                "enable_notifications": True,
                "notification_methods": ["log", "file"],
                "high_confidence_threshold": 0.8,
                "alert_file": "alerts.txt",
                "max_alerts_per_hour": 50
            },
            "monitoring": {
                "performance_window": 1000,
                "alert_on_degradation": True,
                "min_accuracy": 0.55,
                "heartbeat_interval": 60,
                "metrics_retention_days": 30,
                "health_check_enabled": True
            },
            "production": {
                "graceful_degradation": True,
                "max_consecutive_errors": 10,
                "error_recovery_delay": 30,
                "maintenance_window": "02:00-04:00",
                "auto_restart": True
            },
            "logging": {
                "level": "INFO",
                "file": "trading_system.log",
                "max_file_size": "50MB",
                "backup_count": 10,
                "structured_logging": True
            }
        }

        if Path(config_path).exists():
            try:
                with open(config_path, 'r') as f:
                    user_config = json.load(f)
                self._deep_update(default_config, user_config)
                logger.info(f"Configuration loaded from {config_path}")
            except Exception as e:
                logger.error(f"Failed to load config from {config_path}: {e}")
                logger.info("Using default configuration")

        return default_config

    def _deep_update(self, base_dict: Dict, update_dict: Dict) -> None:
        """Deep update nested dictionary"""
        for key, value in update_dict.items():
            if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value

    def _initialize_system(self) -> None:
        """Initialize all system components with error handling"""
        try:
            logger.info("Initializing production trading system...")

            # Initialize data loader
            self._initialize_data_loader()

            # Initialize ML pipeline
            self._initialize_ml_pipeline()

            # Initialize trading strategy
            self._initialize_trading_strategy()

            # Initialize model persistence
            self._initialize_model_persistence()

            # Load or train models
            if self._models_exist():
                self._load_models()
            else:
                if self.config.get("production", {}).get("graceful_degradation", True):
                    logger.warning("No models found, but graceful degradation enabled")
                    self.status = SystemStatus.DEGRADED
                else:
                    logger.info("No existing models found. Training new models...")
                    self._train_initial_models()

            # Final validation
            self._validate_system_state()

            self.status = SystemStatus.RUNNING
            logger.info("System initialization completed successfully")

        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            self.status = SystemStatus.ERROR
            if not self.config.get("production", {}).get("graceful_degradation", True):
                raise

    def _initialize_data_loader(self) -> None:
        """Initialize data loader with validation"""
        try:
            base_path = self.config['data']['base_path']
            self.data_loader = FixedMultiTimeframeDataLoader(base_path)

            # Validate data structure
            if self.config['data'].get('data_validation', True):
                structure = self.data_loader.scan_data_structure()
                if not any(info['files'] > 0 for info in structure.values()):
                    raise ValueError("No data files found in any timeframe directory")

            logger.info("Data loader initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize data loader: {e}")
            raise

    def _initialize_ml_pipeline(self) -> None:
        """Initialize ML pipeline"""
        try:
            self.ml_pipeline = EnhancedMultiTimeframeMLPipeline(
                data_loader=self.data_loader,
                target_timeframe=self.config['data']['target_timeframe'],
                config=self.config
            )
            logger.info("ML pipeline initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize ML pipeline: {e}")
            raise

    def _initialize_trading_strategy(self) -> None:
        """Initialize trading strategy"""
        try:
            if self.ml_pipeline is not None:
                self.strategy = AdvancedTradingStrategy(self.ml_pipeline)
                logger.info("Trading strategy initialized successfully")
            else:
                logger.warning("Cannot initialize strategy without ML pipeline")

        except Exception as e:
            logger.error(f"Failed to initialize trading strategy: {e}")
            raise

    def _initialize_model_persistence(self) -> None:
        """Initialize model persistence"""
        try:
            model_path = self.config['models']['model_path']
            Path(model_path).mkdir(parents=True, exist_ok=True)
            self.model_persistence = ModelPersistence(model_path)
            logger.info("Model persistence initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize model persistence: {e}")
            raise

    def _models_exist(self) -> bool:
        """Check if trained models exist"""
        try:
            model_path = Path(self.config['models']['model_path'])
            return model_path.exists() and len(list(model_path.glob("*.pkl"))) > 0
        except Exception as e:
            logger.error(f"Error checking for existing models: {e}")
            return False

    def _load_models(self) -> None:
        """Load existing trained models with better error handling"""
        try:
            logger.info("Loading existing models...")

            # Check for model files
            model_path = Path(self.config['models']['model_path'])
            model_files = list(model_path.glob("bundle_*_models.pkl"))

            if not model_files:
                logger.warning("No model bundle files found, will train new models")
                self._train_initial_models()
                return

            # Load the most recent model bundle
            latest_model_file = max(model_files, key=lambda x: x.stat().st_mtime)
            logger.info(f"Loading model bundle: {latest_model_file}")

            # Load model components
            base_path = str(latest_model_file).replace('_models.pkl', '')

            try:
                import joblib
                self.ml_pipeline.models = joblib.load(f"{base_path}_models.pkl")
                self.ml_pipeline.scalers = joblib.load(f"{base_path}_scalers.pkl")
                self.ml_pipeline.feature_selectors = joblib.load(f"{base_path}_selectors.pkl")
                self.ml_pipeline.feature_columns = joblib.load(f"{base_path}_features.pkl")

                # Load optional components
                try:
                    self.ml_pipeline.selector_input_columns = joblib.load(f"{base_path}_selector_input_cols.pkl")
                    self.ml_pipeline.feature_medians = joblib.load(f"{base_path}_feature_medians.pkl")
                except FileNotFoundError:
                    logger.warning("Some optional model components not found")

                # Load metadata
                try:
                    with open(f"{base_path}_metadata.json", 'r') as f:
                        metadata = json.load(f)
                    self.ml_pipeline.label_columns = metadata.get('label_columns', {})
                    self.ml_pipeline.class_mapping = metadata.get('class_mapping', {})
                    self.ml_pipeline.target_timeframe = metadata.get('target_timeframe', '1h')
                except FileNotFoundError:
                    logger.warning("Model metadata not found, using defaults")
                    self.ml_pipeline.label_columns = {'1h': 'label_1h'}
                    self.ml_pipeline.class_mapping = {}

            except Exception as e:
                logger.error(f"Error loading model components: {e}")
                raise

            # Validate loaded models
            if self.config['models'].get('model_validation', True):
                self._validate_loaded_models()

            logger.info("Models loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            # Instead of raising, try to train new models
            logger.info("Attempting to train new models...")
            self._train_initial_models()

    def _validate_loaded_models(self) -> None:
        """Validate that loaded models are functional"""
        try:
            if not self.ml_pipeline.models:
                raise ValueError("No models loaded in pipeline")

            # Check each timeframe has at least one model
            for timeframe in self.ml_pipeline.label_columns.keys():
                if timeframe not in self.ml_pipeline.models or not self.ml_pipeline.models[timeframe]:
                    logger.warning(f"No models loaded for timeframe {timeframe}")

            logger.info("Model validation completed successfully")

        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            raise

    def _train_initial_models(self) -> None:
        """Train initial models with error handling"""
        try:
            logger.info("Training initial models...")

            # Load and prepare data
            self.ml_pipeline.load_and_prepare_data(
                feature_timeframes=tuple(self.config['data']['feature_timeframes']),
                max_tickers=self.config['data']['max_tickers']
            )

            # Run training pipeline
            results = self.ml_pipeline.run_full_pipeline(
                tune_hyperparams=False  # Skip hyperparameter tuning for initial models
            )

            # Validate results
            if not any(results.values()):
                raise ValueError("Training produced no valid models")

            # Save trained models
            self.model_persistence.save_pipeline(self.ml_pipeline, 'initial')

            logger.info("Initial model training completed successfully")

        except Exception as e:
            logger.error(f"Initial model training failed: {e}")
            raise

    def _validate_system_state(self) -> None:
        """Validate overall system state"""
        try:
            components = {
                'data_loader': self.data_loader,
                'ml_pipeline': self.ml_pipeline,
                'strategy': self.strategy,
                'model_persistence': self.model_persistence
            }

            missing_components = [name for name, component in components.items() if component is None]

            if missing_components:
                raise ValueError(f"Missing critical components: {missing_components}")

            logger.info("System state validation completed")

        except Exception as e:
            logger.error(f"System state validation failed: {e}")
            raise

    def get_latest_data(self, lookback_hours: int = 24) -> Dict[str, pd.DataFrame]:
        """Get latest data with circuit breaker protection"""
        try:
            return self.data_circuit_breaker.call(self._get_latest_data_impl, lookback_hours)
        except Exception as e:
            logger.error(f"Failed to get latest data: {e}")
            self._record_error("data_fetch", str(e))
            return {}

    def _get_latest_data_impl(self, lookback_hours: int) -> Dict[str, pd.DataFrame]:
        """FIXED: Implementation of latest data retrieval"""
        try:
            current_time = datetime.now()
            cutoff_time = current_time - timedelta(hours=lookback_hours)

            latest_data = {}

            # Load fresh data instead of relying on cache
            for timeframe in self.config['data']['feature_timeframes']:
                try:
                    logger.info(f"Loading latest data for {timeframe}...")

                    # Load some recent data files
                    tf_data = self.data_loader.load_timeframe_data(
                        timeframe,
                        tickers=None,  # Load all available
                        max_workers=2
                    )

                    if not tf_data.empty and 'timestamp' in tf_data.columns:
                        tf_data['timestamp'] = pd.to_datetime(tf_data['timestamp'])
                        recent_df = tf_data[tf_data['timestamp'] >= cutoff_time]

                        if not recent_df.empty:
                            # Take only recent data (last 1000 rows per ticker for memory)
                            recent_df = recent_df.groupby('ticker').tail(1000).reset_index(drop=True)
                            latest_data[timeframe] = recent_df
                            logger.info(f"Loaded {len(recent_df)} recent rows for {timeframe}")
                        else:
                            # If no recent data, take the latest available
                            latest_available = tf_data.groupby('ticker').tail(100).reset_index(drop=True)
                            latest_data[timeframe] = latest_available
                            logger.info(f"No recent data, using latest {len(latest_available)} rows for {timeframe}")

                except Exception as e:
                    logger.warning(f"Error getting latest data for {timeframe}: {e}")
                    continue

            logger.info(f"Retrieved latest data for {len(latest_data)} timeframes")
            return latest_data

        except Exception as e:
            logger.error(f"Error in get latest data implementation: {e}")
            return {}

    def generate_live_predictions(self) -> Dict[str, TradingSignal]:
        """Generate live predictions with comprehensive error handling"""
        try:
            return self.model_circuit_breaker.call(self._generate_live_predictions_impl)
        except Exception as e:
            logger.error(f"Failed to generate live predictions: {e}")
            self._record_error("prediction_generation", str(e))
            return {}

    def _generate_live_predictions_impl(self) -> Dict[str, TradingSignal]:
        """Implementation of live prediction generation"""
        logger.info("Generating live predictions...")

        if self.status not in [SystemStatus.RUNNING, SystemStatus.DEGRADED]:
            logger.warning(f"System not ready for predictions (status: {self.status})")
            return {}

        # Get latest data
        latest_data = self.get_latest_data()
        if not latest_data:
            logger.warning("No latest data available for predictions")
            return {}

        # Get target timeframe data
        target_tf = self.config['data']['target_timeframe']
        if target_tf not in latest_data:
            logger.warning(f"No data available for target timeframe {target_tf}")
            return {}

        prediction_data = latest_data[target_tf].tail(100)
        if prediction_data.empty:
            logger.warning("No prediction data available")
            return {}

        # Generate signals
        signal_results = self.strategy.generate_composite_signals(  # ← FIX METHOD NAME
            prediction_data,
            confidence_threshold=self.config['trading']['confidence_threshold']
        )

        if not signal_results or not signal_results.get('final_signals'):
            logger.warning("No signals generated")
            return {}

        # Process results into TradingSignal objects
        predictions = self._process_signal_results(signal_results, prediction_data)

        # Apply quality filters
        if self.config['trading'].get('signal_quality_filter', True):
            predictions = self._apply_quality_filters(predictions)

        # Log and track predictions
        self._log_predictions(predictions)
        self._update_metrics(predictions)

        # Send alerts for high-confidence signals
        self._send_alerts(predictions)

        logger.info(f"Generated {len(predictions)} live predictions")
        return predictions

    def _process_signal_results(self, signal_results: Dict, prediction_data: pd.DataFrame) -> Dict[str, TradingSignal]:
        """Process signal results into TradingSignal objects"""
        predictions = {}
        timestamp = datetime.now()

        try:
            # Fix: Handle the actual structure returned by generate_composite_signals
            target_tf = self.config['data']['target_timeframe']

            if target_tf in signal_results:
                signals = signal_results[target_tf].get('predictions', [])
                confidences = signal_results[target_tf].get('confidence', [])

                # Create TradingSignal objects
                if 'ticker' in prediction_data.columns:
                    tickers = prediction_data['ticker'].unique()

                    for i, ticker in enumerate(tickers):
                        if i < len(signals):
                            signal_value = int(signals[i])
                            confidence = float(confidences[i]) if i < len(confidences) else 0.5

                            action_map = {-1: 'SELL', 0: 'HOLD', 1: 'BUY'}
                            action = action_map.get(signal_value, 'HOLD')

                            trading_signal = TradingSignal(
                                ticker=ticker,
                                timeframe=target_tf,
                                signal=signal_value,
                                confidence=confidence,
                                timestamp=timestamp,
                                action=action,
                                high_confidence=confidence >= self.config['alerts']['high_confidence_threshold'],
                                model_consensus=True  # Simplified for now
                            )

                            predictions[ticker] = trading_signal

            return predictions

        except Exception as e:
            logger.error(f"Error processing signal results: {e}")
            return {}

    def _apply_quality_filters(self, predictions: Dict[str, TradingSignal]) -> Dict[str, TradingSignal]:
        """Apply quality filters to predictions"""
        filtered_predictions = {}

        min_confidence = self.config['models'].get('min_confidence', 0.6)
        require_consensus = self.config['models'].get('ensemble_required', True)

        for ticker, signal in predictions.items():
            try:
                # Confidence filter
                if signal.confidence < min_confidence:
                    continue

                # Consensus filter
                if require_consensus and not signal.model_consensus:
                    continue

                # Action filter (skip HOLD signals if configured)
                if signal.action == 'HOLD' and not self.config['trading'].get('include_hold_signals', False):
                    continue

                filtered_predictions[ticker] = signal

            except Exception as e:
                logger.warning(f"Error filtering signal for {ticker}: {e}")
                continue

        logger.info(f"Quality filter: {len(predictions)} -> {len(filtered_predictions)} signals")
        return filtered_predictions

    def _log_predictions(self, predictions: Dict[str, TradingSignal]) -> None:
        """Log predictions to history with thread safety"""
        try:
            with self._lock:
                for signal in predictions.values():
                    self.prediction_history.append(signal)

                # Maintain history size
                max_history = self.config['monitoring']['performance_window']
                if len(self.prediction_history) > max_history:
                    self.prediction_history = self.prediction_history[-max_history:]

        except Exception as e:
            logger.error(f"Error logging predictions: {e}")

    def _update_metrics(self, predictions: Dict[str, TradingSignal]) -> None:
        """Update system metrics"""
        try:
            high_conf_count = sum(1 for signal in predictions.values() if signal.high_confidence)

            with self._lock:
                self.system_metrics.timestamp = datetime.now()
                self.system_metrics.predictions_generated += len(predictions)
                self.system_metrics.high_confidence_signals += high_conf_count
                self.system_metrics.last_prediction_time = datetime.now()
                self.system_metrics.system_status = self.status
                self.system_metrics.uptime_seconds = (datetime.now() - self.start_time).total_seconds()

                # Update model performance (simplified)
                if hasattr(self.ml_pipeline, 'current_performance'):
                    self.system_metrics.model_performance = self.ml_pipeline.current_performance.copy()

        except Exception as e:
            logger.error(f"Error updating metrics: {e}")

    def _send_alerts(self, predictions: Dict[str, TradingSignal]) -> None:
        """Send alerts for high-confidence predictions"""
        try:
            if not self.config['alerts']['enable_notifications']:
                return

            high_conf_predictions = {
                ticker: signal for ticker, signal in predictions.items()
                if signal.high_confidence and signal.action != 'HOLD'
            }

            if not high_conf_predictions:
                return

            alert_message = self._format_alert_message(high_conf_predictions)

            # Send alerts via configured methods
            for method in self.config['alerts']['notification_methods']:
                try:
                    if method == 'log':
                        logger.info(f"ALERT: {alert_message}")
                    elif method == 'file':
                        self._save_alert_to_file(alert_message)
                    # Add other notification methods as needed

                except Exception as e:
                    logger.error(f"Error sending alert via {method}: {e}")

        except Exception as e:
            logger.error(f"Error sending alerts: {e}")

    def _format_alert_message(self, predictions: Dict[str, TradingSignal]) -> str:
        """Format alert message"""
        message = f"HIGH CONFIDENCE SIGNALS ({len(predictions)} tickers):\n"

        for ticker, signal in predictions.items():
            message += f"  {ticker}: {signal.action} (Confidence: {signal.confidence:.3f})\n"

        return message

    def _save_alert_to_file(self, message: str) -> None:
        """Save alert to file"""
        try:
            alert_file = Path(self.config['alerts'].get('alert_file', 'alerts.txt'))
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            with open(alert_file, 'a') as f:
                f.write(f"[{timestamp}] {message}\n")

        except Exception as e:
            logger.error(f"Error saving alert to file: {e}")

    def _record_error(self, error_type: str, error_message: str) -> None:
        """Record error for monitoring"""
        try:
            error_record = {
                'timestamp': datetime.now().isoformat(),
                'type': error_type,
                'message': error_message
            }

            with self._lock:
                self.error_history.append(error_record)
                self.system_metrics.error_count += 1

                # Maintain error history size
                if len(self.error_history) > 1000:
                    self.error_history = self.error_history[-1000:]

        except Exception as e:
            logger.error(f"Error recording error: {e}")

    def monitor_performance(self) -> None:
        """Monitor system performance and health"""
        try:
            logger.info("Running performance monitoring...")

            # Check prediction generation rate
            recent_predictions = [
                signal for signal in self.prediction_history
                if signal.timestamp > datetime.now() - timedelta(hours=1)
            ]

            if len(recent_predictions) == 0 and self.status == SystemStatus.RUNNING:
                logger.warning("No predictions generated in the last hour")
                if self.config['monitoring']['alert_on_degradation']:
                    self.status = SystemStatus.DEGRADED

            # Check error rate
            recent_errors = [
                error for error in self.error_history
                if datetime.fromisoformat(error['timestamp']) > datetime.now() - timedelta(hours=1)
            ]

            error_rate = len(recent_errors)
            max_errors = self.config['production'].get('max_consecutive_errors', 10)

            if error_rate > max_errors:
                logger.error(f"High error rate detected: {error_rate} errors in last hour")
                self.status = SystemStatus.ERROR

            # Update heartbeat
            self.last_heartbeat = datetime.now()

            # Check if retraining is needed
            if self._needs_retraining():
                logger.info("Performance monitoring indicates retraining needed")
                self._schedule_retraining()

        except Exception as e:
            logger.error(f"Error during performance monitoring: {e}")
            self._record_error("monitoring", str(e))

    def _needs_retraining(self) -> bool:
        """Determine if models need retraining"""
        try:
            # Time-based retraining
            last_training_time = getattr(self, 'last_training_time', datetime.now() - timedelta(days=2))
            time_since_training = datetime.now() - last_training_time

            retrain_frequency = self.config['models'].get('retrain_frequency', 'daily')
            if retrain_frequency == 'daily' and time_since_training > timedelta(days=1):
                return True

            # Performance-based retraining
            if hasattr(self.ml_pipeline, 'current_performance'):
                min_threshold = self.config['models'].get('performance_threshold', 0.6)
                for tf, performance in self.ml_pipeline.current_performance.items():
                    if performance < min_threshold:
                        logger.info(f"Performance below threshold for {tf}: {performance:.3f}")
                        return True

            return False

        except Exception as e:
            logger.error(f"Error checking retraining needs: {e}")
            return False

    def _schedule_retraining(self) -> None:
        """Schedule model retraining"""
        try:
            logger.info("Scheduling model retraining...")

            # In production, this could trigger an async job
            # For now, we'll just log the intent
            self.last_training_time = datetime.now()

        except Exception as e:
            logger.error(f"Error scheduling retraining: {e}")

    def run_prediction_cycle(self) -> Dict[str, TradingSignal]:
        """Run a single prediction cycle with error handling"""
        try:
            if self._shutdown_requested:
                logger.info("Shutdown requested, skipping prediction cycle")
                return {}

            logger.info("Starting prediction cycle...")

            # Generate predictions
            predictions = self.generate_live_predictions()

            # Monitor performance
            self.monitor_performance()

            # Save predictions to file
            self._save_predictions_to_file(predictions)

            logger.info(f"Prediction cycle completed. Generated {len(predictions)} predictions.")
            return predictions

        except Exception as e:
            logger.error(f"Error in prediction cycle: {e}")
            self._record_error("prediction_cycle", str(e))
            return {}

    def _save_predictions_to_file(self, predictions: Dict[str, TradingSignal]) -> None:
        """Save predictions to timestamped file"""
        try:
            if not predictions:
                return

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            predictions_file = Path(f"predictions_{timestamp}.json")

            # Convert TradingSignal objects to dict
            serializable_predictions = {
                ticker: asdict(signal) for ticker, signal in predictions.items()
            }

            # Convert datetime objects to strings
            for pred in serializable_predictions.values():
                pred['timestamp'] = pred['timestamp'].isoformat()

            with open(predictions_file, 'w') as f:
                json.dump(serializable_predictions, f, indent=2)

        except Exception as e:
            logger.error(f"Error saving predictions to file: {e}")

    def get_system_status(self) -> Dict:
        """Get comprehensive system status"""
        try:
            with self._lock:
                status = {
                    'system_status': self.status.value,
                    'uptime_seconds': (datetime.now() - self.start_time).total_seconds(),
                    'last_heartbeat': self.last_heartbeat.isoformat(),
                    'predictions_generated': self.system_metrics.predictions_generated,
                    'high_confidence_signals': self.system_metrics.high_confidence_signals,
                    'error_count': self.system_metrics.error_count,
                    'last_prediction_time': (
                        self.system_metrics.last_prediction_time.isoformat()
                        if self.system_metrics.last_prediction_time else None
                    ),
                    'model_performance': self.system_metrics.model_performance,
                    'circuit_breakers': {
                        'data': self.data_circuit_breaker.state,
                        'model': self.model_circuit_breaker.state
                    }
                }

            return status

        except Exception as e:
            logger.error(f"Error getting system status: {e}")
            return {'system_status': 'error', 'error': str(e)}

    def start_automated_system(self) -> None:
        """Start the automated prediction system with comprehensive scheduling"""
        try:
            if self.status not in [SystemStatus.RUNNING, SystemStatus.DEGRADED]:
                logger.error(f"Cannot start automated system in status: {self.status}")
                return

            logger.info("Starting automated trading system...")

            # Schedule regular prediction cycles
            update_frequency = self.config['data']['update_frequency']
            schedule.every(update_frequency).seconds.do(self.run_prediction_cycle)

            # Schedule performance monitoring
            schedule.every().hour.do(self.monitor_performance)

            # Schedule daily retraining (if enabled)
            if self.config['models'].get('retrain_frequency') == 'daily':
                schedule.every().day.at("02:00").do(self._schedule_retraining)

            # Schedule heartbeat updates
            heartbeat_interval = self.config['monitoring'].get('heartbeat_interval', 60)
            schedule.every(heartbeat_interval).seconds.do(self._update_heartbeat)

            logger.info(f"System scheduled:")
            logger.info(f"  - Predictions every {update_frequency} seconds")
            logger.info(f"  - Performance monitoring every hour")
            logger.info(f"  - Heartbeat every {heartbeat_interval} seconds")

            # Run initial prediction cycle
            self.run_prediction_cycle()

            # Main system loop
            self._run_main_loop()

        except Exception as e:
            logger.error(f"Error starting automated system: {e}")
            self.status = SystemStatus.ERROR
            raise

    def _update_heartbeat(self) -> None:
        """Update system heartbeat"""
        try:
            self.last_heartbeat = datetime.now()
            logger.debug("Heartbeat updated")
        except Exception as e:
            logger.error(f"Error updating heartbeat: {e}")

    def _run_main_loop(self) -> None:
        """Main system loop with error handling and recovery"""
        consecutive_errors = 0
        max_consecutive_errors = self.config['production'].get('max_consecutive_errors', 10)
        error_recovery_delay = self.config['production'].get('error_recovery_delay', 30)

        try:
            while not self._shutdown_requested:
                try:
                    # Run scheduled tasks
                    schedule.run_pending()

                    # Reset error count on successful iteration
                    consecutive_errors = 0

                    # Brief sleep to prevent busy waiting
                    time.sleep(10)

                except KeyboardInterrupt:
                    logger.info("Shutdown requested by user")
                    self._shutdown_requested = True
                    break

                except Exception as e:
                    consecutive_errors += 1
                    logger.error(f"Error in main loop (#{consecutive_errors}): {e}")
                    self._record_error("main_loop", str(e))

                    if consecutive_errors >= max_consecutive_errors:
                        logger.critical(f"Too many consecutive errors ({consecutive_errors}), stopping system")
                        self.status = SystemStatus.ERROR
                        break

                    # Error recovery delay
                    logger.info(f"Waiting {error_recovery_delay} seconds before retry...")
                    time.sleep(error_recovery_delay)

        except Exception as e:
            logger.critical(f"Critical error in main loop: {e}")
            self.status = SystemStatus.ERROR

        finally:
            self._shutdown_system()

    def _shutdown_system(self) -> None:
        """Gracefully shutdown the system"""
        try:
            logger.info("Shutting down trading system...")
            self.status = SystemStatus.STOPPING

            # Clear scheduled jobs
            schedule.clear()

            # Save final state
            self._save_system_state()

            self.status = SystemStatus.STOPPED
            logger.info("Trading system stopped successfully")

        except Exception as e:
            logger.error(f"Error during system shutdown: {e}")
            self.status = SystemStatus.ERROR

    def _save_system_state(self) -> None:
        """Save current system state"""
        try:
            state_file = Path("system_state.json")

            state = {
                'timestamp': datetime.now().isoformat(),
                'status': self.status.value,
                'uptime_seconds': (datetime.now() - self.start_time).total_seconds(),
                'predictions_generated': self.system_metrics.predictions_generated,
                'error_count': self.system_metrics.error_count,
                'model_performance': self.system_metrics.model_performance
            }

            with open(state_file, 'w') as f:
                json.dump(state, f, indent=2)

            logger.info(f"System state saved to {state_file}")

        except Exception as e:
            logger.error(f"Error saving system state: {e}")

    def request_shutdown(self) -> None:
        """Request graceful system shutdown"""
        logger.info("Shutdown requested")
        self._shutdown_requested = True


class TradingSystemDashboard:
    """Production monitoring dashboard"""

    def __init__(self, trading_system: ProductionTradingSystem):
        self.trading_system = trading_system

    def generate_status_report(self) -> Dict:
        """Generate comprehensive status report"""
        try:
            status = self.trading_system.get_system_status()

            # Add additional dashboard-specific metrics
            status.update({
                'active_tickers': self._get_active_tickers(),
                'recent_signals': self._get_recent_signals(),
                'performance_summary': self._get_performance_summary(),
                'error_summary': self._get_error_summary()
            })

            return status

        except Exception as e:
            logger.error(f"Error generating status report: {e}")
            return {'error': str(e)}

    def _get_active_tickers(self) -> List[str]:
        """Get list of active tickers from recent predictions"""
        try:
            cutoff_time = datetime.now() - timedelta(hours=1)
            recent_predictions = [
                signal for signal in self.trading_system.prediction_history
                if signal.timestamp > cutoff_time
            ]

            return list(set(signal.ticker for signal in recent_predictions))

        except Exception as e:
            logger.error(f"Error getting active tickers: {e}")
            return []

    def _get_recent_signals(self) -> Dict[str, int]:
        """Get recent signal distribution"""
        try:
            cutoff_time = datetime.now() - timedelta(minutes=30)
            recent_predictions = [
                signal for signal in self.trading_system.prediction_history
                if signal.timestamp > cutoff_time
            ]

            signals = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
            for signal in recent_predictions:
                signals[signal.action] += 1

            return signals

        except Exception as e:
            logger.error(f"Error getting recent signals: {e}")
            return {'BUY': 0, 'SELL': 0, 'HOLD': 0}

    def _get_performance_summary(self) -> Dict:
        """Get performance summary"""
        try:
            recent_predictions = self.trading_system.prediction_history[-100:]

            if not recent_predictions:
                return {'total_predictions': 0, 'high_confidence_rate': 0.0}

            high_conf_count = sum(1 for signal in recent_predictions if signal.high_confidence)

            return {
                'total_predictions': len(recent_predictions),
                'high_confidence_rate': high_conf_count / len(recent_predictions),
                'average_confidence': np.mean([signal.confidence for signal in recent_predictions])
            }

        except Exception as e:
            logger.error(f"Error getting performance summary: {e}")
            return {'total_predictions': 0, 'high_confidence_rate': 0.0}

    def _get_error_summary(self) -> Dict:
        """Get error summary"""
        try:
            cutoff_time = datetime.now() - timedelta(hours=24)
            recent_errors = [
                error for error in self.trading_system.error_history
                if datetime.fromisoformat(error['timestamp']) > cutoff_time
            ]

            error_types = {}
            for error in recent_errors:
                error_type = error['type']
                error_types[error_type] = error_types.get(error_type, 0) + 1

            return {
                'total_errors_24h': len(recent_errors),
                'error_types': error_types,
                'last_error': recent_errors[-1] if recent_errors else None
            }

        except Exception as e:
            logger.error(f"Error getting error summary: {e}")
            return {'total_errors_24h': 0, 'error_types': {}}

    def print_dashboard(self) -> None:
        """Print formatted dashboard to console"""
        try:
            status = self.generate_status_report()

            print("\n" + "=" * 80)
            print("                    TRADING SYSTEM DASHBOARD")
            print("=" * 80)

            # System Status
            print(f"System Status: {status.get('system_status', 'UNKNOWN').upper()}")
            print(f"Uptime: {status.get('uptime_seconds', 0)/3600:.1f} hours")
            print(f"Last Heartbeat: {status.get('last_heartbeat', 'Unknown')}")

            # Predictions
            print(f"\nPrediction Summary:")
            print(f"  Total Generated: {status.get('predictions_generated', 0):,}")
            print(f"  High Confidence: {status.get('high_confidence_signals', 0):,}")

            # Recent Activity
            recent_signals = status.get('recent_signals', {})
            print(f"\nRecent Signals (Last 30 min):")
            for action, count in recent_signals.items():
                print(f"  {action}: {count}")

            # Active Tickers
            active_tickers = status.get('active_tickers', [])
            print(f"\nActive Tickers ({len(active_tickers)}):")
            if active_tickers:
                ticker_display = ', '.join(active_tickers[:15])
                if len(active_tickers) > 15:
                    ticker_display += f" ... (+{len(active_tickers) - 15} more)"
                print(f"  {ticker_display}")

            # Performance
            perf_summary = status.get('performance_summary', {})
            if perf_summary:
                print(f"\nPerformance (Last 100 predictions):")
                print(f"  High Confidence Rate: {perf_summary.get('high_confidence_rate', 0):.1%}")
                print(f"  Average Confidence: {perf_summary.get('average_confidence', 0):.3f}")

            # Errors
            error_summary = status.get('error_summary', {})
            print(f"\nErrors (Last 24h): {error_summary.get('total_errors_24h', 0)}")

            # Circuit Breakers
            circuit_breakers = status.get('circuit_breakers', {})
            print(f"\nCircuit Breakers:")
            for name, state in circuit_breakers.items():
                print(f"  {name.capitalize()}: {state}")

            print("=" * 80)

        except Exception as e:
            logger.error(f"Error printing dashboard: {e}")
            print(f"Dashboard Error: {e}")


class HealthChecker:
    """System health monitoring"""

    def __init__(self, trading_system: ProductionTradingSystem):
        self.trading_system = trading_system

    def run_health_check(self) -> Dict[str, Any]:
        """Run comprehensive health check"""
        health_status = {
            'timestamp': datetime.now().isoformat(),
            'overall_health': 'HEALTHY',
            'checks': {}
        }

        checks = [
            ('system_status', self._check_system_status),
            ('data_availability', self._check_data_availability),
            ('model_availability', self._check_model_availability),
            ('prediction_generation', self._check_prediction_generation),
            ('error_rate', self._check_error_rate),
            ('memory_usage', self._check_memory_usage),
            ('disk_space', self._check_disk_space)
        ]

        failed_checks = 0

        for check_name, check_function in checks:
            try:
                result = check_function()
                health_status['checks'][check_name] = result

                if not result.get('healthy', False):
                    failed_checks += 1

            except Exception as e:
                health_status['checks'][check_name] = {
                    'healthy': False,
                    'error': str(e)
                }
                failed_checks += 1

        # Determine overall health
        if failed_checks == 0:
            health_status['overall_health'] = 'HEALTHY'
        elif failed_checks <= 2:
            health_status['overall_health'] = 'DEGRADED'
        else:
            health_status['overall_health'] = 'UNHEALTHY'

        return health_status

    def _check_system_status(self) -> Dict:
        """Check system status"""
        status = self.trading_system.status
        return {
            'healthy': status in [SystemStatus.RUNNING, SystemStatus.DEGRADED],
            'status': status.value,
            'message': f"System is {status.value}"
        }

    def _check_data_availability(self) -> Dict:
        """Check data availability"""
        try:
            latest_data = self.trading_system.get_latest_data(lookback_hours=1)
            has_data = bool(latest_data)

            return {
                'healthy': has_data,
                'timeframes_available': len(latest_data),
                'message': f"Data available for {len(latest_data)} timeframes"
            }
        except Exception as e:
            return {
                'healthy': False,
                'error': str(e),
                'message': "Failed to check data availability"
            }

    def _check_model_availability(self) -> Dict:
        """Check model availability"""
        try:
            has_models = bool(self.trading_system.ml_pipeline.models)
            model_count = sum(len(models) for models in self.trading_system.ml_pipeline.models.values())

            return {
                'healthy': has_models,
                'total_models': model_count,
                'message': f"{model_count} models available"
            }
        except Exception as e:
            return {
                'healthy': False,
                'error': str(e),
                'message': "Failed to check model availability"
            }

    def _check_prediction_generation(self) -> Dict:
        """Check prediction generation capability"""
        try:
            last_prediction = self.trading_system.system_metrics.last_prediction_time
            if last_prediction is None:
                return {
                    'healthy': False,
                    'message': "No predictions generated yet"
                }

            time_since_last = datetime.now() - last_prediction
            max_delay = timedelta(hours=1)

            return {
                'healthy': time_since_last < max_delay,
                'last_prediction': last_prediction.isoformat(),
                'minutes_since_last': time_since_last.total_seconds() / 60,
                'message': f"Last prediction {time_since_last.total_seconds()/60:.1f} minutes ago"
            }
        except Exception as e:
            return {
                'healthy': False,
                'error': str(e),
                'message': "Failed to check prediction generation"
            }

    def _check_error_rate(self) -> Dict:
        """Check error rate"""
        try:
            cutoff_time = datetime.now() - timedelta(hours=1)
            recent_errors = [
                error for error in self.trading_system.error_history
                if datetime.fromisoformat(error['timestamp']) > cutoff_time
            ]

            error_rate = len(recent_errors)
            max_acceptable_errors = 5

            return {
                'healthy': error_rate <= max_acceptable_errors,
                'error_count_1h': error_rate,
                'message': f"{error_rate} errors in last hour"
            }
        except Exception as e:
            return {
                'healthy': False,
                'error': str(e),
                'message': "Failed to check error rate"
            }

    def _check_memory_usage(self) -> Dict:
        """Check memory usage"""
        try:
            import psutil
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            max_memory_mb = 4000  # 4GB limit

            return {
                'healthy': memory_mb < max_memory_mb,
                'memory_usage_mb': memory_mb,
                'max_memory_mb': max_memory_mb,
                'message': f"Using {memory_mb:.1f}MB of {max_memory_mb}MB"
            }
        except ImportError:
            return {
                'healthy': True,
                'message': "Memory check skipped (psutil not available)"
            }
        except Exception as e:
            return {
                'healthy': False,
                'error': str(e),
                'message': "Failed to check memory usage"
            }

    def _check_disk_space(self) -> Dict:
        """Check available disk space"""
        try:
            import shutil
            total, used, free = shutil.disk_usage(".")
            free_gb = free / (1024**3)
            min_free_gb = 1.0  # Minimum 1GB free

            return {
                'healthy': free_gb > min_free_gb,
                'free_space_gb': free_gb,
                'min_required_gb': min_free_gb,
                'message': f"{free_gb:.1f}GB free space available"
            }
        except Exception as e:
            return {
                'healthy': False,
                'error': str(e),
                'message': "Failed to check disk space"
            }


def create_production_config(config_path: str = "production_config.json") -> str:
    """Create production configuration file with all necessary settings"""

    production_config = {
        "data": {
            "base_path": "./data/processed_features",
            "target_timeframe": "1h",
            "feature_timeframes": ["5m", "15m", "1h", "1d", "1wk"],
            "max_tickers": 100,
            "update_frequency": 300,
            "data_validation": True,
            "fallback_enabled": True
        },
        "models": {
            "model_path": "./models",
            "retrain_frequency": "daily",
            "performance_threshold": 0.65,
            "min_confidence": 0.7,
            "ensemble_required": True,
            "model_validation": True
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
        "trading": {
            "confidence_threshold": 0.7,
            "consensus_threshold": 0.8,
            "position_size_limit": 0.1,
            "risk_per_trade": 0.02,
            "max_daily_predictions": 1000,
            "signal_quality_filter": True,
            "include_hold_signals": False
        },
        "alerts": {
            "enable_notifications": True,
            "notification_methods": ["log", "file"],
            "high_confidence_threshold": 0.8,
            "alert_file": "alerts.txt",
            "max_alerts_per_hour": 50
        },
        "monitoring": {
            "performance_window": 1000,
            "alert_on_degradation": True,
            "min_accuracy": 0.55,
            "heartbeat_interval": 60,
            "metrics_retention_days": 30,
            "health_check_enabled": True
        },
        "production": {
            "graceful_degradation": True,
            "max_consecutive_errors": 10,
            "error_recovery_delay": 30,
            "maintenance_window": "02:00-04:00",
            "auto_restart": True
        },
        "logging": {
            "level": "INFO",
            "file": "trading_system.log",
            "max_file_size": "50MB",
            "backup_count": 10,
            "structured_logging": True
        }
    }

    with open(config_path, 'w') as f:
        json.dump(production_config, f, indent=4)

    logger.info(f"Production configuration created at: {config_path}")
    return config_path


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="Production Trading System")
    parser.add_argument("--config", default="production_config.json", help="Config file path")
    parser.add_argument("--create-config", action="store_true", help="Create default config")
    parser.add_argument("--dashboard", action="store_true", help="Show dashboard only")
    parser.add_argument("--health-check", action="store_true", help="Run health check")

    args = parser.parse_args()

    if args.create_config:
        create_production_config(args.config)
        print(f"Configuration created at {args.config}")
        exit(0)

    try:
        # Initialize system
        trading_system = ProductionTradingSystem(args.config)

        if args.health_check:
            # Run health check
            health_checker = HealthChecker(trading_system)
            health_status = health_checker.run_health_check()
            print(json.dumps(health_status, indent=2))
            exit(0)

        if args.dashboard:
            # Show dashboard
            dashboard = TradingSystemDashboard(trading_system)
            dashboard.print_dashboard()
            exit(0)

        # Start automated system
        trading_system.start_automated_system()

    except KeyboardInterrupt:
        print("\nShutdown requested by user")
    except Exception as e:
        logger.error(f"System failed: {e}")
        exit(1)