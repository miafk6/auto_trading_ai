#!/usr/bin/env python3
"""
setup_production.py - Production setup and validation script

This script:
1. Creates necessary directories
2. Validates the environment
3. Creates production configuration
4. Tests the system components
5. Provides setup guidance
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
import subprocess
import importlib.util

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ProductionSetup:
    """Production environment setup and validation"""

    def __init__(self):
        self.base_dir = Path.cwd()
        self.required_dirs = [
            'data/processed_features',
            'models',
            'logs',
            'config',
            'scripts'
        ]
        self.required_packages = [
            'numpy',
            'pandas',
            'scikit-learn',
            'xgboost',
            'lightgbm',
            'catboost',
            'joblib',
            'schedule',
            'tqdm'
        ]

    def create_directory_structure(self) -> None:
        """Create required directory structure"""
        logger.info("Creating directory structure...")

        for dir_path in self.required_dirs:
            full_path = self.base_dir / dir_path
            full_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"✓ Created directory: {dir_path}")

        # Create subdirectories for different timeframes
        data_base = self.base_dir / 'data' / 'processed_features'
        timeframes = ['5m', '15m', '1h', '1d', '1wk']

        for tf in timeframes:
            tf_dir = data_base / tf
            tf_dir.mkdir(exist_ok=True)
            logger.info(f"✓ Created timeframe directory: data/processed_features/{tf}")

    def check_dependencies(self) -> Dict[str, bool]:
        """Check if required packages are installed"""
        logger.info("Checking dependencies...")

        results = {}
        missing_packages = []

        for package in self.required_packages:
            try:
                importlib.import_module(package)
                results[package] = True
                logger.info(f"✓ {package}")
            except ImportError:
                results[package] = False
                missing_packages.append(package)
                logger.warning(f"✗ {package} - MISSING")

        if missing_packages:
            logger.error(f"Missing packages: {missing_packages}")
            logger.info("Install missing packages with:")
            logger.info(f"pip install {' '.join(missing_packages)}")

        return results

    def create_production_config(self) -> str:
        """Create comprehensive production configuration"""
        logger.info("Creating production configuration...")

        config = {
            "system": {
                "name": "production_trading_system",
                "version": "1.0.0",
                "environment": "production",
                "debug": False
            },
            "data": {
                "base_path": "./data/processed_features",
                "target_timeframes": ["1h"],
                "feature_timeframes": ["5m", "15m", "1h", "1d", "1wk"],
                "sample_tickers": None,
                "max_tickers": 100,
                "signal_quality": "ultra_conservative",
                "batch_size": 200,
                "memory_efficient": True,
                "update_frequency": 300,
                "data_validation": True,
                "fallback_enabled": True
            },
            "models": {
                "models_dir": "models",
                "min_precision": 0.85,
                "min_confidence": 0.9,
                "require_consensus": True,
                "focus_on_quality": True,
                "model_selection_metric": "precision",
                "ensemble_method": "weighted_voting",
                "retrain_frequency": "daily",
                "performance_threshold": 0.65,
                "ensemble_required": True,
                "model_validation": True,
                "early_stopping": True,
                "warm_start": True
            },
            "training": {
                "label_strategy": "ultra_conservative",
                "confirmation_required": True,
                "noise_reduction": True,
                "test_size": 0.2,
                "cv_folds": 3,
                "feature_selection_ratio": 0.1,
                "hyperparameter_optimization": False,
                "incremental": True,
                "parallel_timeframes": True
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
                "alert_file": "logs/alerts.txt",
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
                "auto_restart": True,
                "prediction_frequency": 300,
                "monitoring_enabled": True,
                "alert_threshold": 0.8,
                "max_daily_predictions": 1000
            },
            "logging": {
                "level": "INFO",
                "file": "logs/trading_system.log",
                "max_file_size": "50MB",
                "backup_count": 10,
                "structured_logging": True
            },
            "risk_management": {
                "max_portfolio_risk": 0.02,
                "max_single_position": 0.05,
                "stop_loss_pct": 0.02,
                "take_profit_pct": 0.04,
                "enable_risk_checks": True
            }
        }

        config_path = self.base_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)

        logger.info(f"✓ Configuration created: {config_path}")
        return str(config_path)

    def create_startup_scripts(self) -> None:
        """Create startup and utility scripts"""
        logger.info("Creating startup scripts...")

        scripts_dir = self.base_dir / "scripts"

        # Startup script
        startup_script = '''#!/bin/bash
# startup.sh - Production system startup script

echo "Starting Production Trading System..."

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Check Python version
python --version

# Start the system
echo "Starting trading system..."
python main.py --mode both --config config.json

echo "System startup complete."
'''

        startup_path = scripts_dir / "startup.sh"
        with open(startup_path, 'w') as f:
            f.write(startup_script)
        startup_path.chmod(0o755)

        # Health check script
        health_script = '''#!/bin/bash
# health_check.sh - System health monitoring script

echo "Running system health check..."
python production.py --health-check --config config.json
'''

        health_path = scripts_dir / "health_check.sh"
        with open(health_path, 'w') as f:
            f.write(health_script)
        health_path.chmod(0o755)

        # Dashboard script
        dashboard_script = '''#!/bin/bash
# dashboard.sh - Show system dashboard

echo "Trading System Dashboard"
echo "========================"
python production.py --dashboard --config config.json
'''

        dashboard_path = scripts_dir / "dashboard.sh"
        with open(dashboard_path, 'w') as f:
            f.write(dashboard_script)
        dashboard_path.chmod(0o755)

        logger.info("✓ Startup scripts created in scripts/")

    def create_requirements_file(self) -> None:
        """Create requirements.txt file"""
        logger.info("Creating requirements.txt...")

        requirements = [
            "numpy>=1.21.0",
            "pandas>=1.3.0",
            "scikit-learn>=1.0.0",
            "xgboost>=1.5.0",
            "lightgbm>=3.3.0",
            "catboost>=1.0.0",
            "joblib>=1.1.0",
            "schedule>=1.1.0",
            "tqdm>=4.62.0",
            "pyarrow>=5.0.0",  # For parquet files
            "psutil>=5.8.0",  # For system monitoring
            "optuna>=2.10.0"  # For hyperparameter optimization
        ]

        requirements_path = self.base_dir / "requirements.txt"
        with open(requirements_path, 'w') as f:
            f.write('\n'.join(requirements))

        logger.info(f"✓ Requirements file created: {requirements_path}")

    def create_docker_config(self) -> None:
        """Create Docker configuration files"""
        logger.info("Creating Docker configuration...")

        # Dockerfile
        dockerfile_content = '''FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    build-essential \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p data/processed_features models logs config scripts

# Set environment variables
ENV PYTHONPATH=/app
ENV TRADING_ENV=production

# Expose port for monitoring (if needed)
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \\
    CMD python production.py --health-check || exit 1

# Run the application
CMD ["python", "main.py", "--mode", "both", "--config", "config.json"]
'''

        dockerfile_path = self.base_dir / "Dockerfile"
        with open(dockerfile_path, 'w') as f:
            f.write(dockerfile_content)

        # Docker Compose
        compose_content = '''version: '3.8'

services:
  trading-system:
    build: .
    container_name: trading_system_prod
    restart: unless-stopped
    volumes:
      - ./data:/app/data
      - ./models:/app/models
      - ./logs:/app/logs
      - ./config.json:/app/config.json
    environment:
      - TRADING_ENV=production
      - PYTHONPATH=/app
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"
    healthcheck:
      test: ["CMD", "python", "production.py", "--health-check"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 60s
'''

        compose_path = self.base_dir / "docker-compose.yml"
        with open(compose_path, 'w') as f:
            f.write(compose_content)

        logger.info("✓ Docker configuration created")

        def validate_system(self) -> bool:
            """Validate the complete system setup"""
            logger.info("Validating system setup...")

            validation_results = {
                'directories': all(Path(d).exists() for d in self.required_dirs),
                'dependencies': all(self.check_dependencies().values()),
                'config': Path('config.json').exists(),
                'scripts': Path('scripts/startup.sh').exists()
            }

            all_valid = all(validation_results.values())

            if all_valid:
                logger.info("✓ System validation successful")
            else:
                logger.error("✗ System validation failed")
                for check, result in validation_results.items():
                    status = "✓" if result else "✗"
                    logger.info(f"  {status} {check}")

            return all_valid

        def run_setup(self) -> bool:
            """Run the complete setup process"""
            try:
                self.create_directory_structure()
                self.check_dependencies()
                self.create_production_config()
                self.create_startup_scripts()
                self.create_requirements_file()
                self.create_docker_config()

                return self.validate_system()

            except Exception as e:
                logger.error(f"Setup failed: {e}")
                return False

    if __name__ == "__main__":
        setup = ProductionSetup()
        success = setup.run_setup()

        if success:
            logger.info("🎉 Production setup completed successfully!")
            logger.info("Next steps:")
            logger.info("1. Install dependencies: pip install -r requirements.txt")
            logger.info("2. Run the system: ./scripts/startup.sh")
        else:
            logger.error("❌ Setup failed. Please check the logs above.")
            sys.exit(1)