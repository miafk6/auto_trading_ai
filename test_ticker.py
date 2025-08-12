#!/usr/bin/env python3
"""
test_ticker.py - Production-ready ticker testing script

Enhanced features:
- Comprehensive error handling
- Model validation
- Performance metrics
- Signal analysis
- Configurable parameters
- Detailed logging
"""

import sys
import glob
import json
import joblib
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import argparse

# Import our modules
from models import (
    FixedMultiTimeframeDataLoader,
    EnhancedMultiTimeframeMLPipeline,
    AdvancedTradingStrategy,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    """Custom exception for model loading errors"""
    pass


class PredictionError(Exception):
    """Custom exception for prediction errors"""
    pass


class ProductionTickerTester:
    """Production-ready ticker testing with comprehensive validation"""

    def __init__(self, models_dir: str = "models", data_dir: str = "./data/processed_features"):
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)

        # Validate directories
        self._validate_directories()

        # Initialize components
        self.loader = None
        self.pipeline = None
        self.strategy = None

        # Loaded artifacts
        self.models = None
        self.scalers = None
        self.selectors = None
        self.features = None
        self.metadata = None

    def _validate_directories(self) -> None:
        """Validate required directories exist"""
        if not self.models_dir.exists():
            raise FileNotFoundError(f"Models directory not found: {self.models_dir}")

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        logger.info(f"Using models directory: {self.models_dir}")
        logger.info(f"Using data directory: {self.data_dir}")

    def find_latest_model(self, target_timeframe: str) -> str:
        """Find latest model bundle for target timeframe"""
        try:
            pattern = f"bundle_*_{target_timeframe}_models.pkl"
            model_files = sorted(glob.glob(str(self.models_dir / pattern)))

            if not model_files:
                raise ModelLoadError(f"No models found for timeframe {target_timeframe} in {self.models_dir}")

            # Extract base path (remove _models.pkl suffix)
            latest_file = model_files[-1]
            base_path = latest_file.replace("_models.pkl", "")

            logger.info(f"Found latest model bundle: {Path(latest_file).name}")
            return base_path

        except Exception as e:
            raise ModelLoadError(f"Error finding latest model: {e}")

    def load_model_artifacts(self, base_path: str) -> None:
        """Load all model artifacts with validation"""
        try:
            logger.info("Loading model artifacts...")

            # Required artifacts
            required_files = {
                'models': f"{base_path}_models.pkl",
                'scalers': f"{base_path}_scalers.pkl",
                'selectors': f"{base_path}_selectors.pkl",
                'features': f"{base_path}_features.pkl",
                'metadata': f"{base_path}_metadata.json"
            }

            # Check all required files exist
            missing_files = []
            for name, file_path in required_files.items():
                if not Path(file_path).exists():
                    missing_files.append(file_path)

            if missing_files:
                raise ModelLoadError(f"Missing required files: {missing_files}")

            # Load artifacts
            self.models = joblib.load(required_files['models'])
            self.scalers = joblib.load(required_files['scalers'])
            self.selectors = joblib.load(required_files['selectors'])
            self.features = joblib.load(required_files['features'])

            with open(required_files['metadata'], 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)

            # Load optional artifacts
            optional_files = {
                'selector_input_columns': f"{base_path}_selector_input_cols.pkl",
                'feature_medians': f"{base_path}_feature_medians.pkl"
            }

            self.optional_artifacts = {}
            for name, file_path in optional_files.items():
                try:
                    if Path(file_path).exists():
                        self.optional_artifacts[name] = joblib.load(file_path)
                        logger.info(f"Loaded optional artifact: {name}")
                    else:
                        logger.warning(f"Optional artifact not found: {name}")
                        self.optional_artifacts[name] = {}
                except Exception as e:
                    logger.warning(f"Failed to load optional artifact {name}: {e}")
                    self.optional_artifacts[name] = {}

            self._validate_artifacts()
            logger.info("Model artifacts loaded successfully")

        except Exception as e:
            raise ModelLoadError(f"Error loading model artifacts: {e}")

    def _validate_artifacts(self) -> None:
        """Validate loaded artifacts"""
        try:
            # Validate models
            if not self.models:
                raise ModelLoadError("No models loaded")

            # Validate metadata
            required_metadata = ['target_timeframe', 'label_columns', 'class_mapping']
            for key in required_metadata:
                if key not in self.metadata:
                    raise ModelLoadError(f"Missing metadata key: {key}")

            # Validate features
            if not self.features:
                raise ModelLoadError("No feature columns loaded")

            logger.info(f"Validation passed:")
            logger.info(f"  - Target timeframe: {self.metadata['target_timeframe']}")
            logger.info(f"  - Feature columns: {len(self.features)}")
            logger.info(f"  - Model timeframes: {list(self.models.keys())}")

        except Exception as e:
            raise ModelLoadError(f"Artifact validation failed: {e}")

    def create_pipeline(self, target_timeframe: str) -> None:
        """Create pipeline and attach loaded artifacts"""
        try:
            logger.info("Creating ML pipeline...")

            # Initialize data loader
            self.loader = FixedMultiTimeframeDataLoader(str(self.data_dir))

            # Create pipeline
            self.pipeline = EnhancedMultiTimeframeMLPipeline(
                data_loader=self.loader,
                target_timeframe=target_timeframe
            )

            # Attach loaded artifacts
            self.pipeline.models = self.models
            self.pipeline.scalers = self.scalers
            self.pipeline.feature_selectors = self.selectors
            self.pipeline.feature_columns = self.features
            self.pipeline.label_columns = self.metadata.get('label_columns',
                                                            {target_timeframe: f"label_{target_timeframe}"})
            self.pipeline.class_mapping = self.metadata.get('class_mapping', {})

            # Attach optional artifacts
            if 'selector_input_columns' in self.optional_artifacts:
                self.pipeline.selector_input_columns = self.optional_artifacts['selector_input_columns']

            if 'feature_medians' in self.optional_artifacts:
                self.pipeline.feature_medians = self.optional_artifacts['feature_medians']

            # Create strategy
            self.strategy = AdvancedTradingStrategy(self.pipeline)

            logger.info("Pipeline created successfully")

        except Exception as e:
            raise ModelLoa