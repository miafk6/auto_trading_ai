#!/usr/bin/env python3
"""
Complete Trading Pipeline Integration
- Orchestrates the entire ML trading system
- Runs daily feature generation, ML prediction, and trade execution
- Includes error handling, logging, and monitoring
- Designed to run as a scheduled job (cron/task scheduler)
"""

import sys
import os
import logging
import json
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
import argparse
import schedule
import time

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

# Import our trading system components
from multi_db_feature_generator2 import RobustFeatureGenerator
from ml_stock_ranking_model import StockRankingMLModel
from daily_recommendation_system import DailyRecommendationSystem
from automated_trading_system import AutomatedTradingSystem


class TradingPipelineOrchestrator:
    """Orchestrates the complete ML trading pipeline"""

    def __init__(self, config_file: str = "config/trading_config.json"):

        # Load configuration
        self.config = self._load_config(config_file)

        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.db_path = self.config['database']['path']
        self.feature_generator = None
        self.ml_model = None
        self.recommendation_system = None
        self.trading_system = None

        # Performance tracking
        self.pipeline_stats = {
            'runs': 0,
            'successful_runs': 0,
            'failed_runs': 0,
            'last_run': None,
            'last_success': None,
            'errors': []
        }

        self.logger.info("🚀 Trading Pipeline Orchestrator initialized")

    def _load_config(self, config_file: str) -> Dict:
        """Load configuration from file or create default"""

        config_path = Path(config_file)

        if config_path.exists():
            with open(config_path, 'r') as f:
                return json.load(f)
        else:
            # Create default configuration
            default_config = {
                "database": {
                    "path": "data/trading_data.db"
                },
                "ml_model": {
                    "model_dir": "models",
                    "retrain_frequency_days": 30,
                    "min_prediction_threshold": 0.01
                },
                "trading": {
                    "alpaca_base_url": "https://paper-api.alpaca.markets",
                    "max_positions": 20,
                    "max_portfolio_risk": 0.95,
                    "dry_run": True
                },
                "pipeline": {
                    "run_time": "16:30",  # 30 minutes after market close
                    "timezone": "US/Eastern",
                    "backup_retention_days": 30,
                    "max_retries": 3
                },
                "notifications": {
                    "email_enabled": False,
                    "slack_enabled": False,
                    "console_enabled": True
                }
            }

            # Save default config
            config_path.parent.mkdir(exist_ok=True)
            with open(config_path, 'w') as f:
                json.dump(default_config, f, indent=2)

            print(f"📝 Created default config at {config_path}")
            return default_config

    def _setup_logging(self):
        """Setup comprehensive logging"""

        # Create logs directory
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        # Configure logging
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

        # File handler with rotation
        from logging.handlers import RotatingFileHandler
        file_handler = RotatingFileHandler(
            log_dir / "trading_pipeline.log",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter(log_format))

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter(log_format))

        # Configure root logger
        logging.basicConfig(
            level=logging.INFO,
            handlers=[file_handler, console_handler]
        )

    def initialize_components(self):
        """Initialize all pipeline components"""

        self.logger.info("🔧 Initializing pipeline components...")

        try:
            # Initialize feature generator
            self.feature_generator = RobustFeatureGenerator(self.db_path)
            self.logger.info("✅ Feature generator initialized")

            # Initialize ML model
            self.ml_model = StockRankingMLModel(self.config['ml_model']['model_dir'])
            self.logger.info("✅ ML model initialized")

            # Initialize recommendation system
            self.recommendation_system = DailyRecommendationSystem(
                self.db_path,
                self.config['ml_model']['model_dir']
            )
            self.logger.info("✅ Recommendation system initialized")

            # Initialize trading system (if credentials available)
            if self._has_trading_credentials():
                self.trading_system = AutomatedTradingSystem(
                    alpaca_api_key=os.getenv('ALPACA_API_KEY'),
                    alpaca_secret_key=os.getenv('ALPACA_SECRET_KEY'),
                    alpaca_base_url=self.config['trading']['alpaca_base_url'],
                    db_path=self.db_path
                )
                self.trading_system.config.update(self.config['trading'])
                self.logger.info("✅ Trading system initialized")
            else:
                self.logger.warning("⚠️ Trading credentials not found. Trading disabled.")

        except Exception as e:
            self.logger.error(f"❌ Component initialization failed: {e}")
            raise

    def _has_trading_credentials(self) -> bool:
        """Check if trading credentials are available"""
        return (os.getenv('ALPACA_API_KEY') is not None and
                os.getenv('ALPACA_SECRET_KEY') is not None)

    def run_daily_pipeline(self) -> Dict:
        """Run the complete daily trading pipeline"""

        start_time = datetime.now()
        run_id = start_time.strftime('%Y%m%d_%H%M%S')

        self.logger.info(f"🚀 Starting daily pipeline run: {run_id}")
        self.pipeline_stats['runs'] += 1
        self.pipeline_stats['last_run'] = start_time.isoformat()

        pipeline_result = {
            'run_id': run_id,
            'start_time': start_time.isoformat(),
            'status': 'running',
            'steps': {},
            'errors': []
        }

        try:
            # Step 1: Generate recommendations
            self.logger.info("📊 Step 1: Generating ML recommendations...")

            recommendations_result = self.recommendation_system.run_daily_pipeline()
            pipeline_result['steps']['recommendations'] = recommendations_result

            if recommendations_result.get('status') != 'success':
                raise Exception(f"Recommendation generation failed: {recommendations_result.get('error')}")

            recommendations = recommendations_result.get('recommendations', [])
            self.logger.info(f"✅ Generated {len(recommendations)} recommendations")

            # Step 2: Execute trades (if trading system available)
            if self.trading_system and not self.config['trading'].get('dry_run', True):
                self.logger.info("💰 Step 2: Executing trades...")

                trading_result = self.trading_system.execute_daily_strategy()
                pipeline_result['steps']['trading'] = trading_result

                if trading_result.get('status') == 'completed':
                    self.logger.info(f"✅ Trading execution completed")
                else:
                    self.logger.warning(f"⚠️ Trading execution issues: {trading_result}")

            else:
                self.logger.info("📝 Step 2: Trading disabled (dry run mode)")
                pipeline_result['steps']['trading'] = {'status': 'disabled', 'reason': 'dry_run_mode'}

            # Step 3: Generate reports
            self.logger.info("📋 Step 3: Generating reports...")

            reports_result = self._generate_daily_reports(recommendations, pipeline_result)
            pipeline_result['steps']['reports'] = reports_result

            # Step 4: Backup and cleanup
            self.logger.info("🗄️ Step 4: Backup and cleanup...")

            backup_result = self._backup_and_cleanup()
            pipeline_result['steps']['backup'] = backup_result

            # Pipeline success
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            pipeline_result.update({
                'status': 'success',
                'end_time': end_time.isoformat(),
                'duration_seconds': duration,
                'summary': {
                    'recommendations_count': len(recommendations),
                    'new_positions': pipeline_result.get('steps', {}).get('trading', {}).get('new_positions', 0),
                    'portfolio_value': pipeline_result.get('steps', {}).get('trading', {}).get('portfolio_value', 0)
                }
            })

            self.pipeline_stats['successful_runs'] += 1
            self.pipeline_stats['last_success'] = end_time.isoformat()

            self.logger.info(f"✅ Pipeline completed successfully in {duration:.1f} seconds")

            # Send notifications
            self._send_notifications(pipeline_result)

        except Exception as e:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            error_msg = str(e)
            self.logger.error(f"❌ Pipeline failed: {error_msg}")

            pipeline_result.update({
                'status': 'failed',
                'end_time': end_time.isoformat(),
                'duration_seconds': duration,
                'error': error_msg
            })

            self.pipeline_stats['failed_runs'] += 1
            self.pipeline_stats['errors'].append({
                'timestamp': end_time.isoformat(),
                'error': error_msg
            })

            # Send error notifications
            self._send_error_notifications(pipeline_result)

        # Save pipeline result
        self._save_pipeline_result(pipeline_result)

        return pipeline_result

    def _generate_daily_reports(self, recommendations: List[Dict], pipeline_result: Dict) -> Dict:
        """Generate daily performance and recommendation reports"""

        try:
            reports_dir = Path("reports/daily")
            reports_dir.mkdir(parents=True, exist_ok=True)

            today = datetime.now().strftime('%Y-%m-%d')

            # 1. Recommendations report
            if recommendations:
                rec_df = pd.DataFrame(recommendations)
                rec_file = reports_dir / f"recommendations_{today}.csv"
                rec_df.to_csv(rec_file, index=False)
                self.logger.info(f"📊 Saved recommendations report: {rec_file}")

            # 2. Portfolio performance report (if trading system available)
            if self.trading_system:
                performance = self.trading_system.get_performance_summary()
                perf_file = reports_dir / f"portfolio_performance_{today}.json"

                with open(perf_file, 'w') as f:
                    json.dump(performance, f, indent=2, default=str)

                self.logger.info(f"💼 Saved portfolio report: {perf_file}")

            # 3. Pipeline summary report
            summary_file = reports_dir / f"pipeline_summary_{today}.json"
            with open(summary_file, 'w') as f:
                json.dump(pipeline_result, f, indent=2, default=str)

            return {'status': 'success', 'reports_generated': 3}

        except Exception as e:
            self.logger.error(f"Error generating reports: {e}")
            return {'status': 'failed', 'error': str(e)}

    def _backup_and_cleanup(self) -> Dict:
        """Backup important data and cleanup old files"""

        try:
            # Create backup directory
            backup_dir = Path("backups") / datetime.now().strftime('%Y-%m-%d')
            backup_dir.mkdir(parents=True, exist_ok=True)

            # Backup database
            if Path(self.db_path).exists():
                import shutil
                shutil.copy2(self.db_path, backup_dir / "trading_data.db")

            # Backup models
            models_dir = Path(self.config['ml_model']['model_dir'])
            if models_dir.exists():
                shutil.copytree(models_dir, backup_dir / "models", dirs_exist_ok=True)

            # Cleanup old backups
            self._cleanup_old_backups()

            return {'status': 'success', 'backup_location': str(backup_dir)}

        except Exception as e:
            self.logger.error(f"Backup failed: {e}")
            return {'status': 'failed', 'error': str(e)}

    def _cleanup_old_backups(self):
        """Remove backups older than retention period"""

        retention_days = self.config['pipeline']['backup_retention_days']
        cutoff_date = datetime.now() - timedelta(days=retention_days)

        backup_root = Path("backups")
        if backup_root.exists():
            for backup_dir in backup_root.iterdir():
                if backup_dir.is_dir():
                    try:
                        dir_date = datetime.strptime(backup_dir.name, '%Y-%m-%d')
                        if dir_date < cutoff_date:
                            import shutil
                            shutil.rmtree(backup_dir)
                            self.logger.info(f"🗑️ Removed old backup: {backup_dir}")
                    except (ValueError, OSError):
                        pass  # Skip directories that don't match date format

    def _send_notifications(self, pipeline_result: Dict):
        """Send success notifications"""

        if not self.config['notifications']['console_enabled']:
            return

        summary = pipeline_result.get('summary', {})

        print(f"\n✅ Daily Trading Pipeline Complete!")
        print(f"   📊 Recommendations: {summary.get('recommendations_count', 0)}")
        print(f"   💰 New Positions: {summary.get('new_positions', 0)}")
        print(f"   💼 Portfolio Value: ${summary.get('portfolio_value', 0):,.2f}")
        print(f"   ⏱️  Duration: {pipeline_result.get('duration_seconds', 0):.1f} seconds")

    def _send_error_notifications(self, pipeline_result: Dict):
        """Send error notifications"""

        if not self.config['notifications']['console_enabled']:
            return

        print(f"\n❌ Daily Trading Pipeline Failed!")
        print(f"   Error: {pipeline_result.get('error', 'Unknown error')}")
        print(f"   Duration: {pipeline_result.get('duration_seconds', 0):.1f} seconds")

    def _save_pipeline_result(self, result: Dict):
        """Save pipeline execution result"""

        results_dir = Path("results/pipeline")
        results_dir.mkdir(parents=True, exist_ok=True)

        result_file = results_dir / f"pipeline_{result['run_id']}.json"

        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)

    def get_system_status(self) -> Dict:
        """Get overall system status"""

        status = {
            'system_status': 'healthy',
            'components': {},
            'pipeline_stats': self.pipeline_stats,
            'last_check': datetime.now().isoformat()
        }

        # Check database
        if Path(self.db_path).exists():
            status['components']['database'] = 'available'
        else:
            status['components']['database'] = 'missing'
            status['system_status'] = 'degraded'

        # Check ML model
        model_path = Path(self.config['ml_model']['model_dir']) / "stock_ranking_model.joblib"
        if model_path.exists():
            model_age = datetime.now() - datetime.fromtimestamp(model_path.stat().st_mtime)
            status['components']['ml_model'] = {
                'status': 'available',
                'age_days': model_age.days
            }
        else:
            status['components']['ml_model'] = 'missing'
            status['system_status'] = 'degraded'

        # Check trading credentials
        if self._has_trading_credentials():
            status['components']['trading'] = 'available'
        else:
            status['components']['trading'] = 'credentials_missing'

        return status

    def run_scheduled(self):
        """Run the pipeline on schedule"""

        run_time = self.config['pipeline']['run_time']
        self.logger.info(f"📅 Scheduling daily pipeline run at {run_time}")

        schedule.every().day.at(run_time).do(self.run_daily_pipeline)

        while True:
            schedule.run_pending()
            time.sleep(60)  # Check every minute


def main():
    """Main entry point"""

    parser = argparse.ArgumentParser(description="ML Trading Pipeline")
    parser.add_argument('--config', default='config/trading_config.json', help='Config file path')
    parser.add_argument('--run-once', action='store_true', help='Run pipeline once and exit')
    parser.add_argument('--status', action='store_true', help='Check system status')
    parser.add_argument('--dry-run', action='store_true', help='Run in dry-run mode')

    args = parser.parse_args()

    try:
        # Initialize orchestrator
        orchestrator = TradingPipelineOrchestrator(args.config)

        # Override dry-run if specified
        if args.dry_run:
            orchestrator.config['trading']['dry_run'] = True

        # Initialize components
        orchestrator.initialize_components()

        if args.status:
            # Show system status
            status = orchestrator.get_system_status()
            print(f"\n📊 System Status: {status['system_status'].upper()}")
            print(f"   Database: {status['components']['database']}")
            print(f"   ML Model: {status['components']['ml_model']}")
            print(f"   Trading: {status['components']['trading']}")
            print(f"   Pipeline Runs: {status['pipeline_stats']['successful_runs']}/{status['pipeline_stats']['runs']}")

        elif args.run_once:
            # Run pipeline once
            result = orchestrator.run_daily_pipeline()
            exit_code = 0 if result['status'] == 'success' else 1
            sys.exit(exit_code)

        else:
            # Run scheduled
            print(f"🚀 Starting scheduled ML trading pipeline...")
            print(f"📅 Daily run time: {orchestrator.config['pipeline']['run_time']}")
            print(f"💡 Press Ctrl+C to stop")

            orchestrator.run_scheduled()

    except KeyboardInterrupt:
        print(f"\n🛑 Pipeline stopped by user")
    except Exception as e:
        print(f"❌ Pipeline error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()