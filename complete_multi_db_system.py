#!/usr/bin/env python3
"""
Complete Multi-Database Trading System
- Works with your separate timeframe databases
- Handles data collection, feature generation, ML predictions, and trading
- Optimized for your database architecture: trading_data_1d.db, trading_data_1h.db, etc.
"""

import sys
import logging
import schedule
import time
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List
import pandas as pd

# Import all components
from multi_db_data_collector import MultiDatabaseDataCollector
from multi_db_feature_generator2 import MultiDatabaseFeatureGenerator
from ml_stock_ranking_model import StockRankingMLModel


class CompleteMultiDBTradingSystem:
    """Complete trading system optimized for multi-database architecture"""

    def __init__(self,
                 db_root: str = "data/db",
                 ticker_file: str = "filtered_us_stocks_over_1usd.csv"):

        self.db_root = Path(db_root)
        self.ticker_file = Path(ticker_file)

        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)

        # Expected database files
        self.expected_databases = {
            '1d': self.db_root / "trading_data_1d.db",
            '1wk': self.db_root / "trading_data_1wk.db",
            '1h': self.db_root / "trading_data_1h.db",
            '15m': self.db_root / "trading_data_15m.db",
            '5m': self.db_root / "trading_data_5m.db"
        }

        # Initialize components
        self.data_collector = MultiDatabaseDataCollector(str(self.db_root), str(self.ticker_file))
        self.feature_generator = MultiDatabaseFeatureGenerator(str(self.db_root))
        self.ml_model = StockRankingMLModel("models")

        # System configuration
        self.config = {
            'data_collection_time': '17:00',  # 5:00 PM - after market close
            'feature_generation_time': '17:15',  # 5:15 PM - after data collection
            'ml_prediction_time': '17:30',  # 5:30 PM - after feature generation
            'health_check_time': '08:00',  # 8:00 AM - before market open
            'weekend_update_time': '10:00',  # Saturday 10:00 AM
            'lookback_days': 252,  # 1 year of data
            'max_recommendations': 20,  # Top 20 daily picks
            'min_expected_return': 0.015  # 1.5% minimum expected return
        }

        self.logger.info("🎯 Complete Multi-DB Trading System initialized")

    def _setup_logging(self):
        """Setup comprehensive logging"""

        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        from logging.handlers import RotatingFileHandler

        # Main system log
        main_handler = RotatingFileHandler(
            log_dir / "complete_system.log",
            maxBytes=15 * 1024 * 1024,  # 15MB
            backupCount=5
        )
        main_handler.setLevel(logging.INFO)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        main_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(main_handler)
        root_logger.addHandler(console_handler)

    def verify_system_setup(self) -> Dict:
        """Verify that the system is properly set up"""

        setup_status = {
            'timestamp': datetime.now().isoformat(),
            'overall_status': 'healthy',
            'components': {},
            'issues': [],
            'recommendations': []
        }

        # Check database files
        db_status = {}
        for timeframe, db_path in self.expected_databases.items():
            if db_path.exists():
                try:
                    import sqlite3
                    with sqlite3.connect(db_path) as conn:
                        # Check if tables exist and have data
                        tables = conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()

                        if tables:
                            # Check record count
                            count = conn.execute("SELECT COUNT(*) FROM price_data").fetchone()[0]
                            tickers = conn.execute("SELECT COUNT(DISTINCT ticker) FROM price_data").fetchone()[0]

                            db_status[timeframe] = {
                                'status': 'healthy',
                                'records': count,
                                'tickers': tickers,
                                'size_mb': round(db_path.stat().st_size / (1024 * 1024), 1)
                            }
                        else:
                            db_status[timeframe] = {'status': 'empty'}
                            setup_status['issues'].append(f"{timeframe} database exists but is empty")

                except Exception as e:
                    db_status[timeframe] = {'status': 'error', 'error': str(e)}
                    setup_status['issues'].append(f"{timeframe} database error: {e}")
            else:
                db_status[timeframe] = {'status': 'missing'}
                setup_status['issues'].append(f"{timeframe} database file missing: {db_path}")

        setup_status['components']['databases'] = db_status

        # Check ticker file
        if self.ticker_file.exists():
            try:
                df = pd.read_csv(self.ticker_file)
                ticker_count = len(df) if 'Ticker' in df.columns else 0
                setup_status['components']['ticker_file'] = {
                    'status': 'available',
                    'ticker_count': ticker_count
                }
            except Exception as e:
                setup_status['components']['ticker_file'] = {'status': 'error', 'error': str(e)}
                setup_status['issues'].append(f"Ticker file error: {e}")
        else:
            setup_status['components']['ticker_file'] = {'status': 'missing'}
            setup_status['issues'].append(f"Ticker file missing: {self.ticker_file}")

        # Check if ML model exists
        model_file = Path("models/stock_ranking_model.joblib")
        if model_file.exists():
            model_age = datetime.now() - datetime.fromtimestamp(model_file.stat().st_mtime)
            setup_status['components']['ml_model'] = {
                'status': 'available',
                'age_days': model_age.days
            }
            if model_age.days > 30:
                setup_status['recommendations'].append("ML model is older than 30 days - consider retraining")
        else:
            setup_status['components']['ml_model'] = {'status': 'missing'}
            setup_status['recommendations'].append("ML model needs to be trained initially")

        # Check Alpaca credentials
        alpaca_key = os.getenv('ALPACA_API_KEY')
        alpaca_secret = os.getenv('ALPACA_SECRET_KEY')

        if alpaca_key and alpaca_secret:
            setup_status['components']['trading_credentials'] = {'status': 'available'}
        else:
            setup_status['components']['trading_credentials'] = {'status': 'missing'}
            setup_status['recommendations'].append("Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables")

        # Determine overall status
        critical_issues = [
            issue for issue in setup_status['issues']
            if 'missing' in issue or 'error' in issue
        ]

        if critical_issues:
            setup_status['overall_status'] = 'needs_setup'
        elif setup_status['recommendations']:
            setup_status['overall_status'] = 'ready_with_recommendations'

        return setup_status

    def run_complete_workflow(self) -> Dict:
        """Run the complete workflow: data → features → ML → recommendations"""

        workflow_start = datetime.now()
        workflow_id = workflow_start.strftime('%Y%m%d_%H%M%S')

        self.logger.info(f"🚀 Starting complete workflow: {workflow_id}")

        workflow_result = {
            'workflow_id': workflow_id,
            'start_time': workflow_start.isoformat(),
            'steps': {},
            'status': 'running'
        }

        try:
            # STEP 1: Data Collection
            self.logger.info("📡 STEP 1: Updating all databases with fresh data...")

            data_result = self.data_collector.run_full_data_collection()
            workflow_result['steps']['data_collection'] = data_result

            if data_result['status'] not in ['completed', 'completed_with_errors']:
                raise Exception(f"Data collection failed: {data_result.get('error')}")

            overall_success_rate = data_result['overall_statistics']['overall_success_rate']
            self.logger.info(f"✅ Data collection: {overall_success_rate:.1f}% overall success rate")

            # STEP 2: Feature Generation
            self.logger.info("🔧 STEP 2: Generating features from multi-database...")

            target_date = datetime.now().strftime('%Y-%m-%d')
            features = self.feature_generator.generate_features_for_all_tickers(
                target_date=target_date,
                lookback_days=self.config['lookback_days']
            )

            if features.empty:
                raise Exception("Feature generation returned no results")

            # Save features
            features_file = Path("data/features") / f"features_{target_date}.csv"
            features_file.parent.mkdir(exist_ok=True)
            features.to_csv(features_file, index=False)

            workflow_result['steps']['feature_generation'] = {
                'status': 'completed',
                'ticker_count': len(features),
                'feature_count': len(features.columns) - 2,
                'output_file': str(features_file)
            }

            self.logger.info(f"✅ Features generated: {len(features)} tickers, {len(features.columns) - 2} features")

            # STEP 3: ML Predictions
            self.logger.info("🎯 STEP 3: Generating ML predictions and rankings...")

            # Check if model exists and is trained
            if not self._is_model_ready():
                self.logger.info("🔬 Training initial ML model...")
                self._train_initial_model(features)

            # Generate predictions
            predictions = self.ml_model.predict_daily_rankings(features)

            # Get top recommendations
            recommendations = self.ml_model.get_top_recommendations(
                predictions,
                top_n=self.config['max_recommendations']
            )

            # Filter by minimum expected return
            min_return = self.config['min_expected_return']
            recommendations = recommendations[
                recommendations['predicted_return'] > min_return
                ].head(self.config['max_recommendations'])

            # Save recommendations
            rec_file = Path("recommendations") / f"recommendations_{target_date}.csv"
            rec_file.parent.mkdir(exist_ok=True)
            recommendations.to_csv(rec_file, index=False)

            workflow_result['steps']['ml_predictions'] = {
                'status': 'completed',
                'total_predictions': len(predictions),
                'qualified_recommendations': len(recommendations),
                'avg_predicted_return': recommendations['predicted_return'].mean() if not recommendations.empty else 0,
                'output_file': str(rec_file)
            }

            self.logger.info(f"✅ ML predictions: {len(recommendations)} qualified recommendations")

            # STEP 4: Trading Integration (placeholder - requires Alpaca setup)
            self.logger.info("💰 STEP 4: Preparing trading instructions...")

            trading_instructions = self._prepare_trading_instructions(recommendations)

            workflow_result['steps']['trading_preparation'] = {
                'status': 'completed',
                'instructions_count': len(trading_instructions),
                'total_position_value': sum(inst.get('position_size', 0) for inst in trading_instructions)
            }

            # Workflow completion
            workflow_end = datetime.now()
            workflow_duration = (workflow_end - workflow_start).total_seconds()

            workflow_result.update({
                'status': 'completed',
                'end_time': workflow_end.isoformat(),
                'duration_seconds': workflow_duration,
                'summary': {
                    'databases_updated': data_result['overall_statistics']['databases_updated'],
                    'data_success_rate': overall_success_rate,
                    'features_generated': len(features),
                    'recommendations_count': len(recommendations),
                    'avg_expected_return': f"{recommendations['predicted_return'].mean():.2%}" if not recommendations.empty else "0%"
                }
            })

            self.logger.info(f"✅ Complete workflow finished in {workflow_duration:.1f} seconds")

            # Display results
            self._display_workflow_results(workflow_result, recommendations)

        except Exception as e:
            workflow_end = datetime.now()
            workflow_duration = (workflow_end - workflow_start).total_seconds()

            error_msg = str(e)
            self.logger.error(f"❌ Workflow failed: {error_msg}")

            workflow_result.update({
                'status': 'failed',
                'end_time': workflow_end.isoformat(),
                'duration_seconds': workflow_duration,
                'error': error_msg
            })

        # Save workflow result
        self._save_workflow_result(workflow_result)

        return workflow_result

    def _is_model_ready(self) -> bool:
        """Check if ML model is trained and ready"""

        try:
            self.ml_model.load_model()
            return True
        except:
            return False

    def _train_initial_model(self, features: pd.DataFrame):
        """Train initial ML model with feature data"""

        self.logger.info("🔬 Training initial ML model...")

        # Generate more historical features for training
        historical_features = []

        # Generate features for past dates
        for days_back in range(30, 365, 30):  # Every 30 days for past year
            historical_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')

            try:
                hist_features = self.feature_generator.generate_features_for_all_tickers(
                    target_date=historical_date,
                    lookback_days=self.config['lookback_days']
                )

                if not hist_features.empty:
                    historical_features.append(hist_features)
                    self.logger.info(f"Generated training features for {historical_date}: {len(hist_features)} tickers")

            except Exception as e:
                self.logger.warning(f"Failed to generate features for {historical_date}: {e}")

        # Combine current and historical features
        if historical_features:
            all_training_features = pd.concat([features] + historical_features, ignore_index=True)
        else:
            all_training_features = features

        self.logger.info(f"Training model with {len(all_training_features)} samples")

        # Prepare training data and train
        X, y = self.ml_model.prepare_training_data(all_training_features)
        metrics = self.ml_model.train_model(X, y)

        # Save trained model
        self.ml_model.save_model()

        self.logger.info(f"✅ Model training completed. R² score: {metrics.get('r2', 0):.3f}")

    def _prepare_trading_instructions(self, recommendations: pd.DataFrame) -> List[Dict]:
        """Prepare trading instructions from recommendations"""

        if recommendations.empty:
            return []

        instructions = []

        for _, rec in recommendations.iterrows():
            instruction = {
                'action': 'BUY',
                'ticker': rec['ticker'],
                'expected_return': rec['predicted_return'],
                'confidence': rec.get('prediction_score', 0),
                'reasoning': rec.get('reasoning', 'ML prediction'),
                'position_size': min(rec.get('predicted_return', 0.02) * 5000, 2000),  # Size based on expected return
                'stop_loss_pct': 0.02,  # 2% stop loss
                'take_profit_pct': min(rec['predicted_return'] * 0.8, 0.05),  # 80% of expected return or 5% max
                'priority': int(rec.get('rank', 999))
            }

            instructions.append(instruction)

        return instructions

    def _display_workflow_results(self, workflow_result: Dict, recommendations: pd.DataFrame):
        """Display workflow results in a nice format"""

        print(f"\n" + "=" * 80)
        print(f"🎯 DAILY TRADING WORKFLOW RESULTS")
        print(f"=" * 80)

        # Summary
        summary = workflow_result.get('summary', {})
        print(f"📊 Summary:")
        print(f"   • Databases Updated: {summary.get('databases_updated', 0)}/5")
        print(f"   • Data Success Rate: {summary.get('data_success_rate', 0):.1f}%")
        print(f"   • Features Generated: {summary.get('features_generated', 0):,}")
        print(f"   • Recommendations: {summary.get('recommendations_count', 0)}")
        print(f"   • Average Expected Return: {summary.get('avg_expected_return', '0%')}")
        print(f"   • Total Duration: {workflow_result.get('duration_seconds', 0):.1f} seconds")

        # Top recommendations
        if not recommendations.empty:
            print(f"\n🎯 TOP {len(recommendations)} RECOMMENDATIONS FOR TOMORROW:")
            print(f"{'-' * 80}")
            print(f"{'Rank':<4} {'Ticker':<8} {'Expected':<10} {'Confidence':<12} {'Reasoning'}")
            print(f"{'-' * 80}")

            for i, (_, rec) in enumerate(recommendations.head(10).iterrows(), 1):
                expected_return = f"{rec['predicted_return']:.2%}"
                confidence = f"{rec.get('prediction_score', 0):.2f}"
                reasoning = rec.get('reasoning', 'ML signal')[:35]

                print(f"{i:<4} {rec['ticker']:<8} {expected_return:<10} {confidence:<12} {reasoning}")

            if len(recommendations) > 10:
                print(f"   ... and {len(recommendations) - 10} more recommendations")

        print(f"\n💡 Next Steps:")
        print(
            f"   1. Review recommendations in: recommendations/recommendations_{datetime.now().strftime('%Y-%m-%d')}.csv")
        print(f"   2. Set up Alpaca API for automated trading")
        print(f"   3. Run system daily for fresh recommendations")

    def _save_workflow_result(self, result: Dict):
        """Save complete workflow result"""

        results_dir = Path("results/complete_workflow")
        results_dir.mkdir(parents=True, exist_ok=True)

        result_file = results_dir / f"workflow_{result['workflow_id']}.json"

        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)

        self.logger.info(f"💾 Workflow result saved: {result_file}")

    def schedule_complete_system(self):
        """Schedule the complete system to run automatically"""

        self.logger.info("📅 Scheduling complete trading system...")

        # Schedule complete workflow daily
        schedule.every().day.at(self.config['data_collection_time']).do(
            self._scheduled_complete_workflow
        )

        # Schedule health checks
        schedule.every().day.at(self.config['health_check_time']).do(
            self._scheduled_health_check
        )

        # Schedule weekend data updates
        schedule.every().saturday.at(self.config['weekend_update_time']).do(
            self._scheduled_weekend_update
        )

        self.logger.info(f"📅 System scheduled:")
        self.logger.info(f"   • Complete Workflow: Daily at {self.config['data_collection_time']}")
        self.logger.info(f"   • Health Check: Daily at {self.config['health_check_time']}")
        self.logger.info(f"   • Weekend Update: Saturday at {self.config['weekend_update_time']}")

        # Run scheduler
        while True:
            try:
                schedule.run_pending()
                time.sleep(60)  # Check every minute

            except KeyboardInterrupt:
                self.logger.info("🛑 Scheduler stopped by user")
                break
            except Exception as e:
                self.logger.error(f"❌ Scheduler error: {e}")
                time.sleep(300)  # Wait 5 minutes before retrying

    def _scheduled_complete_workflow(self):
        """Scheduled complete workflow execution"""

        self.logger.info("⏰ Running scheduled complete workflow...")

        try:
            result = self.run_complete_workflow()

            if result['status'] == 'completed':
                summary = result['summary']
                self.logger.info(f"✅ Scheduled workflow successful: {summary['recommendations_count']} recommendations")
            else:
                self.logger.error(f"❌ Scheduled workflow failed: {result.get('error')}")

        except Exception as e:
            self.logger.error(f"❌ Scheduled workflow error: {e}")

    def _scheduled_health_check(self):
        """Scheduled system health check"""

        self.logger.info("🔍 Running scheduled health check...")

        try:
            health = self.data_collector.check_database_health()

            if health['overall_status'] == 'healthy':
                self.logger.info("✅ System health: All databases healthy")
            else:
                self.logger.warning(f"⚠️ System health issues detected: {len(health['issues'])} issues")
                for issue in health['issues']:
                    self.logger.warning(f"   • {issue}")

        except Exception as e:
            self.logger.error(f"❌ Health check error: {e}")

    def _scheduled_weekend_update(self):
        """Scheduled weekend update"""

        self.logger.info("📅 Running weekend data update...")

        try:
            result = self.data_collector.run_incremental_updates()

            if result['status'] == 'completed':
                self.logger.info(f"✅ Weekend update: {len(result.get('updated_timeframes', []))} databases updated")
            elif result['status'] == 'no_updates_needed':
                self.logger.info("✅ Weekend update: All data is fresh")
            else:
                self.logger.warning(f"⚠️ Weekend update issues")

        except Exception as e:
            self.logger.error(f"❌ Weekend update error: {e}")


def main():
    """Main function for complete multi-database trading system"""

    import argparse

    parser = argparse.ArgumentParser(description="Complete Multi-Database Trading System")
    parser.add_argument('--db-root', default='data/db', help='Root directory for database files')
    parser.add_argument('--ticker-file', default='filtered_us_stocks_over_1usd.csv', help='Ticker file')
    parser.add_argument('--verify', action='store_true', help='Verify system setup')
    parser.add_argument('--run-once', action='store_true', help='Run complete workflow once')
    parser.add_argument('--schedule', action='store_true', help='Run scheduled system')
    parser.add_argument('--data-only', action='store_true', help='Update databases only')
    parser.add_argument('--features-only', action='store_true', help='Generate features only')
    parser.add_argument('--ml-only', action='store_true', help='Run ML predictions only')

    args = parser.parse_args()

    try:
        # Initialize complete system
        system = CompleteMultiDBTradingSystem(args.db_root, args.ticker_file)

        if args.verify:
            # Verify system setup
            status = system.verify_system_setup()

            print(f"\n🔍 SYSTEM SETUP VERIFICATION")
            print(f"=" * 60)
            print(f"Overall Status: {status['overall_status'].upper()}")

            # Database status
            print(f"\n📚 Database Status:")
            for tf, info in status['components']['databases'].items():
                if info.get('status') == 'healthy':
                    print(
                        f"   ✅ {tf:<6}: {info['tickers']:>4} tickers | {info['records']:>8,} records | {info['size_mb']:>6.1f} MB")
                elif info.get('status') == 'missing':
                    print(f"   ❌ {tf:<6}: Database file missing")
                else:
                    print(f"   ⚠️ {tf:<6}: {info.get('status', 'unknown')}")

            # Other components
            ticker_status = status['components'].get('ticker_file', {})
            if ticker_status.get('status') == 'available':
                print(f"\n📋 Ticker File: ✅ {ticker_status.get('ticker_count', 0):,} tickers available")
            else:
                print(f"\n📋 Ticker File: ❌ {ticker_status.get('status', 'unknown')}")

            ml_status = status['components'].get('ml_model', {})
            if ml_status.get('status') == 'available':
                print(f"\n🤖 ML Model: ✅ Available (age: {ml_status.get('age_days', 0)} days)")
            else:
                print(f"\n🤖 ML Model: ❌ Needs training")

            cred_status = status['components'].get('trading_credentials', {})
            if cred_status.get('status') == 'available':
                print(f"\n💰 Trading: ✅ Alpaca credentials available")
            else:
                print(f"\n💰 Trading: ❌ Set ALPACA_API_KEY and ALPACA_SECRET_KEY")

            # Issues and recommendations
            if status['issues']:
                print(f"\n⚠️ Issues Found:")
                for issue in status['issues']:
                    print(f"   • {issue}")

            if status['recommendations']:
                print(f"\n💡 Recommendations:")
                for rec in status['recommendations']:
                    print(f"   • {rec}")

            # Setup guide
            if status['overall_status'] != 'healthy':
                print(f"\n🛠️ SETUP GUIDE:")
                print(f"1. Ensure all database files exist in {args.db_root}/")
                print(f"2. Run data collection: python multi_db_data_collector.py --run-once")
                print(f"3. Set Alpaca API credentials as environment variables")
                print(f"4. Run complete workflow: python complete_multi_db_system.py --run-once")

        elif args.data_only:
            # Update databases only
            print(f"📡 Updating all databases...")
            result = system.data_collector.run_full_data_collection()

            if result['status'] in ['completed', 'completed_with_errors']:
                stats = result['overall_statistics']
                print(f"✅ Database update completed!")
                print(f"   Success Rate: {stats['overall_success_rate']:.1f}%")
                print(f"   Records Updated: {stats['total_records_updated']:,}")
                print(f"   Duration: {result['total_duration_seconds']:.1f} seconds")
            else:
                print(f"❌ Database update failed: {result.get('error')}")

        elif args.features_only:
            # Generate features only
            print(f"🔧 Generating features from multi-database...")

            target_date = datetime.now().strftime('%Y-%m-%d')
            features = system.feature_generator.generate_features_for_all_tickers(
                target_date=target_date,
                lookback_days=system.config['lookback_days']
            )

            if not features.empty:
                output_file = f"data/features/features_{target_date}.csv"
                Path(output_file).parent.mkdir(exist_ok=True)
                features.to_csv(output_file, index=False)

                print(f"✅ Features generated!")
                print(f"   Tickers: {len(features):,}")
                print(f"   Features: {len(features.columns) - 2}")
                print(f"   Output: {output_file}")
            else:
                print(f"❌ No features generated!")

        elif args.ml_only:
            # Run ML predictions only
            print(f"🎯 Running ML predictions...")

            # Load latest features
            target_date = datetime.now().strftime('%Y-%m-%d')
            features_file = f"data/features/features_{target_date}.csv"

            if not Path(features_file).exists():
                print(f"❌ Features file not found: {features_file}")
                print(f"   Run --features-only first")
                return

            features = pd.read_csv(features_file)

            # Check if model is ready
            if not system._is_model_ready():
                print(f"🔬 Training ML model...")
                system._train_initial_model(features)

            # Generate predictions
            predictions = system.ml_model.predict_daily_rankings(features)
            recommendations = system.ml_model.get_top_recommendations(predictions)

            # Filter and save
            min_return = system.config['min_expected_return']
            recommendations = recommendations[
                recommendations['predicted_return'] > min_return
                ].head(system.config['max_recommendations'])

            if not recommendations.empty:
                output_file = f"recommendations/recommendations_{target_date}.csv"
                Path(output_file).parent.mkdir(exist_ok=True)
                recommendations.to_csv(output_file, index=False)

                print(f"✅ ML predictions completed!")
                print(f"   Qualified Recommendations: {len(recommendations)}")
                print(f"   Average Expected Return: {recommendations['predicted_return'].mean():.2%}")
                print(f"   Output: {output_file}")

                # Show top 5
                print(f"\n🎯 Top 5 Picks:")
                for i, (_, rec) in enumerate(recommendations.head(5).iterrows(), 1):
                    print(
                        f"   {i}. {rec['ticker']:<6} | {rec['predicted_return']:>6.2%} | {rec.get('reasoning', '')[:40]}")
            else:
                print(f"❌ No qualified recommendations generated!")

        elif args.run_once:
            # Run complete workflow
            print(f"🚀 Running complete multi-database workflow...")
            result = system.run_complete_workflow()

            exit_code = 0 if result['status'] == 'completed' else 1
            sys.exit(exit_code)

        elif args.schedule:
            # Run scheduled system
            print(f"🚀 Starting scheduled multi-database trading system...")
            print(f"📅 Schedule:")
            print(f"   • Complete Workflow: Daily at {system.config['data_collection_time']}")
            print(f"   • Health Check: Daily at {system.config['health_check_time']}")
            print(f"   • Weekend Update: Saturday at {system.config['weekend_update_time']}")
            print(f"💡 Press Ctrl+C to stop")

            system.schedule_complete_system()

        else:
            # Show usage and current status
            print(f"📚 Complete Multi-Database Trading System")
            print(f"")
            print(f"Your Database Architecture:")
            for tf, db_file in system.expected_databases.items():
                exists = "✅" if db_file.exists() else "❌"
                print(f"  {exists} {tf:<6}: {db_file}")
            print(f"")
            print(f"Usage:")
            print(f"  --verify        Check system setup and database status")
            print(f"  --run-once      Run complete workflow once (data → features → ML → recommendations)")
            print(f"  --schedule      Run automated daily system")
            print(f"  --data-only     Update all databases only")
            print(f"  --features-only Generate features only")
            print(f"  --ml-only       Run ML predictions only")
            print(f"")
            print(f"Recommended Workflow:")
            print(f"  1. python complete_multi_db_system.py --verify")
            print(f"  2. python complete_multi_db_system.py --run-once")
            print(f"  3. python complete_multi_db_system.py --schedule")

    except KeyboardInterrupt:
        print(f"\n🛑 System stopped by user")
    except Exception as e:
        print(f"❌ System error: {e}")
        logging.error(f"Complete system error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()