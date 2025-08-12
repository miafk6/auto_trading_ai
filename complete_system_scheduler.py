#!/usr/bin/env python3
"""
Complete System Scheduler
- Orchestrates data collection AND trading pipeline
- Ensures database is updated before ML predictions
- Handles the complete end-to-end workflow
- Runs as a service with proper scheduling
"""

import sys
import logging
import schedule
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict
import json

# Import all system components
from automated_data_collector import AutomatedDataCollector
from main_trading_pipeline import TradingPipelineOrchestrator


class CompleteSystemScheduler:
    """Complete system that handles both data collection and trading"""

    def __init__(self,
                 db_path: str = "data/trading_data.db",
                 ticker_file: str = "filtered_us_stocks_over_1usd.csv",
                 config_file: str = "config/trading_config.json"):

        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.data_collector = AutomatedDataCollector(db_path, ticker_file)
        self.trading_orchestrator = TradingPipelineOrchestrator(config_file)

        # System configuration
        self.schedule_config = {
            'data_collection_time': '17:00',  # 5:00 PM - After market close
            'trading_pipeline_time': '17:30',  # 5:30 PM - After data collection
            'quality_check_time': '08:00',  # 8:00 AM - Before market open
            'weekend_update_time': '10:00',  # 10:00 AM Saturday
            'timezone': 'US/Eastern'
        }

        self.logger.info("🎯 Complete System Scheduler initialized")

    def _setup_logging(self):
        """Setup system-wide logging"""

        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        from logging.handlers import RotatingFileHandler

        # Main system log
        system_handler = RotatingFileHandler(
            log_dir / "complete_system.log",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5
        )
        system_handler.setLevel(logging.INFO)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        system_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(system_handler)
        root_logger.addHandler(console_handler)

    def run_complete_daily_workflow(self) -> Dict:
        """Run the complete daily workflow: data collection + trading pipeline"""

        workflow_start = datetime.now()
        self.logger.info("🚀 Starting complete daily workflow...")

        workflow_result = {
            'workflow_id': workflow_start.strftime('%Y%m%d_%H%M%S'),
            'start_time': workflow_start.isoformat(),
            'steps': {},
            'status': 'running'
        }

        try:
            # Step 1: Data Collection
            self.logger.info("📡 Step 1: Collecting fresh market data...")

            data_result = self.data_collector.run_daily_data_collection()
            workflow_result['steps']['data_collection'] = data_result

            if data_result['status'] != 'completed':
                raise Exception(f"Data collection failed: {data_result.get('error', 'Unknown error')}")

            success_rate = data_result['statistics']['success_rate']
            self.logger.info(f"✅ Data collection completed with {success_rate:.1f}% success rate")

            # Check if we have enough fresh data to proceed
            if success_rate < 50:
                raise Exception(f"Data collection success rate too low: {success_rate:.1f}%")

            # Step 2: Wait a moment for database to settle
            self.logger.info("⏳ Waiting for database to settle...")
            time.sleep(30)  # 30 second pause

            # Step 3: Initialize trading pipeline components
            self.logger.info("🔧 Step 2: Initializing trading pipeline...")

            self.trading_orchestrator.initialize_components()
            workflow_result['steps']['pipeline_init'] = {'status': 'completed'}

            # Step 4: Run trading pipeline
            self.logger.info("🎯 Step 3: Running ML trading pipeline...")

            trading_result = self.trading_orchestrator.run_daily_pipeline()
            workflow_result['steps']['trading_pipeline'] = trading_result

            if trading_result['status'] != 'success':
                self.logger.warning(f"⚠️ Trading pipeline completed with issues: {trading_result.get('error', '')}")

            # Step 5: Generate consolidated report
            self.logger.info("📋 Step 4: Generating consolidated report...")

            consolidated_report = self._create_consolidated_report(workflow_result)
            workflow_result['steps']['consolidated_report'] = consolidated_report

            # Workflow success
            workflow_end = datetime.now()
            workflow_duration = (workflow_end - workflow_start).total_seconds()

            workflow_result.update({
                'status': 'completed',
                'end_time': workflow_end.isoformat(),
                'total_duration_seconds': workflow_duration,
                'summary': {
                    'data_success_rate': success_rate,
                    'recommendations_generated': trading_result.get('summary', {}).get('recommendations_count', 0),
                    'new_positions': trading_result.get('summary', {}).get('new_positions', 0),
                    'portfolio_value': trading_result.get('summary', {}).get('portfolio_value', 0)
                }
            })

            self.logger.info(f"✅ Complete workflow finished in {workflow_duration:.1f} seconds")

            # Send success notification
            self._send_workflow_notification(workflow_result)

        except Exception as e:
            workflow_end = datetime.now()
            workflow_duration = (workflow_end - workflow_start).total_seconds()

            error_msg = str(e)
            self.logger.error(f"❌ Workflow failed: {error_msg}")

            workflow_result.update({
                'status': 'failed',
                'end_time': workflow_end.isoformat(),
                'total_duration_seconds': workflow_duration,
                'error': error_msg
            })

            # Send error notification
            self._send_error_notification(workflow_result)

        # Save workflow result
        self._save_workflow_result(workflow_result)

        return workflow_result

    def _create_consolidated_report(self, workflow_result: Dict) -> Dict:
        """Create consolidated daily report"""

        try:
            today = datetime.now().strftime('%Y-%m-%d')

            # Combine data from all workflow steps
            data_stats = workflow_result.get('steps', {}).get('data_collection', {}).get('statistics', {})
            trading_summary = workflow_result.get('steps', {}).get('trading_pipeline', {}).get('summary', {})

            consolidated = {
                'date': today,
                'workflow_duration': workflow_result.get('total_duration_seconds', 0),
                'data_collection': {
                    'tickers_updated': data_stats.get('successful_tickers', 0),
                    'success_rate': data_stats.get('success_rate', 0),
                    'timeframe_updates': data_stats.get('total_timeframe_updates', 0)
                },
                'ml_predictions': {
                    'recommendations_generated': trading_summary.get('recommendations_count', 0),
                    'model_performance': 'healthy'  # Placeholder - could add model metrics
                },
                'trading_execution': {
                    'new_positions': trading_summary.get('new_positions', 0),
                    'portfolio_value': trading_summary.get('portfolio_value', 0),
                    'cash_utilization': trading_summary.get('portfolio_utilization', '0%')
                },
                'system_health': {
                    'overall_status': 'healthy' if workflow_result.get('status') == 'completed' else 'issues',
                    'data_freshness': 'current',
                    'model_status': 'active'
                }
            }

            # Save consolidated report
            reports_dir = Path("reports/consolidated")
            reports_dir.mkdir(parents=True, exist_ok=True)

            report_file = reports_dir / f"daily_report_{today}.json"
            with open(report_file, 'w') as f:
                json.dump(consolidated, f, indent=2, default=str)

            # Also save as CSV for easy reading
            summary_data = {
                'Date': [today],
                'Tickers_Updated': [consolidated['data_collection']['tickers_updated']],
                'Data_Success_Rate': [f"{consolidated['data_collection']['success_rate']:.1f}%"],
                'Recommendations': [consolidated['ml_predictions']['recommendations_generated']],
                'New_Positions': [consolidated['trading_execution']['new_positions']],
                'Portfolio_Value': [f"${consolidated['trading_execution']['portfolio_value']:,.2f}"],
                'Workflow_Duration': [f"{consolidated['workflow_duration']:.1f}s"]
            }

            summary_df = pd.DataFrame(summary_data)
            csv_file = reports_dir / f"daily_summary_{today}.csv"
            summary_df.to_csv(csv_file, index=False)

            return {'status': 'completed', 'report_file': str(report_file)}

        except Exception as e:
            self.logger.error(f"Error creating consolidated report: {e}")
            return {'status': 'failed', 'error': str(e)}

    def _send_workflow_notification(self, result: Dict):
        """Send workflow completion notification"""

        summary = result.get('summary', {})

        message = f"""
✅ Daily Trading Workflow Completed!

📊 Data Collection:
   • Success Rate: {summary.get('data_success_rate', 0):.1f}%
   • Tickers Updated: {result.get('steps', {}).get('data_collection', {}).get('statistics', {}).get('successful_tickers', 0)}

🎯 ML Recommendations:
   • Generated: {summary.get('recommendations_generated', 0)}
   • Top Pick Expected Return: {summary.get('top_expected_return', 'N/A')}

💰 Trading Execution:
   • New Positions: {summary.get('new_positions', 0)}
   • Portfolio Value: ${summary.get('portfolio_value', 0):,.2f}

⏱️ Total Duration: {result.get('total_duration_seconds', 0):.1f} seconds
        """

        print(message)
        self.logger.info("📬 Workflow notification sent")

    def _send_error_notification(self, result: Dict):
        """Send error notification"""

        message = f"""
❌ Daily Trading Workflow Failed!

Error: {result.get('error', 'Unknown error')}
Duration: {result.get('total_duration_seconds', 0):.1f} seconds
Time: {result.get('start_time', 'Unknown')}

Please check logs for details.
        """

        print(message)
        self.logger.error("📬 Error notification sent")

    def _save_workflow_result(self, result: Dict):
        """Save complete workflow result"""

        results_dir = Path("results/workflow")
        results_dir.mkdir(parents=True, exist_ok=True)

        result_file = results_dir / f"workflow_{result['workflow_id']}.json"

        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)

    def check_system_health(self) -> Dict:
        """Check overall system health"""

        health_report = {
            'timestamp': datetime.now().isoformat(),
            'overall_status': 'healthy',
            'components': {},
            'recommendations': []
        }

        try:
            # Check data freshness
            freshness = self.data_collector.get_data_freshness()
            stale_timeframes = [tf for tf, info in freshness.items() if info['is_stale']]

            health_report['components']['data_freshness'] = {
                'status': 'stale' if stale_timeframes else 'fresh',
                'stale_timeframes': stale_timeframes
            }

            if stale_timeframes:
                health_report['recommendations'].append(f"Update stale data for: {stale_timeframes}")

            # Check database size and content
            db_size = self.data_collector.db_path.stat().st_size / (1024 * 1024)  # MB
            health_report['components']['database'] = {
                'size_mb': round(db_size, 1),
                'status': 'healthy' if db_size > 10 else 'small'
            }

            # Check trading system status
            trading_status = self.trading_orchestrator.get_system_status()
            health_report['components']['trading_system'] = trading_status

            # Overall health determination
            if stale_timeframes or db_size < 10:
                health_report['overall_status'] = 'needs_attention'

            if trading_status['system_status'] != 'healthy':
                health_report['overall_status'] = 'degraded'

        except Exception as e:
            health_report['overall_status'] = 'error'
            health_report['error'] = str(e)

        return health_report

    def run_scheduled_system(self):
        """Run the complete system on schedule"""

        self.logger.info("🚀 Starting complete automated trading system...")

        # Schedule data collection (daily at 5:00 PM)
        schedule.every().day.at(self.schedule_config['data_collection_time']).do(
            self._scheduled_data_collection
        )

        # Schedule trading pipeline (daily at 5:30 PM)
        schedule.every().day.at(self.schedule_config['trading_pipeline_time']).do(
            self._scheduled_trading_pipeline
        )

        # Schedule health checks (daily at 8:00 AM)
        schedule.every().day.at(self.schedule_config['quality_check_time']).do(
            self._scheduled_health_check
        )

        # Schedule weekend data catch-up (Saturday at 10:00 AM)
        schedule.every().saturday.at(self.schedule_config['weekend_update_time']).do(
            self._scheduled_weekend_update
        )

        self.logger.info("📅 System scheduled:")
        self.logger.info(f"   • Data Collection: Daily at {self.schedule_config['data_collection_time']}")
        self.logger.info(f"   • Trading Pipeline: Daily at {self.schedule_config['trading_pipeline_time']}")
        self.logger.info(f"   • Health Check: Daily at {self.schedule_config['quality_check_time']}")
        self.logger.info(f"   • Weekend Update: Saturday at {self.schedule_config['weekend_update_time']}")

        # Run initial health check
        health = self.check_system_health()
        self.logger.info(f"📊 Initial system health: {health['overall_status']}")

        # Main scheduler loop
        while True:
            try:
                schedule.run_pending()
                time.sleep(60)  # Check every minute

            except KeyboardInterrupt:
                self.logger.info("🛑 System scheduler stopped by user")
                break
            except Exception as e:
                self.logger.error(f"❌ Scheduler error: {e}")
                time.sleep(300)  # Wait 5 minutes before retrying

    def _scheduled_data_collection(self):
        """Scheduled data collection job"""

        self.logger.info("📡 Running scheduled data collection...")

        try:
            result = self.data_collector.run_daily_data_collection()

            if result['status'] == 'completed':
                stats = result['statistics']
                self.logger.info(f"✅ Data collection successful: {stats['success_rate']:.1f}% success rate")
            else:
                self.logger.error(f"❌ Data collection failed: {result.get('error', 'Unknown')}")

        except Exception as e:
            self.logger.error(f"❌ Scheduled data collection error: {e}")

    def _scheduled_trading_pipeline(self):
        """Scheduled trading pipeline job"""

        self.logger.info("🎯 Running scheduled trading pipeline...")

        try:
            # Check if data is fresh enough
            freshness = self.data_collector.get_data_freshness()
            daily_age = freshness.get('1d', {}).get('age_hours', 999)

            if daily_age > 24:
                self.logger.warning(f"⚠️ Daily data is {daily_age:.1f} hours old. Running incremental update first...")
                self.data_collector.run_incremental_update()

            # Initialize and run trading pipeline
            self.trading_orchestrator.initialize_components()
            result = self.trading_orchestrator.run_daily_pipeline()

            if result['status'] == 'success':
                summary = result.get('summary', {})
                self.logger.info(
                    f"✅ Trading pipeline successful: {summary.get('recommendations_count', 0)} recommendations")
            else:
                self.logger.error(f"❌ Trading pipeline failed: {result.get('error', 'Unknown')}")

        except Exception as e:
            self.logger.error(f"❌ Scheduled trading pipeline error: {e}")

    def _scheduled_health_check(self):
        """Scheduled system health check"""

        self.logger.info("🔍 Running scheduled health check...")

        try:
            health = self.check_system_health()

            if health['overall_status'] == 'healthy':
                self.logger.info("✅ System health check: All systems healthy")
            else:
                self.logger.warning(f"⚠️ System health check: {health['overall_status']}")

                for rec in health.get('recommendations', []):
                    self.logger.warning(f"   • {rec}")

            # Run data quality check
            quality = self.data_collector.monitor_data_quality()

            if quality['overall_status'] != 'healthy':
                self.logger.warning(f"⚠️ Data quality issues detected")
                for issue in quality.get('issues', []):
                    self.logger.warning(f"   • {issue}")

        except Exception as e:
            self.logger.error(f"❌ Health check error: {e}")

    def _scheduled_weekend_update(self):
        """Scheduled weekend catch-up update"""

        self.logger.info("📅 Running weekend catch-up update...")

        try:
            result = self.data_collector.run_incremental_update()

            if result['status'] != 'no_update_needed':
                self.logger.info(f"✅ Weekend update completed: {result['status']}")
            else:
                self.logger.info("✅ No weekend update needed - data is fresh")

        except Exception as e:
            self.logger.error(f"❌ Weekend update error: {e}")

    def run_manual_workflow(self) -> Dict:
        """Run complete workflow manually (for testing)"""

        self.logger.info("🔧 Running manual workflow...")
        return self.run_complete_daily_workflow()


def main():
    """Main entry point for complete system"""

    import argparse

    parser = argparse.ArgumentParser(description="Complete Automated Trading System")
    parser.add_argument('--db-path', default='data/trading_data.db', help='Database path')
    parser.add_argument('--ticker-file', default='filtered_us_stocks_over_1usd.csv', help='Ticker file')
    parser.add_argument('--config', default='config/trading_config.json', help='Config file')
    parser.add_argument('--run-once', action='store_true', help='Run complete workflow once')
    parser.add_argument('--data-only', action='store_true', help='Run data collection only')
    parser.add_argument('--trading-only', action='store_true', help='Run trading pipeline only')
    parser.add_argument('--health-check', action='store_true', help='Run system health check')
    parser.add_argument('--schedule', action='store_true', help='Run scheduled system')

    args = parser.parse_args()

    try:
        # Initialize complete system
        system = CompleteSystemScheduler(args.db_path, args.ticker_file, args.config)

        if args.health_check:
            # Run health check
            health = system.check_system_health()
            print(f"\n🔍 System Health Report:")
            print(f"   Overall Status: {health['overall_status'].upper()}")

            for component, info in health.get('components', {}).items():
                if isinstance(info, dict):
                    status = info.get('status', 'unknown')
                    print(f"   {component}: {status}")
                else:
                    print(f"   {component}: {info}")

            if health.get('recommendations'):
                print(f"\n💡 Recommendations:")
                for rec in health['recommendations']:
                    print(f"   • {rec}")

        elif args.data_only:
            # Run data collection only
            print(f"📡 Running data collection...")
            result = system.data_collector.run_daily_data_collection()

            if result['status'] == 'completed':
                stats = result['statistics']
                print(f"✅ Data collection completed!")
                print(f"   Success Rate: {stats['success_rate']:.1f}%")
                print(f"   Tickers Updated: {stats['successful_tickers']}")
                print(f"   Duration: {result['duration_seconds']:.1f} seconds")
            else:
                print(f"❌ Data collection failed: {result.get('error')}")

        elif args.trading_only:
            # Run trading pipeline only
            print(f"🎯 Running trading pipeline...")
            system.trading_orchestrator.initialize_components()
            result = system.trading_orchestrator.run_daily_pipeline()

            if result['status'] == 'success':
                summary = result.get('summary', {})
                print(f"✅ Trading pipeline completed!")
                print(f"   Recommendations: {summary.get('recommendations_count', 0)}")
                print(f"   New Positions: {summary.get('new_positions', 0)}")
                print(f"   Portfolio Value: ${summary.get('portfolio_value', 0):,.2f}")
            else:
                print(f"❌ Trading pipeline failed: {result.get('error')}")

        elif args.run_once:
            # Run complete workflow once
            print(f"🚀 Running complete workflow...")
            result = system.run_manual_workflow()

            if result['status'] == 'completed':
                summary = result.get('summary', {})
                print(f"\n✅ Complete workflow finished!")
                print(f"   📊 Data Success Rate: {summary.get('data_success_rate', 0):.1f}%")
                print(f"   🎯 Recommendations: {summary.get('recommendations_generated', 0)}")
                print(f"   💰 New Positions: {summary.get('new_positions', 0)}")
                print(f"   💼 Portfolio Value: ${summary.get('portfolio_value', 0):,.2f}")
                print(f"   ⏱️  Total Duration: {result.get('total_duration_seconds', 0):.1f} seconds")
            else:
                print(f"❌ Workflow failed: {result.get('error')}")

        elif args.schedule:
            # Run scheduled system
            print(f"🚀 Starting complete automated trading system...")
            print(f"📅 Daily Schedule:")
            print(f"   • 5:00 PM: Data Collection")
            print(f"   • 5:30 PM: ML Pipeline & Trading")
            print(f"   • 8:00 AM: Health Check")
            print(f"   • Saturday 10:00 AM: Weekend Update")
            print(f"💡 Press Ctrl+C to stop")

            system.run_scheduled_system()

        else:
            # Show usage
            print(f"📖 Complete Automated Trading System")
            print(f"")
            print(f"Usage:")
            print(f"  --run-once      Run complete workflow once")
            print(f"  --data-only     Update database only")
            print(f"  --trading-only  Run ML predictions and trading only")
            print(f"  --health-check  Check system health")
            print(f"  --schedule      Run automated scheduler")
            print(f"")
            print(f"Examples:")
            print(f"  python complete_system_scheduler.py --run-once")
            print(f"  python complete_system_scheduler.py --schedule")

    except KeyboardInterrupt:
        print(f"\n🛑 System stopped by user")
    except Exception as e:
        print(f"❌ System error: {e}")
        logging.error(f"System error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()