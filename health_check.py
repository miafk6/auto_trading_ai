#!/usr/bin/env python3
"""
ML Trading System Health Check
=============================

This script performs comprehensive health checks on your ML trading system
to help diagnose issues with the dashboard, server, and Alpaca connection.

Usage:
    python health_check.py

Requirements:
    - requests
    - python-dotenv
"""

import os
import sys
import requests
import json
from pathlib import Path
from datetime import datetime
import time

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    print("⚠️  python-dotenv not installed. Install with: pip install python-dotenv")

# Configuration
SERVER_URL = os.getenv("BACKEND_URL", "http://localhost:5000")
TIMEOUT = 10


class HealthChecker:
    def __init__(self):
        self.results = []
        self.errors = []

    def log(self, message, status="INFO"):
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] {status}: {message}"
        print(formatted)
        self.results.append(formatted)

    def error(self, message):
        self.log(message, "ERROR")
        self.errors.append(message)

    def success(self, message):
        self.log(message, "SUCCESS")

    def warning(self, message):
        self.log(message, "WARNING")

    def test_environment_variables(self):
        """Check if required environment variables are set"""
        self.log("=" * 60)
        self.log("TESTING ENVIRONMENT VARIABLES")
        self.log("=" * 60)

        required_vars = [
            "ALPACA_KEY_ID",
            "ALPACA_SECRET_KEY"
        ]

        optional_vars = [
            "ALPACA_PAPER",
            "ML_MODEL_DIR",
            "SERVER_HOST",
            "SERVER_PORT",
            "BACKEND_URL",
            "TICKERS",
            "TIMEFRAMES"
        ]

        # Check required variables
        missing_required = []
        for var in required_vars:
            value = os.getenv(var)
            if value:
                # Don't log the actual secret values
                if "SECRET" in var or "KEY" in var:
                    self.success(f"{var}: ***[HIDDEN]*** (length: {len(value)})")
                else:
                    self.success(f"{var}: {value}")
            else:
                missing_required.append(var)
                self.error(f"{var}: NOT SET")

        # Check optional variables
        for var in optional_vars:
            value = os.getenv(var)
            if value:
                self.log(f"{var}: {value}")
            else:
                self.warning(f"{var}: Not set (using default)")

        if missing_required:
            self.error(f"Missing required environment variables: {', '.join(missing_required)}")
            self.error("Please create a .env file with your Alpaca credentials")
            return False

        return True

    def test_file_structure(self):
        """Check if required files and directories exist"""
        self.log("=" * 60)
        self.log("TESTING FILE STRUCTURE")
        self.log("=" * 60)

        # Check for main files
        required_files = [
            "server.py",
            "alpaca_live_bridge.py"
        ]

        optional_files = [
            "ml_dashboard.html",
            ".env",
            "requirements.txt",
            "models.py"
        ]

        for file_path in required_files:
            if Path(file_path).exists():
                self.success(f"Found: {file_path}")
            else:
                self.error(f"Missing: {file_path}")

        for file_path in optional_files:
            if Path(file_path).exists():
                self.success(f"Found: {file_path}")
            else:
                self.warning(f"Optional file missing: {file_path}")

        # Check model directory
        model_dir = Path(os.getenv("ML_MODEL_DIR", "models"))
        if model_dir.exists():
            model_files = list(model_dir.glob("*.pkl"))
            if model_files:
                self.success(f"Model directory exists with {len(model_files)} .pkl files")
                for model_file in model_files[:5]:  # Show first 5
                    self.log(f"  - {model_file.name}")
                if len(model_files) > 5:
                    self.log(f"  ... and {len(model_files) - 5} more files")
            else:
                self.warning("Model directory exists but no .pkl files found")
        else:
            self.error(f"Model directory not found: {model_dir}")

        # Check data directory
        data_dir = Path("data/processed_features")
        if data_dir.exists():
            self.success(f"Data directory exists: {data_dir}")
        else:
            self.warning(f"Data directory not found: {data_dir}")

    def test_server_connection(self):
        """Test connection to the ML server"""
        self.log("=" * 60)
        self.log("TESTING SERVER CONNECTION")
        self.log("=" * 60)

        try:
            # Test basic connection
            self.log(f"Connecting to: {SERVER_URL}")
            response = requests.get(f"{SERVER_URL}/api/health", timeout=TIMEOUT)

            if response.status_code == 200:
                self.success("Server is responding")
                health_data = response.json()
                self.log(f"Server status: {health_data.get('status', 'unknown')}")
                self.log(f"Uptime: {health_data.get('uptime_seconds', 0):.1f} seconds")

                services = health_data.get('services', {})
                for service, status in services.items():
                    if status:
                        self.success(f"Service {service}: OK")
                    else:
                        self.warning(f"Service {service}: NOT AVAILABLE")

            else:
                self.error(f"Server returned status code: {response.status_code}")
                return False

        except requests.exceptions.ConnectionError:
            self.error("Cannot connect to server. Is server.py running?")
            self.error(f"Try: python server.py")
            return False
        except requests.exceptions.Timeout:
            self.error("Server connection timed out")
            return False
        except Exception as e:
            self.error(f"Server connection error: {str(e)}")
            return False

        return True

    def test_api_endpoints(self):
        """Test various API endpoints"""
        self.log("=" * 60)
        self.log("TESTING API ENDPOINTS")
        self.log("=" * 60)

        endpoints = [
            ("/api/status", "Server status"),
            ("/api/models", "Model information"),
            ("/api/trained-tickers?timeframe=15m", "Available tickers"),
            ("/api/alpaca/account", "Alpaca account"),
        ]

        for endpoint, description in endpoints:
            try:
                self.log(f"Testing {description}...")
                response = requests.get(f"{SERVER_URL}{endpoint}", timeout=TIMEOUT)

                if response.status_code == 200:
                    data = response.json()
                    self.success(f"{description}: OK")

                    # Log specific information
                    if "status" in endpoint:
                        timeframes = data.get('loaded_timeframes', [])
                        if timeframes:
                            self.log(f"  Loaded timeframes: {', '.join(timeframes)}")
                        else:
                            self.warning("  No timeframes loaded")

                    elif "models" in endpoint:
                        timeframes = data.get('timeframes', {})
                        if timeframes:
                            self.log(f"  Model timeframes: {', '.join(timeframes.keys())}")
                        else:
                            self.warning("  No models available")

                    elif "tickers" in endpoint:
                        tickers = data.get('tickers', [])
                        if tickers:
                            self.log(f"  Found {len(tickers)} tickers: {', '.join(tickers[:5])}")
                            if len(tickers) > 5:
                                self.log(f"    ... and {len(tickers) - 5} more")
                        else:
                            self.warning("  No tickers available")

                    elif "alpaca" in endpoint:
                        if data.get('error'):
                            self.warning(f"  Alpaca error: {data['error']}")
                        else:
                            status = data.get('status', 'unknown')
                            equity = data.get('equity', 0)
                            paper = data.get('paper_trading', True)
                            self.log(f"  Account status: {status}")
                            self.log(f"  Equity: ${float(equity):,.2f}")
                            self.log(f"  Paper trading: {paper}")

                else:
                    self.warning(f"{description}: HTTP {response.status_code}")

            except Exception as e:
                self.error(f"{description}: {str(e)}")

    def test_chart_data(self):
        """Test chart data retrieval"""
        self.log("=" * 60)
        self.log("TESTING CHART DATA")
        self.log("=" * 60)

        try:
            # First get available tickers
            response = requests.get(f"{SERVER_URL}/api/trained-tickers?timeframe=15m", timeout=TIMEOUT)
            if response.status_code != 200:
                self.error("Cannot get tickers for chart test")
                return

            tickers_data = response.json()
            tickers = tickers_data.get('tickers', [])

            if not tickers:
                self.error("No tickers available for chart test")
                return

            # Test chart data for first ticker
            test_ticker = tickers[0]
            self.log(f"Testing chart data for {test_ticker}...")

            response = requests.get(
                f"{SERVER_URL}/api/chart-data-trained/{test_ticker}?timeframe=15m&days=7",
                timeout=TIMEOUT
            )

            if response.status_code == 200:
                chart_data = response.json()
                price_data = chart_data.get('priceData', [])
                signal_data = chart_data.get('signalData', [])

                if price_data:
                    self.success(f"Chart data retrieved: {len(price_data)} price bars")
                    self.log(f"  Signals: {len(signal_data)} trading signals")

                    # Validate data structure
                    first_bar = price_data[0]
                    required_fields = ['time', 'open', 'high', 'low', 'close']
                    missing_fields = [field for field in required_fields if field not in first_bar]

                    if missing_fields:
                        self.error(f"Price data missing fields: {', '.join(missing_fields)}")
                    else:
                        self.success("Price data structure is valid")

                else:
                    self.error("No price data returned")
            else:
                self.error(f"Chart data request failed: HTTP {response.status_code}")

        except Exception as e:
            self.error(f"Chart data test error: {str(e)}")

    def test_dependencies(self):
        """Test if required Python packages are installed"""
        self.log("=" * 60)
        self.log("TESTING PYTHON DEPENDENCIES")
        self.log("=" * 60)

        required_packages = [
            'flask',
            'numpy',
            'pandas',
            'scikit-learn',
            'joblib',
            'requests',
            'python-dotenv'
        ]

        optional_packages = [
            'redis',
            'alpaca-py',
            'aiohttp'
        ]

        for package in required_packages:
            try:
                __import__(package.replace('-', '_'))
                self.success(f"Required package installed: {package}")
            except ImportError:
                self.error(f"Missing required package: {package}")

        for package in optional_packages:
            try:
                __import__(package.replace('-', '_'))
                self.success(f"Optional package installed: {package}")
            except ImportError:
                self.warning(f"Optional package not installed: {package}")

    def generate_report(self):
        """Generate a summary report"""
        self.log("=" * 60)
        self.log("HEALTH CHECK SUMMARY")
        self.log("=" * 60)

        total_checks = len(self.results)
        error_count = len(self.errors)

        if error_count == 0:
            self.success("🎉 ALL CHECKS PASSED!")
            self.success("Your ML trading system appears to be configured correctly.")
            self.log("You can now:")
            self.log("  1. Access the dashboard at: http://localhost:5000")
            self.log("  2. Start the Alpaca bridge: python alpaca_live_bridge.py")
            self.log("  3. Begin paper trading (ensure ALPACA_PAPER=true)")
        else:
            self.error(f"❌ {error_count} ISSUES FOUND")
            self.log("\nIssues to resolve:")
            for i, error in enumerate(self.errors, 1):
                self.log(f"  {i}. {error}")

            self.log("\nRecommended actions:")
            self.log("  1. Fix the errors listed above")
            self.log("  2. Check your .env file configuration")
            self.log("  3. Ensure all required files are present")
            self.log("  4. Verify your Alpaca API credentials")
            self.log("  5. Run this health check again")

        self.log(f"\nTotal checks performed: {total_checks}")
        self.log(f"Errors found: {error_count}")

        # Save report to file
        report_file = f"health_check_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        try:
            with open(report_file, 'w') as f:
                f.write('\n'.join(self.results))
            self.log(f"Report saved to: {report_file}")
        except Exception as e:
            self.warning(f"Could not save report: {e}")

    def run_all_checks(self):
        """Run all health checks"""
        print("🔍 ML Trading System Health Check")
        print("=" * 60)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Server URL: {SERVER_URL}")
        print("=" * 60)

        # Run all tests
        self.test_dependencies()
        env_ok = self.test_environment_variables()
        self.test_file_structure()

        if env_ok:
            server_ok = self.test_server_connection()
            if server_ok:
                self.test_api_endpoints()
                self.test_chart_data()
            else:
                self.warning("Skipping API tests due to server connection failure")
        else:
            self.warning("Skipping server tests due to missing environment variables")

        self.generate_report()


def main():
    """Main entry point"""
    if len(sys.argv) > 1 and sys.argv[1] in ['--help', '-h']:
        print(__doc__)
        return

    checker = HealthChecker()
    try:
        checker.run_all_checks()
    except KeyboardInterrupt:
        print("\n\n⚠️  Health check interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Health check failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()