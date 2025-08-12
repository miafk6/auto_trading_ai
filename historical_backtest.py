#!/usr/bin/env python3
"""
load_model_backtest.py - Load existing saved model and run historical backtesting

This script will:
1. Load your existing trained model
2. Generate predictions on historical data
3. Show you buy/sell signals with timestamps
4. Calculate performance metrics
5. Save results to files for analysis
"""

import pandas as pd
import numpy as np
import json
import logging
import joblib
from datetime import datetime
from pathlib import Path
import glob

# Import your modules
from models import FixedMultiTimeframeDataLoader, EnhancedMultiTimeframeMLPipeline, AdvancedTradingStrategy

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ExistingModelBacktester:
    """Load existing model and run backtesting"""

    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.ml_pipeline = None

    def find_latest_model(self) -> str:
        """Find the most recent saved model"""
        model_dir = Path("models")
        if not model_dir.exists():
            raise FileNotFoundError("Models directory not found")

        # Look for model bundles
        model_files = list(model_dir.glob("bundle_*_models.pkl"))

        if not model_files:
            raise FileNotFoundError("No saved model bundles found")

        # Get the most recent one
        latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
        base_path = str(latest_model).replace('_models.pkl', '')

        logger.info(f"Found latest model: {base_path}")
        return base_path

    def load_saved_model(self, model_path: str = None) -> bool:
        """Load a saved model bundle"""
        try:
            if model_path is None:
                model_path = self.find_latest_model()

            logger.info(f"Loading model from: {model_path}")

            # Create data loader
            data_loader = FixedMultiTimeframeDataLoader("./data/processed_features")

            # Create ML pipeline
            self.ml_pipeline = EnhancedMultiTimeframeMLPipeline(
                data_loader=data_loader,
                target_timeframe='1h'
            )

            # Load model components
            self.ml_pipeline.models = joblib.load(f"{model_path}_models.pkl")
            self.ml_pipeline.scalers = joblib.load(f"{model_path}_scalers.pkl")
            self.ml_pipeline.feature_selectors = joblib.load(f"{model_path}_selectors.pkl")
            self.ml_pipeline.feature_columns = joblib.load(f"{model_path}_features.pkl")

            # Load optional components
            try:
                self.ml_pipeline.selector_input_columns = joblib.load(f"{model_path}_selector_input_cols.pkl")
                self.ml_pipeline.feature_medians = joblib.load(f"{model_path}_feature_medians.pkl")
                logger.info("Loaded optional model components")
            except FileNotFoundError:
                logger.warning("Some optional model components not found, using defaults")
                self.ml_pipeline.selector_input_columns = {}
                self.ml_pipeline.feature_medians = {}

            # Load metadata
            try:
                with open(f"{model_path}_metadata.json", 'r') as f:
                    metadata = json.load(f)
                self.ml_pipeline.label_columns = metadata.get('label_columns', {'1h': 'label_1h'})
                self.ml_pipeline.class_mapping = metadata.get('class_mapping', {})
                self.ml_pipeline.target_timeframe = metadata.get('target_timeframe', '1h')
                logger.info("Loaded model metadata")
            except FileNotFoundError:
                logger.warning("Model metadata not found, using defaults")
                self.ml_pipeline.label_columns = {'1h': 'label_1h'}
                self.ml_pipeline.class_mapping = {}

            # Validate loaded model
            model_count = sum(len(models) for models in self.ml_pipeline.models.values())
            logger.info(f"Successfully loaded {model_count} models")
            logger.info(f"Feature columns: {len(self.ml_pipeline.feature_columns)}")
            logger.info(f"Target timeframe: {self.ml_pipeline.target_timeframe}")

            return True

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    def load_historical_data(self, tickers: list = None, max_tickers: int = 20) -> pd.DataFrame:
        """Load historical data for backtesting"""
        try:
            logger.info("Loading historical data...")

            data_loader = FixedMultiTimeframeDataLoader("./data/processed_features")

            historical_data = data_loader.create_combined_dataset(
                target_timeframe='1h',
                feature_timeframes=('1h',),  # Simplified for stability
                sample_tickers=tickers,
                max_tickers=max_tickers
            )

            if historical_data.empty:
                logger.error("No historical data loaded!")
                return pd.DataFrame()

            logger.info(f"Loaded {len(historical_data)} rows of historical data")
            logger.info(f"Date range: {historical_data['timestamp'].min()} to {historical_data['timestamp'].max()}")
            logger.info(f"Unique tickers: {historical_data['ticker'].nunique()}")

            return historical_data

        except Exception as e:
            logger.error(f"Error loading historical data: {e}")
            return pd.DataFrame()

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals using the loaded model"""
        try:
            if self.ml_pipeline is None:
                logger.error("No model loaded!")
                return pd.DataFrame()

            strategy = AdvancedTradingStrategy(self.ml_pipeline)

            signals_list = []
            unique_tickers = data['ticker'].unique()

            logger.info(f"Generating signals for {len(unique_tickers)} tickers...")

            for ticker in unique_tickers:
                ticker_data = data[data['ticker'] == ticker].sort_values('timestamp')

                if len(ticker_data) < 10:
                    continue

                try:
                    # Process in smaller chunks to avoid memory issues
                    chunk_size = 50
                    for i in range(0, len(ticker_data), chunk_size):
                        chunk = ticker_data.iloc[i:i + chunk_size]

                        if len(chunk) < 5:  # Skip very small chunks
                            continue

                        # Generate signals
                        signals = strategy.generate_composite_signals(chunk)

                        if '1h' in signals and len(signals['1h']['predictions']) > 0:
                            predictions = signals['1h']['predictions']
                            confidences = signals['1h']['confidence']

                            # Convert predictions to signals
                            for j, (pred, conf) in enumerate(zip(predictions, confidences)):
                                if j < len(chunk):
                                    row = chunk.iloc[j]

                                    # Handle different prediction formats
                                    if isinstance(pred, (np.integer, int)):
                                        pred = int(pred)

                                    # Map predictions to actions
                                    if pred in [0, 1, 2, 3, 4]:  # 5-class system
                                        if pred <= 1:
                                            action, signal_val = 'SELL', -1
                                        elif pred >= 3:
                                            action, signal_val = 'BUY', 1
                                        else:
                                            action, signal_val = 'HOLD', 0
                                    elif pred in [-1, 0, 1]:  # 3-class system
                                        signal_val = pred
                                        action = {-1: 'SELL', 0: 'HOLD', 1: 'BUY'}[pred]
                                    else:
                                        action, signal_val = 'HOLD', 0

                                    # Find price
                                    price = 0
                                    for price_col in ['close', 'price', 'Close', 'Price', 'adj_close']:
                                        if price_col in row.index and pd.notna(row[price_col]):
                                            price = float(row[price_col])
                                            break

                                    if price > 0:
                                        signals_list.append({
                                            'timestamp': row['timestamp'],
                                            'ticker': ticker,
                                            'signal': signal_val,
                                            'confidence': float(conf),
                                            'action': action,
                                            'price': price
                                        })

                except Exception as e:
                    logger.warning(f"Error generating signals for {ticker}: {e}")
                    continue

            if not signals_list:
                logger.error("No signals generated!")
                return pd.DataFrame()

            signals_df = pd.DataFrame(signals_list)
            signals_df['timestamp'] = pd.to_datetime(signals_df['timestamp'])
            signals_df = signals_df.sort_values(['timestamp', 'ticker'])

            # Log signal distribution
            signal_dist = signals_df['action'].value_counts()
            logger.info(f"Generated {len(signals_df)} total signals")
            logger.info(f"Signal distribution: {signal_dist.to_dict()}")

            return signals_df

        except Exception as e:
            logger.error(f"Error generating signals: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return pd.DataFrame()

    def run_backtest(self, signals_df: pd.DataFrame) -> dict:
        """Run simple backtesting simulation"""
        if signals_df.empty:
            return {}

        try:
            # Filter out invalid data
            signals_df = signals_df[signals_df['price'] > 0].copy()

            if signals_df.empty:
                logger.warning("No signals with valid prices")
                return {}

            # Simple backtesting
            portfolio_value = 10000
            positions = {}
            trades = []

            for _, signal in signals_df.iterrows():
                ticker = signal['ticker']
                action = signal['action']
                price = signal['price']
                timestamp = signal['timestamp']
                confidence = signal['confidence']

                # Only trade on medium+ confidence signals
                if confidence < 0.5:
                    continue

                if action == 'BUY' and ticker not in positions and portfolio_value > 200:
                    # Enter position
                    position_size = min(1000, portfolio_value * 0.2)  # Max 20% per position
                    shares = position_size / price
                    positions[ticker] = {
                        'shares': shares,
                        'entry_price': price,
                        'entry_time': timestamp
                    }
                    portfolio_value -= position_size

                    trades.append({
                        'timestamp': timestamp,
                        'ticker': ticker,
                        'action': 'BUY',
                        'price': price,
                        'shares': shares,
                        'value': position_size,
                        'confidence': confidence
                    })

                elif action == 'SELL' and ticker in positions:
                    # Exit position
                    position = positions[ticker]
                    sell_value = position['shares'] * price
                    portfolio_value += sell_value

                    # Calculate P&L
                    entry_value = position['shares'] * position['entry_price']
                    pnl = sell_value - entry_value
                    pnl_pct = (pnl / entry_value) * 100

                    trades.append({
                        'timestamp': timestamp,
                        'ticker': ticker,
                        'action': 'SELL',
                        'price': price,
                        'shares': position['shares'],
                        'value': sell_value,
                        'confidence': confidence,
                        'pnl': pnl,
                        'pnl_pct': pnl_pct,
                        'hold_days': (timestamp - position['entry_time']).days
                    })

                    del positions[ticker]

            # Calculate final results
            final_value = portfolio_value + sum(pos['shares'] * signals_df['price'].iloc[-1]
                                                for pos in positions.values())

            completed_trades = [t for t in trades if 'pnl' in t]
            winning_trades = [t for t in completed_trades if t['pnl'] > 0]

            results = {
                'initial_value': 10000,
                'final_value': final_value,
                'total_return_pct': (final_value - 10000) / 10000 * 100,
                'total_trades': len(completed_trades),
                'winning_trades': len(winning_trades),
                'win_rate': len(winning_trades) / len(completed_trades) * 100 if completed_trades else 0,
                'avg_trade_pnl': np.mean([t['pnl'] for t in completed_trades]) if completed_trades else 0,
                'trades': trades
            }

            return results

        except Exception as e:
            logger.error(f"Error in backtesting: {e}")
            return {}

    def save_results(self, signals_df: pd.DataFrame, backtest_results: dict):
        """Save results to files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = Path(f"existing_model_backtest_{timestamp}")
        results_dir.mkdir(exist_ok=True)

        try:
            # Save signals
            if not signals_df.empty:
                signals_df.to_csv(results_dir / "signals.csv", index=False)
                logger.info(f"Signals saved to {results_dir}/signals.csv")

            # Save trades
            if backtest_results and backtest_results.get('trades'):
                trades_df = pd.DataFrame(backtest_results['trades'])
                trades_df.to_csv(results_dir / "trades.csv", index=False)
                logger.info(f"Trades saved to {results_dir}/trades.csv")

            # Save performance summary
            if backtest_results:
                summary = {k: v for k, v in backtest_results.items() if k != 'trades'}
                with open(results_dir / "performance.json", 'w') as f:
                    json.dump(summary, f, indent=2, default=str)
                logger.info(f"Performance saved to {results_dir}/performance.json")

            logger.info(f"All results saved to {results_dir}/")
            return results_dir

        except Exception as e:
            logger.error(f"Error saving results: {e}")
            return None

    def run_full_analysis(self, model_path: str = None, tickers: list = None, max_tickers: int = 10):
        """Run complete analysis using existing model"""

        print("=" * 60)
        print("EXISTING MODEL BACKTESTING")
        print("=" * 60)

        # Step 1: Load model
        print("Step 1: Loading saved model...")
        if not self.load_saved_model(model_path):
            print("❌ Failed to load model!")
            return None

        # Step 2: Load historical data
        print("Step 2: Loading historical data...")
        historical_data = self.load_historical_data(tickers, max_tickers)
        if historical_data.empty:
            print("❌ No historical data loaded!")
            return None

        # Step 3: Generate signals
        print("Step 3: Generating trading signals...")
        signals_df = self.generate_signals(historical_data)
        if signals_df.empty:
            print("❌ No signals generated!")
            return None

        # Step 4: Run backtest
        print("Step 4: Running backtest simulation...")
        backtest_results = self.run_backtest(signals_df)

        # Step 5: Save results
        print("Step 5: Saving results...")
        results_dir = self.save_results(signals_df, backtest_results)

        # Print summary
        print("\n" + "=" * 60)
        print("BACKTEST RESULTS SUMMARY")
        print("=" * 60)

        print(f"Total signals generated: {len(signals_df):,}")

        if not signals_df.empty:
            signal_dist = signals_df['action'].value_counts()
            for action, count in signal_dist.items():
                print(f"  {action}: {count:,}")

        if backtest_results:
            print(f"\nBacktest Performance:")
            print(f"  Initial Value: ${backtest_results['initial_value']:,.2f}")
            print(f"  Final Value: ${backtest_results['final_value']:,.2f}")
            print(f"  Total Return: {backtest_results['total_return_pct']:.2f}%")
            print(f"  Total Trades: {backtest_results['total_trades']}")
            print(f"  Win Rate: {backtest_results['win_rate']:.1f}%")
            print(f"  Avg Trade P&L: ${backtest_results['avg_trade_pnl']:.2f}")

        if results_dir:
            print(f"\n📁 Results saved to: {results_dir}/")
            print("  - signals.csv: All trading signals with timestamps")
            print("  - trades.csv: Executed trades with P&L")
            print("  - performance.json: Performance metrics")

        print("=" * 60)

        return {
            'signals': signals_df,
            'backtest': backtest_results,
            'results_dir': results_dir
        }


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description="Backtest using existing saved model")
    parser.add_argument("--model-path", help="Path to saved model (without extensions)")
    parser.add_argument("--tickers", nargs="+", help="Specific tickers to analyze")
    parser.add_argument("--max-tickers", type=int, default=10, help="Maximum number of tickers")

    args = parser.parse_args()

    backtester = ExistingModelBacktester()
    results = backtester.run_full_analysis(
        model_path=args.model_path,
        tickers=args.tickers,
        max_tickers=args.max_tickers
    )

    if results:
        print("\n✅ Backtesting completed successfully!")
    else:
        print("\n❌ Backtesting failed!")


if __name__ == "__main__":
    main()