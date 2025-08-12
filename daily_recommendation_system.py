#!/usr/bin/env python3
"""
Daily Stock Recommendation System
- Runs end-of-day to generate next day's top 20 recommendations
- Integrates feature generation and ML prediction
- Provides actionable trading signals with risk management
"""

import pandas as pd
import numpy as np
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
import logging
from typing import Dict, List, Optional
import yfinance as yf

# Import our custom modules
from multi_db_feature_generator2 import RobustFeatureGenerator
from ml_stock_ranking_model import StockRankingMLModel


class DailyRecommendationSystem:
    """Complete system for generating daily stock recommendations"""

    def __init__(self,
                 db_path: str,
                 model_dir: str = "models",
                 output_dir: str = "recommendations"):

        self.db_path = Path(db_path)
        self.model_dir = Path(model_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.feature_generator = RobustFeatureGenerator(str(self.db_path))
        self.ml_model = StockRankingMLModel(str(self.model_dir))

        # System configuration
        self.config = {
            'max_recommendations': 20,
            'min_prediction_threshold': 0.01,  # 1% minimum expected return
            'max_risk_per_position': 0.05,  # 5% max risk per trade
            'lookback_days': 252,  # 1 year of data
            'retrain_frequency_days': 30,  # Retrain every month
            'market_hours': {
                'start': '09:30',
                'end': '16:00',
                'timezone': 'US/Eastern'
            }
        }

        # Load or train model
        self._initialize_model()

    def _initialize_model(self):
        """Initialize or load the ML model"""

        try:
            # Try to load existing model
            self.ml_model.load_model()
            self.logger.info("Loaded existing ML model")

            # Check if model needs retraining
            if self._should_retrain_model():
                self.logger.info("Model needs retraining...")
                self._retrain_model()

        except FileNotFoundError:
            self.logger.info("No existing model found. Training new model...")
            self._train_initial_model()

    def _should_retrain_model(self) -> bool:
        """Check if model needs retraining based on age"""

        model_file = self.model_dir / "stock_ranking_model.joblib"
        if not model_file.exists():
            return True

        # Check file age
        model_age = datetime.now() - datetime.fromtimestamp(model_file.stat().st_mtime)
        return model_age.days >= self.config['retrain_frequency_days']

    def _train_initial_model(self):
        """Train initial model with historical data"""

        self.logger.info("Training initial model with historical data...")

        # Generate features for training (use last 2 years)
        end_date = datetime.now() - timedelta(days=1)  # Yesterday
        start_date = end_date - timedelta(days=730)  # 2 years back

        training_features = []

        # Generate features for multiple dates to get enough training data
        for i in range(0, 730, 30):  # Every 30 days
            date = start_date + timedelta(days=i)
            date_str = date.strftime('%Y-%m-%d')

            try:
                features = self.feature_generator.generate_features_for_all_tickers(
                    target_date=date_str,
                    lookback_days=self.config['lookback_days']
                )
                if not features.empty:
                    training_features.append(features)
                    self.logger.info(f"Generated features for {date_str}: {len(features)} stocks")
            except Exception as e:
                self.logger.warning(f"Failed to generate features for {date_str}: {e}")

        if not training_features:
            raise ValueError("Could not generate any training features!")

        # Combine all training features
        combined_features = pd.concat(training_features, ignore_index=True)
        self.logger.info(f"Total training samples: {len(combined_features)}")

        # Train model
        X, y = self.ml_model.prepare_training_data(combined_features)
        metrics = self.ml_model.train_model(X, y)

        # Save model
        self.ml_model.save_model()

        self.logger.info(f"Initial model training complete. Metrics: {metrics}")

    def _retrain_model(self):
        """Retrain model with recent data"""

        # Generate features for last month
        end_date = datetime.now() - timedelta(days=1)

        recent_features = self.feature_generator.generate_features_for_all_tickers(
            target_date=end_date.strftime('%Y-%m-%d'),
            lookback_days=self.config['lookback_days']
        )

        if not recent_features.empty:
            metrics = self.ml_model.retrain_with_new_data(recent_features)
            self.ml_model.save_model()
            self.logger.info(f"Model retrained. Metrics: {metrics}")

    def generate_daily_recommendations(self, target_date: str = None) -> Dict:
        """Generate daily recommendations for next trading day"""

        if target_date is None:
            target_date = datetime.now().strftime('%Y-%m-%d')

        self.logger.info(f"Generating recommendations for {target_date}")

        try:
            # Step 1: Generate features for all tickers
            features = self.feature_generator.generate_features_for_all_tickers(
                target_date=target_date,
                lookback_days=self.config['lookback_days']
            )

            if features.empty:
                raise ValueError("No features generated!")

            # Step 2: Get ML predictions
            predictions = self.ml_model.predict_daily_rankings(features)

            # Step 3: Get top recommendations
            recommendations = self.ml_model.get_top_recommendations(
                predictions,
                top_n=self.config['max_recommendations']
            )

            # Step 4: Add additional analysis
            recommendations = self._enhance_recommendations(recommendations, features, target_date)

            # Step 5: Apply final filters and risk management
            final_recommendations = self._apply_final_filters(recommendations)

            # Step 6: Create recommendation report
            report = self._create_recommendation_report(final_recommendations, target_date)

            # Step 7: Save recommendations
            self._save_recommendations(report, target_date)

            return report

        except Exception as e:
            self.logger.error(f"Error generating recommendations: {e}")
            return {'error': str(e), 'recommendations': []}

    def _enhance_recommendations(self, recommendations: pd.DataFrame,
                                 features: pd.DataFrame, target_date: str) -> pd.DataFrame:
        """Enhance recommendations with additional analysis"""

        enhanced = recommendations.copy()

        # Merge with features for additional info
        enhanced = enhanced.merge(
            features[['ticker', 'volume_ratio', 'volatility_20d', 'momentum_5d', 'rsi']],
            on='ticker',
            how='left'
        )

        # Add current price information
        enhanced = self._add_current_prices(enhanced)

        # Calculate position sizing
        enhanced = self._calculate_position_sizes(enhanced)

        # Add entry/exit levels
        enhanced = self._calculate_entry_exit_levels(enhanced)

        # Add sector information (if available)
        enhanced = self._add_sector_info(enhanced)

        return enhanced

    def _add_current_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add current price information using yfinance"""

        df = df.copy()
        df['current_price'] = np.nan
        df['price_change_pct'] = np.nan

        # Get current prices in batches
        tickers = df['ticker'].tolist()

        try:
            # Download current data
            current_data = yf.download(tickers, period='2d', interval='1d', progress=False)

            if not current_data.empty:
                for ticker in tickers:
                    try:
                        if len(tickers) == 1:
                            price_data = current_data
                        else:
                            price_data = current_data.xs(ticker, level=1, axis=1)

                        if len(price_data) >= 2:
                            current_price = price_data['Close'].iloc[-1]
                            prev_price = price_data['Close'].iloc[-2]
                            price_change = (current_price - prev_price) / prev_price

                            df.loc[df['ticker'] == ticker, 'current_price'] = current_price
                            df.loc[df['ticker'] == ticker, 'price_change_pct'] = price_change

                    except Exception as e:
                        self.logger.warning(f"Could not get price for {ticker}: {e}")

        except Exception as e:
            self.logger.warning(f"Error fetching current prices: {e}")

        return df

    def _calculate_position_sizes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate recommended position sizes based on volatility"""

        df = df.copy()

        # Base position size on volatility (risk parity approach)
        max_risk = self.config['max_risk_per_position']

        # Use ATR or volatility for position sizing
        volatility = df['volatility_20d'].fillna(0.02)  # Default 2% volatility

        # Position size = max_risk / (2 * volatility)  # 2x volatility as stop loss
        df['position_size_pct'] = np.clip(max_risk / (2 * volatility), 0.01, 0.1)  # 1-10%

        # Adjust based on prediction confidence
        if 'prediction_score' in df.columns:
            confidence_multiplier = df['prediction_score'] / df['prediction_score'].max()
            df['position_size_pct'] *= confidence_multiplier

        return df

    def _calculate_entry_exit_levels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate entry and exit levels for each recommendation"""

        df = df.copy()

        if 'current_price' in df.columns and 'volatility_20d' in df.columns:
            current_price = df['current_price'].fillna(100)  # Default price if missing
            volatility = df['volatility_20d'].fillna(0.02)

            # Entry level (slight pullback from current price)
            df['entry_price'] = current_price * 0.995  # 0.5% below current

            # Stop loss (2x daily volatility below entry)
            df['stop_loss'] = df['entry_price'] * (1 - 2 * volatility)

            # Take profit levels
            expected_return = df['predicted_return'].fillna(0.02)
            df['take_profit_1'] = df['entry_price'] * (1 + expected_return * 0.5)  # 50% of target
            df['take_profit_2'] = df['entry_price'] * (1 + expected_return)  # Full target

        return df

    def _add_sector_info(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add sector information (simplified version)"""

        df = df.copy()

        # Simple sector mapping based on ticker patterns (in real system, use proper sector data)
        sector_map = {
            'AAPL': 'Technology', 'MSFT': 'Technology', 'GOOGL': 'Technology', 'NVDA': 'Technology',
            'TSLA': 'Automotive', 'F': 'Automotive', 'GM': 'Automotive',
            'JPM': 'Financials', 'BAC': 'Financials', 'WFC': 'Financials',
            'JNJ': 'Healthcare', 'PFE': 'Healthcare', 'UNH': 'Healthcare'
        }

        df['sector'] = df['ticker'].map(sector_map).fillna('Other')

        return df

    def _apply_final_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply final filters for trade quality"""

        filtered = df.copy()

        # Remove stocks with insufficient data
        filtered = filtered[filtered['prediction_score'] > 0.1]

        # Remove stocks with extreme volatility
        if 'volatility_20d' in filtered.columns:
            filtered = filtered[filtered['volatility_20d'] < 0.15]  # Max 15% daily vol

        # Volume filter
        if 'volume_ratio' in filtered.columns:
            filtered = filtered[filtered['volume_ratio'] > 0.3]  # Minimum volume

        # Price filter (avoid penny stocks)
        if 'current_price' in filtered.columns:
            filtered = filtered[filtered['current_price'] > 5]

        # Diversification - limit per sector
        if 'sector' in filtered.columns:
            filtered = self._apply_sector_diversification(filtered)

        return filtered.head(self.config['max_recommendations'])

    def _apply_sector_diversification(self, df: pd.DataFrame, max_per_sector: int = 5) -> pd.DataFrame:
        """Apply sector diversification limits"""

        diversified = []

        for sector in df['sector'].unique():
            sector_stocks = df[df['sector'] == sector].head(max_per_sector)
            diversified.append(sector_stocks)

        result = pd.concat(diversified).sort_values('predicted_return', ascending=False)
        return result.head(self.config['max_recommendations'])

    def _create_recommendation_report(self, recommendations: pd.DataFrame, target_date: str) -> Dict:
        """Create comprehensive recommendation report"""

        if recommendations.empty:
            return {
                'date': target_date,
                'recommendations': [],
                'summary': {'total_recommendations': 0},
                'market_overview': {},
                'risk_metrics': {}
            }

        # Format recommendations
        recs_list = []
        for _, row in recommendations.iterrows():
            rec = {
                'ticker': row['ticker'],
                'predicted_return': f"{row['predicted_return']:.2%}",
                'confidence': f"{row.get('prediction_score', 0):.2f}",
                'reasoning': row.get('reasoning', ''),
                'risk_level': row.get('risk_level', 'Medium'),
                'sector': row.get('sector', 'Unknown'),
                'current_price': f"${row.get('current_price', 0):.2f}",
                'entry_price': f"${row.get('entry_price', 0):.2f}",
                'stop_loss': f"${row.get('stop_loss', 0):.2f}",
                'take_profit': f"${row.get('take_profit_1', 0):.2f}",
                'position_size': f"{row.get('position_size_pct', 0):.1%}",
                'rank': int(row.get('rank', 0))
            }
            recs_list.append(rec)

        # Summary statistics
        summary = {
            'total_recommendations': len(recommendations),
            'avg_predicted_return': f"{recommendations['predicted_return'].mean():.2%}",
            'sectors_covered': recommendations['sector'].nunique() if 'sector' in recommendations.columns else 0,
            'high_confidence_picks': len(recommendations[recommendations.get('prediction_score', 0) > 0.7]),
            'generated_at': datetime.now().isoformat()
        }

        # Risk metrics
        risk_metrics = {
            'portfolio_volatility': f"{recommendations.get('volatility_20d', pd.Series([0])).mean():.2%}",
            'max_single_position': f"{recommendations.get('position_size_pct', pd.Series([0])).max():.1%}",
            'total_portfolio_risk': f"{recommendations.get('position_size_pct', pd.Series([0])).sum():.1%}",
            'avg_stop_loss_distance': f"{((recommendations.get('entry_price', 0) - recommendations.get('stop_loss', 0)) / recommendations.get('entry_price', 1)).mean():.1%}"
        }

        # Market overview
        market_overview = {
            'bullish_signals': len(recommendations[recommendations['predicted_return'] > 0.03]),
            'moderate_signals': len(recommendations[(recommendations['predicted_return'] > 0.01) & (
                        recommendations['predicted_return'] <= 0.03)]),
            'sector_distribution': recommendations[
                'sector'].value_counts().to_dict() if 'sector' in recommendations.columns else {}
        }

        return {
            'date': target_date,
            'recommendations': recs_list,
            'summary': summary,
            'market_overview': market_overview,
            'risk_metrics': risk_metrics,
            'generated_at': datetime.now().isoformat()
        }

    def _save_recommendations(self, report: Dict, target_date: str):
        """Save recommendations to file"""

        # Save JSON report
        json_file = self.output_dir / f"recommendations_{target_date}.json"
        with open(json_file, 'w') as f:
            json.dump(report, f, indent=2)

        # Save CSV for easy reading
        if report['recommendations']:
            df = pd.DataFrame(report['recommendations'])
            csv_file = self.output_dir / f"recommendations_{target_date}.csv"
            df.to_csv(csv_file, index=False)

        self.logger.info(f"Recommendations saved to {json_file} and CSV")

    def get_latest_recommendations(self) -> Dict:
        """Get the most recent recommendations"""

        # Find latest recommendation file
        json_files = list(self.output_dir.glob("recommendations_*.json"))
        if not json_files:
            return {'error': 'No recommendations found'}

        latest_file = max(json_files, key=lambda x: x.stat().st_mtime)

        with open(latest_file, 'r') as f:
            return json.load(f)

    def run_daily_pipeline(self, target_date: str = None) -> Dict:
        """Run the complete daily recommendation pipeline"""

        self.logger.info("Starting daily recommendation pipeline...")

        start_time = datetime.now()

        try:
            # Generate recommendations
            report = self.generate_daily_recommendations(target_date)

            # Log pipeline results
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            pipeline_stats = {
                'status': 'success',
                'duration_seconds': duration,
                'recommendations_generated': len(report.get('recommendations', [])),
                'target_date': target_date or datetime.now().strftime('%Y-%m-%d')
            }

            self.logger.info(f"Pipeline completed successfully in {duration:.1f} seconds")
            self.logger.info(f"Generated {pipeline_stats['recommendations_generated']} recommendations")

            # Add pipeline stats to report
            report['pipeline_stats'] = pipeline_stats

            return report

        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            return {
                'status': 'failed',
                'error': str(e),
                'recommendations': []
            }

    def backtest_recommendations(self, start_date: str, end_date: str, days_forward: int = 1) -> pd.DataFrame:
        """Backtest the recommendation system"""

        self.logger.info(f"Backtesting from {start_date} to {end_date}")

        backtest_results = []
        current_date = datetime.strptime(start_date, '%Y-%m-%d')
        end_date_dt = datetime.strptime(end_date, '%Y-%m-%d')

        while current_date <= end_date_dt:
            date_str = current_date.strftime('%Y-%m-%d')

            try:
                # Generate recommendations for this date
                report = self.generate_daily_recommendations(date_str)
                recommendations = report.get('recommendations', [])

                if recommendations:
                    # Calculate actual returns
                    for rec in recommendations[:10]:  # Top 10 only for speed
                        ticker = rec['ticker']

                        # Get actual return
                        actual_return = self._get_actual_return(ticker, date_str, days_forward)

                        backtest_results.append({
                            'date': date_str,
                            'ticker': ticker,
                            'predicted_return': float(rec['predicted_return'].strip('%')) / 100,
                            'actual_return': actual_return,
                            'rank': rec['rank']
                        })

            except Exception as e:
                self.logger.warning(f"Backtest failed for {date_str}: {e}")

            # Move to next week (for speed)
            current_date += timedelta(days=7)

        if backtest_results:
            results_df = pd.DataFrame(backtest_results)
            results_df['prediction_error'] = results_df['actual_return'] - results_df['predicted_return']
            results_df['hit_rate'] = (results_df['actual_return'] > 0).astype(int)

            return results_df

        return pd.DataFrame()

    def _get_actual_return(self, ticker: str, date: str, days_forward: int) -> float:
        """Get actual return for backtesting"""

        try:
            start_date = datetime.strptime(date, '%Y-%m-%d')
            end_date = start_date + timedelta(days=days_forward + 5)  # Buffer for weekends

            data = yf.download(ticker,
                               start=start_date.strftime('%Y-%m-%d'),
                               end=end_date.strftime('%Y-%m-%d'),
                               progress=False)

            if len(data) >= 2:
                start_price = data['Close'].iloc[0]
                end_price = data['Close'].iloc[min(days_forward, len(data) - 1)]
                return (end_price - start_price) / start_price

        except Exception:
            pass

        return 0.0  # Default if unable to calculate


def main():
    """Main function to run daily recommendations"""

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/daily_recommendations.log'),
            logging.StreamHandler()
        ]
    )

    # Initialize system
    db_path = "data/trading_data.db"  # Adjust path as needed
    system = DailyRecommendationSystem(db_path)

    # Run daily pipeline
    report = system.run_daily_pipeline()

    if report.get('status') == 'success':
        print(f"\n✅ Daily recommendations generated successfully!")
        print(f"📊 {len(report.get('recommendations', []))} stocks recommended")
        print(f"⏱️  Pipeline completed in {report['pipeline_stats']['duration_seconds']:.1f} seconds")

        # Display top 5 recommendations
        recommendations = report.get('recommendations', [])
        if recommendations:
            print(f"\n🎯 Top 5 Recommendations:")
            print("-" * 80)
            for i, rec in enumerate(recommendations[:5], 1):
                print(
                    f"{i}. {rec['ticker']:6} | {rec['predicted_return']:>6} | {rec['confidence']:>4} | {rec['reasoning']}")

        # Display summary
        summary = report.get('summary', {})
        print(f"\n📈 Summary:")
        print(f"   Average predicted return: {summary.get('avg_predicted_return', 'N/A')}")
        print(f"   Sectors covered: {summary.get('sectors_covered', 0)}")
        print(f"   High confidence picks: {summary.get('high_confidence_picks', 0)}")

    else:
        print(f"❌ Pipeline failed: {report.get('error', 'Unknown error')}")


if __name__ == "__main__":
    main()