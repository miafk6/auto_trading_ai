# Create new file: market_scanner.py
"""
market_scanner.py - Real-time market scanning for buy opportunities
"""

import pandas as pd
import numpy as np
import asyncio
import aiohttp
import time
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
import logging
from typing import List, Dict, Optional
import yfinance as yf
from models import AdvancedTradingStrategy
import json

logger = logging.getLogger(__name__)


class RealTimeMarketScanner:
    """Continuously scan market for buy opportunities"""

    def __init__(self, ml_pipeline, config):
        self.ml_pipeline = ml_pipeline
        self.strategy = AdvancedTradingStrategy(ml_pipeline)
        self.config = config

        # Ticker universes to scan
        self.ticker_universes = {
            'sp500': self._get_sp500_tickers(),
            'nasdaq100': self._get_nasdaq100_tickers(),
            'russell2000': self._get_russell2000_sample(),
            'trending': self._get_trending_tickers(),
            'high_volume': [],  # Will be populated dynamically
            'breakout_candidates': []  # Will be populated by screener
        }

        # Scanning results
        self.current_opportunities = {}
        self.scan_history = []
        self.last_scan_time = None

        # Performance tracking
        self.scan_stats = {
            'total_scans': 0,
            'opportunities_found': 0,
            'avg_scan_time': 0,
            'success_rate': 0
        }

    def _get_sp500_tickers(self) -> List[str]:
        """Get S&P 500 ticker list"""
        # You can fetch this dynamically or use a static list
        return [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'TSLA', 'META', 'BRK-B',
            'UNH', 'JNJ', 'JPM', 'V', 'PG', 'XOM', 'HD', 'CVX', 'MA', 'BAC',
            'ABBV', 'PFE', 'AVGO', 'KO', 'LLY', 'PEP', 'TMO', 'COST', 'WMT',
            'MRK', 'DIS', 'ACN', 'ABT', 'VZ', 'ADBE', 'NFLX', 'CRM', 'CMCSA',
            'DHR', 'NKE', 'TXN', 'NEE', 'BMY', 'QCOM', 'PM', 'RTX', 'UPS',
            'T', 'LOW', 'SPGI', 'INTC', 'HON', 'UNP', 'IBM', 'GS', 'SBUX'
        ]

    def _get_nasdaq100_tickers(self) -> List[str]:
        """Get NASDAQ 100 ticker list"""
        return [
            'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'NVDA', 'TSLA', 'META',
            'AVGO', 'PEP', 'COST', 'ASML', 'AZN', 'TMUS', 'NFLX', 'ADBE',
            'TXN', 'QCOM', 'CMCSA', 'HON', 'AMD', 'INTU', 'AMGN', 'ISRG',
            'BKNG', 'MDLZ', 'GILD', 'ADI', 'VRTX', 'ADP', 'SBUX', 'REGN',
            'PYPL', 'MU', 'INTC', 'CSX', 'ATVI', 'FISV', 'CHTR', 'KLAC'
        ]

    def _get_russell2000_sample(self) -> List[str]:
        """Get sample of Russell 2000 small-cap stocks"""
        return [
            'SIRI', 'PLUG', 'AMC', 'BBBY', 'FUBO', 'RIDE', 'WKHS', 'CLOV',
            'WISH', 'SOFI', 'OPEN', 'HOOD', 'LCID', 'RIVN', 'DWAC', 'PHUN'
        ]

    def _get_trending_tickers(self) -> List[str]:
        """Get currently trending/volatile tickers"""
        # This would connect to services like:
        # - Yahoo Finance trending
        # - Reddit WallStreetBets mentions
        # - Social sentiment APIs
        # - Volume surge alerts

        # For now, return some commonly traded tickers
        return [
            'SPY', 'QQQ', 'IWM', 'VTI', 'ARKK', 'SOXL', 'TQQQ', 'SQQQ',
            'GME', 'AMC', 'MEME', 'DOGE-USD', 'BTC-USD', 'ETH-USD'
        ]

    async def fetch_realtime_data(self, ticker: str) -> Optional[Dict]:
        """Fetch real-time data for a single ticker"""
        try:
            # Use yfinance for real-time data (in production, use proper APIs)
            stock = yf.Ticker(ticker)

            # Get latest data
            hist = stock.history(period="5d", interval="5m")  # Last 5 days, 5min intervals
            if hist.empty:
                return None

            # Get current quote
            info = stock.info
            current_price = info.get('currentPrice', hist['Close'].iloc[-1])

            # Calculate basic metrics
            latest_data = {
                'ticker': ticker,
                'current_price': current_price,
                'volume': hist['Volume'].iloc[-1],
                'avg_volume_5d': hist['Volume'].mean(),
                'price_change_1h': (hist['Close'].iloc[-1] / hist['Close'].iloc[-12] - 1) * 100,
                'price_change_1d': (hist['Close'].iloc[-1] / hist['Close'].iloc[-78] - 1) * 100,
                'high_52w': info.get('fiftyTwoWeekHigh', 0),
                'low_52w': info.get('fiftyTwoWeekLow', 0),
                'market_cap': info.get('marketCap', 0),
                'pe_ratio': info.get('trailingPE', 0),
                'volume_surge': hist['Volume'].iloc[-1] / hist['Volume'].mean() if hist['Volume'].mean() > 0 else 1,
                'timestamp': datetime.now(),
                'hist_data': hist.tail(100)  # Last 100 5-min bars for analysis
            }

            return latest_data

        except Exception as e:
            logger.debug(f"Error fetching data for {ticker}: {e}")
            return None

    async def scan_ticker_universe(self, universe_name: str, max_concurrent=50) -> List[Dict]:
        """Scan an entire universe of tickers concurrently"""
        tickers = self.ticker_universes.get(universe_name, [])

        if not tickers:
            return []

        logger.info(f"Scanning {universe_name} universe: {len(tickers)} tickers")

        semaphore = asyncio.Semaphore(max_concurrent)

        async def fetch_with_semaphore(ticker):
            async with semaphore:
                return await self.fetch_realtime_data(ticker)

        # Fetch data concurrently
        tasks = [fetch_with_semaphore(ticker) for ticker in tickers]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter successful results
        valid_results = [r for r in results if r is not None and not isinstance(r, Exception)]

        logger.info(f"Successfully fetched data for {len(valid_results)}/{len(tickers)} tickers")
        return valid_results

    def apply_screening_filters(self, ticker_data: Dict) -> Dict:
        """Apply various screening filters to identify opportunities"""

        scores = {
            'overall_score': 0,
            'momentum_score': 0,
            'volume_score': 0,
            'breakout_score': 0,
            'value_score': 0,
            'risk_score': 0
        }

        # Momentum screening
        if ticker_data['price_change_1h'] > 2:  # 2% gain in last hour
            scores['momentum_score'] += 20
        if ticker_data['price_change_1d'] > 5:  # 5% gain in last day
            scores['momentum_score'] += 30
        if ticker_data['price_change_1d'] > 0 and ticker_data['price_change_1h'] > 0:  # Sustained momentum
            scores['momentum_score'] += 10

        # Volume screening
        volume_surge = ticker_data['volume_surge']
        if volume_surge > 2:  # 2x average volume
            scores['volume_score'] += 25
        if volume_surge > 5:  # 5x average volume
            scores['volume_score'] += 50

        # Breakout screening
        current_price = ticker_data['current_price']
        high_52w = ticker_data['high_52w']
        low_52w = ticker_data['low_52w']

        if high_52w > 0:
            distance_from_high = (high_52w - current_price) / high_52w
            if distance_from_high < 0.05:  # Within 5% of 52-week high
                scores['breakout_score'] += 40
            elif distance_from_high < 0.10:  # Within 10% of 52-week high
                scores['breakout_score'] += 20

        if low_52w > 0:
            price_above_low = (current_price - low_52w) / low_52w
            if price_above_low > 0.5:  # More than 50% above 52-week low
                scores['breakout_score'] += 20

        # Value screening (basic)
        pe_ratio = ticker_data['pe_ratio']
        if 0 < pe_ratio < 15:  # Reasonable P/E
            scores['value_score'] += 15
        elif 15 <= pe_ratio < 25:
            scores['value_score'] += 10

        # Risk assessment
        market_cap = ticker_data['market_cap']
        if market_cap > 10_000_000_000:  # > $10B market cap (lower risk)
            scores['risk_score'] += 20
        elif market_cap > 1_000_000_000:  # > $1B market cap
            scores['risk_score'] += 10

        # Calculate overall score
        scores['overall_score'] = (
                scores['momentum_score'] * 0.3 +
                scores['volume_score'] * 0.25 +
                scores['breakout_score'] * 0.25 +
                scores['value_score'] * 0.1 +
                scores['risk_score'] * 0.1
        )

        return scores

    def generate_ml_predictions(self, ticker_data: Dict) -> Optional[Dict]:
        """Generate ML predictions for ticker data"""
        try:
            # Convert historical data to features format
            hist_data = ticker_data['hist_data']

            if len(hist_data) < 50:  # Need enough data for features
                return None

            # Prepare data for ML pipeline (simplified)
            # In practice, you'd need to calculate all your technical indicators
            feature_data = pd.DataFrame({
                'ticker': [ticker_data['ticker']] * len(hist_data),
                'timestamp': hist_data.index,
                'close': hist_data['Close'],
                'volume': hist_data['Volume'],
                'high': hist_data['High'],
                'low': hist_data['Low'],
                'open': hist_data['Open']
            })

            # Generate prediction using your trained model
            signals = self.strategy.generate_ultra_conservative_signals(
                feature_data.tail(20),  # Use last 20 bars
                min_confidence=0.85
            )

            if signals:
                latest_signal = None
                latest_confidence = 0

                for tf, signal_data in signals.items():
                    if len(signal_data['predictions']) > 0:
                        latest_signal = signal_data['predictions'][-1]
                        latest_confidence = signal_data['confidence'][-1]
                        break

                return {
                    'prediction': latest_signal,
                    'confidence': latest_confidence,
                    'is_buy_signal': latest_signal == 1 and latest_confidence > 0.85
                }

            return None

        except Exception as e:
            logger.debug(f"Error generating ML prediction for {ticker_data['ticker']}: {e}")
            return None

    async def comprehensive_market_scan(self) -> Dict:
        """Perform comprehensive market scan across all universes"""
        scan_start_time = time.time()

        logger.info("Starting comprehensive market scan...")

        all_opportunities = []
        scan_results = {}

        # Scan each universe
        for universe_name in self.ticker_universes.keys():
            universe_data = await self.scan_ticker_universe(universe_name)

            universe_opportunities = []

            for ticker_data in universe_data:
                try:
                    # Apply screening filters
                    scores = self.apply_screening_filters(ticker_data)

                    # Generate ML prediction
                    ml_prediction = self.generate_ml_predictions(ticker_data)

                    # Combine results
                    opportunity = {
                        'ticker': ticker_data['ticker'],
                        'universe': universe_name,
                        'current_price': ticker_data['current_price'],
                        'scores': scores,
                        'ml_prediction': ml_prediction,
                        'raw_data': ticker_data,
                        'scan_timestamp': datetime.now()
                    }

                    # Check if this is a real opportunity
                    is_opportunity = (
                            scores['overall_score'] > 50 and  # High screening score
                            ml_prediction and
                            ml_prediction.get('is_buy_signal', False)  # ML confirms buy
                    )

                    if is_opportunity:
                        universe_opportunities.append(opportunity)
                        all_opportunities.append(opportunity)

                except Exception as e:
                    logger.debug(f"Error processing {ticker_data['ticker']}: {e}")
                    continue

            scan_results[universe_name] = {
                'total_scanned': len(universe_data),
                'opportunities_found': len(universe_opportunities),
                'opportunities': universe_opportunities
            }

        # Sort opportunities by combined score
        all_opportunities.sort(
            key=lambda x: x['scores']['overall_score'] +
                          (x['ml_prediction']['confidence'] * 100 if x['ml_prediction'] else 0),
            reverse=True
        )

        scan_duration = time.time() - scan_start_time

        # Update statistics
        self.scan_stats['total_scans'] += 1
        self.scan_stats['opportunities_found'] += len(all_opportunities)
        self.scan_stats['avg_scan_time'] = (
                (self.scan_stats['avg_scan_time'] * (self.scan_stats['total_scans'] - 1) + scan_duration) /
                self.scan_stats['total_scans']
        )

        # Store results
        self.current_opportunities = {
            'timestamp': datetime.now(),
            'scan_duration': scan_duration,
            'total_opportunities': len(all_opportunities),
            'top_opportunities': all_opportunities[:20],  # Top 20
            'by_universe': scan_results,
            'scan_stats': self.scan_stats
        }

        self.last_scan_time = datetime.now()

        logger.info(f"Market scan completed in {scan_duration:.2f}s. Found {len(all_opportunities)} opportunities.")

        return self.current_opportunities

    def get_top_opportunities(self, limit: int = 10) -> List[Dict]:
        """Get top opportunities from last scan"""
        if not self.current_opportunities:
            return []

        return self.current_opportunities['top_opportunities'][:limit]

    def save_scan_results(self, filepath: str = None):
        """Save scan results to file"""
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"market_scan_{timestamp}.json"

        # Prepare data for JSON serialization
        serializable_data = self.current_opportunities.copy()

        # Convert datetime objects to strings
        def convert_datetime(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            elif isinstance(obj, dict):
                return {k: convert_datetime(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_datetime(item) for item in obj]
            return obj

        serializable_data = convert_datetime(serializable_data)

        with open(filepath, 'w') as f:
            json.dump(serializable_data, f, indent=2, default=str)

        logger.info(f"Scan results saved to {filepath}")


class ContinuousMarketMonitor:
    """Continuously monitor market for opportunities"""

    def __init__(self, ml_pipeline, config):
        self.scanner = RealTimeMarketScanner(ml_pipeline, config)
        self.config = config
        self.running = False
        self.monitor_thread = None

    async def continuous_scan_loop(self):
        """Main continuous scanning loop"""
        scan_interval = self.config.get('scan_interval_minutes', 5)

        logger.info(f"Starting continuous market monitoring (every {scan_interval} minutes)")

        while self.running:
            try:
                # Perform market scan
                results = await self.scanner.comprehensive_market_scan()

                # Process opportunities
                top_opportunities = results['top_opportunities']

                if top_opportunities:
                    logger.info(f"🚨 OPPORTUNITIES FOUND: {len(top_opportunities)} high-confidence buy signals!")

                    for i, opp in enumerate(top_opportunities[:5], 1):
                        ticker = opp['ticker']
                        price = opp['current_price']
                        score = opp['scores']['overall_score']
                        ml_conf = opp['ml_prediction']['confidence'] if opp['ml_prediction'] else 0

                        logger.info(
                            f"  {i}. {ticker}: ${price:.2f} | Score: {score:.1f} | ML Confidence: {ml_conf:.1%}")

                # Save results
                self.scanner.save_scan_results()

                # Wait for next scan
                await asyncio.sleep(scan_interval * 60)

            except Exception as e:
                logger.error(f"Error in continuous scan loop: {e}")
                await asyncio.sleep(60)  # Wait 1 minute before retrying

    def start_monitoring(self):
        """Start continuous monitoring"""
        self.running = True

        # Run in asyncio event loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        try:
            loop.run_until_complete(self.continuous_scan_loop())
        except KeyboardInterrupt:
            logger.info("Monitoring stopped by user")
        finally:
            self.running = False
            loop.close()

    def stop_monitoring(self):
        """Stop continuous monitoring"""
        self.running = False