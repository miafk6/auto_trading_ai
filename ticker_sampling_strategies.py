"""
ticker_sampling_strategies.py - Ticker Sampling Strategies for Testing Large Datasets

This module provides various strategies to sample tickers for testing
when you have thousands of tickers available.
"""

import pandas as pd
import numpy as np
import random
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class TickerSampler:
    """
    Various strategies to sample tickers for testing
    """

    def __init__(self, data_loader):
        self.data_loader = data_loader
        self.available_tickers = None

    def get_available_tickers(self):
        """Get all available tickers across timeframes"""
        if self.available_tickers is None:
            structure = self.data_loader.scan_data_structure()
            # Get tickers that exist in all required timeframes
            all_tickers = [structure[tf]['tickers'] for tf in self.data_loader.timeframes
                           if structure[tf]['files'] > 0]
            if all_tickers:
                self.available_tickers = list(set.intersection(*map(set, all_tickers)))
            else:
                self.available_tickers = []

        return self.available_tickers

    def sample_random_tickers(self, n_tickers=50, random_state=42):
        """
        Sample random tickers

        Parameters:
        n_tickers: int, number of tickers to sample
        random_state: int, for reproducibility
        """
        available_tickers = self.get_available_tickers()

        if len(available_tickers) < n_tickers:
            logger.warning(f"Only {len(available_tickers)} tickers available, using all")
            return available_tickers

        random.seed(random_state)
        sampled_tickers = random.sample(available_tickers, n_tickers)

        logger.info(f"Randomly sampled {len(sampled_tickers)} tickers from {len(available_tickers)} available")
        return sampled_tickers

    def sample_sp500_tickers(self, n_tickers=50):
        """
        Sample from S&P 500 tickers if available
        """
        # Common S&P 500 tickers (you can expand this list)
        sp500_tickers = [
            'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'NVDA', 'TSLA', 'META', 'BRK-B',
            'UNH', 'JNJ', 'JPM', 'V', 'PG', 'XOM', 'HD', 'CVX', 'MA', 'BAC', 'ABBV',
            'PFE', 'AVGO', 'KO', 'LLY', 'PEP', 'TMO', 'COST', 'WMT', 'MRK', 'DIS',
            'ACN', 'ABT', 'VZ', 'ADBE', 'NFLX', 'CRM', 'CMCSA', 'DHR', 'NKE', 'TXN',
            'NEE', 'BMY', 'QCOM', 'PM', 'RTX', 'UPS', 'T', 'LOW', 'SPGI', 'INTC',
            'HON', 'UNP', 'IBM', 'GS', 'SBUX', 'CAT', 'AMD', 'BLK', 'INTU', 'ISRG',
            'BKNG', 'AXP', 'TJX', 'AMGN', 'DE', 'PLD', 'MDLZ', 'GE', 'ADP', 'SYK',
            'TMUS', 'SCHW', 'MMM', 'CVS', 'GILD', 'CI', 'ZTS', 'MO', 'CB', 'PYPL',
            'SO', 'DUK', 'ITW', 'AON', 'EQIX', 'CL', 'APD', 'EMR', 'BSX', 'SHW',
            'NSC', 'HUM', 'REGN', 'GD', 'WM', 'NOC', 'TGT', 'BDX', 'ECL', 'OXY'
        ]

        available_tickers = self.get_available_tickers()

        # Find intersection with available tickers
        available_sp500 = [ticker for ticker in sp500_tickers if ticker in available_tickers]

        if len(available_sp500) < n_tickers:
            logger.warning(f"Only {len(available_sp500)} S&P 500 tickers available")
            return available_sp500

        sampled_tickers = available_sp500[:n_tickers]
        logger.info(f"Sampled {len(sampled_tickers)} S&P 500 tickers")
        return sampled_tickers

    def sample_by_market_cap(self, n_tickers=50, prefer_large_cap=True):
        """
        Sample tickers by market cap (approximated by alphabetical order)
        This is a simple heuristic - in practice you'd use actual market cap data
        """
        available_tickers = self.get_available_tickers()

        # Sort alphabetically (larger companies often have earlier ticker symbols)
        sorted_tickers = sorted(available_tickers)

        if prefer_large_cap:
            # Take from the beginning (A, B, C companies)
            sampled_tickers = sorted_tickers[:n_tickers]
            logger.info(f"Sampled {len(sampled_tickers)} tickers (large cap bias)")
        else:
            # Take from various parts of the alphabet
            step = len(sorted_tickers) // n_tickers
            sampled_tickers = [sorted_tickers[i * step] for i in range(n_tickers)]
            logger.info(f"Sampled {len(sampled_tickers)} tickers (diversified)")

        return sampled_tickers

    def sample_by_sector(self, sectors_tickers=None, n_per_sector=10):
        """
        Sample tickers by sector

        Parameters:
        sectors_tickers: dict, mapping of sector to list of tickers
        n_per_sector: int, number of tickers per sector
        """
        if sectors_tickers is None:
            # Default sector groupings (you can customize this)
            sectors_tickers = {
                'Technology': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'NFLX', 'ADBE', 'CRM', 'INTC'],
                'Healthcare': ['JNJ', 'UNH', 'PFE', 'ABT', 'TMO', 'MRK', 'ABBV', 'DHR', 'BMY', 'AMGN'],
                'Financial': ['JPM', 'BAC', 'BRK-B', 'WFC', 'GS', 'MS', 'AXP', 'C', 'USB', 'PNC'],
                'Consumer': ['WMT', 'HD', 'PG', 'KO', 'PEP', 'COST', 'NKE', 'MCD', 'SBUX', 'TJX'],
                'Energy': ['XOM', 'CVX', 'COP', 'EOG', 'SLB', 'PXD', 'KMI', 'OKE', 'WMB', 'VLO']
            }

        available_tickers = self.get_available_tickers()
        sampled_tickers = []

        for sector, sector_tickers in sectors_tickers.items():
            # Find available tickers for this sector
            available_sector_tickers = [t for t in sector_tickers if t in available_tickers]

            # Sample from this sector
            n_to_sample = min(n_per_sector, len(available_sector_tickers))
            if n_to_sample > 0:
                sector_sample = random.sample(available_sector_tickers, n_to_sample)
                sampled_tickers.extend(sector_sample)
                logger.info(f"Sampled {n_to_sample} tickers from {sector}")

        logger.info(f"Total sampled: {len(sampled_tickers)} tickers across sectors")
        return sampled_tickers

    def sample_by_volume(self, n_tickers=50, timeframe='1h', min_volume=1000000):
        """
        Sample tickers with minimum volume requirements

        Parameters:
        n_tickers: int, number of tickers to sample
        timeframe: str, timeframe to check volume
        min_volume: int, minimum average volume required
        """
        available_tickers = self.get_available_tickers()

        # Load timeframe data to check volumes
        df = self.data_loader.load_timeframe_data(timeframe, available_tickers)

        if df.empty or 'volume' not in df.columns:
            logger.warning("No volume data available, falling back to random sampling")
            return self.sample_random_tickers(n_tickers)

        # Calculate average volume per ticker
        avg_volumes = df.groupby('ticker')['volume'].mean().sort_values(ascending=False)

        # Filter by minimum volume
        high_volume_tickers = avg_volumes[avg_volumes >= min_volume].index.tolist()

        if len(high_volume_tickers) < n_tickers:
            logger.warning(f"Only {len(high_volume_tickers)} tickers meet volume requirement")
            sampled_tickers = high_volume_tickers
        else:
            sampled_tickers = high_volume_tickers[:n_tickers]

        logger.info(f"Sampled {len(sampled_tickers)} high-volume tickers")
        return sampled_tickers

    def sample_progressive(self, start_n=10, max_n=100, step=10):
        """
        Progressive sampling strategy - start small and increase

        Returns a list of ticker lists for progressive testing
        """
        available_tickers = self.get_available_tickers()

        progressive_samples = []
        current_tickers = []

        for n in range(start_n, min(max_n + 1, len(available_tickers) + 1), step):
            if len(current_tickers) < n:
                # Add more tickers
                remaining_tickers = [t for t in available_tickers if t not in current_tickers]
                additional_needed = n - len(current_tickers)
                additional_tickers = random.sample(remaining_tickers,
                                                   min(additional_needed, len(remaining_tickers)))
                current_tickers.extend(additional_tickers)

            progressive_samples.append({
                'n_tickers': len(current_tickers),
                'tickers': current_tickers.copy()
            })

        logger.info(f"Created progressive sampling plan: {[s['n_tickers'] for s in progressive_samples]}")
        return progressive_samples


def create_test_configurations():
    """
    Create different test configurations for ticker sampling
    """

    # Configuration templates for different testing scenarios
    test_configs = {

        # Quick test with major stocks
        "quick_test": {
            "data": {
                "max_tickers": 10,
                "sample_tickers": ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA",
                                   "NVDA", "META", "NFLX", "ADBE", "CRM"]
            },
            "data_splitting": {
                "ticker_ratios": [0.6, 0.2, 0.2],
                "time_ratios": [0.8, 0.1, 0.1]  # More training data for small sample
            }
        },

        # Medium test with S&P 500 subset
        "medium_test": {
            "data": {
                "max_tickers": 50,
                "sampling_method": "sp500",
                "sample_tickers": None  # Will be populated by sampling
            },
            "data_splitting": {
                "ticker_ratios": [0.6, 0.2, 0.2],
                "time_ratios": [0.7, 0.15, 0.15]
            }
        },

        # Large test with random sampling
        "large_test": {
            "data": {
                "max_tickers": 200,
                "sampling_method": "random",
                "sample_tickers": None
            },
            "data_splitting": {
                "ticker_ratios": [0.6, 0.2, 0.2],
                "time_ratios": [0.7, 0.15, 0.15]
            }
        },

        # Sector-based test
        "sector_test": {
            "data": {
                "max_tickers": 100,
                "sampling_method": "sector",
                "sample_tickers": None
            },
            "data_splitting": {
                "ticker_ratios": [0.6, 0.2, 0.2],
                "time_ratios": [0.7, 0.15, 0.15]
            }
        },

        # High-volume test
        "volume_test": {
            "data": {
                "max_tickers": 75,
                "sampling_method": "volume",
                "sample_tickers": None
            },
            "data_splitting": {
                "ticker_ratios": [0.6, 0.2, 0.2],
                "time_ratios": [0.7, 0.15, 0.15]
            }
        }
    }

    return test_configs


def update_config_with_sampling(config, data_loader, sampling_method="random", n_tickers=50):
    """
    Update configuration with sampled tickers

    Parameters:
    config: dict, configuration to update
    data_loader: MultiTimeframeDataLoader instance
    sampling_method: str, sampling method to use
    n_tickers: int, number of tickers to sample
    """

    sampler = TickerSampler(data_loader)

    if sampling_method == "random":
        sample_tickers = sampler.sample_random_tickers(n_tickers)
    elif sampling_method == "sp500":
        sample_tickers = sampler.sample_sp500_tickers(n_tickers)
    elif sampling_method == "sector":
        sample_tickers = sampler.sample_by_sector(n_per_sector=10)
    elif sampling_method == "volume":
        sample_tickers = sampler.sample_by_volume(n_tickers)
    elif sampling_method == "market_cap":
        sample_tickers = sampler.sample_by_market_cap(n_tickers)
    else:
        logger.warning(f"Unknown sampling method: {sampling_method}, using random")
        sample_tickers = sampler.sample_random_tickers(n_tickers)

    # Update config
    config['data']['sample_tickers'] = sample_tickers
    config['data']['max_tickers'] = len(sample_tickers)

    logger.info(f"Updated config with {len(sample_tickers)} sampled tickers using {sampling_method} method")
    return config