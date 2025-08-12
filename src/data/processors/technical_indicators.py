import pandas as pd
import numpy as np
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


class TechnicalIndicators:
    """Calculate technical indicators using only pandas and numpy"""

    @staticmethod
    def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all technical indicators"""
        indicators = df.copy()
        indicators.columns = indicators.columns.str.lower()  # <--- Normalize

        try:
            # Price-based indicators
            indicators = TechnicalIndicators._add_moving_averages(indicators)
            indicators = TechnicalIndicators._add_momentum_indicators(indicators)
            indicators = TechnicalIndicators._add_volatility_indicators(indicators)
            indicators = TechnicalIndicators._add_volume_indicators(indicators)
            indicators = TechnicalIndicators._add_price_ratios(indicators)
            indicators = indicators.dropna(thresh=int(len(indicators.columns) * 0.8))

            logger.info(f"Calculated {len(indicators.columns) - len(df.columns)} technical indicators")

        except Exception as e:
            logger.error(f"Error calculating technical indicators: {e}")

        return indicators

    @staticmethod
    def _add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
        """Add moving average indicators"""
        # Simple Moving Averages
        for period in [5, 10, 20, 50, 100, 200]:
            df[f'SMA_{period}'] = df['Close'].rolling(window=period).mean()

        # Exponential Moving Averages
        for period in [12, 26, 50, 100]:
            df[f'EMA_{period}'] = df['Close'].ewm(span=period).mean()

        # Weighted Moving Average
        df['WMA_20'] = df['Close'].rolling(window=20).apply(
            lambda x: np.average(x, weights=range(1, len(x) + 1))
        )

        return df

    @staticmethod
    def _add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum indicators"""
        # RSI
        df['RSI_14'] = TechnicalIndicators._calculate_rsi(df['Close'], 14)
        df['RSI_21'] = TechnicalIndicators._calculate_rsi(df['Close'], 21)

        # MACD
        ema_12 = df['Close'].ewm(span=12).mean()
        ema_26 = df['Close'].ewm(span=26).mean()
        df['MACD'] = ema_12 - ema_26
        df['MACD_signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_hist'] = df['MACD'] - df['MACD_signal']

        # Stochastic Oscillator
        lowest_low = df['Low'].rolling(window=14).min()
        highest_high = df['High'].rolling(window=14).max()
        df['STOCH_K'] = ((df['Close'] - lowest_low) / (highest_high - lowest_low)) * 100
        df['STOCH_D'] = df['STOCH_K'].rolling(window=3).mean()

        # Williams %R
        df['WILLIAMS_R'] = ((highest_high - df['Close']) / (highest_high - lowest_low)) * -100

        # Rate of Change
        df['ROC_10'] = ((df['Close'] / df['Close'].shift(10)) - 1) * 100
        df['ROC_20'] = ((df['Close'] / df['Close'].shift(20)) - 1) * 100

        # Momentum
        df['MOM_10'] = df['Close'] - df['Close'].shift(10)

        # Commodity Channel Index
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        sma_tp = typical_price.rolling(window=20).mean()
        mad = typical_price.rolling(window=20).apply(lambda x: np.abs(x - x.mean()).mean())
        df['CCI'] = (typical_price - sma_tp) / (0.015 * mad)

        return df

    @staticmethod
    def _add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility indicators"""
        # Bollinger Bands
        sma_20 = df['Close'].rolling(window=20).mean()
        std_20 = df['Close'].rolling(window=20).std()
        df['BB_upper'] = sma_20 + (std_20 * 2)
        df['BB_middle'] = sma_20
        df['BB_lower'] = sma_20 - (std_20 * 2)
        df['BB_width'] = df['BB_upper'] - df['BB_lower']
        df['BB_position'] = (df['Close'] - df['BB_lower']) / df['BB_width']

        # Average True Range
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        true_range = np.maximum(high_low, np.maximum(high_close, low_close))
        df['ATR_14'] = true_range.rolling(window=14).mean()
        df['ATR_20'] = true_range.rolling(window=20).mean()

        # Standard Deviation
        df['STDDEV_20'] = df['Close'].rolling(window=20).std()

        return df

    @staticmethod
    def _add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Add volume indicators"""
        # On Balance Volume
        obv = []
        obv_val = 0
        for i in range(len(df)):
            if i == 0:
                obv_val = df['Volume'].iloc[i]
            else:
                if df['Close'].iloc[i] > df['Close'].iloc[i - 1]:
                    obv_val += df['Volume'].iloc[i]
                elif df['Close'].iloc[i] < df['Close'].iloc[i - 1]:
                    obv_val -= df['Volume'].iloc[i]
            obv.append(obv_val)
        df['OBV'] = obv

        # Accumulation/Distribution Line
        mfm = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low'])
        mfm = mfm.fillna(0)  # Handle division by zero
        mf_volume = mfm * df['Volume']
        df['AD'] = mf_volume.cumsum()

        # Chaikin A/D Oscillator (simplified)
        df['ADOSC'] = df['AD'].ewm(span=3).mean() - df['AD'].ewm(span=10).mean()

        # Volume Moving Average
        df['Volume_SMA_20'] = df['Volume'].rolling(window=20).mean()

        # Volume Rate of Change
        df['Volume_ROC'] = ((df['Volume'] / df['Volume'].shift(10)) - 1) * 100

        return df

    @staticmethod
    def _add_price_ratios(df: pd.DataFrame) -> pd.DataFrame:
        """Add price ratio indicators"""
        # Price to moving average ratios
        if 'SMA_20' in df.columns:
            df['Price_SMA20_ratio'] = df['Close'] / df['SMA_20']
        if 'SMA_50' in df.columns:
            df['Price_SMA50_ratio'] = df['Close'] / df['SMA_50']
        if 'EMA_12' in df.columns:
            df['Price_EMA12_ratio'] = df['Close'] / df['EMA_12']

        # Moving average ratios
        if 'SMA_20' in df.columns and 'SMA_50' in df.columns:
            df['SMA20_SMA50_ratio'] = df['SMA_20'] / df['SMA_50']
        if 'EMA_12' in df.columns and 'EMA_26' in df.columns:
            df['EMA12_EMA26_ratio'] = df['EMA_12'] / df['EMA_26']

        return df

    @staticmethod
    def _calculate_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def get_indicator_categories() -> Dict[str, list]:
        """Get indicators grouped by category"""
        return {
            'trend': ['SMA_10', 'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26', 'MACD', 'MACD_signal'],
            'momentum': ['RSI_14', 'STOCH_K', 'STOCH_D', 'WILLIAMS_R', 'ROC_10', 'MOM_10', 'CCI'],
            'volatility': ['BB_upper', 'BB_lower', 'BB_width', 'ATR_14', 'STDDEV_20'],
            'volume': ['OBV', 'AD', 'ADOSC', 'Volume_SMA_20'],
            'ratios': ['Price_SMA20_ratio', 'SMA20_SMA50_ratio', 'BB_position']
        }