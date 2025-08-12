import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class EnhancedTradingFeatures:
    """
    Advanced trading features including support/resistance, pivot points,
    Fibonacci levels, and other institutional-grade indicators
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def add_all_enhanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all enhanced trading features to the dataframe"""
        if df is None or df.empty:
            return df

        result = df.copy()

        try:
            # 1. Pivot Points
            result = self.add_pivot_points(result)

            # 2. Support/Resistance Levels
            result = self.add_support_resistance(result)

            # 3. Fibonacci Retracements
            result = self.add_fibonacci_levels(result)

            # 4. Volume-Weighted Levels
            result = self.add_volume_weighted_levels(result)

            # 5. Psychological Levels
            result = self.add_psychological_levels(result)

            # 6. Market Structure Features
            result = self.add_market_structure(result)

            # 7. Liquidity and Order Flow
            result = self.add_liquidity_features(result)

            # 8. Time-Based Features
            result = self.add_time_features(result)

            # 9. Volatility Regime Features
            result = self.add_volatility_regime(result)

            # 10. Momentum Divergence
            result = self.add_momentum_divergence(result)

            self.logger.info(f"Added enhanced features: {len(result.columns) - len(df.columns)} new features")

        except Exception as e:
            self.logger.error(f"Error adding enhanced features: {e}")
            return df

        return result

    def add_pivot_points(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add classic and Fibonacci pivot points"""
        result = df.copy()

        # Need OHLC data
        required_cols = ['High', 'Low', 'Close']
        if not all(col in df.columns for col in required_cols):
            # Try lowercase versions
            required_cols = ['high', 'low', 'close']
            if not all(col in df.columns for col in required_cols):
                self.logger.warning("Missing OHLC data for pivot points")
                return result

        high_col, low_col, close_col = required_cols
        if 'Open' in df.columns:
            open_col = 'Open'
        elif 'open' in df.columns:
            open_col = 'open'
        else:
            open_col = close_col  # Fallback

        # Calculate pivot points (using previous day's data)
        prev_high = result[high_col].shift(1)
        prev_low = result[low_col].shift(1)
        prev_close = result[close_col].shift(1)

        # Standard Pivot Points
        result['pivot_point'] = (prev_high + prev_low + prev_close) / 3

        # Resistance levels
        result['pivot_r1'] = 2 * result['pivot_point'] - prev_low
        result['pivot_r2'] = result['pivot_point'] + (prev_high - prev_low)
        result['pivot_r3'] = prev_high + 2 * (result['pivot_point'] - prev_low)

        # Support levels
        result['pivot_s1'] = 2 * result['pivot_point'] - prev_high
        result['pivot_s2'] = result['pivot_point'] - (prev_high - prev_low)
        result['pivot_s3'] = prev_low - 2 * (prev_high - result['pivot_point'])

        # Woodie's Pivot Points (more weight on close)
        result['woodie_pivot'] = (prev_high + prev_low + 2 * prev_close) / 4
        result['woodie_r1'] = 2 * result['woodie_pivot'] - prev_low
        result['woodie_s1'] = 2 * result['woodie_pivot'] - prev_high

        # Camarilla Pivot Points (intraday levels)
        result['camarilla_r1'] = prev_close + (prev_high - prev_low) * 1.1 / 12
        result['camarilla_r2'] = prev_close + (prev_high - prev_low) * 1.1 / 6
        result['camarilla_r3'] = prev_close + (prev_high - prev_low) * 1.1 / 4
        result['camarilla_s1'] = prev_close - (prev_high - prev_low) * 1.1 / 12
        result['camarilla_s2'] = prev_close - (prev_high - prev_low) * 1.1 / 6
        result['camarilla_s3'] = prev_close - (prev_high - prev_low) * 1.1 / 4

        # Distance to pivot levels (normalized)
        current_price = result[close_col]
        result['dist_to_pivot'] = (current_price - result['pivot_point']) / current_price
        result['dist_to_r1'] = (result['pivot_r1'] - current_price) / current_price
        result['dist_to_s1'] = (current_price - result['pivot_s1']) / current_price

        return result

    def add_support_resistance(self, df: pd.DataFrame, lookback: int = 20, min_touches: int = 2) -> pd.DataFrame:
        """Add dynamic support and resistance levels"""
        result = df.copy()

        high_col = 'High' if 'High' in df.columns else 'high'
        low_col = 'Low' if 'Low' in df.columns else 'low'
        close_col = 'Close' if 'Close' in df.columns else 'close'

        if not all(col in df.columns for col in [high_col, low_col, close_col]):
            return result

        # Rolling support and resistance
        result['resistance_level'] = result[high_col].rolling(lookback).max()
        result['support_level'] = result[low_col].rolling(lookback).min()

        # Recent high/low levels (more dynamic)
        result['recent_high'] = result[high_col].rolling(lookback // 2).max()
        result['recent_low'] = result[low_col].rolling(lookback // 2).min()

        # Support/Resistance strength (how often price tested these levels)
        def calculate_level_strength(series, level, tolerance=0.005):
            """Calculate how many times price tested a level"""
            touches = 0
            for i in range(len(series)):
                if abs(series.iloc[i] - level) / level <= tolerance:
                    touches += 1
            return touches

        result['resistance_strength'] = np.nan
        result['support_strength'] = np.nan

        # Calculate strength for last 50 periods (computationally intensive, so limited)
        for i in range(lookback, min(len(result), lookback + 50)):
            if i < len(result):
                window_high = result[high_col].iloc[max(0, i - lookback):i]
                window_low = result[low_col].iloc[max(0, i - lookback):i]

                resistance = result['resistance_level'].iloc[i]
                support = result['support_level'].iloc[i]

                if not pd.isna(resistance):
                    result.loc[result.index[i], 'resistance_strength'] = calculate_level_strength(window_high,
                                                                                                  resistance)
                if not pd.isna(support):
                    result.loc[result.index[i], 'support_strength'] = calculate_level_strength(window_low, support)

        # Distance to key levels
        current_price = result[close_col]
        result['dist_to_resistance'] = (result['resistance_level'] - current_price) / current_price
        result['dist_to_support'] = (current_price - result['support_level']) / current_price

        # Support/Resistance breach signals
        result['above_resistance'] = (current_price > result['resistance_level']).astype(int)
        result['below_support'] = (current_price < result['support_level']).astype(int)

        return result

    def add_fibonacci_levels(self, df: pd.DataFrame, lookback: int = 50) -> pd.DataFrame:
        """Add Fibonacci retracement and extension levels"""
        result = df.copy()

        high_col = 'High' if 'High' in df.columns else 'high'
        low_col = 'Low' if 'Low' in df.columns else 'low'
        close_col = 'Close' if 'Close' in df.columns else 'close'

        if not all(col in df.columns for col in [high_col, low_col, close_col]):
            return result

        # Fibonacci ratios
        fib_ratios = [0.236, 0.382, 0.5, 0.618, 0.786]

        # Calculate swing high and low over lookback period
        swing_high = result[high_col].rolling(lookback).max()
        swing_low = result[low_col].rolling(lookback).min()

        # Fibonacci retracement levels (from high to low)
        fib_range = swing_high - swing_low
        for ratio in fib_ratios:
            result[f'fib_ret_{int(ratio * 1000)}'] = swing_high - fib_range * ratio

        # Fibonacci extension levels (beyond the range)
        for ratio in [1.272, 1.414, 1.618]:
            result[f'fib_ext_{int(ratio * 1000)}'] = swing_high + fib_range * (ratio - 1)

        # Distance to key Fibonacci levels
        current_price = result[close_col]
        result['dist_to_fib_618'] = (result['fib_ret_618'] - current_price) / current_price
        result['dist_to_fib_382'] = (result['fib_ret_382'] - current_price) / current_price

        # Fibonacci level touches
        result['at_fib_level'] = 0
        for ratio in fib_ratios:
            fib_level = result[f'fib_ret_{int(ratio * 1000)}']
            tolerance = 0.005  # 0.5% tolerance
            at_level = (abs(current_price - fib_level) / current_price <= tolerance).astype(int)
            result['at_fib_level'] += at_level

        return result

    def add_volume_weighted_levels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-weighted support/resistance and VWAP variants"""
        result = df.copy()

        high_col = 'High' if 'High' in df.columns else 'high'
        low_col = 'Low' if 'Low' in df.columns else 'low'
        close_col = 'Close' if 'Close' in df.columns else 'close'
        volume_col = 'Volume' if 'Volume' in df.columns else 'volume'

        if not all(col in df.columns for col in [high_col, low_col, close_col, volume_col]):
            return result

        # VWAP (Volume Weighted Average Price)
        typical_price = (result[high_col] + result[low_col] + result[close_col]) / 3
        cumulative_volume = result[volume_col].expanding().sum()
        cumulative_vol_price = (typical_price * result[volume_col]).expanding().sum()
        result['vwap'] = cumulative_vol_price / cumulative_volume

        # Rolling VWAP (20-period)
        vol_price_20 = (typical_price * result[volume_col]).rolling(20).sum()
        vol_20 = result[volume_col].rolling(20).sum()
        result['vwap_20'] = vol_price_20 / vol_20

        # VWAP bands (standard deviation bands around VWAP)
        vwap_std = typical_price.rolling(20).std()
        result['vwap_upper'] = result['vwap_20'] + vwap_std
        result['vwap_lower'] = result['vwap_20'] - vwap_std

        # Volume-weighted high/low levels
        high_vol_product = result[high_col] * result[volume_col]
        low_vol_product = result[low_col] * result[volume_col]

        result['vol_weighted_high'] = high_vol_product.rolling(20).sum() / result[volume_col].rolling(20).sum()
        result['vol_weighted_low'] = low_vol_product.rolling(20).sum() / result[volume_col].rolling(20).sum()

        # Distance to VWAP levels
        current_price = result[close_col]
        result['dist_to_vwap'] = (current_price - result['vwap_20']) / current_price
        result['price_vs_vwap'] = current_price / result['vwap_20'] - 1

        # Volume Profile (simplified - high volume price levels)
        result['high_volume_level'] = 0
        volume_percentile = result[volume_col].rolling(50).quantile(0.8)
        high_vol_mask = result[volume_col] > volume_percentile
        result.loc[high_vol_mask, 'high_volume_level'] = result.loc[high_vol_mask, close_col]

        return result

    def add_psychological_levels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add psychological price levels (round numbers)"""
        result = df.copy()

        close_col = 'Close' if 'Close' in df.columns else 'close'
        if close_col not in df.columns:
            return result

        current_price = result[close_col]

        # Major psychological levels (every $10, $25, $50, $100)
        result['nearest_10'] = (current_price / 10).round() * 10
        result['nearest_25'] = (current_price / 25).round() * 25
        result['nearest_50'] = (current_price / 50).round() * 50
        result['nearest_100'] = (current_price / 100).round() * 100

        # Distance to psychological levels
        result['dist_to_10'] = abs(current_price - result['nearest_10']) / current_price
        result['dist_to_25'] = abs(current_price - result['nearest_25']) / current_price
        result['dist_to_50'] = abs(current_price - result['nearest_50']) / current_price
        result['dist_to_100'] = abs(current_price - result['nearest_100']) / current_price

        # Psychological level proximity (within 1% of round number)
        result['near_psych_level'] = (
                (result['dist_to_10'] < 0.01) |
                (result['dist_to_25'] < 0.01) |
                (result['dist_to_50'] < 0.01) |
                (result['dist_to_100'] < 0.01)
        ).astype(int)

        # Price ending patterns (stocks ending in .00, .50, etc.)
        price_cents = (current_price * 100) % 100
        result['price_ends_00'] = (abs(price_cents) < 1).astype(int)
        result['price_ends_50'] = (abs(price_cents - 50) < 1).astype(int)
        result['price_ends_25_75'] = ((abs(price_cents - 25) < 1) | (abs(price_cents - 75) < 1)).astype(int)

        return result

    def add_market_structure(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market structure features (higher highs, lower lows, etc.)"""
        result = df.copy()

        high_col = 'High' if 'High' in df.columns else 'high'
        low_col = 'Low' if 'Low' in df.columns else 'low'
        close_col = 'Close' if 'Close' in df.columns else 'close'

        if not all(col in df.columns for col in [high_col, low_col, close_col]):
            return result

        # Swing points detection
        swing_window = 5

        # Higher highs and lower lows
        result['swing_high'] = result[high_col].rolling(swing_window * 2 + 1, center=True).max() == result[high_col]
        result['swing_low'] = result[low_col].rolling(swing_window * 2 + 1, center=True).min() == result[low_col]

        # Market structure trends
        result['higher_high'] = 0
        result['lower_low'] = 0
        result['higher_low'] = 0
        result['lower_high'] = 0

        # Calculate structure changes (simplified)
        for i in range(20, len(result)):
            recent_highs = result[high_col].iloc[i - 20:i][result['swing_high'].iloc[i - 20:i]]
            recent_lows = result[low_col].iloc[i - 20:i][result['swing_low'].iloc[i - 20:i]]

            if len(recent_highs) >= 2:
                if recent_highs.iloc[-1] > recent_highs.iloc[-2]:
                    result.iloc[i, result.columns.get_loc('higher_high')] = 1
                else:
                    result.iloc[i, result.columns.get_loc('lower_high')] = 1

            if len(recent_lows) >= 2:
                if recent_lows.iloc[-1] < recent_lows.iloc[-2]:
                    result.iloc[i, result.columns.get_loc('lower_low')] = 1
                else:
                    result.iloc[i, result.columns.get_loc('higher_low')] = 1

        # Trend structure score
        lookback = 10
        result['bullish_structure'] = (
                                              result['higher_high'].rolling(lookback).sum() +
                                              result['higher_low'].rolling(lookback).sum()
                                      ) / (lookback * 2)

        result['bearish_structure'] = (
                                              result['lower_low'].rolling(lookback).sum() +
                                              result['lower_high'].rolling(lookback).sum()
                                      ) / (lookback * 2)

        return result

    def add_liquidity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add liquidity and order flow features"""
        result = df.copy()

        high_col = 'High' if 'High' in df.columns else 'high'
        low_col = 'Low' if 'Low' in df.columns else 'low'
        close_col = 'Close' if 'Close' in df.columns else 'close'
        volume_col = 'Volume' if 'Volume' in df.columns else 'volume'

        if not all(col in df.columns for col in [high_col, low_col, close_col, volume_col]):
            return result

        # Price-Volume relationship
        result['volume_price_trend'] = result[volume_col] * result[close_col].pct_change()

        # On-Balance Volume (OBV)
        price_change = result[close_col].diff()
        volume_direction = np.where(price_change > 0, result[volume_col],
                                    np.where(price_change < 0, -result[volume_col], 0))
        result['obv'] = volume_direction.cumsum()

        # Volume Rate of Change
        result['volume_roc'] = result[volume_col].pct_change(periods=5)

        # Accumulation/Distribution Line
        money_flow_multiplier = ((result[close_col] - result[low_col]) - (result[high_col] - result[close_col])) / (
                    result[high_col] - result[low_col])
        money_flow_multiplier = money_flow_multiplier.fillna(0)
        money_flow_volume = money_flow_multiplier * result[volume_col]
        result['accumulation_distribution'] = money_flow_volume.cumsum()

        # Volume-weighted price momentum
        result['volume_momentum'] = (result[close_col].pct_change() * result[volume_col]).rolling(5).mean()

        # Relative volume (compared to average)
        avg_volume = result[volume_col].rolling(20).mean()
        result['relative_volume'] = result[volume_col] / avg_volume

        return result

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        result = df.copy()

        # Assume we have a date column
        date_col = None
        for col in ['Date', 'date', 'timestamp', 'Timestamp']:
            if col in result.columns:
                date_col = col
                break

        if date_col is None:
            return result

        # Convert to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(result[date_col]):
            result[date_col] = pd.to_datetime(result[date_col])

        # Time-based features
        result['day_of_week'] = result[date_col].dt.dayofweek
        result['day_of_month'] = result[date_col].dt.day
        result['month'] = result[date_col].dt.month
        result['quarter'] = result[date_col].dt.quarter

        # Market timing features
        result['is_monday'] = (result['day_of_week'] == 0).astype(int)
        result['is_friday'] = (result['day_of_week'] == 4).astype(int)
        result['is_month_end'] = result[date_col].dt.is_month_end.astype(int)
        result['is_quarter_end'] = result[date_col].dt.is_quarter_end.astype(int)

        # Seasonal effects
        result['is_january'] = (result['month'] == 1).astype(int)  # January effect
        result['is_december'] = (result['month'] == 12).astype(int)  # December effect

        return result

    def add_volatility_regime(self, df: pd.DataFrame, lookback: int = 30) -> pd.DataFrame:
        """Add volatility regime classification"""
        result = df.copy()

        close_col = 'Close' if 'Close' in df.columns else 'close'
        if close_col not in df.columns:
            return result

        # Calculate returns and volatility
        returns = result[close_col].pct_change()
        realized_vol = returns.rolling(lookback).std() * np.sqrt(252)  # Annualized

        # Volatility percentiles
        vol_percentiles = realized_vol.rolling(252).rank(pct=True)  # 1-year rolling percentiles

        # Volatility regimes
        result['vol_regime_low'] = (vol_percentiles <= 0.33).astype(int)
        result['vol_regime_medium'] = ((vol_percentiles > 0.33) & (vol_percentiles <= 0.67)).astype(int)
        result['vol_regime_high'] = (vol_percentiles > 0.67).astype(int)

        # Volatility trend
        vol_ma_short = realized_vol.rolling(5).mean()
        vol_ma_long = realized_vol.rolling(20).mean()
        result['vol_trend_up'] = (vol_ma_short > vol_ma_long).astype(int)

        # Volatility mean reversion signal
        vol_z_score = (realized_vol - realized_vol.rolling(60).mean()) / realized_vol.rolling(60).std()
        result['vol_mean_reversion'] = vol_z_score

        return result

    def add_momentum_divergence(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum divergence signals"""
        result = df.copy()

        close_col = 'Close' if 'Close' in df.columns else 'close'
        if close_col not in df.columns:
            return result

        # Price momentum
        price_momentum = result[close_col].pct_change(periods=10)

        # RSI divergence (if RSI exists)
        if 'rsi' in result.columns:
            rsi_momentum = result['rsi'].diff(periods=10)

            # Bullish divergence: price making lower lows, RSI making higher lows
            price_lower = price_momentum < price_momentum.shift(5)
            rsi_higher = rsi_momentum > rsi_momentum.shift(5)
            result['bullish_divergence'] = (price_lower & rsi_higher).astype(int)

            # Bearish divergence: price making higher highs, RSI making lower highs
            price_higher = price_momentum > price_momentum.shift(5)
            rsi_lower = rsi_momentum < rsi_momentum.shift(5)
            result['bearish_divergence'] = (price_higher & rsi_lower).astype(int)

        # MACD divergence (if MACD exists)
        if 'macd' in result.columns:
            macd_momentum = result['macd'].diff(periods=10)

            price_lower = price_momentum < price_momentum.shift(5)
            macd_higher = macd_momentum > macd_momentum.shift(5)
            result['macd_bullish_div'] = (price_lower & macd_higher).astype(int)

            price_higher = price_momentum > price_momentum.shift(5)
            macd_lower = macd_momentum < macd_momentum.shift(5)
            result['macd_bearish_div'] = (price_higher & macd_lower).astype(int)

        return result


# Integration function to add to your existing pipeline
def add_enhanced_features_to_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main function to add all enhanced trading features to existing pipeline
    Call this in your AdvancedFeatureEngineer.create_advanced_features method
    """
    if df is None or df.empty:
        return df

    enhanced = EnhancedTradingFeatures()
    return enhanced.add_all_enhanced_features(df)