#!/usr/bin/env python3
"""
Multi-Database Advanced Pattern Recognition Feature Generator
- Generates comprehensive features for trading pattern recognition
- Includes support/resistance, trend analysis, breakout detection, candlestick patterns
- Designed for ML models to learn real trading signals across all tickers
- Works with multiple timeframe databases
"""
import sys
import pandas as pd
import numpy as np
import sqlite3
import logging
import json
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime, timedelta
import warnings
from scipy import stats
from scipy.signal import find_peaks, argrelextrema

warnings.filterwarnings('ignore')

# Import database router
sys.path.append(str(Path(__file__).parent.parent / "src"))
try:
    from data.storage.db_router import DatabaseRouter
except ImportError:
    print("⚠️ DatabaseRouter not found, using direct database access")
    DatabaseRouter = None


class MultiDatabaseFeatureGenerator:
    """Advanced pattern recognition feature generator for trading ML models"""

    def __init__(self, db_root: str = "data/db"):
        self.db_root = Path(db_root)

        # Setup logging
        self.logger = logging.getLogger(__name__)

        # Initialize database router if available
        if DatabaseRouter:
            try:
                self.db_router = DatabaseRouter(str(self.db_root))
                self.use_router = True
            except Exception as e:
                self.logger.warning(f"DatabaseRouter failed, using direct access: {e}")
                self.db_router = None
                self.use_router = False
        else:
            self.db_router = None
            self.use_router = False

        # Database file mapping
        self.db_files = {
            '1d': self.db_root / "trading_data_1d.db",
            '1wk': self.db_root / "trading_data_1wk.db",
            '1h': self.db_root / "trading_data_1h.db",
            '15m': self.db_root / "trading_data_15m.db",
            '5m': self.db_root / "trading_data_5m.db"
        }

        # Verify databases exist
        self._verify_databases()

        # Minimum periods for reliable pattern recognition
        self.MIN_PERIODS = {
            '1d': 100,  # 100 days for daily patterns
            '1wk': 52,  # 52 weeks for weekly patterns
            '1h': 200,  # 200 hours for hourly patterns
            '15m': 400,  # 400 15-min bars for intraday patterns
            '5m': 600  # 600 5-min bars for micro patterns
        }

        self.logger.info(f"🎯 Advanced Pattern Feature Generator initialized")
        self.logger.info(f"   Available databases: {[tf for tf, path in self.db_files.items() if path.exists()]}")

    def _verify_databases(self):
        """Verify database files exist and are accessible"""
        missing_dbs = []
        available_dbs = []

        for timeframe, db_path in self.db_files.items():
            if db_path.exists():
                try:
                    with sqlite3.connect(db_path) as conn:
                        cursor = conn.execute("SELECT COUNT(*) FROM price_data LIMIT 1")
                        available_dbs.append(timeframe)
                except Exception as e:
                    self.logger.warning(f"Database {timeframe} exists but not accessible: {e}")
                    missing_dbs.append(timeframe)
            else:
                missing_dbs.append(timeframe)

        if missing_dbs:
            self.logger.warning(f"⚠️ Missing databases: {missing_dbs}")

        if not available_dbs:
            raise ValueError("❌ No accessible databases found!")

        self.logger.info(f"✅ Verified {len(available_dbs)} accessible databases")

    def get_all_tickers(self) -> List[str]:
        """Get unique tickers across all databases"""
        all_tickers = set()

        for timeframe, db_file in self.db_files.items():
            if db_file.exists():
                try:
                    with sqlite3.connect(db_file) as conn:
                        result = conn.execute("SELECT DISTINCT ticker FROM price_data").fetchall()
                        tickers = [r[0] for r in result]

                    all_tickers.update(tickers)
                    self.logger.debug(f"📊 {timeframe}: {len(tickers)} tickers")
                except Exception as e:
                    self.logger.warning(f"Error getting tickers from {timeframe}: {e}")

        ticker_list = sorted(list(all_tickers))
        self.logger.info(f"📋 Total unique tickers: {len(ticker_list)}")
        return ticker_list

    def load_historical_data(self, ticker: str, timeframe: str, days_back: int = 252) -> pd.DataFrame:
        """Load historical data for pattern analysis"""

        db_file = self.db_files.get(timeframe)
        if not db_file or not db_file.exists():
            return pd.DataFrame()

        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)

        query = """
                SELECT timestamp, open, high, low, close, volume
                FROM price_data
                WHERE ticker = ? \
                  AND timeframe = ?
                  AND timestamp >= ? \
                  AND timestamp <= ?
                ORDER BY timestamp \
                """

        try:
            with sqlite3.connect(db_file) as conn:
                df = pd.read_sql_query(
                    query,
                    conn,
                    params=(ticker, timeframe, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
                )

            if df.empty:
                return df

            # Standardize columns
            df['Date'] = pd.to_datetime(df['timestamp'])
            df = df.set_index('Date').sort_index()

            # Capitalize column names for consistency
            column_mapping = {
                'open': 'Open',
                'high': 'High',
                'low': 'Low',
                'close': 'Close',
                'volume': 'Volume'
            }
            df = df.rename(columns=column_mapping)
            df = df.drop(columns=['timestamp'], errors='ignore')

            return df

        except Exception as e:
            self.logger.error(f"Error loading {ticker} {timeframe}: {e}")
            return pd.DataFrame()

    def generate_features_for_ticker(self, ticker: str, target_date: str, lookback_days: int = 252) -> Optional[
        pd.DataFrame]:
        """Generate comprehensive pattern recognition features for a single ticker"""

        # Load multi-timeframe data
        data = {}
        for timeframe in ['1d', '1h', '15m', '5m']:
            df = self.load_historical_data(ticker, timeframe, lookback_days)
            if len(df) >= self.MIN_PERIODS.get(timeframe, 50):
                data[timeframe] = df

        if '1d' not in data:
            self.logger.warning(f"Insufficient daily data for {ticker}")
            return None

        features = {}

        # Generate features for each timeframe
        for timeframe, df in data.items():
            tf_features = self._generate_advanced_timeframe_features(df, timeframe)

            # Add timeframe suffix
            for feature_name, value in tf_features.items():
                features[f"{feature_name}_{timeframe}"] = value

        # Generate cross-timeframe pattern features
        if len(data) > 1:
            cross_features = self._generate_cross_timeframe_patterns(data)
            features.update(cross_features)

        # Generate market structure features
        market_features = self._generate_market_structure_features(data['1d'])
        for feature_name, value in market_features.items():
            features[f"{feature_name}_market"] = value

        if not features:
            return None

        # Create DataFrame
        feature_df = pd.DataFrame([features])
        feature_df['ticker'] = ticker
        feature_df['date'] = target_date

        return feature_df

    def _generate_advanced_timeframe_features(self, df: pd.DataFrame, timeframe: str) -> Dict:
        """Generate comprehensive pattern features for a specific timeframe"""

        features = {}

        if len(df) < self.MIN_PERIODS.get(timeframe, 50):
            return features

        # === 1. SUPPORT & RESISTANCE FEATURES ===
        support_resistance = self._detect_support_resistance_levels(df)
        features.update(support_resistance)

        # === 2. TREND PATTERN FEATURES ===
        trend_features = self._analyze_trend_patterns(df)
        features.update(trend_features)

        # === 3. BREAKOUT PATTERN FEATURES ===
        breakout_features = self._detect_breakout_patterns(df)
        features.update(breakout_features)

        # === 4. CANDLESTICK PATTERN FEATURES ===
        candle_features = self._analyze_candlestick_patterns(df)
        features.update(candle_features)

        # === 5. VOLUME PATTERN FEATURES ===
        volume_features = self._analyze_volume_patterns(df)
        features.update(volume_features)

        # === 6. MOMENTUM PATTERN FEATURES ===
        momentum_features = self._analyze_momentum_patterns(df)
        features.update(momentum_features)

        # === 7. VOLATILITY PATTERN FEATURES ===
        volatility_features = self._analyze_volatility_patterns(df)
        features.update(volatility_features)

        # === 8. PRICE ACTION FEATURES ===
        price_action = self._analyze_price_action_patterns(df)
        features.update(price_action)

        # === 9. TECHNICAL INDICATOR FEATURES ===
        technical_features = self._calculate_technical_indicators(df)
        features.update(technical_features)

        return features

    def _detect_support_resistance_levels(self, df: pd.DataFrame) -> Dict:
        """Advanced support and resistance detection"""

        features = {}
        current_price = df['Close'].iloc[-1]

        # Method 1: Pivot Point Analysis
        if len(df) >= 30:
            # Find pivot highs and lows
            pivot_window = 5
            highs = df['High'].values
            lows = df['Low'].values

            # Find local maxima and minima
            high_peaks, _ = find_peaks(highs, distance=pivot_window)
            low_peaks, _ = find_peaks(-lows, distance=pivot_window)

            if len(high_peaks) >= 3:
                recent_resistance_levels = df['High'].iloc[high_peaks[-5:]].sort_values(ascending=False)
                nearest_resistance = recent_resistance_levels[recent_resistance_levels > current_price]

                if not nearest_resistance.empty:
                    features['nearest_resistance'] = nearest_resistance.iloc[0]
                    features['resistance_distance_pct'] = (nearest_resistance.iloc[
                                                               0] - current_price) / current_price * 100

                    # Count how many times price tested this level
                    resistance_level = nearest_resistance.iloc[0]
                    test_count = sum(
                        1 for high in df['High'].tail(50) if abs(high - resistance_level) / resistance_level < 0.02)
                    features['resistance_test_count'] = test_count
                    features['resistance_strength'] = min(test_count / 3, 1.0)  # Normalize to 0-1

            if len(low_peaks) >= 3:
                recent_support_levels = df['Low'].iloc[low_peaks[-5:]].sort_values(ascending=True)
                nearest_support = recent_support_levels[recent_support_levels < current_price]

                if not nearest_support.empty:
                    features['nearest_support'] = nearest_support.iloc[-1]
                    features['support_distance_pct'] = (current_price - nearest_support.iloc[-1]) / current_price * 100

                    # Count support tests
                    support_level = nearest_support.iloc[-1]
                    test_count = sum(1 for low in df['Low'].tail(50) if abs(low - support_level) / support_level < 0.02)
                    features['support_test_count'] = test_count
                    features['support_strength'] = min(test_count / 3, 1.0)

        # Method 2: Volume-Weighted Price Levels (VWAP zones)
        if len(df) >= 50:
            recent_data = df.tail(50).copy()

            # Calculate VWAP
            recent_data['typical_price'] = (recent_data['High'] + recent_data['Low'] + recent_data['Close']) / 3
            recent_data['vwap'] = (recent_data['typical_price'] * recent_data['Volume']).cumsum() / recent_data[
                'Volume'].cumsum()

            vwap_current = recent_data['vwap'].iloc[-1]
            features['vwap_distance_pct'] = (current_price - vwap_current) / vwap_current * 100
            features['above_vwap'] = 1 if current_price > vwap_current else 0

            # Find high-volume price clusters
            price_volume_map = {}
            for _, row in recent_data.iterrows():
                price_level = round(row['typical_price'] * 2) / 2  # Round to 50 cents
                if price_level in price_volume_map:
                    price_volume_map[price_level] += row['Volume']
                else:
                    price_volume_map[price_level] = row['Volume']

            if price_volume_map:
                max_volume_level = max(price_volume_map, key=price_volume_map.get)
                features['high_volume_level'] = max_volume_level
                features['hv_level_distance_pct'] = (max_volume_level - current_price) / current_price * 100

        # Method 3: Psychological Round Numbers
        price_digits = len(str(int(current_price)))
        if price_digits >= 2:
            round_levels = []
            base = 10 ** (price_digits - 1)

            for multiplier in [0.5, 1, 1.5, 2, 2.5, 3, 4, 5]:
                level = base * multiplier
                if 0.8 <= level / current_price <= 1.2:  # Within 20% of current price
                    round_levels.append(level)

            if round_levels:
                nearest_round = min(round_levels, key=lambda x: abs(x - current_price))
                features['nearest_round_level'] = nearest_round
                features['round_level_distance_pct'] = (nearest_round - current_price) / current_price * 100

        return features

    def _analyze_trend_patterns(self, df: pd.DataFrame) -> Dict:
        """Comprehensive trend pattern analysis"""

        features = {}
        current_price = df['Close'].iloc[-1]  # ← define it here!

        # Multi-timeframe trend analysis using linear regression
        for window in [10, 20, 50, 100]:
            if len(df) >= window + 10:
                prices = df['Close'].tail(window).values
                x = np.arange(len(prices))

                try:
                    slope, intercept, r_value, p_value, std_err = stats.linregress(x, prices)

                    # Trend direction and strength
                    features[f'trend_slope_{window}d'] = slope  # Daily price change
                    features[f'trend_strength_{window}d'] = r_value ** 2  # R-squared (0-1)
                    features[f'trend_significance_{window}d'] = 1 if p_value < 0.05 else 0

                    # Trend classification
                    if slope > 0 and r_value ** 2 > 0.7:
                        features[f'strong_uptrend_{window}d'] = 1
                    elif slope < 0 and r_value ** 2 > 0.7:
                        features[f'strong_downtrend_{window}d'] = 1
                    else:
                        features[f'sideways_trend_{window}d'] = 1

                except:
                    pass

        # Higher Highs / Lower Lows Pattern Recognition
        if len(df) >= 30:
            for lookback in [10, 20, 30]:
                if len(df) >= lookback:
                    recent_highs = df['High'].tail(lookback)
                    recent_lows = df['Low'].tail(lookback)

                    # Count higher highs and lower lows
                    higher_highs = 0
                    lower_lows = 0

                    for i in range(1, len(recent_highs)):
                        if recent_highs.iloc[i] > recent_highs.iloc[i - 1]:
                            higher_highs += 1
                        if recent_lows.iloc[i] < recent_lows.iloc[i - 1]:
                            lower_lows += 1

                    total_periods = len(recent_highs) - 1
                    features[f'higher_highs_ratio_{lookback}d'] = higher_highs / total_periods
                    features[f'lower_lows_ratio_{lookback}d'] = lower_lows / total_periods

                    # Pattern classification
                    hh_ratio = features[f'higher_highs_ratio_{lookback}d']
                    ll_ratio = features[f'lower_lows_ratio_{lookback}d']

                    if hh_ratio > 0.6 and ll_ratio < 0.4:
                        features[f'uptrend_pattern_{lookback}d'] = 1
                    elif hh_ratio < 0.4 and ll_ratio > 0.6:
                        features[f'downtrend_pattern_{lookback}d'] = 1
                    else:
                        features[f'sideways_pattern_{lookback}d'] = 1

        # Moving Average Trend Analysis
        ma_periods = [5, 10, 20, 50, 100, 200]
        ma_values = {}

        for period in ma_periods:
            if len(df) >= period:
                ma = df['Close'].rolling(period, min_periods=period).mean()
                if not pd.isna(ma.iloc[-1]):
                    ma_values[period] = ma.iloc[-1]

                    # Price relative to MA
                    features[f'price_vs_ma{period}'] = (current_price - ma.iloc[-1]) / ma.iloc[-1] * 100
                    features[f'above_ma{period}'] = 1 if current_price > ma.iloc[-1] else 0

        # Moving Average Relationships (Golden Cross, Death Cross, etc.)
        if 20 in ma_values and 50 in ma_values:
            features['ma20_vs_ma50'] = (ma_values[20] - ma_values[50]) / ma_values[50] * 100
            features['golden_cross_signal'] = 1 if ma_values[20] > ma_values[50] else 0

        if 50 in ma_values and 200 in ma_values:
            features['ma50_vs_ma200'] = (ma_values[50] - ma_values[200]) / ma_values[200] * 100
            features['bull_market_signal'] = 1 if ma_values[50] > ma_values[200] else 0

        return features

    def _detect_breakout_patterns(self, df: pd.DataFrame) -> Dict:

        features = {}
        current_price = df['Close'].iloc[-1]
        current_volume = df['Volume'].iloc[-1]

        # Consolidation and breakout analysis
        for window in [10, 20, 30, 50]:
            if len(df) >= window + 5:
                consolidation_data = df.tail(window)

                # Consolidation metrics
                price_high = consolidation_data['High'].max()
                price_low = consolidation_data['Low'].min()
                price_range = price_high - price_low
                avg_price = consolidation_data['Close'].mean()

                # Consolidation tightness (smaller = tighter consolidation)
                features[f'consolidation_tightness_{window}d'] = price_range / avg_price

                # Breakout detection
                features[f'breakout_above_{window}d'] = 1 if current_price > price_high else 0
                features[f'breakdown_below_{window}d'] = 1 if current_price < price_low else 0

                # Breakout strength
                if current_price > price_high:
                    features[f'breakout_strength_{window}d'] = (current_price - price_high) / price_high * 100
                elif current_price < price_low:
                    features[f'breakdown_strength_{window}d'] = (price_low - current_price) / price_low * 100
                else:
                    # Position within consolidation
                    features[f'consolidation_position_{window}d'] = (current_price - price_low) / price_range

                # Volume confirmation for breakouts
                avg_volume = consolidation_data['Volume'].mean()
                if avg_volume > 0:
                    features[f'breakout_volume_ratio_{window}d'] = current_volume / avg_volume

                    # Strong volume breakout signal
                    if features[f'breakout_above_{window}d'] == 1 and current_volume > avg_volume * 1.5:
                        features[f'strong_breakout_signal_{window}d'] = 1
                    elif features[f'breakdown_below_{window}d'] == 1 and current_volume > avg_volume * 1.5:
                        features[f'strong_breakdown_signal_{window}d'] = 1

        # Squeeze patterns (Bollinger Band squeeze)
        if len(df) >= 30:
            bb_upper, bb_lower, bb_middle = self._calculate_bollinger_bands(df['Close'], 20)
            if not pd.isna(bb_upper.iloc[-1]):
                bb_width = bb_upper - bb_lower
                bb_width_sma = bb_width.rolling(20, min_periods=20).mean()

                # Squeeze detection
                current_width = bb_width.iloc[-1]
                avg_width = bb_width_sma.iloc[-1]

                if not pd.isna(avg_width) and avg_width > 0:
                    features['bb_squeeze_ratio'] = current_width / avg_width
                    features['bb_squeeze_signal'] = 1 if current_width < avg_width * 0.7 else 0

        return features

    def _analyze_candlestick_patterns(self, df: pd.DataFrame) -> Dict:
        """Advanced candlestick pattern recognition"""

        features = {}

        if len(df) < 10:
            return features

        # Analyze recent candlesticks
        recent = df.tail(20).copy()

        # Basic candlestick metrics
        recent['body_size'] = abs(recent['Close'] - recent['Open'])
        recent['upper_shadow'] = recent['High'] - recent[['Open', 'Close']].max(axis=1)
        recent['lower_shadow'] = recent[['Open', 'Close']].min(axis=1) - recent['Low']
        recent['total_range'] = recent['High'] - recent['Low']
        recent['body_ratio'] = recent['body_size'] / recent['total_range']
        recent['upper_shadow_ratio'] = recent['upper_shadow'] / recent['total_range']
        recent['lower_shadow_ratio'] = recent['lower_shadow'] / recent['total_range']

        # Candlestick pattern features
        features['avg_body_ratio'] = recent['body_ratio'].mean()
        features['avg_upper_shadow_ratio'] = recent['upper_shadow_ratio'].mean()
        features['avg_lower_shadow_ratio'] = recent['lower_shadow_ratio'].mean()

        # Bullish vs Bearish momentum
        bullish_candles = sum(1 for _, row in recent.iterrows() if row['Close'] > row['Open'])
        features['bullish_candle_ratio'] = bullish_candles / len(recent)

        # Pattern detection
        doji_count = 0
        hammer_count = 0
        shooting_star_count = 0
        engulfing_bullish = 0
        engulfing_bearish = 0

        for i, (_, row) in enumerate(recent.iterrows()):
            # Doji pattern (small body)
            if row['body_ratio'] < 0.1:
                doji_count += 1

            # Hammer pattern (long lower shadow, small body, small upper shadow)
            if (row['lower_shadow_ratio'] > 0.6 and
                    row['body_ratio'] < 0.3 and
                    row['upper_shadow_ratio'] < 0.2):
                hammer_count += 1

            # Shooting star (long upper shadow, small body, small lower shadow)
            if (row['upper_shadow_ratio'] > 0.6 and
                    row['body_ratio'] < 0.3 and
                    row['lower_shadow_ratio'] < 0.2):
                shooting_star_count += 1

            # Engulfing patterns (requires previous candle)
            if i > 0:
                prev_row = recent.iloc[i - 1]

                # Bullish engulfing
                if (prev_row['Close'] < prev_row['Open'] and  # Previous bearish
                        row['Close'] > row['Open'] and  # Current bullish
                        row['Open'] < prev_row['Close'] and  # Opens below prev close
                        row['Close'] > prev_row['Open']):  # Closes above prev open
                    engulfing_bullish += 1

                # Bearish engulfing
                if (prev_row['Close'] > prev_row['Open'] and  # Previous bullish
                        row['Close'] < row['Open'] and  # Current bearish
                        row['Open'] > prev_row['Close'] and  # Opens above prev close
                        row['Close'] < prev_row['Open']):  # Closes below prev open
                    engulfing_bearish += 1

        features['doji_pattern_ratio'] = doji_count / len(recent)
        features['hammer_pattern_ratio'] = hammer_count / len(recent)
        features['shooting_star_ratio'] = shooting_star_count / len(recent)
        features['bullish_engulfing_count'] = engulfing_bullish
        features['bearish_engulfing_count'] = engulfing_bearish

        # Recent pattern strength
        latest_candle = recent.iloc[-1]
        features['latest_body_ratio'] = latest_candle['body_ratio']
        features['latest_is_bullish'] = 1 if latest_candle['Close'] > latest_candle['Open'] else 0
        features['latest_upper_rejection'] = 1 if latest_candle['upper_shadow_ratio'] > 0.4 else 0
        features['latest_lower_support'] = 1 if latest_candle['lower_shadow_ratio'] > 0.4 else 0

        return features

    def _analyze_volume_patterns(self, df: pd.DataFrame) -> Dict:
        """Advanced volume pattern analysis"""

        features = {}

        if 'Volume' not in df.columns or len(df) < 20:
            return features

        current_volume = df['Volume'].iloc[-1]

        # Volume trend analysis
        for window in [10, 20, 50]:
            if len(df) >= window:
                volume_data = df['Volume'].tail(window)

                # Volume trend slope
                x = np.arange(len(volume_data))
                try:
                    slope, _, r_value, p_value, _ = stats.linregress(x, volume_data.values)
                    features[f'volume_trend_slope_{window}d'] = slope
                    features[f'volume_trend_strength_{window}d'] = r_value ** 2
                    features[f'volume_trend_significant_{window}d'] = 1 if p_value < 0.05 else 0
                except:
                    pass

                # Volume vs average
                avg_volume = volume_data.mean()
                if avg_volume > 0:
                    features[f'volume_vs_avg_{window}d'] = current_volume / avg_volume
                    features[f'high_volume_{window}d'] = 1 if current_volume > avg_volume * 1.5 else 0
                    features[f'low_volume_{window}d'] = 1 if current_volume < avg_volume * 0.5 else 0

        # On Balance Volume (OBV) Analysis
        if len(df) >= 30:
            obv_values = []
            obv = 0

            for _, row in df.tail(30).iterrows():
                if row['Close'] > row['Open']:
                    obv += row['Volume']
                elif row['Close'] < row['Open']:
                    obv -= row['Volume']
                obv_values.append(obv)

            obv_series = pd.Series(obv_values)

            # OBV trend
            if len(obv_series) >= 10:
                try:
                    obv_slope, _, obv_r, _, _ = stats.linregress(range(len(obv_series)), obv_series.values)
                    features['obv_trend_slope'] = obv_slope
                    features['obv_trend_strength'] = obv_r ** 2
                    features['obv_bullish'] = 1 if obv_slope > 0 else 0
                except:
                    pass

        # Price-Volume Relationship Analysis
        if len(df) >= 20:
            recent_data = df.tail(20)

            # Volume on up days vs down days
            up_days = recent_data[recent_data['Close'] > recent_data['Open']]
            down_days = recent_data[recent_data['Close'] < recent_data['Open']]

            if not up_days.empty and not down_days.empty:
                avg_up_volume = up_days['Volume'].mean()
                avg_down_volume = down_days['Volume'].mean()
                total_avg_volume = recent_data['Volume'].mean()

                if total_avg_volume > 0:
                    features['up_day_volume_ratio'] = avg_up_volume / total_avg_volume
                    features['down_day_volume_ratio'] = avg_down_volume / total_avg_volume
                    features['volume_bias'] = (avg_up_volume - avg_down_volume) / total_avg_volume

                # Volume spikes during significant moves
            strong_moves = recent_data[abs(recent_data['Close'] - recent_data['Open']) / recent_data['Open'] > 0.02]
            if not strong_moves.empty:
                spike_volume = strong_moves['Volume'].mean()
                normal_volume = recent_data['Volume'].mean()
                if normal_volume > 0:
                    features['move_volume_confirmation'] = spike_volume / normal_volume

        # Volume accumulation/distribution
        if len(df) >= 30:
            # Accumulation Distribution Line
            ad_line = []
            for _, row in df.tail(30).iterrows():
                if row['High'] != row['Low']:
                    money_flow_multiplier = ((row['Close'] - row['Low']) - (row['High'] - row['Close'])) / (
                                row['High'] - row['Low'])
                    money_flow_volume = money_flow_multiplier * row['Volume']
                    ad_line.append(money_flow_volume)

            if ad_line:
                ad_series = pd.Series(ad_line)
                cumulative_ad = ad_series.cumsum()

                # AD Line trend
                if len(cumulative_ad) >= 10:
                    try:
                        ad_slope, _, ad_r, _, _ = stats.linregress(range(len(cumulative_ad)), cumulative_ad.values)
                        features['ad_line_trend'] = ad_slope
                        features['ad_line_strength'] = ad_r ** 2
                        features['accumulation_signal'] = 1 if ad_slope > 0 else 0
                    except:
                        pass

        return features

    def _analyze_momentum_patterns(self, df: pd.DataFrame) -> Dict:

        features = {}
        momentum_periods = [3, 5, 10, 20, 50]
        momentum_values = {}

        for period in momentum_periods:
            if len(df) >= period + 10:
                # Calculate momentum
                momentum = df['Close'].pct_change(period)
                if not pd.isna(momentum.iloc[-1]):
                    momentum_values[period] = momentum.iloc[-1]
                    features[f'momentum_{period}d_pct'] = momentum.iloc[-1] * 100

                # Momentum acceleration (is momentum increasing?)
                if len(df) >= period + 20:
                    recent_momentum = momentum.tail(10).dropna()
                    if len(recent_momentum) >= 5:
                        try:
                            mom_slope, _, mom_r, _, _ = stats.linregress(range(len(recent_momentum)),
                                                                         recent_momentum.values)
                            features[f'momentum_acceleration_{period}d'] = mom_slope
                            features[f'momentum_consistency_{period}d'] = mom_r ** 2
                        except:
                            pass

        # Relative momentum analysis
        if len(momentum_values) >= 3:
            # Short vs medium vs long term momentum
            if 5 in momentum_values and 20 in momentum_values:
                features['short_vs_medium_momentum'] = momentum_values[5] - momentum_values[20]
                features['momentum_divergence_5_20'] = 1 if momentum_values[5] * momentum_values[20] < 0 else 0

            if 10 in momentum_values and 50 in momentum_values:
                features['medium_vs_long_momentum'] = momentum_values[10] - momentum_values[50]
                features['momentum_divergence_10_50'] = 1 if momentum_values[10] * momentum_values[50] < 0 else 0

            # Momentum alignment
            positive_momentum_count = sum(1 for m in momentum_values.values() if m > 0)
            features['momentum_alignment_ratio'] = positive_momentum_count / len(momentum_values)
            features['all_momentum_positive'] = 1 if positive_momentum_count == len(momentum_values) else 0
            features['all_momentum_negative'] = 1 if positive_momentum_count == 0 else 0

        # Rate of Change (ROC) analysis
        for period in [10, 20]:
            if len(df) >= period + 5:
                roc = ((df['Close'].iloc[-1] / df['Close'].iloc[-period - 1]) - 1) * 100
                features[f'roc_{period}d'] = roc

                # ROC momentum
                if len(df) >= period + 15:
                    prev_roc = ((df['Close'].iloc[-6] / df['Close'].iloc[-period - 6]) - 1) * 100
                    features[f'roc_momentum_{period}d'] = roc - prev_roc

        return features

    def _analyze_volatility_patterns(self, df: pd.DataFrame) -> Dict:
        """Advanced volatility pattern analysis"""

        features = {}

        # Multiple volatility measures
        for window in [10, 20, 50]:
            if len(df) >= window + 10:
                # Return-based volatility
                returns = df['Close'].pct_change().dropna()
                recent_vol = returns.tail(window).std()
                historical_vol = returns.tail(window * 2).std() if len(returns) >= window * 2 else recent_vol

                features[f'volatility_{window}d'] = recent_vol * np.sqrt(252) * 100  # Annualized %

                if historical_vol > 0:
                    features[f'volatility_regime_{window}d'] = recent_vol / historical_vol
                    features[f'vol_expansion_{window}d'] = 1 if recent_vol > historical_vol * 1.2 else 0
                    features[f'vol_contraction_{window}d'] = 1 if recent_vol < historical_vol * 0.8 else 0

                # Volatility trend
                vol_series = returns.rolling(window // 2, min_periods=window // 2).std().tail(10).dropna()
                if len(vol_series) >= 5:
                    try:
                        vol_slope, _, vol_r, _, _ = stats.linregress(range(len(vol_series)), vol_series.values)
                        features[f'volatility_trend_{window}d'] = vol_slope
                        features[f'volatility_persistence_{window}d'] = vol_r ** 2
                    except:
                        pass

        # True Range and ATR analysis
        if len(df) >= 30:
            df_atr = df.copy()
            df_atr['prev_close'] = df_atr['Close'].shift(1)
            df_atr['tr1'] = df_atr['High'] - df_atr['Low']
            df_atr['tr2'] = abs(df_atr['High'] - df_atr['prev_close'])
            df_atr['tr3'] = abs(df_atr['Low'] - df_atr['prev_close'])
            df_atr['true_range'] = df_atr[['tr1', 'tr2', 'tr3']].max(axis=1)

            # ATR calculation
            atr_14 = df_atr['true_range'].tail(14).mean()
            atr_50 = df_atr['true_range'].tail(50).mean() if len(df_atr) >= 50 else atr_14

            features['atr_14'] = atr_14
            features['atr_ratio'] = atr_14 / atr_50 if atr_50 > 0 else 1

            # Current day's range vs ATR
            current_range = df['High'].iloc[-1] - df['Low'].iloc[-1]
            features['range_vs_atr'] = current_range / atr_14 if atr_14 > 0 else 1
            features['wide_range_day'] = 1 if current_range > atr_14 * 1.5 else 0
            features['narrow_range_day'] = 1 if current_range < atr_14 * 0.5 else 0

        return features

    def _analyze_price_action_patterns(self, df: pd.DataFrame) -> Dict:

        features = {}

        if len(df) < 10:
            return features

        recent = df.tail(20).copy()
        current_price = df['Close'].iloc[-1]

        # Gap analysis
        recent['prev_close'] = recent['Close'].shift(1)
        recent['gap'] = recent['Open'] - recent['prev_close']
        recent['gap_pct'] = recent['gap'] / recent['prev_close'] * 100

        # Gap statistics
        gaps = recent['gap_pct'].dropna()
        if not gaps.empty:
            features['avg_gap_size'] = gaps.mean()
            features['gap_volatility'] = gaps.std()
            features['gap_frequency'] = sum(1 for gap in gaps if abs(gap) > 1.0) / len(gaps)  # >1% gaps

            # Recent gap analysis
            latest_gap = gaps.iloc[-1] if not gaps.empty else 0
            features['latest_gap_pct'] = latest_gap
            features['gap_up_signal'] = 1 if latest_gap > 2.0 else 0  # >2% gap up
            features['gap_down_signal'] = 1 if latest_gap < -2.0 else 0  # >2% gap down

            # Gap filling tendency
            gap_filled_count = 0
            for i in range(1, min(len(recent), 10)):
                if abs(recent['gap_pct'].iloc[i]) > 1.0:  # Significant gap
                    gap_direction = np.sign(recent['gap_pct'].iloc[i])
                    # Check if gap was filled in subsequent days
                    for j in range(i + 1, min(len(recent), i + 5)):
                        if gap_direction > 0:  # Gap up
                            if recent['Low'].iloc[j] <= recent['prev_close'].iloc[i]:
                                gap_filled_count += 1
                                break
                        else:  # Gap down
                            if recent['High'].iloc[j] >= recent['prev_close'].iloc[i]:
                                gap_filled_count += 1
                                break

            total_gaps = sum(1 for gap in gaps if abs(gap) > 1.0)
            features['gap_fill_ratio'] = gap_filled_count / total_gaps if total_gaps > 0 else 0

        # Intraday price action
        recent['intraday_range_pct'] = (recent['High'] - recent['Low']) / recent['Open'] * 100
        recent['open_to_close_pct'] = (recent['Close'] - recent['Open']) / recent['Open'] * 100
        recent['high_to_close_pct'] = (recent['High'] - recent['Close']) / recent['Close'] * 100
        recent['low_to_close_pct'] = (recent['Close'] - recent['Low']) / recent['Close'] * 100

        features['avg_intraday_range'] = recent['intraday_range_pct'].mean()
        features['avg_open_to_close'] = recent['open_to_close_pct'].mean()
        features['avg_high_rejection'] = recent['high_to_close_pct'].mean()
        features['avg_low_support'] = recent['low_to_close_pct'].mean()

        # Price rejection patterns (long wicks indicate rejection)
        recent['upper_wick_pct'] = ((recent['High'] - recent[['Open', 'Close']].max(axis=1)) /
                                    recent[['Open', 'Close']].max(axis=1) * 100)
        recent['lower_wick_pct'] = ((recent[['Open', 'Close']].min(axis=1) - recent['Low']) /
                                    recent[['Open', 'Close']].min(axis=1) * 100)

        features['avg_upper_wick'] = recent['upper_wick_pct'].mean()
        features['avg_lower_wick'] = recent['lower_wick_pct'].mean()

        # Recent rejection signals
        latest_upper_wick = recent['upper_wick_pct'].iloc[-1]
        latest_lower_wick = recent['lower_wick_pct'].iloc[-1]

        features['recent_upper_rejection'] = 1 if latest_upper_wick > 3.0 else 0  # >3% rejection
        features['recent_lower_support'] = 1 if latest_lower_wick > 3.0 else 0  # >3% support

        # Inside/Outside day patterns
        inside_days = 0
        outside_days = 0

        for i in range(1, len(recent)):
            curr_high, curr_low = recent['High'].iloc[i], recent['Low'].iloc[i]
            prev_high, prev_low = recent['High'].iloc[i - 1], recent['Low'].iloc[i - 1]

            # Inside day: range completely within previous day
            if curr_high <= prev_high and curr_low >= prev_low:
                inside_days += 1
            # Outside day: range completely outside previous day
            elif curr_high >= prev_high and curr_low <= prev_low:
                outside_days += 1

        features['inside_day_ratio'] = inside_days / (len(recent) - 1)
        features['outside_day_ratio'] = outside_days / (len(recent) - 1)

        return features

    def _calculate_technical_indicators(self, df: pd.DataFrame) -> Dict:
        """Calculate standard technical indicators with pattern context"""

        features = {}
        current_price = df['Close'].iloc[-1]  # ← define it here!

        # RSI with pattern recognition
        if len(df) >= 30:
            rsi = self._calculate_rsi(df['Close'], 14)
            if not pd.isna(rsi.iloc[-1]):
                features['rsi_14'] = rsi.iloc[-1]
                features['rsi_oversold'] = 1 if rsi.iloc[-1] < 30 else 0
                features['rsi_overbought'] = 1 if rsi.iloc[-1] > 70 else 0
                features['rsi_neutral'] = 1 if 40 <= rsi.iloc[-1] <= 60 else 0

                # RSI trend and momentum
                rsi_recent = rsi.tail(10).dropna()
                if len(rsi_recent) >= 5:
                    try:
                        rsi_slope, _, rsi_r, _, _ = stats.linregress(range(len(rsi_recent)), rsi_recent.values)
                        features['rsi_trend'] = rsi_slope
                        features['rsi_momentum_strength'] = rsi_r ** 2
                    except:
                        pass

                # RSI divergence detection
                if len(df) >= 40:
                    price_peaks, _ = find_peaks(df['Close'].tail(30).values, distance=5)
                    rsi_peaks, _ = find_peaks(rsi.tail(30).values, distance=5)

                    if len(price_peaks) >= 2 and len(rsi_peaks) >= 2:
                        # Bearish divergence: higher price peaks, lower RSI peaks
                        latest_price_peak = df['Close'].tail(30).iloc[price_peaks[-1]]
                        prev_price_peak = df['Close'].tail(30).iloc[price_peaks[-2]]
                        latest_rsi_peak = rsi.tail(30).iloc[rsi_peaks[-1]]
                        prev_rsi_peak = rsi.tail(30).iloc[rsi_peaks[-2]]

                        if latest_price_peak > prev_price_peak and latest_rsi_peak < prev_rsi_peak:
                            features['rsi_bearish_divergence'] = 1
                        elif latest_price_peak < prev_price_peak and latest_rsi_peak > prev_rsi_peak:
                            features['rsi_bullish_divergence'] = 1

        # MACD with signal analysis
        if len(df) >= 50:
            macd_line, macd_signal, macd_histogram = self._calculate_macd(df['Close'])
            if not pd.isna(macd_line.iloc[-1]):
                features['macd_line'] = macd_line.iloc[-1]
                features['macd_signal'] = macd_signal.iloc[-1]
                features['macd_histogram'] = macd_histogram.iloc[-1]
                features['macd_bullish_signal'] = 1 if macd_line.iloc[-1] > macd_signal.iloc[-1] else 0
                features['macd_bearish_signal'] = 1 if macd_line.iloc[-1] < macd_signal.iloc[-1] else 0

                # MACD momentum
                macd_trend = macd_histogram.tail(5)
                if len(macd_trend) >= 3:
                    features['macd_increasing'] = 1 if macd_trend.iloc[-1] > macd_trend.iloc[-3] else 0
                    features['macd_decreasing'] = 1 if macd_trend.iloc[-1] < macd_trend.iloc[-3] else 0

                # MACD zero-line crosses
                macd_recent = macd_line.tail(10)
                zero_crosses = sum(1 for i in range(1, len(macd_recent))
                                   if macd_recent.iloc[i] * macd_recent.iloc[i - 1] < 0)
                features['macd_zero_crosses'] = zero_crosses

        # Stochastic Oscillator
        if len(df) >= 20:
            k_period = 14
            d_period = 3

            recent_data = df.tail(k_period + 10)
            lowest_low = recent_data['Low'].rolling(k_period, min_periods=k_period).min()
            highest_high = recent_data['High'].rolling(k_period, min_periods=k_period).max()

            k_percent = ((recent_data['Close'] - lowest_low) / (highest_high - lowest_low)) * 100
            d_percent = k_percent.rolling(d_period, min_periods=d_period).mean()

            if not pd.isna(k_percent.iloc[-1]) and not pd.isna(d_percent.iloc[-1]):
                features['stoch_k'] = k_percent.iloc[-1]
                features['stoch_d'] = d_percent.iloc[-1]
                features['stoch_oversold'] = 1 if k_percent.iloc[-1] < 20 else 0
                features['stoch_overbought'] = 1 if k_percent.iloc[-1] > 80 else 0
                features['stoch_bullish_cross'] = 1 if k_percent.iloc[-1] > d_percent.iloc[-1] else 0

        # Williams %R
        if len(df) >= 20:
            for period in [14, 28]:
                if len(df) >= period:
                    recent_data = df.tail(period)
                    highest_high = recent_data['High'].max()
                    lowest_low = recent_data['Low'].min()

                    williams_r = ((highest_high - current_price) / (highest_high - lowest_low)) * -100
                    features[f'williams_r_{period}'] = williams_r
                    features[f'williams_oversold_{period}'] = 1 if williams_r < -80 else 0
                    features[f'williams_overbought_{period}'] = 1 if williams_r > -20 else 0

        return features

    def _generate_cross_timeframe_patterns(self, data: Dict[str, pd.DataFrame]) -> Dict:
        """Generate cross-timeframe pattern confirmation features"""

        features = {}

        # Trend alignment across timeframes
        trend_signals = {}
        momentum_signals = {}
        volume_signals = {}
        volatility_signals = {}

        for timeframe, df in data.items():
            if len(df) >= 20:
                # Trend signal (MA crossover)
                if len(df) >= 50:
                    ma_short = df['Close'].rolling(10, min_periods=10).mean()
                    ma_long = df['Close'].rolling(20, min_periods=20).mean()

                    if not pd.isna(ma_short.iloc[-1]) and not pd.isna(ma_long.iloc[-1]):
                        trend_signals[timeframe] = 1 if ma_short.iloc[-1] > ma_long.iloc[-1] else 0

                # Momentum signal
                momentum = df['Close'].pct_change(5).iloc[-1]
                if not pd.isna(momentum):
                    momentum_signals[timeframe] = 1 if momentum > 0 else 0

                # Volume signal
                if 'Volume' in df.columns:
                    recent_vol = df['Volume'].iloc[-1]
                    avg_vol = df['Volume'].tail(20).mean()
                    volume_signals[timeframe] = 1 if recent_vol > avg_vol * 1.2 else 0

                # Volatility signal
                if len(df) >= 30:
                    recent_volatility = df['Close'].pct_change().tail(10).std()
                    historical_volatility = df['Close'].pct_change().tail(30).std()
                    if historical_volatility > 0:
                        volatility_signals[timeframe] = 1 if recent_volatility > historical_volatility * 1.1 else 0

        # Multi-timeframe confirmations
        if len(trend_signals) >= 2:
            features['trend_alignment_score'] = sum(trend_signals.values()) / len(trend_signals)
            features['all_trends_bullish'] = 1 if sum(trend_signals.values()) == len(trend_signals) else 0
            features['all_trends_bearish'] = 1 if sum(trend_signals.values()) == 0 else 0

            # Specific timeframe pairs
            if '1d' in trend_signals and '1h' in trend_signals:
                features['daily_hourly_trend_agreement'] = int(trend_signals['1d'] == trend_signals['1h'])

            if '1h' in trend_signals and '15m' in trend_signals:
                features['hourly_15m_trend_agreement'] = int(trend_signals['1h'] == trend_signals['15m'])

        if len(momentum_signals) >= 2:
            features['momentum_alignment_score'] = sum(momentum_signals.values()) / len(momentum_signals)
            features['momentum_confirmation'] = 1 if sum(momentum_signals.values()) >= len(
                momentum_signals) * 0.8 else 0

        if len(volume_signals) >= 2:
            features['volume_confirmation_score'] = sum(volume_signals.values()) / len(volume_signals)
            features['volume_surge_confirmation'] = 1 if sum(volume_signals.values()) >= len(
                volume_signals) * 0.6 else 0

        # Combined signal strength
        all_signals = list(trend_signals.values()) + list(momentum_signals.values()) + list(volume_signals.values())
        if all_signals:
            features['overall_signal_strength'] = sum(all_signals) / len(all_signals)
            features['strong_bullish_confluence'] = 1 if sum(all_signals) >= len(all_signals) * 0.8 else 0
            features['strong_bearish_confluence'] = 1 if sum(all_signals) <= len(all_signals) * 0.2 else 0

        return features

    def _generate_market_structure_features(self, df: pd.DataFrame) -> Dict:
        """Generate market structure and institutional behavior features"""

        features = {}
        current_price = df['Close'].iloc[-1]

        if len(df) < 50:
            return features

        # Swing point analysis for market structure
        try:
            # Find swing highs and lows using scipy
            highs = df['High'].values
            lows = df['Low'].values

            # Find peaks and troughs
            high_peaks, _ = find_peaks(highs, distance=5, prominence=np.std(highs) * 0.5)
            low_troughs, _ = find_peaks(-lows, distance=5, prominence=np.std(lows) * 0.5)

            if len(high_peaks) >= 3:
                # Recent swing highs trend
                recent_swing_highs = df['High'].iloc[high_peaks[-3:]]
                if len(recent_swing_highs) >= 2:
                    swing_high_trend = (recent_swing_highs.iloc[-1] - recent_swing_highs.iloc[0]) / \
                                       recent_swing_highs.iloc[0] * 100
                    features['swing_high_trend_pct'] = swing_high_trend
                    features['rising_swing_highs'] = 1 if swing_high_trend > 2 else 0

                # Current price vs swing highs
                highest_swing = recent_swing_highs.max()
                features['above_swing_high'] = 1 if current_price > highest_swing else 0
                features['swing_high_distance_pct'] = (current_price - highest_swing) / highest_swing * 100

            if len(low_troughs) >= 3:
                # Recent swing lows trend
                recent_swing_lows = df['Low'].iloc[low_troughs[-3:]]
                if len(recent_swing_lows) >= 2:
                    swing_low_trend = (recent_swing_lows.iloc[-1] - recent_swing_lows.iloc[0]) / recent_swing_lows.iloc[
                        0] * 100
                    features['swing_low_trend_pct'] = swing_low_trend
                    features['rising_swing_lows'] = 1 if swing_low_trend > 2 else 0

                # Current price vs swing lows
                lowest_swing = recent_swing_lows.min()
                features['below_swing_low'] = 1 if current_price < lowest_swing else 0
                features['swing_low_distance_pct'] = (current_price - lowest_swing) / lowest_swing * 100

            # Market structure classification
            if len(high_peaks) >= 2 and len(low_troughs) >= 2:
                structure_range = df['High'].iloc[high_peaks[-2:]].max() - df['Low'].iloc[low_troughs[-2:]].min()
                structure_low = df['Low'].iloc[low_troughs[-2:]].min()

                if structure_range > 0:
                    features['structure_position'] = (current_price - structure_low) / structure_range

                    # Structure breakout signals
                    features['structure_breakout'] = 1 if features['structure_position'] > 1.0 else 0
                    features['structure_breakdown'] = 1 if features['structure_position'] < 0.0 else 0

        except Exception as e:
            self.logger.debug(f"Error in swing analysis: {e}")

        # Accumulation/Distribution patterns
        if len(df) >= 50:
            # Money Flow Index
            typical_price = (df['High'] + df['Low'] + df['Close']) / 3
            money_flow = typical_price * df['Volume']

            # Positive and negative money flow
            positive_flow = []
            negative_flow = []

            for i in range(1, len(typical_price)):
                if typical_price.iloc[i] > typical_price.iloc[i - 1]:
                    positive_flow.append(money_flow.iloc[i])
                    negative_flow.append(0)
                else:
                    positive_flow.append(0)
                    negative_flow.append(money_flow.iloc[i])

            positive_flow = pd.Series(positive_flow, index=df.index[1:])
            negative_flow = pd.Series(negative_flow, index=df.index[1:])

            # 14-period MFI
            if len(positive_flow) >= 14:
                positive_mf = positive_flow.tail(14).sum()
                negative_mf = negative_flow.tail(14).sum()

                if negative_mf > 0:
                    money_ratio = positive_mf / negative_mf
                    mfi = 100 - (100 / (1 + money_ratio))
                    features['money_flow_index'] = mfi
                    features['mfi_oversold'] = 1 if mfi < 20 else 0
                    features['mfi_overbought'] = 1 if mfi > 80 else 0

        return features

    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI with proper handling"""
        if len(prices) < window + 5:
            return pd.Series([np.nan] * len(prices), index=prices.index)

        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window, min_periods=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window, min_periods=window).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi


    def _calculate_macd(self, prices: pd.Series, fast=12, slow=26, signal=9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate MACD with proper handling"""
        if len(prices) < slow + signal + 5:
            empty = pd.Series([np.nan] * len(prices), index=prices.index)
            return empty, empty, empty

        ema_fast = prices.ewm(span=fast, min_periods=fast).mean()
        ema_slow = prices.ewm(span=slow, min_periods=slow).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, min_periods=signal).mean()
        histogram = macd_line - signal_line

        return macd_line, signal_line, histogram

    def _calculate_bollinger_bands(self, prices: pd.Series, window: int = 20, std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        if len(prices) < window + 5:
            empty = pd.Series([np.nan] * len(prices), index=prices.index)
            return empty, empty, empty

        sma = prices.rolling(window=window, min_periods=window).mean()
        std = prices.rolling(window=window, min_periods=window).std()
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        return upper_band, lower_band, sma

    def generate_features_for_all_tickers(
            self, target_date: str = None, lookback_days: int = 252, max_tickers: int = None
    ) -> pd.DataFrame:
        """Generate pattern features for all tickers"""

        if target_date is None:
            target_date = datetime.now().strftime('%Y-%m-%d')

        self.logger.info(f"🎯 Generating advanced pattern features for {target_date}")

        tickers = self.get_all_tickers()
        if max_tickers:
            tickers = tickers[:max_tickers]
            self.logger.info(f"📊 Limited to {max_tickers} tickers for processing")

        all_features = []
        successful = 0
        failed = 0

        for i, ticker in enumerate(tickers, 1):
            if i % 50 == 0:
                self.logger.info(f"📈 Progress: {i}/{len(tickers)} ({(i / len(tickers) * 100):.1f}%)")

            try:
                features = self.generate_features_for_ticker(ticker, target_date, lookback_days)

                if features is not None and not features.empty:
                    all_features.append(features)
                    successful += 1
                else:
                    failed += 1

            except Exception as e:
                self.logger.warning(f"❌ Failed {ticker}: {e}")
                failed += 1

        if not all_features:
            self.logger.error("❌ No features generated!")
            return pd.DataFrame()

        combined_features = pd.concat(all_features, ignore_index=True)
        combined_features = self._add_market_context(combined_features, target_date)
        combined_features = self._validate_and_clean_features(combined_features)

        self.logger.info(f"✅ Advanced pattern feature generation complete:")
        self.logger.info(f"   📊 Successful: {successful}/{len(tickers)} ({(successful / len(tickers) * 100):.1f}%)")
        self.logger.info(f"   📈 Feature matrix: {combined_features.shape}")

        return combined_features

    def _add_market_context(self, df: pd.DataFrame, target_date: str) -> pd.DataFrame:
        # Time features
        date_obj=pd.to_datetime(target_date)
        df['day_of_week']=date_obj.dayofweek
        df['month']=date_obj.month
        df['quarter']=date_obj.quarter
        df['day_of_month']=date_obj.day
        df['week_of_year']=date_obj.isocalendar().week
        df['is_monday']=int(date_obj.dayofweek==0)
        df['is_friday']=int(date_obj.dayofweek==4)
        df['is_month_end']=int(date_obj.is_month_end)
        df['is_quarter_end']=int(date_obj.is_quarter_end)
        df['is_year_end']=int(date_obj.month==12 and date_obj.day>25)
        return df

    def _validate_and_clean_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean features for ML model"""

        self.logger.info(f"🧹 Validating and cleaning {df.shape[1] - 2} features...")

        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan)

        # Get feature columns (exclude ticker, date)
        feature_cols = [col for col in df.columns if col not in ['ticker', 'date']]
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns

        # Fill NaN values strategically
        for col in numeric_cols:
            if df[col].isna().sum() > 0:
                if any(keyword in col.lower() for keyword in ['ratio', 'pct', 'distance']):
                    df[col] = df[col].fillna(0)  # Ratios and percentages default to 0
                elif any(keyword in col.lower() for keyword in ['signal', 'above', 'below', 'bullish', 'bearish']):
                    df[col] = df[col].fillna(0)  # Binary signals default to 0
                elif 'alignment' in col.lower() or 'confirmation' in col.lower():
                    df[col] = df[col].fillna(0.5)  # Alignment features default to neutral
                else:
                    # Use median for other features
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val if not pd.isna(median_val) else 0)

        # Remove features with no variance (constant across all tickers)
        constant_features = []
        for col in numeric_cols:
            if col in df.columns and df[col].nunique() <= 1:
                constant_features.append(col)

        if constant_features:
            self.logger.warning(f"🗑️ Removing {len(constant_features)} constant features")
            df = df.drop(columns=constant_features)

        # Cap extreme outliers (beyond 5 standard deviations)
        for col in numeric_cols:
            if col in df.columns:
                q1 = df[col].quantile(0.01)
                q99 = df[col].quantile(0.99)
                df[col] = df[col].clip(q1, q99)  # Clip to 1st and 99th percentiles

        self.logger.info(f"✅ Feature cleaning complete: {df.shape[1] - 2} features retained")

        return df


def get_database_summary(self) -> Dict:
    """Get comprehensive summary of all databases"""

    summary = {
        'timestamp': datetime.now().isoformat(),
        'databases': {},
        'total_tickers': 0,
        'total_records': 0,
        'feature_capabilities': {}
    }

    all_tickers = set()

    for timeframe, db_file in self.db_files.items():
        if db_file.exists():
            try:
                with sqlite3.connect(db_file) as conn:
                    # Get basic stats
                    ticker_result = conn.execute("SELECT DISTINCT ticker FROM price_data").fetchall()
                    tickers = [r[0] for r in ticker_result]

                    count_result = conn.execute("SELECT COUNT(*) FROM price_data").fetchone()
                    price_records = count_result[0] if count_result else 0

                    date_result = conn.execute("SELECT MIN(timestamp), MAX(timestamp) FROM price_data").fetchone()
                    date_range = {'start': date_result[0], 'end': date_result[1]} if date_result[0] else {}

                    all_tickers.update(tickers)

                    summary['databases'][timeframe] = {
                        'file_size_mb': round(db_file.stat().st_size / (1024 * 1024), 1),
                        'tickers': len(tickers),
                        'price_records': price_records,
                        'date_range': date_range,
                        'avg_records_per_ticker': price_records // len(tickers) if tickers else 0
                    }

                    summary['total_records'] += price_records

            except Exception as e:
                summary['databases'][timeframe] = {'error': str(e)}
        else:
            summary['databases'][timeframe] = {'status': 'missing'}

    summary['total_tickers'] = len(all_tickers)

    # Feature capability assessment
    summary['feature_capabilities'] = {
        'support_resistance': True,
        'trend_analysis': True,
        'breakout_detection': True,
        'candlestick_patterns': True,
        'volume_analysis': True,
        'momentum_patterns': True,
        'volatility_analysis': True,
        'cross_timeframe_analysis': len(
            [tf for tf in self.db_files.keys() if (self.db_root / f"trading_data_{tf}.db").exists()]) > 1,
        'market_structure': True,
        'technical_indicators': True
    }

    return summary


def get_feature_descriptions(self) -> Dict:
    """Get descriptions of all generated features"""

    descriptions = {
        # Support & Resistance
        'nearest_resistance': 'Nearest resistance level above current price',
        'resistance_distance_pct': 'Distance to resistance as percentage of current price',
        'resistance_test_count': 'Number of times resistance level has been tested',
        'resistance_strength': 'Strength of resistance (0-1 based on test frequency)',
        'nearest_support': 'Nearest support level below current price',
        'support_distance_pct': 'Distance to support as percentage of current price',
        'support_test_count': 'Number of times support level has been tested',
        'support_strength': 'Strength of support (0-1 based on test frequency)',
        'vwap_distance_pct': 'Distance from Volume Weighted Average Price',
        'above_vwap': '1 if price above VWAP, 0 if below',
        'high_volume_level': 'Price level with highest historical volume',
        'hv_level_distance_pct': 'Distance from high volume level',
        'nearest_round_level': 'Nearest psychological round number level',
        'round_level_distance_pct': 'Distance from round number level',

        # Trend Analysis
        'trend_slope_10d': 'Linear regression slope for 10-day trend',
        'trend_strength_10d': 'R-squared value for trend reliability (0-1)',
        'trend_significance_10d': '1 if trend is statistically significant',
        'higher_highs_ratio_10d': 'Ratio of higher highs in recent period',
        'lower_lows_ratio_10d': 'Ratio of lower lows in recent period',
        'uptrend_pattern_10d': '1 if clear uptrend pattern detected',
        'downtrend_pattern_10d': '1 if clear downtrend pattern detected',
        'sideways_pattern_10d': '1 if sideways pattern detected',
        'price_vs_ma20': 'Price distance from 20-day MA as percentage',
        'above_ma20': '1 if price above 20-day MA',
        'golden_cross_signal': '1 if 20-day MA above 50-day MA',
        'bull_market_signal': '1 if 50-day MA above 200-day MA',

        # Breakout Patterns
        'consolidation_tightness_20d': 'Price range tightness over 20 days',
        'breakout_above_20d': '1 if price breaks above 20-day range',
        'breakdown_below_20d': '1 if price breaks below 20-day range',
        'breakout_strength_20d': 'Strength of breakout as percentage',
        'breakdown_strength_20d': 'Strength of breakdown as percentage',
        'consolidation_position_20d': 'Position within consolidation range (0-1)',
        'breakout_volume_ratio_20d': 'Volume confirmation for breakout',
        'strong_breakout_signal_20d': '1 if strong volume-confirmed breakout',
        'bb_squeeze_ratio': 'Bollinger Band squeeze ratio',
        'bb_squeeze_signal': '1 if bands are squeezed (low volatility)',

        # Volume Analysis
        'volume_trend_slope_20d': 'Volume trend direction over 20 days',
        'volume_vs_avg_20d': 'Current volume vs 20-day average',
        'high_volume_20d': '1 if volume > 1.5x average',
        'low_volume_20d': '1 if volume < 0.5x average',
        'obv_trend_slope': 'On Balance Volume trend direction',
        'obv_bullish': '1 if OBV trend is positive',
        'up_day_volume_ratio': 'Volume on up days vs average',
        'down_day_volume_ratio': 'Volume on down days vs average',
        'volume_bias': 'Volume bias toward up days vs down days',
        'move_volume_confirmation': 'Volume confirmation during price moves',
        'ad_line_trend': 'Accumulation/Distribution line trend',
        'accumulation_signal': '1 if A/D line shows accumulation',

        # Candlestick Patterns
        'avg_body_ratio': 'Average candlestick body size ratio',
        'avg_upper_shadow_ratio': 'Average upper shadow ratio',
        'avg_lower_shadow_ratio': 'Average lower shadow ratio',
        'bullish_candle_ratio': 'Ratio of bullish candles in recent period',
        'doji_pattern_ratio': 'Frequency of doji patterns',
        'hammer_pattern_ratio': 'Frequency of hammer patterns',
        'shooting_star_ratio': 'Frequency of shooting star patterns',
        'bullish_engulfing_count': 'Count of recent bullish engulfing patterns',
        'bearish_engulfing_count': 'Count of recent bearish engulfing patterns',
        'latest_upper_rejection': '1 if latest candle shows upper rejection',
        'latest_lower_support': '1 if latest candle shows lower support',

        # Technical Indicators
        'rsi_14': 'Relative Strength Index (0-100)',
        'rsi_oversold': '1 if RSI indicates oversold (<30)',
        'rsi_overbought': '1 if RSI indicates overbought (>70)',
        'rsi_trend': 'RSI trend direction',
        'rsi_bearish_divergence': '1 if bearish RSI divergence detected',
        'rsi_bullish_divergence': '1 if bullish RSI divergence detected',
        'macd_line': 'MACD line value',
        'macd_signal': 'MACD signal line value',
        'macd_histogram': 'MACD histogram value',
        'macd_bullish_signal': '1 if MACD line above signal',
        'macd_increasing': '1 if MACD momentum increasing',
        'stoch_k': 'Stochastic %K value',
        'stoch_d': 'Stochastic %D value',
        'stoch_oversold': '1 if Stochastic indicates oversold',
        'stoch_overbought': '1 if Stochastic indicates overbought',
        'money_flow_index': 'Money Flow Index (0-100)',
        'mfi_oversold': '1 if MFI indicates oversold (<20)',
        'mfi_overbought': '1 if MFI indicates overbought (>80)',

        # Market Structure
        'swing_high_trend_pct': 'Trend direction of swing highs',
        'swing_low_trend_pct': 'Trend direction of swing lows',
        'above_swing_high': '1 if price above recent swing high',
        'below_swing_low': '1 if price below recent swing low',
        'structure_position': 'Position within market structure range (0-1)',
        'structure_breakout': '1 if breaking above market structure',
        'structure_breakdown': '1 if breaking below market structure',

        # Cross-Timeframe
        'trend_alignment_score': 'Trend alignment across timeframes (0-1)',
        'all_trends_bullish': '1 if all timeframes show bullish trend',
        'all_trends_bearish': '1 if all timeframes show bearish trend',
        'momentum_alignment_score': 'Momentum alignment across timeframes',
        'volume_confirmation_score': 'Volume confirmation across timeframes',
        'overall_signal_strength': 'Combined signal strength across all timeframes',
        'strong_bullish_confluence': '1 if strong bullish signals across timeframes',
        'strong_bearish_confluence': '1 if strong bearish signals across timeframes',
    }

    return descriptions


def export_feature_documentation(self, output_file: str = "feature_documentation.txt"):
    """Export comprehensive feature documentation"""

    descriptions = self.get_feature_descriptions()

    with open(output_file, 'w') as f:
        f.write("ADVANCED PATTERN RECOGNITION FEATURES\n")
        f.write("=" * 80 + "\n\n")
        f.write("This feature set is designed to help ML models learn real trading patterns\n")
        f.write("and generate accurate buy/sell signals based on:\n")
        f.write("• Support and resistance levels\n")
        f.write("• Trend patterns and breakouts\n")
        f.write("• Volume confirmation\n")
        f.write("• Candlestick patterns\n")
        f.write("• Cross-timeframe analysis\n")
        f.write("• Market structure\n\n")

        # Group features by category
        categories = {
            'Support & Resistance Features': [k for k in descriptions.keys() if
                                              any(x in k for x in ['support', 'resistance', 'vwap', 'level'])],
            'Trend Analysis Features': [k for k in descriptions.keys() if
                                        any(x in k for x in ['trend_', 'higher_highs', 'lower_lows', 'ma'])],
            'Breakout Detection Features': [k for k in descriptions.keys() if
                                            any(x in k for x in ['breakout', 'breakdown', 'consolidation', 'squeeze'])],
            'Volume Analysis Features': [k for k in descriptions.keys() if
                                         any(x in k for x in ['volume_', 'obv_', 'ad_line'])],
            'Candlestick Pattern Features': [k for k in descriptions.keys() if
                                             any(x in k for x in ['body_', 'shadow_', 'doji', 'hammer', 'engulfing'])],
            'Technical Indicator Features': [k for k in descriptions.keys() if
                                             any(x in k for x in ['rsi_', 'macd_', 'stoch_', 'williams_', 'mfi_'])],
            'Market Structure Features': [k for k in descriptions.keys() if
                                          any(x in k for x in ['swing_', 'structure_'])],
            'Cross-Timeframe Features': [k for k in descriptions.keys() if
                                         any(x in k for x in ['alignment', 'confirmation', 'confluence'])],
            'Market Context Features': [k for k in descriptions.keys() if
                                        any(x in k for x in ['day_of', 'month', 'quarter', 'is_'])],
        }

        for category, features in categories.items():
            if features:
                f.write(f"\n{category}:\n")
                f.write("-" * len(category) + "\n")
                for feature in sorted(features):
                    f.write(f"{feature:<40}: {descriptions[feature]}\n")

    self.logger.info(f"📖 Feature documentation exported to: {output_file}")


def main():
    """Main function for advanced pattern feature generator"""
    import argparse

    parser = argparse.ArgumentParser(description="Advanced Pattern Recognition Feature Generator")
    parser.add_argument("--db-root", type=str, default="data/db", help="Path to database root directory")
    parser.add_argument("--date", type=str, default=None, help="Target date (YYYY-MM-DD)")
    parser.add_argument("--lookback", type=int, default=252, help="Lookback days for feature generation")
    parser.add_argument("--max-tickers", type=int, default=None, help="Max tickers to process")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging")
    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    try:
        generator = MultiDatabaseFeatureGenerator(args.db_root)
        features = generator.generate_features_for_all_tickers(
            target_date=args.date,
            lookback_days=args.lookback,
            max_tickers=args.max_tickers
        )

        if not features.empty:
            numeric_cols = features.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 5:
                feature_variance = features[numeric_cols].var().sort_values(ascending=False)
                print(f"\n🔍 Top Variable Features:")
                for feature, variance in feature_variance.head(10).items():
                    print(f"   • {feature:<40}: {variance:.6f}")
        else:
            logging.warning("No features returned for any tickers.")

    except Exception as e:
        logging.error(f"❌ Error in feature generation: {e}", exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

