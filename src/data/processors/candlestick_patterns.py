import pandas as pd
import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class CandlestickPatterns:
    """Detect candlestick patterns using custom implementations (NO TA-LIB)"""

    # Pattern mappings with interpretations
    BULLISH_PATTERNS = {
        'HAMMER': 'Potential bullish reversal',
        'INVERTED_HAMMER': 'Potential bullish reversal',
        'BULLISH_ENGULFING': 'Strong bullish reversal',
        'MORNING_STAR': 'Strong bullish reversal',
        'PIERCING_LINE': 'Bullish reversal pattern',
        'DRAGONFLY_DOJI': 'Potential bullish reversal'
    }

    BEARISH_PATTERNS = {
        'SHOOTING_STAR': 'Potential bearish reversal',
        'HANGING_MAN': 'Potential bearish reversal',
        'BEARISH_ENGULFING': 'Strong bearish reversal',
        'EVENING_STAR': 'Strong bearish reversal',
        'DARK_CLOUD': 'Bearish reversal pattern',
        'GRAVESTONE_DOJI': 'Potential bearish reversal'
    }

    NEUTRAL_PATTERNS = {
        'DOJI': 'Indecision in market',
        'SPINNING_TOP': 'Market indecision',
        'INSIDE_BAR': 'Consolidation pattern'
    }

    @staticmethod
    def detect_all_patterns(df: pd.DataFrame) -> pd.DataFrame:
        """Detect all candlestick patterns"""
        df = df.rename(columns=str.lower)  # <--- Add this to normalize column names
        if 'Date' in df.columns and 'Ticker' in df.columns:
            patterns = df[['Date', 'Ticker']].copy()
        else:
            patterns = df.copy()

        try:
            # Add individual pattern detection
            patterns = CandlestickPatterns._detect_bullish_patterns(df, patterns)
            patterns = CandlestickPatterns._detect_bearish_patterns(df, patterns)
            patterns = CandlestickPatterns._detect_neutral_patterns(df, patterns)

            # Add summary columns
            patterns['Bullish_Pattern_Count'] = CandlestickPatterns._count_bullish_patterns(patterns)
            patterns['Bearish_Pattern_Count'] = CandlestickPatterns._count_bearish_patterns(patterns)
            patterns['Pattern_Strength'] = CandlestickPatterns._calculate_pattern_strength(patterns)

            logger.info(f"Detected patterns for {len(patterns)} rows")

        except Exception as e:
            logger.error(f"Error detecting candlestick patterns: {e}")

        return patterns

    @staticmethod
    def _detect_bullish_patterns(df: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
        """Detect bullish candlestick patterns"""
        o, h, l, c = df['Open'], df['High'], df['Low'], df['Close']

        # Calculate basic metrics
        body = np.abs(c - o)
        upper_shadow = h - np.maximum(c, o)
        lower_shadow = np.minimum(c, o) - l
        total_range = h - l

        # Avoid division by zero
        total_range = np.where(total_range == 0, 0.0001, total_range)

        # Hammer pattern
        patterns['HAMMER'] = (
                                     (lower_shadow > 2 * body) &
                                     (upper_shadow < 0.5 * body) &
                                     (body > 0.1 * total_range) &
                                     (total_range > 0)
                             ).astype(int) * 100

        # Inverted Hammer
        patterns['INVERTED_HAMMER'] = (
                                              (upper_shadow > 2 * body) &
                                              (lower_shadow < 0.5 * body) &
                                              (body > 0.1 * total_range) &
                                              (total_range > 0)
                                      ).astype(int) * 100

        # Bullish Engulfing
        prev_body = np.abs(c.shift(1) - o.shift(1))
        curr_body = np.abs(c - o)
        patterns['BULLISH_ENGULFING'] = (
                                                (c.shift(1) < o.shift(1)) &  # Previous candle was bearish
                                                (c > o) &  # Current candle is bullish
                                                (o < c.shift(1)) &  # Current open below previous close
                                                (c > o.shift(1)) &  # Current close above previous open
                                                (curr_body > prev_body)  # Current body larger
                                        ).astype(int) * 100

        # Dragonfly Doji
        patterns['DRAGONFLY_DOJI'] = (
                                             (body < 0.1 * total_range) &  # Very small body
                                             (upper_shadow < 0.1 * total_range) &  # No upper shadow
                                             (lower_shadow > 0.6 * total_range) &  # Long lower shadow
                                             (total_range > 0)
                                     ).astype(int) * 100

        # Morning Star (simplified)
        patterns['MORNING_STAR'] = (
                                           (c.shift(1) < o.shift(1)) &  # Previous candle bearish
                                           (c > o) &  # Current candle bullish
                                           (o < c.shift(1)) &  # Gap down
                                           (c > (o.shift(1) + c.shift(1)) / 2)  # Close above midpoint
                                   ).astype(int) * 100

        # Piercing Line
        patterns['PIERCING_LINE'] = (
                                            (c.shift(1) < o.shift(1)) &  # Previous candle bearish
                                            (c > o) &  # Current candle bullish
                                            (o < c.shift(1)) &  # Open below previous close
                                            (c > (o.shift(1) + c.shift(1)) / 2) &  # Close above midpoint
                                            (c < o.shift(1))  # But below previous open
                                    ).astype(int) * 100

        return patterns

    @staticmethod
    def _detect_bearish_patterns(df: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
        """Detect bearish candlestick patterns"""
        o, h, l, c = df['Open'], df['High'], df['Low'], df['Close']
        body = np.abs(c - o)
        upper_shadow = h - np.maximum(c, o)
        lower_shadow = np.minimum(c, o) - l
        total_range = h - l

        # Avoid division by zero
        total_range = np.where(total_range == 0, 0.0001, total_range)

        # Shooting Star
        patterns['SHOOTING_STAR'] = (
                                            (upper_shadow > 2 * body) &
                                            (lower_shadow < 0.5 * body) &
                                            (body > 0.1 * total_range) &
                                            (c < o) &  # Bearish candle
                                            (total_range > 0)
                                    ).astype(int) * -100

        # Hanging Man
        patterns['HANGING_MAN'] = (
                                          (lower_shadow > 2 * body) &
                                          (upper_shadow < 0.5 * body) &
                                          (body > 0.1 * total_range) &
                                          (c < o) &  # Bearish candle
                                          (total_range > 0)
                                  ).astype(int) * -100

        # Bearish Engulfing
        prev_body = np.abs(c.shift(1) - o.shift(1))
        curr_body = np.abs(c - o)
        patterns['BEARISH_ENGULFING'] = (
                                                (c.shift(1) > o.shift(1)) &  # Previous candle was bullish
                                                (c < o) &  # Current candle is bearish
                                                (o > c.shift(1)) &  # Current open above previous close
                                                (c < o.shift(1)) &  # Current close below previous open
                                                (curr_body > prev_body)  # Current body larger
                                        ).astype(int) * -100

        # Gravestone Doji
        patterns['GRAVESTONE_DOJI'] = (
                                              (body < 0.1 * total_range) &  # Very small body
                                              (lower_shadow < 0.1 * total_range) &  # No lower shadow
                                              (upper_shadow > 0.6 * total_range) &  # Long upper shadow
                                              (total_range > 0)
                                      ).astype(int) * -100

        # Evening Star
        patterns['EVENING_STAR'] = (
                                           (c.shift(1) > o.shift(1)) &  # Previous candle bullish
                                           (c < o) &  # Current candle bearish
                                           (o > c.shift(1)) &  # Gap up
                                           (c < (o.shift(1) + c.shift(1)) / 2)  # Close below midpoint
                                   ).astype(int) * -100

        # Dark Cloud Cover
        patterns['DARK_CLOUD'] = (
                                         (c.shift(1) > o.shift(1)) &  # Previous candle bullish
                                         (c < o) &  # Current candle bearish
                                         (o > h.shift(1)) &  # Open above previous high
                                         (c < (o.shift(1) + c.shift(1)) / 2) &  # Close below midpoint
                                         (c > o.shift(1))  # But above previous open
                                 ).astype(int) * -100

        return patterns

    @staticmethod
    def _detect_neutral_patterns(df: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
        """Detect neutral/indecision patterns"""
        o, h, l, c = df['Open'], df['High'], df['Low'], df['Close']
        body = np.abs(c - o)
        upper_shadow = h - np.maximum(c, o)
        lower_shadow = np.minimum(c, o) - l
        total_range = h - l

        # Avoid division by zero
        total_range = np.where(total_range == 0, 0.0001, total_range)

        # Doji
        patterns['DOJI'] = (
                                   (body < 0.1 * total_range) &
                                   (total_range > 0)
                           ).astype(int) * 50

        # Spinning Top
        patterns['SPINNING_TOP'] = (
                                           (body < 0.3 * total_range) &
                                           (upper_shadow > 0.3 * total_range) &
                                           (lower_shadow > 0.3 * total_range) &
                                           (total_range > 0)
                                   ).astype(int) * 25

        # Inside Bar
        patterns['INSIDE_BAR'] = (
                                         (h < h.shift(1)) &
                                         (l > l.shift(1))
                                 ).astype(int) * 30

        return patterns

    @staticmethod
    def _count_bullish_patterns(patterns: pd.DataFrame) -> pd.Series:
        """Count bullish patterns per row"""
        bullish_cols = [col for col in patterns.columns
                        if any(pattern in col for pattern in CandlestickPatterns.BULLISH_PATTERNS.keys())]
        return (patterns[bullish_cols] > 0).sum(axis=1)

    @staticmethod
    def _count_bearish_patterns(patterns: pd.DataFrame) -> pd.Series:
        """Count bearish patterns per row"""
        bearish_cols = [col for col in patterns.columns
                        if any(pattern in col for pattern in CandlestickPatterns.BEARISH_PATTERNS.keys())]
        return (patterns[bearish_cols] < 0).sum(axis=1)

    @staticmethod
    def _calculate_pattern_strength(patterns: pd.DataFrame) -> pd.Series:
        """Calculate overall pattern strength (-100 to +100)"""
        bullish_strength = patterns['Bullish_Pattern_Count'] * 20
        bearish_strength = patterns['Bearish_Pattern_Count'] * -20
        return np.clip(bullish_strength + bearish_strength, -100, 100)

    @staticmethod
    def get_pattern_interpretation(patterns: pd.DataFrame, index: int) -> Dict[str, str]:
        """Get interpretation of patterns for a specific row"""
        row = patterns.iloc[index]
        interpretations = []

        # Check bullish patterns
        for pattern, meaning in CandlestickPatterns.BULLISH_PATTERNS.items():
            if pattern in patterns.columns and row[pattern] > 0:
                interpretations.append(f"Bullish: {meaning}")

        # Check bearish patterns
        for pattern, meaning in CandlestickPatterns.BEARISH_PATTERNS.items():
            if pattern in patterns.columns and row[pattern] < 0:
                interpretations.append(f"Bearish: {meaning}")

        # Check neutral patterns
        for pattern, meaning in CandlestickPatterns.NEUTRAL_PATTERNS.items():
            if pattern in patterns.columns and row[pattern] != 0:
                interpretations.append(f"Neutral: {meaning}")

        return {
            'patterns_detected': interpretations,
            'overall_bias': 'Bullish' if row['Pattern_Strength'] > 20
            else 'Bearish' if row['Pattern_Strength'] < -20
            else 'Neutral',
            'strength_score': row['Pattern_Strength']
        }