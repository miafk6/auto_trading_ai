import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

def validate_ticker_format(ticker: str) -> bool:
    """Validate ticker symbol format"""
    if not ticker or not isinstance(ticker, str):
        return False
    
    # Basic validation: 1-5 characters, letters only
    return len(ticker) <= 5 and ticker.isalpha() and ticker.isupper()

def clean_ticker_list(tickers: List[str]) -> List[str]:
    """Clean and validate list of ticker symbols"""
    cleaned = []
    
    for ticker in tickers:
        if isinstance(ticker, str):
            clean_ticker = ticker.strip().upper()
            if validate_ticker_format(clean_ticker):
                cleaned.append(clean_ticker)
            else:
                logger.warning(f"Invalid ticker format: {ticker}")
        else:
            logger.warning(f"Non-string ticker: {ticker}")
    
    return list(set(cleaned))  # Remove duplicates

def calculate_returns(prices: pd.Series, periods: List[int] = [1, 5, 10, 20]) -> pd.DataFrame:
    """Calculate returns over multiple periods"""
    returns_df = pd.DataFrame(index=prices.index)
    
    for period in periods:
        returns_df[f'return_{period}d'] = prices.pct_change(periods=period) * 100
    
    return returns_df

def detect_market_hours(timestamps: pd.Series) -> Dict[str, Any]:
    """Detect if data is from regular market hours"""
    if timestamps.empty:
        return {'is_market_hours': False, 'analysis': 'No data'}
    
    # Convert to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(timestamps):
        timestamps = pd.to_datetime(timestamps)
    
    # Extract hours
    hours = timestamps.dt.hour
    
    # Market hours are typically 9:30 AM - 4:00 PM EST (14:30 - 21:00 UTC)
    market_hours_mask = (hours >= 14) & (hours <= 21)
    market_hours_pct = market_hours_mask.mean() * 100
    
    return {
        'is_market_hours': market_hours_pct > 80,
        'market_hours_percentage': market_hours_pct,
        'analysis': f"{market_hours_pct:.1f}% of data is from market hours"
    }

def calculate_volatility_metrics(prices: pd.Series, window: int = 20) -> Dict[str, float]:
    """Calculate various volatility metrics"""
    if len(prices) < window:
        return {'error': f'Insufficient data (need {window}, got {len(prices)})'}
    
    returns = prices.pct_change().dropna()
    
    metrics = {
        'historical_volatility': returns.std() * np.sqrt(252) * 100,  # Annualized
        'rolling_volatility': returns.rolling(window).std().iloc[-1] * np.sqrt(252) * 100,
        'volatility_of_volatility': returns.rolling(window).std().std() * 100,
        'max_drawdown': calculate_max_drawdown(prices),
        'sharpe_ratio': calculate_sharpe_ratio(returns)
    }
    
    return metrics

def calculate_max_drawdown(prices: pd.Series) -> float:
    """Calculate maximum drawdown"""
    peak = prices.expanding().max()
    drawdown = (prices - peak) / peak
    return drawdown.min() * 100

def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Calculate Sharpe ratio"""
    if returns.std() == 0:
        return 0
    
    excess_returns = returns.mean() * 252 - risk_free_rate  # Annualized
    volatility = returns.std() * np.sqrt(252)
    
    return excess_returns / volatility

def resample_data(df: pd.DataFrame, target_freq: str, price_cols: List[str] = None) -> pd.DataFrame:
    """Resample OHLCV data to different frequency"""
    if price_cols is None:
        price_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    
    if not all(col in df.columns for col in price_cols[:4]):  # OHLC required
        raise ValueError(f"Missing required price columns: {price_cols[:4]}")
    
    # Set Date as index for resampling
    df_resampled = df.set_index('Date') if 'Date' in df.columns else df.copy()
    
    # Define aggregation rules
    agg_rules = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last'
    }
    
    if 'Volume' in df.columns:
        agg_rules['Volume'] = 'sum'
    
    # Add other columns (take last value)
    for col in df_resampled.columns:
        if col not in agg_rules:
            agg_rules[col] = 'last'
    
    # Resample
    resampled = df_resampled.resample(target_freq).agg(agg_rules)
    
    # Reset index
    resampled.reset_index(inplace=True)
    
    return resampled

def create_feature_matrix(df: pd.DataFrame, feature_cols: List[str], sequence_length: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    """Create feature matrix for ML models"""
    if len(df) < sequence_length:
        raise ValueError(f"Insufficient data for sequence length {sequence_length}")
    
    # Select and validate feature columns
    available_cols = [col for col in feature_cols if col in df.columns]
    if not available_cols:
        raise ValueError("No feature columns found in dataframe")
    
    logger.info(f"Creating sequences with {len(available_cols)} features, sequence length {sequence_length}")
    
    # Fill NaN values
    feature_data = df[available_cols].fillna(method='ffill').fillna(method='bfill')
    
    # Create sequences
    sequences = []
    indices = []
    
    for i in range(sequence_length, len(feature_data)):
        sequences.append(feature_data.iloc[i-sequence_length:i].values)
        indices.append(i)
    
    return np.array(sequences), np.array(indices)

def generate_summary_stats(df: pd.DataFrame, numeric_cols: List[str] = None) -> Dict[str, Any]:
    """Generate comprehensive summary statistics"""
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    summary = {
        'basic_stats': df[numeric_cols].describe().to_dict(),
        'missing_data': df[numeric_cols].isnull().sum().to_dict(),
        'data_types': df[numeric_cols].dtypes.astype(str).to_dict(),
        'correlation_matrix': df[numeric_cols].corr().to_dict() if len(numeric_cols) > 1 else {}
    }
    
    return summary