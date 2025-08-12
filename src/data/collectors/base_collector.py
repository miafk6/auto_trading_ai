from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
import pandas as pd
from datetime import datetime, timedelta
import time
import logging

logger = logging.getLogger(__name__)

class BaseDataCollector(ABC):
    """Abstract base class for data collectors"""
    
    def __init__(self, rate_limit: int = 5):
        self.rate_limit = rate_limit  # requests per minute
        self.last_request_time = 0
        
    def _rate_limit_check(self):
        """Ensure we don't exceed rate limits"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        min_interval = 60 / self.rate_limit
        
        if time_since_last < min_interval:
            sleep_time = min_interval - time_since_last
            logger.info(f"Rate limiting: sleeping for {sleep_time:.2f} seconds")
            time.sleep(sleep_time)
            
        self.last_request_time = time.time()
    
    @abstractmethod
    def fetch_historical_data(self, 
                            ticker: str, 
                            interval: str = "1d", 
                            period: str = "2y") -> Optional[pd.DataFrame]:
        """Fetch historical data for a ticker"""
        pass
    
    @abstractmethod
    def get_available_timeframes(self) -> List[str]:
        """Get list of supported timeframes"""
        pass
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """Validate that dataframe has required columns and data"""
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        if df is None or df.empty:
            return False
            
        if not all(col in df.columns for col in required_columns):
            logger.error(f"Missing required columns: {required_columns}")
            return False
            
        if df.isnull().any().any():
            logger.warning("Data contains null values")
            
        return True
    
    def fetch_multiple_tickers(self, 
                              tickers: List[str], 
                              interval: str = "1d", 
                              period: str = "2y") -> Dict[str, pd.DataFrame]:
        """Fetch data for multiple tickers"""
        results = {}
        
        for ticker in tickers:
            try:
                self._rate_limit_check()
                data = self.fetch_historical_data(ticker, interval, period)
                
                if self.validate_data(data):
                    results[ticker] = data
                    logger.info(f"Successfully fetched data for {ticker}")
                else:
                    logger.error(f"Invalid data for {ticker}")
                    
            except Exception as e:
                logger.error(f"Error fetching data for {ticker}: {e}")
                continue
        
        return results