import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging
from ..collectors.yahoo_collector import YahooFinanceCollector

logger = logging.getLogger(__name__)

class MarketSentimentAnalyzer:
    """Analyze market sentiment using major indices"""
    
    MAJOR_INDICES = {
        'SPY': 'S&P 500 ETF',
        'QQQ': 'NASDAQ 100 ETF', 
        'DIA': 'Dow Jones ETF',
        'IWM': 'Russell 2000 ETF',
        'VTI': 'Total Stock Market ETF'
    }
    
    def __init__(self):
        self.collector = YahooFinanceCollector()
        self.sentiment_cache = {}
        
    def get_market_sentiment(self, period: str = "3mo") -> Dict[str, any]:
        """Get comprehensive market sentiment analysis"""
        try:
            sentiment_data = {}
            
            # Collect data for major indices
            for symbol, name in self.MAJOR_INDICES.items():
                data = self.collector.fetch_historical_data(symbol, "1d", period)
                if data is not None:
                    sentiment_data[symbol] = self._analyze_index_sentiment(data, name)
            
            # Calculate overall market sentiment
            overall_sentiment = self._calculate_overall_sentiment(sentiment_data)
            
            return {
                'overall_sentiment': overall_sentiment,
                'individual_indices': sentiment_data,
                'sentiment_score': self._calculate_sentiment_score(sentiment_data),
                'market_regime': self._determine_market_regime(sentiment_data)
            }
            
        except Exception as e:
            logger.error(f"Error calculating market sentiment: {e}")
            return self._get_default_sentiment()
    
    def _analyze_index_sentiment(self, data: pd.DataFrame, name: str) -> Dict[str, any]:
        """Analyze sentiment for individual index"""
        try:
            # Calculate technical indicators for sentiment
            data['SMA_20'] = data['Close'].rolling(window=20).mean()
            data['SMA_50'] = data['Close'].rolling(window=50).mean()
            data['RSI'] = self._calculate_rsi(data['Close'], 14)
            
            latest = data.iloc[-1]
            
            # Trend analysis
            trend = self._determine_trend(data)
            
            # Momentum analysis
            momentum = self._calculate_momentum(data)
            
            # Volatility analysis
            volatility = self._calculate_volatility(data)
            
            return {
                'name': name,
                'current_price': latest['Close'],
                'trend': trend,
                'momentum': momentum,
                'volatility': volatility,
                'rsi': latest['RSI'],
                'above_sma20': latest['Close'] > latest['SMA_20'],
                'above_sma50': latest['Close'] > latest['SMA_50'],
                'sma20_above_sma50': latest['SMA_20'] > latest['SMA_50']
            }
            
        except Exception as e:
            logger.error(f"Error analyzing {name} sentiment: {e}")
            return self._get_default_index_sentiment(name)
    
    def _determine_trend(self, data: pd.DataFrame) -> Dict[str, any]:
        """Determine price trend"""
        latest = data.iloc[-1]
        
        # Short term trend (5 days)
        short_trend = (data['Close'].iloc[-1] / data['Close'].iloc[-5] - 1) * 100
        
        # Medium term trend (20 days)  
        medium_trend = (data['Close'].iloc[-1] / data['Close'].iloc[-20] - 1) * 100
        
        # Long term trend (50 days)
        long_trend = (data['Close'].iloc[-1] / data['Close'].iloc[-50] - 1) * 100 if len(data) >= 50 else 0
        
        return {
            'short_term': self._classify_trend(short_trend),
            'medium_term': self._classify_trend(medium_trend),
            'long_term': self._classify_trend(long_trend),
            'short_term_pct': short_trend,
            'medium_term_pct': medium_trend,
            'long_term_pct': long_trend
        }
    
    def _classify_trend(self, trend_pct: float) -> str:
        """Classify trend based on percentage change"""
        if trend_pct > 2:
            return 'Strong Bullish'
        elif trend_pct > 0.5:
            return 'Bullish'
        elif trend_pct > -0.5:
            return 'Neutral'
        elif trend_pct > -2:
            return 'Bearish'
        else:
            return 'Strong Bearish'
    
    def _calculate_momentum(self, data: pd.DataFrame) -> Dict[str, any]:
        """Calculate momentum indicators"""
        # Rate of change over different periods
        roc_5 = (data['Close'].iloc[-1] / data['Close'].iloc[-5] - 1) * 100
        roc_10 = (data['Close'].iloc[-1] / data['Close'].iloc[-10] - 1) * 100 if len(data) >= 10 else 0
        
        # Volume trend
        volume_trend = data['Volume'].iloc[-5:].mean() / data['Volume'].iloc[-20:-5].mean() if len(data) >= 20 else 1
        
        return {
            'roc_5_day': roc_5,
            'roc_10_day': roc_10,
            'volume_trend': volume_trend,
            'momentum_score': (roc_5 + roc_10) / 2
        }
    
    def _calculate_volatility(self, data: pd.DataFrame) -> Dict[str, any]:
        """Calculate volatility metrics"""
        # Daily returns
        returns = data['Close'].pct_change().dropna()
        
        # Historical volatility (annualized)
        volatility = returns.std() * np.sqrt(252) * 100
        
        # Recent volatility vs historical
        recent_vol = returns.iloc[-10:].std() * np.sqrt(252) * 100
        vol_ratio = recent_vol / volatility if volatility > 0 else 1
        
        return {
            'historical_volatility': volatility,
            'recent_volatility': recent_vol,
            'volatility_ratio': vol_ratio,
            'volatility_regime': 'High' if vol_ratio > 1.5 else 'Low' if vol_ratio < 0.7 else 'Normal'
        }
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_overall_sentiment(self, sentiment_data: Dict) -> str:
        """Calculate overall market sentiment"""
        if not sentiment_data:
            return 'Neutral'
        
        bullish_count = 0
        bearish_count = 0
        total_count = len(sentiment_data)
        
        for symbol, data in sentiment_data.items():
            trend = data.get('trend', {})
            medium_trend = trend.get('medium_term', 'Neutral')
            
            if 'Bullish' in medium_trend:
                bullish_count += 1
            elif 'Bearish' in medium_trend:
                bearish_count += 1
        
        bullish_ratio = bullish_count / total_count
        bearish_ratio = bearish_count / total_count
        
        if bullish_ratio >= 0.6:
            return 'Strong Bullish'
        elif bullish_ratio >= 0.4:
            return 'Bullish'
        elif bearish_ratio >= 0.6:
            return 'Strong Bearish'
        elif bearish_ratio >= 0.4:
            return 'Bearish'
        else:
            return 'Neutral'
    
    def _calculate_sentiment_score(self, sentiment_data: Dict) -> float:
        """Calculate numerical sentiment score (-100 to +100)"""
        if not sentiment_data:
            return 0.0
        
        total_score = 0
        count = 0
        
        for symbol, data in sentiment_data.items():
            trend = data.get('trend', {})
            momentum = data.get('momentum', {})
            
            # Weight different factors
            trend_score = trend.get('medium_term_pct', 0) * 0.5
            momentum_score = momentum.get('momentum_score', 0) * 0.3
            rsi_score = (data.get('rsi', 50) - 50) * 0.2
            
            total_score += trend_score + momentum_score + rsi_score
            count += 1
        
        return np.clip(total_score / count if count > 0 else 0, -100, 100)
    
    def _determine_market_regime(self, sentiment_data: Dict) -> str:
        """Determine current market regime"""
        if not sentiment_data:
            return 'Uncertain'
        
        # Analyze volatility across indices
        high_vol_count = sum(1 for data in sentiment_data.values() 
                           if data.get('volatility', {}).get('volatility_regime') == 'High')
        
        # Analyze trend consistency
        bullish_trends = sum(1 for data in sentiment_data.values()
                           if 'Bullish' in data.get('trend', {}).get('medium_term', ''))
        
        bearish_trends = sum(1 for data in sentiment_data.values()
                           if 'Bearish' in data.get('trend', {}).get('medium_term', ''))
        
        total_indices = len(sentiment_data)
        
        if high_vol_count >= total_indices * 0.6:
            return 'High Volatility'
        elif bullish_trends >= total_indices * 0.7:
            return 'Bull Market'
        elif bearish_trends >= total_indices * 0.7:
            return 'Bear Market'
        elif bullish_trends >= total_indices * 0.5:
            return 'Bullish Consolidation'
        elif bearish_trends >= total_indices * 0.5:
            return 'Bearish Consolidation'
        else:
            return 'Sideways Market'
    
    def _get_default_sentiment(self) -> Dict:
        """Return default sentiment when calculation fails"""
        return {
            'overall_sentiment': 'Neutral',
            'individual_indices': {},
            'sentiment_score': 0.0,
            'market_regime': 'Uncertain'
        }
    
    def _get_default_index_sentiment(self, name: str) -> Dict:
        """Return default index sentiment"""
        return {
            'name': name,
            'current_price': 0,
            'trend': {'short_term': 'Neutral', 'medium_term': 'Neutral', 'long_term': 'Neutral'},
            'momentum': {'momentum_score': 0},
            'volatility': {'volatility_regime': 'Normal'},
            'rsi': 50,
            'above_sma20': False,
            'above_sma50': False,
            'sma20_above_sma50': False
        }

    def get_sector_sentiment(self, sector_etfs: List[str] = None) -> Dict[str, any]:
        """Get sentiment for specific sectors"""
        if sector_etfs is None:
            sector_etfs = ['XLF', 'XLK', 'XLE', 'XLV', 'XLI', 'XLY', 'XLP', 'XLU', 'XLB']
        
        sector_data = {}
        
        for etf in sector_etfs:
            try:
                data = self.collector.fetch_historical_data(etf, "1d", "3mo")
                if data is not None:
                    sector_data[etf] = self._analyze_index_sentiment(data, f"Sector ETF {etf}")
            except Exception as e:
                logger.error(f"Error fetching sector data for {etf}: {e}")
        
        return sector_data