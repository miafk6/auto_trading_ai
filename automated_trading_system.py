#!/usr/bin/env python3
"""
Automated Trading System with Alpaca Integration
- Executes trades automatically based on ML recommendations
- Implements risk management and position sizing
- Monitors existing positions and manages exits
- Provides real-time portfolio tracking
"""

import pandas as pd
import numpy as np
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path

# Alpaca Trading API
import alpaca_trade_api as tradeapi
from alpaca_trade_api.rest import TimeFrame

# Import our recommendation system
from daily_recommendation_system import DailyRecommendationSystem


class AutomatedTradingSystem:
    """Automated trading system that executes ML-based recommendations"""

    def __init__(self,
                 alpaca_api_key: str,
                 alpaca_secret_key: str,
                 alpaca_base_url: str = "https://paper-api.alpaca.markets",  # Paper trading by default
                 db_path: str = "data/trading_data.db"):

        # Initialize Alpaca API
        self.api = tradeapi.REST(
            alpaca_api_key,
            alpaca_secret_key,
            alpaca_base_url,
            api_version='v2'
        )

        # Initialize recommendation system
        self.recommendation_system = DailyRecommendationSystem(db_path)

        self.logger = logging.getLogger(__name__)

        # Trading configuration
        self.config = {
            'max_positions': 20,  # Maximum number of positions
            'max_portfolio_risk': 0.95,  # Maximum portfolio utilization
            'min_position_size': 100,  # Minimum position size in dollars
            'max_position_size': 5000,  # Maximum position size in dollars
            'stop_loss_pct': 0.02,  # 2% stop loss
            'take_profit_pct': 0.05,  # 5% take profit
            'position_check_interval': 300,  # Check positions every 5 minutes
            'market_hours_only': True,  # Only trade during market hours
            'dry_run': False,  # Set to True for testing without real trades
        }

        # Track current positions and orders
        self.active_positions = {}
        self.pending_orders = {}

        # Performance tracking
        self.trade_log = []
        self.daily_pnl = []

        # Validate API connection
        self._validate_api_connection()

    def _validate_api_connection(self):
        """Validate Alpaca API connection"""

        try:
            account = self.api.get_account()
            self.logger.info(f"✅ Connected to Alpaca API")
            self.logger.info(f"   Account ID: {account.id}")
            self.logger.info(f"   Buying Power: ${float(account.buying_power):,.2f}")
            self.logger.info(f"   Portfolio Value: ${float(account.portfolio_value):,.2f}")

            # Check if account can trade
            if account.trading_blocked:
                raise ValueError("❌ Trading is blocked on this account!")

        except Exception as e:
            self.logger.error(f"❌ Failed to connect to Alpaca API: {e}")
            raise

    def is_market_open(self) -> bool:
        """Check if market is currently open"""

        try:
            clock = self.api.get_clock()
            return clock.is_open
        except Exception as e:
            self.logger.error(f"Error checking market status: {e}")
            return False

    def get_portfolio_status(self) -> Dict:
        """Get current portfolio status"""

        try:
            account = self.api.get_account()
            positions = self.api.list_positions()

            portfolio_value = float(account.portfolio_value)
            cash = float(account.cash)
            buying_power = float(account.buying_power)

            # Calculate current positions value
            positions_data = []
            total_position_value = 0

            for position in positions:
                position_value = float(position.market_value)
                total_position_value += position_value

                pnl = float(position.unrealized_pl)
                pnl_pct = float(position.unrealized_plpc)

                positions_data.append({
                    'symbol': position.symbol,
                    'qty': float(position.qty),
                    'market_value': position_value,
                    'avg_entry_price': float(position.avg_entry_price),
                    'current_price': float(position.current_price),
                    'unrealized_pnl': pnl,
                    'unrealized_pnl_pct': pnl_pct,
                    'side': position.side
                })

            return {
                'portfolio_value': portfolio_value,
                'cash': cash,
                'buying_power': buying_power,
                'positions_value': total_position_value,
                'positions_count': len(positions),
                'positions': positions_data,
                'utilization_pct': (total_position_value / portfolio_value) if portfolio_value > 0 else 0
            }

        except Exception as e:
            self.logger.error(f"Error getting portfolio status: {e}")
            return {}

    def execute_daily_strategy(self) -> Dict:
        """Execute daily trading strategy based on ML recommendations"""

        self.logger.info("🚀 Starting daily trading strategy execution...")

        if not self.is_market_open() and self.config['market_hours_only']:
            self.logger.info("📅 Market is closed. Skipping strategy execution.")
            return {'status': 'market_closed'}

        try:
            # Step 1: Get latest recommendations
            recommendations = self._get_latest_recommendations()
            if not recommendations:
                self.logger.warning("⚠️ No recommendations available")
                return {'status': 'no_recommendations'}

            # Step 2: Review current portfolio
            portfolio = self.get_portfolio_status()

            # Step 3: Close underperforming positions
            self._manage_existing_positions(portfolio)

            # Step 4: Execute new trades based on recommendations
            execution_results = self._execute_new_trades(recommendations, portfolio)

            # Step 5: Set stop losses and take profits
            self._set_risk_management_orders()

            # Step 6: Update tracking
            self._update_performance_tracking()

            summary = {
                'status': 'completed',
                'timestamp': datetime.now().isoformat(),
                'recommendations_processed': len(recommendations),
                'new_positions': execution_results.get('new_positions', 0),
                'closed_positions': execution_results.get('closed_positions', 0),
                'portfolio_value': portfolio.get('portfolio_value', 0),
                'cash_remaining': portfolio.get('cash', 0),
                'portfolio_utilization': f"{portfolio.get('utilization_pct', 0):.1%}"
            }

            self.logger.info(f"✅ Daily strategy execution completed: {summary}")
            return summary

        except Exception as e:
            self.logger.error(f"❌ Error executing daily strategy: {e}")
            return {'status': 'error', 'error': str(e)}

    def _get_latest_recommendations(self) -> List[Dict]:
        """Get latest ML recommendations"""

        try:
            report = self.recommendation_system.get_latest_recommendations()
            recommendations = report.get('recommendations', [])

            # Filter recommendations for trading
            filtered_recs = []
            for rec in recommendations:
                # Only include high-confidence recommendations
                confidence = float(rec.get('confidence', '0'))
                predicted_return = float(rec.get('predicted_return', '0%').strip('%')) / 100

                if confidence > 0.5 and predicted_return > 0.015:  # 1.5% minimum expected return
                    filtered_recs.append(rec)

            self.logger.info(f"📊 Got {len(filtered_recs)} filtered recommendations from {len(recommendations)} total")
            return filtered_recs

        except Exception as e:
            self.logger.error(f"Error getting recommendations: {e}")
            return []

    def _manage_existing_positions(self, portfolio: Dict):
        """Manage existing positions - close underperformers or take profits"""

        positions = portfolio.get('positions', [])
        if not positions:
            return

        self.logger.info(f"🔍 Managing {len(positions)} existing positions...")

        for position in positions:
            symbol = position['symbol']
            pnl_pct = position['unrealized_pnl_pct']
            current_price = position['current_price']
            avg_entry = position['avg_entry_price']
            qty = position['qty']

            # Check for stop loss trigger
            if pnl_pct < -self.config['stop_loss_pct']:
                self.logger.info(f"🛑 Stop loss triggered for {symbol}: {pnl_pct:.2%} loss")
                self._close_position(symbol, qty, "stop_loss")

            # Check for take profit trigger
            elif pnl_pct > self.config['take_profit_pct']:
                self.logger.info(f"💰 Take profit triggered for {symbol}: {pnl_pct:.2%} profit")
                self._close_position(symbol, qty, "take_profit")

            # Check for stale positions (held too long)
            elif self._is_position_stale(symbol):
                self.logger.info(f"⏰ Closing stale position: {symbol}")
                self._close_position(symbol, qty, "stale_position")

    def _execute_new_trades(self, recommendations: List[Dict], portfolio: Dict) -> Dict:
        """Execute new trades based on recommendations"""

        available_cash = portfolio.get('cash', 0)
        current_positions = len(portfolio.get('positions', []))
        max_new_positions = self.config['max_positions'] - current_positions

        if max_new_positions <= 0:
            self.logger.info("🚫 Maximum positions reached. No new trades.")
            return {'new_positions': 0}

        self.logger.info(f"💵 Available cash: ${available_cash:,.2f}")
        self.logger.info(f"📈 Planning to open up to {max_new_positions} new positions")

        new_positions = 0
        total_allocated = 0

        # Calculate position size for each recommendation
        for i, rec in enumerate(recommendations[:max_new_positions]):
            symbol = rec['ticker']

            # Skip if we already have a position
            if self._has_position(symbol):
                continue

            # Calculate position size
            position_size = self._calculate_position_size(rec, available_cash - total_allocated)

            if position_size < self.config['min_position_size']:
                self.logger.info(f"⚠️ Position size too small for {symbol}: ${position_size:.2f}")
                continue

            # Execute the trade
            if self._execute_buy_order(symbol, position_size, rec):
                new_positions += 1
                total_allocated += position_size
                self.logger.info(f"✅ Opened position {new_positions}: {symbol} (${position_size:,.2f})")

            # Safety check - don't use all available cash
            if total_allocated > available_cash * 0.9:
                self.logger.info("💡 Near cash limit. Stopping new positions.")
                break

        return {'new_positions': new_positions, 'total_allocated': total_allocated}

    def _calculate_position_size(self, recommendation: Dict, available_cash: float) -> float:
        """Calculate appropriate position size for a recommendation"""

        # Get position size from recommendation
        rec_position_size = float(recommendation.get('position_size', '2%').strip('%')) / 100

        # Base position size on available cash and recommendation
        base_size = available_cash * rec_position_size

        # Apply confidence multiplier
        confidence = float(recommendation.get('confidence', '0.5'))
        confidence_multiplier = min(confidence * 2, 1.5)  # Max 1.5x multiplier

        position_size = base_size * confidence_multiplier

        # Apply limits
        position_size = max(position_size, self.config['min_position_size'])
        position_size = min(position_size, self.config['max_position_size'])
        position_size = min(position_size, available_cash * 0.1)  # Max 10% per position

        return position_size

    def _execute_buy_order(self, symbol: str, position_size: float, recommendation: Dict) -> bool:
        """Execute a buy order for a stock"""

        if self.config['dry_run']:
            self.logger.info(f"🧪 DRY RUN: Would buy ${position_size:.2f} of {symbol}")
            return True

        try:
            # Get current price
            latest_quote = self.api.get_latest_trade(symbol)
            current_price = latest_quote.price

            # Calculate quantity
            qty = int(position_size / current_price)

            if qty < 1:
                self.logger.warning(f"⚠️ Calculated quantity < 1 for {symbol}")
                return False

            # Place market order
            order = self.api.submit_order(
                symbol=symbol,
                qty=qty,
                side='buy',
                type='market',
                time_in_force='day'
            )

            # Log the trade
            trade_record = {
                'timestamp': datetime.now().isoformat(),
                'symbol': symbol,
                'action': 'buy',
                'qty': qty,
                'price': current_price,
                'total_value': qty * current_price,
                'reasoning': recommendation.get('reasoning', ''),
                'confidence': recommendation.get('confidence', ''),
                'order_id': order.id
            }

            self.trade_log.append(trade_record)
            self.pending_orders[order.id] = trade_record

            self.logger.info(f"📈 BUY order placed: {qty} shares of {symbol} at ~${current_price:.2f}")
            return True

        except Exception as e:
            self.logger.error(f"❌ Error placing buy order for {symbol}: {e}")
            return False

    def _close_position(self, symbol: str, qty: float, reason: str) -> bool:
        """Close a position"""

        if self.config['dry_run']:
            self.logger.info(f"🧪 DRY RUN: Would close {qty} shares of {symbol} ({reason})")
            return True

        try:
            # Place market sell order
            order = self.api.submit_order(
                symbol=symbol,
                qty=abs(qty),
                side='sell',
                type='market',
                time_in_force='day'
            )

            self.logger.info(f"📉 SELL order placed: {qty} shares of {symbol} ({reason})")
            return True

        except Exception as e:
            self.logger.error(f"❌ Error closing position for {symbol}: {e}")
            return False

    def _has_position(self, symbol: str) -> bool:
        """Check if we currently have a position in a symbol"""

        try:
            position = self.api.get_position(symbol)
            return float(position.qty) != 0
        except:
            return False

    def _is_position_stale(self, symbol: str, max_days: int = 5) -> bool:
        """Check if a position has been held too long"""

        # Simple implementation - in production, you'd track position open dates
        # For now, assume positions older than max_days should be closed
        return False  # Placeholder

    def _set_risk_management_orders(self):
        """Set stop loss and take profit orders for open positions"""

        try:
            positions = self.api.list_positions()

            for position in positions:
                symbol = position.symbol
                qty = float(position.qty)
                current_price = float(position.current_price)

                if qty > 0:  # Only for long positions
                    # Calculate stop loss and take profit levels
                    stop_loss_price = current_price * (1 - self.config['stop_loss_pct'])
                    take_profit_price = current_price * (1 + self.config['take_profit_pct'])

                    # Check if orders already exist
                    existing_orders = self.api.list_orders(status='open', symbols=[symbol])
                    has_stop_loss = any(order.order_type == 'stop' for order in existing_orders)
                    has_take_profit = any(order.order_type == 'limit' for order in existing_orders)

                    # Place stop loss if not exists
                    if not has_stop_loss and not self.config['dry_run']:
                        try:
                            self.api.submit_order(
                                symbol=symbol,
                                qty=qty,
                                side='sell',
                                type='stop',
                                stop_price=stop_loss_price,
                                time_in_force='gtc'
                            )
                            self.logger.info(f"🛑 Stop loss set for {symbol} at ${stop_loss_price:.2f}")
                        except Exception as e:
                            self.logger.warning(f"Failed to set stop loss for {symbol}: {e}")

                    # Place take profit if not exists
                    if not has_take_profit and not self.config['dry_run']:
                        try:
                            self.api.submit_order(
                                symbol=symbol,
                                qty=qty,
                                side='sell',
                                type='limit',
                                limit_price=take_profit_price,
                                time_in_force='gtc'
                            )
                            self.logger.info(f"💰 Take profit set for {symbol} at ${take_profit_price:.2f}")
                        except Exception as e:
                            self.logger.warning(f"Failed to set take profit for {symbol}: {e}")

        except Exception as e:
            self.logger.error(f"Error setting risk management orders: {e}")

    def _update_performance_tracking(self):
        """Update performance tracking metrics"""

        try:
            portfolio = self.get_portfolio_status()

            daily_record = {
                'date': datetime.now().strftime('%Y-%m-%d'),
                'portfolio_value': portfolio.get('portfolio_value', 0),
                'cash': portfolio.get('cash', 0),
                'positions_count': portfolio.get('positions_count', 0),
                'positions_value': portfolio.get('positions_value', 0),
                'utilization': portfolio.get('utilization_pct', 0)
            }

            self.daily_pnl.append(daily_record)

            # Save to file
            Path("data/performance").mkdir(exist_ok=True)

            # Save daily PnL
            pd.DataFrame(self.daily_pnl).to_csv("data/performance/daily_pnl.csv", index=False)

            # Save trade log
            if self.trade_log:
                pd.DataFrame(self.trade_log).to_csv("data/performance/trade_log.csv", index=False)

        except Exception as e:
            self.logger.error(f"Error updating performance tracking: {e}")

    def get_performance_summary(self) -> Dict:
        """Get performance summary"""

        portfolio = self.get_portfolio_status()

        if not self.daily_pnl:
            return portfolio

        # Calculate performance metrics
        df = pd.DataFrame(self.daily_pnl)

        if len(df) > 1:
            initial_value = df['portfolio_value'].iloc[0]
            current_value = df['portfolio_value'].iloc[-1]
            total_return = (current_value - initial_value) / initial_value if initial_value > 0 else 0

            # Daily returns
            df['daily_return'] = df['portfolio_value'].pct_change()

            performance = {
                'total_return': total_return,
                'total_return_pct': f"{total_return:.2%}",
                'avg_daily_return': df['daily_return'].mean(),
                'volatility': df['daily_return'].std(),
                'sharpe_ratio': df['daily_return'].mean() / df['daily_return'].std() if df[
                                                                                            'daily_return'].std() > 0 else 0,
                'max_drawdown': (df['portfolio_value'] / df['portfolio_value'].cummax() - 1).min(),
                'total_trades': len(self.trade_log),
                'current_positions': portfolio.get('positions_count', 0)
            }
        else:
            performance = {'message': 'Insufficient data for performance calculation'}

        return {**portfolio, 'performance': performance}

    def run_continuous_monitoring(self, check_interval: int = 300):
        """Run continuous monitoring during market hours"""

        self.logger.info(f"🔄 Starting continuous monitoring (check every {check_interval}s)")

        while True:
            try:
                if self.is_market_open():
                    # Check positions and manage risk
                    portfolio = self.get_portfolio_status()
                    self._manage_existing_positions(portfolio)

                    # Update performance tracking
                    self._update_performance_tracking()

                    # Log status
                    self.logger.info(f"📊 Portfolio: ${portfolio.get('portfolio_value', 0):,.2f} | "
                                     f"Positions: {portfolio.get('positions_count', 0)} | "
                                     f"Cash: ${portfolio.get('cash', 0):,.2f}")
                else:
                    self.logger.info("💤 Market closed. Waiting...")

                # Wait for next check
                time.sleep(check_interval)

            except KeyboardInterrupt:
                self.logger.info("🛑 Monitoring stopped by user")
                break
            except Exception as e:
                self.logger.error(f"❌ Error in monitoring loop: {e}")
                time.sleep(60)  # Wait 1 minute before retrying


def main():
    """Main function to run the automated trading system"""

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/trading_system.log'),
            logging.StreamHandler()
        ]
    )

    # Alpaca API credentials (use environment variables in production)
    import os

    ALPACA_API_KEY = os.getenv('ALPACA_API_KEY', 'your_api_key_here')
    ALPACA_SECRET_KEY = os.getenv('ALPACA_SECRET_KEY', 'your_secret_key_here')

    if ALPACA_API_KEY == 'your_api_key_here':
        print("❌ Please set your Alpaca API credentials!")
        print("   Set environment variables: ALPACA_API_KEY and ALPACA_SECRET_KEY")
        return

    try:
        # Initialize trading system
        trading_system = AutomatedTradingSystem(
            alpaca_api_key=ALPACA_API_KEY,
            alpaca_secret_key=ALPACA_SECRET_KEY,
            alpaca_base_url="https://paper-api.alpaca.markets",  # Paper trading
            db_path="data/trading_data.db"
        )

        # Get portfolio status
        portfolio = trading_system.get_portfolio_status()
        print(f"\n📊 Portfolio Status:")
        print(f"   Portfolio Value: ${portfolio.get('portfolio_value', 0):,.2f}")
        print(f"   Cash Available: ${portfolio.get('cash', 0):,.2f}")
        print(f"   Active Positions: {portfolio.get('positions_count', 0)}")

        # Execute daily strategy
        print(f"\n🚀 Executing daily strategy...")
        result = trading_system.execute_daily_strategy()

        if result.get('status') == 'completed':
            print(f"✅ Strategy execution completed!")
            print(f"   New positions: {result.get('new_positions', 0)}")
            print(f"   Portfolio value: ${result.get('portfolio_value', 0):,.2f}")
            print(f"   Utilization: {result.get('portfolio_utilization', '0%')}")
        else:
            print(f"❌ Strategy execution failed: {result.get('error', 'Unknown error')}")

        # Show performance summary
        performance = trading_system.get_performance_summary()
        if 'performance' in performance:
            perf = performance['performance']
            print(f"\n📈 Performance Summary:")
            print(f"   Total Return: {perf.get('total_return_pct', 'N/A')}")
            print(f"   Total Trades: {perf.get('total_trades', 0)}")
            print(f"   Sharpe Ratio: {perf.get('sharpe_ratio', 0):.3f}")

        # Ask if user wants continuous monitoring
        response = input(f"\n🔄 Start continuous monitoring? (y/n): ")
        if response.lower() == 'y':
            trading_system.run_continuous_monitoring()

    except Exception as e:
        print(f"❌ System error: {e}")


if __name__ == "__main__":
    main()
