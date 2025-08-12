"""
Enhanced Alpaca Live Trading Bridge - Production Ready
"""

import os, asyncio, aiohttp, logging, signal, sys
from collections import defaultdict, deque
from datetime import datetime, timezone, timedelta
from typing import List, Optional
from dotenv import load_dotenv
import pandas as pd
from pathlib import Path

try:
    from alpaca.data.live import StockDataStream
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.data.enums import DataFeed as AlpacaDataFeed
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    AlpacaDataFeed = None
    logging.error("Alpaca SDK not available. pip install alpaca-py")
    sys.exit(1)

load_dotenv()

def get_trained_tickers():
    """Get tickers from trained model data"""
    try:
        # Option 1: From environment (manual override)
        env_tickers = os.getenv("TICKERS")
        if env_tickers:
            return [t.strip().upper() for t in env_tickers.split(",") if t.strip()]

        # Option 2: From models directory
        models_dir = os.getenv("ML_MODEL_DIR", "models")  # Default to models/

        print(f"Looking for trained models in: {models_dir}")

        if os.path.exists(models_dir):
            # First try to get tickers from model filenames
            tickers = get_tickers_from_model_files(models_dir)
            if tickers:
                print(f"Found {len(tickers)} tickers from model files: {tickers[:10]}...")
                return tickers

            # Then try to scan for any CSV/data files
            tickers = scan_training_data_for_tickers(models_dir)
            if tickers:
                print(f"Found {len(tickers)} tickers in training data: {tickers[:10]}...")
                return tickers

        # Option 3: Try data directory as fallback
        data_paths = ["./data", "./data/processed_features", "./dataset"]
        for path in data_paths:
            if os.path.exists(path):
                print(f"Checking fallback path: {path}")
                tickers = scan_training_data_for_tickers(path)
                if tickers:
                    print(f"Found {len(tickers)} tickers in {path}: {tickers[:10]}...")
                    return tickers

        print("Warning: Could not find any trained tickers")
        print(f"Checked paths: {models_dir}, {data_paths}")
        return ["AAPL", "MSFT", "TSLA"]

    except Exception as e:
        print(f"Error loading trained tickers: {e}")
        return ["AAPL", "MSFT", "TSLA"]


def get_tickers_from_model_files(models_dir):
    """Extract tickers from model filenames"""
    try:
        from pathlib import Path

        tickers = set()
        models_path = Path(models_dir)

        # Look for model files (common patterns)
        model_patterns = [
            "**/*_models.pkl",
            "**/*_model.pkl",
            "**/*.pkl",
            "**/*.joblib",
            "**/*.h5",
            "**/*.pt"
        ]

        for pattern in model_patterns:
            for model_file in models_path.glob(pattern):
                filename = model_file.stem
                print(f"Found model file: {filename}")

                # Try to extract ticker from filename
                # Common patterns: "AAPL_15m_models", "bundle_20240801_MSFT_15m_models", etc.
                parts = filename.split('_')
                for part in parts:
                    part = part.upper().strip()
                    # Check if this part looks like a ticker (1-5 letters, no numbers)
                    if len(part) >= 1 and len(part) <= 5 and part.isalpha():
                        # Common stock tickers pattern
                        if part not in ['MODELS', 'MODEL', 'BUNDLE', 'FEATURES', 'DATA']:
                            tickers.add(part)

        return sorted(list(tickers))[:50]  # Limit to 50 tickers

    except Exception as e:
        print(f"Error extracting tickers from model files: {e}")
        return []


def scan_training_data_for_tickers(feature_dir):
    """Scan training data files to find available tickers"""
    try:
        import pandas as pd
        from pathlib import Path

        tickers = set()
        feature_path = Path(feature_dir)

        print(f"Scanning directory: {feature_path}")

        # Look for CSV files
        csv_files = list(feature_path.glob("**/*.csv"))
        print(f"Found {len(csv_files)} CSV files")

        for csv_file in csv_files[:10]:  # Limit to first 10 files for speed
            try:
                print(f"Reading: {csv_file.name}")
                # Read just the first few rows to get ticker column
                df = pd.read_csv(csv_file, nrows=100)

                print(f"Columns: {list(df.columns)[:10]}")  # Show first 10 columns

                # Look for ticker/symbol columns
                ticker_cols = [col for col in df.columns if col.lower() in ['ticker', 'symbol', 'asset', 'stock']]
                if ticker_cols:
                    ticker_col = ticker_cols[0]
                    ticker_values = df[ticker_col].dropna().astype(str).str.upper().unique()
                    print(f"Found tickers in {ticker_col}: {list(ticker_values)[:10]}")
                    tickers.update(ticker_values)
                else:
                    print(f"No ticker column found in {csv_file.name}")

            except Exception as e:
                print(f"Could not read {csv_file}: {e}")
                continue

        # Clean and filter tickers
        valid_tickers = []
        for ticker in sorted(tickers):
            # Basic validation - stock ticker pattern
            if len(ticker) >= 1 and len(ticker) <= 5 and ticker.replace('.', '').isalpha():
                valid_tickers.append(ticker)

        print(f"Valid tickers found: {valid_tickers}")
        return valid_tickers[:50]  # Limit to first 50 for performance

    except Exception as e:
        print(f"Error scanning training data: {e}")
        return []

class Config:
    ALPACA_KEY = os.getenv("ALPACA_KEY_ID")
    ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY")
    ALPACA_PAPER = os.getenv("ALPACA_PAPER", "true").lower() == "true"
    DATA_FEED = os.getenv("ALPACA_DATA_FEED", "iex")

    BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:5000")
    BACKEND_TIMEOUT = int(os.getenv("BACKEND_TIMEOUT", "30"))

    # This will be set after the class definition
    TICKERS = []  # Placeholder

    TIMEFRAMES = [tf.strip().lower() for tf in os.getenv("TIMEFRAMES", "5m,15m,1h,1d,1wk").split(",") if tf.strip()]
    POSITION_USD = float(os.getenv("POSITION_USD", "1000"))
    ENABLE_TRADING = os.getenv("ENABLE_TRADING", "false").lower() == "true"

    MAX_DAILY_TRADES = int(os.getenv("MAX_DAILY_TRADES", "10"))
    MAX_POSITION_SIZE = float(os.getenv("MAX_POSITION_SIZE", "5000"))
    STOP_LOSS_PCT = float(os.getenv("STOP_LOSS_PCT", "0.05"))
    MAX_LOSS_PER_DAY = float(os.getenv("MAX_LOSS_PER_DAY", "1000"))

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
    HEARTBEAT_INTERVAL = int(os.getenv("HEARTBEAT_INTERVAL", "60"))
    RECONNECT_DELAY = int(os.getenv("RECONNECT_DELAY", "30"))
    MAX_RECONNECT_ATTEMPTS = int(os.getenv("MAX_RECONNECT_ATTEMPTS", "5"))

# Set TICKERS after class definition
Config.TICKERS = get_trained_tickers()
print(f"Using {len(Config.TICKERS)} tickers: {Config.TICKERS}")





def setup_logging():
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(level=getattr(logging, Config.LOG_LEVEL),
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler('logs/bridge.log'),
                                  logging.FileHandler(f'logs/bridge_{datetime.now().strftime("%Y%m%d")}.log')])
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('aiohttp').setLevel(logging.WARNING)
    return logging.getLogger(__name__)

logger = setup_logging()

TF_TO_MINUTES = {"5m":5, "15m":15, "1h":60}
DAILY_TIMEFRAMES = {"1d", "1wk"}

class BarAggregator:
    def __init__(self, timeframe:str):
        self.timeframe = timeframe
        self.current_bucket_key = None
        self.current_ohlcv = None
        self.completed_bars = deque(maxlen=100)

    def _get_bucket_key(self, timestamp:pd.Timestamp)->pd.Timestamp:
        if self.timeframe in TF_TO_MINUTES:
            minutes = TF_TO_MINUTES[self.timeframe]
            return timestamp.floor(f"{minutes}T")
        elif self.timeframe == "1d":
            return timestamp.floor("D")
        elif self.timeframe == "1wk":
            start_of_week = timestamp - pd.Timedelta(days=timestamp.weekday())
            return start_of_week.floor("D")
        else:
            raise ValueError(f"Unsupported timeframe: {self.timeframe}")

    def add_minute_bar(self, bar:dict)->List[dict]:
        try:
            timestamp = pd.Timestamp(bar["time"], unit="s", tz="UTC")
            bucket_key = self._get_bucket_key(timestamp)
            if self.current_bucket_key is None or bucket_key != self.current_bucket_key:
                completed = []
                if self.current_ohlcv is not None:
                    done = dict(self.current_ohlcv)
                    done["time"] = int(self.current_bucket_key.timestamp())
                    completed.append(done)
                    self.completed_bars.append(done)
                self.current_bucket_key = bucket_key
                self.current_ohlcv = {"open":bar["open"],"high":bar["high"],"low":bar["low"],"close":bar["close"],"volume":bar.get("volume",0)}
                return completed
            else:
                self.current_ohlcv["high"] = max(self.current_ohlcv["high"], bar["high"])
                self.current_ohlcv["low"]  = min(self.current_ohlcv["low"],  bar["low"])
                self.current_ohlcv["close"] = bar["close"]
                self.current_ohlcv["volume"] += bar.get("volume",0)
                return []
        except Exception as e:
            logger.error(f"Aggregator error ({self.timeframe}): {e}")
            return []

class RiskManager:
    def __init__(self):
        self.daily_trades = 0; self.daily_pnl = 0.0
        self.last_reset_date = datetime.now(timezone.utc).date()
        self.open_positions = {}; from collections import deque as dq; self.recent_orders = dq(maxlen=100)
    def reset_daily_counters_if_needed(self):
        d = datetime.now(timezone.utc).date()
        if d != self.last_reset_date:
            logger.info(f"Resetting daily counters. Trades={self.daily_trades}, PnL=${self.daily_pnl:.2f}")
            self.daily_trades = 0; self.daily_pnl = 0.0; self.last_reset_date = d
    def can_place_trade(self, symbol:str, side:str, notional:float):
        self.reset_daily_counters_if_needed()
        if self.daily_trades >= Config.MAX_DAILY_TRADES: return False, "Daily trade limit reached"
        if self.daily_pnl <= -Config.MAX_LOSS_PER_DAY: return False, "Daily loss limit reached"
        if notional > Config.MAX_POSITION_SIZE: return False, "Position size too large"
        pos = self.open_positions.get(symbol)
        if pos and ((side=="BUY" and pos["side"]=="long") or (side=="SELL" and pos["side"]=="short")):
            return False, f"Already {pos['side']} {symbol}"
        return True, "OK"
    def record_trade(self, symbol, side, notional, price):
        self.daily_trades += 1
        if side == "BUY":
            self.open_positions[symbol] = {"side":"long","entry_price":price,"notional":notional,"timestamp":datetime.now(timezone.utc)}
        elif side == "SELL" and symbol in self.open_positions:
            pos = self.open_positions[symbol]
            if pos["side"] == "long":
                pnl = (price - pos["entry_price"]) / pos["entry_price"] * pos["notional"]
                self.daily_pnl += pnl; logger.info(f"Closed {symbol} position: PnL ${pnl:.2f}")
            del self.open_positions[symbol]

def _resolve_feed_enum(feed_str: str):
    """        Map env string to Alpaca DataFeed enum.
        Returns the enum if available, otherwise None.
        """
    if not AlpacaDataFeed:
        return None

    val = (feed_str or "iex").strip().lower()
    if val in ("iex", "us", "free"):
        return AlpacaDataFeed.IEX
    if val in ("sip", "cta", "premium"):
        return AlpacaDataFeed.SIP
            # Default to IEX for safety (paper accounts)
    return AlpacaDataFeed.IEX

class EnhancedAlpacaBridge:
    def __init__(self):
        self.session = None;
        self.stream = None;
        self.trading_client = None
        self.risk_manager = RiskManager()
        self.aggregators = {tf: {sym: BarAggregator(tf) for sym in Config.TICKERS} for tf in Config.TIMEFRAMES}
        self.last_signals = defaultdict(lambda: {"action": "HOLD", "timestamp": 0})
        self.position_states = defaultdict(lambda: "flat")
        self.connected = False;
        self.reconnect_count = 0
        self.last_heartbeat = datetime.now(timezone.utc)
        self.stats = {"bars_received": 0, "bars_aggregated": 0, "predictions_requested": 0, "orders_placed": 0,
                      "errors": 0,
                      "start_time": datetime.now(timezone.utc)}

        # ADD THESE MISSING LINES:
        import threading
        self._lock = threading.RLock()
        self.live_buffers = {}

    async def fetch_historical_data(self, symbol: str, start_date: str = "2024-08-05"):
        """Fetch historical data from Alpaca to fill gap after training"""
        try:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

            data_client = StockHistoricalDataClient(Config.ALPACA_KEY, Config.ALPACA_SECRET, raw_data=True)

            # Map timeframes
            tf_map = {
                "5m": TimeFrame(5, TimeFrameUnit.Minute),
                "15m": TimeFrame(15, TimeFrameUnit.Minute),
                "1h": TimeFrame(1, TimeFrameUnit.Hour),
                "1d": TimeFrame(1, TimeFrameUnit.Day),
                #"1wk": TimeFrame(1, TimeFrameUnit.Week)
            }

            for tf_str in Config.TIMEFRAMES:
                if tf_str not in tf_map:
                    continue

                try:
                    start_dt = datetime.fromisoformat(start_date)
                    if start_dt.tzinfo is None:
                        start_dt = start_dt.replace(tzinfo=timezone.utc)

                    end_dt = datetime.now(timezone.utc) - timedelta(days=1)

                    request_params = StockBarsRequest(
                        symbol_or_symbols=[symbol],
                        timeframe=tf_map[tf_str],
                        start=start_dt,  # Use start_dt instead of datetime.fromisoformat(start_date)
                        end=datetime.now(timezone.utc)
                    )

                    bars = data_client.get_stock_bars(request_params)

                    if symbol not in bars:
                        continue

                    # Convert to our format and add to buffers
                    historical_bars = []
                    for bar in bars[symbol]:
                        bar_dict = {
                            "time": int(bar.timestamp.timestamp()),
                            "open": float(bar.open),
                            "high": float(bar.high),
                            "low": float(bar.low),
                            "close": float(bar.close),
                            "volume": float(bar.volume)
                        }
                        historical_bars.append(bar_dict)

                    # Add to live buffers with lock
                    key = (symbol, tf_str)
                    with self._lock:
                        if key not in self.live_buffers:
                            self.live_buffers[key] = []

                        # Sort and deduplicate by timestamp
                        existing_times = {bar["time"] for bar in self.live_buffers[key]}
                        new_bars = [bar for bar in historical_bars if bar["time"] not in existing_times]

                        self.live_buffers[key].extend(new_bars)
                        self.live_buffers[key].sort(key=lambda x: x["time"])

                        # Keep reasonable buffer size
                        if len(self.live_buffers[key]) > 2000:
                            self.live_buffers[key] = self.live_buffers[key][-1000:]

                    logger.info(f"Fetched {len(new_bars)} new historical bars for {symbol} {tf_str}")

                except Exception as e:
                    logger.error(f"Failed to fetch {tf_str} data for {symbol}: {e}")

        except Exception as e:
            logger.error(f"Failed to fetch historical data for {symbol}: {e}")

    async def fetch_historical_for_all_tickers(self):
        """Fetch historical data for all configured tickers"""
        logger.info("Fetching historical data for all tickers...")
        for ticker in Config.TICKERS:
            await self.fetch_historical_data(ticker)
            await asyncio.sleep(1)  # Rate limiting
        logger.info("Historical data fetch complete")

    async def initialize(self):
        # FIX: Validate credentials first
        if not Config.ALPACA_KEY or not Config.ALPACA_SECRET:
            raise ValueError("Missing Alpaca credentials. Set ALPACA_KEY_ID and ALPACA_SECRET_KEY in .env")

        if not Config.TICKERS:
            raise ValueError("No tickers configured. Check ticker configuration.")

        try:
            # FIX: Test trading client connection
            self.trading_client = TradingClient(Config.ALPACA_KEY, Config.ALPACA_SECRET, paper=Config.ALPACA_PAPER)
            account = self.trading_client.get_account()
            logger.info(f"Connected to Alpaca (Paper: {Config.ALPACA_PAPER}) - Account: {account.status}")

            # FIX: Validate account is active
            if str(account.status) != "ACTIVE":
                logger.warning(f"Alpaca account status: {account.status}")

        except Exception as e:
            logger.error(f"Failed to initialize Alpaca trading client: {e}")
            raise

        try:
            # FIX: Initialize data stream with better error handling
            feed_enum = _resolve_feed_enum(Config.DATA_FEED)

            self.stream = StockDataStream(
                Config.ALPACA_KEY,
                Config.ALPACA_SECRET,
                feed=feed_enum if feed_enum else AlpacaDataFeed.IEX
            )
            logger.info(f"Data stream initialized with feed: {feed_enum}")

        except Exception as e:
            logger.error(f"Failed to initialize data stream: {e}")
            raise

        # FIX: Test backend connection with retry
        timeout = aiohttp.ClientTimeout(total=Config.BACKEND_TIMEOUT)
        self.session = aiohttp.ClientSession(timeout=timeout)

        max_retries = 3
        for attempt in range(max_retries):
            try:
                await self.test_backend_connection()
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    raise Exception(f"Backend connection failed after {max_retries} attempts: {e}")
                await asyncio.sleep(5)

        logger.info("Bridge initialization complete")

    async def test_backend_connection(self):
        url = f"{Config.BACKEND_URL}/api/health"
        async with self.session.get(url) as resp:
            if resp.status != 200: raise Exception(f"Backend health check failed: {resp.status}")
            data = await resp.json(); logger.info(f"Backend health: {data.get('status','unknown')}")

    async def start_streaming(self):
        logger.info(f"Streaming tickers: {', '.join(Config.TICKERS)} | TF: {', '.join(Config.TIMEFRAMES)} | Trading: {Config.ENABLE_TRADING}")
        async def on_bar(bar): await self.process_minute_bar(bar)
        self.stream.subscribe_bars(on_bar, *Config.TICKERS)
        while True:
            try:
                self.connected = True; self.reconnect_count = 0
                hb = asyncio.create_task(self.heartbeat_monitor())
                await self.stream.run()
            except Exception as e:
                self.connected = False; self.stats["errors"] += 1; logger.error(f"Stream error: {e}")
                hb.cancel()
                if self.reconnect_count < Config.MAX_RECONNECT_ATTEMPTS:
                    self.reconnect_count += 1; delay = Config.RECONNECT_DELAY * self.reconnect_count
                    logger.info(f"Reconnecting in {delay}s (attempt {self.reconnect_count}/{Config.MAX_RECONNECT_ATTEMPTS})")
                    await asyncio.sleep(delay)
                else:
                    logger.error("Max reconnection attempts reached"); break

    async def process_minute_bar(self, bar):
        try:
            symbol = bar.symbol.upper().strip()

            # FIX: Add proper bar validation
            if not all(hasattr(bar, attr) for attr in ['open', 'high', 'low', 'close', 'timestamp']):
                logger.warning(f"Incomplete bar data for {symbol}")
                return

            # FIX: Ensure timestamp is properly handled
            if hasattr(bar.timestamp, 'replace'):
                timestamp = bar.timestamp.replace(tzinfo=timezone.utc)
            else:
                timestamp = pd.Timestamp(bar.timestamp).tz_localize('UTC')

            bar_dict = {
                "time": int(timestamp.timestamp()),
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": float(getattr(bar, 'volume', 0))  # FIX: Handle missing volume
            }

            # FIX: Add OHLC validation
            if not (bar_dict["low"] <= min(bar_dict["open"], bar_dict["close"]) and
                    max(bar_dict["open"], bar_dict["close"]) <= bar_dict["high"]):
                logger.warning(f"Invalid OHLC data for {symbol}: {bar_dict}")
                return

            # Store raw 1-minute bar in live buffer (only for minute-based timeframes)
            minute_timeframes = ["1m", "5m", "15m", "1h"]  # These use minute data
            for tf in minute_timeframes:
                if tf in Config.TIMEFRAMES:
                    key = (symbol, tf)
                    with self._lock:
                        if key not in self.live_buffers:
                            self.live_buffers[key] = []

                        existing_times = {bar["time"] for bar in self.live_buffers[key]}
                        if bar_dict["time"] not in existing_times:
                            self.live_buffers[key].append(bar_dict.copy())
                            self.live_buffers[key].sort(key=lambda x: x["time"])

                            # Keep reasonable size
                            if len(self.live_buffers[key]) > 2000:
                                self.live_buffers[key] = self.live_buffers[key][-1000:]

            # Process aggregations for all timeframes (this creates higher TF bars)
            for tf in Config.TIMEFRAMES:
                if tf in self.aggregators and symbol in self.aggregators[tf]:
                    aggr = self.aggregators[tf][symbol]
                    completed = aggr.add_minute_bar(bar_dict)
                    for completed_bar in completed:
                        # Store completed aggregated bars too
                        key = (symbol, tf)
                        with self._lock:
                            if key not in self.live_buffers:
                                self.live_buffers[key] = []

                            existing_times = {bar["time"] for bar in self.live_buffers[key]}
                            if completed_bar["time"] not in existing_times:
                                self.live_buffers[key].append(completed_bar.copy())
                                self.live_buffers[key].sort(key=lambda x: x["time"])

                                if len(self.live_buffers[key]) > 2000:
                                    self.live_buffers[key] = self.live_buffers[key][-1000:]

                        # Send to backend and handle trading
                        await self.process_completed_bar(symbol, tf, completed_bar)

        except Exception as e:
            logger.error(f"Error processing bar for {bar.symbol}: {e}")
            self.stats["errors"] += 1

    async def process_completed_bar(self, symbol:str, timeframe:str, bar:dict):
        try:
            self.stats["bars_aggregated"] += 1
            await self.send_bar_to_backend(symbol, timeframe, bar)
            await self.handle_trading_signal(symbol, timeframe)
        except Exception as e:
            logger.error(f"Completed bar error {symbol} {timeframe}: {e}"); self.stats["errors"] += 1

    async def send_bar_to_backend(self, symbol:str, timeframe:str, bar:dict):
        try:
            url = f"{Config.BACKEND_URL}/webhook/bar"
            payload = {"ticker":symbol,"timeframe":timeframe,"open":bar["open"],"high":bar["high"],
                       "low":bar["low"],"close":bar["close"],"volume":bar["volume"],"ts":bar["time"]}
            async with self.session.post(url, json=payload) as r:
                if r.status != 200:
                    text = await r.text(); logger.warning(f"Webhook failed {r.status} - {text}")
        except Exception as e:
            logger.error(f"Failed to send bar: {e}")

    async def get_prediction(self, symbol:str, timeframe:str)->Optional[dict]:
        try:
            self.stats["predictions_requested"] += 1
            async with self.session.get(f"{Config.BACKEND_URL}/api/live-signal/{symbol}?timeframe={timeframe}") as r:
                if r.status == 200: return await r.json()
                logger.warning(f"Prediction status {r.status}"); return None
        except Exception as e:
            logger.error(f"Prediction error: {e}"); return None

    async def handle_trading_signal(self, symbol:str, timeframe:str):
        pred = await self.get_prediction(symbol, timeframe)
        if not pred: return
        action = pred.get("action","HOLD").upper(); conf = float(pred.get("confidence",0)); price = float(pred.get("price",0))
        key = f"{symbol}_{timeframe}"; last = self.last_signals[key]
        if action != last["action"] and conf >= 0.7 and action in ("BUY","SELL"):
            self.last_signals[key] = {"action":action,"confidence":conf,"timestamp":datetime.now(timezone.utc).timestamp()}
            if Config.ENABLE_TRADING: await self.execute_trade(symbol, action, price)

    async def execute_trade(self, symbol:str, action:str, price:float):
        current = self.position_states[symbol]
        should = (action=="BUY" and current=="flat") or (action=="SELL" and current=="long")
        if not should: return
        ok, reason = self.risk_manager.can_place_trade(symbol, action, Config.POSITION_USD)
        if not ok: logger.warning(f"Trade blocked {symbol}: {reason}"); return
        if await self.place_order(symbol, action, Config.POSITION_USD):
            self.position_states[symbol] = "long" if action=="BUY" else "flat"
            self.risk_manager.record_trade(symbol, action, Config.POSITION_USD, price)
            self.stats["orders_placed"] += 1
            logger.info(f"Trade executed: {action} {symbol} ${Config.POSITION_USD}")

    async def place_order(self, symbol:str, side:str, notional:float)->bool:
        try:
            if not Config.ENABLE_TRADING:
                logger.info(f"[DRY RUN] {side} {symbol} ${notional:.2f}"); return True
            req = MarketOrderRequest(symbol=symbol, side=OrderSide.BUY if side=="BUY" else OrderSide.SELL,
                                     time_in_force=TimeInForce.DAY, notional=notional)
            order = self.trading_client.submit_order(order_data=req)
            logger.info(f"Order submitted: {side} {symbol} ${notional:.2f} - ID: {order.id}")
            return True
        except Exception as e:
            logger.error(f"Place order failed: {e}"); return False

    async def heartbeat_monitor(self):
        while True:
            try:
                await asyncio.sleep(Config.HEARTBEAT_INTERVAL)
                since = (datetime.now(timezone.utc) - self.last_heartbeat).total_seconds()
                if since > Config.HEARTBEAT_INTERVAL*2:
                    logger.warning(f"No data received for {since:.0f}s")
                uptime = datetime.now(timezone.utc) - self.stats["start_time"]
                logger.info(f"Stats: Uptime {uptime.total_seconds()/3600:.1f}h | Bars {self.stats['bars_received']} | Agg {self.stats['bars_aggregated']} | Orders {self.stats['orders_placed']} | Errors {self.stats['errors']}")
            except Exception as e:
                logger.error(f"Heartbeat error: {e}")

    async def shutdown(self):
        logger.info("Shutting down bridge...")
        if self.session: await self.session.close()
        logger.info("Bridge shutdown complete")

async def main():
    br = None
    def shandler(signum, _):
        logger.info(f"Signal {signum} -> shutdown");
        if br: asyncio.create_task(br.shutdown()); sys.exit(0)
    signal.signal(signal.SIGINT, shandler); signal.signal(signal.SIGTERM, shandler)
    try:
        br = EnhancedAlpacaBridge(); await br.initialize()
        logger.info("🚀 Alpaca Bridge started")
        logger.info(f"Tickers: {', '.join(Config.TICKERS)} | TFs: {', '.join(Config.TIMEFRAMES)} | Paper: {Config.ALPACA_PAPER} | Trading: {Config.ENABLE_TRADING}")
        await br.start_streaming()
    except Exception as e:
        logger.error(f"Bridge failed: {e}", exc_info=True)
    finally:
        if br: await br.shutdown()

if __name__ == "__main__":
    if not ALPACA_AVAILABLE:
        logger.error("Alpaca SDK not available. Install with: pip install alpaca-py"); sys.exit(1)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}"); sys.exit(1)
