import os, time, logging, threading
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import pandas as pd
import joblib
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.middleware.proxy_fix import ProxyFix
from models import FixedMultiTimeframeDataLoader, EnhancedMultiTimeframeMLPipeline

# Alpaca imports
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
    from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    logging.warning("Alpaca SDK not available - trading features disabled")

# Optional Redis
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

load_dotenv()

class Config:
    TIMEFRAMES = ["5m", "15m", "1h", "1d", "1wk"]
    # longer history ensures visible markers
    DAYS_BY_TF = {"5m": 10, "15m": 10, "1h": 15, "1d": 60, "1wk": 360}
    ML_MODEL_DIR = os.getenv("ML_MODEL_DIR", "models")

    ALPACA_KEY = os.getenv("ALPACA_KEY_ID")
    ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY")
    ALPACA_PAPER = os.getenv("ALPACA_PAPER", "true").lower() == "true"

    SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
    SERVER_PORT = int(os.getenv("SERVER_PORT", "5000"))
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

    REDIS_URL = os.getenv("REDIS_URL")
    CACHE_TTL = int(os.getenv("CACHE_TTL", "300"))

    RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"
    MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", "60"))

    FEATURE_DIR = os.getenv("FEATURE_DIR", "./data/processed_features")

    BUY_CLASSES = set(int(x) for x in os.getenv("BUY_CLASSES", "3,4,5").split(",") if x.strip() != "")
    SELL_CLASSES = set(int(x) for x in os.getenv("SELL_CLASSES", "0,1").split(",") if x.strip() != "")
    HOLD_CLASSES = set(int(x) for x in os.getenv("HOLD_CLASSES", "2").split(",") if x.strip() != "")

def setup_logging():
    fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=getattr(logging, Config.LOG_LEVEL), format=fmt,
                        handlers=[logging.StreamHandler(),
                                 logging.FileHandler('ml_trading_server.log', mode='a')])
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)
    return logging.getLogger(__name__)

logger = setup_logging()

# ---------- helpers/decorators ----------

def handle_errors(f):
    from functools import wraps
    @wraps(f)
    def inner(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error in {f.__name__}: {e}", exc_info=True)
            return jsonify({"error": str(e), "timestamp": time.time()}), 500
    return inner

def validate_request(required_params=None):
    from functools import wraps
    required_params = required_params or []
    def decorator(f):
        @wraps(f)
        def inner(*args, **kwargs):
            data = request.get_json(silent=True) or {}
            missing = [p for p in required_params if p not in request.args and p not in data]
            if missing:
                return jsonify({"error": f"Missing required parameters: {missing}"}), 400
            return f(*args, **kwargs)
        return inner
    return decorator


def cache_result(ttl=None):
    def decorator(f):
        from functools import wraps
        @wraps(f)
        def inner(*args, **kwargs):
            if not REDIS_AVAILABLE or not hasattr(inner, '_redis_client'):  # no cache
                return f(*args, **kwargs)
            cache_key = f"{f.__name__}:{hash(str(args)+str(sorted(kwargs.items())))}"
            try:
                cached = inner._redis_client.get(cache_key)
                if cached:
                    return jsonify(eval(cached.decode()))
            except Exception as e:
                logger.warning(f"Cache read error: {e}")
            result = f(*args, **kwargs)
            try:
                if hasattr(result, 'get_json'):
                    inner._redis_client.setex(cache_key, ttl or Config.CACHE_TTL, str(result.get_json()))
            except Exception as e:
                logger.warning(f"Cache write error: {e}")
            return result
        return inner
    return decorator

# ---------- pipeline container ----------

class EnhancedPipeline:
    def __init__(self):
        self.models: Dict[str, Dict] = {}
        self.scalers: Dict[str, object] = {}
        self.feature_selectors: Dict[str, object] = {}
        self.feature_columns: List[str] = []
        self.selector_input_columns: Dict[str, List[str]] = {}
        self.feature_medians: Dict[str, Dict[str, float]] = {}
        self.df_by_tf: Dict[str, pd.DataFrame] = {}
        self.feature_engineering = None
        self.metadata: Dict = {}
        self.load_timestamps: Dict[str, float] = {}

    def validate_timeframe(self, tf: str) -> bool:
        return tf in self.df_by_tf and not self.df_by_tf[tf].empty

    def get_model_info(self, tf: str) -> Dict:
        if tf not in self.models: return {"error": f"No model for timeframe {tf}"}
        info = {
            "timeframe": tf, "loaded_at": self.load_timestamps.get(tf),
            "models": list(self.models[tf].keys()), "feature_count": len(self.feature_columns),
            "data_rows": len(self.df_by_tf.get(tf, [])), "last_data_point": None
        }
        if tf in self.df_by_tf and not self.df_by_tf[tf].empty:
            last_ts = self.df_by_tf[tf]['timestamp'].max()
            info["last_data_point"] = last_ts.isoformat() if pd.notna(last_ts) else None
        return info

# ---------- server ----------

class EnhancedMLTradingServer:
    def __init__(self):
        self.app = Flask(__name__, static_folder=".", static_url_path="")
        self.app.wsgi_app = ProxyFix(self.app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
        CORS(self.app, resources={r"/*": {"origins": "*"}})

        self.pipeline = EnhancedPipeline()
        self.trading_client = None
        self.redis_client = None

        self._lock = threading.RLock()
        self.live_buffers: Dict[Tuple[str, str], List[dict]] = {}
        self.last_predictions: Dict[Tuple[str, str], dict] = {}
        self.autotrade_settings: Dict[Tuple[str, str], bool] = {}

        self.metrics = {"requests_total": 0, "errors_total": 0, "predictions_total": 0, "orders_total": 0,
                        "start_time": time.time()}

        self._initialize_clients()
        self._setup_routes()
        self._load_models()

    def _initialize_clients(self):
        if ALPACA_AVAILABLE and Config.ALPACA_KEY and Config.ALPACA_SECRET:
            try:
                self.trading_client = TradingClient(Config.ALPACA_KEY, Config.ALPACA_SECRET, paper=Config.ALPACA_PAPER)
                logger.info(f"Alpaca client initialized (paper={Config.ALPACA_PAPER})")
            except Exception as e:
                logger.error(f"Failed to initialize Alpaca client: {e}")

        if REDIS_AVAILABLE and Config.REDIS_URL:
            try:
                self.redis_client = redis.from_url(Config.REDIS_URL)
                self.redis_client.ping()
                logger.info("Redis client initialized")
                for fn in self.app.view_functions.values():
                    if hasattr(fn, '_redis_client'):
                        fn._redis_client = self.redis_client
            except Exception as e:
                logger.warning(f"Redis initialization failed: {e}")

    def _setup_routes(self):
        @self.app.before_request
        def _before():
            self.metrics["requests_total"] += 1

        @self.app.after_request
        def _after(resp):
            if resp.status_code >= 400:
                self.metrics["errors_total"] += 1
            return resp

        @self.app.errorhandler(404)
        def _404(_):
            return jsonify({"error": "Endpoint not found"}), 404

        @self.app.errorhandler(500)
        def _500(_):
            return jsonify({"error": "Internal server error"}), 500

        @self.app.route("/")
        def index():
            if os.path.exists("ml_dashboard.html"):
                return send_from_directory(".", "ml_dashboard.html")
            return jsonify({"service": "ML Trading Server", "status": "online"})

        @self.app.route("/api/health")
        @handle_errors
        def health():
            health = {
                "status": "healthy", "timestamp": pd.Timestamp.utcnow().isoformat() + "Z",
                "uptime_seconds": time.time() - self.metrics["start_time"],
                "services": {"models": bool(self.pipeline.models), "alpaca": bool(self.trading_client),
                             "redis": bool(self.redis_client)},
                "metrics": dict(self.metrics)
            }
            if not self.pipeline.models:
                health["status"] = "degraded";
                health["issues"] = ["No ML models loaded"]
            return jsonify(health), (200 if health["status"] == "healthy" else 503)

        @self.app.route("/api/status")
        @handle_errors
        def status():
            return jsonify({
                "status": "online",
                "server_time": pd.Timestamp.utcnow().isoformat() + "Z",
                "loaded_timeframes": list(self.pipeline.models.keys()),
                "model_info": {tf: self.pipeline.get_model_info(tf) for tf in self.pipeline.models.keys()},
                "data_summary": {tf: len(df) for tf, df in self.pipeline.df_by_tf.items()},
                "alpaca_paper": Config.ALPACA_PAPER, "alpaca_connected": bool(self.trading_client),
                "redis_connected": bool(self.redis_client),
                "live_buffers": {f"{k[0]}-{k[1]}": len(v) for k, v in self.live_buffers.items()},
                "autotrade_active": sum(1 for v in self.autotrade_settings.values() if v)
            })

        @self.app.route("/api/models")
        @handle_errors
        def models_info():
            return jsonify({"timeframes": {tf: self.pipeline.get_model_info(tf) for tf in self.pipeline.models.keys()}})

        @self.app.route("/api/trained-tickers")
        @handle_errors
        @cache_result(ttl=300)
        def trained_tickers():
            tf = request.args.get("timeframe", "15m").lower()

            df = self.pipeline.df_by_tf.get(tf)
            if df is not None and not df.empty and "ticker" in df.columns:
                tickers = sorted(df["ticker"].dropna().astype(str).unique().tolist())
                return jsonify({
                    "tickers": tickers,
                    "count": len(tickers),
                    "timeframe": tf,
                    "last_updated": df[
                        "timestamp"].max().isoformat() if "timestamp" in df.columns and not df.empty else None
                }), 200

            # Fallback: return union of tickers across any loaded timeframe so the UI can still populate
            union = sorted({
                t
                for _tf, _df in self.pipeline.df_by_tf.items()
                if _df is not None and not _df.empty and "ticker" in _df.columns
                for t in _df["ticker"].dropna().astype(str).unique().tolist()
            })

            live_syms = sorted({sym for (sym, _tf) in self.live_buffers.keys()})
            union = sorted(set(union) | set(live_syms))
            return jsonify({
                "tickers": union,
                "count": len(union),
                "timeframe": tf,
                "warning": "timeframe_not_loaded_or_empty"
            }), 200

        @self.app.route("/api/alpaca/order", methods=["POST"])
        @handle_errors
        def place_order():
            if not self.trading_client:
                return jsonify({"error": "Alpaca client not available"}), 503

            data = request.get_json(force=True)
            symbol = data.get("symbol", "").upper().strip()
            side = data.get("side", "BUY").upper()
            notional = float(data.get("notional", 0))

            if not symbol or notional <= 0:
                return jsonify({"error": "Invalid order parameters"}), 400

            try:
                from alpaca.trading.requests import MarketOrderRequest
                from alpaca.trading.enums import OrderSide

                order_side = OrderSide.BUY if side == "BUY" else OrderSide.SELL

                order_request = MarketOrderRequest(
                    symbol=symbol,
                    notional=notional,
                    side=order_side
                )

                order = self.trading_client.submit_order(order_request)

                return jsonify({
                    "order_id": str(order.id),
                    "symbol": order.symbol,
                    "side": order.side.value,
                    "status": order.status.value,
                    "notional": float(order.notional) if order.notional else notional
                })

            except Exception as e:
                logger.error(f"Failed to place order: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route("/api/chart-data-trained/<ticker>")
        @handle_errors
        def chart_data_trained(ticker):
            ticker = ticker.upper().strip()
            tf = request.args.get("timeframe", "15m").lower()
            days = int(request.args.get("days", Config.DAYS_BY_TF.get(tf, 7)))

            # Only require DATA to be loaded; predictions will gracefully fallback to HOLDs if no model.
            df = self.pipeline.df_by_tf.get(tf)
            if df is None or df.empty:
                return jsonify({"error": f"Timeframe {tf} data not loaded"}), 404

            df_slice = self._get_ticker_data_slice(ticker, tf, days)
            if df_slice is None or df_slice.empty:
                return jsonify({"error": f"No data for {ticker} in timeframe {tf}"}), 404

            # Safe: _generate_predictions returns HOLDs if model/scaler/selector are missing
            predictions, confidences = self._generate_predictions(df_slice, tf)
            price_data = self._build_price_data(df_slice)
            signal_data = self._build_signal_data(df_slice, predictions, confidences)

            return jsonify({
                "ticker": ticker,
                "timeframe": tf,
                "source": "trained",
                "data_points": len(price_data),
                "signals": len(signal_data),
                "priceData": price_data,
                "signalData": signal_data,
                "timestamp": time.time(),
                "data_range": {
                    "start": df_slice["timestamp"].min().isoformat(),
                    "end": df_slice["timestamp"].max().isoformat()
                }
            })

        @self.app.route("/api/search-tickers")
        @handle_errors
        def search_tickers():
            tf = request.args.get("timeframe", "15m").lower()
            q = (request.args.get("q", "") or "").upper().strip()
            limit = min(int(request.args.get("limit", 50)), 200)

            symbols = self._timeframe_tickers(tf)
            if not q:
                out = symbols[:limit]
            else:
                # prefix first, then substring, dedup, limit
                pref = [s for s in symbols if s.startswith(q)]
                sub = [s for s in symbols if q in s and s not in pref]
                out = (pref + sub)[:limit]

            return jsonify({"timeframe": tf, "query": q, "count": len(out), "tickers": out})

        @self.app.route("/api/check-ticker")
        @handle_errors
        def check_ticker():
            tf = request.args.get("timeframe", "15m").lower()
            t = (request.args.get("ticker", "") or "").upper().strip()
            if not t:
                return jsonify({"timeframe": tf, "ticker": t, "available": False}), 400
            available = t in self._timeframe_tickers(tf)
            return jsonify({"timeframe": tf, "ticker": t, "available": bool(available)})

        @self.app.route("/webhook/bar", methods=["POST"])
        @handle_errors
        def webhook_bar():
            try:
                data = request.get_json(force=True)
                if not data:
                    return jsonify({"error": "No JSON data provided"}), 400

                # FIX: Add comprehensive validation
                required_fields = ["ticker", "timeframe", "open", "high", "low", "close", "ts"]
                missing_fields = [field for field in required_fields if field not in data]
                if missing_fields:
                    return jsonify({"error": f"Missing fields: {missing_fields}"}), 400

                symbol = data["ticker"].upper().strip()
                tf = data["timeframe"].lower()

                if tf not in Config.TIMEFRAMES:
                    return jsonify({"error": f"Invalid timeframe: {tf}"}), 400

                # FIX: Better type conversion with validation
                try:
                    bar = {
                        "time": int(float(data["ts"])),  # Handle both int and float
                        "open": float(data["open"]),
                        "high": float(data["high"]),
                        "low": float(data["low"]),
                        "close": float(data["close"]),
                        "volume": float(data.get("volume", 0.0))
                    }

                    # FIX: Validate OHLC relationships
                    if not (bar["low"] <= min(bar["open"], bar["close"]) and
                            max(bar["open"], bar["close"]) <= bar["high"]):
                        return jsonify({"error": "Invalid OHLC relationships"}), 400

                except (ValueError, TypeError) as e:
                    return jsonify({"error": f"Invalid numeric data: {e}"}), 400

                # Store in live buffers with proper locking
                with self._lock:
                    key = (symbol, tf)
                    if key not in self.live_buffers:
                        self.live_buffers[key] = []
                    self.live_buffers[key].append(bar)

                    # FIX: Maintain reasonable buffer size
                    if len(self.live_buffers[key]) > 1000:
                        self.live_buffers[key] = self.live_buffers[key][-500:]

                # Generate prediction
                pred = self._generate_live_prediction(symbol, tf)
                if pred:
                    with self._lock:
                        self.last_predictions[(symbol, tf)] = pred
                    self.metrics["predictions_total"] += 1

                return jsonify({
                    "status": "ok",
                    "symbol": symbol,
                    "timeframe": tf,
                    "prediction": pred,
                    "buffer_size": len(self.live_buffers.get((symbol, tf), []))
                })

            except Exception as e:
                logger.error(f"Webhook error: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route("/api/live-signal/<ticker>")
        @handle_errors
        def live_signal(ticker):
            ticker = ticker.upper().strip()
            tf = request.args.get("timeframe", "15m").lower()
            key = (ticker, tf)
            with self._lock:
                prediction = self.last_predictions.get(key)
            if not prediction:
                prediction = self._generate_live_prediction(ticker, tf)
                if prediction:
                    with self._lock: self.last_predictions[key] = prediction
            if not prediction:
                prediction = {"ticker": ticker, "timeframe": tf, "action": "HOLD", "confidence": 0.5,
                              "price": 0.0, "timestamp": time.time(), "source": "default"}
            return jsonify(prediction)

        @self.app.route("/api/alpaca/account")
        @handle_errors
        def alpaca_account():
            if not self.trading_client:
                return jsonify({"error": "Alpaca client not available"}), 503
            try:
                account = self.trading_client.get_account()
                return jsonify({
                    "status": getattr(account.status, "value", str(account.status)),
                    "currency": account.currency, "equity": float(account.equity),
                    "cash": float(account.cash), "portfolio_value": float(account.portfolio_value),
                    "buying_power": float(account.buying_power), "last_equity": float(account.last_equity),
                    "multiplier": int(account.multiplier), "pattern_day_trader": bool(account.pattern_day_trader),
                    "trading_blocked": bool(account.trading_blocked),
                    "transfers_blocked": bool(account.transfers_blocked),
                    "account_blocked": bool(account.account_blocked), "created_at": str(account.created_at),
                    "paper_trading": Config.ALPACA_PAPER
                })
            except Exception as e:
                logger.error(f"Failed to get Alpaca account: {e}")
                # 200 with error flag so UI shows DISCONNECTED gracefully
                return jsonify({"error": "forbidden", "paper_trading": Config.ALPACA_PAPER}), 200

        @self.app.route("/api/chart-data-live/<ticker>")
        @handle_errors
        def chart_data_live(ticker):
            ticker = ticker.upper().strip()
            tf = request.args.get("timeframe", "15m").lower()
            days = int(request.args.get("days", Config.DAYS_BY_TF.get(tf, 7)))

            # 1) Try training slice, but it's optional
            df_training = self._get_ticker_data_slice(ticker, tf, days)

            # 2) Always add any live bars we have
            live_data = self._get_live_data_for_chart(ticker, tf)

            # If no training AND no live -> 404
            if (df_training is None or df_training.empty) and not live_data:
                return jsonify({"error": f"No data available for {ticker} ({tf})"}), 404

            # If no training, build a DataFrame purely from live data
            if df_training is None or df_training.empty:
                combined = pd.DataFrame(live_data)
            else:
                combined = self._combine_training_and_live_data(df_training, live_data, ticker, tf)

            # Generate predictions (gracefully falls back to HOLDs if no model)
            preds, conf = self._generate_predictions(combined, tf)
            price_data = self._build_price_data(combined)
            signal_data = self._build_signal_data(combined, preds, conf)

            training_end = (None if df_training is None or df_training.empty
                            else df_training["timestamp"].max())

            return jsonify({
                "ticker": ticker, "timeframe": tf,
                "source": "training+live" if df_training is not None and not df_training.empty else "live",
                "data_points": len(price_data), "signals": len(signal_data),
                "priceData": price_data, "signalData": signal_data,
                "training_cutoff": training_end.isoformat() if training_end is not None else None,
                "live_points": len(live_data),
                "timestamp": time.time()
            })

        @self.app.route("/api/autotrade", methods=["GET", "POST"])
        @handle_errors
        def autotrade():
            if request.method == "GET":
                symbol = request.args.get("symbol", "").upper()
                tf = request.args.get("timeframe", "15m").lower()
                key = (symbol, tf)
                with self._lock:
                    enabled = self.autotrade_settings.get(key, False)
                return jsonify({"symbol": symbol, "timeframe": tf, "enabled": bool(enabled)})

            data = request.get_json(force=True)
            symbol = data["symbol"].upper().strip()
            tf = data["timeframe"].lower()
            enabled = bool(data["enabled"])
            key = (symbol, tf)
            with self._lock:
                self.autotrade_settings[key] = enabled
            return jsonify({"symbol": symbol, "timeframe": tf, "enabled": enabled, "updated_at": time.time()})

        @self.app.route("/api/alpaca/orders")
        @handle_errors
        def alpaca_orders():
            if not self.trading_client:
                return jsonify({"orders": [], "error": "alpaca_client_unavailable"}), 200

            try:
                limit = min(int(request.args.get("limit", 20)), 100)
                req = GetOrdersRequest(
                    status=QueryOrderStatus.ALL,
                    limit=limit,
                    nested=True
                )
                orders = self.trading_client.get_orders(filter=req)

                order_list = []
                for order in orders:
                    order_list.append({
                        "id": str(order.id),
                        "symbol": order.symbol,
                        "side": order.side.value if hasattr(order.side, 'value') else str(order.side),
                        "status": order.status.value if hasattr(order.status, 'value') else str(order.status),
                        "submitted_at": order.submitted_at.isoformat() if order.submitted_at else None,
                        "filled_qty": float(order.filled_qty) if order.filled_qty else 0,
                        "filled_avg_price": float(order.filled_avg_price) if order.filled_avg_price else None,
                        "qty": float(order.qty) if order.qty else None,
                        "notional": float(order.notional) if order.notional else None
                    })

                return jsonify({"orders": order_list})
            except Exception as e:
                logger.error(f"Failed to get orders: {e}")
                return jsonify({"orders": [], "error": str(e)}), 200

    # -------- Helper methods for live data --------

    def _get_live_data_for_chart(self, ticker: str, tf: str) -> List[dict]:
        """Get live data from buffers and convert to chart format"""
        key = (ticker, tf)
        with self._lock:
            live_bars = self.live_buffers.get(key, [])

        # Convert live bars to DataFrame format
        live_data = []
        for bar in live_bars:
            live_data.append({
                "timestamp": pd.Timestamp(bar["time"], unit="s", tz="UTC"),
                "open": bar["open"], "high": bar["high"],
                "low": bar["low"], "close": bar["close"],
                "volume": bar.get("volume", 0), "ticker": ticker
            })

        return live_data

    def _combine_training_and_live_data(self, df_training: pd.DataFrame, live_data: List[dict], ticker: str,
                                        tf: str) -> pd.DataFrame:
        """Combine training data with live data"""
        if not live_data:
            return df_training

        # Convert live data to DataFrame
        df_live = pd.DataFrame(live_data)
        if df_live.empty:
            return df_training

        # Ensure same columns and types
        for col in ["open", "high", "low", "close", "volume"]:
            if col not in df_live.columns:
                df_live[col] = 0.0

        # Add missing feature columns with defaults
        for col in df_training.columns:
            if col not in df_live.columns:
                if col in self.pipeline.feature_medians.get(tf, {}):
                    df_live[col] = self.pipeline.feature_medians[tf][col]
                else:
                    df_live[col] = 0.0

        # Combine and sort
        combined = pd.concat([df_training, df_live], ignore_index=True)
        combined = combined.sort_values("timestamp").reset_index(drop=True)

        return combined

    # -------- Model loading methods --------

    def _load_models(self):
        logger.info("Loading ML models and data...")
        model_dir = Path(Config.ML_MODEL_DIR)
        if not model_dir.exists():
            logger.error(f"Model directory not found: {model_dir.resolve()}")
            return

        try:
            from models import FixedMultiTimeframeDataLoader, EnhancedMultiTimeframeMLPipeline
            loader = FixedMultiTimeframeDataLoader(Config.FEATURE_DIR)
            pipeline_class = EnhancedMultiTimeframeMLPipeline
            logger.info("Pipeline components imported successfully")
        except Exception as e:
            logger.warning(f"Pipeline components not available: {e}")
            loader = None
            pipeline_class = None

        loaded_count = 0
        for tf in Config.TIMEFRAMES:
            try:
                prefix = self._find_latest_bundle(tf)
                models_loaded = False
                if prefix:
                    models_loaded = self._load_timeframe_bundle(tf, prefix)
                    if models_loaded:
                        loaded_count += 1
                else:
                    logger.warning(f"No model bundle found for {tf}")

                # IMPORTANT: always try to load data, even if models failed
                if loader:
                    try:
                        self._load_timeframe_data(tf, loader)
                    except Exception as e:
                        logger.error(f"Failed to load {tf} data: {e}", exc_info=True)

            except Exception as e:
                logger.error(f"Failed in timeframe {tf}: {e}", exc_info=True)

        if pipeline_class and loaded_count > 0:
            try:
                sample_pipeline = pipeline_class(data_loader=None, target_timeframe="15m")
                if hasattr(sample_pipeline, 'feature_engineering'):
                    self.pipeline.feature_engineering = sample_pipeline.feature_engineering
                    logger.info("Feature engineering function loaded")
            except Exception as e:
                logger.warning(f"Could not load feature engineering: {e}")

        total_rows = sum(len(df) for df in self.pipeline.df_by_tf.values())
        logger.info(
            f"Model loading complete. {loaded_count}/{len(Config.TIMEFRAMES)} timeframes loaded, {total_rows:,} total rows")

    def _find_latest_bundle(self, timeframe:str)->Optional[str]:
        model_dir = Path(Config.ML_MODEL_DIR)
        files = list(model_dir.glob(f"bundle_*_{timeframe}_models.pkl"))
        if not files: return None
        latest = max(files, key=lambda p: p.stat().st_mtime)
        return str(latest).replace("_models.pkl","")

    def _normalize_models(self, models_obj):
        """Fixed model normalization"""

        def find_models_recursive(obj, path=""):
            models = []

            if hasattr(obj, "predict"):
                return [(path or "model", obj, getattr(obj, 'score_', 0.0))]

            if isinstance(obj, dict):
                for key, value in obj.items():
                    if hasattr(value, "predict"):
                        acc = 0.0
                        # FIX: Look for accuracy in multiple places
                        if f"{key}_accuracy" in obj:
                            acc = float(obj[f"{key}_accuracy"])
                        elif "accuracy" in obj:
                            acc = float(obj["accuracy"])
                        elif hasattr(value, 'best_score_'):
                            acc = float(value.best_score_)

                        models.append((key, value, acc))
                    elif isinstance(value, (dict, list)):
                        models.extend(find_models_recursive(value, f"{path}/{key}" if path else key))

            elif isinstance(obj, (list, tuple)):
                for i, item in enumerate(obj):
                    if hasattr(item, "predict"):
                        models.append((f"{path}[{i}]" if path else f"model_{i}", item, 0.0))

            return models

        found_models = find_models_recursive(models_obj)

        if not found_models:
            raise ValueError("No models with .predict method found")

        # FIX: Create clean model dictionary
        normalized = {}
        for name, model, accuracy in found_models:
            clean_name = name.replace("/", "_").replace("[", "").replace("]", "")
            if not clean_name or clean_name in normalized:
                clean_name = f"model_{len(normalized)}"

            normalized[clean_name] = {
                "model": model,
                "accuracy": float(accuracy)
            }

        return normalized

    def _load_timeframe_bundle(self, tf: str, prefix: str) -> bool:
        """
        Load all serialized components for a timeframe from a common file prefix.

        Expected files (some optional):
          {prefix}_models.pkl                  (required)
          {prefix}_scalers.pkl                 (optional)
          {prefix}_selectors.pkl               (optional)
          {prefix}_features.pkl                (optional, list of feature col names)
          {prefix}_selector_input_cols.pkl     (optional, list of pre-selector cols)
          {prefix}_feature_medians.pkl         (optional, {col: median})

        Notes:
          - Models are normalized into: { name: { "model": estimator, "accuracy": float } }
          - Selectors / scalers can be either direct sklearn objects or dicts containing them.
        """
        import os

        def _pick_component(obj, want_keys=("selector", "feature_selector", "model", "estimator", "pipeline", "scaler"),
                            need_attr="transform"):
            """
            From obj (which can be an estimator, a dict, or anything), try to return a component
            that has attribute `need_attr` (e.g., 'transform' for selector/scaler).
            """
            # direct object with needed attr
            if hasattr(obj, need_attr):
                return obj

            # dict with any of the likely keys
            if isinstance(obj, dict):
                # first try common keys
                for k in want_keys:
                    if k in obj and hasattr(obj[k], need_attr):
                        return obj[k]
                # then scan any value
                for v in obj.values():
                    if hasattr(v, need_attr):
                        return v

            return None

        try:
            load_start = time.time()

            # ---------- Models (required) ----------
            models_path = f"{prefix}_models.pkl"
            if not os.path.exists(models_path):
                logger.error(f"[{tf}] Missing models file: {models_path}")
                return False

            models_obj = joblib.load(models_path)
            try:
                # requires self._normalize_models(...) to be defined in this class
                normalized = self._normalize_models(models_obj)
            except Exception as e:
                logger.error(f"[{tf}] Model normalization failed: {e}")
                return False

            if not isinstance(normalized, dict) or not normalized:
                logger.error(f"[{tf}] No usable estimators found in models bundle.")
                return False

            self.pipeline.models[tf] = normalized

            # ---------- Scaler (optional) ----------
            scaler_path = f"{prefix}_scalers.pkl"
            scaler = None
            if os.path.exists(scaler_path):
                try:
                    scaler_obj = joblib.load(scaler_path)
                    scaler = _pick_component(scaler_obj, want_keys=("scaler", "preprocessor", "standard_scaler"),
                                             need_attr="transform")
                    if scaler is None:
                        logger.warning(f"[{tf}] Could not find a scaler with .transform in {scaler_path}; ignoring.")
                    else:
                        self.pipeline.scalers[tf] = scaler
                except Exception as e:
                    logger.warning(f"[{tf}] Failed to load scaler: {e}")

            # ---------- Feature selector (optional) ----------
            selector_path = f"{prefix}_selectors.pkl"
            selector = None
            if os.path.exists(selector_path):
                try:
                    selector_obj = joblib.load(selector_path)
                    selector = _pick_component(selector_obj,
                                               want_keys=("selector", "feature_selector", "model", "pipeline"),
                                               need_attr="transform")
                    if selector is None:
                        logger.warning(
                            f"[{tf}] Could not find a selector with .transform in {selector_path}; ignoring.")
                    else:
                        self.pipeline.feature_selectors[tf] = selector
                except Exception as e:
                    logger.warning(f"[{tf}] Failed to load selector: {e}")

            # ---------- Feature columns (optional) ----------
            features_path = f"{prefix}_features.pkl"
            if os.path.exists(features_path):
                try:
                    features = joblib.load(features_path)
                    if isinstance(features, list) and all(isinstance(c, str) for c in features):
                        # Global list used as baseline; selector_input_columns can override per-tf later
                        self.pipeline.feature_columns = features
                    else:
                        logger.warning(f"[{tf}] features.pkl did not contain a string list; ignoring.")
                except Exception as e:
                    logger.warning(f"[{tf}] Failed to load features list: {e}")

            # ---------- Selector input columns (optional, per-tf) ----------
            sic_path = f"{prefix}_selector_input_cols.pkl"
            if os.path.exists(sic_path):
                try:
                    sic = joblib.load(sic_path)
                    if isinstance(sic, (list, tuple)) and all(isinstance(c, str) for c in sic):
                        self.pipeline.selector_input_columns[tf] = list(sic)
                    else:
                        logger.warning(f"[{tf}] selector_input_cols.pkl not a list of strings; ignoring.")
                except Exception as e:
                    logger.warning(f"[{tf}] Failed to load selector_input_cols: {e}")

            # ---------- Feature medians (optional, per-tf) ----------
            medians_path = f"{prefix}_feature_medians.pkl"
            if os.path.exists(medians_path):
                try:
                    med = joblib.load(medians_path)
                    if isinstance(med, dict):
                        # ensure floats
                        safe_med = {}
                        for k, v in med.items():
                            try:
                                safe_med[str(k)] = float(v)
                            except Exception:
                                continue
                        self.pipeline.feature_medians[tf] = safe_med
                    else:
                        logger.warning(f"[{tf}] feature_medians.pkl not a dict; ignoring.")
                except Exception as e:
                    logger.warning(f"[{tf}] Failed to load feature_medians: {e}")

            # ---------- Mark as loaded ----------
            self.pipeline.load_timestamps[tf] = time.time()
            elapsed = self.pipeline.load_timestamps[tf] - load_start

            # Log summary
            models_cnt = len(self.pipeline.models.get(tf, {}))
            has_scaler = tf in self.pipeline.scalers
            has_selector = tf in self.pipeline.feature_selectors
            feat_cnt = len(self.pipeline.feature_columns) if self.pipeline.feature_columns else 0
            sic_cnt = len(self.pipeline.selector_input_columns.get(tf, []))
            med_cnt = len(self.pipeline.feature_medians.get(tf, {}))

            logger.info(
                f"[{tf}] Bundle loaded in {elapsed:.2f}s | models:{models_cnt} "
                f"| scaler:{'Y' if has_scaler else 'N'} | selector:{'Y' if has_selector else 'N'} "
                f"| features:{feat_cnt} | selector_inputs:{sic_cnt} | medians:{med_cnt}"
            )

            return True

        except Exception as e:
            logger.error(f"Failed to load bundle for {tf} from prefix '{prefix}': {e}", exc_info=True)
            return False

    def _load_timeframe_data(self, tf: str, loader):
        """Load training data for a timeframe and normalize columns."""
        try:
            logger.info(f"Loading data for {tf}...")
            df = loader.create_combined_dataset(
                target_timeframe=tf,
                feature_timeframes=(tf,),
                sample_tickers=None,
                max_tickers=400
            )

            if df.empty:
                logger.warning(f"No data loaded for {tf}")
                return

            # --- Normalize column names to ensure 'ticker' and 'timestamp'
            rename_map = {}
            # ticker candidates
            for cand in ["ticker", "Ticker", "TICKER", "symbol", "Symbol", "SYMBOL", "asset", "Asset"]:
                if cand in df.columns:
                    rename_map[cand] = "ticker"
                    break
            # timestamp candidates
            for cand in ["timestamp", "Timestamp", "time", "Time", "datetime", "Datetime", "date", "Date"]:
                if cand in df.columns and cand != "timestamp":
                    rename_map[cand] = "timestamp"
                    break
            if rename_map:
                df = df.rename(columns=rename_map)

            if "ticker" not in df.columns:
                logger.error(f"[{tf}] No 'ticker' column found. Columns={list(df.columns)[:25]}")
                return
            if "timestamp" not in df.columns:
                logger.error(f"[{tf}] No 'timestamp' column found. Columns={list(df.columns)[:25]}")
                return

            # --- Clean/standardize values
            df["ticker"] = (
                df["ticker"].astype(str).str.upper().str.replace(r"[.\-].*$", "", regex=True).str.strip()
            )
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
            df = df.dropna(subset=["timestamp", "ticker"]).sort_values("timestamp")

            # --- Ensure OHLC exist
            for col in ["open", "high", "low", "close"]:
                if col not in df.columns:
                    # try common variants, else fall back to 'close' or NaN
                    if "Close" in df.columns:
                        df[col] = pd.to_numeric(df["Close"], errors="coerce")
                    else:
                        df[col] = pd.to_numeric(df.get("close", np.nan), errors="coerce")

            df = df.dropna(subset=["close"])

            self.pipeline.df_by_tf[tf] = df
            uniq = df["ticker"].nunique()
            logger.info(f"Loaded {len(df):,} rows for {tf} | {uniq} tickers")

        except Exception as e:
            logger.error(f"Failed to load data for {tf}: {e}", exc_info=True)

    def _timeframe_tickers(self, tf: str) -> List[str]:
        df = self.pipeline.df_by_tf.get(tf)
        if df is None or df.empty or "ticker" not in df.columns:
            return []
        vals = (df["ticker"].astype(str).str.upper()
                .str.replace(r"[.\-].*$", "", regex=True).unique())
        return sorted(set(vals.tolist()))

    def _get_ticker_data_slice(self, ticker:str, tf:str, days:int)->Optional[pd.DataFrame]:
        if tf not in self.pipeline.df_by_tf: return None
        df = self.pipeline.df_by_tf[tf]
        if df.empty or "ticker" not in df.columns: return None
        sym = ticker.upper().strip()
        df = df.copy()
        df["__sym_norm"] = df["ticker"].astype(str).str.upper().str.replace(r"[.\-].*$","", regex=True)
        tdf = df[df["__sym_norm"] == sym].copy()
        if tdf.empty: return None
        tdf["timestamp"] = pd.to_datetime(tdf["timestamp"], errors="coerce", utc=True)
        tdf = tdf.dropna(subset=["timestamp"]).sort_values("timestamp")
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
        recent = tdf[tdf["timestamp"] >= cutoff]
        if recent.empty:
            fallback_sizes = {"5m":2500,"15m":1200,"1h":600,"1d":120,"1wk":520}
            recent = tdf.tail(fallback_sizes.get(tf, 500))
        return recent

    def _generate_predictions(self, df: pd.DataFrame, tf: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        try:
            models_dict = self.pipeline.models[tf]
            best_name = self._get_best_model_name(tf)
            entry = models_dict[best_name]

            model = entry.get("model") if isinstance(entry, dict) else entry
            if not hasattr(model, "predict"):
                # last-ditch: scan entry for any estimator
                model = next((v for v in (entry.values() if isinstance(entry, dict) else [])
                              if hasattr(v, "predict")), None)
            if not hasattr(model, "predict"):
                raise ValueError("No estimator with .predict in selected model entry")

            X = self._prepare_features(df, tf)
            preds = model.predict(X)

            conf = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)
                conf = np.max(proba, axis=1)

            return preds.astype(int), conf

        except Exception as e:
            logger.error(f"Prediction failed for {tf}: {e}")
            # Graceful fallback: HOLDs
            return np.full(len(df), 2, dtype=int), None

    def _get_best_model_name(self, tf: str) -> str:
        models_dict = self.pipeline.models[tf]
        # models_dict values are now {"model": ..., "accuracy": ...}
        best = None
        best_acc = -1.0
        for name, entry in models_dict.items():
            try:
                acc = float(entry.get("accuracy", 0.0))
            except Exception:
                acc = 0.0
            if acc > best_acc:
                best_acc, best = acc, name
        return best or next(iter(models_dict))

    def _prepare_features(self, df: pd.DataFrame, tf: str) -> np.ndarray:
        try:
            # FIX: Use selector input columns if available
            input_cols = self.pipeline.selector_input_columns.get(tf)
            if input_cols:
                feature_cols = input_cols
            else:
                feature_cols = self.pipeline.feature_columns or []

            if not feature_cols:
                # FIX: Fallback to numeric columns
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                feature_cols = [col for col in numeric_cols if col not in ['timestamp']]
                logger.warning(f"Using fallback features for {tf}: {len(feature_cols)} columns")

            # FIX: Ensure all required columns exist
            X = pd.DataFrame(index=df.index)
            for col in feature_cols:
                if col in df.columns:
                    X[col] = pd.to_numeric(df[col], errors='coerce')
                else:
                    # Use median from training or default to 0
                    default_val = self.pipeline.feature_medians.get(tf, {}).get(col, 0.0)
                    X[col] = default_val

            # FIX: Handle inf/nan values
            X = X.replace([np.inf, -np.inf], np.nan)

            # FIX: Fill missing values with medians
            medians = self.pipeline.feature_medians.get(tf, {})
            for col in X.columns:
                median_val = medians.get(col, X[col].median())
                if pd.isna(median_val):
                    median_val = 0.0
                X[col] = X[col].fillna(median_val)

            # Apply feature engineering if available
            if self.pipeline.feature_engineering:
                try:
                    X = self.pipeline.feature_engineering(X)
                except Exception as e:
                    logger.warning(f"Feature engineering failed for {tf}: {e}")

            # Apply feature selection
            if tf in self.pipeline.feature_selectors:
                try:
                    X_selected = self.pipeline.feature_selectors[tf].transform(X)
                except Exception as e:
                    logger.error(f"Feature selection failed for {tf}: {e}")
                    X_selected = X.values
            else:
                X_selected = X.values

            # Apply scaling
            if tf in self.pipeline.scalers:
                try:
                    X_scaled = self.pipeline.scalers[tf].transform(X_selected)
                except Exception as e:
                    logger.error(f"Scaling failed for {tf}: {e}")
                    X_scaled = X_selected
            else:
                X_scaled = X_selected

            return np.asarray(X_scaled, dtype=np.float32)

        except Exception as e:
            logger.error(f"Feature preparation failed for {tf}: {e}")
            # FIX: Return properly shaped zero array
            n_features = len(self.pipeline.feature_columns) if self.pipeline.feature_columns else 50
            return np.zeros((len(df), n_features), dtype=np.float32)

    def _build_price_data(self, df:pd.DataFrame)->List[dict]:
        out = []
        for _, row in df.iterrows():
            try:
                ts = pd.Timestamp(row["timestamp"])
                if ts.tzinfo is None: ts = ts.tz_localize("UTC")
                else: ts = ts.tz_convert("UTC")
                out.append({"time": int(ts.timestamp()),
                            "open": float(row["open"]), "high": float(row["high"]),
                            "low": float(row["low"]), "close": float(row["close"])})
            except Exception as e:
                logger.warning(f"Skipping invalid price data row: {e}")
        return out

    def _build_signal_data(self, df: pd.DataFrame, predictions: np.ndarray, confidences: Optional[np.ndarray]) -> List[
        dict]:
        if len(predictions) != len(df):
            logger.warning("Prediction count mismatch with data")
            return []

        signals: List[dict] = []
        position = "flat"
        entry_price = None
        high_water = None
        last_signal_idx = -10

        # === PARAMETERS (tunable) ===
        buy_classes = Config.BUY_CLASSES or {3, 4, 5}
        sell_classes = Config.SELL_CLASSES or {0, 1}
        min_bars_between = 1  # make labels appear more readily
        stop_loss_pct = 0.02
        trailing_stop_pct = 0.01

        # RSI for extra exits
        try:
            prices = pd.Series(df["close"].astype(float))
            rsi = self._calculate_rsi(prices, 14).fillna(50).values
        except Exception:
            rsi = np.full(len(df), 50.0)

        for i in range(len(df)):
            try:
                pred_class = int(predictions[i])
                price = float(df["close"].iloc[i])
                ts = pd.Timestamp(df["timestamp"].iloc[i])
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                tsec = int(ts.timestamp())
                conf = float(confidences[i]) if confidences is not None else 0.7

                if position == "flat":
                    if (pred_class in buy_classes) and (i - last_signal_idx >= min_bars_between):
                        signals.append({"time": tsec, "type": "BUY", "action": "BUY",
                                        "confidence": conf, "price": price})
                        position = "long"
                        entry_price = price
                        high_water = price
                        last_signal_idx = i
                else:
                    high_water = max(high_water, price)
                    sell_signal = (
                            (pred_class in sell_classes) or
                            (price <= entry_price * (1 - stop_loss_pct)) or
                            (price <= high_water * (1 - trailing_stop_pct)) or
                            (rsi[i] < 30)
                    )
                    if sell_signal and i - last_signal_idx >= 1:
                        signals.append({"time": tsec, "type": "SELL", "action": "SELL",
                                        "confidence": conf, "price": price})
                        position = "flat"
                        entry_price = None
                        high_water = None
                        last_signal_idx = i

            except Exception as e:
                logger.warning(f"Signal build error at index {i}: {e}")
                continue

        # === Fallback if model produced zero trades ===
        if not signals:
            try:
                fallback = self._fallback_signals(df)
                if fallback:
                    logger.info(f"Fallback produced {len(fallback)} signals (EMA/RSI).")
                    signals = fallback
            except Exception as e:
                logger.warning(f"Fallback signal generation failed: {e}")

        return sorted(signals, key=lambda x: x["time"])

    def _calculate_rsi(self, prices:pd.Series, periods:int=14)->pd.Series:
        delta = prices.diff(); gain = delta.clip(lower=0); loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=periods, min_periods=periods).mean()
        avg_loss = loss.rolling(window=periods, min_periods=periods).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    def _fallback_signals(self, df: pd.DataFrame) -> List[dict]:
        """Generate basic EMA/RSI crossover signals if ML yields none."""
        if df.empty:
            return []

        close = pd.Series(df["close"].astype(float)).reset_index(drop=True)
        ts = pd.to_datetime(df["timestamp"], utc=True).reset_index(drop=True)

        ema_fast = close.ewm(span=9, adjust=False).mean()
        ema_slow = close.ewm(span=21, adjust=False).mean()
        rsi = self._calculate_rsi(close, 14).fillna(50)

        buy = (ema_fast.shift(1) < ema_slow.shift(1)) & (ema_fast >= ema_slow) & (rsi > 35)
        sell = (ema_fast.shift(1) > ema_slow.shift(1)) & (ema_fast <= ema_slow)

        signals: List[dict] = []
        position = "flat"

        for i in range(1, len(close)):
            tsec = int(ts[i].timestamp())
            price = float(close[i])

            if position == "flat" and buy.iloc[i]:
                signals.append({"time": tsec, "type": "BUY", "action": "BUY",
                                "confidence": 0.6, "price": price})
                position = "long"
            elif position == "long" and (sell.iloc[i] or rsi.iloc[i] < 30):
                signals.append({"time": tsec, "type": "SELL", "action": "SELL",
                                "confidence": 0.6, "price": price})
                position = "flat"

        return signals

    def _generate_live_prediction(self, symbol:str, tf:str)->Optional[dict]:
        try:
            key = (symbol, tf)
            with self._lock: buf = self.live_buffers.get(key, [])
            if not buf: return self._get_fallback_prediction(symbol, tf)
            latest = buf[-1]
            base = {"timestamp": pd.to_datetime(latest["time"], unit="s", utc=True),
                    "open":latest["open"],"high":latest["high"],"low":latest["low"],
                    "close":latest["close"],"volume":latest.get("volume",0.0),"ticker":symbol}
            df_pred = pd.DataFrame([base])
            preds, conf = self._generate_predictions(df_pred, tf)
            if len(preds)==0: return None
            c = int(preds[0]); confv = float(conf[0]) if conf is not None else 0.7
            action = "SELL" if c<=1 else ("BUY" if c>=3 else "HOLD")
            return {"ticker":symbol,"timeframe":tf,"action":action,"confidence":confv,
                    "price":float(latest["close"]),"timestamp":latest["time"],"source":"live"}
        except Exception as e:
            logger.error(f"Live prediction failed for {symbol} {tf}: {e}")
            return None

    def _get_fallback_prediction(self, symbol:str, tf:str)->Optional[dict]:
        try:
            if tf not in self.pipeline.df_by_tf: return None
            df = self.pipeline.df_by_tf[tf]; tdf = df[df["ticker"]==symbol]
            if tdf.empty: return None
            last = tdf.iloc[[-1]].copy()
            preds, conf = self._generate_predictions(last, tf)
            c = int(preds[0]) if len(preds)>0 else 2
            confv = float(conf[0]) if conf is not None else 0.5
            action = "SELL" if c<=1 else ("BUY" if c>=3 else "HOLD")
            price = float(last["close"].iloc[0])
            return {"ticker":symbol,"timeframe":tf,"action":action,"confidence":confv,
                    "price":price,"timestamp":int(time.time()),"source":"historical"}
        except Exception as e:
            logger.error(f"Fallback prediction failed: {e}")
            return None

    def run(self):
        logger.info(f"Starting server on {Config.SERVER_HOST}:{Config.SERVER_PORT}")
        self.app.run(host=Config.SERVER_HOST, port=Config.SERVER_PORT, debug=Config.DEBUG, threaded=True, use_reloader=False)

def main():
    try:
        srv = EnhancedMLTradingServer(); srv.run()
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server crashed: {e}", exc_info=True); raise

if __name__ == "__main__":
    main()
