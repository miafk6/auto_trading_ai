import os
import time
import glob
import json
import joblib
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# pip install alpaca-trade-api
import alpaca_trade_api as tradeapi

from models import (
    FixedMultiTimeframeDataLoader,
    EnhancedMultiTimeframeMLPipeline,
    AdvancedTradingStrategy,
)

###############################################################################
# CONFIG
###############################################################################
ALPACA_KEY        = os.getenv("ALPACA_API_KEY",     "YOUR_KEY")
ALPACA_SECRET     = os.getenv("ALPACA_API_SECRET",  "YOUR_SECRET")
ALPACA_PAPER      = True  # set False for live (after testing!)
BASE_URL          = "https://paper-api.alpaca.markets" if ALPACA_PAPER else "https://api.alpaca.markets"

MODELS_DIR        = "models"
UNIVERSE          = ["TSLA", "AAPL", "NVDA"]  # or your top watchlist; expand as you harden features
DAY_OR_SWING      = "day"   # "day" → choose 5m/15m; "swing" → choose 1h/1d
POLL_SECONDS      = 60      # how often to poll (keep >=60s if using minute data)

# Risk controls (edit to your taste)
MAX_POS_USD       = 20000
MAX_PCT_PER_TRADE = 0.20
STOP_LOSS_PCT     = 0.02     # 2%
TAKE_PROFIT_PCT   = 0.04     # 4%
DAILY_MAX_LOSS    = 0.05     # 5% of equity stop

# If you already maintain rolling feature parquet files live, point to them:
LIVE_FEATURES_BASE = "./data/processed_features"

###############################################################################
# LOGGING
###############################################################################
log = logging.getLogger("live")
log.setLevel(logging.INFO)
if not log.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    log.addHandler(h)

###############################################################################
# HELPERS: load latest bundles per timeframe
###############################################################################
def latest_bundle_prefix(models_dir, target_tf):
    paths = sorted(glob.glob(f"{models_dir}/bundle_*_{target_tf}_models.pkl"))
    if not paths:
        return None
    return paths[-1].replace("_models.pkl", "")

def load_pipeline_from_bundle(prefix, target_tf):
    """Recreate a lightweight pipeline shell and attach artifacts."""
    models     = joblib.load(f"{prefix}_models.pkl")
    scalers    = joblib.load(f"{prefix}_scalers.pkl")
    selectors  = joblib.load(f"{prefix}_selectors.pkl")
    features   = joblib.load(f"{prefix}_features.pkl")
    with open(f"{prefix}_metadata.json","r",encoding="utf-8") as f:
        meta = json.load(f)

    loader = FixedMultiTimeframeDataLoader(LIVE_FEATURES_BASE)
    pipe   = EnhancedMultiTimeframeMLPipeline(data_loader=loader, target_timeframe=target_tf)
    pipe.models            = models
    pipe.scalers           = scalers
    pipe.feature_selectors = selectors
    pipe.feature_columns   = features
    pipe.label_columns     = meta.get("label_columns", {target_tf: f"label_{target_tf}"})
    pipe.class_mapping     = meta.get("class_mapping", {})
    # We’ll need medians for live impute if your models.py saved them. If not, we’ll fill 0.0.
    pipe.feature_medians   = meta.get("feature_medians", {})
    return pipe

def load_all_pipelines():
    want = ["5m","15m"] if DAY_OR_SWING == "day" else ["1h","1d"]
    pipes = {}
    for tf in want:
        prefix = latest_bundle_prefix(MODELS_DIR, tf)
        if not prefix:
            log.warning(f"No bundle found for {tf}. Train first with main.py.")
            continue
        pipes[tf] = load_pipeline_from_bundle(prefix, tf)
    return pipes

###############################################################################
# DATA: fetch bars from Alpaca and/or use your live feature files
###############################################################################
def alpaca_client():
    return tradeapi.REST(ALPACA_KEY, ALPACA_SECRET, base_url=BASE_URL, api_version="v2")

def get_recent_bars(api, symbol, timeframe, lookback=400):
    """
    Pull recent bars from Alpaca.
    timeframe ∈ {"1Min","5Min","15Min","1Hour","1Day"}.
    """
    tf_map = {"5m":"5Min", "15m":"15Min", "1h":"1Hour", "1d":"1Day"}
    tf = tf_map.get(timeframe)
    if tf is None:
        raise ValueError(f"Unsupported timeframe for live fetch: {timeframe}")

    end   = datetime.now(timezone.utc)
    start = end - timedelta(days=30)  # window large enough for indicators
    bars = api.get_bars(symbol, tf, start, end, adjustment='raw', limit=lookback).df
    if bars.empty:
        return pd.DataFrame()
    # alpaca returns multi-index by symbol if multiple; ensure symbol column + timestamp
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.reset_index()
    else:
        bars = bars.reset_index()
        bars.insert(0, 'symbol', symbol)

    bars = bars.rename(columns={"timestamp":"timestamp"})
    bars["timestamp"] = pd.to_datetime(bars["timestamp"])
    bars = bars.rename(columns={
        "open":"open", "high":"high", "low":"low", "close":"close", "volume":"volume"
    })
    bars["ticker"] = symbol
    return bars[["ticker","timestamp","open","high","low","close","volume"]]

def features_for_symbol(pipe, symbol, target_tf, feature_tfs=("5m","15m","1h","1d","1wk")):
    """
    EASIEST path for now:
      - If you have a live job that keeps ./data/processed_features/<tf>/<TICKER>_<tf>_features.parquet
        up to date, we reuse the *same* loader alignment used in training.
      - Otherwise, swap this to compute indicators on the Alpaca bars in real-time.
    """
    # Use the same combined-dataset routine as training but for a single ticker:
    df = pipe.load_and_prepare_data(
        feature_timeframes=feature_tfs,
        sample_tickers=[symbol],
        max_tickers=1
    )
    pipe.create_cross_timeframe_features()
    pipe.prepare_features()
    return df

###############################################################################
# MODEL CHOICE: pick 5m vs 15m (day), or 1h vs 1d (swing)
###############################################################################
def choose_timeframe(pipes):
    """
    Simple rule: prefer the model whose best submodel accuracy in metadata/models dict is higher.
    More advanced: track live hit-rate and switch adaptively.
    """
    if not pipes:
        return None
    # Estimate a quality score per tf from stored accuracies
    best = None
    best_score = -1
    for tf, p in pipes.items():
        score = 0.0
        if tf in p.models and p.models[tf]:
            # average of trained submodels’ accuracy
            accs = [md["accuracy"] for md in p.models[tf].values() if "accuracy" in md]
            if accs:
                score = float(np.mean(accs))
        if score > best_score:
            best_score = score
            best = tf
    return best

###############################################################################
# SIGNAL → ORDER
###############################################################################
def map_signal_to_order(signal_int):
    # Your training labels map to {0,1,2} or { -1,0,1 } internally; we convert to intent.
    # We'll treat: SELL=-1, HOLD=0, BUY=1 after decoding via class_mapping if needed.
    if signal_int == -1:
        return "SELL"
    if signal_int == 1:
        return "BUY"
    return "HOLD"

def position_size(api, symbol, max_pos_usd, pct_per_trade):
    account = api.get_account()
    equity = float(account.equity)
    cash   = float(account.cash)
    # risk-based cap per trade
    cap = min(max_pos_usd, equity * pct_per_trade, cash)
    # fallback min
    return max(0.0, cap)

def submit_order(api, side, symbol, notional):
    if side == "HOLD" or notional <= 0:
        return None
    # Alpaca supports notional market orders (dollar-based)
    return api.submit_order(
        symbol=symbol,
        side=side.lower(),
        type="market",
        notional=str(round(notional,2)),
        time_in_force="day"
    )

###############################################################################
# MAIN LOOP
###############################################################################
def main():
    api = alpaca_client()
    # Load the two candidate models for the chosen mode
    pipes = load_all_pipelines()
    if not pipes:
        log.error("No models found. Run main.py to train and save bundles first.")
        return

    # Pick the timeframe to use now
    tf = choose_timeframe(pipes)
    if tf is None:
        log.error("No viable timeframe model available.")
        return
    pipe = pipes[tf]
    strat = AdvancedTradingStrategy(pipe)
    log.info(f"Running mode={DAY_OR_SWING}. Selected timeframe model: {tf}")

    # Basic risk stop per day (paper first!)
    start_equity = float(api.get_account().equity)

    while True:
        try:
            # Daily loss stop
            equity_now = float(api.get_account().equity)
            if equity_now < start_equity * (1.0 - DAILY_MAX_LOSS):
                log.warning("Daily loss limit reached. Halting for today.")
                break

            for symbol in UNIVERSE:
                # Build features for this symbol at target TF using your loader files
                # (If you don't have live feature files, replace with real-time indicator calc)
                try:
                    df = features_for_symbol(pipe, symbol, tf)
                    if df.empty:
                        log.info(f"{symbol} no data/features.")
                        continue
                except Exception as e:
                    log.info(f"{symbol} feature build failed: {e}")
                    continue

                # Predict the last bar
                try:
                    preds = strat.predict_signals(df.tail(200), tf, use_ensemble=True)
                    signal = int(preds[-1])
                    # If your models are encoded 0..K-1, map back to semantic {-1,0,1}
                    cmap = getattr(pipe, "class_mapping", {}).get(tf, {0: -1, 1: 0, 2: 1})
                    inv  = {v: k for k, v in cmap.items()}  # enc->sem
                    if signal in inv:
                        signal = inv[signal]
                except Exception as e:
                    log.info(f"{symbol} prediction failed: {e}")
                    continue

                action = map_signal_to_order(signal)
                if action == "HOLD":
                    log.info(f"{symbol} [{tf}] HOLD")
                    continue

                # Sizing
                notional = position_size(api, symbol, MAX_POS_USD, MAX_PCT_PER_TRADE)
                if notional <= 0:
                    log.info(f"{symbol} no available buying power.")
                    continue

                # Flatten opposite side before entering (simple approach)
                try:
                    pos = None
                    positions = api.list_positions()
                    for p in positions:
                        if p.symbol == symbol:
                            pos = p
                            break
                    if pos:
                        qty = abs(float(pos.qty))
                        if (action == "BUY" and float(pos.qty) < 0) or (action == "SELL" and float(pos.qty) > 0):
                            side_flat = "sell" if float(pos.qty) > 0 else "buy"
                            api.submit_order(symbol=symbol, side=side_flat, qty=str(int(qty)), type="market", time_in_force="day")
                            log.info(f"{symbol} flattened existing position.")
                            time.sleep(1)
                except Exception as e:
                    log.warning(f"{symbol} flatten attempt failed: {e}")

                # Place order
                try:
                    o = submit_order(api, action, symbol, notional)
                    log.info(f"{symbol} [{tf}] {action} notional={notional:.0f} -> {o.id if o else 'no order'}")
                except Exception as e:
                    log.error(f"{symbol} order failed: {e}")

                # (Optional) set bracket-like exits via OCO or monitor stops yourself.
                # For simplicity, you can schedule a watcher that places stop-loss / take-profit
                # after the fill, or use trailing stops.

            # Re-evaluate which timeframe is best every N cycles (optional)
            # tf_new = choose_timeframe(pipes)
            # if tf_new and tf_new != tf:
            #     tf = tf_new
            #     pipe = pipes[tf]
            #     strat = AdvancedTradingStrategy(pipe)
            #     log.info(f"Switched timeframe to: {tf}")

            time.sleep(POLL_SECONDS)

        except KeyboardInterrupt:
            log.info("Interrupted. Exiting.")
            break
        except Exception as e:
            log.error(f"Loop error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    main()
