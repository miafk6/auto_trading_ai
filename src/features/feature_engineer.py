import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import yaml
import logging
import re
from pathlib import Path

_RX_SMA = re.compile(r"sma_(\d+)$")

def _safe_mean(cols: List[str], df: pd.DataFrame) -> Optional[pd.Series]:
    keep = [c for c in cols if c in df.columns]
    return df[keep].mean(axis=1) if keep else None

def _to_dt(s: pd.Series) -> pd.Series:
    out = pd.to_datetime(s, errors="coerce")
    try:
        out = out.dt.tz_localize(None)
    except Exception:
        pass
    return out

class AdvancedFeatureEngineer:
    """Creates advanced features from basic technical indicators (robust & TF-safe)."""

    def __init__(self, config_path: str = "config/feature_config.yaml"):
        self.logger = logging.getLogger(__name__)
        self.config = {
            "timeframes": {
                "rolling_windows": [10, 20, 50]
            }
        }
        try:
            p = Path(config_path)
            if p.exists():
                with p.open("r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f) or {}
                # shallow merge of defaults
                if "timeframes" in loaded and "rolling_windows" in loaded["timeframes"]:
                    self.config["timeframes"]["rolling_windows"] = loaded["timeframes"]["rolling_windows"]
            else:
                self.logger.warning(f"feature_config.yaml not found at {config_path}; using defaults {self.config}")
        except Exception as e:
            self.logger.warning(f"Could not read {config_path}: {e}; using defaults {self.config}")

    # -------- public API --------
    def create_advanced_features(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Create advanced features for all timeframes (enhanced version with new trading features)."""
        enhanced: Dict[str, pd.DataFrame] = {}
        # Precompute datetime columns to enable safe asof joins
        data_dt: Dict[str, pd.DataFrame] = {}
        for tf, df in data.items():
            d = df.copy()
            if "timestamp" in d.columns:
                d["__ts__"] = _to_dt(d["timestamp"])
            else:
                # If missing timestamp, we can't align TFs—keep as is
                d["__ts__"] = pd.NaT
            d = d.sort_values("__ts__").reset_index(drop=True)
            data_dt[tf] = d

        for timeframe, df in data_dt.items():
            self.logger.info(f"Creating advanced features for {timeframe}")
            x = df.copy()
            x.columns = x.columns.str.lower()  # <--- Add this line to normalize

            # 1) Rolling window features (min_periods to reduce early NaNs)
            x = self._create_rolling_features(x, timeframe)

            # 2) Composite indicators
            x = self._create_composite_indicators(x)

            # 3) Cross-timeframe features (only if multiple TFs and we have timestamps)
            if len(data_dt) > 1 and x["__ts__"].notna().any():
                x = self._create_cross_timeframe_features(x, data_dt, timeframe)

            # 4) Pattern-based features
            x = self._create_pattern_features(x)

            # 5) Market regime features
            x = self._create_regime_features(x)

            # 6) ADD NEW ENHANCED TRADING FEATURES HERE
            try:
                from .enhanced_trading_features import add_enhanced_features_to_pipeline
                x = add_enhanced_features_to_pipeline(x)
                self.logger.info(f"Added enhanced trading features for {timeframe}")
            except ImportError as e:
                self.logger.warning(f"Enhanced trading features module not found: {e}")
            except Exception as e:
                self.logger.warning(f"Could not add enhanced features for {timeframe}: {e}")

            # Clean helper column
            if "__ts__" in x.columns:
                # Keep if you like for debugging; otherwise drop:
                x = x.drop(columns=["__ts__"], errors="ignore")

            enhanced[timeframe] = x

        return enhanced

    # -------- internals --------
    def _create_rolling_features(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Create rolling window features (robust to NaNs and short series)."""
        windows = list(self.config["timeframes"]["rolling_windows"])
        out = df.copy()

        for w in windows:
            mp = max(2, min(w, int(w * 0.6)))  # min_periods ~60% of window, at least 2

            if "close" in out.columns:
                ret = out["close"].pct_change()
                out[f"volatility_{w}"]   = ret.rolling(w, min_periods=mp).std()
                out[f"returns_skew_{w}"] = ret.rolling(w, min_periods=mp).skew()
                out[f"returns_kurt_{w}"] = ret.rolling(w, min_periods=mp).kurt()

            if "volume" in out.columns and "close" in out.columns:
                # Rolling corr can be NaN if variance=0; fill with 0
                corr = out["close"].rolling(w, min_periods=mp).corr(out["volume"])
                out[f"price_volume_corr_{w}"] = corr.fillna(0.0)
            # RSI rollups
            if "rsi" in out.columns:
                out[f"rsi_sma_{w}"] = out["rsi"].rolling(w, min_periods=mp).mean()
                out[f"rsi_std_{w}"] = out["rsi"].rolling(w, min_periods=mp).std()

            # MACD momentum: use histogram if available, else delta of macd
            if "macd_hist" in out.columns:
                series = out["macd_hist"]
            elif "macd" in out.columns:
                series = out["macd"].diff()
            else:
                series = None
            if series is not None:
                # fraction of positive changes in the window
                def _pos_frac(a):
                    a = np.asarray(a, dtype=float)
                    if a.size <= 1 or np.all(np.isnan(a)):
                        return np.nan
                    diffs = np.diff(a)
                    diffs = diffs[~np.isnan(diffs)]
                    if diffs.size == 0:
                        return np.nan
                    return np.mean(diffs > 0)
                out[f"macd_momentum_{w}"] = series.rolling(w, min_periods=mp).apply(_pos_frac, raw=False)

        return out

    def _create_composite_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Composite scores; skip missing pieces; avoid NaN cascades."""
        out = df.copy()

        # Momentum composite
        parts = []
        if "rsi" in out.columns:
            out["rsi_normalized"] = (out["rsi"] - 50.0) / 50.0
            parts.append("rsi_normalized")
        if "macd_signal" in out.columns:
            parts.append("macd_signal")
        if "stoch_k" in out.columns:
            out["stoch_normalized"] = (out["stoch_k"] - 50.0) / 50.0
            parts.append("stoch_normalized")
        if "williams_r" in out.columns:
            out["williams_normalized"] = out["williams_r"] / -100.0
            parts.append("williams_normalized")

        mm = _safe_mean(parts, out)
        if mm is not None:
            out["momentum_composite"] = mm

        # Trend composite
        tparts = []
        if "adx" in out.columns:
            out["adx_normalized"] = out["adx"] / 100.0
            tparts.append("adx_normalized")

        # SMA alignment score:
        # For each pair (short,long) where short_window < long_window, score = 1 if SMA_short > SMA_long else 0.
        # The final alignment is the mean of these pairwise scores.
        sma_cols = [c for c in out.columns if _RX_SMA.search(c)]
        if len(sma_cols) >= 2:
            sma_pairs = []
            parsed = []
            for c in sma_cols:
                m = _RX_SMA.search(c)
                if m:
                    parsed.append((int(m.group(1)), c))
            parsed.sort(key=lambda t: t[0])
            for i in range(len(parsed)):
                for j in range(i + 1, len(parsed)):
                    short_c = parsed[i][1]
                    long_c  = parsed[j][1]
                    sma_pairs.append((short_c, long_c))
            if sma_pairs:
                acc = None
                for s, l in sma_pairs:
                    cond = (out[s] > out[l]).astype(float)
                    acc = cond if acc is None else (acc + cond)
                out["sma_alignment"] = acc / len(sma_pairs)
                tparts.append("sma_alignment")

        tm = _safe_mean(tparts, out)
        if tm is not None:
            out["trend_composite"] = tm

        # Volatility composite
        vol_cols = [c for c in out.columns if c.startswith("volatility_") or c == "atr"]
        vm = _safe_mean(vol_cols, out)
        if vm is not None:
            out["volatility_composite"] = vm

        return out

    # -------- cross-timeframe (leakage-safe) --------
    def _create_cross_timeframe_features(self,
                                         cur: pd.DataFrame,
                                         all_data: Dict[str, pd.DataFrame],
                                         cur_tf: str) -> pd.DataFrame:
        """
        Bring selected longer-TF signals down to the current TF using merge_asof
        (backward direction => no lookahead).
        """
        out = cur.copy()
        if "__ts__" not in out.columns or out["__ts__"].isna().all():
            return out

        # Choose a couple of commonly available signals to align (example: RSI from longer TFs)
        wanted_cols = ["rsi", "macd", "macd_signal", "macd_hist", "trend_composite", "momentum_composite"]

        for other_tf, other_df in all_data.items():
            if other_tf == cur_tf:
                continue
            if "__ts__" not in other_df.columns:
                continue

            base_cols = [c for c in wanted_cols if c in other_df.columns]
            if not base_cols:
                continue

            # Prepare right frame for asof
            right = other_df[["__ts__"] + base_cols].dropna(subset=["__ts__"]).sort_values("__ts__")
            if right.empty:
                continue

            # As-of join: for each current ts, take the most recent <= other ts (no future info)
            aligned = pd.merge_asof(
                out.sort_values("__ts__"),
                right,
                on="__ts__",
                direction="backward",
                suffixes=("", f"_{other_tf}")
            )

            # Post-join: create divergence-style features with RSI as a simple demo
            if "rsi" in out.columns and f"rsi_{other_tf}" in aligned.columns:
                out[f"rsi_divergence_{other_tf}"] = out["rsi"] - aligned[f"rsi_{other_tf}"]

            # Also keep the longer-TF signals directly (they're lagged by asof, so no leakage)
            for c in base_cols:
                cname = f"{c}_{other_tf}"
                if cname not in out.columns and cname in aligned.columns:
                    out[cname] = aligned[cname]

        return out

    def _create_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Simple bar-based patterns; guards against missing/NaN."""
        out = df.copy()
        need = all(c in out.columns for c in ["open", "high", "low", "close"])
        if not need:
            return out

        h, l = out["high"], out["low"]
        h1, l1 = h.shift(1), l.shift(1)

        out["higher_high"]  = ((h > h1) & h.notna() & h1.notna()).astype(int)
        out["higher_low"]   = ((l > l1) & l.notna() & l1.notna()).astype(int)
        out["uptrend_pattern"] = (out["higher_high"] & out["higher_low"]).astype(int)

        out["lower_high"]   = ((h < h1) & h.notna() & h1.notna()).astype(int)
        out["lower_low"]    = ((l < l1) & l.notna() & l1.notna()).astype(int)
        out["downtrend_pattern"] = (out["lower_high"] & out["lower_low"]).astype(int)

        out["gap_up"]   = ((out["low"]  > h1) & out["low"].notna() & h1.notna()).astype(int)
        out["gap_down"] = ((out["high"] < l1) & out["high"].notna() & l1.notna()).astype(int)

        out["inside_bar"]  = ((h < h1) & (l > l1) & h.notna() & h1.notna() & l.notna() & l1.notna()).astype(int)
        out["outside_bar"] = ((h > h1) & (l < l1) & h.notna() & h1.notna() & l.notna() & l1.notna()).astype(int)
        return out

    def _create_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volatility & MA-based regimes; avoids NaN explosions."""
        out = df.copy()
        if "close" not in out.columns:
            return out

        # Volatility regime from a medium window, if present
        if "volatility_20" in out.columns:
            vol_ma = out["volatility_20"].rolling(50, min_periods=10).mean()
            out["high_vol_regime"] = ((out["volatility_20"] > (vol_ma * 1.5)) & out["volatility_20"].notna() & vol_ma.notna()).astype(int)
            out["low_vol_regime"]  = ((out["volatility_20"] < (vol_ma * 0.5)) & out["volatility_20"].notna() & vol_ma.notna()).astype(int)

        # Trend regime from classic 50/200 SMA if present
        if "sma_50" in out.columns and "sma_200" in out.columns:
            out["bull_regime"] = ((out["sma_50"] > out["sma_200"]) & out["sma_50"].notna() & out["sma_200"].notna()).astype(int)
            out["bear_regime"] = ((out["sma_50"] < out["sma_200"]) & out["sma_50"].notna() & out["sma_200"].notna()).astype(int)
            # Regime change when bull_regime toggles
            out["regime_change"] = out["bull_regime"].diff().fillna(0).ne(0).astype(int)

        return out

    # (Optional helper) quick importance proxy
    def get_feature_importance_estimate(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        rows = []
        n = len(df)
        for col in numeric_cols:
            rows.append({
                "feature": col,
                "variance": float(df[col].var()),
                "non_null_ratio": float(df[col].notna().sum() / n) if n else 0.0,
                "unique_ratio": float(df[col].nunique() / n) if n else 0.0
            })
        return pd.DataFrame(rows).sort_values("variance", ascending=False)