import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import yaml
import logging


class LabelCreator:
    """Creates target labels for machine learning"""

    def __init__(self, config_path: str = "config/feature_config.yaml"):
        # Load user-provided config
        try:
            with open(config_path, 'r') as f:
                raw = yaml.safe_load(f) or {}
        except Exception as e:
            logging.getLogger(__name__).warning(
                f"Could not read config at {config_path}: {e}. Using defaults."
            )
            raw = {}

        # Set up default target configuration
        defaults = {
            'horizons': [1, 5, 10],
            'thresholds': {'buy': 0.01, 'sell': -0.01},
            'confidence_method': 'default'
        }
        # Merge raw targets into defaults
        targets = defaults.copy()
        if 'targets' in raw and isinstance(raw['targets'], dict):
            raw_t = raw['targets']
            if 'horizons' in raw_t and isinstance(raw_t['horizons'], list):
                targets['horizons'] = raw_t['horizons']
            if 'thresholds' in raw_t and isinstance(raw_t['thresholds'], dict):
                targets['thresholds'].update(raw_t['thresholds'])
            if 'confidence_method' in raw_t:
                targets['confidence_method'] = raw_t['confidence_method']

        self.config = {'targets': targets}
        self.logger = logging.getLogger(__name__)

    def create_labels(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Create labels for all timeframes and horizons"""
        labeled_data = {}

        for timeframe, df in data.items():
            self.logger.info(f"Creating labels for {timeframe}")
            df_labeled = df.copy()

            # Create horizon-based classification signals
            for horizon in self.config['targets']['horizons']:
                df_labeled = self._create_horizon_labels(df_labeled, horizon, timeframe)

            # Confidence, regression, risk-adjusted
            df_labeled = self._create_confidence_scores(df_labeled, timeframe)
            df_labeled = self._create_regression_targets(df_labeled, timeframe)
            df_labeled = self._create_risk_adjusted_labels(df_labeled, timeframe)

            labeled_data[timeframe] = df_labeled

        return labeled_data

    def _create_horizon_labels(self, df: pd.DataFrame, horizon: int, timeframe: str) -> pd.DataFrame:
        if 'close' not in df.columns:
            self.logger.warning("No 'close' column found. Cannot create price-based labels.")
            return df

        suffix = f'{timeframe}_{horizon}'
        future_returns = df['close'].pct_change(horizon).shift(-horizon)
        df[f'future_return_{suffix}'] = future_returns

        buy_thr = self.config['targets']['thresholds']['buy']
        sell_thr = self.config['targets']['thresholds']['sell']

        labels = np.where(
            future_returns > buy_thr, 2,
            np.where(future_returns < sell_thr, 0, 1)
        )
        df[f'label_{suffix}'] = labels
        df[f'buy_signal_{suffix}'] = (future_returns > buy_thr).astype(int)
        df[f'sell_signal_{suffix}'] = (future_returns < sell_thr).astype(int)

        # Detailed labels
        df[f'label_detailed_{suffix}'] = np.where(
            future_returns > buy_thr * 2, 4,
            np.where(
                future_returns > buy_thr, 3,
                np.where(
                    future_returns > sell_thr, 2,
                    np.where(
                        future_returns > sell_thr * 2, 1,
                        0
                    )
                )
            )
        )

        return df

    def _create_confidence_scores(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        method = self.config['targets'].get('confidence_method', 'default')

        for horizon in self.config['targets']['horizons']:
            suffix = f'{timeframe}_{horizon}'
            ret_col = f'future_return_{suffix}'
            if ret_col not in df.columns:
                continue

            future_returns = df[ret_col]

            if method == "volatility_adjusted":
                returns = df['close'].pct_change()
                volatility = returns.rolling(horizon).std()
                confidence = np.abs(future_returns) / (volatility + 1e-8)
                confidence = np.tanh(confidence)
            elif method == "magnitude":
                confidence = np.abs(future_returns)
                lo, hi = confidence.quantile(0.1), confidence.quantile(0.9)
                confidence = (confidence - lo) / (hi - lo)
                confidence = np.clip(confidence, 0, 1)
            else:
                confidence = np.abs(future_returns)
                q95 = confidence.quantile(0.95)
                confidence = confidence / (q95 + 1e-8)
                confidence = np.clip(confidence, 0, 1)

            df[f'confidence_{suffix}'] = confidence

        return df

    def _create_regression_targets(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        for horizon in self.config['targets']['horizons']:
            suffix = f'{timeframe}_{horizon}'
            ret_col = f'future_return_{suffix}'
            if ret_col not in df.columns:
                continue

            future_returns = df[ret_col]
            df[f'log_return_{suffix}'] = np.log1p(future_returns)
            cap = np.percentile(np.abs(future_returns.dropna()), 95)
            df[f'capped_return_{suffix}'] = np.clip(future_returns, -cap, cap)
            df[f'return_rank_{suffix}'] = future_returns.rank(pct=True)

        return df

    def _create_risk_adjusted_labels(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        for horizon in self.config['targets']['horizons']:
            suffix = f'{timeframe}_{horizon}'
            ret_col = f'future_return_{suffix}'
            if ret_col not in df.columns:
                continue

            future_returns = df[ret_col]
            neg = future_returns[future_returns < 0]
            if len(neg) > 0:
                dd = neg.std()
                radj = future_returns / (dd + 1e-8)

                buy_thr = self.config['targets']['thresholds']['buy'] / (dd + 1e-8)
                sell_thr = self.config['targets']['thresholds']['sell'] / (dd + 1e-8)

                df[f'risk_adj_label_{suffix}'] = np.where(
                    radj > buy_thr, 2,
                    np.where(radj < sell_thr, 0, 1)
                )
                df[f'risk_adj_return_{suffix}'] = radj

        return df

    def get_label_statistics(self, df: pd.DataFrame, timeframe: str) -> Dict:
        stats = {}

        for horizon in self.config['targets']['horizons']:
            suffix = f'{timeframe}_{horizon}'
            label_col = f'label_{suffix}'
            ret_col = f'future_return_{suffix}'

            if label_col not in df.columns:
                continue

            class_dist = df[label_col].value_counts(normalize=True).sort_index()

            return_stats = {}
            if ret_col in df.columns:
                r = df[ret_col].dropna()
                return_stats = {
                    'mean': r.mean(),
                    'std': r.std(),
                    'skew': r.skew(),
                    'kurtosis': r.kurtosis(),
                    'sharpe': (r.mean() / r.std()) if r.std() > 0 else 0
                }

            stats[suffix] = {
                'class_distribution': class_dist.to_dict(),
                'return_statistics': return_stats,
                'total_samples': int(df[label_col].notna().sum())
            }

        return stats

    def validate_labels(self, df: pd.DataFrame, timeframe: str) -> List[str]:
        issues = []

        for horizon in self.config['targets']['horizons']:
            suffix = f'{timeframe}_{horizon}'
            label_col = f'label_{suffix}'
            ret_col = f'future_return_{suffix}'

            if label_col not in df.columns:
                issues.append(f"Missing label column: {label_col}")
                continue

            counts = df[label_col].value_counts()
            min_ratio = counts.min() / counts.sum() if counts.sum() > 0 else 0
            if min_ratio < 0.05:
                issues.append(
                    f"Severe class imbalance in {label_col}: min class ratio = {min_ratio:.3f}"
                )

            valid = int(df[label_col].notna().sum())
            if valid < 1000:
                issues.append(f"Insufficient samples in {label_col}: {valid}")

            if ret_col in df.columns:
                extreme = (df[ret_col].abs() > 0.5).sum()
                if extreme > len(df) * 0.01:
                    issues.append(
                        f"Too many extreme returns in {label_col}: {extreme} (>1%)"
                    )

        return issues
