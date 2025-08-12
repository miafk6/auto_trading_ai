import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV
from typing import Dict, List, Tuple
import yaml
import logging


class FeatureSelector:
    """Advanced feature selection methods for trading data"""

    def __init__(self, config_path: str = "config/feature_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.logger = logging.getLogger(__name__)
        self.selected_features_ = {}
        self.feature_scores_ = {}

    def select_features(self, X: pd.DataFrame, y: pd.Series, method: str = "comprehensive") -> pd.DataFrame:
        """Main feature selection pipeline"""

        self.logger.info(f"Starting feature selection with {len(X.columns)} features")

        if method == "comprehensive":
            selected_features = self._comprehensive_selection(X, y)
        elif method == "correlation":
            selected_features = self._correlation_selection(X, y)
        elif method == "tree_based":
            selected_features = self._tree_based_selection(X, y)
        elif method == "lasso":
            selected_features = self._lasso_selection(X, y)
        else:
            raise ValueError(f"Unknown selection method: {method}")

        self.logger.info(f"Selected {len(selected_features)} features")
        return X[selected_features]

    def _comprehensive_selection(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """Comprehensive feature selection combining multiple methods"""

        # 1. Remove highly correlated features
        X_uncorr = self._remove_correlated_features(X)

        # 2. Statistical feature selection
        statistical_features = self._statistical_selection(X_uncorr, y)

        # 3. Tree-based importance
        tree_features = self._tree_based_selection(X_uncorr[statistical_features], y)

        # 4. L1 regularization
        lasso_features = self._lasso_selection(X_uncorr[tree_features], y)

        # 5. Final validation - ensure we have enough features
        final_features = lasso_features
        min_features = min(50, len(X.columns) // 4)

        if len(final_features) < min_features:
            self.logger.warning(f"Only {len(final_features)} features selected, adding back top tree features")
            # Add back top tree-based features
            tree_scores = self.feature_scores_.get('tree_based', {})
            additional_features = [f for f, _ in sorted(tree_scores.items(), key=lambda x: x[1], reverse=True)]
            final_features.extend(additional_features[:min_features - len(final_features)])
            final_features = list(set(final_features))  # Remove duplicates

        self.selected_features_['comprehensive'] = final_features
        return final_features

    def _remove_correlated_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Remove highly correlated features"""
        corr_threshold = self.config['feature_selection']['correlation_threshold']

        # Calculate correlation matrix
        corr_matrix = X.corr().abs()

        # Find highly correlated pairs
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )

        # Find features to drop
        to_drop = [
            column for column in upper_triangle.columns
            if any(upper_triangle[column] > corr_threshold)
        ]

        self.logger.info(f"Removing {len(to_drop)} highly correlated features")
        return X.drop(columns=to_drop)

    def _statistical_selection(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """Statistical feature selection using F-statistics and mutual information"""

        # F-test selection
        f_selector = SelectKBest(
            score_func=f_classif,
            k=min(self.config['feature_selection']['max_features'], len(X.columns))
        )

        try:
            f_selector.fit(X, y)
            f_scores = dict(zip(X.columns, f_selector.scores_))
            f_selected = X.columns[f_selector.get_support()].tolist()
        except Exception as e:
            self.logger.warning(f"F-test selection failed: {e}")
            f_scores = {}
            f_selected = X.columns.tolist()

        # Mutual information selection
        try:
            mi_scores = mutual_info_classif(X, y, random_state=42)
            mi_dict = dict(zip(X.columns, mi_scores))

            # Select top features by mutual information
            mi_threshold = np.percentile(mi_scores, 75)  # Top 25%
            mi_selected = [feat for feat, score in mi_dict.items() if score >= mi_threshold]
        except Exception as e:
            self.logger.warning(f"Mutual information selection failed: {e}")
            mi_dict = {}
            mi_selected = X.columns.tolist()

        # Combine both methods
        combined_features = list(set(f_selected + mi_selected))

        # Store scores
        self.feature_scores_['f_test'] = f_scores
        self.feature_scores_['mutual_info'] = mi_dict

        return combined_features

    def _tree_based_selection(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """Tree-based feature importance selection"""

        try:
            # Random Forest for feature importance
            rf = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
                max_depth=10
            )
            rf.fit(X, y)

            # Get feature importances
            importances = dict(zip(X.columns, rf.feature_importances_))

            # Select features above threshold
            importance_threshold = self.config['feature_selection']['importance_threshold']
            selected_features = [
                feat for feat, imp in importances.items()
                if imp >= importance_threshold
            ]

            # If too few features, select top N
            if len(selected_features) < 20:
                selected_features = sorted(
                    importances.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:min(50, len(X.columns))]
                selected_features = [feat for feat, _ in selected_features]

            self.feature_scores_['tree_based'] = importances

        except Exception as e:
            self.logger.warning(f"Tree-based selection failed: {e}")
            selected_features = X.columns.tolist()
            self.feature_scores_['tree_based'] = {}

        return selected_features

    def _lasso_selection(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """L1 regularization feature selection"""

        try:
            # Use LassoCV for automatic alpha selection
            lasso = LassoCV(cv=5, random_state=42, max_iter=1000)
            lasso.fit(X, y)

            # Select features with non-zero coefficients
            selected_mask = lasso.coef_ != 0
            selected_features = X.columns[selected_mask].tolist()

            # Store coefficients
            coefficients = dict(zip(X.columns, lasso.coef_))
            self.feature_scores_['lasso'] = coefficients

        except Exception as e:
            self.logger.warning(f"Lasso selection failed: {e}")
            selected_features = X.columns.tolist()
            self.feature_scores_['lasso'] = {}

        return selected_features

    def _correlation_selection(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """Simple correlation-based feature selection"""

        # Calculate correlation with target
        correlations = X.corrwith(y).abs()

        # Select top correlated features
        top_n = min(self.config['feature_selection']['max_features'], len(X.columns))
        selected_features = correlations.nlargest(top_n).index.tolist()

        self.feature_scores_['correlation'] = correlations.to_dict()

        return selected_features

    def get_feature_report(self) -> pd.DataFrame:
        """Generate comprehensive feature selection report"""

        if not self.feature_scores_:
            return pd.DataFrame()

        # Combine all scores
        all_features = set()
        for scores in self.feature_scores_.values():
            all_features.update(scores.keys())

        report_data = []
        for feature in all_features:
            row = {'feature': feature}

            # Add scores from different methods
            for method, scores in self.feature_scores_.items():
                row[f'{method}_score'] = scores.get(feature, 0)

            # Calculate average rank
            ranks = []
            for method, scores in self.feature_scores_.items():
                if feature in scores:
                    # Convert scores to ranks (higher score = better rank)
                    sorted_features = sorted(scores.items(), key=lambda x: abs(x[1]), reverse=True)
                    rank = next(i for i, (f, _) in enumerate(sorted_features, 1) if f == feature)
                    ranks.append(rank)

            row['avg_rank'] = np.mean(ranks) if ranks else float('inf')
            row['selected_by_methods'] = len(ranks)

            report_data.append(row)

        report_df = pd.DataFrame(report_data)
        report_df = report_df.sort_values('avg_rank')

        return report_df

    def validate_selection(self, X: pd.DataFrame, y: pd.Series, selected_features: List[str]) -> Dict:
        """Validate feature selection quality"""

        validation_results = {}

        # Check feature coverage
        validation_results['feature_coverage'] = len(selected_features) / len(X.columns)

        # Check class separability with selected features
        if len(selected_features) > 0:
            X_selected = X[selected_features]

            # Calculate between-class variance vs within-class variance
            unique_classes = y.unique()
            if len(unique_classes) > 1:
                between_var = []
                within_var = []

                for feature in selected_features:
                    class_means = [X_selected[y == cls][feature].mean() for cls in unique_classes]
                    overall_mean = X_selected[feature].mean()

                    # Between-class variance
                    between = np.mean([(mean - overall_mean) ** 2 for mean in class_means])
                    between_var.append(between)

                    # Within-class variance
                    within = np.mean([X_selected[y == cls][feature].var() for cls in unique_classes])
                    within_var.append(within)

                validation_results['avg_between_class_var'] = np.mean(between_var)
                validation_results['avg_within_class_var'] = np.mean(within_var)
                validation_results['separability_ratio'] = (
                        np.mean(between_var) / (np.mean(within_var) + 1e-8)
                )

        # Check for remaining high correlations
        if len(selected_features) > 1:
            selected_corr = X[selected_features].corr().abs()
            # Get upper triangle excluding diagonal
            upper_triangle = selected_corr.where(
                np.triu(np.ones(selected_corr.shape), k=1).astype(bool)
            )
            high_corr_pairs = (upper_triangle > 0.8).sum().sum()
            validation_results['high_corr_pairs'] = high_corr_pairs

        return validation_results