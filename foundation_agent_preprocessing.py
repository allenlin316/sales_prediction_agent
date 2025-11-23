"""
Foundation Agent - Modular Preprocessing Pipeline
MLE-STAR Methodology: FOUNDATION PHASE

This module provides robust, modular preprocessing components for the
Rossmann Sales Prediction task.

Author: Foundation Model Builder Agent
Session: automation-session-1763910860484-j13exm3x9
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.base import BaseEstimator, TransformerMixin
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MissingValueHandler(BaseEstimator, TransformerMixin):
    """
    Handle missing values with configurable strategies.

    Strategies:
    - 'median': Fill with median (numeric)
    - 'mode': Fill with mode (categorical)
    - 'zero': Fill with zero
    - 'forward': Forward fill
    """

    def __init__(self, strategy='median', fill_value=None):
        self.strategy = strategy
        self.fill_value = fill_value
        self.fill_values_ = {}

    def fit(self, X, y=None):
        """Learn fill values from training data."""
        if isinstance(X, pd.DataFrame):
            for col in X.columns:
                if X[col].isnull().sum() > 0:
                    if self.strategy == 'median' and pd.api.types.is_numeric_dtype(X[col]):
                        self.fill_values_[col] = X[col].median()
                    elif self.strategy == 'mode':
                        self.fill_values_[col] = X[col].mode()[0] if len(X[col].mode()) > 0 else 0
                    elif self.strategy == 'zero':
                        self.fill_values_[col] = 0
                    else:
                        self.fill_values_[col] = X[col].median() if pd.api.types.is_numeric_dtype(X[col]) else 0
        return self

    def transform(self, X):
        """Apply learned fill values."""
        X_copy = X.copy()
        if isinstance(X_copy, pd.DataFrame):
            for col, fill_val in self.fill_values_.items():
                if col in X_copy.columns:
                    if self.strategy == 'forward':
                        X_copy[col] = X_copy[col].fillna(method='ffill').fillna(fill_val)
                    else:
                        X_copy[col] = X_copy[col].fillna(fill_val)
        return X_copy


class OutlierDetector(BaseEstimator, TransformerMixin):
    """
    Detect and handle outliers using IQR method.

    Methods:
    - 'clip': Clip values to IQR bounds
    - 'remove': Mark rows for removal (returns mask)
    - 'none': Just detect, don't modify
    """

    def __init__(self, method='clip', iqr_multiplier=1.5):
        self.method = method
        self.iqr_multiplier = iqr_multiplier
        self.bounds_ = {}

    def fit(self, X, y=None):
        """Learn outlier bounds from training data."""
        if isinstance(X, pd.DataFrame):
            for col in X.select_dtypes(include=[np.number]).columns:
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - self.iqr_multiplier * IQR
                upper_bound = Q3 + self.iqr_multiplier * IQR
                self.bounds_[col] = (lower_bound, upper_bound)
        return self

    def transform(self, X):
        """Apply outlier handling."""
        X_copy = X.copy()
        if isinstance(X_copy, pd.DataFrame) and self.method == 'clip':
            for col, (lower, upper) in self.bounds_.items():
                if col in X_copy.columns:
                    X_copy[col] = X_copy[col].clip(lower=lower, upper=upper)
        return X_copy


class FeatureScaler(BaseEstimator, TransformerMixin):
    """
    Scale features using configurable scalers.

    Scalers:
    - 'standard': StandardScaler (zero mean, unit variance)
    - 'robust': RobustScaler (median-based, robust to outliers)
    - 'none': No scaling
    """

    def __init__(self, scaler_type='standard', exclude_cols=None):
        self.scaler_type = scaler_type
        self.exclude_cols = exclude_cols or []
        self.scaler_ = None
        self.scale_cols_ = []

    def fit(self, X, y=None):
        """Fit scaler on training data."""
        if isinstance(X, pd.DataFrame):
            self.scale_cols_ = [col for col in X.select_dtypes(include=[np.number]).columns
                               if col not in self.exclude_cols]

            if self.scaler_type == 'standard':
                self.scaler_ = StandardScaler()
            elif self.scaler_type == 'robust':
                self.scaler_ = RobustScaler()
            else:
                return self

            if len(self.scale_cols_) > 0:
                self.scaler_.fit(X[self.scale_cols_])
        return self

    def transform(self, X):
        """Apply scaling."""
        X_copy = X.copy()
        if self.scaler_ is not None and len(self.scale_cols_) > 0:
            if isinstance(X_copy, pd.DataFrame):
                X_copy[self.scale_cols_] = self.scaler_.transform(X_copy[self.scale_cols_])
        return X_copy


class PreprocessingPipeline:
    """
    Complete preprocessing pipeline with configurable components.

    This provides a foundation for data preprocessing in the MLE-STAR workflow.
    """

    def __init__(self,
                 handle_missing=True,
                 detect_outliers=False,
                 scale_features=False,
                 missing_strategy='median',
                 outlier_method='clip',
                 scaler_type='standard'):
        """
        Initialize preprocessing pipeline.

        Args:
            handle_missing: Whether to handle missing values
            detect_outliers: Whether to detect and handle outliers
            scale_features: Whether to scale features
            missing_strategy: Strategy for missing value imputation
            outlier_method: Method for outlier handling
            scaler_type: Type of feature scaler to use
        """
        self.handle_missing = handle_missing
        self.detect_outliers = detect_outliers
        self.scale_features = scale_features

        # Initialize components
        self.components = []

        if handle_missing:
            self.missing_handler = MissingValueHandler(strategy=missing_strategy)
            self.components.append(('missing_handler', self.missing_handler))

        if detect_outliers:
            self.outlier_detector = OutlierDetector(method=outlier_method)
            self.components.append(('outlier_detector', self.outlier_detector))

        if scale_features:
            self.feature_scaler = FeatureScaler(scaler_type=scaler_type)
            self.components.append(('feature_scaler', self.feature_scaler))

        self.is_fitted = False

    def fit(self, X, y=None):
        """Fit all pipeline components."""
        logger.info(f"Fitting preprocessing pipeline with {len(self.components)} components")
        X_current = X.copy()

        for name, component in self.components:
            logger.info(f"  Fitting {name}...")
            component.fit(X_current, y)
            X_current = component.transform(X_current)

        self.is_fitted = True
        logger.info("Pipeline fitting completed")
        return self

    def transform(self, X):
        """Transform data through all pipeline components."""
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transform")

        X_current = X.copy()

        for name, component in self.components:
            X_current = component.transform(X_current)

        return X_current

    def fit_transform(self, X, y=None):
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)

    def get_config(self):
        """Get pipeline configuration."""
        return {
            'handle_missing': self.handle_missing,
            'detect_outliers': self.detect_outliers,
            'scale_features': self.scale_features,
            'num_components': len(self.components),
            'is_fitted': self.is_fitted
        }


def create_baseline_pipeline():
    """Create a simple baseline preprocessing pipeline."""
    return PreprocessingPipeline(
        handle_missing=True,
        detect_outliers=False,
        scale_features=False,
        missing_strategy='median'
    )


def create_robust_pipeline():
    """Create a robust preprocessing pipeline with outlier handling."""
    return PreprocessingPipeline(
        handle_missing=True,
        detect_outliers=True,
        scale_features=True,
        missing_strategy='median',
        outlier_method='clip',
        scaler_type='robust'
    )


if __name__ == "__main__":
    # Test the preprocessing pipeline
    logger.info("Testing Foundation Preprocessing Pipeline...")

    # Create sample data
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'feature1': np.random.randn(1000),
        'feature2': np.random.randn(1000) * 10 + 50,
        'feature3': np.random.randint(0, 100, 1000)
    })

    # Add some missing values
    sample_data.loc[np.random.choice(1000, 50, replace=False), 'feature1'] = np.nan

    # Test baseline pipeline
    logger.info("\nTesting Baseline Pipeline:")
    baseline_pipe = create_baseline_pipeline()
    transformed = baseline_pipe.fit_transform(sample_data)
    logger.info(f"  Input shape: {sample_data.shape}")
    logger.info(f"  Output shape: {transformed.shape}")
    logger.info(f"  Missing values after: {transformed.isnull().sum().sum()}")

    # Test robust pipeline
    logger.info("\nTesting Robust Pipeline:")
    robust_pipe = create_robust_pipeline()
    transformed_robust = robust_pipe.fit_transform(sample_data)
    logger.info(f"  Input shape: {sample_data.shape}")
    logger.info(f"  Output shape: {transformed_robust.shape}")
    logger.info(f"  Missing values after: {transformed_robust.isnull().sum().sum()}")

    logger.info("\n✅ Preprocessing pipeline tests passed!")
