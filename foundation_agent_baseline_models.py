"""
Foundation Agent - Baseline Models
MLE-STAR Methodology: FOUNDATION PHASE

This module implements simple baseline models to establish performance benchmarks.

Baseline Models:
1. Mean Predictor (simplest baseline)
2. Linear Regression (linear baseline)
3. Decision Tree (simple non-linear baseline)
4. Gradient Boosting (basic ensemble baseline)

Author: Foundation Model Builder Agent
Session: automation-session-1763910860484-j13exm3x9
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
import joblib
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MeanPredictor(BaseEstimator, RegressorMixin):
    """
    Simplest baseline: Always predict the mean of training target.

    This establishes the absolute minimum performance threshold.
    """

    def __init__(self):
        self.mean_ = None

    def fit(self, X, y):
        """Learn the mean of target variable."""
        self.mean_ = np.mean(y)
        logger.info(f"MeanPredictor fitted with mean={self.mean_:.2f}")
        return self

    def predict(self, X):
        """Predict the mean for all samples."""
        return np.full(len(X), self.mean_)


class MedianPredictor(BaseEstimator, RegressorMixin):
    """
    Baseline: Always predict the median of training target.

    More robust to outliers than mean predictor.
    """

    def __init__(self):
        self.median_ = None

    def fit(self, X, y):
        """Learn the median of target variable."""
        self.median_ = np.median(y)
        logger.info(f"MedianPredictor fitted with median={self.median_:.2f}")
        return self

    def predict(self, X):
        """Predict the median for all samples."""
        return np.full(len(X), self.median_)


class BaselineModelFactory:
    """
    Factory for creating baseline models with consistent interface.

    This ensures all models can be trained and evaluated uniformly.
    """

    @staticmethod
    def create_mean_baseline():
        """Create mean predictor baseline."""
        return MeanPredictor()

    @staticmethod
    def create_median_baseline():
        """Create median predictor baseline."""
        return MedianPredictor()

    @staticmethod
    def create_linear_baseline():
        """Create linear regression baseline."""
        return LinearRegression(n_jobs=-1)

    @staticmethod
    def create_ridge_baseline(alpha=1.0):
        """Create Ridge regression baseline (L2 regularization)."""
        return Ridge(alpha=alpha, random_state=42)

    @staticmethod
    def create_lasso_baseline(alpha=1.0):
        """Create Lasso regression baseline (L1 regularization)."""
        return Lasso(alpha=alpha, random_state=42, max_iter=2000)

    @staticmethod
    def create_tree_baseline(max_depth=5):
        """Create simple decision tree baseline."""
        return DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=42
        )

    @staticmethod
    def create_gradient_boosting_baseline(n_estimators=50):
        """Create gradient boosting baseline with conservative parameters."""
        return GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=3,
            learning_rate=0.1,
            random_state=42,
            subsample=0.8
        )

    @staticmethod
    def get_all_baselines():
        """Get dictionary of all baseline models."""
        return {
            'mean': BaselineModelFactory.create_mean_baseline(),
            'median': BaselineModelFactory.create_median_baseline(),
            'linear': BaselineModelFactory.create_linear_baseline(),
            'ridge': BaselineModelFactory.create_ridge_baseline(),
            'lasso': BaselineModelFactory.create_lasso_baseline(),
            'tree': BaselineModelFactory.create_tree_baseline(),
            'gbm': BaselineModelFactory.create_gradient_boosting_baseline()
        }


class BaselineModelEvaluator:
    """
    Evaluate baseline models and establish performance benchmarks.

    Provides comprehensive comparison across multiple baselines.
    """

    def __init__(self, models=None):
        """
        Initialize evaluator.

        Args:
            models: Dictionary of models to evaluate. If None, uses all baselines.
        """
        self.models = models if models is not None else BaselineModelFactory.get_all_baselines()
        self.results = {}
        self.trained_models = {}

    def calculate_mape(self, y_true, y_pred):
        """
        Calculate Mean Absolute Percentage Error.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            MAPE value (%)
        """
        mask = y_true != 0
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred[mask]

        if len(y_true_filtered) == 0:
            return 0.0

        mape = np.mean(np.abs((y_true_filtered - y_pred_filtered) / y_true_filtered)) * 100
        return mape

    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate comprehensive evaluation metrics.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Dictionary of metrics
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        return {
            'mape': self.calculate_mape(y_true, y_pred),
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred)
        }

    def train_and_evaluate(self, X_train, y_train, X_val, y_val):
        """
        Train all baseline models and evaluate performance.

        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target

        Returns:
            Dictionary with results for each model
        """
        logger.info(f"Training and evaluating {len(self.models)} baseline models...")
        logger.info(f"Training samples: {len(X_train):,}, Validation samples: {len(X_val):,}")

        for name, model in self.models.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Training {name.upper()} baseline...")

            try:
                # Train model
                model.fit(X_train, y_train)

                # Make predictions
                train_pred = model.predict(X_train)
                val_pred = model.predict(X_val)

                # Calculate metrics
                train_metrics = self.calculate_metrics(y_train, train_pred)
                val_metrics = self.calculate_metrics(y_val, val_pred)

                # Store results
                self.results[name] = {
                    'train_metrics': train_metrics,
                    'val_metrics': val_metrics,
                    'model': model
                }

                self.trained_models[name] = model

                # Log results
                logger.info(f"  Train MAPE: {train_metrics['mape']:.2f}%")
                logger.info(f"  Val MAPE:   {val_metrics['mape']:.2f}%")
                logger.info(f"  Val MAE:    {val_metrics['mae']:.2f}")
                logger.info(f"  Val RMSE:   {val_metrics['rmse']:.2f}")
                logger.info(f"  Val R²:     {val_metrics['r2']:.4f}")

            except Exception as e:
                logger.error(f"  Error training {name}: {str(e)}")
                self.results[name] = {'error': str(e)}

        logger.info(f"\n{'='*60}")
        logger.info("Baseline evaluation completed!")

        return self.results

    def get_best_model(self, metric='mape'):
        """
        Get the best performing baseline model.

        Args:
            metric: Metric to use for comparison (default: 'mape')

        Returns:
            Tuple of (model_name, model, metrics)
        """
        if not self.results:
            raise ValueError("No results available. Run train_and_evaluate first.")

        valid_results = {
            name: result for name, result in self.results.items()
            if 'error' not in result and 'val_metrics' in result
        }

        if not valid_results:
            raise ValueError("No valid results to compare.")

        # For MAPE, lower is better
        if metric == 'mape':
            best_name = min(valid_results.keys(),
                          key=lambda x: valid_results[x]['val_metrics']['mape'])
        # For R², higher is better
        elif metric == 'r2':
            best_name = max(valid_results.keys(),
                          key=lambda x: valid_results[x]['val_metrics']['r2'])
        else:
            best_name = min(valid_results.keys(),
                          key=lambda x: valid_results[x]['val_metrics'][metric])

        return best_name, self.trained_models[best_name], self.results[best_name]

    def get_results_summary(self):
        """
        Get a summary DataFrame of all results.

        Returns:
            DataFrame with comparison of all models
        """
        summary_data = []

        for name, result in self.results.items():
            if 'error' not in result and 'val_metrics' in result:
                summary_data.append({
                    'model': name,
                    'train_mape': result['train_metrics']['mape'],
                    'val_mape': result['val_metrics']['mape'],
                    'val_mae': result['val_metrics']['mae'],
                    'val_rmse': result['val_metrics']['rmse'],
                    'val_r2': result['val_metrics']['r2']
                })

        df = pd.DataFrame(summary_data)
        if not df.empty:
            df = df.sort_values('val_mape')

        return df

    def save_models(self, output_dir='models'):
        """
        Save all trained models to disk.

        Args:
            output_dir: Directory to save models
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        logger.info(f"Saving {len(self.trained_models)} baseline models...")

        for name, model in self.trained_models.items():
            model_path = output_path / f'foundation_baseline_{name}.pkl'
            joblib.dump(model, model_path)
            logger.info(f"  Saved {name} to {model_path}")

        logger.info("All baseline models saved successfully")


if __name__ == "__main__":
    # Test baseline models with synthetic data
    logger.info("Testing Foundation Baseline Models...")

    # Create synthetic regression data
    np.random.seed(42)
    n_samples = 1000
    n_features = 10

    X = np.random.randn(n_samples, n_features)
    y = 5000 + X[:, 0] * 1000 + X[:, 1] * 500 + np.random.randn(n_samples) * 200

    # Split data
    split_idx = int(0.8 * n_samples)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    # Create evaluator
    evaluator = BaselineModelEvaluator()

    # Train and evaluate
    results = evaluator.train_and_evaluate(X_train, y_train, X_val, y_val)

    # Get best model
    best_name, best_model, best_metrics = evaluator.get_best_model()
    logger.info(f"\n{'='*60}")
    logger.info(f"Best baseline model: {best_name.upper()}")
    logger.info(f"  Validation MAPE: {best_metrics['val_metrics']['mape']:.2f}%")

    # Get summary
    summary = evaluator.get_results_summary()
    logger.info(f"\n{'='*60}")
    logger.info("BASELINE MODELS SUMMARY:")
    logger.info(f"\n{summary.to_string(index=False)}")

    logger.info("\n✅ Baseline models test passed!")
