"""
Foundation Agent - Cross-Validation Framework
MLE-STAR Methodology: FOUNDATION PHASE

This module provides robust cross-validation for time series data.

Cross-validation strategies:
1. Time Series Split (respects temporal ordering)
2. Expanding Window (increasing training set)
3. Rolling Window (fixed-size moving window)

Author: Foundation Model Builder Agent
Session: automation-session-1763910860484-j13exm3x9
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.base import clone
import logging
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
import json

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class CVResult:
    """Data class to store cross-validation results."""
    fold: int
    train_size: int
    val_size: int
    train_score: float
    val_score: float
    metrics: Dict[str, float]


class TimeSeriesCV:
    """
    Time Series Cross-Validation Framework.

    Respects temporal ordering of data to prevent data leakage.
    """

    def __init__(self, n_splits=5, strategy='expanding', gap=0):
        """
        Initialize time series CV.

        Args:
            n_splits: Number of splits/folds
            strategy: 'expanding' (growing train set) or 'rolling' (fixed train set)
            gap: Number of samples to skip between train and validation (prevents leakage)
        """
        self.n_splits = n_splits
        self.strategy = strategy
        self.gap = gap

    def split(self, X, y=None):
        """
        Generate indices to split data into training and validation sets.

        Args:
            X: Feature data (must be sorted by time)
            y: Target data (optional)

        Yields:
            train_idx, val_idx: Indices for each split
        """
        n_samples = len(X)

        if self.strategy == 'expanding':
            # Use sklearn's TimeSeriesSplit for expanding window
            tscv = TimeSeriesSplit(n_splits=self.n_splits, gap=self.gap)
            for train_idx, val_idx in tscv.split(X):
                yield train_idx, val_idx

        elif self.strategy == 'rolling':
            # Implement rolling window strategy
            test_size = n_samples // (self.n_splits + 1)
            train_size = test_size

            for i in range(self.n_splits):
                start_idx = i * test_size
                train_end = start_idx + train_size
                val_start = train_end + self.gap
                val_end = val_start + test_size

                if val_end > n_samples:
                    break

                train_idx = np.arange(start_idx, train_end)
                val_idx = np.arange(val_start, val_end)

                yield train_idx, val_idx

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def get_n_splits(self, X=None, y=None, groups=None):
        """Get number of splitting iterations."""
        return self.n_splits


class ModelEvaluator:
    """
    Evaluate models using time series cross-validation.

    Provides comprehensive performance assessment with multiple metrics.
    """

    def __init__(self, cv=None, scoring_metrics=None):
        """
        Initialize model evaluator.

        Args:
            cv: Cross-validation strategy (TimeSeriesCV instance)
            scoring_metrics: List of metric names to calculate
        """
        self.cv = cv if cv is not None else TimeSeriesCV(n_splits=5, strategy='expanding')
        self.scoring_metrics = scoring_metrics or ['mape', 'mae', 'rmse', 'r2']
        self.results = []

    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate all specified metrics.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Dictionary of metric values
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        metrics = {}

        if 'mape' in self.scoring_metrics:
            mask = y_true != 0
            y_true_filtered = y_true[mask]
            y_pred_filtered = y_pred[mask]
            if len(y_true_filtered) > 0:
                mape = np.mean(np.abs((y_true_filtered - y_pred_filtered) / y_true_filtered)) * 100
                metrics['mape'] = mape
            else:
                metrics['mape'] = 0.0

        if 'mae' in self.scoring_metrics:
            metrics['mae'] = mean_absolute_error(y_true, y_pred)

        if 'rmse' in self.scoring_metrics:
            metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))

        if 'r2' in self.scoring_metrics:
            metrics['r2'] = r2_score(y_true, y_pred)

        return metrics

    def cross_validate(self, model, X, y, return_models=False):
        """
        Perform cross-validation on a model.

        Args:
            model: Sklearn-compatible model
            X: Feature data
            y: Target data
            return_models: Whether to return trained models for each fold

        Returns:
            Dictionary with CV results
        """
        logger.info(f"Starting cross-validation with {self.cv.n_splits} splits...")

        cv_results = []
        trained_models = [] if return_models else None

        for fold_idx, (train_idx, val_idx) in enumerate(self.cv.split(X), 1):
            logger.info(f"  Fold {fold_idx}/{self.cv.n_splits}...")

            # Split data
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # Train model (clone to ensure fresh model for each fold)
            fold_model = clone(model)
            fold_model.fit(X_train, y_train)

            # Make predictions
            train_pred = fold_model.predict(X_train)
            val_pred = fold_model.predict(X_val)

            # Calculate metrics
            train_metrics = self.calculate_metrics(y_train, train_pred)
            val_metrics = self.calculate_metrics(y_val, val_pred)

            # Store results
            result = CVResult(
                fold=fold_idx,
                train_size=len(train_idx),
                val_size=len(val_idx),
                train_score=train_metrics.get('mape', 0),
                val_score=val_metrics.get('mape', 0),
                metrics={
                    'train': train_metrics,
                    'val': val_metrics
                }
            )
            cv_results.append(result)

            if return_models:
                trained_models.append(fold_model)

            logger.info(f"    Train size: {len(train_idx)}, Val size: {len(val_idx)}")
            logger.info(f"    Train MAPE: {train_metrics['mape']:.2f}%, Val MAPE: {val_metrics['mape']:.2f}%")

        # Aggregate results
        aggregated = self._aggregate_results(cv_results)

        logger.info(f"\nCross-validation completed!")
        logger.info(f"  Mean Val MAPE: {aggregated['mean_val_mape']:.2f}% (+/- {aggregated['std_val_mape']:.2f}%)")

        return {
            'cv_results': cv_results,
            'aggregated': aggregated,
            'trained_models': trained_models
        }

    def _aggregate_results(self, cv_results: List[CVResult]) -> Dict[str, float]:
        """
        Aggregate cross-validation results.

        Args:
            cv_results: List of CVResult objects

        Returns:
            Dictionary with aggregated metrics
        """
        val_mapes = [r.val_score for r in cv_results]
        train_mapes = [r.train_score for r in cv_results]

        aggregated = {
            'mean_val_mape': np.mean(val_mapes),
            'std_val_mape': np.std(val_mapes),
            'min_val_mape': np.min(val_mapes),
            'max_val_mape': np.max(val_mapes),
            'mean_train_mape': np.mean(train_mapes),
            'std_train_mape': np.std(train_mapes)
        }

        # Add aggregated metrics for other scoring metrics
        if cv_results:
            first_result = cv_results[0]
            for metric_name in first_result.metrics['val'].keys():
                if metric_name != 'mape':
                    val_scores = [r.metrics['val'][metric_name] for r in cv_results]
                    aggregated[f'mean_val_{metric_name}'] = np.mean(val_scores)
                    aggregated[f'std_val_{metric_name}'] = np.std(val_scores)

        return aggregated

    def compare_models(self, models: Dict[str, Any], X, y):
        """
        Compare multiple models using cross-validation.

        Args:
            models: Dictionary of {name: model} pairs
            X: Feature data
            y: Target data

        Returns:
            DataFrame with comparison results
        """
        logger.info(f"Comparing {len(models)} models using cross-validation...")

        comparison_results = []

        for name, model in models.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Evaluating {name.upper()}...")

            try:
                cv_result = self.cross_validate(model, X, y)
                aggregated = cv_result['aggregated']

                comparison_results.append({
                    'model': name,
                    'mean_val_mape': aggregated['mean_val_mape'],
                    'std_val_mape': aggregated['std_val_mape'],
                    'mean_train_mape': aggregated['mean_train_mape'],
                    'mean_val_mae': aggregated.get('mean_val_mae', 0),
                    'mean_val_rmse': aggregated.get('mean_val_rmse', 0),
                    'mean_val_r2': aggregated.get('mean_val_r2', 0)
                })

            except Exception as e:
                logger.error(f"Error evaluating {name}: {str(e)}")
                comparison_results.append({
                    'model': name,
                    'error': str(e)
                })

        df = pd.DataFrame(comparison_results)
        if not df.empty and 'mean_val_mape' in df.columns:
            df = df.sort_values('mean_val_mape')

        logger.info(f"\n{'='*60}")
        logger.info("MODEL COMPARISON COMPLETE")
        logger.info(f"\n{df.to_string(index=False)}")

        return df


class PerformanceTracker:
    """
    Track model performance across experiments.

    Maintains history of all model evaluations for comparison.
    """

    def __init__(self, save_path='foundation_performance.json'):
        self.save_path = save_path
        self.history = []

    def add_result(self, model_name, metrics, metadata=None):
        """
        Add a result to the tracker.

        Args:
            model_name: Name of the model
            metrics: Dictionary of metrics
            metadata: Optional metadata (hyperparameters, etc.)
        """
        entry = {
            'model': model_name,
            'metrics': metrics,
            'metadata': metadata or {},
            'timestamp': pd.Timestamp.now().isoformat()
        }
        self.history.append(entry)
        logger.info(f"Added {model_name} to performance tracker")

    def get_best_model(self, metric='mean_val_mape'):
        """Get the best performing model based on a metric."""
        if not self.history:
            return None

        # For MAPE, lower is better
        if 'mape' in metric.lower():
            best = min(self.history, key=lambda x: x['metrics'].get(metric, float('inf')))
        else:
            best = max(self.history, key=lambda x: x['metrics'].get(metric, float('-inf')))

        return best

    def save(self):
        """Save tracking history to disk."""
        with open(self.save_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"Performance history saved to {self.save_path}")

    def load(self):
        """Load tracking history from disk."""
        try:
            with open(self.save_path, 'r') as f:
                self.history = json.load(f)
            logger.info(f"Performance history loaded from {self.save_path}")
        except FileNotFoundError:
            logger.info("No existing performance history found")


if __name__ == "__main__":
    # Test cross-validation framework
    logger.info("Testing Foundation CV Framework...")

    from foundation_agent_baseline_models import BaselineModelFactory

    # Create synthetic time series data
    np.random.seed(42)
    n_samples = 1000
    n_features = 5

    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    y = pd.Series(5000 + X['feature_0'] * 1000 + np.random.randn(n_samples) * 200)

    # Create CV framework
    cv = TimeSeriesCV(n_splits=5, strategy='expanding', gap=0)

    # Create evaluator
    evaluator = ModelEvaluator(cv=cv, scoring_metrics=['mape', 'mae', 'rmse', 'r2'])

    # Test single model CV
    logger.info("\n" + "="*60)
    logger.info("Testing single model cross-validation...")
    model = BaselineModelFactory.create_linear_baseline()
    result = evaluator.cross_validate(model, X, y)

    # Test model comparison
    logger.info("\n" + "="*60)
    logger.info("Testing model comparison...")
    models = {
        'linear': BaselineModelFactory.create_linear_baseline(),
        'ridge': BaselineModelFactory.create_ridge_baseline(),
        'tree': BaselineModelFactory.create_tree_baseline()
    }
    comparison = evaluator.compare_models(models, X, y)

    # Test performance tracker
    logger.info("\n" + "="*60)
    logger.info("Testing performance tracker...")
    tracker = PerformanceTracker(save_path='test_performance.json')

    for _, row in comparison.iterrows():
        if 'error' not in row:
            tracker.add_result(
                model_name=row['model'],
                metrics=row.to_dict()
            )

    tracker.save()
    best = tracker.get_best_model()
    logger.info(f"Best model: {best['model']} with MAPE {best['metrics']['mean_val_mape']:.2f}%")

    logger.info("\n✅ CV framework tests passed!")
