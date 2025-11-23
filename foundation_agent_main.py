"""
Foundation Agent - Main Workflow
MLE-STAR Methodology: FOUNDATION PHASE

This script orchestrates the complete foundation model building workflow:
1. Load and analyze data
2. Apply preprocessing pipeline
3. Train baseline models
4. Evaluate using cross-validation
5. Track performance and establish baselines

Author: Foundation Model Builder Agent
Session: automation-session-1763910860484-j13exm3x9
Execution ID: workflow-exec-1763910860484-x075d0w8v
"""

import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
import sys

# Import foundation modules
from foundation_agent_preprocessing import PreprocessingPipeline, create_baseline_pipeline, create_robust_pipeline
from foundation_agent_baseline_models import BaselineModelFactory, BaselineModelEvaluator
from foundation_agent_cv_framework import TimeSeriesCV, ModelEvaluator, PerformanceTracker

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FoundationModelBuilder:
    """
    Main class orchestrating the foundation model building workflow.

    Follows MLE-STAR methodology for establishing robust baselines.
    """

    def __init__(self, data_path='data/rossmann_prepared_sample.csv', output_dir='models'):
        """
        Initialize foundation model builder.

        Args:
            data_path: Path to prepared dataset
            output_dir: Directory to save models and results
        """
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.data = None
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None

        self.preprocessing_pipeline = None
        self.baseline_evaluator = None
        self.cv_evaluator = None
        self.performance_tracker = PerformanceTracker(
            save_path=str(self.output_dir / 'foundation_performance.json')
        )

        self.results = {}

    def load_data(self):
        """Load and prepare dataset."""
        logger.info("="*60)
        logger.info("STEP 1: LOADING DATA")
        logger.info("="*60)

        self.data = pd.read_csv(self.data_path)
        logger.info(f"Dataset loaded: {self.data.shape}")
        logger.info(f"Columns: {list(self.data.columns)}")

        # Basic data characteristics
        self.results['data_info'] = {
            'n_samples': len(self.data),
            'n_features': len(self.data.columns) - 1,  # Excluding target
            'target_mean': float(self.data['Sales'].mean()),
            'target_std': float(self.data['Sales'].std()),
            'target_min': float(self.data['Sales'].min()),
            'target_max': float(self.data['Sales'].max())
        }

        logger.info(f"Target (Sales) statistics:")
        logger.info(f"  Mean: {self.results['data_info']['target_mean']:.2f}")
        logger.info(f"  Std:  {self.results['data_info']['target_std']:.2f}")
        logger.info(f"  Range: [{self.results['data_info']['target_min']:.0f}, {self.results['data_info']['target_max']:.0f}]")

        return self

    def prepare_train_val_split(self, test_size=0.2):
        """
        Prepare time-series aware train/validation split.

        Args:
            test_size: Proportion of data to use for validation
        """
        logger.info("\n" + "="*60)
        logger.info("STEP 2: TRAIN/VALIDATION SPLIT")
        logger.info("="*60)

        # Separate features and target
        feature_cols = [col for col in self.data.columns if col != 'Sales']
        X = self.data[feature_cols]
        y = self.data['Sales']

        # Time-based split (assuming data is already sorted by date)
        split_idx = int(len(self.data) * (1 - test_size))

        self.X_train = X.iloc[:split_idx].reset_index(drop=True)
        self.y_train = y.iloc[:split_idx].reset_index(drop=True)
        self.X_val = X.iloc[split_idx:].reset_index(drop=True)
        self.y_val = y.iloc[split_idx:].reset_index(drop=True)

        logger.info(f"Train set: {len(self.X_train):,} samples")
        logger.info(f"Val set:   {len(self.X_val):,} samples")
        logger.info(f"Features:  {len(feature_cols)}")

        self.results['split_info'] = {
            'train_size': len(self.X_train),
            'val_size': len(self.X_val),
            'n_features': len(feature_cols)
        }

        return self

    def apply_preprocessing(self, use_robust=False):
        """
        Apply preprocessing pipeline.

        Args:
            use_robust: Whether to use robust pipeline with outlier handling
        """
        logger.info("\n" + "="*60)
        logger.info("STEP 3: PREPROCESSING")
        logger.info("="*60)

        if use_robust:
            logger.info("Using ROBUST preprocessing pipeline")
            self.preprocessing_pipeline = create_robust_pipeline()
        else:
            logger.info("Using BASELINE preprocessing pipeline")
            self.preprocessing_pipeline = create_baseline_pipeline()

        # Fit on training data and transform both sets
        self.preprocessing_pipeline.fit(self.X_train, self.y_train)
        self.X_train = self.preprocessing_pipeline.transform(self.X_train)
        self.X_val = self.preprocessing_pipeline.transform(self.X_val)

        logger.info("Preprocessing completed")
        logger.info(f"Missing values in train: {self.X_train.isnull().sum().sum()}")
        logger.info(f"Missing values in val: {self.X_val.isnull().sum().sum()}")

        self.results['preprocessing'] = {
            'pipeline_type': 'robust' if use_robust else 'baseline',
            'config': self.preprocessing_pipeline.get_config()
        }

        return self

    def train_baseline_models(self):
        """Train and evaluate baseline models."""
        logger.info("\n" + "="*60)
        logger.info("STEP 4: BASELINE MODELS")
        logger.info("="*60)

        self.baseline_evaluator = BaselineModelEvaluator()
        results = self.baseline_evaluator.train_and_evaluate(
            self.X_train, self.y_train,
            self.X_val, self.y_val
        )

        # Get best baseline model
        best_name, best_model, best_metrics = self.baseline_evaluator.get_best_model()

        logger.info("\n" + "="*60)
        logger.info(f"BEST BASELINE MODEL: {best_name.upper()}")
        logger.info(f"  Validation MAPE: {best_metrics['val_metrics']['mape']:.2f}%")
        logger.info("="*60)

        # Save baseline models
        self.baseline_evaluator.save_models(output_dir=str(self.output_dir))

        # Get summary
        summary = self.baseline_evaluator.get_results_summary()

        self.results['baseline_models'] = {
            'best_model': best_name,
            'best_val_mape': float(best_metrics['val_metrics']['mape']),
            'all_results': summary.to_dict('records')
        }

        # Add to performance tracker
        for _, row in summary.iterrows():
            self.performance_tracker.add_result(
                model_name=f"baseline_{row['model']}",
                metrics={
                    'val_mape': row['val_mape'],
                    'val_mae': row['val_mae'],
                    'val_rmse': row['val_rmse'],
                    'val_r2': row['val_r2']
                },
                metadata={'model_type': 'baseline'}
            )

        return self

    def cross_validate_best_models(self, n_splits=5):
        """
        Perform cross-validation on best performing models.

        Args:
            n_splits: Number of CV splits
        """
        logger.info("\n" + "="*60)
        logger.info("STEP 5: CROSS-VALIDATION")
        logger.info("="*60)

        # Combine train and val for CV
        X_full = pd.concat([self.X_train, self.X_val], ignore_index=True)
        y_full = pd.concat([self.y_train, self.y_val], ignore_index=True)

        # Create CV evaluator
        cv = TimeSeriesCV(n_splits=n_splits, strategy='expanding', gap=0)
        self.cv_evaluator = ModelEvaluator(cv=cv, scoring_metrics=['mape', 'mae', 'rmse', 'r2'])

        # Select top 3 baseline models for CV
        top_models = {
            'linear': BaselineModelFactory.create_linear_baseline(),
            'ridge': BaselineModelFactory.create_ridge_baseline(),
            'gbm': BaselineModelFactory.create_gradient_boosting_baseline(n_estimators=50)
        }

        # Compare models with CV
        cv_comparison = self.cv_evaluator.compare_models(top_models, X_full, y_full)

        self.results['cross_validation'] = {
            'n_splits': n_splits,
            'strategy': 'expanding',
            'results': cv_comparison.to_dict('records')
        }

        # Add CV results to performance tracker
        for _, row in cv_comparison.iterrows():
            if 'error' not in row:
                self.performance_tracker.add_result(
                    model_name=f"cv_{row['model']}",
                    metrics={
                        'mean_val_mape': row['mean_val_mape'],
                        'std_val_mape': row['std_val_mape'],
                        'mean_val_mae': row['mean_val_mae'],
                        'mean_val_rmse': row['mean_val_rmse'],
                        'mean_val_r2': row['mean_val_r2']
                    },
                    metadata={'model_type': 'cross_validated', 'n_splits': n_splits}
                )

        return self

    def generate_summary_report(self):
        """Generate comprehensive summary report."""
        logger.info("\n" + "="*60)
        logger.info("STEP 6: SUMMARY REPORT")
        logger.info("="*60)

        # Save performance tracker
        self.performance_tracker.save()

        # Get best overall model
        best_overall = self.performance_tracker.get_best_model('mean_val_mape')

        logger.info("\n📊 FOUNDATION MODEL BUILDING SUMMARY")
        logger.info("="*60)
        logger.info(f"\n📁 Dataset:")
        logger.info(f"  Samples: {self.results['data_info']['n_samples']:,}")
        logger.info(f"  Features: {self.results['data_info']['n_features']}")
        logger.info(f"  Target Range: [{self.results['data_info']['target_min']:.0f}, {self.results['data_info']['target_max']:.0f}]")

        logger.info(f"\n🔧 Preprocessing:")
        logger.info(f"  Pipeline: {self.results['preprocessing']['pipeline_type']}")

        logger.info(f"\n🎯 Baseline Models:")
        logger.info(f"  Best: {self.results['baseline_models']['best_model']}")
        logger.info(f"  Val MAPE: {self.results['baseline_models']['best_val_mape']:.2f}%")

        logger.info(f"\n🔄 Cross-Validation:")
        if 'cross_validation' in self.results:
            cv_results = self.results['cross_validation']['results']
            best_cv = min(cv_results, key=lambda x: x['mean_val_mape'])
            logger.info(f"  Best Model: {best_cv['model']}")
            logger.info(f"  Mean Val MAPE: {best_cv['mean_val_mape']:.2f}% (+/- {best_cv['std_val_mape']:.2f}%)")

        logger.info(f"\n⭐ Best Overall Model:")
        logger.info(f"  Name: {best_overall['model']}")
        logger.info(f"  MAPE: {best_overall['metrics'].get('mean_val_mape', best_overall['metrics'].get('val_mape', 0)):.2f}%")

        logger.info("\n" + "="*60)

        # Save complete results
        results_path = self.output_dir / 'foundation_results.json'
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)

        logger.info(f"\n✅ Results saved to {results_path}")

        return self.results

    def run_complete_workflow(self, use_robust_preprocessing=False, n_cv_splits=5):
        """
        Run the complete foundation model building workflow.

        Args:
            use_robust_preprocessing: Whether to use robust preprocessing
            n_cv_splits: Number of cross-validation splits

        Returns:
            Dictionary with all results
        """
        logger.info("\n" + "="*80)
        logger.info("FOUNDATION MODEL BUILDER - MLE-STAR WORKFLOW")
        logger.info("="*80)

        try:
            # Execute workflow
            (self
             .load_data()
             .prepare_train_val_split(test_size=0.2)
             .apply_preprocessing(use_robust=use_robust_preprocessing)
             .train_baseline_models()
             .cross_validate_best_models(n_splits=n_cv_splits)
             .generate_summary_report())

            logger.info("\n✅ FOUNDATION MODEL BUILDING COMPLETED SUCCESSFULLY!")

            return self.results

        except Exception as e:
            logger.error(f"\n❌ Error in workflow: {str(e)}")
            import traceback
            traceback.print_exc()
            raise


def main():
    """Main entry point."""
    # Check if data file exists
    data_path = 'data/rossmann_prepared_sample.csv'
    if not Path(data_path).exists():
        logger.error(f"Data file not found: {data_path}")
        logger.error("Please ensure the prepared data exists before running.")
        sys.exit(1)

    # Create foundation model builder
    builder = FoundationModelBuilder(data_path=data_path, output_dir='models')

    # Run complete workflow
    results = builder.run_complete_workflow(
        use_robust_preprocessing=False,  # Start with baseline preprocessing
        n_cv_splits=5
    )

    return results


if __name__ == "__main__":
    results = main()
