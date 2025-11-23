"""
Evaluation and Prediction Analysis Agent
"""
import pandas as pd
import numpy as np
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import config

logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class EvaluationAgent:
    """
    AI Agent for model evaluation and prediction analysis
    """

    def __init__(self):
        self.evaluation_results = {}
        self.predictions = None

    def calculate_mape(self, y_true, y_pred):
        """Calculate Mean Absolute Percentage Error"""
        mask = y_true != 0
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred[mask]

        if len(y_true_filtered) == 0:
            return 0.0

        mape = np.mean(np.abs((y_true_filtered - y_pred_filtered) / y_true_filtered)) * 100
        return mape

    def calculate_metrics(self, y_true, y_pred):
        """Calculate comprehensive evaluation metrics"""
        logger.info("Calculating evaluation metrics...")

        metrics = {
            'MAPE': self.calculate_mape(y_true, y_pred),
            'MAE': mean_absolute_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'R2': r2_score(y_true, y_pred)
        }

        logger.info(f"MAPE: {metrics['MAPE']:.4f}%")
        logger.info(f"MAE: {metrics['MAE']:.2f}")
        logger.info(f"RMSE: {metrics['RMSE']:.2f}")
        logger.info(f"R2 Score: {metrics['R2']:.4f}")

        return metrics

    def analyze_predictions(self, y_true, y_pred):
        """Analyze prediction patterns and errors"""
        logger.info("Analyzing prediction patterns...")

        analysis = {
            'mean_actual': y_true.mean(),
            'mean_predicted': y_pred.mean(),
            'std_actual': y_true.std(),
            'std_predicted': y_pred.std(),
            'min_actual': y_true.min(),
            'max_actual': y_true.max(),
            'min_predicted': y_pred.min(),
            'max_predicted': y_pred.max()
        }

        # Calculate errors
        errors = y_true - y_pred
        percentage_errors = np.abs((y_true - y_pred) / y_true) * 100

        # Filter out infinite values
        percentage_errors = percentage_errors[np.isfinite(percentage_errors)]

        analysis['mean_error'] = errors.mean()
        analysis['std_error'] = errors.std()
        analysis['mean_percentage_error'] = percentage_errors.mean()
        analysis['median_percentage_error'] = np.median(percentage_errors)

        return analysis

    def create_prediction_plots(self, y_true, y_pred, output_dir=None):
        """Create visualization plots for predictions"""
        logger.info("Creating prediction visualizations...")

        if output_dir is None:
            output_dir = config.REPORTS_DIR

        # Set style
        sns.set_style("whitegrid")

        # 1. Actual vs Predicted scatter plot
        plt.figure(figsize=(10, 6))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        plt.xlabel('Actual Sales')
        plt.ylabel('Predicted Sales')
        plt.title('Actual vs Predicted Sales')
        plt.tight_layout()
        plt.savefig(output_dir / 'actual_vs_predicted.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Residual plot
        residuals = y_true - y_pred
        plt.figure(figsize=(10, 6))
        plt.scatter(y_pred, residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Sales')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        plt.tight_layout()
        plt.savefig(output_dir / 'residual_plot.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 3. Error distribution
        plt.figure(figsize=(10, 6))
        plt.hist(residuals, bins=50, edgecolor='black')
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.title('Distribution of Prediction Errors')
        plt.tight_layout()
        plt.savefig(output_dir / 'error_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

        # 4. Percentage error distribution
        percentage_errors = np.abs((y_true - y_pred) / y_true) * 100
        percentage_errors = percentage_errors[np.isfinite(percentage_errors)]

        plt.figure(figsize=(10, 6))
        plt.hist(percentage_errors, bins=50, edgecolor='black')
        plt.xlabel('Absolute Percentage Error (%)')
        plt.ylabel('Frequency')
        plt.title('Distribution of Absolute Percentage Errors')
        plt.axvline(x=percentage_errors.mean(), color='r', linestyle='--', label=f'Mean: {percentage_errors.mean():.2f}%')
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / 'percentage_error_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

        logger.info("Visualizations saved")

    def analyze_by_store(self, val_set, predictions, feature_columns):
        """Analyze performance by store"""
        logger.info("Analyzing performance by store...")

        val_set_copy = val_set.copy()
        val_set_copy['Predictions'] = predictions

        store_analysis = val_set_copy.groupby('Store').apply(
            lambda x: pd.Series({
                'MAPE': self.calculate_mape(x[config.TARGET_COLUMN], x['Predictions']),
                'MAE': mean_absolute_error(x[config.TARGET_COLUMN], x['Predictions']),
                'n_samples': len(x),
                'mean_sales': x[config.TARGET_COLUMN].mean()
            })
        ).reset_index()

        # Get top and bottom performing stores
        top_stores = store_analysis.nsmallest(10, 'MAPE')
        bottom_stores = store_analysis.nlargest(10, 'MAPE')

        return {
            'store_analysis': store_analysis,
            'top_stores': top_stores,
            'bottom_stores': bottom_stores,
            'mean_store_mape': store_analysis['MAPE'].mean()
        }

    def analyze_by_time(self, val_set, predictions):
        """Analyze performance over time"""
        logger.info("Analyzing performance over time...")

        val_set_copy = val_set.copy()
        val_set_copy['Predictions'] = predictions

        # Analyze by month
        monthly_analysis = val_set_copy.groupby(['Year', 'Month']).apply(
            lambda x: pd.Series({
                'MAPE': self.calculate_mape(x[config.TARGET_COLUMN], x['Predictions']),
                'MAE': mean_absolute_error(x[config.TARGET_COLUMN], x['Predictions']),
                'n_samples': len(x),
                'mean_sales': x[config.TARGET_COLUMN].mean()
            })
        ).reset_index()

        return monthly_analysis

    def create_comparison_table(self, training_history):
        """Create model comparison table"""
        logger.info("Creating model comparison table...")

        comparison_df = pd.DataFrame(training_history)
        comparison_df = comparison_df.sort_values('val_mape')

        return comparison_df

    def run(self, best_model, val_set, feature_columns, training_history):
        """Run the complete evaluation pipeline"""
        logger.info("Starting Evaluation Agent...")

        # Prepare validation data
        X_val = val_set[feature_columns]
        y_val = val_set[config.TARGET_COLUMN]

        # Make predictions
        logger.info("Making predictions on validation set...")
        predictions = best_model.predict(X_val)

        # Calculate metrics
        metrics = self.calculate_metrics(y_val, predictions)

        # Analyze predictions
        prediction_analysis = self.analyze_predictions(y_val, predictions)

        # Create visualizations
        self.create_prediction_plots(y_val, predictions)

        # Store-level analysis
        store_analysis = self.analyze_by_store(val_set, predictions, feature_columns)

        # Time-based analysis
        time_analysis = self.analyze_by_time(val_set, predictions)

        # Model comparison
        comparison_table = self.create_comparison_table(training_history)

        # Save predictions
        predictions_df = pd.DataFrame({
            'Store': val_set['Store'].values,
            'Date': val_set['Date'].values,
            'Actual_Sales': y_val.values,
            'Predicted_Sales': predictions
        })
        predictions_df.to_csv(config.REPORTS_DIR / 'predictions.csv', index=False)

        logger.info("Evaluation completed successfully")

        return {
            'metrics': metrics,
            'predictions': predictions,
            'prediction_analysis': prediction_analysis,
            'store_analysis': store_analysis,
            'time_analysis': time_analysis,
            'comparison_table': comparison_table,
            'predictions_df': predictions_df
        }
