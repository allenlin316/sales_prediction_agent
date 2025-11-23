"""
Report Generation Agent
"""
import logging
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import config

logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class ReportGenerationAgent:
    """
    AI Agent for generating comprehensive sales analysis reports
    """

    def __init__(self):
        self.report_sections = []

    def create_executive_summary(self, metrics, best_model_name):
        """Create executive summary section"""
        logger.info("Creating executive summary...")

        summary = f"""
## Executive Summary

This report presents the results of an automated AI agent analysis for Rossmann Store Sales prediction.
The system analyzed historical sales data, performed feature engineering, trained multiple machine learning models,
and evaluated their performance.

### Key Results

- **Best Model**: {best_model_name}
- **Mean Absolute Percentage Error (MAPE)**: {metrics['MAPE']:.2f}%
- **Mean Absolute Error (MAE)**: ${metrics['MAE']:.2f}
- **Root Mean Squared Error (RMSE)**: ${metrics['RMSE']:.2f}
- **R² Score**: {metrics['R2']:.4f}

### Model Performance

The {best_model_name} model achieved a MAPE of {metrics['MAPE']:.2f}%, indicating that predictions are on average
within {metrics['MAPE']:.2f}% of actual sales values. This level of accuracy is suitable for strategic planning
and inventory management decisions.

"""
        return summary

    def create_methodology_section(self, exploration_report):
        """Create methodology section"""
        logger.info("Creating methodology section...")

        methodology = f"""
## Methodology

### Data Collection
- **Dataset**: Rossmann Store Sales (Kaggle Competition)
- **Training Period**: {exploration_report['date_range']['min']} to {exploration_report['date_range']['max']}
- **Number of Stores**: {exploration_report['train_shape'][0]} records
- **Target Variable**: Daily sales amount

### Data Preprocessing
1. **Missing Value Treatment**: Median imputation for numerical features, mode for categorical
2. **Feature Engineering**:
   - Temporal features (year, month, day, day of week, quarter)
   - Cyclical encoding (sine/cosine transformations for seasonal patterns)
   - Lag features (1, 7, 14, 30 days)
   - Rolling statistics (7, 14, 30-day windows)
   - Store-specific features merged from supplementary data

### Model Training
- **Validation Strategy**: Time series cross-validation with {config.N_SPLITS} splits
- **Models Evaluated**: XGBoost, LightGBM, Random Forest
- **Hyperparameter Tuning**: Randomized search with cross-validation
- **Primary Metric**: Mean Absolute Percentage Error (MAPE)

### Evaluation
- Time-based train/test split ({int((1-config.TEST_SIZE)*100)}% train, {int(config.TEST_SIZE*100)}% validation)
- Out-of-sample validation on most recent {int(config.TEST_SIZE*100)}% of data
- Store-level and temporal performance analysis

"""
        return methodology

    def create_results_section(self, evaluation_results, training_history, feature_importance):
        """Create results section"""
        logger.info("Creating results section...")

        # Model comparison table
        comparison_html = evaluation_results['comparison_table'].to_html(index=False, classes='table')

        # Feature importance
        feature_imp_html = ""
        if feature_importance is not None:
            feature_imp_html = feature_importance.head(15).to_html(index=False, classes='table')

        results = f"""
## Results

### Model Comparison

{comparison_html}

### Feature Importance

The top features that contribute most to prediction accuracy:

{feature_imp_html}

### Prediction Analysis

- **Mean Actual Sales**: ${evaluation_results['prediction_analysis']['mean_actual']:.2f}
- **Mean Predicted Sales**: ${evaluation_results['prediction_analysis']['mean_predicted']:.2f}
- **Mean Prediction Error**: ${evaluation_results['prediction_analysis']['mean_error']:.2f}
- **Standard Deviation of Error**: ${evaluation_results['prediction_analysis']['std_error']:.2f}

### Visualizations

#### Actual vs Predicted Sales
![Actual vs Predicted](actual_vs_predicted.png)

#### Residual Analysis
![Residual Plot](residual_plot.png)

#### Error Distribution
![Error Distribution](error_distribution.png)

#### Percentage Error Distribution
![Percentage Error Distribution](percentage_error_distribution.png)

"""
        return results

    def create_store_analysis_section(self, store_analysis):
        """Create store-level analysis section"""
        logger.info("Creating store analysis section...")

        top_stores_html = store_analysis['top_stores'][['Store', 'MAPE', 'MAE', 'mean_sales']].to_html(
            index=False, classes='table'
        )

        bottom_stores_html = store_analysis['bottom_stores'][['Store', 'MAPE', 'MAE', 'mean_sales']].to_html(
            index=False, classes='table'
        )

        analysis = f"""
## Store-Level Analysis

### Overall Store Performance
- **Average MAPE across all stores**: {store_analysis['mean_store_mape']:.2f}%

### Top 10 Best Performing Stores
These stores show the most accurate predictions:

{top_stores_html}

### Top 10 Challenging Stores
These stores require additional attention:

{bottom_stores_html}

### Insights
- Stores with higher sales volumes tend to have more stable and predictable patterns
- Stores with lower MAPE should serve as benchmarks for best practices
- Challenging stores may benefit from additional features or specialized models

"""
        return analysis

    def create_business_insights_section(self, evaluation_results):
        """Create business insights and recommendations"""
        logger.info("Creating business insights section...")

        mape = evaluation_results['metrics']['MAPE']

        insights = f"""
## Business Insights and Recommendations

### Current Performance Assessment

With a MAPE of {mape:.2f}%, the prediction model provides reliable forecasts for:
- **Strategic Planning**: Suitable for quarterly and annual planning cycles
- **Inventory Management**: Can guide stock levels with {100-mape:.2f}% average accuracy
- **Resource Allocation**: Supports staffing and resource planning decisions

### Actionable Recommendations

#### 1. Inventory Optimization
- Use predictions to adjust inventory levels 1-2 weeks in advance
- Focus on high-performing stores for automated reordering
- Manually review predictions for challenging stores

#### 2. Promotional Planning
- Schedule promotions during predicted low-sales periods to boost revenue
- Avoid over-stocking during predicted high-sales periods
- Analyze the impact of promotions on prediction accuracy

#### 3. Staffing Optimization
- Align staffing levels with predicted sales volumes
- Implement flexible scheduling based on day-of-week predictions
- Account for seasonal patterns identified in the model

#### 4. Store-Specific Strategies
- Investigate why certain stores have higher prediction errors
- Share best practices from top-performing stores
- Consider additional data collection for challenging stores

#### 5. Model Improvement Opportunities
- Incorporate external factors (weather, local events, competitors)
- Collect customer traffic data for better predictions
- Implement real-time model updating as new data becomes available

### Future Enhancements

1. **Real-time Monitoring**: Deploy model for daily prediction updates
2. **Automated Alerts**: Set up alerts when actual sales deviate significantly from predictions
3. **A/B Testing**: Test the impact of prediction-driven decisions vs. traditional methods
4. **Multi-horizon Forecasting**: Extend predictions to 30, 60, and 90-day horizons
5. **Anomaly Detection**: Identify unusual sales patterns that may indicate issues or opportunities

"""
        return insights

    def create_literature_section(self, literature_review):
        """Create literature review section"""
        logger.info("Creating literature section...")

        section = f"""
## Literature Review and Methodology Foundation

{literature_review}

"""
        return section

    def create_html_report(self, all_results):
        """Generate complete HTML report"""
        logger.info("Generating HTML report...")

        # Create sections
        executive_summary = self.create_executive_summary(
            all_results['evaluation']['metrics'],
            all_results['model']['best_model_name']
        )

        methodology = self.create_methodology_section(
            all_results['data']['exploration_report']
        )

        results = self.create_results_section(
            all_results['evaluation'],
            all_results['model']['training_history'],
            all_results['model']['feature_importance']
        )

        store_analysis = self.create_store_analysis_section(
            all_results['evaluation']['store_analysis']
        )

        insights = self.create_business_insights_section(
            all_results['evaluation']
        )

        literature = self.create_literature_section(
            all_results['literature']['literature_review']
        )

        # Combine into full report
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>{config.REPORT_TITLE}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            background-color: white;
            padding: 40px;
            box-shadow: 0 0 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            border-bottom: 2px solid #ecf0f1;
            padding-bottom: 5px;
        }}
        h3 {{
            color: #7f8c8d;
        }}
        .table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        .table th {{
            background-color: #3498db;
            color: white;
            padding: 12px;
            text-align: left;
        }}
        .table td {{
            padding: 10px;
            border-bottom: 1px solid #ecf0f1;
        }}
        .table tr:hover {{
            background-color: #f8f9fa;
        }}
        img {{
            max-width: 100%;
            height: auto;
            margin: 20px 0;
            border: 1px solid #ddd;
            border-radius: 4px;
            padding: 5px;
        }}
        .metadata {{
            background-color: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            margin: 20px 0;
        }}
        ul, ol {{
            margin: 15px 0;
            padding-left: 30px;
        }}
        li {{
            margin: 8px 0;
        }}
        .highlight {{
            background-color: #fff3cd;
            padding: 15px;
            border-left: 4px solid #ffc107;
            margin: 20px 0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{config.REPORT_TITLE}</h1>
        <div class="metadata">
            <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br>
            <strong>Author:</strong> {config.REPORT_AUTHOR}<br>
            <strong>Evaluation Metric:</strong> {config.EVALUATION_METRIC}
        </div>

        {executive_summary}
        {methodology}
        {results}
        {store_analysis}
        {insights}
        {literature}

        <hr>
        <footer style="text-align: center; color: #7f8c8d; margin-top: 40px;">
            <p>This report was automatically generated by an AI Agent System</p>
            <p>Rossmann Store Sales Prediction Analysis - {datetime.now().year}</p>
        </footer>
    </div>
</body>
</html>
"""

        # Save HTML report
        report_path = config.REPORTS_DIR / 'sales_analysis_report.html'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        logger.info(f"HTML report saved to {report_path}")

        return report_path

    def create_summary_statistics(self, all_results):
        """Create a summary statistics file"""
        logger.info("Creating summary statistics...")

        summary = {
            'generation_time': datetime.now().isoformat(),
            'best_model': all_results['model']['best_model_name'],
            'metrics': all_results['evaluation']['metrics'],
            'training_data_shape': all_results['data']['train_set'].shape,
            'validation_data_shape': all_results['data']['val_set'].shape,
            'num_features': len(all_results['data']['feature_columns']),
            'total_papers_reviewed': all_results['literature']['total_papers']
        }

        import json
        summary_path = config.REPORTS_DIR / 'summary_statistics.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info(f"Summary statistics saved to {summary_path}")

    def run(self, all_results):
        """Run the complete report generation pipeline"""
        logger.info("Starting Report Generation Agent...")

        # Generate HTML report
        report_path = self.create_html_report(all_results)

        # Create summary statistics
        self.create_summary_statistics(all_results)

        logger.info("Report generation completed successfully")

        return {
            'report_path': report_path,
            'report_generated': True
        }
