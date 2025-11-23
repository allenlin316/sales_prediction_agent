"""
Main Orchestrator for Rossmann Sales Prediction AI Agent System

This script coordinates all agents to perform automated:
- Data preprocessing and feature engineering
- Model training and hyperparameter tuning
- Prediction and evaluation
- Literature search and citation
- Professional report generation
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from agents import (
    DataPreprocessingAgent,
    ModelTrainingAgent,
    EvaluationAgent,
    LiteratureSearchAgent,
    ReportGenerationAgent
)

# Setup logging
logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.REPORTS_DIR / 'pipeline.log')
    ]
)
logger = logging.getLogger(__name__)


class SalesPredictionOrchestrator:
    """
    Main orchestrator that coordinates all AI agents
    """

    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.results = {}

        logger.info("="*80)
        logger.info("ROSSMANN SALES PREDICTION - AI AGENT SYSTEM")
        logger.info("="*80)

    def run_pipeline(self):
        """Execute the complete AI agent pipeline"""
        self.start_time = datetime.now()
        logger.info(f"Pipeline started at: {self.start_time}")

        try:
            # Stage 1: Data Preprocessing
            logger.info("\n" + "="*80)
            logger.info("STAGE 1: DATA PREPROCESSING AND FEATURE ENGINEERING")
            logger.info("="*80)

            data_agent = DataPreprocessingAgent()
            data_results = data_agent.run()
            self.results['data'] = data_results
            logger.info("Stage 1 completed successfully")

            # Stage 2: Model Training
            logger.info("\n" + "="*80)
            logger.info("STAGE 2: MODEL TRAINING AND HYPERPARAMETER TUNING")
            logger.info("="*80)

            model_agent = ModelTrainingAgent()
            model_results = model_agent.run(
                train_set=data_results['train_set'],
                val_set=data_results['val_set'],
                feature_columns=data_results['feature_columns']
            )
            self.results['model'] = model_results
            logger.info("Stage 2 completed successfully")

            # Stage 3: Evaluation
            logger.info("\n" + "="*80)
            logger.info("STAGE 3: PREDICTION AND EVALUATION")
            logger.info("="*80)

            evaluation_agent = EvaluationAgent()
            evaluation_results = evaluation_agent.run(
                best_model=model_results['best_model'],
                val_set=data_results['val_set'],
                feature_columns=data_results['feature_columns'],
                training_history=model_results['training_history']
            )
            self.results['evaluation'] = evaluation_results
            logger.info("Stage 3 completed successfully")

            # Stage 4: Literature Search
            logger.info("\n" + "="*80)
            logger.info("STAGE 4: LITERATURE SEARCH AND CITATION")
            logger.info("="*80)

            literature_agent = LiteratureSearchAgent()
            literature_results = literature_agent.run()
            self.results['literature'] = literature_results
            logger.info("Stage 4 completed successfully")

            # Stage 5: Report Generation
            logger.info("\n" + "="*80)
            logger.info("STAGE 5: PROFESSIONAL REPORT GENERATION")
            logger.info("="*80)

            report_agent = ReportGenerationAgent()
            report_results = report_agent.run(self.results)
            self.results['report'] = report_results
            logger.info("Stage 5 completed successfully")

            # Pipeline completed
            self.end_time = datetime.now()
            duration = (self.end_time - self.start_time).total_seconds()

            logger.info("\n" + "="*80)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("="*80)
            logger.info(f"Total execution time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
            logger.info(f"Report generated at: {report_results['report_path']}")

            # Print final summary
            self.print_summary()

            return self.results

        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}", exc_info=True)
            raise

    def print_summary(self):
        """Print final summary of results"""
        logger.info("\n" + "="*80)
        logger.info("FINAL SUMMARY")
        logger.info("="*80)

        metrics = self.results['evaluation']['metrics']
        logger.info(f"\nBest Model: {self.results['model']['best_model_name']}")
        logger.info(f"\nPerformance Metrics:")
        logger.info(f"  - MAPE (Mean Absolute Percentage Error): {metrics['MAPE']:.4f}%")
        logger.info(f"  - MAE (Mean Absolute Error): {metrics['MAE']:.2f}")
        logger.info(f"  - RMSE (Root Mean Squared Error): {metrics['RMSE']:.2f}")
        logger.info(f"  - R² Score: {metrics['R2']:.4f}")

        logger.info(f"\nData Statistics:")
        logger.info(f"  - Training samples: {len(self.results['data']['train_set'])}")
        logger.info(f"  - Validation samples: {len(self.results['data']['val_set'])}")
        logger.info(f"  - Number of features: {len(self.results['data']['feature_columns'])}")

        logger.info(f"\nLiterature:")
        logger.info(f"  - Papers reviewed: {self.results['literature']['total_papers']}")

        logger.info(f"\nOutput Files:")
        logger.info(f"  - Main report: {self.results['report']['report_path']}")
        logger.info(f"  - Predictions: {config.REPORTS_DIR / 'predictions.csv'}")
        logger.info(f"  - Literature references: {config.REPORTS_DIR / 'literature_references.txt'}")
        logger.info(f"  - Best model: {config.MODELS_DIR / 'best_model.pkl'}")

        logger.info("\n" + "="*80)


def main():
    """Main entry point"""
    try:
        orchestrator = SalesPredictionOrchestrator()
        results = orchestrator.run_pipeline()

        print("\n" + "="*80)
        print("SUCCESS! All agents completed successfully.")
        print("="*80)
        print(f"\nView the complete report at: {results['report']['report_path']}")
        print(f"\nKey Result: MAPE = {results['evaluation']['metrics']['MAPE']:.4f}%")
        print("\n" + "="*80)

        return 0

    except KeyboardInterrupt:
        logger.info("\nPipeline interrupted by user")
        return 1

    except Exception as e:
        logger.error(f"\nPipeline failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
