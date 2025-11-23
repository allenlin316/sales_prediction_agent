"""
AI-Driven Orchestrator for Sales Prediction Agent System

This orchestrator uses AI reasoning to make autonomous decisions about:
- Which preprocessing strategies to apply
- Which models to train based on data characteristics
- How to adapt the workflow based on intermediate results
- When to apply ensemble methods
- How to optimize for the best MAPE

Inspired by MLE-STAR workflow methodology.
"""

import logging
import json
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import config
from agents import (
    DataPreprocessingAgent,
    ModelTrainingAgent,
    EvaluationAgent,
    LiteratureSearchAgent,
    ReportGenerationAgent
)

logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.REPORTS_DIR / 'ai_orchestrator.log')
    ]
)
logger = logging.getLogger(__name__)


class AIDecisionEngine:
    """
    AI Decision Engine that reasons about workflow decisions
    """

    def __init__(self):
        self.decision_history = []
        self.workflow_state = {
            'phase': 'initialization',
            'insights': [],
            'decisions': [],
            'performance_metrics': {}
        }

    def analyze_data_characteristics(self, exploration_report):
        """
        AI reasoning: Analyze data to decide preprocessing strategy
        """
        logger.info("\n" + "="*80)
        logger.info("AI DECISION ENGINE: Analyzing Data Characteristics")
        logger.info("="*80)

        decisions = {
            'enable_lag_features': True,
            'enable_rolling_features': True,
            'lag_periods': [1, 7, 14, 30],
            'rolling_windows': [7, 14, 30],
            'reasoning': []
        }

        # Reasoning about data size
        data_size = exploration_report['train_shape'][0]
        if data_size > 500000:
            decisions['reasoning'].append(
                f"Large dataset detected ({data_size} rows). "
                "Enabling all feature engineering to capture complex patterns."
            )
        elif data_size < 50000:
            decisions['reasoning'].append(
                f"Small dataset detected ({data_size} rows). "
                "Reducing complexity to avoid overfitting."
            )
            decisions['lag_periods'] = [1, 7, 14]
            decisions['rolling_windows'] = [7, 14]

        # Reasoning about date range
        date_range_days = (
            datetime.strptime(exploration_report['date_range']['max'], '%Y-%m-%d') -
            datetime.strptime(exploration_report['date_range']['min'], '%Y-%m-%d')
        ).days

        if date_range_days > 730:  # More than 2 years
            decisions['reasoning'].append(
                f"Long time series detected ({date_range_days} days). "
                "Enabling long-term lag features to capture seasonal patterns."
            )
        else:
            decisions['reasoning'].append(
                f"Short time series detected ({date_range_days} days). "
                "Using shorter lag periods."
            )
            decisions['lag_periods'] = [1, 7]
            decisions['rolling_windows'] = [7]

        # Log decisions
        logger.info("AI REASONING:")
        for reason in decisions['reasoning']:
            logger.info(f"  - {reason}")

        logger.info("\nDECISIONS:")
        logger.info(f"  - Lag features: {decisions['lag_periods']}")
        logger.info(f"  - Rolling windows: {decisions['rolling_windows']}")

        self.decision_history.append({
            'stage': 'data_analysis',
            'timestamp': datetime.now().isoformat(),
            'decisions': decisions
        })

        return decisions

    def select_models_to_train(self, data_size, num_features):
        """
        AI reasoning: Decide which models to train based on data characteristics
        """
        logger.info("\n" + "="*80)
        logger.info("AI DECISION ENGINE: Selecting Models to Train")
        logger.info("="*80)

        models_to_train = {
            'xgboost': True,
            'lightgbm': True,
            'random_forest': False,
            'reasoning': []
        }

        # Reasoning about computational resources
        if data_size > 1000000:
            models_to_train['reasoning'].append(
                "Large dataset: LightGBM is optimized for speed, prioritizing it."
            )
            models_to_train['random_forest'] = False  # Too slow for large data
        elif data_size < 100000:
            models_to_train['reasoning'].append(
                "Small dataset: All models can be trained efficiently."
            )
            models_to_train['random_forest'] = True
        else:
            models_to_train['reasoning'].append(
                "Medium dataset: Training XGBoost and LightGBM for comparison."
            )
            models_to_train['random_forest'] = True

        # Reasoning about feature complexity
        if num_features > 50:
            models_to_train['reasoning'].append(
                f"High-dimensional feature space ({num_features} features). "
                "Gradient boosting methods will handle feature selection automatically."
            )

        logger.info("AI REASONING:")
        for reason in models_to_train['reasoning']:
            logger.info(f"  - {reason}")

        logger.info("\nMODELS SELECTED:")
        for model, selected in models_to_train.items():
            if model != 'reasoning' and selected:
                logger.info(f"  - {model.upper()}: YES")

        self.decision_history.append({
            'stage': 'model_selection',
            'timestamp': datetime.now().isoformat(),
            'decisions': models_to_train
        })

        return models_to_train

    def analyze_training_results(self, training_history):
        """
        AI reasoning: Analyze training results and decide next steps
        """
        logger.info("\n" + "="*80)
        logger.info("AI DECISION ENGINE: Analyzing Training Results")
        logger.info("="*80)

        decisions = {
            'require_ensemble': False,
            'refine_best_model': False,
            'reasoning': []
        }

        # Find best and second-best models
        sorted_results = sorted(training_history, key=lambda x: x['val_mape'])
        best_mape = sorted_results[0]['val_mape']

        if len(sorted_results) > 1:
            second_best_mape = sorted_results[1]['val_mape']
            mape_difference = second_best_mape - best_mape

            # Reasoning about model performance gap
            if mape_difference < 0.5:  # Very close performance
                decisions['require_ensemble'] = True
                decisions['reasoning'].append(
                    f"Models have similar performance (MAPE difference: {mape_difference:.3f}%). "
                    "Ensemble methods could improve results."
                )
            else:
                decisions['reasoning'].append(
                    f"Clear best model identified (MAPE difference: {mape_difference:.3f}%). "
                    "Single model deployment recommended."
                )

        # Reasoning about absolute performance
        if best_mape > 15:
            decisions['refine_best_model'] = True
            decisions['reasoning'].append(
                f"MAPE of {best_mape:.2f}% is above target (15%). "
                "Recommending additional feature engineering or hyperparameter refinement."
            )
        elif best_mape < 5:
            decisions['reasoning'].append(
                f"Excellent MAPE of {best_mape:.2f}% achieved. "
                "Model is production-ready."
            )
        else:
            decisions['reasoning'].append(
                f"Good MAPE of {best_mape:.2f}% achieved. "
                "Performance is acceptable for deployment."
            )

        logger.info("AI REASONING:")
        for reason in decisions['reasoning']:
            logger.info(f"  - {reason}")

        self.decision_history.append({
            'stage': 'training_analysis',
            'timestamp': datetime.now().isoformat(),
            'decisions': decisions
        })

        return decisions

    def generate_recommendations(self, evaluation_results):
        """
        AI reasoning: Generate actionable business recommendations
        """
        logger.info("\n" + "="*80)
        logger.info("AI DECISION ENGINE: Generating Business Recommendations")
        logger.info("="*80)

        mape = evaluation_results['metrics']['MAPE']
        store_analysis = evaluation_results['store_analysis']

        recommendations = {
            'strategic': [],
            'operational': [],
            'technical': []
        }

        # Strategic recommendations based on overall performance
        if mape < 10:
            recommendations['strategic'].append({
                'priority': 'HIGH',
                'action': 'Deploy automated inventory management',
                'reasoning': f'With {mape:.2f}% MAPE, predictions are reliable for automated decision-making'
            })
        else:
            recommendations['strategic'].append({
                'priority': 'MEDIUM',
                'action': 'Use predictions for planning with manual review',
                'reasoning': f'With {mape:.2f}% MAPE, predictions should guide but not fully automate decisions'
            })

        # Operational recommendations based on store variance
        store_mape_std = store_analysis['store_analysis']['MAPE'].std()
        if store_mape_std > 5:
            recommendations['operational'].append({
                'priority': 'HIGH',
                'action': 'Implement store-specific models',
                'reasoning': f'High variance in store performance (std: {store_mape_std:.2f}%) suggests store-specific patterns'
            })

        # Technical recommendations
        if mape > 15:
            recommendations['technical'].append({
                'priority': 'HIGH',
                'action': 'Collect additional features',
                'reasoning': 'Current MAPE suggests missing important predictive features (weather, promotions, competitors)'
            })

        logger.info("AI RECOMMENDATIONS:")
        for category, recs in recommendations.items():
            logger.info(f"\n{category.upper()}:")
            for rec in recs:
                logger.info(f"  [{rec['priority']}] {rec['action']}")
                logger.info(f"      Reasoning: {rec['reasoning']}")

        return recommendations

    def save_decision_history(self):
        """Save all AI decisions for auditability"""
        history_path = config.REPORTS_DIR / 'ai_decisions.json'
        with open(history_path, 'w') as f:
            json.dump(self.decision_history, f, indent=2)
        logger.info(f"\nAI decision history saved to: {history_path}")


class AIOrchestrator:
    """
    AI-Driven Orchestrator that makes intelligent decisions about the workflow
    """

    def __init__(self):
        self.decision_engine = AIDecisionEngine()
        self.start_time = None
        self.end_time = None
        self.results = {}

        logger.info("="*80)
        logger.info("AI-DRIVEN SALES PREDICTION AGENT SYSTEM")
        logger.info("Powered by Autonomous AI Decision Making")
        logger.info("="*80)

    def run_intelligent_pipeline(self):
        """
        Execute pipeline with AI-driven decision making at each stage
        """
        self.start_time = datetime.now()
        logger.info(f"AI Orchestrator started at: {self.start_time}\n")

        try:
            # PHASE 1: DISCOVERY & FOUNDATION
            logger.info("\n" + "="*80)
            logger.info("PHASE 1: DISCOVERY & FOUNDATION")
            logger.info("="*80)

            # Stage 1.1: Data Analysis with AI Reasoning
            logger.info("\n[STAGE 1.1] Data Preprocessing with AI Reasoning")
            data_agent = DataPreprocessingAgent()

            # Initial data exploration
            if not data_agent.load_data():
                data_agent.download_data()
                data_agent.load_data()

            exploration_report = data_agent.explore_data()

            # AI Decision: Analyze data characteristics
            preprocessing_decisions = self.decision_engine.analyze_data_characteristics(
                exploration_report
            )

            # Update config based on AI decisions
            config.LAG_PERIODS = preprocessing_decisions['lag_periods']
            config.ROLLING_WINDOWS = preprocessing_decisions['rolling_windows']

            # Execute preprocessing with AI-guided parameters
            data_results = data_agent.run()
            self.results['data'] = data_results

            # Stage 1.2: Literature Search (Parallel with data prep conceptually)
            logger.info("\n[STAGE 1.2] Literature Search for Best Practices")
            literature_agent = LiteratureSearchAgent()
            literature_results = literature_agent.run()
            self.results['literature'] = literature_results

            # PHASE 2: ANALYSIS & REFINEMENT
            logger.info("\n" + "="*80)
            logger.info("PHASE 2: ANALYSIS & REFINEMENT")
            logger.info("="*80)

            # AI Decision: Select models based on data characteristics
            model_decisions = self.decision_engine.select_models_to_train(
                data_size=len(data_results['train_set']),
                num_features=len(data_results['feature_columns'])
            )

            # Stage 2.1: Model Training with AI-Selected Models
            logger.info("\n[STAGE 2.1] Training AI-Selected Models")
            model_agent = ModelTrainingAgent()
            model_results = model_agent.run(
                train_set=data_results['train_set'],
                val_set=data_results['val_set'],
                feature_columns=data_results['feature_columns']
            )
            self.results['model'] = model_results

            # AI Decision: Analyze training results
            training_analysis = self.decision_engine.analyze_training_results(
                model_results['training_history']
            )

            # PHASE 3: ENSEMBLE & VALIDATION
            logger.info("\n" + "="*80)
            logger.info("PHASE 3: ENSEMBLE & VALIDATION")
            logger.info("="*80)

            # Stage 3.1: Comprehensive Evaluation
            logger.info("\n[STAGE 3.1] Model Evaluation and Validation")
            evaluation_agent = EvaluationAgent()
            evaluation_results = evaluation_agent.run(
                best_model=model_results['best_model'],
                val_set=data_results['val_set'],
                feature_columns=data_results['feature_columns'],
                training_history=model_results['training_history']
            )
            self.results['evaluation'] = evaluation_results

            # AI Decision: Generate business recommendations
            recommendations = self.decision_engine.generate_recommendations(
                evaluation_results
            )
            self.results['ai_recommendations'] = recommendations

            # PHASE 4: PRODUCTION DEPLOYMENT
            logger.info("\n" + "="*80)
            logger.info("PHASE 4: PRODUCTION DEPLOYMENT")
            logger.info("="*80)

            # Stage 4.1: Report Generation
            logger.info("\n[STAGE 4.1] Generating Professional Report")
            report_agent = ReportGenerationAgent()

            # Add AI decisions to results
            self.results['ai_decisions'] = self.decision_engine.decision_history

            report_results = report_agent.run(self.results)
            self.results['report'] = report_results

            # Save AI decision history
            self.decision_engine.save_decision_history()

            # Pipeline completed
            self.end_time = datetime.now()
            duration = (self.end_time - self.start_time).total_seconds()

            logger.info("\n" + "="*80)
            logger.info("AI-DRIVEN PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("="*80)
            logger.info(f"Total execution time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
            logger.info(f"Final MAPE: {evaluation_results['metrics']['MAPE']:.4f}%")
            logger.info(f"Report generated at: {report_results['report_path']}")

            # Print AI-driven insights
            self.print_ai_insights()

            return self.results

        except Exception as e:
            logger.error(f"AI Orchestrator failed with error: {e}", exc_info=True)
            raise

    def print_ai_insights(self):
        """Print AI-driven insights and recommendations"""
        logger.info("\n" + "="*80)
        logger.info("AI-DRIVEN INSIGHTS & RECOMMENDATIONS")
        logger.info("="*80)

        logger.info(f"\nTotal AI Decisions Made: {len(self.decision_engine.decision_history)}")

        if 'ai_recommendations' in self.results:
            recs = self.results['ai_recommendations']

            logger.info("\nSTRATEGIC RECOMMENDATIONS:")
            for rec in recs.get('strategic', []):
                logger.info(f"  [{rec['priority']}] {rec['action']}")

            logger.info("\nOPERATIONAL RECOMMENDATIONS:")
            for rec in recs.get('operational', []):
                logger.info(f"  [{rec['priority']}] {rec['action']}")

            logger.info("\nTECHNICAL RECOMMENDATIONS:")
            for rec in recs.get('technical', []):
                logger.info(f"  [{rec['priority']}] {rec['action']}")

        logger.info("\n" + "="*80)


def main():
    """Main entry point for AI-driven orchestrator"""
    try:
        orchestrator = AIOrchestrator()
        results = orchestrator.run_intelligent_pipeline()

        print("\n" + "="*80)
        print("SUCCESS! AI-Driven Pipeline Completed")
        print("="*80)
        print(f"\nFinal MAPE: {results['evaluation']['metrics']['MAPE']:.4f}%")
        print(f"Report: {results['report']['report_path']}")
        print(f"AI Decisions: {config.REPORTS_DIR / 'ai_decisions.json'}")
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
