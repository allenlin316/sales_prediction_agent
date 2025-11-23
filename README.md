# Rossmann Store Sales Prediction - AI Agent System

## Overview
This project implements a **fully automated AI Agent system** for Rossmann Store Sales prediction using the Kaggle competition dataset.

### Two Execution Modes

1. **AI-Driven Intelligent Mode** (`ai_orchestrator.py`) ⭐ **RECOMMENDED**
   - AI makes autonomous decisions about preprocessing, model selection, and optimization
   - Adapts workflow based on data characteristics and intermediate results
   - Generates intelligent business recommendations
   - Inspired by claude-flow MLE-STAR methodology
   - **See [AI_AGENT_WORKFLOW.md](AI_AGENT_WORKFLOW.md) for details**

2. **Standard Automated Mode** (`main.py`)
   - Predefined pipeline with fixed parameters
   - Fast execution for known scenarios

### Core Capabilities

- Automated data preprocessing and feature engineering
- AI-driven model selection and hyperparameter tuning
- Prediction and MAPE evaluation
- Automated literature search and citation
- Professional sales analysis report generation
- Intelligent business recommendations

## Project Structure
```
sales_predictions_agent/
├── agents/
│   ├── __init__.py
│   ├── data_agent.py          # Data preprocessing and feature engineering
│   ├── model_agent.py         # Model training and tuning
│   ├── evaluation_agent.py    # Prediction and evaluation
│   ├── literature_agent.py    # Literature search and citation
│   └── report_agent.py        # Report generation
├── data/                       # Kaggle data (auto-downloaded)
├── models/                     # Trained models
├── reports/                    # Generated reports
├── notebooks/                  # Jupyter notebooks
├── config.py                   # Configuration settings
├── main.py                     # Main orchestrator
└── requirements.txt            # Dependencies
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up Kaggle API credentials:
   - Create `~/.kaggle/kaggle.json` with your API credentials
   - Or set environment variables: KAGGLE_USERNAME and KAGGLE_KEY

3. Run the AI-driven intelligent workflow (recommended):
```bash
python ai_orchestrator.py
```

   Or run the standard automated workflow:
```bash
python main.py
```

## Key Features

### AI Decision Engine (New!)
- Autonomous analysis of data characteristics
- Intelligent model selection based on data size and complexity
- Dynamic parameter adjustment based on intermediate results
- Automated generation of business recommendations
- Complete decision history tracking for auditability

### 1. Data Preprocessing Agent
- Automatic missing value handling
- Feature engineering (date features, lag features, rolling statistics)
- Outlier detection and treatment

### 2. Model Training Agent
- Multiple model comparison (XGBoost, LightGBM, Random Forest)
- Automated hyperparameter tuning
- Time series cross-validation

### 3. Evaluation Agent
- MAPE calculation and reporting
- Model performance visualization
- Error analysis

### 4. Literature Search Agent
- Automated search for relevant sales forecasting papers
- Citation generation
- Integration with report

### 5. Report Generation Agent
- Professional PDF/HTML reports
- Interactive visualizations
- Business insights and recommendations

## Output

The system generates:
- `reports/sales_analysis_report.html` - Interactive HTML report
- `models/best_model.pkl` - Best trained model
- `reports/predictions.csv` - Test set predictions
- `reports/literature_references.txt` - Literature citations
- `reports/ai_decisions.json` - Complete AI decision history (AI mode)
- `reports/ai_orchestrator.log` - AI reasoning log (AI mode)

## Evaluation Metrics

Primary metric: MAPE (Mean Absolute Percentage Error)

The system uses time-series cross-validation to ensure robust evaluation.
