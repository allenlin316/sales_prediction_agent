"""
Configuration settings for Rossmann Sales Prediction Agent System
"""
import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, REPORTS_DIR, NOTEBOOKS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Kaggle competition settings
KAGGLE_COMPETITION = "rossmann-store-sales"
KAGGLE_DATASET_FILES = ["train.csv", "test.csv", "store.csv"]

# Model settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5  # For time series cross-validation

# Target variable
TARGET_COLUMN = "Sales"

# Evaluation metric
EVALUATION_METRIC = "MAPE"  # Mean Absolute Percentage Error

# Model hyperparameters search space
XGBOOST_PARAMS = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 7, 9],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0]
}

LIGHTGBM_PARAMS = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 7, 9],
    'learning_rate': [0.01, 0.05, 0.1],
    'num_leaves': [31, 50, 70],
    'subsample': [0.8, 0.9, 1.0]
}

# Feature engineering settings
ENABLE_LAG_FEATURES = True
LAG_PERIODS = [1, 7, 14, 30]
ENABLE_ROLLING_FEATURES = True
ROLLING_WINDOWS = [7, 14, 30]

# Report settings
REPORT_TITLE = "Rossmann Store Sales Prediction - AI Agent Analysis"
REPORT_AUTHOR = "AI Agent System"

# Literature search settings
LITERATURE_SEARCH_QUERIES = [
    "sales forecasting machine learning",
    "retail sales prediction time series",
    "XGBoost sales forecasting",
    "store sales prediction feature engineering"
]
MAX_LITERATURE_RESULTS = 10

# Logging settings
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
