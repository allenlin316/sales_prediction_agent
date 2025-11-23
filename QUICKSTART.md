# Quickstart Guide

## Prerequisites

- Python 3.8 or higher
- Kaggle account and API credentials
- pip package manager

## Installation

### 1. Clone or download this repository

```bash
cd sales_predictions_agent
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or using the setup script:

```bash
pip install -e .
```

### 3. Set up Kaggle API credentials

You need Kaggle API credentials to download the dataset automatically.

#### Option A: Create kaggle.json file

1. Go to https://www.kaggle.com/account
2. Scroll to "API" section
3. Click "Create New API Token"
4. Save the `kaggle.json` file to:
   - Linux/Mac: `~/.kaggle/kaggle.json`
   - Windows: `C:\Users\<YourUsername>\.kaggle\kaggle.json`

5. Set permissions (Linux/Mac only):
   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```

#### Option B: Set environment variables

```bash
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key
```

Windows:
```cmd
set KAGGLE_USERNAME=your_username
set KAGGLE_KEY=your_api_key
```

## Running the System

### Option 1: AI-Driven Intelligent Mode (⭐ RECOMMENDED)

```bash
python ai_orchestrator.py
```

**What makes this special:**
- AI analyzes your data and makes intelligent decisions
- Adapts preprocessing and model selection based on data characteristics
- Generates business recommendations automatically
- Inspired by claude-flow MLE-STAR methodology
- Provides complete decision history for auditability

This will:
1. Analyze data characteristics with AI reasoning
2. Intelligently select preprocessing strategies
3. Choose optimal models based on data size and complexity
4. Train and tune selected models
5. Analyze results and adapt workflow if needed
6. Generate comprehensive report with AI-driven insights
7. Save all AI decisions to `reports/ai_decisions.json`

**Expected runtime**: 10-30 minutes

### Option 2: Standard Automated Pipeline

```bash
python main.py
```

**Best for:** Known scenarios, quick testing, or when you want fixed parameters.

This will:
1. Download and preprocess the Kaggle dataset
2. Engineer features automatically
3. Train and tune multiple models (XGBoost, LightGBM, Random Forest)
4. Evaluate predictions and calculate MAPE
5. Search for relevant literature
6. Generate a comprehensive HTML report

**Expected runtime**: 10-30 minutes depending on your hardware

### Option 3: Use Jupyter Notebook (Interactive)

```bash
jupyter notebook notebooks/sales_prediction_analysis.ipynb
```

This provides an interactive interface where you can run each stage separately and explore the results.

## Understanding AI Mode vs Standard Mode

| Feature | AI Mode (`ai_orchestrator.py`) | Standard Mode (`main.py`) |
|---------|-------------------------------|---------------------------|
| **Decision Making** | AI reasoning & adaptation | Fixed rules |
| **Parameter Tuning** | Dynamic based on data | Predefined |
| **Model Selection** | Intelligent filtering | All models |
| **Adaptability** | High | Low |
| **Explainability** | High (with reasoning) | Medium |
| **Best For** | Production, exploration | Quick testing |

**For more details, see [AI_AGENT_WORKFLOW.md](AI_AGENT_WORKFLOW.md)**

## Output

After running the pipeline, you'll find:

### Reports Directory (`reports/`)
- `sales_analysis_report.html` - Main comprehensive report
- `predictions.csv` - Validation set predictions
- `literature_references.txt` - Cited papers and references
- `summary_statistics.json` - Key metrics and statistics
- `ai_decisions.json` - AI decision history (AI mode only) ⭐
- `ai_orchestrator.log` - AI reasoning log (AI mode only) ⭐
- `*.png` - Visualization plots
- `pipeline.log` - Execution log

### Models Directory (`models/`)
- `best_model.pkl` - Best performing model
- `xgboost.pkl` - XGBoost model
- `lightgbm.pkl` - LightGBM model
- `randomforest.pkl` - Random Forest model

### Data Directory (`data/`)
- `train.csv` - Original training data (downloaded)
- `test.csv` - Original test data (downloaded)
- `store.csv` - Store metadata (downloaded)
- `train_processed.csv` - Processed training data
- `val_processed.csv` - Processed validation data

## Understanding the Results

### MAPE (Mean Absolute Percentage Error)

This is the primary evaluation metric. Lower is better.

- **< 5%**: Excellent accuracy
- **5-10%**: Good accuracy
- **10-20%**: Acceptable for planning
- **> 20%**: May need improvement

### Key Sections in the Report

1. **Executive Summary**: High-level results and best model
2. **Methodology**: How the analysis was performed
3. **Results**: Detailed metrics and visualizations
4. **Store Analysis**: Performance breakdown by store
5. **Business Insights**: Actionable recommendations
6. **Literature Review**: Academic foundation

## Troubleshooting

### "Kaggle API credentials not found"

- Make sure `kaggle.json` is in the correct location
- Or set environment variables `KAGGLE_USERNAME` and `KAGGLE_KEY`

### "Out of memory" errors

- Reduce the hyperparameter search space in `config.py`
- Use a smaller subset of data for testing
- Close other applications to free up RAM

### Models taking too long to train

- Reduce `n_iter` in RandomizedSearchCV (default: 20)
- Reduce number of cross-validation splits in `config.py`
- Train only one model (comment out others in `model_agent.py`)

### Data download fails

- Manually download data from: https://www.kaggle.com/competitions/rossmann-store-sales/data
- Extract files to `data/` directory
- The system will use local files if they exist

## Customization

### Modify Configuration

Edit `config.py` to change:
- Model hyperparameters
- Feature engineering settings
- Cross-validation strategy
- Report settings

### Add Custom Features

Edit `agents/data_agent.py`:
- Add new feature engineering methods
- Modify data preprocessing steps

### Try Different Models

Edit `agents/model_agent.py`:
- Add new model types
- Modify hyperparameter search spaces

## Next Steps

1. **Review the report**: Open `reports/sales_analysis_report.html` in a browser
2. **Analyze predictions**: Check `reports/predictions.csv` for individual predictions
3. **Deploy the model**: Use `models/best_model.pkl` for production predictions
4. **Iterate**: Modify features or hyperparameters to improve MAPE

## Support

For issues or questions:
- Check the logs in `reports/pipeline.log`
- Review the README.md for detailed documentation
- Ensure all dependencies are correctly installed

## Example Command Sequence

```bash
# Setup
cd sales_predictions_agent
pip install -r requirements.txt

# Configure Kaggle (one-time)
# Place kaggle.json in ~/.kaggle/ or set environment variables

# Test installation
python test_installation.py

# Run AI-driven intelligent pipeline (RECOMMENDED)
python ai_orchestrator.py

# View results
# Open reports/sales_analysis_report.html in browser
# Check reports/ai_decisions.json for AI reasoning

# Alternative: Run standard pipeline
python main.py

# Or use Jupyter
jupyter notebook notebooks/sales_prediction_analysis.ipynb
```

## Performance Benchmarks

On a typical machine (8 cores, 16GB RAM):
- Data preprocessing: 2-5 minutes
- Model training: 5-15 minutes
- Evaluation: 1-2 minutes
- Report generation: 1 minute
- **Total**: 10-25 minutes

Results will vary based on:
- CPU speed and number of cores
- Available RAM
- Dataset size
- Hyperparameter search iterations
