"""
Test script to verify installation and basic functionality
"""
import sys
import importlib

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing imports...")

    required_packages = [
        'pandas',
        'numpy',
        'sklearn',
        'xgboost',
        'lightgbm',
        'matplotlib',
        'seaborn',
        'plotly',
        'kaggle',
        'requests',
        'bs4',
        'tqdm',
        'joblib'
    ]

    failed = []
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"  [OK] {package}")
        except ImportError:
            print(f"  [FAIL] {package} - NOT FOUND")
            failed.append(package)

    if failed:
        print(f"\n[X] Missing packages: {', '.join(failed)}")
        print("Run: pip install -r requirements.txt")
        return False
    else:
        print("\n[OK] All required packages installed!")
        return True

def test_project_structure():
    """Test if project structure is correct"""
    print("\nTesting project structure...")

    from pathlib import Path

    required_dirs = ['agents', 'data', 'models', 'reports', 'notebooks']
    required_files = [
        'config.py',
        'main.py',
        'requirements.txt',
        'README.md',
        'agents/__init__.py',
        'agents/data_agent.py',
        'agents/model_agent.py',
        'agents/evaluation_agent.py',
        'agents/literature_agent.py',
        'agents/report_agent.py'
    ]

    base_dir = Path(__file__).parent

    # Check directories
    for dir_name in required_dirs:
        dir_path = base_dir / dir_name
        if dir_path.exists():
            print(f"  [OK] {dir_name}/")
        else:
            print(f"  [FAIL] {dir_name}/ - NOT FOUND")
            return False

    # Check files
    for file_name in required_files:
        file_path = base_dir / file_name
        if file_path.exists():
            print(f"  [OK] {file_name}")
        else:
            print(f"  [FAIL] {file_name} - NOT FOUND")
            return False

    print("\n[OK] Project structure is correct!")
    return True

def test_config():
    """Test if config can be loaded"""
    print("\nTesting configuration...")

    try:
        import config
        print(f"  [OK] Config loaded")
        print(f"  [OK] Base directory: {config.BASE_DIR}")
        print(f"  [OK] Target column: {config.TARGET_COLUMN}")
        print(f"  [OK] Evaluation metric: {config.EVALUATION_METRIC}")
        return True
    except Exception as e:
        print(f"  [FAIL] Config error: {e}")
        return False

def test_agents():
    """Test if agents can be imported"""
    print("\nTesting agent imports...")

    try:
        from agents import (
            DataPreprocessingAgent,
            ModelTrainingAgent,
            EvaluationAgent,
            LiteratureSearchAgent,
            ReportGenerationAgent
        )
        print("  [OK] DataPreprocessingAgent")
        print("  [OK] ModelTrainingAgent")
        print("  [OK] EvaluationAgent")
        print("  [OK] LiteratureSearchAgent")
        print("  [OK] ReportGenerationAgent")
        print("\n[OK] All agents can be imported!")
        return True
    except Exception as e:
        print(f"  [FAIL] Agent import error: {e}")
        return False

def test_kaggle_credentials():
    """Test if Kaggle credentials are set up"""
    print("\nTesting Kaggle credentials...")

    import os
    from pathlib import Path

    # Check environment variables
    has_env = os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY')

    # Check kaggle.json file
    kaggle_json_paths = [
        Path.home() / '.kaggle' / 'kaggle.json',
        Path('~/.kaggle/kaggle.json').expanduser()
    ]

    has_file = any(path.exists() for path in kaggle_json_paths)

    if has_env:
        print("  [OK] Kaggle credentials found (environment variables)")
        return True
    elif has_file:
        print("  [OK] Kaggle credentials found (kaggle.json)")
        return True
    else:
        print("  [WARN] Kaggle credentials not found")
        print("  Set up credentials to download data automatically:")
        print("  1. Place kaggle.json in ~/.kaggle/")
        print("  2. Or set KAGGLE_USERNAME and KAGGLE_KEY environment variables")
        print("  3. Or manually download data to data/ directory")
        return None  # Warning, not failure

def main():
    """Run all tests"""
    print("="*80)
    print("INSTALLATION TEST - Rossmann Sales Prediction AI Agent System")
    print("="*80)
    print()

    results = []

    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("Project Structure", test_project_structure()))
    results.append(("Configuration", test_config()))
    results.append(("Agents", test_agents()))
    kaggle_result = test_kaggle_credentials()

    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)

    all_passed = True
    for test_name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"{test_name}: {status}")
        if not result:
            all_passed = False

    if kaggle_result is None:
        print(f"Kaggle Credentials: [WARN] (not required for local data)")
    elif kaggle_result:
        print(f"Kaggle Credentials: [OK] CONFIGURED")

    print("="*80)

    if all_passed:
        print("\n[OK] All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Configure Kaggle credentials (if not done)")
        print("2. Run: python main.py")
        print("3. Or use: jupyter notebook notebooks/sales_prediction_analysis.ipynb")
        return 0
    else:
        print("\n[FAIL] Some tests failed. Please fix the issues above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
