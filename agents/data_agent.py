"""
Data Preprocessing and Feature Engineering Agent
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
import config

logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class DataPreprocessingAgent:
    """
    AI Agent for automated data preprocessing and feature engineering
    """

    def __init__(self):
        self.data_dir = config.DATA_DIR
        self.train_data = None
        self.test_data = None
        self.store_data = None
        self.label_encoders = {}

    def download_data(self):
        """Download Kaggle competition data"""
        logger.info("Downloading Kaggle competition data...")

        import os
        import subprocess

        try:
            # Download data using Kaggle API
            os.chdir(self.data_dir)
            subprocess.run([
                "kaggle", "competitions", "download",
                "-c", config.KAGGLE_COMPETITION
            ], check=True)

            # Unzip the data
            import zipfile
            zip_file = self.data_dir / f"{config.KAGGLE_COMPETITION}.zip"
            if zip_file.exists():
                with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                    zip_ref.extractall(self.data_dir)
                logger.info("Data downloaded and extracted successfully")

        except Exception as e:
            logger.error(f"Error downloading data: {e}")
            logger.info("Please download data manually from Kaggle and place in data/ directory")
            raise

    def load_data(self):
        """Load train, test, and store data"""
        logger.info("Loading data files...")

        try:
            self.train_data = pd.read_csv(self.data_dir / "train.csv")
            self.test_data = pd.read_csv(self.data_dir / "test.csv")
            self.store_data = pd.read_csv(self.data_dir / "store.csv")

            logger.info(f"Train data shape: {self.train_data.shape}")
            logger.info(f"Test data shape: {self.test_data.shape}")
            logger.info(f"Store data shape: {self.store_data.shape}")

            return True
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return False

    def explore_data(self):
        """Perform initial data exploration"""
        logger.info("Exploring data...")

        exploration_report = {
            'train_shape': self.train_data.shape,
            'test_shape': self.test_data.shape,
            'train_missing': self.train_data.isnull().sum().to_dict(),
            'train_dtypes': self.train_data.dtypes.to_dict(),
            'sales_statistics': self.train_data[config.TARGET_COLUMN].describe().to_dict(),
            'date_range': {
                'min': self.train_data['Date'].min(),
                'max': self.train_data['Date'].max()
            }
        }

        logger.info("Data exploration completed")
        return exploration_report

    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        logger.info("Handling missing values...")

        # Fill numeric missing values with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)

        # Fill categorical missing values with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mode()[0], inplace=True)

        logger.info("Missing values handled")
        return df

    def create_date_features(self, df):
        """Create date-based features"""
        logger.info("Creating date features...")

        df['Date'] = pd.to_datetime(df['Date'])
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Day'] = df['Date'].dt.day
        df['DayOfWeek'] = df['Date'].dt.dayofweek
        df['WeekOfYear'] = df['Date'].dt.isocalendar().week
        df['Quarter'] = df['Date'].dt.quarter
        df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)

        # Create cyclical features for month and day
        df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        df['Day_sin'] = np.sin(2 * np.pi * df['Day'] / 31)
        df['Day_cos'] = np.cos(2 * np.pi * df['Day'] / 31)

        logger.info("Date features created")
        return df

    def create_lag_features(self, df, target_col=config.TARGET_COLUMN):
        """Create lag features for time series"""
        if not config.ENABLE_LAG_FEATURES or target_col not in df.columns:
            return df

        logger.info("Creating lag features...")

        # Sort by store and date
        df = df.sort_values(['Store', 'Date'])

        for lag in config.LAG_PERIODS:
            df[f'{target_col}_lag_{lag}'] = df.groupby('Store')[target_col].shift(lag)

        logger.info(f"Lag features created for periods: {config.LAG_PERIODS}")
        return df

    def create_rolling_features(self, df, target_col=config.TARGET_COLUMN):
        """Create rolling window features"""
        if not config.ENABLE_ROLLING_FEATURES or target_col not in df.columns:
            return df

        logger.info("Creating rolling features...")

        # Sort by store and date
        df = df.sort_values(['Store', 'Date'])

        for window in config.ROLLING_WINDOWS:
            df[f'{target_col}_rolling_mean_{window}'] = df.groupby('Store')[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            df[f'{target_col}_rolling_std_{window}'] = df.groupby('Store')[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )

        logger.info(f"Rolling features created for windows: {config.ROLLING_WINDOWS}")
        return df

    def encode_categorical_features(self, df, fit=True):
        """Encode categorical features"""
        logger.info("Encoding categorical features...")

        categorical_cols = ['StateHoliday', 'StoreType', 'Assortment', 'PromoInterval']

        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[col] = self.label_encoders[col].transform(df[col].astype(str))

        logger.info("Categorical features encoded")
        return df

    def merge_with_store_data(self, df):
        """Merge with store supplementary data"""
        logger.info("Merging with store data...")

        df = df.merge(self.store_data, on='Store', how='left')

        logger.info("Store data merged")
        return df

    def feature_engineering(self, df, is_train=True):
        """Complete feature engineering pipeline"""
        logger.info("Starting feature engineering pipeline...")

        # Merge with store data
        df = self.merge_with_store_data(df)

        # Handle missing values
        df = self.handle_missing_values(df)

        # Create date features
        df = self.create_date_features(df)

        # Create lag and rolling features (only for training data)
        if is_train:
            df = self.create_lag_features(df)
            df = self.create_rolling_features(df)

        # Encode categorical features
        df = self.encode_categorical_features(df, fit=is_train)

        logger.info("Feature engineering completed")
        return df

    def prepare_train_test_split(self):
        """Prepare train/test split using time series approach"""
        logger.info("Preparing train/test split...")

        # Process training data
        train_processed = self.feature_engineering(self.train_data, is_train=True)

        # Remove rows with NaN values created by lag features
        train_processed = train_processed.dropna()

        # Sort by date for time series split
        train_processed = train_processed.sort_values('Date')

        # Time-based split (last 20% for validation)
        split_idx = int(len(train_processed) * (1 - config.TEST_SIZE))
        train_set = train_processed.iloc[:split_idx]
        val_set = train_processed.iloc[split_idx:]

        logger.info(f"Train set shape: {train_set.shape}")
        logger.info(f"Validation set shape: {val_set.shape}")

        return train_set, val_set

    def get_feature_columns(self, df):
        """Get list of feature columns (excluding target and metadata)"""
        exclude_cols = [config.TARGET_COLUMN, 'Date', 'Customers']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols

    def run(self):
        """Run the complete data preprocessing pipeline"""
        logger.info("Starting Data Preprocessing Agent...")

        # Check if data exists, if not download it
        if not (self.data_dir / "train.csv").exists():
            self.download_data()

        # Load data
        if not self.load_data():
            raise Exception("Failed to load data")

        # Explore data
        exploration_report = self.explore_data()

        # Prepare train/test split
        train_set, val_set = self.prepare_train_test_split()

        # Save processed data
        train_set.to_csv(self.data_dir / "train_processed.csv", index=False)
        val_set.to_csv(self.data_dir / "val_processed.csv", index=False)

        logger.info("Data preprocessing completed successfully")

        return {
            'train_set': train_set,
            'val_set': val_set,
            'feature_columns': self.get_feature_columns(train_set),
            'exploration_report': exploration_report
        }
