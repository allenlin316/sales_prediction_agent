"""
準備 Rossmann 數據給 Claude-Flow MLE-STAR 工作流程使用
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys

sys.path.insert(0, str(Path(__file__).parent))
import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def download_kaggle_data_if_needed():
    """如果數據不存在，則下載 Kaggle 數據"""
    train_path = config.DATA_DIR / "train.csv"

    if not train_path.exists():
        logger.info("Downloading Kaggle Rossmann Store Sales data...")
        try:
            import subprocess
            import zipfile

            # 下載數據
            subprocess.run([
                "kaggle", "competitions", "download",
                "-c", "rossmann-store-sales",
                "-p", str(config.DATA_DIR)
            ], check=True)

            # 解壓縮
            zip_path = config.DATA_DIR / "rossmann-store-sales.zip"
            if zip_path.exists():
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(config.DATA_DIR)
                logger.info("Data downloaded and extracted successfully")
        except Exception as e:
            logger.error(f"Failed to download data: {e}")
            logger.info("Please manually download from: https://www.kaggle.com/competitions/rossmann-store-sales/data")
            raise
    else:
        logger.info("Data already exists, skipping download")


def prepare_data_for_claude_flow():
    """
    準備數據給 Claude-Flow:
    1. 合併 train.csv 和 store.csv
    2. 處理基本的缺失值
    3. 轉換日期格式
    4. 保存為單一 CSV 文件
    """
    logger.info("="*80)
    logger.info("Preparing Rossmann data for Claude-Flow MLE-STAR")
    logger.info("="*80)

    # 確保數據存在
    download_kaggle_data_if_needed()

    # 載入數據
    logger.info("Loading train.csv...")
    train = pd.read_csv(config.DATA_DIR / "train.csv")
    logger.info(f"Train data shape: {train.shape}")

    logger.info("Loading store.csv...")
    store = pd.read_csv(config.DATA_DIR / "store.csv")
    logger.info(f"Store data shape: {store.shape}")

    # 合併數據
    logger.info("Merging train and store data...")
    data = train.merge(store, on='Store', how='left')
    logger.info(f"Merged data shape: {data.shape}")

    # 轉換日期
    logger.info("Converting date columns...")
    data['Date'] = pd.to_datetime(data['Date'])
    data['Year'] = data['Date'].dt.year
    data['Month'] = data['Date'].dt.month
    data['Day'] = data['Date'].dt.day
    data['DayOfWeek_from_date'] = data['Date'].dt.dayofweek
    data['WeekOfYear'] = data['Date'].dt.isocalendar().week

    # 處理缺失值（基本處理，讓 Claude-Flow AI 決定最佳策略）
    logger.info("Handling missing values...")

    # CompetitionDistance: 填充為一個大數字表示沒有競爭對手
    data['CompetitionDistance'].fillna(999999, inplace=True)

    # CompetitionOpenSince: 填充為 0
    data['CompetitionOpenSinceMonth'].fillna(0, inplace=True)
    data['CompetitionOpenSinceYear'].fillna(0, inplace=True)

    # Promo2: 填充為 0
    data['Promo2SinceWeek'].fillna(0, inplace=True)
    data['Promo2SinceYear'].fillna(0, inplace=True)
    data['PromoInterval'].fillna('None', inplace=True)

    # 移除 Sales = 0 和 Open = 0 的記錄（商店關閉）
    logger.info(f"Original data size: {len(data)}")
    data = data[data['Open'] == 1]
    data = data[data['Sales'] > 0]
    logger.info(f"After removing closed stores: {len(data)}")

    # 選擇重要欄位
    # 保留所有原始特徵，讓 Claude-Flow AI 做特徵選擇
    important_cols = [
        # 目標變數
        'Sales',

        # 時間特徵
        'Year', 'Month', 'Day', 'DayOfWeek', 'WeekOfYear',

        # 商店特徵
        'Store', 'StoreType', 'Assortment',

        # 促銷特徵
        'Promo', 'Promo2', 'Promo2SinceWeek', 'Promo2SinceYear', 'PromoInterval',

        # 競爭特徵
        'CompetitionDistance', 'CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear',

        # 節日特徵
        'StateHoliday', 'SchoolHoliday'
    ]

    # 確保所有欄位都存在
    available_cols = [col for col in important_cols if col in data.columns]
    data_prepared = data[available_cols].copy()

    # 轉換分類變數為數值（Claude-Flow 需要數值輸入）
    logger.info("Encoding categorical variables...")

    categorical_cols = ['StoreType', 'Assortment', 'StateHoliday', 'PromoInterval']
    for col in categorical_cols:
        if col in data_prepared.columns:
            data_prepared[col] = pd.Categorical(data_prepared[col]).codes

    # 統計資訊
    logger.info("\nData Summary:")
    logger.info(f"  Total records: {len(data_prepared)}")
    logger.info(f"  Features: {len(data_prepared.columns) - 1}")  # 減去目標變數
    logger.info(f"  Target column: Sales")
    logger.info(f"  Sales statistics:")
    logger.info(f"    Mean: {data_prepared['Sales'].mean():.2f}")
    logger.info(f"    Median: {data_prepared['Sales'].median():.2f}")
    logger.info(f"    Std: {data_prepared['Sales'].std():.2f}")
    logger.info(f"    Min: {data_prepared['Sales'].min():.2f}")
    logger.info(f"    Max: {data_prepared['Sales'].max():.2f}")

    # 檢查缺失值
    missing = data_prepared.isnull().sum()
    if missing.sum() > 0:
        logger.warning("\nRemaining missing values:")
        logger.warning(missing[missing > 0])
    else:
        logger.info("\n✓ No missing values")

    # 保存準備好的數據
    output_path = config.DATA_DIR / "rossmann_prepared.csv"
    logger.info(f"\nSaving prepared data to: {output_path}")
    data_prepared.to_csv(output_path, index=False)

    # 創建小樣本用於快速測試
    sample_size = min(50000, len(data_prepared))
    sample_data = data_prepared.sample(n=sample_size, random_state=42)
    sample_path = config.DATA_DIR / "rossmann_prepared_sample.csv"
    logger.info(f"Saving sample data ({sample_size} records) to: {sample_path}")
    sample_data.to_csv(sample_path, index=False)

    logger.info("\n" + "="*80)
    logger.info("Data preparation completed successfully!")
    logger.info("="*80)
    logger.info("\nReady for Claude-Flow MLE-STAR workflow:")
    logger.info(f"  Full dataset: {output_path}")
    logger.info(f"  Sample dataset: {sample_path}")
    logger.info("\nNext step:")
    logger.info("  Run: python run_claude_flow_mle_star.py")
    logger.info("  Or:  claude-flow automation mle-star --dataset data/rossmann_prepared.csv --target Sales --claude")
    logger.info("="*80)

    return output_path, sample_path


if __name__ == "__main__":
    try:
        prepare_data_for_claude_flow()
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)
