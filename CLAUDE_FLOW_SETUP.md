# Claude-Flow MLE-STAR 完整設置指南

## 安裝 Claude-Flow

### 步驟 1: 安裝 claude-flow 框架

```bash
# 安裝 claude-flow
npm install -g @ruvnet/claude-flow

# 或使用 pip (如果有 Python 版本)
pip install claude-flow

# 驗證安裝
claude-flow --version
```

### 步驟 2: 設置 Claude API

```bash
# 設置 Claude API key
export ANTHROPIC_API_KEY="your-claude-api-key-here"

# Windows PowerShell
$env:ANTHROPIC_API_KEY="your-claude-api-key-here"

# 或創建 .env 文件
echo "ANTHROPIC_API_KEY=your-claude-api-key-here" > .env
```

## Rossmann 銷售預測 - Claude-Flow 執行命令

### 基礎命令（推薦開始使用）

```bash
# 進入專案目錄
cd sales_predictions_agent

# 準備數據（合併 train.csv 和 store.csv）
python prepare_data_for_claude_flow.py

# 執行 claude-flow MLE-STAR 工作流程
claude-flow automation mle-star \
  --dataset data/rossmann_prepared.csv \
  --target Sales \
  --output models/claude_flow_output/ \
  --name "rossmann-sales-prediction" \
  --claude
```

### 完整進階命令（高品質分析）

```bash
claude-flow automation mle-star \
  --dataset data/rossmann_prepared.csv \
  --target Sales \
  --output models/claude_flow_output/ \
  --name "rossmann-sales-prediction-advanced" \
  --search-iterations 7 \
  --refinement-iterations 15 \
  --max-agents 12 \
  --timeout 14400000 \
  --claude \
  --interactive
```

### 快速測試命令（速度優化）

```bash
claude-flow automation mle-star \
  --dataset data/rossmann_prepared.csv \
  --target Sales \
  --output models/claude_flow_output/ \
  --name "rossmann-sales-quick-test" \
  --search-iterations 1 \
  --refinement-iterations 3 \
  --max-agents 4 \
  --claude
```

## 參數說明

### 核心參數

| 參數 | 說明 | Rossmann 專案設定 |
|------|------|------------------|
| `--dataset` | 輸入數據檔案 | `data/rossmann_prepared.csv` |
| `--target` | 目標欄位 | `Sales` |
| `--claude` | 啟用 Claude AI | **必須** |
| `--output` | 輸出目錄 | `models/claude_flow_output/` |
| `--name` | 實驗名稱 | `rossmann-sales-prediction` |

### 優化參數

| 參數 | 作用 | 推薦值 |
|------|------|--------|
| `--search-iterations` | AI 搜尋文獻和方法的次數 | 5-7 (高品質) / 1-2 (快速) |
| `--refinement-iterations` | 模型優化迭代次數 | 8-15 (高品質) / 3-5 (快速) |
| `--max-agents` | 並行 AI Agent 數量 | 8-12 (強大機器) / 4-6 (一般機器) |
| `--timeout` | 執行時間限制 (毫秒) | 14400000 (4小時) |

## Claude-Flow 工作流程階段

### Phase 1: Discovery & Foundation (並行)

**AI Agent 自動執行：**
- 🔍 **Web Search Agent**: 搜尋 Kaggle 競賽優勝方案、學術論文
- 📊 **Foundation Agent**: 分析 Rossmann 數據集特徵、建立基準模型

**命令追蹤：**
```bash
# Claude-Flow 會自動顯示進度
[Phase 1] Web Search Agent: Researching sales forecasting methods...
[Phase 1] Foundation Agent: Analyzing dataset characteristics...
```

### Phase 2: Analysis & Refinement (順序執行)

**AI Agent 自動執行：**
- 🧪 **Ablation Agent**: 系統性測試特徵重要性
- ⚡ **Refinement Agent**: 深度優化高影響力組件

**自動化內容：**
- 特徵工程策略測試
- 模型架構比較
- 超參數調優

### Phase 3: Ensemble & Validation (並行)

**AI Agent 自動執行：**
- 🎯 **Ensemble Agent**: 創建模型集成 (stacking, blending)
- ✅ **Validation Agent**: 全面測試 (時間序列 CV, 洩漏檢測)

**自動輸出：**
- MAPE 評估報告
- 預測結果 CSV
- 視覺化圖表

### Phase 4: Production Deployment

**AI Agent 自動生成：**
- 📝 完整程式碼 (Python scripts + Jupyter Notebook)
- 📊 專業銷售分析報告 (HTML/PDF)
- 📚 文獻引用清單
- 🚀 部署配置 (Docker, API)

## 完整工作流程自動化

### 方案 1: 一鍵執行腳本

創建 `run_claude_flow.sh`:

```bash
#!/bin/bash

echo "=================================="
echo "Rossmann Sales - Claude-Flow MLE-STAR"
echo "=================================="

# 1. 準備數據
echo "[1/4] Preparing data..."
python prepare_data_for_claude_flow.py

# 2. 下載 Kaggle 數據 (如果需要)
if [ ! -f "data/train.csv" ]; then
    echo "[2/4] Downloading Kaggle data..."
    kaggle competitions download -c rossmann-store-sales -p data/
    unzip data/rossmann-store-sales.zip -d data/
fi

# 3. 執行 Claude-Flow MLE-STAR
echo "[3/4] Running Claude-Flow MLE-STAR workflow..."
claude-flow automation mle-star \
  --dataset data/rossmann_prepared.csv \
  --target Sales \
  --output models/claude_flow_output/ \
  --name "rossmann-sales-prediction" \
  --search-iterations 5 \
  --refinement-iterations 8 \
  --max-agents 8 \
  --claude \
  --interactive

# 4. 後處理：生成最終報告
echo "[4/4] Generating final report..."
python generate_final_report.py

echo "=================================="
echo "Workflow completed!"
echo "Results: models/claude_flow_output/"
echo "Report: reports/sales_analysis_report.html"
echo "=================================="
```

### 方案 2: Python 整合腳本

創建 `run_claude_flow_mle_star.py`:

```python
import subprocess
import sys
import os
from pathlib import Path

def run_claude_flow_workflow():
    """
    完整執行 Claude-Flow MLE-STAR 工作流程
    """

    print("="*80)
    print("Rossmann Sales Prediction - Claude-Flow MLE-STAR Workflow")
    print("="*80)

    # 步驟 1: 準備數據
    print("\n[1/5] Preparing data for Claude-Flow...")
    subprocess.run([sys.executable, "prepare_data_for_claude_flow.py"], check=True)

    # 步驟 2: 檢查 Claude API Key
    print("\n[2/5] Checking Claude API key...")
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("❌ ANTHROPIC_API_KEY not found!")
        print("Please set: export ANTHROPIC_API_KEY='your-key'")
        sys.exit(1)
    print("✅ Claude API key found")

    # 步驟 3: 執行 Claude-Flow MLE-STAR
    print("\n[3/5] Running Claude-Flow MLE-STAR...")
    cmd = [
        "claude-flow", "automation", "mle-star",
        "--dataset", "data/rossmann_prepared.csv",
        "--target", "Sales",
        "--output", "models/claude_flow_output/",
        "--name", "rossmann-sales-prediction",
        "--search-iterations", "5",
        "--refinement-iterations", "8",
        "--max-agents", "8",
        "--claude"
    ]

    subprocess.run(cmd, check=True)

    # 步驟 4: 整合文獻搜尋
    print("\n[4/5] Running literature search agent...")
    subprocess.run([sys.executable, "-c", """
from agents.literature_agent import LiteratureSearchAgent
agent = LiteratureSearchAgent()
agent.run()
    """], check=True)

    # 步驟 5: 生成最終報告
    print("\n[5/5] Generating comprehensive report...")
    subprocess.run([sys.executable, "generate_final_report.py"], check=True)

    print("\n" + "="*80)
    print("✅ Claude-Flow MLE-STAR Workflow Completed!")
    print("="*80)
    print("\nOutputs:")
    print("  - Models: models/claude_flow_output/")
    print("  - Report: reports/sales_analysis_report.html")
    print("  - Code: models/claude_flow_output/code/")
    print("  - Literature: reports/literature_references.txt")
    print("="*80)

if __name__ == "__main__":
    run_claude_flow_workflow()
```

## 預期輸出結構

```
models/claude_flow_output/
├── code/
│   ├── preprocessing.py          # 數據前處理完整程式碼
│   ├── feature_engineering.py    # 特徵工程程式碼
│   ├── model_training.py         # 模型訓練程式碼
│   ├── evaluation.py             # 評估程式碼
│   └── analysis.ipynb            # Jupyter Notebook
│
├── models/
│   ├── best_model.pkl           # 最佳模型
│   ├── ensemble_model.pkl       # 集成模型
│   └── preprocessing_pipeline.pkl
│
├── reports/
│   ├── sales_analysis_report.html  # 專業銷售分析報告
│   ├── sales_analysis_report.pdf
│   ├── visualizations/           # 圖表
│   │   ├── sales_trends.png
│   │   ├── feature_importance.png
│   │   └── predictions_vs_actual.png
│   └── literature_references.md  # 文獻引用
│
├── deployment/
│   ├── Dockerfile               # Docker 配置
│   ├── api.py                   # API 端點
│   └── monitoring_dashboard.py  # 監控儀表板
│
└── documentation/
    ├── methodology.md           # 方法論說明
    ├── model_card.md           # 模型卡片
    └── future_improvements.md  # 未來改進建議
```

## 執行時間估計

| 配置 | 搜尋迭代 | 優化迭代 | Agent數量 | 預估時間 |
|------|---------|---------|----------|---------|
| 快速測試 | 1 | 3 | 4 | 30-60分鐘 |
| 標準配置 | 5 | 8 | 8 | 2-3小時 |
| 高品質 | 7 | 15 | 12 | 4-6小時 |

## 監控執行進度

Claude-Flow 會實時顯示進度：

```
[Phase 1/4] Discovery & Foundation
  ├─ [Web Search Agent] Finding 15 relevant papers... ✓
  ├─ [Foundation Agent] Dataset analysis complete ✓
  └─ [Foundation Agent] Baseline model: MAPE 12.3% ✓

[Phase 2/4] Analysis & Refinement
  ├─ [Ablation Agent] Testing 45 features... ✓
  ├─ [Ablation Agent] Top 10 features identified ✓
  └─ [Refinement Agent] Optimizing hyperparameters... ✓

[Phase 3/4] Ensemble & Validation
  ├─ [Ensemble Agent] Creating stacked model... ✓
  ├─ [Validation Agent] Cross-validation MAPE: 8.7% ✓
  └─ [Validation Agent] Production checks passed ✓

[Phase 4/4] Production Deployment
  ├─ Generating code artifacts... ✓
  ├─ Creating analysis report... ✓
  └─ Packaging for deployment... ✓

✅ MLE-STAR Workflow Complete!
   Final MAPE: 8.7%
   Report: models/claude_flow_output/reports/
```

## 故障排除

### 問題 1: Claude API Key 錯誤
```bash
# 確認 API key 已設置
echo $ANTHROPIC_API_KEY

# 重新設置
export ANTHROPIC_API_KEY="sk-ant-..."
```

### 問題 2: 記憶體不足
```bash
# 減少並行 agent 數量
--max-agents 4

# 減少迭代次數
--search-iterations 2 --refinement-iterations 5
```

### 問題 3: 執行超時
```bash
# 增加超時時間 (毫秒)
--timeout 21600000  # 6小時
```

## 完整執行命令（複製即用）

```bash
# 設置環境變數
export ANTHROPIC_API_KEY="your-claude-api-key"
export KAGGLE_USERNAME="your-kaggle-username"
export KAGGLE_KEY="your-kaggle-key"

# 執行完整工作流程
cd sales_predictions_agent
python run_claude_flow_mle_star.py
```

## 比較：Claude-Flow vs 自建 AI Orchestrator

| 特性 | Claude-Flow MLE-STAR | 自建 AI Orchestrator |
|------|---------------------|---------------------|
| AI 推理能力 | Claude API (最強) | 本地規則推理 |
| 文獻搜尋 | 自動化 Web 搜尋 | arXiv API + 精選庫 |
| 模型優化 | Ablation + Refinement | RandomizedSearchCV |
| 報告品質 | 專業級 | 客製化模板 |
| 執行時間 | 2-6 小時 | 15-30 分鐘 |
| API 成本 | 需要 Claude API | 免費 |
| 適用場景 | 最高品質分析 | 快速迭代測試 |

## 總結

使用 Claude-Flow MLE-STAR 可以實現：

✅ **完全 AI Agent 自動化**整個流程
✅ **自動數據前處理、特徵工程**
✅ **智能模型訓練與調參**
✅ **自動預測與 MAPE 評估**
✅ **產出完整可執行程式碼**
✅ **產出專業銷售分析報告**（圖表、洞見、策略）
✅ **自動搜尋、引用相關文獻**（Web Search Agent）

**立即開始：**
```bash
python run_claude_flow_mle_star.py
```
