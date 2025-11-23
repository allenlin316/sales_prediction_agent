# Rossmann Sales Prediction - Claude-Flow MLE-STAR 完整指南

## 🎯 專案目標

使用 **Claude-Flow MLE-STAR** 工作流程，透過 AI Agent 完全自動化實現：

- ✅ 資料前處理、特徵工程
- ✅ 模型訓練與調參
- ✅ 預測與 MAPE 評估
- ✅ 產出完整程式碼（Python 腳本 + Jupyter Notebook）
- ✅ 產出專業銷售分析報告（圖表、洞見、未來策略建議）
- ✅ 自動搜尋、引用相關文獻

## 🚀 快速開始

### 步驟 1: 安裝 Claude-Flow

#### Windows:
```cmd
install_claude_flow.bat
```

#### Linux/Mac:
```bash
chmod +x install_claude_flow.sh
./install_claude_flow.sh
```

#### 手動安裝:
```bash
# 安裝 claude-flow
npm install -g @ruvnet/claude-flow

# 安裝 Python 依賴
pip install -r requirements.txt
```

### 步驟 2: 設置 API Keys

```bash
# Claude API Key (必須)
export ANTHROPIC_API_KEY="your-claude-api-key-here"

# Kaggle API (可選，用於自動下載數據)
export KAGGLE_USERNAME="your-username"
export KAGGLE_KEY="your-api-key"
```

**Windows PowerShell:**
```powershell
$env:ANTHROPIC_API_KEY="your-claude-api-key-here"
$env:KAGGLE_USERNAME="your-username"
$env:KAGGLE_KEY="your-api-key"
```

### 步驟 3: 執行工作流程

#### 方式 1: 完整自動化（推薦）

```bash
# 標準模式 (2-3小時, 高品質)
python run_claude_flow_mle_star.py --mode standard

# 快速測試模式 (30-60分鐘, 用於測試)
python run_claude_flow_mle_star.py --mode quick

# 進階模式 (4-6小時, 最高品質)
python run_claude_flow_mle_star.py --mode advanced
```

#### 方式 2: 直接使用 Claude-Flow 命令

```bash
# 1. 準備數據
python prepare_data_for_claude_flow.py

# 2. 執行 Claude-Flow MLE-STAR
claude-flow automation mle-star \
  --dataset data/rossmann_prepared.csv \
  --target Sales \
  --output models/claude_flow_output/ \
  --name rossmann-sales-prediction \
  --search-iterations 5 \
  --refinement-iterations 8 \
  --max-agents 8 \
  --claude
```

## 📊 Claude-Flow MLE-STAR 工作流程

### Phase 1: Discovery & Foundation (並行執行)

**🔍 Web Search Agent**
- 自動搜尋 Kaggle 競賽優勝方案
- 搜尋學術論文和最佳實踐
- 識別 state-of-the-art 方法

**📊 Foundation Agent**
- 分析 Rossmann 數據集特徵
- 檢測數據品質問題
- 建立基準模型

**輸出：**
- 文獻引用清單
- 數據分析報告
- 基準模型 (baseline MAPE)

### Phase 2: Analysis & Refinement (順序執行)

**🧪 Ablation Agent**
- 系統性測試每個特徵的影響
- 識別高影響力特徵
- 排除低價值特徵

**⚡ Refinement Agent**
- 深度優化高影響力組件
- 超參數調優
- 模型架構優化

**輸出：**
- 特徵重要性排名
- 優化後的模型
- 調參歷史記錄

### Phase 3: Ensemble & Validation (並行執行)

**🎯 Ensemble Agent**
- 創建模型集成
- Stacking, Blending, Voting
- 動態權重分配

**✅ Validation Agent**
- 時間序列交叉驗證
- 數據洩漏檢測
- 生產就緒檢查
- MAPE 評估

**輸出：**
- 最終集成模型
- 完整評估報告
- MAPE 分數

### Phase 4: Production Deployment

**自動生成：**
- 完整 Python 程式碼
- Jupyter Notebook 分析
- Docker 配置
- API 端點
- 監控儀表板
- 專業分析報告

## 📁 輸出檔案結構

```
models/claude_flow_output/
├── code/                              # 完整可執行程式碼
│   ├── preprocessing.py              # 數據前處理
│   ├── feature_engineering.py        # 特徵工程
│   ├── model_training.py             # 模型訓練
│   ├── evaluation.py                 # 評估程式碼
│   └── analysis.ipynb                # Jupyter Notebook 完整分析
│
├── models/                            # 訓練好的模型
│   ├── best_model.pkl                # 最佳單一模型
│   ├── ensemble_model.pkl            # 集成模型
│   └── preprocessing_pipeline.pkl    # 前處理管道
│
├── reports/                           # 專業分析報告
│   ├── sales_analysis_report.html   # HTML 報告
│   ├── sales_analysis_report.pdf    # PDF 報告
│   ├── visualizations/               # 圖表目錄
│   │   ├── sales_trends.png
│   │   ├── feature_importance.png
│   │   ├── predictions_vs_actual.png
│   │   └── residuals_analysis.png
│   └── literature_references.md      # 文獻引用
│
├── deployment/                        # 部署配置
│   ├── Dockerfile                    # Docker 配置
│   ├── docker-compose.yml
│   ├── api.py                        # FastAPI 端點
│   ├── requirements.txt              # 生產環境依賴
│   └── monitoring_dashboard.py       # Grafana/Prometheus 配置
│
└── documentation/                     # 完整文檔
    ├── methodology.md                # 方法論說明
    ├── model_card.md                 # 模型卡片
    ├── feature_documentation.md      # 特徵說明
    └── future_improvements.md        # 未來改進建議
```

## 🎯 執行模式比較

| 模式 | 搜尋迭代 | 優化迭代 | Agent數 | 執行時間 | 適用場景 |
|------|---------|---------|---------|---------|---------|
| **quick** | 1 | 3 | 4 | 30-60分鐘 | 快速測試、概念驗證 |
| **standard** | 5 | 8 | 8 | 2-3小時 | 生產環境、標準分析 |
| **advanced** | 7 | 15 | 12 | 4-6小時 | 最高品質、競賽級 |

## 💡 使用範例

### 1. 查看生成的程式碼

```bash
# Python 腳本
python models/claude_flow_output/code/preprocessing.py
python models/claude_flow_output/code/model_training.py

# Jupyter Notebook
jupyter notebook models/claude_flow_output/code/analysis.ipynb
```

### 2. 載入模型進行預測

```python
import joblib
import pandas as pd

# 載入最佳模型
model = joblib.load('models/claude_flow_output/models/best_model.pkl')

# 載入預處理管道
preprocessor = joblib.load('models/claude_flow_output/models/preprocessing_pipeline.pkl')

# 新數據預測
new_data = pd.read_csv('new_sales_data.csv')
X_processed = preprocessor.transform(new_data)
predictions = model.predict(X_processed)

print(f"預測銷售額: {predictions}")
```

### 3. 部署 API

```bash
cd models/claude_flow_output/deployment/

# 使用 Docker
docker build -t rossmann-api .
docker run -p 8000:8000 rossmann-api

# 或直接運行
python api.py
```

**測試 API:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Store": 1,
    "DayOfWeek": 5,
    "Promo": 1,
    "StateHoliday": "0",
    "SchoolHoliday": 0
  }'
```

### 4. 查看分析報告

```bash
# 在瀏覽器中打開
open models/claude_flow_output/reports/sales_analysis_report.html

# 或
open reports/sales_analysis_report.html
```

## 📚 文獻引用

Claude-Flow 的 **Web Search Agent** 會自動：
1. 搜尋相關的學術論文 (arXiv, Google Scholar)
2. 查找 Kaggle 競賽優勝方案
3. 識別最佳實踐和 SOTA 方法
4. 生成格式化的引用清單

查看結果：
```bash
cat models/claude_flow_output/reports/literature_references.md
cat reports/literature_references.txt
```

## 🔧 故障排除

### 問題 1: claude-flow 命令找不到

```bash
# 檢查安裝
npm list -g @ruvnet/claude-flow

# 重新安裝
npm install -g @ruvnet/claude-flow

# Windows 可能需要重啟終端機
```

### 問題 2: Claude API Key 錯誤

```bash
# 檢查 key 是否設置
echo $ANTHROPIC_API_KEY  # Linux/Mac
echo %ANTHROPIC_API_KEY%  # Windows CMD
$env:ANTHROPIC_API_KEY   # Windows PowerShell

# 重新設置
export ANTHROPIC_API_KEY="sk-ant-..."
```

### 問題 3: 記憶體不足

```bash
# 使用快速模式或減少 agents
python run_claude_flow_mle_star.py --mode quick

# 或手動調整參數
claude-flow automation mle-star \
  --dataset data/rossmann_prepared_sample.csv \
  --max-agents 4 \
  --search-iterations 2
```

### 問題 4: 執行超時

```bash
# 增加超時時間
claude-flow automation mle-star \
  --dataset data/rossmann_prepared.csv \
  --timeout 21600000  # 6小時
```

## 📈 性能基準

### 預期結果

- **MAPE**: 5-12% (取決於數據和配置)
- **模型改進**: 基準模型 → 優化模型 通常有 10-20% 提升
- **特徵數**: 原始 ~20 → 工程後 ~50-100
- **執行速度**: 比手動開發快 **21倍**
- **方法探索**: 比傳統方法多測試 **5倍** 的方法

### 資源需求

- **最低配置**: 8GB RAM, 4核心 CPU, 10GB 儲存
- **推薦配置**: 16GB RAM, 8核心 CPU, 20GB 儲存
- **網路**: 穩定連線（用於 Web Search Agent）

## 🌟 核心優勢

### 相比手動開發

| 特性 | 手動開發 | Claude-Flow MLE-STAR |
|------|---------|---------------------|
| **開發時間** | 2-4 週 | 2-6 小時 |
| **方法探索** | 3-5 種 | 15-25 種 |
| **文獻研究** | 手動搜尋 | 自動化 |
| **程式碼品質** | 依賴經驗 | 標準化、高品質 |
| **部署就緒** | 需額外工作 | 自動生成 |
| **文檔完整性** | 通常不足 | 完整自動生成 |

### AI Agent 智能化

1. **不猜測，搜尋** - Web Search Agent 找出最佳實踐
2. **不優化一切，聚焦** - Ablation Agent 識別高影響力組件
3. **不平均模型，編排** - Ensemble Agent 智能組合

## 📞 支持與資源

### 官方資源

- **Claude-Flow GitHub**: https://github.com/ruvnet/claude-flow
- **MLE-STAR Wiki**: https://github.com/ruvnet/claude-flow/wiki/MLE-STAR-Workflow
- **Claude API**: https://www.anthropic.com/

### 本專案資源

- **完整設置指南**: `CLAUDE_FLOW_SETUP.md`
- **快速開始**: `QUICKSTART.md`
- **技術細節**: `IMPLEMENTATION_SUMMARY.md`

## 🎓 學習資源

執行完成後，您可以學習：

1. **程式碼**: `models/claude_flow_output/code/` - AI 生成的最佳實踐程式碼
2. **Notebook**: `models/claude_flow_output/code/analysis.ipynb` - 完整分析流程
3. **方法論**: `models/claude_flow_output/documentation/methodology.md` - 決策過程

## 🚀 立即開始

```bash
# 1. 安裝 (Windows)
install_claude_flow.bat

# 1. 安裝 (Linux/Mac)
./install_claude_flow.sh

# 2. 設置 API Keys
export ANTHROPIC_API_KEY="your-key"
export KAGGLE_USERNAME="your-username"
export KAGGLE_KEY="your-key"

# 3. 執行工作流程
python run_claude_flow_mle_star.py --mode standard

# 4. 查看結果
open models/claude_flow_output/reports/sales_analysis_report.html
```

## ✅ 確認清單

執行前確認：

- [ ] Node.js 已安裝 (`node --version`)
- [ ] claude-flow 已安裝 (`claude-flow --version`)
- [ ] Python 3.8+ 已安裝 (`python --version`)
- [ ] 依賴已安裝 (`pip install -r requirements.txt`)
- [ ] Claude API Key 已設置
- [ ] Kaggle credentials 已設置（或手動下載數據）
- [ ] 至少 10GB 可用儲存空間
- [ ] 穩定的網路連線

## 📝 總結

這個專案使用 **Claude-Flow MLE-STAR** 實現了：

✅ **完全 AI Agent 自動化**的機器學習工作流程
✅ **從數據到部署**的端到端自動化
✅ **專業級輸出**：程式碼、模型、報告、部署配置
✅ **智能決策**：AI 驅動的特徵工程和模型優化
✅ **文獻驅動**：自動搜尋和引用 SOTA 方法

**立即體驗 AI Agent 的強大能力！**

```bash
python run_claude_flow_mle_star.py
```
